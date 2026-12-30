use so_core::{SoError, SoRng};
use so_linalg::Mat;
use so_special::expit;

use crate::*;

fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut num = 0.0_f64;
    let mut da = 0.0_f64;
    let mut db = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xa = x - ma;
        let yb = y - mb;
        num += xa * yb;
        da += xa * xa;
        db += yb * yb;
    }
    num / (da * db).sqrt()
}

fn r2_score(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let n = y_true.len() as f64;
    let mean = y_true.iter().sum::<f64>() / n;
    let sst: f64 = y_true.iter().map(|&y| (y - mean).powi(2)).sum();
    let sse: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&y, &p)| (y - p).powi(2))
        .sum();
    1.0 - sse / sst
}

fn roc_auc(y_true: &[f64], scores: &[f64]) -> f64 {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for (&y, &s) in y_true.iter().zip(scores.iter()) {
        if y >= 0.5 {
            pos.push(s);
        } else {
            neg.push(s);
        }
    }
    let mut wins = 0.0_f64;
    for &p in &pos {
        for &n in &neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() <= 1e-15 {
                wins += 0.5;
            }
        }
    }
    wins / ((pos.len() * neg.len()) as f64)
}

#[test]
fn linear_learners_factory_dispatch_and_weighted_fits() {
    let mut rng = SoRng::seed(101);
    let n = 240usize;
    let p = 5usize;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut y_reg = Vec::with_capacity(n);
    let mut y_cls = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);

    for i in 0..n {
        let x0 = x[(i, 0)];
        let x1 = x[(i, 1)];
        let x2 = x[(i, 2)];
        let f = 2.0 * x0 - 1.5 * x1 + 0.8 * x2 + 0.2 * rng.standard_normal();
        y_reg.push(f);
        let prob = expit(2.2 * x0 - 1.8 * x1);
        y_cls.push(if rng.next_f64() < prob { 1.0 } else { 0.0 });
        weights.push(0.5 + 1.5 * rng.next_f64());
    }

    // 1. RidgeLearner via RegressorFactory (unweighted & weighted).
    let ridge_fac = LearnerSpec::ridge_cv().into_regressor().unwrap();
    let ridge_pred = ridge_fac.fit(x.as_ref(), &y_reg, None, 11).unwrap();
    let yhat_r = ridge_pred.predict(x.as_ref()).unwrap();
    assert!(r2_score(&y_reg, &yhat_r) > 0.96);

    let ridge_w = ridge_fac
        .fit(x.as_ref(), &y_reg, Some(&weights), 11)
        .unwrap();
    let yhat_rw = ridge_w.predict(x.as_ref()).unwrap();
    assert!(r2_score(&y_reg, &yhat_rw) > 0.95);

    // 2. ElasticNetLearner via RegressorFactory (unweighted & weighted CV).
    let enet_fac = LearnerSpec::elastic_net_cv(0.5).into_regressor().unwrap();
    let enet_fit = enet_fac.fit(x.as_ref(), &y_reg, None, 22).unwrap();
    assert!(r2_score(&y_reg, &enet_fit.predict(x.as_ref()).unwrap()) > 0.95);

    let enet_w = enet_fac
        .fit(x.as_ref(), &y_reg, Some(&weights), 22)
        .unwrap();
    assert!(r2_score(&y_reg, &enet_w.predict(x.as_ref()).unwrap()) > 0.94);

    // 3. PenalizedLogitLearner via ClassifierFactory (CV + weighted).
    let logit_fac = LearnerSpec::penalized_logit(0.0).into_classifier().unwrap();
    let logit_fit = logit_fac.fit(x.as_ref(), &y_cls, None, 33).unwrap();
    let probs = logit_fit.predict_proba(x.as_ref()).unwrap();
    assert!(probs.iter().all(|&pr| pr > 0.0 && pr < 1.0));
    assert!(roc_auc(&y_cls, &probs) > 0.90);

    let logit_w = logit_fac
        .fit(x.as_ref(), &y_cls, Some(&weights), 33)
        .unwrap();
    let probs_w = logit_w.predict_proba(x.as_ref()).unwrap();
    assert!(roc_auc(&y_cls, &probs_w) > 0.89);

    // 4. SplineGamLearner (both B-spline GamModel & NaturalSpline on nonlinear additive DGP + binary col).
    let n_nl = 300usize;
    let x_nl = Mat::from_fn(n_nl, 3, |i, j| {
        if j == 2 {
            f64::from((i % 2) as u8)
        } else {
            rng.uniform(-2.0, 2.0).unwrap()
        }
    });
    let y_nl: Vec<f64> = (0..n_nl)
        .map(|i| {
            let x0 = x_nl[(i, 0)];
            let x1 = x_nl[(i, 1)];
            let x2 = x_nl[(i, 2)];
            (1.5 * x0).sin() + 0.6 * x1 * x1 + 1.2 * x2 + 0.15 * rng.standard_normal()
        })
        .collect();

    // Pure continuous matrix exercises direct `so_reg::GamModel` B-spline path.
    let x_cont = Mat::from_fn(n_nl, 2, |i, j| x_nl[(i, j)]);
    let y_cont: Vec<f64> = (0..n_nl)
        .map(|i| {
            (1.5 * x_cont[(i, 0)]).sin()
                + 0.6 * x_cont[(i, 1)].powi(2)
                + 0.1 * rng.standard_normal()
        })
        .collect();
    let gam_bs = SplineGamLearner::default()
        .fit_regressor(x_cont.as_ref(), &y_cont, None)
        .unwrap();
    assert!(r2_score(&y_cont, &gam_bs.predict(x_cont.as_ref()).unwrap()) > 0.95);

    // Mixed continuous + binary columns via NaturalSpline basis + RidgeCV.
    let gam_ns = SplineGamLearner {
        basis_kind: SplineBasisKind::NaturalSpline,
        n_basis: 6,
        ..SplineGamLearner::default()
    };
    let gam_ns_fit = gam_ns.fit_regressor(x_nl.as_ref(), &y_nl, None).unwrap();
    assert!(r2_score(&y_nl, &gam_ns_fit.predict(x_nl.as_ref()).unwrap()) > 0.94);

    // SplineGamLearner as ClassifierFactory.
    let gam_cls_fac = LearnerSpec::spline_gam().into_classifier().unwrap();
    let gam_cls_fit = gam_cls_fac.fit(x.as_ref(), &y_cls, None, 44).unwrap();
    let gam_probs = gam_cls_fit.predict_proba(x.as_ref()).unwrap();
    assert!(roc_auc(&y_cls, &gam_probs) > 0.88);

    // Incompatible LearnerSpec conversions fail cleanly.
    assert!(matches!(
        LearnerSpec::penalized_logit(0.0).into_regressor(),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        LearnerSpec::ridge_cv().into_classifier(),
        Err(SoError::UnsupportedOperation(_))
    ));
}

#[test]
fn decision_tree_regression_classification_honest_and_leaf_ids() {
    let mut rng = SoRng::seed(202);
    let n = 400usize;
    let p = 4usize;
    let x = Mat::from_fn(n, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());
    let y_reg: Vec<f64> = (0..n)
        .map(|i| {
            let sig =
                if x[(i, 0)] > 0.0 { 3.0 } else { -1.0 } + if x[(i, 1)] > 0.2 { 2.0 } else { 0.0 };
            sig + 0.25 * rng.standard_normal()
        })
        .collect();

    let cfg = TreeConfig {
        criterion: TreeCriterion::Mse,
        max_depth: 5,
        min_samples_split: 10,
        min_samples_leaf: 5,
        max_features: None,
        min_impurity_decrease: 0.0,
        honest_split_fraction: None,
    };
    let tree = DecisionTreeRegressor::fit(x.as_ref(), &y_reg, None, &cfg, 7).unwrap();
    let preds = tree.predict(x.as_ref()).unwrap();
    assert!(r2_score(&y_reg, &preds) > 0.94);

    let leaf_ids = tree.apply_leaf_ids(x.as_ref()).unwrap();
    assert_eq!(leaf_ids.len(), n);
    for (i, &lid) in leaf_ids.iter().enumerate() {
        assert!(tree.nodes()[lid].is_leaf());
        assert_eq!(tree.nodes()[lid].value.to_bits(), preds[i].to_bits());
    }

    let imp = tree.feature_importances();
    assert!((imp.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(imp[0] + imp[1] > 0.90);

    // Honest decision tree with disjoint structure/estimation sets & empty-leaf pruning.
    let honest_cfg = TreeConfig {
        honest_split_fraction: Some(0.5),
        ..cfg
    };
    let htree = DecisionTreeRegressor::fit(x.as_ref(), &y_reg, None, &honest_cfg, 9).unwrap();
    let hpreds = htree.predict(x.as_ref()).unwrap();
    assert!(hpreds.iter().all(|v| v.is_finite()));
    assert!(r2_score(&y_reg, &hpreds) > 0.88);
    assert!(htree.depth() <= 5);
    assert!(htree.n_leaves() >= 2);

    // Classification tree (Gini & Entropy).
    let y_cls: Vec<f64> = (0..n)
        .map(|i| {
            if x[(i, 0)] + 0.5 * x[(i, 1)] > 0.0 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    for crit in [TreeCriterion::Gini, TreeCriterion::Entropy] {
        let cls_cfg = TreeConfig {
            criterion: crit,
            max_depth: 6,
            min_samples_split: 6,
            min_samples_leaf: 3,
            ..TreeConfig::default()
        };
        let ctree = DecisionTreeClassifier::fit(x.as_ref(), &y_cls, None, &cls_cfg, 12).unwrap();
        let probs = ctree.predict_proba(x.as_ref()).unwrap();
        assert!(probs.iter().all(|&pr| pr > 0.0 && pr < 1.0));
        assert!(roc_auc(&y_cls, &probs) > 0.95);
    }
}

#[test]
fn random_forest_and_honest_forest_determinism_oob_and_weights() {
    let mut rng = SoRng::seed(303);
    let n_train = 350usize;
    let n_test = 100usize;
    let p = 5usize;
    let x_tr = Mat::from_fn(n_train, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());
    let x_te = Mat::from_fn(n_test, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());

    let true_fn = |x: &Mat<f64>, i: usize| {
        2.0 * (std::f64::consts::PI * x[(i, 0)]).sin() + 1.5 * x[(i, 1)].powi(2) - x[(i, 2)]
    };
    let y_tr: Vec<f64> = (0..n_train)
        .map(|i| true_fn(&x_tr, i) + 0.25 * rng.standard_normal())
        .collect();
    let y_te: Vec<f64> = (0..n_test).map(|i| true_fn(&x_te, i)).collect();

    // 1. Classic Breiman Random Forest: accuracy, OOB, bit-identical determinism, exact weight identity.
    let rf_cfg = ForestConfig {
        n_trees: 120,
        max_depth: 12,
        min_samples_leaf: 2,
        max_features: Some(3),
        seed: 777,
        ..ForestConfig::default()
    };
    let rf1 = RandomForestRegressor::fit(x_tr.as_ref(), &y_tr, None, &rf_cfg).unwrap();
    let rf2 = RandomForestRegressor::fit(x_tr.as_ref(), &y_tr, None, &rf_cfg).unwrap();

    let p1 = rf1.predict(x_te.as_ref()).unwrap();
    let p2 = rf2.predict(x_te.as_ref()).unwrap();
    assert!(
        r2_score(&y_te, &p1) > 0.85,
        "RF R2 = {}",
        r2_score(&y_te, &p1)
    );
    for (a, b) in p1.iter().zip(p2.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Rayon RF must be bit-deterministic"
        );
    }
    for (a, b) in rf1
        .oob_predictions()
        .iter()
        .zip(rf2.oob_predictions().iter())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // OOB R2 check.
    let oob_valid: Vec<(f64, f64)> = y_tr
        .iter()
        .zip(rf1.oob_predictions().iter())
        .filter(|(_, p)| p.is_finite())
        .map(|(&yt, &yp)| (yt, yp))
        .collect();
    assert!(oob_valid.len() > n_train - 5);
    let (oy, op): (Vec<f64>, Vec<f64>) = oob_valid.into_iter().unzip();
    assert!(r2_score(&oy, &op) > 0.78, "OOB R2 = {}", r2_score(&oy, &op));

    // Exact forest weight identity: sum_i alpha_i(x) == 1 and sum_i alpha_i(x) y_i == predict(x).
    let weights = rf1.forest_weights(x_te.as_ref()).unwrap();
    for (q, &pred_q) in p1.iter().enumerate() {
        let row = weights.row(q);
        let w_sum: f64 = row.iter().map(|&(_, w)| w).sum();
        assert!((w_sum - 1.0).abs() < 1e-12);
        let weighted_y: f64 = row.iter().map(|&(idx, w)| w * y_tr[idx]).sum();
        assert!(
            (weighted_y - pred_q).abs() < 1e-12,
            "weight identity mismatch at q={q}: {weighted_y} vs {pred_q}"
        );
    }

    // 2. Honest Random Forest.
    let mut h_cfg = ForestConfig::honest(150);
    h_cfg.max_features = Some(3);
    h_cfg.seed = 888;
    let hrf = RandomForestRegressor::fit(x_tr.as_ref(), &y_tr, None, &h_cfg).unwrap();
    let hp = hrf.predict(x_te.as_ref()).unwrap();
    assert!(
        r2_score(&y_te, &hp) > 0.78,
        "Honest RF R2 = {}",
        r2_score(&y_te, &hp)
    );
    let h_weights = hrf.forest_weights(x_te.as_ref()).unwrap();
    for (q, &pred_q) in hp.iter().enumerate() {
        let w_sum: f64 = h_weights.row(q).iter().map(|&(_, w)| w).sum();
        let wy: f64 = h_weights.row(q).iter().map(|&(idx, w)| w * y_tr[idx]).sum();
        assert!((w_sum - 1.0).abs() < 1e-12);
        assert!((wy - pred_q).abs() < 1e-12);
    }

    // 3. RandomForestClassifier.
    let y_cls_tr: Vec<f64> = y_tr
        .iter()
        .map(|&v| if v > 0.3 { 1.0 } else { 0.0 })
        .collect();
    let y_cls_te: Vec<f64> = y_te
        .iter()
        .map(|&v| if v > 0.3 { 1.0 } else { 0.0 })
        .collect();
    let rfc = RandomForestClassifier::fit(x_tr.as_ref(), &y_cls_tr, None, &rf_cfg).unwrap();
    let probs = rfc.predict_proba(x_te.as_ref()).unwrap();
    assert!(roc_auc(&y_cls_te, &probs) > 0.92);
}

#[test]
fn grf_regression_forest_blb_ci_and_determinism() {
    let mut rng = SoRng::seed(404);
    let n = 450usize;
    let n_te = 80usize;
    let p = 4usize;
    let x_tr = Mat::from_fn(n, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());
    let x_te = Mat::from_fn(n_te, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());
    let f = |x: &Mat<f64>, i: usize| 2.0 * x[(i, 0)] + 1.5 * x[(i, 1)].max(0.0);
    let y_tr: Vec<f64> = (0..n)
        .map(|i| f(&x_tr, i) + 0.4 * rng.standard_normal())
        .collect();
    let y_te: Vec<f64> = (0..n_te).map(|i| f(&x_te, i)).collect();

    let cfg = GrfConfig {
        n_trees: 200,
        sample_fraction: 0.5,
        honesty: true,
        honesty_fraction: 0.5,
        min_node_size: 5,
        max_depth: 10,
        mtry: Some(4),
        alpha_imbalance: 0.05,
        num_groups: 50,
        seed: 42,
    };
    let rf1 = GrfRegressionForest::fit(x_tr.as_ref(), &y_tr, &cfg).unwrap();
    let rf2 = GrfRegressionForest::fit(x_tr.as_ref(), &y_tr, &cfg).unwrap();
    let pred1 = rf1.predict_with_se(x_te.as_ref(), 0.05).unwrap();
    let pred2 = rf2.predict_with_se(x_te.as_ref(), 0.05).unwrap();

    for (a, b) in pred1.estimates.iter().zip(pred2.estimates.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (a, b) in pred1.std_errors.iter().zip(pred2.std_errors.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
        assert!(a.is_finite() && *a > 0.0);
    }
    assert!(r2_score(&y_te, &pred1.estimates) > 0.85);
    let covered = pred1
        .conf_int
        .iter()
        .zip(y_te.iter())
        .filter(|(ci, y)| ci.contains(**y))
        .count();
    let cov_rate = (covered as f64) / (n_te as f64);
    assert!(
        cov_rate >= 0.70,
        "GRF regression BLB 95% CI coverage too low: {cov_rate:.2}"
    );
}

#[test]
fn grf_causal_forest_recovers_heterogeneous_cate_and_calibrated_blb_ci() {
    let mut rng = SoRng::seed(505);
    let n_train = 1200usize;
    let n_test = 160usize;
    let p = 5usize;

    let x_tr = Mat::from_fn(n_train, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());
    let x_te = Mat::from_fn(n_test, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());

    let true_tau = |x: &Mat<f64>, i: usize| -> f64 {
        let step = if x[(i, 0)] > 0.0 { 2.0 } else { 0.0 };
        step + x[(i, 1)]
    };

    let mut y_tr = Vec::with_capacity(n_train);
    let mut w_tr = Vec::with_capacity(n_train);
    let mut y_tilde_oracle = Vec::with_capacity(n_train);
    let mut w_tilde_oracle = Vec::with_capacity(n_train);

    for i in 0..n_train {
        let m0 = 1.5 * x_tr[(i, 2)] + 0.8 * x_tr[(i, 0)];
        let e = expit(0.6 * x_tr[(i, 0)] - 0.4 * x_tr[(i, 2)]);
        let w = if rng.next_f64() < e { 1.0 } else { 0.0 };
        let tau = true_tau(&x_tr, i);
        let noise = 0.4 * rng.standard_normal();
        let y = m0 + tau * (w - e) + noise;
        y_tr.push(y);
        w_tr.push(w);
        y_tilde_oracle.push(y - m0);
        w_tilde_oracle.push(w - e);
    }
    let tau_te: Vec<f64> = (0..n_test).map(|i| true_tau(&x_te, i)).collect();

    let cfg = GrfConfig {
        n_trees: 240,
        sample_fraction: 0.5,
        honesty: true,
        honesty_fraction: 0.5,
        min_node_size: 8,
        max_depth: 10,
        mtry: Some(p),
        alpha_imbalance: 0.05,
        num_groups: 60,
        seed: 2026,
    };

    // 1. Direct orthogonalized Causal Forest.
    let cf_orth =
        GrfCausalForest::fit_orthogonalized(x_tr.as_ref(), &y_tilde_oracle, &w_tilde_oracle, &cfg)
            .unwrap();
    let pred_orth = cf_orth.predict_with_se(x_te.as_ref(), 0.05).unwrap();
    let corr_orth = pearson_corr(&tau_te, &pred_orth.estimates);
    assert!(
        corr_orth > 0.90,
        "GrfCausalForest orthogonalized CATE correlation = {corr_orth:.4}"
    );
    assert!(
        pred_orth
            .std_errors
            .iter()
            .all(|&se| se.is_finite() && se > 0.0)
    );

    let cov_orth = pred_orth
        .conf_int
        .iter()
        .zip(tau_te.iter())
        .filter(|(ci, t)| ci.contains(**t))
        .count() as f64
        / (n_test as f64);
    assert!(
        cov_orth >= 0.72,
        "GrfCausalForest BLB 95% CI coverage too low: {cov_orth:.3}"
    );

    // Feature importances must identify x0 and x1 as the primary CATE modifiers.
    let vimp = cf_orth.variable_importances();
    assert!(
        vimp[0] + vimp[1] > 0.65,
        "Expected x0, x1 to dominate CATE variable importance, got {vimp:?}"
    );

    // 2. End-to-end Causal Forest from raw (x, y, w) with automatic cross-fitted orthogonalization!
    let cf_raw = GrfCausalForest::fit(x_tr.as_ref(), &y_tr, &w_tr, &cfg).unwrap();
    assert!(cf_raw.y_hat().is_some() && cf_raw.w_hat().is_some());
    let pred_raw = cf_raw.predict_with_se(x_te.as_ref(), 0.05).unwrap();
    let corr_raw = pearson_corr(&tau_te, &pred_raw.estimates);
    assert!(
        corr_raw > 0.87,
        "GrfCausalForest raw auto-orthogonalized CATE correlation = {corr_raw:.4}"
    );
    let cov_raw = pred_raw
        .conf_int
        .iter()
        .zip(tau_te.iter())
        .filter(|(ci, t)| ci.contains(**t))
        .count() as f64
        / (n_test as f64);
    assert!(
        cov_raw >= 0.70,
        "GrfCausalForest raw BLB 95% CI coverage too low: {cov_raw:.3}"
    );
}

#[test]
fn grf_quantile_forest_monotonicity_and_heteroskedastic_recovery() {
    let mut rng = SoRng::seed(606);
    let n = 800usize;
    let p = 3usize;
    let x_tr = Mat::from_fn(n, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());
    let y_tr: Vec<f64> = (0..n)
        .map(|i| {
            let mu = 1.5 * x_tr[(i, 0)];
            let sigma = if x_tr[(i, 1)] > 0.0 { 2.0 } else { 0.3 };
            mu + sigma * rng.standard_normal()
        })
        .collect();

    let cfg = GrfConfig {
        n_trees: 160,
        sample_fraction: 0.5,
        honesty: true,
        honesty_fraction: 0.5,
        min_node_size: 10,
        max_depth: 10,
        mtry: Some(p),
        alpha_imbalance: 0.05,
        num_groups: 40,
        seed: 77,
    };
    let qf = GrfQuantileForest::fit(x_tr.as_ref(), &y_tr, Some(&[0.1, 0.5, 0.9]), &cfg).unwrap();

    // Evaluate on 40 low-variance (x1 = -0.6) and 40 high-variance (x1 = +0.6) test points.
    let n_te = 80usize;
    let x_te = Mat::from_fn(n_te, p, |i, j| match j {
        0 => -0.8 + 1.6 * ((i % 40) as f64) / 39.0,
        1 => {
            if i < 40 {
                -0.6
            } else {
                0.6
            }
        }
        _ => 0.0,
    });
    let qmat = qf
        .predict_quantiles(x_te.as_ref(), &[0.1, 0.5, 0.9])
        .unwrap();
    assert_eq!(qmat.shape(), (n_te, 3));

    let mut low_spread = 0.0_f64;
    let mut high_spread = 0.0_f64;
    for i in 0..n_te {
        let q10 = qmat[(i, 0)];
        let q50 = qmat[(i, 1)];
        let q90 = qmat[(i, 2)];
        assert!(
            q10 <= q50 + 1e-12 && q50 <= q90 + 1e-12,
            "quantile crossing at row {i}"
        );
        if i < 40 {
            low_spread += q90 - q10;
        } else {
            high_spread += q90 - q10;
        }
    }
    low_spread /= 40.0;
    high_spread /= 40.0;
    // Theoretical spread = 2 * z_0.9 * sigma = 2.563 * sigma => ~0.77 vs ~5.13!
    assert!(
        high_spread > 2.5 * low_spread,
        "Expected heteroskedastic spread separation: low={low_spread:.3}, high={high_spread:.3}"
    );
    assert!(low_spread < 1.6 && high_spread > 3.5);
}

#[test]
fn grf_iv_forest_recovers_heterogeneous_late_under_endogeneity() {
    let mut rng = SoRng::seed(707);
    let n = 1200usize;
    let p = 3usize;
    let x_tr = Mat::from_fn(n, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());

    let mut y_tr = Vec::with_capacity(n);
    let mut w_tr = Vec::with_capacity(n);
    let mut z_tr = Vec::with_capacity(n);

    for i in 0..n {
        let z = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
        let u_confound = rng.standard_normal(); // Unobserved confounder!
        let w = 1.2 * z + 0.9 * u_confound + 0.3 * rng.standard_normal();
        let late = if x_tr[(i, 0)] > 0.0 { 3.0 } else { 1.0 };
        let y = 0.5 * x_tr[(i, 1)] + late * w + 2.0 * u_confound + 0.4 * rng.standard_normal();
        y_tr.push(y);
        w_tr.push(w);
        z_tr.push(z);
    }

    let cfg = GrfConfig {
        n_trees: 200,
        sample_fraction: 0.5,
        honesty: true,
        honesty_fraction: 0.5,
        min_node_size: 12,
        max_depth: 8,
        mtry: Some(p),
        alpha_imbalance: 0.05,
        num_groups: 50,
        seed: 88,
    };
    let ivf = GrfIvForest::fit(x_tr.as_ref(), &y_tr, &w_tr, &z_tr, &cfg).unwrap();

    // Global LATE should be close to 2.0 (whereas naive OLS/CausalForest is severely biased > 3.0!).
    assert!(
        (ivf.global_late() - 2.0).abs() < 0.35,
        "global LATE = {:.3}",
        ivf.global_late()
    );

    let x_te = Mat::from_fn(40, p, |i, j| match j {
        0 => {
            if i < 20 {
                -0.5
            } else {
                0.5
            }
        }
        _ => 0.0,
    });
    let pred = ivf.predict_with_se(x_te.as_ref(), 0.05).unwrap();
    let mean_neg = pred.estimates[..20].iter().sum::<f64>() / 20.0;
    let mean_pos = pred.estimates[20..].iter().sum::<f64>() / 20.0;
    assert!(
        (mean_neg - 1.0).abs() < 0.45 && (mean_pos - 3.0).abs() < 0.45,
        "Expected LATE(x0<0)~1.0, LATE(x0>0)~3.0; got {mean_neg:.3}, {mean_pos:.3}"
    );
    assert!(pred.std_errors.iter().all(|&se| se.is_finite() && se > 0.0));
}

#[test]
fn gbdt_squared_huber_quantile_and_early_stopping() {
    let mut rng = SoRng::seed(808);
    let n_tr = 500usize;
    let n_te = 150usize;
    let p = 5usize;
    let x_tr = Mat::from_fn(n_tr, p, |_, _| rng.uniform(-2.0, 2.0).unwrap());
    let x_te = Mat::from_fn(n_te, p, |_, _| rng.uniform(-2.0, 2.0).unwrap());
    let signal = |x: &Mat<f64>, i: usize| {
        2.0 * x[(i, 0)].sin() + 1.2 * x[(i, 1)] - 0.8 * x[(i, 2)].abs()
            + 0.5 * x[(i, 0)] * x[(i, 1)]
    };

    let y_tr: Vec<f64> = (0..n_tr)
        .map(|i| signal(&x_tr, i) + 0.25 * rng.standard_normal())
        .collect();
    let y_te: Vec<f64> = (0..n_te).map(|i| signal(&x_te, i)).collect();

    // 1. Squared loss + L1/L2 regularization.
    let sq_cfg = GbdtConfig {
        loss: GbdtLoss::Squared,
        n_estimators: 100,
        learning_rate: 0.08,
        max_depth: 5,
        max_leaves: 20,
        min_child_samples: 10,
        reg_lambda: 1.0,
        reg_alpha: 0.1,
        seed: 10,
        ..GbdtConfig::default()
    };
    let g_sq = HistGbdtRegressor::fit(x_tr.as_ref(), &y_tr, None, &sq_cfg).unwrap();
    let p_sq = g_sq.predict(x_te.as_ref()).unwrap();
    assert!(
        r2_score(&y_te, &p_sq) > 0.90,
        "GBDT Squared R2 = {}",
        r2_score(&y_te, &p_sq)
    );
    let imp = g_sq.feature_importances();
    assert!((imp.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(imp[0] + imp[1] + imp[2] > 0.85);

    // 2. Huber loss resilience against 10% extreme outliers!
    let mut y_corrupt = y_tr.clone();
    for (i, slot) in y_corrupt.iter_mut().enumerate() {
        if i % 10 == 0 {
            *slot += 35.0;
        }
    }
    let huber_cfg = GbdtConfig {
        loss: GbdtLoss::Huber { delta: 1.0 },
        ..sq_cfg.clone()
    };
    let g_sq_corrupt = HistGbdtRegressor::fit(x_tr.as_ref(), &y_corrupt, None, &sq_cfg).unwrap();
    let g_huber = HistGbdtRegressor::fit(x_tr.as_ref(), &y_corrupt, None, &huber_cfg).unwrap();
    let mae = |pred: &[f64]| {
        y_te.iter()
            .zip(pred.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum::<f64>()
            / (n_te as f64)
    };
    let mae_sq = mae(&g_sq_corrupt.predict(x_te.as_ref()).unwrap());
    let mae_huber = mae(&g_huber.predict(x_te.as_ref()).unwrap());
    assert!(
        mae_huber < 0.5 * mae_sq,
        "Expected Huber MAE ({mae_huber:.3}) << Squared MAE ({mae_sq:.3}) under outliers"
    );

    // 3. Quantile loss (0.1, 0.5, 0.9) on noisy outcomes.
    let y_q_tr: Vec<f64> = (0..n_tr)
        .map(|i| signal(&x_tr, i) + 1.0 * rng.standard_normal())
        .collect();
    let mut q_preds = Vec::new();
    for tau in [0.1, 0.5, 0.9] {
        let q_cfg = GbdtConfig {
            loss: GbdtLoss::Quantile { tau },
            n_estimators: 60,
            learning_rate: 0.08,
            max_depth: 4,
            max_leaves: 15,
            min_child_samples: 15,
            seed: 20,
            ..GbdtConfig::default()
        };
        let gq = HistGbdtRegressor::fit(x_tr.as_ref(), &y_q_tr, None, &q_cfg).unwrap();
        q_preds.push(gq.predict(x_te.as_ref()).unwrap());
    }
    let avg_q10 = q_preds[0].iter().sum::<f64>() / (n_te as f64);
    let avg_q50 = q_preds[1].iter().sum::<f64>() / (n_te as f64);
    let avg_q90 = q_preds[2].iter().sum::<f64>() / (n_te as f64);
    assert!(avg_q10 < avg_q50 - 0.6 && avg_q50 < avg_q90 - 0.6);

    // 4. Early stopping triggers cleanly before n_estimators.
    let es_cfg = GbdtConfig {
        n_estimators: 300,
        learning_rate: 0.15,
        max_leaves: 31,
        min_child_samples: 5,
        early_stopping_rounds: Some(10),
        validation_fraction: 0.2,
        seed: 30,
        ..GbdtConfig::default()
    };
    let g_es = HistGbdtRegressor::fit(x_tr.as_ref(), &y_tr, None, &es_cfg).unwrap();
    assert!(g_es.n_trees() < 300 && g_es.best_iteration() == g_es.n_trees());
    assert!(r2_score(&y_te, &g_es.predict(x_te.as_ref()).unwrap()) > 0.85);
}

#[test]
fn gbdt_classifier_logloss_auc_and_factory() {
    let mut rng = SoRng::seed(909);
    let n_tr = 700usize;
    let n_te = 250usize;
    let p = 5usize;
    let x_tr = Mat::from_fn(n_tr, p, |_, _| rng.uniform(-2.0, 2.0).unwrap());
    let x_te = Mat::from_fn(n_te, p, |_, _| rng.uniform(-2.0, 2.0).unwrap());

    let draw_y = |x: &Mat<f64>, rng: &mut SoRng| -> Vec<f64> {
        (0..x.nrows())
            .map(|i| {
                let eta = 2.2 * x[(i, 0)] - 1.6 * x[(i, 1)] + 1.4 * x[(i, 0)] * x[(i, 1)];
                let pr = expit(eta);
                if rng.next_f64() < pr { 1.0 } else { 0.0 }
            })
            .collect()
    };
    let y_tr = draw_y(&x_tr, &mut rng);
    let y_te = draw_y(&x_te, &mut rng);

    let cfg = GbdtConfig {
        loss: GbdtLoss::LogLoss,
        n_estimators: 80,
        learning_rate: 0.08,
        max_depth: 4,
        max_leaves: 15,
        min_child_samples: 15,
        reg_lambda: 2.0,
        seed: 55,
        ..GbdtConfig::default()
    };
    let fac = LearnerSpec::HistGbdt(cfg).into_classifier().unwrap();
    let fitted = fac.fit(x_tr.as_ref(), &y_tr, None, 55).unwrap();
    let probs = fitted.predict_proba(x_te.as_ref()).unwrap();
    assert!(probs.iter().all(|&pr| pr > 0.0 && pr < 1.0));
    let auc = roc_auc(&y_te, &probs);
    assert!(auc > 0.90, "HistGbdtClassifier AUC = {auc:.4}");
}

#[test]
fn gbdt_monotone_constraints_exact_invariance() {
    let mut rng = SoRng::seed(1010);
    let n = 450usize;
    let p = 4usize;
    let x = Mat::from_fn(n, p, |_, _| rng.uniform(-2.0, 2.0).unwrap());
    // Deliberately include non-monotone wiggle + noise so unconstrained GBDT would violate monotonicity.
    let y_reg: Vec<f64> = (0..n)
        .map(|i| {
            1.5 * x[(i, 0)] + 0.8 * (3.0 * x[(i, 0)]).sin() - 1.4 * x[(i, 1)]
                + 0.7 * x[(i, 2)].powi(2)
                + 0.5 * rng.standard_normal()
        })
        .collect();
    let y_cls: Vec<f64> = y_reg
        .iter()
        .map(|&v| if rng.next_f64() < expit(v) { 1.0 } else { 0.0 })
        .collect();

    let constraints = Some(vec![1_i8, -1_i8, 0_i8, 0_i8]);
    let grid: Vec<f64> = (0..50).map(|k| -2.2 + 4.4 * (k as f64) / 49.0).collect();
    let base_points: Vec<[f64; 4]> = (0..15)
        .map(|_| {
            [
                rng.uniform(-1.5, 1.5).unwrap(),
                rng.uniform(-1.5, 1.5).unwrap(),
                rng.uniform(-1.5, 1.5).unwrap(),
                rng.uniform(-1.5, 1.5).unwrap(),
            ]
        })
        .collect();

    for loss in [
        GbdtLoss::Squared,
        GbdtLoss::Huber { delta: 1.0 },
        GbdtLoss::Quantile { tau: 0.5 },
    ] {
        let cfg = GbdtConfig {
            loss: loss.clone(),
            n_estimators: 60,
            learning_rate: 0.1,
            max_depth: 5,
            max_leaves: 20,
            min_child_samples: 10,
            monotone_constraints: constraints.clone(),
            seed: 99,
            ..GbdtConfig::default()
        };
        let model = HistGbdtRegressor::fit(x.as_ref(), &y_reg, None, &cfg).unwrap();

        for base in &base_points {
            // Sweep feature 0 (+1 increasing).
            let x_inc = Mat::from_fn(grid.len(), p, |r, j| if j == 0 { grid[r] } else { base[j] });
            let p_inc = model.predict(x_inc.as_ref()).unwrap();
            for w in p_inc.windows(2) {
                assert!(
                    w[1] >= w[0] - 1e-12,
                    "Monotone +1 violated for {loss:?}: {} -> {}",
                    w[0],
                    w[1]
                );
            }
            // Sweep feature 1 (-1 decreasing).
            let x_dec = Mat::from_fn(grid.len(), p, |r, j| if j == 1 { grid[r] } else { base[j] });
            let p_dec = model.predict(x_dec.as_ref()).unwrap();
            for w in p_dec.windows(2) {
                assert!(
                    w[1] <= w[0] + 1e-12,
                    "Monotone -1 violated for {loss:?}: {} -> {}",
                    w[0],
                    w[1]
                );
            }
        }
    }

    // Also verify monotone constraints on HistGbdtClassifier!
    let cls_cfg = GbdtConfig {
        loss: GbdtLoss::LogLoss,
        n_estimators: 50,
        max_depth: 4,
        max_leaves: 15,
        min_child_samples: 10,
        monotone_constraints: constraints,
        seed: 101,
        ..GbdtConfig::default()
    };
    let cmodel = HistGbdtClassifier::fit(x.as_ref(), &y_cls, None, &cls_cfg).unwrap();
    for base in &base_points {
        let x_inc = Mat::from_fn(grid.len(), p, |r, j| if j == 0 { grid[r] } else { base[j] });
        let p_inc = cmodel.predict_proba(x_inc.as_ref()).unwrap();
        for w in p_inc.windows(2) {
            assert!(w[1] >= w[0] - 1e-12, "Classifier monotone +1 violated");
        }
        let x_dec = Mat::from_fn(grid.len(), p, |r, j| if j == 1 { grid[r] } else { base[j] });
        let p_dec = cmodel.predict_proba(x_dec.as_ref()).unwrap();
        for w in p_dec.windows(2) {
            assert!(w[1] <= w[0] + 1e-12, "Classifier monotone -1 violated");
        }
    }
}

#[test]
fn gbdt_arborsum_adapter_scale_shift_equivariance() {
    let mut rng = SoRng::seed(2024);
    let n = 240usize;
    let p = 3usize;
    let x = Mat::from_fn(n, p, |_, _| rng.uniform(-2.0, 2.0).unwrap());
    // Dyadic targets (multiples of 2^-9 inside +-64) keep `y + 1e13` exactly representable.
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let v = 1.7 * x[(i, 0)]
                + if x[(i, 1)] > 0.0 { 1.2 } else { -1.2 }
                + 0.3 * rng.standard_normal();
            (v * 512.0).round() / 512.0
        })
        .collect();
    let losses = [
        GbdtLoss::Squared,
        GbdtLoss::Huber { delta: 0.8 },
        GbdtLoss::Quantile { tau: 0.3 },
    ];
    for loss in losses {
        let cfg = GbdtConfig {
            loss: loss.clone(),
            n_estimators: 30,
            max_depth: 4,
            max_leaves: 12,
            min_child_samples: 5,
            seed: 17,
            ..GbdtConfig::default()
        };
        let base = HistGbdtRegressor::fit(x.as_ref(), &y, None, &cfg).unwrap();
        let p_base = base.predict(x.as_ref()).unwrap();
        assert_eq!(base.n_trees(), 30);

        for scale in [1e-9_f64, 1e9_f64] {
            let y_s: Vec<f64> = y.iter().map(|&v| v * scale).collect();
            let cfg_s = GbdtConfig {
                loss: match &loss {
                    GbdtLoss::Huber { delta } => GbdtLoss::Huber {
                        delta: delta * scale,
                    },
                    other => other.clone(),
                },
                ..cfg.clone()
            };
            let m_s = HistGbdtRegressor::fit(x.as_ref(), &y_s, None, &cfg_s).unwrap();
            let p_s = m_s.predict(x.as_ref()).unwrap();
            for (fi_a, fi_b) in base
                .feature_importances()
                .iter()
                .zip(m_s.feature_importances().iter())
            {
                assert!(
                    (fi_a - fi_b).abs() <= 1e-12,
                    "{loss:?} scale {scale:e} feature importance mismatch: {fi_b} vs {fi_a}"
                );
            }
            for (i, (&a, &b)) in p_base.iter().zip(p_s.iter()).enumerate() {
                let want = a * scale;
                assert!(
                    (b - want).abs() <= 1e-11 * want.abs().max(scale * 1e-3),
                    "{loss:?} scale {scale:e} pred[{i}]: {b} vs {want}"
                );
            }
        }

        let shift = 1e13_f64;
        let y_c: Vec<f64> = y.iter().map(|&v| v + shift).collect();
        let m_c = HistGbdtRegressor::fit(x.as_ref(), &y_c, None, &cfg).unwrap();
        let p_c = m_c.predict(x.as_ref()).unwrap();
        for (fi_a, fi_b) in base
            .feature_importances()
            .iter()
            .zip(m_c.feature_importances().iter())
        {
            assert!(
                (fi_a - fi_b).abs() <= 1e-12,
                "{loss:?} +1e13 feature importance mismatch: {fi_b} vs {fi_a}"
            );
        }
        for (i, (&a, &b)) in p_base.iter().zip(p_c.iter()).enumerate() {
            // `ulp(1e13) = 2^-9`: any `f64` prediction at magnitude `1e13` must round to the
            // nearest multiple of `2^-9`, so exact IEEE-754 representation bounds `|(b - shift) - a|`
            // by `0.5 * ulp(1e13) = 2^-10` (assert within `1 ULP = 2^-9`).
            assert!(
                ((b - shift) - a).abs() <= 2.0_f64.powi(-9),
                "{loss:?} +1e13 pred[{i}]: {} vs {a}",
                b - shift
            );
            assert!(
                (b - (a + shift)).abs() <= 2.0_f64.powi(-9),
                "{loss:?} +1e13 shifted pred[{i}]: {b} vs {}",
                a + shift
            );
        }
    }
}

#[test]
fn gbdt_arborsum_adapter_edge_cases_weights_and_serde() {
    let mut rng = SoRng::seed(77);
    let n = 120usize;
    let p = 2usize;
    let x = Mat::from_fn(n, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());
    let y: Vec<f64> = (0..n)
        .map(|i| 2.0 * x[(i, 0)] - x[(i, 1)] + 0.1 * rng.standard_normal())
        .collect();
    let cfg = GbdtConfig {
        n_estimators: 15,
        min_child_samples: 3,
        seed: 5,
        ..GbdtConfig::default()
    };

    // Constant targets fit the exact constant with zero trees and zero importances.
    let y_const = vec![3.25_f64; n];
    let m_const = HistGbdtRegressor::fit(x.as_ref(), &y_const, None, &cfg).unwrap();
    assert_eq!(m_const.n_trees(), 0);
    assert!(m_const.feature_importances().iter().all(|&v| v == 0.0));
    assert!(
        m_const
            .predict(x.as_ref())
            .unwrap()
            .iter()
            .all(|&v| v == 3.25)
    );

    // `max_depth == 0` boosts root-only stumps: a constant model with `n_estimators` trees.
    let stump_cfg = GbdtConfig {
        max_depth: 0,
        ..cfg.clone()
    };
    let m_stump = HistGbdtRegressor::fit(x.as_ref(), &y, None, &stump_cfg).unwrap();
    assert_eq!(m_stump.n_trees(), 15);
    let p_stump = m_stump.predict(x.as_ref()).unwrap();
    assert!(p_stump.iter().all(|&v| v == p_stump[0]));
    assert!(m_stump.feature_importances().iter().all(|&v| v == 0.0));

    // Single observation and empty prediction batches.
    let x1 = Mat::from_fn(1, p, |_, j| j as f64);
    let m1 = HistGbdtRegressor::fit(x1.as_ref(), &[1.5], None, &cfg).unwrap();
    assert_eq!(m1.predict(x1.as_ref()).unwrap(), vec![1.5]);
    assert!(
        m1.predict(Mat::<f64>::zeros(0, p).as_ref())
            .unwrap()
            .is_empty()
    );

    // Power-of-two weight rescaling (passthrough and equilibrated regimes) is bit-exact.
    let w: Vec<f64> = (0..n).map(|i| 1.0 + (i % 4) as f64).collect();
    let m_w = HistGbdtRegressor::fit(x.as_ref(), &y, Some(&w), &cfg).unwrap();
    let p_w = m_w.predict(x.as_ref()).unwrap();
    for factor in [2.0_f64.powi(-80), 2.0_f64.powi(70)] {
        let w_s: Vec<f64> = w.iter().map(|&v| v * factor).collect();
        let cfg_s = GbdtConfig {
            min_child_weight: cfg.min_child_weight * factor,
            reg_lambda: cfg.reg_lambda * factor,
            ..cfg.clone()
        };
        let p_s = HistGbdtRegressor::fit(x.as_ref(), &y, Some(&w_s), &cfg_s)
            .unwrap()
            .predict(x.as_ref())
            .unwrap();
        for (a, b) in p_w.iter().zip(p_s.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "weight factor {factor:e}");
        }
    }
    let zero_w = vec![0.0_f64; n];
    assert!(matches!(
        HistGbdtRegressor::fit(x.as_ref(), &y, Some(&zero_w), &cfg),
        Err(SoError::InvalidInput(_))
    ));

    // Thread-count invariance: fitting inside a 1-thread Rayon worker is bit-identical.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let p_nested = pool.install(|| {
        HistGbdtRegressor::fit(x.as_ref(), &y, Some(&w), &cfg)
            .unwrap()
            .predict(x.as_ref())
            .unwrap()
    });
    for (a, b) in p_w.iter().zip(p_nested.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Classifier with stratified early stopping: serde roundtrip is bit-exact.
    let y_cls: Vec<f64> = (0..n)
        .map(|i| {
            if x[(i, 0)] + 0.3 * x[(i, 1)] > 0.0 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let cls_cfg = GbdtConfig {
        loss: GbdtLoss::LogLoss,
        n_estimators: 200,
        learning_rate: 0.3,
        min_child_samples: 3,
        early_stopping_rounds: Some(5),
        validation_fraction: 0.25,
        seed: 9,
        ..GbdtConfig::default()
    };
    let cls = HistGbdtClassifier::fit(x.as_ref(), &y_cls, None, &cls_cfg).unwrap();
    assert!(cls.n_trees() < 200 && cls.n_trees() == cls.best_iteration());
    let probs = cls.predict_proba(x.as_ref()).unwrap();
    assert!(probs.iter().all(|&v| (1e-12..=1.0 - 1e-12).contains(&v)));
    let json = serde_json::to_string(&cls).unwrap();
    let back: HistGbdtClassifier = serde_json::from_str(&json).unwrap();
    assert_eq!(back, cls);
    for (a, b) in probs
        .iter()
        .zip(back.predict_proba(x.as_ref()).unwrap().iter())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(serde_json::from_str::<HistGbdtClassifier>(&json.replacen("[", "[0,", 1)).is_err());
}

#[test]
fn gbdt_arborsum_adapter_extreme_scale_weights_and_zero_weight_early_stopping() {
    // Near-f64::MAX opposite-sign targets: denormalization must stay finite and scale-equivariant.
    let x6 = Mat::from_fn(6, 2, |i, j| if j == 0 { (i / 3) as f64 } else { i as f64 });
    let y_unit = [-1.5_f64, -1.5, -1.5, 1.5, 1.5, 1.5];
    let y_huge = [-1.5e308_f64, -1.5e308, -1.5e308, 1.5e308, 1.5e308, 1.5e308];
    let cfg6 = GbdtConfig {
        n_estimators: 20,
        min_child_samples: 1,
        seed: 11,
        ..GbdtConfig::default()
    };
    let m_unit = HistGbdtRegressor::fit(x6.as_ref(), &y_unit, None, &cfg6).unwrap();
    let m_huge = HistGbdtRegressor::fit(x6.as_ref(), &y_huge, None, &cfg6).unwrap();
    let p_unit = m_unit.predict(x6.as_ref()).unwrap();
    let p_huge = m_huge.predict(x6.as_ref()).unwrap();
    assert!(p_huge.iter().all(|v| v.is_finite()));
    for (i, (&pu, &ph)) in p_unit.iter().zip(p_huge.iter()).enumerate() {
        let want = pu * 1.0e308;
        assert!(
            (ph - want).abs() <= 1e-12 * want.abs(),
            "near-f64::MAX pred[{i}]: {ph:e} vs {want:e}"
        );
    }
    let huber_huge = GbdtConfig {
        loss: GbdtLoss::Huber { delta: 1.0e308 },
        ..cfg6.clone()
    };
    let p_huber = HistGbdtRegressor::fit(x6.as_ref(), &y_huge, None, &huber_huge)
        .unwrap()
        .predict(x6.as_ref())
        .unwrap();
    assert!(p_huber.iter().all(|v| v.is_finite()) && p_huber[0] < 0.0 && p_huber[3] > 0.0);

    // Subnormal targets must not underflow/collapse under target normalization.
    let u = f64::from_bits(1);
    for y_sub in [
        [0.0, 0.0, 0.0, u, u, u],
        [3.0 * u, 3.0 * u, 3.0 * u, 4.0 * u, 4.0 * u, 4.0 * u],
    ] {
        let m_sub = HistGbdtRegressor::fit(x6.as_ref(), &y_sub, None, &cfg6).unwrap();
        assert!(
            m_sub.n_trees() > 0,
            "subnormal targets falsely collapsed to 0 trees"
        );
        assert!(m_sub.feature_importances()[0] > 0.5);
        let p_sub = m_sub.predict(x6.as_ref()).unwrap();
        assert!(p_sub.iter().all(|v| v.is_finite()));
        assert!(p_sub[0] < p_sub[3], "subnormal separation lost: {p_sub:?}");
    }

    // Zero-weight and f32-underflowed-weight rows must never break early stopping across seeds.
    let x12 = Mat::from_fn(12, 2, |i, j| if j == 0 { i as f64 } else { (i % 3) as f64 });
    let y12: Vec<f64> = (0..12).map(|i| (i as f64) * 1.5 - 3.0).collect();
    let w12: Vec<f64> = (0..12).map(|i| if i < 9 { 1.0 } else { 0.0 }).collect();
    for seed in 0..30_u64 {
        let es_cfg = GbdtConfig {
            n_estimators: 20,
            min_child_samples: 1,
            early_stopping_rounds: Some(3),
            validation_fraction: 0.1,
            seed,
            ..GbdtConfig::default()
        };
        let m = HistGbdtRegressor::fit(x12.as_ref(), &y12, Some(&w12), &es_cfg).unwrap();
        assert!(
            m.predict(x12.as_ref())
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
    }
    let x15 = Mat::from_fn(15, 2, |i, j| if j == 0 { i as f64 } else { (i % 4) as f64 });
    let y15: Vec<f64> = (0..15).map(|i| (i as f64) * 0.8 + 1.0).collect();
    let mut w15 = vec![1.0_f64; 12];
    w15.extend_from_slice(&[0.0, 0.0, 0.0]);
    for seed in 0..30_u64 {
        let es_cfg = GbdtConfig {
            n_estimators: 20,
            min_child_samples: 1,
            early_stopping_rounds: Some(3),
            validation_fraction: 0.1,
            seed,
            ..GbdtConfig::default()
        };
        let m_full = HistGbdtRegressor::fit(x15.as_ref(), &y15, Some(&w15), &es_cfg).unwrap();
        let m_active = HistGbdtRegressor::fit(
            x15.as_ref().subrows(0, 12).expect("rows"),
            &y15[..12],
            Some(&w15[..12]),
            &es_cfg,
        )
        .unwrap();
        assert_eq!(
            m_full.predict(x15.as_ref()).unwrap(),
            m_active.predict(x15.as_ref()).unwrap(),
            "inactive rows affected early-stopping fit on seed {seed}"
        );
    }

    // Native f64 precision: tiny positive weights (e.g. 1e-46 alongside 1.0, or subnormal 5e-324)
    // are active observations and MUST NOT be silently dropped as f32 underflow.
    let cfg6_unreg = GbdtConfig {
        min_child_weight: 0.0,
        reg_lambda: 0.0,
        ..cfg6.clone()
    };
    let w_mixed_tiny = [1.0, 1.0, 1.0, 1e-46, 1e-46, 1e-46];
    let p_mixed_tiny =
        HistGbdtRegressor::fit(x6.as_ref(), &y_unit, Some(&w_mixed_tiny), &cfg6_unreg)
            .unwrap()
            .predict(x6.as_ref())
            .unwrap();
    assert!(
        p_mixed_tiny.iter().all(|v| v.is_finite())
            && p_mixed_tiny[0] < 0.0
            && p_mixed_tiny[3] > 0.0,
        "1e-46 positive weights were dropped alongside 1.0: {p_mixed_tiny:?}"
    );
    let w_sub_all = [u; 6];
    let p_sub_w = HistGbdtRegressor::fit(x6.as_ref(), &y_unit, Some(&w_sub_all), &cfg6_unreg)
        .unwrap()
        .predict(x6.as_ref())
        .unwrap();
    assert!(
        p_sub_w.iter().all(|v| v.is_finite()) && p_sub_w[0] < 0.0 && p_sub_w[3] > 0.0,
        "subnormal positive weights failed to split: {p_sub_w:?}"
    );

    // Extreme observation weights (1e307 and subnormal 5e-324): median/weight equilibration parity.
    let x20 = Mat::from_fn(20, 2, |i, j| if j == 0 { i as f64 } else { (i % 5) as f64 });
    let y20: Vec<f64> = (1..=20).map(|i| (i * i) as f64).collect();
    let cfg20 = GbdtConfig {
        n_estimators: 25,
        min_child_samples: 2,
        min_child_weight: 0.0,
        reg_lambda: 0.0,
        seed: 7,
        ..GbdtConfig::default()
    };
    let w_one = vec![1.0_f64; 20];
    let p_one = HistGbdtRegressor::fit(x20.as_ref(), &y20, Some(&w_one), &cfg20)
        .unwrap()
        .predict(x20.as_ref())
        .unwrap();
    for extreme_w in [1.0e307_f64, u] {
        let w_ext = vec![extreme_w; 20];
        let p_ext = HistGbdtRegressor::fit(x20.as_ref(), &y20, Some(&w_ext), &cfg20)
            .unwrap()
            .predict(x20.as_ref())
            .unwrap();
        for (i, (&a, &b)) in p_one.iter().zip(p_ext.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-12,
                "uniform weight {extreme_w:e} pred[{i}]: {b} vs {a}"
            );
        }
    }

    // Hyperparameter scaling near sqrt(f64::MAX): min_split_gain must never become NaN -> 0.0.
    let y_blk = [-1.0_f64, -1.0, -1.0, 1.0, 1.0, 1.0];
    let blk_cfg = GbdtConfig {
        n_estimators: 10,
        min_child_samples: 1,
        min_split_gain: 2.5,
        seed: 3,
        ..GbdtConfig::default()
    };
    let m_blk = HistGbdtRegressor::fit(x6.as_ref(), &y_blk, None, &blk_cfg).unwrap();
    assert!(m_blk.feature_importances().iter().all(|&v| v == 0.0));
    let c = 0.75e154_f64;
    let y_blk_scaled: Vec<f64> = y_blk.iter().map(|&v| v * c).collect();
    let blk_cfg_scaled = GbdtConfig {
        min_split_gain: 2.5 * c * c,
        ..blk_cfg
    };
    let m_blk_scaled =
        HistGbdtRegressor::fit(x6.as_ref(), &y_blk_scaled, None, &blk_cfg_scaled).unwrap();
    assert!(
        m_blk_scaled.feature_importances().iter().all(|&v| v == 0.0),
        "scaled min_split_gain silently dropped to 0: {:?}",
        m_blk_scaled.feature_importances()
    );
    let p_blk_scaled = m_blk_scaled.predict(x6.as_ref()).unwrap();
    assert!(p_blk_scaled.iter().all(|&v| v == p_blk_scaled[0]));
}

#[test]
fn error_handling_and_serde_roundtrip() {
    let x_bad = Mat::from_fn(10, 2, |i, j| if i == 3 && j == 1 { f64::NAN } else { 1.0 });
    let y = vec![1.0; 10];
    assert!(matches!(
        DecisionTreeRegressor::fit(x_bad.as_ref(), &y, None, &TreeConfig::default(), 1),
        Err(SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        HistGbdtRegressor::fit(x_bad.as_ref(), &y, None, &GbdtConfig::default()),
        Err(SoError::NonFiniteInput { .. })
    ));

    let x_ok = Mat::from_fn(20, 2, |i, j| (i as f64) * 0.1 + (j as f64));
    let y_ok: Vec<f64> = (0..20).map(|i| (i as f64) * 0.25).collect();
    let neg_w = vec![-1.0; 20];
    assert!(matches!(
        RandomForestRegressor::fit(x_ok.as_ref(), &y_ok, Some(&neg_w), &ForestConfig::default()),
        Err(SoError::InvalidInput(_))
    ));

    // Serde JSON roundtrip preserves bit-identical predictions!
    let gbdt_cfg = GbdtConfig {
        n_estimators: 10,
        min_child_samples: 3,
        ..GbdtConfig::default()
    };
    let gbdt = HistGbdtRegressor::fit(x_ok.as_ref(), &y_ok, None, &gbdt_cfg).unwrap();
    let json = serde_json::to_string(&gbdt).unwrap();
    let parsed: HistGbdtRegressor = serde_json::from_str(&json).unwrap();
    let p_orig = gbdt.predict(x_ok.as_ref()).unwrap();
    let p_back = parsed.predict(x_ok.as_ref()).unwrap();
    for (a, b) in p_orig.iter().zip(p_back.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let spec = LearnerSpec::honest_forest(50);
    let spec_json = serde_json::to_string(&spec).unwrap();
    let _spec_back: LearnerSpec = serde_json::from_str(&spec_json).unwrap();
}

#[test]
fn grf_causal_forest_with_custom_gbdt_nuisance_factory() {
    let mut rng = SoRng::seed(1212);
    let n = 600usize;
    let p = 4usize;
    let x = Mat::from_fn(n, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        let m0 = (std::f64::consts::PI * x[(i, 2)]).sin();
        let e = expit(0.7 * x[(i, 2)]);
        let wi = if rng.next_f64() < e { 1.0 } else { 0.0 };
        let tau = if x[(i, 0)] > 0.0 { 2.0 } else { 0.0 };
        y.push(m0 + tau * (wi - e) + 0.35 * rng.standard_normal());
        w.push(wi);
    }

    let gbdt_nuisance = LearnerSpec::HistGbdt(GbdtConfig {
        n_estimators: 40,
        max_depth: 4,
        max_leaves: 12,
        min_child_samples: 10,
        ..GbdtConfig::default()
    })
    .into_regressor()
    .unwrap();
    let grf_cfg = GrfConfig {
        n_trees: 120,
        min_node_size: 8,
        num_groups: 30,
        seed: 314,
        ..GrfConfig::default()
    };
    let cf = GrfCausalForest::fit_with_nuisance(
        x.as_ref(),
        &y,
        &w,
        gbdt_nuisance.as_ref(),
        gbdt_nuisance.as_ref(),
        3,
        &grf_cfg,
    )
    .unwrap();

    let x_te = Mat::from_fn(40, p, |i, j| {
        if j == 0 {
            if i < 20 { -0.6 } else { 0.6 }
        } else {
            0.0
        }
    });
    let preds = cf.predict(x_te.as_ref()).unwrap();
    let avg_low = preds[..20].iter().sum::<f64>() / 20.0;
    let avg_hi = preds[20..].iter().sum::<f64>() / 20.0;
    assert!(
        avg_low < 0.5 && avg_hi > 1.4,
        "Custom GBDT nuisance CausalForest failed to separate regimes: low={avg_low:.3}, hi={avg_hi:.3}"
    );
}

#[test]
fn weighted_tree_and_gbdt_match_replicated_observations() {
    let mut rng = SoRng::seed(1313);
    let n = 60usize;
    let p = 3usize;
    let x = Mat::from_fn(n, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());
    let y: Vec<f64> = (0..n)
        .map(|i| 2.0 * x[(i, 0)] - x[(i, 1)] + 0.2 * rng.standard_normal())
        .collect();
    let mults: Vec<usize> = (0..n).map(|i| if i % 3 == 0 { 3 } else { 1 }).collect();
    let weights: Vec<f64> = mults.iter().map(|&m| m as f64).collect();

    // Expand dataset by exact integer multiplicities.
    let total_rows: usize = mults.iter().sum();
    let mut rep_rows = Vec::with_capacity(total_rows);
    for (i, &m) in mults.iter().enumerate() {
        for _ in 0..m {
            rep_rows.push(i);
        }
    }
    let x_rep = Mat::from_fn(total_rows, p, |r, j| x[(rep_rows[r], j)]);
    let y_rep: Vec<f64> = rep_rows.iter().map(|&i| y[i]).collect();

    // CART regression tree with min_samples_leaf=1 matches replicated observations identically.
    let tcfg = TreeConfig {
        max_depth: 4,
        min_samples_split: 2,
        min_samples_leaf: 1,
        ..TreeConfig::default()
    };
    let t_w = DecisionTreeRegressor::fit(x.as_ref(), &y, Some(&weights), &tcfg, 42).unwrap();
    let t_r = DecisionTreeRegressor::fit(x_rep.as_ref(), &y_rep, None, &tcfg, 42).unwrap();
    let pw = t_w.predict(x.as_ref()).unwrap();
    let pr = t_r.predict(x.as_ref()).unwrap();
    for (a, b) in pw.iter().zip(pr.iter()) {
        assert!((a - b).abs() < 1e-11, "weighted tree mismatch: {a} vs {b}");
    }

    // Weighted GBDT matches replicated observations to native `f64` precision (`<= 1e-11`)
    // when min_child_samples=1 and exact unique edges.
    let gcfg = GbdtConfig {
        n_estimators: 12,
        max_depth: 3,
        max_leaves: 8,
        min_child_samples: 1,
        min_child_weight: 0.0,
        max_bins: 255,
        reg_lambda: 1.0,
        ..GbdtConfig::default()
    };
    let g_w = HistGbdtRegressor::fit(x.as_ref(), &y, Some(&weights), &gcfg).unwrap();
    let g_r = HistGbdtRegressor::fit(x_rep.as_ref(), &y_rep, None, &gcfg).unwrap();
    let gpw = g_w.predict(x.as_ref()).unwrap();
    let gpr = g_r.predict(x.as_ref()).unwrap();
    for (a, b) in gpw.iter().zip(gpr.iter()) {
        assert!(
            (a - b).abs() <= 1e-11 * a.abs().max(1.0),
            "weighted GBDT mismatch: {a} vs {b}"
        );
    }
    let fi_w = g_w.feature_importances();
    let fi_r = g_r.feature_importances();
    for (a, b) in fi_w.iter().zip(fi_r.iter()) {
        assert!(
            (a - b).abs() <= 1e-11,
            "weighted GBDT importance mismatch: {a} vs {b}"
        );
    }
}

#[test]
fn learner_spec_dispatches_all_builtin_factories_and_predict_class() {
    let mut rng = SoRng::seed(1414);
    let n = 120usize;
    let p = 3usize;
    let x = Mat::from_fn(n, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());
    let y_reg: Vec<f64> = (0..n)
        .map(|i| 1.5 * x[(i, 0)] - 0.8 * x[(i, 1)] + 0.1 * rng.standard_normal())
        .collect();
    let y_cls: Vec<f64> = (0..n)
        .map(|i| {
            if x[(i, 0)] - 0.5 * x[(i, 1)] > 0.0 {
                1.0
            } else {
                0.0
            }
        })
        .collect();

    for spec in [
        LearnerSpec::ridge_cv(),
        LearnerSpec::lasso_cv(),
        LearnerSpec::decision_tree(5),
        LearnerSpec::random_forest(25),
        LearnerSpec::honest_forest(25),
        LearnerSpec::hist_gbdt(20),
    ] {
        let fac = spec.into_regressor().unwrap();
        let pred = fac.fit(x.as_ref(), &y_reg, None, 10).unwrap();
        let out = pred.predict(x.as_ref()).unwrap();
        assert_eq!(out.len(), n);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    for spec in [
        LearnerSpec::penalized_logit(0.0),
        LearnerSpec::decision_tree(5),
        LearnerSpec::random_forest(25),
        LearnerSpec::honest_forest(25),
        LearnerSpec::hist_gbdt(20),
    ] {
        let fac = spec.into_classifier().unwrap();
        let pred = fac.fit(x.as_ref(), &y_cls, None, 10).unwrap();
        let classes = pred.predict_class(x.as_ref(), 0.5).unwrap();
        let acc = classes
            .iter()
            .zip(y_cls.iter())
            .filter(|&(&c, &y)| f64::from(c) == y)
            .count() as f64
            / (n as f64);
        assert!(acc > 0.80, "Factory classifier accuracy too low: {acc:.3}");
        assert!(matches!(
            pred.predict_class(x.as_ref(), 1.5),
            Err(SoError::InvalidInput(_))
        ));
    }
}

#[test]
fn grf_i2_zero_leakage_invariance_regression_and_causal() {
    let mut rng = SoRng::seed(202607);
    let n = 160usize;
    let p = 4usize;
    let x = Mat::from_fn(n, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());
    let y_reg: Vec<f64> = (0..n)
        .map(|i| 2.0 * x[(i, 0)] - 1.5 * x[(i, 1)] + 0.3 * rng.standard_normal())
        .collect();
    let w_tilde: Vec<f64> = (0..n)
        .map(|_| if rng.next_f64() < 0.5 { 0.5 } else { -0.5 })
        .collect();
    let y_tilde: Vec<f64> = (0..n)
        .map(|i| {
            let tau = if x[(i, 0)] > 0.0 { 2.5 } else { -1.0 };
            tau * w_tilde[i] + 0.25 * rng.standard_normal()
        })
        .collect();

    for seed in [11_u64, 37, 91] {
        let cfg = GrfConfig {
            n_trees: 1,
            sample_fraction: 1.0,
            honesty: true,
            honesty_fraction: 0.5,
            min_node_size: 5,
            max_depth: 8,
            mtry: Some(p),
            alpha_imbalance: 0.05,
            num_groups: 1,
            seed,
        };
        let crate::grf::GrfSampleSplits {
            group_sizes: _,
            struct_sets,
            est_sets,
        } = crate::grf::draw_grf_sample_splits(n, &cfg).unwrap();
        let i1 = &struct_sets[0];
        let i2 = &est_sets[0];
        assert!(!i1.is_empty() && !i2.is_empty());
        for &r in i2 {
            assert!(!i1.contains(&r), "I1 and I2 must be disjoint");
        }

        // 1. GRF Regression: arbitrarily mutate Y_{I2}; split features, thresholds, and pruned
        //    topology must remain bit-identical while predictions change.
        let mut y_reg_mut = y_reg.clone();
        for &r in i2 {
            y_reg_mut[r as usize] += 1.0e5 * (((r % 3) as f64) - 1.0) + 777.0;
        }
        let reg_orig = GrfRegressionForest::fit(x.as_ref(), &y_reg, &cfg).unwrap();
        let reg_mut = GrfRegressionForest::fit(x.as_ref(), &y_reg_mut, &cfg).unwrap();

        let nodes_orig = reg_orig.debug_ensemble().flat_trees().unwrap()[0].nodes();
        let nodes_mut = reg_mut.debug_ensemble().flat_trees().unwrap()[0].nodes();
        assert_eq!(nodes_orig.len(), nodes_mut.len());
        assert!(nodes_orig.len() > 1, "tree must have non-trivial splits");
        for (a, b) in nodes_orig.iter().zip(nodes_mut.iter()) {
            assert_eq!(a.is_leaf(), b.is_leaf());
            assert_eq!(a.depth, b.depth);
            if !a.is_leaf() {
                assert_eq!(a.feature, b.feature);
                assert_eq!(a.threshold().to_bits(), b.threshold().to_bits());
                assert_eq!(a.left_child, b.left_child);
                assert_eq!(a.right_child(), b.right_child());
            }
        }
        assert_eq!(
            reg_orig.variable_importances(),
            reg_mut.variable_importances()
        );
        let p_orig = reg_orig.predict(x.as_ref()).unwrap();
        let p_mut = reg_mut.predict(x.as_ref()).unwrap();
        assert!(
            p_orig
                .iter()
                .zip(p_mut.iter())
                .any(|(&a, &b)| (a - b).abs() > 10.0),
            "mutating Y_I2 must affect honest leaf estimates"
        );

        // 2. GRF Causal: arbitrarily mutate Y_{I2} and W_{I2}; split features, thresholds, and
        //    pruned topology must remain bit-identical while CATE estimates change.
        let mut y_tilde_mut = y_tilde.clone();
        for &r in i2 {
            y_tilde_mut[r as usize] += 5.0e4 * w_tilde[r as usize] + 123.0;
        }
        let cf_orig =
            GrfCausalForest::fit_orthogonalized(x.as_ref(), &y_tilde, &w_tilde, &cfg).unwrap();
        let cf_mut =
            GrfCausalForest::fit_orthogonalized(x.as_ref(), &y_tilde_mut, &w_tilde, &cfg).unwrap();

        let cn_orig = cf_orig.debug_ensemble().flat_trees().unwrap()[0].nodes();
        let cn_mut = cf_mut.debug_ensemble().flat_trees().unwrap()[0].nodes();
        assert_eq!(cn_orig.len(), cn_mut.len());
        assert!(
            cn_orig.len() > 1,
            "causal tree must have non-trivial splits"
        );
        for (a, b) in cn_orig.iter().zip(cn_mut.iter()) {
            assert_eq!(a.is_leaf(), b.is_leaf());
            assert_eq!(a.depth, b.depth);
            if !a.is_leaf() {
                assert_eq!(a.feature, b.feature);
                assert_eq!(a.threshold().to_bits(), b.threshold().to_bits());
                assert_eq!(a.left_child, b.left_child);
                assert_eq!(a.right_child(), b.right_child());
            }
        }
        let cp_orig = cf_orig.predict(x.as_ref()).unwrap();
        let cp_mut = cf_mut.predict(x.as_ref()).unwrap();
        assert!(
            cp_orig
                .iter()
                .zip(cp_mut.iter())
                .any(|(&a, &b)| (a - b).abs() > 10.0),
            "mutating Y_I2 must affect honest causal leaf estimates"
        );
    }
}

#[test]
fn cart_and_rf_dyadic_scale_shift_extreme_weights_and_oob_nan() {
    let mut rng = SoRng::seed(9911);
    let n = 120usize;
    let p = 3usize;
    let x = Mat::from_fn(n, p, |_, _| rng.uniform(-2.0, 2.0).unwrap());
    // Dyadic targets keep `y + 1e13` and `y * 2^k` exact.
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let v = 1.5 * x[(i, 0)] - x[(i, 1)] + 0.2 * rng.standard_normal();
            (v * 256.0).round() / 256.0
        })
        .collect();
    let w: Vec<f64> = (0..n).map(|i| 1.0 + ((i % 3) as f64)).collect();

    let tcfg = TreeConfig {
        max_depth: 5,
        min_samples_split: 4,
        min_samples_leaf: 2,
        ..TreeConfig::default()
    };
    let rf_cfg = ForestConfig {
        n_trees: 25,
        max_depth: 6,
        min_samples_leaf: 2,
        seed: 77,
        ..ForestConfig::default()
    };

    // 1. Dyadic power-of-two target & weight scaling -> 0 ULP bit-exact equivariance.
    let t_base = DecisionTreeRegressor::fit(x.as_ref(), &y, Some(&w), &tcfg, 42).unwrap();
    let tp_base = t_base.predict(x.as_ref()).unwrap();
    let rf_base = RandomForestRegressor::fit(x.as_ref(), &y, Some(&w), &rf_cfg).unwrap();
    let rfp_base = rf_base.predict(x.as_ref()).unwrap();

    for exp in [-40_i32, 40_i32] {
        let s = 2.0_f64.powi(exp);
        let y_s: Vec<f64> = y.iter().map(|&v| v * s).collect();
        let w_s: Vec<f64> = w.iter().map(|&v| v * s).collect();

        let tp_s = DecisionTreeRegressor::fit(x.as_ref(), &y_s, Some(&w_s), &tcfg, 42)
            .unwrap()
            .predict(x.as_ref())
            .unwrap();
        for (&a, &b) in tp_base.iter().zip(tp_s.iter()) {
            assert_eq!((a * s).to_bits(), b.to_bits(), "CART pow2 exp={exp}");
        }

        let rfp_s = RandomForestRegressor::fit(x.as_ref(), &y_s, Some(&w_s), &rf_cfg)
            .unwrap()
            .predict(x.as_ref())
            .unwrap();
        for (&a, &b) in rfp_base.iter().zip(rfp_s.iter()) {
            assert_eq!((a * s).to_bits(), b.to_bits(), "RF pow2 exp={exp}");
        }
    }

    // 2. +1e13 shift equivariance for CART & RF (`ulp(1e13) = 2^-9`).
    let shift = 1e13_f64;
    let y_shift: Vec<f64> = y.iter().map(|&v| v + shift).collect();
    let tp_shift = DecisionTreeRegressor::fit(x.as_ref(), &y_shift, Some(&w), &tcfg, 42)
        .unwrap()
        .predict(x.as_ref())
        .unwrap();
    for (&a, &b) in tp_base.iter().zip(tp_shift.iter()) {
        assert!(
            ((b - shift) - a).abs() <= 2.0_f64.powi(-9),
            "CART +1e13: {} vs {a}",
            b - shift
        );
        assert!(
            (b - (a + shift)).abs() <= 2.0_f64.powi(-9),
            "CART +1e13 shifted: {b} vs {}",
            a + shift
        );
    }
    let rfp_shift = RandomForestRegressor::fit(x.as_ref(), &y_shift, Some(&w), &rf_cfg)
        .unwrap()
        .predict(x.as_ref())
        .unwrap();
    for (&a, &b) in rfp_base.iter().zip(rfp_shift.iter()) {
        assert!(
            ((b - shift) - a).abs() <= 2.0_f64.powi(-9),
            "RF +1e13: {} vs {a}",
            b - shift
        );
        assert!(
            (b - (a + shift)).abs() <= 2.0_f64.powi(-9),
            "RF +1e13 shifted: {b} vs {}",
            a + shift
        );
    }

    // 3. Extreme targets (±1.5e308 and subnormal 5e-324) and extreme weights (1e307 and 5e-324).
    let x6 = Mat::from_fn(6, 2, |i, j| if j == 0 { (i / 3) as f64 } else { i as f64 });
    let y_huge = [-1.5e308_f64, -1.5e308, -1.5e308, 1.5e308, 1.5e308, 1.5e308];
    let u = f64::from_bits(1);
    let y_sub = [0.0, 0.0, 0.0, u, u, u];
    let tcfg6 = TreeConfig {
        max_depth: 3,
        min_samples_split: 2,
        min_samples_leaf: 1,
        ..TreeConfig::default()
    };
    let rf_cfg6 = ForestConfig {
        n_trees: 15,
        max_depth: 3,
        min_samples_leaf: 1,
        seed: 13,
        ..ForestConfig::default()
    };
    for extreme_w in [1.0e307_f64, u] {
        let w_ext = vec![extreme_w; 6];
        let pt_huge = DecisionTreeRegressor::fit(x6.as_ref(), &y_huge, Some(&w_ext), &tcfg6, 5)
            .unwrap()
            .predict(x6.as_ref())
            .unwrap();
        assert!(pt_huge.iter().all(|v| v.is_finite()) && pt_huge[0] < 0.0 && pt_huge[3] > 0.0);

        let pt_sub = DecisionTreeRegressor::fit(x6.as_ref(), &y_sub, Some(&w_ext), &tcfg6, 5)
            .unwrap()
            .predict(x6.as_ref())
            .unwrap();
        assert!(pt_sub.iter().all(|v| v.is_finite()) && pt_sub[0] < pt_sub[3]);

        let prf_huge = RandomForestRegressor::fit(x6.as_ref(), &y_huge, Some(&w_ext), &rf_cfg6)
            .unwrap()
            .predict(x6.as_ref())
            .unwrap();
        assert!(prf_huge.iter().all(|v| v.is_finite()) && prf_huge[0] < 0.0 && prf_huge[3] > 0.0);

        let prf_sub = RandomForestRegressor::fit(x6.as_ref(), &y_sub, Some(&w_ext), &rf_cfg6)
            .unwrap()
            .predict(x6.as_ref())
            .unwrap();
        assert!(prf_sub.iter().all(|v| v.is_finite()) && prf_sub[0] < prf_sub[3]);
    }

    // 4. `!bootstrap && sample_fraction == 1.0 && honesty` -> OOB predictions must all be NaN.
    let full_honest_cfg = ForestConfig {
        n_trees: 20,
        max_depth: 5,
        min_samples_leaf: 2,
        sample_fraction: 1.0,
        honesty: true,
        honesty_fraction: 0.5,
        seed: 29,
        ..ForestConfig::default()
    };
    let rfr_honest = RandomForestRegressor::fit(x.as_ref(), &y, None, &full_honest_cfg).unwrap();
    assert_eq!(rfr_honest.oob_predictions().len(), n);
    assert!(rfr_honest.oob_predictions().iter().all(|v| v.is_nan()));

    let y_cls: Vec<f64> = y.iter().map(|&v| if v > 0.0 { 1.0 } else { 0.0 }).collect();
    let rfc_honest =
        RandomForestClassifier::fit(x.as_ref(), &y_cls, None, &full_honest_cfg).unwrap();
    assert_eq!(rfc_honest.oob_predictions().len(), n);
    assert!(rfc_honest.oob_predictions().iter().all(|v| v.is_nan()));
}

#[test]
fn serde_roundtrip_0_ulp_and_tampered_csr_membership_rejection() {
    let mut rng = SoRng::seed(5512);
    let n = 64usize;
    let p = 3usize;
    let x = Mat::from_fn(n, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());
    let y: Vec<f64> = (0..n)
        .map(|i| 2.0 * x[(i, 0)] - x[(i, 1)] + 0.1 * rng.standard_normal())
        .collect();
    let y_cls: Vec<f64> = y.iter().map(|&v| if v > 0.0 { 1.0 } else { 0.0 }).collect();

    // 1. 0-ULP serde roundtrip for CART, RF, GRF.
    let dt = DecisionTreeRegressor::fit(x.as_ref(), &y, None, &TreeConfig::default(), 7).unwrap();
    let dt_json = serde_json::to_string(&dt).unwrap();
    let dt_back: DecisionTreeRegressor = serde_json::from_str(&dt_json).unwrap();
    for (a, b) in dt
        .predict(x.as_ref())
        .unwrap()
        .iter()
        .zip(dt_back.predict(x.as_ref()).unwrap().iter())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let dtc = DecisionTreeClassifier::fit(
        x.as_ref(),
        &y_cls,
        None,
        &TreeConfig {
            criterion: TreeCriterion::Entropy,
            ..TreeConfig::default()
        },
        7,
    )
    .unwrap();
    let dtc_back: DecisionTreeClassifier =
        serde_json::from_str(&serde_json::to_string(&dtc).unwrap()).unwrap();
    for (a, b) in dtc
        .predict_proba(x.as_ref())
        .unwrap()
        .iter()
        .zip(dtc_back.predict_proba(x.as_ref()).unwrap().iter())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let rf_cfg = ForestConfig {
        n_trees: 16,
        max_depth: 5,
        min_samples_leaf: 2,
        seed: 19,
        ..ForestConfig::default()
    };
    let rf = RandomForestRegressor::fit(x.as_ref(), &y, None, &rf_cfg).unwrap();
    let rf_json = serde_json::to_string(&rf).unwrap();
    let rf_back: RandomForestRegressor = serde_json::from_str(&rf_json).unwrap();
    for (a, b) in rf
        .predict(x.as_ref())
        .unwrap()
        .iter()
        .zip(rf_back.predict(x.as_ref()).unwrap().iter())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(
        rf.forest_weights(x.as_ref()).unwrap(),
        rf_back.forest_weights(x.as_ref()).unwrap()
    );

    let rfc = RandomForestClassifier::fit(x.as_ref(), &y_cls, None, &rf_cfg).unwrap();
    let rfc_back: RandomForestClassifier =
        serde_json::from_str(&serde_json::to_string(&rfc).unwrap()).unwrap();
    for (a, b) in rfc
        .predict_proba(x.as_ref())
        .unwrap()
        .iter()
        .zip(rfc_back.predict_proba(x.as_ref()).unwrap().iter())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let grf_cfg = GrfConfig {
        n_trees: 16,
        min_node_size: 4,
        num_groups: 4,
        seed: 23,
        ..GrfConfig::default()
    };
    let grf = GrfRegressionForest::fit(x.as_ref(), &y, &grf_cfg).unwrap();
    let grf_json = serde_json::to_string(&grf).unwrap();
    let grf_back: GrfRegressionForest = serde_json::from_str(&grf_json).unwrap();
    for (a, b) in grf
        .predict(x.as_ref())
        .unwrap()
        .iter()
        .zip(grf_back.predict(x.as_ref()).unwrap().iter())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // 2. Corrupt `.arbor` CRC-32 rejected cleanly.
    let mut bad_crc: serde_json::Value = serde_json::from_str(&rf_json).unwrap();
    if let Some(arr) = bad_crc["ensemble"].as_array_mut() {
        let last = arr.len() - 1;
        let flipped = (arr[last].as_u64().unwrap() ^ 0xff) & 0xff;
        arr[last] = serde_json::json!(flipped);
    }
    assert!(serde_json::from_value::<RandomForestRegressor>(bad_crc).is_err());

    // 3. Tampered `CsrLeafMembership` invariants rejected cleanly (zero panics).
    // (a) Out-of-bounds train_indices
    let mut bad_oob: serde_json::Value = serde_json::from_str(&rf_json).unwrap();
    bad_oob["leaf_membership"]["train_indices"][0] = serde_json::json!(n as u64);
    assert!(serde_json::from_value::<RandomForestRegressor>(bad_oob).is_err());

    // (b) Unsorted / duplicate train_indices inside a multi-entry leaf
    let mut bad_unsorted: serde_json::Value = serde_json::from_str(&rf_json).unwrap();
    let indptr = bad_unsorted["leaf_membership"]["leaf_indptr"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect::<Vec<_>>();
    let multi_leaf = indptr
        .windows(2)
        .position(|w| w[1] - w[0] >= 2)
        .expect("at least one leaf with >= 2 members");
    let s = indptr[multi_leaf];
    let first_idx = bad_unsorted["leaf_membership"]["train_indices"][s].clone();
    bad_unsorted["leaf_membership"]["train_indices"][s + 1] = first_idx;
    assert!(serde_json::from_value::<RandomForestRegressor>(bad_unsorted).is_err());

    // (c) leaf_weights not summing to 1.0
    let mut bad_sum: serde_json::Value = serde_json::from_str(&rf_json).unwrap();
    let orig_w = bad_sum["leaf_membership"]["leaf_weights"][0]
        .as_f64()
        .unwrap();
    bad_sum["leaf_membership"]["leaf_weights"][0] = serde_json::json!(orig_w + 0.25);
    assert!(serde_json::from_value::<RandomForestRegressor>(bad_sum).is_err());

    // (d) Bad tree_leaf_offsets
    let mut bad_off: serde_json::Value = serde_json::from_str(&rf_json).unwrap();
    bad_off["leaf_membership"]["tree_leaf_offsets"][0] = serde_json::json!(1);
    assert!(serde_json::from_value::<RandomForestRegressor>(bad_off).is_err());

    // (e) GRF invariant 4: y_train length mismatch & group_sizes sum mismatch
    let mut bad_grf_y: serde_json::Value = serde_json::from_str(&grf_json).unwrap();
    bad_grf_y["y_train"].as_array_mut().unwrap().pop();
    assert!(serde_json::from_value::<GrfRegressionForest>(bad_grf_y).is_err());

    let mut bad_grf_groups: serde_json::Value = serde_json::from_str(&grf_json).unwrap();
    bad_grf_groups["core"]["group_sizes"][0] = serde_json::json!(999);
    assert!(serde_json::from_value::<GrfRegressionForest>(bad_grf_groups).is_err());
}

#[test]
fn non_finite_inputs_rejected_across_all_tree_and_forest_learners() {
    let n = 16usize;
    let p = 2usize;
    let x_ok = Mat::from_fn(n, p, |i, j| (i as f64) * 0.1 + (j as f64));
    let y_ok: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
    let w_ok = vec![1.0_f64; n];

    for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut x_bad = x_ok.clone();
        x_bad[(2, 1)] = bad_val;
        let mut y_bad = y_ok.clone();
        y_bad[3] = bad_val;
        let mut w_bad = w_ok.clone();
        w_bad[4] = bad_val;

        assert!(matches!(
            DecisionTreeRegressor::fit(x_bad.as_ref(), &y_ok, None, &TreeConfig::default(), 1),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            DecisionTreeRegressor::fit(x_ok.as_ref(), &y_bad, None, &TreeConfig::default(), 1),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            DecisionTreeRegressor::fit(
                x_ok.as_ref(),
                &y_ok,
                Some(&w_bad),
                &TreeConfig::default(),
                1
            ),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            RandomForestRegressor::fit(x_bad.as_ref(), &y_ok, None, &ForestConfig::default()),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            RandomForestClassifier::fit(x_bad.as_ref(), &y_ok, None, &ForestConfig::default()),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            GrfRegressionForest::fit(x_bad.as_ref(), &y_ok, &GrfConfig::default()),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            HistGbdtRegressor::fit(x_bad.as_ref(), &y_ok, None, &GbdtConfig::default()),
            Err(SoError::NonFiniteInput { .. })
        ));
    }
}

#[test]
fn thread_count_1t_vs_nt_bit_exact_determinism_cart_rf_grf() {
    let mut rng = SoRng::seed(6061);
    let n = 120usize;
    let p = 4usize;
    let x = Mat::from_fn(n, p, |_, _| rng.uniform(-1.0, 1.0).unwrap());
    let y: Vec<f64> = (0..n)
        .map(|i| 2.0 * x[(i, 0)] - x[(i, 1)] + 0.2 * rng.standard_normal())
        .collect();
    let y_cls: Vec<f64> = y.iter().map(|&v| if v > 0.0 { 1.0 } else { 0.0 }).collect();
    let w_t: Vec<f64> = (0..n)
        .map(|_| if rng.next_f64() < 0.5 { 0.5 } else { -0.5 })
        .collect();

    let rf_cfg = ForestConfig {
        n_trees: 32,
        max_depth: 6,
        min_samples_leaf: 2,
        seed: 101,
        ..ForestConfig::default()
    };
    let grf_cfg = GrfConfig {
        n_trees: 32,
        min_node_size: 5,
        num_groups: 8,
        seed: 202,
        ..GrfConfig::default()
    };

    let rf_nt = RandomForestRegressor::fit(x.as_ref(), &y, None, &rf_cfg).unwrap();
    let rfc_nt = RandomForestClassifier::fit(x.as_ref(), &y_cls, None, &rf_cfg).unwrap();
    let grf_nt = GrfRegressionForest::fit(x.as_ref(), &y, &grf_cfg).unwrap();
    let cf_nt = GrfCausalForest::fit_orthogonalized(x.as_ref(), &y, &w_t, &grf_cfg).unwrap();

    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let (rf_1t, rfc_1t, grf_1t, cf_1t) = pool1.install(|| {
        (
            RandomForestRegressor::fit(x.as_ref(), &y, None, &rf_cfg).unwrap(),
            RandomForestClassifier::fit(x.as_ref(), &y_cls, None, &rf_cfg).unwrap(),
            GrfRegressionForest::fit(x.as_ref(), &y, &grf_cfg).unwrap(),
            GrfCausalForest::fit_orthogonalized(x.as_ref(), &y, &w_t, &grf_cfg).unwrap(),
        )
    });

    for (a, b) in rf_nt
        .predict(x.as_ref())
        .unwrap()
        .iter()
        .zip(rf_1t.predict(x.as_ref()).unwrap().iter())
    {
        assert_eq!(a.to_bits(), b.to_bits(), "RF 1T != NT");
    }
    for (a, b) in rfc_nt
        .predict_proba(x.as_ref())
        .unwrap()
        .iter()
        .zip(rfc_1t.predict_proba(x.as_ref()).unwrap().iter())
    {
        assert_eq!(a.to_bits(), b.to_bits(), "RFC 1T != NT");
    }
    let g_nt = grf_nt.predict_with_se(x.as_ref(), 0.05).unwrap();
    let g_1t = grf_1t.predict_with_se(x.as_ref(), 0.05).unwrap();
    for (a, b) in g_nt.estimates.iter().zip(g_1t.estimates.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "GRF reg estimate 1T != NT");
    }
    for (a, b) in g_nt.std_errors.iter().zip(g_1t.std_errors.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "GRF reg SE 1T != NT");
    }
    let c_nt = cf_nt.predict_with_se(x.as_ref(), 0.05).unwrap();
    let c_1t = cf_1t.predict_with_se(x.as_ref(), 0.05).unwrap();
    for (a, b) in c_nt.estimates.iter().zip(c_1t.estimates.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "GRF causal estimate 1T != NT");
    }
    for (a, b) in c_nt.std_errors.iter().zip(c_1t.std_errors.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "GRF causal SE 1T != NT");
    }
}

#[test]
fn grf_small_and_extreme_scale_equivariance() {
    let mut rng = SoRng::seed(202);
    let n = 160usize;
    let p = 3usize;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let y: Vec<f64> = (0..n)
        .map(|i| {
            2.0 * x[(i, 0)] + if x[(i, 1)] > 0.0 { 1.5 } else { -1.5 } + 0.3 * rng.standard_normal()
        })
        .collect();

    let grf_cfg = GrfConfig {
        n_trees: 24,
        min_node_size: 4,
        honesty: true,
        seed: 19,
        ..GrfConfig::default()
    };

    // 1. Non-dyadic `1e-9` small-scale equivariance (matching `legacy_p0_b_hardening::b02`).
    let scale = 1e-9_f64;
    let y_s: Vec<f64> = y.iter().map(|&v| v * scale).collect();
    let gr1 = GrfRegressionForest::fit(x.as_ref(), &y, &grf_cfg).unwrap();
    let gr2 = GrfRegressionForest::fit(x.as_ref(), &y_s, &grf_cfg).unwrap();
    let grp1 = gr1.predict(x.as_ref()).unwrap();
    let grp2 = gr2.predict(x.as_ref()).unwrap();
    for (i, (&a, &b)) in grp1.iter().zip(grp2.iter()).enumerate() {
        let want = a * scale;
        assert!(
            (b - want).abs() <= 1e-11 * want.abs().max(1e-30),
            "GRF-Reg 1e-9 pred[{i}]: {b:e} vs {want:e}"
        );
    }

    // 2. Extreme dyadic pow2 scaling (`2^-400`, `2^400`) -> 0-ULP tree & prediction equivariance.
    for exp in [-400_i32, 400_i32] {
        let y_ext: Vec<f64> = y
            .iter()
            .map(|&v| so_linalg::scale_by_pow2_exp(v, exp))
            .collect();
        let gr_ext = GrfRegressionForest::fit(x.as_ref(), &y_ext, &grf_cfg).unwrap();
        let grp_ext = gr_ext.predict(x.as_ref()).unwrap();
        for (i, (&a, &b)) in grp1.iter().zip(grp_ext.iter()).enumerate() {
            assert_eq!(
                so_linalg::scale_by_pow2_exp(a, exp).to_bits(),
                b.to_bits(),
                "GRF-Reg pow2 exp={exp} pred[{i}]"
            );
        }
    }

    // 3. Causal and IV GRF `1e-9` scale equivariance.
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
    let w_s: Vec<f64> = w_tilde.iter().map(|&v| v * scale).collect();
    let y_ts: Vec<f64> = y_tilde.iter().map(|&v| v * scale).collect();
    let z_s: Vec<f64> = z_tilde.iter().map(|&v| v * scale).collect();

    let cf1 = GrfCausalForest::fit_orthogonalized(x.as_ref(), &y_tilde, &w_tilde, &grf_cfg)
        .unwrap()
        .predict(x.as_ref())
        .unwrap();
    let cf2 = GrfCausalForest::fit_orthogonalized(x.as_ref(), &y_ts, &w_s, &grf_cfg)
        .unwrap()
        .predict(x.as_ref())
        .unwrap();
    for (i, (&a, &b)) in cf1.iter().zip(cf2.iter()).enumerate() {
        assert!(
            (b - a).abs() <= 1e-11 * a.abs() + 1e-12,
            "GRF-Causal 1e-9 pred[{i}]: {b} vs {a}"
        );
    }

    let iv1 = GrfIvForest::fit_orthogonalized(x.as_ref(), &y_tilde, &w_tilde, &z_tilde, &grf_cfg)
        .unwrap()
        .predict(x.as_ref())
        .unwrap();
    let iv2 = GrfIvForest::fit_orthogonalized(x.as_ref(), &y_ts, &w_s, &z_s, &grf_cfg)
        .unwrap()
        .predict(x.as_ref())
        .unwrap();
    for (i, (&a, &b)) in iv1.iter().zip(iv2.iter()).enumerate() {
        assert!(
            (b - a).abs() <= 1e-10 * a.abs() + 1e-11,
            "GRF-IV 1e-9 pred[{i}]: {b} vs {a}"
        );
    }
}
