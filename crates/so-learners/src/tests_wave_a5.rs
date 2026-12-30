use arborsum_core::{
    BoostingConfig, DeterminismConfig, FloatSlice, GossConfig, GradHessF64, ThreadPool,
};
use arborsum_gbdt::{
    EvalScratch, EvalTargets, Metric, Objective, ObjectiveScratch, TrainingTargets,
};
use so_core::{ConfigBuilder, Predictable, SoError, SoRng};
use so_linalg::Mat;

use crate::survival_gbdt::{
    HarrellCIndexMetric, SurvivalAftObjective, SurvivalCoxObjective, aft_sample_loss_grad_hess,
};
use crate::*;

#[allow(
    clippy::unwrap_used,
    reason = "unit test helper for concise infallible unwrapping"
)]
fn unwrap_ok<T, E: std::fmt::Debug>(res: Result<T, E>) -> T {
    res.unwrap()
}

fn check_shap_efficiency(label: &str, sv: &TreeShapValues, raw_preds: &Mat<f64>, rel_tol: f64) {
    assert_eq!(sv.n_rows, raw_preds.nrows(), "{label}: n_rows mismatch");
    assert_eq!(
        sv.num_outputs,
        raw_preds.ncols(),
        "{label}: num_outputs mismatch"
    );
    for r in 0..sv.n_rows {
        for k in 0..sv.num_outputs {
            let row = unwrap_ok(sv.row_slice(r, k));
            let sum = sv.base_values[k] + row.iter().sum::<f64>();
            let target = raw_preds[(r, k)];
            let bound = rel_tol * target.abs().max(1.0);
            assert!(
                (sum - target).abs() <= bound,
                "{label} row {r} out {k}: base+sum={sum:.16e}, pred={target:.16e}, diff={:.3e} > {bound:.3e}",
                (sum - target).abs()
            );
        }
    }
}

fn verify_tree_interaction_constraints(tree: &arborsum_core::FlatTree, groups: &[Vec<usize>]) {
    let nodes = tree.nodes();
    if nodes.is_empty() {
        return;
    }
    let mut stack: Vec<(usize, Vec<usize>)> = vec![(0, Vec::new())];
    while let Some((idx, mut path_feats)) = stack.pop() {
        let node = &nodes[idx];
        if node.is_leaf() {
            path_feats.sort_unstable();
            path_feats.dedup();
            if path_feats.len() > 1 {
                let allowed = groups
                    .iter()
                    .any(|g| path_feats.iter().all(|f| g.contains(f)));
                assert!(
                    allowed,
                    "root-to-leaf path features {path_feats:?} violate interaction_constraints {groups:?}"
                );
            }
        } else {
            let mut next = path_feats;
            next.push(node.feature as usize);
            stack.push((node.left_child as usize, next.clone()));
            stack.push((node.right_child() as usize, next));
        }
    }
}

fn brute_force_interventional_shap(
    predict_row: &dyn Fn(&[f64]) -> f64,
    x: &[f64],
    bg: &Mat<f64>,
) -> Vec<f64> {
    let p = x.len();
    let m = bg.nrows();
    let n_masks = 1usize << p;
    let mut v = vec![0.0_f64; n_masks];
    let mut buf = vec![0.0_f64; p];
    for mask in 0..n_masks {
        let mut acc = 0.0_f64;
        for row in 0..m {
            for j in 0..p {
                buf[j] = if (mask >> j) & 1 == 1 {
                    x[j]
                } else {
                    bg[(row, j)]
                };
            }
            acc += predict_row(&buf);
        }
        v[mask] = acc / (m as f64);
    }
    let mut fact = vec![1.0_f64; p + 1];
    for k in 1..=p {
        fact[k] = fact[k - 1] * (k as f64);
    }
    let mut phi = vec![0.0_f64; p];
    for j in 0..p {
        let bit = 1usize << j;
        for mask in 0..n_masks {
            if mask & bit != 0 {
                continue;
            }
            let s = mask.count_ones() as usize;
            let weight = fact[s] * fact[p - s - 1] / fact[p];
            phi[j] += weight * (v[mask | bit] - v[mask]);
        }
    }
    phi
}

fn brute_force_c_index(
    times: &[f64],
    events: &[bool],
    scores: &[f64],
    weights: &[f64],
    higher_score_is_risk: bool,
) -> f64 {
    let n = times.len();
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..n {
        if !events[i] || weights[i] <= 0.0 {
            continue;
        }
        let si = if higher_score_is_risk {
            -scores[i]
        } else {
            scores[i]
        };
        for j in 0..n {
            if i == j || weights[j] <= 0.0 {
                continue;
            }
            let comparable = times[j] > times[i] || (times[j] == times[i] && !events[j]);
            if !comparable {
                continue;
            }
            let sj = if higher_score_is_risk {
                -scores[j]
            } else {
                scores[j]
            };
            let wij = weights[i] * weights[j];
            den += wij;
            if sj > si {
                num += wij;
            } else if sj == si {
                num += 0.5 * wij;
            }
        }
    }
    num / den
}

#[test]
fn wave_a5_all_12_losses_builders_and_conditioner_invariance() {
    // 1. ConfigBuilder fluent validation.
    let built_cfg = unwrap_ok(
        GbdtConfig::builder()
            .with_loss(GbdtLoss::L1)
            .with_n_estimators(15)
            .with_learning_rate(0.1)
            .with_cat_smooth(5.0)
            .with_cat_l2(2.0)
            .build(),
    );
    assert_eq!(built_cfg.loss, GbdtLoss::L1);
    assert_eq!(built_cfg.n_estimators, 15);
    assert!(
        GbdtConfig::builder()
            .with_learning_rate(0.0)
            .build()
            .is_err()
    );
    assert!(
        GbdtConfig::builder()
            .with_loss(GbdtLoss::Tweedie {
                variance_power: 2.0
            })
            .build()
            .is_err()
    );
    assert!(
        GbdtConfig::builder()
            .with_loss(GbdtLoss::MultiQuantile {
                alphas: vec![0.5, 0.5]
            })
            .build()
            .is_err()
    );
    assert!(
        GbdtConfig::builder()
            .with_loss(GbdtLoss::MulticlassSoftmax { n_classes: 2 })
            .build()
            .is_err()
    );
    assert!(
        SurvivalGbdtConfig::builder()
            .with_loss(SurvivalGbdtLoss::Aft {
                dist: SurvivalAftDist::Normal,
                scale: 0.0,
            })
            .build()
            .is_err()
    );

    // 2. Extreme scale (1e-180, 1e+180) and Sterbenz shift (1e12 + signal) invariance.
    let mut rng = SoRng::seed(11_001);
    let n = 180usize;
    let p = 3usize;
    let x = Mat::from_fn(n, p, |_, _| unwrap_ok(rng.uniform(-2.0, 2.0)));
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let v = 1.6 * x[(i, 0)] - 1.1 * x[(i, 1)] + 0.25 * rng.standard_normal();
            (v * 256.0).round() / 256.0
        })
        .collect();

    let class_a_losses = [
        GbdtLoss::Squared,
        GbdtLoss::Huber { delta: 0.9 },
        GbdtLoss::Quantile { tau: 0.35 },
        GbdtLoss::L1,
        GbdtLoss::MultiQuantile {
            alphas: vec![0.2, 0.5, 0.8],
        },
    ];
    for loss in &class_a_losses {
        let cfg = GbdtConfig::default()
            .with_loss(loss.clone())
            .with_n_estimators(16)
            .with_max_depth(4)
            .with_max_leaves(12)
            .with_min_child_samples(5)
            .with_seed(17);
        let m_base = unwrap_ok(HistGbdtRegressor::fit(x.as_ref(), &y, None, &cfg));
        let p_base = unwrap_ok(m_base.predict_multi(x.as_ref()));

        for scale in [1e-180_f64, 1e180_f64] {
            let y_s: Vec<f64> = y.iter().map(|&v| v * scale).collect();
            let loss_s = match loss {
                GbdtLoss::Huber { delta } => GbdtLoss::Huber {
                    delta: delta * scale,
                },
                other => other.clone(),
            };
            let cfg_s = GbdtConfig {
                loss: loss_s,
                ..cfg.clone()
            };
            let m_s = unwrap_ok(HistGbdtRegressor::fit(x.as_ref(), &y_s, None, &cfg_s));
            let p_s = unwrap_ok(m_s.predict_multi(x.as_ref()));
            for r in 0..n {
                for c in 0..p_base.ncols() {
                    let want = p_base[(r, c)] * scale;
                    let got = p_s[(r, c)];
                    assert!(
                        (got - want).abs() <= 1e-11 * want.abs().max(scale * 1e-3),
                        "{loss:?} scale={scale:e} ({r},{c}): got={got:e} want={want:e}"
                    );
                }
            }
        }

        let shift = 1e12_f64;
        let y_c: Vec<f64> = y.iter().map(|&v| v + shift).collect();
        let m_c = unwrap_ok(HistGbdtRegressor::fit(x.as_ref(), &y_c, None, &cfg));
        let p_c = unwrap_ok(m_c.predict_multi(x.as_ref()));
        for r in 0..n {
            for c in 0..p_base.ncols() {
                let want = p_base[(r, c)] + shift;
                let got = p_c[(r, c)];
                assert!(
                    (got - want).abs() <= 1e-11 * want.abs().max(1.0),
                    "{loss:?} shift ({r},{c}): got={got:e} want={want:e}"
                );
            }
        }
    }

    // NormalNll shift & extreme scale invariance + heteroscedastic sigma recovery.
    // Dyadic multiples of 2^-9 keep `y_het + 1e12` exact in IEEE-754 f64 (ulp(1e12) = 2^-13).
    let y_het: Vec<f64> = (0..n)
        .map(|i| {
            let mu = 1.5 * x[(i, 0)];
            let sigma = if x[(i, 1)] > 0.0 { 1.8 } else { 0.25 };
            let v = mu + sigma * rng.standard_normal();
            (v * 512.0).round() / 512.0
        })
        .collect();
    let nll_cfg = GbdtConfig::default()
        .with_loss(GbdtLoss::NormalNll)
        .with_n_estimators(35)
        .with_learning_rate(0.1)
        .with_max_depth(4)
        .with_max_leaves(12)
        .with_min_child_samples(8)
        .with_seed(29);
    let m_nll = unwrap_ok(HistGbdtRegressor::fit(x.as_ref(), &y_het, None, &nll_cfg));
    let nll_multi = unwrap_ok(m_nll.predict_multi(x.as_ref()));
    let nll_scalar = unwrap_ok(m_nll.predict(x.as_ref()));
    assert_eq!(nll_multi.ncols(), 2);
    for r in 0..n {
        assert_eq!(nll_scalar[r], nll_multi[(r, 0)]);
    }
    let mut hi_sig = 0.0_f64;
    let mut hi_cnt = 0usize;
    let mut lo_sig = 0.0_f64;
    let mut lo_cnt = 0usize;
    for r in 0..n {
        let sig_hat = nll_multi[(r, 1)].exp();
        if x[(r, 1)] > 0.0 {
            hi_sig += sig_hat;
            hi_cnt += 1;
        } else {
            lo_sig += sig_hat;
            lo_cnt += 1;
        }
    }
    assert!(
        hi_sig / (hi_cnt as f64) > 2.0 * (lo_sig / (lo_cnt as f64)),
        "NormalNll should recover heteroscedastic sigma"
    );
    // Shift invariance on NormalNll: channel 0 shifts by +1e12, channel 1 log_sigma stays invariant!
    let y_het_shift: Vec<f64> = y_het.iter().map(|&v| v + 1e12).collect();
    let m_nll_s = unwrap_ok(HistGbdtRegressor::fit(
        x.as_ref(),
        &y_het_shift,
        None,
        &nll_cfg,
    ));
    let nll_multi_s = unwrap_ok(m_nll_s.predict_multi(x.as_ref()));
    for r in 0..n {
        assert!((nll_multi_s[(r, 0)] - (nll_multi[(r, 0)] + 1e12)).abs() <= 1e-1);
        assert!(
            (nll_multi_s[(r, 1)] - nll_multi[(r, 1)]).abs() <= 1e-6,
            "NormalNll log_sigma should be shift-invariant: {} vs {}",
            nll_multi_s[(r, 1)],
            nll_multi[(r, 1)]
        );
    }

    // 3. Log-link losses (Poisson, Tweedie, Gamma): domain guards & 1e80 clamp-avoidance.
    let y_pos: Vec<f64> = (0..n)
        .map(|i| (0.6 + 0.5 * x[(i, 0)] - 0.3 * x[(i, 1)]).exp())
        .collect();
    let mut y_zero = vec![0.0_f64; n];
    let y_neg: Vec<f64> = (0..n)
        .map(|i| if i == 0 { -0.5 } else { y_pos[i] })
        .collect();

    assert!(
        HistGbdtRegressor::fit(
            x.as_ref(),
            &y_zero,
            None,
            &GbdtConfig::default().with_loss(GbdtLoss::Gamma),
        )
        .is_err()
    );
    assert!(
        HistGbdtRegressor::fit(
            x.as_ref(),
            &y_zero,
            None,
            &GbdtConfig::default().with_loss(GbdtLoss::Poisson),
        )
        .is_err()
    );
    assert!(
        HistGbdtRegressor::fit(
            x.as_ref(),
            &y_neg,
            None,
            &GbdtConfig::default().with_loss(GbdtLoss::Tweedie {
                variance_power: 1.5
            }),
        )
        .is_err()
    );
    // Single positive observation makes Poisson/Tweedie valid.
    y_zero[0] = 1.0;
    assert!(
        HistGbdtRegressor::fit(
            x.as_ref(),
            &y_zero,
            None,
            &GbdtConfig::default()
                .with_loss(GbdtLoss::Poisson)
                .with_n_estimators(5),
        )
        .is_ok()
    );

    for log_loss in [
        GbdtLoss::Poisson,
        GbdtLoss::Tweedie {
            variance_power: 1.5,
        },
        GbdtLoss::Gamma,
    ] {
        let cfg = GbdtConfig::default()
            .with_loss(log_loss.clone())
            .with_n_estimators(20)
            .with_max_depth(4)
            .with_max_leaves(12)
            .with_min_child_samples(5)
            .with_seed(31);
        let m_norm = unwrap_ok(HistGbdtRegressor::fit(x.as_ref(), &y_pos, None, &cfg));
        let p_norm = unwrap_ok(m_norm.predict(x.as_ref()));
        assert!(p_norm.iter().all(|&v| v.is_finite() && v > 0.0));

        // 1e80 extreme positive scale must fit cleanly without +/-50 exp clamp saturation.
        let y_huge: Vec<f64> = y_pos.iter().map(|&v| v * 1e80).collect();
        let m_huge = unwrap_ok(HistGbdtRegressor::fit(x.as_ref(), &y_huge, None, &cfg));
        let p_huge = unwrap_ok(m_huge.predict(x.as_ref()));
        let r_huge = unwrap_ok(m_huge.predict_raw(x.as_ref()));
        for i in 0..n {
            assert!(p_huge[i].is_finite() && p_huge[i] > 1e70);
            assert!((p_huge[i].ln() - r_huge[i]).abs() <= 1e-11 * r_huge[i].abs().max(1.0));
        }
    }

    // 4. MAPE & MultiQuantile ordering.
    let y_mape: Vec<f64> = (0..n)
        .map(|i| 5.0 + 2.0 * x[(i, 0)] - x[(i, 1)] + 0.1 * rng.standard_normal())
        .collect();
    let m_mape = unwrap_ok(HistGbdtRegressor::fit(
        x.as_ref(),
        &y_mape,
        None,
        &GbdtConfig::default()
            .with_loss(GbdtLoss::Mape)
            .with_n_estimators(25)
            .with_min_child_samples(5),
    ));
    let p_mape = unwrap_ok(m_mape.predict(x.as_ref()));
    assert!(p_mape.iter().all(|v| v.is_finite()));

    let n_mq = 300usize;
    let x_mq = Mat::from_fn(n_mq, 2, |_, _| unwrap_ok(rng.uniform(-2.0, 2.0)));
    let y_mq: Vec<f64> = (0..n_mq)
        .map(|i| 1.2 * x_mq[(i, 0)] - 0.8 * x_mq[(i, 1)] + 1.0 * rng.standard_normal())
        .collect();
    let mq_cfg = GbdtConfig::default()
        .with_loss(GbdtLoss::MultiQuantile {
            alphas: vec![0.1, 0.5, 0.9],
        })
        .with_n_estimators(35)
        .with_learning_rate(0.1)
        .with_max_depth(3)
        .with_max_leaves(8)
        .with_min_child_samples(12)
        .with_seed(41);
    let m_mq = unwrap_ok(HistGbdtRegressor::fit(x_mq.as_ref(), &y_mq, None, &mq_cfg));
    assert!(matches!(
        m_mq.predict(x_mq.as_ref()),
        Err(SoError::UnsupportedOperation(_))
    ));
    let mq_pred = unwrap_ok(m_mq.predict_multi(x_mq.as_ref()));
    assert_eq!(mq_pred.ncols(), 3);
    let ordered = (0..n_mq)
        .filter(|&r| {
            mq_pred[(r, 0)] <= mq_pred[(r, 1)] + 1e-9 && mq_pred[(r, 1)] <= mq_pred[(r, 2)] + 1e-9
        })
        .count();
    assert!(
        (ordered as f64) / (n_mq as f64) >= 0.95,
        "MultiQuantile non-crossing rate too low: {ordered}/{n_mq}"
    );

    // 5. MulticlassSoftmax(K=4) simplex, accuracy, stratified early stopping, and Predictable.
    let n_mc = 320usize;
    let x_mc = Mat::from_fn(n_mc, 4, |_, _| rng.standard_normal());
    let y_mc: Vec<f64> = (0..n_mc)
        .map(|i| {
            let a = x_mc[(i, 0)] >= 0.0;
            let b = x_mc[(i, 1)] >= 0.0;
            match (a, b) {
                (false, false) => 0.0,
                (false, true) => 1.0,
                (true, false) => 2.0,
                (true, true) => 3.0,
            }
        })
        .collect();
    let mc_cfg = GbdtConfig::default()
        .with_loss(GbdtLoss::MulticlassSoftmax { n_classes: 4 })
        .with_n_estimators(40)
        .with_learning_rate(0.15)
        .with_max_depth(4)
        .with_min_child_samples(5)
        .with_early_stopping_rounds(Some(10))
        .with_seed(53);
    let m_mc = unwrap_ok(HistGbdtClassifier::fit(x_mc.as_ref(), &y_mc, None, &mc_cfg));
    assert_eq!(m_mc.n_classes(), 4);
    assert!(matches!(
        m_mc.predict_proba(x_mc.as_ref()),
        Err(SoError::UnsupportedOperation(_))
    ));
    let proba = unwrap_ok(Predictable::predict(&m_mc, &x_mc.as_ref()));
    assert_eq!(proba.nrows(), n_mc);
    assert_eq!(proba.ncols(), 4);
    for r in 0..n_mc {
        let s: f64 = (0..4).map(|c| proba[(r, c)]).sum();
        assert!((s - 1.0).abs() <= 1e-14, "softmax simplex sum={s}");
    }
    let preds_mc = unwrap_ok(m_mc.predict_multiclass(x_mc.as_ref()));
    let acc = preds_mc
        .iter()
        .zip(y_mc.iter())
        .filter(|&(&pred, &truth)| pred == (truth as usize))
        .count() as f64
        / (n_mc as f64);
    assert!(acc > 0.92, "MulticlassSoftmax accuracy {acc:.3} <= 0.92");
}

#[test]
fn wave_a5_categoricals_nan_interactions_and_fit_continue() {
    let mut rng = SoRng::seed(22_002);
    // 1. High-cardinality (K=24) non-monotone categorical target beats numerical split encoding.
    let n_cat = 480usize;
    let x_cat = Mat::from_fn(n_cat, 2, |i, j| {
        if j == 0 {
            (i % 24) as f64
        } else {
            rng.standard_normal()
        }
    });
    // Parity-alternating category signal: adjacent integer IDs have opposite signs!
    let y_cat: Vec<f64> = (0..n_cat)
        .map(|i| {
            let c = i % 24;
            let eff = if c % 2 == 0 { 4.0 } else { -4.0 };
            eff + 0.5 * x_cat[(i, 1)] + 0.15 * rng.standard_normal()
        })
        .collect();
    let cfg_cat = GbdtConfig::default()
        .with_n_estimators(15)
        .with_max_depth(3)
        .with_max_leaves(6)
        .with_min_child_samples(5)
        .with_categorical_features(Some(vec![0]))
        .with_allow_nan_features(true)
        .with_seed(11);
    let cfg_num = GbdtConfig {
        categorical_features: None,
        ..cfg_cat.clone()
    };
    let m_cat = unwrap_ok(HistGbdtRegressor::fit(
        x_cat.as_ref(),
        &y_cat,
        None,
        &cfg_cat,
    ));
    let m_num = unwrap_ok(HistGbdtRegressor::fit(
        x_cat.as_ref(),
        &y_cat,
        None,
        &cfg_num,
    ));
    let mse_cat: f64 = unwrap_ok(m_cat.predict(x_cat.as_ref()))
        .iter()
        .zip(y_cat.iter())
        .map(|(&p, &t)| (p - t).powi(2))
        .sum::<f64>()
        / (n_cat as f64);
    let mse_num: f64 = unwrap_ok(m_num.predict(x_cat.as_ref()))
        .iter()
        .zip(y_cat.iter())
        .map(|(&p, &t)| (p - t).powi(2))
        .sum::<f64>()
        / (n_cat as f64);
    assert!(
        mse_cat < 0.25 * mse_num,
        "Fisher categorical MSE ({mse_cat:.4}) should beat numerical MSE ({mse_num:.4})"
    );

    // Non-integer categorical rejected at fit and predict; monotone on categorical rejected.
    let mut x_bad_cat = x_cat.clone();
    x_bad_cat[(0, 0)] = 1.5;
    assert!(HistGbdtRegressor::fit(x_bad_cat.as_ref(), &y_cat, None, &cfg_cat).is_err());
    assert!(m_cat.predict(x_bad_cat.as_ref()).is_err());
    assert!(
        HistGbdtRegressor::fit(
            x_cat.as_ref(),
            &y_cat,
            None,
            &cfg_cat.clone().with_monotone_constraints(Some(vec![1, 0])),
        )
        .is_err()
    );
    // Unseen category (999.0) and NaN route identically via NODE_FLAG_DEFAULT_LEFT.
    let x_unseen = Mat::from_fn(2, 2, |r, c| match (r, c) {
        (0, 0) => 999.0,
        (1, 0) => f64::NAN,
        _ => 0.25,
    });
    let p_unseen = unwrap_ok(m_cat.predict(x_unseen.as_ref()));
    assert_eq!(p_unseen[0].to_bits(), p_unseen[1].to_bits());

    // 2. Native NaN routing opt-in & strict +/-inf / target / weight rejection.
    let n_nan = 160usize;
    let mut x_nan = Mat::from_fn(n_nan, 3, |_, _| rng.standard_normal());
    for i in (0..n_nan).step_by(5) {
        x_nan[(i, 0)] = f64::NAN;
    }
    let y_nan: Vec<f64> = (0..n_nan)
        .map(|i| {
            let x0 = if x_nan[(i, 0)].is_nan() {
                3.0
            } else {
                x_nan[(i, 0)]
            };
            x0 - 0.8 * x_nan[(i, 1)]
        })
        .collect();
    let cfg_no_nan = GbdtConfig::default()
        .with_n_estimators(15)
        .with_min_child_samples(5);
    assert!(HistGbdtRegressor::fit(x_nan.as_ref(), &y_nan, None, &cfg_no_nan).is_err());
    let cfg_nan = cfg_no_nan.clone().with_allow_nan_features(true);
    let m_nan = unwrap_ok(HistGbdtRegressor::fit(
        x_nan.as_ref(),
        &y_nan,
        None,
        &cfg_nan,
    ));
    let p_nan = unwrap_ok(m_nan.predict(x_nan.as_ref()));
    assert!(p_nan.iter().all(|v| v.is_finite()));
    let exp_nan = unwrap_ok(TreeShapExplainer::from_gbdt_regressor(
        &m_nan,
        TreeShapAlgorithm::Auto,
    ));
    let sv_nan = unwrap_ok(exp_nan.shap_values(x_nan.as_ref()));
    let raw_nan = unwrap_ok(m_nan.predict_multi_raw(x_nan.as_ref()));
    check_shap_efficiency("nan_gbdt", &sv_nan, &raw_nan, 1e-11);

    let mut x_inf = x_nan.clone();
    x_inf[(0, 1)] = f64::INFINITY;
    assert!(HistGbdtRegressor::fit(x_inf.as_ref(), &y_nan, None, &cfg_nan).is_err());
    let mut y_bad = y_nan.clone();
    y_bad[0] = f64::NAN;
    assert!(HistGbdtRegressor::fit(x_nan.as_ref(), &y_bad, None, &cfg_nan).is_err());

    // 3. interaction_constraints: every root-to-leaf path uses <= 1 group and cross-group SHAP == 0.
    let n_ic = 200usize;
    let x_ic = Mat::from_fn(n_ic, 4, |_, _| rng.standard_normal());
    let y_ic: Vec<f64> = (0..n_ic)
        .map(|i| {
            x_ic[(i, 0)] * x_ic[(i, 1)] + x_ic[(i, 2)] * x_ic[(i, 3)] + x_ic[(i, 0)] * x_ic[(i, 2)]
        })
        .collect();
    let groups = vec![vec![0, 1], vec![2, 3]];
    let cfg_ic = GbdtConfig::default()
        .with_n_estimators(20)
        .with_max_depth(5)
        .with_max_leaves(15)
        .with_min_child_samples(5)
        .with_interaction_constraints(Some(groups.clone()))
        .with_seed(7);
    let m_ic = unwrap_ok(HistGbdtRegressor::fit(x_ic.as_ref(), &y_ic, None, &cfg_ic));
    if let Some(trees) = m_ic.ensemble().flat_trees() {
        for tree in trees {
            verify_tree_interaction_constraints(tree, &groups);
        }
    }
    let exp_ic = unwrap_ok(TreeShapExplainer::from_gbdt_regressor(
        &m_ic,
        TreeShapAlgorithm::Linear,
    ));
    let inter_ic = unwrap_ok(exp_ic.shap_interaction_values(x_ic.as_ref()));
    for r in 0..20 {
        let mat = unwrap_ok(inter_ic.row_matrix(r, 0));
        assert_eq!(mat[(0, 2)], 0.0, "cross-group Phi_(0,2) must vanish");
        assert_eq!(mat[(0, 3)], 0.0, "cross-group Phi_(0,3) must vanish");
        assert_eq!(mat[(1, 2)], 0.0, "cross-group Phi_(1,2) must vanish");
        assert_eq!(mat[(1, 3)], 0.0, "cross-group Phi_(1,3) must vanish");
    }

    // 4. Warm-started fit_continue: 50 + 50 == 100 0-ULP bit-identical across all families.
    let n_fc = 160usize;
    let x_fc = Mat::from_fn(n_fc, 4, |_, _| rng.standard_normal());
    let y_sq: Vec<f64> = (0..n_fc)
        .map(|i| 2.0 * x_fc[(i, 0)] - 1.5 * x_fc[(i, 1)] + 0.3 * rng.standard_normal())
        .collect();
    let y_gam: Vec<f64> = (0..n_fc)
        .map(|i| (0.5 + 0.4 * x_fc[(i, 0)] - 0.3 * x_fc[(i, 1)]).exp())
        .collect();
    let y_mc: Vec<f64> = (0..n_fc)
        .map(|i| ((i + if x_fc[(i, 0)] > 0.0 { 1 } else { 0 }) % 3) as f64)
        .collect();

    for (loss, target) in [
        (GbdtLoss::Squared, &y_sq),
        (GbdtLoss::Gamma, &y_gam),
        (
            GbdtLoss::MultiQuantile {
                alphas: vec![0.25, 0.75],
            },
            &y_sq,
        ),
    ] {
        let cfg50 = GbdtConfig::default()
            .with_loss(loss.clone())
            .with_n_estimators(50)
            .with_max_depth(4)
            .with_max_leaves(10)
            .with_min_child_samples(5)
            .with_seed(91);
        let cfg100 = cfg50.clone().with_n_estimators(100);
        let m50 = unwrap_ok(HistGbdtRegressor::fit(x_fc.as_ref(), target, None, &cfg50));
        // Also verify serde round-trip preserves fit_continue capability!
        let json = unwrap_ok(serde_json::to_string(&m50));
        let m50_rt: HistGbdtRegressor = unwrap_ok(serde_json::from_str(&json));
        let m_cont = unwrap_ok(m50_rt.fit_continue(x_fc.as_ref(), target, None, 50));
        let m_full = unwrap_ok(HistGbdtRegressor::fit(x_fc.as_ref(), target, None, &cfg100));
        let p_cont = unwrap_ok(m_cont.predict_multi(x_fc.as_ref()));
        let p_full = unwrap_ok(m_full.predict_multi(x_fc.as_ref()));
        for r in 0..n_fc {
            for c in 0..p_full.ncols() {
                assert_eq!(
                    p_cont[(r, c)].to_bits(),
                    p_full[(r, c)].to_bits(),
                    "fit_continue {loss:?} 50+50 != 100 at ({r},{c})"
                );
            }
        }
    }

    // MulticlassSoftmax fit_continue 0-ULP parity.
    let mc50 = GbdtConfig::default()
        .with_loss(GbdtLoss::MulticlassSoftmax { n_classes: 3 })
        .with_n_estimators(50)
        .with_max_depth(3)
        .with_max_leaves(8)
        .with_min_child_samples(5)
        .with_seed(92);
    let m_mc50 = unwrap_ok(HistGbdtClassifier::fit(x_fc.as_ref(), &y_mc, None, &mc50));
    let m_mc_cont = unwrap_ok(m_mc50.fit_continue(x_fc.as_ref(), &y_mc, None, 50));
    let m_mc_full = unwrap_ok(HistGbdtClassifier::fit(
        x_fc.as_ref(),
        &y_mc,
        None,
        &mc50.clone().with_n_estimators(100),
    ));
    let p_mc_cont = unwrap_ok(m_mc_cont.predict_raw_matrix(x_fc.as_ref()));
    let p_mc_full = unwrap_ok(m_mc_full.predict_raw_matrix(x_fc.as_ref()));
    for r in 0..n_fc {
        for c in 0..3 {
            assert_eq!(p_mc_cont[(r, c)].to_bits(), p_mc_full[(r, c)].to_bits());
        }
    }

    // SurvivalCox & SurvivalAft fit_continue 0-ULP parity.
    let times: Vec<f64> = (0..n_fc)
        .map(|i| (1.0 + 0.5 * x_fc[(i, 0)] - 0.4 * x_fc[(i, 1)]).exp())
        .collect();
    let events: Vec<bool> = (0..n_fc).map(|i| i % 4 != 0).collect();
    let cox50 = SurvivalGbdtConfig::default()
        .with_loss(SurvivalGbdtLoss::Cox {
            tie_method: SurvivalTieMethod::Efron,
        })
        .with_n_estimators(50)
        .with_max_depth(3)
        .with_max_leaves(8)
        .with_min_child_samples(5)
        .with_seed(93);
    let m_cox50 = unwrap_ok(HistGbdtSurvival::fit_cox(
        x_fc.as_ref(),
        &times,
        &events,
        None,
        &cox50,
    ));
    let m_cox_cont = unwrap_ok(m_cox50.fit_continue_cox(x_fc.as_ref(), &times, &events, None, 50));
    let m_cox_full = unwrap_ok(HistGbdtSurvival::fit_cox(
        x_fc.as_ref(),
        &times,
        &events,
        None,
        &cox50.clone().with_n_estimators(100),
    ));
    let p_cox_cont = unwrap_ok(m_cox_cont.predict_raw(x_fc.as_ref()));
    let p_cox_full = unwrap_ok(m_cox_full.predict_raw(x_fc.as_ref()));
    for i in 0..n_fc {
        assert_eq!(p_cox_cont[i].to_bits(), p_cox_full[i].to_bits());
    }

    let upper: Vec<f64> = times
        .iter()
        .zip(events.iter())
        .map(|(&t, &ev)| if ev { t } else { f64::INFINITY })
        .collect();
    let aft50 = SurvivalGbdtConfig::default()
        .with_loss(SurvivalGbdtLoss::Aft {
            dist: SurvivalAftDist::Normal,
            scale: 1.0,
        })
        .with_n_estimators(50)
        .with_max_depth(3)
        .with_max_leaves(8)
        .with_min_child_samples(5)
        .with_seed(94);
    let m_aft50 = unwrap_ok(HistGbdtSurvival::fit_aft(
        x_fc.as_ref(),
        &times,
        &upper,
        None,
        &aft50,
    ));
    let m_aft_cont = unwrap_ok(m_aft50.fit_continue_aft(x_fc.as_ref(), &times, &upper, None, 50));
    let m_aft_full = unwrap_ok(HistGbdtSurvival::fit_aft(
        x_fc.as_ref(),
        &times,
        &upper,
        None,
        &aft50.clone().with_n_estimators(100),
    ));
    let p_aft_cont = unwrap_ok(m_aft_cont.predict_raw(x_fc.as_ref()));
    let p_aft_full = unwrap_ok(m_aft_full.predict_raw(x_fc.as_ref()));
    for i in 0..n_fc {
        assert_eq!(p_aft_cont[i].to_bits(), p_aft_full[i].to_bits());
    }
}

#[test]
fn wave_a5_tree_shap_efficiency_parity_interactions_and_interventional() {
    let mut rng = SoRng::seed(33_003);
    let n = 140usize;
    let p = 5usize; // feature 4 will be a pure dummy feature
    let x = Mat::from_fn(n, p, |_, j| {
        if j == 4 {
            0.0 // constant dummy feature: never split on
        } else {
            rng.standard_normal()
        }
    });
    let y_real: Vec<f64> = (0..n)
        .map(|i| {
            1.8 * x[(i, 0)] - 1.2 * x[(i, 1)]
                + 0.9 * x[(i, 2)] * x[(i, 3)]
                + 0.2 * rng.standard_normal()
        })
        .collect();
    let y_pos: Vec<f64> = (0..n)
        .map(|i| (0.5 + 0.4 * x[(i, 0)] - 0.3 * x[(i, 1)]).exp())
        .collect();
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            if x[(i, 0)] - x[(i, 1)] > 0.0 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let y_mc: Vec<f64> = (0..n)
        .map(|i| {
            if x[(i, 0)] < -0.4 {
                0.0
            } else if x[(i, 0)] < 0.4 {
                1.0
            } else {
                2.0
            }
        })
        .collect();

    // 1. Efficiency across all 10 regression losses + non-identity TargetConditioner regimes.
    let reg_cases: Vec<(&str, GbdtLoss, Vec<f64>)> = vec![
        ("Squared", GbdtLoss::Squared, y_real.clone()),
        (
            "Squared_shift1e12",
            GbdtLoss::Squared,
            y_real.iter().map(|&v| v + 1e12).collect(),
        ),
        (
            "Squared_scale1e150",
            GbdtLoss::Squared,
            y_real.iter().map(|&v| v * 1e150).collect(),
        ),
        ("Huber", GbdtLoss::Huber { delta: 1.0 }, y_real.clone()),
        ("Quantile", GbdtLoss::Quantile { tau: 0.4 }, y_real.clone()),
        ("L1", GbdtLoss::L1, y_real.clone()),
        ("Mape", GbdtLoss::Mape, y_pos.clone()),
        ("Poisson", GbdtLoss::Poisson, y_pos.clone()),
        (
            "Poisson_1e80",
            GbdtLoss::Poisson,
            y_pos.iter().map(|&v| v * 1e80).collect(),
        ),
        (
            "Tweedie",
            GbdtLoss::Tweedie {
                variance_power: 1.5,
            },
            y_pos.clone(),
        ),
        ("Gamma", GbdtLoss::Gamma, y_pos.clone()),
        (
            "MultiQuantile",
            GbdtLoss::MultiQuantile {
                alphas: vec![0.2, 0.8],
            },
            y_real.clone(),
        ),
        ("NormalNll", GbdtLoss::NormalNll, y_real.clone()),
        (
            "NormalNll_shift1e12",
            GbdtLoss::NormalNll,
            y_real.iter().map(|&v| v + 1e12).collect(),
        ),
        ("ConstMape", GbdtLoss::Mape, vec![3.5; n]),
        ("ConstPoisson", GbdtLoss::Poisson, vec![2.5; n]),
        ("ConstNormalNll", GbdtLoss::NormalNll, vec![4.0; n]),
    ];

    let x_eval = Mat::from_fn(24, p, |r, c| x[(r, c)]);
    for (name, loss, targets) in &reg_cases {
        let cfg = GbdtConfig::default()
            .with_loss(loss.clone())
            .with_n_estimators(12)
            .with_max_depth(4)
            .with_max_leaves(10)
            .with_min_child_samples(5)
            .with_seed(19);
        let model = unwrap_ok(HistGbdtRegressor::fit(x.as_ref(), targets, None, &cfg));
        let raw_preds = unwrap_ok(model.predict_multi_raw(x_eval.as_ref()));
        let exp = unwrap_ok(TreeShapExplainer::from_gbdt_regressor(
            &model,
            TreeShapAlgorithm::Auto,
        ));
        let sv = unwrap_ok(exp.shap_values(x_eval.as_ref()));
        check_shap_efficiency(name, &sv, &raw_preds, 1e-11);
        // Dummy feature 4 must have exact 0.0 SHAP attribution.
        for r in 0..sv.n_rows {
            for k in 0..sv.num_outputs {
                assert_eq!(unwrap_ok(sv.row_slice(r, k))[4], 0.0, "{name}: dummy != 0");
            }
        }
    }

    // 2. Binary & Multiclass classifiers + SurvivalCox + SurvivalAft + RandomForests.
    let bin_model = unwrap_ok(HistGbdtClassifier::fit(
        x.as_ref(),
        &y_bin,
        None,
        &GbdtConfig::default()
            .with_loss(GbdtLoss::LogLoss)
            .with_n_estimators(12)
            .with_max_depth(4)
            .with_min_child_samples(5),
    ));
    let bin_exp = unwrap_ok(TreeShapExplainer::from_gbdt_classifier(
        &bin_model,
        TreeShapAlgorithm::Linear,
    ));
    check_shap_efficiency(
        "LogLoss",
        &unwrap_ok(bin_exp.shap_values(x_eval.as_ref())),
        &unwrap_ok(bin_model.predict_raw_matrix(x_eval.as_ref())),
        1e-11,
    );

    let mc_model = unwrap_ok(HistGbdtClassifier::fit(
        x.as_ref(),
        &y_mc,
        None,
        &GbdtConfig::default()
            .with_loss(GbdtLoss::MulticlassSoftmax { n_classes: 3 })
            .with_n_estimators(12)
            .with_max_depth(4)
            .with_min_child_samples(5),
    ));
    let mc_exp = unwrap_ok(TreeShapExplainer::from_gbdt_classifier(
        &mc_model,
        TreeShapAlgorithm::Linear,
    ));
    check_shap_efficiency(
        "Multiclass",
        &unwrap_ok(mc_exp.shap_values(x_eval.as_ref())),
        &unwrap_ok(mc_model.predict_raw_matrix(x_eval.as_ref())),
        1e-11,
    );

    let events: Vec<bool> = (0..n).map(|i| i % 3 != 0).collect();
    let cox_model = unwrap_ok(HistGbdtSurvival::fit_cox(
        x.as_ref(),
        &y_pos,
        &events,
        None,
        &SurvivalGbdtConfig::default()
            .with_n_estimators(12)
            .with_max_depth(4)
            .with_min_child_samples(5),
    ));
    let cox_exp = unwrap_ok(TreeShapExplainer::from_gbdt_survival(
        &cox_model,
        TreeShapAlgorithm::Auto,
    ));
    let cox_raw = unwrap_ok(cox_model.predict_raw(x_eval.as_ref()));
    let cox_mat = Mat::from_fn(cox_raw.len(), 1, |r, _| cox_raw[r]);
    check_shap_efficiency(
        "SurvivalCox",
        &unwrap_ok(cox_exp.shap_values(x_eval.as_ref())),
        &cox_mat,
        1e-11,
    );

    let rf_cfg = ForestConfig {
        n_trees: 16,
        max_depth: 5,
        min_samples_leaf: 3,
        seed: 7,
        ..ForestConfig::default()
    };
    let y_rf_scaled: Vec<f64> = y_real.iter().map(|&v| v * 1e150).collect();
    let rf_reg = unwrap_ok(RandomForestRegressor::fit(
        x.as_ref(),
        &y_rf_scaled,
        None,
        &rf_cfg,
    ));
    let rf_exp = unwrap_ok(TreeShapExplainer::from_random_forest_regressor(
        &rf_reg,
        TreeShapAlgorithm::Linear,
    ));
    let rf_p = unwrap_ok(rf_reg.predict(x_eval.as_ref()));
    let rf_mat = Mat::from_fn(rf_p.len(), 1, |r, _| rf_p[r]);
    check_shap_efficiency(
        "RF_1e150",
        &unwrap_ok(rf_exp.shap_values(x_eval.as_ref())),
        &rf_mat,
        1e-11,
    );

    let rf_cls = unwrap_ok(RandomForestClassifier::fit(
        x.as_ref(),
        &y_bin,
        None,
        &rf_cfg,
    ));
    let rfc_exp = unwrap_ok(TreeShapExplainer::from_random_forest_classifier(
        &rf_cls,
        TreeShapAlgorithm::Linear,
    ));
    let rfc_sv = unwrap_ok(rfc_exp.shap_values(x_eval.as_ref()));
    assert_eq!(rfc_sv.n_rows, x_eval.nrows());

    // 3. Auto vs Linear vs PathDependent parity <= 1e-12 + interaction symmetry & row-sums + background cover.
    let m_sq = unwrap_ok(HistGbdtRegressor::fit(
        x.as_ref(),
        &y_real,
        None,
        &GbdtConfig::default()
            .with_n_estimators(14)
            .with_max_depth(4)
            .with_max_leaves(10)
            .with_min_child_samples(5)
            .with_seed(101),
    ));
    let exp_auto = unwrap_ok(TreeShapExplainer::from_gbdt_regressor(
        &m_sq,
        TreeShapAlgorithm::Auto,
    ));
    let exp_lin = unwrap_ok(TreeShapExplainer::from_gbdt_regressor(
        &m_sq,
        TreeShapAlgorithm::Linear,
    ));
    let exp_pd = unwrap_ok(TreeShapExplainer::from_gbdt_regressor(
        &m_sq,
        TreeShapAlgorithm::PathDependent,
    ));
    let sv_auto = unwrap_ok(exp_auto.shap_values(x_eval.as_ref()));
    let sv_lin = unwrap_ok(exp_lin.shap_values(x_eval.as_ref()));
    let sv_pd = unwrap_ok(exp_pd.shap_values(x_eval.as_ref()));
    for (a, (b, c)) in sv_auto
        .values
        .iter()
        .zip(sv_lin.values.iter().zip(sv_pd.values.iter()))
    {
        assert!((a - b).abs() <= 1e-12);
        assert!((a - c).abs() <= 1e-12);
    }

    let inter = unwrap_ok(exp_lin.shap_interaction_values(x_eval.as_ref()));
    for r in 0..x_eval.nrows() {
        let mat = unwrap_ok(inter.row_matrix(r, 0));
        let main = unwrap_ok(sv_lin.row_slice(r, 0));
        for a in 0..p {
            let mut row_sum = 0.0_f64;
            for b in 0..p {
                assert_eq!(mat[(a, b)].to_bits(), mat[(b, a)].to_bits());
                row_sum += mat[(a, b)];
            }
            assert!((row_sum - main[a]).abs() <= 1e-11);
        }
    }

    let bg = Mat::from_fn(12, p, |r, c| x[(r + 30, c)]);
    let exp_bg = unwrap_ok(TreeShapExplainer::from_gbdt_regressor_with_background(
        &m_sq,
        bg.as_ref(),
        TreeShapAlgorithm::Linear,
    ));
    check_shap_efficiency(
        "bg_cover",
        &unwrap_ok(exp_bg.shap_values(x_eval.as_ref())),
        &unwrap_ok(m_sq.predict_multi_raw(x_eval.as_ref())),
        1e-11,
    );

    // 4. InterventionalTreeShapExplainer matches exact 2^p coalition enumeration on p=5 to <= 1e-12.
    let int_exp = unwrap_ok(InterventionalTreeShapExplainer::from_gbdt_regressor(
        &m_sq,
        bg.as_ref(),
    ));
    let x_small = Mat::from_fn(4, p, |r, c| x[(r, c)]);
    let sv_int = unwrap_ok(int_exp.shap_values(x_small.as_ref()));
    let predict_row = |row: &[f64]| -> f64 {
        let xm = Mat::from_fn(1, p, |_, c| row[c]);
        unwrap_ok(m_sq.predict_raw(xm.as_ref()))[0]
    };
    for r in 0..4 {
        let row_x: Vec<f64> = (0..p).map(|c| x_small[(r, c)]).collect();
        let oracle = brute_force_interventional_shap(&predict_row, &row_x, &bg);
        let got = unwrap_ok(sv_int.row_slice(r, 0));
        for j in 0..p {
            assert!(
                (got[j] - oracle[j]).abs() <= 1e-12,
                "Interventional row {r} feat {j}: got={} oracle={}",
                got[j],
                oracle[j]
            );
        }
    }
}

#[test]
fn wave_a5_survival_cox_aft_fd_fenwick_and_end_to_end() {
    let pool = unwrap_ok(ThreadPool::new(1));
    let det = DeterminismConfig::new().with_deterministic(true);

    // 1. SurvivalCoxObjective finite-difference verification (Efron & Breslow, ties, weights,
    // zero-weight leading/trailing blocks, w=1e200, extreme eta in [-500, 500], GOSS fail-closed).
    let goss_cfg = BoostingConfig::default().with_goss(GossConfig::new(0.2, 0.1));
    assert!(
        SurvivalCoxObjective {
            tie_method: SurvivalTieMethod::Efron,
        }
        .validate_config(&goss_cfg)
        .is_err()
    );

    let cox_times = [1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0];
    let cox_events = [0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let mut cox_packed = Vec::with_capacity(2 * cox_times.len());
    for (&t, &e) in cox_times.iter().zip(cox_events.iter()) {
        cox_packed.push(t);
        cox_packed.push(e);
    }
    let cox_weights = [0.0, 1.5, 2.0, 0.75, 1.25, 3.0, 0.5, 1.0, 2.5, 0.0];
    let cox_scores = [0.4, -0.7, 1.2, -0.3, 0.8, -1.1, 0.2, 0.6, -0.5, 0.9];
    let n_cox = cox_times.len();
    let w_sum: f64 = cox_weights.iter().sum();

    for tie_method in [SurvivalTieMethod::Efron, SurvivalTieMethod::Breslow] {
        let obj = SurvivalCoxObjective { tie_method };
        let targets = TrainingTargets::new_f64(&cox_packed).with_weights_f64(&cox_weights);
        let mut scratch = ObjectiveScratch::new();
        obj.prepare_scratch(n_cox, &mut scratch);
        let mut gh = vec![GradHessF64::new(0.0, 0.0); n_cox];
        unwrap_ok(obj.compute_all_gradients_f64_with_scratch(
            &cox_scores,
            &targets,
            &mut gh,
            &mut scratch,
            &pool,
        ));
        let g_sum: f64 = gh.iter().map(|p| p.grad).sum();
        assert!(
            g_sum.abs() <= 1e-12 * w_sum,
            "Cox {tie_method:?} sum(g_i) = {g_sum:.3e}"
        );
        assert_eq!(gh[0].grad, 0.0);
        assert_eq!(gh[0].hess, 0.0);
        assert_eq!(gh[n_cox - 1].grad, 0.0);
        assert_eq!(gh[n_cox - 1].hess, 0.0);

        let eps = 1e-6_f64;
        let mut gh_p = vec![GradHessF64::new(0.0, 0.0); n_cox];
        let mut gh_m = vec![GradHessF64::new(0.0, 0.0); n_cox];
        for i in 0..n_cox {
            let mut sp = cox_scores;
            let mut sm = cox_scores;
            sp[i] += eps;
            sm[i] -= eps;
            let fp =
                unwrap_ok(obj.eval_loss_with_scratch(&sp, &targets, &det, &mut scratch, &pool))
                    * w_sum;
            let fm =
                unwrap_ok(obj.eval_loss_with_scratch(&sm, &targets, &det, &mut scratch, &pool))
                    * w_sum;
            unwrap_ok(obj.compute_all_gradients_f64_with_scratch(
                &sp,
                &targets,
                &mut gh_p,
                &mut scratch,
                &pool,
            ));
            unwrap_ok(obj.compute_all_gradients_f64_with_scratch(
                &sm,
                &targets,
                &mut gh_m,
                &mut scratch,
                &pool,
            ));
            let g_fd = (fp - fm) / (2.0 * eps);
            let h_fd = (gh_p[i].grad - gh_m[i].grad) / (2.0 * eps);
            assert!(
                (gh[i].grad - g_fd).abs() <= 1e-8,
                "Cox {tie_method:?} grad[{i}]: got={} fd={g_fd}",
                gh[i].grad
            );
            assert!(
                (gh[i].hess - h_fd).abs() <= 1e-8,
                "Cox {tie_method:?} hess[{i}]: got={} fd={h_fd}",
                gh[i].hess
            );
        }

        // Extreme margins eta in [-500, 500] and w = 1e200 stay finite with zero NaN/inf.
        let ext_scores = [
            -500.0, 500.0, -300.0, 450.0, 100.0, -400.0, 0.0, 500.0, -500.0, 200.0,
        ];
        let huge_w: Vec<f64> = cox_weights.iter().map(|&w| w * 1e200).collect();
        let ext_targets = TrainingTargets::new_f64(&cox_packed).with_weights_f64(&huge_w);
        unwrap_ok(obj.compute_all_gradients_f64_with_scratch(
            &ext_scores,
            &ext_targets,
            &mut gh,
            &mut scratch,
            &pool,
        ));
        assert!(
            gh.iter()
                .all(|p| p.grad.is_finite() && p.hess.is_finite() && p.hess >= 0.0)
        );
        let loss_ext = unwrap_ok(obj.eval_loss_with_scratch(
            &ext_scores,
            &ext_targets,
            &det,
            &mut scratch,
            &pool,
        ));
        assert!(loss_ext.is_finite());
    }

    // 2. SurvivalAftObjective central FD across Normal/Logistic/Extreme and all censoring regimes.
    let sigma = 1.25_f64;
    let aft_cases: [(&str, f64, f64, f64); 10] = [
        ("exact_center", 0.5, 1.2, 1.2),
        ("right_center", 0.5, 1.0, f64::INFINITY),
        ("left_center", 0.5, f64::NEG_INFINITY, 1.0),
        ("interval_straddle", 0.5, -0.3, 1.4),
        ("interval_right", 0.0, 1.5, 2.8),
        ("interval_left", 3.0, 0.5, 1.5),
        ("interval_narrow", 0.5, 1.0, 1.0 + 1e-7 * sigma),
        ("right_tail_pos25", -25.0 * sigma, 0.0, f64::INFINITY),
        ("left_tail_neg25", 25.0 * sigma, f64::NEG_INFINITY, 0.0),
        ("interval_far_right", -15.0 * sigma, 0.0, 2.0),
    ];
    for dist in [
        SurvivalAftDist::Normal,
        SurvivalAftDist::Logistic,
        SurvivalAftDist::Extreme,
    ] {
        for &(label, mu, y_l, y_u) in &aft_cases {
            let (l0, g0, h0) = aft_sample_loss_grad_hess(dist, sigma, mu, y_l, y_u);
            assert!(
                l0.is_finite() && g0.is_finite() && h0.is_finite() && h0 >= -1e-12,
                "AFT {dist:?} {label}: non-finite ({l0}, {g0}, {h0})"
            );
            let eps = 1e-5_f64;
            let (lp, gp, _) = aft_sample_loss_grad_hess(dist, sigma, mu + eps, y_l, y_u);
            let (lm, gm, _) = aft_sample_loss_grad_hess(dist, sigma, mu - eps, y_l, y_u);
            let g_fd = (lp - lm) / (2.0 * eps);
            let h_fd = (gp - gm) / (2.0 * eps);
            assert!(
                (g0 - g_fd).abs() <= 1e-7 * g_fd.abs().max(1.0),
                "AFT {dist:?} {label} grad: got={g0:.12e} fd={g_fd:.12e}"
            );
            assert!(
                (h0 - h_fd).abs() <= 1e-5 * h_fd.abs().max(1.0),
                "AFT {dist:?} {label} hess: got={h0:.12e} fd={h_fd:.12e}"
            );
        }
        // Extreme +/-500 tail finiteness (zero NaN/inf).
        for &(mu, y_l, y_u) in &[
            (-500.0, 0.0, 0.0),
            (500.0, 0.0, 0.0),
            (-500.0, 0.0, f64::INFINITY),
            (500.0, 0.0, f64::INFINITY),
            (-500.0, f64::NEG_INFINITY, 0.0),
            (500.0, f64::NEG_INFINITY, 0.0),
            (-500.0, 0.0, 1.0),
            (500.0, 0.0, 1.0),
            (500.0, 0.0, 1e-7),
        ] {
            let (l, g, h) = aft_sample_loss_grad_hess(dist, 1.0, mu, y_l, y_u);
            assert!(
                l.is_finite() && g.is_finite() && h.is_finite(),
                "AFT {dist:?} extreme ({mu}, {y_l}, {y_u}): ({l}, {g}, {h})"
            );
        }
        // Direct SurvivalAftObjective trait check (init_scores, grad_f64, eval_loss, zero weight).
        let aft_obj = SurvivalAftObjective { dist, scale: sigma };
        let packed_aft = [
            0.5_f64,
            0.5,
            1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.2,
            0.2,
            1.4,
        ];
        let aft_w = [1.0, 2.0, 0.5, 0.0];
        let aft_t = TrainingTargets::new_f64(&packed_aft).with_weights_f64(&aft_w);
        unwrap_ok(aft_obj.validate_targets(&aft_t, 4));
        let init_s = unwrap_ok(aft_obj.init_scores(&aft_t, &det, &pool));
        assert_eq!(init_s.len(), 1);
        assert!(init_s[0].is_finite());
        let mut aft_gh = vec![GradHessF64::new(0.0, 0.0); 4];
        let mut aft_sc = ObjectiveScratch::new();
        unwrap_ok(aft_obj.compute_all_gradients_f64_with_scratch(
            &[init_s[0]; 4],
            &aft_t,
            &mut aft_gh,
            &mut aft_sc,
            &pool,
        ));
        assert_eq!(aft_gh[3].grad, 0.0);
        assert_eq!(aft_gh[3].hess, 0.0);
        assert!(
            aft_gh
                .iter()
                .all(|p| p.grad.is_finite() && p.hess.is_finite())
        );
        let aft_loss = unwrap_ok(aft_obj.eval_loss_with_scratch(
            &[init_s[0]; 4],
            &aft_t,
            &det,
            &mut aft_sc,
            &pool,
        ));
        assert!(aft_loss.is_finite());
    }

    // 3. HarrellCIndexMetric matches O(N^2) brute-force weighted oracle to <= 1e-14 under ties & 1e100 weights.
    let c_times = [1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0];
    let c_events = [
        true, false, true, true, false, true, true, false, true, false,
    ];
    let c_scores = [2.0, 1.0, 1.0, 0.5, 0.5, -0.5, -1.0, -1.0, -2.0, -2.0];
    let c_weights: Vec<f64> = [1.0, 2.0, 0.5, 3.0, 1.5, 0.25, 4.0, 1.0, 2.0, 0.75]
        .iter()
        .map(|&w| w * 1e100)
        .collect();
    let mut c_packed = Vec::with_capacity(2 * c_times.len());
    for (&t, &ev) in c_times.iter().zip(c_events.iter()) {
        c_packed.push(t);
        c_packed.push(if ev { 1.0 } else { 0.0 });
    }
    let eval_t = EvalTargets {
        targets: FloatSlice::F64(&c_packed),
        weights: Some(FloatSlice::F64(&c_weights)),
        groups: None,
        row_indices: None,
    };
    let mut es = EvalScratch::new();
    for higher_is_risk in [true, false] {
        let metric = HarrellCIndexMetric {
            higher_score_is_risk: higher_is_risk,
        };
        metric.prepare_eval_scratch(c_times.len(), &mut es);
        let got = unwrap_ok(metric.evaluate_with_eval_scratch(&c_scores, &eval_t, &mut es, &pool));
        let unit_w: Vec<f64> = c_weights.iter().map(|&w| w * 1e-100).collect();
        let want = brute_force_c_index(&c_times, &c_events, &c_scores, &unit_w, higher_is_risk);
        assert!(
            (got - want).abs() <= 1e-14,
            "HarrellCIndex (higher_is_risk={higher_is_risk}): got={got:.16} want={want:.16}"
        );
    }

    // 4. End-to-end HistGbdtSurvival Cox & AFT fits, Predictable, early stopping, and serde.
    let mut rng = SoRng::seed(44_004);
    let n = 220usize;
    let x = Mat::from_fn(n, 4, |_, _| rng.standard_normal());
    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    for i in 0..n {
        let eta = 1.2 * x[(i, 0)] - 0.9 * x[(i, 1)];
        let u = rng.next_f64().clamp(1e-9, 1.0 - 1e-9);
        let t_ev = (-u.ln() / eta.exp()).max(1e-4);
        let c_t = (-rng.next_f64().clamp(1e-9, 1.0 - 1e-9).ln() * 3.0).max(1e-4);
        times.push(t_ev.min(c_t));
        events.push(t_ev <= c_t);
    }
    let cox_cfg = SurvivalGbdtConfig::default()
        .with_loss(SurvivalGbdtLoss::Cox {
            tie_method: SurvivalTieMethod::Efron,
        })
        .with_n_estimators(35)
        .with_learning_rate(0.1)
        .with_max_depth(4)
        .with_min_child_samples(5)
        .with_early_stopping_rounds(Some(10))
        .with_seed(7);
    let m_cox = unwrap_ok(HistGbdtSurvival::fit_cox(
        x.as_ref(),
        &times,
        &events,
        None,
        &cox_cfg,
    ));
    let c_idx = unwrap_ok(m_cox.c_index(x.as_ref(), &times, &events, None));
    assert!(c_idx > 0.78, "SurvivalCox C-index too low: {c_idx:.4}");
    let p_cox = unwrap_ok(Predictable::predict(&m_cox, &x.as_ref()));
    let hr_cox = unwrap_ok(m_cox.predict_risk(x.as_ref()));
    for i in 0..n {
        assert!((p_cox[i].exp() - hr_cox[i]).abs() <= 1e-12 * hr_cox[i].max(1.0));
    }
    let cox_json = unwrap_ok(serde_json::to_string(&m_cox));
    let cox_rt: HistGbdtSurvival = unwrap_ok(serde_json::from_str(&cox_json));
    assert_eq!(
        unwrap_ok(m_cox.predict_raw(x.as_ref())),
        unwrap_ok(cox_rt.predict_raw(x.as_ref()))
    );

    let lower = times.clone();
    let upper: Vec<f64> = times
        .iter()
        .zip(events.iter())
        .map(|(&t, &ev)| if ev { t } else { f64::INFINITY })
        .collect();
    for dist in [
        SurvivalAftDist::Normal,
        SurvivalAftDist::Logistic,
        SurvivalAftDist::Extreme,
    ] {
        let aft_cfg = SurvivalGbdtConfig::default()
            .with_loss(SurvivalGbdtLoss::Aft { dist, scale: 0.8 })
            .with_n_estimators(30)
            .with_max_depth(4)
            .with_min_child_samples(5)
            .with_early_stopping_rounds(Some(8))
            .with_seed(13);
        let m_aft = unwrap_ok(HistGbdtSurvival::fit_aft(
            x.as_ref(),
            &lower,
            &upper,
            None,
            &aft_cfg,
        ));
        let c_aft = unwrap_ok(m_aft.c_index(x.as_ref(), &times, &events, None));
        assert!(
            c_aft > 0.72,
            "SurvivalAft {dist:?} C-index too low: {c_aft:.4}"
        );
        let t_pred = unwrap_ok(m_aft.predict(x.as_ref()));
        assert!(t_pred.iter().all(|&t| t.is_finite() && t > 0.0));
    }
}
