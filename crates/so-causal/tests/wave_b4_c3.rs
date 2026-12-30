//! Comprehensive integration tests for Wave B4 (`PropensityProcessor`, `DoubleML+`,
//! `EconML+` + AutoInfer 2.0) and Wave C3 (Causal Discovery + `DoWhy.gcm`).

use so_causal::{
    AnomalyAttributionConfig, AnomalyScorer, CausalGraph, CausalMechanismSpec, CiTest, Cpdag,
    Dagma, DidControlGroup, DidPrePeriodMode, DidScoreKind, DirectLingam, DiscoveryGraph,
    DistributionChangeConfig, DistributionChangeMetric, DmlApos, DmlCvar, DmlDidMulti, DmlLplr,
    DmlLpq, DmlPlpr, DmlPq, DmlQte, DynamicDml, Endpoint, FciAlgorithm, GesAlgorithm, GesScore,
    IntrinsicInfluenceConfig, IntrinsicMetric, LplrScore, OrthoIv, PcAlgorithm, PlprTransform,
    PropensityCalibration, PropensityConfig, PropensityProcessor, PropensityTrim, QteMethod,
    RScorer, StructuralCausalModel, attribute_anomalies, ci_test, distribution_change_attribution,
    intrinsic_causal_influence, orientation_f1, skeleton_f1, structural_hamming_distance,
    varsortability,
};
use so_core::{ConfigBuilder, SoError, SoRng};
use so_infer::{InferenceRequest, InferenceVcov, Sample};
use so_learners::{GbdtConfig, PenalizedLogitLearner, RidgeLearner};
use so_linalg::Mat;
use so_special::expit;

fn sample_unit_ids(n: usize) -> Vec<i64> {
    (0..n).map(|i| i as i64).collect()
}

// ============================================================================
// Wave B4: PropensityProcessor
// ============================================================================

#[test]
fn propensity_processor_calibrations_trims_hajek_and_ess() {
    let mut rng = SoRng::seed(101);
    let n = 600usize;
    let mut e_raw = Vec::with_capacity(n);
    let mut d = Vec::with_capacity(n);
    for _ in 0..n {
        let z = rng.standard_normal();
        let p_true = expit(0.7 * z);
        // Deliberately miscalibrated raw score (over-confident)
        let p_raw = expit(1.5 * z + 0.25);
        e_raw.push(p_raw);
        d.push(if rng.next_f64() < p_true { 1.0 } else { 0.0 });
    }

    // 1. Platt in-sample + Crump trim + Hájek IPW normalization
    let cfg_platt = PropensityConfig::builder()
        .with_calibration(PropensityCalibration::Platt { cv: false })
        .with_trim(PropensityTrim::Crump)
        .with_clip(0.02)
        .with_normalize_ipw(true)
        .build()
        .unwrap();
    let res_platt = PropensityProcessor::process(&e_raw, &d, None, &cfg_platt).unwrap();
    assert!(res_platt.platt_params.is_some());
    assert!(res_platt.n_kept > 0 && res_platt.n_kept + res_platt.n_trimmed == n);
    assert!(res_platt.ess_treated > 10.0 && res_platt.ess_control > 10.0);
    assert!((res_platt.ess_ate - (res_platt.ess_treated + res_platt.ess_control)).abs() < 1e-12);
    assert!(res_platt.ess_overlap > 10.0);

    // Exact Hájek unity on retained subset S: (1/|S|) sum_{i in S} D_i / e_norm_i == 1
    let mut sum1 = 0.0_f64;
    let mut sum0 = 0.0_f64;
    for i in 0..n {
        if res_platt.keep_mask[i] {
            if d[i] >= 0.5 {
                sum1 += 1.0 / res_platt.processed[i];
            } else {
                sum0 += 1.0 / (1.0 - res_platt.processed[i]);
            }
        }
    }
    assert!((sum1 / (res_platt.n_kept as f64) - 1.0).abs() < 1e-10);
    assert!((sum0 / (res_platt.n_kept as f64) - 1.0).abs() < 1e-10);

    // 2. Isotonic CV calibration + Quantile trim
    let cfg_iso = PropensityConfig::builder()
        .with_calibration(PropensityCalibration::Isotonic { cv: true })
        .with_trim(PropensityTrim::Quantile(0.05))
        .with_clip(0.01)
        .with_normalize_ipw(false)
        .build()
        .unwrap();
    let res_iso = PropensityProcessor::process(&e_raw, &d, None, &cfg_iso).unwrap();
    assert!(res_iso.n_trimmed > 0);
    assert!(res_iso.summary().contains("PropensityResult"));

    // 3. Fixed trim
    let cfg_fix = PropensityConfig::builder()
        .with_trim(PropensityTrim::Fixed(0.1))
        .build()
        .unwrap();
    let res_fix = PropensityProcessor::process(&e_raw, &d, None, &cfg_fix).unwrap();
    assert!((res_fix.trim_bounds.0 - 0.1).abs() < 1e-12);
    assert!((res_fix.trim_bounds.1 - 0.9).abs() < 1e-12);
}

// ============================================================================
// Wave B4: DoubleML+ Estimators + AutoInfer 2.0
// ============================================================================

#[test]
fn dml_lplr_recovers_log_odds_and_emits_exact_autoinfer() {
    let mut rng = SoRng::seed(202);
    let n = 800usize;
    let p = 5usize;
    let theta_true = 0.8_f64;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let x0 = x[(i, 0)];
        let x1 = x[(i, 1)];
        let di = 0.5 * x0 - 0.4 * x1 + 0.8 * rng.standard_normal();
        let prob = expit(theta_true * di + 0.5 * x0 - 0.3 * x1);
        let yi = if rng.next_f64() < prob { 1.0 } else { 0.0 };
        d.push(di);
        y.push(yi);
    }

    let clf = PenalizedLogitLearner {
        lambda: Some(0.05),
        alpha: 0.0,
        ..PenalizedLogitLearner::default()
    };
    let reg = RidgeLearner {
        lambda: Some(0.2),
        ..RidgeLearner::default()
    };

    for score in [LplrScore::NuisanceSpace, LplrScore::Instrument] {
        let cfg = DmlLplr::builder()
            .with_score(score)
            .with_n_folds(3)
            .with_n_folds_inner(3)
            .with_seed(42)
            .build()
            .unwrap();
        let res = DmlLplr::fit(&y, &d, x.as_ref(), &clf, &reg, &reg, &reg, &cfg).unwrap();
        assert!(
            (res.estimate() - theta_true).abs() < 0.35,
            "score={score:?} coef={:.4} vs {theta_true}",
            res.estimate()
        );
        assert!(res.se() > 0.0 && res.se().is_finite());

        // AutoInfer 2.0 exact HC0 SE parity
        let sample = Sample::new(&sample_unit_ids(n), None).unwrap();
        let est = res.to_estimate(&sample).unwrap();
        let inf = est
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap();
        assert!((inf.estimate - res.estimate()).abs() < 1e-12);
        assert!((inf.std_error.unwrap() - res.se()).abs() < 1e-10);
    }
}

#[test]
fn dml_plpr_transforms_and_autoinfer_cr0() {
    let mut rng = SoRng::seed(303);
    let n_units = 80usize;
    let t_per = 4usize;
    let n = n_units * t_per + 2; // include 2 singleton units to test dropping
    let p = 3usize;
    let theta_true = 1.75_f64;

    let mut y = Vec::with_capacity(n);
    let mut d_vec = Vec::with_capacity(n);
    let mut x_rows = Vec::with_capacity(n);
    let mut unit_ids = Vec::with_capacity(n);
    let mut time_ids = Vec::with_capacity(n);

    for u in 0..n_units {
        let alpha_u = rng.standard_normal();
        for t in 0..t_per {
            let x0 = 0.5 * alpha_u + rng.standard_normal();
            let x1 = rng.standard_normal();
            let x2 = rng.standard_normal();
            let di = 0.6 * alpha_u + 0.5 * x0 - 0.3 * x1 + 0.6 * rng.standard_normal();
            let yi = alpha_u + theta_true * di + 0.8 * x0 - 0.4 * x1 + 0.4 * rng.standard_normal();
            y.push(yi);
            d_vec.push(di);
            x_rows.push([x0, x1, x2]);
            unit_ids.push(u);
            time_ids.push(t as i64);
        }
    }
    // Append 2 singleton units
    for s in 0..2 {
        y.push(1.0);
        d_vec.push(0.5);
        x_rows.push([0.1, -0.2, 0.3]);
        unit_ids.push(n_units + s);
        time_ids.push(0);
    }

    let d_mat = Mat::from_fn(n, 1, |i, _| d_vec[i]);
    let x_mat = Mat::from_fn(n, p, |i, j| x_rows[i][j]);
    let ridge = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };

    for transform in [
        PlprTransform::Within,
        PlprTransform::FirstDiff,
        PlprTransform::CreMundlak,
        PlprTransform::CreNormal,
    ] {
        let cfg = DmlPlpr::builder()
            .with_transform(transform)
            .with_n_folds(4)
            .with_seed(17)
            .build()
            .unwrap();
        let res = DmlPlpr::fit(
            &y,
            d_mat.as_ref(),
            x_mat.as_ref(),
            &unit_ids,
            &time_ids,
            &ridge,
            &ridge,
            &cfg,
        )
        .unwrap();
        assert!(
            (res.estimate() - theta_true).abs() < 0.25,
            "transform={transform:?} coef={:.4} vs {theta_true}",
            res.estimate()
        );

        let cl_i64: Vec<i64> = unit_ids.iter().map(|&u| u as i64).collect();
        let sample = Sample::new(&sample_unit_ids(n), Some(&cl_i64)).unwrap();
        let est = res.to_estimate(&sample).unwrap();
        let inf = est
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap();
        assert!((inf.estimate - res.estimate()).abs() < 1e-12);
        assert!(inf.std_error.unwrap().is_finite() && inf.std_error.unwrap() > 0.0);
    }
}

#[test]
fn dml_pq_lpq_cvar_qte_and_constant_y_guard() {
    let mut rng = SoRng::seed(404);
    let n = 800usize;
    let p = 4usize;
    let shift = 2.0_f64;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut z = Vec::with_capacity(n);
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);

    for i in 0..n {
        let x0 = x[(i, 0)];
        let zi = if rng.next_f64() < expit(0.3 * x0) {
            1.0
        } else {
            0.0
        };
        // Strong compliance: P(D=1|Z=1) ~ 0.85, P(D=1|Z=0) ~ 0.15
        let pd = expit(-1.8 + 3.6 * zi + 0.3 * x0);
        let di = if rng.next_f64() < pd { 1.0 } else { 0.0 };
        let yi = 0.6 * x0 + shift * di + rng.standard_normal();
        z.push(zi);
        d.push(di);
        y.push(yi);
    }

    let clf = PenalizedLogitLearner {
        lambda: Some(0.05),
        alpha: 0.0,
        ..PenalizedLogitLearner::default()
    };
    let reg = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };

    let q_cfg = DmlPq::builder()
        .with_quantile(0.5)
        .with_treatment_level(1)
        .with_n_folds(3)
        .with_seed(42)
        .build()
        .unwrap();
    let pq1 = DmlPq::fit(&y, &d, x.as_ref(), &clf, &clf, &q_cfg).unwrap();
    assert!((pq1.estimate() - shift).abs() < 0.35);

    let cvar_cfg = DmlCvar::builder()
        .with_quantile(0.5)
        .with_treatment_level(1)
        .with_n_folds(3)
        .with_seed(42)
        .build()
        .unwrap();
    let cvar1 = DmlCvar::fit(&y, &d, x.as_ref(), &reg, &clf, &cvar_cfg).unwrap();
    // E[Y(1) | Y(1) >= median] for N(shift, ~1.36) is roughly shift + 0.8 * sd ~ 2.93
    assert!(cvar1.estimate() > shift + 0.4 && cvar1.estimate() < shift + 1.6);

    let lpq1 = DmlLpq::fit(&y, &d, &z, x.as_ref(), &clf, &clf, &clf, &q_cfg).unwrap();
    assert!((lpq1.estimate() - shift).abs() < 0.6);

    // Synchronized QTE across [0.25, 0.5, 0.75]
    let qte_cfg = DmlQte::builder()
        .with_quantiles(vec![0.25, 0.5, 0.75])
        .with_method(QteMethod::Pq)
        .with_n_folds(3)
        .with_seed(42)
        .build()
        .unwrap();
    let qte = DmlQte::fit(
        &y,
        &d,
        x.as_ref(),
        None,
        Some(&clf),
        None,
        &clf,
        None,
        &qte_cfg,
    )
    .unwrap();
    assert_eq!(qte.coef.len(), 3);
    for &delta in &qte.coef {
        assert!((delta - shift).abs() < 0.45, "qte delta={delta:.3}");
    }

    let sample = Sample::new(&sample_unit_ids(n), None).unwrap();
    let ev = qte.to_estimate_vec(&sample).unwrap();
    assert_eq!(ev.len(), 3);

    // Constant Y must fail closed (#149 #4) with NumericalInstability
    let y_const = vec![3.14; n];
    let err = DmlPq::fit(&y_const, &d, x.as_ref(), &clf, &clf, &q_cfg);
    assert!(matches!(err, Err(SoError::NumericalInstability(_))));
}

#[test]
fn dml_apos_and_did_multi_and_autoinfer_vec() {
    let mut rng = SoRng::seed(505);
    let n = 900usize;
    let p = 4usize;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let arm_effects = [1.0_f64, 2.5, 4.0];
    for i in 0..n {
        let u = rng.next_f64();
        let arm = if u < 0.34 {
            0usize
        } else if u < 0.67 {
            1usize
        } else {
            2usize
        };
        let yi = arm_effects[arm] + 0.7 * x[(i, 0)] - 0.5 * x[(i, 1)] + 0.5 * rng.standard_normal();
        d.push(arm);
        y.push(yi);
    }

    let reg = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };
    let clf = PenalizedLogitLearner {
        lambda: Some(0.05),
        alpha: 0.0,
        ..PenalizedLogitLearner::default()
    };
    let apos_cfg = DmlApos::builder()
        .with_n_folds(3)
        .with_seed(42)
        .build()
        .unwrap();
    let apos = DmlApos::fit(&y, &d, x.as_ref(), &[0, 1, 2], &reg, &clf, &apos_cfg).unwrap();
    for (k, &truth) in arm_effects.iter().enumerate() {
        assert!((apos.result.coef[k] - truth).abs() < 0.25);
    }
    let contrast = apos.causal_contrast(0).unwrap();
    assert!((contrast.coef[0] - 1.5).abs() < 0.25);
    assert!((contrast.coef[1] - 3.0).abs() < 0.25);

    let sample = Sample::new(&sample_unit_ids(n), None).unwrap();
    let ev = apos.to_estimate_vec(&sample).unwrap();
    assert_eq!(ev.len(), 3);

    // DmlDidMulti staggered panel (3 periods: 0, 1, 2; cohorts None, Some(1), Some(2))
    let n_id = 300usize;
    let t_periods = [0_i64, 1, 2];
    let x_p = Mat::from_fn(n_id, 2, |_, _| rng.standard_normal());
    let mut cohorts = Vec::with_capacity(n_id);
    let mut y_panel = Mat::<f64>::zeros(n_id, 3);
    for i in 0..n_id {
        let coh = if i < 100 {
            None
        } else if i < 200 {
            Some(1_i64)
        } else {
            Some(2_i64)
        };
        cohorts.push(coh);
        let fe = 0.5 * x_p[(i, 0)];
        for (t_idx, &t_val) in t_periods.iter().enumerate() {
            let trend = 0.3 * (t_val as f64) + 0.2 * (t_val as f64) * x_p[(i, 1)];
            let te = match coh {
                Some(g) if t_val >= g => 2.0,
                _ => 0.0,
            };
            y_panel[(i, t_idx)] = fe + trend + te + 0.4 * rng.standard_normal();
        }
    }

    for ctrl in [
        DidControlGroup::NeverTreated,
        DidControlGroup::NotYetTreated,
    ] {
        let did_cfg = DmlDidMulti::builder()
            .with_control_group(ctrl)
            .with_pre_period_mode(DidPrePeriodMode::Standard)
            .with_score(DidScoreKind::Observational)
            .with_n_folds(3)
            .with_seed(42)
            .build()
            .unwrap();
        let did_res = DmlDidMulti::fit(
            y_panel.as_ref(),
            &t_periods,
            &cohorts,
            x_p.as_ref(),
            &reg,
            &clf,
            &did_cfg,
        )
        .unwrap();
        let ev_study = did_res.aggregate_event_study().unwrap();
        let grp_agg = did_res.aggregate_group().unwrap();
        let cal_agg = did_res.aggregate_calendar().unwrap();
        assert!(!ev_study.coef.is_empty());
        for &g_est in &grp_agg.coef {
            assert!((g_est - 2.0).abs() < 0.35, "did group est={g_est:.3}");
        }
        for &c_est in &cal_agg.coef {
            assert!((c_est - 2.0).abs() < 0.35, "did cal est={c_est:.3}");
        }
        let s_did = Sample::new(&sample_unit_ids(n_id), None).unwrap();
        let did_ev = did_res.to_estimate_vec(&s_did).unwrap();
        assert_eq!(did_ev.len(), did_res.cells.len());
    }
}

#[test]
fn ortho_iv_dynamic_dml_and_r_scorer() {
    let mut rng = SoRng::seed(606);
    let n = 600usize;
    let x_het = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
    let w_ctrl = Mat::from_fn(n, 3, |_, _| rng.standard_normal());
    let z_mat = Mat::from_fn(n, 2, |i, j| 0.3 * w_ctrl[(i, j)] + rng.standard_normal());
    let mut t_vec = Vec::with_capacity(n);
    let mut y_vec = Vec::with_capacity(n);
    for i in 0..n {
        let u_conf = rng.standard_normal();
        let ti = 0.8 * z_mat[(i, 0)] + 0.4 * z_mat[(i, 1)] + 0.5 * w_ctrl[(i, 0)] + 0.7 * u_conf;
        let tau = 1.5 + 0.9 * x_het[(i, 0)] - 0.6 * x_het[(i, 1)];
        let yi = tau * ti + 0.8 * w_ctrl[(i, 0)] - 0.5 * w_ctrl[(i, 1)]
            + 0.7 * u_conf
            + 0.3 * rng.standard_normal();
        t_vec.push(ti);
        y_vec.push(yi);
    }
    let t_mat = Mat::from_fn(n, 1, |i, _| t_vec[i]);
    let ridge = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };

    for proj in [false, true] {
        let cfg = OrthoIv::builder()
            .with_projection(proj)
            .with_n_folds(3)
            .with_seed(42)
            .build()
            .unwrap();
        let res = OrthoIv::fit(
            &y_vec,
            t_mat.as_ref(),
            z_mat.as_ref(),
            x_het.as_ref(),
            Some(w_ctrl.as_ref()),
            &ridge,
            &ridge,
            &ridge,
            &cfg,
        )
        .unwrap();
        assert!((res.result.coef[0] - 1.5).abs() < 0.3);
        assert!((res.result.coef[1] - 0.9).abs() < 0.3);
        assert!((res.result.coef[2] + 0.6).abs() < 0.3);
        let eff = res.effect(x_het.as_ref()).unwrap();
        assert_eq!(eff.nrows(), n);
        let sample = Sample::new(&sample_unit_ids(n), None).unwrap();
        let _ = res.to_estimate_vec(&sample).unwrap();
    }

    // DynamicDml: 2 periods (t=0, t=1), constant dynamic effects theta_0 = 1.2, theta_1 = 2.0
    let ng = 400usize;
    let x0 = Mat::from_fn(ng, 2, |_, _| rng.standard_normal());
    let mut t0 = Mat::<f64>::zeros(ng, 1);
    let mut x1 = Mat::<f64>::zeros(ng, 2);
    let mut t1 = Mat::<f64>::zeros(ng, 1);
    let mut y_final = Vec::with_capacity(ng);
    for u in 0..ng {
        let t0_u = 0.5 * x0[(u, 0)] + rng.standard_normal();
        let x1_0 = 0.4 * x0[(u, 0)] + 0.6 * t0_u + 0.5 * rng.standard_normal();
        let x1_1 = 0.3 * x0[(u, 1)] + 0.5 * rng.standard_normal();
        let t1_u = 0.5 * x1_0 + 0.4 * t0_u + rng.standard_normal();
        // Direct effect of t0 on y is 1.2, plus indirect through x1_0 (0.6 * 0.5 = 0.3) -> total = 1.5
        let y_u =
            1.2 * t0_u + 2.0 * t1_u + 0.5 * x1_0 + 0.4 * x0[(u, 0)] + 0.4 * rng.standard_normal();
        t0[(u, 0)] = t0_u;
        x1[(u, 0)] = x1_0;
        x1[(u, 1)] = x1_1;
        t1[(u, 0)] = t1_u;
        y_final.push(y_u);
    }
    let dyn_cfg = DynamicDml::builder()
        .with_fit_intercept(true)
        .with_n_folds(4)
        .with_seed(42)
        .build()
        .unwrap();
    let dyn_res = DynamicDml::fit(
        &y_final,
        &[t0.as_ref(), t1.as_ref()],
        &[x0.as_ref(), x1.as_ref()],
        &ridge,
        &ridge,
        &dyn_cfg,
    )
    .unwrap();
    // Period 0 intercept ~ 1.5, Period 1 intercept ~ 2.0
    assert!((dyn_res.result.coef[0] - 1.5).abs() < 0.3);
    assert!((dyn_res.result.coef[3] - 2.0).abs() < 0.3);
    let pe1 = dyn_res.period_effect(1, x0.as_ref()).unwrap();
    assert_eq!(pe1.nrows(), ng);
    let s_dyn = Sample::new(&sample_unit_ids(ng), None).unwrap();
    let _ = dyn_res.to_estimate_vec(&s_dyn).unwrap();

    // RScorer: true CATE must strictly outperform constant and inverted CATEs
    let scorer_cfg = RScorer::builder()
        .with_n_folds(3)
        .with_seed(42)
        .build()
        .unwrap();
    let scorer = RScorer::fit(
        &y_vec,
        t_mat.as_ref(),
        x_het.as_ref(),
        &ridge,
        &ridge,
        &scorer_cfg,
    )
    .unwrap();
    let true_cate = Mat::from_fn(n, 1, |i, _| 1.5 + 0.9 * x_het[(i, 0)] - 0.6 * x_het[(i, 1)]);
    let bad_cate = Mat::from_fn(n, 1, |i, _| 1.5 - 0.9 * x_het[(i, 0)] + 0.6 * x_het[(i, 1)]);
    let sr = scorer
        .score(
            &["true_cate", "bad_cate"],
            &[true_cate.as_ref(), bad_cate.as_ref()],
        )
        .unwrap();
    assert_eq!(sr.best_index, 0);
    assert!(sr.scores[0] > sr.scores[1]);
    let pse = sr.paired_diff_se(0, 1).unwrap();
    assert!(pse > 0.0 && pse.is_finite());
    let w_ens = sr.softmax_weights(5.0).unwrap();
    assert!(w_ens[0] > w_ens[1] && (w_ens[0] + w_ens[1] - 1.0).abs() < 1e-12);
    let s_r = Sample::new(&sample_unit_ids(n), None).unwrap();
    let _ = sr.to_estimate_vec(&s_r).unwrap();
}

// ============================================================================
// Wave C3: Causal Discovery (CiTest, PC, FCI, GES, DirectLiNGAM, DAGMA)
// ============================================================================

#[test]
fn ci_tests_and_pc_ges_fci_recover_v_structure() {
    // True DAG: X0 -> X2 <- X1, X2 -> X3
    let mut rng = SoRng::seed(707);
    let n = 1500usize;
    let mut data = Mat::<f64>::zeros(n, 4);
    for i in 0..n {
        let x0 = rng.standard_normal();
        let x1 = rng.standard_normal();
        let x2 = 0.85 * x0 + 0.85 * x1 + 0.5 * rng.standard_normal();
        let x3 = 0.9 * x2 + 0.5 * rng.standard_normal();
        data[(i, 0)] = x0;
        data[(i, 1)] = x1;
        data[(i, 2)] = x2;
        data[(i, 3)] = x3;
    }

    // CI tests check: X0 _|_ X1 unconditionally, dependent given X2; X0 _|_ X3 | X2
    let p_01 = ci_test(data.as_ref(), 0, 1, &[], CiTest::FisherZ)
        .unwrap()
        .p_value;
    let p_01_2 = ci_test(data.as_ref(), 0, 1, &[2], CiTest::FisherZ)
        .unwrap()
        .p_value;
    let p_03_2 = ci_test(data.as_ref(), 0, 3, &[2], CiTest::FisherZ)
        .unwrap()
        .p_value;
    assert!(p_01 > 0.05 && p_01_2 < 1e-4 && p_03_2 > 0.05);

    // KCI and RCIT on smaller subsample
    let sub = Mat::from_fn(200, 4, |i, j| data[(i, j)]);
    let kci_ind = ci_test(sub.as_ref(), 0, 3, &[2], CiTest::Kci { gamma: None }).unwrap();
    let kci_dep = ci_test(sub.as_ref(), 0, 2, &[], CiTest::Kci { gamma: None }).unwrap();
    assert!(kci_dep.p_value < 0.05 && kci_ind.p_value > 0.01);

    let rcit_ind = ci_test(
        data.as_ref(),
        0,
        3,
        &[2],
        CiTest::Rcit {
            num_f: 15,
            seed: 42,
        },
    )
    .unwrap();
    let rcit_dep = ci_test(
        data.as_ref(),
        0,
        2,
        &[],
        CiTest::Rcit {
            num_f: 15,
            seed: 42,
        },
    )
    .unwrap();
    assert!(rcit_dep.p_value < 0.05 && rcit_ind.p_value > 0.01);

    // Discrete Gsq test
    let disc = Mat::from_fn(n, 4, |i, j| if data[(i, j)] >= 0.0 { 1.0 } else { 0.0 });
    let gsq_dep = ci_test(disc.as_ref(), 0, 2, &[], CiTest::Gsq).unwrap();
    let gsq_ind = ci_test(disc.as_ref(), 0, 1, &[], CiTest::Gsq).unwrap();
    assert!(gsq_dep.p_value < 0.01 && gsq_ind.p_value > 0.05);

    let truth_dag = Cpdag::from_directed_edges(
        vec!["X0".into(), "X1".into(), "X2".into(), "X3".into()],
        &[(0, 2), (1, 2), (2, 3)],
    )
    .unwrap();
    let truth_g = DiscoveryGraph::Cpdag(truth_dag);

    // Stable-PC recovers exact CPDAG (SHD = 0)
    let pc_cfg = PcAlgorithm::builder().with_alpha(0.01).build().unwrap();
    let pc_res = PcAlgorithm::fit(data.as_ref(), None, &pc_cfg).unwrap();
    assert_eq!(
        structural_hamming_distance(&pc_res.graph, &truth_g).unwrap(),
        0
    );
    assert!((skeleton_f1(&pc_res.graph, &truth_g).unwrap() - 1.0).abs() < 1e-12);
    assert!((orientation_f1(&pc_res.graph, &truth_g).unwrap() - 1.0).abs() < 1e-12);

    // GES (BIC) recovers exact CPDAG (SHD = 0)
    let ges_cfg = GesAlgorithm::builder()
        .with_score(GesScore::Bic {
            penalty_discount: 0.5,
        })
        .build()
        .unwrap();
    let ges_res = GesAlgorithm::fit(data.as_ref(), None, &ges_cfg).unwrap();
    assert_eq!(
        structural_hamming_distance(&ges_res.graph, &truth_g).unwrap(),
        0
    );

    // FCI recovers PAG with collider arrowheads 0 *-> 2 <-* 1 and directed 2 -> 3
    let fci_cfg = FciAlgorithm::builder().with_alpha(0.01).build().unwrap();
    let fci_res = FciAlgorithm::fit(data.as_ref(), None, &fci_cfg).unwrap();
    if let DiscoveryGraph::Pag(ref pag) = fci_res.graph {
        assert_eq!(pag.endpoint_at(0, 2), Endpoint::Arrow);
        assert_eq!(pag.endpoint_at(1, 2), Endpoint::Arrow);
        assert_eq!(pag.endpoint_at(2, 3), Endpoint::Arrow);
        assert_eq!(pag.endpoint_at(3, 2), Endpoint::Tail);
    } else {
        panic!("expected Pag from FciAlgorithm");
    }
}

#[test]
fn direct_lingam_dagma_and_varsortability_guard() {
    // Non-Gaussian SEM (Uniform noise): X0 -> X1 -> X2, X0 -> X2
    let mut rng = SoRng::seed(808);
    let n = 1200usize;
    let mut x = Mat::<f64>::zeros(n, 3);
    for i in 0..n {
        let e0 = (rng.next_f64() - 0.5) * 3.464_101_6;
        let e1 = (rng.next_f64() - 0.5) * 3.464_101_6;
        let e2 = (rng.next_f64() - 0.5) * 3.464_101_6;
        let x0 = e0;
        let x1 = 0.8 * x0 + e1;
        let x2 = 0.7 * x1 + 0.6 * x0 + e2;
        x[(i, 0)] = x0;
        x[(i, 1)] = x1;
        x[(i, 2)] = x2;
    }

    // DirectLiNGAM recovers exact topological order [0, 1, 2]
    let dl_cfg = DirectLingam::builder()
        .with_weight_threshold(0.1)
        .build()
        .unwrap();
    let dl_res = DirectLingam::fit(x.as_ref(), None, &dl_cfg).unwrap();
    assert_eq!(dl_res.causal_order, Some(vec![0, 1, 2]));
    let w_dl = dl_res.weights.as_ref().unwrap();
    assert!((w_dl[(0, 1)] - 0.8).abs() < 0.15);
    assert!((w_dl[(1, 2)] - 0.7).abs() < 0.15);
    assert!((w_dl[(0, 2)] - 0.6).abs() < 0.15);

    // DAGMA recovers DAG with exact zero diagonal & exact varsortability == 0.5 when standardized
    let dagma_cfg = Dagma::builder()
        .with_lambda1(0.02)
        .with_w_threshold(0.25)
        .with_standardize_inputs(true)
        .build()
        .unwrap();
    let dagma_res = Dagma::fit(x.as_ref(), None, &dagma_cfg).unwrap();
    assert!(dagma_res.standardize_inputs);
    assert!((dagma_res.varsortability - 0.5).abs() < 1e-12);
    let w_dag = dagma_res.weights.as_ref().unwrap();
    for i in 0..3 {
        assert_eq!(w_dag[(i, i)], 0.0);
    }
    let truth_dag = DiscoveryGraph::Dag(
        Cpdag::from_directed_edges(
            vec!["X0".into(), "X1".into(), "X2".into()],
            &[(0, 1), (1, 2), (0, 2)],
        )
        .unwrap(),
    );
    assert!(skeleton_f1(&dagma_res.graph, &truth_dag).unwrap() >= 0.8);

    // Raw unstandardized SEM has high varsortability (> 0.8)
    let vs_raw = varsortability(
        x.as_ref(),
        &[
            vec![false, true, true],
            vec![false, false, true],
            vec![false, false, false],
        ],
    )
    .unwrap();
    assert!(vs_raw > 0.8);
}

// ============================================================================
// Wave C3: DoWhy.gcm (SCM, Anomalies, Distribution Change, Intrinsic Influence)
// ============================================================================

#[test]
fn gcm_scm_counterfactual_anomalies_dist_change_and_intrinsic() {
    let g = CausalGraph::from_edges(&[("X", "M"), ("M", "Y")], &[]).unwrap();
    let cols = vec!["X".to_owned(), "M".to_owned(), "Y".to_owned()];

    let mut rng = SoRng::seed(909);
    let n = 800usize;
    let mut data_old = Mat::<f64>::zeros(n, 3);
    let mut data_new = Mat::<f64>::zeros(n, 3);
    for i in 0..n {
        let x0 = rng.standard_normal();
        let m0 = 2.0 * x0 + 0.5 * rng.standard_normal();
        let y0 = 1.5 * m0 + 0.5 * rng.standard_normal();
        data_old[(i, 0)] = x0;
        data_old[(i, 1)] = m0;
        data_old[(i, 2)] = y0;

        // Distribution shift ONLY in M's mechanism (+4.0 intercept shift)
        let x1 = rng.standard_normal();
        let m1 = 4.0 + 2.0 * x1 + 0.5 * rng.standard_normal();
        let y1 = 1.5 * m1 + 0.5 * rng.standard_normal();
        data_new[(i, 0)] = x1;
        data_new[(i, 1)] = m1;
        data_new[(i, 2)] = y1;
    }

    let mut scm_old = StructuralCausalModel::new(g.clone()).unwrap();
    scm_old.fit(data_old.as_ref(), &cols).unwrap();
    let mut scm_new = StructuralCausalModel::new(g.clone()).unwrap();
    scm_new.fit(data_new.as_ref(), &cols).unwrap();

    // Sample & Intervene: do(M = 10) => E[Y] ~ 15.0
    let int_s = scm_old
        .intervene(&[("M".to_owned(), 10.0)], 500, 42)
        .unwrap();
    let y_col_idx = scm_old
        .nodes_topological()
        .iter()
        .position(|s| s == "Y")
        .unwrap();
    let y_mean: f64 = (0..500).map(|i| int_s[(i, y_col_idx)]).sum::<f64>() / 500.0;
    assert!((y_mean - 15.0).abs() < 0.3);

    // Exact Pearl counterfactual: observed (X=0, M=0, Y=0) under do(X=2) -> M'=4, Y'=6
    let cf = scm_old
        .counterfactual(&[0.0, 0.0, 0.0], &cols, &[("X".to_owned(), 2.0)])
        .unwrap();
    assert!((cf[y_col_idx] - 6.0).abs() < 0.4);

    // Anomaly attribution: inject large +10 shock into M -> M gets dominant positive attribution!
    let anom_row = [0.0, 10.0, 15.0];
    let anom_cfg = AnomalyAttributionConfig::builder()
        .with_scorer(AnomalyScorer::MedianCdfQuantile)
        .with_n_background(1_000)
        .with_seed(42)
        .build()
        .unwrap();
    let anom_res = attribute_anomalies(&scm_old, "Y", &anom_row, &cols, &anom_cfg).unwrap();
    let phi_sum: f64 = anom_res.attributions.values().sum();
    assert!((phi_sum - anom_res.total_value).abs() < 1e-10);
    assert!(anom_res.total_value > 0.0);
    assert!(anom_res.attributions["M"] > anom_res.attributions["X"]);
    assert!(anom_res.attributions["M"] > anom_res.attributions["Y"]);

    // Distribution change attribution with BH-FDR: M gets ~ +6.0 mean shift!
    let dc_cfg = DistributionChangeConfig::builder()
        .with_metric(DistributionChangeMetric::MeanDiff)
        .with_n_samples(1_000)
        .with_fdr_alpha(Some(0.05))
        .with_seed(42)
        .build()
        .unwrap();
    let dc_res = distribution_change_attribution(&scm_old, &scm_new, "Y", &dc_cfg).unwrap();
    assert!(dc_res.mechanism_q_values.is_some());
    assert!(
        (dc_res.attributions["M"] - 6.0).abs() < 0.7,
        "M attr={:.3}",
        dc_res.attributions["M"]
    );
    assert!(dc_res.attributions["M"].abs() > dc_res.attributions["X"].abs() * 3.0);

    // KL divergence distribution change attribution
    let kl_cfg = DistributionChangeConfig::builder()
        .with_metric(DistributionChangeMetric::KlDivergence)
        .with_n_samples(500)
        .with_seed(42)
        .build()
        .unwrap();
    let kl_res = distribution_change_attribution(&scm_old, &scm_new, "Y", &kl_cfg).unwrap();
    assert!(kl_res.total_value > 0.5);

    // Intrinsic causal influence (Variance): Var(Y) ~ 9*1 + 2.25*0.25 + 0.25 = 9.8125; X dominates
    let ici_cfg = IntrinsicInfluenceConfig::builder()
        .with_metric(IntrinsicMetric::Variance)
        .with_n_base(120)
        .with_n_rand(60)
        .with_seed(42)
        .build()
        .unwrap();
    let ici_res = intrinsic_causal_influence(&scm_old, "Y", &ici_cfg).unwrap();
    let ici_sum: f64 = ici_res.attributions.values().sum();
    assert!((ici_sum - ici_res.total_value).abs() < 1e-10);
    assert!(ici_res.attributions["X"] > ici_res.attributions["M"]);
    assert!(ici_res.attributions["X"] > ici_res.attributions["Y"]);

    // NonLinearAdditive & ConditionalDiscrete smoke check + Entropy intrinsic influence
    let mut scm_nl = StructuralCausalModel::new(g.clone()).unwrap();
    scm_nl
        .set_mechanism(
            "M",
            CausalMechanismSpec::non_linear_additive(GbdtConfig {
                n_estimators: 15,
                max_depth: 3,
                ..GbdtConfig::default()
            }),
        )
        .unwrap();
    scm_nl.fit(data_old.as_ref(), &cols).unwrap();
    let nl_s = scm_nl.sample(32, 7).unwrap();
    assert_eq!(nl_s.nrows(), 32);

    let g_disc = CausalGraph::from_edges(&[("A", "B")], &[]).unwrap();
    let disc_cols = vec!["A".to_owned(), "B".to_owned()];
    let disc_data = Mat::from_fn(200, 2, |i, c| {
        if c == 0 {
            (i % 2) as f64
        } else {
            if i % 10 == 0 {
                ((i + 1) % 2) as f64
            } else {
                (i % 2) as f64
            }
        }
    });
    let mut scm_d = StructuralCausalModel::new(g_disc).unwrap();
    scm_d
        .set_mechanism("A", CausalMechanismSpec::ConditionalDiscrete)
        .unwrap();
    scm_d
        .set_mechanism("B", CausalMechanismSpec::ConditionalDiscrete)
        .unwrap();
    scm_d.fit(disc_data.as_ref(), &disc_cols).unwrap();
    let ent_cfg = IntrinsicInfluenceConfig::builder()
        .with_metric(IntrinsicMetric::Entropy)
        .with_n_base(60)
        .with_n_rand(40)
        .with_seed(42)
        .build()
        .unwrap();
    let ent_res = intrinsic_causal_influence(&scm_d, "B", &ent_cfg).unwrap();
    assert!(ent_res.total_value > 0.3 && ent_res.attributions["A"] > ent_res.attributions["B"]);
}
