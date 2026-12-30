#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use so_core::{SoError, SoResult, SoRng};
use so_linalg::Mat;
use so_stats::{
    AciMethod, EnsembleAggregation, RcpsBound, aci_conformal, adaptive_prediction_sets,
    conformal_predictive_system, cv_plus_intervals, enbpi_intervals,
    jackknife_plus_after_bootstrap, mondrian_aps, mondrian_conformal_regression,
    raps_prediction_sets, rcps_threshold, weighted_conformal_regression,
};

#[test]
fn cv_plus_and_jab_and_enbpi_verify_coverage_and_oob_guards() -> SoResult<()> {
    let mut rng = SoRng::seed(1001);
    let n = 100;
    let m = 200;
    let k_folds = 5;

    let y_train: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let fold_ids: Vec<usize> = (0..n).map(|i| i % k_folds).collect();
    let mut fold_means = vec![0.0_f64; k_folds];
    for f in 0..k_folds {
        let mut s = 0.0;
        let mut cnt = 0usize;
        for i in 0..n {
            if fold_ids[i] != f {
                s += y_train[i];
                cnt += 1;
            }
        }
        fold_means[f] = s / (cnt as f64);
    }
    let oof_resids: Vec<f64> = (0..n)
        .map(|i| (y_train[i] - fold_means[fold_ids[i]]).abs())
        .collect();
    let fold_test = Mat::from_fn(m, k_folds, |_, f| fold_means[f]);
    let y_test: Vec<f64> = (0..m).map(|_| rng.standard_normal()).collect();

    let cvp = cv_plus_intervals(&oof_resids, &fold_ids, fold_test.as_ref(), 0.10)?;
    let cov = cvp.coverage(&y_test)?;
    assert!(cov >= 0.80, "CV+ coverage={cov}");

    // J+aB + EnbPI
    let b_models = 40;
    let mut in_bag = Mat::<f64>::zeros(b_models, n);
    let mut b_tr = Mat::<f64>::zeros(b_models, n);
    let mut b_te = Mat::<f64>::zeros(b_models, m);
    for b in 0..b_models {
        let mut sum = 0.0;
        for _ in 0..n {
            let idx = rng.gen_range_usize(n)?;
            in_bag[(b, idx)] += 1.0;
            sum += y_train[idx];
        }
        let mu_b = sum / (n as f64);
        for i in 0..n {
            b_tr[(b, i)] = mu_b;
        }
        for j in 0..m {
            b_te[(b, j)] = mu_b;
        }
    }
    // Guarantee every sample has at least 1 OOB model.
    for i in 0..n {
        if (0..b_models).all(|b| in_bag[(b, i)] > 0.0) {
            in_bag[(0, i)] = 0.0;
        }
    }

    let jab = jackknife_plus_after_bootstrap(
        &y_train,
        in_bag.as_ref(),
        b_tr.as_ref(),
        b_te.as_ref(),
        0.10,
        EnsembleAggregation::Mean,
    )?;
    assert!(jab.coverage(&y_test)? >= 0.80);

    // OOB empty edge case must return InsufficientObservations.
    let mut all_in = in_bag.clone();
    for b in 0..b_models {
        all_in[(b, 0)] = 1.0;
    }
    assert!(matches!(
        jackknife_plus_after_bootstrap(
            &y_train,
            all_in.as_ref(),
            b_tr.as_ref(),
            b_te.as_ref(),
            0.10,
            EnsembleAggregation::Median,
        ),
        Err(SoError::InsufficientObservations { .. })
    ));

    let enb_sym = enbpi_intervals(
        &y_train,
        in_bag.as_ref(),
        b_tr.as_ref(),
        b_te.as_ref(),
        Some(&y_test),
        0.10,
        EnsembleAggregation::Median,
        true,
        Some(80),
        5,
    )?;
    assert!(enb_sym.coverage(&y_test)? >= 0.82);

    let enb_asym = enbpi_intervals(
        &y_train,
        in_bag.as_ref(),
        b_tr.as_ref(),
        b_te.as_ref(),
        None,
        0.10,
        EnsembleAggregation::Mean,
        false,
        None,
        1,
    )?;
    assert!(enb_asym.coverage(&y_test)? >= 0.82);

    Ok(())
}

#[test]
fn raps_mondrian_and_weighted_conformal_invariants() -> SoResult<()> {
    let mut rng = SoRng::seed(2026);
    let k = 5;
    let n_cal = 500;
    let n_test = 600;

    let sample_row = |r: &mut SoRng| -> (Vec<f64>, usize) {
        let mut logits = vec![0.0_f64; k];
        logits[0] = 1.2 + 0.8 * r.standard_normal();
        for slot in logits.iter_mut().skip(1) {
            *slot = 0.8 * r.standard_normal();
        }
        let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|&v| (v - m).exp()).collect();
        let s: f64 = exps.iter().sum();
        let probs: Vec<f64> = exps.into_iter().map(|e| e / s).collect();
        let u = r.next_f64();
        let mut cum = 0.0;
        let mut y = k - 1;
        for (c, &p) in probs.iter().enumerate() {
            cum += p;
            if u < cum {
                y = c;
                break;
            }
        }
        (probs, y)
    };

    let mut cal_p = Mat::<f64>::zeros(n_cal, k);
    let mut cal_y = Vec::with_capacity(n_cal);
    let mut cal_g = Vec::with_capacity(n_cal);
    for i in 0..n_cal {
        let (p, y) = sample_row(&mut rng);
        for c in 0..k {
            cal_p[(i, c)] = p[c];
        }
        cal_y.push(y);
        cal_g.push(i % 2);
    }

    let mut test_p = Mat::<f64>::zeros(n_test, k);
    let mut test_y = Vec::with_capacity(n_test);
    let mut test_g = Vec::with_capacity(n_test);
    for j in 0..n_test {
        let (p, y) = sample_row(&mut rng);
        for c in 0..k {
            test_p[(j, c)] = p[c];
        }
        test_y.push(y);
        test_g.push(j % 2);
    }

    // RAPS with lambda = 0 must match APS identically (non-randomized).
    let aps = adaptive_prediction_sets(cal_p.as_ref(), &cal_y, test_p.as_ref(), 0.10, false, None)?;
    let raps0 = raps_prediction_sets(
        cal_p.as_ref(),
        &cal_y,
        test_p.as_ref(),
        0.10,
        0.0,
        1,
        false,
        true,
        None,
    )?;
    assert_eq!(aps.sets, raps0.sets);

    // RAPS with lambda > 0 maintains >= 1 - alpha coverage and produces compact sets.
    let mut r_rng = SoRng::seed(777);
    let raps = raps_prediction_sets(
        cal_p.as_ref(),
        &cal_y,
        test_p.as_ref(),
        0.10,
        0.1,
        1,
        true,
        true,
        Some(&mut r_rng),
    )?;
    assert!(raps.coverage(&test_y)? >= 0.86);
    assert!(raps.sets.iter().all(|s| !s.is_empty()));

    // Mondrian regression & Mondrian APS
    let cal_reg_y: Vec<f64> = (0..400)
        .map(|i| {
            let scale = if i % 2 == 0 { 0.5 } else { 3.0 };
            scale * rng.standard_normal()
        })
        .collect();
    let cal_reg_pred = vec![0.0; 400];
    let cal_reg_grp: Vec<usize> = (0..400).map(|i| i % 2).collect();
    let test_reg_pred = vec![0.0; 100];
    let test_reg_grp: Vec<usize> = (0..100).map(|i| i % 2).collect();
    let mon = mondrian_conformal_regression(
        &cal_reg_y,
        &cal_reg_pred,
        &cal_reg_grp,
        &test_reg_pred,
        &test_reg_grp,
        0.10,
        false,
    )?;
    assert!(mon.group_quantiles[&1] > 3.0 * mon.group_quantiles[&0]);

    // Unseen group guard
    assert!(matches!(
        mondrian_conformal_regression(
            &cal_reg_y,
            &cal_reg_pred,
            &cal_reg_grp,
            &[0.0],
            &[99],
            0.10,
            false
        ),
        Err(SoError::InvalidInput(_))
    ));
    let mon_unseen = mondrian_conformal_regression(
        &cal_reg_y,
        &cal_reg_pred,
        &cal_reg_grp,
        &[0.0],
        &[99],
        0.10,
        true,
    )?;
    assert!(
        mon_unseen.intervals.lower[0].is_infinite() && mon_unseen.intervals.upper[0].is_infinite()
    );

    let maps = mondrian_aps(
        cal_p.as_ref(),
        &cal_y,
        &cal_g,
        test_p.as_ref(),
        &test_g,
        0.10,
        false,
        false,
        None,
    )?;
    assert!(maps.aps.coverage(&test_y)? >= 0.87);

    // Weighted conformal regression: extreme test weight triggers +inf point mass!
    let cal_w = vec![1.0; 10];
    let wcr = weighted_conformal_regression(
        &[1.0; 10],
        &[0.0; 10],
        &cal_w,
        &[0.0, 0.0],
        &[1.0, 100.0],
        0.10,
    )?;
    assert!(wcr.upper[0].is_finite());
    assert!(wcr.lower[1] == f64::NEG_INFINITY && wcr.upper[1] == f64::INFINITY);

    Ok(())
}

#[test]
fn aci_agaci_cps_and_rcps_guarantees() -> SoResult<()> {
    let mut rng = SoRng::seed(31415);

    // 1. ACI & AgACI under distribution shift
    let cal_scores: Vec<f64> = (0..100).map(|_| rng.standard_normal().abs()).collect();
    let t_stream = 400;
    let test_preds = vec![0.0; t_stream];
    let test_y: Vec<f64> = (0..t_stream)
        .map(|t| {
            let scale = if t < 200 { 1.0 } else { 3.5 };
            scale * rng.standard_normal()
        })
        .collect();

    let alpha = 0.10;
    let gamma = 0.05;
    let aci = aci_conformal(
        &cal_scores,
        &test_preds,
        &test_y,
        alpha,
        AciMethod::Aci { gamma },
        Some(100),
    )?;
    // Gibbs & Candes (2021) Theorem 1 exact telescoping bound!
    let bound = ((alpha.max(1.0 - alpha) + gamma) / (gamma * (t_stream as f64))) + 1e-12;
    assert!(
        (aci.empirical_miscoverage - alpha).abs() <= bound,
        "ACI miscov={} exceeded Theorem 1 bound={bound}",
        aci.empirical_miscoverage
    );

    // AgACI (#142 #3 guard: even with extreme shift, zero NaN or Inf endpoints!)
    let ag = aci_conformal(
        &cal_scores,
        &test_preds,
        &test_y,
        alpha,
        AciMethod::ag_aci_default(),
        Some(100),
    )?;
    assert!(ag.intervals.lower.iter().all(|v| v.is_finite()));
    assert!(ag.intervals.upper.iter().all(|v| v.is_finite()));
    assert!(ag.empirical_miscoverage < 0.20);

    // 2. Split Conformal Predictive System (Vovk et al. 2019)
    let cal_y: Vec<f64> = (0..500).map(|_| rng.standard_normal()).collect();
    let cal_pred = vec![0.0; 500];
    let test_pred = vec![0.0; 200];
    let cps = conformal_predictive_system(&cal_y, &cal_pred, None, &test_pred, None)?;
    let (lo_b, hi_b) = cps.cdf_bounds(0, 0.0)?;
    assert!(lo_b <= hi_b && (0.0..=1.0).contains(&lo_b) && (0.0..=1.0).contains(&hi_b));
    let mut pit_rng = SoRng::seed(99);
    let mut pits = Vec::with_capacity(200);
    for j in 0..200 {
        let y_true = rng.standard_normal();
        let p = cps.cdf_randomized(j, y_true, &mut pit_rng)?;
        assert!((0.0..=1.0).contains(&p));
        pits.push(p);
    }
    let pit_mean: f64 = pits.iter().sum::<f64>() / (pits.len() as f64);
    assert!((pit_mean - 0.5).abs() < 0.1, "CPS PIT mean={pit_mean}");
    let (q_lo, q_hi) = cps.interval(0, 0.10)?;
    assert!(q_lo < q_hi);

    // 3. RCPS (Hoeffding-Bentkus & Waudby-Smith-Ramdas + r >= 1.0 short-circuit #142 #4)
    let n_rcps = 1000;
    let lambdas: Vec<f64> = (0..25).map(|m| (m as f64) * 0.04).collect();
    let losses = Mat::from_fn(n_rcps, lambdas.len(), |_, m| {
        let true_p = (0.35 - 0.34 * lambdas[m]).clamp(0.0, 1.0);
        if rng.next_f64() < true_p { 1.0 } else { 0.0 }
    });
    let hb = rcps_threshold(
        losses.as_ref(),
        &lambdas,
        0.10,
        0.05,
        RcpsBound::HoeffdingBentkus,
    )?;
    let wsr = rcps_threshold(
        losses.as_ref(),
        &lambdas,
        0.10,
        0.05,
        RcpsBound::WaudbySmithRamdas,
    )?;
    assert!(hb.lambda_hat.is_some());
    assert!(wsr.lambda_hat.is_some());
    let hb_idx = hb.selected_index.unwrap_or(0);
    let wsr_idx = wsr.selected_index.unwrap_or(0);
    assert!(hb.upper_confidence_bounds[hb_idx] < 0.10);
    assert!(wsr.upper_confidence_bounds[wsr_idx] < 0.10);

    // r == 1.0 short-circuit test (#142 #4)
    let all_ones = Mat::from_fn(50, 3, |_, _| 1.0);
    let hb_one = rcps_threshold(
        all_ones.as_ref(),
        &[0.1, 0.5, 0.9],
        0.10,
        0.05,
        RcpsBound::HoeffdingBentkus,
    )?;
    let wsr_one = rcps_threshold(
        all_ones.as_ref(),
        &[0.1, 0.5, 0.9],
        0.10,
        0.05,
        RcpsBound::WaudbySmithRamdas,
    )?;
    assert_eq!(hb_one.lambda_hat, None);
    assert_eq!(wsr_one.lambda_hat, None);
    assert!(
        hb_one
            .upper_confidence_bounds
            .iter()
            .all(|&u| (u - 1.0).abs() < 1e-12)
    );
    assert!(
        wsr_one
            .upper_confidence_bounds
            .iter()
            .all(|&u| (u - 1.0).abs() < 1e-12)
    );

    Ok(())
}
