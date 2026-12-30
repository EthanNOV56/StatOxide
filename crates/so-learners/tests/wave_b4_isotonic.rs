//! Integration tests for Wave B4 `IsotonicRegression` & `IsotonicCalibrator`.

use so_core::{ConfigBuilder, Predictable, SoError, SoRng};
use so_learners::{
    IsotonicCalibrator, IsotonicConfig, IsotonicDirection, IsotonicOutOfBounds, IsotonicRegression,
    Predictor, ProbPredictor,
};
use so_linalg::{Mat, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

#[test]
fn isotonic_pava_increasing_decreasing_and_ties() {
    // Classic PAVA test with duplicate x ties and violations.
    let x = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0];
    let y = [1.0, 5.0, 3.0, 2.0, 6.0, 5.0];
    // Unique x: 1 -> (1, w=1), 2 -> (4, w=2), 3 -> (2, w=1), 4 -> (6, w=1), 5 -> (5, w=1)
    // Pool (2, 3): (2*4 + 1*2)/3 = 10/3 = 3.3333333...
    // Pool (4, 5): (6 + 5)/2 = 5.5
    let cfg = IsotonicConfig::builder()
        .with_direction(IsotonicDirection::Increasing)
        .build()
        .unwrap();
    let fit = IsotonicRegression::fit(&x, &y, None, &cfg).unwrap();
    assert!(fit.increasing);

    let preds = fit.predict_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
    assert!((preds[0] - 1.0).abs() < 1e-12);
    assert!((preds[1] - 10.0 / 3.0).abs() < 1e-12);
    assert!((preds[2] - 10.0 / 3.0).abs() < 1e-12);
    assert!((preds[3] - 5.5).abs() < 1e-12);
    assert!((preds[4] - 5.5).abs() < 1e-12);

    // Midpoint linear interpolation between plateau boundary x=3 (10/3) and x=4 (5.5).
    let mid = fit.predict_one(3.5).unwrap();
    assert!((mid - 0.5 * (10.0 / 3.0 + 5.5)).abs() < 1e-12);

    // Decreasing fit on negated y must equal -preds.
    let y_neg: Vec<f64> = y.iter().map(|&v| -v).collect();
    let dec_cfg = IsotonicConfig::builder()
        .with_direction(IsotonicDirection::Decreasing)
        .build()
        .unwrap();
    let dec_fit = IsotonicRegression::fit(&x, &y_neg, None, &dec_cfg).unwrap();
    assert!(!dec_fit.increasing);
    let dec_preds = dec_fit.predict_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
    for (p, dp) in preds.iter().zip(dec_preds.iter()) {
        assert!((p + dp).abs() < 1e-12);
    }
}

#[test]
fn isotonic_auto_direction_and_out_of_bounds_modes() {
    let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let y_down = [10.0, 8.0, 8.5, 5.0, 3.0, 1.0];

    let cfg_clip = IsotonicConfig::builder()
        .with_direction(IsotonicDirection::Auto)
        .with_y_min(Some(2.0))
        .with_y_max(Some(9.0))
        .with_out_of_bounds(IsotonicOutOfBounds::Clip)
        .build()
        .unwrap();
    let fit_clip = IsotonicRegression::fit(&x, &y_down, None, &cfg_clip).unwrap();
    assert!(!fit_clip.increasing);
    assert!((fit_clip.predict_one(-5.0).unwrap() - 9.0).abs() < 1e-12);
    assert!((fit_clip.predict_one(99.0).unwrap() - 2.0).abs() < 1e-12);

    let cfg_nan = IsotonicConfig::builder()
        .with_direction(IsotonicDirection::Auto)
        .with_out_of_bounds(IsotonicOutOfBounds::Nan)
        .build()
        .unwrap();
    let fit_nan = IsotonicRegression::fit(&x, &y_down, None, &cfg_nan).unwrap();
    assert!(fit_nan.predict_one(-1.0).unwrap().is_nan());
    assert!(fit_nan.predict_one(10.0).unwrap().is_nan());

    let cfg_raise = IsotonicConfig::builder()
        .with_direction(IsotonicDirection::Auto)
        .with_out_of_bounds(IsotonicOutOfBounds::Raise)
        .build()
        .unwrap();
    let fit_raise = IsotonicRegression::fit(&x, &y_down, None, &cfg_raise).unwrap();
    assert!(matches!(
        fit_raise.predict_one(-0.01),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        fit_raise.predict_one(5.01),
        Err(SoError::InvalidInput(_))
    ));

    // Invalid bounds rejected by ConfigBuilder::build.
    let bad = IsotonicConfig::builder()
        .with_y_min(Some(5.0))
        .with_y_max(Some(2.0))
        .build();
    assert!(matches!(bad, Err(SoError::InvalidInput(_))));
}

#[test]
fn isotonic_weighted_zero_filter_and_dual_layout_parity() {
    let mut rng = SoRng::seed(12345);
    let n = 500usize;
    let x_vec: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let y_vec: Vec<f64> = x_vec
        .iter()
        .map(|&xi| 2.0 * xi + 0.5 * xi.sin() + 0.3 * rng.standard_normal())
        .collect();
    let w_vec: Vec<f64> = (0..n)
        .map(|i| {
            if i % 10 == 0 {
                0.0
            } else {
                1.0 + (i % 3) as f64
            }
        })
        .collect();

    let x_col_mat = Mat::from_fn(n, 1, |i, _| x_vec[i]);
    let x_row_buf = mat_to_row_major(x_col_mat.as_ref());
    let x_col = mat_ref_col_major(&x_vec, n, 1).unwrap();
    let x_row = mat_ref_row_major(&x_row_buf, n, 1).unwrap();

    let cfg = IsotonicConfig::default();
    let fit_col = IsotonicRegression::fit_mat(x_col, &y_vec, Some(&w_vec), &cfg).unwrap();
    let fit_row = IsotonicRegression::fit_mat(x_row, &y_vec, Some(&w_vec), &cfg).unwrap();
    assert_eq!(fit_col.n_obs, n - n / 10);
    assert_eq!(fit_col.x_thresholds, fit_row.x_thresholds);
    assert_eq!(fit_col.y_thresholds, fit_row.y_thresholds);

    // Check Predictor & Predictable traits return bit-identical predictions across layouts.
    let p_col = Predictor::predict(&fit_col, x_col).unwrap();
    let p_row = Predictable::predict(&fit_row, &x_row).unwrap();
    let p_slice = Predictable::predict(&fit_col, x_vec.as_slice()).unwrap();
    for ((a, b), c) in p_col.iter().zip(p_row.iter()).zip(p_slice.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
        assert_eq!(a.to_bits(), c.to_bits());
    }
    assert!(fit_col.summary().contains("IsotonicRegression"));
}

#[test]
fn isotonic_calibrator_prob_predictor_contract() {
    let mut rng = SoRng::seed(999);
    let n = 400usize;
    let scores: Vec<f64> = (0..n)
        .map(|i| -3.0 + 6.0 * (i as f64) / (n as f64))
        .collect();
    let y: Vec<f64> = scores
        .iter()
        .map(|&s| {
            let p = 1.0 / (1.0 + (-s).exp());
            if rng.next_f64() < p { 1.0 } else { 0.0 }
        })
        .collect();

    let cal = IsotonicCalibrator::fit(&scores, &y, None).unwrap();
    let x_mat = Mat::from_fn(n, 1, |i, _| scores[i]);
    let probs = cal.predict_proba(x_mat.as_ref()).unwrap();
    assert_eq!(probs.len(), n);
    for &p in &probs {
        assert!((1e-12..=(1.0 - 1e-12)).contains(&p));
    }
    // Non-decreasing calibration along sorted scores.
    for w in probs.windows(2) {
        assert!(w[1] >= w[0] - 1e-15);
    }
    let cls = cal.predict_class(x_mat.as_ref(), 0.5).unwrap();
    assert_eq!(cls[0], 0);
    assert_eq!(cls[n - 1], 1);
    assert!(cal.summary().contains("IsotonicCalibrator"));
}
