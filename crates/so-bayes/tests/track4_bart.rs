//! Comprehensive Track 4 Slice 4D-2 integration tests for `so-bayes::bart` (`BartModel`):
//! - Chipman–George–McCulloch (2010) Friedman 5D nonlinear regression recovery, credible &
//!   prediction intervals, variable inclusion proportions (`vip`), `Predictable`, and
//!   original-unscaled `InferenceData.log_likelihood` compatibility with `psis_loo` & `waic`
//! - Albert–Chib (1993) binary probit BART (`BartKind::Probit`) including tail-safe
//!   high-separation stability and `psis_loo` / `waic`
//! - Constant-`y` guard (`#331 #5`), determinism, Serde roundtrip, input validation, and
//!   dual-layout (`ColMajor` vs `RowMajor`) exact parity.

use std::f64::consts::PI;

use so_bayes::{BartConfig, BartKind, BartModel, psis_loo, r_hat, summarize, waic};
use so_core::{ConfigBuilder, Predictable, SoError, SoResult, SoRng};
use so_linalg::{Mat, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_special::norm_cdf;

fn mat_to_col_major(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

fn friedman_signal(x: &Mat<f64>, i: usize) -> f64 {
    let x0 = x[(i, 0)];
    let x1 = x[(i, 1)];
    let x2 = x[(i, 2)];
    let x3 = x[(i, 3)];
    let x4 = x[(i, 4)];
    10.0 * (PI * x0 * x1).sin() + 20.0 * (x2 - 0.5) * (x2 - 0.5) + 10.0 * x3 + 5.0 * x4
}

#[test]
fn bart_friedman_regression_recovery_intervals_vip_and_loo_waic() -> SoResult<()> {
    let n_train = 180usize;
    let n_test = 60usize;
    let p = 8usize; // 5 signal + 3 pure noise predictors
    let sigma_true = 1.0_f64;

    let mut rng = SoRng::seed(202604);
    let x_train = Mat::from_fn(n_train, p, |_, _| rng.next_f64());
    let f_train: Vec<f64> = (0..n_train).map(|i| friedman_signal(&x_train, i)).collect();
    let y_train: Vec<f64> = f_train
        .iter()
        .map(|&f| f + sigma_true * rng.standard_normal())
        .collect();

    let x_test = Mat::from_fn(n_test, p, |_, _| rng.next_f64());
    let f_test: Vec<f64> = (0..n_test).map(|i| friedman_signal(&x_test, i)).collect();

    let cfg = BartModel::builder()
        .with_kind(BartKind::Regression)
        .with_n_trees(50)
        .with_n_chains(2)
        .with_n_warmup(250)
        .with_n_draws(200)
        .with_numcut(50)
        .with_min_leaf_obs(5)
        .with_compute_log_lik(true)
        .with_seed(777)
        .build()?;

    let fit = BartModel::fit(x_train.as_ref(), &y_train, &cfg)?;
    assert!(!fit.constant_y);
    assert_eq!(fit.n_obs, n_train);
    assert_eq!(fit.n_features, p);
    assert!(fit.lambda > 0.0 && fit.lambda.is_finite());
    assert!(fit.accept_rate.iter().all(|&r| r > 0.01 && r < 0.99));

    // Out-of-sample predictive accuracy and interval ordering.
    let mut pred_rng = SoRng::seed(999);
    let pred = fit.predict(x_test.as_ref(), 0.05, &mut pred_rng)?;
    assert_eq!(pred.mean.len(), n_test);

    let rmse = (pred
        .mean
        .iter()
        .zip(f_test.iter())
        .map(|(&p_i, &t_i)| (p_i - t_i) * (p_i - t_i))
        .sum::<f64>()
        / (n_test as f64))
        .sqrt();
    assert!(
        rmse < 2.6,
        "Friedman 5D out-of-sample RMSE too high: {rmse:.3}"
    );

    let mut covered = 0usize;
    for i in 0..n_test {
        assert!(pred.credible_lower[i] <= pred.credible_upper[i]);
        assert!(pred.pred_lower[i] <= pred.pred_upper[i]);
        assert!(
            pred.pred_upper[i] - pred.pred_lower[i]
                >= pred.credible_upper[i] - pred.credible_lower[i] - 1e-12
        );
        if f_test[i] >= pred.pred_lower[i] && f_test[i] <= pred.pred_upper[i] {
            covered += 1;
        }
    }
    assert!(
        covered >= (n_test * 75) / 100,
        "Expected >= 75% predictive coverage, got {covered}/{n_test}"
    );

    // VIP: total sums near 1, signal features dominate noise features.
    let vip_sum: f64 = fit.vip.iter().sum();
    assert!((vip_sum - 1.0).abs() < 1e-6, "vip_sum={vip_sum}");
    let mean_signal_vip: f64 = fit.vip[..5].iter().sum::<f64>() / 5.0;
    let mean_noise_vip: f64 = fit.vip[5..].iter().sum::<f64>() / 3.0;
    assert!(
        mean_signal_vip > mean_noise_vip,
        "Signal VIP ({mean_signal_vip:.3}) should exceed noise VIP ({mean_noise_vip:.3})"
    );

    // Original-unscaled InferenceData diagnostics: r_hat, summarize, psis_loo, waic.
    let f_mean_chains = fit.inference_data.param_chains("f_mean")?;
    let rhat_f = r_hat(&f_mean_chains)?;
    assert!(rhat_f.is_finite() && rhat_f < 1.15, "rhat_f={rhat_f}");
    let sigma_chains = fit.inference_data.param_chains("sigma")?;
    let rhat_sig = r_hat(&sigma_chains)?;
    assert!(rhat_sig.is_finite(), "rhat_sig={rhat_sig}");
    let summ = summarize(&fit.inference_data, 0.94)?;
    let sig_row = summ
        .get("sigma")
        .ok_or_else(|| SoError::InvalidInput("missing sigma summary".to_owned()))?;
    assert!(
        sig_row.mean > 0.5 && sig_row.mean < 2.5,
        "Unscaled sigma posterior mean out of plausible range: {}",
        sig_row.mean
    );

    let ll = fit
        .inference_data
        .log_likelihood
        .as_deref()
        .ok_or_else(|| SoError::InvalidInput("missing log_likelihood".to_owned()))?;
    let loo = psis_loo(ll)?;
    let w = waic(ll)?;
    assert!(loo.elpd_loo.is_finite() && loo.elpd_loo < 0.0);
    assert!(w.elpd_waic.is_finite() && w.elpd_waic < 0.0);
    assert!(
        (loo.elpd_loo - w.elpd_waic).abs() < 25.0,
        "PSIS-LOO ({}) and WAIC ({}) should closely agree",
        loo.elpd_loo,
        w.elpd_waic
    );

    // Predictable trait & predict_mean / predict_draws consistency.
    let trait_pred = Predictable::predict(&fit, &x_test.as_ref())?;
    let mean_only = fit.predict_mean(x_test.as_ref())?;
    let draws = fit.predict_draws(x_test.as_ref())?;
    assert_eq!(draws.nrows(), cfg.n_chains * cfg.n_draws);
    assert_eq!(draws.ncols(), n_test);
    for i in 0..n_test {
        assert!((trait_pred.mean[i] - mean_only[i]).abs() < 1e-12);
        assert!((pred.mean[i] - mean_only[i]).abs() < 1e-12);
    }

    // Serde JSON roundtrip preserves exact predictions.
    let json = serde_json::to_string(&fit)
        .map_err(|e| SoError::InvalidInput(format!("serialize failed: {e}")))?;
    let back: so_bayes::BartFit = serde_json::from_str(&json)
        .map_err(|e| SoError::InvalidInput(format!("deserialize failed: {e}")))?;
    let back_mean = back.predict_mean(x_test.as_ref())?;
    for (a, b) in mean_only.iter().zip(back_mean.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    Ok(())
}

#[test]
fn bart_probit_classification_and_extreme_separation_tail_safety() -> SoResult<()> {
    let n = 160usize;
    let p = 4usize;
    let mut rng = SoRng::seed(31415);
    let x = Mat::from_fn(n, p, |_, _| 2.0 * rng.next_f64() - 1.0);
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta = 2.0 * x[(i, 0)] - 1.6 * x[(i, 1)] + 1.5 * x[(i, 0)] * x[(i, 1)];
            if rng.next_f64() < norm_cdf(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();

    let cfg = BartConfig {
        kind: BartKind::Probit,
        n_trees: 40,
        n_chains: 2,
        n_warmup: 150,
        n_draws: 150,
        numcut: 40,
        min_leaf_obs: 5,
        compute_log_lik: true,
        seed: 55,
        ..BartConfig::default()
    };

    let fit = BartModel::fit(x.as_ref(), &y, &cfg)?;
    let mut pred_rng = SoRng::seed(88);
    let pred = fit.predict(x.as_ref(), 0.05, &mut pred_rng)?;
    let mut correct = 0usize;
    for i in 0..n {
        let p_hat = pred.mean[i];
        assert!(p_hat > 0.0 && p_hat < 1.0);
        assert!(pred.credible_lower[i] <= pred.credible_upper[i]);
        let cls = if p_hat >= 0.5 { 1.0 } else { 0.0 };
        if (cls - y[i]).abs() < 1e-12 {
            correct += 1;
        }
    }
    assert!(
        correct >= (n * 78) / 100,
        "Probit BART training accuracy too low: {correct}/{n}"
    );

    let ll = fit
        .inference_data
        .log_likelihood
        .as_deref()
        .ok_or_else(|| SoError::InvalidInput("missing log_likelihood".to_owned()))?;
    let loo = psis_loo(ll)?;
    let w = waic(ll)?;
    assert!(loo.elpd_loo.is_finite() && loo.elpd_loo < 0.0);
    assert!(w.elpd_waic.is_finite() && w.elpd_waic < 0.0);

    // Extreme linear separation: verify zero NaN/Inf in Albert-Chib latent draws.
    let y_sep: Vec<f64> = (0..n)
        .map(|i| if x[(i, 0)] > 0.0 { 1.0 } else { 0.0 })
        .collect();
    let fit_sep = BartModel::fit(x.as_ref(), &y_sep, &cfg)?;
    let p_sep = fit_sep.predict_mean(x.as_ref())?;
    assert!(p_sep.iter().all(|&v| v.is_finite() && v > 0.0 && v < 1.0));
    Ok(())
}

#[test]
fn bart_constant_y_guard_layout_parity_and_validation() -> SoResult<()> {
    let n = 40usize;
    let p = 3usize;
    let mut rng = SoRng::seed(1234);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let y_const = vec![42.5; n];

    let cfg = BartConfig {
        kind: BartKind::Regression,
        n_trees: 20,
        n_chains: 2,
        n_warmup: 30,
        n_draws: 40,
        seed: 99,
        ..BartConfig::default()
    };
    let fit_const = BartModel::fit(x.as_ref(), &y_const, &cfg)?;
    assert!(fit_const.constant_y);
    let mut prng = SoRng::seed(1);
    let pred = fit_const.predict(x.as_ref(), 0.05, &mut prng)?;
    for i in 0..n {
        assert!((pred.mean[i] - 42.5).abs() < 1e-12);
        assert_eq!(pred.sd[i], 0.0);
        assert!((pred.pred_lower[i] - 42.5).abs() < 1e-12);
        assert!((pred.pred_upper[i] - 42.5).abs() < 1e-12);
    }

    // ColMajor vs RowMajor exact parity on non-constant regression.
    let y_reg: Vec<f64> = (0..n)
        .map(|i| 2.0 * x[(i, 0)] - x[(i, 1)] + 0.3 * rng.standard_normal())
        .collect();
    let col_buf = mat_to_col_major(&x);
    let row_buf = mat_to_row_major(x.as_ref());
    let x_col = mat_ref_col_major(&col_buf, n, p)?;
    let x_row = mat_ref_row_major(&row_buf, n, p)?;

    let fit_col = BartModel::fit(x_col, &y_reg, &cfg)?;
    let fit_row = BartModel::fit(x_row, &y_reg, &cfg)?;
    for (a, b) in fit_col.f_hat_train.iter().zip(fit_row.f_hat_train.iter()) {
        assert!((a - b).abs() < 1e-12, "layout mismatch: {a} vs {b}");
    }
    for (a, b) in fit_col.vip.iter().zip(fit_row.vip.iter()) {
        assert!((a - b).abs() < 1e-12, "vip layout mismatch: {a} vs {b}");
    }

    // Validation errors.
    assert!(matches!(
        BartModel::builder().with_n_trees(0).build(),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        BartModel::builder().with_alpha(1.0).build(),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        BartModel::builder().with_q(0.0).build(),
        Err(SoError::InvalidInput(_))
    ));
    let probit_cfg = BartConfig {
        kind: BartKind::Probit,
        ..cfg
    };
    let bad_y = vec![0.0, 0.5, 1.0];
    let x_small = Mat::from_fn(3, 2, |i, j| (i + j) as f64);
    assert!(matches!(
        BartModel::fit(x_small.as_ref(), &bad_y, &probit_cfg),
        Err(SoError::InvalidInput(_))
    ));

    Ok(())
}

#[test]
fn bart_smooth_regression_sigma_convergence_and_rhat() -> SoResult<()> {
    let n = 120usize;
    let p = 3usize;
    let sigma_true = 0.5_f64;
    let mut rng = SoRng::seed(202605);
    let x = Mat::from_fn(n, p, |_, _| rng.next_f64());
    let y: Vec<f64> = (0..n)
        .map(|i| {
            2.0 * (PI * x[(i, 0)]).sin() + 1.5 * x[(i, 1)] + sigma_true * rng.standard_normal()
        })
        .collect();

    let cfg = BartModel::builder()
        .with_kind(BartKind::Regression)
        .with_n_trees(25)
        .with_n_chains(2)
        .with_n_warmup(250)
        .with_n_draws(200)
        .with_numcut(30)
        .with_min_leaf_obs(5)
        .with_seed(101)
        .build()?;

    let fit = BartModel::fit(x.as_ref(), &y, &cfg)?;
    let sigma_chains = fit.inference_data.param_chains("sigma")?;
    let f_mean_chains = fit.inference_data.param_chains("f_mean")?;
    let rhat_sig = r_hat(&sigma_chains)?;
    let rhat_f = r_hat(&f_mean_chains)?;
    assert!(
        rhat_sig.is_finite() && rhat_sig < 1.15,
        "rhat_sig={rhat_sig}"
    );
    assert!(rhat_f.is_finite() && rhat_f < 1.15, "rhat_f={rhat_f}");

    let summ = summarize(&fit.inference_data, 0.94)?;
    let sig_row = summ
        .get("sigma")
        .ok_or_else(|| SoError::InvalidInput("missing sigma summary".to_owned()))?;
    assert!(
        (sig_row.mean - sigma_true).abs() < 0.25,
        "sigma mean={} vs true={sigma_true}",
        sig_row.mean
    );
    Ok(())
}
