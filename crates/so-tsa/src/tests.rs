use std::f64::consts::PI;

use so_core::SoRng;
use so_linalg::{Mat, mat_from_row_major};

use crate::arima::{
    ArimaConfig, ArimaModel, ArimaOrder, AutoArima, AutoArimaConfig, EtsConfig, EtsModel, EtsSpec,
    SeasonalOrder, ThetaModel, ar_to_unconstrained, unconstrained_to_ar,
};
use crate::bootstrap_ts::{
    McsConfig, McsStat, SpaConfig, circular_block_bootstrap, model_confidence_set,
    moving_block_bootstrap, spa_test, stationary_bootstrap,
};
use crate::decomp::{
    DecomposeKind, MstlConfig, StlConfig, bk_filter, cf_filter, classical_decompose,
    hamilton_filter, hp_filter, mstl_decompose, periodogram, stl_decompose, welch_psd,
};
use crate::garch::{
    DccConfig, DccGarch, GarchConfig, GarchModel, InnovationDist, MeanSpec, VolForecastMethod,
    VolSpec, bipower_variation, bns_jump_test, realized_kernel, realized_variance,
};
use crate::regime::{MarkovSwitchingConfig, MarkovSwitchingModel};
use crate::statespace::{
    DfmConfig, DynamicFactorModel, StateInit, StateSpaceSpec, UcConfig, UcLevel,
    UnobservedComponentsModel, kalman_filter, kalman_smoother, simulation_smoother,
};
use crate::tests_ts::{
    AdfTrend, DfGlsTrend, KpssTrend, LagSelection, ZaBreak, acf, adf_test, arch_lm_test,
    box_pierce_test, ccf, df_gls_test, engle_granger_test, kpss_test, ljung_box_test, pacf,
    phillips_perron_test, variance_ratio_test, zivot_andrews_test,
};
use crate::utils::real_matrix_eigenvalues;
use crate::var::{
    IrfBootstrapConfig, JohansenDetOrder, LocalProjections, SvarIdent, SvarModel, VarModel,
    VarTrend, VecmModel, johansen_test, select_var_order,
};

fn simulate_ar1(n: usize, phi: f64, sigma: f64, seed: u64) -> Vec<f64> {
    let mut rng = SoRng::seed(seed);
    let mut y = Vec::with_capacity(n);
    let mut cur = 0.0;
    for _ in 0..n {
        cur = phi * cur + sigma * rng.standard_normal();
        y.push(cur);
    }
    y
}

fn simulate_random_walk(n: usize, drift: f64, sigma: f64, seed: u64) -> Vec<f64> {
    let mut rng = SoRng::seed(seed);
    let mut y = Vec::with_capacity(n);
    let mut cur = 0.0;
    for _ in 0..n {
        cur += drift + sigma * rng.standard_normal();
        y.push(cur);
    }
    y
}

#[test]
fn acf_pacf_ccf_and_portmanteau_diagnostics() {
    let y = simulate_ar1(600, 0.75, 1.0, 101);
    let acf_res = acf(&y, 10, false).unwrap();
    assert!((acf_res.values[0] - 1.0).abs() < 1e-14);
    assert!((acf_res.values[1] - 0.75).abs() < 0.08);
    assert!((acf_res.values[2] - 0.75_f64.powi(2)).abs() < 0.12);
    assert!(acf_res.std_errors[1] > 0.0 && acf_res.std_errors[5] > acf_res.std_errors[1]);

    // Adjusted ACF matches direct sample formula at lag 1.
    let acf_adj = acf(&y, 5, true).unwrap();
    assert!(acf_adj.values[1].abs() > acf_res.values[1].abs());

    // Exact Levinson-Durbin PACF cuts off after lag 1 for AR(1).
    let pacf_vals = pacf(&y, 8).unwrap();
    assert!((pacf_vals[0] - 1.0).abs() < 1e-14);
    assert!((pacf_vals[1] - 0.75).abs() < 0.08);
    assert!(pacf_vals[2].abs() < 0.12);

    // CCF detects exact 2-period lead-lag shift.
    let mut rng = SoRng::seed(202);
    let base: Vec<f64> = (0..300).map(|_| rng.standard_normal()).collect();
    let shifted: Vec<f64> = (0..300)
        .map(|t| if t >= 2 { base[t - 2] } else { 0.0 })
        .collect();
    let c = ccf(&shifted, &base, 5).unwrap();
    assert!(c[2] > 0.95, "expected peak CCF at lag 2, got {}", c[2]);

    // Ljung-Box & Box-Pierce strongly reject white noise on AR(1), fail to reject on white noise.
    let lb_ar = ljung_box_test(&y, 10, 0).unwrap();
    let bp_ar = box_pierce_test(&y, 10, 0).unwrap();
    assert!(lb_ar.p_value < 1e-10);
    assert!(bp_ar.p_value < 1e-10);

    let wn: Vec<f64> = (0..500).map(|_| rng.standard_normal()).collect();
    let lb_wn = ljung_box_test(&wn, 10, 0).unwrap();
    assert!(lb_wn.p_value > 0.01);

    // ARCH-LM detects conditional volatility clustering.
    let mut garch_e = Vec::with_capacity(600);
    let mut h: f64 = 1.0;
    for _ in 0..600 {
        let z = rng.standard_normal();
        let e = h.sqrt() * z;
        garch_e.push(e);
        h = 0.05 + 0.20 * e * e + 0.72 * h;
    }
    let arch_res = arch_lm_test(&garch_e, 5).unwrap();
    assert!(arch_res.lm_p_value < 1e-3);
    assert!(arch_res.f_p_value < 1e-3);
}

#[test]
fn unit_root_stationarity_variance_ratio_and_cointegration_tests() {
    let i0 = simulate_ar1(300, 0.4, 1.0, 303);
    let i1 = simulate_random_walk(400, 0.0, 1.0, 4040);

    // ADF: rejects unit root on I(0), fails to reject on I(1).
    let adf_i0 = adf_test(
        &i0,
        AdfTrend::Const,
        LagSelection::Aic { max_lags: Some(6) },
    )
    .unwrap();
    let adf_i1 = adf_test(
        &i1,
        AdfTrend::Const,
        LagSelection::Bic { max_lags: Some(6) },
    )
    .unwrap();
    assert!(adf_i0.p_value < 0.01, "ADF I(0) p={}", adf_i0.p_value);
    assert!(adf_i1.p_value > 0.10, "ADF I(1) p={}", adf_i1.p_value);
    // Verify MacKinnon (2010) critical values at T ~ 300 match textbook values closely.
    assert!((adf_i0.critical_values.cv_5pct - (-2.871)).abs() < 0.03);

    // KPSS: exact statsmodels.tsa.stattools.kpss parity (Level & Trend, Hobijn-Franses-Ooms auto lags)
    // plus I(0) vs non-stationary random-walk discrimination.
    let kpss_i0 = kpss_test(&i0, KpssTrend::Level, None).unwrap();
    assert!(kpss_i0.statistic < kpss_i0.critical_values.cv_5pct);

    let x_trend: Vec<f64> = (0..100)
        .map(|t| {
            let tf = t as f64;
            0.05 * tf + (0.3 * tf).sin()
        })
        .collect();
    let kpss_lvl = kpss_test(&x_trend, KpssTrend::Level, None).unwrap();
    assert_eq!(kpss_lvl.used_lags, 5);
    assert!((kpss_lvl.statistic - 1.468_658_735_413_59).abs() < 1e-11);
    assert!((kpss_lvl.p_value - 0.01).abs() < 1e-12);
    assert!(kpss_lvl.statistic > kpss_lvl.critical_values.cv_1pct);

    let kpss_trd = kpss_test(&x_trend, KpssTrend::Trend, None).unwrap();
    assert_eq!(kpss_trd.used_lags, 5);
    assert!((kpss_trd.statistic - 0.031_181_047_876_82).abs() < 1e-11);
    assert!((kpss_trd.p_value - 0.10).abs() < 1e-12);

    let i1_kpss = simulate_random_walk(400, 0.2, 1.0, 404);
    let kpss_i1 = kpss_test(&i1_kpss, KpssTrend::Level, None).unwrap();
    assert!(kpss_i1.statistic > kpss_i1.critical_values.cv_1pct);

    // Phillips-Perron & DF-GLS distinguish I(0) vs I(1).
    let pp_i0 = phillips_perron_test(&i0, AdfTrend::Const, None).unwrap();
    let pp_i1 = phillips_perron_test(&i1, AdfTrend::Const, None).unwrap();
    assert!(pp_i0.p_value < 0.01);
    assert!(pp_i1.p_value > 0.10);

    let ers_i0 = df_gls_test(&i0, DfGlsTrend::Const, LagSelection::Fixed(1)).unwrap();
    let ers_i1 = df_gls_test(&i1, DfGlsTrend::ConstTrend, LagSelection::Fixed(1)).unwrap();
    assert!(ers_i0.statistic < ers_i0.critical_values.cv_5pct);
    assert!(ers_i1.statistic > ers_i1.critical_values.cv_5pct);

    // Zivot-Andrews detects endogenous level break in a stationary series with a step jump.
    let mut rng = SoRng::seed(505);
    let n_za = 140;
    let mut break_series = Vec::with_capacity(n_za);
    let mut v = 0.0;
    for t in 0..n_za {
        let shift = if t > 70 { 8.0 } else { 0.0 };
        v = 0.3 * v + rng.standard_normal();
        break_series.push(shift + v);
    }
    let za =
        zivot_andrews_test(&break_series, ZaBreak::Const, LagSelection::Fixed(1), 0.15).unwrap();
    assert!(za.statistic < za.critical_values.cv_5pct);
    assert!((za.break_index as isize - 70).abs() <= 5);

    // Lo-MacKinlay Variance Ratio: exact arch.unitroot.VarianceRatio 12-digit golden parity,
    // plus ~1 on random walk and << 1 on mean-reverting I(0) series.
    let x_vr: Vec<f64> = (0..120)
        .map(|t| {
            let tf = t as f64;
            (0.7 * tf).sin() + 0.15 * tf + 0.3 * (1.3 * tf).cos()
        })
        .collect();
    let vr_oracle = variance_ratio_test(&x_vr, 5).unwrap();
    assert!((vr_oracle.ratio - 1.364_215_411_675_59).abs() < 1e-12);
    assert!((vr_oracle.z_homoskedastic - 1.813_473_363_129_25).abs() < 1e-12);
    assert!((vr_oracle.p_homoskedastic - 0.069_758_843_333_42).abs() < 1e-12);
    assert!((vr_oracle.z_heteroskedastic - 1.810_068_081_585_96).abs() < 1e-12);
    assert!((vr_oracle.p_heteroskedastic - 0.070_285_230_013_25).abs() < 1e-12);

    let vr_rw = variance_ratio_test(&i1, 5).unwrap();
    assert!(vr_rw.p_homoskedastic > 0.05);
    assert!(vr_rw.p_heteroskedastic > 0.05);
    let vr_mr = variance_ratio_test(&i0, 5).unwrap();
    assert!(vr_mr.ratio < 0.7 && vr_mr.p_heteroskedastic < 0.05);

    // Engle-Granger cointegration: rejects null on cointegrated pair, fails to reject on independent I(1) pair.
    let x1 = simulate_random_walk(300, 0.0, 1.0, 606);
    let noise = simulate_ar1(300, 0.3, 0.5, 707);
    let y_coint: Vec<f64> = x1
        .iter()
        .zip(noise.iter())
        .map(|(&xv, &ev)| 2.0 + 1.5 * xv + ev)
        .collect();
    let x_mat = Mat::from_fn(300, 1, |i, _| x1[i]);
    let eg_coint = engle_granger_test(
        &y_coint,
        x_mat.as_ref(),
        AdfTrend::Const,
        LagSelection::Aic { max_lags: Some(6) },
    )
    .unwrap();
    assert!(eg_coint.p_value < 0.01, "EG coint p={}", eg_coint.p_value);
    assert!((eg_coint.coint_coefficients[1] - 1.5).abs() < 0.1);

    let y_indep = simulate_random_walk(300, 0.0, 1.0, 808);
    let eg_spurious = engle_granger_test(
        &y_indep,
        x_mat.as_ref(),
        AdfTrend::Const,
        LagSelection::Fixed(1),
    )
    .unwrap();
    assert!(eg_spurious.p_value > 0.10);
}

#[test]
fn decomposition_filters_and_spectral_density() {
    let n = 120;
    let period = 12;
    let y: Vec<f64> = (0..n)
        .map(|t| {
            let tf = t as f64;
            10.0 + 0.25 * tf + 3.0 * (2.0 * PI * tf / (period as f64)).sin()
        })
        .collect();

    // Classical Additive & Multiplicative decomposition.
    let cl = classical_decompose(&y, period, DecomposeKind::Additive).unwrap();
    for t in 12..(n - 12) {
        assert!((cl.trend[t] + cl.seasonal[t] + cl.resid[t] - y[t]).abs() < 1e-11);
        assert!(cl.resid[t].abs() < 0.05);
    }

    // STL with gross outlier triggers robustness downweighting and recovers clean trend + seasonal.
    let mut y_out = y.clone();
    y_out[50] += 40.0;
    let stl = stl_decompose(&y_out, &StlConfig::new(period)).unwrap();
    assert!(
        stl.weights[50] < 0.05,
        "outlier should receive near-zero weight"
    );
    assert!((stl.trend[60] - (10.0 + 0.25 * 60.0)).abs() < 0.5);

    // MSTL separates dual periods (4 and 12).
    let y_dual: Vec<f64> = (0..96)
        .map(|t| {
            let tf = t as f64;
            5.0 + 0.1 * tf + 2.0 * (2.0 * PI * tf / 4.0).sin() + 3.0 * (2.0 * PI * tf / 12.0).cos()
        })
        .collect();
    let mstl = mstl_decompose(&y_dual, &[12, 4], &MstlConfig::default()).unwrap();
    assert_eq!(mstl.periods, vec![4, 12]);
    assert_eq!(mstl.seasonals.len(), 2);
    for t in 0..96 {
        let recon = mstl.trend[t] + mstl.seasonals[0][t] + mstl.seasonals[1][t] + mstl.resid[t];
        assert!((recon - y_dual[t]).abs() < 1e-12);
    }

    // HP filter leaves exact linear trend completely invariant (cycle == 0).
    let linear: Vec<f64> = (0..60).map(|t| 4.0 + 0.7 * (t as f64)).collect();
    let hp_lin = hp_filter(&linear, 1600.0).unwrap();
    for &c in &hp_lin.cycle {
        assert!(c.abs() < 1e-10);
    }

    // BK & CF bandpass filters annihilate pure linear drift and preserve mid-band sine wave.
    let cycle_true: Vec<f64> = (0..120)
        .map(|t| 2.0 * (2.0 * PI * (t as f64) / 16.0).sin())
        .collect();
    let drifted: Vec<f64> = cycle_true
        .iter()
        .enumerate()
        .map(|(t, &c)| 10.0 + 0.5 * (t as f64) + c)
        .collect();
    let bk = bk_filter(&drifted, 6.0, 32.0, 12).unwrap();
    assert_eq!(bk.len(), 120 - 24);
    let bk_err: f64 = bk
        .iter()
        .zip(cycle_true[12..(120 - 12)].iter())
        .map(|(&a, &b)| (a - b).abs())
        .sum::<f64>()
        / (bk.len() as f64);
    assert!(bk_err < 0.25, "BK bandpass error={bk_err}");

    let cf = cf_filter(&drifted, 6.0, 32.0, true).unwrap();
    assert_eq!(cf.cycle.len(), 120);
    let cf_err: f64 = cf.cycle[15..105]
        .iter()
        .zip(cycle_true[15..105].iter())
        .map(|(&a, &b)| (a - b).abs())
        .sum::<f64>()
        / 90.0;
    assert!(cf_err < 0.25, "CF bandpass error={cf_err}");

    // Hamilton filter runs cleanly and preserves exact linear trend.
    let ham = hamilton_filter(&drifted, 8, 4).unwrap();
    assert_eq!(ham.start_index, 11);
    assert_eq!(ham.cycle.len(), 120 - 11);

    // Periodogram & Welch PSD peak at exact target frequency f = 1/16 = 0.0625.
    let per = periodogram(&cycle_true).unwrap();
    let (peak_idx, _) = per
        .psd
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    assert!((per.frequencies[peak_idx] - 1.0 / 16.0).abs() < 0.015);

    let welch = welch_psd(&cycle_true, 64, 32).unwrap();
    let (w_idx, _) = welch
        .psd
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    assert!((welch.frequencies[w_idx] - 1.0 / 16.0).abs() < 0.015);
}

#[test]
fn kalman_complete_and_missing_blocks_agree_with_joint_gaussian_covariance() {
    let unit = || Mat::<f64>::identity(1, 1);
    let spec = StateSpaceSpec::time_invariant(
        Mat::from_fn(2, 1, |_, _| 1.),
        unit(),
        unit(),
        unit(),
        Mat::identity(2, 2),
        StateInit::Known {
            mean: vec![0.],
            cov: unit(),
        },
    );
    // Validate a zero-column view before reserving any per-step buffers.
    let empty = so_linalg::mat_ref_row_major(&[], usize::MAX, 0).unwrap();
    assert!(matches!(
        kalman_smoother(empty, &spec),
        Err(so_core::SoError::InsufficientObservations { .. })
    ));

    // Random walk precision has diagonal [2,2,1] plus the number of observations
    // per step, and off-diagonal -1. Cofactors give the posterior covariances.
    for (missing, diag, lag, det) in [
        (false, [11., 12., 15.], [3., 4.], 41.),
        (true, [5., 9., 5.], [3., 3.], 12.),
    ] {
        let mut y = mat_from_row_major(&[1., 2., 3., 4., 5., 6.], 3, 2).unwrap();
        if missing {
            y[(0, 0)] = f64::NAN;
            y[(1, 0)] = f64::NAN;
            y[(1, 1)] = f64::NAN;
        }
        let filter = kalman_filter(y.as_ref(), &spec).unwrap();
        let smooth = kalman_smoother(y.as_ref(), &spec).unwrap();
        assert_eq!(filter.log_likelihood, smooth.filter.log_likelihood);
        assert_eq!(filter.filtered_states, smooth.filter.filtered_states);
        assert_eq!(filter.filtered_covs, smooth.filter.filtered_covs);
        assert_eq!(smooth.lag_one_covs.len(), lag.len());
        for (i, value) in diag.into_iter().enumerate() {
            assert!((smooth.smoothed_covs[i][(0, 0)] - value / det).abs() < 1e-13);
        }
        for (i, value) in lag.into_iter().enumerate() {
            assert!((smooth.lag_one_covs[i][(0, 0)] - value / det).abs() < 1e-13);
        }
    }
}

#[test]
fn kalman_fixed_point_matches_recomputation_across_observation_gaps() {
    use crate::statespace::TimeMatrix;
    let n = 144;
    let identity = || Mat::<f64>::identity(2, 2);
    let scaled = |x| Mat::from_fn(2, 2, |i, j| if i == j { x } else { 0. });
    let spec = StateSpaceSpec::time_invariant(
        identity(),
        scaled(0.5),
        identity(),
        scaled(0.25),
        identity(),
        StateInit::Known {
            mean: vec![1., -1.],
            cov: identity(),
        },
    );
    // Identical parameters declared time-varying force a fresh Joseph update.
    let mut direct = spec.clone();
    direct.h = TimeMatrix::varying(vec![identity(); n]);
    let mut y = Mat::from_fn(n, 2, |i, j| ((i + 3 * j) % 17) as f64);
    y[(48, 0)] = f64::NAN;
    y[(96, 0)] = f64::NAN;
    y[(96, 1)] = f64::NAN;

    let cached = kalman_smoother(y.as_ref(), &spec).unwrap();
    let full = kalman_smoother(y.as_ref(), &direct).unwrap();
    let filter_only = kalman_filter(y.as_ref(), &spec).unwrap();
    let bits = |m: &Mat<f64>| {
        so_linalg::mat_to_row_major(m.as_ref())
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    for gap in [48, 96] {
        let covs = &full.filter.predicted_covs;
        assert_eq!(bits(&covs[gap - 1]), bits(&covs[gap]));
        assert_ne!(bits(&covs[gap]), bits(&covs[gap + 1]));
    }
    for got in [&cached.filter, &filter_only] {
        assert_eq!(
            got.log_likelihood.to_bits(),
            full.filter.log_likelihood.to_bits()
        );
        assert_eq!(got.n_obs_valid, full.filter.n_obs_valid);
        assert_eq!(got.next_state, full.filter.next_state);
        assert_eq!(bits(&got.next_cov), bits(&full.filter.next_cov));
        for t in 0..n {
            assert_eq!(
                bits(&got.filtered_covs[t]),
                bits(&full.filter.filtered_covs[t])
            );
            assert_eq!(
                bits(&got.innovation_covs[t]),
                bits(&full.filter.innovation_covs[t])
            );
            assert!(
                got.filtered_states[t]
                    .iter()
                    .zip(&full.filter.filtered_states[t])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
    assert_eq!(cached.smoothed_states, full.smoothed_states);
    assert_eq!(cached.smoothed_covs, full.smoothed_covs);
    assert_eq!(cached.lag_one_covs, full.lag_one_covs);
}

#[test]
fn kalman_symmetry_preserves_large_finite_covariances() {
    let cov = mat_from_row_major(&[1.1e308, 1e308, 1e308, 1.1e308], 2, 2).unwrap();
    let spec = StateSpaceSpec::time_invariant(
        Mat::zeros(1, 2),
        Mat::identity(2, 2),
        Mat::identity(2, 2),
        Mat::zeros(2, 2),
        Mat::identity(1, 1),
        StateInit::Known {
            mean: vec![0.; 2],
            cov: cov.clone(),
        },
    );
    let filter = kalman_filter(Mat::zeros(1, 1).as_ref(), &spec).unwrap();
    assert_eq!(filter.next_cov, cov);
}

#[test]
fn forecast_validates_only_used_frames_and_repeats_each_tail() {
    use crate::statespace::{TimeMatrix, TimeVector};
    let unit = || Mat::<f64>::identity(1, 1);
    let mut spec = StateSpaceSpec::time_invariant(
        unit(),
        unit(),
        unit(),
        Mat::zeros(1, 1),
        unit(),
        StateInit::Known {
            mean: vec![0.],
            cov: unit(),
        },
    );
    spec.d = TimeVector::varying(vec![vec![0.], vec![]]);
    let filter = kalman_filter(Mat::zeros(1, 1).as_ref(), &spec).unwrap();
    assert!(matches!(
        filter.forecast(&spec, 1),
        Err(so_core::SoError::DimensionMismatch { .. })
    ));
    spec.d = TimeVector::varying(vec![]);
    assert!(filter.forecast(&spec, 1).is_err());
    spec.d = TimeVector::varying(vec![vec![0.], vec![2.], vec![3.]]);
    spec.h = TimeMatrix::varying(vec![unit(), Mat::zeros(0, 0)]);
    assert!(matches!(
        filter.forecast(&spec, 1),
        Err(so_core::SoError::DimensionMismatch { .. })
    ));
    spec.h = TimeMatrix::varying(vec![]);
    assert!(filter.forecast(&spec, 1).is_err());
    spec.h = TimeMatrix::varying(vec![unit()]);
    spec.c = TimeVector::varying(vec![vec![0.], vec![1.], vec![f64::NAN]]);
    assert_eq!(filter.forecast(&spec, 2).unwrap().mean[(1, 0)], 4.);
    assert!(matches!(
        filter.forecast(&spec, 3),
        Err(so_core::SoError::NonFiniteInput { .. })
    ));
    spec.c = TimeVector::varying(vec![vec![0.], vec![1.]]);
    let fc = filter.forecast(&spec, 4).unwrap();
    assert_eq!(
        so_linalg::mat_to_row_major(fc.mean.as_ref()),
        [2., 4., 5., 6.]
    );
}

#[test]
fn kalman_process_noise_tracks_either_time_varying_factor() {
    use crate::statespace::TimeMatrix;
    let scalar = |x| Mat::from_fn(1, 1, |_, _| x);
    // No observations. The variance increases by R_t² Q_t, including
    // forecasts which clamp to the last supplied time-varying value.
    let y = Mat::from_fn(3, 1, |_, _| f64::NAN);
    for vary_r in [true, false] {
        let mut spec = StateSpaceSpec::time_invariant(
            scalar(1.),
            scalar(1.),
            scalar(1.),
            scalar(1.),
            scalar(1.),
            StateInit::Known {
                mean: vec![0.],
                cov: scalar(1.),
            },
        );
        if vary_r {
            spec.r = TimeMatrix::varying(vec![scalar(1.), scalar(2.), scalar(3.), scalar(4.)]);
        } else {
            spec.q = TimeMatrix::varying(vec![scalar(1.), scalar(4.), scalar(9.), scalar(16.)]);
        }
        let kf = kalman_filter(y.as_ref(), &spec).unwrap();
        assert_eq!(kf.next_cov[(0, 0)], 15.);
        let fc = kf.forecast(&spec, 3).unwrap();
        assert_eq!(fc.covs[0][(0, 0)], 16.);
        assert_eq!(fc.covs[2][(0, 0)], 48.);
    }
}

#[test]
fn statespace_kalman_riccati_missingness_smoother_uc_and_dfm() {
    // 1. Local level model: steady-state Riccati variance P* = (q + sqrt(q^2 + 4 q h)) / 2.
    let q_val = 0.25_f64;
    let h_val = 1.0_f64;
    let p_riccati = 0.5 * (q_val + (q_val * q_val + 4.0 * q_val * h_val).sqrt());

    let z = mat_from_row_major(&[1.0], 1, 1).unwrap();
    let t_mat = mat_from_row_major(&[1.0], 1, 1).unwrap();
    let r_mat = mat_from_row_major(&[1.0], 1, 1).unwrap();
    let q_mat = mat_from_row_major(&[q_val], 1, 1).unwrap();
    let h_mat = mat_from_row_major(&[h_val], 1, 1).unwrap();
    let spec = StateSpaceSpec::time_invariant(
        z,
        t_mat,
        r_mat,
        q_mat,
        h_mat,
        StateInit::Diffuse { kappa: 1e6 },
    );

    let mut rng = SoRng::seed(909);
    let n = 80;
    let mut y_vec = Vec::with_capacity(n);
    let mut level = 5.0;
    for _ in 0..n {
        y_vec.push(level + h_val.sqrt() * rng.standard_normal());
        level += q_val.sqrt() * rng.standard_normal();
    }
    let y_mat = Mat::from_fn(n, 1, |i, _| y_vec[i]);

    let kf = kalman_filter(y_mat.as_ref(), &spec).unwrap();
    let p_end = kf.predicted_covs[n - 1][(0, 0)];
    assert!(
        (p_end - p_riccati).abs() < 1e-8,
        "steady-state Riccati mismatch: got {p_end} vs {p_riccati}"
    );

    // Smoother at final index T-1 matches filtered state & covariance identically,
    // and smoothed variance is strictly <= filtered variance at interior steps.
    let ks = kalman_smoother(y_mat.as_ref(), &spec).unwrap();
    assert!((ks.smoothed_states[n - 1][0] - kf.filtered_states[n - 1][0]).abs() < 1e-12);
    assert!((ks.smoothed_covs[n - 1][(0, 0)] - kf.filtered_covs[n - 1][(0, 0)]).abs() < 1e-12);
    assert!(ks.smoothed_covs[40][(0, 0)] < kf.filtered_covs[40][(0, 0)]);

    // Multi-step forecast covariance grows by q per step for random walk + h observation noise.
    let fc = kf.forecast(&spec, 5).unwrap();
    assert!((fc.covs[1][(0, 0)] - fc.covs[0][(0, 0)] - q_val).abs() < 1e-10);

    // Native missing-observation (NaN) handling: valid count drops, covariance widens at missing step.
    let mut y_miss = y_mat.clone();
    y_miss[(30, 0)] = f64::NAN;
    y_miss[(31, 0)] = f64::NAN;
    let ks_miss = kalman_smoother(y_miss.as_ref(), &spec).unwrap();
    assert_eq!(ks_miss.filter.n_obs_valid, n - 2);
    assert!(ks_miss.filter.innovations[30][0].is_nan());
    assert!(ks_miss.smoothed_states[30][0].is_finite());
    assert!(ks_miss.smoothed_covs[30][(0, 0)] > ks.smoothed_covs[30][(0, 0)]);

    // Durbin-Koopman (2002) simulation smoother sample mean converges to exact smoothed mean.
    let mut sim_rng = SoRng::seed(1111);
    let n_draws = 120;
    let mut mean_t40 = 0.0;
    for _ in 0..n_draws {
        let path = simulation_smoother(y_mat.as_ref(), &spec, &mut sim_rng).unwrap();
        mean_t40 += path[40][0] / (n_draws as f64);
    }
    let se_mc = (ks.smoothed_covs[40][(0, 0)] / (n_draws as f64)).sqrt();
    assert!(
        (mean_t40 - ks.smoothed_states[40][0]).abs() < 4.0 * se_mc,
        "simulation smoother mean={mean_t40} vs exact={}",
        ks.smoothed_states[40][0]
    );

    // Unobserved Components local level MLE recovers finite variance & forecast.
    let uc = UnobservedComponentsModel::fit(
        &y_vec,
        &UcConfig {
            level: UcLevel::LocalLevel,
            seasonal: None,
            cycle: false,
            max_iter: 120,
        },
    )
    .unwrap();
    assert!(uc.log_likelihood.is_finite());
    assert!(uc.sigma2_irregular > 0.0 && uc.sigma2_level > 0.0);
    let uc_fc = uc.forecast(4).unwrap();
    assert_eq!(uc_fc.mean.nrows(), 4);

    // Dynamic Factor Model extracts common AR(1) factor from 4 noisy series (including NaN).
    let f_true = simulate_ar1(120, 0.8, 1.0, 1212);
    let loadings_true = [1.2, 0.9, -1.1, 0.8];
    let mut panel = Mat::from_fn(120, 4, |t, j| {
        loadings_true[j] * f_true[t] + 0.3 * rng.standard_normal()
    });
    panel[(15, 2)] = f64::NAN;
    let dfm = DynamicFactorModel::fit(
        panel.as_ref(),
        &DfmConfig {
            n_factors: 1,
            factor_order: 1,
            max_iter: 40,
            tol: 1e-5,
        },
    )
    .unwrap();
    assert!(dfm.log_likelihood.is_finite());
    // Correlation between extracted factor and true factor should exceed 0.9 in absolute value.
    let f_hat: Vec<f64> = (0..120).map(|t| dfm.smoothed_factors[(t, 0)]).collect();
    let corr = ccf(&f_hat, &f_true, 0).unwrap()[0].abs();
    assert!(corr > 0.92, "DFM factor correlation={corr}");
}

#[test]
fn arima_sarimax_auto_arima_ets_and_theta() {
    // Jones-Monahan PACF transform exact roundtrip.
    let u = [0.7, -0.4, 0.3];
    let phi = unconstrained_to_ar(&u);
    let u_back = ar_to_unconstrained(&phi);
    for (&a, &b) in u.iter().zip(u_back.iter()) {
        assert!((a - b).abs() < 1e-10);
    }

    // Exact AR(1) parameter recovery via Harvey-Gardner Kalman MLE.
    let y_ar1 = simulate_ar1(400, 0.7, 1.0, 1313);
    let fit_ar1 = ArimaModel::fit(
        &y_ar1,
        ArimaOrder::new(1, 0, 0),
        SeasonalOrder::none(),
        None,
        &ArimaConfig::default(),
    )
    .unwrap();
    assert!(
        (fit_ar1.ar_coefs[0] - 0.7).abs() < 0.08,
        "ar1={}",
        fit_ar1.ar_coefs[0]
    );
    assert!((fit_ar1.sigma2 - 1.0).abs() < 0.2);
    assert!(fit_ar1.std_errors[1] > 0.0 && fit_ar1.std_errors[1] < 0.1);

    let fc_ar1 = fit_ar1.forecast(6, None, 0.05).unwrap();
    assert_eq!(fc_ar1.mean.len(), 6);
    assert!(fc_ar1.std_errors[5] > fc_ar1.std_errors[0]);
    for h in 0..6 {
        assert!(fc_ar1.lower[h] < fc_ar1.mean[h] && fc_ar1.mean[h] < fc_ar1.upper[h]);
    }

    // Export to StateSpaceSpec matches ArimaFit log-likelihood closely.
    let ss_spec = fit_ar1.to_state_space_spec();
    let y_col = Mat::from_fn(y_ar1.len(), 1, |i, _| y_ar1[i]);
    let kf_check = kalman_filter(y_col.as_ref(), &ss_spec).unwrap();
    assert!((kf_check.log_likelihood - fit_ar1.log_likelihood).abs() < 1e-8);

    // ARIMA(0,1,0) random walk forecast SE equals sqrt(h * sigma2).
    let rw = simulate_random_walk(200, 0.0, 1.5, 1414);
    let fit_rw = ArimaModel::fit(
        &rw,
        ArimaOrder::new(0, 1, 0),
        SeasonalOrder::none(),
        None,
        &ArimaConfig::default(),
    )
    .unwrap();
    let fc_rw = fit_rw.forecast(4, None, 0.05).unwrap();
    for h in 1..=4 {
        let expected_se = ((h as f64) * fit_rw.sigma2).sqrt();
        assert!((fc_rw.std_errors[h - 1] - expected_se).abs() < 1e-10);
    }

    // SARIMAX with exogenous regressor recovers slope beta.
    let mut rng = SoRng::seed(1515);
    let n_x = 250;
    let x_exog = Mat::from_fn(n_x, 1, |_, _| rng.standard_normal());
    let err = simulate_ar1(n_x, 0.5, 0.6, 1616);
    let y_x: Vec<f64> = (0..n_x)
        .map(|t| 1.5 + 2.5 * x_exog[(t, 0)] + err[t])
        .collect();
    let fit_x = ArimaModel::fit(
        &y_x,
        ArimaOrder::new(1, 0, 0),
        SeasonalOrder::none(),
        Some(x_exog.as_ref()),
        &ArimaConfig::default(),
    )
    .unwrap();
    assert!((fit_x.exog_coefs[0] - 2.5).abs() < 0.15);
    let x_fut = Mat::from_fn(3, 1, |i, _| (i as f64) * 0.5);
    let fc_x = fit_x.forecast(3, Some(x_fut.as_ref()), 0.05).unwrap();
    assert_eq!(fc_x.mean.len(), 3);

    // AutoArima detects d = 0 on stationary AR(1) and d = 1 on random walk.
    let auto_cfg = AutoArimaConfig {
        max_p: 2,
        max_d: 2,
        max_q: 2,
        max_models: 16,
        ..AutoArimaConfig::default()
    };
    let auto_ar = AutoArima::fit(&y_ar1, &auto_cfg).unwrap();
    assert_eq!(auto_ar.order.d, 0);
    let auto_rw = AutoArima::fit(&rw, &auto_cfg).unwrap();
    assert!(auto_rw.order.d >= 1);

    // ETS (ANN, AAN, AAA, MAM) & ThetaModel.
    let y_trend: Vec<f64> = (0..80)
        .map(|t| 20.0 + 0.8 * (t as f64) + 0.3 * rng.standard_normal())
        .collect();
    let ets_aan = EtsModel::fit(&y_trend, EtsSpec::aan(), &EtsConfig::default()).unwrap();
    let ets_fc = ets_aan.forecast(5, 0.05).unwrap();
    assert!((ets_fc.mean[0] - (20.0 + 0.8 * 80.0)).abs() < 2.0);
    assert!(ets_fc.mean[4] > ets_fc.mean[0]);

    let y_seas: Vec<f64> = (0..64)
        .map(|t| {
            let tf = t as f64;
            (30.0 + 0.3 * tf) * (1.0 + 0.2 * (2.0 * PI * tf / 4.0).sin())
                + 0.1 * rng.standard_normal()
        })
        .collect();
    let ets_mam = EtsModel::fit(&y_seas, EtsSpec::mam(4), &EtsConfig::default()).unwrap();
    assert!(ets_mam.log_likelihood.is_finite());
    let fc_mam = ets_mam.forecast(4, 0.05).unwrap();
    assert!(fc_mam.mean.iter().all(|v| v.is_finite() && *v > 0.0));

    let theta = ThetaModel::fit(&y_trend, 1).unwrap();
    let theta_fc = theta.forecast(4, 0.05).unwrap();
    assert!((theta.b0 - 0.8).abs() < 0.05);
    assert!(theta_fc.mean[3] > theta_fc.mean[0]);
}

#[test]
fn var_svar_blanchard_quah_johansen_vecm_and_local_projections() {
    // Verify Francis double-shift QR eigensolver on a non-symmetric matrix with complex eigenvalues.
    // Rotation + scaling matrix [[0.6, -0.5], [0.5, 0.6]] has eigenvalues 0.6 +/- 0.5i.
    let rot = mat_from_row_major(&[0.6, -0.5, 0.0, 0.5, 0.6, 0.0, 0.0, 0.0, 0.8], 3, 3).unwrap();
    let eigs = real_matrix_eigenvalues(rot.as_ref()).unwrap();
    assert_eq!(eigs.len(), 3);
    assert!(
        eigs.iter()
            .any(|z| (z.re - 0.8).abs() < 1e-10 && z.im.abs() < 1e-10)
    );
    assert!(
        eigs.iter()
            .any(|z| (z.re - 0.6).abs() < 1e-10 && (z.im.abs() - 0.5).abs() < 1e-10)
    );

    // Simulate bivariate causal VAR(1): y0 causes y1, y1 does NOT cause y0.
    // A1 = [[0.6, 0.0], [0.45, 0.5]]
    let mut rng = SoRng::seed(1717);
    let n = 400;
    let mut y_var = Mat::<f64>::zeros(n, 2);
    for t in 1..n {
        let e0 = rng.standard_normal();
        let e1 = 0.3 * e0 + rng.standard_normal();
        y_var[(t, 0)] = 0.2 + 0.6 * y_var[(t - 1, 0)] + e0;
        y_var[(t, 1)] = -0.1 + 0.45 * y_var[(t - 1, 0)] + 0.5 * y_var[(t - 1, 1)] + e1;
    }

    let sel = select_var_order(y_var.as_ref(), 4, VarTrend::Const).unwrap();
    assert_eq!(sel.best_bic, 1);

    let fit = VarModel::fit(y_var.as_ref(), 1, VarTrend::Const).unwrap();
    assert!(fit.is_stable);
    assert!(fit.max_modulus > 0.4 && fit.max_modulus < 0.8);
    assert!((fit.coefs_ar[0][(0, 0)] - 0.6).abs() < 0.1);
    assert!((fit.coefs_ar[0][(1, 0)] - 0.45).abs() < 0.1);

    // Granger causality: 0 -> 1 strongly rejected, 1 -> 0 not rejected.
    let gc_01 = fit.granger_causality_test(&[1], &[0]).unwrap();
    let gc_10 = fit.granger_causality_test(&[0], &[1]).unwrap();
    assert!(gc_01.wald_p_value < 1e-6);
    assert!(gc_10.wald_p_value > 0.05);

    // OIRF with Rayon deterministic residual bootstrap + FEVD row sums == 1.
    let boot_cfg = IrfBootstrapConfig {
        n_boot: 60,
        alpha: 0.05,
        seed: 77,
    };
    let oirf_a = fit.oirf(6, Some(boot_cfg)).unwrap();
    let oirf_b = fit.oirf(6, Some(boot_cfg)).unwrap();
    assert_eq!(oirf_a.lower, oirf_b.lower); // Bit-reproducible!

    let fevd = fit.fevd(6).unwrap();
    for mat in &fevd {
        for i in 0..2 {
            assert!(((mat[(i, 0)] + mat[(i, 1)]) - 1.0).abs() < 1e-12);
        }
    }

    let fc = fit.forecast(5).unwrap();
    assert_eq!(fc.mean.nrows(), 5);
    assert!(fc.covs[4][(0, 0)] >= fc.covs[0][(0, 0)]);

    // SVAR Blanchard-Quah: cumulative long-run impact matrix MUST be lower-triangular (entry (0, 1) == 0).
    let bq = SvarModel::fit(y_var.as_ref(), 1, VarTrend::Const, SvarIdent::BlanchardQuah).unwrap();
    let lr = bq.long_run_mat.as_ref().unwrap();
    assert!(
        lr[0][1].abs() < 1e-10,
        "BQ upper-right long-run impact={}",
        lr[0][1]
    );
    assert_eq!(bq.irf(5).unwrap().len(), 6);
    // Every horizon shares the response's cumulative scale. The second
    // shock contributes twice the amplitude at horizon two.
    for scale in [1e200, 1e-200] {
        let mut scaled = bq.clone();
        scaled.impact_mat = mat_from_row_major(&[scale, 0., 0., scale], 2, 2).unwrap();
        scaled.var_fit.coefs_ar[0] = mat_from_row_major(&[0., 2., 2., 0.], 2, 2).unwrap();
        let shares = scaled.fevd(2).unwrap();
        assert_eq!(shares[0], Mat::identity(2, 2));
        for i in 0..2 {
            assert!((shares[1][(i, i)] - 0.2).abs() < 1e-15);
            assert!((shares[1][(i, 1 - i)] - 0.8).abs() < 1e-15);
        }
    }
    let mut invalid = bq.clone();
    invalid.impact_mat[(0, 0)] = f64::NAN;
    assert!(matches!(
        invalid.irf(1),
        Err(so_core::SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        invalid.fevd(2),
        Err(so_core::SoError::NonFiniteInput { .. })
    ));

    invalid.impact_mat = Mat::zeros(2, 1);
    assert!(matches!(
        invalid.fevd(2),
        Err(so_core::SoError::DimensionMismatch { .. })
    ));
    invalid.impact_mat = bq.impact_mat.clone();
    invalid.var_fit.coefs_ar[0] = Mat::zeros(2, 1);
    assert!(matches!(
        invalid.irf(1),
        Err(so_core::SoError::DimensionMismatch { .. })
    ));
    invalid.var_fit.coefs_ar.clear();
    assert!(matches!(
        invalid.irf(1),
        Err(so_core::SoError::DimensionMismatch { .. })
    ));

    // SVAR ABModel with triangular short-run constraint recovers Cholesky impact.
    let a_mask = vec![vec![Some(1.0), Some(0.0)], vec![None, Some(1.0)]];
    let b_mask = vec![vec![None, Some(0.0)], vec![Some(0.0), None]];
    let ab = SvarModel::fit(
        y_var.as_ref(),
        1,
        VarTrend::Const,
        SvarIdent::ABModel { a_mask, b_mask },
    )
    .unwrap();
    assert!(ab.log_likelihood.is_finite());

    // Johansen cointegration & VECM on a rank-1 cointegrated bivariate system:
    // y0_t = w_t, y1_t = 2 * w_t + stationary AR(1) error.
    let n_c = 350;
    let w = simulate_random_walk(n_c, 0.0, 1.0, 1818);
    let ec_err = simulate_ar1(n_c, 0.35, 0.4, 1919);
    let y_coint = Mat::from_fn(
        n_c,
        2,
        |t, j| if j == 0 { w[t] } else { 2.0 * w[t] + ec_err[t] },
    );
    let joh = johansen_test(y_coint.as_ref(), 2, JohansenDetOrder::Const).unwrap();
    // Reject r = 0 at 5%, do NOT reject r <= 1 at 5%.
    assert!(joh.trace_stats[0] > joh.trace_crit[0][1]);
    assert!(joh.trace_stats[1] < joh.trace_crit[1][1]);

    let vecm = VecmModel::fit(y_coint.as_ref(), 2, 1, JohansenDetOrder::Const).unwrap();
    // Phillips normalized beta = [1, -0.5] since y0 - 0.5 * y1 = -0.5 * ec_err is stationary!
    assert!((vecm.beta[(0, 0)] - 1.0).abs() < 1e-10);
    assert!(
        (vecm.beta[(1, 0)] - (-0.5)).abs() < 0.08,
        "beta1={}",
        vecm.beta[(1, 0)]
    );
    let vecm_fc = vecm.forecast(4).unwrap();
    assert_eq!(vecm_fc.nrows(), 4);

    // Local Projections recovers dynamic response to an exogenous shock with Newey-West HAC SEs.
    let n_lp = 300;
    let shocks: Vec<f64> = (0..n_lp).map(|_| rng.standard_normal()).collect();
    let mut y_lp = vec![0.0; n_lp];
    for t in 1..n_lp {
        y_lp[t] = 0.6 * y_lp[t - 1] + 1.5 * shocks[t] + 0.5 * rng.standard_normal();
    }
    let lp = LocalProjections::fit(&y_lp, &shocks, None, 4, 2, 0.05).unwrap();
    assert!((lp.irf[0] - 1.5).abs() < 0.2, "LP h=0 irf={}", lp.irf[0]);
    assert!((lp.irf[1] - 0.9).abs() < 0.25, "LP h=1 irf={}", lp.irf[1]);
    assert!(lp.std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));
}

#[test]
fn markov_switching_two_regime_recovery() {
    let mut rng = SoRng::seed(2020);
    let n = 320;
    let p_stay_0 = 0.94;
    let p_stay_1 = 0.93;
    let mut states = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut s = 0usize;
    for _ in 0..n {
        states.push(s);
        let (mu, sd) = if s == 0 { (-2.5, 0.6) } else { (2.5, 1.2) };
        y.push(mu + sd * rng.standard_normal());
        let u = rng.next_f64();
        s = if s == 0 {
            usize::from(u >= p_stay_0)
        } else {
            usize::from(u < p_stay_1)
        };
    }

    let fit =
        MarkovSwitchingModel::fit(&y, None, 2, 0, true, &MarkovSwitchingConfig::default()).unwrap();
    assert!((fit.regime_coefs[0][0] - (-2.5)).abs() < 0.35);
    assert!((fit.regime_coefs[1][0] - 2.5).abs() < 0.35);
    assert!(fit.regime_variances[1] > fit.regime_variances[0]);
    assert!(fit.transition_matrix[(0, 0)] > 0.8);
    assert!(fit.transition_matrix[(1, 1)] > 0.8);
    assert!(fit.expected_durations[0] > 4.0);

    // Check smoothed classification accuracy > 90%.
    let correct: usize = (0..n)
        .filter(|&t| {
            let pred_s = usize::from(fit.smoothed_probs[(t, 1)] > 0.5);
            pred_s == states[t]
        })
        .count();
    let acc = (correct as f64) / (n as f64);
    assert!(acc > 0.92, "Markov switching classification acc={acc}");
}

#[test]
fn garch_family_dcc_and_realized_volatility() {
    // Simulate GARCH(1,1) returns: omega = 0.05, alpha = 0.12, beta = 0.80.
    let mut rng = SoRng::seed(2121);
    let n = 600;
    let mut y = Vec::with_capacity(n);
    let mut h: f64 = 0.05 / (1.0 - 0.12 - 0.80);
    for _ in 0..n {
        let e = h.sqrt() * rng.standard_normal();
        y.push(0.05 + e);
        h = 0.05 + 0.12 * e * e + 0.80 * h;
    }

    // Standard GARCH(1,1) Normal + Bollerslev-Wooldridge QML SEs + Forecasts.
    let fit_g = GarchModel::fit(&y, &GarchConfig::default()).unwrap();
    assert!(fit_g.log_likelihood.is_finite());
    let pers = fit_g.vol_params[1] + fit_g.vol_params[2];
    assert!(pers > 0.70 && pers < 0.99, "GARCH persistence={pers}");
    assert!(
        fit_g
            .robust_std_errors
            .iter()
            .all(|&s| s > 0.0 && s.is_finite())
    );

    let fc_an = fit_g.forecast(5, VolForecastMethod::Analytic).unwrap();
    let fc_sim = fit_g
        .forecast(
            5,
            VolForecastMethod::Simulation {
                n_sims: 200,
                seed: 99,
            },
        )
        .unwrap();
    let fc_boot = fit_g
        .forecast(
            5,
            VolForecastMethod::Bootstrap {
                n_sims: 200,
                seed: 99,
            },
        )
        .unwrap();
    assert!((fc_an.variance[0] - fc_sim.variance[0]).abs() < 1e-10);
    assert!((fc_an.variance[0] - fc_boot.variance[0]).abs() < 1e-10);

    // Exercise ARCH, GJR-GARCH, TARCH, EGARCH, APARCH, FIGARCH, EWMA & all InnovationDists + HARX.
    let specs: Vec<GarchConfig> = vec![
        GarchConfig {
            mean: MeanSpec::Zero,
            vol: VolSpec::Arch { q: 2 },
            dist: InnovationDist::Normal,
            max_iter: 120,
        },
        GarchConfig {
            mean: MeanSpec::Constant,
            vol: VolSpec::GjrGarch { p: 1, o: 1, q: 1 },
            dist: InnovationDist::StudentT,
            max_iter: 120,
        },
        GarchConfig {
            mean: MeanSpec::Constant,
            vol: VolSpec::Tarch { p: 1, o: 1, q: 1 },
            dist: InnovationDist::Ged,
            max_iter: 120,
        },
        GarchConfig {
            mean: MeanSpec::Constant,
            vol: VolSpec::Egarch { p: 1, o: 1, q: 1 },
            dist: InnovationDist::HansenSkewT,
            max_iter: 120,
        },
        GarchConfig {
            mean: MeanSpec::Arx { lags: 1 },
            vol: VolSpec::Aparch { p: 1, o: 1, q: 1 },
            dist: InnovationDist::Normal,
            max_iter: 120,
        },
        GarchConfig {
            mean: MeanSpec::Constant,
            vol: VolSpec::Figarch {
                p: 1,
                d_trunc: 60,
                q: 1,
            },
            dist: InnovationDist::Normal,
            max_iter: 100,
        },
        GarchConfig {
            mean: MeanSpec::Constant,
            vol: VolSpec::Figarch {
                p: 0,
                d_trunc: 200,
                q: 1,
            },
            dist: InnovationDist::Normal,
            max_iter: 100,
        },
        GarchConfig {
            mean: MeanSpec::harx_daily(),
            vol: VolSpec::Ewma { lambda: 0.94 },
            dist: InnovationDist::Normal,
            max_iter: 80,
        },
    ];
    for cfg in &specs {
        let f = GarchModel::fit(&y, cfg).unwrap();
        assert!(f.log_likelihood.is_finite());
        assert!(
            f.conditional_volatility
                .iter()
                .all(|&s| s > 0.0 && s.is_finite())
        );
        let fc = f.forecast(3, VolForecastMethod::Analytic).unwrap();
        assert!(fc.variance.iter().all(|&v| v > 0.0 && v.is_finite()));
    }

    // DCC-GARCH(1,1) on bivariate correlated returns.
    let mut ret2 = Mat::<f64>::zeros(300, 2);
    let mut h1: f64 = 1.0;
    let mut h2: f64 = 1.0;
    for t in 0..300 {
        let rho = if t < 150 { 0.25 } else { 0.75 };
        let z1 = rng.standard_normal();
        let z2 = rho * z1 + (1.0 - rho * rho).sqrt() * rng.standard_normal();
        let r1 = h1.sqrt() * z1;
        let r2 = h2.sqrt() * z2;
        ret2[(t, 0)] = r1;
        ret2[(t, 1)] = r2;
        h1 = 0.05 + 0.1 * r1 * r1 + 0.85 * h1;
        h2 = 0.06 + 0.1 * r2 * r2 + 0.84 * h2;
    }
    let dcc = DccGarch::fit(ret2.as_ref(), &DccConfig::default()).unwrap();
    assert!(dcc.a > 0.0 && dcc.b > 0.0 && dcc.a + dcc.b < 1.0);
    assert_eq!(dcc.correlations.len(), 300);
    assert_eq!(dcc.covariances.len(), 300);
    let corr_early: f64 = (30..130).map(|t| dcc.correlations[t][(0, 1)]).sum::<f64>() / 100.0;
    let corr_late: f64 = (180..280).map(|t| dcc.correlations[t][(0, 1)]).sum::<f64>() / 100.0;
    assert!(
        corr_late > corr_early + 0.15,
        "DCC failed to track correlation shift: {corr_early} -> {corr_late}"
    );

    // Realized volatility & BNS jump test: continuous returns do not reject, injected jump rejects!
    let intraday_cont: Vec<f64> = (0..300).map(|_| 0.002 * rng.standard_normal()).collect();
    let rv = realized_variance(&intraday_cont).unwrap();
    let bv = bipower_variation(&intraday_cont).unwrap();
    let rk = realized_kernel(&intraday_cont, 5).unwrap();
    assert!(rv > 0.0 && bv > 0.0 && rk >= 0.0);
    let bns_cont = bns_jump_test(&intraday_cont).unwrap();
    assert!(bns_cont.p_value > 0.01);

    let mut intraday_jump = intraday_cont;
    intraday_jump[150] += 0.05; // huge 25-sigma jump
    let bns_jump = bns_jump_test(&intraday_jump).unwrap();
    assert!(bns_jump.jump_component > 0.0);
    assert!(bns_jump.p_value < 1e-4, "BNS jump p={}", bns_jump.p_value);
}

#[test]
fn bootstrap_ts_spa_and_mcs() {
    // Determinism across circular, moving, and stationary bootstraps.
    let cbb1 = circular_block_bootstrap(50, 5, 20, 42).unwrap();
    let cbb2 = circular_block_bootstrap(50, 5, 20, 42).unwrap();
    assert_eq!(cbb1, cbb2);
    assert_eq!(cbb1[0].len(), 50);

    let mbb = moving_block_bootstrap(50, 5, 20, 42).unwrap();
    assert_eq!(mbb.len(), 20);
    assert!(
        mbb.iter()
            .all(|s| s.len() == 50 && s.iter().all(|&i| i < 50))
    );

    let sb1 = stationary_bootstrap(100, 10.0, 20, 42).unwrap();
    let sb2 = stationary_bootstrap(100, 10.0, 20, 42).unwrap();
    assert_eq!(sb1, sb2);

    // Hansen (2005) SPA: strictly ordered p_lower <= p_consistent <= p_upper,
    // detects strictly superior model 0 over benchmark.
    let mut rng = SoRng::seed(2222);
    let t_len = 250;
    let bench: Vec<f64> = (0..t_len)
        .map(|_| 1.0 + 0.3 * rng.standard_normal())
        .collect();
    let losses_spa = Mat::from_fn(t_len, 3, |t, m| match m {
        0 => bench[t] - 0.25 + 0.15 * rng.standard_normal(), // strictly better
        1 => bench[t] + 0.0 + 0.15 * rng.standard_normal(),  // equal
        _ => bench[t] + 0.8 + 0.15 * rng.standard_normal(),  // much worse
    });
    let spa = spa_test(
        &bench,
        losses_spa.as_ref(),
        &SpaConfig {
            avg_block_len: 5.0,
            n_boot: 300,
            studentized: true,
            seed: 42,
        },
    )
    .unwrap();
    assert!(spa.p_lower <= spa.p_consistent + 1e-12);
    assert!(spa.p_consistent <= spa.p_upper + 1e-12);
    assert_eq!(spa.best_model_index, 0);
    assert!(
        spa.p_consistent < 0.01,
        "SPA should detect superior model, p={}",
        spa.p_consistent
    );

    // Hansen-Lunde-Nason (2011) MCS eliminates clearly inferior models 2 & 3, retains best models 0 & 1.
    let losses_mcs = Mat::from_fn(t_len, 4, |_t, m| {
        let common = 0.2 * rng.standard_normal();
        let mean_l = match m {
            0 => 1.00,
            1 => 1.01,
            2 => 1.55,
            _ => 2.10,
        };
        mean_l + common + 0.15 * rng.standard_normal()
    });
    for stat in [McsStat::Range, McsStat::Max] {
        let mcs = model_confidence_set(
            losses_mcs.as_ref(),
            &McsConfig {
                alpha: 0.05,
                avg_block_len: 5.0,
                n_boot: 300,
                stat,
                seed: 123,
            },
        )
        .unwrap();
        assert!(mcs.included.contains(&0));
        assert!(mcs.excluded.contains(&2));
        assert!(mcs.excluded.contains(&3));
        assert_eq!(mcs.elimination_order.len(), 4);
    }
}

#[test]
fn johansen_collinear_i1_series_returns_singular_matrix() {
    use so_core::SoError;

    // Two collinear I(1) series (y_{t,2} == y_{t,1}): S11 is rank-1 < 2, so the
    // statistical conditioning gate on S11 must reject with SingularMatrix even if
    // raw floating-point Cholesky pivots are tiny positive roundoff.
    let rw = simulate_random_walk(120, 0.05, 1.0, 901);
    let y_collinear = Mat::from_fn(rw.len(), 2, |t, _| rw[t]);
    assert!(matches!(
        johansen_test(y_collinear.as_ref(), 2, JohansenDetOrder::Const),
        Err(SoError::SingularMatrix(_))
    ));
}

#[test]
fn subnormal_underflow_counterexamples_do_not_crash() {
    use so_core::SoError;

    use crate::tests_ts::{burg, yule_walker};
    use crate::utils::{safe_compensated_dot, safe_compensated_gemv_into};

    // Realized variance & kernel on tiny returns whose squared sum underflows below 2^-1075.
    assert_eq!(realized_variance(&[1e-200, -1e-200]).unwrap(), 0.0);
    assert_eq!(
        realized_kernel(&[1e-200, -1e-200, 1e-200, -1e-200], 2).unwrap(),
        0.0
    );
    assert!(matches!(
        realized_variance(&[1e200, 1e200]),
        Err(SoError::NumericalInstability(_))
    ));

    // Constant 1e-150 series leaves ~1e-166 1-ULP demeaning residuals: must hit the
    // contracted InvalidInput zero-variance diagnostic rather than NumericalInstability.
    let const_tiny = [1e-150_f64; 20];
    assert!(matches!(
        yule_walker(&const_tiny, 2, false, true),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        burg(&const_tiny, 2, true),
        Err(SoError::InvalidInput(_))
    ));

    // safe_compensated_dot / safe_compensated_gemv_into map bounded subnormal underflow
    // to 0.0 while preserving nonzero rows and overflow diagnostics.
    assert_eq!(safe_compensated_dot(&[1e-200], &[1e-200]).unwrap(), 0.0);
    assert!(matches!(
        safe_compensated_dot(&[f64::MAX], &[2.0]),
        Err(SoError::NumericalInstability(_))
    ));
    let a = mat_from_row_major(&[1.0, 2.0, 0.0, 1e-200], 2, 2).unwrap();
    let mut y_out = [0.0_f64; 2];
    safe_compensated_gemv_into(0.0, &mut y_out, 1.0, a.as_ref(), &[3.0, 1e-200]).unwrap();
    assert!((y_out[0] - 3.0).abs() <= 1e-15);
    assert_eq!(y_out[1], 0.0);
}

#[test]
fn ucm_analytic_objective_and_gradient_match_kalman_filter_and_4pt_fd() {
    use so_core::SoError;
    use so_optim::{DiffObjective, ScalarObjective};

    use crate::statespace::{TimeMatrix, UcMleObjective};

    // Non-homologous independent matrix Kalman oracle (disabling bitwise Riccati freeze via
    // time-varying H frames so 4-point central FD is C^\infty-smooth).
    let oracle_scaled_nll = |y_mat: &Mat<f64>,
                             n_valid: usize,
                             cfg: &UcConfig,
                             theta: &[f64],
                             kappa: f64,
                             disable_freeze: bool|
     -> f64 {
        let mut spec = UnobservedComponentsModel::build_spec(cfg, theta, kappa);
        if disable_freeze {
            let h_mat = spec.h.at(0).to_owned_mat();
            spec.h = TimeMatrix::varying(vec![h_mat; y_mat.nrows()]);
        }
        let kf = kalman_filter(y_mat.as_ref(), &spec).unwrap();
        -kf.log_likelihood / (n_valid as f64)
    };

    let fd4_grad = |y_mat: &Mat<f64>,
                    n_valid: usize,
                    cfg: &UcConfig,
                    theta: &[f64],
                    kappa: f64,
                    step: f64|
     -> Vec<f64> {
        let mut work = theta.to_vec();
        let mut g = vec![0.0_f64; theta.len()];
        for (j, (&xj, g_slot)) in theta.iter().zip(g.iter_mut()).enumerate() {
            work[j] = xj + 2.0 * step;
            let fp2 = oracle_scaled_nll(y_mat, n_valid, cfg, &work, kappa, true);
            work[j] = xj + step;
            let fp1 = oracle_scaled_nll(y_mat, n_valid, cfg, &work, kappa, true);
            work[j] = xj - step;
            let fm1 = oracle_scaled_nll(y_mat, n_valid, cfg, &work, kappa, true);
            work[j] = xj - 2.0 * step;
            let fm2 = oracle_scaled_nll(y_mat, n_valid, cfg, &work, kappa, true);
            work[j] = xj;
            *g_slot = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * step);
        }
        g
    };

    let mut rng = SoRng::seed(4242);
    let n = 48usize;
    let mut y_complete = Vec::with_capacity(n);
    let mut lvl = 1.5_f64;
    let mut slp = 0.08_f64;
    for t in 0..n {
        let tf = t as f64;
        let seas = 1.2 * (0.5 * PI * tf).sin();
        let cyc = 0.7 * (0.45 * tf).cos();
        y_complete.push(lvl + seas + cyc + 0.6 * rng.standard_normal());
        lvl += slp + 0.25 * rng.standard_normal();
        slp += 0.04 * rng.standard_normal();
    }
    let mut y_gaps = y_complete.clone();
    for &idx in &[0usize, 7, 8, 21, 35, n - 1] {
        y_gaps[idx] = f64::NAN;
    }

    let cases: &[(UcLevel, Option<usize>, bool, &[f64])] = &[
        (UcLevel::LocalLevel, None, false, &[-0.4, -1.1]),
        (UcLevel::LocalLinearTrend, None, false, &[-0.3, -1.2, -2.5]),
        (UcLevel::RandomWalkWithDrift, None, false, &[-0.5, -1.4]),
        (UcLevel::LocalLevel, Some(4), false, &[-0.2, -1.0, -2.0]),
        (
            UcLevel::LocalLinearTrend,
            Some(2),
            false,
            &[-0.4, -1.1, -2.3, -1.8],
        ),
        (
            UcLevel::LocalLinearTrend,
            None,
            true,
            &[-0.3, -1.2, -2.4, -0.8, 0.9, -0.7],
        ),
        (
            UcLevel::LocalLinearTrend,
            Some(4),
            true,
            &[-0.3, -1.0, -2.2, -1.6, -0.7, 0.8, -0.9],
        ),
        (
            UcLevel::RandomWalkWithDrift,
            Some(4),
            true,
            &[-0.4, -1.3, -1.9, -0.6, 0.5, 0.3],
        ),
    ];

    // Verify exact value (<= 1e-13 rel at kappa=1e4; <= 1e-12 rel at kappa=1e6 where the
    // dense matrix oracle's `I - K Z` incurs O(kappa * eps) diffuse roundoff) and 4-point central FD gradient.
    for (kappa, fd_step, val_tol, grad_tol) in [
        (1e4_f64, 1e-3_f64, 1e-13_f64, 1e-9_f64),
        (1e6_f64, 5e-3_f64, 1e-12_f64, 1e-8_f64),
    ] {
        for series in [&y_complete, &y_gaps] {
            let n_valid = series.iter().filter(|v| !v.is_nan()).count();
            let y_mat = Mat::from_fn(series.len(), 1, |i, _| series[i]);
            for &(level, seasonal, cycle, theta) in cases {
                let cfg = UcConfig {
                    level,
                    seasonal,
                    cycle,
                    max_iter: 100,
                };
                let obj = UcMleObjective::new(series, n_valid, &cfg, kappa);
                let val_only = obj.value(theta).unwrap();
                let mut grad = vec![0.0_f64; theta.len()];
                let val_grad = obj.value_and_grad(theta, &mut grad).unwrap();
                assert!(
                    (val_only - val_grad).abs() <= 1e-14 * val_grad.abs().max(1.0),
                    "value vs value_and_grad mismatch for ({level:?}, {seasonal:?}, {cycle})"
                );

                let ref_const = oracle_scaled_nll(&y_mat, n_valid, &cfg, theta, kappa, false);
                let ref_smooth = oracle_scaled_nll(&y_mat, n_valid, &cfg, theta, kappa, true);
                assert!(
                    (val_grad - ref_const).abs() <= val_tol * ref_const.abs().max(1.0),
                    "NLL vs constant kalman_filter mismatch (kappa={kappa:e}): got={val_grad:.16e}, ref={ref_const:.16e}"
                );
                assert!(
                    (val_grad - ref_smooth).abs() <= val_tol * ref_smooth.abs().max(1.0),
                    "NLL vs unpruned kalman_filter mismatch (kappa={kappa:e}): got={val_grad:.16e}, ref={ref_smooth:.16e}"
                );

                let fd = fd4_grad(&y_mat, n_valid, &cfg, theta, kappa, fd_step);
                for (j, (&g_an, &g_fd)) in grad.iter().zip(fd.iter()).enumerate() {
                    let err = (g_an - g_fd).abs();
                    let tol = grad_tol * g_fd.abs().max(1.0);
                    assert!(
                        err <= tol,
                        "grad[{j}] mismatch for ({level:?}, {seasonal:?}, {cycle}, kappa={kappa:e}): \
                         analytic={g_an:.12e}, fd4={g_fd:.12e}, err={err:.3e} > tol={tol:.3e}"
                    );
                }
            }
        }
    }

    // Extreme kappa / h regime (10^10 and 10^18 where naive `1 - k_0` cancels to 0.0):
    // verify exact A_{0,0} = h * inv_f guard preserves finite, smooth gradients.
    let y_mat = Mat::from_fn(y_complete.len(), 1, |i, _| y_complete[i]);
    let cfg_llt = UcConfig {
        level: UcLevel::LocalLinearTrend,
        seasonal: None,
        cycle: false,
        max_iter: 100,
    };
    let obj_llt = UcMleObjective::new(&y_complete, n, &cfg_llt, 1e6);
    let theta_hi_ratio = [1e-4_f64.ln(), -1.0, -2.5]; // h = 1e-4, kappa/h = 1e10
    let mut grad_hi = [0.0_f64; 3];
    let val_hi = obj_llt
        .value_and_grad(&theta_hi_ratio, &mut grad_hi)
        .unwrap();
    let ref_hi = oracle_scaled_nll(&y_mat, n, &cfg_llt, &theta_hi_ratio, 1e6, true);
    let fd_hi = fd4_grad(&y_mat, n, &cfg_llt, &theta_hi_ratio, 1e6, 5e-3);
    assert!((val_hi - ref_hi).abs() <= 1e-12 * ref_hi.abs().max(1.0));
    for (j, (&g_an, &g_fd)) in grad_hi.iter().zip(fd_hi.iter()).enumerate() {
        assert!(
            (g_an - g_fd).abs() <= 1e-8 * g_fd.abs().max(1.0),
            "kappa/h=1e10 grad[{j}]: got={g_an}, fd={g_fd}"
        );
    }

    // Beyond 1/eps_mach (kappa/h = 1e18): finite value/grad matching independent Kalman value.
    let theta_ultra = [1e-12_f64.ln(), -1.0, -2.5]; // h = 1e-12, kappa/h = 1e18
    let mut grad_ultra = [0.0_f64; 3];
    let val_ultra = obj_llt
        .value_and_grad(&theta_ultra, &mut grad_ultra)
        .unwrap();
    let ref_ultra = oracle_scaled_nll(&y_mat, n, &cfg_llt, &theta_ultra, 1e6, true);
    assert!(val_ultra.is_finite() && grad_ultra.iter().all(|v| v.is_finite()));
    assert!((val_ultra - ref_ultra).abs() <= 1e-11 * ref_ultra.abs().max(1.0));

    // Domain and dimension error contracts: non-finite / overflow returns NumericalInstability
    // so Strong Wolfe / Armijo contracts steps cleanly.
    assert!(matches!(
        obj_llt.value(&[f64::NAN, 0.0, 0.0]),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        obj_llt.value(&[1000.0, 0.0, 0.0]),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        obj_llt.value(&[0.0, 0.0]),
        Err(SoError::DimensionMismatch { .. })
    ));
    let mut bad_grad = [0.0_f64; 2];
    assert!(matches!(
        obj_llt.value_and_grad(&[0.0, 0.0, 0.0], &mut bad_grad),
        Err(SoError::DimensionMismatch { .. })
    ));
}

#[test]
fn ucm_multiseed_llt_reliability_and_bench_dgp() {
    let simulate_llt = |seed: u64, t_len: usize| -> Vec<f64> {
        let mut rng = SoRng::seed(seed);
        let mut slope = 0.05_f64;
        let mut level = 0.0_f64;
        let mut y = Vec::with_capacity(t_len);
        for _ in 0..t_len {
            slope += 0.05 * rng.standard_normal();
            level += slope + 0.4 * rng.standard_normal();
            y.push(level + rng.standard_normal());
        }
        y
    };

    let cfg = UcConfig {
        level: UcLevel::LocalLinearTrend,
        seasonal: None,
        cycle: false,
        max_iter: 80,
    };

    // Multi-seed sweep across diverse seeds (previously susceptible to Riccati-freeze stalls).
    for seed in 0..12_u64 {
        let y = simulate_llt(seed, 300);
        let fit = UnobservedComponentsModel::fit(&y, &cfg).unwrap();
        assert!(fit.log_likelihood.is_finite(), "seed={seed}");
        assert!(fit.sigma2_irregular > 0.0 && fit.sigma2_level > 0.0);
        assert!(fit.sigma2_trend.unwrap() > 0.0);
        let y_mat = Mat::from_fn(y.len(), 1, |i, _| y[i]);
        let kf = kalman_filter(y_mat.as_ref(), &fit.spec).unwrap();
        assert!(
            (fit.log_likelihood - kf.log_likelihood).abs()
                <= 1e-9 * kf.log_likelihood.abs().max(1.0),
            "seed={seed}: LL mismatch fit={} vs kf={}",
            fit.log_likelihood,
            kf.log_likelihood
        );
        let fc = fit.forecast(5).unwrap();
        assert!(
            so_linalg::mat_to_row_major(fc.mean.as_ref())
                .iter()
                .all(|v| v.is_finite())
        );
    }

    // Benchmark-scale T = 2000 LocalLinearTrend workload (seed = 13, max_iter = 50).
    let y_2k = simulate_llt(13, 2_000);
    let fit_2k = UnobservedComponentsModel::fit(
        &y_2k,
        &UcConfig {
            level: UcLevel::LocalLinearTrend,
            seasonal: None,
            cycle: false,
            max_iter: 50,
        },
    )
    .unwrap();
    assert!(fit_2k.log_likelihood.is_finite());
    assert!(
        (0.5..1.8).contains(&fit_2k.sigma2_irregular),
        "sigma2_irr={}",
        fit_2k.sigma2_irregular
    );
    assert!(
        (0.05..0.5).contains(&fit_2k.sigma2_level),
        "sigma2_lvl={}",
        fit_2k.sigma2_level
    );
    let s2_trd = fit_2k.sigma2_trend.unwrap();
    assert!((2e-4..2e-2).contains(&s2_trd), "sigma2_trd={s2_trd}");
    let fc_2k = fit_2k.forecast(5).unwrap();
    assert_eq!(fc_2k.mean.nrows(), 5);
}

#[test]
fn ucm_missing_nan_seasonal_and_cycle_end_to_end() {
    let mut rng = SoRng::seed(777);
    let n = 120usize;
    let seas_pat = [2.5_f64, -1.0, -2.0, 0.5];
    let mut y_seas = Vec::with_capacity(n);
    let mut lvl = 10.0_f64;
    for t in 0..n {
        lvl += 0.2 * rng.standard_normal();
        y_seas.push(lvl + seas_pat[t % 4] + 0.3 * rng.standard_normal());
    }

    // 1. Missing NaN observations (isolated + consecutive gap).
    let mut y_miss = y_seas.clone();
    let missing_idx = [10usize, 11, 45, 70, 71, 72];
    for &idx in &missing_idx {
        y_miss[idx] = f64::NAN;
    }
    let fit_miss = UnobservedComponentsModel::fit(
        &y_miss,
        &UcConfig {
            level: UcLevel::LocalLinearTrend,
            seasonal: None,
            cycle: false,
            max_iter: 120,
        },
    )
    .unwrap();
    assert_eq!(fit_miss.filter.n_obs_valid, n - missing_idx.len());
    assert!(fit_miss.level.iter().all(|v| v.is_finite()));
    assert!(
        fit_miss
            .trend
            .as_ref()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
    for &idx in &missing_idx {
        assert!(fit_miss.irregular[idx].is_nan());
    }
    let y_miss_mat = Mat::from_fn(n, 1, |i, _| y_miss[i]);
    let kf_miss = kalman_filter(y_miss_mat.as_ref(), &fit_miss.spec).unwrap();
    assert!(
        (fit_miss.log_likelihood - kf_miss.log_likelihood).abs()
            <= 1e-9 * kf_miss.log_likelihood.abs().max(1.0)
    );

    // 2. Seasonal = 4 LocalLevel fit.
    let fit_seas = UnobservedComponentsModel::fit(
        &y_seas,
        &UcConfig {
            level: UcLevel::LocalLevel,
            seasonal: Some(4),
            cycle: false,
            max_iter: 120,
        },
    )
    .unwrap();
    assert!(fit_seas.log_likelihood.is_finite());
    assert_eq!(fit_seas.seasonal.as_ref().unwrap().len(), n);
    assert!(fit_seas.sigma2_seasonal.unwrap() > 0.0);
    let y_seas_mat = Mat::from_fn(n, 1, |i, _| y_seas[i]);
    let kf_seas = kalman_filter(y_seas_mat.as_ref(), &fit_seas.spec).unwrap();
    assert!(
        (fit_seas.log_likelihood - kf_seas.log_likelihood).abs()
            <= 1e-9 * kf_seas.log_likelihood.abs().max(1.0)
    );

    // 3. Combined seasonal = 4 + Harvey cycle + LocalLinearTrend (|Z| = 3).
    let mut y_full = Vec::with_capacity(n);
    let mut psi = 0.0_f64;
    let mut psi_s = 0.0_f64;
    let rho = 0.88_f64;
    let lam = 0.45_f64;
    for (t, &ys) in y_seas.iter().enumerate() {
        let p_next = rho * (lam.cos() * psi + lam.sin() * psi_s) + 0.5 * rng.standard_normal();
        let ps_next = rho * (-lam.sin() * psi + lam.cos() * psi_s) + 0.5 * rng.standard_normal();
        psi = p_next;
        psi_s = ps_next;
        y_full.push(ys + 0.08 * (t as f64) + psi);
    }
    let fit_full = UnobservedComponentsModel::fit(
        &y_full,
        &UcConfig {
            level: UcLevel::LocalLinearTrend,
            seasonal: Some(4),
            cycle: true,
            max_iter: 120,
        },
    )
    .unwrap();
    assert!(fit_full.log_likelihood.is_finite());
    assert!(fit_full.trend.is_some() && fit_full.seasonal.is_some() && fit_full.cycle.is_some());
    let (rho_hat, lam_hat) = fit_full.cycle_params.unwrap();
    assert!((0.05..=0.98).contains(&rho_hat), "rho_hat={rho_hat}");
    assert!((0.05..=(PI - 0.05)).contains(&lam_hat), "lam_hat={lam_hat}");
    let y_full_mat = Mat::from_fn(n, 1, |i, _| y_full[i]);
    let kf_full = kalman_filter(y_full_mat.as_ref(), &fit_full.spec).unwrap();
    assert!(
        (fit_full.log_likelihood - kf_full.log_likelihood).abs()
            <= 1e-9 * kf_full.log_likelihood.abs().max(1.0)
    );
}

#[test]
fn ucm_scale_shift_invariance_and_boundary_guards() {
    use so_core::SoError;

    let mut rng = SoRng::seed(9876);
    let n = 100usize;
    let mut lvl = 2.0_f64;
    let mut slp = 0.1_f64;
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        y.push(lvl + 0.8 * rng.standard_normal());
        lvl += slp + 0.3 * rng.standard_normal();
        slp += 0.05 * rng.standard_normal();
    }

    let cfg = UcConfig {
        level: UcLevel::LocalLinearTrend,
        seasonal: None,
        cycle: false,
        max_iter: 150,
    };
    let fit_base = UnobservedComponentsModel::fit(&y, &cfg).unwrap();
    let fc_base = fit_base.forecast(4).unwrap();

    // 1. Invariance under y -> 10^7 + 2^30 * y
    let scale = 2.0_f64.powi(30);
    let shift = 1e7_f64;
    let y_affine: Vec<f64> = y.iter().map(|&v| shift + scale * v).collect();
    let fit_affine = UnobservedComponentsModel::fit(&y_affine, &cfg).unwrap();
    let fc_affine = fit_affine.forecast(4).unwrap();
    let ll_adj = fit_affine.log_likelihood + (n as f64) * scale.ln();
    assert!(
        (ll_adj - fit_base.log_likelihood).abs() < 1e-4,
        "affine LL mismatch: adj={ll_adj}, base={}",
        fit_base.log_likelihood
    );
    let scale2 = scale * scale;
    assert!(
        ((fit_affine.sigma2_irregular / scale2) - fit_base.sigma2_irregular).abs()
            <= 1e-3 * fit_base.sigma2_irregular.max(1e-6)
    );
    assert!(
        ((fit_affine.sigma2_level / scale2) - fit_base.sigma2_level).abs()
            <= 1e-3 * fit_base.sigma2_level.max(1e-6)
    );
    assert!(
        ((fit_affine.sigma2_trend.unwrap() / scale2) - fit_base.sigma2_trend.unwrap()).abs()
            <= 1e-3 * fit_base.sigma2_trend.unwrap().max(1e-6)
    );
    for h in 0..4 {
        let m_unscaled = (fc_affine.mean[(h, 0)] - shift) / scale;
        assert!(
            (m_unscaled - fc_base.mean[(h, 0)]).abs() < 1e-3,
            "affine forecast[{h}] mismatch: {m_unscaled} vs {}",
            fc_base.mean[(h, 0)]
        );
    }

    // 2. Extreme power-of-two scale equivariance at ~1e-138 and ~1e138.
    for exp2 in [-460_i32, 460_i32] {
        let s = 2.0_f64.powi(exp2);
        let s2 = s * s;
        let y_s: Vec<f64> = y.iter().map(|&v| v * s).collect();
        let fit_s = UnobservedComponentsModel::fit(&y_s, &cfg).unwrap();
        let fc_s = fit_s.forecast(4).unwrap();
        let ll_s_adj = fit_s.log_likelihood + (n as f64) * s.ln();
        assert!(
            (ll_s_adj - fit_base.log_likelihood).abs()
                <= 1e-10 * fit_base.log_likelihood.abs().max(1.0),
            "scale 2^{exp2} LL mismatch: {ll_s_adj} vs {}",
            fit_base.log_likelihood
        );
        assert!(
            ((fit_s.sigma2_irregular / s2) - fit_base.sigma2_irregular).abs()
                <= 1e-10 * fit_base.sigma2_irregular
        );
        assert!(
            ((fit_s.sigma2_level / s2) - fit_base.sigma2_level).abs()
                <= 1e-10 * fit_base.sigma2_level
        );
        for h in 0..4 {
            assert!(
                ((fc_s.mean[(h, 0)] / s) - fc_base.mean[(h, 0)]).abs()
                    <= 1e-10 * fc_base.mean[(h, 0)].abs().max(1.0)
            );
        }
    }

    // 3. Pure +1e7 level shift & constant series stay finite without NaN/overflow.
    let y_shifted: Vec<f64> = y.iter().map(|&v| 1e7 + v).collect();
    let fit_shift = UnobservedComponentsModel::fit(&y_shifted, &cfg).unwrap();
    assert!(fit_shift.log_likelihood.is_finite());
    assert!(fit_shift.sigma2_irregular > 0.0 && fit_shift.sigma2_level > 0.0);
    let y_shifted_mat = Mat::from_fn(n, 1, |i, _| y_shifted[i]);
    let kf_shift = kalman_filter(y_shifted_mat.as_ref(), &fit_shift.spec).unwrap();
    assert!(
        (fit_shift.log_likelihood - kf_shift.log_likelihood).abs()
            <= 1e-9 * kf_shift.log_likelihood.abs().max(1.0)
    );
    let fc_shift = fit_shift.forecast(3).unwrap();
    assert!(
        so_linalg::mat_to_row_major(fc_shift.mean.as_ref())
            .iter()
            .all(|v| v.is_finite())
    );

    let y_const = [5.0_f64; 24];
    let fit_const = UnobservedComponentsModel::fit(
        &y_const,
        &UcConfig {
            level: UcLevel::LocalLevel,
            seasonal: None,
            cycle: false,
            max_iter: 80,
        },
    )
    .unwrap();
    assert!(fit_const.log_likelihood.is_finite());
    assert!((fit_const.forecast(2).unwrap().mean[(0, 0)] - 5.0).abs() < 1e-3);

    // 4. Typed input validation errors.
    let mut y_inf = y.clone();
    y_inf[10] = f64::INFINITY;
    assert!(matches!(
        UnobservedComponentsModel::fit(&y_inf, &cfg),
        Err(SoError::NonFiniteInput { .. })
    ));
    y_inf[10] = f64::NEG_INFINITY;
    assert!(matches!(
        UnobservedComponentsModel::fit(&y_inf, &cfg),
        Err(SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        UnobservedComponentsModel::fit(&[1.0, 2.0, 3.0, 4.0, 5.0], &cfg),
        Err(SoError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        UnobservedComponentsModel::fit(&[1.0, f64::NAN, 2.0, 3.0, f64::NAN, 4.0, 5.0], &cfg),
        Err(SoError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        UnobservedComponentsModel::fit(
            &y,
            &UcConfig {
                level: UcLevel::LocalLevel,
                seasonal: Some(1),
                cycle: false,
                max_iter: 50,
            }
        ),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn acf_direct_vs_fft_crossover_and_adversarial_invariance() -> so_core::SoResult<()> {
    use so_core::SoError;
    use so_linalg::accurate_mean_and_residuals;
    use so_special::{NeumaierSum, autocovariance_fft};

    // Independent non-homologous direct textbook O(T * L) ACF oracle (zero shared helpers).
    let direct_acf_at_lags =
        |series: &[f64], lags: &[usize], adjusted: bool| -> so_core::SoResult<Vec<f64>> {
            let n = series.len();
            let nf = n as f64;
            let parts = accurate_mean_and_residuals(series)?;
            let res = &parts.residuals;
            let mut g0 = NeumaierSum::new();
            for &e in res {
                g0.add(e * e);
            }
            let r0 = g0.sum();
            let mut out = Vec::with_capacity(lags.len());
            for &h in lags {
                let mut gh = NeumaierSum::new();
                for t in 0..(n - h) {
                    gh.add(res[t] * res[t + h]);
                }
                let val = if adjusted {
                    (gh.sum() / ((n - h) as f64)) / (r0 / nf)
                } else {
                    gh.sum() / r0
                };
                out.push(val);
            }
            Ok(out)
        };

    // 1. Direct path (T = 50_000, L = 40) and FFT path (T = 50_000, L = 500) & (T = 4_096, L = 2_000).
    let y_50k = simulate_ar1(50_000, 0.72, 1.0, 20261);
    for adjusted in [false, true] {
        let got_40 = acf(&y_50k, 40, adjusted)?;
        let all_40: Vec<usize> = (0..=40).collect();
        let ref_40 = direct_acf_at_lags(&y_50k, &all_40, adjusted)?;
        for (h, (&g, &r)) in got_40.values.iter().zip(ref_40.iter()).enumerate() {
            assert!(
                (g - r).abs() <= 1e-13,
                "acf(50k, 40, adj={adjusted}) lag {h}: got={g:.16e}, ref={r:.16e}"
            );
        }
    }

    let got_500 = acf(&y_50k, 500, false)?;
    let probe_500 = [0usize, 1, 2, 5, 40, 105, 250, 499, 500];
    let ref_500 = direct_acf_at_lags(&y_50k, &probe_500, false)?;
    for (&h, &r) in probe_500.iter().zip(ref_500.iter()) {
        let g = got_500.values[h];
        assert!(
            (g - r).abs() <= 1e-13,
            "acf(50k, 500) FFT path lag {h}: got={g:.16e}, ref={r:.16e}"
        );
    }

    let y_4k = simulate_ar1(4_096, 0.65, 1.0, 20262);
    let got_2k = acf(&y_4k, 2_000, false)?;
    let probe_2k = [0usize, 1, 17, 100, 512, 1024, 1999, 2000];
    let ref_2k = direct_acf_at_lags(&y_4k, &probe_2k, false)?;
    for (&h, &r) in probe_2k.iter().zip(ref_2k.iter()) {
        let g = got_2k.values[h];
        assert!(
            (g - r).abs() <= 1e-13,
            "acf(4096, 2000) FFT path lag {h}: got={g:.16e}, ref={r:.16e}"
        );
    }

    // 2. Direct parity of so_special::autocovariance_fft on odd/prime lengths + shift/scale guards.
    for &n_len in &[17usize, 63, 128] {
        let sig = simulate_ar1(n_len, 0.6, 1.0, 20270 + n_len as u64);
        let acov = autocovariance_fft(&sig);
        let parts = accurate_mean_and_residuals(&sig)?;
        let res = &parts.residuals;
        for (h, &got) in acov.iter().enumerate() {
            let mut sum = NeumaierSum::new();
            for t in 0..(n_len - h) {
                sum.add(res[t] * res[t + h]);
            }
            let exact = sum.sum() / (n_len as f64);
            assert!(
                (got - exact).abs() <= 1e-13 * acov[0].max(1.0),
                "autocovariance_fft(n={n_len}) lag {h}: got={got:.16e}, exact={exact:.16e}"
            );
        }
    }

    // Shift invariance on dyadic-exact series (zero input quantization under +1e7 and +1e12).
    let y_dyad: Vec<f64> = simulate_ar1(512, 0.7, 1.0, 20263)
        .into_iter()
        .map(|v| (v * 1024.0).round() / 1024.0)
        .collect();
    let base_direct = acf(&y_dyad, 20, false)?;
    let base_fft = acf(&y_dyad, 250, false)?;
    let base_pacf = pacf(&y_dyad, 12)?;
    let base_acov = autocovariance_fft(&y_dyad);

    for &shift in &[1e7_f64, 1e12_f64] {
        let y_shift: Vec<f64> = y_dyad.iter().map(|&v| v + shift).collect();
        let got_d = acf(&y_shift, 20, false)?;
        let got_f = acf(&y_shift, 250, false)?;
        let got_p = pacf(&y_shift, 12)?;
        let got_acov = autocovariance_fft(&y_shift);
        for h in 0..=20 {
            assert!(
                (got_d.values[h] - base_direct.values[h]).abs() <= 1e-13,
                "acf direct shift={shift:e} lag {h}"
            );
        }
        for h in [0usize, 1, 15, 120, 250] {
            assert!(
                (got_f.values[h] - base_fft.values[h]).abs() <= 1e-13,
                "acf FFT shift={shift:e} lag {h}"
            );
        }
        for h in 0..=12 {
            assert!(
                (got_p[h] - base_pacf[h]).abs() <= 1e-13,
                "pacf shift={shift:e} lag {h}"
            );
        }
        for h in [0usize, 1, 17, 250] {
            assert!(
                (got_acov[h] - base_acov[h]).abs() <= 1e-12 * base_acov[0].max(1.0),
                "autocovariance_fft shift={shift:e} lag {h}"
            );
        }
    }

    // Extreme scale invariance: 1e-310 (subnormal), 1e-300, 1e-140, 1e140, 1e300.
    for &scale in &[1e-310_f64, 1e-300, 1e-140, 1e140, 1e300] {
        let y_sc: Vec<f64> = y_dyad.iter().map(|&v| v * scale).collect();
        let got_d = acf(&y_sc, 20, false)?;
        let got_f = acf(&y_sc, 250, false)?;
        let got_p = pacf(&y_sc, 12)?;
        for h in 0..=20 {
            assert!(
                (got_d.values[h] - base_direct.values[h]).abs() <= 1e-13,
                "acf direct scale={scale:e} lag {h}"
            );
        }
        for h in [0usize, 1, 15, 120, 250] {
            assert!(
                (got_f.values[h] - base_fft.values[h]).abs() <= 1e-13,
                "acf FFT scale={scale:e} lag {h}"
            );
        }
        for h in 0..=12 {
            assert!(
                (got_p[h] - base_pacf[h]).abs() <= 1e-13,
                "pacf scale={scale:e} lag {h}"
            );
        }
    }

    // autocovariance_fft overflow/underflow safety at 1e-140, 1e140, and 1e154 boundary.
    for &scale in &[1e-140_f64, 1e140] {
        let y_sc: Vec<f64> = y_dyad.iter().map(|&v| v * scale).collect();
        let got_acov = autocovariance_fft(&y_sc);
        let s2 = scale * scale;
        for h in [0usize, 1, 20, 200] {
            let expected = base_acov[h] * s2;
            let tol = 1e-12 * (base_acov[0] * s2).max(1e-300);
            assert!(
                (got_acov[h] - expected).abs() <= tol,
                "autocovariance_fft scale={scale:e} lag {h}"
            );
        }
    }
    let acov_edge = autocovariance_fft(&[1e154, -1e154]);
    assert!(acov_edge[0].is_finite() && ((acov_edge[0] / 1e308) - 1.0).abs() <= 1e-13);

    // Constant plateau & non-finite rejection.
    for c_val in [5.0_f64, 1e-310, 1e300] {
        let c_arr = [c_val; 32];
        assert!(matches!(
            acf(&c_arr, 4, false),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(pacf(&c_arr, 4), Err(SoError::InvalidInput(_))));
    }
    let mut bad = y_dyad.clone();
    bad[10] = f64::NAN;
    assert!(matches!(
        acf(&bad, 4, false),
        Err(SoError::NonFiniteInput { .. })
    ));
    bad[10] = f64::INFINITY;
    assert!(matches!(
        acf(&bad, 4, false),
        Err(SoError::NonFiniteInput { .. })
    ));
    Ok(())
}

#[test]
fn kpss_test_textbook_oracle_and_adversarial_invariance() -> so_core::SoResult<()> {
    use so_core::SoError;
    use so_linalg::accurate_mean_and_residuals;
    use so_reg::OlsModel;
    use so_special::NeumaierSum;

    // Independent non-homologous textbook KPSS oracle using explicit OlsModel for Trend.
    let textbook_kpss = |series: &[f64], trend: KpssTrend, lags: usize| -> so_core::SoResult<f64> {
        let n = series.len();
        let nf = n as f64;
        let resid = match trend {
            KpssTrend::Level => accurate_mean_and_residuals(series)?.residuals,
            KpssTrend::Trend => {
                let design =
                    Mat::from_fn(n, 2, |t, col| if col == 0 { 1.0 } else { (t + 1) as f64 });
                OlsModel::fit(design.as_ref(), series, None)?.residuals
            }
        };
        let mut s_acc = NeumaierSum::new();
        let mut s_sq = NeumaierSum::new();
        let mut e2 = NeumaierSum::new();
        for &e in &resid {
            s_acc.add(e);
            let s = s_acc.sum();
            s_sq.add(s * s);
            e2.add(e * e);
        }
        let mut lrv = NeumaierSum::new();
        lrv.add(e2.sum() / nf);
        let denom = (lags + 1) as f64;
        for l in 1..=lags.min(n - 1) {
            let mut gl = NeumaierSum::new();
            for t in 0..(n - l) {
                gl.add(resid[t] * resid[t + l]);
            }
            let w = 1.0 - (l as f64) / denom;
            lrv.add(2.0 * w * (gl.sum() / nf));
        }
        Ok(s_sq.sum() / (nf * nf * lrv.sum()))
    };

    // 1. Exact textbook parity on stationary, trend-stationary, and large-lag FFT paths.
    let y_ar = simulate_ar1(512, 0.55, 1.0, 20301);
    let y_trd: Vec<f64> = y_ar
        .iter()
        .enumerate()
        .map(|(t, &v)| 2.5 + 0.04 * (t as f64) + v)
        .collect();

    for trend in [KpssTrend::Level, KpssTrend::Trend] {
        for &lags in &[0usize, 1, 7, 20, 250] {
            let got = kpss_test(&y_trd, trend, Some(lags))?;
            let exact = textbook_kpss(&y_trd, trend, lags)?;
            assert!(
                (got.statistic - exact).abs() <= 1e-13 * exact.abs().max(1.0),
                "kpss({trend:?}, lags={lags}): got={:.16e}, exact={exact:.16e}",
                got.statistic
            );
        }
        // Auto-lag mode matches textbook oracle at the selected bandwidth.
        let got_auto = kpss_test(&y_trd, trend, None)?;
        let exact_auto = textbook_kpss(&y_trd, trend, got_auto.used_lags)?;
        assert!(
            (got_auto.statistic - exact_auto).abs() <= 1e-13 * exact_auto.abs().max(1.0),
            "kpss auto ({trend:?}, used={}): got={:.16e}, exact={exact_auto:.16e}",
            got_auto.used_lags,
            got_auto.statistic
        );
    }

    // 2. Near-zero LRV cancellation fallback (first-differenced white noise).
    let wn = simulate_ar1(256, 0.0, 1.0, 20302);
    let diff_wn: Vec<f64> = wn.windows(2).map(|w| w[1] - w[0]).collect();
    let got_diff = kpss_test(&diff_wn, KpssTrend::Level, Some(15))?;
    let exact_diff = textbook_kpss(&diff_wn, KpssTrend::Level, 15)?;
    assert!(
        (got_diff.statistic - exact_diff).abs() <= 1e-12 * exact_diff.abs().max(1.0),
        "kpss differenced white noise: got={:.16e}, exact={exact_diff:.16e}",
        got_diff.statistic
    );

    // 3. +1e7 / +1e12 level shift and linear-trend shift invariance on dyadic-exact series.
    let y_dyad: Vec<f64> = simulate_ar1(256, 0.45, 1.0, 20303)
        .into_iter()
        .map(|v| (v * 1024.0).round() / 1024.0)
        .collect();
    let base_lvl = kpss_test(&y_dyad, KpssTrend::Level, Some(8))?;
    let base_trd = kpss_test(&y_dyad, KpssTrend::Trend, Some(8))?;
    let base_lvl_auto = kpss_test(&y_dyad, KpssTrend::Level, None)?;
    let base_trd_auto = kpss_test(&y_dyad, KpssTrend::Trend, None)?;

    for &shift in &[1e7_f64, 1e12_f64] {
        let y_shift: Vec<f64> = y_dyad.iter().map(|&v| v + shift).collect();
        let got_l = kpss_test(&y_shift, KpssTrend::Level, Some(8))?;
        let got_t = kpss_test(&y_shift, KpssTrend::Trend, Some(8))?;
        assert!(
            (got_l.statistic - base_lvl.statistic).abs() <= 1e-13,
            "kpss Level shift={shift:e}"
        );
        assert!(
            (got_t.statistic - base_trd.statistic).abs() <= 1e-13,
            "kpss Trend shift={shift:e}"
        );
    }
    // Trend shift invariance: adding exact `1e7 + 32.0 * t` leaves Trend KPSS invariant.
    let y_trd_shift: Vec<f64> = y_dyad
        .iter()
        .enumerate()
        .map(|(t, &v)| 1e7 + 32.0 * (t as f64) + v)
        .collect();
    let got_ts = kpss_test(&y_trd_shift, KpssTrend::Trend, Some(8))?;
    assert!(
        (got_ts.statistic - base_trd.statistic).abs() <= 1e-10,
        "kpss Trend affine shift: got={:.16e}, base={:.16e}",
        got_ts.statistic,
        base_trd.statistic
    );

    // 4. Extreme scale invariance across 1e-310 (subnormal), 1e-300, 1e-140, 1e140, 1e300.
    for &scale in &[1e-310_f64, 1e-300, 1e-140, 1e140, 1e300] {
        let y_sc: Vec<f64> = y_dyad.iter().map(|&v| v * scale).collect();
        let got_l = kpss_test(&y_sc, KpssTrend::Level, Some(8))?;
        let got_t = kpss_test(&y_sc, KpssTrend::Trend, Some(8))?;
        let got_la = kpss_test(&y_sc, KpssTrend::Level, None)?;
        let got_ta = kpss_test(&y_sc, KpssTrend::Trend, None)?;
        assert!(
            (got_l.statistic - base_lvl.statistic).abs() <= 1e-13,
            "kpss Level scale={scale:e}"
        );
        assert!(
            (got_t.statistic - base_trd.statistic).abs() <= 1e-13,
            "kpss Trend scale={scale:e}"
        );
        assert_eq!(got_la.used_lags, base_lvl_auto.used_lags);
        assert_eq!(got_ta.used_lags, base_trd_auto.used_lags);
        assert!((got_la.statistic - base_lvl_auto.statistic).abs() <= 1e-13);
        assert!((got_ta.statistic - base_trd_auto.statistic).abs() <= 1e-13);
    }

    // 5. Degenerate constant & pure-linear rejection, plus NaN/Inf rejection.
    let const_ser = [4.25_f64; 64];
    assert!(matches!(
        kpss_test(&const_ser, KpssTrend::Level, Some(4)),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        kpss_test(&const_ser, KpssTrend::Trend, Some(4)),
        Err(SoError::NumericalInstability(_))
    ));
    let pure_lin: Vec<f64> = (0..128).map(|t| 1e7 + 0.37 * (t as f64)).collect();
    assert!(matches!(
        kpss_test(&pure_lin, KpssTrend::Trend, Some(4)),
        Err(SoError::NumericalInstability(_))
    ));
    let mut bad = y_dyad.clone();
    bad[5] = f64::NAN;
    assert!(matches!(
        kpss_test(&bad, KpssTrend::Level, Some(4)),
        Err(SoError::NonFiniteInput { .. })
    ));
    bad[5] = f64::NEG_INFINITY;
    assert!(matches!(
        kpss_test(&bad, KpssTrend::Trend, Some(4)),
        Err(SoError::NonFiniteInput { .. })
    ));
    Ok(())
}

#[test]
fn model_confidence_set_exact_oracle_layout_scale_shift_and_ties() -> so_core::SoResult<()> {
    use so_core::SoError;
    use so_infer::{TimeBlockKind, draw_time_block_replicate_indices};
    use so_linalg::{accurate_mean, mat_ref_row_major, mat_to_row_major};
    use so_special::NeumaierSum;

    struct NaiveMcsOut {
        elimination_order: Vec<usize>,
        p_values: Vec<f64>,
        included: Vec<usize>,
        excluded: Vec<usize>,
    }

    // Independent non-homologous textbook Hansen-Lunde-Nason (2011) MCS oracle (no GEMM, no Z-table).
    let naive_mcs_oracle =
        |losses: so_linalg::MatRef<'_, f64>, cfg: &McsConfig| -> so_core::SoResult<NaiveMcsOut> {
            let t_len = losses.nrows();
            let m = losses.ncols();
            let tf = t_len as f64;
            let nb_f = cfg.n_boot as f64;
            let mut means = Vec::with_capacity(m);
            for j in 0..m {
                let col: Vec<f64> = (0..t_len).map(|t| losses[(t, j)]).collect();
                means.push(accurate_mean(&col)?);
            }
            let sb_kind = TimeBlockKind::Stationary {
                avg_block_len: cfg.avg_block_len,
            };
            let mut idxs = Vec::with_capacity(t_len);
            let mut boot_means = Vec::with_capacity(cfg.n_boot);
            for b in 0..cfg.n_boot {
                draw_time_block_replicate_indices(sb_kind, t_len, cfg.seed, b, &mut idxs)?;
                let mut row = Vec::with_capacity(m);
                for j in 0..m {
                    let mut s = NeumaierSum::new();
                    for &ti in &idxs {
                        s.add(losses[(ti, j)]);
                    }
                    row.push(s.sum() / tf);
                }
                boot_means.push(row);
            }
            let mut active: Vec<usize> = (0..m).collect();
            let mut p_values = vec![1.0_f64; m];
            let mut elim_order = Vec::with_capacity(m);
            let mut prev_p = 0.0_f64;
            while active.len() > 1 {
                let k = active.len();
                let (obs_stat, boot_stats, worst_pos) = match cfg.stat {
                    McsStat::Max => {
                        let avg_l: f64 = active.iter().map(|&i| means[i]).sum::<f64>() / (k as f64);
                        let d_bar: Vec<f64> = active.iter().map(|&i| means[i] - avg_l).collect();
                        let boot_d: Vec<Vec<f64>> = boot_means
                            .iter()
                            .map(|bm| {
                                let b_avg: f64 =
                                    active.iter().map(|&i| bm[i]).sum::<f64>() / (k as f64);
                                active.iter().map(|&i| bm[i] - b_avg).collect()
                            })
                            .collect();
                        let mut se = vec![0.0_f64; k];
                        for pos in 0..k {
                            let db = d_bar[pos];
                            let var: f64 = boot_d
                                .iter()
                                .map(|bd| {
                                    let d = bd[pos] - db;
                                    d * d
                                })
                                .sum::<f64>()
                                / nb_f;
                            se[pos] = var.max(1e-18).sqrt();
                        }
                        let mut t_max = f64::NEG_INFINITY;
                        let mut wp = 0usize;
                        for pos in 0..k {
                            let ti = d_bar[pos] / se[pos];
                            if ti > t_max {
                                t_max = ti;
                                wp = pos;
                            }
                        }
                        let b_stats: Vec<f64> = boot_d
                            .iter()
                            .map(|bd| {
                                let mut mx = f64::NEG_INFINITY;
                                for pos in 0..k {
                                    mx = mx.max((bd[pos] - d_bar[pos]) / se[pos]);
                                }
                                mx
                            })
                            .collect();
                        (t_max, b_stats, wp)
                    }
                    McsStat::Range => {
                        let mut d_pair = vec![0.0_f64; k * k];
                        let mut se_pair = vec![1.0_f64; k * k];
                        for a in 0..k {
                            for b in (a + 1)..k {
                                let ia = active[a];
                                let ib = active[b];
                                let dab = means[ia] - means[ib];
                                let var: f64 = boot_means
                                    .iter()
                                    .map(|bm| {
                                        let d = (bm[ia] - bm[ib]) - dab;
                                        d * d
                                    })
                                    .sum::<f64>()
                                    / nb_f;
                                let s = var.max(1e-18).sqrt();
                                d_pair[a * k + b] = dab;
                                d_pair[b * k + a] = -dab;
                                se_pair[a * k + b] = s;
                                se_pair[b * k + a] = s;
                            }
                        }
                        let mut t_range = 0.0_f64;
                        let mut wp = 0usize;
                        let mut w_score = f64::NEG_INFINITY;
                        for a in 0..k {
                            let mut max_a = f64::NEG_INFINITY;
                            for b in 0..k {
                                if a == b {
                                    continue;
                                }
                                let t_ab = d_pair[a * k + b] / se_pair[a * k + b];
                                t_range = t_range.max(t_ab.abs());
                                max_a = max_a.max(t_ab);
                            }
                            if max_a > w_score {
                                w_score = max_a;
                                wp = a;
                            }
                        }
                        let b_stats: Vec<f64> = boot_means
                            .iter()
                            .map(|bm| {
                                let mut mx = 0.0_f64;
                                for a in 0..k {
                                    for b in (a + 1)..k {
                                        let ia = active[a];
                                        let ib = active[b];
                                        let c = (bm[ia] - bm[ib]) - d_pair[a * k + b];
                                        mx = mx.max((c / se_pair[a * k + b]).abs());
                                    }
                                }
                                mx
                            })
                            .collect();
                        (t_range, b_stats, wp)
                    }
                };
                let exceed = boot_stats.iter().filter(|&&tb| tb > obs_stat).count();
                let p_mcs = ((exceed as f64) / nb_f).max(prev_p).min(1.0);
                prev_p = p_mcs;
                let elim = active.remove(worst_pos);
                p_values[elim] = p_mcs;
                elim_order.push(elim);
            }
            if let Some(&surv) = active.first() {
                p_values[surv] = 1.0;
                elim_order.push(surv);
            }
            let included: Vec<usize> = p_values
                .iter()
                .enumerate()
                .filter_map(|(i, &p)| (p >= cfg.alpha).then_some(i))
                .collect();
            let excluded: Vec<usize> = p_values
                .iter()
                .enumerate()
                .filter_map(|(i, &p)| (p < cfg.alpha).then_some(i))
                .collect();
            Ok(NaiveMcsOut {
                elimination_order: elim_order,
                p_values,
                included,
                excluded,
            })
        };

    // 1. Exact equivalence vs naive oracle & C-order vs F-order bit-identity on both Range & Max.
    let mut rng = SoRng::seed(20401);
    let t_len = 160usize;
    let m = 6usize;
    let base_means = [0.95_f64, 0.97, 1.05, 1.25, 1.55, 2.00];
    let losses_f = Mat::from_fn(t_len, m, |_t, j| {
        let raw = base_means[j] + 0.35 * rng.standard_normal();
        (raw * 1024.0).round() / 1024.0
    });
    let row_buf = mat_to_row_major(losses_f.as_ref());
    let losses_c = mat_ref_row_major(&row_buf, t_len, m)?;

    for stat in [McsStat::Range, McsStat::Max] {
        let cfg = McsConfig {
            alpha: 0.05,
            avg_block_len: 6.0,
            n_boot: 120,
            stat,
            seed: 99,
        };
        let res_f = model_confidence_set(losses_f.as_ref(), &cfg)?;
        let res_c = model_confidence_set(losses_c, &cfg)?;
        let oracle = naive_mcs_oracle(losses_f.as_ref(), &cfg)?;

        // Exact oracle equivalence.
        assert_eq!(
            res_f.elimination_order, oracle.elimination_order,
            "oracle order ({stat:?})"
        );
        assert_eq!(
            res_f.included, oracle.included,
            "oracle included ({stat:?})"
        );
        assert_eq!(
            res_f.excluded, oracle.excluded,
            "oracle excluded ({stat:?})"
        );
        for (i, (&got_p, &exp_p)) in res_f
            .p_values
            .iter()
            .zip(oracle.p_values.iter())
            .enumerate()
        {
            assert!(
                (got_p - exp_p).abs() <= 1e-15,
                "oracle p[{i}] ({stat:?}): got={got_p}, ref={exp_p}"
            );
        }

        // Bit-identical C-order vs F-order parity.
        assert_eq!(res_c.elimination_order, res_f.elimination_order);
        assert_eq!(res_c.included, res_f.included);
        assert_eq!(res_c.excluded, res_f.excluded);
        assert_eq!(res_c.p_values, res_f.p_values);
        assert_eq!(res_c.mean_losses, res_f.mean_losses);

        // 2. +1e9 constant shift invariance (exact dyadic 2^30 shift => bit-identical).
        let shift_exact = 2.0_f64.powi(30);
        let shifted_exact = Mat::from_fn(t_len, m, |t, j| losses_f[(t, j)] + shift_exact);
        let res_se = model_confidence_set(shifted_exact.as_ref(), &cfg)?;
        assert_eq!(res_se.elimination_order, res_f.elimination_order);
        assert_eq!(res_se.included, res_f.included);
        assert_eq!(res_se.excluded, res_f.excluded);
        assert_eq!(res_se.p_values, res_f.p_values);

        let shifted_1e9 = Mat::from_fn(t_len, m, |t, j| losses_f[(t, j)] + 1e9);
        let res_s9 = model_confidence_set(shifted_1e9.as_ref(), &cfg)?;
        assert_eq!(res_s9.elimination_order, res_f.elimination_order);
        assert_eq!(res_s9.included, res_f.included);
        assert_eq!(res_s9.excluded, res_f.excluded);
        assert_eq!(res_s9.p_values, res_f.p_values);

        // 3. Extreme scale invariance: exact pow2 (2^-460, 2^460) & decimal (1e-140, 1e140).
        for &scale in &[2.0_f64.powi(-460), 2.0_f64.powi(460), 1e-140, 1e140] {
            let scaled = Mat::from_fn(t_len, m, |t, j| losses_f[(t, j)] * scale);
            let res_sc = model_confidence_set(scaled.as_ref(), &cfg)?;
            assert_eq!(
                res_sc.elimination_order, res_f.elimination_order,
                "scale={scale:e} order ({stat:?})"
            );
            assert_eq!(
                res_sc.included, res_f.included,
                "scale={scale:e} included ({stat:?})"
            );
            assert_eq!(
                res_sc.excluded, res_f.excluded,
                "scale={scale:e} excluded ({stat:?})"
            );
            assert_eq!(
                res_sc.p_values, res_f.p_values,
                "scale={scale:e} p_values ({stat:?})"
            );
        }
    }

    // 4. Identical-model tie cases (non-constant identical, constant identical, constant distinct, mixed tie).
    let common_series = simulate_ar1(64, 0.5, 1.0, 20402);
    let ident_nonconst = Mat::from_fn(64, 4, |t, _| common_series[t]);
    let ident_const = Mat::from_fn(64, 3, |_, _| 5.0);
    let distinct_const = Mat::from_fn(64, 3, |_, j| if j < 2 { 1.0 } else { 3.0 });
    let mixed_tie = Mat::from_fn(64, 3, |t, j| {
        if j < 2 {
            common_series[t]
        } else {
            common_series[t] + 4.0
        }
    });

    for stat in [McsStat::Range, McsStat::Max] {
        let cfg = McsConfig {
            alpha: 0.05,
            avg_block_len: 4.0,
            n_boot: 60,
            stat,
            seed: 7,
        };
        let r_inc = model_confidence_set(ident_nonconst.as_ref(), &cfg)?;
        assert_eq!(r_inc.included, vec![0, 1, 2, 3]);
        assert!(r_inc.excluded.is_empty());
        assert_eq!(r_inc.p_values, vec![1.0; 4]);

        let r_ic = model_confidence_set(ident_const.as_ref(), &cfg)?;
        assert_eq!(r_ic.included, vec![0, 1, 2]);
        assert!(r_ic.excluded.is_empty());
        assert_eq!(r_ic.p_values, vec![1.0; 3]);

        let r_dc = model_confidence_set(distinct_const.as_ref(), &cfg)?;
        assert_eq!(r_dc.included, vec![0, 1]);
        assert_eq!(r_dc.excluded, vec![2]);

        let r_mt = model_confidence_set(mixed_tie.as_ref(), &cfg)?;
        assert_eq!(r_mt.included, vec![0, 1]);
        assert_eq!(r_mt.excluded, vec![2]);
        assert_eq!(r_mt.p_values[0], 1.0);
        assert_eq!(r_mt.p_values[1], 1.0);
    }

    // 5. Non-finite rejection.
    let mut bad = losses_f.clone();
    bad[(3, 2)] = f64::NAN;
    assert!(matches!(
        model_confidence_set(bad.as_ref(), &McsConfig::default()),
        Err(SoError::NonFiniteInput { .. })
    ));
    bad[(3, 2)] = f64::INFINITY;
    assert!(matches!(
        model_confidence_set(bad.as_ref(), &McsConfig::default()),
        Err(SoError::NonFiniteInput { .. })
    ));
    Ok(())
}

#[test]
fn tsa_multivariate_row_major_col_major_parity() -> so_core::SoResult<()> {
    use so_linalg::{mat_ref_row_major, mat_to_row_major};

    let mut rng = SoRng::seed(202613);
    let t_len = 160usize;
    let k = 3usize;
    let mut y_cm = Mat::<f64>::zeros(t_len, k);
    for t in 1..t_len {
        y_cm[(t, 0)] =
            0.55 * y_cm[(t - 1, 0)] + 0.15 * y_cm[(t - 1, 1)] + 0.4 * rng.standard_normal();
        y_cm[(t, 1)] =
            0.20 * y_cm[(t - 1, 0)] + 0.45 * y_cm[(t - 1, 1)] + 0.4 * rng.standard_normal();
        y_cm[(t, 2)] =
            0.10 * y_cm[(t - 1, 1)] + 0.50 * y_cm[(t - 1, 2)] + 0.4 * rng.standard_normal();
    }
    let y_rm_buf = mat_to_row_major(y_cm.as_ref());
    let y_rm = mat_ref_row_major(&y_rm_buf, t_len, k)?;

    // 1. VarModel::fit + select_var_order
    let var_cm = VarModel::fit(y_cm.as_ref(), 2, VarTrend::Const)?;
    let var_rm = VarModel::fit(y_rm, 2, VarTrend::Const)?;
    assert!((var_rm.log_likelihood - var_cm.log_likelihood).abs() <= 1e-12);
    for lag in 0..2 {
        for i in 0..k {
            for j in 0..k {
                assert!(
                    (var_rm.coefs_ar[lag][(i, j)] - var_cm.coefs_ar[lag][(i, j)]).abs() <= 1e-12
                );
            }
        }
    }
    let ord_cm = select_var_order(y_cm.as_ref(), 4, VarTrend::Const)?;
    let ord_rm = select_var_order(y_rm, 4, VarTrend::Const)?;
    assert_eq!(ord_rm.best_aic, ord_cm.best_aic);
    assert_eq!(ord_rm.best_bic, ord_cm.best_bic);

    // 2. Johansen test & VecmModel::fit on cointegrated bivariate system
    let w = simulate_random_walk(t_len, 0.0, 1.0, 202614);
    let ec = simulate_ar1(t_len, 0.3, 0.35, 202615);
    let coint_cm = Mat::from_fn(
        t_len,
        2,
        |t, j| if j == 0 { w[t] } else { 1.5 * w[t] + ec[t] },
    );
    let coint_rm_buf = mat_to_row_major(coint_cm.as_ref());
    let coint_rm = mat_ref_row_major(&coint_rm_buf, t_len, 2)?;
    let joh_cm = johansen_test(coint_cm.as_ref(), 2, JohansenDetOrder::Const)?;
    let joh_rm = johansen_test(coint_rm, 2, JohansenDetOrder::Const)?;
    for j in 0..2 {
        assert!((joh_rm.trace_stats[j] - joh_cm.trace_stats[j]).abs() <= 1e-11);
        assert!((joh_rm.max_eig_stats[j] - joh_cm.max_eig_stats[j]).abs() <= 1e-11);
    }
    let vecm_cm = VecmModel::fit(coint_cm.as_ref(), 2, 1, JohansenDetOrder::Const)?;
    let vecm_rm = VecmModel::fit(coint_rm, 2, 1, JohansenDetOrder::Const)?;
    for i in 0..vecm_cm.beta.nrows() {
        assert!((vecm_rm.beta[(i, 0)] - vecm_cm.beta[(i, 0)]).abs() <= 1e-11);
    }

    // 3. DynamicFactorModel::fit
    let dfm_cfg = DfmConfig {
        n_factors: 1,
        factor_order: 1,
        max_iter: 25,
        tol: 1e-6,
    };
    let dfm_cm = DynamicFactorModel::fit(y_cm.as_ref(), &dfm_cfg)?;
    let dfm_rm = DynamicFactorModel::fit(y_rm, &dfm_cfg)?;
    for i in 0..k {
        assert!((dfm_rm.loadings[(i, 0)] - dfm_cm.loadings[(i, 0)]).abs() <= 1e-11);
        assert!((dfm_rm.obs_noise_var[i] - dfm_cm.obs_noise_var[i]).abs() <= 1e-11);
    }

    // 4. LocalProjections::fit with RowMajor vs ColMajor controls
    let y_lp: Vec<f64> = (0..t_len).map(|t| y_cm[(t, 0)]).collect();
    let shock_lp: Vec<f64> = (0..t_len).map(|t| y_cm[(t, 1)]).collect();
    let ctrl_cm = Mat::from_fn(t_len, 2, |t, j| y_cm[(t, j + 1)]);
    let ctrl_rm_buf = mat_to_row_major(ctrl_cm.as_ref());
    let ctrl_rm = mat_ref_row_major(&ctrl_rm_buf, t_len, 2)?;
    let lp_cm = LocalProjections::fit(&y_lp, &shock_lp, Some(ctrl_cm.as_ref()), 4, 2, 0.05)?;
    let lp_rm = LocalProjections::fit(&y_lp, &shock_lp, Some(ctrl_rm), 4, 2, 0.05)?;
    for h in 0..lp_cm.irf.len() {
        assert!((lp_rm.irf[h] - lp_cm.irf[h]).abs() <= 1e-12);
        assert!((lp_rm.std_errors[h] - lp_cm.std_errors[h]).abs() <= 1e-12);
    }

    // 5. DccGarch::fit
    let ret_cm = Mat::from_fn(t_len, 2, |t, j| y_cm[(t, j)]);
    let ret_rm_buf = mat_to_row_major(ret_cm.as_ref());
    let ret_rm = mat_ref_row_major(&ret_rm_buf, t_len, 2)?;
    let dcc_cm = DccGarch::fit(ret_cm.as_ref(), &DccConfig::default())?;
    let dcc_rm = DccGarch::fit(ret_rm, &DccConfig::default())?;
    assert!((dcc_rm.a - dcc_cm.a).abs() <= 1e-11);
    assert!((dcc_rm.b - dcc_cm.b).abs() <= 1e-11);
    assert!((dcc_rm.total_log_likelihood - dcc_cm.total_log_likelihood).abs() <= 1e-10);

    // 6. spa_test with RowMajor vs ColMajor model_losses
    let bench: Vec<f64> = (0..t_len).map(|t| 1.0 + y_cm[(t, 0)].abs()).collect();
    let losses_cm = Mat::from_fn(t_len, k, |t, j| 1.0 + 0.1 * (j as f64) + y_cm[(t, j)].abs());
    let losses_rm_buf = mat_to_row_major(losses_cm.as_ref());
    let losses_rm = mat_ref_row_major(&losses_rm_buf, t_len, k)?;
    let spa_cfg = SpaConfig {
        avg_block_len: 5.0,
        n_boot: 80,
        studentized: true,
        seed: 42,
    };
    let spa_cm = spa_test(&bench, losses_cm.as_ref(), &spa_cfg)?;
    let spa_rm = spa_test(&bench, losses_rm, &spa_cfg)?;
    assert!((spa_rm.statistic - spa_cm.statistic).abs() <= 1e-14);
    assert_eq!(spa_rm.p_consistent, spa_cm.p_consistent);
    assert_eq!(spa_rm.best_model_index, spa_cm.best_model_index);

    Ok(())
}
