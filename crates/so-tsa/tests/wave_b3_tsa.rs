#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use std::f64::consts::PI;

use so_core::{Alternative, ConfigBuilder, Predictable, SoError, SoResult, SoRng};
use so_infer::{HacSpec, InferenceVcov, Sample};
use so_linalg::{Mat, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_tsa::{
    Adida, ArdlCase, ArdlConfig, ArdlModel, AutoCes, AutoCesConfig, BatchModelSpec, BocpdModel,
    CesSeasonality, CpdCost, CpdPenalty, CrostonClassic, CrostonSba, DfmMqConfig, DmLoss,
    DynamicFactorMq, ErmVariant, ForecastRunner, ForecastRunnerConfig, HierarchyMatrix, Imapa,
    MidasConfig, MidasModel, MidasPredictInput, MidasWeight, MinTraceMethod, PanelSeries,
    ReconcileMethod, Tbats, TbatsConfig, TopDownProportions, Tsb, binseg_detect, bocpd_detect,
    clark_west_test, diebold_mariano_test, es_acerbi_szekely_test, es_mcneil_frey_test,
    kernel_cpd_detect, pelt_detect, politis_white_block_length, reconcile_forecasts,
    reconcile_permbu, seasonal_naive_forecast, var_christoffersen_test, var_kupiec_test,
};

#[test]
fn intermittent_models_exact_statsforecast_identities() -> SoResult<()> {
    // All-zero demand series -> zero forecast and zero sigma.
    let zeros = vec![0.0; 12];
    let c0 = CrostonClassic::fit_default(&zeros)?;
    assert_eq!(c0.point_forecast, 0.0);
    assert_eq!(c0.sigma, 0.0);
    let fc0 = c0.forecast(4, 0.05)?;
    assert_eq!(fc0.mean, vec![0.0; 4]);

    // Reject negative demand.
    assert!(matches!(
        CrostonClassic::fit_default(&[0.0, -1.0, 2.0]),
        Err(SoError::InvalidInput(_))
    ));

    // Periodic intermittent series: demand 10 every 4 steps -> rate 2.5.
    let mut y = vec![0.0; 40];
    for t in (3..40).step_by(4) {
        y[t] = 10.0;
    }
    let cc = CrostonClassic::fit(&y, 0.1)?;
    assert!(
        (cc.point_forecast - 2.5).abs() < 1e-12,
        "CrostonClassic={}",
        cc.point_forecast
    );

    let sba = CrostonSba::fit(&y, 0.1)?;
    assert!(
        (sba.point_forecast - 0.95 * 2.5).abs() < 1e-12,
        "CrostonSba={}",
        sba.point_forecast
    );

    let tsb = Tsb::fit(&y, 0.1, 0.1)?;
    assert!(tsb.point_forecast > 0.0 && tsb.point_forecast < 10.0);
    let tsb_fc = tsb.predict(&5)?;
    assert_eq!(tsb_fc.mean.len(), 5);
    assert!(tsb_fc.lower.iter().all(|&v| v >= 0.0));

    let adida = Adida::fit(&y)?;
    assert_eq!(adida.aggregation_level, Some(4));
    assert!(
        (adida.point_forecast - 2.5).abs() < 1e-10,
        "ADIDA={}",
        adida.point_forecast
    );

    let imapa = Imapa::fit(&y)?;
    assert_eq!(imapa.aggregation_level, Some(4));
    assert!(imapa.point_forecast > 1.5 && imapa.point_forecast < 3.5);

    Ok(())
}

#[test]
fn auto_ces_tbats_and_batch_runner_deterministic() -> SoResult<()> {
    let mut rng = SoRng::seed(1234);
    let t_len = 72;
    let period = 12;
    let y: Vec<f64> = (0..t_len)
        .map(|t| {
            let tf = t as f64;
            20.0 + 0.12 * tf
                + 4.0 * (2.0 * PI * tf / (period as f64)).sin()
                + 0.25 * rng.standard_normal()
        })
        .collect();

    // AutoCes non-seasonal + seasonal auto-selection
    let ces_cfg = AutoCesConfig::builder()
        .with_period(period)
        .with_max_iter(120)
        .build()?;
    let ces_fit = AutoCes::fit(&y, &ces_cfg)?;
    assert!(ces_fit.log_likelihood.is_finite());
    assert!(ces_fit.sigma2 > 0.0);
    let ces_fc = ces_fit.forecast(12, 0.05)?;
    assert_eq!(ces_fc.mean.len(), 12);
    assert!(ces_fc.mean.iter().all(|v| v.is_finite()));

    let ces_none_cfg = AutoCesConfig::builder()
        .with_period(1)
        .with_seasonality(CesSeasonality::None)
        .build()?;
    let ces_none = AutoCes::fit(&y, &ces_none_cfg)?;
    assert_eq!(ces_none.seasonality, CesSeasonality::None);

    // TBATS with Box-Cox bias adjustment & seasonal Fourier harmonics
    let tbats_cfg = TbatsConfig::builder()
        .with_seasonal_periods(vec![12])
        .with_box_cox(true)
        .with_trend(true)
        .with_damped_trend(false)
        .with_arma_errors(false)
        .with_bias_adjust(true)
        .with_max_harmonics(4)
        .with_max_iter(80)
        .build()?;
    let tbats_fit = Tbats::fit(&y, &tbats_cfg)?;
    assert!(tbats_fit.box_cox_lambda.is_some());
    assert!(tbats_fit.log_likelihood.is_finite());
    let tbats_fc = tbats_fit.predict(&6)?;
    assert_eq!(tbats_fc.mean.len(), 6);
    assert!(tbats_fc.mean.iter().all(|&v| v.is_finite() && v > 0.0));

    // SeasonalNaive
    let sn = seasonal_naive_forecast(&y, 12, 6, 0.05)?;
    assert!((sn.mean[0] - y[t_len - 12]).abs() < 1e-14);

    // Batch ForecastRunner determinism across heterogeneous models
    let panel: Vec<PanelSeries> = (0..12)
        .map(|idx| {
            let ds: Vec<f64> = (0..36).map(|t| t as f64).collect();
            let ys: Vec<f64> = (0..36)
                .map(|t| if t % 3 == 0 { (idx + 2) as f64 } else { 0.0 })
                .collect();
            PanelSeries::new(format!("sku_{idx:03}"), ds, ys)
        })
        .collect::<SoResult<Vec<_>>>()?;

    let runner_cfg = ForecastRunnerConfig::builder()
        .add_model(BatchModelSpec::CrostonSba { alpha: 0.1 })
        .add_model(BatchModelSpec::Adida)
        .add_model(BatchModelSpec::Imapa)
        .add_model(BatchModelSpec::SeasonalNaive { period: 3 })
        .with_horizon(4)
        .with_alpha(0.10)
        .build()?;
    let runner = ForecastRunner::new(runner_cfg)?;
    let out1 = runner.predict(panel.as_slice())?;
    let out2 = runner.forecast_panel(&panel)?;
    assert_eq!(out1, out2);
    assert_eq!(out1.series.len(), 12);
    for (idx, sf) in out1.series.iter().enumerate() {
        assert_eq!(sf.unique_id, format!("sku_{idx:03}"));
        assert_eq!(sf.forecasts.len(), 4);
    }

    Ok(())
}

#[test]
fn hierarchical_reconciliation_all_methods_and_permbu() -> SoResult<()> {
    // 3-level tree: Total -> (A, B) -> (A1, A2, B1, B2)
    // Rows: [Total, A, B, A1, A2, B1, B2] (n_all = 7, n_bot = 4)
    let s_upper = Mat::from_fn(3, 4, |r, c| match r {
        0 => 1.0,
        1 => {
            if c < 2 {
                1.0
            } else {
                0.0
            }
        }
        _ => {
            if c >= 2 {
                1.0
            } else {
                0.0
            }
        }
    });
    let hier = HierarchyMatrix::from_upper(s_upper.as_ref())?;
    assert_eq!(hier.n_all(), 7);
    assert_eq!(hier.n_bottom(), 4);
    assert_eq!(hier.top_row(), Some(0));

    let mut rng = SoRng::seed(77);
    let t_len = 80;
    let mut y_bot_hist = Mat::<f64>::zeros(t_len, 4);
    for t in 0..t_len {
        for b in 0..4 {
            y_bot_hist[(t, b)] = 10.0 + (b as f64) * 3.0 + 0.8 * rng.standard_normal();
        }
    }
    let y_hist = Mat::from_fn(t_len, 7, |t, r| {
        let mut s = 0.0;
        for b in 0..4 {
            s += hier.as_mat()[(r, b)] * y_bot_hist[(t, b)];
        }
        s
    });
    let resid = Mat::from_fn(t_len, 7, |t, r| {
        let common = 0.4 * ((t as f64) * 0.1).sin();
        common + (0.3 + 0.1 * (r as f64)) * rng.standard_normal()
    });
    let base_in = Mat::from_fn(t_len, 7, |t, r| y_hist[(t, r)] - resid[(t, r)]);
    let base_fc = Mat::from_fn(7, 3, |r, h| {
        let true_bot = [10.0 + h as f64, 13.0, 16.0, 19.0];
        let mut sum = 0.0;
        for b in 0..4 {
            sum += hier.as_mat()[(r, b)] * true_bot[b];
        }
        sum + 0.7 * ((r as f64) - 3.0)
    });

    for method in [
        ReconcileMethod::BottomUp,
        ReconcileMethod::TopDownProportions(TopDownProportions::AverageProportions),
        ReconcileMethod::TopDownProportions(TopDownProportions::ProportionAverages),
        ReconcileMethod::TopDownForecastProportions,
        ReconcileMethod::MinTrace(MinTraceMethod::Ols),
        ReconcileMethod::MinTrace(MinTraceMethod::WlsStruct),
        ReconcileMethod::MinTrace(MinTraceMethod::WlsVar),
        ReconcileMethod::MinTrace(MinTraceMethod::Shrink),
        ReconcileMethod::Erm(ErmVariant::Closed),
        ReconcileMethod::Erm(ErmVariant::Reg { lambda: 0.01 }),
        ReconcileMethod::Erm(ErmVariant::RegBu { lambda: 0.01 }),
    ] {
        let res = reconcile_forecasts(
            &hier,
            base_fc.as_ref(),
            method,
            Some(resid.as_ref()),
            Some(y_hist.as_ref()),
            Some(base_in.as_ref()),
        )?;
        assert!(
            res.coherence_error < 1e-10,
            "{method:?} coherence_error={}",
            res.coherence_error
        );
        assert!(hier.is_coherent(res.reconciled.as_ref(), 1e-10)?);
        if matches!(method, ReconcileMethod::MinTrace(MinTraceMethod::Shrink)) {
            let lam = res.shrinkage_lambda.unwrap_or(-1.0);
            assert!((0.0..=1.0).contains(&lam), "shrinkage lambda={lam}");
            assert!(res.reconciled_cov.is_some());
        }
    }

    // PERMBU coherent probabilistic reconciliation
    let m_draws = 80;
    let marg_h0 = Mat::from_fn(7, m_draws, |r, k| {
        base_fc[(r, 0)] + 0.05 * ((k as f64) - (m_draws as f64) / 2.0)
    });
    let marg_h1 = Mat::from_fn(7, m_draws, |r, k| {
        base_fc[(r, 1)] + 0.05 * ((k as f64) - (m_draws as f64) / 2.0)
    });
    let permbu = reconcile_permbu(
        &hier,
        &[marg_h0.as_ref(), marg_h1.as_ref()],
        resid.as_ref(),
        Some(99),
    )?;
    assert_eq!(permbu.samples.len(), 2);
    assert!(
        permbu.coherence_error < 1e-10,
        "PERMBU coherence_error={}",
        permbu.coherence_error
    );
    // Exact preservation of bottom marginal empirical distributions.
    for &b_row in hier.bottom_rows() {
        let mut orig: Vec<f64> = (0..m_draws).map(|k| marg_h0[(b_row, k)]).collect();
        let mut rec: Vec<f64> = (0..m_draws)
            .map(|k| permbu.samples[0][(b_row, k)])
            .collect();
        orig.sort_by(f64::total_cmp);
        rec.sort_by(f64::total_cmp);
        for (&a, &b) in orig.iter().zip(rec.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    Ok(())
}

#[test]
fn changepoint_pelt_binseg_kernel_mbic_and_bocpd() -> SoResult<()> {
    let mut rng = SoRng::seed(2026);
    // Mean-shift signal with changepoints at 100 and 200.
    let n = 300;
    let y_l2 = Mat::from_fn(n, 1, |i, _| {
        let mu = if i < 100 {
            0.0
        } else if i < 200 {
            4.5
        } else {
            -2.0
        };
        mu + 0.5 * rng.standard_normal()
    });

    let pelt_bic = pelt_detect(y_l2.as_ref(), CpdCost::L2, CpdPenalty::Bic, 10)?;
    assert_eq!(pelt_bic.changepoints.len(), 2);
    assert!((pelt_bic.changepoints[0] as isize - 100).abs() <= 2);
    assert!((pelt_bic.changepoints[1] as isize - 200).abs() <= 2);

    // Mbic exactness: PELT(Mbic) must match Binseg/true breaks closely without false pruning.
    let pelt_mbic = pelt_detect(y_l2.as_ref(), CpdCost::L2, CpdPenalty::Mbic, 10)?;
    assert_eq!(pelt_mbic.changepoints.len(), 2);
    assert!((pelt_mbic.changepoints[0] as isize - 100).abs() <= 2);
    assert!((pelt_mbic.changepoints[1] as isize - 200).abs() <= 2);

    let bs = binseg_detect(y_l2.as_ref(), CpdCost::L2, CpdPenalty::Bic, 10, Some(5))?;
    assert_eq!(bs.changepoints.len(), 2);

    // NormalMeanVar variance-only shift at 120.
    let y_var = Mat::from_fn(240, 1, |i, _| {
        let sd = if i < 120 { 0.4 } else { 3.0 };
        sd * rng.standard_normal()
    });
    let pelt_nv = pelt_detect(
        y_var.as_ref(),
        CpdCost::normal_mean_var(),
        CpdPenalty::Bic,
        15,
    )?;
    assert_eq!(pelt_nv.changepoints.len(), 1);
    assert!((pelt_nv.changepoints[0] as isize - 120).abs() <= 6);

    // Poisson shift at 80.
    let y_pois = Mat::from_fn(160, 1, |i, _| if i < 80 { 2.0 } else { 12.0 });
    let pelt_pois = pelt_detect(y_pois.as_ref(), CpdCost::Poisson, CpdPenalty::Bic, 10)?;
    assert_eq!(pelt_pois.changepoints, vec![80]);

    // LinearTrend slope break at 90.
    let y_lin = Mat::from_fn(180, 1, |i, _| {
        let t = i as f64;
        let signal = if i < 90 {
            0.2 * t
        } else {
            0.2 * 90.0 - 0.3 * (t - 90.0)
        };
        signal + 0.1 * rng.standard_normal()
    });
    let pelt_lin = pelt_detect(y_lin.as_ref(), CpdCost::LinearTrend, CpdPenalty::Bic, 10)?;
    assert_eq!(pelt_lin.changepoints.len(), 1);
    assert!((pelt_lin.changepoints[0] as isize - 90).abs() <= 3);

    // Rank & RBF Kernel (exact + Nystrom)
    let pelt_rank = pelt_detect(y_l2.as_ref(), CpdCost::Rank, CpdPenalty::Manual(25.0), 10)?;
    assert_eq!(pelt_rank.changepoints.len(), 2);

    let k_exact = kernel_cpd_detect(y_l2.as_ref(), None, CpdPenalty::Manual(15.0), 10, 4096, 64)?;
    assert_eq!(k_exact.changepoints.len(), 2);

    let k_nys = kernel_cpd_detect(y_l2.as_ref(), None, CpdPenalty::Manual(15.0), 10, 50, 64)?;
    assert_eq!(k_nys.changepoints.len(), 2);

    // BOCPD (NIG + PoissonGamma) with exact t = 0 initialization (#142 #2)
    let y_bocpd: Vec<f64> = (0..120)
        .map(|i| {
            let mu = if i < 60 { 0.0 } else { 6.0 };
            mu + 0.5 * rng.standard_normal()
        })
        .collect();
    let bocpd = bocpd_detect(
        &y_bocpd,
        BocpdModel::NormalUnknownMeanVar {
            mu0: 0.0,
            kappa0: 0.1,
            alpha0: 1.0,
            beta0: 1.0,
        },
        1.0 / 100.0,
        1e-12,
        0.5,
    )?;
    assert_eq!(bocpd.map_run_lengths[0], 0);
    assert!((bocpd.changepoint_probs[0] - 1.0).abs() < 1e-14);
    assert!(bocpd.changepoint_probs[60] > 0.7 || bocpd.changepoint_probs[61] > 0.7);
    assert!(
        bocpd
            .detected_changepoints
            .iter()
            .any(|&t| (59..=62).contains(&t))
    );

    let y_pg: Vec<f64> = (0..80).map(|i| if i < 40 { 1.0 } else { 15.0 }).collect();
    let bocpd_pg = bocpd_detect(
        &y_pg,
        BocpdModel::PoissonGamma {
            alpha0: 1.0,
            beta0: 0.5,
        },
        1.0 / 80.0,
        1e-12,
        0.5,
    )?;
    assert!(
        bocpd_pg
            .detected_changepoints
            .iter()
            .any(|&t| (40..=42).contains(&t))
    );

    Ok(())
}

#[test]
fn macro_fin_midas_ardl_pw_tests_and_dfm_mq() -> SoResult<()> {
    let mut rng = SoRng::seed(5150);

    // 1. MIDAS (ExpAlmon, Beta, BetaZero with #142 #4 guard, AlmonPoly + to_estimate_vec)
    let t_len = 160;
    let k_lags = 12;
    let x_hf = Mat::from_fn(t_len, k_lags, |_, _| rng.standard_normal());
    let true_w_raw: Vec<f64> = (1..=k_lags).map(|k| (-0.25 * (k as f64)).exp()).collect();
    let w_sum: f64 = true_w_raw.iter().sum();
    let true_w: Vec<f64> = true_w_raw.iter().map(|&v| v / w_sum).collect();
    let y_midas: Vec<f64> = (0..t_len)
        .map(|t| {
            let mut xw = 0.0;
            for k in 0..k_lags {
                xw += true_w[k] * x_hf[(t, k)];
            }
            1.5 + 2.5 * xw + 0.25 * rng.standard_normal()
        })
        .collect();

    for weight in [
        MidasWeight::ExpAlmon { degree: 2 },
        MidasWeight::Beta,
        MidasWeight::BetaZero,
        MidasWeight::AlmonPoly { degree: 2 },
    ] {
        let cfg = MidasConfig::builder().with_weight(weight).build()?;
        let fit = MidasModel::fit(&y_midas, x_hf.as_ref(), None, &cfg)?;
        assert!(fit.r_squared > 0.75, "{weight:?} R2={}", fit.r_squared);
        assert!((fit.beta - 2.5).abs() < 0.5, "{weight:?} beta={}", fit.beta);
        if matches!(weight, MidasWeight::BetaZero) {
            assert!(fit.theta[0] >= 1.0, "BetaZero theta_2={}", fit.theta[0]);
        }
        let preds = Predictable::predict(
            &fit,
            &MidasPredictInput {
                x_hf: x_hf.as_ref(),
                z_lf: None,
            },
        )?;
        assert_eq!(preds.len(), t_len);

        // Verify so_infer::EstimateVec integration with HAC vcov.
        let ids: Vec<i64> = (0..t_len).map(|i| i as i64).collect();
        let sample = Sample::new(&ids, None)?.with_time_axis(&ids)?;
        let rows = sample.rows();
        let ev = fit.to_estimate_vec(&rows)?;
        let vcov_hac = ev.vcov(InferenceVcov::Hac(HacSpec::newey_west(4)))?;
        assert_eq!(vcov_hac.nrows(), fit.params.len());
    }

    // 2. ARDL-ECM + PSS Bounds Test on a cointegrated series (y_t - 2 x_t stationary).
    let n_ardl = 220;
    let mut x_coint = Mat::<f64>::zeros(n_ardl, 1);
    let mut y_coint = vec![0.0_f64; n_ardl];
    for t in 1..n_ardl {
        x_coint[(t, 0)] = x_coint[(t - 1, 0)] + rng.standard_normal();
        let ect_prev = y_coint[t - 1] - (1.0 + 2.0 * x_coint[(t - 1, 0)]);
        y_coint[t] = y_coint[t - 1] - 0.45 * ect_prev
            + 0.5 * (x_coint[(t, 0)] - x_coint[(t - 1, 0)])
            + 0.4 * rng.standard_normal();
    }
    let ardl_cfg = ArdlConfig::builder()
        .with_case(ArdlCase::CaseIII)
        .with_p(2)
        .with_q(vec![2])
        .with_mc_reps(100, 42)
        .build()?;
    let ardl_fit = ArdlModel::fit(&y_coint, x_coint.as_ref(), &ardl_cfg)?;
    assert!(ardl_fit.ect_coef < -0.2);
    assert!((ardl_fit.long_run_coefs[0] - 2.0).abs() < 0.25);
    assert!(ardl_fit.bounds_test.f_stat > 15.0);
    assert!(ardl_fit.bounds_test.t_stat.is_some_and(|t| t < -4.0));

    // 3. Politis-White optimal block length on AR(1) vs white noise.
    let mut ar1 = vec![0.0_f64; 500];
    let wn: Vec<f64> = (0..500).map(|_| rng.standard_normal()).collect();
    for t in 1..500 {
        ar1[t] = 0.8 * ar1[t - 1] + rng.standard_normal();
    }
    let pw_ar1 = politis_white_block_length(&ar1)?;
    let pw_wn = politis_white_block_length(&wn)?;
    assert!(pw_ar1.stationary_block_length > pw_wn.stationary_block_length);
    assert!(pw_ar1.circular_block_length >= pw_ar1.stationary_block_length);

    // 4. DM, Clark-West, VaR Kupiec/Christoffersen, ES McNeil-Frey/Acerbi-Szekely
    let e1: Vec<f64> = (0..120).map(|_| 1.5 * rng.standard_normal()).collect();
    let e2: Vec<f64> = (0..120).map(|_| 0.6 * rng.standard_normal()).collect();
    let dm = diebold_mariano_test(
        &e1,
        &e2,
        2,
        DmLoss::Squared,
        true,
        false,
        Alternative::Greater,
    )?;
    assert!(dm.statistic > 2.0 && dm.p_value < 0.05);

    let y_cw: Vec<f64> = (0..120).map(|_| rng.standard_normal()).collect();
    let yh1 = vec![0.0_f64; 120];
    let yh2: Vec<f64> = y_cw
        .iter()
        .map(|&v| 0.7 * v + 0.2 * rng.standard_normal())
        .collect();
    let cw = clark_west_test(&y_cw, &yh1, &yh2, 1)?;
    assert!(cw.statistic > 3.0 && cw.p_value < 0.01);

    let losses: Vec<f64> = (0..250).map(|_| rng.standard_normal()).collect();
    let var_5 = vec![1.6448536269514722; 250];
    let es_5 = vec![2.0627128075074257; 250];
    let kup = var_kupiec_test(&losses, &var_5, 0.05)?;
    assert!(kup.lr_uc >= 0.0 && (0.0..=1.0).contains(&kup.p_value));
    // Exact boundary test: N = 0 exceedances must yield non-negative LR_uc and finite p-value.
    let kup_zero = var_kupiec_test(&vec![0.0; 100], &vec![1.0; 100], 0.05)?;
    assert!(kup_zero.lr_uc >= 0.0 && kup_zero.p_value.is_finite());

    let chr = var_christoffersen_test(&losses, &var_5, 0.05)?;
    assert!(chr.lr_ind >= 0.0 && chr.lr_cc >= chr.lr_uc);

    let mf = es_mcneil_frey_test(&losses, &var_5, &es_5, None, 200, 17)?;
    assert!(mf.p_value_t.is_finite() && mf.p_value_boot.is_some());

    let sim = Mat::from_fn(50, 250, |_, _| rng.standard_normal());
    let as_res = es_acerbi_szekely_test(&losses, &var_5, &es_5, 0.05, Some(sim.as_ref()))?;
    assert!(as_res.z2.is_finite() && as_res.p_value_z2.is_some());

    // 5. DynamicFactorMq (Mariano-Murasawa + ragged-edge NaNs + all-NaN rejection #142 #4)
    let t_mq = 72;
    let mut f_true = vec![0.0_f64; t_mq];
    for t in 1..t_mq {
        f_true[t] = 0.75 * f_true[t - 1] + rng.standard_normal();
    }
    let mut y_mq = Mat::from_fn(t_mq, 4, |t, col| {
        if col < 3 {
            (0.8 + 0.1 * (col as f64)) * f_true[t] + 0.25 * rng.standard_normal()
        } else if t >= 4 && (t + 1).is_multiple_of(3) {
            let mm = (f_true[t]
                + 2.0 * f_true[t - 1]
                + 3.0 * f_true[t - 2]
                + 2.0 * f_true[t - 3]
                + f_true[t - 4])
                / 3.0;
            1.1 * mm + 0.2 * rng.standard_normal()
        } else {
            f64::NAN
        }
    });
    // Introduce ragged-edge NaNs at end of sample.
    y_mq[(t_mq - 1, 1)] = f64::NAN;
    y_mq[(t_mq - 1, 2)] = f64::NAN;

    let mq_cfg = DfmMqConfig::builder()
        .with_n_factors(1)
        .with_factor_order(1)
        .with_frequencies(3, 1)
        .with_max_iter(40)
        .build()?;
    let mq_fit = DynamicFactorMq::fit(y_mq.as_ref(), &mq_cfg)?;
    assert!(mq_fit.log_likelihood.is_finite());
    assert_eq!(mq_fit.nowcasts.nrows(), t_mq);
    assert_eq!(mq_fit.nowcasts.ncols(), 4);
    assert!(mq_fit.nowcasts[(t_mq - 1, 3)].is_finite());
    let fc_mq = mq_fit.forecast(3)?;
    assert_eq!(fc_mq.mean.nrows(), 3);
    assert_eq!(fc_mq.mean.ncols(), 4);

    // Dual-layout parity check on DynamicFactorMq.
    let row_buf = mat_to_row_major(y_mq.as_ref());
    let y_mq_row = mat_ref_row_major(&row_buf, t_mq, 4)?;
    let y_mq_ref = y_mq.as_ref();
    let col_buf: Vec<f64> = (0..4)
        .flat_map(|c| (0..t_mq).map(move |r| y_mq_ref[(r, c)]))
        .collect();
    let y_mq_col = mat_ref_col_major(&col_buf, t_mq, 4)?;
    let fit_r = DynamicFactorMq::fit(y_mq_row, &mq_cfg)?;
    let fit_c = DynamicFactorMq::fit(y_mq_col, &mq_cfg)?;
    assert!((fit_r.log_likelihood - fit_c.log_likelihood).abs() < 1e-10);

    // Reject all-NaN column upfront (#142 #4).
    let mut y_bad = y_mq.clone();
    for t in 0..t_mq {
        y_bad[(t, 2)] = f64::NAN;
    }
    assert!(matches!(
        DynamicFactorMq::fit(y_bad.as_ref(), &mq_cfg),
        Err(SoError::InsufficientObservations { .. })
    ));

    Ok(())
}
