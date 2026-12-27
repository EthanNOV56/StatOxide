//! Comprehensive unit test suite for `so-survival` verifying exact analytical identities,
//! numerical stability, statistical parameter recovery, and cross-estimator equivalences.

use so_core::{MissingPolicy, OwnedColumn, SoError, SoRng, Table, WeightKind, Weights};
use so_linalg::{Mat, mat_from_row_major};
use so_special::norm_ppf;

use crate::{
    AalenJohansen, AftConfig, AftFamily, AftModel, CoxConfig, CoxPhModel, CoxTimeVarying,
    FineGrayConfig, FineGrayModel, FlemingHarrington, KaplanMeier, KmCiMethod, LogRankWeight,
    NelsonAalen, RoystonParmarConfig, RoystonParmarModel, RoystonParmarScale, TieMethod,
    ZphTransform, concordance_index, concordance_index_details, cox_zph_test,
    cox_zph_test_with_coef, integrated_brier_score, ipcw_brier_score, logrank_test,
    time_dependent_auc, uno_c_index, weighted_logrank_test,
};

fn assert_close(got: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{ctx}: non-finite got={got}, expected={expected}"
    );
    assert!(
        (got - expected).abs() <= tol,
        "{ctx}: got={got:.12}, expected={expected:.12}, diff={:.3e} > tol={tol:.3e}",
        (got - expected).abs()
    );
}

#[test]
fn kaplan_meier_greenwood_loglog_ci_median_and_rmst() {
    let durations = [2.0, 4.0, 4.0, 6.0, 7.0, 10.0, 12.0, 15.0];
    let events = [true, true, false, true, false, true, true, false];

    let km = KaplanMeier::fit(&durations, &events, None, 0.05).unwrap();
    assert_eq!(km.timeline, vec![2.0, 4.0, 6.0, 7.0, 10.0, 12.0, 15.0]);
    assert_eq!(km.n_at_risk, vec![8.0, 7.0, 5.0, 4.0, 3.0, 2.0, 1.0]);
    assert_eq!(km.n_events, vec![1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
    assert_eq!(km.n_censored, vec![0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]);

    let expected_s = [0.875, 0.75, 0.6, 0.6, 0.4, 0.2, 0.2];
    let expected_v = [
        7.0 / 512.0,
        9.0 / 384.0,
        0.033,
        0.033,
        31.0 / 750.0,
        91.0 / 3000.0,
        91.0 / 3000.0,
    ];
    for j in 0..expected_s.len() {
        assert_close(km.survival[j], expected_s[j], 1e-13, "KM S(t)");
        assert_close(km.variance[j], expected_v[j], 1e-13, "KM Greenwood var");
        assert!(km.ci_lower[j] <= km.survival[j] + 1e-14);
        assert!(km.ci_upper[j] >= km.survival[j] - 1e-14);
        assert!(km.ci_lower[j] >= 0.0 && km.ci_upper[j] <= 1.0);
    }

    // Exact log-log CI verification at t = 6.0 (S = 0.6, G = 11/120).
    let z = norm_ppf(0.975);
    let g_6: f64 = 11.0 / 120.0;
    let s_6 = 0.6_f64;
    let se_ll = g_6.sqrt() / (-s_6.ln());
    let lo_6 = s_6.powf((z * se_ll).exp());
    let hi_6 = s_6.powf((-z * se_ll).exp());
    assert_close(km.ci_lower[2], lo_6, 1e-12, "KM log-log CI lower");
    assert_close(km.ci_upper[2], hi_6, 1e-12, "KM log-log CI upper");

    // Step function lookup & linear CI option.
    assert_close(km.survival_at(0.0), 1.0, 1e-14, "S(0)");
    assert_close(km.survival_at(3.5), 0.875, 1e-14, "S(3.5)");
    assert_close(km.survival_at(4.0), 0.75, 1e-14, "S(4.0)");
    assert_close(km.left_survival_at(4.0), 0.875, 1e-14, "S(4.0^-)");
    assert_close(km.survival_at(20.0), 0.2, 1e-14, "S(20.0)");

    let km_lin =
        KaplanMeier::fit_with_ci(&durations, &events, None, 0.05, KmCiMethod::Linear).unwrap();
    assert_close(
        km_lin.ci_lower[2],
        (0.6 - z * 0.033_f64.sqrt()).clamp(0.0, 1.0),
        1e-13,
        "KM linear CI lower",
    );

    // Median survival & Brookmeyer-Crowley CI.
    let med = km.median_survival();
    assert_eq!(med.estimate, Some(10.0));
    assert!(med.ci_lower.is_some_and(|lo| lo <= 10.0));
    assert!(med.ci_upper.is_none_or(|hi| hi >= 10.0));

    // Exact RMST and Greenwood RMST variance at tau = 10.0.
    let rmst = km.rmst(10.0).unwrap();
    assert_close(rmst.rmst, 7.65, 1e-12, "RMST(10)");
    let expected_rmst_var =
        5.65_f64.powi(2) / 56.0 + 3.90_f64.powi(2) / 42.0 + 2.40_f64.powi(2) / 20.0;
    assert_close(
        rmst.variance,
        expected_rmst_var,
        1e-12,
        "RMST Greenwood var",
    );
    assert!(rmst.conf_int.contains(rmst.rmst));
    assert_eq!(km.life_table().len(), 7);

    // Weighted KM matches explicit integer replication.
    let w_rep = [2.0, 1.0, 3.0];
    let t_rep = [1.0, 2.0, 3.0];
    let e_rep = [true, false, true];
    let km_w = KaplanMeier::fit(&t_rep, &e_rep, Some(&w_rep), 0.05).unwrap();
    let km_dup = KaplanMeier::fit(
        &[1.0, 1.0, 2.0, 3.0, 3.0, 3.0],
        &[true, true, false, true, true, true],
        None,
        0.05,
    )
    .unwrap();
    for j in 0..km_w.timeline.len() {
        assert_close(km_w.survival[j], km_dup.survival[j], 1e-14, "weighted KM");
        assert_close(
            km_w.variance[j],
            km_dup.variance[j],
            1e-14,
            "weighted KM var",
        );
    }
}

#[test]
fn nelson_aalen_and_fleming_harrington_ties() {
    // Untied data: Nelson-Aalen == Fleming-Harrington identically.
    let durations = [2.0, 4.0, 6.0, 7.0, 10.0, 12.0];
    let events = [true, true, true, false, true, true];
    let na = NelsonAalen::fit(&durations, &events, None, 0.05).unwrap();
    let fh = FlemingHarrington::fit(&durations, &events, None, 0.05).unwrap();

    let expected_h = [
        1.0 / 6.0,
        1.0 / 6.0 + 1.0 / 5.0,
        1.0 / 6.0 + 1.0 / 5.0 + 1.0 / 4.0,
        1.0 / 6.0 + 1.0 / 5.0 + 1.0 / 4.0,
        1.0 / 6.0 + 1.0 / 5.0 + 1.0 / 4.0 + 1.0 / 2.0,
        1.0 / 6.0 + 1.0 / 5.0 + 1.0 / 4.0 + 1.0 / 2.0 + 1.0,
    ];
    for (j, &eh) in expected_h.iter().enumerate() {
        assert_close(na.cumulative_hazard[j], eh, 1e-13, "NA H(t)");
        assert_close(fh.cumulative_hazard[j], eh, 1e-13, "FH untied == NA");
        assert_close(na.breslow_survival[j], (-eh).exp(), 1e-13, "Breslow S");
        assert!(na.ci_lower[j] <= na.cumulative_hazard[j] + 1e-14);
        assert!(na.ci_upper[j] >= na.cumulative_hazard[j] - 1e-14);
    }

    // Tied data: FH > NA strictly at tied event block.
    let t_tie = [1.0, 1.0, 1.0, 2.0, 3.0];
    let e_tie = [true, true, false, true, true];
    let na_t = NelsonAalen::fit(&t_tie, &e_tie, None, 0.05).unwrap();
    let fh_t = FlemingHarrington::fit(&t_tie, &e_tie, None, 0.05).unwrap();
    assert_close(na_t.cumulative_hazard[0], 2.0 / 5.0, 1e-14, "NA tied t=1");
    assert_close(
        fh_t.cumulative_hazard[0],
        1.0 / 5.0 + 1.0 / 4.0,
        1e-14,
        "FH tied t=1",
    );
    assert_close(
        fh_t.variance[0],
        1.0 / 25.0 + 1.0 / 16.0,
        1e-14,
        "FH tied var t=1",
    );
    assert!(fh_t.cumulative_hazard[0] > na_t.cumulative_hazard[0]);
}

#[test]
fn weighted_logrank_all_schemes_ksample_and_stratified() {
    // Perfectly separated 2-sample log-rank: exact hand-verified expected events.
    let dur_a = [1.0, 2.0, 3.0, 4.0, 5.0];
    let ev_a = [true; 5];
    let dur_b = [6.0, 7.0, 8.0, 9.0, 10.0];
    let ev_b = [true; 5];

    let lr = logrank_test(&dur_a, &ev_a, &dur_b, &ev_b).unwrap();
    let exp_a = 5.0 / 10.0 + 4.0 / 9.0 + 3.0 / 8.0 + 2.0 / 7.0 + 1.0 / 6.0;
    assert_close(lr.observed[0], 5.0, 1e-14, "O_a");
    assert_close(lr.observed[1], 5.0, 1e-14, "O_b");
    assert_close(lr.expected[0], exp_a, 1e-13, "E_a");
    assert_close(lr.expected[1], 10.0 - exp_a, 1e-13, "E_b");
    assert!(lr.test.p_value < 0.01);

    // Fleming-Harrington G(0, 0) equals LogRank identically.
    let all_dur: Vec<f64> = dur_a.iter().chain(dur_b.iter()).copied().collect();
    let all_ev = [true; 10];
    let groups = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
    let fh00 = weighted_logrank_test(
        &all_dur,
        &all_ev,
        &groups,
        None,
        LogRankWeight::FlemingHarrington {
            rho: 0.0,
            gamma: 0.0,
        },
    )
    .unwrap();
    assert_close(
        fh00.test.statistic,
        lr.test.statistic,
        1e-13,
        "FH(0,0) == LogRank",
    );

    // All five weighting schemes execute cleanly and strongly detect separation.
    for w in [
        LogRankWeight::WilcoxonBreslow,
        LogRankWeight::TaroneWare,
        LogRankWeight::PetoPeto,
        LogRankWeight::FlemingHarrington {
            rho: 1.0,
            gamma: 0.0,
        },
        LogRankWeight::FlemingHarrington {
            rho: 0.0,
            gamma: 1.0,
        },
    ] {
        let res = weighted_logrank_test(&all_dur, &all_ev, &groups, None, w).unwrap();
        assert!(res.test.statistic > 5.0 && res.test.p_value < 0.03);
    }

    // 3-sample omnibus test (df = 2) and stratified test.
    let d3 = [
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 15.0, 18.0, 20.0, 22.0, 25.0,
    ];
    let e3 = [true; 15];
    let g3 = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2];
    let res3 = weighted_logrank_test(&d3, &e3, &g3, None, LogRankWeight::LogRank).unwrap();
    assert_eq!(res3.test.df, Some(2.0));
    assert!(res3.test.p_value < 1e-3);

    // Stratified test: within each stratum, group 1 clearly outlives group 0,
    // even though stratum 1 has much shorter times and more group-1 members.
    let mut s_dur = Vec::new();
    let mut s_ev = Vec::new();
    let mut s_grp = Vec::new();
    let mut s_str = Vec::new();
    // Stratum 0 (long baseline): 10 in group 0 around t=50, 2 in group 1 around t=90.
    for i in 0..10 {
        s_dur.push(45.0 + i as f64);
        s_ev.push(true);
        s_grp.push(0);
        s_str.push(0);
    }
    for i in 0..2 {
        s_dur.push(88.0 + i as f64);
        s_ev.push(true);
        s_grp.push(1);
        s_str.push(0);
    }
    // Stratum 1 (short baseline): 2 in group 0 around t=2, 10 in group 1 around t=10.
    for i in 0..2 {
        s_dur.push(1.5 + 0.5 * i as f64);
        s_ev.push(true);
        s_grp.push(0);
        s_str.push(1);
    }
    for i in 0..10 {
        s_dur.push(8.0 + i as f64);
        s_ev.push(true);
        s_grp.push(1);
        s_str.push(1);
    }
    let strat =
        weighted_logrank_test(&s_dur, &s_ev, &s_grp, Some(&s_str), LogRankWeight::LogRank).unwrap();
    assert_eq!(strat.n_strata, 2);
    // Group 1 has fewer events than expected within every stratum -> negative score for group 1.
    assert!(strat.weighted_score[1] < 0.0);
    assert!(strat.test.p_value < 0.01);
}

/// Brute-force Kalbfleisch-Prentice exact partial log-likelihood for small tied datasets.
fn brute_force_exact_cox_ll(x: &[f64], durations: &[f64], events: &[bool], beta: f64) -> f64 {
    let n = x.len();
    let mut times: Vec<f64> = durations
        .iter()
        .zip(events.iter())
        .filter_map(|(&t, &e)| if e { Some(t) } else { None })
        .collect();
    times.sort_by(f64::total_cmp);
    times.dedup();

    let mut ll = 0.0_f64;
    for t in times {
        let mut d_cnt = 0usize;
        let mut risk = Vec::new();
        for i in 0..n {
            if durations[i] >= t {
                risk.push(i);
            }
            if durations[i] == t && events[i] {
                ll += x[i] * beta;
                d_cnt += 1;
            }
        }
        // Enumerate all subsets of `risk` of size `d_cnt`.
        fn enum_subsets(
            risk: &[usize],
            x: &[f64],
            beta: f64,
            start: usize,
            rem: usize,
            acc: f64,
            sum_exp: &mut f64,
        ) {
            if rem == 0 {
                *sum_exp += acc.exp();
                return;
            }
            for idx in start..=(risk.len() - rem) {
                enum_subsets(
                    risk,
                    x,
                    beta,
                    idx + 1,
                    rem - 1,
                    acc + x[risk[idx]] * beta,
                    sum_exp,
                );
            }
        }
        let mut denom = 0.0_f64;
        enum_subsets(&risk, x, beta, 0, d_cnt, 0.0, &mut denom);
        ll -= denom.ln();
    }
    ll
}

#[test]
fn cox_ph_ties_breslow_efron_exact_formula_and_residuals() {
    // Small tied dataset (3-way tie at t=2, 2-way tie at t=4) verifying Exact DP vs brute-force!
    let x_vec = [0.2, 1.1, -0.5, 0.8, 1.5, -1.2, 0.4, -0.9, 1.0, -0.3];
    let durations = [1.0, 2.0, 2.0, 2.0, 2.0, 4.0, 4.0, 5.0, 6.0, 8.0];
    let events = [
        true, true, true, true, false, true, true, false, true, false,
    ];
    let x = mat_from_row_major(&x_vec, 10, 1).unwrap();

    let fit_efron =
        CoxPhModel::fit(x.as_ref(), &durations, &events, &CoxConfig::default()).unwrap();
    let fit_breslow = CoxPhModel::fit(
        x.as_ref(),
        &durations,
        &events,
        &CoxConfig::default().with_tie_method(TieMethod::Breslow),
    )
    .unwrap();
    let fit_exact = CoxPhModel::fit(
        x.as_ref(),
        &durations,
        &events,
        &CoxConfig::default().with_tie_method(TieMethod::Exact),
    )
    .unwrap();

    assert!(fit_efron.converged && fit_breslow.converged && fit_exact.converged);

    // Exact partial log-likelihood at beta_hat must match brute-force subset enumeration!
    let bf_ll = brute_force_exact_cox_ll(&x_vec, &durations, &events, fit_exact.coefficients[0]);
    assert_close(
        fit_exact.log_partial_likelihood,
        bf_ll,
        1e-11,
        "Exact Cox LL vs brute-force subsets",
    );
    // Brute-force numerical stationarity check: LL at beta_hat >= LL(beta_hat +/- 1e-4).
    let bf_plus = brute_force_exact_cox_ll(
        &x_vec,
        &durations,
        &events,
        fit_exact.coefficients[0] + 1e-4,
    );
    let bf_minus = brute_force_exact_cox_ll(
        &x_vec,
        &durations,
        &events,
        fit_exact.coefficients[0] - 1e-4,
    );
    assert!(bf_ll >= bf_plus - 1e-12 && bf_ll >= bf_minus - 1e-12);

    // Martingale and score residuals must sum to zero under both Breslow and Efron.
    for fit in [&fit_efron, &fit_breslow] {
        let sum_mart: f64 = fit.martingale_residuals.iter().sum();
        assert_close(sum_mart, 0.0, 1e-10, "sum(martingale) == 0");
        let mut sum_score = 0.0_f64;
        for i in 0..fit.n_obs {
            sum_score += fit.score_residuals[(i, 0)];
        }
        assert_close(sum_score, 0.0, 1e-8, "sum(score_residuals) == 0");
    }

    // Formula API strips `(Intercept)` and matches direct matrix API identically.
    let table = Table::new()
        .with_column("time", OwnedColumn::F64(durations.to_vec()))
        .unwrap()
        .with_column("event", OwnedColumn::Bool(events.to_vec()))
        .unwrap()
        .with_column("x0", OwnedColumn::F64(x_vec.to_vec()))
        .unwrap();
    let fit_f = CoxPhModel::fit_formula(
        "~ x0",
        &table.as_view(),
        "time",
        "event",
        &CoxConfig::default(),
    )
    .unwrap();
    assert!(fit_f.dropped_intercept);
    assert_eq!(fit_f.col_names, vec!["x0"]);
    assert_close(
        fit_f.coefficients[0],
        fit_efron.coefficients[0],
        1e-12,
        "fit_formula == fit",
    );

    // Survival prediction sanity: S(t | x) in [0, 1] and decreasing in t.
    let surv = fit_efron
        .predict_survival_function(x.as_ref(), &[0.5, 2.0, 4.0, 6.0], None)
        .unwrap();
    assert_eq!(surv.shape(), (10, 4));
    for i in 0..10 {
        for k in 0..3 {
            assert!(surv[(i, k)] >= surv[(i, k + 1)] - 1e-14);
        }
    }
    assert!(
        fit_efron
            .summary()
            .to_string()
            .contains("Cox Proportional Hazards")
    );
}

#[test]
fn cox_ph_strata_penalized_and_lin_wei_cluster_invariance() {
    let mut rng = SoRng::seed(202605);
    let n = 800usize;
    let p = 3usize;
    let true_beta = [0.85, -0.65, 0.0];

    let mut x_data = Vec::with_capacity(n * p);
    let mut durations = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut strata = Vec::with_capacity(n);

    for i in 0..n {
        let s = i % 2;
        strata.push(s);
        let x0 = rng.standard_normal();
        let x1 = rng.standard_normal();
        let x2 = rng.standard_normal();
        x_data.extend_from_slice(&[x0, x1, x2]);

        let base_rate = if s == 0 { 0.2 } else { 2.5 };
        let rate = base_rate * (true_beta[0] * x0 + true_beta[1] * x1).exp();
        let t_ev = rng.standard_exponential() / rate;
        let t_cen = rng.standard_exponential() / (0.3 * base_rate);
        if t_ev <= t_cen {
            durations.push(t_ev);
            events.push(true);
        } else {
            durations.push(t_cen);
            events.push(false);
        }
    }
    let x = mat_from_row_major(&x_data, n, p).unwrap();

    // 1. Stratified Cox recovers true slopes despite 12.5x baseline hazard shift across strata,
    //    and is strictly invariant to positive time rescaling within any stratum!
    let fit_strat = CoxPhModel::fit(
        x.as_ref(),
        &durations,
        &events,
        &CoxConfig::default().with_strata(&strata),
    )
    .unwrap();
    assert_eq!(fit_strat.baseline_hazards.len(), 2);
    assert!((fit_strat.coefficients[0] - true_beta[0]).abs() < 0.2);
    assert!((fit_strat.coefficients[1] - true_beta[1]).abs() < 0.2);
    assert!((fit_strat.coefficients[2] - true_beta[2]).abs() < 0.15);
    assert!(fit_strat.concordance > 0.65);

    let rescaled_dur: Vec<f64> = durations
        .iter()
        .zip(strata.iter())
        .map(|(&t, &s)| if s == 1 { t * 100.0 } else { t })
        .collect();
    let fit_rescaled = CoxPhModel::fit(
        x.as_ref(),
        &rescaled_dur,
        &events,
        &CoxConfig::default().with_strata(&strata),
    )
    .unwrap();
    assert_close(
        fit_rescaled.log_partial_likelihood,
        fit_strat.log_partial_likelihood,
        1e-11,
        "stratified Cox LL invariant to per-stratum time rescaling",
    );
    for j in 0..p {
        assert_close(
            fit_rescaled.coefficients[j],
            fit_strat.coefficients[j],
            1e-11,
            "stratified Cox beta invariant to per-stratum time rescaling",
        );
    }

    // 2. Ridge strictly shrinks L2 norm; Lasso zeros out pure-noise covariate x2.
    let fit_ridge = CoxPhModel::fit(
        x.as_ref(),
        &durations,
        &events,
        &CoxConfig::default()
            .with_strata(&strata)
            .with_penalizer(20.0, 0.0),
    )
    .unwrap();
    let norm_unpen: f64 = fit_strat.coefficients.iter().map(|v| v * v).sum();
    let norm_ridge: f64 = fit_ridge.coefficients.iter().map(|v| v * v).sum();
    assert!(norm_ridge < norm_unpen);

    let fit_lasso = CoxPhModel::fit(
        x.as_ref(),
        &durations,
        &events,
        &CoxConfig::default()
            .with_strata(&strata)
            .with_penalizer(30.0, 1.0),
    )
    .unwrap();
    assert_eq!(fit_lasso.coefficients[2], 0.0);

    // 3. Lin-Wei cluster invariance: duplicating every observation under the same cluster ID
    //    preserves exact Breslow beta_hat and cluster-robust SEs, while naive SEs shrink by 1/sqrt(2)!
    let fit_single = CoxPhModel::fit(
        x.as_ref(),
        &durations,
        &events,
        &CoxConfig::default()
            .with_tie_method(TieMethod::Breslow)
            .with_robust(true),
    )
    .unwrap();

    let mut x_dup_data = Vec::with_capacity(2 * n * p);
    x_dup_data.extend_from_slice(&x_data);
    x_dup_data.extend_from_slice(&x_data);
    let x_dup = mat_from_row_major(&x_dup_data, 2 * n, p).unwrap();
    let mut dur_dup = durations.clone();
    dur_dup.extend_from_slice(&durations);
    let mut ev_dup = events.clone();
    ev_dup.extend_from_slice(&events);
    let mut clusters: Vec<usize> = (0..n).collect();
    clusters.extend(0..n);

    let fit_cl = CoxPhModel::fit(
        x_dup.as_ref(),
        &dur_dup,
        &ev_dup,
        &CoxConfig::default()
            .with_tie_method(TieMethod::Breslow)
            .with_clusters(&clusters),
    )
    .unwrap();

    for j in 0..p {
        assert_close(
            fit_cl.coefficients[j],
            fit_single.coefficients[j],
            1e-9,
            "duplicated Breslow beta",
        );
        assert_close(
            fit_cl.std_errors[j],
            fit_single.std_errors[j],
            1e-8,
            "cluster-robust SE invariance under duplication",
        );
        let naive_ratio = fit_single.naive_vcov[(j, j)] / fit_cl.naive_vcov[(j, j)];
        assert_close(naive_ratio, 2.0, 1e-8, "naive var halves under duplication");
    }
}

#[test]
fn cox_zph_proportional_vs_nonproportional_hazards() {
    let mut rng = SoRng::seed(9001);

    // Case A: True Proportional Hazards -> cox_zph should NOT reject.
    let n_ph = 400usize;
    let mut x_ph_data = Vec::with_capacity(n_ph);
    let mut t_ph = Vec::with_capacity(n_ph);
    let mut e_ph = Vec::with_capacity(n_ph);
    for _ in 0..n_ph {
        let x0 = rng.standard_normal();
        x_ph_data.push(x0);
        let rate = (0.7 * x0).exp();
        let t_ev = rng.standard_exponential() / rate;
        let t_cen = rng.standard_exponential() / 0.25;
        if t_ev <= t_cen {
            t_ph.push(t_ev);
            e_ph.push(true);
        } else {
            t_ph.push(t_cen);
            e_ph.push(false);
        }
    }
    let x_ph = mat_from_row_major(&x_ph_data, n_ph, 1).unwrap();
    let fit_ph = CoxPhModel::fit(x_ph.as_ref(), &t_ph, &e_ph, &CoxConfig::default()).unwrap();
    let zph_ph = cox_zph_test(&fit_ph, ZphTransform::KaplanMeier).unwrap();
    assert!(
        zph_ph.global_test.p_value > 0.05,
        "true PH falsely rejected: p={}",
        zph_ph.global_test.p_value
    );

    // Case B: Strongly crossing hazards (high early hazard for x=1, low late hazard for x=1).
    let n_np = 500usize;
    let mut x_np_data = Vec::with_capacity(n_np);
    let mut t_np = Vec::with_capacity(n_np);
    let mut e_np = Vec::with_capacity(n_np);
    for i in 0..n_np {
        let treated = if i % 2 == 0 { 1.0 } else { 0.0 };
        x_np_data.push(treated);
        let u = rng.standard_exponential();
        let t = if treated == 0.0 {
            u // constant hazard = 1.0
        } else {
            // h(t) = 4.0 on [0, 0.3], then h(t) = 0.25 on (0.3, inf)
            if u <= 4.0 * 0.3 {
                u / 4.0
            } else {
                0.3 + (u - 1.2) / 0.25
            }
        };
        t_np.push(t);
        e_np.push(true);
    }
    let x_np = mat_from_row_major(&x_np_data, n_np, 1).unwrap();
    let fit_np = CoxPhModel::fit(x_np.as_ref(), &t_np, &e_np, &CoxConfig::default()).unwrap();
    for tf in [
        ZphTransform::KaplanMeier,
        ZphTransform::Rank,
        ZphTransform::Identity,
        ZphTransform::Log,
    ] {
        let zph = fit_np.cox_zph_test(tf).unwrap();
        assert!(
            zph.global_test.p_value < 1e-4,
            "crossing hazards missed under {tf:?}: p={}",
            zph.global_test.p_value
        );
        assert!(zph.covariates[0].rho < 0.0);
    }
}

#[test]
fn cox_time_varying_andersen_gill_equivalence_and_recovery() {
    // 1. Exact equivalence with CoxPhModel when start == 0, AND exact invariance under
    //    splitting each subject's follow-up into two sub-intervals sharing the same subject ID!
    let x_vec = [
        0.5, -0.3, 1.2, 0.4, -0.8, 1.1, 0.1, -1.5, 0.9, 0.2, -0.4, 0.8, 1.3, -0.7, -1.1, 0.6,
    ];
    let durations = [1.0, 2.0, 2.0, 3.5, 4.0, 5.0, 5.0, 7.0];
    let events = [true, true, true, false, true, true, false, true];
    let x = mat_from_row_major(&x_vec, 8, 2).unwrap();

    for tie in [TieMethod::Efron, TieMethod::Breslow, TieMethod::Exact] {
        let cfg = CoxConfig::default().with_tie_method(tie).with_robust(true);
        let fit_ph = CoxPhModel::fit(x.as_ref(), &durations, &events, &cfg).unwrap();
        let starts = vec![0.0; 8];
        let ids: Vec<usize> = (0..8).collect();
        let fit_ag =
            CoxTimeVarying::fit(x.as_ref(), &starts, &durations, &events, Some(&ids), &cfg)
                .unwrap();

        assert_close(
            fit_ag.log_partial_likelihood,
            fit_ph.log_partial_likelihood,
            1e-11,
            "AG == CoxPH LL",
        );
        for j in 0..2 {
            assert_close(
                fit_ag.coefficients[j],
                fit_ph.coefficients[j],
                1e-10,
                "AG == CoxPH beta",
            );
            assert_close(
                fit_ag.std_errors[j],
                fit_ph.std_errors[j],
                1e-9,
                "AG == CoxPH robust SE",
            );
        }
    }

    // Split each subject i into (0, T_i/2] (censored) and (T_i/2, T_i] (events[i]) with same id!
    let mut x_split = Vec::with_capacity(32);
    let mut st_split = Vec::with_capacity(16);
    let mut sp_split = Vec::with_capacity(16);
    let mut ev_split = Vec::with_capacity(16);
    let mut id_split = Vec::with_capacity(16);
    for i in 0..8 {
        let mid = 0.5 * durations[i];
        x_split.extend_from_slice(&[x[(i, 0)], x[(i, 1)]]);
        st_split.push(0.0);
        sp_split.push(mid);
        ev_split.push(false);
        id_split.push(i);

        x_split.extend_from_slice(&[x[(i, 0)], x[(i, 1)]]);
        st_split.push(mid);
        sp_split.push(durations[i]);
        ev_split.push(events[i]);
        id_split.push(i);
    }
    let xs = mat_from_row_major(&x_split, 16, 2).unwrap();
    let cfg_efron = CoxConfig::default().with_robust(true);
    let fit_base = CoxPhModel::fit(x.as_ref(), &durations, &events, &cfg_efron).unwrap();
    let fit_split = CoxTimeVarying::fit(
        xs.as_ref(),
        &st_split,
        &sp_split,
        &ev_split,
        Some(&id_split),
        &cfg_efron,
    )
    .unwrap();
    assert_eq!(fit_split.n_subjects, 8);
    assert_close(
        fit_split.log_partial_likelihood,
        fit_base.log_partial_likelihood,
        1e-11,
        "split-interval LL invariance",
    );
    for j in 0..2 {
        assert_close(
            fit_split.coefficients[j],
            fit_base.coefficients[j],
            1e-10,
            "split-interval beta invariance",
        );
        assert_close(
            fit_split.std_errors[j],
            fit_base.std_errors[j],
            1e-9,
            "split-interval cluster SE invariance",
        );
    }

    // 2. Time-varying treatment switch recovery: h(t) = exp(1.0 * Z(t)), Z switches 0 -> 1 at t_sw.
    let mut rng = SoRng::seed(7777);
    let n_subj = 350usize;
    let true_beta = 1.0_f64;
    let mut tv_x = Vec::new();
    let mut tv_start = Vec::new();
    let mut tv_stop = Vec::new();
    let mut tv_ev = Vec::new();
    let mut tv_id = Vec::new();

    for id in 0..n_subj {
        let t_sw = rng.uniform(0.3, 1.5).unwrap();
        let u = rng.standard_exponential();
        if u <= t_sw {
            // Event occurs before treatment switch (Z = 0).
            tv_x.push(0.0);
            tv_start.push(0.0);
            tv_stop.push(u);
            tv_ev.push(true);
            tv_id.push(id);
        } else {
            // Survives past t_sw with Z = 0, then experiences rate exp(true_beta) with Z = 1.
            let t_after = t_sw + (u - t_sw) / true_beta.exp();
            tv_x.push(0.0);
            tv_start.push(0.0);
            tv_stop.push(t_sw);
            tv_ev.push(false);
            tv_id.push(id);

            let c_time = t_sw + rng.standard_exponential() / 0.5;
            tv_x.push(1.0);
            tv_start.push(t_sw);
            if t_after <= c_time {
                tv_stop.push(t_after);
                tv_ev.push(true);
            } else {
                tv_stop.push(c_time);
                tv_ev.push(false);
            }
            tv_id.push(id);
        }
    }
    let x_tv = mat_from_row_major(&tv_x, tv_start.len(), 1).unwrap();
    let fit_tv = CoxTimeVarying::fit(
        x_tv.as_ref(),
        &tv_start,
        &tv_stop,
        &tv_ev,
        Some(&tv_id),
        &CoxConfig::default(),
    )
    .unwrap();
    assert!(
        (fit_tv.coefficients[0] - true_beta).abs() < 0.25,
        "time-varying beta={} vs true={true_beta}",
        fit_tv.coefficients[0]
    );
}

#[test]
fn aft_all_six_families_interval_censoring_and_royston_parmar_equivalences() {
    let mut rng = SoRng::seed(4242);
    let n = 600usize;
    let x_vec: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x = mat_from_row_major(&x_vec, n, 1).unwrap();
    let cfg = AftConfig::default();

    // 1. Weibull AFT: ln T = 1.8 + 0.6 * x + 0.5 * ev_min
    let mut t_w = Vec::with_capacity(n);
    let mut e_w = Vec::with_capacity(n);
    for &xi in &x_vec {
        let eps = rng.standard_exponential().ln();
        let t = (1.8 + 0.6 * xi + 0.5 * eps).exp();
        let c = (2.6 + rng.standard_exponential().ln()).exp();
        if t <= c {
            t_w.push(t);
            e_w.push(true);
        } else {
            t_w.push(c);
            e_w.push(false);
        }
    }
    let fit_w = AftModel::fit(x.as_ref(), &t_w, &e_w, AftFamily::Weibull, &cfg).unwrap();
    assert!(fit_w.converged);
    assert!((fit_w.intercept.unwrap() - 1.8).abs() < 0.15);
    assert!((fit_w.coefficients[0] - 0.6).abs() < 0.12);
    assert!((fit_w.scale - 0.5).abs() < 0.10);
    // Median satisfies S(median | x) == 0.5.
    let x_probe = mat_from_row_major(&[0.0, 1.0], 2, 1).unwrap();
    let meds_w = fit_w.predict_median(x_probe.as_ref()).unwrap();
    let s_med = fit_w
        .predict_survival_function(x_probe.as_ref(), &[meds_w[0]])
        .unwrap();
    assert_close(s_med[(0, 0)], 0.5, 1e-12, "Weibull S(median) == 0.5");
    assert!(fit_w.predict_expectation(x_probe.as_ref()).unwrap()[0].is_some());

    // Exact mathematical equivalence: RoystonParmar(df=1, Hazard) == Weibull AFT!
    let rp_haz1 = RoystonParmarModel::fit(
        x.as_ref(),
        &t_w,
        &e_w,
        1,
        RoystonParmarScale::Hazard,
        &RoystonParmarConfig::default(),
    )
    .unwrap();
    assert_close(
        rp_haz1.log_likelihood,
        fit_w.log_likelihood,
        1e-6,
        "RP(df=1, Hazard) LL == Weibull AFT LL",
    );
    assert_close(
        rp_haz1.coefficients[0],
        -fit_w.coefficients[0] / fit_w.scale,
        1e-4,
        "RP(df=1, Hazard) beta == -beta_W / sigma_W",
    );
    let s_rp = rp_haz1
        .predict_survival_function(x_probe.as_ref(), &[2.0, 6.0])
        .unwrap();
    let s_wb = fit_w
        .predict_survival_function(x_probe.as_ref(), &[2.0, 6.0])
        .unwrap();
    for i in 0..2 {
        for k in 0..2 {
            assert_close(s_rp[(i, k)], s_wb[(i, k)], 1e-4, "RP Hazard S == Weibull S");
        }
    }

    // 2. Exponential AFT & exact equivalence with PiecewiseExponential { knots: vec![] }.
    let mut t_e = Vec::with_capacity(n);
    let mut e_e = Vec::with_capacity(n);
    for &xi in &x_vec {
        let rate = (-(1.2 - 0.5 * xi)).exp();
        let t = rng.standard_exponential() / rate;
        let c = rng.standard_exponential() / 0.12;
        if t <= c {
            t_e.push(t);
            e_e.push(true);
        } else {
            t_e.push(c);
            e_e.push(false);
        }
    }
    let fit_exp = AftModel::fit(x.as_ref(), &t_e, &e_e, AftFamily::Exponential, &cfg).unwrap();
    let fit_pwe0 = AftModel::fit(
        x.as_ref(),
        &t_e,
        &e_e,
        AftFamily::PiecewiseExponential { knots: Vec::new() },
        &cfg,
    )
    .unwrap();
    assert!((fit_exp.intercept.unwrap() - 1.2).abs() < 0.18);
    assert!((fit_exp.coefficients[0] - (-0.5)).abs() < 0.15);
    assert_close(
        fit_exp.log_likelihood,
        fit_pwe0.log_likelihood,
        1e-8,
        "Exponential == PiecewiseExp(no knots) LL",
    );
    assert_close(
        fit_exp.coefficients[0],
        fit_pwe0.coefficients[0],
        1e-6,
        "Exponential == PiecewiseExp(no knots) beta",
    );

    // 3. LogNormal AFT & exact equivalence with RoystonParmar(df=1, Normal)!
    let mut t_ln = Vec::with_capacity(n);
    let mut e_ln = Vec::with_capacity(n);
    for &xi in &x_vec {
        let t = (1.5 + 0.7 * xi + 0.6 * rng.standard_normal()).exp();
        let c = (2.8 + 0.5 * rng.standard_normal()).exp();
        if t <= c {
            t_ln.push(t);
            e_ln.push(true);
        } else {
            t_ln.push(c);
            e_ln.push(false);
        }
    }
    let fit_ln = AftModel::fit(x.as_ref(), &t_ln, &e_ln, AftFamily::LogNormal, &cfg).unwrap();
    assert!((fit_ln.intercept.unwrap() - 1.5).abs() < 0.15);
    assert!((fit_ln.coefficients[0] - 0.7).abs() < 0.12);
    assert!((fit_ln.scale - 0.6).abs() < 0.10);

    let rp_norm1 = RoystonParmarModel::fit(
        x.as_ref(),
        &t_ln,
        &e_ln,
        1,
        RoystonParmarScale::Normal,
        &RoystonParmarConfig::default(),
    )
    .unwrap();
    assert_close(
        rp_norm1.log_likelihood,
        fit_ln.log_likelihood,
        1e-6,
        "RP(df=1, Normal) LL == LogNormal AFT LL",
    );
    assert_close(
        rp_norm1.coefficients[0],
        -fit_ln.coefficients[0] / fit_ln.scale,
        1e-4,
        "RP(df=1, Normal) beta == -beta_LN / sigma_LN",
    );

    // 4. LogLogistic AFT & exact equivalence with RoystonParmar(df=1, Odds)!
    let mut t_ll = Vec::with_capacity(n);
    let mut e_ll = Vec::with_capacity(n);
    for &xi in &x_vec {
        let u = rng.uniform(1e-6, 1.0 - 1e-6).unwrap();
        let eps = (u / (1.0 - u)).ln();
        let t = (1.4 - 0.65 * xi + 0.4 * eps).exp();
        let c = 25.0;
        if t <= c {
            t_ll.push(t);
            e_ll.push(true);
        } else {
            t_ll.push(c);
            e_ll.push(false);
        }
    }
    let fit_ll = AftModel::fit(x.as_ref(), &t_ll, &e_ll, AftFamily::LogLogistic, &cfg).unwrap();
    assert!((fit_ll.intercept.unwrap() - 1.4).abs() < 0.15);
    assert!((fit_ll.coefficients[0] - (-0.65)).abs() < 0.12);
    assert!((fit_ll.scale - 0.4).abs() < 0.10);

    let rp_odds1 = RoystonParmarModel::fit(
        x.as_ref(),
        &t_ll,
        &e_ll,
        1,
        RoystonParmarScale::Odds,
        &RoystonParmarConfig::default(),
    )
    .unwrap();
    assert_close(
        rp_odds1.log_likelihood,
        fit_ll.log_likelihood,
        1e-6,
        "RP(df=1, Odds) LL == LogLogistic AFT LL",
    );
    assert_close(
        rp_odds1.coefficients[0],
        -fit_ll.coefficients[0] / fit_ll.scale,
        1e-4,
        "RP(df=1, Odds) beta == -beta_LL / sigma_LL",
    );

    // 5. GeneralizedGamma (Prentice 1974) nests both Weibull (q=1) and LogNormal (q=0)!
    let fit_gg_w =
        AftModel::fit(x.as_ref(), &t_w, &e_w, AftFamily::GeneralizedGamma, &cfg).unwrap();
    assert!(fit_gg_w.log_likelihood >= fit_w.log_likelihood - 1e-4);
    assert!((fit_gg_w.shape.unwrap() - 1.0).abs() < 0.35);

    let fit_gg_ln =
        AftModel::fit(x.as_ref(), &t_ln, &e_ln, AftFamily::GeneralizedGamma, &cfg).unwrap();
    assert!(fit_gg_ln.log_likelihood >= fit_ln.log_likelihood - 1e-4);
    assert!(fit_gg_ln.shape.unwrap().abs() < 0.35);

    // Verify GeneralizedGamma median matches S(median) == 0.5.
    let gg_meds = fit_gg_w.predict_median(x_probe.as_ref()).unwrap();
    let gg_s = fit_gg_w
        .predict_survival_function(x_probe.as_ref(), &[gg_meds[0]])
        .unwrap();
    assert_close(gg_s[(0, 0)], 0.5, 1e-6, "GenGamma S(median) == 0.5");

    // 6. PiecewiseExponential with knots [1.5, 4.0] recovering increasing step hazards.
    let knots = vec![1.5, 4.0];
    let true_haz = [0.15, 0.5, 1.2];
    let mut t_pw = Vec::with_capacity(n);
    let mut e_pw = Vec::with_capacity(n);
    for &xi in &x_vec {
        let mult = (-0.5 * xi).exp();
        let u = rng.standard_exponential();
        let cap0 = true_haz[0] * mult * 1.5;
        let cap1 = true_haz[1] * mult * 2.5;
        let t = if u <= cap0 {
            u / (true_haz[0] * mult)
        } else if u <= cap0 + cap1 {
            1.5 + (u - cap0) / (true_haz[1] * mult)
        } else {
            4.0 + (u - cap0 - cap1) / (true_haz[2] * mult)
        };
        if t <= 10.0 {
            t_pw.push(t);
            e_pw.push(true);
        } else {
            t_pw.push(10.0);
            e_pw.push(false);
        }
    }
    let fit_pw = AftModel::fit(
        x.as_ref(),
        &t_pw,
        &e_pw,
        AftFamily::PiecewiseExponential { knots },
        &cfg,
    )
    .unwrap();
    let est_haz: Vec<f64> = fit_pw
        .piecewise_log_hazards
        .as_ref()
        .unwrap()
        .iter()
        .map(|&a| a.exp())
        .collect();
    assert!(est_haz[0] < est_haz[1] && est_haz[1] < est_haz[2]);
    assert!((fit_pw.coefficients[0] - 0.5).abs() < 0.15);
    let pw_med = fit_pw.predict_median(x_probe.as_ref()).unwrap();
    let pw_s = fit_pw
        .predict_survival_function(x_probe.as_ref(), &[pw_med[0]])
        .unwrap();
    assert_close(pw_s[(0, 0)], 0.5, 1e-12, "PiecewiseExp S(median) == 0.5");

    // 7. Royston-Parmar df=3 flexible spline fit on Hazard scale + positive hazard predictions.
    let rp_flex = RoystonParmarModel::fit(
        x.as_ref(),
        &t_pw,
        &e_pw,
        3,
        RoystonParmarScale::Hazard,
        &RoystonParmarConfig::default(),
    )
    .unwrap();
    let rp_haz = rp_flex
        .predict_hazard_function(x_probe.as_ref(), &[0.8, 2.5, 5.5])
        .unwrap();
    for k in 0..3 {
        assert!(rp_haz[(0, k)] > 0.0 && rp_haz[(0, k)].is_finite());
    }
    assert!(rp_haz[(0, 2)] > rp_haz[(0, 0)]);

    // 8. Interval + Left + Right + Exact censoring via AftModel::fit_interval.
    let mut lo = Vec::with_capacity(n);
    let mut hi = Vec::with_capacity(n);
    for (i, &xi) in x_vec.iter().enumerate() {
        let t = (1.6 + 0.55 * xi + 0.5 * rng.standard_normal()).exp();
        match i % 4 {
            0 => {
                // Exact
                lo.push(t);
                hi.push(t);
            }
            1 => {
                // Interval censored in [0.75 t, 1.35 t]
                lo.push(0.75 * t);
                hi.push(1.35 * t);
            }
            2 => {
                // Right censored at min(t, 6.0)
                if t > 6.0 {
                    lo.push(6.0);
                    hi.push(f64::INFINITY);
                } else {
                    lo.push(t);
                    hi.push(t);
                }
            }
            _ => {
                // Left censored if t < 2.0
                if t < 2.0 {
                    lo.push(0.0);
                    hi.push(2.0);
                } else {
                    lo.push(t);
                    hi.push(t);
                }
            }
        }
    }
    let fit_ic = AftModel::fit_interval(x.as_ref(), &lo, &hi, AftFamily::LogNormal, &cfg).unwrap();
    assert!((fit_ic.intercept.unwrap() - 1.6).abs() < 0.15);
    assert!((fit_ic.coefficients[0] - 0.55).abs() < 0.12);
    assert!((fit_ic.scale - 0.5).abs() < 0.10);
    assert!(fit_ic.summary().to_string().contains("Parametric AFT"));
}

#[test]
fn competing_risks_aalen_johansen_and_fine_gray() {
    // 1. Aalen-Johansen CIF partition identity: sum_{k} F_k(t) == 1 - S_KM(t) everywhere!
    let durations = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0];
    let event_types = [1, 2, 0, 1, 3, 2, 0, 1, 2, 3, 0];

    let aj1 = AalenJohansen::fit(&durations, &event_types, 1, 0.05).unwrap();
    let aj2 = AalenJohansen::fit(&durations, &event_types, 2, 0.05).unwrap();
    let aj3 = AalenJohansen::fit(&durations, &event_types, 3, 0.05).unwrap();
    let any_ev: Vec<bool> = event_types.iter().map(|&e| e != 0).collect();
    let km_all = KaplanMeier::fit(&durations, &any_ev, None, 0.05).unwrap();

    for j in 0..aj1.timeline.len() {
        let sum_cif = aj1.cif[j] + aj2.cif[j] + aj3.cif[j];
        assert_close(
            sum_cif,
            1.0 - km_all.survival[j],
            1e-13,
            "sum(CIF) == 1 - S_KM",
        );
        assert!(aj1.ci_lower[j] <= aj1.cif[j] + 1e-14 && aj1.cif[j] <= aj1.ci_upper[j] + 1e-14);
    }

    // 2. Single-cause Aalen-Johansen matches Kaplan-Meier Greenwood variance & log-log CI identically!
    let single_types: Vec<usize> = any_ev.iter().map(|&e| usize::from(e)).collect();
    let aj_single = AalenJohansen::fit(&durations, &single_types, 1, 0.05).unwrap();
    for j in 0..aj_single.timeline.len() {
        assert_close(
            aj_single.cif[j],
            1.0 - km_all.survival[j],
            1e-13,
            "single-cause AJ == 1 - KM",
        );
        assert_close(
            aj_single.variance[j],
            km_all.variance[j],
            1e-13,
            "single-cause AJ var == Greenwood",
        );
        assert_close(
            aj_single.ci_lower[j],
            1.0 - km_all.ci_upper[j],
            1e-12,
            "single-cause AJ CI lower",
        );
        assert_close(
            aj_single.ci_upper[j],
            1.0 - km_all.ci_lower[j],
            1e-12,
            "single-cause AJ CI upper",
        );
    }

    // 3. Fine-Gray with zero competing events == Breslow CoxPH with Lin-Wei robust SEs!
    let x_small = mat_from_row_major(
        &[0.4, -0.2, 1.1, 0.3, -0.7, 0.8, 0.2, -1.0, 0.5, -0.5, 1.4],
        11,
        1,
    )
    .unwrap();
    let fg_single = FineGrayModel::fit(
        x_small.as_ref(),
        &durations,
        &single_types,
        1,
        &FineGrayConfig::default(),
    )
    .unwrap();
    let cox_breslow = CoxPhModel::fit(
        x_small.as_ref(),
        &durations,
        &any_ev,
        &CoxConfig::default()
            .with_tie_method(TieMethod::Breslow)
            .with_robust(true),
    )
    .unwrap();
    assert_close(
        fg_single.coefficients[0],
        cox_breslow.coefficients[0],
        1e-10,
        "FineGray (no competing) == Breslow Cox beta",
    );
    assert_close(
        fg_single.log_partial_likelihood,
        cox_breslow.log_partial_likelihood,
        1e-10,
        "FineGray (no competing) == Breslow Cox LL",
    );
    assert_close(
        fg_single.std_errors[0],
        cox_breslow.std_errors[0],
        1e-9,
        "FineGray (no competing) == Lin-Wei robust SE",
    );

    // 4. Fine & Gray (1999) Section 5 true proportional subdistribution hazard simulation!
    //    F_1(t | x) = 1 - [1 - p * (1 - exp(-t))]^{exp(x * beta)} with p = 0.4, beta = 0.75.
    let mut rng = SoRng::seed(1999);
    let n_fg = 700usize;
    let p_base = 0.4_f64;
    let true_beta = 0.75_f64;
    let mut x_fg_vec = Vec::with_capacity(n_fg);
    let mut d_fg = Vec::with_capacity(n_fg);
    let mut e_fg = Vec::with_capacity(n_fg);

    for _ in 0..n_fg {
        let xi = rng.standard_normal();
        x_fg_vec.push(xi);
        let mult = (true_beta * xi).exp();
        let prob_cause1 = 1.0 - (1.0 - p_base).powf(mult);
        let u_cause = rng.next_f64();
        let (t_event, cause) = if u_cause < prob_cause1 {
            // Conditional CDF of T given cause 1: F(t|e=1, x) = F_1(t|x) / prob_cause1.
            let u = rng.uniform(1e-6, 1.0 - 1e-6).unwrap();
            let target = u * prob_cause1;
            let one_minus_f0 = (1.0 - target).powf(1.0 / mult);
            let f0 = ((1.0 - one_minus_f0) / p_base).clamp(1e-12, 1.0 - 1e-12);
            let t1 = -(-f0).ln_1p();
            (t1, 1usize)
        } else {
            let t2 = rng.standard_exponential();
            (t2, 2usize)
        };
        let t_cen = rng.uniform(0.5, 4.0).unwrap();
        if t_event <= t_cen {
            d_fg.push(t_event);
            e_fg.push(cause);
        } else {
            d_fg.push(t_cen);
            e_fg.push(0usize);
        }
    }

    let x_fg = mat_from_row_major(&x_fg_vec, n_fg, 1).unwrap();
    let fg_fit =
        FineGrayModel::fit(x_fg.as_ref(), &d_fg, &e_fg, 1, &FineGrayConfig::default()).unwrap();
    assert!(fg_fit.converged);
    assert!(
        (fg_fit.coefficients[0] - true_beta).abs() < 0.2,
        "FineGray beta={} vs true={true_beta}",
        fg_fit.coefficients[0]
    );
    let x_test = mat_from_row_major(&[-1.0, 0.0, 1.0], 3, 1).unwrap();
    let cif_pred = fg_fit
        .predict_cif(x_test.as_ref(), &[0.5, 1.0, 2.0])
        .unwrap();
    // Higher covariate x -> strictly higher CIF at every horizon; CIF increases over time!
    for k in 0..3 {
        assert!(cif_pred[(2, k)] > cif_pred[(1, k)] && cif_pred[(1, k)] > cif_pred[(0, k)]);
    }
    for i in 0..3 {
        assert!(cif_pred[(i, 0)] <= cif_pred[(i, 1)] && cif_pred[(i, 1)] <= cif_pred[(i, 2)]);
    }
    assert!(fg_fit.summary().to_string().contains("Fine-Gray"));
}

#[test]
fn metrics_harrell_uno_brier_ibs_and_td_auc() {
    // 1. Exact O(n log n) Fenwick Harrell's C-index vs O(n^2) brute-force with heavy ties!
    let mut rng = SoRng::seed(31415);
    let n = 120usize;
    let durations: Vec<f64> = (0..n).map(|_| ((rng.next_u64() % 15) + 1) as f64).collect();
    let events: Vec<bool> = (0..n).map(|_| !rng.next_u64().is_multiple_of(3)).collect();
    let scores: Vec<f64> = (0..n).map(|_| (rng.next_u64() % 10) as f64).collect();

    let fast = concordance_index_details(&durations, &events, &scores).unwrap();

    // O(n^2) brute-force reference matching lifelines / R survival::concordance tie rules.
    let mut bf_conc = 0u64;
    let mut bf_disc = 0u64;
    let mut bf_tied = 0u64;
    let mut bf_comp = 0u64;
    for i in 0..n {
        if !events[i] {
            continue;
        }
        for j in 0..n {
            if i == j {
                continue;
            }
            let comparable =
                durations[i] < durations[j] || (durations[i] == durations[j] && !events[j]);
            if comparable {
                bf_comp += 1;
                if scores[i] < scores[j] {
                    bf_conc += 1;
                } else if scores[i] > scores[j] {
                    bf_disc += 1;
                } else {
                    bf_tied += 1;
                }
            }
        }
    }
    assert_eq!(fast.comparable, bf_comp);
    assert_eq!(fast.concordant, bf_conc);
    assert_eq!(fast.discordant, bf_disc);
    assert_eq!(fast.tied_risk, bf_tied);
    assert_close(
        fast.c_index,
        concordance_index(&durations, &events, &scores).unwrap(),
        1e-15,
        "c_index wrapper",
    );

    // 2. Uncensored Uno's C-index equals Harrell's C-index identically!
    let unc_ev = vec![true; n];
    let neg_scores: Vec<f64> = scores.iter().map(|&s| -s).collect();
    let harrell_unc = concordance_index(&durations, &unc_ev, &scores).unwrap();
    let uno_unc = uno_c_index(&durations, &unc_ev, &durations, &unc_ev, &neg_scores, None).unwrap();
    assert_close(uno_unc, harrell_unc, 1e-13, "uncensored Uno == Harrell");

    // Censored Uno's C-index lies in [0, 1] and rewards true risk ordering.
    let true_risk: Vec<f64> = durations.iter().map(|&t| -t).collect();
    let uno_perfect = uno_c_index(
        &durations,
        &events,
        &durations,
        &events,
        &true_risk,
        Some(14.0),
    )
    .unwrap();
    assert_close(uno_perfect, 1.0, 1e-13, "perfect Uno C-index == 1");

    // 3. IPCW Brier score & Integrated Brier Score.
    let t_b = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let e_b = [true; 6];
    let s_perfect = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let s_half = [0.5; 6];
    assert_close(
        ipcw_brier_score(&t_b, &e_b, &t_b, &e_b, &s_perfect, 3.0).unwrap(),
        0.0,
        1e-14,
        "perfect Brier == 0",
    );
    assert_close(
        ipcw_brier_score(&t_b, &e_b, &t_b, &e_b, &s_half, 3.0).unwrap(),
        0.25,
        1e-14,
        "constant 0.5 Brier == 0.25",
    );

    // Hand-checked censored IPCW Brier score at t = 3.0.
    let tc = [1.0, 2.0, 3.0, 4.0, 5.0];
    let ec = [true, false, true, true, true];
    // Censoring KM G: censor event at t=2 (n_at_risk=4, d_c=1) => G(t)=1 for t<2, G(t)=0.75 for t>=2.
    // G(1^-) = 1.0, G(3^-) = 0.75, G(3) = 0.75.
    let sp = [0.2, 0.4, 0.3, 0.8, 0.9];
    let bs_got = ipcw_brier_score(&tc, &ec, &tc, &ec, &sp, 3.0).unwrap();
    let bs_exp = (0.2_f64.powi(2) / 1.0
        + 0.3_f64.powi(2) / 0.75
        + 0.2_f64.powi(2) / 0.75
        + 0.1_f64.powi(2) / 0.75)
        / 5.0;
    assert_close(bs_got, bs_exp, 1e-13, "hand-checked IPCW Brier");

    let s_mat = Mat::from_fn(5, 2, |_, _| 0.5);
    let ibs = integrated_brier_score(&tc, &ec, &tc, &ec, s_mat.as_ref(), &[1.5, 3.5]).unwrap();
    let bs1 = ipcw_brier_score(&tc, &ec, &tc, &ec, &[0.5; 5], 1.5).unwrap();
    let bs2 = ipcw_brier_score(&tc, &ec, &tc, &ec, &[0.5; 5], 3.5).unwrap();
    assert_close(ibs, 0.5 * (bs1 + bs2), 1e-13, "IBS 2-point trapezoid");

    // 4. Time-dependent ROC-AUC at horizon t = 3.0.
    let risk_good = [10.0, 5.0, 8.0, 2.0, 1.0];
    let risk_const = [3.0; 5];
    assert_close(
        time_dependent_auc(&tc, &ec, &tc, &ec, &risk_good, 3.0).unwrap(),
        1.0,
        1e-14,
        "perfect time-dependent AUC",
    );
    assert_close(
        time_dependent_auc(&tc, &ec, &tc, &ec, &risk_const, 3.0).unwrap(),
        0.5,
        1e-14,
        "constant risk time-dependent AUC",
    );

    // Typed error handling on invalid inputs.
    assert!(matches!(
        KaplanMeier::fit(&[-1.0, 2.0], &[true, true], None, 0.05),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        AalenJohansen::fit(&[1.0, 2.0], &[1, 2], 0, 0.05),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn metrics_signed_zero_scores_canonicalized() {
    // Regression test: mixing IEEE-754 -0.0 and +0.0 when +0.0 is the maximum score
    // must not panic in FenwickTree indexing and must match all-+0.0 identically.
    let dur3 = [1.0, 2.0, 3.0];
    let ev3 = [true, true, true];
    let risk_signed = [-0.0, 0.0, -1.0];
    let risk_pos = [0.0, 0.0, -1.0];

    let uno_signed = uno_c_index(&dur3, &ev3, &dur3, &ev3, &risk_signed, None).unwrap();
    let uno_pos = uno_c_index(&dur3, &ev3, &dur3, &ev3, &risk_pos, None).unwrap();
    assert_eq!(uno_signed, uno_pos);
    assert_close(uno_signed, 5.0 / 6.0, 1e-15, "Uno C-index signed zero");

    let det_signed_max = concordance_index_details(&dur3, &ev3, &risk_signed).unwrap();
    let det_pos_max = concordance_index_details(&dur3, &ev3, &risk_pos).unwrap();
    assert_eq!(det_signed_max, det_pos_max);

    // Regression test: mixing -0.0 and +0.0 with positive scores above zero must not
    // misassign +0.0 to the next positive rank (silent C-index corruption).
    let dur5 = [1.0, 2.0, 3.0, 4.0, 5.0];
    let ev5 = [true, true, false, true, true];
    let scores_signed = [-1.0, -0.0, 0.0, 0.0, 1.0];
    let scores_pos = [-1.0, 0.0, 0.0, 0.0, 1.0];

    let det_signed = concordance_index_details(&dur5, &ev5, &scores_signed).unwrap();
    let det_pos = concordance_index_details(&dur5, &ev5, &scores_pos).unwrap();
    assert_eq!(det_signed.concordant, det_pos.concordant);
    assert_eq!(det_signed.discordant, det_pos.discordant);
    assert_eq!(det_signed.tied_risk, det_pos.tied_risk);
    assert_eq!(det_signed.comparable, det_pos.comparable);
    assert_eq!(det_signed.c_index, det_pos.c_index);

    // Regression test: time_dependent_auc must treat -0.0 and +0.0 as tied risk scores.
    let dur4 = [1.0, 2.0, 4.0, 5.0];
    let ev4 = [true, true, true, true];
    let auc_signed =
        time_dependent_auc(&dur4, &ev4, &dur4, &ev4, &[-0.0, -0.0, 0.0, 0.0], 3.0).unwrap();
    let auc_pos = time_dependent_auc(&dur4, &ev4, &dur4, &ev4, &[0.0, 0.0, 0.0, 0.0], 3.0).unwrap();
    assert_eq!(auc_signed, auc_pos);
    assert_close(auc_signed, 0.5, 1e-15, "time_dependent_auc signed zero");
}

#[test]
fn survival_row_major_col_major_parity() -> so_core::SoResult<()> {
    use so_linalg::{mat_ref_row_major, mat_to_row_major};

    let mut rng = SoRng::seed(202612);
    let n = 80usize;
    let p = 3usize;
    let x_cm = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let x_rm_buf = mat_to_row_major(x_cm.as_ref());
    let x_rm = mat_ref_row_major(&x_rm_buf, n, p)?;

    let x_probe_cm = Mat::from_fn(4, p, |i, j| ((i as f64) - 1.5) * 0.4 + 0.2 * (j as f64));
    let x_probe_rm_buf = mat_to_row_major(x_probe_cm.as_ref());
    let x_probe_rm = mat_ref_row_major(&x_probe_rm_buf, 4, p)?;

    let mut durations = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut causes = Vec::with_capacity(n);
    for i in 0..n {
        let lp = 0.6 * x_cm[(i, 0)] - 0.4 * x_cm[(i, 1)] + 0.25 * x_cm[(i, 2)];
        let t_ev = rng.standard_exponential() / lp.exp();
        let t_cen = rng.standard_exponential() / 0.3;
        if t_ev <= t_cen {
            durations.push(t_ev.max(1e-3));
            events.push(true);
            causes.push(if i.is_multiple_of(3) { 2usize } else { 1usize });
        } else {
            durations.push(t_cen.max(1e-3));
            events.push(false);
            causes.push(0usize);
        }
    }

    // 1. CoxPhModel (fit + predict_partial_hazard + predict_survival_function)
    let cox_cfg = CoxConfig::default()
        .with_tie_method(TieMethod::Efron)
        .with_robust(true);
    let cox_cm = CoxPhModel::fit(x_cm.as_ref(), &durations, &events, &cox_cfg)?;
    let cox_rm = CoxPhModel::fit(x_rm, &durations, &events, &cox_cfg)?;
    assert_close(
        cox_rm.log_partial_likelihood,
        cox_cm.log_partial_likelihood,
        1e-12,
        "CoxPH RM vs CM LL",
    );
    for j in 0..p {
        assert_close(
            cox_rm.coefficients[j],
            cox_cm.coefficients[j],
            1e-12,
            "CoxPH RM vs CM beta",
        );
        assert_close(
            cox_rm.std_errors[j],
            cox_cm.std_errors[j],
            1e-12,
            "CoxPH RM vs CM SE",
        );
    }
    let ph_cm = cox_cm.predict_partial_hazard(x_probe_cm.as_ref())?;
    let ph_rm = cox_rm.predict_partial_hazard(x_probe_rm)?;
    for i in 0..4 {
        assert_close(ph_rm[i], ph_cm[i], 1e-12, "CoxPH RM vs CM partial hazard");
    }
    let horizons = [0.5, 1.5, 3.0];
    let surv_cm = cox_cm.predict_survival_function(x_probe_cm.as_ref(), &horizons, None)?;
    let surv_rm = cox_rm.predict_survival_function(x_probe_rm, &horizons, None)?;
    for i in 0..4 {
        for k in 0..horizons.len() {
            assert_close(
                surv_rm[(i, k)],
                surv_cm[(i, k)],
                1e-12,
                "CoxPH RM vs CM survival",
            );
        }
    }

    // 2. CoxTimeVarying (Andersen-Gill)
    let starts = vec![0.0_f64; n];
    let ids: Vec<usize> = (0..n).collect();
    let tv_cm = CoxTimeVarying::fit(
        x_cm.as_ref(),
        &starts,
        &durations,
        &events,
        Some(&ids),
        &cox_cfg,
    )?;
    let tv_rm = CoxTimeVarying::fit(x_rm, &starts, &durations, &events, Some(&ids), &cox_cfg)?;
    assert_close(
        tv_rm.log_partial_likelihood,
        tv_cm.log_partial_likelihood,
        1e-12,
        "CoxTV RM vs CM LL",
    );
    for j in 0..p {
        assert_close(
            tv_rm.coefficients[j],
            tv_cm.coefficients[j],
            1e-12,
            "CoxTV RM vs CM beta",
        );
    }

    // 3. Weibull AftModel + predict_median
    let aft_cfg = AftConfig::default();
    let aft_cm = AftModel::fit(
        x_cm.as_ref(),
        &durations,
        &events,
        AftFamily::Weibull,
        &aft_cfg,
    )?;
    let aft_rm = AftModel::fit(x_rm, &durations, &events, AftFamily::Weibull, &aft_cfg)?;
    assert_close(
        aft_rm.log_likelihood,
        aft_cm.log_likelihood,
        1e-11,
        "AFT RM vs CM LL",
    );
    assert_close(aft_rm.scale, aft_cm.scale, 1e-11, "AFT RM vs CM scale");
    for j in 0..p {
        assert_close(
            aft_rm.coefficients[j],
            aft_cm.coefficients[j],
            1e-11,
            "AFT RM vs CM beta",
        );
    }
    let med_cm = aft_cm.predict_median(x_probe_cm.as_ref())?;
    let med_rm = aft_rm.predict_median(x_probe_rm)?;
    for i in 0..4 {
        assert_close(med_rm[i], med_cm[i], 1e-11, "AFT RM vs CM median");
    }

    // 4. RoystonParmarModel
    let rp_cfg = RoystonParmarConfig::default();
    let rp_cm = RoystonParmarModel::fit(
        x_cm.as_ref(),
        &durations,
        &events,
        2,
        RoystonParmarScale::Hazard,
        &rp_cfg,
    )?;
    let rp_rm = RoystonParmarModel::fit(
        x_rm,
        &durations,
        &events,
        2,
        RoystonParmarScale::Hazard,
        &rp_cfg,
    )?;
    assert_close(
        rp_rm.log_likelihood,
        rp_cm.log_likelihood,
        1e-11,
        "RP RM vs CM LL",
    );
    for j in 0..p {
        assert_close(
            rp_rm.coefficients[j],
            rp_cm.coefficients[j],
            1e-11,
            "RP RM vs CM beta",
        );
    }

    // 5. FineGrayModel + predict_cif
    let fg_cfg = FineGrayConfig::default();
    let fg_cm = FineGrayModel::fit(x_cm.as_ref(), &durations, &causes, 1, &fg_cfg)?;
    let fg_rm = FineGrayModel::fit(x_rm, &durations, &causes, 1, &fg_cfg)?;
    assert_close(
        fg_rm.log_partial_likelihood,
        fg_cm.log_partial_likelihood,
        1e-12,
        "FineGray RM vs CM LL",
    );
    for j in 0..p {
        assert_close(
            fg_rm.coefficients[j],
            fg_cm.coefficients[j],
            1e-12,
            "FineGray RM vs CM beta",
        );
    }
    let cif_cm = fg_cm.predict_cif(x_probe_cm.as_ref(), &horizons)?;
    let cif_rm = fg_rm.predict_cif(x_probe_rm, &horizons)?;
    for i in 0..4 {
        for k in 0..horizons.len() {
            assert_close(
                cif_rm[(i, k)],
                cif_cm[(i, k)],
                1e-12,
                "FineGray RM vs CM CIF",
            );
        }
    }

    // 6. integrated_brier_score on RowMajor vs ColMajor survival matrix
    let s_all_cm = cox_cm.predict_survival_function(x_cm.as_ref(), &horizons, None)?;
    let s_all_rm_buf = mat_to_row_major(s_all_cm.as_ref());
    let s_all_rm = mat_ref_row_major(&s_all_rm_buf, n, horizons.len())?;
    let ibs_cm = integrated_brier_score(
        &durations,
        &events,
        &durations,
        &events,
        s_all_cm.as_ref(),
        &horizons,
    )?;
    let ibs_rm = integrated_brier_score(
        &durations, &events, &durations, &events, s_all_rm, &horizons,
    )?;
    assert_close(ibs_rm, ibs_cm, 1e-14, "IBS RM vs CM");

    Ok(())
}

#[test]
fn adr005_cox_efron_exact_15digit_sampling_and_frequency_fixtures() {
    // ADR-005 §4.2 exact 15-digit Cox PH Efron fixture:
    // time=[2,3,3,5,7,9], status=[1,1,1,0,1,1], x=[0.2,1.1,-0.5,0.8,1.5,-0.2]
    let time = [2.0, 3.0, 3.0, 5.0, 7.0, 9.0];
    let status = [true, true, true, false, true, true];
    let x_vec = [0.2, 1.1, -0.5, 0.8, 1.5, -0.2];
    let x = mat_from_row_major(&x_vec, 6, 1).unwrap();

    // 1. Sampling weights: pw = [1.5, 0.7, 2.2, 1.1, 0.9, 1.8]
    let pw = vec![1.5, 0.7, 2.2, 1.1, 0.9, 1.8];
    let cfg_pw = CoxConfig::default()
        .with_tie_method(TieMethod::Efron)
        .with_weights(Weights::sampling(pw.clone()).unwrap())
        .with_robust(true)
        .with_col_names(vec!["x".to_owned()]);
    let fit_pw = CoxPhModel::fit(x.as_ref(), &time, &status, &cfg_pw).unwrap();
    assert_close(
        fit_pw.coefficients[0],
        -0.052077997226768,
        1e-11,
        "Cox Sampling Efron beta",
    );
    assert_close(
        fit_pw.std_errors[0],
        0.439358441358536,
        1e-11,
        "Cox Sampling Efron Lin-Wei SE",
    );
    let diag_pw = fit_pw.diagnostics();
    assert_eq!(diag_pw.weight_kind, WeightKind::Sampling);
    assert_eq!(diag_pw.n_raw, Some(6));
    assert_eq!(diag_pw.n_active, Some(6));
    assert_eq!(diag_pw.n_eff, Some(6.0));
    assert_eq!(diag_pw.log_likelihood, None);
    assert_eq!(diag_pw.aic, None);
    assert_eq!(diag_pw.bic, None);
    assert_eq!(fit_pw.lr_test.df, None);
    assert_eq!(fit_pw.score_test.df, None);
    assert!(fit_pw.lr_test.p_value.is_nan());
    assert!(fit_pw.score_test.p_value.is_nan());
    let summary_pw = fit_pw.summary().to_markdown();
    assert!(!summary_pw.contains("LR test"));
    assert!(!summary_pw.contains("Score test"));

    // 2. Frequency weights: fw = [2, 1, 3, 2, 1, 2], N_f = 11, M_{t=3} = 4
    let fw = vec![2.0, 1.0, 3.0, 2.0, 1.0, 2.0];
    let cfg_fw_naive = CoxConfig::default()
        .with_tie_method(TieMethod::Efron)
        .with_weights(Weights::frequency(fw.clone()).unwrap())
        .with_robust(false);
    let fit_fw_naive = CoxPhModel::fit(x.as_ref(), &time, &status, &cfg_fw_naive).unwrap();
    let cfg_fw_rob = cfg_fw_naive.clone().with_robust(true);
    let fit_fw_rob = CoxPhModel::fit(x.as_ref(), &time, &status, &cfg_fw_rob).unwrap();

    assert_close(
        fit_fw_naive.coefficients[0],
        -0.196920892685325,
        1e-11,
        "Cox Freq Efron beta",
    );
    assert_close(
        fit_fw_naive.std_errors[0],
        0.537598053932796,
        1e-11,
        "Cox Freq Efron naive SE",
    );
    assert_close(
        fit_fw_rob.std_errors[0],
        0.340870981802845,
        1e-11,
        "Cox Freq Efron Lin-Wei SE",
    );
    let diag_fw = fit_fw_rob.diagnostics();
    assert_eq!(diag_fw.weight_kind, WeightKind::Frequency);
    assert_eq!(diag_fw.n_raw, Some(6));
    assert_eq!(diag_fw.n_active, Some(6));
    assert_eq!(diag_fw.n_eff, Some(11.0));
    assert_eq!(fit_fw_rob.n_events, 9);

    // 3. Exact row-replication identity against expanded 11-row Uniform fit (Efron + Breslow + Clustered)
    let mut t_exp = Vec::new();
    let mut s_exp = Vec::new();
    let mut x_exp = Vec::new();
    let clusters_comp = [10_usize, 10, 20, 20, 30, 30];
    let mut cl_exp = Vec::new();
    for i in 0..6 {
        let reps = fw[i] as usize;
        for _ in 0..reps {
            t_exp.push(time[i]);
            s_exp.push(status[i]);
            x_exp.push(x_vec[i]);
            cl_exp.push(clusters_comp[i]);
        }
    }
    let x_exp_mat = mat_from_row_major(&x_exp, t_exp.len(), 1).unwrap();

    for tie in [TieMethod::Efron, TieMethod::Breslow] {
        let f_comp = CoxPhModel::fit(
            x.as_ref(),
            &time,
            &status,
            &CoxConfig::default()
                .with_tie_method(tie)
                .with_weights(Weights::frequency(fw.clone()).unwrap())
                .with_robust(true),
        )
        .unwrap();
        let f_exp = CoxPhModel::fit(
            x_exp_mat.as_ref(),
            &t_exp,
            &s_exp,
            &CoxConfig::default().with_tie_method(tie).with_robust(true),
        )
        .unwrap();
        assert_close(
            f_comp.coefficients[0],
            f_exp.coefficients[0],
            1e-13,
            "Cox Freq == Expanded beta",
        );
        assert_close(
            f_comp.naive_vcov[(0, 0)],
            f_exp.naive_vcov[(0, 0)],
            1e-13,
            "Cox Freq == Expanded naive_vcov",
        );
        assert_close(
            f_comp.robust_vcov[(0, 0)],
            f_exp.robust_vcov[(0, 0)],
            1e-13,
            "Cox Freq == Expanded robust_vcov",
        );
        assert_close(
            f_comp.log_partial_likelihood,
            f_exp.log_partial_likelihood,
            1e-13,
            "Cox Freq == Expanded LL",
        );

        // Clustered Frequency == Clustered Expanded
        let fc_comp = CoxPhModel::fit(
            x.as_ref(),
            &time,
            &status,
            &CoxConfig::default()
                .with_tie_method(tie)
                .with_weights(Weights::frequency(fw.clone()).unwrap())
                .with_clusters(&clusters_comp),
        )
        .unwrap();
        let fc_exp = CoxPhModel::fit(
            x_exp_mat.as_ref(),
            &t_exp,
            &s_exp,
            &CoxConfig::default()
                .with_tie_method(tie)
                .with_clusters(&cl_exp),
        )
        .unwrap();
        assert_close(
            fc_comp.std_errors[0],
            fc_exp.std_errors[0],
            1e-13,
            "Cox Freq Clustered == Expanded SE",
        );
    }
}

#[test]
fn adr005_cox_freq_efron_large_count_o1_matches_expanded() {
    // M_{t=3} = 4000 > 1024 triggers O(1) lgamma/digamma/trigamma + Euler-Maclaurin kernel.
    let time = [2.0, 3.0, 3.0, 5.0, 7.0, 9.0];
    let status = [true, true, true, false, true, true];
    let x_vec = [0.2, 1.1, -0.5, 0.8, 1.5, -0.2];
    let x = mat_from_row_major(&x_vec, 6, 1).unwrap();

    let scale = 1000usize;
    let base_fw = [2usize, 1, 3, 2, 1, 2];
    let fw_large: Vec<f64> = base_fw.iter().map(|&c| (c * scale) as f64).collect();

    let fit_o1 = CoxPhModel::fit(
        x.as_ref(),
        &time,
        &status,
        &CoxConfig::default()
            .with_tie_method(TieMethod::Efron)
            .with_weights(Weights::frequency(fw_large).unwrap())
            .with_robust(true),
    )
    .unwrap();

    // Expand to 11,000 unit rows for independent unpruned ground-truth verification.
    let mut t_exp = Vec::with_capacity(11 * scale);
    let mut s_exp = Vec::with_capacity(11 * scale);
    let mut x_exp = Vec::with_capacity(11 * scale);
    for i in 0..6 {
        for _ in 0..(base_fw[i] * scale) {
            t_exp.push(time[i]);
            s_exp.push(status[i]);
            x_exp.push(x_vec[i]);
        }
    }
    let x_exp_mat = mat_from_row_major(&x_exp, t_exp.len(), 1).unwrap();
    let fit_exp = CoxPhModel::fit(
        x_exp_mat.as_ref(),
        &t_exp,
        &s_exp,
        &CoxConfig::default()
            .with_tie_method(TieMethod::Efron)
            .with_robust(true),
    )
    .unwrap();

    assert_close(
        fit_o1.coefficients[0],
        fit_exp.coefficients[0],
        1e-12,
        "O(1) large-count Efron beta vs expanded",
    );
    assert_close(
        fit_o1.naive_vcov[(0, 0)],
        fit_exp.naive_vcov[(0, 0)],
        1e-12,
        "O(1) large-count Efron naive_vcov vs expanded",
    );
    assert_close(
        fit_o1.robust_vcov[(0, 0)],
        fit_exp.robust_vcov[(0, 0)],
        1e-12,
        "O(1) large-count Efron robust_vcov vs expanded",
    );
    let ll_rel = (fit_o1.log_partial_likelihood - fit_exp.log_partial_likelihood).abs()
        / fit_exp.log_partial_likelihood.abs().max(1.0);
    assert!(
        ll_rel < 1e-12,
        "O(1) large-count Efron LL rel_err={ll_rel:.3e}"
    );

    // Huge count (10^7 per row -> M_{t=3} = 4e7) runs instantaneously in O(1).
    let fw_huge: Vec<f64> = base_fw.iter().map(|&c| (c as f64) * 1e7).collect();
    let fit_huge = CoxPhModel::fit(
        x.as_ref(),
        &time,
        &status,
        &CoxConfig::default()
            .with_tie_method(TieMethod::Efron)
            .with_weights(Weights::frequency(fw_huge).unwrap())
            .with_robust(true),
    )
    .unwrap();
    assert!(fit_huge.converged);
    assert!(fit_huge.coefficients[0].is_finite());
    assert!(fit_huge.std_errors[0].is_finite() && fit_huge.std_errors[0] > 0.0);
}

#[test]
fn adr005_cox_scale_invariance_dead_rows_and_refusals() {
    let time = [2.0, 3.0, 3.0, 5.0, 7.0, 9.0, 11.0, 12.0];
    let status = [true, true, true, false, true, true, true, false];
    let x_data = [
        0.2, 1.0, 1.1, -0.5, -0.5, 0.4, 0.8, -1.2, 1.5, 0.7, -0.2, -0.3, 0.6, 0.9, -0.9, 0.2,
    ];
    let x = mat_from_row_major(&x_data, 8, 2).unwrap();
    let base_w = vec![1.5, 0.7, 2.2, 1.1, 0.9, 1.8, 1.3, 0.6];
    let clusters = [1usize, 1, 2, 2, 3, 3, 4, 4];

    // 1. Scale invariance under w -> 8.0*w (0-ULP dyadic), 7.5*w, and 1e120*w
    for (tie, is_sampling) in [
        (TieMethod::Efron, true),
        (TieMethod::Breslow, true),
        (TieMethod::Efron, false),
    ] {
        let mk_w = |scale: f64| -> Weights {
            let scaled: Vec<f64> = base_w.iter().map(|&v| v * scale).collect();
            if is_sampling {
                Weights::sampling(scaled).unwrap()
            } else {
                Weights::analytic(scaled).unwrap()
            }
        };
        let fit_1 = CoxPhModel::fit(
            x.as_ref(),
            &time,
            &status,
            &CoxConfig::default()
                .with_tie_method(tie)
                .with_weights(mk_w(1.0))
                .with_robust(true),
        )
        .unwrap();
        let fit_8 = CoxPhModel::fit(
            x.as_ref(),
            &time,
            &status,
            &CoxConfig::default()
                .with_tie_method(tie)
                .with_weights(mk_w(8.0))
                .with_robust(true),
        )
        .unwrap();
        let fit_75 = CoxPhModel::fit(
            x.as_ref(),
            &time,
            &status,
            &CoxConfig::default()
                .with_tie_method(tie)
                .with_weights(mk_w(7.5))
                .with_robust(true),
        )
        .unwrap();
        let fit_huge = CoxPhModel::fit(
            x.as_ref(),
            &time,
            &status,
            &CoxConfig::default()
                .with_tie_method(tie)
                .with_weights(mk_w(1e120))
                .with_robust(true),
        )
        .unwrap();

        // Dyadic 8.0*w -> 0-ULP bit-exact invariance!
        for j in 0..2 {
            assert_eq!(
                fit_1.coefficients[j].to_bits(),
                fit_8.coefficients[j].to_bits()
            );
            assert_eq!(fit_1.std_errors[j].to_bits(), fit_8.std_errors[j].to_bits());
        }
        assert_eq!(
            fit_1.log_partial_likelihood.to_bits(),
            fit_8.log_partial_likelihood.to_bits()
        );

        for (lbl, other) in [("7.5*w", &fit_75), ("1e120*w", &fit_huge)] {
            for j in 0..2 {
                assert_close(
                    other.coefficients[j],
                    fit_1.coefficients[j],
                    1e-13,
                    &format!("Cox {lbl} beta[{j}]"),
                );
                assert_close(
                    other.std_errors[j],
                    fit_1.std_errors[j],
                    1e-13,
                    &format!("Cox {lbl} se[{j}]"),
                );
            }
            assert_close(
                other.log_partial_likelihood,
                fit_1.log_partial_likelihood,
                1e-12,
                &format!("Cox {lbl} LL"),
            );
        }
    }

    // 2. Zero-weight dead-row & dead-cluster padding invariance (extreme covariates x = ±1e6)
    let mut time_pad = time.to_vec();
    time_pad.extend_from_slice(&[1.0, 4.0]);
    let mut status_pad = status.to_vec();
    status_pad.extend_from_slice(&[true, true]);
    let mut x_pad_data = x_data.to_vec();
    x_pad_data.extend_from_slice(&[1e6, -1e6, -1e6, 1e6]);
    let x_pad = mat_from_row_major(&x_pad_data, 10, 2).unwrap();
    let mut w_pad = base_w.clone();
    w_pad.extend_from_slice(&[0.0, 0.0]);
    let mut cl_pad = clusters.to_vec();
    cl_pad.extend_from_slice(&[999, 999]);

    let fit_cl_base = CoxPhModel::fit(
        x.as_ref(),
        &time,
        &status,
        &CoxConfig::default()
            .with_weights(Weights::sampling(base_w.clone()).unwrap())
            .with_clusters(&clusters),
    )
    .unwrap();
    let fit_cl_pad = CoxPhModel::fit(
        x_pad.as_ref(),
        &time_pad,
        &status_pad,
        &CoxConfig::default()
            .with_weights(Weights::sampling(w_pad).unwrap())
            .with_clusters(&cl_pad),
    )
    .unwrap();
    assert_eq!(fit_cl_pad.n_obs, 10);
    assert_eq!(fit_cl_pad.n_active, 8);
    assert_eq!(fit_cl_pad.n_eff, 8.0);
    assert_eq!(fit_cl_pad.n_events, fit_cl_base.n_events);
    for j in 0..2 {
        assert_close(
            fit_cl_pad.coefficients[j],
            fit_cl_base.coefficients[j],
            1e-13,
            "Cox dead-row beta",
        );
        assert_close(
            fit_cl_pad.std_errors[j],
            fit_cl_base.std_errors[j],
            1e-13,
            "Cox dead-row clustered SE",
        );
    }
    assert_close(
        fit_cl_pad.concordance,
        fit_cl_base.concordance,
        1e-14,
        "Cox dead-row concordance",
    );

    // 3. Single active cluster + dead all-zero cluster -> G_act == 1 MUST fail!
    let mut cl_one_active = vec![1usize; 8];
    cl_one_active.extend_from_slice(&[999, 999]);
    let mut w_one_act = base_w.clone();
    w_one_act.extend_from_slice(&[0.0, 0.0]);
    assert!(matches!(
        CoxPhModel::fit(
            x_pad.as_ref(),
            &time_pad,
            &status_pad,
            &CoxConfig::default()
                .with_weights(Weights::sampling(w_one_act).unwrap())
                .with_clusters(&cl_one_active),
        ),
        Err(SoError::InsufficientObservations { .. })
    ));

    // 4. Mandatory refusals:
    // (a) TieMethod::Exact with non-unit weights -> UnsupportedOperation
    assert!(matches!(
        CoxPhModel::fit(
            x.as_ref(),
            &time,
            &status,
            &CoxConfig::default()
                .with_tie_method(TieMethod::Exact)
                .with_weights(Weights::analytic(base_w.clone()).unwrap()),
        ),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        CoxPhModel::fit(
            x.as_ref(),
            &time,
            &status,
            &CoxConfig::default()
                .with_tie_method(TieMethod::Exact)
                .with_weights(
                    Weights::frequency(vec![2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]).unwrap()
                ),
        ),
        Err(SoError::UnsupportedOperation(_))
    ));
    // All active weights == 1.0 with zero-weight dead rows IS allowed under TieMethod::Exact!
    let mut w_exact_unit = vec![1.0; 8];
    w_exact_unit.extend_from_slice(&[0.0, 0.0]);
    assert!(
        CoxPhModel::fit(
            x_pad.as_ref(),
            &time_pad,
            &status_pad,
            &CoxConfig::default()
                .with_tie_method(TieMethod::Exact)
                .with_weights(Weights::analytic(w_exact_unit).unwrap()),
        )
        .is_ok()
    );

    // (b) Sampling + robust == false (no clusters) -> InvalidInput
    assert!(matches!(
        CoxPhModel::fit(
            x.as_ref(),
            &time,
            &status,
            &CoxConfig::default()
                .with_weights(Weights::sampling(base_w.clone()).unwrap())
                .with_robust(false),
        ),
        Err(SoError::InvalidInput(_))
    ));

    // (c) MissingPolicy::Propagate -> InvalidInput
    assert!(matches!(
        CoxPhModel::fit(
            x.as_ref(),
            &time,
            &status,
            &CoxConfig::default().with_missing(MissingPolicy::Propagate),
        ),
        Err(SoError::InvalidInput(_))
    ));

    // (d) Direct non-integer Frequency literal -> InvalidInput
    assert!(matches!(
        CoxPhModel::fit(
            x.as_ref(),
            &time,
            &status,
            &CoxConfig::default().with_weights(Weights::Frequency(vec![
                1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
            ])),
        ),
        Err(SoError::InvalidInput(_))
    ));

    // (e) ±Inf under MissingPolicy::Omit -> NonFiniteInput
    let mut time_inf = time;
    time_inf[3] = f64::INFINITY;
    assert!(matches!(
        CoxPhModel::fit(
            x.as_ref(),
            &time_inf,
            &status,
            &CoxConfig::default().with_missing(MissingPolicy::Omit),
        ),
        Err(SoError::NonFiniteInput { .. })
    ));

    // (f) All-zero retained weights after MissingPolicy::Omit -> InvalidInput
    let mut time_nan = time;
    time_nan[0] = f64::NAN;
    let w_only_row0 = Weights::Analytic(vec![5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert!(matches!(
        CoxPhModel::fit(
            x.as_ref(),
            &time_nan,
            &status,
            &CoxConfig::default()
                .with_weights(w_only_row0)
                .with_missing(MissingPolicy::Omit),
        ),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn adr005_cox_and_aft_fit_formula_alignment_and_dot_non_leakage() {
    // 10 rows with NaNs on rows 1 (duration), 4 (event F64), 7 (x1), 9 (weights).
    let time_raw = vec![2.0, f64::NAN, 3.5, 4.0, 5.5, 6.0, 7.5, 8.0, 9.5, 10.0];
    let event_raw = vec![1.0, 1.0, 1.0, 0.0, f64::NAN, 1.0, 1.0, 1.0, 0.0, 1.0];
    let x1_raw = vec![0.2, 0.5, 1.1, -0.5, 0.3, 0.8, 1.5, f64::NAN, -0.2, 0.4];
    let x2_raw = vec![1.0, -0.2, -0.4, 0.9, 0.1, -0.8, 0.6, 0.3, -0.5, 0.7];
    let w_raw = vec![1.2, 0.8, 1.5, 0.9, 1.1, 2.0, 0.7, 1.3, 1.4, f64::NAN];
    let strata_raw = vec![0usize, 1, 0, 1, 0, 1, 0, 1, 0, 1];
    let clusters_raw = vec![10usize, 10, 10, 20, 20, 20, 30, 30, 30, 30];

    let table = Table::from_columns([
        ("time", OwnedColumn::F64(time_raw.clone())),
        ("event", OwnedColumn::F64(event_raw.clone())),
        ("x1", OwnedColumn::F64(x1_raw.clone())),
        ("x2", OwnedColumn::F64(x2_raw.clone())),
    ])
    .unwrap();

    let kept = [0usize, 2, 3, 5, 6, 8];
    let t_k: Vec<f64> = kept.iter().map(|&i| time_raw[i]).collect();
    let e_k: Vec<bool> = kept.iter().map(|&i| event_raw[i] == 1.0).collect();
    let x_k_data: Vec<f64> = kept.iter().flat_map(|&i| [x1_raw[i], x2_raw[i]]).collect();
    let x_k = mat_from_row_major(&x_k_data, kept.len(), 2).unwrap();
    let w_k: Vec<f64> = kept.iter().map(|&i| w_raw[i]).collect();
    let s_k: Vec<usize> = kept.iter().map(|&i| strata_raw[i]).collect();
    let cl_k: Vec<usize> = kept.iter().map(|&i| clusters_raw[i]).collect();

    // 1. CoxPhModel::fit_formula("~ .") excludes time & event and atomically aligns all aux columns!
    let cox_f = CoxPhModel::fit_formula(
        "~ .",
        &table.as_view(),
        "time",
        "event",
        &CoxConfig::default()
            .with_weights(Weights::Sampling(w_raw.clone()))
            .with_strata(&strata_raw)
            .with_clusters(&clusters_raw)
            .with_missing(MissingPolicy::Omit),
    )
    .unwrap();
    assert_eq!(cox_f.col_names, vec!["x1", "x2"]);
    assert_eq!(cox_f.n_obs, kept.len());
    assert_eq!(cox_f.n_obs_raw, 10);
    assert_eq!(cox_f.diagnostics().n_raw, Some(10));
    assert_eq!(cox_f.diagnostics().n_active, Some(kept.len()));

    let cox_ref = CoxPhModel::fit(
        x_k.as_ref(),
        &t_k,
        &e_k,
        &CoxConfig::default()
            .with_weights(Weights::sampling(w_k.clone()).unwrap())
            .with_strata(&s_k)
            .with_clusters(&cl_k),
    )
    .unwrap();
    for j in 0..2 {
        assert_close(
            cox_f.coefficients[j],
            cox_ref.coefficients[j],
            1e-13,
            "Cox fit_formula ~ . beta",
        );
        assert_close(
            cox_f.std_errors[j],
            cox_ref.std_errors[j],
            1e-13,
            "Cox fit_formula ~ . SE",
        );
    }

    // 2. AftModel::fit_formula("~ .") excludes time & event and matches manual filtered AftModel::fit!
    let aft_f = AftModel::fit_formula(
        "~ .",
        &table.as_view(),
        "time",
        "event",
        AftFamily::Weibull,
        &AftConfig::default()
            .with_weights(Weights::Sampling(w_raw.clone()))
            .with_clusters(&clusters_raw)
            .with_missing(MissingPolicy::Omit),
    )
    .unwrap();
    assert_eq!(aft_f.col_names, vec!["x1", "x2"]);
    assert_eq!(aft_f.n_obs, kept.len());
    assert_eq!(aft_f.n_obs_raw, 10);
    assert_eq!(aft_f.diagnostics().weight_kind, WeightKind::Sampling);
    assert_eq!(aft_f.diagnostics().log_likelihood, None);
    assert!(aft_f.aic.is_nan() && aft_f.bic.is_nan());

    let aft_ref = AftModel::fit(
        x_k.as_ref(),
        &t_k,
        &e_k,
        AftFamily::Weibull,
        &AftConfig::default()
            .with_weights(Weights::sampling(w_k.clone()).unwrap())
            .with_clusters(&cl_k),
    )
    .unwrap();
    assert_close(
        aft_f.intercept.unwrap(),
        aft_ref.intercept.unwrap(),
        1e-11,
        "AFT fit_formula ~ . intercept",
    );
    assert_close(
        aft_f.scale,
        aft_ref.scale,
        1e-11,
        "AFT fit_formula ~ . scale",
    );
    for j in 0..2 {
        assert_close(
            aft_f.coefficients[j],
            aft_ref.coefficients[j],
            1e-11,
            "AFT fit_formula ~ . beta",
        );
        assert_close(
            aft_f.std_errors[j + 1],
            aft_ref.std_errors[j + 1],
            1e-11,
            "AFT fit_formula ~ . SE",
        );
    }

    // 3. ±Inf in duration_col under MissingPolicy::Omit MUST fail with NonFiniteInput!
    let mut time_inf = time_raw;
    time_inf[2] = f64::INFINITY;
    let tbl_inf = Table::from_columns([
        ("time", OwnedColumn::F64(time_inf)),
        ("event", OwnedColumn::F64(event_raw)),
        ("x1", OwnedColumn::F64(x1_raw)),
        ("x2", OwnedColumn::F64(x2_raw)),
    ])
    .unwrap();
    assert!(matches!(
        CoxPhModel::fit_formula(
            "~ .",
            &tbl_inf.as_view(),
            "time",
            "event",
            &CoxConfig::default().with_missing(MissingPolicy::Omit),
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        AftModel::fit_formula(
            "~ .",
            &tbl_inf.as_view(),
            "time",
            "event",
            AftFamily::Weibull,
            &AftConfig::default().with_missing(MissingPolicy::Omit),
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
}

#[test]
fn adr005_aft_weights_invariance_frequency_and_refusals() {
    let time = [1.5, 2.2, 3.1, 4.4, 5.0, 6.3, 7.8, 9.2];
    let event = [true, true, false, true, true, false, true, true];
    let x_vec = [-1.2, -0.5, 0.1, 0.4, 0.9, -0.8, 1.3, 0.2];
    let x = mat_from_row_major(&x_vec, 8, 1).unwrap();

    // 1. Frequency row-replication identity (classical and robust)
    let fw = vec![2.0, 1.0, 3.0, 2.0, 1.0, 2.0, 1.0, 3.0];
    let mut t_exp = Vec::new();
    let mut e_exp = Vec::new();
    let mut x_exp = Vec::new();
    for i in 0..8 {
        for _ in 0..(fw[i] as usize) {
            t_exp.push(time[i]);
            e_exp.push(event[i]);
            x_exp.push(x_vec[i]);
        }
    }
    let x_exp_mat = mat_from_row_major(&x_exp, t_exp.len(), 1).unwrap();

    for robust in [false, true] {
        let f_comp = AftModel::fit(
            x.as_ref(),
            &time,
            &event,
            AftFamily::Weibull,
            &AftConfig::default()
                .with_weights(Weights::frequency(fw.clone()).unwrap())
                .with_robust(robust),
        )
        .unwrap();
        let f_exp = AftModel::fit(
            x_exp_mat.as_ref(),
            &t_exp,
            &e_exp,
            AftFamily::Weibull,
            &AftConfig::default().with_robust(robust),
        )
        .unwrap();
        assert_eq!(f_comp.n_events, f_exp.n_events);
        assert_close(
            f_comp.log_likelihood,
            f_exp.log_likelihood,
            1e-11,
            "AFT Freq == Expanded LL",
        );
        assert_close(f_comp.bic, f_exp.bic, 1e-11, "AFT Freq == Expanded BIC");
        for k in 0..f_comp.params.len() {
            assert_close(
                f_comp.params[k],
                f_exp.params[k],
                1e-9,
                "AFT Freq == Expanded param",
            );
            assert_close(
                f_comp.std_errors[k],
                f_exp.std_errors[k],
                1e-9,
                "AFT Freq == Expanded SE",
            );
        }
    }

    // 2. Analytic scale invariance (w -> 7.5*w, 1e120*w) + dead-row padding invariance
    let aw = vec![0.6, 1.4, 2.1, 0.9, 1.3, 0.7, 1.8, 1.2];
    let aw_75: Vec<f64> = aw.iter().map(|&v| v * 7.5).collect();
    let aw_huge: Vec<f64> = aw.iter().map(|&v| v * 1e120).collect();

    let a_base = AftModel::fit(
        x.as_ref(),
        &time,
        &event,
        AftFamily::LogNormal,
        &AftConfig::default().with_weights(Weights::analytic(aw.clone()).unwrap()),
    )
    .unwrap();
    let a_75 = AftModel::fit(
        x.as_ref(),
        &time,
        &event,
        AftFamily::LogNormal,
        &AftConfig::default().with_weights(Weights::analytic(aw_75).unwrap()),
    )
    .unwrap();
    let a_huge = AftModel::fit(
        x.as_ref(),
        &time,
        &event,
        AftFamily::LogNormal,
        &AftConfig::default().with_weights(Weights::analytic(aw_huge).unwrap()),
    )
    .unwrap();
    for (lbl, other) in [("7.5*aw", &a_75), ("1e120*aw", &a_huge)] {
        assert_close(
            other.log_likelihood,
            a_base.log_likelihood,
            1e-11,
            &format!("AFT {lbl} LL"),
        );
        for k in 0..a_base.params.len() {
            assert_close(
                other.params[k],
                a_base.params[k],
                1e-11,
                &format!("AFT {lbl} param[{k}]"),
            );
            assert_close(
                other.std_errors[k],
                a_base.std_errors[k],
                1e-10,
                &format!("AFT {lbl} SE[{k}]"),
            );
        }
    }

    // Dead zero-weight row with extreme x = 1e6 leaves AFT fit identical.
    let mut t_pad = time.to_vec();
    t_pad.push(0.01);
    let mut e_pad = event.to_vec();
    e_pad.push(true);
    let mut x_pad_vec = x_vec.to_vec();
    x_pad_vec.push(1e6);
    let x_pad = mat_from_row_major(&x_pad_vec, 9, 1).unwrap();
    let mut aw_pad = aw.clone();
    aw_pad.push(0.0);
    let a_pad = AftModel::fit(
        x_pad.as_ref(),
        &t_pad,
        &e_pad,
        AftFamily::LogNormal,
        &AftConfig::default().with_weights(Weights::analytic(aw_pad).unwrap()),
    )
    .unwrap();
    assert_eq!(a_pad.n_obs, 9);
    assert_eq!(a_pad.n_active, 8);
    assert_close(
        a_pad.coefficients[0],
        a_base.coefficients[0],
        1e-12,
        "AFT dead-row beta",
    );
    assert_close(
        a_pad.std_errors[1],
        a_base.std_errors[1],
        1e-12,
        "AFT dead-row SE",
    );

    // 3. Mandatory refusals: Sampling + !robust, Propagate
    assert!(matches!(
        AftModel::fit(
            x.as_ref(),
            &time,
            &event,
            AftFamily::Weibull,
            &AftConfig::default()
                .with_weights(Weights::sampling(aw).unwrap())
                .with_robust(false),
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        AftModel::fit(
            x.as_ref(),
            &time,
            &event,
            AftFamily::Weibull,
            &AftConfig::default().with_missing(MissingPolicy::Propagate),
        ),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn adr005_nonparametric_typed_weights_and_missing_policy() {
    let time = [1.0, 2.0, 2.0, 4.0, 5.0, 7.0];
    let event = [true, true, true, false, true, true];
    let fw = vec![2.0, 1.0, 3.0, 2.0, 1.0, 2.0];

    let mut t_exp = Vec::new();
    let mut e_exp = Vec::new();
    for i in 0..6 {
        for _ in 0..(fw[i] as usize) {
            t_exp.push(time[i]);
            e_exp.push(event[i]);
        }
    }

    // 1. Frequency row-replication identity across KM, NA, FH
    let w_freq = Weights::frequency(fw).unwrap();
    let km_f = KaplanMeier::fit_weighted(
        &time,
        &event,
        &w_freq,
        MissingPolicy::Raise,
        0.05,
        KmCiMethod::LogLog,
    )
    .unwrap();
    let km_e = KaplanMeier::fit_weighted(
        &t_exp,
        &e_exp,
        &Weights::Uniform,
        MissingPolicy::Raise,
        0.05,
        KmCiMethod::LogLog,
    )
    .unwrap();
    let na_f =
        NelsonAalen::fit_weighted(&time, &event, &w_freq, MissingPolicy::Raise, 0.05).unwrap();
    let na_e = NelsonAalen::fit_weighted(
        &t_exp,
        &e_exp,
        &Weights::Uniform,
        MissingPolicy::Raise,
        0.05,
    )
    .unwrap();
    let fh_f = FlemingHarrington::fit_weighted(&time, &event, &w_freq, MissingPolicy::Raise, 0.05)
        .unwrap();
    let fh_e = FlemingHarrington::fit_weighted(
        &t_exp,
        &e_exp,
        &Weights::Uniform,
        MissingPolicy::Raise,
        0.05,
    )
    .unwrap();

    for j in 0..km_f.timeline.len() {
        assert_close(
            km_f.survival[j],
            km_e.survival[j],
            1e-14,
            "KM Freq survival",
        );
        assert_close(
            km_f.variance[j],
            km_e.variance[j],
            1e-14,
            "KM Freq variance",
        );
        assert_close(
            na_f.cumulative_hazard[j],
            na_e.cumulative_hazard[j],
            1e-14,
            "NA Freq cum_hazard",
        );
        assert_close(
            na_f.variance[j],
            na_e.variance[j],
            1e-14,
            "NA Freq variance",
        );
        assert_close(
            fh_f.cumulative_hazard[j],
            fh_e.cumulative_hazard[j],
            1e-14,
            "FH Freq cum_hazard",
        );
        assert_close(
            fh_f.variance[j],
            fh_e.variance[j],
            1e-14,
            "FH Freq variance",
        );
    }

    // 2. Analytic & Sampling scale invariance (8.0*w 0-ULP, 7.5*w, 1e120*w)
    let pw = vec![1.5, 0.7, 2.2, 1.1, 0.9, 1.8];
    let pw_8: Vec<f64> = pw.iter().map(|&v| v * 8.0).collect();
    let pw_75: Vec<f64> = pw.iter().map(|&v| v * 7.5).collect();
    let pw_huge: Vec<f64> = pw.iter().map(|&v| v * 1e120).collect();

    let km_s1 = KaplanMeier::fit_weighted(
        &time,
        &event,
        &Weights::sampling(pw.clone()).unwrap(),
        MissingPolicy::Raise,
        0.05,
        KmCiMethod::LogLog,
    )
    .unwrap();
    let km_s8 = KaplanMeier::fit_weighted(
        &time,
        &event,
        &Weights::sampling(pw_8).unwrap(),
        MissingPolicy::Raise,
        0.05,
        KmCiMethod::LogLog,
    )
    .unwrap();
    let km_s75 = KaplanMeier::fit_weighted(
        &time,
        &event,
        &Weights::sampling(pw_75.clone()).unwrap(),
        MissingPolicy::Raise,
        0.05,
        KmCiMethod::LogLog,
    )
    .unwrap();
    let km_shuge = KaplanMeier::fit_weighted(
        &time,
        &event,
        &Weights::sampling(pw_huge).unwrap(),
        MissingPolicy::Raise,
        0.05,
        KmCiMethod::LogLog,
    )
    .unwrap();
    for j in 0..km_s1.timeline.len() {
        assert_eq!(km_s1.survival[j].to_bits(), km_s8.survival[j].to_bits());
        assert_eq!(km_s1.variance[j].to_bits(), km_s8.variance[j].to_bits());
        assert_close(
            km_s75.survival[j],
            km_s1.survival[j],
            1e-14,
            "KM Sampling 7.5*w S",
        );
        assert_close(
            km_s75.variance[j],
            km_s1.variance[j],
            1e-14,
            "KM Sampling 7.5*w V",
        );
        assert_close(
            km_shuge.survival[j],
            km_s1.survival[j],
            1e-14,
            "KM Sampling 1e120*w S",
        );
        assert_close(
            km_shuge.variance[j],
            km_s1.variance[j],
            1e-14,
            "KM Sampling 1e120*w V",
        );
    }

    // 3. MissingPolicy::Omit drops NaN rows, rejects ±Inf, refuses Propagate
    let time_nan = [1.0, f64::NAN, 2.0, 4.0, 5.0, 7.0];
    let km_omit = KaplanMeier::fit_weighted(
        &time_nan,
        &event,
        &Weights::Analytic(pw.clone()),
        MissingPolicy::Omit,
        0.05,
        KmCiMethod::LogLog,
    )
    .unwrap();
    assert_eq!(km_omit.n_obs_raw, 6);
    assert_eq!(km_omit.n_obs, 5);

    let time_inf = [1.0, f64::INFINITY, 2.0, 4.0, 5.0, 7.0];
    assert!(matches!(
        KaplanMeier::fit_weighted(
            &time_inf,
            &event,
            &Weights::Uniform,
            MissingPolicy::Omit,
            0.05,
            KmCiMethod::LogLog,
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        NelsonAalen::fit_weighted(
            &time,
            &event,
            &Weights::Uniform,
            MissingPolicy::Propagate,
            0.05,
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        FlemingHarrington::fit_weighted(
            &time,
            &event,
            &Weights::Uniform,
            MissingPolicy::Propagate,
            0.05,
        ),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn adr005_round2_s1_nonparametric_sampling_ij_rmst_and_fh_o1() {
    let time = [1.0, 2.0, 2.0, 4.0, 5.0, 7.0];
    let event = [true, true, true, false, true, true];
    let pw = vec![1.5, 0.7, 2.2, 1.1, 0.9, 1.8];
    let pw_8: Vec<f64> = pw.iter().map(|&v| v * 8.0).collect();

    // S1a: Exact Horvitz-Thompson IJ SE for Fleming-Harrington under Sampling weights with ties.
    let fh = FlemingHarrington::fit_weighted(
        &time,
        &event,
        &Weights::sampling(pw.clone()).unwrap(),
        MissingPolicy::Raise,
        0.05,
    )
    .unwrap();
    let expected_fh_se = [
        0.166_162_026_616_919_1_f64,
        0.353_523_909_893_205_3,
        0.353_523_909_893_205_3,
        0.516_363_634_559_034_7,
        0.516_363_634_559_034_7,
    ];
    for (j, &exp_se) in expected_fh_se.iter().enumerate() {
        assert_close(
            fh.std_error[j],
            exp_se,
            1e-13,
            &format!("FH Sampling IJ SE[{j}]"),
        );
    }

    // S1b: Exact Horvitz-Thompson IJ RMST SE under Sampling weights + 8*w 0-ULP invariance.
    let km = KaplanMeier::fit_weighted(
        &time,
        &event,
        &Weights::sampling(pw).unwrap(),
        MissingPolicy::Raise,
        0.05,
        KmCiMethod::LogLog,
    )
    .unwrap();
    let km_8 = KaplanMeier::fit_weighted(
        &time,
        &event,
        &Weights::sampling(pw_8).unwrap(),
        MissingPolicy::Raise,
        0.05,
        KmCiMethod::LogLog,
    )
    .unwrap();

    let rmst_6 = km.rmst(6.0).unwrap();
    let rmst_6_8 = km_8.rmst(6.0).unwrap();
    let rmst_10 = km.rmst(10.0).unwrap();
    assert_close(
        rmst_6.std_error,
        0.908_665_622_128_000_6,
        1e-13,
        "KM RMST(6) Sampling IJ SE",
    );
    assert_close(
        rmst_10.std_error,
        1.105_215_526_458_200_9,
        1e-13,
        "KM RMST(10) Sampling IJ SE",
    );
    assert_eq!(rmst_6.rmst.to_bits(), rmst_6_8.rmst.to_bits());
    assert_eq!(rmst_6.std_error.to_bits(), rmst_6_8.std_error.to_bits());

    // S1c: FlemingHarrington Frequency O(1) large n_j >> M_j cancellation resistance.
    let fh_huge = FlemingHarrington::fit_weighted(
        &[1.0, 2.0],
        &[true, false],
        &Weights::frequency(vec![1025.0, 5e15]).unwrap(),
        MissingPolicy::Raise,
        0.05,
    )
    .unwrap();
    let expected_h = 2.049_999_999_999_789_6e-13_f64;
    let rel = (fh_huge.cumulative_hazard[0] - expected_h).abs() / expected_h;
    assert!(
        rel < 1e-13,
        "FH Frequency O(1) large n_j >> M_j rel error = {rel:.3e}"
    );
}

#[test]
fn adr005_round2_s2_weighted_concordance_and_cox_zph() {
    // ADR-005 §4.2 fixture
    let time = [2.0, 3.0, 3.0, 5.0, 7.0, 9.0];
    let status = [true, true, true, false, true, true];
    let x_vec = [0.2, 1.1, -0.5, 0.8, 1.5, -0.2];
    let x = mat_from_row_major(&x_vec, 6, 1).unwrap();
    let fw = vec![2.0, 1.0, 3.0, 2.0, 1.0, 2.0];
    let pw = vec![1.5, 0.7, 2.2, 1.1, 0.9, 1.8];

    // Expand frequency weights to 11 unit rows.
    let mut t_exp = Vec::new();
    let mut s_exp = Vec::new();
    let mut x_exp_vec = Vec::new();
    for i in 0..6 {
        for _ in 0..(fw[i] as usize) {
            t_exp.push(time[i]);
            s_exp.push(status[i]);
            x_exp_vec.push(x_vec[i]);
        }
    }
    let x_exp = mat_from_row_major(&x_exp_vec, t_exp.len(), 1).unwrap();

    // 1. Frequency Cox fit: concordance == 0.6 and cox_zph_test matches expanded across all 4 transforms!
    let fit_freq = CoxPhModel::fit(
        x.as_ref(),
        &time,
        &status,
        &CoxConfig::default().with_weights(Weights::frequency(fw).unwrap()),
    )
    .unwrap();
    let fit_exp = CoxPhModel::fit(x_exp.as_ref(), &t_exp, &s_exp, &CoxConfig::default()).unwrap();
    assert_close(fit_freq.concordance, 0.6, 1e-14, "Cox Freq concordance");
    assert_close(
        fit_freq.concordance,
        fit_exp.concordance,
        1e-14,
        "Cox Freq == Expanded concordance",
    );

    for tf in [
        ZphTransform::KaplanMeier,
        ZphTransform::Rank,
        ZphTransform::Identity,
        ZphTransform::Log,
    ] {
        let z_f = cox_zph_test(&fit_freq, tf).unwrap();
        let z_e = cox_zph_test(&fit_exp, tf).unwrap();
        assert_close(
            z_f.global_test.statistic,
            z_e.global_test.statistic,
            1e-12,
            &format!("cox_zph Freq == Expanded global chisq ({tf:?})"),
        );
        assert_close(
            z_f.covariates[0].rho,
            z_e.covariates[0].rho,
            1e-12,
            &format!("cox_zph Freq == Expanded rho ({tf:?})"),
        );
        if tf == ZphTransform::Identity {
            assert_close(
                z_f.covariates[0].chisq,
                0.923_831_658_004_697,
                1e-12,
                "cox_zph Freq Identity chisq",
            );
        }
    }

    // 2. Sampling Cox fit: weighted concordance == 0.5747025121198766; cox_zph_test & _with_coef refuse!
    let cfg_samp = CoxConfig::default()
        .with_weights(Weights::sampling(pw.clone()).unwrap())
        .with_robust(true);
    let fit_samp = CoxPhModel::fit(x.as_ref(), &time, &status, &cfg_samp).unwrap();
    assert_close(
        fit_samp.concordance,
        0.574_702_512_119_876_6,
        1e-13,
        "Cox Sampling weighted concordance",
    );
    assert!(matches!(
        cox_zph_test(&fit_samp, ZphTransform::KaplanMeier),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        cox_zph_test_with_coef(
            x.as_ref(),
            &time,
            &status,
            &fit_samp.coefficients,
            &cfg_samp,
            ZphTransform::KaplanMeier,
        ),
        Err(SoError::UnsupportedOperation(_))
    ));

    // 3. Analytic 8*w 0-ULP scale invariance on concordance and cox_zph_test across all 4 transforms.
    let pw_8: Vec<f64> = pw.iter().map(|&v| v * 8.0).collect();
    let fit_a1 = CoxPhModel::fit(
        x.as_ref(),
        &time,
        &status,
        &CoxConfig::default().with_weights(Weights::analytic(pw.clone()).unwrap()),
    )
    .unwrap();
    let fit_a8 = CoxPhModel::fit(
        x.as_ref(),
        &time,
        &status,
        &CoxConfig::default().with_weights(Weights::analytic(pw_8).unwrap()),
    )
    .unwrap();
    assert_eq!(fit_a1.concordance.to_bits(), fit_a8.concordance.to_bits());
    for tf in [
        ZphTransform::KaplanMeier,
        ZphTransform::Rank,
        ZphTransform::Identity,
        ZphTransform::Log,
    ] {
        let z1 = cox_zph_test(&fit_a1, tf).unwrap();
        let z8 = cox_zph_test(&fit_a8, tf).unwrap();
        assert_eq!(
            z1.global_test.statistic.to_bits(),
            z8.global_test.statistic.to_bits()
        );
        assert_eq!(
            z1.covariates[0].rho.to_bits(),
            z8.covariates[0].rho.to_bits()
        );
    }

    // 4. cox_zph_test_with_coef honors MissingPolicy::Omit and rejects ±Inf and Propagate.
    let mut time_nan = time.to_vec();
    time_nan.push(f64::NAN);
    let mut status_nan = status.to_vec();
    status_nan.push(true);
    let mut x_nan_vec = x_vec.to_vec();
    x_nan_vec.push(0.4);
    let x_nan = mat_from_row_major(&x_nan_vec, 7, 1).unwrap();
    let mut pw_nan = pw;
    pw_nan.push(1.0);

    let z_omit = cox_zph_test_with_coef(
        x_nan.as_ref(),
        &time_nan,
        &status_nan,
        &fit_a1.coefficients,
        &CoxConfig::default()
            .with_weights(Weights::Analytic(pw_nan.clone()))
            .with_missing(MissingPolicy::Omit),
        ZphTransform::KaplanMeier,
    )
    .unwrap();
    let z_ref = cox_zph_test(&fit_a1, ZphTransform::KaplanMeier).unwrap();
    assert_close(
        z_omit.global_test.statistic,
        z_ref.global_test.statistic,
        1e-13,
        "cox_zph_test_with_coef Omit == filtered",
    );

    time_nan[6] = f64::INFINITY;
    assert!(matches!(
        cox_zph_test_with_coef(
            x_nan.as_ref(),
            &time_nan,
            &status_nan,
            &fit_a1.coefficients,
            &CoxConfig::default()
                .with_weights(Weights::Analytic(pw_nan))
                .with_missing(MissingPolicy::Omit),
            ZphTransform::KaplanMeier,
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        cox_zph_test_with_coef(
            x.as_ref(),
            &time,
            &status,
            &fit_a1.coefficients,
            &CoxConfig::default().with_missing(MissingPolicy::Propagate),
            ZphTransform::KaplanMeier,
        ),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn adr005_round2_s3_dead_row_extreme_covariates_cox_and_ag() {
    let time = [2.0, 3.0, 3.0, 5.0, 7.0, 9.0];
    let start = [0.0; 6];
    let status = [true, true, true, false, true, true];
    let x_vec = [0.2, 1.1, -0.5, 0.8, 1.5, -0.2];
    let w_base = vec![1.5, 0.7, 2.2, 1.1, 0.9, 1.8];
    let x_base = mat_from_row_major(&x_vec, 6, 1).unwrap();

    // 1. Append dead zero-weight row with x = 1e6 -> identical convergence for CoxPh & CoxTimeVarying!
    let mut t_pad = time.to_vec();
    t_pad.push(1.0);
    let mut s_pad = start.to_vec();
    s_pad.push(0.0);
    let mut e_pad = status.to_vec();
    e_pad.push(true);
    let mut x_pad_vec = x_vec.to_vec();
    x_pad_vec.push(1e6);
    let mut w_pad = w_base.clone();
    w_pad.push(0.0);
    let x_pad = mat_from_row_major(&x_pad_vec, 7, 1).unwrap();

    let cox_base = CoxPhModel::fit(
        x_base.as_ref(),
        &time,
        &status,
        &CoxConfig::default().with_weights(Weights::analytic(w_base.clone()).unwrap()),
    )
    .unwrap();
    let cox_pad = CoxPhModel::fit(
        x_pad.as_ref(),
        &t_pad,
        &e_pad,
        &CoxConfig::default().with_weights(Weights::analytic(w_pad.clone()).unwrap()),
    )
    .unwrap();
    assert_close(
        cox_pad.coefficients[0],
        cox_base.coefficients[0],
        1e-13,
        "Cox dead x=1e6 beta",
    );
    assert_close(
        cox_pad.std_errors[0],
        cox_base.std_errors[0],
        1e-13,
        "Cox dead x=1e6 SE",
    );

    let ag_base = CoxTimeVarying::fit(
        x_base.as_ref(),
        &start,
        &time,
        &status,
        None,
        &CoxConfig::default().with_weights(Weights::analytic(w_base.clone()).unwrap()),
    )
    .unwrap();
    let ag_pad = CoxTimeVarying::fit(
        x_pad.as_ref(),
        &s_pad,
        &t_pad,
        &e_pad,
        None,
        &CoxConfig::default().with_weights(Weights::analytic(w_pad.clone()).unwrap()),
    )
    .unwrap();
    assert_close(
        ag_pad.coefficients[0],
        ag_base.coefficients[0],
        1e-13,
        "CoxTimeVarying dead x=1e6 beta",
    );
    assert_close(
        ag_pad.std_errors[0],
        ag_base.std_errors[0],
        1e-13,
        "CoxTimeVarying dead x=1e6 SE",
    );

    // 2. Extreme scale contrast: active x ~ 1e-100, dead row x = 1e250 must not overflow!
    let mut x_ext_vec: Vec<f64> = x_vec.iter().map(|&v| v * 1e-100).collect();
    x_ext_vec.push(1e250);
    let x_ext = mat_from_row_major(&x_ext_vec, 7, 1).unwrap();
    let cox_ext = CoxPhModel::fit(
        x_ext.as_ref(),
        &t_pad,
        &e_pad,
        &CoxConfig::default().with_weights(Weights::analytic(w_pad.clone()).unwrap()),
    )
    .unwrap();
    let ag_ext = CoxTimeVarying::fit(
        x_ext.as_ref(),
        &s_pad,
        &t_pad,
        &e_pad,
        None,
        &CoxConfig::default().with_weights(Weights::analytic(w_pad).unwrap()),
    )
    .unwrap();
    assert_close(
        cox_ext.coefficients[0] * 1e-100,
        cox_base.coefficients[0],
        1e-12,
        "Cox dead x=1e250 vs active 1e-100",
    );
    assert_close(
        ag_ext.coefficients[0] * 1e-100,
        ag_base.coefficients[0],
        1e-12,
        "CoxTimeVarying dead x=1e250 vs active 1e-100",
    );
}

#[test]
fn adr005_round2_s4_estimate_omit_formula_i64_and_aft_interval() {
    use so_infer::{InferenceRequest, InferenceVcov, Sample};

    // 1. CoxPhModel::{estimate_all, estimate} and CoxTimeVarying::{estimate_all, estimate} with Omit.
    let time_raw = [2.0, f64::NAN, 3.0, 3.0, 5.0, 7.0, 9.0];
    let start_raw = [0.0; 7];
    let status_raw = [true, true, true, true, false, true, true];
    let x_raw = [0.2, 0.5, 1.1, -0.5, 0.8, 1.5, -0.2];
    let w_raw = vec![1.5, 0.8, 0.7, 2.2, 1.1, 0.9, 1.8];
    let x_mat = mat_from_row_major(&x_raw, 7, 1).unwrap();
    let ids: Vec<i64> = (100..107).collect();
    let sample = Sample::new(&ids, None).unwrap();
    let rows = sample.rows();

    let kept = [0usize, 2, 3, 4, 5, 6];
    let rows_k = rows.select_local_indices(&kept).unwrap();
    let t_k: Vec<f64> = kept.iter().map(|&i| time_raw[i]).collect();
    let s_k: Vec<f64> = kept.iter().map(|&i| start_raw[i]).collect();
    let e_k: Vec<bool> = kept.iter().map(|&i| status_raw[i]).collect();
    let x_k_vec: Vec<f64> = kept.iter().map(|&i| x_raw[i]).collect();
    let x_k = mat_from_row_major(&x_k_vec, kept.len(), 1).unwrap();
    let w_k: Vec<f64> = kept.iter().map(|&i| w_raw[i]).collect();
    let ids_k: Vec<i64> = kept.iter().map(|&i| ids[i]).collect();

    let cfg_omit = CoxConfig::default()
        .with_weights(Weights::Analytic(w_raw.clone()))
        .with_missing(MissingPolicy::Omit);
    let cfg_ref = CoxConfig::default().with_weights(Weights::analytic(w_k).unwrap());

    let est_cox_omit =
        CoxPhModel::estimate(&rows, x_mat.as_ref(), &time_raw, &status_raw, 0, &cfg_omit).unwrap();
    let est_cox_ref = CoxPhModel::estimate(&rows_k, x_k.as_ref(), &t_k, &e_k, 0, &cfg_ref).unwrap();
    let inf_cox_omit = est_cox_omit
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    let inf_cox_ref = est_cox_ref
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    assert_close(
        inf_cox_omit.estimate,
        inf_cox_ref.estimate,
        1e-13,
        "CoxPhModel::estimate Omit beta",
    );
    assert_close(
        inf_cox_omit.std_error.unwrap(),
        inf_cox_ref.std_error.unwrap(),
        1e-13,
        "CoxPhModel::estimate Omit HC0 SE",
    );

    let est_ag_omit = CoxTimeVarying::estimate(
        &rows,
        x_mat.as_ref(),
        &start_raw,
        &time_raw,
        &status_raw,
        &ids,
        0,
        &cfg_omit,
    )
    .unwrap();
    let est_ag_ref =
        CoxTimeVarying::estimate(&rows, x_k.as_ref(), &s_k, &t_k, &e_k, &ids_k, 0, &cfg_ref)
            .unwrap();
    let inf_ag_omit = est_ag_omit
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    let inf_ag_ref = est_ag_ref
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    assert_close(
        inf_ag_omit.estimate,
        inf_ag_ref.estimate,
        1e-13,
        "CoxTimeVarying::estimate Omit beta",
    );
    assert_close(
        inf_ag_omit.std_error.unwrap(),
        inf_ag_ref.std_error.unwrap(),
        1e-13,
        "CoxTimeVarying::estimate Omit HC0 SE",
    );

    // ±Inf under Omit and Propagate fail cleanly on estimate_all for both Cox and AG.
    let mut time_inf = time_raw;
    time_inf[1] = f64::INFINITY;
    assert!(matches!(
        CoxPhModel::estimate_all(&rows, x_mat.as_ref(), &time_inf, &status_raw, &cfg_omit),
        Err(SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        CoxTimeVarying::estimate_all(
            &rows,
            x_mat.as_ref(),
            &start_raw,
            &time_inf,
            &status_raw,
            &ids,
            &cfg_omit,
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        CoxPhModel::estimate_all(
            &rows,
            x_mat.as_ref(),
            &time_raw,
            &status_raw,
            &CoxConfig::default().with_missing(MissingPolicy::Propagate),
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        CoxTimeVarying::estimate_all(
            &rows,
            x_mat.as_ref(),
            &start_raw,
            &time_raw,
            &status_raw,
            &ids,
            &CoxConfig::default().with_missing(MissingPolicy::Propagate),
        ),
        Err(SoError::InvalidInput(_))
    ));

    // 2. Formula `~ . - patient_uuid - clinic_id + C(clinic_id)` with 64-bit I64 (> 2^53).
    let base_id = 1_i64 << 60;
    let tbl_i64 = Table::from_columns([
        (
            "time",
            OwnedColumn::F64(vec![1.5, 2.2, 3.1, 4.4, 5.0, 6.3, 7.8, 9.2]),
        ),
        (
            "event",
            OwnedColumn::Bool(vec![true, true, false, true, true, false, true, true]),
        ),
        (
            "x1",
            OwnedColumn::F64(vec![-1.2, -0.5, 0.1, 0.4, 0.9, -0.8, 1.3, 0.2]),
        ),
        (
            "patient_uuid",
            OwnedColumn::I64((0..8).map(|k| base_id + k).collect()),
        ),
        (
            "clinic_id",
            OwnedColumn::I64(vec![
                base_id,
                base_id + 1,
                base_id,
                base_id + 1,
                base_id,
                base_id + 1,
                base_id,
                base_id + 1,
            ]),
        ),
    ])
    .unwrap();

    let cox_cat = CoxPhModel::fit_formula(
        "~ . - patient_uuid - clinic_id + C(clinic_id)",
        &tbl_i64.as_view(),
        "time",
        "event",
        &CoxConfig::default(),
    )
    .unwrap();
    assert_eq!(cox_cat.coefficients.len(), 2);

    let aft_cat = AftModel::fit_formula(
        "~ . - patient_uuid - clinic_id + C(clinic_id)",
        &tbl_i64.as_view(),
        "time",
        "event",
        AftFamily::Weibull,
        &AftConfig::default(),
    )
    .unwrap();
    assert_eq!(aft_cat.coefficients.len(), 2);

    // Unsubtracted `~ .` MUST still fail lossless I64 validation on `patient_uuid`.
    assert!(matches!(
        CoxPhModel::fit_formula(
            "~ .",
            &tbl_i64.as_view(),
            "time",
            "event",
            &CoxConfig::default(),
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        AftModel::fit_formula(
            "~ .",
            &tbl_i64.as_view(),
            "time",
            "event",
            AftFamily::Weibull,
            &AftConfig::default(),
        ),
        Err(SoError::InvalidInput(_))
    ));

    // 3. AftModel::fit_interval: upper = -Inf -> NonFiniteInput; p == 0 && !fit_intercept -> InvalidInput.
    let x_iv = mat_from_row_major(&[-1.0, 0.0, 1.0, 2.0], 4, 1).unwrap();
    assert!(matches!(
        AftModel::fit_interval(
            x_iv.as_ref(),
            &[1.0, 2.0, 3.0, 4.0],
            &[2.0, f64::NEG_INFINITY, 4.0, f64::INFINITY],
            AftFamily::Weibull,
            &AftConfig::default(),
        ),
        Err(SoError::NonFiniteInput { name, .. }) if name == "upper"
    ));

    let x_empty = Mat::<f64>::zeros(4, 0);
    assert!(matches!(
        AftModel::fit_interval(
            x_empty.as_ref(),
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 2.0, 3.0, f64::INFINITY],
            AftFamily::Weibull,
            &AftConfig::default().with_intercept(false),
        ),
        Err(SoError::InvalidInput(_))
    ));
}
