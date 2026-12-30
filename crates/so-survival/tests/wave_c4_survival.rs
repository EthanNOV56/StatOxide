//! Comprehensive Wave C4 integration tests for `so-survival`:
//! - `RandomSurvivalForest` (LogRank, LogRankScore, OOB C-index, VIMP, RowMajor parity)
//! - `CoxnetModel` & `cv_coxnet` (exact lambda_max, KKT optimality, Efron censored ties `#217 #1`, RowMajor parity)
//! - `MixtureCureModel` (Weibull Louis SEs, Cox zero-tail + bootstrap) & `survival_calibration`
//! - `SharedFrailtyCox` (Gamma telescoping small-theta + LogNormal Laplace/GHQ) & `AalenAdditiveModel`
//! - `TurnbullNpmle` (KM equivalence, right-unbounded guard `#217 #2`, EM vs EM-ICM)

use so_core::{ConfigBuilder, Predictable, SoRng};
use so_linalg::{Mat, mat_ref_row_major, mat_to_row_major};
use so_survival::{
    AalenAdditiveModel, AalenConfig, AalenWeightKind, CoxConfig, CoxPhModel, CoxnetConfig,
    CoxnetModel, CureLatency, CvCoxnetConfig, FrailtyDist, KaplanMeier, MixtureCureConfig,
    MixtureCureModel, RandomSurvivalForest, RsfSampleMode, RsfSplitRule, RsfSplitSearch,
    SharedFrailtyConfig, SharedFrailtyCox, SurvCalibMethod, TieMethod, TurnbullConfig,
    TurnbullNpmle, cv_coxnet, survival_calibration,
};

fn simulate_cox_data(
    n: usize,
    p: usize,
    beta: &[f64],
    censor_rate: f64,
    seed: u64,
) -> (Mat<f64>, Vec<f64>, Vec<bool>) {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut durations = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    for i in 0..n {
        let eta: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
        let t = rng.standard_exponential() / eta.exp();
        let c = rng.standard_exponential() / censor_rate;
        if t <= c {
            durations.push(t.max(1e-5));
            events.push(true);
        } else {
            durations.push(c.max(1e-5));
            events.push(false);
        }
    }
    (x, durations, events)
}

#[test]
fn rsf_logrank_and_logrank_score_vimp_and_row_major_parity() {
    let beta = [0.9, -0.8, 0.0, 0.0, 0.0, 0.0];
    let (x, durations, events) = simulate_cox_data(360, 6, &beta, 0.35, 1001);

    let cfg = RandomSurvivalForest::builder()
        .with_n_trees(60)
        .with_min_node_size(12)
        .with_split_rule(RsfSplitRule::LogRank)
        .with_split_search(RsfSplitSearch::Quantile { n_split: 24 })
        .with_sample_mode(RsfSampleMode::Subsample { fraction: 0.632 })
        .with_seed(77)
        .with_compute_vimp(true)
        .build()
        .expect("valid RSF config");

    let rsf1 = RandomSurvivalForest::fit(x.as_ref(), &durations, &events, &cfg).expect("RSF fit");
    let rsf2 = RandomSurvivalForest::fit(x.as_ref(), &durations, &events, &cfg).expect("RSF fit 2");

    // Bit-identical determinism across runs.
    let risk1 = rsf1.predict_risk(x.as_ref()).expect("predict_risk");
    let risk2 = rsf2.predict(&x).expect("Predictable::predict");
    assert_eq!(risk1.len(), x.nrows());
    for (a, b) in risk1.iter().zip(risk2.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // ColMajor vs RowMajor exact parity.
    let x_rm_buf = mat_to_row_major(x.as_ref());
    let x_rm = mat_ref_row_major(&x_rm_buf, x.nrows(), x.ncols()).expect("row major view");
    let rsf_rm = RandomSurvivalForest::fit(x_rm, &durations, &events, &cfg).expect("RSF RM fit");
    let risk_rm = rsf_rm.predict_risk(x_rm).expect("predict_risk RM");
    for (a, b) in risk1.iter().zip(risk_rm.iter()) {
        assert!((a - b).abs() <= 1e-12, "row-major drift: {a} vs {b}");
    }

    // OOB concordance and signal-vs-noise VIMP ordering.
    let oob_c = rsf1.oob_c_index.expect("OOB C-index");
    assert!(oob_c > 0.70, "expected strong OOB C-index, got {oob_c}");
    let vimp = rsf1.vimp.as_ref().expect("VIMP populated");
    assert_eq!(vimp.len(), 6);
    let min_signal = vimp[0].min(vimp[1]);
    let max_noise = vimp[2..].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        min_signal > max_noise + 0.01,
        "signal VIMP {min_signal:.4} should exceed noise {max_noise:.4}: {vimp:?}"
    );

    // CHF monotone non-decreasing, survival monotone non-increasing in [0, 1].
    let query_t = [0.2, 0.6, 1.5, 3.0];
    let chf = rsf1
        .predict_chf(x.as_ref(), Some(&query_t))
        .expect("predict_chf");
    let surv = rsf1
        .predict_survival(x.as_ref(), Some(&query_t))
        .expect("predict_survival");
    for i in 0..20 {
        for k in 0..(query_t.len() - 1) {
            assert!(chf[(i, k)] <= chf[(i, k + 1)] + 1e-12);
            assert!(surv[(i, k)] >= surv[(i, k + 1)] - 1e-12);
            assert!((0.0..=1.0).contains(&surv[(i, k)]));
        }
    }

    // LogRankScore + Bootstrap + Exact split search.
    let cfg_lrs = RandomSurvivalForest::builder()
        .with_n_trees(40)
        .with_min_node_size(12)
        .with_split_rule(RsfSplitRule::LogRankScore)
        .with_split_search(RsfSplitSearch::Exact)
        .with_sample_mode(RsfSampleMode::Bootstrap)
        .with_seed(99)
        .build()
        .expect("valid LRS config");
    let rsf_lrs =
        RandomSurvivalForest::fit(x.as_ref(), &durations, &events, &cfg_lrs).expect("LRS fit");
    assert!(
        rsf_lrs.oob_c_index.expect("LRS OOB C") > 0.68,
        "expected strong LRS OOB C-index"
    );
}

#[test]
fn coxnet_kkt_efron_censored_ties_and_cv_coxnet() {
    let mut beta = vec![0.0_f64; 12];
    beta[0] = 0.8;
    beta[1] = -0.7;
    beta[2] = 0.5;
    let (x, mut durations, events) = simulate_cox_data(350, 12, &beta, 0.35, 2002);
    // Discretize times to force heavy event + censored ties at the exact same tau_k (`#217 #1`).
    for t in &mut durations {
        *t = (*t * 4.0).ceil() / 4.0;
    }

    for tie in [TieMethod::Breslow, TieMethod::Efron] {
        let cfg = CoxnetConfig {
            l1_ratio: 0.8,
            n_lambdas: 30,
            tie_method: tie,
            tol: 1e-8,
            ..CoxnetConfig::default()
        };
        let fit = CoxnetModel::fit(x.as_ref(), &durations, &events, &cfg).expect("Coxnet fit");
        assert_eq!(fit.lambdas.len(), 30);
        // At lambda_max (idx 0), all penalized coefficients must be exactly 0.
        assert_eq!(fit.n_nonzero[0], 0);
        // Exact KKT optimality verified across all p features at every path point.
        for (k, &viol) in fit.kkt_violations.iter().enumerate() {
            assert!(
                viol <= 1e-5,
                "KKT violation too large for {tie:?} at idx {k}: {viol:.3e}"
            );
        }
        // Row-major parity.
        let x_rm_buf = mat_to_row_major(x.as_ref());
        let x_rm = mat_ref_row_major(&x_rm_buf, x.nrows(), x.ncols()).expect("RM");
        let fit_rm = CoxnetModel::fit(x_rm, &durations, &events, &cfg).expect("Coxnet RM fit");
        for k in 0..30 {
            for j in 0..12 {
                assert!(
                    (fit.coefficients[(j, k)] - fit_rm.coefficients[(j, k)]).abs() <= 1e-10,
                    "Coxnet row-major drift at ({j}, {k})"
                );
            }
        }
    }

    // Verify Efron Coxnet at lambda -> 0 matches unpenalized CoxPhModel Efron with censored ties!
    let x3 = Mat::from_fn(durations.len(), 3, |i, j| x[(i, j)]);
    let cox_ref = CoxPhModel::fit(
        x3.as_ref(),
        &durations,
        &events,
        &CoxConfig::default().with_tie_method(TieMethod::Efron),
    )
    .expect("CoxPh Efron ref");
    let net_small = CoxnetModel::fit(
        x3.as_ref(),
        &durations,
        &events,
        &CoxnetConfig {
            l1_ratio: 0.0,
            lambdas: Some(vec![1e-9]),
            tie_method: TieMethod::Efron,
            tol: 1e-10,
            max_iter: 400,
            ..CoxnetConfig::default()
        },
    )
    .expect("Coxnet small lambda Efron");
    let b_net = net_small.coefficients_at(0).expect("coefs");
    for j in 0..3 {
        assert!(
            (b_net[j] - cox_ref.coefficients[j]).abs() < 1e-4,
            "Efron censored-tie mismatch at j={j}: coxnet={} vs coxph={}",
            b_net[j],
            cox_ref.coefficients[j]
        );
    }

    // Stratified K-fold Verweij-van Houwelingen CV.
    let cv_cfg = CvCoxnetConfig {
        coxnet: CoxnetConfig {
            l1_ratio: 1.0,
            n_lambdas: 25,
            tie_method: TieMethod::Breslow,
            ..CoxnetConfig::default()
        },
        n_folds: 5,
        seed: 123,
    };
    let cv = cv_coxnet(x.as_ref(), &durations, &events, &cv_cfg).expect("cv_coxnet");
    assert!(cv.lambda_1se >= cv.lambda_min);
    assert!(cv.cvm.iter().all(|v| v.is_finite()));
    assert!(cv.cvsd.iter().all(|v| v.is_finite() && *v >= 0.0));
    let b_opt = cv
        .full_fit
        .coefficients_at(cv.best_idx)
        .expect("best coefs");
    assert!(b_opt[0] > 0.3 && b_opt[1] < -0.3 && b_opt[2] > 0.15);
}

#[test]
fn mixture_cure_weibull_cox_and_survival_calibration() {
    let n = 500;
    let mut rng = SoRng::seed(3003);
    let x = Mat::from_fn(n, 1, |_, _| rng.standard_normal());
    let z = Mat::from_fn(n, 1, |_, _| rng.standard_normal());
    let mut durations = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    for i in 0..n {
        let pi = 1.0 / (1.0 + (-(0.6 + 0.9 * z[(i, 0)])).exp());
        let uncured = rng.next_f64() < pi;
        let c = 1.5 + 4.5 * rng.next_f64();
        if uncured {
            let mu = 0.2 - 0.5 * x[(i, 0)];
            let sigma = 0.6;
            let t = (mu + sigma * rng.standard_exponential().ln()).exp();
            if t <= c {
                durations.push(t.max(1e-5));
                events.push(true);
            } else {
                durations.push(c);
                events.push(false);
            }
        } else {
            durations.push(c);
            events.push(false);
        }
    }

    // Weibull Mixture Cure with exact Louis observed Fisher SEs.
    let fit_w = MixtureCureModel::fit(
        x.as_ref(),
        z.as_ref(),
        &durations,
        &events,
        &MixtureCureConfig {
            latency: CureLatency::Weibull,
            max_iter: 400,
            tol: 1e-8,
            ..MixtureCureConfig::default()
        },
    )
    .expect("Weibull cure fit");
    assert!(fit_w.converged);
    assert!(fit_w.incidence_coef[1] > 0.3, "incidence slope positive");
    assert!(fit_w.latency_coef[1] < -0.15, "latency slope negative");
    assert!(
        fit_w
            .incidence_std_errors
            .iter()
            .all(|&s| s.is_finite() && s > 0.0)
    );
    assert!(
        fit_w
            .latency_std_errors
            .iter()
            .all(|&s| s.is_finite() && s > 0.0)
    );
    let surv_w = fit_w
        .predict_survival(x.as_ref(), z.as_ref(), &[0.5, 2.0, 20.0])
        .expect("predict_survival");
    assert!(surv_w[(0, 0)] >= surv_w[(0, 1)] && surv_w[(0, 1)] >= surv_w[(0, 2)]);

    // Cox Mixture Cure with Sy-Taylor zero-tail + bootstrap SEs.
    let fit_c = MixtureCureModel::fit(
        x.as_ref(),
        z.as_ref(),
        &durations,
        &events,
        &MixtureCureConfig {
            latency: CureLatency::Cox,
            max_iter: 200,
            tol: 1e-6,
            n_boot: 20,
            seed: 55,
            ..MixtureCureConfig::default()
        },
    )
    .expect("Cox cure fit");
    assert!(fit_c.incidence_coef[1] > 0.25);
    let lat_tail = fit_c
        .predict_latency_survival(x.as_ref(), &[fit_c.max_event_time + 1.0])
        .expect("zero tail");
    assert_eq!(lat_tail[(0, 0)], 0.0, "Sy-Taylor zero-tail constraint");

    // Survival calibration: well-calibrated vs miscalibrated predictions.
    let (xc, dc, ec) = simulate_cox_data(600, 2, &[0.7, -0.5], 0.3, 3004);
    let horizon = 1.0;
    let true_s: Vec<f64> = (0..600)
        .map(|i| {
            let eta = 0.7 * xc[(i, 0)] - 0.5 * xc[(i, 1)];
            (-horizon * eta.exp()).exp()
        })
        .collect();
    let cal_good = survival_calibration(&dc, &ec, &true_s, horizon, SurvCalibMethod::NaturalSpline)
        .expect("calib spline");
    assert!(
        (cal_good.slope - 1.0).abs() < 0.25,
        "slope={}",
        cal_good.slope
    );
    assert!(
        cal_good.intercept.abs() < 0.25,
        "intercept={}",
        cal_good.intercept
    );
    assert!(
        cal_good.ici < 0.06,
        "expected small ICI, got {}",
        cal_good.ici
    );
    assert!(cal_good.e50 <= cal_good.e90 && cal_good.e90 <= cal_good.e_max);

    let bad_s: Vec<f64> = true_s
        .iter()
        .map(|&s| (s * 0.5).clamp(0.01, 0.99))
        .collect();
    let cal_bad = survival_calibration(&dc, &ec, &bad_s, horizon, SurvCalibMethod::IpcwLoess)
        .expect("calib loess");
    assert!(
        cal_bad.ici > cal_good.ici + 0.05,
        "miscalibrated ICI ({}) should exceed well-calibrated ({})",
        cal_bad.ici,
        cal_good.ici
    );
}

#[test]
fn shared_frailty_gamma_lognormal_and_aalen_additive() {
    let n_clusters = 30;
    let m_per = 12;
    let n = n_clusters * m_per;
    let mut rng = SoRng::seed(4004);
    let x = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
    let mut durations = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut clusters = Vec::with_capacity(n);

    // True log-normal cluster frailty with variance ~ 0.8 (strong clustering).
    let cluster_u: Vec<f64> = (0..n_clusters)
        .map(|_| 0.9 * rng.standard_normal())
        .collect();
    for g in 0..n_clusters {
        for k in 0..m_per {
            let i = g * m_per + k;
            let eta = 0.6 * x[(i, 0)] - 0.5 * x[(i, 1)] + cluster_u[g];
            let t = rng.standard_exponential() / eta.exp();
            let c = rng.standard_exponential() / 0.25;
            clusters.push(g);
            if t <= c {
                durations.push(t.max(1e-5));
                events.push(true);
            } else {
                durations.push(c.max(1e-5));
                events.push(false);
            }
        }
    }

    let fit_g = SharedFrailtyCox::fit(
        x.as_ref(),
        &durations,
        &events,
        &clusters,
        &SharedFrailtyConfig {
            dist: FrailtyDist::Gamma,
            ..SharedFrailtyConfig::default()
        },
    )
    .expect("Gamma frailty fit");
    assert!(
        fit_g.frailty_variance > 0.25,
        "theta={}",
        fit_g.frailty_variance
    );
    assert!(fit_g.frailty_lr_p_value < 0.01);
    let tau = fit_g.kendall_tau.expect("Gamma Kendall tau");
    assert!((tau - fit_g.frailty_variance / (fit_g.frailty_variance + 2.0)).abs() < 1e-12);
    assert!(fit_g.coefficients[0] > 0.25 && fit_g.coefficients[1] < -0.2);
    assert!(fit_g.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));

    let fit_ln = SharedFrailtyCox::fit(
        x.as_ref(),
        &durations,
        &events,
        &clusters,
        &SharedFrailtyConfig {
            dist: FrailtyDist::LogNormal,
            use_ghq: true,
            n_quad: 15,
            ..SharedFrailtyConfig::default()
        },
    )
    .expect("LogNormal frailty fit");
    assert!(fit_ln.frailty_variance > 0.25);
    assert!(fit_ln.kendall_tau.is_none());
    assert!(fit_ln.coefficients[0] > 0.25 && fit_ln.coefficients[1] < -0.2);

    // Aalen additive hazard model: h(t | x) = 0.25 + 0.5 * x0 (x0 in [0, 1]).
    let n_a = 400;
    let x_a = Mat::from_fn(n_a, 2, |_, _| rng.next_f64());
    let mut dur_a = Vec::with_capacity(n_a);
    let mut ev_a = Vec::with_capacity(n_a);
    for i in 0..n_a {
        let rate = 0.25 + 0.5 * x_a[(i, 0)];
        let t = rng.standard_exponential() / rate;
        let c = rng.standard_exponential() / 0.2;
        if t <= c {
            dur_a.push(t.max(1e-5));
            ev_a.push(true);
        } else {
            dur_a.push(c.max(1e-5));
            ev_a.push(false);
        }
    }
    let aalen = AalenAdditiveModel::fit(
        x_a.as_ref(),
        &dur_a,
        &ev_a,
        &AalenConfig {
            weight_kind: AalenWeightKind::VarianceInverse,
            ..AalenConfig::default()
        },
    )
    .expect("Aalen fit");
    assert!(aalen.n_event_times > 100);
    let b_at_1 = aalen.cumulative_coef_at(1.0);
    assert!((b_at_1[0] - 0.25).abs() < 0.20, "B0(1)={}", b_at_1[0]);
    assert!((b_at_1[1] - 0.50).abs() < 0.25, "B1(1)={}", b_at_1[1]);
    assert!(aalen.p_values[1] < 0.05, "signal x0 significant");

    // RowMajor parity for Aalen.
    let x_a_rm_buf = mat_to_row_major(x_a.as_ref());
    let x_a_rm = mat_ref_row_major(&x_a_rm_buf, n_a, 2).expect("RM");
    let aalen_rm =
        AalenAdditiveModel::fit(x_a_rm, &dur_a, &ev_a, &AalenConfig::default()).expect("Aalen RM");
    let b_rm = aalen_rm.cumulative_coef_at(1.0);
    for j in 0..3 {
        assert!((b_at_1[j] - b_rm[j]).abs() <= 1e-12);
    }
}

#[test]
fn turnbull_npmle_km_equivalence_right_unbounded_and_em_icm() {
    // 1. Right-censored data with largest observation censored (right-unbounded p_{m-1} = +Inf).
    let durations = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0];
    let events = [
        true, true, false, true, false, true, true, false, true, false,
    ];
    let left: Vec<f64> = durations.to_vec();
    let right: Vec<f64> = durations
        .iter()
        .zip(events.iter())
        .map(|(&t, &e)| if e { t } else { f64::INFINITY })
        .collect();

    let km = KaplanMeier::fit(&durations, &events, None, 0.05).expect("KM fit");
    let tb = TurnbullNpmle::fit(&left, &right, None, &TurnbullConfig::default())
        .expect("Turnbull right-censored fit");
    assert!(tb.converged);
    assert!(tb.max_kkt_violation <= 1e-8);
    assert!(
        tb.intervals.last().expect("non-empty").right.is_infinite(),
        "rightmost interval must be right-unbounded"
    );

    for &t in &[0.5, 1.0, 2.0, 3.0, 5.0, 6.0, 10.0, 15.0] {
        let s_km = km.survival_at(t);
        let s_tb = tb.survival_at(t);
        let (lo, hi) = tb.survival_bounds_at(t);
        assert!(lo.is_finite() && hi.is_finite() && lo <= hi + 1e-12);
        assert!(
            (s_km - s_tb).abs() < 1e-6,
            "KM vs Turnbull mismatch at t={t}: km={s_km}, tb={s_tb}"
        );
    }

    // 2. General interval-censored + left-censored + right-censored dataset: EM-ICM vs pure EM.
    let ic_left = [0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let ic_right = [
        2.0,
        3.0,
        4.0,
        5.0,
        f64::INFINITY,
        6.0,
        7.0,
        8.0,
        f64::INFINITY,
        10.0,
        12.0,
        f64::INFINITY,
    ];
    let fit_icm = TurnbullNpmle::fit(
        &ic_left,
        &ic_right,
        None,
        &TurnbullConfig {
            max_iter: 500,
            tol: 1e-10,
            use_icm: true,
        },
    )
    .expect("Turnbull EM-ICM");
    let fit_em = TurnbullNpmle::fit(
        &ic_left,
        &ic_right,
        None,
        &TurnbullConfig {
            max_iter: 10_000,
            tol: 1e-6,
            use_icm: false,
        },
    )
    .expect("Turnbull pure EM");

    assert!(fit_icm.converged && fit_em.converged);
    assert!(
        fit_icm.iterations < fit_em.iterations,
        "EM-ICM ({}) should converge faster than pure EM ({})",
        fit_icm.iterations,
        fit_em.iterations
    );
    assert!(
        (fit_icm.log_likelihood - fit_em.log_likelihood).abs() < 1e-5,
        "EM-ICM ({}) vs EM ({}) log-likelihood mismatch",
        fit_icm.log_likelihood,
        fit_em.log_likelihood
    );
    let mass_sum: f64 = fit_icm.intervals.iter().map(|iv| iv.mass).sum();
    assert!((mass_sum - 1.0).abs() < 1e-10);
}
