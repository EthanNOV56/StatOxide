use so_core::SoRng;
use so_linalg::{Mat, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_tsa::{
    HawkesConfig, HawkesDecaySpec, HawkesProcess, HmmConfig, HmmEmission, HmmEmissionParams,
    HmmFit, HmmInitMethod, HmmModel,
};

fn mat_to_col_major(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

#[test]
fn hmm_gaussian_diag_and_full_recovery_monotone_and_layout_parity() {
    // True 2-state 2D correlated Gaussian HMM.
    let trans = Mat::from_fn(2, 2, |i, j| if i == j { 0.90 } else { 0.10 });
    let means = Mat::from_fn(2, 2, |k, d| {
        if k == 0 {
            if d == 0 { -2.5 } else { -1.5 }
        } else if d == 0 {
            2.5
        } else {
            1.5
        }
    });
    let cov0 = Mat::from_fn(2, 2, |i, j| if i == j { 0.6 } else { 0.25 });
    let cov1 = Mat::from_fn(2, 2, |i, j| if i == j { 0.8 } else { -0.30 });
    let truth = HmmFit {
        n_states: 2,
        emission: HmmEmission::GaussianFull { dim: 2 },
        start_prob: vec![0.5, 0.5],
        trans_mat: trans,
        emission_params: HmmEmissionParams::GaussianFull {
            means,
            covariances: vec![cov0, cov1],
        },
        log_likelihood: 0.0,
        map_objective: 0.0,
        n_free_params: 0,
        n_obs: 0,
        n_sequences: 1,
        aic: 0.0,
        bic: 0.0,
        n_iter: 0,
        converged: true,
        log_likelihood_history: Vec::new(),
    };

    let (obs, true_states) = truth.sample(600, 1234).expect("sample ok");

    // 1. GaussianFull fit + monotone ascent + Viterbi accuracy + row/col layout parity.
    let cfg_full = HmmConfig::new(2, HmmEmission::GaussianFull { dim: 2 })
        .with_n_init(4)
        .with_max_iter(150)
        .with_tol(1e-7)
        .with_seed(77);
    let fit_full = HmmModel::fit(obs.as_ref(), &cfg_full).expect("full fit ok");

    assert!(fit_full.converged);
    assert_eq!(fit_full.n_free_params, 1 + 2 + (4 + 6));
    assert!(fit_full.log_likelihood.is_finite());
    for w in fit_full.log_likelihood_history.windows(2) {
        let slack = 1e-9 * (1.0 + w[0].abs());
        assert!(
            w[1] + slack >= w[0],
            "EM MAP objective decreased: {} -> {}",
            w[0],
            w[1]
        );
    }

    // Check Viterbi decoding accuracy (up to state permutation).
    let pred_states = fit_full.predict(obs.as_ref()).expect("viterbi ok");
    let acc_direct = pred_states
        .iter()
        .zip(true_states.iter())
        .filter(|&(a, b)| a == b)
        .count() as f64
        / (true_states.len() as f64);
    let acc = acc_direct.max(1.0 - acc_direct);
    assert!(acc > 0.94, "expected Viterbi accuracy > 0.94, got {acc}");

    // Check score and predict_proba consistency.
    let scored = fit_full.score(obs.as_ref()).expect("score ok");
    assert!((scored - fit_full.log_likelihood).abs() < 1e-9);
    let gamma = fit_full.predict_proba(obs.as_ref()).expect("proba ok");
    for t in 0..obs.nrows() {
        let row_sum = gamma[(t, 0)] + gamma[(t, 1)];
        assert!((row_sum - 1.0).abs() < 1e-12);
    }

    // Row-major vs col-major exact layout parity.
    let row_buf = mat_to_row_major(obs.as_ref());
    let obs_row = mat_ref_row_major(&row_buf, obs.nrows(), 2).expect("row view");
    let col_buf = mat_to_col_major(&obs);
    let obs_col = mat_ref_col_major(&col_buf, obs.nrows(), 2).expect("col view");
    let fit_row = HmmModel::fit(obs_row, &cfg_full).expect("row fit");
    let fit_col = HmmModel::fit(obs_col, &cfg_full).expect("col fit");
    assert!((fit_row.log_likelihood - fit_col.log_likelihood).abs() < 1e-11);

    // 2. GaussianDiag fit + Serialize/Deserialize contract check.
    let cfg_diag = HmmConfig::new(2, HmmEmission::GaussianDiag { dim: 2 })
        .with_n_init(3)
        .with_seed(99);
    let fit_diag = HmmModel::fit(obs.as_ref(), &cfg_diag).expect("diag fit ok");
    assert_eq!(fit_diag.n_free_params, 1 + 2 + 8);
    assert!(fit_full.log_likelihood >= fit_diag.log_likelihood - 1e-6);

    fn assert_serde<T: serde::Serialize + serde::de::DeserializeOwned>(_: &T) {}
    assert_serde(&fit_full);
    assert_serde(&fit_diag);
}

#[test]
fn hmm_discrete_poisson_multi_sequence_and_t1_and_extreme_fallback() {
    // Discrete 2-state 3-symbol HMM across multiple variable-length sequences (including T = 1).
    let trans = Mat::from_fn(2, 2, |i, j| if i == j { 0.85 } else { 0.15 });
    let probs = Mat::from_fn(2, 3, |k, m| match (k, m) {
        (0, 0) => 0.75,
        (0, 1) => 0.20,
        (0, 2) => 0.05,
        (1, 0) => 0.05,
        (1, 1) => 0.20,
        _ => 0.75,
    });
    let truth_disc = HmmFit {
        n_states: 2,
        emission: HmmEmission::Discrete { n_symbols: 3 },
        start_prob: vec![0.6, 0.4],
        trans_mat: trans.clone(),
        emission_params: HmmEmissionParams::Discrete { probs },
        log_likelihood: 0.0,
        map_objective: 0.0,
        n_free_params: 0,
        n_obs: 0,
        n_sequences: 1,
        aic: 0.0,
        bic: 0.0,
        n_iter: 0,
        converged: true,
        log_likelihood_history: Vec::new(),
    };
    let (s1, _) = truth_disc.sample(150, 10).expect("s1");
    let (s2, _) = truth_disc.sample(100, 20).expect("s2");
    let (s3, _) = truth_disc.sample(1, 30).expect("s3 T=1");

    let cfg_disc = HmmConfig::new(2, HmmEmission::Discrete { n_symbols: 3 })
        .with_n_init(3)
        .with_dirichlet_prior(0.1)
        .with_seed(55);
    let fit_seqs = HmmModel::fit_sequences(&[s1.as_ref(), s2.as_ref(), s3.as_ref()], &cfg_disc)
        .expect("fit_sequences ok");
    assert_eq!(fit_seqs.n_sequences, 3);
    assert_eq!(fit_seqs.n_obs, 251);
    assert_eq!(fit_seqs.n_free_params, 1 + 2 + 4);
    assert!(fit_seqs.log_likelihood.is_finite());

    // Exact parity between fit_sequences and fit_concatenated.
    let concat = Mat::from_fn(251, 1, |i, _| {
        if i < 150 {
            s1[(i, 0)]
        } else if i < 250 {
            s2[(i - 150, 0)]
        } else {
            s3[(0, 0)]
        }
    });
    let fit_cat = HmmModel::fit_concatenated(concat.as_ref(), &[150, 100, 1], &cfg_disc)
        .expect("fit_concatenated ok");
    assert!((fit_seqs.log_likelihood - fit_cat.log_likelihood).abs() < 1e-12);

    // Poisson 2-state 2D count HMM.
    let rates = Mat::from_fn(2, 2, |k, d| {
        if k == 0 {
            if d == 0 { 1.5 } else { 2.0 }
        } else if d == 0 {
            10.0
        } else {
            14.0
        }
    });
    let truth_pois = HmmFit {
        n_states: 2,
        emission: HmmEmission::Poisson { dim: 2 },
        start_prob: vec![0.5, 0.5],
        trans_mat: trans,
        emission_params: HmmEmissionParams::Poisson { rates },
        log_likelihood: 0.0,
        map_objective: 0.0,
        n_free_params: 0,
        n_obs: 0,
        n_sequences: 1,
        aic: 0.0,
        bic: 0.0,
        n_iter: 0,
        converged: true,
        log_likelihood_history: Vec::new(),
    };
    let (p_obs, _) = truth_pois.sample(300, 88).expect("sample poisson");
    let cfg_pois = HmmConfig::new(2, HmmEmission::Poisson { dim: 2 })
        .with_init_method(HmmInitMethod::Quantile)
        .with_n_init(3)
        .with_seed(11);
    let fit_pois = HmmModel::fit(p_obs.as_ref(), &cfg_pois).expect("fit poisson ok");
    assert_eq!(fit_pois.n_free_params, 1 + 2 + 4);
    for w in fit_pois.log_likelihood_history.windows(2) {
        assert!(w[1] + 1e-9 * (1.0 + w[0].abs()) >= w[0]);
    }

    // Surgical catch #331 #2 counterexample: K=3 cyclic transition matrix with 1e-180 transitions
    // where scaled alpha_hat * beta_hat underflows to 0.0 -> must trigger logsumexp fallback cleanly!
    let eps = 1e-180_f64;
    let cyclic_a = Mat::from_fn(3, 3, |i, j| {
        if j == (i + 1) % 3 {
            1.0 - 2.0 * eps
        } else {
            eps
        }
    });
    let disc_b = Mat::from_fn(3, 3, |k, m| if k == m { 0.99 } else { 0.005 });
    let extreme_hmm = HmmFit {
        n_states: 3,
        emission: HmmEmission::Discrete { n_symbols: 3 },
        start_prob: vec![1.0, 0.0, 0.0],
        trans_mat: cyclic_a,
        emission_params: HmmEmissionParams::Discrete { probs: disc_b },
        log_likelihood: 0.0,
        map_objective: 0.0,
        n_free_params: 0,
        n_obs: 0,
        n_sequences: 1,
        aic: 0.0,
        bic: 0.0,
        n_iter: 0,
        converged: true,
        log_likelihood_history: Vec::new(),
    };
    // Sequence forcing an impossible-for-scaling hop back to state 0 at t=1 and state 2 at t=2.
    let tricky_seq = Mat::from_fn(4, 1, |t, _| [0.0, 0.0, 2.0, 1.0][t]);
    let gamma = extreme_hmm
        .predict_proba(tricky_seq.as_ref())
        .expect("logsumexp fallback must succeed without NaN");
    for t in 0..4 {
        let mut s = 0.0;
        for k in 0..3 {
            let v = gamma[(t, k)];
            assert!(v.is_finite() && (0.0..=1.0).contains(&v));
            s += v;
        }
        assert!((s - 1.0).abs() < 1e-12);
    }
    let ll = extreme_hmm
        .score(tricky_seq.as_ref())
        .expect("extreme score finite");
    assert!(ll.is_finite());
}

#[test]
fn hawkes_analytic_gradient_including_small_beta_cancellation_free() {
    // 2D, M=2 sum-of-exponentials Hawkes with one tiny beta_0 = 1e-6 (#331 #3 check!).
    let times = [0.2, 0.55, 1.1, 1.45, 2.3, 3.1, 4.0, 6.2, 8.8, 11.4];
    let dims = [0, 1, 0, 0, 1, 1, 0, 1, 0, 1];
    let t_end = 12.5;
    let mu = [0.4, 0.3];
    let alpha = vec![
        Mat::from_fn(2, 2, |i, j| if i == j { 0.35 } else { 0.12 }),
        Mat::from_fn(2, 2, |i, j| if i == j { 0.50 } else { 0.08 }),
    ];
    let beta = [1e-6, 1.75];

    let (ll, g_mu, g_alpha, g_beta) =
        HawkesProcess::log_likelihood_and_grad(&times, &dims, t_end, &mu, &alpha, &beta)
            .expect("analytic ll & grad ok");
    assert!(ll.is_finite());

    // Central finite-difference check on mu.
    let h = 1e-6;
    for i in 0..2 {
        let mut mu_p = mu;
        let mut mu_m = mu;
        mu_p[i] += h;
        mu_m[i] -= h;
        let (ll_p, _, _, _) =
            HawkesProcess::log_likelihood_and_grad(&times, &dims, t_end, &mu_p, &alpha, &beta)
                .expect("ll_p");
        let (ll_m, _, _, _) =
            HawkesProcess::log_likelihood_and_grad(&times, &dims, t_end, &mu_m, &alpha, &beta)
                .expect("ll_m");
        let fd = (ll_p - ll_m) / (2.0 * h);
        assert!(
            (g_mu[i] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
            "mu[{i}] grad mismatch: analytic={} fd={fd}",
            g_mu[i]
        );
    }

    // Central finite-difference check on alpha.
    for m in 0..2 {
        for i in 0..2 {
            for j in 0..2 {
                let mut a_p = alpha.clone();
                let mut a_m = alpha.clone();
                a_p[m][(i, j)] += h;
                a_m[m][(i, j)] -= h;
                let (ll_p, _, _, _) =
                    HawkesProcess::log_likelihood_and_grad(&times, &dims, t_end, &mu, &a_p, &beta)
                        .expect("ll_p");
                let (ll_m, _, _, _) =
                    HawkesProcess::log_likelihood_and_grad(&times, &dims, t_end, &mu, &a_m, &beta)
                        .expect("ll_m");
                let fd = (ll_p - ll_m) / (2.0 * h);
                assert!(
                    (g_alpha[m][(i, j)] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                    "alpha[{m}]({i},{j}) mismatch: analytic={} fd={fd}",
                    g_alpha[m][(i, j)]
                );
            }
        }
    }

    // Central finite-difference check on beta (including small beta_0 = 1e-6 with h_b = 1e-8!).
    for m in 0..2 {
        let hb = if m == 0 { 1e-8 } else { 1e-6 };
        let mut b_p = beta;
        let mut b_m = beta;
        b_p[m] += hb;
        b_m[m] -= hb;
        let (ll_p, _, _, _) =
            HawkesProcess::log_likelihood_and_grad(&times, &dims, t_end, &mu, &alpha, &b_p)
                .expect("ll_p");
        let (ll_m, _, _, _) =
            HawkesProcess::log_likelihood_and_grad(&times, &dims, t_end, &mu, &alpha, &b_m)
                .expect("ll_m");
        let fd = (ll_p - ll_m) / (2.0 * hb);
        assert!(
            (g_beta[m] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
            "beta[{m}] mismatch: analytic={} fd={fd}",
            g_beta[m]
        );
    }
}

#[test]
fn hawkes_simulate_fit_ogata_ks_univariate_and_bivariate() {
    // 1. Univariate Hawkes recovery + Ogata KS goodness-of-fit.
    let mu_true = [0.6];
    let a_true = vec![Mat::from_fn(1, 1, |_, _| 0.8)];
    let b_true = [1.6]; // branching ratio = 0.5
    let sim = HawkesProcess::simulate(&mu_true, &a_true, &b_true, 800.0, 20_000, 2026)
        .expect("simulate ok");
    assert!(!sim.truncated);
    assert!(sim.times.len() > 600);

    let cfg = HawkesConfig::default().with_n_restarts(3).with_seed(42);
    let fit = HawkesProcess::fit_univariate(&sim.times, Some(sim.t_end), &cfg).expect("fit ok");
    assert!(fit.is_stable);
    assert!(
        (fit.branching_ratio - 0.5).abs() < 0.12,
        "branching ratio recovery failed: {}",
        fit.branching_ratio
    );
    assert!(
        (fit.baseline[0] - 0.6).abs() < 0.15,
        "baseline recovery failed: {}",
        fit.baseline[0]
    );

    let gof = fit
        .ks_goodness_of_fit(&sim.times, &sim.dims)
        .expect("ogata ks ok");
    assert!(
        gof.pooled.p_value > 0.02,
        "correctly specified Hawkes should not fail Ogata KS: p={}",
        gof.pooled.p_value
    );

    // Intensity evaluation at event timestamps must be strictly >= baseline.
    let lam = fit
        .intensity_at(&sim.times[..10], &sim.times, &sim.dims)
        .expect("intensity_at ok");
    for r in 0..10 {
        assert!(lam[(r, 0)] >= fit.baseline[0] - 1e-12);
    }

    // 2. Bivariate Hawkes with fixed decays & sparse cross-excitation.
    let mu2 = [0.5, 0.4];
    let a2 = vec![Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => 0.6,
        (0, 1) => 0.3,
        (1, 0) => 0.0,
        _ => 0.5,
    })];
    let b2 = [1.5];
    let sim2 =
        HawkesProcess::simulate(&mu2, &a2, &b2, 500.0, 20_000, 909).expect("simulate bivariate ok");
    let cfg2 = HawkesConfig::default()
        .with_decay(HawkesDecaySpec::Fixed(vec![1.5]))
        .with_n_restarts(2);
    let fit2 = HawkesProcess::fit(&sim2.times, &sim2.dims, 2, Some(sim2.t_end), &cfg2)
        .expect("fit bivariate ok");
    assert_eq!(fit2.n_dims, 2);
    assert!(fit2.is_stable);
    assert!((fit2.branching_ratio - 0.4).abs() < 0.15);
    assert!(fit2.alpha[0][(1, 0)] < 0.20);

    // Misspecified regular clock events should fail Ogata KS under a Poisson/Hawkes fit.
    let mut rng = SoRng::seed(7);
    let regular_times: Vec<f64> = (1..=300)
        .map(|k| (k as f64) + 0.01 * rng.next_f64())
        .collect();
    let regular_dims = vec![0usize; regular_times.len()];
    let fit_reg =
        HawkesProcess::fit_univariate(&regular_times, Some(301.0), &cfg).expect("fit reg");
    let gof_reg = fit_reg
        .ks_goodness_of_fit(&regular_times, &regular_dims)
        .expect("gof reg");
    assert!(
        gof_reg.pooled.p_value < 1e-4,
        "regular grid must fail Ogata KS, got p={}",
        gof_reg.pooled.p_value
    );
}
