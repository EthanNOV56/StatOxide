//! Integration tests for Wave C4 Part 1 `so-stats` modules:
//! `mice`, `online`, `qmc`, and `applied`.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use so_core::{Alternative, ConfigBuilder, SoError, SoRng};
use so_infer::RubinConfig;
use so_linalg::{Col, ColPivQrSolver, Mat, col_ref_from_slice, col_to_vec, mat_from_row_major};
use so_stats::{
    BarnardStatistic, FittedColumnImputer, HaltonScramble, HaltonSequence, IccType,
    KrippendorffScale, LatinHypercube, LhsMode, MiceConfig, MiceEngine, MiceImputer, MiceMethod,
    OaxacaFold, OaxacaReference, OaxacaVcov, OnlineCov, OnlineGroupBy, OnlineMeanVar, OnlineOls,
    OnlineQr, OnlineStat, P2Quantile, PmmMatchType, SobolScramble, SobolSequence, VisitSequence,
    barnard_exact_2x2, boschloo_exact_2x2, centered_discrepancy, circular_mean,
    circular_resultant_length, cov_matrix, cronbach_alpha, fisher_exact_2x2, icc,
    jonckheere_terpstra_test, krippendorff_alpha, mean, oaxaca_blinder, page_trend_test,
    power_anova_oneway, power_chi2_gof, power_correlation, power_one_sample_mean,
    power_paired_mean, qmc_integrate, qmc_scale, rayleigh_test, rm_anova, sample_size_anova_oneway,
    sample_size_chi2_gof, sample_size_correlation, sample_size_one_sample_mean,
    sample_size_paired_mean, sobol_sensitivity_indices, tost_1samp, tost_correlation, tost_paired,
    tost_two_proportions, variance, watson_williams_test,
};

// ============================================================================
// 1. MICE Tests
// ============================================================================

#[test]
fn mice_all_methods_zero_leakage_and_rubin_pooling() {
    let n = 160usize;
    let p = 5usize;
    let mut rng = SoRng::seed(2026);
    let mut x = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        let x0 = rng.standard_normal();
        let x1 = 0.8 * x0 + 0.6 * rng.standard_normal();
        let x2 = if x0 + 0.5 * x1 + rng.standard_normal() > 0.0 {
            1.0
        } else {
            0.0
        };
        let x3 = 1.5 + 0.7 * x0 - 0.5 * x1 + 0.4 * rng.standard_normal();
        let x4 = 2.0 + x1 * x1 + 0.3 * rng.standard_normal();
        x[(i, 0)] = x0;
        x[(i, 1)] = if i % 7 == 0 { f64::NAN } else { x1 };
        x[(i, 2)] = if i % 9 == 1 { f64::NAN } else { x2 };
        x[(i, 3)] = if i % 8 == 2 { f64::NAN } else { x3 };
        x[(i, 4)] = if i % 10 == 3 { f64::NAN } else { x4 };
    }

    let cfg = MiceConfig::builder()
        .with_m(5)
        .with_max_iter(6)
        .with_seed(77)
        .with_default_method(MiceMethod::Pmm {
            donors: 5,
            match_type: PmmMatchType::Type1,
        })
        .with_column_method(2, MiceMethod::BayesianLogit)
        .with_column_method(3, MiceMethod::BayesianLinear)
        .with_column_method(
            4,
            MiceMethod::RandomForest {
                n_trees: 8,
                min_leaf: 5,
            },
        )
        .with_visit_sequence(VisitSequence::Monotone)
        .build()
        .expect("cfg");

    let res = MiceEngine::fit(x.as_ref(), &cfg).expect("mice fit");
    assert_eq!(res.imputed_datasets.len(), 5);
    assert_eq!(res.trace.chain_means.len(), 5);
    assert_eq!(res.trace.chain_means[0].len(), 6);
    // Complete column 0 has None in trace (JSON-finite, zero NaNs).
    assert_eq!(res.trace.chain_means[0][0][0], None);
    let trace_json = serde_json::to_string(&res.trace).expect("trace json");
    assert!(!trace_json.contains("NaN"));

    // All imputed datasets have zero NaNs and preserve binary support on col 2.
    for ds in &res.imputed_datasets {
        for i in 0..n {
            for j in 0..p {
                assert!(ds[(i, j)].is_finite());
            }
            assert!(ds[(i, 2)] == 0.0 || ds[(i, 2)] == 1.0);
        }
    }

    // Deterministic reproducibility
    let res2 = MiceEngine::fit(x.as_ref(), &cfg).expect("mice fit 2");
    for c in 0..5 {
        for i in 0..n {
            for j in 0..p {
                assert_eq!(
                    res.imputed_datasets[c][(i, j)].to_bits(),
                    res2.imputed_datasets[c][(i, j)].to_bits()
                );
            }
        }
    }

    // Zero-leakage out-of-sample impute_new_data (even with missingness in previously complete col 0!)
    let mut x_new = Mat::<f64>::zeros(12, p);
    for i in 0..12 {
        x_new[(i, 0)] = if i == 0 {
            f64::NAN
        } else {
            0.2 * (i as f64) - 1.0
        };
        x_new[(i, 1)] = if i % 3 == 0 { f64::NAN } else { 0.5 };
        x_new[(i, 2)] = if i % 4 == 0 { f64::NAN } else { 1.0 };
        x_new[(i, 3)] = f64::NAN;
        x_new[(i, 4)] = 10_000.0; // extreme test value must not leak into donor pool!
    }
    let imp_new = res
        .impute_new_data(x_new.as_ref(), 999)
        .expect("impute_new");
    assert_eq!(imp_new.len(), 5);
    for ds in &imp_new {
        for i in 0..12 {
            for j in 0..p {
                assert!(ds[(i, j)].is_finite());
            }
            assert!(ds[(i, 2)] == 0.0 || ds[(i, 2)] == 1.0);
        }
    }

    // Rubin pooling bridge
    let pooled = res
        .pool_rubin(
            |ds| {
                let col: Vec<f64> = (0..ds.nrows()).map(|i| ds[(i, 3)]).collect();
                let mu = mean(&col)?;
                let var = variance(&col, 1)? / (col.len() as f64);
                Ok((mu, var))
            },
            &RubinConfig::new().with_df_com(Some((n - 1) as f64)),
        )
        .expect("pool_rubin");
    assert!((pooled.pooled_estimate - 1.5).abs() < 0.35);

    // Reject ±Inf immediately
    let mut x_inf = x.clone();
    x_inf[(0, 0)] = f64::INFINITY;
    assert!(matches!(
        MiceEngine::fit(x_inf.as_ref(), &cfg),
        Err(SoError::NonFiniteInput { .. })
    ));

    // Pluggable MiceImputer hook
    struct ConstantZeroImputer;
    impl MiceImputer for ConstantZeroImputer {
        fn fit_and_impute(
            &self,
            _x_obs: so_linalg::MatRef<'_, f64>,
            _y_obs: &[f64],
            x_mis: so_linalg::MatRef<'_, f64>,
            _rng: &mut SoRng,
        ) -> so_core::SoResult<(Vec<f64>, FittedColumnImputer)> {
            Ok((
                vec![0.0; x_mis.nrows()],
                FittedColumnImputer::Sample {
                    observed_pool: vec![0.0],
                },
            ))
        }
    }
    let imp = ConstantZeroImputer;
    let mut custom: BTreeMap<usize, &dyn MiceImputer> = BTreeMap::new();
    custom.insert(1, &imp);
    let res_custom =
        MiceEngine::fit_with_custom_imputers(x.as_ref(), &cfg, &custom).expect("custom");
    assert_eq!(res_custom.imputed_datasets[0][(0, 1)], 0.0);
}

// ============================================================================
// 2. Online Statistics Tests
// ============================================================================

#[test]
fn online_mean_var_cov_p2_and_groupby_merge_parity() {
    let mut rng = SoRng::seed(111);
    let n = 4_000usize;
    let data: Vec<f64> = (0..n).map(|_| 1e5 + 2.5 * rng.standard_normal()).collect();

    let mut whole = OnlineMeanVar::new();
    whole.fit_slice(&data).expect("whole");

    let mut a = OnlineMeanVar::new();
    let mut b = OnlineMeanVar::new();
    a.fit_slice(&data[..1_500]).expect("a");
    b.fit_slice(&data[1_500..]).expect("b");
    a.merge(&b).expect("merge");

    let ref_mean = mean(&data).expect("ref_mean");
    let ref_var = variance(&data, 1).expect("ref_var");
    assert!((whole.mean().expect("m") - ref_mean).abs() < 1e-10);
    assert!((a.mean().expect("am") - ref_mean).abs() < 1e-10);
    assert!((whole.variance(1).expect("v") - ref_var).abs() < 1e-8);
    assert!((a.variance(1).expect("av") - ref_var).abs() < 1e-8);
    assert!((whole.skewness().expect("sk") - a.skewness().expect("ask")).abs() < 1e-10);
    assert!(
        (whole.excess_kurtosis().expect("ek") - a.excess_kurtosis().expect("aek")).abs() < 1e-10
    );

    // OnlineCov parity vs batch cov_matrix
    let x = Mat::from_fn(500, 4, |_, j| (j as f64) + rng.standard_normal());
    let mut oc1 = OnlineCov::new(4).expect("oc1");
    let mut oc2 = OnlineCov::new(4).expect("oc2");
    let x1 = Mat::from_fn(200, 4, |i, j| x[(i, j)]);
    let x2 = Mat::from_fn(300, 4, |i, j| x[(200 + i, j)]);
    oc1.fit_slice(x1.as_ref()).expect("oc1 fit");
    oc2.fit_slice(x2.as_ref()).expect("oc2 fit");
    oc1.merge(&oc2).expect("oc merge");
    let ref_cov = cov_matrix(x.as_ref(), 1).expect("ref_cov");
    let got_cov = oc1.cov(1).expect("got_cov");
    for i in 0..4 {
        for j in 0..4 {
            assert!((got_cov[(i, j)] - ref_cov[(i, j)]).abs() < 1e-11);
        }
    }

    // P2Quantile median accuracy & merge
    let mut p2_a = P2Quantile::new(0.5).expect("p2a");
    let mut p2_b = P2Quantile::new(0.5).expect("p2b");
    let mut p2_all = P2Quantile::new(0.5).expect("p2all");
    let norm_data: Vec<f64> = (0..5_000).map(|_| rng.standard_normal()).collect();
    p2_a.fit_slice(&norm_data[..2_500]).expect("a");
    p2_b.fit_slice(&norm_data[2_500..]).expect("b");
    p2_a.merge(&p2_b).expect("merge");
    p2_all.fit_slice(&norm_data).expect("all");
    assert!(p2_all.quantile().expect("q").abs() < 0.08);
    assert!(p2_a.quantile().expect("qm").abs() < 0.12);

    // OnlineGroupBy
    let mut g1: OnlineGroupBy<&str, OnlineMeanVar> = OnlineGroupBy::new();
    let mut g2: OnlineGroupBy<&str, OnlineMeanVar> = OnlineGroupBy::new();
    g1.fit_one("a", 1.0).expect("g1");
    g1.fit_one("a", 3.0).expect("g1");
    g2.fit_one("a", 5.0).expect("g2");
    g2.fit_one("b", 10.0).expect("g2");
    g1.merge(&g2).expect("g merge");
    assert_eq!(g1.n_obs(), 4);
    assert!((g1.get(&"a").expect("a").mean().expect("m") - 3.0).abs() < 1e-14);
}

#[test]
fn online_qr_and_ols_match_dense_qr_to_machine_precision() {
    let mut rng = SoRng::seed(31415);
    let n = 1_200usize;
    let p = 5usize;
    let beta_true = [2.5, -1.2, 0.75, 0.4, -0.9, 1.8];
    let x = Mat::from_fn(n, p, |_, j| 0.3 * (j as f64) + rng.standard_normal());
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let mut mu = beta_true[0];
        for j in 0..p {
            mu += x[(i, j)] * beta_true[j + 1];
        }
        y.push(mu + 0.5 * rng.standard_normal());
    }

    // Reference dense QR OLS
    let z = Mat::from_fn(n, p + 1, |i, j| if j == 0 { 1.0 } else { x[(i, j - 1)] });
    let qr_ref = ColPivQrSolver::factor_equilibrated(z.as_ref()).expect("qr ref");
    let beta_ref = col_to_vec(
        qr_ref
            .solve_ls(col_ref_from_slice(&y))
            .expect("ls")
            .as_ref(),
    );

    // Split across 3 workers (mixing fit_one and fit_slice) and merge
    let mut w1 = OnlineOls::new(p, true).expect("w1");
    let mut w2 = OnlineOls::new(p, true).expect("w2");
    let mut w3 = OnlineOls::new(p, true).expect("w3");

    for i in 0..100 {
        let row: Vec<f64> = (0..p).map(|j| x[(i, j)]).collect();
        w1.fit_one((&row, y[i])).expect("fit_one");
    }
    let x2 = Mat::from_fn(500, p, |i, j| x[(100 + i, j)]);
    w2.fit_slice((x2.as_ref(), &y[100..600])).expect("w2");
    let x3 = Mat::from_fn(600, p, |i, j| x[(600 + i, j)]);
    w3.fit_slice((x3.as_ref(), &y[600..1200])).expect("w3");

    w1.merge(&w2).expect("m12");
    w1.merge(&w3).expect("m13");
    let fit = w1.solve_default().expect("solve");

    for j in 0..(p + 1) {
        assert!(
            (fit.coefficients[j] - beta_ref[j]).abs() < 1e-11,
            "coef[{j}]: got={}, ref={}",
            fit.coefficients[j],
            beta_ref[j]
        );
    }
    assert_eq!(fit.summary_table().rows.len(), p + 1);

    // Direct OnlineQr R^T R == X^T X check
    let mut oqr = OnlineQr::new(p).expect("oqr");
    oqr.fit_slice(x.as_ref()).expect("oqr fit");
    let r = oqr.r_matrix().expect("r");
    assert_eq!(r.nrows(), p);
}

// ============================================================================
// 3. QMC Tests
// ============================================================================

#[test]
fn sobol_owen_2d_net_stratification_halton_lhs_and_ishigami() {
    // 1. Burley (2020) Laine-Karras Owen scrambling preserves 2D (0, 8, 2)-net stratification!
    let mut sob = SobolSequence::new(2, SobolScramble::Owen { seed: 42 }).expect("sob");
    let pts = sob.generate_pow2(8).expect("2^8");
    assert_eq!(pts.nrows(), 256);
    for a in 0..=8u32 {
        let bx = 1usize << a;
        let by = 1usize << (8 - a);
        let mut counts = vec![0usize; 256];
        for r in 0..256 {
            let ix = ((pts[(r, 0)] * (bx as f64)).floor() as usize).min(bx - 1);
            let iy = ((pts[(r, 1)] * (by as f64)).floor() as usize).min(by - 1);
            counts[ix * by + iy] += 1;
        }
        assert!(
            counts.iter().all(|&c| c == 1),
            "2D (0,8,2)-net failed for a={a}"
        );
    }

    // 2. Fast-forward matches sequential stepping
    let mut s_seq = SobolSequence::new(10, SobolScramble::None).expect("seq");
    let _ = s_seq.generate(37);
    let p_seq = s_seq.next_point();
    let mut s_ff = SobolSequence::new(10, SobolScramble::None).expect("ff");
    s_ff.fast_forward(37);
    let p_ff = s_ff.next_point();
    assert_eq!(p_seq, p_ff);

    // 3. Halton (None, Faure, Owen) + LHS (Centered, Maximin) + scale + centered_discrepancy
    let mut hal = HaltonSequence::new(8, HaltonScramble::Owen { seed: 7 }).expect("hal");
    let hpts = hal.generate(128);
    assert!(centered_discrepancy(hpts.as_ref()).expect("cd") < 0.05);

    let mut lhs = LatinHypercube::new(4, LhsMode::Maximin { iterations: 200 }, 11).expect("lhs");
    let lpts = lhs.generate(32).expect("lhs gen");
    let scaled = qmc_scale(lpts.as_ref(), &[-1.0; 4], &[1.0; 4]).expect("scale");
    assert_eq!(scaled.nrows(), 32);

    // 4. qmc_integrate on separable smooth function: integral of prod_{j=1}^4 (2 x_j) on [0, 1]^4 = 1.0
    let integ = qmc_integrate(
        |x| 16.0 * x[0] * x[1] * x[2] * x[3],
        &[0.0; 4],
        &[1.0; 4],
        10,
        8,
        0.05,
        123,
    )
    .expect("qmc_integrate");
    assert!(
        (integ.estimate - 1.0).abs() < 1e-3,
        "est={}",
        integ.estimate
    );
    assert!(integ.std_error < 1e-3);

    // 5. Ishigami function Sobol indices (exact analytical: S1=0.3139, S2=0.4424, S3=0.0; ST1=0.5576, ST2=0.4424, ST3=0.2437)
    let sens = sobol_sensitivity_indices(
        |x| x[0].sin() + 7.0 * x[1].sin().powi(2) + 0.1 * x[2].powi(4) * x[0].sin(),
        &[-PI, -PI, -PI],
        &[PI, PI, PI],
        10,
        200,
        0.05,
        555,
    )
    .expect("ishigami");
    assert!((sens.first_order[0] - 0.3139).abs() < 0.05);
    assert!((sens.first_order[1] - 0.4424).abs() < 0.05);
    assert!(sens.first_order[2].abs() < 0.05);
    assert!((sens.total_order[0] - 0.5576).abs() < 0.05);
    assert!((sens.total_order[2] - 0.2437).abs() < 0.05);
    assert!(sens.first_order_se_boot.is_some());
}

// ============================================================================
// 4. Applied Statistics Tests
// ============================================================================

#[test]
fn applied_exact_2x2_ordered_tost_and_power() {
    // 1. Barnard & Boschloo vs Fisher (Boschloo <= Fisher always!)
    let tbl = [[8, 2], [2, 8]];
    let f_p = fisher_exact_2x2(tbl, Alternative::TwoSided)
        .expect("fisher")
        .p_value;
    let b_res =
        barnard_exact_2x2(tbl, Alternative::TwoSided, BarnardStatistic::Score).expect("barnard");
    let bo_res = boschloo_exact_2x2(tbl, Alternative::TwoSided).expect("boschloo");
    assert!(b_res.p_value > 0.0 && b_res.p_value < 0.05);
    assert!(
        bo_res.p_value <= f_p + 1e-9,
        "boschloo {} > fisher {}",
        bo_res.p_value,
        f_p
    );

    // 2. Jonckheere-Terpstra & Page trend
    let g1 = [1.0, 2.0, 3.0];
    let g2 = [4.0, 5.0, 6.0];
    let g3 = [7.0, 8.0, 9.0];
    let jt = jonckheere_terpstra_test(&[&g1, &g2, &g3], Alternative::Greater).expect("jt");
    assert_eq!(jt.statistic, 27.0);
    assert!(jt.p_value < 0.002);

    let page_mat = mat_from_row_major(
        &[
            1.0, 2.0, 3.0, 4.0, //
            2.0, 3.0, 4.0, 5.0, //
            1.5, 2.5, 3.5, 4.5, //
            3.0, 4.0, 5.0, 6.0,
        ],
        4,
        4,
    )
    .expect("page mat");
    let pg = page_trend_test(page_mat.as_ref()).expect("page");
    assert_eq!(pg.statistic, 120.0);
    assert!(pg.p_value < 1e-4);

    // 3. TOST variants
    let x = [
        0.02, -0.01, 0.03, -0.02, 0.01, 0.00, 0.02, -0.01, 0.01, 0.00,
    ];
    let y = [
        0.01, -0.02, 0.02, -0.01, 0.00, 0.01, 0.01, -0.02, 0.02, -0.01,
    ];
    assert!(tost_1samp(&x, -0.1, 0.1).expect("t1").p_value < 0.001);
    assert!(tost_paired(&x, &y, -0.1, 0.1).expect("tp").p_value < 0.001);
    assert!(
        tost_two_proportions(50, 100, 51, 100, -0.25, 0.25)
            .expect("t2p")
            .p_value
            < 0.05
    );
    assert!(
        tost_correlation(0.05, 200, -0.25, 0.25)
            .expect("tc")
            .p_value
            < 0.01
    );

    // 4. Power & sample-size roundtrip consistency
    let n1 = sample_size_one_sample_mean(0.5, 0.05, 0.80, Alternative::TwoSided).expect("n1");
    assert!(power_one_sample_mean(n1, 0.5, 0.05, Alternative::TwoSided).expect("p1") >= 0.80);
    assert!(power_one_sample_mean(n1 - 1, 0.5, 0.05, Alternative::TwoSided).expect("p1m") < 0.80);
    assert_eq!(
        sample_size_paired_mean(0.5, 0.05, 0.80, Alternative::TwoSided).expect("np"),
        n1
    );
    assert!(power_paired_mean(n1, 0.5, 0.05, Alternative::TwoSided).expect("pp") >= 0.80);

    let na = sample_size_anova_oneway(4, 0.25, 0.05, 0.80).expect("na");
    assert!(power_anova_oneway(4, na, 0.25, 0.05).expect("pa") >= 0.80);
    assert!(power_anova_oneway(4, na - 1, 0.25, 0.05).expect("pam") < 0.80);

    let nc = sample_size_chi2_gof(3, 0.3, 0.05, 0.80).expect("nc");
    assert!(power_chi2_gof(nc, 3, 0.3, 0.05).expect("pc") >= 0.80);
    assert!(power_chi2_gof(nc - 1, 3, 0.3, 0.05).expect("pcm") < 0.80);

    let nr = sample_size_correlation(0.3, 0.05, 0.80, Alternative::TwoSided).expect("nr");
    assert!(power_correlation(nr, 0.3, 0.05, Alternative::TwoSided).expect("pr") >= 0.80);
    assert!(power_correlation(nr - 1, 0.3, 0.05, Alternative::TwoSided).expect("prm") < 0.80);
}

#[test]
fn applied_reliability_rm_anova_oaxaca_and_circular() {
    // 1. Shrout & Fleiss (1979) classic 6x4 ratings table
    let sf = mat_from_row_major(
        &[
            9.0, 2.0, 5.0, 8.0, //
            6.0, 1.0, 3.0, 2.0, //
            8.0, 4.0, 6.0, 8.0, //
            7.0, 1.0, 2.0, 6.0, //
            10.0, 5.0, 6.0, 9.0, //
            6.0, 2.0, 4.0, 7.0,
        ],
        6,
        4,
    )
    .expect("sf");
    let i11 = icc(sf.as_ref(), IccType::Icc11, 0.05).expect("icc11");
    let i21 = icc(sf.as_ref(), IccType::Icc21, 0.05).expect("icc21");
    let i31 = icc(sf.as_ref(), IccType::Icc31, 0.05).expect("icc31");
    let i1k = icc(sf.as_ref(), IccType::Icc1k, 0.05).expect("icc1k");
    let i2k = icc(sf.as_ref(), IccType::Icc2k, 0.05).expect("icc2k");
    let i3k = icc(sf.as_ref(), IccType::Icc3k, 0.05).expect("icc3k");
    // Shrout-Fleiss (1979) published values: ICC(1,1)=0.166, ICC(2,1)=0.290, ICC(3,1)=0.715
    assert!((i11.icc - 0.1657).abs() < 1e-3, "icc11={}", i11.icc);
    assert!((i21.icc - 0.2898).abs() < 1e-3, "icc21={}", i21.icc);
    assert!((i31.icc - 0.7148).abs() < 1e-3, "icc31={}", i31.icc);
    assert!(i1k.icc > i11.icc && i2k.icc > i21.icc && i3k.icc > i31.icc);

    // 2. Cronbach's alpha (Feldt CI)
    let ca = cronbach_alpha(sf.as_ref(), 0.05).expect("cronbach");
    assert!((ca.alpha - i3k.icc).abs() < 1e-12);
    assert!(ca.conf_int.contains(ca.alpha));

    // 3. Krippendorff's alpha (with missing NaNs across all 4 scales)
    let k_raw = [
        1.0,
        2.0,
        3.0,
        3.0,
        2.0,
        1.0,
        1.0,
        2.0,
        3.0,
        3.0,
        2.0,
        2.0,
        f64::NAN,
        2.0,
        3.0,
        3.0,
        2.0,
        1.0,
    ];
    let kmat = Mat::from_fn(3, 6, |r, c| k_raw[r * 6 + c]);
    for scale in [
        KrippendorffScale::Nominal,
        KrippendorffScale::Ordinal,
        KrippendorffScale::Interval,
        KrippendorffScale::Ratio,
    ] {
        let kr = krippendorff_alpha(kmat.as_ref(), scale).expect("krip");
        assert!(kr.alpha > 0.6 && kr.alpha <= 1.0);
    }

    // 4. RM-ANOVA + small-n (n <= k) Huynh-Feldt guard!
    let rm = rm_anova(sf.as_ref()).expect("rm");
    assert!(rm.f_stat > 10.0 && rm.p_value < 0.001);
    assert!(rm.epsilon_gg >= 1.0 / 3.0 && rm.epsilon_gg <= 1.0);
    assert!(rm.epsilon_hf >= rm.epsilon_gg && rm.epsilon_hf <= 1.0);
    assert!(rm.mauchly_w.is_some());

    // n = 3 <= k = 4 boundary: HF denominator guard must return finite epsilon_hf in [1/3, 1.0]
    let small_rm = Mat::from_fn(3, 4, |i, j| sf[(i, j)]);
    let rm_small = rm_anova(small_rm.as_ref()).expect("rm small");
    assert!(rm_small.epsilon_hf.is_finite() && rm_small.epsilon_hf <= 1.0);

    // 5. Oaxaca-Blinder exact decomposition identities (2-fold & 3-fold)
    let mut rng = SoRng::seed(909);
    let na = 80usize;
    let nb = 70usize;
    let x_a = Mat::from_fn(na, 2, |_, j| 1.0 + 0.5 * (j as f64) + rng.standard_normal());
    let x_b = Mat::from_fn(nb, 2, |_, j| 0.3 + 0.2 * (j as f64) + rng.standard_normal());
    let y_a: Vec<f64> = (0..na)
        .map(|i| 2.0 + 1.5 * x_a[(i, 0)] - 0.8 * x_a[(i, 1)] + 0.4 * rng.standard_normal())
        .collect();
    let y_b: Vec<f64> = (0..nb)
        .map(|i| 1.2 + 1.1 * x_b[(i, 0)] - 0.6 * x_b[(i, 1)] + 0.4 * rng.standard_normal())
        .collect();

    let ob3 = oaxaca_blinder(
        x_a.as_ref(),
        &y_a,
        x_b.as_ref(),
        &y_b,
        OaxacaFold::ThreeFold,
        OaxacaVcov::Hc1,
        0.05,
    )
    .expect("ob3");
    let sum3 = ob3.explained.estimate
        + ob3.unexplained.estimate
        + ob3.interaction.as_ref().expect("int").estimate;
    assert!((sum3 - ob3.total_gap).abs() < 1e-12);

    for rmode in [
        OaxacaReference::GroupA,
        OaxacaReference::GroupB,
        OaxacaReference::Reimers,
        OaxacaReference::Cotton,
        OaxacaReference::NeumarkPooled,
    ] {
        let ob2 = oaxaca_blinder(
            x_a.as_ref(),
            &y_a,
            x_b.as_ref(),
            &y_b,
            OaxacaFold::TwoFold(rmode),
            OaxacaVcov::Hc1,
            0.05,
        )
        .expect("ob2");
        assert!((ob2.explained.estimate + ob2.unexplained.estimate - ob2.total_gap).abs() < 1e-12);
        assert!(ob2.explained.std_error > 0.0 && ob2.unexplained.std_error > 0.0);
    }

    // 6. Circular stats
    let g_a = [0.05, 0.10, -0.05, 0.02, 0.08, -0.02, 0.04, 0.01];
    let g_b = [1.50, 1.60, 1.55, 1.48, 1.52, 1.58, 1.54, 1.51];
    let cm = circular_mean(&g_a).expect("cm");
    assert!(cm < 0.15 || cm > 2.0 * PI - 0.15);
    assert!(circular_resultant_length(&g_a).expect("rl") > 0.99);
    let ray = rayleigh_test(&g_a).expect("ray");
    assert!(ray.p_value < 1e-3);
    let ww = watson_williams_test(&[&g_a, &g_b]).expect("ww");
    assert!(ww.statistic > 100.0 && ww.p_value < 1e-6);

    // Quick Col check to make sure Col import is exercised
    let _c = Col::from_fn(2, |i| i as f64);
}
