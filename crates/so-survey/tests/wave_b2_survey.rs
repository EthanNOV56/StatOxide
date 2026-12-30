use so_core::{
    ConfigBuilder, MissingPolicy, OwnedColumn, PostEstimable, Predictable, SoError, SoRng, Table,
};
use so_infer::{InferenceRequest, InferenceVcov, Sample};
use so_linalg::{Mat, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_reg::{GlmFamily, GlmLink};
use so_survey::{
    CalibrationFun, FpcSpec, LonelyPsuPolicy, QuantileCiMethod, QuantileRule, RakeMargin,
    RaoScottTestMethod, ReplicateDesign, ReplicateMethod, SaeMethod, SurveyCoxConfig,
    SurveyCoxTieMethod, SurveyDesign, SurveyGlmConfig, calibrate_greg, calibrate_greg_replicates,
    post_stratify, post_stratify_replicates, rake, rake_replicates, sae_fay_herriot, svy_coxph,
    svy_glm, svy_glm_formula, svy_km, svy_mean, svy_quantile, svy_ratio, svy_total,
};

fn close(a: f64, b: f64, tol: f64, ctx: &str) {
    assert!(
        a.is_finite() && b.is_finite() && (a - b).abs() <= tol,
        "{ctx}: got {a:.15e}, expected {b:.15e}, diff={:.3e} > tol={tol:.3e}",
        (a - b).abs()
    );
}

#[test]
fn srs_and_stratified_fpc_exact_analytical_variance_and_deff() {
    // Unstratified SRS without replacement: n = 6, N = 60 => f = 0.1, w_i = 10.
    let y_vals = [10.0, 12.0, 15.0, 18.0, 20.0, 25.0];
    let n = y_vals.len();
    let design = SurveyDesign::builder(n)
        .with_weights(vec![10.0; n])
        .with_stage1_fpc(FpcSpec::PopulationSize(vec![60.0; n]))
        .build()
        .expect("srs design");

    let y_mat = Mat::from_fn(n, 1, |i, _| y_vals[i]);
    let mean_res = svy_mean(
        &design,
        y_mat.as_ref(),
        Some(vec!["y".to_owned()]),
        true,
        0.05,
    )
    .expect("svy_mean");
    let tot_res = svy_total(
        &design,
        y_mat.as_ref(),
        Some(vec!["y".to_owned()]),
        false,
        0.05,
    )
    .expect("svy_total");

    let mu = y_vals.iter().sum::<f64>() / (n as f64);
    let s2 = y_vals.iter().map(|&v| (v - mu).powi(2)).sum::<f64>() / ((n - 1) as f64);
    let f = (n as f64) / 60.0;
    let var_mu_exact = (1.0 - f) * s2 / (n as f64);
    let var_tot_exact = 60.0 * 60.0 * var_mu_exact;

    close(mean_res.estimates[0], mu, 1e-13, "SRS mean");
    close(mean_res.vcov[(0, 0)], var_mu_exact, 1e-13, "SRS mean var");
    close(mean_res.deff[0], 1.0, 1e-12, "SRS WOR deff == 1.0");
    close(mean_res.kish_n_eff, n as f64, 1e-12, "SRS Kish n_eff");
    assert_eq!(mean_res.df, n - 1);

    close(tot_res.estimates[0], 60.0 * mu, 1e-12, "SRS total");
    close(tot_res.vcov[(0, 0)], var_tot_exact, 1e-11, "SRS total var");
    close(tot_res.deff[0], 1.0 - f, 1e-12, "SRS WR deff == 1 - f");

    // WOR deff guard (#136 #3): when weights = 1.0 so N_hat == n_obs, WOR deff must be NaN (not inf/neg).
    let unit_w_design = SurveyDesign::srs(n, None).expect("unit weight srs");
    let res_wor = svy_mean(&unit_w_design, y_mat.as_ref(), None, true, 0.05).expect("wor mean");
    assert!(
        res_wor.deff[0].is_nan(),
        "WOR deff must be NaN when N_hat <= n_obs"
    );
}

#[test]
fn multistage_fpc_certainty_stage1_passes_100pct_stage2_variance() {
    // 2 stage-1 strata:
    // Stratum 0: 1 certainty PSU (N1 = 1 => f1 = 1.0), containing 4 stage-2 SSUs with f2 = 0.25.
    // Stratum 1: 2 stage-1 PSUs (N1 = 4 => f1 = 0.5), each containing 2 stage-2 SSUs with f2 = 0.5.
    let strata1 = vec![0, 0, 0, 0, 1, 1, 1, 1];
    let psu1 = vec![0, 0, 0, 0, 1, 1, 2, 2];
    let ssu2 = vec![0, 1, 2, 3, 0, 1, 0, 1];
    let fpc1 = vec![1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 4.0];
    let fpc2 = vec![16.0, 16.0, 16.0, 16.0, 4.0, 4.0, 4.0, 4.0];
    let weights = vec![4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0];
    let y = [1.0, 3.0, 5.0, 7.0, 2.0, 6.0, 4.0, 8.0];

    let design = SurveyDesign::builder(8)
        .with_ids(vec![psu1, ssu2])
        .with_strata(strata1)
        .with_weights(weights.clone())
        .with_fpc(vec![
            FpcSpec::PopulationSize(fpc1),
            FpcSpec::PopulationSize(fpc2),
        ])
        .build()
        .expect("2-stage design");

    let y_mat = Mat::from_fn(8, 1, |i, _| y[i]);
    let tot = svy_total(&design, y_mat.as_ref(), None, false, 0.05).expect("2-stage total");

    // Analytical 2-stage total variance:
    // z_i = w_i * y_i = [4, 12, 20, 28, 8, 24, 16, 32]
    // Stage 1:
    //   Stratum 0: certainty (f1=1) => V1_0 = 0
    //   Stratum 1: T_{1,0} = 32, T_{1,1} = 48, mean = 40 => (1 - 0.5) * (2/1) * (64 + 64) = 128.0
    // Stage 2:
    //   Parent cluster 0 (f1 = 1.0): z = [4, 12, 20, 28], mean = 16, ss = 144+16+16+144 = 320
    //     V2_0 = (1 - 0.25) * (4/3) * 320 = 320.0, multiplied by f1 = 1.0 => 320.0
    //   Parent cluster 1 (f1 = 0.5): z = [8, 24], mean = 16, ss = 128
    //     V2_1 = (1 - 0.5) * (2/1) * 128 = 128.0, multiplied by f1 = 0.5 => 64.0
    //   Parent cluster 2 (f1 = 0.5): z = [16, 32], mean = 24, ss = 128
    //     V2_2 = 128.0, multiplied by f1 = 0.5 => 64.0
    // Total = 128 + 320 + 64 + 64 = 576.0
    close(
        tot.vcov[(0, 0)],
        576.0,
        1e-11,
        "2-stage recursive svyrecvar",
    );
}

#[test]
fn all_four_lonely_psu_policies_and_adjust_grand_mean_order() {
    // Stratum 0: 1 certainty PSU (f=1.0), total T_0 = 100
    // Stratum 1: 2 regular PSUs (f=0.0), totals T_{1,0} = 10, T_{1,1} = 30 (mean=20, V_1 = 2 * 200 = 400)
    // Stratum 2: 1 lonely PSU (f=0.0), total T_{2,0} = 20
    // Grand PSU mean BEFORE zeroing certainty PSU = (100 + 10 + 30 + 20) / 4 = 40.0!
    // (If certainty were zeroed first, grand mean would be 15.0 — catching #136 #3!)
    let strata = vec![0, 1, 1, 2];
    let psu = vec![0, 1, 2, 3];
    let fpc = vec![1.0, 0.0, 0.0, 0.0];
    let z = Mat::from_fn(4, 1, |i, _| [100.0, 10.0, 30.0, 20.0][i]);

    // 1. Fail
    let d_fail = SurveyDesign::builder(4)
        .with_strata(strata.clone())
        .with_psu(psu.clone())
        .with_stage1_fpc(FpcSpec::SamplingFraction(fpc.clone()))
        .with_lonely_psu(LonelyPsuPolicy::Fail)
        .build()
        .expect("fail design");
    assert!(matches!(
        d_fail.taylor_vcov(z.as_ref()),
        Err(SoError::InsufficientObservations { .. })
    ));

    // 2. Certainty: lonely contributes 0 => V = V_1 = 400.0
    let d_cert = d_fail.with_lonely_psu(LonelyPsuPolicy::Certainty);
    let v_cert = d_cert.taylor_vcov(z.as_ref()).expect("certainty vcov");
    close(v_cert[(0, 0)], 400.0, 1e-12, "LonelyPsuPolicy::Certainty");

    // 3. Adjust: lonely contributes (1 - 0) * (20 - 40)^2 = 400 => V = 400 + 400 = 800.0
    let d_adj = d_fail.with_lonely_psu(LonelyPsuPolicy::Adjust);
    let v_adj = d_adj.taylor_vcov(z.as_ref()).expect("adjust vcov");
    close(
        v_adj[(0, 0)],
        800.0,
        1e-12,
        "LonelyPsuPolicy::Adjust grand-mean before certainty zero",
    );

    // 4. Average: H = 3 strata, 1 lonely (certainty stratum 0 is NOT lonely, V_0 = 0),
    //    so multiplier = 3 / (3 - 1) = 1.5 => V = 1.5 * (0 + 400) = 600.0
    let d_avg = d_fail.with_lonely_psu(LonelyPsuPolicy::Average);
    let v_avg = d_avg.taylor_vcov(z.as_ref()).expect("average vcov");
    close(v_avg[(0, 0)], 600.0, 1e-12, "LonelyPsuPolicy::Average");
}

#[test]
fn subset_domain_preserves_zeroed_psus_and_exact_degf() {
    // 2 strata, 3 PSUs each (6 PSUs total), 2 units per PSU (12 units).
    // Domain excludes ALL units in PSU 2 (stratum 0) so PSU 2 has structural zero total T = 0!
    let strata = vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
    let psu = vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5];
    let weights = vec![2.0; 12];
    let y = [
        10.0, 14.0, 12.0, 16.0, 100.0, 100.0, 8.0, 12.0, 14.0, 18.0, 20.0, 24.0,
    ];
    let mask = [
        true, true, true, true, false, false, true, true, true, true, true, true,
    ];

    let full = SurveyDesign::builder(12)
        .with_strata(strata)
        .with_psu(psu)
        .with_weights(weights)
        .build()
        .expect("full design");
    assert_eq!(full.degf(), 4); // 6 PSUs - 2 strata

    let dom = full.subset_domain(&mask).expect("subset_domain");
    assert_eq!(dom.n_obs(), 12); // NEVER drops rows!
    assert_eq!(dom.n_active(), 10);
    assert_eq!(dom.degf(), 3); // 5 active PSUs - 2 active strata

    let y_mat = Mat::from_fn(12, 1, |i, _| y[i]);
    let tot = svy_total(&dom, y_mat.as_ref(), None, false, 0.05).expect("domain total");

    // Exact domain total variance (including T_{0,2} = 0):
    // Stratum 0 PSU totals: T0 = 48, T1 = 56, T2 = 0 => mean = 104/3
    // V0 = (3/2) * ((48 - 104/3)^2 + (56 - 104/3)^2 + (0 - 104/3)^2) = 2752.0
    // Stratum 1 PSU totals: T3 = 40, T4 = 64, T5 = 88 => mean = 64
    // V1 = (3/2) * (576 + 0 + 576) = 1728.0
    // Total V = 4480.0 (naive row-dropping would give 64 + 1728 = 1792.0 — wildly wrong!).
    close(
        tot.vcov[(0, 0)],
        4480.0,
        1e-10,
        "subset_domain preserves empty PSU zero total",
    );
}

#[test]
fn replicates_brr_fay_jk1_jkn_raowu_and_taylor_exact_equivalence() {
    // 3 strata, 2 PSUs per stratum, 2 units per PSU (12 units), no FPC.
    // For any linear total/mean, BRR, Fay(rho=0.3), and JKn MUST equal Taylor variance to 1e-11!
    let strata = vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
    let psu = vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5];
    let weights = vec![3.0, 5.0, 2.0, 4.0, 6.0, 1.5, 3.5, 2.5, 4.0, 2.0, 5.0, 3.0];
    let y = Mat::from_fn(12, 2, |i, j| {
        if j == 0 {
            10.0 + (i as f64) * 1.7 + ((i % 3) as f64) * 2.3
        } else {
            5.0 + (i as f64) * 0.9
        }
    });

    let design = SurveyDesign::builder(12)
        .with_strata(strata)
        .with_psu(psu)
        .with_weights(weights)
        .build()
        .expect("brr design");

    let taylor_tot = svy_total(&design, y.as_ref(), None, false, 0.05).expect("taylor total");

    for method in [
        ReplicateMethod::Brr,
        ReplicateMethod::Fay { rho: 0.3 },
        ReplicateMethod::Fay { rho: 0.5 },
        ReplicateMethod::Jkn,
    ] {
        let rep = ReplicateDesign::from_design(&design, method).expect("rep design");
        let rep_tot = rep.svy_total(y.as_ref(), None, 0.05).expect("rep total");
        for a in 0..2 {
            close(
                rep_tot.estimates[a],
                taylor_tot.estimates[a],
                1e-11,
                &format!("{method:?} total point"),
            );
            for b in 0..2 {
                close(
                    rep_tot.vcov[(a, b)],
                    taylor_tot.vcov[(a, b)],
                    1e-10,
                    &format!("{method:?} total vcov({a},{b})"),
                );
            }
        }
    }

    // Unstratified JK1 exact equivalence with Taylor total variance (including FPC!).
    let unstrat = SurveyDesign::builder(6)
        .with_psu(vec![0, 1, 2, 3, 4, 5])
        .with_weights(vec![4.0, 5.0, 6.0, 3.0, 7.0, 2.0])
        .with_stage1_fpc(FpcSpec::SamplingFraction(vec![0.2; 6]))
        .build()
        .expect("unstrat design");
    let y6 = Mat::from_fn(6, 1, |i, _| [3.0, 8.0, 5.0, 11.0, 2.0, 9.0][i]);
    let t6 = svy_total(&unstrat, y6.as_ref(), None, false, 0.05).expect("t6");
    let jk1 = ReplicateDesign::from_design(&unstrat, ReplicateMethod::Jk1).expect("jk1");
    let r6 = jk1.svy_total(y6.as_ref(), None, 0.05).expect("r6");
    close(
        r6.vcov[(0, 0)],
        t6.vcov[(0, 0)],
        1e-10,
        "JK1 == Taylor with FPC",
    );

    // Rao-Wu-Yue bootstrap determinism + non-negativity + mse toggle + custom from_weights.
    let rw1 = ReplicateDesign::from_design(
        &design,
        ReplicateMethod::RaoWuBootstrap {
            n_replicates: 64,
            seed: 42,
        },
    )
    .expect("rw1");
    let rw2 = ReplicateDesign::from_design(
        &design,
        ReplicateMethod::RaoWuBootstrap {
            n_replicates: 64,
            seed: 42,
        },
    )
    .expect("rw2");
    for i in 0..12 {
        for r in 0..64 {
            assert_eq!(
                rw1.rep_weights()[(i, r)].to_bits(),
                rw2.rep_weights()[(i, r)].to_bits()
            );
            assert!(rw1.rep_weights()[(i, r)] >= 0.0);
        }
    }
    let rw_mse_true = rw1.svy_mean(y.as_ref(), None, 0.05).expect("rw mse true");
    let rw_mse_false = rw1
        .with_mse(false)
        .svy_mean(y.as_ref(), None, 0.05)
        .expect("rw mse false");
    assert!(rw_mse_true.vcov[(0, 0)] >= rw_mse_false.vcov[(0, 0)] - 1e-14);

    // Custom from_weights matches cloned BRR design.
    let brr = ReplicateDesign::from_design(&design, ReplicateMethod::Brr).expect("brr");
    let custom = ReplicateDesign::from_weights(
        brr.weights().to_vec(),
        brr.rep_weights().to_owned_mat(),
        brr.scale(),
        brr.rscales().to_vec(),
        brr.mse(),
        brr.df(),
    )
    .expect("custom rep");
    let num_mat = Mat::from_fn(12, 1, |i, _| y[(i, 0)]);
    let den_mat = Mat::from_fn(12, 1, |i, _| y[(i, 1)]);
    let c_res = custom
        .svy_ratio(num_mat.as_ref(), den_mat.as_ref(), None, 0.05)
        .expect("custom ratio");
    let t_rat = svy_ratio(&design, num_mat.as_ref(), den_mat.as_ref(), None, 0.05)
        .expect("taylor svy_ratio");
    close(
        c_res.estimates[0],
        t_rat.estimates[0],
        1e-13,
        "svy_ratio point match",
    );
    assert!(c_res.std_errors[0] > 0.0 && t_rat.std_errors[0] > 0.0);
}

#[test]
fn calibration_post_stratify_rake_greg_linear_raking_logit_and_variance_reduction() {
    let mut rng = SoRng::seed(909);
    let n = 40usize;
    let strata: Vec<usize> = (0..n).map(|i| i / 20).collect();
    let psu: Vec<usize> = (0..n).map(|i| i / 4).collect(); // 5 PSUs per stratum
    let weights: Vec<f64> = (0..n).map(|_| 8.0 + 4.0 * rng.next_f64()).collect();
    let design = SurveyDesign::builder(n)
        .with_strata(strata)
        .with_psu(psu)
        .with_weights(weights)
        .build()
        .expect("cal design");

    // Auxiliary matrix X_cal = [1, x_aux] where y is strongly correlated with x_aux.
    let x_aux = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            ((i % 10) as f64) * 0.5 + 1.0
        }
    });
    let y_corr = Mat::from_fn(n, 1, |i, _| {
        2.0 + 3.0 * x_aux[(i, 1)] + 0.1 * rng.standard_normal()
    });
    let mut cur_totals = [0.0_f64; 2];
    for i in 0..n {
        cur_totals[0] += design.weights()[i] * x_aux[(i, 0)];
        cur_totals[1] += design.weights()[i] * x_aux[(i, 1)];
    }
    let pop_totals = [cur_totals[0] * 1.05, cur_totals[1] * 1.03];

    let raw_tot_y = svy_total(&design, y_corr.as_ref(), None, false, 0.05).expect("raw tot y");

    for cal_fun in [
        CalibrationFun::Linear,
        CalibrationFun::Raking,
        CalibrationFun::Logit {
            lower: 0.5,
            upper: 2.0,
        },
    ] {
        let cal = calibrate_greg(&design, x_aux.as_ref(), &pop_totals, cal_fun, 100, 1e-12)
            .expect("calibrate_greg");
        assert!(cal.is_calibrated());

        // 1. Calibrated totals match pop_totals to < 1e-10 relative.
        let aux_tot = svy_total(&cal, x_aux.as_ref(), None, false, 0.05).expect("cal aux tot");
        close(
            aux_tot.estimates[0],
            pop_totals[0],
            1e-9 * (1.0 + pop_totals[0].abs()),
            &format!("{cal_fun:?} T_0"),
        );
        close(
            aux_tot.estimates[1],
            pop_totals[1],
            1e-9 * (1.0 + pop_totals[1].abs()),
            &format!("{cal_fun:?} T_1"),
        );
        // 2. Post-calibration variance of calibrated auxiliary totals is exact zero!
        assert!(
            aux_tot.vcov[(0, 0)] < 1e-18 && aux_tot.vcov[(1, 1)] < 1e-18,
            "{cal_fun:?} auxiliary variance must vanish, got {:?}",
            (aux_tot.vcov[(0, 0)], aux_tot.vcov[(1, 1)])
        );
        // 3. Logit weight ratios strictly obey (lower, upper).
        if let CalibrationFun::Logit { lower, upper } = cal_fun {
            for i in 0..n {
                let g = cal.weights()[i] / design.weights()[i];
                assert!(
                    g > lower && g < upper,
                    "Logit ratio g={g} outside ({lower}, {upper})"
                );
            }
        }
        // 4. Strongly correlated outcome sees huge post-calibration variance reduction.
        let cal_tot_y = svy_total(&cal, y_corr.as_ref(), None, false, 0.05).expect("cal tot y");
        assert!(
            cal_tot_y.vcov[(0, 0)] < 0.05 * raw_tot_y.vcov[(0, 0)],
            "{cal_fun:?} failed variance reduction: cal={} vs raw={}",
            cal_tot_y.vcov[(0, 0)],
            raw_tot_y.vcov[(0, 0)]
        );
    }

    // Post-stratification & raking + replicate re-calibration.
    let ps_codes: Vec<usize> = (0..n).map(|i| i % 2).collect();
    let ps_targets = [220.0, 240.0];
    let ps_des = post_stratify(&design, &ps_codes, &ps_targets).expect("post_stratify");
    let ones = Mat::from_fn(n, 1, |_, _| 1.0);
    let ps_tot = svy_total(&ps_des, ones.as_ref(), None, false, 0.05).expect("ps tot");
    close(ps_tot.estimates[0], 460.0, 1e-10, "post_stratify total N");
    assert!(ps_tot.vcov[(0, 0)] < 1e-18, "post_stratify N variance == 0");

    let m1: Vec<usize> = (0..n).map(|i| i % 2).collect();
    let m2: Vec<usize> = (0..n).map(|i| (i / 2) % 2).collect();
    let margins = vec![
        RakeMargin::new(m1, vec![210.0, 250.0]),
        RakeMargin::new(m2, vec![200.0, 260.0]),
    ];
    let raked = rake(&design, &margins, 100, 1e-10).expect("rake");
    let raked_tot = svy_total(&raked, ones.as_ref(), None, false, 0.05).expect("raked tot");
    close(raked_tot.estimates[0], 460.0, 1e-9, "rake total N");
    assert!(raked_tot.vcov[(0, 0)] < 1e-12, "rake N variance vanishes");

    // Replicate re-calibration.
    let rep = ReplicateDesign::from_design(&design, ReplicateMethod::Jkn).expect("jkn");
    let rep_ps = post_stratify_replicates(&rep, &ps_codes, &ps_targets).expect("rep ps");
    let rep_ps_tot = rep_ps
        .svy_total(ones.as_ref(), None, 0.05)
        .expect("rep ps tot");
    close(rep_ps_tot.estimates[0], 460.0, 1e-10, "rep ps total");
    assert!(rep_ps_tot.vcov[(0, 0)] < 1e-18, "rep ps total var == 0");

    let rep_rk = rake_replicates(&rep, &margins, 100, 1e-10).expect("rep rake");
    let rep_rk_tot = rep_rk
        .svy_total(ones.as_ref(), None, 0.05)
        .expect("rep rake tot");
    close(rep_rk_tot.estimates[0], 460.0, 1e-9, "rep rake total");
    assert!(rep_rk_tot.vcov[(0, 0)] < 1e-16, "rep rake total var == 0");

    let rep_cal = calibrate_greg_replicates(
        &rep,
        x_aux.as_ref(),
        &pop_totals,
        CalibrationFun::Linear,
        50,
        1e-10,
    )
    .expect("rep cal greg");
    let rep_cal_tot = rep_cal
        .svy_total(x_aux.as_ref(), None, 0.05)
        .expect("rep cal tot");
    assert!(rep_cal_tot.vcov[(0, 0)] < 1e-16 && rep_cal_tot.vcov[(1, 1)] < 1e-16);
}

#[test]
fn svy_quantile_math_hf7_woodruff_betawald_and_df_zero_guard() {
    // Equal-weight design: Hf7 must match Hyndman-Fan Type 7 exactly.
    let y = vec![1.0, 2.0, 2.0, 4.0, 5.0, 7.0, 9.0, 12.0];
    let n = y.len();
    let design = SurveyDesign::srs(n, None).expect("srs");

    let q_math = svy_quantile(
        &design,
        &y,
        &[0.25, 0.5, 0.75],
        QuantileRule::Math,
        QuantileCiMethod::Woodruff,
        0.05,
    )
    .expect("q_math");
    close(q_math.quantiles[0], 2.0, 1e-14, "math q25 tie");
    close(q_math.quantiles[1], 4.0, 1e-14, "math q50");
    close(q_math.quantiles[2], 7.0, 1e-14, "math q75");

    let q_hf7 = svy_quantile(
        &design,
        &y,
        &[0.5],
        QuantileRule::Hf7,
        QuantileCiMethod::BetaWald,
        0.05,
    )
    .expect("q_hf7 beta");
    // R7 median of 8 values = midpoint of y_(4)=4 and y_(5)=5 => 4.5.
    close(q_hf7.quantiles[0], 4.5, 1e-14, "hf7 equal-weight R7 median");
    assert!(q_hf7.conf_int[0].lower <= q_hf7.quantiles[0]);
    assert!(q_hf7.conf_int[0].upper >= q_hf7.quantiles[0]);
    assert!(!q_hf7.summary().to_markdown().is_empty());

    // Guard df == 0 (#136 #3).
    let df0_design = SurveyDesign::builder(4)
        .with_psu(vec![0, 0, 0, 0])
        .with_lonely_psu(LonelyPsuPolicy::Certainty)
        .build()
        .expect("df0 design");
    assert_eq!(df0_design.degf(), 0);
    assert!(matches!(
        svy_quantile(
            &df0_design,
            &[1.0, 2.0, 3.0, 4.0],
            &[0.5],
            QuantileRule::Math,
            QuantileCiMethod::BetaWald,
            0.05
        ),
        Err(SoError::InsufficientObservations { .. })
    ));
}

#[test]
fn svy_glm_intercept_equals_svy_mean_plus_rao_scott_formula_and_autoinfer() {
    let mut rng = SoRng::seed(2026);
    let n = 80usize;
    let strata: Vec<usize> = (0..n).map(|i| i / 40).collect();
    let psu: Vec<usize> = (0..n).map(|i| i / 4).collect(); // 10 PSUs per stratum => df = 18
    let weights: Vec<f64> = (0..n).map(|_| 2.0 + 3.0 * rng.next_f64()).collect();
    let design = SurveyDesign::builder(n)
        .with_strata(strata)
        .with_psu(psu)
        .with_weights(weights)
        .build()
        .expect("glm design");

    let x1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 3.0 + 1.5 * x1[i] - 0.8 * x2[i] + 0.6 * rng.standard_normal())
        .collect();

    // 1. Intercept-only Gaussian svy_glm MUST match svy_mean point estimate, SE, and df_resid to 1e-12!
    let x_int = Mat::from_fn(n, 1, |_, _| 1.0);
    let y_col = Mat::from_fn(n, 1, |i, _| y[i]);
    let mean_res = svy_mean(&design, y_col.as_ref(), None, false, 0.05).expect("svy_mean");
    let glm_int = svy_glm(
        &design,
        x_int.as_ref(),
        &y,
        &SurveyGlmConfig::new(GlmFamily::Gaussian),
    )
    .expect("svy_glm intercept");
    close(
        glm_int.coefficients[0],
        mean_res.estimates[0],
        1e-12,
        "svy_glm(1) == svy_mean est",
    );
    close(
        glm_int.std_errors[0],
        mean_res.std_errors[0],
        1e-12,
        "svy_glm(1) == svy_mean se",
    );
    close(
        glm_int.df_resid,
        mean_res.df as f64,
        1e-12,
        "svy_glm(1) df_resid == degf",
    );

    // 2. Formula GLM + Predictable + PostEstimable + Rao-Scott (q=1 and q=2, WorkingWald & WorkingLrt).
    let tbl = Table::from_columns([
        ("y", OwnedColumn::F64(y.clone())),
        ("x1", OwnedColumn::F64(x1.clone())),
        ("x2", OwnedColumn::F64(x2.clone())),
    ])
    .expect("table");
    let fit = svy_glm_formula(
        &design,
        "y ~ x1 + x2",
        &tbl.as_view(),
        &SurveyGlmConfig::new(GlmFamily::Gaussian),
        MissingPolicy::Raise,
    )
    .expect("svy_glm_formula");
    assert!(fit.converged);
    assert_eq!(fit.param_names().len(), 3);
    assert_eq!(fit.param_vcov_row_major().expect("vcov rm").len(), 9);
    assert_eq!(fit.residual_df(), Some(design.degf() as f64 - 2.0));
    assert!(!fit.summary().to_markdown().is_empty());

    let x_mat = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => x1[i],
        _ => x2[i],
    });
    let preds = fit.predict(&x_mat.as_ref()).expect("predict");
    assert_eq!(preds.len(), n);

    let rs1_wald = fit
        .rao_scott_test(
            &design,
            x_mat.as_ref(),
            &y,
            &[1],
            RaoScottTestMethod::WorkingWald,
        )
        .expect("rs q=1 wald");
    assert!(!rs1_wald.used_saddlepoint); // Exact F(1, nu) for q == 1!
    assert!(rs1_wald.p_value < 1e-6);

    let rs2_wald = fit
        .rao_scott_test(
            &design,
            x_mat.as_ref(),
            &y,
            &[1, 2],
            RaoScottTestMethod::WorkingWald,
        )
        .expect("rs q=2 wald");
    assert!(rs2_wald.p_value < 1e-6);
    close(
        rs2_wald.df_denom,
        fit.df_resid,
        1e-12,
        "pFsum denominator df == df_resid",
    );

    let rs2_lrt = fit
        .rao_scott_test(
            &design,
            x_mat.as_ref(),
            &y,
            &[1, 2],
            RaoScottTestMethod::WorkingLrt,
        )
        .expect("rs q=2 lrt");
    assert!(rs2_lrt.p_value < 1e-6);

    // 3. Binomial & Poisson families.
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            if 0.2 + 0.8 * x1[i] + rng.standard_normal() > 0.0 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let fit_bin = svy_glm(
        &design,
        x_mat.as_ref(),
        &y_bin,
        &SurveyGlmConfig::new(GlmFamily::Binomial).with_link(GlmLink::Logit),
    )
    .expect("binomial svy_glm");
    assert!(fit_bin.converged);

    // 4. AutoInfer 2.0 bridge (`to_estimate` / `to_estimate_vec` / `infer_linearized` / `linear_contrast`).
    let unit_ids: Vec<i64> = (0..n as i64).collect();
    let sample = Sample::new(&unit_ids, None).expect("sample");
    let est_vec = fit.to_estimate_vec(&sample).expect("to_estimate_vec");
    assert_eq!(est_vec.len(), 3);
    let est0 = fit.to_estimate(&sample, 0).expect("to_estimate");
    let inf_hc0 = est0
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .expect("hc0");
    assert!(inf_hc0.std_error.expect("se") > 0.0);

    let lin = design
        .infer_linearized(
            &fit.coefficients,
            fit.scores.as_ref(),
            Some(fit.col_names.clone()),
            0.05,
        )
        .expect("infer_linearized");
    let contrast = lin
        .linear_contrast(&design, &[0.0, 1.0, -1.0], Some("x1 - x2".to_owned()), 0.05)
        .expect("contrast");
    close(
        contrast.estimates[0],
        fit.coefficients[1] - fit.coefficients[2],
        1e-13,
        "linear contrast point",
    );
    let expected_var = fit.vcov[(1, 1)] + fit.vcov[(2, 2)] - 2.0 * fit.vcov[(1, 2)];
    close(
        contrast.vcov[(0, 0)],
        expected_var,
        1e-12,
        "linear contrast variance",
    );
}

#[test]
fn svy_km_and_svy_coxph_efron_breslow_and_overflow_safety() {
    let mut rng = SoRng::seed(31415);
    let n = 80usize;
    let strata: Vec<usize> = (0..n).map(|i| i / 40).collect();
    let psu: Vec<usize> = (0..n).map(|i| i / 4).collect();
    let weights: Vec<f64> = (0..n).map(|_| 1.5 + 2.5 * rng.next_f64()).collect();
    let design = SurveyDesign::builder(n)
        .with_strata(strata)
        .with_psu(psu)
        .with_weights(weights)
        .build()
        .expect("surv design");

    let x = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    for i in 0..n {
        let eta = 0.6 * x[(i, 0)] - 0.4 * x[(i, 1)];
        let t = (rng.standard_exponential() / eta.exp()).max(1e-3);
        let c = (rng.standard_exponential() / 0.25).max(1e-3);
        // Introduce intentional ties by rounding to 2 decimals.
        if t <= c {
            times.push((t * 100.0).round() / 100.0);
            events.push(true);
        } else {
            times.push((c * 100.0).round() / 100.0);
            events.push(false);
        }
    }

    // svy_km switch (se=false => product-limit, se=true => Nelson-Aalen + linearized SEs).
    let km_no_se = svy_km(&design, &times, &events, false, 0.05).expect("km no se");
    let km_se = svy_km(&design, &times, &events, true, 0.05).expect("km se");
    assert_eq!(km_no_se.survival, km_no_se.survival_km);
    assert_eq!(km_se.survival, km_se.survival_aalen);
    assert!(
        km_se
            .std_errors
            .as_ref()
            .expect("ses")
            .iter()
            .all(|&s| s.is_finite() && s >= 0.0)
    );
    assert!(
        km_se
            .conf_int
            .as_ref()
            .expect("cis")
            .iter()
            .all(|ci| ci.lower >= 0.0 && ci.upper <= 1.0)
    );

    // svy_coxph Efron & Breslow + score residual zero-sum identity.
    for tie_method in [SurveyCoxTieMethod::Efron, SurveyCoxTieMethod::Breslow] {
        let cfg = SurveyCoxConfig::default().with_tie_method(tie_method);
        let fit = svy_coxph(&design, x.as_ref(), &times, &events, &cfg).expect("svy_coxph");
        assert!(fit.converged);
        assert!(fit.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));
        // Root-aligned dfbeta scores sum to 0 (since sum w_bar_i u_i == 0).
        for c in 0..2 {
            let s: f64 = (0..n).map(|i| fit.scores[(i, c)]).sum();
            assert!(s.abs() < 1e-9, "{tie_method:?} score sum {s:.3e} != 0");
        }
        assert!(!fit.summary().to_markdown().is_empty());
        let risks = fit.predict(&x.as_ref()).expect("cox predict");
        assert!(risks.iter().all(|&r| r.is_finite() && r > 0.0));
    }

    // Extreme covariate scale overflow guard (#136 #4): x scaled by 1e4 must NOT produce NaN/Inf.
    let x_extreme = Mat::from_fn(n, 1, |i, _| x[(i, 0)] * 1e4);
    let fit_ext = svy_coxph(
        &design,
        x_extreme.as_ref(),
        &times,
        &events,
        &SurveyCoxConfig::default(),
    )
    .expect("extreme scale svy_coxph");
    assert!(fit_ext.coefficients[0].is_finite());
    assert!(fit_ext.std_errors[0].is_finite() && fit_ext.std_errors[0] > 0.0);
}

#[test]
fn sae_fay_herriot_all_four_methods_and_boundary_a_zero() {
    let mut rng = SoRng::seed(4242);
    let m = 25usize;
    let x = Mat::from_fn(
        m,
        2,
        |i, j| if j == 0 { 1.0 } else { (i as f64) * 0.2 - 2.4 },
    );
    let d_var: Vec<f64> = (0..m).map(|i| 0.5 + 0.1 * ((i % 5) as f64)).collect();
    let a_true = 1.8_f64;
    let y: Vec<f64> = (0..m)
        .map(|i| {
            2.0 + 0.7 * x[(i, 1)]
                + a_true.sqrt() * rng.standard_normal()
                + d_var[i].sqrt() * rng.standard_normal()
        })
        .collect();

    for method in [
        SaeMethod::Reml,
        SaeMethod::Ml,
        SaeMethod::FayHerriot,
        SaeMethod::PrasadRao,
    ] {
        let res = sae_fay_herriot(&y, x.as_ref(), &d_var, method, 200, 1e-12, 0.05, None)
            .expect("sae_fay_herriot");
        assert!(res.converged, "{method:?} did not converge");
        assert!(res.sigma2_u > 0.0, "{method:?} expected positive A_hat");
        assert!(!res.summary().to_markdown().is_empty());

        for i in 0..m {
            let expected_mse = res.g1[i] + res.g2[i] + 2.0 * res.g3[i] + res.bias_term[i];
            close(
                res.mse[i],
                expected_mse,
                1e-14,
                &format!("{method:?} mse decomposition"),
            );
            let xb = res.beta[0] * x[(i, 0)] + res.beta[1] * x[(i, 1)];
            let expected_eblup = res.shrinkage[i] * y[i] + (1.0 - res.shrinkage[i]) * xb;
            close(
                res.eblup[i],
                expected_eblup,
                1e-14,
                &format!("{method:?} eblup identity"),
            );
        }
        match method {
            SaeMethod::Reml | SaeMethod::PrasadRao => {
                assert!(res.bias_term.iter().all(|&b| b == 0.0));
            }
            SaeMethod::Ml => {
                assert!(res.bias_term.iter().all(|&b| b >= 0.0));
            }
            SaeMethod::FayHerriot => {
                assert!(res.bias_term.iter().all(|&b| b <= 1e-15));
            }
        }
    }

    // Boundary A_hat == 0 case (zero true random effect, huge known sampling variance D_d).
    let d_huge = vec![25.0_f64; m];
    let y_zero_a: Vec<f64> = (0..m)
        .map(|i| 1.0 + 0.5 * x[(i, 1)] + 0.1 * rng.standard_normal())
        .collect();
    for method in [
        SaeMethod::Reml,
        SaeMethod::Ml,
        SaeMethod::FayHerriot,
        SaeMethod::PrasadRao,
    ] {
        let res = sae_fay_herriot(
            &y_zero_a,
            x.as_ref(),
            &d_huge,
            method,
            200,
            1e-12,
            0.05,
            None,
        )
        .expect("boundary sae");
        close(
            res.sigma2_u,
            0.0,
            1e-14,
            &format!("{method:?} boundary A_hat == 0"),
        );
        assert!(res.shrinkage.iter().all(|&g| g == 0.0));
    }
}

#[test]
fn dual_layout_row_major_vs_col_major_exact_parity() {
    let mut rng = SoRng::seed(777);
    let n = 40usize;
    let p = 3usize;
    let strata: Vec<usize> = (0..n).map(|i| i / 20).collect();
    let psu: Vec<usize> = (0..n).map(|i| i / 4).collect();
    let weights: Vec<f64> = (0..n).map(|_| 2.0 + 2.0 * rng.next_f64()).collect();
    let design = SurveyDesign::builder(n)
        .with_strata(strata)
        .with_psu(psu)
        .with_weights(weights)
        .build()
        .expect("design");

    let x_mat = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let mut x_col_buf = Vec::with_capacity(n * p);
    for j in 0..p {
        for i in 0..n {
            x_col_buf.push(x_mat[(i, j)]);
        }
    }
    let x_row = mat_ref_row_major(&x_row_buf, n, p).expect("row major");
    let x_col = mat_ref_col_major(&x_col_buf, n, p).expect("col major");

    // 1. svy_mean RowMajor vs ColMajor
    let m_col = svy_mean(&design, x_col, None, false, 0.05).expect("mean col");
    let m_row = svy_mean(&design, x_row, None, false, 0.05).expect("mean row");
    for j in 0..p {
        close(
            m_row.estimates[j],
            m_col.estimates[j],
            1e-13,
            "svy_mean layout est",
        );
        close(
            m_row.std_errors[j],
            m_col.std_errors[j],
            1e-13,
            "svy_mean layout se",
        );
    }

    // 2. svy_glm RowMajor vs ColMajor
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.7 * x_mat[(i, 1)] - 0.5 * x_mat[(i, 2)] + 0.3 * rng.standard_normal())
        .collect();
    let g_col = svy_glm(
        &design,
        x_col,
        &y,
        &SurveyGlmConfig::new(GlmFamily::Gaussian),
    )
    .expect("glm col");
    let g_row = svy_glm(
        &design,
        x_row,
        &y,
        &SurveyGlmConfig::new(GlmFamily::Gaussian),
    )
    .expect("glm row");
    for j in 0..p {
        close(
            g_row.coefficients[j],
            g_col.coefficients[j],
            1e-12,
            "svy_glm layout coef",
        );
        close(
            g_row.std_errors[j],
            g_col.std_errors[j],
            1e-12,
            "svy_glm layout se",
        );
    }

    // 3. sae_fay_herriot RowMajor vs ColMajor
    let d_var = vec![0.8_f64; n];
    let s_col = sae_fay_herriot(&y, x_col, &d_var, SaeMethod::Reml, 100, 1e-12, 0.05, None)
        .expect("sae col");
    let s_row = sae_fay_herriot(&y, x_row, &d_var, SaeMethod::Reml, 100, 1e-12, 0.05, None)
        .expect("sae row");
    close(s_row.sigma2_u, s_col.sigma2_u, 1e-13, "sae layout sigma2_u");
    for i in 0..n {
        close(s_row.eblup[i], s_col.eblup[i], 1e-13, "sae layout eblup");
        close(s_row.mse[i], s_col.mse[i], 1e-13, "sae layout mse");
    }
}
