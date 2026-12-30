//! Integration tests for Track 4 Slice 4C `so-stats` modules:
//! `roc`, `meta_ext`, `doe`, `spc`, and `ot`.

use std::f64::consts::PI;

use so_core::{Alternative, SoError, SoResult, SoRng};
use so_linalg::{Mat, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_stats::{
    AucCiMethod, CcdAlpha, CcdKind, CutoffCriterion, DesignModel, EggerModel, MetaMethod,
    MetaRegMethod, MetaRegression, MetaRegressionConfig, MmdKernel, MmdNullMethod, NmaConfig,
    NmaModel, NmaSmallValues, NmaStudy, OptimalDesignConfig, OptimalityCriterion, PartialAucFocus,
    PrcAucMethod, RocDirection, SinkhornConfig, SpcPhase, SpcRulePreset, TrimFillEstimator,
    TrimFillSide, begg_mazumdar_test, box_behnken, c_chart, central_composite, cusum_chart,
    delong_covariance_matrix, delong_roc_ci, delong_roc_test, delong_test_paired,
    delong_test_unpaired, egger_test, energy_distance_1d, energy_distance_test, evaluate_spc_rules,
    ewma_chart, expand_design_model, fractional_factorial, full_factorial, full_factorial_2level,
    gage_rr_anova, hotelling_t2_chart, i_mr_chart, meta_analysis, meta_analysis_hksj, mewma_chart,
    mmd_test, mmd_u2, np_chart, nri_idi, optimal_design, optimal_roc_cutoff, p_chart, partial_auc,
    plackett_burman, prc_auc, prc_curve, process_capability, roc_curve, sinkhorn_divergence,
    sinkhorn_ot, spc_constants, trim_and_fill, u_chart, wasserstein_1d, xbar_r_chart, xbar_s_chart,
};

fn mat_to_col_major_vec(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

// ============================================================================
// 1. ROC / DeLong / Partial AUC / PRC / Cutoffs / NRI-IDI
// ============================================================================

#[test]
fn roc_delong_ties_covariance_and_tests() -> SoResult<()> {
    // Hand-verified dataset with ties across positives and negatives.
    let labels: [u8; 10] = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
    let s1 = [0.1, 0.2, 0.4, 0.4, 0.6, 0.3, 0.4, 0.7, 0.8, 0.9];
    let s2 = [0.2, 0.3, 0.35, 0.5, 0.7, 0.25, 0.45, 0.6, 0.75, 0.85];

    let rc = roc_curve(&labels, &s1, RocDirection::ControlsLtCases)?;
    let ci_d = delong_roc_ci(
        &labels,
        &s1,
        RocDirection::ControlsLtCases,
        AucCiMethod::DeLong,
        0.05,
    )?;
    let ci_l = delong_roc_ci(
        &labels,
        &s1,
        RocDirection::ControlsLtCases,
        AucCiMethod::Logit,
        0.05,
    )?;

    // Exact Mann-Whitney AUC by direct O(mn) definition:
    let mut mw_sum = 0.0_f64;
    for &x in &s1[5..] {
        for &y in &s1[..5] {
            if x > y {
                mw_sum += 1.0;
            } else if x == y {
                mw_sum += 0.5;
            }
        }
    }
    let auc_exact = mw_sum / 25.0;
    assert!((rc.auc - auc_exact).abs() < 1e-14);
    assert!((ci_d.auc - auc_exact).abs() < 1e-14);
    assert!((ci_l.auc - auc_exact).abs() < 1e-14);
    assert!(ci_d.conf_int.contains(ci_d.auc));
    assert!(ci_l.conf_int.contains(ci_l.auc));

    // Reversed scores under ControlsGtCases and Auto must match AUC exactly.
    let neg_s1: Vec<f64> = s1.iter().map(|&v| -v).collect();
    let rc_gt = roc_curve(&labels, &neg_s1, RocDirection::ControlsGtCases)?;
    let rc_auto = roc_curve(&labels, &neg_s1, RocDirection::Auto)?;
    assert!((rc_gt.auc - auc_exact).abs() < 1e-14);
    assert_eq!(rc_auto.direction, RocDirection::ControlsGtCases);
    assert!((rc_auto.auc - auc_exact).abs() < 1e-14);

    // Dual-layout multi-marker DeLong covariance matrix parity.
    let mut smat = Mat::<f64>::zeros(10, 2);
    for i in 0..10 {
        smat[(i, 0)] = s1[i];
        smat[(i, 1)] = s2[i];
    }
    let cm_buf = mat_to_col_major_vec(&smat);
    let rm_buf = mat_to_row_major(smat.as_ref());
    let cov_cm = delong_covariance_matrix(
        &labels,
        mat_ref_col_major(&cm_buf, 10, 2)?,
        RocDirection::ControlsLtCases,
    )?;
    let cov_rm = delong_covariance_matrix(
        &labels,
        mat_ref_row_major(&rm_buf, 10, 2)?,
        RocDirection::ControlsLtCases,
    )?;
    assert!((cov_cm.covariance[(0, 0)] - ci_d.variance).abs() < 1e-14);
    for r in 0..2 {
        for c in 0..2 {
            assert!((cov_cm.covariance[(r, c)] - cov_rm.covariance[(r, c)]).abs() < 1e-14);
        }
    }

    // Paired DeLong test matches covariance matrix quadratic form S11 + S22 - 2*S12.
    let paired = delong_test_paired(
        &labels,
        &s1,
        &s2,
        RocDirection::ControlsLtCases,
        Alternative::TwoSided,
        0.05,
    )?;
    let expected_v =
        cov_cm.covariance[(0, 0)] + cov_cm.covariance[(1, 1)] - 2.0 * cov_cm.covariance[(0, 1)];
    assert!((paired.std_error * paired.std_error - expected_v).abs() < 1e-14);
    assert!(paired.cov_12.is_some());

    // Identical paired curves => zero diff, Z=0, p=1.
    let same = delong_roc_test(
        &labels,
        &s1,
        None,
        &s1,
        true,
        RocDirection::ControlsLtCases,
        Alternative::TwoSided,
        0.05,
    )?;
    assert_eq!(same.diff, 0.0);
    assert_eq!(same.statistic, 0.0);
    assert_eq!(same.p_value, 1.0);

    // Unpaired Welch-Satterthwaite Student-t test.
    let labels_2: [u8; 8] = [0, 0, 0, 0, 1, 1, 1, 1];
    let s_ind = [0.1, 0.2, 0.3, 0.35, 0.7, 0.8, 0.9, 1.0];
    let unpaired = delong_test_unpaired(
        &labels,
        &s1,
        &labels_2,
        &s_ind,
        RocDirection::ControlsLtCases,
        Alternative::TwoSided,
        0.05,
    )?;
    assert!(!unpaired.paired);
    assert!(unpaired.df.is_some_and(|v| v > 0.0));
    let unified = delong_roc_test(
        &labels,
        &s1,
        Some(&labels_2),
        &s_ind,
        false,
        RocDirection::ControlsLtCases,
        Alternative::TwoSided,
        0.05,
    )?;
    assert!((unpaired.p_value - unified.p_value).abs() < 1e-15);

    Ok(())
}

#[test]
fn roc_partial_auc_prc_cutoffs_and_nri_idi() -> SoResult<()> {
    let mut rng = SoRng::seed(1001);
    let n = 120usize;
    let mut labels = Vec::with_capacity(n);
    let mut s_old = Vec::with_capacity(n);
    let mut s_new = Vec::with_capacity(n);
    for i in 0..n {
        let is_pos = i >= n / 2;
        labels.push(u8::from(is_pos));
        let base = if is_pos { 0.8 } else { -0.8 };
        let o = base + rng.standard_normal();
        let w = 1.6 * base + 0.7 * rng.standard_normal();
        s_old.push(1.0 / (1.0 + (-o).exp()));
        s_new.push(1.0 / (1.0 + (-w).exp()));
    }

    let rc = roc_curve(&labels, &s_new, RocDirection::ControlsLtCases)?;
    let p_full_fpr = partial_auc(
        &labels,
        &s_new,
        RocDirection::ControlsLtCases,
        PartialAucFocus::Fpr,
        (0.0, 1.0),
        true,
    )?;
    let p_full_spec = partial_auc(
        &labels,
        &s_new,
        RocDirection::ControlsLtCases,
        PartialAucFocus::Specificity,
        (0.0, 1.0),
        true,
    )?;
    let p_full_sens = partial_auc(
        &labels,
        &s_new,
        RocDirection::ControlsLtCases,
        PartialAucFocus::Sensitivity,
        (0.0, 1.0),
        true,
    )?;
    assert!((p_full_fpr.partial_auc - rc.auc).abs() < 1e-13);
    assert!((p_full_spec.partial_auc - rc.auc).abs() < 1e-13);
    assert!((p_full_sens.partial_auc - rc.auc).abs() < 1e-13);

    // Specificity [0.8, 1.0] == FPR [0.0, 0.2].
    let p_spec80 = partial_auc(
        &labels,
        &s_new,
        RocDirection::ControlsLtCases,
        PartialAucFocus::Specificity,
        (0.8, 1.0),
        true,
    )?;
    let p_fpr20 = partial_auc(
        &labels,
        &s_new,
        RocDirection::ControlsLtCases,
        PartialAucFocus::Fpr,
        (0.0, 0.2),
        true,
    )?;
    assert!((p_spec80.partial_auc - p_fpr20.partial_auc).abs() < 1e-14);
    assert!(
        (p_spec80.corrected_partial_auc.unwrap_or(0.0)
            - p_fpr20.corrected_partial_auc.unwrap_or(0.0))
        .abs()
            < 1e-14
    );

    // Catch #338 #3: Sensitivity [0.8, 1.0] maps via e0=0.0, e1=0.2 => A_min = 0.02,
    // and inverted worse-than-chance curve must NOT clamp pAUC_corr to [0, 1].
    let p_sens80 = partial_auc(
        &labels,
        &s_new,
        RocDirection::ControlsLtCases,
        PartialAucFocus::Sensitivity,
        (0.8, 1.0),
        true,
    )?;
    assert!((p_sens80.min_area - 0.02).abs() < 1e-15);
    let rev_labels = [0u8, 0, 0, 0, 1, 1, 1, 1];
    let rev_scores = [0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.3, 0.4];
    let p_inv = partial_auc(
        &rev_labels,
        &rev_scores,
        RocDirection::ControlsLtCases,
        PartialAucFocus::Fpr,
        (0.5, 1.0),
        true,
    )?;
    // On FPR [0.5, 1.0], raw_area = 0.0, A_min = 0.375, A_max = 0.5 => pAUC_corr = -1.0 (unclamped!)
    assert!((p_inv.corrected_partial_auc.unwrap_or(99.0) - (-1.0)).abs() < 1e-13);

    // PRC curve & exact Davis-Goadrich vs Average Precision.
    let prc = prc_curve(&labels, &s_new, RocDirection::ControlsLtCases)?;
    let ap = prc_auc(
        &labels,
        &s_new,
        RocDirection::ControlsLtCases,
        PrcAucMethod::AveragePrecision,
    )?;
    let dg = prc_auc(
        &labels,
        &s_new,
        RocDirection::ControlsLtCases,
        PrcAucMethod::DavisGoadrich,
    )?;
    assert!((prc.auc_ap - ap).abs() < 1e-15);
    assert!((prc.auc_davis_goadrich - dg).abs() < 1e-15);
    assert!(dg > 0.8 && ap > 0.8);

    // Optimal cutoffs across all 4 criteria.
    for crit in [
        CutoffCriterion::Youden,
        CutoffCriterion::ClosestTopLeft,
        CutoffCriterion::F1Max,
        CutoffCriterion::CostWeighted {
            fp_cost: 1.0,
            fn_cost: 3.0,
            prevalence: None,
        },
    ] {
        let cut = optimal_roc_cutoff(&labels, &s_new, RocDirection::ControlsLtCases, crit)?;
        assert!(cut.sensitivity >= 0.0 && cut.sensitivity <= 1.0);
        assert!(cut.specificity >= 0.0 && cut.specificity <= 1.0);
    }

    // Continuous & categorical NRI / IDI.
    let nri_cont = nri_idi(&labels, &s_old, &s_new, None, 0.05)?;
    assert!(nri_cont.nri > 0.0 && nri_cont.idi > 0.0);
    assert!(nri_cont.idi_p_value < 0.05);
    let nri_cat = nri_idi(&labels, &s_old, &s_new, Some(&[0.3, 0.7]), 0.05)?;
    assert!(nri_cat.nri.is_finite() && nri_cat.nri_se >= 0.0);

    Ok(())
}

// ============================================================================
// 2. Meta-Analysis Extensions (HKSJ, MetaRegression, PubBias, NMA)
// ============================================================================

#[test]
fn meta_hksj_regression_and_pub_bias() -> SoResult<()> {
    let effects = [0.12, 0.35, 0.58, 0.28, 0.71, 0.92, 0.45, 0.88];
    let variances = [0.04, 0.05, 0.03, 0.06, 0.04, 0.05, 0.035, 0.045];
    let mods_raw = [0.0, 1.0, 2.0, 0.5, 2.5, 3.5, 1.5, 3.0];

    let base = meta_analysis(&effects, &variances, MetaMethod::Reml, 0.05)?;
    let hksj = meta_analysis_hksj(&effects, &variances, MetaMethod::Reml, 0.05, false)?;
    let hksj_trunc = meta_analysis_hksj(&effects, &variances, MetaMethod::Reml, 0.05, true)?;
    assert!((hksj.base.effect - base.effect).abs() < 1e-14);
    assert_eq!(hksj.df, (effects.len() - 1) as f64);
    assert!(hksj_trunc.q_eff >= hksj.q_eff);
    assert!(hksj.conf_int.contains(base.effect));

    // Intercept-only MetaRegression matches meta_analysis for all shared methods.
    let empty_mods = Mat::<f64>::zeros(effects.len(), 0);
    for m in [
        MetaMethod::Fixed,
        MetaMethod::DerSimonianLaird,
        MetaMethod::PauleMandel,
        MetaMethod::Reml,
    ] {
        let ma = meta_analysis(&effects, &variances, m, 0.05)?;
        let cfg = MetaRegressionConfig::new().with_method(MetaRegMethod::from(m));
        let mr = MetaRegression::fit(&effects, &variances, empty_mods.as_ref(), &cfg)?;
        assert!((mr.coefficients[0] - ma.effect).abs() < 1e-10);
        assert!((mr.tau2 - ma.tau2).abs() < 1e-7);
        if m == MetaMethod::Reml {
            assert!((mr.tau2 - 0.034_254_083_539_238).abs() < 1e-12);
        }
        assert!((mr.q_e - ma.q_stat).abs() < 1e-10);
    }

    // Dual-layout MetaRegression across all 5 estimators + KNHA + predict.
    let x_mat = Mat::from_fn(effects.len(), 1, |i, _| mods_raw[i]);
    let cm_buf = mat_to_col_major_vec(&x_mat);
    let rm_buf = mat_to_row_major(x_mat.as_ref());
    let x_cm = mat_ref_col_major(&cm_buf, effects.len(), 1)?;
    let x_rm = mat_ref_row_major(&rm_buf, effects.len(), 1)?;

    for method in [
        MetaRegMethod::Fixed,
        MetaRegMethod::DerSimonianLaird,
        MetaRegMethod::PauleMandel,
        MetaRegMethod::Ml,
        MetaRegMethod::Reml,
    ] {
        let cfg = MetaRegressionConfig::new().with_method(method);
        let fit_cm = MetaRegression::fit(&effects, &variances, x_cm, &cfg)?;
        let fit_rm = MetaRegression::fit(&effects, &variances, x_rm, &cfg)?;
        assert!((fit_cm.coefficients[1] - fit_rm.coefficients[1]).abs() < 1e-13);
        assert!(fit_cm.coefficients[1] > 0.15);
        assert!(fit_cm.q_m_p_value < 0.05);
        if method == MetaRegMethod::Reml {
            assert!(fit_cm.se_tau2.is_some_and(|v| v > 0.0 && v.is_finite()));
        }
        let preds = fit_cm.predict(x_rm)?;
        for (a, b) in preds.iter().zip(fit_cm.fitted_values.iter()) {
            assert!((a - b).abs() < 1e-13);
        }
    }
    let cfg_knha = MetaRegressionConfig::new()
        .with_method(MetaRegMethod::Reml)
        .with_knha(true);
    let fit_knha = MetaRegression::fit(&effects, &variances, x_cm, &cfg_knha)?;
    assert!(fit_knha.q_m_df2 == Some((effects.len() - 2) as f64));
    assert!(fit_knha.knha_scale.is_some());

    // Publication bias: strongly skewed funnel (small high-variance studies have large effects).
    let pb_y = [0.20, 0.22, 0.18, 0.25, 0.30, 0.55, 0.72, 0.95, 1.10, 1.35];
    let pb_v = [0.01, 0.012, 0.015, 0.02, 0.03, 0.08, 0.12, 0.18, 0.25, 0.35];
    let eg_lm = egger_test(&pb_y, &pb_v, EggerModel::ClassicalLm, 0.05)?;
    let eg_rma = egger_test(
        &pb_y,
        &pb_v,
        EggerModel::MixedRma(MetaRegMethod::Reml),
        0.05,
    )?;
    assert!(eg_lm.p_value < 0.01 && eg_rma.p_value < 0.01);

    let bm = begg_mazumdar_test(&pb_y, &pb_v)?;
    assert!(bm.statistic > 0.5 && bm.p_value < 0.05);

    let tf_l0 = trim_and_fill(
        &pb_y,
        &pb_v,
        MetaMethod::Reml,
        TrimFillEstimator::L0,
        TrimFillSide::Auto,
        0.05,
    )?;
    let tf_r0 = trim_and_fill(
        &pb_y,
        &pb_v,
        MetaMethod::Reml,
        TrimFillEstimator::R0,
        TrimFillSide::Left,
        0.05,
    )?;
    assert!(tf_l0.k0 >= 1 && tf_l0.filled.effect < tf_l0.original.effect);
    assert!(tf_l0.converged);
    assert!(tf_r0.p_k0.is_some());

    Ok(())
}

#[test]
fn nma_spanning_tree_and_multiarm_loop() -> SoResult<()> {
    // 1. Spanning tree A-B-C-D (df_total == 0): verifies #338 #4 zero-NaN guard!
    let tree_studies = vec![
        NmaStudy::two_arm("s1", 0, 1, 0.5, 0.1),
        NmaStudy::two_arm("s2", 1, 2, 0.3, 0.15),
        NmaStudy::two_arm("s3", 2, 3, -0.2, 0.12),
    ];
    let tree_res = NmaModel::fit(&tree_studies, &NmaConfig::default())?;
    assert_eq!(tree_res.df_total, 0);
    assert_eq!(tree_res.tau2, 0.0);
    assert!((tree_res.league_effects[(0, 3)] - 0.6).abs() < 1e-13);
    assert!(
        (tree_res.league_se[(0, 3)]
            - (0.1_f64.powi(2) + 0.15_f64.powi(2) + 0.12_f64.powi(2)).sqrt())
        .abs()
            < 1e-13
    );
    for row in &tree_res.net_split {
        assert!(row.indirect_effect.is_none());
    }

    // 2. Closed loop with a 3-arm study (from_arms) + replicated 2-arm studies.
    let loop_studies = vec![
        NmaStudy::from_arms("multi_1", &[(0, 1.0, 0.04), (1, 0.4, 0.05), (2, 0.0, 0.04)])?,
        NmaStudy::two_arm("ab_1", 0, 1, 0.55, 0.25),
        NmaStudy::two_arm("ab_2", 0, 1, 0.72, 0.22),
        NmaStudy::two_arm("bc_1", 1, 2, 0.42, 0.20),
        NmaStudy::two_arm("ac_1", 0, 2, 0.95, 0.24),
        NmaStudy::two_arm("ac_2", 0, 2, 1.15, 0.26),
    ];
    let cfg = NmaConfig::new()
        .with_random_effects(true)
        .with_small_values(NmaSmallValues::Undesirable);
    let res = NmaModel::fit(&loop_studies, &cfg)?;
    assert_eq!(res.n_treatments, 3);
    // Exact decomposition Q_total = Q_within + Q_between.
    assert!((res.q_total - (res.q_within + res.q_between)).abs() < 1e-11);
    assert_eq!(res.df_total, res.df_within + res.df_between);
    // Treatment 0 is best (highest potential), Treatment 2 is worst.
    assert!(res.p_scores[0] > res.p_scores[1] && res.p_scores[1] > res.p_scores[2]);
    // Every pair in the triangle has both direct and indirect evidence.
    assert_eq!(res.net_split.len(), 3);
    for row in &res.net_split {
        assert!(row.indirect_effect.is_some());
        assert!(row.p_value.is_some_and(|p| (0.0..=1.0).contains(&p)));
    }

    // Disconnected network must error cleanly.
    let disconn = vec![
        NmaStudy::two_arm("a", 0, 1, 0.5, 0.1),
        NmaStudy::two_arm("b", 2, 3, 0.2, 0.1),
    ];
    assert!(matches!(
        NmaModel::fit(&disconn, &cfg),
        Err(SoError::InvalidInput(_))
    ));

    Ok(())
}

// ============================================================================
// 3. Industrial DoE (Factorials, PB, CCD, Box-Behnken, Fedorov Optimal)
// ============================================================================

#[test]
fn doe_factorials_plackett_burman_rsm_and_optimal() -> SoResult<()> {
    let ff = full_factorial(&[2, 3, 2])?;
    assert_eq!(ff.nrows(), 12);
    assert_eq!(ff.ncols(), 3);

    let ff2 = full_factorial_2level(4)?;
    assert_eq!(ff2.nrows(), 16);
    assert_eq!(ff2.ncols(), 4);

    // Fractional factorials: Res V (2^(5-1)), Res IV (2^(8-4)), Res III (2^(7-4)).
    let f51 = fractional_factorial(5, 1, None)?;
    assert_eq!(f51.resolution, 5);
    assert_eq!(f51.design.nrows(), 16);
    let f84 = fractional_factorial(8, 4, None)?;
    assert_eq!(f84.resolution, 4);
    assert_eq!(f84.word_length_pattern[0], 0);
    assert_eq!(f84.word_length_pattern[1], 14);
    let f74 = fractional_factorial(7, 4, None)?;
    assert_eq!(f74.resolution, 3);
    assert!(!f74.aliases.is_empty());

    // Plackett-Burman exact orthogonality across Sylvester, Paley I, Paley II, and doubling!
    for &(k, expected_n) in &[(7, 8), (11, 12), (19, 20), (27, 28), (35, 36), (39, 40)] {
        let pb = plackett_burman(k)?;
        assert_eq!(pb.nrows(), expected_n);
        assert_eq!(pb.ncols(), k);
        for c in 0..k {
            let col_sum: f64 = (0..expected_n).map(|r| pb[(r, c)]).sum();
            assert!(col_sum.abs() < 1e-13);
            for c2 in c..k {
                let dot: f64 = (0..expected_n).map(|r| pb[(r, c)] * pb[(r, c2)]).sum();
                let target = if c == c2 { expected_n as f64 } else { 0.0 };
                assert!((dot - target).abs() < 1e-13);
            }
        }
    }

    // CCD variants + Box-Behnken (including k=6 PBIBD and k=7 Fano BIBD full rank).
    let ccd_rot = central_composite(3, CcdKind::Circumscribed(CcdAlpha::Rotatable), 4, 0)?;
    assert_eq!(ccd_rot.design.nrows(), 8 + 6 + 4);
    assert!((ccd_rot.alpha - 8.0_f64.powf(0.25)).abs() < 1e-14);
    let ccd_frac = central_composite(5, CcdKind::FaceCentered, 3, 1)?;
    assert_eq!(ccd_frac.n_factorial, 16);
    assert_eq!(ccd_frac.design.nrows(), 16 + 10 + 3);

    for &(k, expected_rows) in &[(3, 15), (6, 54), (7, 62)] {
        let bb = box_behnken(k, if k == 3 { 3 } else { 6 })?;
        assert_eq!(bb.nrows(), expected_rows);
        let quad = expand_design_model(bb.as_ref(), DesignModel::Quadratic)?;
        let p = 1 + k + k * (k - 1) / 2 + k;
        assert_eq!(quad.ncols(), p);
    }

    // Fedorov Optimal Design: test BOTH saturated n == p (#338 #2!) and n > p, D/A/I + dual-layout!
    let cand_factors = full_factorial(&[3, 3])?;
    let cand_model = expand_design_model(cand_factors.as_ref(), DesignModel::Quadratic)?;
    let p_quad = cand_model.ncols(); // 6 terms for k=2 quadratic

    let cm_buf = mat_to_col_major_vec(&cand_model);
    let rm_buf = mat_to_row_major(cand_model.as_ref());
    let cand_cm = mat_ref_col_major(&cm_buf, cand_model.nrows(), p_quad)?;
    let cand_rm = mat_ref_row_major(&rm_buf, cand_model.nrows(), p_quad)?;

    // Saturated n = p = 6 across D, A, I (must succeed cleanly with zero 1 - d_x division!).
    for crit in [
        OptimalityCriterion::D,
        OptimalityCriterion::A,
        OptimalityCriterion::I,
    ] {
        let cfg_sat = OptimalDesignConfig::new(p_quad)
            .with_criterion(crit)
            .with_n_starts(8)
            .with_seed(77);
        let res_cm = optimal_design(cand_cm, &cfg_sat, None)?;
        let res_rm = optimal_design(cand_rm, &cfg_sat, None)?;
        assert_eq!(res_cm.design.nrows(), p_quad);
        assert!(res_cm.log_det.is_finite() && res_cm.d_eff > 0.0 && res_cm.a_eff > 0.0);
        assert!((res_cm.log_det - res_rm.log_det).abs() < 1e-11);
        assert!((res_cm.trace_inv - res_rm.trace_inv).abs() < 1e-11);
    }

    // Non-saturated n = 10: D-optimal beats A-optimal on log_det; A-optimal beats D-optimal on trace_inv.
    let d_opt = optimal_design(
        cand_cm,
        &OptimalDesignConfig::new(10)
            .with_criterion(OptimalityCriterion::D)
            .with_n_starts(12),
        None,
    )?;
    let a_opt = optimal_design(
        cand_cm,
        &OptimalDesignConfig::new(10)
            .with_criterion(OptimalityCriterion::A)
            .with_n_starts(12),
        None,
    )?;
    let i_opt = optimal_design(
        cand_cm,
        &OptimalDesignConfig::new(10)
            .with_criterion(OptimalityCriterion::I)
            .with_n_starts(12),
        None,
    )?;
    assert!(d_opt.log_det + 1e-9 >= a_opt.log_det);
    assert!(a_opt.trace_inv <= d_opt.trace_inv + 1e-9);
    assert!(i_opt.i_crit <= d_opt.i_crit + 1e-9);

    Ok(())
}

// ============================================================================
// 4. SPC Constants, Charts, Run Rules, Multivariate T^2/MEWMA, Capability, Gage R&R
// ============================================================================

#[test]
fn spc_constants_precision_charts_capability_and_gage_rr() -> SoResult<()> {
    // #338 #1 accuracy verification: exact analytic n=2, Montgomery tables n=5,10,25, large n up to 100k!
    let c2 = spc_constants(2)?;
    assert!((c2.d2 - 2.0 / PI.sqrt()).abs() < 1e-15);
    assert!((c2.d3 - (2.0 - 4.0 / PI).sqrt()).abs() < 1e-15);

    let c5 = spc_constants(5)?;
    assert!((c5.d2 - 2.325_928_947_281_043).abs() < 1e-13);
    assert!((c5.d3 - 0.864_081_941_099_505).abs() < 1e-13);
    assert!((c5.c4 - 0.939_985_602_986_626).abs() < 1e-13);

    let c10 = spc_constants(10)?;
    assert!((c10.d2 - 3.077_505_461_670_35).abs() < 1e-13);
    assert!((c10.d3 - 0.797_050_673_519_412).abs() < 1e-13);

    let c100 = spc_constants(100)?;
    let c100k = spc_constants(100_000)?;
    assert!(c100.d2 > 5.0 && c100.d3 > 0.5 && c100.d3 < 0.7);
    assert!(
        c100k.d2 > 8.5 && c100k.d2 < 9.0 && c100k.d3 > 0.3 && c100k.d3 < 0.5 && c100k.c4 > 0.99999
    );

    // Dual-layout Xbar-R and Xbar-S charts.
    let mut rng = SoRng::seed(4040);
    let sub = Mat::from_fn(20, 5, |i, _| {
        let shift = if i == 15 { 4.0 } else { 0.0 };
        10.0 + shift + rng.standard_normal()
    });
    let cm_buf = mat_to_col_major_vec(&sub);
    let rm_buf = mat_to_row_major(sub.as_ref());
    let xr_cm = xbar_r_chart(mat_ref_col_major(&cm_buf, 20, 5)?)?;
    let xr_rm = xbar_r_chart(mat_ref_row_major(&rm_buf, 20, 5)?)?;
    let xs_cm = xbar_s_chart(mat_ref_col_major(&cm_buf, 20, 5)?)?;
    let xs_rm = xbar_s_chart(mat_ref_row_major(&rm_buf, 20, 5)?)?;
    assert!((xr_cm.primary.sigma_hat - xr_rm.primary.sigma_hat).abs() < 1e-14);
    assert!((xs_cm.primary.sigma_hat - xs_rm.primary.sigma_hat).abs() < 1e-14);
    assert!(xr_cm.primary.out_of_control.contains(&15));
    assert!(xs_cm.primary.out_of_control.contains(&15));

    // I-MR, p, np, c, u charts.
    let indiv: Vec<f64> = (0..25)
        .map(|i| if i == 20 { 6.0 } else { rng.standard_normal() })
        .collect();
    let imr = i_mr_chart(&indiv)?;
    assert!(imr.primary.out_of_control.contains(&20));

    let pc = p_chart(&[2, 3, 1, 2, 18], &[50, 50, 40, 60, 50])?;
    assert!(pc.out_of_control.contains(&4));
    let npc = np_chart(&[2, 3, 1, 2, 18], 50)?;
    assert!(npc.out_of_control.contains(&4));
    let cc = c_chart(&[3, 4, 2, 5, 22])?;
    assert!(cc.out_of_control.contains(&4));
    let uc = u_chart(&[3, 4, 2, 5, 22], &[1.0, 1.0, 1.0, 1.0, 1.0])?;
    assert!(uc.out_of_control.contains(&4));

    // Nelson run rules (Rule 1 + Rule 2).
    let vals = [0.2, 0.3, 0.1, 0.4, 0.2, 0.5, 0.3, 0.2, 0.4, 3.5];
    let viols = evaluate_spc_rules(&vals, &[0.0; 10], &[1.0; 10], SpcRulePreset::Nelson)?;
    assert!(viols.iter().any(|v| v.rule == 2 && v.index == 8));
    assert!(viols.iter().any(|v| v.rule == 1 && v.index == 9));

    // EWMA & CUSUM shift detection.
    let mut shifted = Vec::with_capacity(40);
    for i in 0..40 {
        shifted.push(if i < 20 { 0.0 } else { 2.0 } + 0.3 * rng.standard_normal());
    }
    let ewma = ewma_chart(&shifted, 0.2, 3.0, Some(0.0), Some(1.0))?;
    let cusum = cusum_chart(&shifted, 0.5, 5.0, Some(0.0), Some(1.0))?;
    assert!(!ewma.out_of_control.is_empty());
    assert!(!cusum.upper_alarms.is_empty());

    // Hotelling T^2 (Phase I & II, individuals & subgrouped) + MEWMA dual-layout parity.
    let mv_ref = Mat::from_fn(30, 3, |_, _| rng.standard_normal());
    let mut mv_mon = Mat::from_fn(10, 3, |_, _| rng.standard_normal());
    mv_mon[(7, 0)] += 6.0;
    let ref_cm_buf = mat_to_col_major_vec(&mv_ref);
    let ref_rm_buf = mat_to_row_major(mv_ref.as_ref());
    let t2_p1_cm = hotelling_t2_chart(
        mat_ref_col_major(&ref_cm_buf, 30, 3)?,
        1,
        SpcPhase::PhaseI,
        0.01,
        None,
    )?;
    let t2_p1_rm = hotelling_t2_chart(
        mat_ref_row_major(&ref_rm_buf, 30, 3)?,
        1,
        SpcPhase::PhaseI,
        0.01,
        None,
    )?;
    assert!((t2_p1_cm.ucl - t2_p1_rm.ucl).abs() < 1e-13);

    let t2_p2 = hotelling_t2_chart(
        mv_mon.as_ref(),
        1,
        SpcPhase::PhaseII,
        0.01,
        Some(mv_ref.as_ref()),
    )?;
    assert!(t2_p2.out_of_control.contains(&7));

    let t2_sub = hotelling_t2_chart(mv_ref.as_ref(), 3, SpcPhase::PhaseI, 0.01, None)?;
    assert_eq!(t2_sub.t2.len(), 10);

    let eye3 = Mat::from_fn(3, 3, |r, c| if r == c { 1.0 } else { 0.0 });
    let mew = mewma_chart(mv_mon.as_ref(), 0.25, &[0.0; 3], eye3.as_ref(), None, 0.01)?;
    assert!(mew.out_of_control.contains(&7));

    // Process capability including #338 #5 extreme NCT brackets (negative, near-zero, and large C_pk!).
    let cap_data: Vec<f64> = (0..60)
        .map(|_| 10.0 + 0.5 * rng.standard_normal())
        .collect();
    let cap_normal = process_capability(&cap_data, 8.0, 12.0, Some(10.0), None, 0.05)?;
    assert!(cap_normal.cp > 1.0 && cap_normal.cp_ci.contains(cap_normal.cp));
    assert!(cap_normal.cpk_ci_exact_nct.contains(cap_normal.cpk));
    assert!(cap_normal.cpm.is_some());

    // Negative C_pk (mean outside spec) and huge C_pk (> 5): NCT brackets must expand and converge!
    let cap_neg = process_capability(&cap_data, 11.5, 13.5, None, None, 0.05)?;
    assert!(cap_neg.cpk < 0.0 && cap_neg.cpk_ci_exact_nct.contains(cap_neg.cpk));
    let cap_huge = process_capability(&cap_data, 0.0, 20.0, None, None, 0.05)?;
    assert!(cap_huge.cpk > 5.0 && cap_huge.cpk_ci_exact_nct.contains(cap_huge.cpk));

    // Balanced two-way crossed ANOVA Gage R&R (5 parts x 3 operators x 3 replicates).
    let mut grr_data = Vec::with_capacity(45);
    let part_eff = [-2.0, -1.0, 0.0, 1.0, 2.0];
    let op_eff = [-0.1, 0.0, 0.1];
    for &pe in &part_eff {
        for &oe in &op_eff {
            for _ in 0..3 {
                grr_data.push(10.0 + pe + oe + 0.05 * rng.standard_normal());
            }
        }
    }
    let grr_unpooled = gage_rr_anova(&grr_data, 5, 3, 3, None)?;
    let grr_pooled = gage_rr_anova(&grr_data, 5, 3, 3, Some(0.25))?;
    assert!(!grr_unpooled.interaction_pooled);
    assert!(grr_unpooled.var_part > grr_unpooled.var_grr);
    assert!(grr_unpooled.pct_grr < 20.0 && grr_unpooled.ndc >= 5);
    assert!(grr_pooled.var_total > 0.0);

    Ok(())
}

// ============================================================================
// 5. Energy Distance, MMD, 1D Wasserstein & Stabilized Log-Domain Sinkhorn OT
// ============================================================================

#[test]
fn ot_energy_mmd_wasserstein_and_sinkhorn() -> SoResult<()> {
    // 1D Energy distance exact analytical check: u = [0], v = [1] => E = 2 * 1 = 2, D_E = sqrt(2).
    let ed_exact = energy_distance_1d(&[0.0], &[1.0], None, None)?;
    assert!((ed_exact - 2.0_f64.sqrt()).abs() < 1e-14);
    assert_eq!(
        energy_distance_1d(&[1.0, 2.0, 2.0], &[1.0, 2.0, 2.0], None, None)?,
        0.0
    );

    // 1D and d-D energy_distance_test (exercising both n < m and n > m for #338 #5!).
    let mut rng = SoRng::seed(5050);
    let x1 = Mat::from_fn(25, 1, |_, _| rng.standard_normal());
    let y1 = Mat::from_fn(35, 1, |_, _| 1.5 + rng.standard_normal());
    let et1 = energy_distance_test(x1.as_ref(), y1.as_ref(), 299, 7)?;
    let x1_vec: Vec<f64> = (0..25).map(|i| x1[(i, 0)]).collect();
    let y1_vec: Vec<f64> = (0..35).map(|i| y1[(i, 0)]).collect();
    let ed1_ref = energy_distance_1d(&x1_vec, &y1_vec, None, None)?;
    assert!((et1.energy_distance - ed1_ref).abs() < 1e-13);
    assert!(et1.p_value < 0.01);

    let xd = Mat::from_fn(28, 3, |_, _| rng.standard_normal());
    let yd = Mat::from_fn(18, 3, |_, _| 1.2 + rng.standard_normal());
    let xd_cm = mat_to_col_major_vec(&xd);
    let xd_rm = mat_to_row_major(xd.as_ref());
    let yd_cm = mat_to_col_major_vec(&yd);
    let yd_rm = mat_to_row_major(yd.as_ref());
    let etd_cm = energy_distance_test(
        mat_ref_col_major(&xd_cm, 28, 3)?,
        mat_ref_col_major(&yd_cm, 18, 3)?,
        199,
        19,
    )?;
    let etd_rm = energy_distance_test(
        mat_ref_row_major(&xd_rm, 28, 3)?,
        mat_ref_row_major(&yd_rm, 18, 3)?,
        199,
        19,
    )?;
    assert!((etd_cm.t_statistic - etd_rm.t_statistic).abs() < 1e-13);
    assert_eq!(etd_cm.p_value, etd_rm.p_value);
    assert!(etd_cm.p_value < 0.02);

    // MMD across all 3 MmdKernel variants and both Permutation & GammaApprox.
    for kernel in [
        MmdKernel::Rbf { sigma: None },
        MmdKernel::Laplacian { sigma: None },
        MmdKernel::Polynomial {
            degree: 2,
            gamma: 0.5,
            coef0: 1.0,
        },
    ] {
        let u2_val = mmd_u2(xd.as_ref(), yd.as_ref(), kernel)?;
        let res_perm = mmd_test(
            xd.as_ref(),
            yd.as_ref(),
            kernel,
            MmdNullMethod::Permutation {
                n_permutations: 199,
                seed: 23,
            },
        )?;
        let res_gamma = mmd_test(xd.as_ref(), yd.as_ref(), kernel, MmdNullMethod::GammaApprox)?;
        assert!((u2_val - res_perm.mmd_u2).abs() < 1e-13);
        assert!(res_perm.p_value < 0.02);
        assert!(res_gamma.p_value < 0.02);
    }

    // 1D Wasserstein W_1, W_2, W_3 exact shift invariance + zero-weight filtering.
    let u = [0.0, 1.0, 2.0, 4.0];
    let v = [1.5, 2.5, 3.5, 5.5];
    for p in [1.0, 2.0, 3.0] {
        let wp = wasserstein_1d(&u, &v, p, None, None)?;
        assert!((wp - 1.5).abs() < 1e-14);
    }
    let w_zero = wasserstein_1d(
        &[0.0, 100.0, 1.0],
        &[2.0, 3.0],
        1.0,
        Some(&[0.5, 0.0, 0.5]),
        Some(&[0.5, 0.5]),
    )?;
    assert!((w_zero - 2.0).abs() < 1e-14);

    // Sinkhorn OT + Feydy Sinkhorn divergence with zero-mass atoms (#338 #5) & tiny reg = 1e-3!
    let a = [0.3, 0.0, 0.5, 0.2];
    let b = [0.4, 0.6, 0.0];
    let pts_a: [f64; 4] = [0.0, 99.0, 1.0, 2.0];
    let pts_b: [f64; 3] = [0.5, 1.5, -50.0];
    let cost_ab = Mat::from_fn(4, 3, |i, j| (pts_a[i] - pts_b[j]).powi(2));
    let cost_aa = Mat::from_fn(4, 4, |i, j| (pts_a[i] - pts_a[j]).powi(2));
    let cost_bb = Mat::from_fn(3, 3, |i, j| (pts_b[i] - pts_b[j]).powi(2));

    let scfg = SinkhornConfig::new(0.05)
        .with_tol(1e-10)
        .with_max_iter(3_000);
    let ot_res = sinkhorn_ot(&a, &b, cost_ab.as_ref(), &scfg)?;
    assert!(ot_res.converged && ot_res.marginal_error <= 1e-10);
    // Zero-mass row 1 and column 2 must be exact 0.0.
    for j in 0..3 {
        assert_eq!(ot_res.plan[(1, j)], 0.0);
    }
    for i in 0..4 {
        assert_eq!(ot_res.plan[(i, 2)], 0.0);
    }
    // Row and column marginals match a and b.
    for (i, &ai) in a.iter().enumerate() {
        let rsum: f64 = (0..3).map(|j| ot_res.plan[(i, j)]).sum();
        assert!((rsum - ai).abs() < 1e-9);
    }
    for (j, &bj) in b.iter().enumerate() {
        let csum: f64 = (0..4).map(|i| ot_res.plan[(i, j)]).sum();
        assert!((csum - bj).abs() < 1e-9);
    }

    // Small regularization stability check (reg = 1e-3, no NaN/Inf).
    let ot_small = sinkhorn_ot(
        &a,
        &b,
        cost_ab.as_ref(),
        &SinkhornConfig::new(1e-3).with_max_iter(5_000),
    )?;
    assert!(ot_small.transport_cost.is_finite() && ot_small.regularized_cost.is_finite());

    // Debiased Sinkhorn divergence: S_eps(a, a) == 0 to ~1e-14, S_eps(a, b) > 0, symmetric!
    let div_aa = sinkhorn_divergence(
        &a,
        &a,
        cost_aa.as_ref(),
        cost_aa.as_ref(),
        cost_aa.as_ref(),
        &scfg,
    )?;
    assert!(div_aa.converged && div_aa.divergence < 1e-13);

    let div_ab = sinkhorn_divergence(
        &a,
        &b,
        cost_ab.as_ref(),
        cost_aa.as_ref(),
        cost_bb.as_ref(),
        &scfg,
    )?;
    let cost_ba = Mat::from_fn(3, 4, |i, j| cost_ab[(j, i)]);
    let div_ba = sinkhorn_divergence(
        &b,
        &a,
        cost_ba.as_ref(),
        cost_bb.as_ref(),
        cost_aa.as_ref(),
        &scfg,
    )?;
    assert!(div_ab.converged && div_ab.divergence > 0.0);
    assert!((div_ab.divergence - div_ba.divergence).abs() < 1e-9);

    Ok(())
}
