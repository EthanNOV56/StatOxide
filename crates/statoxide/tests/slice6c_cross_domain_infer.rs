//! Slice 6C permanent integration & oracle tests:
//! Cross-domain composable first-order inference across `so-causal` (`DmlPlr`, `DmlIrm`),
//! `so-panel` (`PreparedFeOls`, `FeOlsModel`), and `so-survival` (`CoxPhModel`, `CoxTimeVarying`)
//! into `so-infer`.

#![cfg(all(
    feature = "infer",
    feature = "causal",
    feature = "panel",
    feature = "survival",
    feature = "reg",
    feature = "learners"
))]
#![allow(
    clippy::unwrap_used,
    reason = "integration tests unwrap validated deterministic fixtures and assert exact tolerances"
)]

use std::collections::HashSet;

use statoxide::prelude::*;

fn assert_close(actual: f64, expected: f64, rtol: f64, atol: f64, ctx: &str) {
    let diff = (actual - expected).abs();
    let bound = atol + rtol * expected.abs();
    assert!(
        diff <= bound,
        "{ctx}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > bound={bound:.3e}"
    );
}

fn assert_evidence_contract(report: &EvidenceReport) {
    assert_eq!(report.schema_version, EVIDENCE_SCHEMA_VERSION);
    let check_codes: HashSet<&str> = report
        .verified_checks
        .iter()
        .map(|c| c.code.as_str())
        .collect();
    let assump_codes: HashSet<&str> = report
        .unverified_assumptions
        .iter()
        .map(|a| a.code.as_str())
        .collect();
    assert!(
        check_codes.is_disjoint(&assump_codes),
        "verified_checks and unverified_assumptions codes must be strictly disjoint"
    );
    let json = serde_json::to_string(report).unwrap();
    let parsed: EvidenceReport = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.schema_version, 1);
    assert_eq!(parsed.verified_checks, report.verified_checks);
    assert_eq!(parsed.unverified_assumptions, report.unverified_assumptions);
}

// ============================================================================
// 1. `so-causal` DML (`DmlPlr` & `DmlIrm`) -> `so-infer::Estimate`
// ============================================================================

#[test]
fn slice6c_dml_plr_and_irm_oracles_cluster_folds_and_rejections() {
    let mut rng = SoRng::seed(20260601);
    let n = 240usize;
    let p = 4usize;
    let g_clusters = 24usize;
    let clusters_i64: Vec<i64> = (0..n).map(|i| (i / (n / g_clusters)) as i64).collect();
    let clusters_usize: Vec<usize> = clusters_i64.iter().map(|&c| c as usize).collect();
    let unit_ids: Vec<i64> = (0..n).map(|i| 1000 + i as i64).collect();

    let cluster_u: Vec<f64> = (0..g_clusters)
        .map(|_| 0.8 * rng.standard_normal())
        .collect();
    let mut x = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        for j in 0..p {
            x[(i, j)] = rng.standard_normal();
        }
    }

    let mut d1 = Vec::with_capacity(n);
    let mut d2 = Vec::with_capacity(n);
    let mut y_plr1 = Vec::with_capacity(n);
    let mut y_plr2 = Vec::with_capacity(n);
    for i in 0..n {
        let u = cluster_u[clusters_usize[i]];
        let d1i = 0.6 * x[(i, 0)] - 0.4 * x[(i, 1)] + 0.5 * u + 0.9 * rng.standard_normal();
        let d2i = -0.3 * x[(i, 1)] + 0.7 * x[(i, 2)] - 0.3 * u + 0.9 * rng.standard_normal();
        let y1i =
            1.75 * d1i + 0.8 * x[(i, 0)] - 0.5 * x[(i, 1)].sin() + u + 0.7 * rng.standard_normal();
        let y2i = 1.50 * d1i - 0.85 * d2i
            + 0.6 * x[(i, 0)]
            + 0.4 * x[(i, 2)]
            + u
            + 0.7 * rng.standard_normal();
        d1.push(d1i);
        d2.push(d2i);
        y_plr1.push(y1i);
        y_plr2.push(y2i);
    }

    let sample_iid = Sample::new(&unit_ids, None).unwrap();
    let sample_cl = Sample::new(&unit_ids, Some(&clusters_i64)).unwrap();
    let rows_iid = sample_iid.rows();
    let rows_cl = sample_cl.rows();

    let ml_l = RidgeLearner::default();
    let ml_m = RidgeLearner::default();
    let ml_clf = PenalizedLogitLearner::default();

    // 1A. Single-treatment PLR (PartiallingOut): exact parity vs DmlPlr::fit (HC0 & CR1/CR0 = sqrt(G/(G-1))).
    let d1_mat = Mat::from_fn(n, 1, |i, _| d1[i]);
    let cfg_iid = DmlConfig {
        n_folds: 4,
        n_rep: 1,
        seed: 42,
        ..DmlConfig::default()
    };
    let est_po_iid = DmlPlr::estimate(
        &rows_iid,
        &y_plr1,
        d1_mat.as_ref(),
        x.as_ref(),
        0,
        &ml_l,
        &ml_m,
        PlrScore::PartiallingOut,
        &cfg_iid,
    )
    .unwrap();
    let fit_po_iid = DmlPlr::fit(
        &y_plr1,
        d1_mat.as_ref(),
        x.as_ref(),
        &ml_l,
        &ml_m,
        PlrScore::PartiallingOut,
        &cfg_iid,
    )
    .unwrap();
    let inf_po_iid = est_po_iid
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    assert_close(
        inf_po_iid.estimate,
        fit_po_iid.coef[0],
        1e-13,
        1e-13,
        "PLR IID coef",
    );
    assert_close(
        inf_po_iid.std_error.unwrap(),
        fit_po_iid.std_error[0],
        1e-13,
        1e-13,
        "PLR IID HC0 SE",
    );
    assert!(est_po_iid.leaves().next().unwrap().centering_residual.abs() < 1e-13);

    // Clustered Sample auto-groups cross-fitting folds even when cfg.clusters is None!
    let est_po_cl = DmlPlr::estimate(
        &rows_cl,
        &y_plr1,
        d1_mat.as_ref(),
        x.as_ref(),
        0,
        &ml_l,
        &ml_m,
        PlrScore::PartiallingOut,
        &cfg_iid,
    )
    .unwrap();
    let cfg_cl = DmlConfig {
        clusters: Some(clusters_usize.clone()),
        ..cfg_iid.clone()
    };
    let fit_po_cl = DmlPlr::fit(
        &y_plr1,
        d1_mat.as_ref(),
        x.as_ref(),
        &ml_l,
        &ml_m,
        PlrScore::PartiallingOut,
        &cfg_cl,
    )
    .unwrap();
    let inf_po_cl = est_po_cl
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    let cr1_scale = ((g_clusters as f64) / ((g_clusters - 1) as f64)).sqrt();
    assert_close(
        inf_po_cl.estimate,
        fit_po_cl.coef[0],
        1e-13,
        1e-13,
        "PLR CL coef",
    );
    assert_close(
        inf_po_cl.std_error.unwrap() * cr1_scale,
        fit_po_cl.std_error[0],
        1e-13,
        1e-13,
        "PLR CL CR0*sqrt(G/(G-1)) == DmlResult CR1",
    );

    let rep_po_cl = est_po_cl
        .evidence(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    assert_evidence_contract(&rep_po_cl);
    assert!(
        rep_po_cl
            .verified_checks
            .iter()
            .any(|c| c.code == "dml_score_orthogonality_and_jacobian")
    );
    assert!(
        rep_po_cl
            .verified_checks
            .iter()
            .any(|c| c.code == "dml_cluster_grouped_cross_fitting")
    );
    assert!(
        rep_po_cl
            .unverified_assumptions
            .iter()
            .any(|a| a.code == "dml_conditional_unconfoundedness")
    );
    assert!(
        rep_po_cl
            .unverified_assumptions
            .iter()
            .any(|a| a.code == "dml_nuisance_convergence_rate")
    );

    // 1B. Multi-treatment PLR (p_d = 2, asymmetric LU IvType): contrast est[0] - est[1] vs DmlPlr::fit joint vcov.
    let d_mat = Mat::from_fn(n, 2, |i, j| if j == 0 { d1[i] } else { d2[i] });
    let ests_iv = DmlPlr::estimate_all(
        &rows_cl,
        &y_plr2,
        d_mat.as_ref(),
        x.as_ref(),
        &ml_l,
        &ml_m,
        PlrScore::IvType,
        &cfg_iid,
    )
    .unwrap();
    assert_eq!(ests_iv.len(), 2);
    let fit_iv_cl = DmlPlr::fit(
        &y_plr2,
        d_mat.as_ref(),
        x.as_ref(),
        &ml_l,
        &ml_m,
        PlrScore::IvType,
        &cfg_cl,
    )
    .unwrap();
    let diff_iv = ests_iv[0].try_sub(&ests_iv[1]).unwrap();
    let diff_iv_rev = ests_iv[1].try_sub(&ests_iv[0]).unwrap().try_neg().unwrap();
    let inf_diff_cl = diff_iv
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    let inf_diff_rev = diff_iv_rev
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    let v = &fit_iv_cl.vcov;
    let se_diff_cr1 = (v[(0, 0)] + v[(1, 1)] - 2.0 * v[(0, 1)]).sqrt();
    assert_close(
        inf_diff_cl.estimate,
        fit_iv_cl.coef[0] - fit_iv_cl.coef[1],
        1e-13,
        1e-13,
        "PLR IvType multi-d diff coef",
    );
    assert_close(
        inf_diff_cl.std_error.unwrap() * cr1_scale,
        se_diff_cr1,
        1e-13,
        1e-13,
        "PLR IvType multi-d diff CR0",
    );
    assert_close(
        inf_diff_cl.std_error.unwrap(),
        inf_diff_rev.std_error.unwrap(),
        1e-15,
        1e-15,
        "PLR IvType diff commutativity",
    );
    // Shared StageIdentity deduplicates leaves to 1!
    let expl_diff = diff_iv
        .explain(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    assert_eq!(expl_diff.leaves.len(), 1);

    // 1C. IRM (ATE and ATTE — verifying exact -(D_i / p_hat) * theta_hat ATTE centering!).
    let mut d_bin = Vec::with_capacity(n);
    let mut y_irm = Vec::with_capacity(n);
    for i in 0..n {
        let u = cluster_u[clusters_usize[i]];
        let logit = 0.45 * x[(i, 0)] - 0.50 * x[(i, 1)] + 0.25 * u;
        let prob = 1.0 / (1.0 + (-logit).exp());
        let di = if rng.next_f64() < prob { 1.0 } else { 0.0 };
        let tau_i = 2.2 + 0.8 * x[(i, 0)];
        let yi = tau_i * di + 0.7 * x[(i, 1)] + u + 0.6 * rng.standard_normal();
        d_bin.push(di);
        y_irm.push(yi);
    }

    let cfg_irm = DmlConfig {
        n_folds: 4,
        n_rep: 1,
        propensity_clip: 0.02,
        seed: 77,
        ..DmlConfig::default()
    };
    let est_ate = DmlIrm::estimate(
        &rows_cl,
        &y_irm,
        &d_bin,
        x.as_ref(),
        &ml_l,
        &ml_clf,
        IrmScore::Ate,
        &cfg_irm,
    )
    .unwrap();
    let cfg_irm_cl = DmlConfig {
        clusters: Some(clusters_usize.clone()),
        ..cfg_irm.clone()
    };
    let fit_ate_cl = DmlIrm::fit(
        &y_irm,
        &d_bin,
        x.as_ref(),
        &ml_l,
        &ml_clf,
        IrmScore::Ate,
        &cfg_irm_cl,
    )
    .unwrap();
    let inf_ate_cl = est_ate
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    assert_close(
        inf_ate_cl.estimate,
        fit_ate_cl.coef[0],
        1e-13,
        1e-13,
        "IRM ATE coef",
    );
    assert_close(
        inf_ate_cl.std_error.unwrap() * cr1_scale,
        fit_ate_cl.std_error[0],
        1e-13,
        1e-13,
        "IRM ATE CR0",
    );

    let est_atte = DmlIrm::estimate(
        &rows_cl,
        &y_irm,
        &d_bin,
        x.as_ref(),
        &ml_l,
        &ml_clf,
        IrmScore::Atte,
        &cfg_irm,
    )
    .unwrap();
    let fit_atte_cl = DmlIrm::fit(
        &y_irm,
        &d_bin,
        x.as_ref(),
        &ml_l,
        &ml_clf,
        IrmScore::Atte,
        &cfg_irm_cl,
    )
    .unwrap();
    let inf_atte_hc0 = est_atte
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    let inf_atte_cl = est_atte
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    assert_close(
        inf_atte_cl.estimate,
        fit_atte_cl.coef[0],
        1e-13,
        1e-13,
        "IRM ATTE coef",
    );
    assert_close(
        inf_atte_cl.std_error.unwrap() * cr1_scale,
        fit_atte_cl.std_error[0],
        1e-13,
        1e-13,
        "IRM ATTE CR0",
    );
    // Verify exact ATTE HC0 SE differs substantially (>3%) from the buggy naive `(psi_b - theta)/n` formula!
    let theta_atte = fit_atte_cl.coef[0];
    let psi_b_atte = &fit_atte_cl.psi_b[0];
    let nf = n as f64;
    let se_atte_naive = (psi_b_atte
        .iter()
        .map(|&b| ((b - theta_atte) / nf).powi(2))
        .sum::<f64>())
    .sqrt();
    let rel_diff_vs_naive =
        (inf_atte_hc0.std_error.unwrap() - se_atte_naive).abs() / inf_atte_hc0.std_error.unwrap();
    assert!(
        rel_diff_vs_naive > 0.03,
        "ATTE exact p-orthogonality SE should differ clearly from buggy naive centering (got {rel_diff_vs_naive:.4})"
    );
    assert!(est_atte.leaves().next().unwrap().centering_residual.abs() < 1e-13);

    // Paired DML contrast `est_ate - est_atte` and EvidenceReport check!
    let ate_minus_atte = est_ate.try_sub(&est_atte).unwrap();
    let rep_irm = ate_minus_atte
        .evidence(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    assert_evidence_contract(&rep_irm);
    assert!(
        rep_irm
            .verified_checks
            .iter()
            .any(|c| c.code == "dml_propensity_overlap")
    );

    // 1D. Negative / adversarial rejection contracts:
    // (a) n_rep != 1 -> UnsupportedOperation
    let cfg_rep2 = DmlConfig {
        n_rep: 2,
        ..cfg_iid.clone()
    };
    assert!(matches!(
        DmlPlr::estimate(
            &rows_iid,
            &y_plr1,
            d1_mat.as_ref(),
            x.as_ref(),
            0,
            &ml_l,
            &ml_m,
            PlrScore::PartiallingOut,
            &cfg_rep2
        ),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        DmlIrm::estimate(
            &rows_iid,
            &y_irm,
            &d_bin,
            x.as_ref(),
            &ml_l,
            &ml_clf,
            IrmScore::Ate,
            &cfg_rep2
        ),
        Err(SoError::UnsupportedOperation(_))
    ));

    // (b) DmlConfig::clusters splitting root Sample clusters -> InvalidInput
    let split_clusters: Vec<usize> = (0..n).map(|i| i % 8).collect();
    let cfg_split = DmlConfig {
        clusters: Some(split_clusters),
        ..cfg_iid.clone()
    };
    assert!(matches!(
        DmlPlr::estimate(
            &rows_cl,
            &y_plr1,
            d1_mat.as_ref(),
            x.as_ref(),
            0,
            &ml_l,
            &ml_m,
            PlrScore::PartiallingOut,
            &cfg_split
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        DmlIrm::estimate(
            &rows_cl,
            &y_irm,
            &d_bin,
            x.as_ref(),
            &ml_l,
            &ml_clf,
            IrmScore::Ate,
            &cfg_split
        ),
        Err(SoError::InvalidInput(_))
    ));

    // Valid coarsening of Sample clusters (24 -> 12 super-clusters) succeeds!
    let coarse_clusters: Vec<usize> = clusters_usize.iter().map(|&c| c / 2).collect();
    let cfg_coarse = DmlConfig {
        clusters: Some(coarse_clusters),
        ..cfg_iid.clone()
    };
    assert!(
        DmlPlr::estimate(
            &rows_cl,
            &y_plr1,
            d1_mat.as_ref(),
            x.as_ref(),
            0,
            &ml_l,
            &ml_m,
            PlrScore::PartiallingOut,
            &cfg_coarse
        )
        .is_ok()
    );

    // (c) Positivity / overlap violation on unclipped out-of-fold propensities -> NumericalInstability
    let cfg_tight_trim = DmlConfig {
        propensity_clip: 0.45,
        ..cfg_irm.clone()
    };
    assert!(matches!(
        DmlIrm::estimate(
            &rows_cl,
            &y_irm,
            &d_bin,
            x.as_ref(),
            &ml_l,
            &ml_clf,
            IrmScore::Ate,
            &cfg_tight_trim
        ),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        DmlIrm::estimate(
            &rows_cl,
            &y_irm,
            &d_bin,
            x.as_ref(),
            &ml_l,
            &ml_clf,
            IrmScore::Atte,
            &cfg_tight_trim
        ),
        Err(SoError::NumericalInstability(_))
    ));

    // (d) Singular multi-treatment Jacobian (d2 = 2 * d1) -> SingularMatrix
    let d_collinear = Mat::from_fn(n, 2, |i, j| if j == 0 { d1[i] } else { 2.0 * d1[i] });
    assert!(matches!(
        DmlPlr::estimate_all(
            &rows_iid,
            &y_plr1,
            d_collinear.as_ref(),
            x.as_ref(),
            &ml_l,
            &ml_m,
            PlrScore::PartiallingOut,
            &cfg_iid
        ),
        Err(SoError::SingularMatrix(_))
    ));

    // (e) Cross-domain contrast: `dml_plr - ols` on the exact same Sample!
    let x_ols = Mat::from_fn(n, 1 + p + 1, |i, j| {
        if j == 0 {
            1.0
        } else if j == 1 {
            d1[i]
        } else {
            x[(i, j - 2)]
        }
    });
    let est_ols = OlsModel::estimate(&rows_cl, x_ols.as_ref(), &y_plr1, 1).unwrap();
    let dml_minus_ols = est_po_cl.try_sub(&est_ols).unwrap();
    let inf_cross = dml_minus_ols
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    assert_eq!(inf_cross.status, InferenceStatus::Ok);
    assert!(inf_cross.std_error.unwrap() > 0.0);
    let rep_cross = dml_minus_ols
        .evidence(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    assert_evidence_contract(&rep_cross);
}

// ============================================================================
// 2. `so-panel` HDFE (`PreparedFeOls`, `FeOlsModel`) -> `so-infer::Estimate`
// ============================================================================

#[test]
fn slice6c_panel_hdfe_lsdv_parity_dk_identity_sur_and_conley_taber() {
    let mut rng = SoRng::seed(20260603);

    // 18 firms x 8 regular calendar years (2000..2007) + 1 firm singleton + 2-row cascading singleton (1 zero-weight)!
    let mut unit_ids = Vec::new();
    let mut firms = Vec::new();
    let mut years = Vec::new();
    let mut states = Vec::new();
    let mut weights = Vec::new();
    let mut uid = 5000_i64;
    for firm in 0..18usize {
        let state = firm / 3;
        for yr_idx in 0..8usize {
            unit_ids.push(uid);
            firms.push(firm);
            years.push(2000_i64 + yr_idx as i64);
            states.push(state as i64);
            weights.push(1.0 + 0.4 * ((firm % 4) as f64) + 0.1 * (yr_idx as f64));
            uid += 1;
        }
    }
    // Firm 18: direct singleton in 2003
    unit_ids.push(uid);
    firms.push(18);
    years.push(2003);
    states.push(0);
    weights.push(2.0);
    uid += 1;
    // Firm 19: positive weight in 2004, zero weight in 2005 -> cascading singleton drop!
    unit_ids.push(uid);
    firms.push(19);
    years.push(2004);
    states.push(1);
    weights.push(1.5);
    uid += 1;
    unit_ids.push(uid);
    firms.push(19);
    years.push(2005);
    states.push(1);
    weights.push(0.0);

    let n_total = unit_ids.len();
    assert_eq!(n_total, 147);
    let year_fe: Vec<usize> = years.iter().map(|&y| (y - 2000) as usize).collect();
    let state_usize: Vec<usize> = states.iter().map(|&s| s as usize).collect();

    let alpha_f: Vec<f64> = (0..20).map(|_| 1.2 * rng.standard_normal()).collect();
    let gamma_t: Vec<f64> = (0..8).map(|_| 0.8 * rng.standard_normal()).collect();
    let state_u: Vec<f64> = (0..6).map(|_| 0.5 * rng.standard_normal()).collect();

    let mut x = Mat::<f64>::zeros(n_total, 2);
    let mut y1 = Vec::with_capacity(n_total);
    let mut y2 = Vec::with_capacity(n_total);
    for i in 0..n_total {
        let x1i = rng.standard_normal() + 0.3 * ((firms[i] % 5) as f64);
        let x2i = rng.standard_normal() - 0.2 * (year_fe[i] as f64);
        x[(i, 0)] = x1i;
        x[(i, 1)] = x2i;
        let e1 = state_u[state_usize[i]] + 0.7 * rng.standard_normal();
        let e2 = 0.6 * e1 + 0.5 * rng.standard_normal();
        y1.push(1.35 * x1i - 0.75 * x2i + alpha_f[firms[i]] + gamma_t[year_fe[i]] + e1);
        y2.push(0.55 * x1i + 0.40 * x2i + 0.5 * alpha_f[firms[i]] - 0.3 * gamma_t[year_fe[i]] + e2);
    }

    let sample_state = Sample::new(&unit_ids, Some(&states))
        .unwrap()
        .with_time_axis(&years)
        .unwrap();
    let sample_time_cl = Sample::new(&unit_ids, Some(&years))
        .unwrap()
        .with_time_axis(&years)
        .unwrap();
    let rows_state = sample_state.rows();
    let rows_time = sample_time_cl.rows();

    let fe_cfg = FeOlsConfig {
        weights: statoxide::core::Weights::Analytic(weights.clone()),
        drop_singletons: true,
        hdfe_tol: 1e-13,
        ..FeOlsConfig::default()
    };
    let prepared =
        FeOlsModel::prepare(x.as_ref(), &[firms.as_slice(), year_fe.as_slice()], &fe_cfg).unwrap();
    assert_eq!(prepared.n_obs(), 144);
    assert_eq!(prepared.n_singletons_dropped(), 2);

    // Multi-outcome reuse on ONE PreparedFeOls (zero re-demeaning/re-factorization of X)!
    let est_y1_all = prepared
        .estimate_outcome_all(&rows_state, &y1, None)
        .unwrap();
    let est_y1 = est_y1_all[0].clone();
    let est_y2 = prepared
        .estimate_outcome(&rows_state, &y2, None, 0)
        .unwrap();
    let est_y1_time = prepared.estimate_outcome(&rows_time, &y1, None, 0).unwrap();

    assert_eq!(est_y1.n_root(), 147);
    assert_eq!(est_y1.support_len(), 144);
    let rep_fe = est_y1
        .evidence(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    assert_evidence_contract(&rep_fe);
    if let MethodEvidence::FirstOrder {
        excluded_root_units,
        union_support_len,
        ..
    } = rep_fe.method
    {
        assert_eq!(excluded_root_units, 3);
        assert_eq!(union_support_len, 144);
    } else {
        panic!("expected FirstOrder evidence");
    }
    assert!(
        rep_fe
            .verified_checks
            .iter()
            .any(|c| c.code == "hdfe_projection_and_full_rank")
    );
    assert!(
        rep_fe
            .unverified_assumptions
            .iter()
            .any(|a| a.code == "hdfe_conditional_exogeneity")
    );

    // Independent explicit LSDV WLS oracle via `OlsModel::estimate` on the 144 active rows
    // (weighted LSDV design = sqrt(w) * [x1, x2, firm_0..17, year_1..7], full rank 2 + 18 + 7 = 27)!
    let active_ids: Vec<i64> = unit_ids[..144].to_vec();
    let active_rows_state = sample_state.select(&active_ids).unwrap();
    let p_lsdv = 2 + 18 + 7;
    let x_lsdv_w = Mat::from_fn(144, p_lsdv, |i, j| {
        let sw = weights[i].sqrt();
        if j < 2 {
            sw * x[(i, j)]
        } else if j < 20 {
            if firms[i] == j - 2 { sw } else { 0.0 }
        } else if year_fe[i] == j - 19 {
            sw
        } else {
            0.0
        }
    });
    let y1_w: Vec<f64> = (0..144).map(|i| weights[i].sqrt() * y1[i]).collect();
    let y2_w: Vec<f64> = (0..144).map(|i| weights[i].sqrt() * y2[i]).collect();
    let est_lsdv1 = OlsModel::estimate(&active_rows_state, x_lsdv_w.as_ref(), &y1_w, 0).unwrap();
    let est_lsdv2 = OlsModel::estimate(&active_rows_state, x_lsdv_w.as_ref(), &y2_w, 0).unwrap();

    // Verify < 1e-12 parity on point estimate, HC0, CR0, DK(0), DK(2), and cross-outcome SUR contrast!
    let req_hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let req_cr0 = InferenceRequest::new(InferenceVcov::Cr0);
    let req_dk0 = InferenceRequest::new(InferenceVcov::DriscollKraay(HacSpec::newey_west(0)));
    let req_dk2 = InferenceRequest::new(InferenceVcov::DriscollKraay(HacSpec::newey_west(2)));

    let inf_hc0 = est_y1.infer(&req_hc0).unwrap();
    let inf_cr0 = est_y1.infer(&req_cr0).unwrap();
    let inf_dk0 = est_y1.infer(&req_dk0).unwrap();
    let inf_dk2 = est_y1.infer(&req_dk2).unwrap();
    let inf_time_cr0 = est_y1_time.infer(&req_cr0).unwrap();

    assert_close(
        inf_hc0.estimate,
        est_lsdv1.value(),
        1e-12,
        1e-12,
        "HDFE vs LSDV coef",
    );
    assert_close(
        inf_hc0.std_error.unwrap(),
        est_lsdv1.infer(&req_hc0).unwrap().std_error.unwrap(),
        1e-12,
        1e-12,
        "HDFE vs LSDV HC0",
    );
    assert_close(
        inf_cr0.std_error.unwrap(),
        est_lsdv1.infer(&req_cr0).unwrap().std_error.unwrap(),
        1e-12,
        1e-12,
        "HDFE vs LSDV CR0",
    );
    assert_close(
        inf_dk0.std_error.unwrap(),
        est_lsdv1.infer(&req_dk0).unwrap().std_error.unwrap(),
        1e-12,
        1e-12,
        "HDFE vs LSDV DK(0)",
    );
    assert_close(
        inf_dk2.std_error.unwrap(),
        est_lsdv1.infer(&req_dk2).unwrap().std_error.unwrap(),
        1e-12,
        1e-12,
        "HDFE vs LSDV DK(2)",
    );
    // Exact < 1e-15 identity: DriscollKraay(FixedLags(0)) == CR0(cluster = time)!
    assert_close(
        inf_dk0.std_error.unwrap(),
        inf_time_cr0.std_error.unwrap(),
        1e-15,
        1e-15,
        "DK(0) == CR0(time)",
    );

    // Cross-outcome SUR contrast `est_y1 - est_y2` matches joint LSDV SUR contrast!
    let sur_fe = est_y1.try_sub(&est_y2).unwrap();
    let sur_lsdv = est_lsdv1.try_sub(&est_lsdv2).unwrap();
    assert_close(
        sur_fe.infer(&req_cr0).unwrap().std_error.unwrap(),
        sur_lsdv.infer(&req_cr0).unwrap().std_error.unwrap(),
        1e-12,
        1e-12,
        "PreparedFeOls SUR contrast CR0 vs LSDV",
    );

    // Exact fixest SSC ratio against FeOlsModel::fit(OneWayCluster, small_sample_correction=true/false)!
    let fit_raw = FeOlsModel::fit(
        &y1,
        x.as_ref(),
        &[firms.as_slice(), year_fe.as_slice()],
        &FeOlsConfig {
            vcov: PanelVcovSpec::OneWayCluster {
                clusters: state_usize.clone(),
                small_sample_correction: false,
            },
            ..fe_cfg.clone()
        },
    )
    .unwrap();
    assert_close(
        fit_raw.std_errors[0],
        inf_cr0.std_error.unwrap(),
        1e-12,
        1e-12,
        "FeOlsModel raw CR0 parity",
    );
    let fit_ssc = FeOlsModel::fit(
        &y1,
        x.as_ref(),
        &[firms.as_slice(), year_fe.as_slice()],
        &FeOlsConfig {
            vcov: PanelVcovSpec::OneWayCluster {
                clusters: state_usize.clone(),
                small_sample_correction: true,
            },
            ..fe_cfg.clone()
        },
    )
    .unwrap();
    let ssc_factor = ((6.0_f64 / 5.0) * (143.0 / 134.0)).sqrt();
    assert_close(
        fit_ssc.std_errors[0],
        inf_cr0.std_error.unwrap() * ssc_factor,
        1e-12,
        1e-12,
        "FeOlsModel SSC ratio",
    );

    // 0-ULP / <1e-14 Weight-Scale Invariance under w -> 2^40 * w!
    let w_scaled: Vec<f64> = weights.iter().map(|&w| w * 2.0_f64.powi(40)).collect();
    let est_w_prop = prepared
        .estimate_outcome(&rows_state, &y1, Some(&w_scaled), 0)
        .unwrap();
    assert_close(
        est_w_prop.value(),
        est_y1.value(),
        1e-15,
        1e-15,
        "PreparedFeOls proportional weight scale coef",
    );
    assert_close(
        est_w_prop.infer(&req_cr0).unwrap().std_error.unwrap(),
        inf_cr0.std_error.unwrap(),
        1e-15,
        1e-15,
        "PreparedFeOls proportional weight scale CR0",
    );
    let est_w_reprep = FeOlsModel::estimate(
        &rows_state,
        &y1,
        x.as_ref(),
        &[firms.as_slice(), year_fe.as_slice()],
        0,
        &FeOlsConfig {
            weights: statoxide::core::Weights::Analytic(w_scaled),
            ..fe_cfg.clone()
        },
    )
    .unwrap();
    assert_close(
        est_w_reprep.infer(&req_cr0).unwrap().std_error.unwrap(),
        inf_cr0.std_error.unwrap(),
        1e-14,
        1e-14,
        "FeOlsModel re-prepared weight scale CR0",
    );
    // Non-proportional weights rejected cleanly!
    let mut w_bad = weights.clone();
    w_bad[0] *= 3.0;
    assert!(matches!(
        prepared.estimate_outcome(&rows_state, &y1, Some(&w_bad), 0),
        Err(SoError::InvalidInput(_))
    ));

    // Formula path `FeOlsModel::estimate_formula` + TableView verification + cross-domain ratio `fe_ols / mean`!
    let x1_col: Vec<f64> = (0..n_total).map(|i| x[(i, 0)]).collect();
    let x2_col: Vec<f64> = (0..n_total).map(|i| x[(i, 1)]).collect();
    let firms_i64: Vec<i64> = firms.iter().map(|&f| f as i64).collect();
    let tbl = Table::from_columns([
        ("id", OwnedColumn::I64(unit_ids.clone())),
        ("y1", OwnedColumn::F64(y1.clone())),
        ("x1", OwnedColumn::F64(x1_col)),
        ("x2", OwnedColumn::F64(x2_col)),
        ("firm", OwnedColumn::I64(firms_i64)),
        ("year", OwnedColumn::I64(years.clone())),
    ])
    .unwrap();
    let est_formula = FeOlsModel::estimate_formula(
        &rows_state,
        "y1 ~ x1 + x2 | firm + year",
        &tbl.as_view(),
        "id",
        "x1",
        &fe_cfg,
    )
    .unwrap();
    assert_close(
        est_formula.value(),
        est_y1.value(),
        1e-13,
        1e-13,
        "estimate_formula coef parity",
    );
    assert_close(
        est_formula.infer(&req_cr0).unwrap().std_error.unwrap(),
        inf_cr0.std_error.unwrap(),
        1e-13,
        1e-13,
        "estimate_formula CR0 parity",
    );
    // Cross-domain ratio `fe_ols / mean` on shared Sample!
    let y1_pos: Vec<f64> = y1.iter().map(|&v| v + 25.0).collect();
    let est_mean = mean_estimate(&rows_state, &y1_pos).unwrap();
    let ratio_est = est_y1.try_div(&est_mean).unwrap();
    assert_eq!(
        ratio_est.infer(&req_cr0).unwrap().status,
        InferenceStatus::Ok
    );

    // Rank-deficient demeaned design (column 1 = firm-invariant constant within firm FE) -> SingularMatrix!
    let x_rank_def = Mat::from_fn(n_total, 2, |i, j| {
        if j == 0 {
            x[(i, 0)]
        } else {
            (firms[i] as f64) * 3.0 + 1.0
        }
    });
    assert!(matches!(
        FeOlsModel::estimate(
            &rows_state,
            &y1,
            x_rank_def.as_ref(),
            &[firms.as_slice(), year_fe.as_slice()],
            0,
            &fe_cfg
        ),
        Err(SoError::SingularMatrix(_))
    ));

    // Conley-Taber single-treated-cluster TWFE guard (pi_0 = 0.80 -> full TWFE leverage is ONLY 0.20,
    // while crossed-FE cell-recentered leverage is EXACTLY 1.00 -> HC0 & DK succeed, CR0 rejects loudly!).
    let n_ct = 20 * 6;
    let uid_ct: Vec<i64> = (0..n_ct).map(|i| i as i64).collect();
    let firm_ct: Vec<usize> = (0..n_ct).map(|i| i / 6).collect();
    let year_ct: Vec<usize> = (0..n_ct).map(|i| i % 6).collect();
    let year_ct_i64: Vec<i64> = year_ct.iter().map(|&t| 2010 + t as i64).collect();
    let state_ct: Vec<i64> = firm_ct
        .iter()
        .map(|&f| {
            if f < 16 {
                0
            } else if f < 18 {
                1
            } else if f == 18 {
                2
            } else {
                3
            }
        })
        .collect();
    let d_ct = Mat::from_fn(n_ct, 1, |i, _| {
        if state_ct[i] == 0 && year_ct[i] >= 3 {
            1.0
        } else {
            0.0
        }
    });
    let y_ct: Vec<f64> = (0..n_ct)
        .map(|i| {
            1.5 * d_ct[(i, 0)]
                + 0.2 * (firm_ct[i] as f64)
                + 0.3 * (year_ct[i] as f64)
                + rng.standard_normal()
        })
        .collect();
    let sample_ct = Sample::new(&uid_ct, Some(&state_ct))
        .unwrap()
        .with_time_axis(&year_ct_i64)
        .unwrap();
    let est_ct = FeOlsModel::estimate(
        &sample_ct.rows(),
        &y_ct,
        d_ct.as_ref(),
        &[firm_ct.as_slice(), year_ct.as_slice()],
        0,
        &FeOlsConfig::default(),
    )
    .unwrap();
    // HC0 and Driscoll-Kraay succeed while CR0 MUST reject with InsufficientObservations!
    assert_eq!(est_ct.infer(&req_hc0).unwrap().status, InferenceStatus::Ok);
    assert_eq!(est_ct.infer(&req_dk0).unwrap().status, InferenceStatus::Ok);
    assert!(matches!(
        est_ct.infer(&req_cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));

    // Zero false positives: 2 treated states (states 0 and 1) passes CR0 cleanly!
    let d_ct2 = Mat::from_fn(n_ct, 1, |i, _| {
        if (state_ct[i] == 0 || state_ct[i] == 1) && year_ct[i] >= 3 {
            1.0
        } else {
            0.0
        }
    });
    let est_ct2 = FeOlsModel::estimate(
        &sample_ct.rows(),
        &y_ct,
        d_ct2.as_ref(),
        &[firm_ct.as_slice(), year_ct.as_slice()],
        0,
        &FeOlsConfig::default(),
    )
    .unwrap();
    assert_eq!(est_ct2.infer(&req_cr0).unwrap().status, InferenceStatus::Ok);
}

// ============================================================================
// 3. `so-survival` Cox PH & `CoxTimeVarying` -> `so-infer::Estimate`
// ============================================================================

#[test]
fn slice6c_cox_ph_and_time_varying_efron_breslow_oracles_and_separation() {
    let mut rng = SoRng::seed(20260604);
    let n = 120usize;
    let g_clusters = 15usize;
    let clusters_i64: Vec<i64> = (0..n).map(|i| (i / (n / g_clusters)) as i64).collect();
    let clusters_usize: Vec<usize> = clusters_i64.iter().map(|&c| c as usize).collect();
    let strata: Vec<usize> = (0..n).map(|i| i % 2).collect();
    let unit_ids: Vec<i64> = (0..n).map(|i| 9000 + i as i64).collect();

    let mut x = Mat::<f64>::zeros(n, 2);
    let mut durations = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = rng.standard_normal();
        let x2 = (if rng.next_f64() < 0.45 { 1.0 } else { 0.0 }) - 0.3 * x1;
        x[(i, 0)] = x1;
        x[(i, 1)] = x2;
        let rate = (0.75 * x1 - 0.55 * x2 + 0.25 * (strata[i] as f64)).exp();
        let raw_t = rng.standard_exponential() / rate;
        // Heavy discrete ties in 1..=12 so Efron != Breslow!
        durations.push((raw_t * 6.0).ceil().clamp(1.0, 12.0));
        events.push(rng.next_f64() < 0.78);
        weights.push(0.5 + 1.5 * rng.next_f64());
    }

    let sample = Sample::new(&unit_ids, Some(&clusters_i64)).unwrap();
    let rows = sample.rows();
    let req_hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let req_cr0 = InferenceRequest::new(InferenceVcov::Cr0);

    // 3A. Stratified heavy-ties Efron & Breslow + case-weighted Efron & Breslow parity vs CoxPhModel::fit!
    for (tie_method, use_weights) in [
        (SurvTieMethod::Efron, false),
        (SurvTieMethod::Breslow, false),
        (SurvTieMethod::Efron, true),
        (SurvTieMethod::Breslow, true),
    ] {
        let cfg = CoxConfig {
            tie_method,
            strata: if use_weights {
                None
            } else {
                Some(strata.clone())
            },
            weights: if use_weights {
                Weights::Analytic(weights.clone())
            } else {
                Weights::Uniform
            },
            robust: true,
            tol: 1e-13,
            ..CoxConfig::default()
        };
        let ests = CoxPhModel::estimate_all(&rows, x.as_ref(), &durations, &events, &cfg).unwrap();
        assert_eq!(ests.len(), 2);
        // Exact score conservation sum_i U_i(beta_hat) == 0 -> centering_residual ~ 0!
        for est in &ests {
            let leaf = est.leaves().next().unwrap();
            assert!(
                leaf.centering_residual.abs() < 1e-12,
                "Cox score conservation failed for {tie_method:?} weighted={use_weights}: {}",
                leaf.centering_residual
            );
        }

        let fit_hc0 = CoxPhModel::fit(x.as_ref(), &durations, &events, &cfg).unwrap();
        let fit_cr0 = CoxPhModel::fit(
            x.as_ref(),
            &durations,
            &events,
            &CoxConfig {
                clusters: Some(clusters_usize.clone()),
                ..cfg.clone()
            },
        )
        .unwrap();

        for j in 0..2 {
            assert_close(
                ests[j].value(),
                fit_hc0.coefficients[j],
                1e-12,
                1e-12,
                "Cox coef parity",
            );
            assert_close(
                ests[j].infer(&req_hc0).unwrap().std_error.unwrap(),
                fit_hc0.std_errors[j],
                1e-12,
                1e-12,
                "Cox HC0 Lin-Wei SE parity",
            );
            assert_close(
                ests[j].infer(&req_cr0).unwrap().std_error.unwrap(),
                fit_cr0.std_errors[j],
                1e-12,
                1e-12,
                "Cox CR0 Lin-Wei SE parity",
            );
        }

        // Joint multi-parameter contrast `2 * beta_0 - beta_1` matches exact cluster sandwich!
        let contrast = ests[0]
            .try_mul_const(2.0)
            .unwrap()
            .try_sub(&ests[1])
            .unwrap();
        let v_cl = &fit_cr0.vcov;
        let expected_se = (4.0 * v_cl[(0, 0)] + v_cl[(1, 1)] - 4.0 * v_cl[(0, 1)]).sqrt();
        assert_close(
            contrast.infer(&req_cr0).unwrap().std_error.unwrap(),
            expected_se,
            1e-12,
            1e-12,
            "Cox 2*b0 - b1 contrast CR0",
        );
        assert_eq!(contrast.explain(&req_cr0).unwrap().leaves.len(), 1);
    }

    // Verify Efron vs Breslow distinction on heavy ties!
    let est_efron = CoxPhModel::estimate(
        &rows,
        x.as_ref(),
        &durations,
        &events,
        0,
        &CoxConfig {
            tie_method: SurvTieMethod::Efron,
            strata: Some(strata.clone()),
            tol: 1e-13,
            ..CoxConfig::default()
        },
    )
    .unwrap();
    let est_breslow = CoxPhModel::estimate(
        &rows,
        x.as_ref(),
        &durations,
        &events,
        0,
        &CoxConfig {
            tie_method: SurvTieMethod::Breslow,
            strata: Some(strata.clone()),
            tol: 1e-13,
            ..CoxConfig::default()
        },
    )
    .unwrap();
    let efron_bres_rel = (est_efron.infer(&req_hc0).unwrap().std_error.unwrap()
        - est_breslow.infer(&req_hc0).unwrap().std_error.unwrap())
    .abs()
        / est_efron.infer(&req_hc0).unwrap().std_error.unwrap();
    assert!(
        efron_bres_rel > 0.02,
        "Heavy-tie Efron and Breslow SEs must remain clearly distinct (got {efron_bres_rel:.4})"
    );
    // Paired cross-tie / cross-endpoint contrast `est_efron - est_breslow`!
    let cox_diff = est_efron.try_sub(&est_breslow).unwrap();
    assert_eq!(
        cox_diff.infer(&req_cr0).unwrap().status,
        InferenceStatus::Ok
    );
    let rep_cox = est_efron.evidence(&req_cr0).unwrap();
    assert_evidence_contract(&rep_cox);
    assert!(
        rep_cox
            .verified_checks
            .iter()
            .any(|c| c.code == "cox_partial_likelihood_convergence_and_curvature")
    );
    assert!(
        rep_cox
            .unverified_assumptions
            .iter()
            .any(|a| a.code == "cox_independent_censoring")
    );

    // 3B. Weight-scale invariance (w -> 2^40 * w) & covariate affine rescaling invariance!
    let w_base = weights.clone();
    let w_huge: Vec<f64> = weights.iter().map(|&w| w * 2.0_f64.powi(40)).collect();
    let est_w1 = CoxPhModel::estimate(
        &rows,
        x.as_ref(),
        &durations,
        &events,
        0,
        &CoxConfig {
            weights: Weights::Analytic(w_base),
            tol: 1e-13,
            ..CoxConfig::default()
        },
    )
    .unwrap();
    let est_w2 = CoxPhModel::estimate(
        &rows,
        x.as_ref(),
        &durations,
        &events,
        0,
        &CoxConfig {
            weights: Weights::Analytic(w_huge),
            tol: 1e-13,
            ..CoxConfig::default()
        },
    )
    .unwrap();
    assert_close(
        est_w1.value(),
        est_w2.value(),
        1e-14,
        1e-14,
        "Cox weight-scale coef",
    );
    assert_close(
        est_w1.infer(&req_hc0).unwrap().std_error.unwrap(),
        est_w2.infer(&req_hc0).unwrap().std_error.unwrap(),
        1e-14,
        1e-14,
        "Cox weight-scale HC0 SE",
    );

    let x_scaled = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            1e5 * x[(i, 0)] + 42.0
        } else {
            1e-4 * x[(i, 1)] - 7.0
        }
    });
    let est_x_scaled = CoxPhModel::estimate(
        &rows,
        x_scaled.as_ref(),
        &durations,
        &events,
        0,
        &CoxConfig {
            strata: Some(strata.clone()),
            tol: 1e-13,
            ..CoxConfig::default()
        },
    )
    .unwrap();
    assert_close(
        est_x_scaled.infer(&req_cr0).unwrap().statistic.unwrap(),
        est_efron.infer(&req_cr0).unwrap().statistic.unwrap(),
        1e-11,
        1e-11,
        "Cox affine covariate rescaling z-stat invariance",
    );

    // 3C. Formula path `CoxPhModel::estimate_formula`
    let x1_vec: Vec<f64> = (0..n).map(|i| x[(i, 0)]).collect();
    let x2_vec: Vec<f64> = (0..n).map(|i| x[(i, 1)]).collect();
    let tbl_cox = Table::from_columns([
        ("id", OwnedColumn::I64(unit_ids.clone())),
        ("time", OwnedColumn::F64(durations.clone())),
        ("event", OwnedColumn::Bool(events.clone())),
        ("x1", OwnedColumn::F64(x1_vec)),
        ("x2", OwnedColumn::F64(x2_vec)),
    ])
    .unwrap();
    let est_cox_formula = CoxPhModel::estimate_formula(
        &rows,
        "x1 + x2",
        &tbl_cox.as_view(),
        "id",
        "time",
        "event",
        "x1",
        &CoxConfig {
            tie_method: SurvTieMethod::Efron,
            strata: Some(strata.clone()),
            tol: 1e-13,
            ..CoxConfig::default()
        },
    )
    .unwrap();
    assert_close(
        est_cox_formula.value(),
        est_efron.value(),
        1e-13,
        1e-13,
        "Cox estimate_formula coef",
    );
    assert_close(
        est_cox_formula.infer(&req_cr0).unwrap().std_error.unwrap(),
        est_efron.infer(&req_cr0).unwrap().std_error.unwrap(),
        1e-13,
        1e-13,
        "Cox estimate_formula CR0",
    );

    // 3D. Counting-Process `CoxTimeVarying` (100 episodes -> 40 unique subjects -> 10 clinics)!
    let n_subj = 40usize;
    let subj_ids_root: Vec<i64> = (0..n_subj).map(|s| 7000 + s as i64).collect();
    let clinic_ids: Vec<i64> = (0..n_subj).map(|s| (s / 4) as i64).collect();
    let mut ep_subj_i64 = Vec::new();
    let mut ep_subj_usize = Vec::new();
    let mut ep_start = Vec::new();
    let mut ep_stop = Vec::new();
    let mut ep_ev = Vec::new();
    let mut ep_z1 = Vec::new();
    let mut ep_z2 = Vec::new();
    for (s_id, &subj_id) in subj_ids_root.iter().enumerate() {
        let k_ep = if s_id.is_multiple_of(3) { 2 } else { 3 };
        let mut t0 = 0.0_f64;
        for ep in 0..k_ep {
            let dt = (1 + rng.gen_range_usize(4).unwrap()) as f64;
            let t1 = t0 + dt;
            let z1 = rng.standard_normal();
            let z2 = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
            let ev = rng.next_f64() < if ep == k_ep - 1 { 0.45 } else { 0.25 };
            ep_subj_i64.push(subj_id);
            ep_subj_usize.push(s_id);
            ep_start.push(t0);
            ep_stop.push(t1);
            ep_ev.push(ev);
            ep_z1.push(z1);
            ep_z2.push(z2);
            t0 = t1;
        }
    }
    let m_ep = ep_start.len();
    let x_ag = Mat::from_fn(m_ep, 2, |i, j| if j == 0 { ep_z1[i] } else { ep_z2[i] });
    let sample_subj = Sample::new(&subj_ids_root, Some(&clinic_ids)).unwrap();
    let cfg_ag = CoxConfig {
        tie_method: SurvTieMethod::Efron,
        robust: true,
        tol: 1e-13,
        ..CoxConfig::default()
    };
    let est_ag = CoxTimeVarying::estimate(
        &sample_subj.rows(),
        x_ag.as_ref(),
        &ep_start,
        &ep_stop,
        &ep_ev,
        &ep_subj_i64,
        0,
        &cfg_ag,
    )
    .unwrap();
    let fit_ag_subj = CoxTimeVarying::fit(
        x_ag.as_ref(),
        &ep_start,
        &ep_stop,
        &ep_ev,
        Some(&ep_subj_usize),
        &cfg_ag,
    )
    .unwrap();
    let fit_ag_clinic = CoxTimeVarying::fit(
        x_ag.as_ref(),
        &ep_start,
        &ep_stop,
        &ep_ev,
        Some(&ep_subj_usize.iter().map(|&s| s / 4).collect::<Vec<usize>>()),
        &cfg_ag,
    )
    .unwrap();
    assert_close(
        est_ag.value(),
        fit_ag_subj.coefficients[0],
        1e-12,
        1e-12,
        "CoxTimeVarying coef",
    );
    // Subject-level HC0 on subject-aggregated contributions == subject-clustered Andersen-Gill SE!
    assert_close(
        est_ag.infer(&req_hc0).unwrap().std_error.unwrap(),
        fit_ag_subj.std_errors[0],
        1e-12,
        1e-12,
        "CoxTimeVarying subject-HC0 == cluster(id)",
    );
    // Higher-level clinic CR0 == clinic-clustered Andersen-Gill SE!
    assert_close(
        est_ag.infer(&req_cr0).unwrap().std_error.unwrap(),
        fit_ag_clinic.std_errors[0],
        1e-12,
        1e-12,
        "CoxTimeVarying clinic-CR0 == cluster(clinic)",
    );
    let rep_ag = est_ag.evidence(&req_cr0).unwrap();
    assert_evidence_contract(&rep_ag);
    assert!(
        rep_ag
            .verified_checks
            .iter()
            .any(|c| c.code == "cox_counting_process_non_overlapping_episodes")
    );

    // Overlapping within-subject intervals rejected -> InvalidInput!
    let mut bad_start = ep_start.clone();
    bad_start[1] = ep_stop[0] - 0.5;
    assert!(matches!(
        CoxTimeVarying::estimate(
            &sample_subj.rows(),
            x_ag.as_ref(),
            &bad_start,
            &ep_stop,
            &ep_ev,
            &ep_subj_i64,
            0,
            &cfg_ag
        ),
        Err(SoError::InvalidInput(_))
    ));
    // Unknown subject_unit_id rejected -> InvalidInput!
    let mut bad_ids = ep_subj_i64.clone();
    bad_ids[0] = -99999;
    assert!(matches!(
        CoxTimeVarying::estimate(
            &sample_subj.rows(),
            x_ag.as_ref(),
            &ep_start,
            &ep_stop,
            &ep_ev,
            &bad_ids,
            0,
            &cfg_ag
        ),
        Err(SoError::InvalidInput(_))
    ));

    // 3E. Cox Adversarial Rejections:
    // (a) TieMethod::Exact -> UnsupportedOperation
    assert!(matches!(
        CoxPhModel::estimate(
            &rows,
            x.as_ref(),
            &durations,
            &events,
            0,
            &CoxConfig {
                tie_method: SurvTieMethod::Exact,
                ..CoxConfig::default()
            }
        ),
        Err(SoError::UnsupportedOperation(_))
    ));
    // (b) penalizer > 0.0 -> UnsupportedOperation
    assert!(matches!(
        CoxPhModel::estimate(
            &rows,
            x.as_ref(),
            &durations,
            &events,
            0,
            &CoxConfig {
                penalizer: 0.1,
                ..CoxConfig::default()
            }
        ),
        Err(SoError::UnsupportedOperation(_))
    ));
    // (c) Non-convergence (max_iter = 1) -> ConvergenceFailure
    assert!(matches!(
        CoxPhModel::estimate(
            &rows,
            x.as_ref(),
            &durations,
            &events,
            0,
            &CoxConfig {
                max_iter: 1,
                tol: 1e-14,
                ..CoxConfig::default()
            }
        ),
        Err(SoError::ConvergenceFailure { .. })
    ));
    // (d) 2D Partial Monotone Separation -> NumericalInstability (NEVER SE = 0.0!)
    let n_sep = 40usize;
    let uid_sep: Vec<i64> = (0..n_sep).map(|i| i as i64).collect();
    let t_sep: Vec<f64> = (1..=n_sep).map(|i| i as f64).collect();
    let ev_sep: Vec<bool> = (0..n_sep).map(|i| i < 38).collect();
    let x_sep = Mat::from_fn(n_sep, 2, |i, j| {
        if j == 0 {
            if i >= 38 { 1.0 } else { 0.0 }
        } else {
            rng.standard_normal()
        }
    });
    let sample_sep = Sample::new(&uid_sep, None).unwrap();
    assert!(matches!(
        CoxPhModel::estimate(
            &sample_sep.rows(),
            x_sep.as_ref(),
            &t_sep,
            &ev_sep,
            0,
            &CoxConfig::default()
        ),
        Err(SoError::NumericalInstability(_))
    ));

    // (e) Single-event-cluster Cox: HC0 succeeds while CR0 rejects with InsufficientObservations!
    let ev_one_cl: Vec<bool> = (0..n)
        .map(|i| clusters_usize[i] == 0 && events[i])
        .collect();
    let est_one_cl = CoxPhModel::estimate(
        &rows,
        x.as_ref(),
        &durations,
        &ev_one_cl,
        0,
        &CoxConfig {
            tol: 1e-12,
            ..CoxConfig::default()
        },
    )
    .unwrap();
    assert_eq!(
        est_one_cl.infer(&req_hc0).unwrap().status,
        InferenceStatus::Ok
    );
    assert!(matches!(
        est_one_cl.infer(&req_cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));
}

// ============================================================================
// 4. Phase C Round 1 Adversarial Audit Regressions (S6C-F1..F4 & S6C-N2)
// ============================================================================

#[test]
fn slice6c_round2_adversarial_audit_regressions() {
    let mut rng = SoRng::seed(2026_0617);
    let req_hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let req_cr0 = InferenceRequest::new(InferenceVcov::Cr0);

    // ------------------------------------------------------------------------
    // S6C-F1: X -> X + F*Gamma invariance on Conley-Taber single-CONTROL-cluster,
    //         1-way crossed year FE, and mover TWFE (plus zero false positives).
    // ------------------------------------------------------------------------
    {
        // (1a) Unbalanced Conley-Taber TWFE: State 0 has 90 firms, States 1..9 have 1 firm each, T=6.
        let n_firms_ct = 99usize;
        let t_ct = 6usize;
        let n_ct = n_firms_ct * t_ct;
        let mut firm_ct = Vec::with_capacity(n_ct);
        let mut year_ct = Vec::with_capacity(n_ct);
        let mut state_ct = Vec::with_capacity(n_ct);
        for f in 0..n_firms_ct {
            let st = if f < 90 { 0i64 } else { (f - 89) as i64 };
            for t in 0..t_ct {
                firm_ct.push(f);
                year_ct.push(t);
                state_ct.push(st);
            }
        }
        let uids_ct: Vec<i64> = (0..n_ct).map(|i| i as i64).collect();
        let samp_ct = Sample::new(&uids_ct, Some(&state_ct)).unwrap();
        let rows_ct = samp_ct.rows();

        let d_a = Mat::from_fn(n_ct, 1, |i, _| {
            if state_ct[i] == 0 && year_ct[i] >= 3 {
                1.0
            } else {
                0.0
            }
        });
        // Single-control-cluster mirror: D_B = 1{year >= 3} - D_A (identically -D_A mod year FE!)
        let d_b = Mat::from_fn(n_ct, 1, |i, _| {
            if state_ct[i] != 0 && year_ct[i] >= 3 {
                1.0
            } else {
                0.0
            }
        });
        let y_ct: Vec<f64> = (0..n_ct)
            .map(|i| {
                2.2 * d_a[(i, 0)]
                    + 0.4 * (firm_ct[i] as f64).sin()
                    + 0.7 * (year_ct[i] as f64)
                    + 0.5 * rng.standard_normal()
            })
            .collect();

        let est_a = FeOlsModel::estimate(
            &rows_ct,
            &y_ct,
            d_a.as_ref(),
            &[firm_ct.as_slice(), year_ct.as_slice()],
            0,
            &FeOlsConfig::default(),
        )
        .unwrap();
        let est_b = FeOlsModel::estimate(
            &rows_ct,
            &y_ct,
            d_b.as_ref(),
            &[firm_ct.as_slice(), year_ct.as_slice()],
            0,
            &FeOlsConfig::default(),
        )
        .unwrap();
        assert_close(
            est_a.value(),
            -est_b.value(),
            1e-12,
            1e-12,
            "S6C-F1 D_A == -D_B",
        );
        assert_eq!(est_a.infer(&req_hc0).unwrap().status, InferenceStatus::Ok);
        assert_eq!(est_b.infer(&req_hc0).unwrap().status, InferenceStatus::Ok);
        assert!(matches!(
            est_a.infer(&req_cr0),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            est_b.infer(&req_cr0),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));

        // (1b) 1-way crossed year FE only (nested_dims = []): D_B must ALSO reject CR0!
        let est_b_1way = FeOlsModel::estimate(
            &rows_ct,
            &y_ct,
            d_b.as_ref(),
            &[year_ct.as_slice()],
            0,
            &FeOlsConfig::default(),
        )
        .unwrap();
        assert_eq!(
            est_b_1way.infer(&req_hc0).unwrap().status,
            InferenceStatus::Ok
        );
        assert!(matches!(
            est_b_1way.infer(&req_cr0),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));

        // (1c) Mover-panel multi-crossed-FE TWFE (firms switch states -> nested_dims = []):
        //      d_b = -d_a + 1{year >= 3} + 0.5*firm must reject CR0 identically to d_a!
        let n_f_m = 10usize;
        let t_m = 6usize;
        let n_m = n_f_m * t_m;
        let mut firm_m = Vec::with_capacity(n_m);
        let mut year_m = Vec::with_capacity(n_m);
        let mut state_m = Vec::with_capacity(n_m);
        for f in 0..n_f_m {
            for t in 0..t_m {
                firm_m.push(f);
                year_m.push(t);
                // Firms switch states across periods so neither firm nor year is nested in state!
                state_m.push(((f + t) % 5) as i64);
            }
        }
        let uids_m: Vec<i64> = (0..n_m).map(|i| i as i64).collect();
        let samp_m = Sample::new(&uids_m, Some(&state_m)).unwrap();
        let rows_m = samp_m.rows();
        let da_m = Mat::from_fn(n_m, 1, |i, _| if state_m[i] == 0 { 1.0 } else { 0.0 });
        let db_m = Mat::from_fn(n_m, 1, |i, _| {
            -da_m[(i, 0)] + if year_m[i] >= 3 { 1.0 } else { 0.0 } + 0.5 * (firm_m[i] as f64)
        });
        let y_m: Vec<f64> = (0..n_m)
            .map(|i| {
                1.7 * da_m[(i, 0)]
                    + 0.3 * (firm_m[i] as f64)
                    + 0.6 * (year_m[i] as f64)
                    + 0.4 * rng.standard_normal()
            })
            .collect();
        let est_ma = FeOlsModel::estimate(
            &rows_m,
            &y_m,
            da_m.as_ref(),
            &[firm_m.as_slice(), year_m.as_slice()],
            0,
            &FeOlsConfig::default(),
        )
        .unwrap();
        let est_mb = FeOlsModel::estimate(
            &rows_m,
            &y_m,
            db_m.as_ref(),
            &[firm_m.as_slice(), year_m.as_slice()],
            0,
            &FeOlsConfig::default(),
        )
        .unwrap();
        assert_close(
            est_ma.value(),
            -est_mb.value(),
            1e-11,
            1e-11,
            "S6C-F1 mover TWFE",
        );
        assert!(matches!(
            est_ma.infer(&req_cr0),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            est_mb.infer(&req_cr0),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));

        // (1d) Valid multi-treated-cluster TWFE (3 treated states out of 10): zero false positives!
        let d_valid = Mat::from_fn(n_ct, 1, |i, _| {
            if state_ct[i] < 3 && year_ct[i] >= 3 {
                1.0
            } else {
                0.0
            }
        });
        let est_valid = FeOlsModel::estimate(
            &rows_ct,
            &y_ct,
            d_valid.as_ref(),
            &[firm_ct.as_slice(), year_ct.as_slice()],
            0,
            &FeOlsConfig::default(),
        )
        .unwrap();
        assert_eq!(
            est_valid.infer(&req_cr0).unwrap().status,
            InferenceStatus::Ok
        );
    }

    // ------------------------------------------------------------------------
    // S6C-F2 + S6C-N2: Proven 1-pass prefix-sum Breslow cluster-leverage guard
    //                  across Traps 2A, 2B, 2C, 2D + row-order invariance +
    //                  stratum-keyed Andersen-Gill non-overlap check.
    // ------------------------------------------------------------------------
    {
        // Trap 2A: G=3, censored-only risk-set carrier cl==2, X=[d+z, z].
        let n_2a = 60usize;
        let mut dur_2a = Vec::with_capacity(n_2a);
        let mut ev_2a = Vec::with_capacity(n_2a);
        let mut cl_2a = Vec::with_capacity(n_2a);
        let mut x_2a = Mat::<f64>::zeros(n_2a, 2);
        for i in 0..n_2a {
            let z = rng.standard_normal();
            if i < 40 {
                cl_2a.push((i / 20) as i64); // clusters 0 and 1
                dur_2a.push(1.0 + (i % 10) as f64);
                ev_2a.push(true);
                x_2a[(i, 0)] = z;
                x_2a[(i, 1)] = z;
            } else {
                cl_2a.push(2i64); // cluster 2: censored-only at t=100 carrying balanced d in {-1, +1}
                dur_2a.push(100.0);
                ev_2a.push(false);
                let d = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
                x_2a[(i, 0)] = d + z;
                x_2a[(i, 1)] = z;
            }
        }
        // Test BOTH natural order (cl 2 at end) AND rotated order (cl 2 at row 0) -> identical rejection!
        for shift in [0usize, 40usize] {
            let perm: Vec<usize> = (0..n_2a).map(|i| (i + shift) % n_2a).collect();
            let uids: Vec<i64> = (0..n_2a).map(|i| i as i64).collect();
            let cl_p: Vec<i64> = perm.iter().map(|&k| cl_2a[k]).collect();
            let dur_p: Vec<f64> = perm.iter().map(|&k| dur_2a[k]).collect();
            let ev_p: Vec<bool> = perm.iter().map(|&k| ev_2a[k]).collect();
            let x_p = Mat::from_fn(n_2a, 2, |i, j| x_2a[(perm[i], j)]);
            let samp = Sample::new(&uids, Some(&cl_p)).unwrap();
            let est = CoxPhModel::estimate(
                &samp.rows(),
                x_p.as_ref(),
                &dur_p,
                &ev_p,
                0,
                &CoxConfig::default(),
            )
            .unwrap();
            assert_eq!(est.infer(&req_hc0).unwrap().status, InferenceStatus::Ok);
            assert!(matches!(
                est.infer(&req_cr0),
                Err(SoError::InsufficientObservations {
                    required: 2,
                    actual: 1,
                    ..
                })
            ));
        }

        // Trap 2B: G=35 > 32, 2-column linear combo X = [1{cl==17} + z, z] (Efron & Breslow).
        let g_2b = 35usize;
        let per_cl = 6usize;
        let n_2b = g_2b * per_cl;
        let uids_2b: Vec<i64> = (0..n_2b).map(|i| i as i64).collect();
        let cl_2b: Vec<i64> = (0..n_2b).map(|i| (i / per_cl) as i64).collect();
        let dur_2b: Vec<f64> = (0..n_2b).map(|_| 1.0 + 10.0 * rng.next_f64()).collect();
        let ev_2b: Vec<bool> = (0..n_2b).map(|i| i % 3 != 0).collect();
        let x_2b = Mat::from_fn(n_2b, 2, |i, j| {
            let z = ((i as f64) * 0.37).sin() + 0.5 * ((i as f64) * 0.13).cos();
            if j == 0 && cl_2b[i] == 17 { z + 1.0 } else { z }
        });
        let samp_2b = Sample::new(&uids_2b, Some(&cl_2b)).unwrap();
        for tie_method in [SurvTieMethod::Efron, SurvTieMethod::Breslow] {
            let est = CoxPhModel::estimate(
                &samp_2b.rows(),
                x_2b.as_ref(),
                &dur_2b,
                &ev_2b,
                0,
                &CoxConfig {
                    tie_method,
                    ..CoxConfig::default()
                },
            )
            .unwrap();
            assert_eq!(est.infer(&req_hc0).unwrap().status, InferenceStatus::Ok);
            assert!(matches!(
                est.infer(&req_cr0),
                Err(SoError::InsufficientObservations {
                    required: 2,
                    actual: 1,
                    ..
                })
            ));
        }

        // Trap 2C: G=35 > 32, stratified p=1 where cl==17 is the sole within-stratum variation.
        let strata_2c: Vec<usize> = cl_2b.iter().map(|&c| usize::from(c >= 18)).collect();
        let x_2c = Mat::from_fn(n_2b, 1, |i, _| {
            if cl_2b[i] == 17 {
                1.0
            } else if cl_2b[i] < 17 {
                0.0
            } else {
                5.0
            }
        });
        let est_2c = CoxPhModel::estimate(
            &samp_2b.rows(),
            x_2c.as_ref(),
            &dur_2b,
            &ev_2b,
            0,
            &CoxConfig {
                strata: Some(strata_2c),
                ..CoxConfig::default()
            },
        )
        .unwrap();
        assert_eq!(est_2c.infer(&req_hc0).unwrap().status, InferenceStatus::Ok);
        assert!(matches!(
            est_2c.infer(&req_cr0),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));

        // Trap 2D: G=40 > 32, CoxTimeVarying delayed-entry bridge cluster cl==29.
        let g_2d = 40usize;
        let subj_per_cl = 3usize;
        let n_subj_2d = g_2d * subj_per_cl;
        let subj_ids_2d: Vec<i64> = (0..n_subj_2d).map(|i| 1000 + i as i64).collect();
        let subj_cl_2d: Vec<i64> = (0..n_subj_2d).map(|i| (i / subj_per_cl) as i64).collect();
        let mut ep_start = Vec::with_capacity(n_subj_2d);
        let mut ep_stop = Vec::with_capacity(n_subj_2d);
        let mut ep_ev = Vec::with_capacity(n_subj_2d);
        let mut ep_x = Mat::<f64>::zeros(n_subj_2d, 1);
        for s in 0..n_subj_2d {
            let cl = subj_cl_2d[s];
            if cl < 20 {
                ep_start.push(0.0);
                ep_stop.push(1.0 + (s % 3) as f64 * 0.4);
                ep_ev.push(true);
                ep_x[(s, 0)] = 0.0;
            } else if cl == 29 {
                ep_start.push(0.0);
                ep_stop.push(10.0);
                ep_ev.push(false);
                ep_x[(s, 0)] = 0.5;
            } else {
                ep_start.push(5.0);
                ep_stop.push(6.0 + (s % 3) as f64 * 0.6);
                ep_ev.push(true);
                ep_x[(s, 0)] = 1.0;
            }
        }
        let samp_2d = Sample::new(&subj_ids_2d, Some(&subj_cl_2d)).unwrap();
        let est_2d = CoxTimeVarying::estimate(
            &samp_2d.rows(),
            ep_x.as_ref(),
            &ep_start,
            &ep_stop,
            &ep_ev,
            &subj_ids_2d,
            0,
            &CoxConfig::default(),
        )
        .unwrap();
        assert_eq!(est_2d.infer(&req_hc0).unwrap().status, InferenceStatus::Ok);
        assert!(matches!(
            est_2d.infer(&req_cr0),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));

        // S6C-N2: Stratified CoxTimeVarying allows identical intervals across distinct strata
        //         for the same subject while still rejecting within-stratum overlaps.
        let n_sn = 20usize;
        let s_ids: Vec<i64> = (0..n_sn).map(|i| i as i64).collect();
        let samp_sn = Sample::new(&s_ids, None).unwrap();
        let mut sn_start = Vec::new();
        let mut sn_stop = Vec::new();
        let mut sn_ev = Vec::new();
        let mut sn_sid = Vec::new();
        let mut sn_strata = Vec::new();
        let mut sn_x = Vec::new();
        for s in 0..n_sn {
            for st in 0..2usize {
                sn_start.push(0.0);
                sn_stop.push(2.0 + ((s + st) % 7) as f64);
                sn_ev.push((s + st) % 3 != 0);
                sn_sid.push(s as i64);
                sn_strata.push(st);
                sn_x.push(rng.standard_normal());
            }
        }
        let sn_x_mat = Mat::from_fn(sn_x.len(), 1, |i, _| sn_x[i]);
        let est_sn = CoxTimeVarying::estimate(
            &samp_sn.rows(),
            sn_x_mat.as_ref(),
            &sn_start,
            &sn_stop,
            &sn_ev,
            &sn_sid,
            0,
            &CoxConfig {
                strata: Some(sn_strata.clone()),
                ..CoxConfig::default()
            },
        )
        .unwrap();
        assert_eq!(est_sn.infer(&req_hc0).unwrap().status, InferenceStatus::Ok);
        // Same episodes all placed in stratum 0 -> overlapping -> InvalidInput!
        assert!(matches!(
            CoxTimeVarying::estimate(
                &samp_sn.rows(),
                sn_x_mat.as_ref(),
                &sn_start,
                &sn_stop,
                &sn_ev,
                &sn_sid,
                0,
                &CoxConfig {
                    strata: Some(vec![0usize; sn_strata.len()]),
                    ..CoxConfig::default()
                },
            ),
            Err(SoError::InvalidInput(_))
        ));
    }

    // ------------------------------------------------------------------------
    // S6C-F3: DmlPlr LOCO CR0 treatment & Jacobian guard (never SE ~ 1e-16!).
    // ------------------------------------------------------------------------
    {
        let g_dml = 20usize;
        let per_cl = 8usize;
        let n_dml = g_dml * per_cl;
        let uids_dml: Vec<i64> = (0..n_dml).map(|i| i as i64).collect();
        let cl_dml: Vec<i64> = (0..n_dml).map(|i| (i / per_cl) as i64).collect();
        let samp_dml = Sample::new(&uids_dml, Some(&cl_dml)).unwrap();
        let rows_dml = samp_dml.rows();
        let x_dml = Mat::from_fn(n_dml, 2, |_, _| rng.standard_normal());

        // (3a) Single-cluster treatment orthogonal to [1, X] on cluster 0, identically 0 elsewhere.
        let mut d_orth = vec![0.0_f64; n_dml];
        let mut x0_c0 = Mat::<f64>::zeros(per_cl, 3);
        let mut raw_c0 = vec![0.0_f64; per_cl];
        for i in 0..per_cl {
            x0_c0[(i, 0)] = 1.0;
            x0_c0[(i, 1)] = x_dml[(i, 0)];
            x0_c0[(i, 2)] = x_dml[(i, 1)];
            raw_c0[i] = rng.standard_normal();
        }
        let fit_c0 = OlsModel::fit(x0_c0.as_ref(), &raw_c0, None).unwrap();
        d_orth[..per_cl].copy_from_slice(&fit_c0.residuals);
        let d_orth_mat = Mat::from_fn(n_dml, 1, |i, _| d_orth[i]);
        let y_orth: Vec<f64> = (0..n_dml)
            .map(|i| {
                2.5 * d_orth[i] + 0.7 * x_dml[(i, 0)] - 0.3 * x_dml[(i, 1)]
                    + 0.4 * rng.standard_normal()
            })
            .collect();

        // (3b) Ordinary single-cluster indicator D = 1{cl == 0 & i < 4}.
        let d_ind_mat = Mat::from_fn(
            n_dml,
            1,
            |i, _| if cl_dml[i] == 0 && i < 4 { 1.0 } else { 0.0 },
        );
        let y_ind: Vec<f64> = (0..n_dml)
            .map(|i| 1.8 * d_ind_mat[(i, 0)] + 0.5 * x_dml[(i, 0)] + 0.5 * rng.standard_normal())
            .collect();

        let ml_l = RidgeLearner::default();
        let ml_m = RidgeLearner::default();
        let cfg_dml = DmlConfig {
            n_folds: 4,
            n_rep: 1,
            seed: 42,
            ..DmlConfig::default()
        };

        for score in [PlrScore::PartiallingOut, PlrScore::IvType] {
            let est_orth = DmlPlr::estimate(
                &rows_dml,
                &y_orth,
                d_orth_mat.as_ref(),
                x_dml.as_ref(),
                0,
                &ml_l,
                &ml_m,
                score,
                &cfg_dml,
            )
            .unwrap();
            assert_eq!(
                est_orth.infer(&req_hc0).unwrap().status,
                InferenceStatus::Ok
            );
            assert!(matches!(
                est_orth.infer(&req_cr0),
                Err(SoError::InsufficientObservations {
                    required: 2,
                    actual: 1,
                    ..
                })
            ));

            let est_ind = DmlPlr::estimate(
                &rows_dml,
                &y_ind,
                d_ind_mat.as_ref(),
                x_dml.as_ref(),
                0,
                &ml_l,
                &ml_m,
                score,
                &cfg_dml,
            )
            .unwrap();
            assert_eq!(est_ind.infer(&req_hc0).unwrap().status, InferenceStatus::Ok);
            assert!(matches!(
                est_ind.infer(&req_cr0),
                Err(SoError::InsufficientObservations {
                    required: 2,
                    actual: 1,
                    ..
                })
            ));
        }

        // (3c) Multi-treatment IvType (p_d=2): D_0 valid across all 20 clusters, D_1 only in cluster 0.
        let d_mix = Mat::from_fn(n_dml, 2, |i, j| {
            if j == 0 {
                0.4 * x_dml[(i, 0)] + rng.standard_normal()
            } else {
                d_orth[i]
            }
        });
        let y_mix: Vec<f64> = (0..n_dml)
            .map(|i| {
                1.2 * d_mix[(i, 0)]
                    + 2.0 * d_mix[(i, 1)]
                    + 0.5 * x_dml[(i, 0)]
                    + 0.4 * rng.standard_normal()
            })
            .collect();
        let ests_mix = DmlPlr::estimate_all(
            &rows_dml,
            &y_mix,
            d_mix.as_ref(),
            x_dml.as_ref(),
            &ml_l,
            &ml_m,
            PlrScore::IvType,
            &cfg_dml,
        )
        .unwrap();
        assert_eq!(
            ests_mix[0].infer(&req_cr0).unwrap().status,
            InferenceStatus::Ok
        );
        assert!(matches!(
            ests_mix[1].infer(&req_cr0),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));
    }

    // ------------------------------------------------------------------------
    // S6C-F4: Unsupported formula clauses rejected loudly & lossless i64 <= 2^53
    //         validated on numeric columns while preserving 64-bit IDs in FE / C().
    // ------------------------------------------------------------------------
    {
        let n_f4 = 32usize;
        let big_id_base: i64 = 1_000_000_000_000_000_000; // 10^18 >> 2^53
        let uids_f4: Vec<i64> = (0..n_f4).map(|i| big_id_base + i as i64).collect();
        let firm_f4: Vec<i64> = (0..n_f4).map(|i| big_id_base + (i % 8) as i64).collect();
        let year_f4: Vec<i64> = (0..n_f4)
            .map(|i| big_id_base + 100 + (i / 8) as i64)
            .collect();
        let cat_f4: Vec<i64> = (0..n_f4)
            .map(|i| big_id_base + 500 + ((i + i / 8) % 2) as i64)
            .collect();
        let x1_f4: Vec<f64> = (0..n_f4).map(|_| rng.standard_normal()).collect();
        let x2_f4: Vec<f64> = (0..n_f4).map(|_| rng.standard_normal()).collect();
        let y_f4: Vec<f64> = (0..n_f4)
            .map(|i| 1.5 * x1_f4[i] - 0.6 * x2_f4[i] + 0.5 * rng.standard_normal())
            .collect();
        let dur_f4: Vec<f64> = (0..n_f4).map(|i| 1.0 + (i % 11) as f64).collect();
        let ev_f4: Vec<bool> = (0..n_f4).map(|i| i % 4 != 0).collect();
        let lossy_i64: Vec<i64> = (0..n_f4).map(|i| (1_i64 << 53) + 1 + i as i64).collect();

        let table_f4 = Table::new()
            .with_column("uid", OwnedColumn::I64(uids_f4.clone()))
            .unwrap()
            .with_column("firm", OwnedColumn::I64(firm_f4))
            .unwrap()
            .with_column("year", OwnedColumn::I64(year_f4))
            .unwrap()
            .with_column("cat_id", OwnedColumn::I64(cat_f4))
            .unwrap()
            .with_column("x1", OwnedColumn::F64(x1_f4))
            .unwrap()
            .with_column("x2", OwnedColumn::F64(x2_f4))
            .unwrap()
            .with_column("y", OwnedColumn::F64(y_f4))
            .unwrap()
            .with_column("time", OwnedColumn::F64(dur_f4))
            .unwrap()
            .with_column("event", OwnedColumn::Bool(ev_f4))
            .unwrap()
            .with_column("big_num", OwnedColumn::I64(lossy_i64))
            .unwrap();
        let view_f4 = table_f4.as_view();
        let samp_f4 = Sample::new(&uids_f4, None).unwrap();
        let rows_f4 = samp_f4.rows();

        // Arbitrary 64-bit i64 IDs in unit_col, fe_terms (| firm + year), and C(cat_id) MUST work!
        let ok_fe = FeOlsModel::estimate_formula(
            &rows_f4,
            "y ~ x1 + C(cat_id) | firm + year",
            &view_f4,
            "uid",
            "x1",
            &FeOlsConfig::default(),
        )
        .unwrap();
        assert_eq!(ok_fe.infer(&req_hc0).unwrap().status, InferenceStatus::Ok);
        let ok_cox = CoxPhModel::estimate_formula(
            &rows_f4,
            "x1 + C(cat_id)",
            &view_f4,
            "uid",
            "time",
            "event",
            "x1",
            &CoxConfig::default(),
        )
        .unwrap();
        assert_eq!(ok_cox.infer(&req_hc0).unwrap().status, InferenceStatus::Ok);

        // Unsupported FeOlsModel clauses -> UnsupportedOperation!
        for bad_fe in [
            "y ~ x1 + offset(x2) | firm",
            "y ~ x1 | firm | (x2 ~ year)",
            "y ~ x1 + (1 | firm)",
        ] {
            assert!(matches!(
                FeOlsModel::fit_formula(bad_fe, &view_f4, &FeOlsConfig::default()),
                Err(SoError::UnsupportedOperation(_))
            ));
            assert!(matches!(
                FeOlsModel::estimate_formula(
                    &rows_f4,
                    bad_fe,
                    &view_f4,
                    "uid",
                    "x1",
                    &FeOlsConfig::default(),
                ),
                Err(SoError::UnsupportedOperation(_))
            ));
        }

        // Unsupported CoxPhModel clauses -> UnsupportedOperation!
        for bad_cox in [
            "y ~ x1",
            "x1 + offset(x2)",
            "x1 | firm",
            "~ x1 | (x2 ~ year)",
            "x1 + (1 | firm)",
        ] {
            assert!(matches!(
                CoxPhModel::fit_formula(bad_cox, &view_f4, "time", "event", &CoxConfig::default()),
                Err(SoError::UnsupportedOperation(_))
            ));
            assert!(matches!(
                CoxPhModel::estimate_formula(
                    &rows_f4,
                    bad_cox,
                    &view_f4,
                    "uid",
                    "time",
                    "event",
                    "x1",
                    &CoxConfig::default(),
                ),
                Err(SoError::UnsupportedOperation(_))
            ));
        }

        // Lossy i64 (> 2^53) in numeric predictor, response, or duration_col -> InvalidInput!
        assert!(matches!(
            FeOlsModel::estimate_formula(
                &rows_f4,
                "y ~ x1 + big_num | firm",
                &view_f4,
                "uid",
                "x1",
                &FeOlsConfig::default(),
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            FeOlsModel::estimate_formula(
                &rows_f4,
                "big_num ~ x1 | firm",
                &view_f4,
                "uid",
                "x1",
                &FeOlsConfig::default(),
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            CoxPhModel::estimate_formula(
                &rows_f4,
                "x1 + big_num",
                &view_f4,
                "uid",
                "time",
                "event",
                "x1",
                &CoxConfig::default(),
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            CoxPhModel::estimate_formula(
                &rows_f4,
                "x1",
                &view_f4,
                "uid",
                "big_num",
                "event",
                "x1",
                &CoxConfig::default(),
            ),
            Err(SoError::InvalidInput(_))
        ));
    }
}
