//! Integration tests for `so-infer::rubin` (`RubinPool`, Barnard–Rubin df, $D_1$/$D_2$, EvidenceReport).

use std::collections::HashSet;

use so_core::{ConfigBuilder, SoRng};
use so_infer::{
    EVIDENCE_SCHEMA_VERSION, Estimate, EstimateVec, InferenceRequest, InferenceStatus,
    InferenceVcov, RubinConfig, RubinPool, RubinScalarResult, RubinWaldResult, Sample,
    TwoWayPsdPolicy,
};
use so_linalg::{Col, Mat};

#[test]
fn rubin_scalar_barnard_rubin_and_boundary_regimes() {
    let q = [1.20, 1.35, 1.15, 1.40, 1.25];
    let u = [0.04, 0.05, 0.035, 0.045, 0.04];

    // Large-sample Rubin (1987)
    let cfg_inf = RubinConfig::builder()
        .with_alpha(0.05)
        .with_null(1.0)
        .build()
        .expect("cfg");
    let res = RubinPool::pool_scalar(&q, &u, &cfg_inf).expect("pool_scalar");
    assert_eq!(res.status, InferenceStatus::Ok);
    assert!((res.pooled_estimate - 1.27).abs() < 1e-14);
    assert!((res.within_var.expect("u") - 0.042).abs() < 1e-14);
    let b_exact = q.iter().map(|&v| (v - 1.27).powi(2)).sum::<f64>() / 4.0;
    assert!((res.between_var.expect("b") - b_exact).abs() < 1e-14);
    let t_exact = 0.042 + 1.2 * b_exact;
    assert!((res.total_var.expect("t") - t_exact).abs() < 1e-14);
    assert!(res.df.expect("df") > 10.0);
    assert!(res.p_value.expect("p") > 0.0 && res.p_value.expect("p") < 0.5);

    // Barnard–Rubin (1999) small-sample df < df_com and < df_old
    let cfg_br = RubinConfig::builder()
        .with_alpha(0.05)
        .with_df_com(Some(30.0))
        .build()
        .expect("cfg br");
    let res_br = RubinPool::pool_scalar(&q, &u, &cfg_br).expect("pool br");
    let df_br = res_br.df.expect("df br");
    assert!(df_br > 0.0 && df_br < 30.0 && df_br < res.df.expect("df old"));

    // Zero between-variance (B = 0, U > 0): lambda = 0, df_old = None (+inf), JSON-finite!
    let res_zero_b =
        RubinPool::pool_scalar(&[2.0, 2.0, 2.0, 2.0], &[0.25, 0.25, 0.25, 0.25], &cfg_inf)
            .expect("zero b");
    assert_eq!(res_zero_b.df_old, None);
    assert_eq!(res_zero_b.df, None);
    assert_eq!(res_zero_b.df(), f64::INFINITY);
    assert_eq!(res_zero_b.riv, Some(0.0));
    let json = serde_json::to_string(&res_zero_b).expect("json");
    let back: RubinScalarResult = serde_json::from_str(&json).expect("back");
    assert_eq!(res_zero_b, back);

    // Zero within-variance (U = 0, B > 0): riv = None (+inf), Barnard-Rubin df = min(m-1, df_com)
    let res_zero_u =
        RubinPool::pool_scalar(&[1.0, 2.0, 3.0], &[0.0, 0.0, 0.0], &cfg_br).expect("zero u");
    assert_eq!(res_zero_u.riv, None);
    assert_eq!(res_zero_u.riv(), f64::INFINITY);
    assert!((res_zero_u.df.expect("df") - 2.0).abs() < 1e-14);

    // Degenerate T == 0
    let res_deg = RubinPool::pool_scalar(&[5.0, 5.0], &[0.0, 0.0], &cfg_inf).expect("deg");
    assert_eq!(res_deg.status, InferenceStatus::Degenerate);
    assert_eq!(res_deg.conf_int, None);

    // EvidenceReport v1 schema & strictly disjoint check/assumption codes
    let ev = res_br.to_evidence_report("beta_treat");
    assert_eq!(ev.schema_version, EVIDENCE_SCHEMA_VERSION);
    let chk_codes: HashSet<&str> = ev.verified_checks.iter().map(|c| c.code.as_str()).collect();
    let asm_codes: HashSet<&str> = ev
        .unverified_assumptions
        .iter()
        .map(|a| a.code.as_str())
        .collect();
    assert!(chk_codes.is_disjoint(&asm_codes));
    let ev_json = serde_json::to_string(&ev).expect("ev json");
    assert!(ev_json.contains("rubin_imputation_count"));
}

#[test]
fn rubin_multivar_d1_d2_and_estimate_vec_integration() {
    let n = 120usize;
    let m = 5usize;
    let ids: Vec<i64> = (1..=(n as i64)).collect();
    let sample = Sample::new(&ids, None).expect("sample");
    let rows = sample.rows();
    let mut rng = SoRng::seed(4242);

    let mut scalar_ests = Vec::with_capacity(m);
    let mut vec_ests = Vec::with_capacity(m);
    let mut q_cols = Vec::with_capacity(m);
    let mut u_mats = Vec::with_capacity(m);
    let scale = 1.0 / (n as f64);

    for l in 0..m {
        let shift = 0.05 * ((l as f64) - 2.0);
        let c1: Vec<f64> = (0..n)
            .map(|_| (0.8 * rng.standard_normal()) * scale)
            .collect();
        let c2: Vec<f64> = (0..n)
            .map(|_| (1.1 * rng.standard_normal()) * scale)
            .collect();
        let e1 = Estimate::from_contributions(&rows, 0.9 + shift, &c1, "x1").expect("e1");
        let e2 = Estimate::from_contributions(&rows, -0.7 + 0.5 * shift, &c2, "x2").expect("e2");
        scalar_ests.push(e1.clone());
        let ev = EstimateVec::new(vec![e1, e2]).expect("ev");
        q_cols.push(Col::from_fn(2, |i| ev.values()[i]));
        u_mats.push(ev.vcov(InferenceVcov::Hc0).expect("vcov"));
        vec_ests.push(ev);
    }

    let req = InferenceRequest::new(InferenceVcov::Hc0);
    let cfg = RubinConfig::new().with_df_com(Some((n - 2) as f64));
    let ps = RubinPool::pool_estimates(&scalar_ests, &req, &cfg).expect("pool_estimates");
    assert_eq!(ps.status, InferenceStatus::Ok);
    assert!(ps.std_error.expect("se") > 0.0);

    let pm_ev = RubinPool::pool_estimate_vecs(
        &vec_ests,
        InferenceVcov::Hc0,
        TwoWayPsdPolicy::ClipZero,
        &cfg,
    )
    .expect("pool_estimate_vecs");
    let pm_raw = RubinPool::pool_multivar(&q_cols, &u_mats, None, &cfg).expect("pool_multivar");
    for i in 0..2 {
        assert!((pm_ev.pooled_estimate[i] - pm_raw.pooled_estimate[i]).abs() < 1e-14);
    }

    let d1 = pm_ev.test_d1(&[0.0, 0.0]).expect("d1");
    assert_eq!(d1.method, "D1");
    assert!(d1.statistic > 10.0 && d1.p_value < 1e-4);

    let c_mat = Mat::from_fn(1, 2, |_, j| if j == 0 { 1.0 } else { 1.0 });
    let d1_c = pm_ev
        .test_d1_contrast(c_mat.as_ref(), &[0.2])
        .expect("d1 contrast");
    assert!(d1_c.statistic >= 0.0 && (0.0..=1.0).contains(&d1_c.p_value));

    let d2 = RubinPool::pool_d2_estimate_vecs(&vec_ests, &[0.0, 0.0], InferenceVcov::Hc0, 0.05)
        .expect("d2");
    assert_eq!(d2.method, "D2");
    assert!(
        d2.statistic > 10.0 && d2.p_value < 0.05,
        "d2.statistic={}, d2.p_value={}, df2={:?}",
        d2.statistic,
        d2.p_value,
        d2.df2
    );

    // Exact closed-form D2 parity against Li-Meng-Raghunathan-Rubin (1991) / mice:::D2.chisq
    let d_raw = [12.0_f64, 14.0, 13.0, 15.0, 13.5];
    let d2_exact = RubinPool::pool_d2(&d_raw, 2).expect("d2 exact");
    let s: Vec<f64> = d_raw.iter().map(|&v| v.sqrt()).collect();
    let s_bar = s.iter().sum::<f64>() / 5.0;
    let var_s = s.iter().map(|&v| (v - s_bar).powi(2)).sum::<f64>() / 4.0;
    let r2_ref = 1.2 * var_s;
    let d_bar = d_raw.iter().sum::<f64>() / 5.0;
    let stat_ref = ((d_bar / 2.0 - 1.5 * r2_ref) / (1.0 + r2_ref)).max(0.0);
    let w2_ref = 2.0_f64.powf(-0.6) * 4.0 * (1.0 + 1.0 / r2_ref).powi(2);
    assert!((d2_exact.riv - r2_ref).abs() < 1e-13);
    assert!((d2_exact.statistic - stat_ref).abs() < 1e-13);
    assert!((d2_exact.df2() - w2_ref).abs() < 1e-11);
    assert!(d2_exact.p_value > 0.0 && d2_exact.p_value < 0.01);

    let d2_json = serde_json::to_string(&d2).expect("d2 json");
    let d2_back: RubinWaldResult = serde_json::from_str(&d2_json).expect("d2 back");
    assert_eq!(d2, d2_back);

    let tbl = pm_ev.summary_table();
    assert_eq!(tbl.rows.len(), 2);
}
