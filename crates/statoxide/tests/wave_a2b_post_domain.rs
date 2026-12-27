//! Integration tests for Wave A2b-2 domain `DifferentiablePredictor`,
//! `SingleIndexPredictor`, and `ComposablePostStage` implementations across
//! `so-reg`, `so-panel`, and `so-survival` (ADR-006).

use indexmap::IndexMap;
use statoxide::linalg::Mat;
use statoxide::prelude::*;

fn adr006_fixture_table() -> Table {
    Table::from_columns([
        (
            "id",
            OwnedColumn::I64(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
        ),
        (
            "cluster",
            OwnedColumn::I64(vec![1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]),
        ),
        (
            "treat",
            OwnedColumn::F64(vec![
                0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0,
            ]),
        ),
        (
            "x",
            OwnedColumn::F64(vec![
                1.0, 1.5, 2.0, 2.5, 1.2, 2.2, 3.0, 1.8, 2.8, 3.5, 1.4, 2.4,
            ]),
        ),
        (
            "y_lin",
            OwnedColumn::F64(vec![
                2.1, 4.3, 3.8, 7.2, 2.5, 6.1, 5.9, 5.0, 5.4, 9.8, 4.1, 4.7,
            ]),
        ),
        (
            "y_bin",
            OwnedColumn::F64(vec![
                0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0,
            ]),
        ),
    ])
    .expect("fixture table")
}

#[test]
fn adr006_reference_fixture_ols_and_logit_glm() {
    let table = adr006_fixture_table();
    let view = table.as_view();

    // 1. OLS (y_lin ~ treat * x + I(x^2), HC0)
    let ols_raw = OlsModel::fit_formula("y_lin ~ treat * x + I(x^2)", &view, MissingPolicy::Raise)
        .expect("ols fit");
    let dm = Formula::parse("y_lin ~ treat * x + I(x^2)")
        .expect("parse")
        .materialize(&view, MissingPolicy::Raise)
        .expect("mat");
    let ols_hc0 = ols_raw
        .with_vcov(
            dm.x.as_ref(),
            &VcovRequest::new(VcovKind::HC0, ols_raw.df_resid),
        )
        .expect("ols hc0");

    let slp_x = avg_slopes(&ols_hc0, &view, "x", SlopeKind::DyDx, &PostOptions::new())
        .expect("ols avg_slopes");
    assert!((slp_x.estimates[0] - 2.298791471687860).abs() < 1e-12);
    assert!((slp_x.rows[0].std_error - 0.028037199540300).abs() < 1e-12);

    let cmp_t = avg_comparisons(
        &ols_hc0,
        &view,
        "treat",
        &VariableShift::Values(0.0, 1.0),
        &PostContrastKind::Difference,
        &PostOptions::new(),
    )
    .expect("ols avg_comparisons");
    assert!((cmp_t.estimates[0] - 1.829727623385494).abs() < 1e-12);
    assert!((cmp_t.rows[0].std_error - 0.044071581394128).abs() < 1e-12);

    // 2. Binomial Logit GLM (y_bin ~ treat * x, tol = 1e-14)
    let mut cfg = GlmConfig::new(GlmFamily::Binomial).with_link(GlmLink::Logit);
    cfg.irls.tol = 1e-14;
    cfg.irls.max_iter = 200;
    let glm = GlmModel::fit_formula("y_bin ~ treat * x", &view, MissingPolicy::Raise, &cfg)
        .expect("glm fit");
    assert!(glm.converged);
    let expected_beta = [
        -3.502661837386265,
        1.454287081377016,
        1.676034808409750,
        -0.321631582611338,
    ];
    for (a, b) in glm.coefficients.iter().zip(expected_beta.iter()) {
        assert!((a - b).abs() < 1e-10, "beta mismatch: {a} vs {b}");
    }

    let ap = avg_predictions(&glm, &view, &PostOptions::new()).expect("avg_predictions");
    assert!((ap.estimates[0] - 0.583333333333333).abs() < 1e-11);
    assert!((ap.rows[0].std_error - 0.124820135736792).abs() < 1e-10);
    assert!((ap.rows[0].std_error - 0.124820135653439).abs() < 1e-9);

    let ac_diff = avg_comparisons(
        &glm,
        &view,
        "treat",
        &VariableShift::Values(0.0, 1.0),
        &PostContrastKind::Difference,
        &PostOptions::new(),
    )
    .expect("ac diff");
    assert!((ac_diff.estimates[0] - 0.156157702654830).abs() < 1e-11);
    assert!((ac_diff.rows[0].std_error - 0.251178600140469).abs() < 1e-10);
    assert!((ac_diff.rows[0].std_error - 0.251178599998969).abs() < 1e-9);

    let ac_ravg = avg_comparisons(
        &glm,
        &view,
        "treat",
        &VariableShift::Values(0.0, 1.0),
        &PostContrastKind::RatioAvg,
        &PostOptions::new(),
    )
    .expect("ac ratio_avg");
    assert!((ac_ravg.estimates[0] - 1.311441208467493).abs() < 1e-11);
    assert!((ac_ravg.rows[0].std_error - 0.586880577653774).abs() < 1e-9);

    let as_dydx = avg_slopes(&glm, &view, "x", SlopeKind::DyDx, &PostOptions::new())
        .expect("avg_slopes dydx");
    assert!((as_dydx.estimates[0] - 0.282096909238735).abs() < 1e-11);
    assert!((as_dydx.rows[0].std_error - 0.149336010838875).abs() < 1e-9);

    let as_by = avg_slopes(
        &glm,
        &view,
        "x",
        SlopeKind::DyDx,
        &PostOptions::new().with_by(["treat"]),
    )
    .expect("avg_slopes by treat");
    assert_eq!(as_by.rows.len(), 2);
    assert!((as_by.estimates[0] - 0.300954243555841).abs() < 1e-11);
    assert!((as_by.rows[0].std_error - 0.117030383665519).abs() < 1e-9);
    assert!((as_by.estimates[1] - 0.263239574921629).abs() < 1e-11);
    assert!(
        (as_by.rows[1].std_error - 0.274788765840555).abs() < 1e-8,
        "by=1 se={:.15} vs 0.274788765840555",
        as_by.rows[1].std_error
    );

    let as_eyex = avg_slopes(&glm, &view, "x", SlopeKind::EyEx, &PostOptions::new())
        .expect("avg_slopes eyex");
    assert!((as_eyex.estimates[0] - 1.104668804576920).abs() < 1e-11);
    assert!((as_eyex.rows[0].std_error - 0.774365001647054).abs() < 1e-9);

    // datagrid(MeanOrMode, treat = [0.0, 1.0])
    let mut ov = IndexMap::new();
    ov.insert("treat".to_owned(), GridValue::F64(vec![0.0, 1.0]));
    let grid = datagrid_for_model(&glm, &view, &ov, &DataGridOptions::new()).expect("datagrid");
    let preds = predictions(&glm, &grid.table.as_view(), &PostOptions::new()).expect("grid preds");
    assert_eq!(preds.rows.len(), 2);
    assert!((preds.estimates[0] - 0.507743934973756).abs() < 1e-11);
    assert!((preds.rows[0].std_error - 0.240964729467955).abs() < 1e-9);
    assert!((preds.estimates[1] - 0.691503712734479).abs() < 1e-11);
    assert!((preds.rows[1].std_error - 0.211257583111077).abs() < 1e-9);

    // Hypotheses + TOST equivalence
    let h_opts = HypothesisOptions::new().with_equivalence(-3.5, 3.5);
    let h = hypotheses(
        &glm,
        &[
            "treat + 2 * treat:x = 0",
            "exp(x) - 1 = 0",
            "treat / x = -1",
        ],
        &h_opts,
    )
    .expect("hypotheses");
    assert!((h.rows[0].estimate - 0.811023916154343).abs() < 1e-9);
    assert!((h.rows[0].std_error - 1.359608389631176).abs() < 1e-8);
    assert!((h.rows[0].equivalence.expect("tost").p_equiv - 0.023978018692961).abs() < 1e-8);
    assert!((h.rows[1].estimate - 4.344322638644466).abs() < 1e-9);
    assert!((h.rows[1].std_error - 7.597892332152955).abs() < 1e-7);
    assert!((h.rows[1].equivalence.expect("tost").p_equiv - 0.544241745436095).abs() < 1e-8);
    assert!((h.rows[2].estimate - 1.867695034780853).abs() < 1e-9);
    assert!((h.rows[2].std_error - 2.378378886198848).abs() < 1e-8);
    assert!((h.rows[2].equivalence.expect("tost").p_equiv - 0.246258855057184).abs() < 1e-8);

    // PostResult implements HypothesisTarget directly
    let h_post = hypotheses(&preds, &["b2 - b1 = 0"], &HypothesisOptions::new())
        .expect("hypotheses on PostResult");
    assert!((h_post.rows[0].estimate - (preds.estimates[1] - preds.estimates[0])).abs() < 1e-12);
}

#[test]
fn glm_unclamped_tail_and_stage_conditional_unconditional_identities() {
    let table = adr006_fixture_table();
    let view = table.as_view();

    // Unclamped tail check: at x = -40, expit(eta) < 1e-15 (must NOT clamp to 1e-15)
    let cfg = GlmConfig::new(GlmFamily::Binomial).with_link(GlmLink::Logit);
    let glm = GlmModel::fit_formula("y_bin ~ x", &view, MissingPolicy::Raise, &cfg).expect("glm");
    let tail_tbl = Table::from_columns([("x", OwnedColumn::F64(vec![-40.0]))]).expect("tail");
    let pred_tail = predictions(&glm, &tail_tbl.as_view(), &PostOptions::new()).expect("tail pred");
    assert!(
        pred_tail.estimates[0] < 1e-16 && pred_tail.estimates[0] > 0.0,
        "expected unclamped tail probability < 1e-16, got {}",
        pred_tail.estimates[0]
    );

    // OLS Stage unconditional mean identity: matches so_stats::mean_estimate(y_lin)
    let ids = vec![1i64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let clusters = vec![1i64, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4];
    let sample = Sample::new(&ids, Some(&clusters)).expect("sample");
    let rows = sample.rows();
    let ols_stage =
        OlsModel::fit_stage_formula(&rows, &view, "y_lin ~ treat + x").expect("ols_stage");

    let ests_uncond = avg_predictions_estimates(
        &ols_stage,
        &view,
        VarianceScope::Unconditional,
        Some(&rows),
        &PostOptions::new(),
    )
    .expect("uncond");
    let y_lin = [2.1, 4.3, 3.8, 7.2, 2.5, 6.1, 5.9, 5.0, 5.4, 9.8, 4.1, 4.7];
    let direct_mean = mean_estimate(&rows, &y_lin).expect("mean_estimate");

    let hc0_req = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0_req = InferenceRequest::new(InferenceVcov::Cr0);
    let inf_u_hc0 = ests_uncond[0].1.infer(&hc0_req).expect("hc0");
    let inf_d_hc0 = direct_mean.infer(&hc0_req).expect("direct hc0");
    assert!((ests_uncond[0].1.value() - direct_mean.value()).abs() < 1e-13);
    assert!((inf_u_hc0.std_error.expect("se") - inf_d_hc0.std_error.expect("se")).abs() < 1e-13);
    assert!((inf_u_hc0.std_error.expect("se") - 0.574229556304213).abs() < 1e-12);

    let inf_u_cr0 = ests_uncond[0].1.infer(&cr0_req).expect("cr0");
    let inf_d_cr0 = direct_mean.infer(&cr0_req).expect("direct cr0");
    assert!((inf_u_cr0.std_error.expect("se") - inf_d_cr0.std_error.expect("se")).abs() < 1e-13);

    // LogitStage ComposablePostStage (Conditional & Unconditional)
    let logit_stage =
        LogitModel::fit_stage_formula(&rows, &view, "y_bin ~ treat + x").expect("logit_stage");
    let l_cond = avg_slopes_estimates(
        &logit_stage,
        &view,
        "x",
        SlopeKind::DyDx,
        VarianceScope::Conditional,
        None,
        &PostOptions::new(),
    )
    .expect("logit cond");
    let l_uncond = avg_slopes_estimates(
        &logit_stage,
        &view,
        "x",
        SlopeKind::DyDx,
        VarianceScope::Unconditional,
        Some(&rows),
        &PostOptions::new(),
    )
    .expect("logit uncond");
    assert!((l_cond[0].1.value() - l_uncond[0].1.value()).abs() < 1e-13);
    assert!(
        l_cond[0]
            .1
            .infer(&hc0_req)
            .expect("hc0")
            .std_error
            .expect("se")
            > 0.0
    );
    assert!(
        l_uncond[0]
            .1
            .infer(&cr0_req)
            .expect("cr0")
            .std_error
            .expect("se")
            > 0.0
    );
}

#[test]
fn fe_ols_iv_cox_and_aft_post_estimation_contracts() {
    // 1. FeOlsFit refuses PredictScale::Response when absorbed_dof > 0; allows Link
    let mut rng = SoRng::seed(2026);
    let n = 40usize;
    let firm: Vec<String> = (0..n).map(|i| format!("f{}", i % 5)).collect();
    let x1: Vec<f64> = (0..n)
        .map(|i| (i as f64) * 0.1 + rng.standard_normal())
        .collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| ((i % 5) as f64) * 2.0 + 1.5 * x1[i] - 0.8 * x2[i] + 0.1 * rng.standard_normal())
        .collect();
    let firm_refs: Vec<&str> = firm.iter().map(String::as_str).collect();
    let fe_tbl = Table::from_columns([
        ("y", OwnedColumn::F64(y.clone())),
        ("x1", OwnedColumn::F64(x1.clone())),
        ("x2", OwnedColumn::F64(x2.clone())),
        ("firm", OwnedColumn::from_strings(&firm_refs)),
    ])
    .expect("fe_tbl");

    let fe_fit = FeOlsModel::fit_formula(
        "y ~ x1 + x2 | firm",
        &fe_tbl.as_view(),
        &FeOlsConfig::default(),
    )
    .expect("fe_fit");
    assert!(fe_fit.absorbed_dof > 0);
    let err_resp = predictions(&fe_fit, &fe_tbl.as_view(), &PostOptions::new());
    assert!(matches!(err_resp, Err(SoError::UnsupportedOperation(_))));
    let fe_link_slp = avg_slopes(
        &fe_fit,
        &fe_tbl.as_view(),
        "x1",
        SlopeKind::DyDx,
        &PostOptions::new().with_scale(PredictScale::Link),
    )
    .expect("fe link slope");
    assert!((fe_link_slp.estimates[0] - fe_fit.coefficients[0]).abs() < 1e-12);

    // PreparedFeOls -> FeOlsStage ComposablePostStage + Frequency refusal
    let x_mat = Mat::from_fn(n, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });
    let fe_codes: Vec<usize> = (0..n).map(|i| i % 5).collect();
    let mut prep_cfg = FeOlsConfig::default();
    prep_cfg.col_names = Some(vec!["x1".to_owned(), "x2".to_owned()]);
    let prep =
        FeOlsModel::prepare(x_mat.as_ref(), &[fe_codes.as_slice()], &prep_cfg).expect("prep");
    let ids: Vec<i64> = (0..n as i64).collect();
    let sample = Sample::new(&ids, None).expect("sample");
    let rows = sample.rows();
    let fe_stage = prep.fit_stage(&rows, &y, None).expect("fe_stage");
    let fe_stage_est = avg_slopes_estimates(
        &fe_stage,
        &fe_tbl.as_view(),
        "x1",
        SlopeKind::DyDx,
        VarianceScope::Unconditional,
        Some(&rows),
        &PostOptions::new().with_scale(PredictScale::Link),
    )
    .expect("fe stage uncond");
    assert!((fe_stage_est[0].1.value() - fe_fit.coefficients[0]).abs() < 1e-12);

    let mut freq_cfg = FeOlsConfig::default();
    freq_cfg.weights = Weights::frequency(vec![2.0; n]).expect("freq");
    let prep_freq =
        FeOlsModel::prepare(x_mat.as_ref(), &[fe_codes.as_slice()], &freq_cfg).expect("prep freq");
    assert!(matches!(
        prep_freq.fit_stage(&rows, &y, None),
        Err(SoError::UnsupportedOperation(_))
    ));

    // 2. IvFit (include_iv_endog_in_predictors == true)
    let z: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let endog: Vec<f64> = (0..n)
        .map(|i| 0.8 * z[i] + 0.4 * x1[i] + 0.3 * rng.standard_normal())
        .collect();
    let y_iv: Vec<f64> = (0..n)
        .map(|i| 1.0 + 1.2 * x1[i] + 2.0 * endog[i] + 0.2 * rng.standard_normal())
        .collect();
    let iv_tbl = Table::from_columns([
        ("y", OwnedColumn::F64(y_iv)),
        ("x1", OwnedColumn::F64(x1.clone())),
        ("endog", OwnedColumn::F64(endog)),
        ("z", OwnedColumn::F64(z)),
    ])
    .expect("iv_tbl");
    let iv_fit = IvModel::fit_formula(
        "y ~ x1 | (endog ~ z)",
        &iv_tbl.as_view(),
        &IvConfig::default(),
    )
    .expect("iv_fit");
    let iv_slp = avg_slopes(
        &iv_fit,
        &iv_tbl.as_view(),
        "endog",
        SlopeKind::DyDx,
        &PostOptions::new(),
    )
    .expect("iv slope");
    assert!((iv_slp.estimates[0] - iv_fit.coefficients[2]).abs() < 1e-12);

    // 3. CoxPhFit & AftFit (Response = exp(eta), Link = eta)
    let dur: Vec<f64> = (0..n)
        .map(|i| (1.0 + 0.4 * x1[i] - 0.3 * x2[i]).exp() * (0.5 + ((i % 7) as f64) * 0.2))
        .collect();
    let ev: Vec<bool> = (0..n).map(|i| i % 5 != 0).collect();
    let surv_tbl = Table::from_columns([
        ("time", OwnedColumn::F64(dur)),
        ("event", OwnedColumn::Bool(ev)),
        ("x1", OwnedColumn::F64(x1)),
        ("x2", OwnedColumn::F64(x2)),
    ])
    .expect("surv_tbl");

    let cox_fit = CoxPhModel::fit_formula(
        "x1 + x2",
        &surv_tbl.as_view(),
        "time",
        "event",
        &CoxConfig::default(),
    )
    .expect("cox_fit");
    let cox_pred =
        predictions(&cox_fit, &surv_tbl.as_view(), &PostOptions::new()).expect("cox pred");
    let cox_lp = predictions(
        &cox_fit,
        &surv_tbl.as_view(),
        &PostOptions::new().with_scale(PredictScale::Link),
    )
    .expect("cox lp");
    assert!((cox_pred.estimates[0] - cox_lp.estimates[0].exp()).abs() < 1e-12);
    let x_surv_mat = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            surv_tbl
                .as_view()
                .column("x1")
                .expect("x1")
                .as_f64()
                .expect("f64")[i]
        } else {
            surv_tbl
                .as_view()
                .column("x2")
                .expect("x2")
                .as_f64()
                .expect("f64")[i]
        }
    });
    let expected_ph = cox_fit
        .predict_partial_hazard(x_surv_mat.as_ref())
        .expect("predict_partial_hazard");
    for (a, b) in cox_pred.estimates.iter().zip(expected_ph.iter()) {
        assert!((a - b).abs() < 1e-11 * b.abs().max(1.0));
    }

    let aft_fit = AftModel::fit_formula(
        "x1 + x2",
        &surv_tbl.as_view(),
        "time",
        "event",
        AftFamily::Weibull,
        &AftConfig::default(),
    )
    .expect("aft_fit");
    let aft_pred =
        predictions(&aft_fit, &surv_tbl.as_view(), &PostOptions::new()).expect("aft pred");
    let aft_lp = predictions(
        &aft_fit,
        &surv_tbl.as_view(),
        &PostOptions::new().with_scale(PredictScale::Link),
    )
    .expect("aft lp");
    assert!((aft_pred.estimates[0] - aft_lp.estimates[0].exp()).abs() < 1e-12);
    let aft_hyp = hypotheses(
        &aft_fit,
        &["x1 = 0", "`log(sigma)` = 0"],
        &HypothesisOptions::new(),
    )
    .expect("aft hypotheses");
    assert_eq!(aft_hyp.rows.len(), 2);
}

#[test]
fn wave_a2b_phase_c_round1_regressions_s1_to_s4_and_m1() {
    use indexmap::IndexMap;
    use statoxide::formula::Formula;
    use statoxide::infer::post::{DataGridOptions, GridMode, GridValue, datagrid_for_model};

    // S1: CoxPhFit centered partial hazard + shift invariance on calendar-year covariates
    let t_s1: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let ev_s1: Vec<bool> = vec![true, true, false, true, true, true, false, true, true, true];
    let x_cal: Vec<f64> = vec![
        2000.0, 2001.0, 2002.0, 2000.5, 2001.5, 2002.5, 2003.0, 2001.2, 2002.2, 2003.2,
    ];
    let x_shifted: Vec<f64> = x_cal.iter().map(|&v| v - 2000.0).collect();
    let tbl_cal = Table::from_columns([
        ("time", OwnedColumn::F64(t_s1.clone())),
        ("status", OwnedColumn::Bool(ev_s1.clone())),
        ("x", OwnedColumn::F64(x_cal.clone())),
    ])
    .expect("tbl_cal");
    let tbl_shifted = Table::from_columns([
        ("time", OwnedColumn::F64(t_s1.clone())),
        ("status", OwnedColumn::Bool(ev_s1.clone())),
        ("x", OwnedColumn::F64(x_shifted.clone())),
    ])
    .expect("tbl_shifted");
    let cox_cal = CoxPhModel::fit_formula(
        "x",
        &tbl_cal.as_view(),
        "time",
        "status",
        &CoxConfig::default(),
    )
    .expect("cox_cal");
    let cox_shifted = CoxPhModel::fit_formula(
        "x",
        &tbl_shifted.as_view(),
        "time",
        "status",
        &CoxConfig::default(),
    )
    .expect("cox_shifted");
    let pred_cal =
        predictions(&cox_cal, &tbl_cal.as_view(), &PostOptions::new()).expect("pred_cal");
    let pred_shifted =
        predictions(&cox_shifted, &tbl_shifted.as_view(), &PostOptions::new()).expect("pred_shift");
    let x_cal_mat = Mat::from_fn(x_cal.len(), 1, |i, _| x_cal[i]);
    let expected_ph = cox_cal
        .predict_partial_hazard(x_cal_mat.as_ref())
        .expect("predict_partial_hazard");
    for i in 0..x_cal.len() {
        assert!((pred_cal.estimates[i] - expected_ph[i]).abs() < 1e-11);
        assert!((pred_cal.estimates[i] - pred_shifted.estimates[i]).abs() < 1e-10);
        assert!((pred_cal.rows[i].std_error - pred_shifted.rows[i].std_error).abs() < 1e-10);
    }

    // S2: L1-zeroed CoxPhFit returns Err(SoError::SingularMatrix) instead of SE = 0
    let noise: Vec<f64> = vec![0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.05, -0.05, 0.15, -0.15];
    let tbl_lasso = Table::from_columns([
        ("time", OwnedColumn::F64(t_s1.clone())),
        ("status", OwnedColumn::Bool(ev_s1.clone())),
        ("x", OwnedColumn::F64(x_shifted.clone())),
        ("noise", OwnedColumn::F64(noise)),
    ])
    .expect("tbl_lasso");
    let mut lasso_cfg = CoxConfig::default();
    lasso_cfg.penalizer = 2.0;
    lasso_cfg.l1_ratio = 1.0;
    let cox_lasso = CoxPhModel::fit_formula(
        "x + noise",
        &tbl_lasso.as_view(),
        "time",
        "status",
        &lasso_cfg,
    )
    .expect("cox_lasso");
    assert!(!cox_lasso.is_full_rank());
    let err_lasso = avg_slopes(
        &cox_lasso,
        &tbl_lasso.as_view(),
        "noise",
        SlopeKind::DyDx,
        &PostOptions::new(),
    );
    assert!(matches!(err_lasso, Err(SoError::SingularMatrix(_))));

    // S3: Raw-matrix AftFit (GeneralizedGamma) ignores unrelated `q` column in datagrid_for_model
    let mut rng = SoRng::seed(123);
    let n_aft = 40usize;
    let x0_aft: Vec<f64> = (0..n_aft).map(|_| rng.standard_normal()).collect();
    let dur_aft: Vec<f64> = (0..n_aft)
        .map(|i| (0.8 + 0.35 * x0_aft[i]).exp() * (0.5 + ((i % 5) as f64) * 0.25))
        .collect();
    let ev_aft: Vec<bool> = (0..n_aft).map(|i| i % 6 != 0).collect();
    let x_aft_mat = Mat::from_fn(n_aft, 1, |i, _| x0_aft[i]);
    let aft_gg = AftModel::fit(
        x_aft_mat.as_ref(),
        &dur_aft,
        &ev_aft,
        AftFamily::GeneralizedGamma,
        &AftConfig::default(),
    )
    .expect("aft_gg");
    assert!(aft_gg.is_full_rank());
    let tbl_q_nan = Table::from_columns([
        ("x0", OwnedColumn::F64(x0_aft.clone())),
        ("q", OwnedColumn::F64(vec![f64::NAN; n_aft])),
    ])
    .expect("tbl_q_nan");
    let mut ov = IndexMap::new();
    ov.insert("x0".to_owned(), GridValue::F64(vec![1.0, 2.0]));
    let dg_nan = datagrid_for_model(
        &aft_gg,
        &tbl_q_nan.as_view(),
        &ov,
        &DataGridOptions::new().with_mode(GridMode::MeanOrMode),
    )
    .expect("datagrid_for_model ignores unrelated NaN q");
    assert_eq!(dg_nan.table.nrows(), 2);

    let q_cat_codes: Vec<i32> = (0..n_aft).map(|i| (i % 5) as i32).collect();
    let tbl_q_cat = Table::from_columns([
        ("x0", OwnedColumn::F64(x0_aft)),
        (
            "q",
            OwnedColumn::Categorical {
                codes: q_cat_codes,
                levels: vec![
                    "a".to_owned(),
                    "b".to_owned(),
                    "c".to_owned(),
                    "d".to_owned(),
                    "e".to_owned(),
                ],
            },
        ),
    ])
    .expect("tbl_q_cat");
    let dg_bal = datagrid_for_model(
        &aft_gg,
        &tbl_q_cat.as_view(),
        &ov,
        &DataGridOptions::new().with_mode(GridMode::Balanced),
    )
    .expect("datagrid_for_model balanced ignores unrelated categorical q");
    assert_eq!(dg_bal.table.nrows(), 2);
    assert!(dg_bal.table.as_view().column("q").is_err());

    // S4: GLM Sqrt link rejects eta < 0 and Gamma Inverse link rejects mu <= 0
    let x_pos: Vec<f64> = (1..=20).map(|i| i as f64 * 0.25).collect();
    let y_pois: Vec<f64> = x_pos
        .iter()
        .map(|&x| (2.0 + 0.6 * x).powi(2).round())
        .collect();
    let y_gamma: Vec<f64> = x_pos.iter().map(|&x| 1.0 / (0.5 + 0.2 * x)).collect();
    let tbl_glm_s4 = Table::from_columns([
        ("y_p", OwnedColumn::F64(y_pois)),
        ("y_g", OwnedColumn::F64(y_gamma)),
        ("x", OwnedColumn::F64(x_pos)),
    ])
    .expect("tbl_glm_s4");
    let mut cfg_sqrt = GlmConfig::new(GlmFamily::Poisson);
    cfg_sqrt.link = Some(GlmLink::Sqrt);
    let fit_sqrt = GlmModel::fit_formula(
        "y_p ~ x",
        &tbl_glm_s4.as_view(),
        MissingPolicy::Raise,
        &cfg_sqrt,
    )
    .expect("fit_sqrt");
    let mut cfg_gam = GlmConfig::new(GlmFamily::Gamma);
    cfg_gam.link = Some(GlmLink::Inverse);
    let fit_gam = GlmModel::fit_formula(
        "y_g ~ x",
        &tbl_glm_s4.as_view(),
        MissingPolicy::Raise,
        &cfg_gam,
    )
    .expect("fit_gam");
    let tbl_oob = Table::from_columns([("x", OwnedColumn::F64(vec![-100.0]))]).expect("tbl_oob");
    assert!(matches!(
        predictions(&fit_sqrt, &tbl_oob.as_view(), &PostOptions::new()),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        slopes(
            &fit_sqrt,
            &tbl_oob.as_view(),
            "x",
            SlopeKind::DyDx,
            &PostOptions::new()
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        predictions(&fit_gam, &tbl_oob.as_view(), &PostOptions::new()),
        Err(SoError::InvalidInput(_))
    ));

    // M1: FeOlsStage::with_encoding on interaction formula `y ~ x1 * x2 | firm`
    let n_fe = 50usize;
    let x1_fe: Vec<f64> = (0..n_fe).map(|_| rng.standard_normal()).collect();
    let x2_fe: Vec<f64> = (0..n_fe).map(|_| rng.standard_normal()).collect();
    let firm_codes: Vec<usize> = (0..n_fe).map(|i| i % 5).collect();
    let firm_cat: Vec<i32> = firm_codes.iter().map(|&c| c as i32).collect();
    let y_fe: Vec<f64> = (0..n_fe)
        .map(|i| {
            1.5 * x1_fe[i] - 0.8 * x2_fe[i]
                + 0.6 * x1_fe[i] * x2_fe[i]
                + (firm_codes[i] as f64) * 1.2
                + 0.2 * rng.standard_normal()
        })
        .collect();
    let fe_tbl = Table::from_columns([
        ("y", OwnedColumn::F64(y_fe.clone())),
        ("x1", OwnedColumn::F64(x1_fe)),
        ("x2", OwnedColumn::F64(x2_fe)),
        (
            "firm",
            OwnedColumn::Categorical {
                codes: firm_cat,
                levels: (0..5).map(|k| format!("f{k}")).collect(),
            },
        ),
    ])
    .expect("fe_tbl");
    let formula_fe = Formula::parse("y ~ x1 * x2 | firm").expect("parse");
    let dm_fe = formula_fe
        .materialize(&fe_tbl.as_view(), MissingPolicy::Raise)
        .expect("materialize");
    let mut prep_cfg = FeOlsConfig::default();
    prep_cfg.col_names = Some(dm_fe.col_names.clone());
    let prep =
        FeOlsModel::prepare(dm_fe.x.as_ref(), &[firm_codes.as_slice()], &prep_cfg).expect("prep");
    let ids: Vec<i64> = (0..n_fe as i64).collect();
    let sample = Sample::new(&ids, None).expect("sample");
    let rows = sample.rows();
    let stage_enc = prep
        .fit_stage(&rows, &y_fe, None)
        .expect("stage")
        .with_encoding(dm_fe.encoding);
    let fe_fit_ref = FeOlsModel::fit_formula(
        "y ~ x1 * x2 | firm",
        &fe_tbl.as_view(),
        &FeOlsConfig::default(),
    )
    .expect("fe_fit_ref");
    let slp_ref = avg_slopes(
        &fe_fit_ref,
        &fe_tbl.as_view(),
        "x1",
        SlopeKind::DyDx,
        &PostOptions::new().with_scale(PredictScale::Link),
    )
    .expect("slp_ref");
    let slp_stage = avg_slopes_estimates(
        &stage_enc,
        &fe_tbl.as_view(),
        "x1",
        SlopeKind::DyDx,
        VarianceScope::Unconditional,
        Some(&rows),
        &PostOptions::new().with_scale(PredictScale::Link),
    )
    .expect("slp_stage");
    assert!((slp_stage[0].1.value() - slp_ref.estimates[0]).abs() < 1e-11);
    let stage_inf = slp_stage[0]
        .1
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .expect("stage hc0");
    assert!(stage_inf.std_error.expect("se") > 0.0);
}
