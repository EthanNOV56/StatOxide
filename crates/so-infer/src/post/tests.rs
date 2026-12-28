//! Comprehensive unit tests for `so-infer::post` covering:
//! - All ADR-006 / Phase A 15-digit OLS & Binomial Logit reference fixtures (`predictions`,
//!   `avg_predictions`, `comparisons`, `avg_comparisons`, `slopes`/`avg_slopes` `DyDx`/`EyEx`,
//!   `datagrid`, `hypotheses` + Schuirmann TOST, and `Conditional`/`Unconditional` `Estimate`).
//! - All 4 mandatory invariances (`I1`–`I4`).
//! - All 8 mandatory negative/refusal tests (`N1`–`N8`).
//! - `GridMode::{MeanOrMode, Balanced, Counterfactual}`, all `ContrastKind` & `SlopeKind` variants,
//!   `ResamplingPlan` & `PosteriorDrawPlan` adapters, and non-`SingleIndexPredictor` fallback.

use indexmap::IndexMap;
use so_autodiff::{Dual, HyperDual};
use so_core::{
    MissingPolicy, OwnedColumn, SoError, SoResult, Table, TableView, VcovKind, WeightKind, Weights,
};
use so_formula::{Formula, FormulaEncoding};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, col_ref_from_slice, col_to_vec, gram_xtwx, gram_xtx,
    invert_symmetric_spd, mat_mul, mat_vec_mul, symmetrize,
};

use crate::{
    BootstrapCiMethod, BootstrapJointEstimate, Estimate, InferenceRequest, InferenceVcov,
    PosteriorDrawPlan, PosteriorIntervalKind, ResamplingPlan, Rows, Sample, StageIdentity,
};

use super::*;

// ---------------------------------------------------------------------------
// Reference 12-row, 4-cluster dataset (ADR-006 §4.1)
// ---------------------------------------------------------------------------

const REF_ID: [i64; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
const REF_CLUSTER: [i64; 12] = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4];
const REF_TREAT: [f64; 12] = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
const REF_X: [f64; 12] = [1.0, 1.5, 2.0, 2.5, 1.2, 2.2, 3.0, 1.8, 2.8, 3.5, 1.4, 2.4];
const REF_Y_LIN: [f64; 12] = [2.1, 4.3, 3.8, 7.2, 2.5, 6.1, 5.9, 5.0, 5.4, 9.8, 4.1, 4.7];
const REF_Y_BIN: [f64; 12] = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];

fn make_ref_table() -> Table {
    let mut t = Table::new();
    t.insert("id", OwnedColumn::I64(REF_ID.to_vec())).unwrap();
    t.insert("cluster", OwnedColumn::I64(REF_CLUSTER.to_vec()))
        .unwrap();
    t.insert("treat", OwnedColumn::F64(REF_TREAT.to_vec()))
        .unwrap();
    t.insert("x", OwnedColumn::F64(REF_X.to_vec())).unwrap();
    t.insert("y_lin", OwnedColumn::F64(REF_Y_LIN.to_vec()))
        .unwrap();
    t.insert("y_bin", OwnedColumn::F64(REF_Y_BIN.to_vec()))
        .unwrap();
    t
}

fn assert_close(got: f64, expected: f64, rtol: f64, atol: f64, ctx: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{ctx}: non-finite got={got}, expected={expected}"
    );
    let diff = (got - expected).abs();
    let tol = atol + rtol * expected.abs();
    assert!(
        diff <= tol,
        "{ctx}: got={got:.15}, expected={expected:.15}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

// ---------------------------------------------------------------------------
// Local test-only OLS & Logit single-index models + ComposablePostStage
// ---------------------------------------------------------------------------

struct TestOls {
    param_names: Vec<String>,
    params: Vec<f64>,
    vcov: Mat<f64>,
    vcov_kind: VcovKind,
    weight_kind: WeightKind,
    df_resid: f64,
    full_rank: bool,
    encoding: Option<FormulaEncoding>,
    // Composable stage fields:
    stage_id: StageIdentity,
    rows: Option<Rows>,
    /// Parameter influence matrix I_theta of shape (n, p), where row r is (X^T X)^{-1} x_r e_r.
    param_infl: Option<Mat<f64>>,
}

impl TestOls {
    fn fit_formula(
        formula_str: &str,
        table: &TableView<'_>,
        vcov_kind: VcovKind,
        rows: Option<Rows>,
    ) -> Self {
        let f = Formula::parse(formula_str).unwrap();
        let dm = f
            .materialize_with_aux(table, MissingPolicy::Raise, &[], &[])
            .unwrap();
        let enc = dm.encoding;
        let x = dm.x;
        let y = dm.y.unwrap().as_slice().to_vec();
        let n = x.nrows();
        let p = x.ncols();

        let qr = ColPivQrSolver::factor(x.as_ref(), None).unwrap();
        let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(&y)).unwrap().as_ref());
        let xtx = gram_xtx(x.as_ref()).unwrap();
        let xtx_inv = invert_symmetric_spd(xtx.as_ref(), "test OLS X^T X").unwrap();
        let y_hat = mat_vec_mul(x.as_ref(), &beta).unwrap();
        let resid: Vec<f64> = y
            .iter()
            .zip(y_hat.iter())
            .map(|(&yi, &yh)| yi - yh)
            .collect();

        // Parameter influence matrix: infl[i, :] = (X^T X)^{-1} x_i e_i
        let x_xtx_inv = mat_mul(x.as_ref(), xtx_inv.as_ref()).unwrap();
        let mut infl = Mat::<f64>::zeros(n, p);
        for j in 0..p {
            for i in 0..n {
                infl[(i, j)] = x_xtx_inv[(i, j)] * resid[i];
            }
        }

        let vcov = match vcov_kind {
            VcovKind::Homoskedastic => {
                let rss: f64 = resid.iter().map(|r| r * r).sum();
                let s2 = rss / ((n - p) as f64);
                let mut v = xtx_inv.clone();
                for j in 0..p {
                    for i in 0..p {
                        v[(i, j)] *= s2;
                    }
                }
                v
            }
            VcovKind::HC0 => {
                let mut v = gram_xtx(infl.as_ref()).unwrap();
                symmetrize(&mut v).unwrap();
                v
            }
            _ => unreachable!("unused in test helper"),
        };

        Self {
            param_names: dm.col_names,
            params: beta,
            vcov,
            vcov_kind,
            weight_kind: WeightKind::Uniform,
            df_resid: (n - p) as f64,
            full_rank: true,
            encoding: Some(enc),
            stage_id: StageIdentity::new(),
            rows,
            param_infl: Some(infl),
        }
    }
}

impl HypothesisTarget for TestOls {
    fn param_names(&self) -> &[String] {
        &self.param_names
    }
    fn params(&self) -> &[f64] {
        &self.params
    }
    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        Ok(self.vcov.as_ref())
    }
    fn vcov_kind(&self) -> VcovKind {
        self.vcov_kind
    }
    fn weight_kind(&self) -> WeightKind {
        self.weight_kind
    }
    fn residual_df(&self) -> Option<f64> {
        Some(self.df_resid)
    }
    fn is_full_rank(&self) -> bool {
        self.full_rank
    }
}

impl SingleIndexPredictor for TestOls {
    fn eval_link_hyperdual(&self, eta: HyperDual, _scale: PredictScale) -> SoResult<HyperDual> {
        Ok(eta)
    }
    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        self.encoding.as_ref()
    }
}

impl ComposablePostStage for TestOls {
    fn stage_identity(&self) -> &StageIdentity {
        &self.stage_id
    }
    fn training_rows(&self) -> &Rows {
        self.rows.as_ref().unwrap()
    }
    fn pullback_param_gradient(&self, j_theta: &[f64]) -> SoResult<Estimate> {
        let infl = self.param_infl.as_ref().unwrap();
        let signed = mat_vec_mul(infl.as_ref(), j_theta)?;
        Estimate::from_upstream_pullback(self.training_rows(), &self.stage_id, &signed, "test_ols")
    }
}

struct TestLogit {
    param_names: Vec<String>,
    params: Vec<f64>,
    vcov: Mat<f64>,
    vcov_kind: VcovKind,
    weight_kind: WeightKind,
    encoding: FormulaEncoding,
    stage_id: StageIdentity,
    rows: Option<Rows>,
    param_infl: Mat<f64>,
}

impl TestLogit {
    fn fit_formula(
        formula_str: &str,
        table: &TableView<'_>,
        clusters: Option<&[i64]>,
        rows: Option<Rows>,
    ) -> Self {
        let f = Formula::parse(formula_str).unwrap();
        let dm = f
            .materialize_with_aux(table, MissingPolicy::Raise, &[], &[])
            .unwrap();
        let enc = dm.encoding;
        let x = dm.x;
        let y = dm.y.unwrap().as_slice().to_vec();
        let n = x.nrows();
        let p = x.ncols();

        let mut beta = vec![0.0_f64; p];
        for _ in 0..100 {
            let eta = mat_vec_mul(x.as_ref(), &beta).unwrap();
            let mut mu = Vec::with_capacity(n);
            let mut w = Vec::with_capacity(n);
            let mut score_r = Vec::with_capacity(n);
            for i in 0..n {
                let d = Dual::variable(eta[i]).expit();
                mu.push(d.val);
                w.push(d.deriv);
                score_r.push(y[i] - d.val);
            }
            let info = gram_xtwx(x.as_ref(), &w).unwrap();
            let info_inv = invert_symmetric_spd(info.as_ref(), "test logit Fisher").unwrap();
            let grad = mat_vec_mul(x.as_ref().transpose(), &score_r).unwrap();
            let step = mat_vec_mul(info_inv.as_ref(), &grad).unwrap();
            let mut max_step = 0.0_f64;
            let mut max_grad = 0.0_f64;
            for j in 0..p {
                beta[j] += step[j];
                max_step = max_step.max(step[j].abs());
                max_grad = max_grad.max(grad[j].abs());
            }
            if max_step < 1e-15 && max_grad < 1e-14 {
                break;
            }
        }

        let eta = mat_vec_mul(x.as_ref(), &beta).unwrap();
        let mut w = Vec::with_capacity(n);
        let mut resid = Vec::with_capacity(n);
        for i in 0..n {
            let d = Dual::variable(eta[i]).expit();
            w.push(d.deriv);
            resid.push(y[i] - d.val);
        }
        let info = gram_xtwx(x.as_ref(), &w).unwrap();
        let fisher_inv = invert_symmetric_spd(info.as_ref(), "test logit Fisher").unwrap();

        let x_finv = mat_mul(x.as_ref(), fisher_inv.as_ref()).unwrap();
        let mut infl = Mat::<f64>::zeros(n, p);
        for j in 0..p {
            for i in 0..n {
                infl[(i, j)] = x_finv[(i, j)] * resid[i];
            }
        }

        let (vcov, vcov_kind) = if let Some(cl) = clusters {
            let mut by_cl: std::collections::BTreeMap<i64, Vec<f64>> =
                std::collections::BTreeMap::new();
            for (i, &c) in cl.iter().enumerate() {
                let entry = by_cl.entry(c).or_insert_with(|| vec![0.0; p]);
                for j in 0..p {
                    entry[j] += infl[(i, j)];
                }
            }
            let g_cnt = by_cl.len();
            let mut gmat = Mat::<f64>::zeros(g_cnt, p);
            for (gi, (_, vals)) in by_cl.into_iter().enumerate() {
                for j in 0..p {
                    gmat[(gi, j)] = vals[j];
                }
            }
            let mut v = gram_xtx(gmat.as_ref()).unwrap();
            symmetrize(&mut v).unwrap();
            (
                v,
                VcovKind::Clustered {
                    groups: g_cnt,
                    small_sample_correction: false,
                },
            )
        } else {
            (fisher_inv, VcovKind::Homoskedastic)
        };

        Self {
            param_names: dm.col_names,
            params: beta,
            vcov,
            vcov_kind,
            weight_kind: WeightKind::Uniform,
            encoding: enc,
            stage_id: StageIdentity::new(),
            rows,
            param_infl: infl,
        }
    }
}

impl HypothesisTarget for TestLogit {
    fn param_names(&self) -> &[String] {
        &self.param_names
    }
    fn params(&self) -> &[f64] {
        &self.params
    }
    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        Ok(self.vcov.as_ref())
    }
    fn vcov_kind(&self) -> VcovKind {
        self.vcov_kind
    }
    fn weight_kind(&self) -> WeightKind {
        self.weight_kind
    }
}

impl SingleIndexPredictor for TestLogit {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        match scale {
            PredictScale::Response => Ok(eta.expit()),
            PredictScale::Link => Ok(eta),
        }
    }
    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        Some(&self.encoding)
    }
}

impl ComposablePostStage for TestLogit {
    fn stage_identity(&self) -> &StageIdentity {
        &self.stage_id
    }
    fn training_rows(&self) -> &Rows {
        self.rows.as_ref().unwrap()
    }
    fn pullback_param_gradient(&self, j_theta: &[f64]) -> SoResult<Estimate> {
        let signed = mat_vec_mul(self.param_infl.as_ref(), j_theta)?;
        Estimate::from_upstream_pullback(
            self.training_rows(),
            &self.stage_id,
            &signed,
            "test_logit",
        )
    }
}

// ---------------------------------------------------------------------------
// 1. ADR-006 §4.1 15-Digit Reference Fixtures (OLS & Binomial Logit GLM)
// ---------------------------------------------------------------------------

#[test]
fn adr006_reference_fixture_ols_hc0_and_unconditional_identity() {
    let table = make_ref_table();
    let tv = table.as_view();
    let sample = Sample::new(&REF_ID, Some(&REF_CLUSTER)).unwrap();
    let rows = sample.rows();
    let ols = TestOls::fit_formula(
        "y_lin ~ treat * x + I(x^2)",
        &tv,
        VcovKind::HC0,
        Some(rows.clone()),
    );
    let opts = PostOptions::new();

    // 1. avg_slopes("x", DyDx)
    let sl = avg_slopes(&ols, &tv, "x", SlopeKind::DyDx, &opts).unwrap();
    assert_eq!(sl.len(), 1);
    assert_close(
        sl.rows[0].estimate,
        2.298_791_471_687_86,
        1e-12,
        1e-13,
        "OLS avg_slopes est",
    );
    assert_close(
        sl.rows[0].std_error,
        0.028037199540300,
        1e-12,
        1e-13,
        "OLS avg_slopes se_hc0",
    );

    // 2. avg_comparisons("treat", 0 -> 1, Difference)
    let cmp = avg_comparisons(
        &ols,
        &tv,
        "treat",
        &VariableShift::Values(0.0, 1.0),
        &ContrastKind::Difference,
        &opts,
    )
    .unwrap();
    assert_eq!(cmp.len(), 1);
    assert_close(
        cmp.rows[0].estimate,
        1.829727623385494,
        1e-12,
        1e-13,
        "OLS avg_cmp est",
    );
    assert_close(
        cmp.rows[0].std_error,
        0.044071581394128,
        1e-12,
        1e-13,
        "OLS avg_cmp se_hc0",
    );

    // 3. I3: avg_predictions_estimates(..., Unconditional) matches weighted_mean(y_lin) HC0 & CR0 SE!
    let uncond =
        avg_predictions_estimates(&ols, &tv, VarianceScope::Unconditional, Some(&rows), &opts)
            .unwrap();
    let y_mean =
        Estimate::weighted_mean(&rows, &REF_Y_LIN, &Weights::Uniform, MissingPolicy::Raise)
            .unwrap();

    let req_hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let inf_post_hc0 = uncond[0].1.infer(&req_hc0).unwrap();
    let inf_y_hc0 = y_mean.infer(&req_hc0).unwrap();
    assert_close(
        inf_post_hc0.estimate,
        inf_y_hc0.estimate,
        1e-13,
        1e-14,
        "I3 point",
    );
    assert_close(
        inf_post_hc0.std_error.unwrap(),
        0.574229556304213,
        1e-12,
        1e-13,
        "I3 HC0 ref",
    );
    assert_close(
        inf_post_hc0.std_error.unwrap(),
        inf_y_hc0.std_error.unwrap(),
        1e-13,
        1e-14,
        "I3 HC0 exact",
    );

    let req_cr0 = InferenceRequest::new(InferenceVcov::Cr0);
    let inf_post_cr0 = uncond[0].1.infer(&req_cr0).unwrap();
    let inf_y_cr0 = y_mean.infer(&req_cr0).unwrap();
    assert_close(
        inf_post_cr0.std_error.unwrap(),
        inf_y_cr0.std_error.unwrap(),
        1e-13,
        1e-14,
        "I3 CR0 exact",
    );

    // Conditional Estimate matches delta-method HC0 SE to machine precision.
    let cond_sl = avg_slopes_estimates(
        &ols,
        &tv,
        "x",
        SlopeKind::DyDx,
        VarianceScope::Conditional,
        None,
        &opts,
    )
    .unwrap();
    let inf_cond_sl = cond_sl[0].1.infer(&req_hc0).unwrap();
    assert_close(
        inf_cond_sl.std_error.unwrap(),
        sl.rows[0].std_error,
        1e-13,
        1e-14,
        "OLS conditional Estimate vs delta HC0",
    );
}

#[test]
fn adr006_reference_fixture_logit_all_estimands_and_tost() {
    let table = make_ref_table();
    let tv = table.as_view();
    let sample = Sample::new(&REF_ID, Some(&REF_CLUSTER)).unwrap();
    let rows = sample.rows();
    let logit_fisher = TestLogit::fit_formula("y_bin ~ treat * x", &tv, None, Some(rows.clone()));
    let logit_cr0 = TestLogit::fit_formula(
        "y_bin ~ treat * x",
        &tv,
        Some(&REF_CLUSTER),
        Some(rows.clone()),
    );

    // Check fitted beta to 12+ digits.
    let expected_beta = [
        -3.502661837386265,
        1.454287081377016,
        1.676_034_808_409_75,
        -0.321631582611338,
    ];
    for (j, &eb) in expected_beta.iter().enumerate() {
        assert_close(
            logit_fisher.params[j],
            eb,
            1e-11,
            1e-12,
            &format!("logit beta[{j}]"),
        );
    }

    let opts = PostOptions::new();

    // 1. avg_predictions (Response):
    // Analytical closed form for canonical logit with intercept: SE = sqrt(sum(p*(1-p))) / n
    // = 0.124820135736792 (external finite-difference oracle in ADR-006 reports 0.124820135653439, ~8.3e-11 FD truncation).
    let ap = avg_predictions(&logit_fisher, &tv, &opts).unwrap();
    assert_close(
        ap.rows[0].estimate,
        0.583333333333333,
        1e-12,
        1e-13,
        "logit avg_pred est",
    );
    assert_close(
        ap.rows[0].std_error,
        0.124820135736792,
        1e-12,
        1e-13,
        "logit avg_pred se exact",
    );
    assert_close(
        ap.rows[0].std_error,
        0.124820135653439,
        1e-9,
        1e-9,
        "logit avg_pred se fd oracle",
    );

    // 2. avg_comparisons("treat", 0 -> 1, Difference):
    // Exact analytical AD SE = 0.251178600140469 (external FD eps=1e-4 oracle in ADR-006 reports 0.251178599998969).
    let ac_diff = avg_comparisons(
        &logit_fisher,
        &tv,
        "treat",
        &VariableShift::Values(0.0, 1.0),
        &ContrastKind::Difference,
        &opts,
    )
    .unwrap();
    assert_close(
        ac_diff.rows[0].estimate,
        0.156157702654830,
        1e-12,
        1e-13,
        "logit cmp diff est",
    );
    assert_close(
        ac_diff.rows[0].std_error,
        0.251178600140469,
        1e-12,
        1e-13,
        "logit cmp diff se exact",
    );
    assert_close(
        ac_diff.rows[0].std_error,
        0.251178599998969,
        1e-9,
        1e-9,
        "logit cmp diff se fd oracle",
    );

    // 3. avg_comparisons("treat", 0 -> 1, RatioAvg)
    let ac_ratio = avg_comparisons(
        &logit_fisher,
        &tv,
        "treat",
        &VariableShift::Values(0.0, 1.0),
        &ContrastKind::RatioAvg,
        &opts,
    )
    .unwrap();
    assert_close(
        ac_ratio.rows[0].estimate,
        1.311441208467493,
        1e-12,
        1e-13,
        "logit cmp ratio_avg est",
    );
    assert_close(
        ac_ratio.rows[0].std_error,
        0.586880577653774,
        1e-9,
        1e-9,
        "logit cmp ratio_avg se",
    );

    // 4. avg_slopes("x", DyDx) — Fisher, CR0 Conditional, CR0 Unconditional
    let sl_f = avg_slopes(&logit_fisher, &tv, "x", SlopeKind::DyDx, &opts).unwrap();
    assert_close(
        sl_f.rows[0].estimate,
        0.282096909238735,
        1e-12,
        1e-13,
        "logit dydx est",
    );
    assert_close(
        sl_f.rows[0].std_error,
        0.149336010838875,
        1e-9,
        1e-9,
        "logit dydx se_fisher",
    );

    let sl_cr0 = avg_slopes(&logit_cr0, &tv, "x", SlopeKind::DyDx, &opts).unwrap();
    assert_close(
        sl_cr0.rows[0].std_error,
        0.118725954870747,
        1e-9,
        1e-9,
        "logit dydx se_cr0_cond",
    );

    let req_cr0 = InferenceRequest::new(InferenceVcov::Cr0);
    let sl_est_cond = avg_slopes_estimates(
        &logit_cr0,
        &tv,
        "x",
        SlopeKind::DyDx,
        VarianceScope::Conditional,
        None,
        &opts,
    )
    .unwrap();
    assert_close(
        sl_est_cond[0].1.infer(&req_cr0).unwrap().std_error.unwrap(),
        sl_cr0.rows[0].std_error,
        1e-13,
        1e-14,
        "logit dydx Estimate CR0 cond vs delta",
    );
    assert_close(
        sl_est_cond[0].1.infer(&req_cr0).unwrap().std_error.unwrap(),
        0.118725954870747,
        1e-9,
        1e-9,
        "logit dydx Estimate CR0 cond oracle",
    );

    let sl_est_uncond = avg_slopes_estimates(
        &logit_cr0,
        &tv,
        "x",
        SlopeKind::DyDx,
        VarianceScope::Unconditional,
        Some(&rows),
        &opts,
    )
    .unwrap();
    assert_close(
        sl_est_uncond[0]
            .1
            .infer(&req_cr0)
            .unwrap()
            .std_error
            .unwrap(),
        0.111079859994642,
        1e-9,
        1e-9,
        "logit dydx Estimate CR0 uncond",
    );

    // 5. avg_slopes("x", DyDx, by = "treat")
    let opts_by = PostOptions::new().with_by(["treat"]);
    let sl_by = avg_slopes(&logit_fisher, &tv, "x", SlopeKind::DyDx, &opts_by).unwrap();
    assert_eq!(sl_by.len(), 2);
    assert_eq!(
        sl_by.rows[0].by_values,
        vec![("treat".to_owned(), "0".to_owned())]
    );
    assert_eq!(
        sl_by.rows[1].by_values,
        vec![("treat".to_owned(), "1".to_owned())]
    );
    assert_close(
        sl_by.rows[0].estimate,
        0.300954243555841,
        1e-12,
        1e-13,
        "logit by=0 est",
    );
    assert_close(
        sl_by.rows[0].std_error,
        0.117030383665519,
        1e-9,
        1e-9,
        "logit by=0 se",
    );
    assert_close(
        sl_by.rows[1].estimate,
        0.263239574921629,
        1e-12,
        1e-13,
        "logit by=1 est",
    );
    assert_close(
        sl_by.rows[1].std_error,
        0.274788765840555,
        1e-9,
        1e-9,
        "logit by=1 se",
    );

    // 6. avg_slopes("x", EyEx)
    let sl_eyex = avg_slopes(&logit_fisher, &tv, "x", SlopeKind::EyEx, &opts).unwrap();
    assert_close(
        sl_eyex.rows[0].estimate,
        1.104_668_804_576_92,
        1e-12,
        1e-13,
        "logit eyex est",
    );
    assert_close(
        sl_eyex.rows[0].std_error,
        0.774365001647054,
        1e-9,
        1e-9,
        "logit eyex se",
    );

    // 7. predictions on datagrid(MeanOrMode, treat = [0.0, 1.0])
    let mut overrides = IndexMap::new();
    overrides.insert("treat".to_owned(), GridValue::F64(vec![0.0, 1.0]));
    let dg = datagrid(&tv, &overrides, &DataGridOptions::new()).unwrap();
    assert_eq!(dg.table.nrows(), 2);
    let x_col = dg.table.f64_column("x").unwrap();
    assert_close(
        x_col[0],
        2.1083333333333334,
        1e-14,
        1e-15,
        "datagrid x mean",
    );

    let preds = predictions(&logit_fisher, &dg.table.as_view(), &opts).unwrap();
    assert_eq!(preds.len(), 2);
    assert_close(
        preds.rows[0].estimate,
        0.507743934973756,
        1e-12,
        1e-13,
        "dg pred row0 est",
    );
    assert_close(
        preds.rows[0].std_error,
        0.240964729467955,
        1e-9,
        1e-9,
        "dg pred row0 se",
    );
    assert_close(
        preds.rows[1].estimate,
        0.691503712734479,
        1e-12,
        1e-13,
        "dg pred row1 est",
    );
    assert_close(
        preds.rows[1].std_error,
        0.211257583111077,
        1e-9,
        1e-9,
        "dg pred row1 se",
    );

    // 8. hypotheses + Schuirmann TOST equivalence = (-3.5, 3.5)
    // Exact Fisher MLE SEs agree with independent analytical math to 1e-14 and with the
    // external statsmodels/R IRLS oracle in ADR-006 to < 2e-9.
    let h_opts = HypothesisOptions::new().with_equivalence(-3.5, 3.5);
    let h1 = hypotheses(&logit_fisher, &["treat + 2 * treat:x = 0"], &h_opts).unwrap();
    assert_close(
        h1.rows[0].estimate,
        0.811023916154343,
        1e-12,
        1e-13,
        "h1 est",
    );
    assert_close(
        h1.rows[0].std_error,
        1.359608391026524,
        1e-12,
        1e-13,
        "h1 se exact",
    );
    assert_close(
        h1.rows[0].std_error,
        1.359608389631176,
        1e-8,
        1e-8,
        "h1 se oracle",
    );
    assert_close(h1.rows[0].statistic, 0.596512879987708, 1e-8, 1e-8, "h1 z");
    assert_close(h1.rows[0].p_value, 0.550832652049839, 1e-8, 1e-8, "h1 p");
    assert_close(
        h1.rows[0].equivalence.unwrap().p_equiv,
        0.023978018692961,
        1e-8,
        1e-8,
        "h1 p_equiv",
    );

    let h2 = hypotheses(&logit_fisher, &["exp(x) - 1 = 0"], &h_opts).unwrap();
    assert_close(
        h2.rows[0].estimate,
        4.344322638644466,
        1e-12,
        1e-13,
        "h2 est",
    );
    assert_close(h2.rows[0].std_error, 7.597892332152955, 1e-8, 1e-8, "h2 se");
    assert_close(h2.rows[0].statistic, 0.571779968539440, 1e-8, 1e-8, "h2 z");
    assert_close(h2.rows[0].p_value, 0.567471049738452, 1e-8, 1e-8, "h2 p");
    assert_close(
        h2.rows[0].equivalence.unwrap().p_equiv,
        0.544241745436095,
        1e-8,
        1e-8,
        "h2 p_equiv",
    );

    let h3 = hypotheses(&logit_fisher, &["treat / x = -1"], &h_opts).unwrap();
    assert_close(
        h3.rows[0].estimate,
        1.867695034780853,
        1e-12,
        1e-13,
        "h3 est",
    );
    assert_close(h3.rows[0].std_error, 2.378378886198848, 1e-8, 1e-8, "h3 se");
    assert_close(h3.rows[0].statistic, 0.785280699226953, 1e-8, 1e-8, "h3 z");
    assert_close(h3.rows[0].p_value, 0.432289009509144, 1e-8, 1e-8, "h3 p");
    assert_close(
        h3.rows[0].equivalence.unwrap().p_equiv,
        0.246258855057184,
        1e-8,
        1e-8,
        "h3 p_equiv",
    );

    // Joint hypothesis with multiple constraints + positional aliases (1-based: b2 = treat, b3 = x)
    let h_joint = hypotheses(
        &logit_fisher,
        &["treat + 2 * treat:x = 0", "b2 / b3 = -1"],
        &HypothesisOptions::new(),
    )
    .unwrap();
    assert_eq!(h_joint.rows.len(), 2);
    assert_eq!(h_joint.joint.df_num, 2.0);
    assert!(!h_joint.joint.is_f_test);
    assert!(
        h_joint.joint.statistic > 0.0
            && h_joint.joint.p_value > 0.0
            && h_joint.joint.p_value <= 1.0
    );

    // PostResult implements HypothesisTarget directly!
    let h_post = hypotheses(&preds, &["b2 - b1 = 0"], &HypothesisOptions::new()).unwrap();
    assert_close(
        h_post.rows[0].estimate,
        preds.rows[1].estimate - preds.rows[0].estimate,
        1e-13,
        1e-14,
        "PostResult HypothesisTarget diff",
    );
}

// ---------------------------------------------------------------------------
// 2. All 4 Mandatory Invariances (I1 - I4)
// ---------------------------------------------------------------------------

#[test]
fn invariance_i1_predictor_scale_equivariance() {
    let base_table = make_ref_table();
    let base_tv = base_table.as_view();
    let base_ols =
        TestOls::fit_formula("y_lin ~ treat * x + I(x^2)", &base_tv, VcovKind::HC0, None);
    let opts = PostOptions::new();

    let base_dydx = avg_slopes(&base_ols, &base_tv, "x", SlopeKind::DyDx, &opts).unwrap();
    let base_eyex = avg_slopes(&base_ols, &base_tv, "x", SlopeKind::EyEx, &opts).unwrap();
    let base_dyex = avg_slopes(&base_ols, &base_tv, "x", SlopeKind::DyEx, &opts).unwrap();
    let base_pred = avg_predictions(&base_ols, &base_tv, &opts).unwrap();
    let base_sd = avg_comparisons(
        &base_ols,
        &base_tv,
        "x",
        &VariableShift::Sd,
        &ContrastKind::Difference,
        &opts,
    )
    .unwrap();
    let base_iqr = avg_comparisons(
        &base_ols,
        &base_tv,
        "x",
        &VariableShift::Iqr,
        &ContrastKind::Difference,
        &opts,
    )
    .unwrap();
    let base_mm = avg_comparisons(
        &base_ols,
        &base_tv,
        "x",
        &VariableShift::MinMax,
        &ContrastKind::Difference,
        &opts,
    )
    .unwrap();

    for &scale in &[8.0_f64, 7.5_f64] {
        let mut t_scaled = make_ref_table();
        let x_scaled: Vec<f64> = REF_X.iter().map(|&v| v * scale).collect();
        t_scaled.insert("x", OwnedColumn::F64(x_scaled)).unwrap();
        let tv_s = t_scaled.as_view();
        let ols_s = TestOls::fit_formula("y_lin ~ treat * x + I(x^2)", &tv_s, VcovKind::HC0, None);

        let s_dydx = avg_slopes(&ols_s, &tv_s, "x", SlopeKind::DyDx, &opts).unwrap();
        let s_eyex = avg_slopes(&ols_s, &tv_s, "x", SlopeKind::EyEx, &opts).unwrap();
        let s_dyex = avg_slopes(&ols_s, &tv_s, "x", SlopeKind::DyEx, &opts).unwrap();
        let s_pred = avg_predictions(&ols_s, &tv_s, &opts).unwrap();
        let s_sd = avg_comparisons(
            &ols_s,
            &tv_s,
            "x",
            &VariableShift::Sd,
            &ContrastKind::Difference,
            &opts,
        )
        .unwrap();
        let s_iqr = avg_comparisons(
            &ols_s,
            &tv_s,
            "x",
            &VariableShift::Iqr,
            &ContrastKind::Difference,
            &opts,
        )
        .unwrap();
        let s_mm = avg_comparisons(
            &ols_s,
            &tv_s,
            "x",
            &VariableShift::MinMax,
            &ContrastKind::Difference,
            &opts,
        )
        .unwrap();

        let tol = 1e-12;
        assert_close(
            s_dydx.rows[0].estimate,
            base_dydx.rows[0].estimate / scale,
            tol,
            tol,
            "I1 dydx est",
        );
        assert_close(
            s_dydx.rows[0].std_error,
            base_dydx.rows[0].std_error / scale,
            tol,
            tol,
            "I1 dydx se",
        );
        assert_close(
            s_eyex.rows[0].estimate,
            base_eyex.rows[0].estimate,
            tol,
            tol,
            "I1 eyex est",
        );
        assert_close(
            s_eyex.rows[0].std_error,
            base_eyex.rows[0].std_error,
            tol,
            tol,
            "I1 eyex se",
        );
        assert_close(
            s_dyex.rows[0].estimate,
            base_dyex.rows[0].estimate,
            tol,
            tol,
            "I1 dyex est",
        );
        assert_close(
            s_pred.rows[0].estimate,
            base_pred.rows[0].estimate,
            tol,
            tol,
            "I1 pred est",
        );
        assert_close(
            s_sd.rows[0].estimate,
            base_sd.rows[0].estimate,
            tol,
            tol,
            "I1 sd cmp",
        );
        assert_close(
            s_iqr.rows[0].estimate,
            base_iqr.rows[0].estimate,
            tol,
            tol,
            "I1 iqr cmp",
        );
        assert_close(
            s_mm.rows[0].estimate,
            base_mm.rows[0].estimate,
            tol,
            tol,
            "I1 minmax cmp",
        );
    }
}

#[test]
fn invariance_i2_adr005_weights_and_dead_zero_weight_row_exclusion() {
    let table = make_ref_table();
    let tv = table.as_view();
    let logit = TestLogit::fit_formula("y_bin ~ treat * x", &tv, None, None);

    let raw_w = vec![1.5, 2.0, 0.5, 3.0, 1.0, 2.5, 1.25, 0.75, 2.0, 1.0, 1.5, 0.5];
    let w_base = Weights::analytic(raw_w.clone()).unwrap();
    let w_pow2 = Weights::analytic(raw_w.iter().map(|&v| v * 8.0).collect()).unwrap();
    let w_huge = Weights::analytic(raw_w.iter().map(|&v| v * 1e100).collect()).unwrap();

    let r_base = avg_slopes(
        &logit,
        &tv,
        "x",
        SlopeKind::EyEx,
        &PostOptions::new().with_weights(w_base),
    )
    .unwrap();
    let r_pow2 = avg_slopes(
        &logit,
        &tv,
        "x",
        SlopeKind::EyEx,
        &PostOptions::new().with_weights(w_pow2),
    )
    .unwrap();
    let r_huge = avg_slopes(
        &logit,
        &tv,
        "x",
        SlopeKind::EyEx,
        &PostOptions::new().with_weights(w_huge),
    )
    .unwrap();

    // Exact 0-ULP invariance on dyadic scaling w -> 8*w!
    assert_eq!(
        r_base.rows[0].estimate.to_bits(),
        r_pow2.rows[0].estimate.to_bits()
    );
    assert_eq!(
        r_base.rows[0].std_error.to_bits(),
        r_pow2.rows[0].std_error.to_bits()
    );
    assert_close(
        r_huge.rows[0].estimate,
        r_base.rows[0].estimate,
        1e-13,
        1e-14,
        "I2 1e100 est",
    );
    assert_close(
        r_huge.rows[0].std_error,
        r_base.rows[0].std_error,
        1e-13,
        1e-14,
        "I2 1e100 se",
    );

    // Frequency exact integer row-replication identity
    let freq_counts = [2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0];
    let r_freq = avg_slopes(
        &logit,
        &tv,
        "x",
        SlopeKind::EyEx,
        &PostOptions::new().with_weights(Weights::frequency(freq_counts.to_vec()).unwrap()),
    )
    .unwrap();

    let mut rep_treat = Vec::new();
    let mut rep_x = Vec::new();
    for (i, &c) in freq_counts.iter().enumerate() {
        for _ in 0..(c as usize) {
            rep_treat.push(REF_TREAT[i]);
            rep_x.push(REF_X[i]);
        }
    }
    let mut t_rep = Table::new();
    t_rep.insert("treat", OwnedColumn::F64(rep_treat)).unwrap();
    t_rep.insert("x", OwnedColumn::F64(rep_x)).unwrap();
    let r_rep = avg_slopes(
        &logit,
        &t_rep.as_view(),
        "x",
        SlopeKind::EyEx,
        &PostOptions::new(),
    )
    .unwrap();
    assert_close(
        r_freq.rows[0].estimate,
        r_rep.rows[0].estimate,
        1e-13,
        1e-14,
        "I2 freq replication est",
    );
    assert_close(
        r_freq.rows[0].std_error,
        r_rep.rows[0].std_error,
        1e-13,
        1e-14,
        "I2 freq replication se",
    );

    // Dead-row (w_i = 0) with x_i = 0.0 appended MUST NOT trigger EyEx zero-x error AND must
    // leave result 0-ULP identical!
    let mut treat_pad = REF_TREAT.to_vec();
    treat_pad.push(0.0);
    let mut x_pad = REF_X.to_vec();
    x_pad.push(0.0); // x == 0.0 on dead row!
    let mut w_pad = raw_w.clone();
    w_pad.push(0.0);
    let mut t_pad = Table::new();
    t_pad.insert("treat", OwnedColumn::F64(treat_pad)).unwrap();
    t_pad.insert("x", OwnedColumn::F64(x_pad)).unwrap();

    let r_pad = avg_slopes(
        &logit,
        &t_pad.as_view(),
        "x",
        SlopeKind::EyEx,
        &PostOptions::new().with_weights(Weights::analytic(w_pad).unwrap()),
    )
    .unwrap();
    assert_eq!(
        r_base.rows[0].estimate.to_bits(),
        r_pad.rows[0].estimate.to_bits()
    );
    assert_eq!(
        r_base.rows[0].std_error.to_bits(),
        r_pad.rows[0].std_error.to_bits()
    );
}

#[test]
fn invariance_i4_schuirmann_tost_ci_equivalence() {
    let table = make_ref_table();
    let tv = table.as_view();
    let logit = TestLogit::fit_formula("y_bin ~ treat * x", &tv, None, None);

    // Check across alpha in {0.01, 0.05, 0.10} and both Normal & StudentT(20):
    // p_equiv < alpha  <=>  CI_{1 - 2*alpha} subset (low, high)
    for &dist in &[InferenceDist::Normal, InferenceDist::StudentT(20.0)] {
        for &(low, high) in &[(-2.5, 4.0), (-1.5, 3.0), (-0.5, 2.0), (-5.0, 5.0)] {
            for &alpha in &[0.01_f64, 0.05, 0.10] {
                let h = hypotheses(
                    &logit,
                    &["treat + 2 * treat:x = 0"],
                    &HypothesisOptions::new()
                        .with_conf_level(1.0 - 2.0 * alpha)
                        .with_dist(dist)
                        .with_equivalence(low, high),
                )
                .unwrap();
                let row = &h.rows[0];
                let tost = row.equivalence.unwrap();
                let ci_inside = row.conf_int.lower > low && row.conf_int.upper < high;
                assert_eq!(
                    tost.p_equiv < alpha,
                    ci_inside,
                    "I4 mismatch for dist={dist:?}, bounds=({low},{high}), alpha={alpha}, p_equiv={}, CI=[{},{}]",
                    tost.p_equiv,
                    row.conf_int.lower,
                    row.conf_int.upper
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. All 8 Mandatory Negative / Refusal Tests (N1 - N8)
// ---------------------------------------------------------------------------

#[test]
fn negative_n1_n2_zero_denominators_in_elasticities() {
    let table = make_ref_table();
    let tv = table.as_view();
    let ols = TestOls::fit_formula("y_lin ~ treat * x + I(x^2)", &tv, VcovKind::HC0, None);
    let opts = PostOptions::new();

    // N1: x == 0.0 on active row -> EyEx and DyEx return InvalidInput
    let mut t_x0 = Table::new();
    t_x0.insert("treat", OwnedColumn::F64(vec![0.0, 1.0]))
        .unwrap();
    t_x0.insert("x", OwnedColumn::F64(vec![0.0, 2.0])).unwrap();
    assert!(matches!(
        avg_slopes(&ols, &t_x0.as_view(), "x", SlopeKind::EyEx, &opts),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        avg_slopes(&ols, &t_x0.as_view(), "x", SlopeKind::DyEx, &opts),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        slopes(&ols, &t_x0.as_view(), "x", SlopeKind::EyEx, &opts),
        Err(SoError::InvalidInput(_))
    ));

    // N2: y_hat == 0.0 on active OLS row -> EyEx and EyDx return InvalidInput
    let mut simple_ols = ols;
    simple_ols.param_names = vec!["(Intercept)".to_owned(), "x".to_owned()];
    simple_ols.params = vec![-2.0, 1.0]; // y_hat(x=2.0) == 0.0
    simple_ols.vcov = Mat::from_fn(2, 2, |i, j| if i == j { 0.01 } else { 0.0 });
    simple_ols.encoding = None;

    let mut t_y0 = Table::new();
    t_y0.insert("x", OwnedColumn::F64(vec![2.0, 3.0])).unwrap();
    assert!(matches!(
        avg_slopes(&simple_ols, &t_y0.as_view(), "x", SlopeKind::EyEx, &opts),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        avg_slopes(&simple_ols, &t_y0.as_view(), "x", SlopeKind::EyDx, &opts),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn negative_n3_n4_n8_hypotheses_and_rank_deficiency_refusals() {
    let table = make_ref_table();
    let tv = table.as_view();
    let mut ols = TestOls::fit_formula("y_lin ~ treat * x + I(x^2)", &tv, VcovKind::HC0, None);
    let h_opts = HypothesisOptions::new();

    // N3a: zero gradient b1^2 = 0 when b1 == 0.0 -> SingularMatrix
    let mut zero_b1 = TestOls::fit_formula("y_lin ~ treat * x + I(x^2)", &tv, VcovKind::HC0, None);
    zero_b1.params[0] = 0.0;
    assert!(matches!(
        hypotheses(&zero_b1, &["b1^2 = 0"], &h_opts),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        hypotheses(&ols, &["b1 - b1 = 0"], &h_opts),
        Err(SoError::SingularMatrix(_))
    ));

    // N3b: redundant joint constraints ["b1 = 0", "2 * b1 = 0"] -> SingularMatrix
    assert!(matches!(
        hypotheses(&ols, &["b1 = 0", "2 * b1 = 0"], &h_opts),
        Err(SoError::SingularMatrix(_))
    ));

    // N4: rank-deficient fit (is_full_rank == false) -> SingularMatrix
    ols.full_rank = false;
    assert!(matches!(
        avg_slopes(&ols, &tv, "x", SlopeKind::DyDx, &PostOptions::new()),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        hypotheses(&ols, &["treat = 0"], &h_opts),
        Err(SoError::SingularMatrix(_))
    ));
    ols.full_rank = true;

    // N8: unknown parameter "treatt = 0" or 0-based "b0 = 0" -> InvalidInput
    assert!(matches!(
        hypotheses(&ols, &["treatt = 0"], &h_opts),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        hypotheses(&ols, &["b0 = 0"], &h_opts),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        hypotheses(&ols, &["b99 = 0"], &h_opts),
        Err(SoError::InvalidInput(_))
    ));
    // Discontinuous function refused at parse time
    assert!(matches!(
        hypotheses(&ols, &["floor(treat) = 0"], &h_opts),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        hypotheses(&ols, &["sign(treat) = 0"], &h_opts),
        Err(SoError::InvalidInput(_))
    ));
    // Malformed syntax -> FormulaError
    assert!(matches!(
        hypotheses(&ols, &["treat + = 0"], &h_opts),
        Err(SoError::FormulaError(_))
    ));
    // abs(0) kink in hypotheses
    assert!(matches!(
        hypotheses(&zero_b1, &["abs(b1) = 0"], &h_opts),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn negative_n5_n6_n7_kinks_categorical_nonfinite_and_sampling_homoskedastic() {
    // N5a: slopes on y ~ abs(x) at x = 0.0 -> InvalidInput
    let mut t_abs = Table::new();
    t_abs
        .insert("x", OwnedColumn::F64(vec![-2.0, -1.0, 1.0, 2.0, 3.0]))
        .unwrap();
    t_abs
        .insert("y", OwnedColumn::F64(vec![4.1, 2.0, 1.9, 4.2, 6.1]))
        .unwrap();
    let ols_abs = TestOls::fit_formula("y ~ abs(x)", &t_abs.as_view(), VcovKind::HC0, None);
    let mut t_kink = Table::new();
    t_kink
        .insert("x", OwnedColumn::F64(vec![0.0, 1.5]))
        .unwrap();
    assert!(matches!(
        avg_slopes(
            &ols_abs,
            &t_kink.as_view(),
            "x",
            SlopeKind::DyDx,
            &PostOptions::new()
        ),
        Err(SoError::InvalidInput(_))
    ));

    // N5b: slopes on categorical region -> InvalidInput
    let mut t_cat = Table::new();
    t_cat
        .insert(
            "region",
            OwnedColumn::from_strings(&["a", "b", "c", "a", "b", "c"]),
        )
        .unwrap();
    t_cat
        .insert("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .unwrap();
    t_cat
        .insert("y", OwnedColumn::F64(vec![1.2, 2.8, 3.5, 4.1, 5.9, 6.8]))
        .unwrap();
    let ols_cat = TestOls::fit_formula("y ~ x + region", &t_cat.as_view(), VcovKind::HC0, None);
    assert!(matches!(
        avg_slopes(
            &ols_cat,
            &t_cat.as_view(),
            "region",
            SlopeKind::DyDx,
            &PostOptions::new()
        ),
        Err(SoError::InvalidInput(_))
    ));

    // N6: NaN under Raise and ±Inf under ALL policies (including Omit!) -> NonFiniteInput
    let mut t_nan = Table::new();
    t_nan
        .insert("x", OwnedColumn::F64(vec![1.0, f64::NAN, 2.0]))
        .unwrap();
    assert!(matches!(
        predictions(&ols_abs, &t_nan.as_view(), &PostOptions::new()),
        Err(SoError::NonFiniteInput { .. })
    ));
    let mut t_inf = Table::new();
    t_inf
        .insert("x", OwnedColumn::F64(vec![1.0, f64::INFINITY, 2.0]))
        .unwrap();
    assert!(matches!(
        predictions(
            &ols_abs,
            &t_inf.as_view(),
            &PostOptions::new().with_missing(MissingPolicy::Omit)
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        datagrid(
            &t_inf.as_view(),
            &IndexMap::new(),
            &DataGridOptions::new().with_missing(MissingPolicy::Omit)
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
    // Propagate refused
    assert!(matches!(
        datagrid(
            &t_abs.as_view(),
            &IndexMap::new(),
            &DataGridOptions::new().with_missing(MissingPolicy::Propagate)
        ),
        Err(SoError::InvalidInput(_))
    ));

    // N7: Weights::Sampling + VcovKind::Homoskedastic -> InvalidInput
    let table = make_ref_table();
    let mut bad_ols = TestOls::fit_formula(
        "y_lin ~ treat * x + I(x^2)",
        &table.as_view(),
        VcovKind::Homoskedastic,
        None,
    );
    bad_ols.weight_kind = WeightKind::Sampling;
    assert!(matches!(
        avg_predictions(&bad_ols, &table.as_view(), &PostOptions::new()),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        hypotheses(&bad_ols, &["treat = 0"], &HypothesisOptions::new()),
        Err(SoError::InvalidInput(_))
    ));
}

// ---------------------------------------------------------------------------
// 4. DataGrid modes, tie-breaking, ContrastKind variants, Resampling & Posterior
// ---------------------------------------------------------------------------

#[test]
fn datagrid_modes_and_deterministic_mode_tie_breaking() {
    let mut t = Table::new();
    // Tie between cat "a" (w=1+1=2) and "b" (w=2); row 4 is dead (w=0) with "c" and x=999.0!
    t.insert("x", OwnedColumn::F64(vec![1.0, 3.0, 2.0, 2.0, 999.0]))
        .unwrap();
    t.insert(
        "flag",
        OwnedColumn::Bool(vec![false, true, false, true, true]),
    )
    .unwrap();
    t.insert("cat", OwnedColumn::from_strings(&["a", "b", "a", "b", "c"]))
        .unwrap();
    t.insert("grp", OwnedColumn::I64(vec![20, 10, 20, 10, 5]))
        .unwrap();
    let w = Weights::analytic(vec![1.0, 1.0, 1.0, 1.0, 0.0]).unwrap();
    let tv = t.as_view();

    // MeanOrMode: dead row excluded, ties broken deterministically: cat -> "a", flag -> false, grp -> 10
    let mut ov = IndexMap::new();
    ov.insert("x".to_owned(), GridValue::F64(vec![10.0, 20.0]));
    let dg_mm = datagrid(
        &tv,
        &ov,
        &DataGridOptions::new()
            .with_weights(w.clone())
            .with_categorical_columns(["grp"]),
    )
    .unwrap();
    assert_eq!(dg_mm.table.nrows(), 2);
    assert_eq!(dg_mm.table.f64_column("x").unwrap(), &[10.0, 20.0]);
    assert_eq!(dg_mm.table.bool_column("flag").unwrap(), &[false, false]);
    assert_eq!(dg_mm.table.i64_column("grp").unwrap(), &[10, 10]);
    let (codes, levels) = dg_mm.table.categorical_column("cat").unwrap();
    assert_eq!(levels[codes[0] as usize], "a");

    // Balanced: expands active observed levels (flag: 2 x cat: 2 ["a", "b"], excluding dead "c")
    let dg_bal = datagrid(
        &tv,
        &IndexMap::new(),
        &DataGridOptions::new()
            .with_mode(GridMode::Balanced)
            .with_weights(w.clone()),
    )
    .unwrap();
    assert_eq!(dg_bal.table.nrows(), 4);
    // Unspecified numeric x held at active weighted mean = (1+3+2+2)/4 = 2.0 (dead 999 excluded!)
    assert_close(
        dg_bal.table.f64_column("x").unwrap()[0],
        2.0,
        1e-14,
        1e-15,
        "balanced x mean",
    );

    // Counterfactual: Kronecker replication n_ret (5) * |grid| (2) = 10 rows with replicated weights
    let dg_cf = datagrid(
        &tv,
        &ov,
        &DataGridOptions::new()
            .with_mode(GridMode::Counterfactual)
            .with_weights(w),
    )
    .unwrap();
    assert_eq!(dg_cf.table.nrows(), 10);
    assert_eq!(dg_cf.weights.as_slice().unwrap().len(), 10);
    assert_eq!(dg_cf.weights.as_slice().unwrap()[4], 0.0);
    assert_eq!(dg_cf.weights.as_slice().unwrap()[9], 0.0);
}

#[test]
fn contrasts_all_kinds_and_domain_guards() {
    let table = make_ref_table();
    let tv = table.as_view();
    let logit = TestLogit::fit_formula("y_bin ~ treat * x", &tv, None, None);
    let opts = PostOptions::new();

    for kind in [
        ContrastKind::Difference,
        ContrastKind::Ratio,
        ContrastKind::RatioAvg,
        ContrastKind::LnRatio,
        ContrastKind::LnRatioAvg,
        ContrastKind::Lift,
        ContrastKind::LiftAvg,
        ContrastKind::OddsRatio,
        ContrastKind::OddsRatioAvg,
        ContrastKind::LnOddsRatio,
        ContrastKind::LnOddsRatioAvg,
        ContrastKind::custom(|p1, p0| Ok((p1 - p0) / (p1 + p0))),
    ] {
        let res = avg_comparisons(
            &logit,
            &tv,
            "treat",
            &VariableShift::Values(0.0, 1.0),
            &kind,
            &opts,
        )
        .unwrap();
        assert_eq!(res.len(), 1);
        assert!(res.rows[0].estimate.is_finite());
        assert!(res.rows[0].std_error.is_finite() && res.rows[0].std_error > 0.0);
    }

    // Domain refusals: OddsRatio outside (0, 1), Ratio with p0 == 0
    let ols = TestOls::fit_formula("y_lin ~ treat * x + I(x^2)", &tv, VcovKind::HC0, None);
    assert!(matches!(
        avg_comparisons(
            &ols,
            &tv,
            "treat",
            &VariableShift::Values(0.0, 1.0),
            &ContrastKind::OddsRatio,
            &opts
        ),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn resampling_and_posterior_adapters_plus_unconditional_scope_refusals() {
    let table = make_ref_table();
    let tv = table.as_view();
    let sample = Sample::new(&REF_ID, Some(&REF_CLUSTER)).unwrap();
    let rows = sample.rows();
    let logit = TestLogit::fit_formula("y_bin ~ treat * x", &tv, None, Some(rows.clone()));
    let p = logit.params.len();

    // Unconditional on None (synthetic datagrid) -> InvalidInput; on Frequency weights -> UnsupportedOperation
    assert!(matches!(
        avg_predictions_estimates(
            &logit,
            &tv,
            VarianceScope::Unconditional,
            None,
            &PostOptions::new()
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        avg_predictions_estimates(
            &logit,
            &tv,
            VarianceScope::Unconditional,
            Some(&rows),
            &PostOptions::new().with_weights(Weights::frequency(vec![1.0; 12]).unwrap())
        ),
        Err(SoError::UnsupportedOperation(_))
    ));

    // Paired ResamplingPlan (IidUnits with B=16 + jackknife LOO -> BCa succeeds)
    let plan = ResamplingPlan::iid(&rows, 16, 42).unwrap();
    let mut reps = Vec::with_capacity(16 * p);
    for b in 0..16 {
        let eps = 0.01 * ((b as f64) - 7.5);
        for (j, &param) in logit.params.iter().enumerate() {
            reps.push(param + eps * (1.0 + 0.1 * (j as f64)));
        }
    }
    let mut loo = Vec::with_capacity(12 * p);
    for u in 0..12 {
        let eps = 0.005 * ((u as f64) - 5.5);
        for &param in &logit.params {
            loo.push(param + eps);
        }
    }
    let joint = BootstrapJointEstimate::from_replicates(
        plan,
        logit.params.clone(),
        reps,
        Some(loo),
        Some(logit.param_names.clone()),
    )
    .unwrap();

    let boot_cond = avg_slopes_bootstrap(
        &logit,
        &joint,
        &tv,
        "x",
        SlopeKind::DyDx,
        VarianceScope::Conditional,
        None,
        &PostOptions::new(),
    )
    .unwrap();
    assert_eq!(boot_cond.len(), 1);
    let bca = boot_cond[0]
        .1
        .ci(BootstrapCiMethod::Bca, 0.95)
        .unwrap()
        .unwrap();
    assert!(bca.lower < bca.upper);

    let boot_uncond = avg_predictions_bootstrap(
        &logit,
        &joint,
        &tv,
        VarianceScope::Unconditional,
        Some(&rows),
        &PostOptions::new(),
    )
    .unwrap();
    assert_eq!(boot_uncond.len(), 1);
    assert!(boot_uncond[0].1.std_error() > 0.0);

    // Bayesian PosteriorDrawPlan adapter (2 chains x 20 draws)
    let post_plan = PosteriorDrawPlan::new(2, 20, 10, 1, Some(7), "test_nuts", 0).unwrap();
    let total = post_plan.total_draws();
    let mut draws = Vec::with_capacity(total * p);
    for d in 0..total {
        let shift = 0.02 * ((d as f64) - 19.5) / 20.0;
        for (j, &param) in logit.params.iter().enumerate() {
            draws.push(param + shift * ((j + 1) as f64));
        }
    }
    let post_sl = avg_slopes_posterior(
        &logit,
        &post_plan,
        &draws,
        &tv,
        "x",
        SlopeKind::DyDx,
        &PostOptions::new(),
    )
    .unwrap();
    assert_eq!(post_sl.len(), 1);
    let eti = post_sl[0]
        .1
        .credible_interval(PosteriorIntervalKind::EqualTailed, 0.95)
        .unwrap()
        .unwrap();
    assert!(eti.lower < eti.upper);

    let post_hyp =
        hypotheses_posterior(&logit.param_names, &post_plan, &draws, &["exp(x) - 1 = 0"]).unwrap();
    assert_eq!(post_hyp.len(), 1);
    assert!(post_hyp[0].1.mean().is_finite());
}

#[test]
fn chunked_unit_streaming_matches_full_vcov_and_non_single_index_fallback() {
    let table = make_ref_table();
    let tv = table.as_view();
    let logit = TestLogit::fit_formula("y_bin ~ treat * x", &tv, None, None);

    let full_p = predictions(&logit, &tv, &PostOptions::new().with_compute_vcov(true)).unwrap();
    let stream_p = predictions(&logit, &tv, &PostOptions::new().with_compute_vcov(false)).unwrap();
    assert!(full_p.vcov.is_some());
    assert!(stream_p.vcov.is_none());
    for i in 0..full_p.len() {
        assert_close(
            full_p.rows[i].estimate,
            stream_p.rows[i].estimate,
            1e-14,
            1e-15,
            "stream pred est",
        );
        assert_close(
            full_p.rows[i].std_error,
            stream_p.rows[i].std_error,
            1e-14,
            1e-15,
            "stream pred se",
        );
    }

    let full_s = slopes(
        &logit,
        &tv,
        "x",
        SlopeKind::EyEx,
        &PostOptions::new().with_compute_vcov(true),
    )
    .unwrap();
    let stream_s = slopes(
        &logit,
        &tv,
        "x",
        SlopeKind::EyEx,
        &PostOptions::new().with_compute_vcov(false),
    )
    .unwrap();
    for i in 0..full_s.len() {
        assert_close(
            full_s.rows[i].estimate,
            stream_s.rows[i].estimate,
            1e-14,
            1e-15,
            "stream slope est",
        );
        assert_close(
            full_s.rows[i].std_error,
            stream_s.rows[i].std_error,
            1e-14,
            1e-15,
            "stream slope se",
        );
    }

    // Custom non-SingleIndexPredictor implementing DifferentiablePredictor directly:
    // f(theta; x) = theta_0 * exp(theta_1 * x)
    struct CustomNonlinear {
        names: Vec<String>,
        params: Vec<f64>,
        vcov: Mat<f64>,
    }
    impl HypothesisTarget for CustomNonlinear {
        fn param_names(&self) -> &[String] {
            &self.names
        }
        fn params(&self) -> &[f64] {
            &self.params
        }
        fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
            Ok(self.vcov.as_ref())
        }
        fn vcov_kind(&self) -> VcovKind {
            VcovKind::HC0
        }
        fn weight_kind(&self) -> WeightKind {
            WeightKind::Uniform
        }
    }
    impl DifferentiablePredictor for CustomNonlinear {
        fn eval_predictions_and_grad(
            &self,
            newdata: &TableView<'_>,
            _scale: PredictScale,
            _missing: MissingPolicy,
            _offset_override: Option<&[f64]>,
            need_grad: bool,
        ) -> SoResult<PredictionEval> {
            let xs = newdata.f64_column("x")?;
            let n = xs.len();
            let (a, b) = (self.params[0], self.params[1]);
            let mut vals = Vec::with_capacity(n);
            let mut jac = need_grad.then(|| Mat::<f64>::zeros(n, 2));
            for (i, &xi) in xs.iter().enumerate() {
                let e = (b * xi).exp();
                vals.push(a * e);
                if let Some(j) = jac.as_mut() {
                    j[(i, 0)] = e;
                    j[(i, 1)] = a * xi * e;
                }
            }
            Ok(PredictionEval {
                values: vals,
                jacobian: jac,
                kept_rows: (0..n).collect(),
            })
        }
        fn eval_predictions_at_params(
            &self,
            theta: &[f64],
            newdata: &TableView<'_>,
            _scale: PredictScale,
            _missing: MissingPolicy,
            _offset_override: Option<&[f64]>,
        ) -> SoResult<(Vec<f64>, Vec<usize>)> {
            let xs = newdata.f64_column("x")?;
            let vals = xs
                .iter()
                .map(|&xi| theta[0] * (theta[1] * xi).exp())
                .collect();
            Ok((vals, (0..xs.len()).collect()))
        }
        fn eval_slopes_and_grad(
            &self,
            newdata: &TableView<'_>,
            _var_name: &str,
            _scale: PredictScale,
            _missing: MissingPolicy,
            _offset_override: Option<&[f64]>,
            need_grad: bool,
        ) -> SoResult<SlopeEval> {
            let xs = newdata.f64_column("x")?;
            let n = xs.len();
            let (a, b) = (self.params[0], self.params[1]);
            let mut preds = Vec::with_capacity(n);
            let mut slps = Vec::with_capacity(n);
            let mut pj = need_grad.then(|| Mat::<f64>::zeros(n, 2));
            let mut sj = need_grad.then(|| Mat::<f64>::zeros(n, 2));
            for (i, &xi) in xs.iter().enumerate() {
                let e = (b * xi).exp();
                preds.push(a * e);
                slps.push(a * b * e);
                if let (Some(p_m), Some(s_m)) = (pj.as_mut(), sj.as_mut()) {
                    p_m[(i, 0)] = e;
                    p_m[(i, 1)] = a * xi * e;
                    s_m[(i, 0)] = b * e;
                    s_m[(i, 1)] = a * (1.0 + b * xi) * e;
                }
            }
            Ok(SlopeEval {
                predictions: preds,
                slopes: slps,
                pred_jacobian: pj,
                slope_jacobian: sj,
                kept_rows: (0..n).collect(),
            })
        }
        fn eval_slopes_at_params(
            &self,
            theta: &[f64],
            newdata: &TableView<'_>,
            _var_name: &str,
            _scale: PredictScale,
            _missing: MissingPolicy,
            _offset_override: Option<&[f64]>,
        ) -> SoResult<(Vec<f64>, Vec<f64>, Vec<usize>)> {
            let xs = newdata.f64_column("x")?;
            let preds: Vec<f64> = xs
                .iter()
                .map(|&xi| theta[0] * (theta[1] * xi).exp())
                .collect();
            let slps: Vec<f64> = xs
                .iter()
                .map(|&xi| theta[0] * theta[1] * (theta[1] * xi).exp())
                .collect();
            Ok((preds, slps, (0..xs.len()).collect()))
        }
    }

    let nl = CustomNonlinear {
        names: vec!["a".to_owned(), "b".to_owned()],
        params: vec![2.0, 0.5],
        vcov: Mat::from_fn(2, 2, |i, j| if i == j { 0.04 } else { 0.01 }),
    };
    let nl_eydx = avg_slopes(&nl, &tv, "x", SlopeKind::EyDx, &PostOptions::new()).unwrap();
    // For a * exp(b * x), d ln(y) / dx = b = 0.5 identically with exact SE = sqrt(V_bb) = 0.2!
    assert_close(
        nl_eydx.rows[0].estimate,
        0.5,
        1e-14,
        1e-15,
        "CustomNonlinear EyDx est",
    );
    assert_close(
        nl_eydx.rows[0].std_error,
        0.2,
        1e-14,
        1e-15,
        "CustomNonlinear EyDx se",
    );
}

// ---------------------------------------------------------------------------
// 5. Phase C Round 1 Permanent CI Regression Tests (S1 - S4, M1)
// ---------------------------------------------------------------------------

#[test]
fn regression_s1_scale_relative_psd_and_variance_roundoff_guards() {
    let mut t = Table::new();
    t.insert("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0]))
        .unwrap();
    let tv = t.as_view();

    // Counterexample A1: small-scale asymmetric & indefinite VCOV MUST be rejected
    let mut small_asym = Mat::<f64>::zeros(2, 2);
    small_asym[(0, 0)] = -5e-13;
    small_asym[(0, 1)] = 1e-9;
    small_asym[(1, 0)] = -1e-9;
    small_asym[(1, 1)] = 1e-14;
    let m_asym = TestOls {
        param_names: vec!["(Intercept)".to_owned(), "x".to_owned()],
        params: vec![1.0, 2.0],
        vcov: small_asym,
        vcov_kind: VcovKind::HC0,
        weight_kind: WeightKind::Uniform,
        df_resid: 2.0,
        full_rank: true,
        encoding: None,
        stage_id: StageIdentity::new(),
        rows: None,
        param_infl: None,
    };
    assert!(matches!(
        predictions(&m_asym, &tv, &PostOptions::new()),
        Err(SoError::InvalidInput(_))
    ));

    // Counterexample A2: small-scale symmetric indefinite VCOV with positive diagonals MUST be rejected
    let mut small_indef = Mat::<f64>::zeros(2, 2);
    small_indef[(0, 0)] = 1e-14;
    small_indef[(0, 1)] = 2e-14;
    small_indef[(1, 0)] = 2e-14;
    small_indef[(1, 1)] = 1e-14;
    let m_indef = TestOls {
        vcov: small_indef,
        stage_id: StageIdentity::new(),
        ..m_asym
    };
    assert!(matches!(
        predictions(&m_indef, &tv, &PostOptions::new()),
        Err(SoError::InvalidInput(_))
    ));

    // Counterexample B: valid rank-1 PSD CR0 covariance at large scale (||V|| ~ 1e20) evaluated
    // along an exact nullspace gradient j must NOT falsely fail due to unscaled -1e-12 roundoff!
    let u = [1.0e10_f64, -1.0e10_f64];
    let mut big_psd = Mat::<f64>::zeros(2, 2);
    for i in 0..2 {
        for j in 0..2 {
            big_psd[(i, j)] = u[i] * u[j];
        }
    }
    let m_big = TestOls {
        param_names: vec!["(Intercept)".to_owned(), "x".to_owned()],
        params: vec![1.0e10, 2.0e10],
        vcov: big_psd,
        vcov_kind: VcovKind::Clustered {
            groups: 2,
            small_sample_correction: false,
        },
        weight_kind: WeightKind::Uniform,
        df_resid: 2.0,
        full_rank: true,
        encoding: None,
        stage_id: StageIdentity::new(),
        rows: None,
        param_infl: None,
    };
    // Row x = 1.0 has gradient j = [1.0, 1.0] which is orthogonal to u = [1e10, -1e10] -> exact var = 0!
    let mut t_null = Table::new();
    t_null
        .insert("x", OwnedColumn::F64(vec![1.0, 2.0]))
        .unwrap();
    let p_big = predictions(&m_big, &t_null.as_view(), &PostOptions::new()).unwrap();
    assert_close(
        p_big.rows[0].std_error,
        0.0,
        1e-12,
        1e-6,
        "S1 nullspace SE == 0",
    );
    assert!(p_big.rows[1].std_error > 1e9);

    // Extreme scale VCOV (~1e260 and ~1e-260) passes power-of-two equilibrated PSD validation cleanly
    for &scale in &[1e-130_f64, 1e130_f64] {
        let s2 = scale * scale;
        let mut v_ext = Mat::<f64>::zeros(2, 2);
        v_ext[(0, 0)] = s2;
        v_ext[(1, 1)] = 2.0 * s2;
        let m_ext = TestOls {
            param_names: vec!["(Intercept)".to_owned(), "x".to_owned()],
            params: vec![1.0, 2.0],
            vcov: v_ext,
            vcov_kind: VcovKind::HC0,
            weight_kind: WeightKind::Uniform,
            df_resid: 2.0,
            full_rank: true,
            encoding: None,
            stage_id: StageIdentity::new(),
            rows: None,
            param_infl: None,
        };
        let res = avg_slopes(&m_ext, &tv, "x", SlopeKind::DyDx, &PostOptions::new()).unwrap();
        assert_close(
            res.rows[0].std_error,
            2.0_f64.sqrt() * scale,
            1e-12,
            0.0,
            "S1 extreme scale SE",
        );
    }

    // M1: extreme-scale joint Wald statistic in hypotheses() succeeds cleanly without false roundoff failure
    let mut v_huge = Mat::<f64>::zeros(2, 2);
    v_huge[(0, 0)] = 1e-20;
    v_huge[(1, 1)] = 1e-20;
    let m_m1 = TestOls {
        param_names: vec!["(Intercept)".to_owned(), "x".to_owned()],
        params: vec![1.0, 2.0],
        vcov: v_huge,
        vcov_kind: VcovKind::HC0,
        weight_kind: WeightKind::Uniform,
        df_resid: 10.0,
        full_rank: true,
        encoding: None,
        stage_id: StageIdentity::new(),
        rows: None,
        param_infl: None,
    };
    let h_m1 = hypotheses(&m_m1, &["b1 = 1", "b2 = 2"], &HypothesisOptions::new()).unwrap();
    assert_eq!(h_m1.joint.statistic, 0.0);
    assert_eq!(h_m1.joint.p_value, 1.0);
}

#[test]
fn regression_s2_comparisons_missing_categorical_omit_and_shift_alignment() {
    // 1. Missing categorical (code == -1) under default MissingPolicy::Raise MUST fail!
    let mut t_fit = Table::new();
    t_fit
        .insert(
            "cat",
            OwnedColumn::from_strings(&["a", "b", "a", "b", "a", "b"]),
        )
        .unwrap();
    t_fit
        .insert("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .unwrap();
    t_fit
        .insert("y", OwnedColumn::F64(vec![1.0, 3.5, 3.1, 5.4, 5.0, 7.6]))
        .unwrap();
    let ols_cat = TestOls::fit_formula("y ~ x + cat", &t_fit.as_view(), VcovKind::HC0, None);

    let mut t_miss_cat = Table::new();
    t_miss_cat
        .insert(
            "cat",
            OwnedColumn::Categorical {
                codes: vec![-1, 0, 1, 0],
                levels: vec!["a".to_owned(), "b".to_owned()],
            },
        )
        .unwrap();
    t_miss_cat
        .insert("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0]))
        .unwrap();
    assert!(matches!(
        avg_comparisons(
            &ols_cat,
            &t_miss_cat.as_view(),
            "cat",
            &VariableShift::FactorReference,
            &ContrastKind::Difference,
            &PostOptions::new(),
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
    // Under Omit, missing row 0 MUST be dropped (n_obs = 3, NOT resurrected to 4)!
    let cmp_cat_omit = comparisons(
        &ols_cat,
        &t_miss_cat.as_view(),
        "cat",
        &VariableShift::FactorReference,
        &ContrastKind::Difference,
        &PostOptions::new().with_missing(MissingPolicy::Omit),
    )
    .unwrap();
    assert_eq!(cmp_cat_omit.n_obs, 3);
    assert_eq!(
        cmp_cat_omit
            .rows
            .iter()
            .map(|r| r.row_id)
            .collect::<Vec<_>>(),
        vec![Some(1), Some(2), Some(3)]
    );

    // 2. Numeric missing row in `treat` MUST NOT be resurrected by VariableShift::Values!
    let ref_tbl = make_ref_table();
    let ols_ref =
        TestOls::fit_formula("y_lin ~ treat + x", &ref_tbl.as_view(), VcovKind::HC0, None);
    let mut t_miss_num = Table::new();
    t_miss_num
        .insert("treat", OwnedColumn::F64(vec![f64::NAN, 0.0, 1.0, 0.0]))
        .unwrap();
    t_miss_num
        .insert("x", OwnedColumn::F64(vec![2.0, 1.0, 2.0, 3.0]))
        .unwrap();
    let cmp_vals = avg_comparisons(
        &ols_ref,
        &t_miss_num.as_view(),
        "treat",
        &VariableShift::Values(0.0, 1.0),
        &ContrastKind::Difference,
        &PostOptions::new().with_missing(MissingPolicy::Omit),
    )
    .unwrap();
    assert_eq!(cmp_vals.n_obs, 3);

    // 3. MinMax & Sd MUST exclude rows dropped by NaN in ANOTHER predictor `z`!
    let mut t_xz_fit = Table::new();
    t_xz_fit
        .insert("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0]))
        .unwrap();
    t_xz_fit
        .insert("z", OwnedColumn::F64(vec![0.0, 1.0, 0.0, 1.0, 0.5]))
        .unwrap();
    t_xz_fit
        .insert("y", OwnedColumn::F64(vec![2.0, 5.0, 6.0, 9.0, 10.5]))
        .unwrap(); // exact y = 2*x + 1*z
    let ols_xz = TestOls::fit_formula("y ~ x + z", &t_xz_fit.as_view(), VcovKind::HC0, None);

    let mut t_outlier_nan = Table::new();
    t_outlier_nan
        .insert("x", OwnedColumn::F64(vec![1000.0, 1.0, 2.0, 3.0, 4.0]))
        .unwrap();
    t_outlier_nan
        .insert("z", OwnedColumn::F64(vec![f64::NAN, 0.0, 0.0, 0.0, 0.0]))
        .unwrap();
    let cmp_mm = avg_comparisons(
        &ols_xz,
        &t_outlier_nan.as_view(),
        "x",
        &VariableShift::MinMax,
        &ContrastKind::Difference,
        &PostOptions::new().with_missing(MissingPolicy::Omit),
    )
    .unwrap();
    // Retained x = [1, 2, 3, 4], so MinMax shift = 4 - 1 = 3, beta_x = 2 => comparison == 6.0 (NOT 1998.0!)
    assert_eq!(cmp_mm.n_obs, 4);
    assert_close(
        cmp_mm.rows[0].estimate,
        6.0,
        1e-12,
        1e-12,
        "S2 MinMax after z-NaN omit",
    );
}

#[test]
fn regression_s3_unit_level_omit_offset_weights_row_id_and_n_active() {
    let ref_tbl = make_ref_table();
    let ols = TestOls::fit_formula("y_lin ~ treat + x", &ref_tbl.as_view(), VcovKind::HC0, None);

    let mut t = Table::new();
    t.insert("treat", OwnedColumn::F64(vec![0.0, 1.0, 0.0, 1.0]))
        .unwrap();
    t.insert("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0]))
        .unwrap();
    let tv = t.as_view();

    // Unit predictions & slopes with NaN in offset[0] and dead zero weight at row 3 under Omit!
    let opts = PostOptions::new()
        .with_missing(MissingPolicy::Omit)
        .with_offset(vec![f64::NAN, 0.5, 0.0, 1.0])
        .with_weights(Weights::analytic(vec![1.0, 1.0, 2.0, 0.0]).unwrap());

    let p_res = predictions(&ols, &tv, &opts).unwrap();
    assert_eq!(p_res.n_obs, 3);
    assert_eq!(p_res.n_active, 2); // row 3 has w == 0.0!
    assert_eq!(
        p_res.rows.iter().map(|r| r.row_id).collect::<Vec<_>>(),
        vec![Some(1), Some(2), Some(3)]
    );

    let s_res = slopes(&ols, &tv, "x", SlopeKind::DyDx, &opts).unwrap();
    assert_eq!(s_res.n_obs, 3);
    assert_eq!(s_res.n_active, 2);
    assert_eq!(
        s_res.rows.iter().map(|r| r.row_id).collect::<Vec<_>>(),
        vec![Some(1), Some(2), Some(3)]
    );

    // Comparisons with NaN in weights[0] and w[3] = 0.0 reports original row_ids [1, 2, 3] and n_active = 2
    let opts_w = PostOptions::new()
        .with_missing(MissingPolicy::Omit)
        .with_weights(Weights::Analytic(vec![f64::NAN, 1.0, 2.0, 0.0]));
    let c_res = comparisons(
        &ols,
        &tv,
        "treat",
        &VariableShift::Values(0.0, 1.0),
        &ContrastKind::Difference,
        &opts_w,
    )
    .unwrap();
    assert_eq!(c_res.n_obs, 3);
    assert_eq!(c_res.n_active, 2);
    assert_eq!(
        c_res.rows.iter().map(|r| r.row_id).collect::<Vec<_>>(),
        vec![Some(1), Some(2), Some(3)]
    );
}

#[test]
fn regression_s4_datagrid_for_model_isolation_and_override_validation() {
    let ref_tbl = make_ref_table();
    let ols = TestOls::fit_formula("y_lin ~ treat + x", &ref_tbl.as_view(), VcovKind::HC0, None);

    // Counterexample A: holdout table has y_lin = [NaN; 12] -> datagrid_for_model MUST succeed!
    let mut holdout = make_ref_table();
    holdout
        .insert("y_lin", OwnedColumn::F64(vec![f64::NAN; 12]))
        .unwrap();
    // Counterexample B: holdout also has unused 5-level categorical `state` -> Balanced MUST NOT explode!
    holdout
        .insert(
            "state",
            OwnedColumn::from_strings(&[
                "s1", "s2", "s3", "s4", "s5", "s1", "s2", "s3", "s4", "s5", "s1", "s2",
            ]),
        )
        .unwrap();
    let mut ov = IndexMap::new();
    ov.insert("treat".to_owned(), GridValue::F64(vec![0.0, 1.0]));

    let dg_mm = datagrid_for_model(&ols, &holdout.as_view(), &ov, &DataGridOptions::new()).unwrap();
    assert_eq!(dg_mm.table.nrows(), 2);
    assert!(!dg_mm.table.contains_column("y_lin"));
    assert!(!dg_mm.table.contains_column("state"));

    let dg_bal = datagrid_for_model(
        &ols,
        &holdout.as_view(),
        &ov,
        &DataGridOptions::new().with_mode(GridMode::Balanced),
    )
    .unwrap();
    assert_eq!(dg_bal.table.nrows(), 2); // NOT 2 * 5 = 10!

    // Incompatible override dtypes & unseen categorical levels MUST be rejected
    let mut bad_cat_on_num = IndexMap::new();
    bad_cat_on_num.insert(
        "x".to_owned(),
        GridValue::Categorical(vec!["hi".to_owned()]),
    );
    assert!(matches!(
        datagrid(&ref_tbl.as_view(), &bad_cat_on_num, &DataGridOptions::new()),
        Err(SoError::InvalidInput(_))
    ));

    let mut bad_i64_precision = IndexMap::new();
    bad_i64_precision.insert("x".to_owned(), GridValue::I64(vec![(1_i64 << 53) + 1]));
    assert!(matches!(
        datagrid(
            &ref_tbl.as_view(),
            &bad_i64_precision,
            &DataGridOptions::new()
        ),
        Err(SoError::InvalidInput(_))
    ));

    let mut t_cat = Table::new();
    t_cat
        .insert("reg", OwnedColumn::from_strings(&["a", "b", "a", "b"]))
        .unwrap();
    t_cat
        .insert("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0]))
        .unwrap();
    t_cat
        .insert("y", OwnedColumn::F64(vec![1.0, 3.0, 2.0, 5.0]))
        .unwrap();
    let ols_cat = TestOls::fit_formula("y ~ x + reg", &t_cat.as_view(), VcovKind::HC0, None);

    let mut bad_f64_on_cat = IndexMap::new();
    bad_f64_on_cat.insert("reg".to_owned(), GridValue::F64(vec![1.0]));
    assert!(matches!(
        datagrid_for_model(
            &ols_cat,
            &t_cat.as_view(),
            &bad_f64_on_cat,
            &DataGridOptions::new()
        ),
        Err(SoError::InvalidInput(_))
    ));

    let mut unseen_lvl = IndexMap::new();
    unseen_lvl.insert(
        "reg".to_owned(),
        GridValue::Categorical(vec!["z_unseen".to_owned()]),
    );
    assert!(matches!(
        datagrid_for_model(
            &ols_cat,
            &t_cat.as_view(),
            &unseen_lvl,
            &DataGridOptions::new()
        ),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn single_pass_avg_predictions_and_slopes_omit_by_weights_parity() {
    // Verify single-pass `avg_predictions`, `avg_slopes` (all 4 SlopeKinds), and
    // `avg_comparisons` (`Difference`) match direct unit-level weighted averages and exact
    // delta-method SEs under MissingPolicy::Omit + `by` + analytic weights with dead rows
    // (`w_i == 0`), plus verify default `DifferentiablePredictor` builder fallback.
    let mut t_fit = Table::new();
    let x_fit = vec![0.8, 1.4, 2.1, 2.7, 3.2, 3.9, 4.5, 5.1, 1.1, 2.4, 3.6, 4.8];
    let z_fit = vec![
        -0.5, 0.2, 1.0, -0.3, 0.7, -1.1, 0.4, 0.9, -0.8, 0.6, -0.2, 1.3,
    ];
    let y_fit: Vec<f64> = x_fit
        .iter()
        .zip(z_fit.iter())
        .map(|(&xi, &zi)| 1.5 + 0.8 * xi + 0.15 * xi * xi - 0.4 * zi)
        .collect();
    let g_fit =
        OwnedColumn::from_strings(&["a", "a", "a", "a", "b", "b", "b", "b", "a", "b", "a", "b"]);
    t_fit.insert("y", OwnedColumn::F64(y_fit)).unwrap();
    t_fit.insert("x", OwnedColumn::F64(x_fit)).unwrap();
    t_fit.insert("z", OwnedColumn::F64(z_fit)).unwrap();
    t_fit.insert("g", g_fit).unwrap();

    let ols = TestOls::fit_formula(
        "y ~ x + I(x^2) + z + g",
        &t_fit.as_view(),
        VcovKind::HC0,
        None,
    );

    // Evaluation table with NaN in predictor, NaN in `by`, dead row (w=0) with x=0 (valid for
    // EyEx/DyEx because dead rows are excluded!), and unequal analytic weights.
    let mut t_eval = Table::new();
    t_eval
        .insert(
            "x",
            OwnedColumn::F64(vec![1.0, f64::NAN, 0.0, 2.5, 3.0, 4.0, 1.5, 2.0]),
        )
        .unwrap();
    t_eval
        .insert(
            "z",
            OwnedColumn::F64(vec![0.2, 0.3, -0.1, 0.5, -0.4, 0.1, 0.8, -0.2]),
        )
        .unwrap();
    t_eval
        .insert(
            "g",
            OwnedColumn::Categorical {
                codes: vec![0, 0, 1, 1, 0, 1, -1, 0],
                levels: vec!["a".to_owned(), "b".to_owned()],
            },
        )
        .unwrap();
    let weights = Weights::analytic(vec![2.0, 1.0, 0.0, 3.0, 1.5, 2.5, 1.0, 0.5]).unwrap();
    let opts = PostOptions::new()
        .with_missing(MissingPolicy::Omit)
        .with_weights(weights)
        .with_by(["g"]);

    // 1. avg_predictions single-pass vs unit predictions weighted manual reference
    let avg_p = avg_predictions(&ols, &t_eval.as_view(), &opts).unwrap();
    assert_eq!(avg_p.n_obs, 6); // rows 0, 2, 3, 4, 5, 7 retained (rows 1 and 6 omitted)
    assert_eq!(avg_p.n_active, 5); // row 2 has w == 0 -> excluded
    assert_eq!(avg_p.row_names, vec!["prediction[g=a]", "prediction[g=b]"]);

    let unit_p = predictions(
        &ols,
        &t_eval.as_view(),
        &PostOptions::new()
            .with_missing(MissingPolicy::Omit)
            .with_compute_vcov(true),
    )
    .unwrap();
    let v_unit = unit_p.vcov.as_ref().unwrap();
    // Active rows in group "a": raw rows 0 (w=2.0), 4 (w=1.5), 7 (w=0.5) -> local indices 0, 3, 5
    // Active rows in group "b": raw rows 3 (w=3.0), 5 (w=2.5) -> local indices 2, 4
    let grp_a_idx = [0usize, 3, 5];
    let grp_a_w = [2.0 / 4.0, 1.5 / 4.0, 0.5 / 4.0];
    let grp_b_idx = [2usize, 4];
    let grp_b_w = [3.0 / 5.5, 2.5 / 5.5];
    for (g_i, (idxs, ws)) in [
        (grp_a_idx.as_slice(), grp_a_w.as_slice()),
        (grp_b_idx.as_slice(), grp_b_w.as_slice()),
    ]
    .iter()
    .enumerate()
    {
        let est_ref: f64 = idxs
            .iter()
            .zip(ws.iter())
            .map(|(&i, &w)| w * unit_p.estimates[i])
            .sum();
        let mut var_ref = 0.0;
        for (&i, &wi) in idxs.iter().zip(ws.iter()) {
            for (&j, &wj) in idxs.iter().zip(ws.iter()) {
                var_ref += wi * wj * v_unit[(i, j)];
            }
        }
        assert_close(avg_p.estimates[g_i], est_ref, 1e-13, 1e-13, "avg_p est");
        assert_close(
            avg_p.rows[g_i].std_error,
            var_ref.sqrt(),
            1e-13,
            1e-13,
            "avg_p se",
        );
    }

    // 2. avg_slopes single-pass across all 4 SlopeKinds (dead row 2 has x=0.0, must NOT error!)
    for kind in [
        SlopeKind::DyDx,
        SlopeKind::DyEx,
        SlopeKind::EyDx,
        SlopeKind::EyEx,
    ] {
        let avg_s = avg_slopes(&ols, &t_eval.as_view(), "x", kind, &opts).unwrap();
        assert_eq!(avg_s.n_obs, 6);
        assert_eq!(avg_s.n_active, 5);
        // Verify exact match against direct two-step eval_grouped_avg_slopes_and_grad
        let (direct, _, _) = ols
            .eval_grouped_avg_slopes_and_grad(
                &t_eval.as_view(),
                "x",
                kind,
                PredictScale::Response,
                MissingPolicy::Omit,
                None,
                &[
                    (grp_a_idx.as_slice(), grp_a_w.as_slice()),
                    (grp_b_idx.as_slice(), grp_b_w.as_slice()),
                ],
            )
            .unwrap();
        for g_i in 0..2 {
            assert_close(
                avg_s.estimates[g_i],
                direct[g_i].value,
                1e-14,
                1e-14,
                "single-pass avg_slopes est",
            );
            let se_direct =
                delta_se_from_grad(&direct[g_i].grad, ols.vcov().unwrap(), "direct").unwrap();
            assert_close(
                avg_s.rows[g_i].std_error,
                se_direct,
                1e-14,
                1e-14,
                "single-pass avg_slopes se",
            );
        }
    }

    // 3. avg_comparisons Difference single-pass matches unit comparisons weighted manual reference
    let avg_c = avg_comparisons(
        &ols,
        &t_eval.as_view(),
        "x",
        &VariableShift::Unit,
        &ContrastKind::Difference,
        &opts,
    )
    .unwrap();
    let unit_c = comparisons(
        &ols,
        &t_eval.as_view(),
        "x",
        &VariableShift::Unit,
        &ContrastKind::Difference,
        &PostOptions::new()
            .with_missing(MissingPolicy::Omit)
            .with_compute_vcov(true),
    )
    .unwrap();
    let vc_unit = unit_c.vcov.as_ref().unwrap();
    for (g_i, (idxs, ws)) in [
        (grp_a_idx.as_slice(), grp_a_w.as_slice()),
        (grp_b_idx.as_slice(), grp_b_w.as_slice()),
    ]
    .iter()
    .enumerate()
    {
        let est_ref: f64 = idxs
            .iter()
            .zip(ws.iter())
            .map(|(&i, &w)| w * unit_c.estimates[i])
            .sum();
        let mut var_ref = 0.0;
        for (&i, &wi) in idxs.iter().zip(ws.iter()) {
            for (&j, &wj) in idxs.iter().zip(ws.iter()) {
                var_ref += wi * wj * vc_unit[(i, j)];
            }
        }
        assert_close(avg_c.estimates[g_i], est_ref, 1e-13, 1e-13, "avg_c est");
        assert_close(
            avg_c.rows[g_i].std_error,
            var_ref.sqrt(),
            1e-13,
            1e-13,
            "avg_c se",
        );
    }
}

#[test]
fn regression_s1_sunab_counterfactual_row_drop_and_group_bounds_never_panic() {
    // Reproducer for Phase C S1: `sunab(cohort, period)` filters `period >= g_max`, so shifting
    // `period` by `+1` reduces `kept1.len() < n_base`. `avg_comparisons` across Difference,
    // RatioAvg, and Ratio MUST return `SoError::InvalidInput` cleanly without panicking.
    let mut t_sa = Table::new();
    t_sa.insert(
        "y",
        OwnedColumn::F64(vec![
            1.0, 1.2, 2.5, 3.1, 0.9, 1.1, 1.3, 2.8, 1.0, 1.1, 1.2, 3.5,
        ]),
    )
    .unwrap();
    t_sa.insert(
        "cohort",
        OwnedColumn::I64(vec![2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]),
    )
    .unwrap();
    t_sa.insert(
        "period",
        OwnedColumn::I64(vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]),
    )
    .unwrap();
    t_sa.insert(
        "x",
        OwnedColumn::F64(vec![
            0.5, 0.8, 1.1, 1.4, 0.4, 0.7, 1.0, 1.3, 0.6, 0.9, 1.2, 1.5,
        ]),
    )
    .unwrap();
    let ols_sa = TestOls::fit_formula(
        "y ~ sunab(cohort, period) + x",
        &t_sa.as_view(),
        VcovKind::HC0,
        None,
    );

    for contrast in [
        ContrastKind::Difference,
        ContrastKind::RatioAvg,
        ContrastKind::Ratio,
    ] {
        let err = avg_comparisons(
            &ols_sa,
            &t_sa.as_view(),
            "period",
            &VariableShift::Step(1.0),
            &contrast,
            &PostOptions::new(),
        )
        .unwrap_err();
        assert!(
            matches!(err, SoError::InvalidInput(ref msg) if msg.contains("counterfactual shift altered retained row set")),
            "expected InvalidInput on sunab shift row drop for {contrast}, got {err:?}"
        );
    }

    // Defense-in-depth: direct out-of-bounds group indices or mismatched index/weight lengths
    // return `SoError` cleanly (never panic) on both SingleIndexPredictor and default impl paths.
    let oob_idx = [0usize, 99];
    let w2 = [0.5_f64, 0.5];
    let w1 = [1.0_f64];
    assert!(matches!(
        ols_sa.eval_grouped_weighted_predictions_and_grad(
            &t_sa.as_view(),
            PredictScale::Response,
            MissingPolicy::Raise,
            None,
            &[(&oob_idx, &w2)],
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        ols_sa.eval_grouped_weighted_predictions_and_grad(
            &t_sa.as_view(),
            PredictScale::Response,
            MissingPolicy::Raise,
            None,
            &[(&oob_idx, &w1)],
        ),
        Err(SoError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        ols_sa.eval_grouped_avg_slopes_and_grad(
            &t_sa.as_view(),
            "x",
            SlopeKind::DyDx,
            PredictScale::Response,
            MissingPolicy::Raise,
            None,
            &[(&oob_idx, &w2)],
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        ols_sa.eval_grouped_avg_slopes_and_grad(
            &t_sa.as_view(),
            "x",
            SlopeKind::DyDx,
            PredictScale::Response,
            MissingPolicy::Raise,
            None,
            &[(&oob_idx, &w1)],
        ),
        Err(SoError::DimensionMismatch { .. })
    ));
}
