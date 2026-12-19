//! Phase 3A adversarial equivalence & multi-query reuse suite (Fixtures F1–F6).
//!
//! Verifies:
//! - F1: All 4 OLS factorization branches (`InterceptOnly`, `BinaryTreatment` with non-dyadic
//!   arm sizes `n0=3, n1=5`, `Cholesky`, `Qr` ill-conditioned Vandermonde) 0-ULP bit-exact
//!   parity between `OlsStage::estimate_coef` / `estimate_contrast` and `OlsModel::estimate`,
//!   plus batch `infer_contrasts` / `infer_coefs` parity.
//! - F2: Sub-ULP shifted offset (`2^40`) two-part center recovery, `"two-part center"`
//!   diagnostic emission, and `total_scalar_err > 1e-3 * SE` refusal.
//! - F3: Single-cluster CR0 lattice (`c1=[0,1,1]`, `c2=[0,1,0]`, `c1-c2=[0,0,1]`):
//!   conservative post-hoc subtraction vs exact direct `estimate_contrast` / `infer_contrasts`,
//!   plus commutative `Explanation::leaves` deduplication across operand orders & Stage-2 pullbacks.
//! - F4: Exact `Degenerate` cancellation (paired within-cluster zero CR0 norm & zero contrast `c=0`).
//! - F5: Extreme exponent scales (`|r_i| = 1e-200` valid nonzero SE without false `Degenerate`;
//!   true subnormal product underflow -> `NumericalInstability` identically across both regimes).
//! - F6: `LogitStage` multiscale multi-contrast Fisher-sandwich oracle parity, cross-model
//!   composition with `OlsStage` & `mean_estimate`, and direction-wise CR0 restrictions.

use statoxide::core::SoError;
use statoxide::linalg::{LuSolver, Mat, MatRef};
use statoxide::prelude::*;

fn assert_inf_0ulp_eq(actual: &Inference, expected: &Inference, ctx: &str) {
    assert_eq!(actual.status, expected.status, "{ctx}: status mismatch");
    assert_eq!(
        actual.estimate.to_bits(),
        expected.estimate.to_bits(),
        "{ctx}: estimate bits differ ({} vs {})",
        actual.estimate,
        expected.estimate
    );
    assert_eq!(
        actual.std_error.map(f64::to_bits),
        expected.std_error.map(f64::to_bits),
        "{ctx}: std_error bits differ ({:?} vs {:?})",
        actual.std_error,
        expected.std_error
    );
    assert_eq!(
        actual.statistic.map(f64::to_bits),
        expected.statistic.map(f64::to_bits),
        "{ctx}: statistic bits differ ({:?} vs {:?})",
        actual.statistic,
        expected.statistic
    );
    assert_eq!(
        actual.p_value.map(f64::to_bits),
        expected.p_value.map(f64::to_bits),
        "{ctx}: p_value bits differ"
    );
    assert_eq!(
        actual
            .conf_int
            .as_ref()
            .map(|c| (c.lower.to_bits(), c.upper.to_bits())),
        expected
            .conf_int
            .as_ref()
            .map(|c| (c.lower.to_bits(), c.upper.to_bits())),
        "{ctx}: conf_int bits differ"
    );
}

fn assert_inf_close(actual: &Inference, expected: &Inference, rtol: f64, ctx: &str) {
    assert_eq!(actual.status, expected.status, "{ctx}: status mismatch");
    assert_eq!(
        actual.estimate.to_bits(),
        expected.estimate.to_bits(),
        "{ctx}: estimate center must match bit-for-bit ({} vs {})",
        actual.estimate,
        expected.estimate
    );
    assert_eq!(
        actual.std_error.is_some(),
        expected.std_error.is_some(),
        "{ctx}: SE presence mismatch ({:?} vs {:?})",
        actual.std_error,
        expected.std_error
    );
    if let (Some(a), Some(e)) = (actual.std_error, expected.std_error) {
        if e == 0.0 {
            assert_eq!(a, 0.0, "{ctx}: expected exact 0.0 SE, got {a:e}");
        } else {
            let rel = (a - e).abs() / e.abs();
            assert!(
                rel <= rtol,
                "{ctx}: SE rel_err {rel:e} > {rtol:e} (actual={a:e}, expected={e:e})"
            );
        }
    }
    assert_eq!(
        actual.diagnostics.len(),
        expected.diagnostics.len(),
        "{ctx}: diagnostics count mismatch ({:?} vs {:?})",
        actual.diagnostics,
        expected.diagnostics
    );
    for (ad, ed) in actual.diagnostics.iter().zip(expected.diagnostics.iter()) {
        let a_prefix = ad.split('=').next().unwrap_or(ad);
        let e_prefix = ed.split('=').next().unwrap_or(ed);
        assert_eq!(
            a_prefix, e_prefix,
            "{ctx}: diagnostic category mismatch ({ad:?} vs {ed:?})"
        );
    }
}

#[test]
fn f1_all_four_ols_branches_0ulp_and_batch_parity() {
    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);

    // Branch 1: InterceptOnly (non-dyadic n = 7, 3 clusters).
    {
        let ids: Vec<i64> = (1..=7).collect();
        let cl = [0, 0, 1, 1, 2, 2, 2];
        let s = Sample::new(&ids, Some(&cl)).unwrap();
        let x = Mat::from_fn(7, 1, |_, _| 1.0);
        let y = [7.0, 2.0, 9.0, 1.0, 5.0, 11.0, 4.0];
        let stage = OlsModel::fit_stage(&s.rows(), x.as_ref(), &y, "int7").unwrap();
        let base = OlsModel::estimate(&s.rows(), x.as_ref(), &y, 0).unwrap();
        let e_coef = stage.estimate_coef(0).unwrap();
        let e_con = stage.estimate_contrast(&[1.0]).unwrap();
        let b_h = stage.infer_coefs(&hc0).unwrap();
        let b_c = stage.infer_coefs(&cr0).unwrap();
        assert_inf_0ulp_eq(
            &e_coef.infer(&hc0).unwrap(),
            &base.infer(&hc0).unwrap(),
            "int7 coef hc0",
        );
        assert_inf_0ulp_eq(
            &e_coef.infer(&cr0).unwrap(),
            &base.infer(&cr0).unwrap(),
            "int7 coef cr0",
        );
        assert_inf_0ulp_eq(
            &e_con.infer(&hc0).unwrap(),
            &base.infer(&hc0).unwrap(),
            "int7 con hc0",
        );
        assert_inf_0ulp_eq(
            &e_con.infer(&cr0).unwrap(),
            &base.infer(&cr0).unwrap(),
            "int7 con cr0",
        );
        assert_inf_close(&b_h[0], &base.infer(&hc0).unwrap(), 1e-13, "int7 batch hc0");
        assert_inf_close(&b_c[0], &base.infer(&cr0).unwrap(), 1e-13, "int7 batch cr0");
    }

    // Branch 2: BinaryTreatment (non-dyadic n0 = 3, n1 = 5 across 4 clusters).
    {
        let ids: Vec<i64> = (10..18).collect();
        let cl = [0, 0, 1, 1, 2, 2, 3, 3];
        let s = Sample::new(&ids, Some(&cl)).unwrap();
        let t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0];
        let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { t[i] });
        let y = [7.0, 13.0, 2.0, 9.0, 5.0, 11.0, 4.0, 16.0];
        let stage = OlsModel::fit_stage(&s.rows(), x.as_ref(), &y, "bin35").unwrap();
        let contrasts = Mat::from_fn(2, 4, |j, k| match k {
            0 => {
                if j == 0 {
                    1.0
                } else {
                    0.0
                }
            }
            1 => {
                if j == 1 {
                    1.0
                } else {
                    0.0
                }
            }
            2 => 1.0,
            _ => {
                if j == 0 {
                    2.0
                } else {
                    -3.0
                }
            }
        });
        let b_h = stage.infer_contrasts(contrasts.as_ref(), &hc0).unwrap();
        let b_c = stage.infer_contrasts(contrasts.as_ref(), &cr0).unwrap();
        for j in 0..2 {
            let base = OlsModel::estimate(&s.rows(), x.as_ref(), &y, j).unwrap();
            let e_coef = stage.estimate_coef(j).unwrap();
            assert_inf_0ulp_eq(
                &e_coef.infer(&hc0).unwrap(),
                &base.infer(&hc0).unwrap(),
                "bin35 hc0",
            );
            assert_inf_0ulp_eq(
                &e_coef.infer(&cr0).unwrap(),
                &base.infer(&cr0).unwrap(),
                "bin35 cr0",
            );
        }
        for k in 0..4 {
            let c = [contrasts[(0, k)], contrasts[(1, k)]];
            let ec = stage.estimate_contrast(&c).unwrap();
            assert_inf_close(&b_h[k], &ec.infer(&hc0).unwrap(), 1e-13, "bin35 batch hc0");
            assert_inf_close(&b_c[k], &ec.infer(&cr0).unwrap(), 1e-13, "bin35 batch cr0");
        }
    }

    // Branch 3: Cholesky (p = 6, well-conditioned) & Branch 4: Qr (Vandermonde kappa ~ 1e7).
    {
        let n = 40usize;
        let ids: Vec<i64> = (0..n).map(|i| i as i64).collect();
        let cl: Vec<i64> = (0..n).map(|i| (i / 4) as i64).collect();
        let s = Sample::new(&ids, Some(&cl)).unwrap();

        // Cholesky p = 6 (prime modulus 17 avoids constant column collinear with intercept).
        let x_chol = Mat::from_fn(n, 6, |i, j| match j {
            0 => 1.0,
            _ => (((i * (2 * j + 3) + j) % 17) as f64 - 8.0) / 4.0,
        });
        let y_chol: Vec<f64> = (0..n)
            .map(|i| {
                1.0 + 0.7 * x_chol[(i, 1)] - 0.3 * x_chol[(i, 2)] + 0.2 * ((i % 5) as f64 - 2.0)
            })
            .collect();
        let st_chol = OlsModel::fit_stage(&s.rows(), x_chol.as_ref(), &y_chol, "chol6").unwrap();
        let b_h = st_chol.infer_coefs(&hc0).unwrap();
        let b_c = st_chol.infer_coefs(&cr0).unwrap();
        for j in 0..6 {
            let base = OlsModel::estimate(&s.rows(), x_chol.as_ref(), &y_chol, j).unwrap();
            let ec = st_chol.estimate_coef(j).unwrap();
            assert_inf_0ulp_eq(
                &ec.infer(&hc0).unwrap(),
                &base.infer(&hc0).unwrap(),
                "chol6 hc0",
            );
            assert_inf_0ulp_eq(
                &ec.infer(&cr0).unwrap(),
                &base.infer(&cr0).unwrap(),
                "chol6 cr0",
            );
            assert_inf_close(
                &b_h[j],
                &base.infer(&hc0).unwrap(),
                1e-13,
                "chol6 batch hc0",
            );
            assert_inf_close(
                &b_c[j],
                &base.infer(&cr0).unwrap(),
                1e-13,
                "chol6 batch cr0",
            );
        }

        // Qr fallback: ill-conditioned design with kappa_2 ~ 1e5 (> 1e3 Cholesky gate, full rank 6).
        let p_qr = 6usize;
        let x_qr = Mat::from_fn(n, p_qr, |i, j| {
            let z1 = (((i * 5 + 1) % 11) as f64 - 5.0) / 4.0;
            let z2 = (((i * 7 + 3) % 13) as f64 - 6.0) / 4.0;
            match j {
                0 => 1.0,
                1 => z1,
                2 => z1 + 1e-5 * z2,
                3 => (((i * 3 + 2) % 9) as f64 - 4.0) / 4.0,
                4 => {
                    if i % 2 == 0 {
                        1.0
                    } else {
                        0.0
                    }
                }
                _ => (((i * 11 + 5) % 17) as f64 - 8.0) / 6.0,
            }
        });
        let y_qr: Vec<f64> = (0..n)
            .map(|i| {
                2.0 - 0.5 * x_qr[(i, 1)] + 0.3 * x_qr[(i, 2)] + (((i * 7) % 11) as f64 - 5.0) * 0.05
            })
            .collect();
        let st_qr = OlsModel::fit_stage(&s.rows(), x_qr.as_ref(), &y_qr, "qr_vand").unwrap();
        let q_h = st_qr.infer_coefs(&hc0).unwrap();
        let q_c = st_qr.infer_coefs(&cr0).unwrap();
        for j in 0..p_qr {
            let base = OlsModel::estimate(&s.rows(), x_qr.as_ref(), &y_qr, j).unwrap();
            let ec = st_qr.estimate_coef(j).unwrap();
            assert_inf_0ulp_eq(
                &ec.infer(&hc0).unwrap(),
                &base.infer(&hc0).unwrap(),
                "qr_vand hc0",
            );
            assert_inf_0ulp_eq(
                &ec.infer(&cr0).unwrap(),
                &base.infer(&cr0).unwrap(),
                "qr_vand cr0",
            );
            assert_inf_close(
                &q_h[j],
                &base.infer(&hc0).unwrap(),
                1e-13,
                "qr_vand batch hc0",
            );
            assert_inf_close(
                &q_c[j],
                &base.infer(&cr0).unwrap(),
                1e-13,
                "qr_vand batch cr0",
            );
        }
    }
}

#[test]
fn f2_sub_ulp_shifted_offset_two_part_center_and_diagnostics() {
    let shift = 2.0_f64.powi(40); // 1 ULP = 2^-12
    let ulp = 2.0_f64.powi(-12);
    let ids: Vec<i64> = (1..=8).collect();
    let s = Sample::new(&ids, None).unwrap();
    let t = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { t[i] });
    // Arm 0 mean = shift + 0.25 * ulp; arm 1 mean = shift + 0.75 * ulp; true slope = 0.5 * ulp = 2^-13.
    let y = [
        shift,
        shift,
        shift,
        shift + ulp,
        shift,
        shift,
        shift + ulp,
        shift + 2.0 * ulp,
    ];
    let true_slope = 2.0_f64.powi(-13);

    let stage = OlsModel::fit_stage(&s.rows(), x.as_ref(), &y, "shift40").unwrap();
    let e_treated = stage.estimate_contrast(&[1.0, 1.0]).unwrap();
    let e_control = stage.estimate_contrast(&[1.0, 0.0]).unwrap();
    let e_post_diff = e_treated.try_sub(&e_control).unwrap();
    let e_direct_diff = stage.estimate_contrast(&[0.0, 1.0]).unwrap();

    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let inf_post = e_post_diff.infer(&hc0).unwrap();
    let inf_direct = e_direct_diff.infer(&hc0).unwrap();
    assert_eq!(inf_post.estimate.to_bits(), true_slope.to_bits());
    assert_eq!(inf_direct.estimate.to_bits(), true_slope.to_bits());

    // Batch infer_contrasts recovers exact 2^-13 and emits the exact same "two-part center"
    // diagnostic on `[1, 1]` when tested against `null = shift` (|est_lo| = 0.75 * ulp > 1e-3 * SE).
    let contrasts = Mat::from_fn(2, 3, |j, k| match k {
        0 => 1.0,
        1 => {
            if j == 0 {
                1.0
            } else {
                0.0
            }
        }
        _ => {
            if j == 0 {
                0.0
            } else {
                1.0
            }
        }
    });
    let req_null = InferenceRequest::new(InferenceVcov::Hc0).with_null(shift);
    let batch_null = stage
        .infer_contrasts(contrasts.as_ref(), &req_null)
        .unwrap();
    let treated_null = e_treated.infer(&req_null).unwrap();
    assert!(
        treated_null
            .diagnostics
            .iter()
            .any(|d| d.contains("two-part center")),
        "expected two-part center diagnostic, got {:?}",
        treated_null.diagnostics
    );
    assert_inf_close(
        &batch_null[0],
        &treated_null,
        1e-13,
        "f2 treated null=shift",
    );
    assert_inf_close(
        &batch_null[2],
        &e_direct_diff.infer(&req_null).unwrap(),
        1e-13,
        "f2 direct slope",
    );

    // Scalar precision bound failure (total_scalar_err > 1e-3 * SE):
    // Paired 3-cluster binary treatment with true slope 1/3 + O(1e-15) perturbation gives
    // |est_lo| ~ 1e-17 while CR0 SE ~ 3e-16. Testing against null = 1e20 makes dd_add_with_err
    // drop est_lo against ULP(1e20), so sub_err ~ 1e-17 > 1e-3 * SE -> NumericalInstability
    // identically across Regime B and Regime A-Tiled!
    let ids6: Vec<i64> = (1..=6).collect();
    let cl6 = [0, 0, 1, 1, 2, 2];
    let s6 = Sample::new(&ids6, Some(&cl6)).unwrap();
    let t6 = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let x6 = Mat::from_fn(6, 2, |i, j| if j == 0 { 1.0 } else { t6[i] });
    let y6 = [
        1.0,
        1.0 + 1.0 / 3.0 + 1e-15,
        2.0,
        2.0 + 1.0 / 3.0,
        0.0,
        1.0 / 3.0,
    ];
    let st6 = OlsModel::fit_stage(&s6.rows(), x6.as_ref(), &y6, "prec_fail").unwrap();
    let c_fail = [0.0, 1.0];
    let c_fail_mat = Mat::from_fn(2, 1, |j, _| c_fail[j]);
    let req_huge_null = InferenceRequest::new(InferenceVcov::Cr0).with_null(1e20);
    let res_b = st6
        .estimate_contrast(&c_fail)
        .unwrap()
        .infer(&req_huge_null);
    let res_a = st6.infer_contrasts(c_fail_mat.as_ref(), &req_huge_null);
    assert!(
        matches!(res_b, Err(SoError::NumericalInstability(ref msg)) if msg.contains("precision bound")),
        "expected Regime B precision-bound refusal, got {res_b:?}"
    );
    assert!(
        matches!(res_a, Err(SoError::NumericalInstability(ref msg)) if msg.contains("precision bound")),
        "expected Regime A-Tiled precision-bound refusal, got {res_a:?}"
    );
}

#[test]
fn f3_single_cluster_cr0_lattice_and_commutative_leaf_merge() {
    // N = 12, G = 3 clusters of size 4; X = [1, d_{c0}, t].
    let ids: Vec<i64> = (0..12).collect();
    let cl: Vec<i64> = (0..12).map(|i| i / 4).collect();
    let s = Sample::new(&ids, Some(&cl)).unwrap();
    let d_c0 = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let x = Mat::from_fn(12, 3, |i, j| match j {
        0 => 1.0,
        1 => d_c0[i],
        _ => t[i],
    });
    let y = [
        12.0, -7.0, 14.0, -5.0, 1.01, 2.99, 0.99, 3.01, 1.02, 2.98, 0.98, 3.02,
    ];

    let stage = OlsModel::fit_stage(&s.rows(), x.as_ref(), &y, "cluster_lat").unwrap();
    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);

    let c1 = [0.0, 1.0, 1.0]; // beta_1 + beta_2 (depends on single-cluster d_c0)
    let c2 = [0.0, 1.0, 0.0]; // beta_1 (depends on single-cluster d_c0)
    let c_diff = [0.0, 0.0, 1.0]; // beta_2 (cleanly identified across all 3 clusters)

    let e1 = stage.estimate_contrast(&c1).unwrap();
    let e2 = stage.estimate_contrast(&c2).unwrap();
    assert_eq!(e1.infer(&hc0).unwrap().status, InferenceStatus::Ok);
    assert_eq!(e2.infer(&hc0).unwrap().status, InferenceStatus::Ok);
    assert!(matches!(
        e1.infer(&cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));
    assert!(matches!(
        e2.infer(&cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));

    // Post-hoc subtraction soundly retains conservative Cr0Restriction on opaque Estimates.
    let e_post_12 = e1.try_sub(&e2).unwrap();
    let e_post_21 = e2.try_sub(&e1).unwrap();
    assert!(matches!(
        e_post_12.infer(&cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));

    // Commutative Explanation::leaves deduplication regardless of operand order!
    let ex_12 = e_post_12.explain(&hc0).unwrap();
    let ex_21 = e_post_21.explain(&hc0).unwrap();
    assert_eq!(ex_12.leaves.len(), 1);
    assert_eq!(ex_21.leaves.len(), 1);
    assert_eq!(ex_12.leaves[0].label, "cluster_lat");
    assert_eq!(ex_21.leaves[0].label, "cluster_lat");
    assert_eq!(ex_12.leaves[0], ex_21.leaves[0]);

    // Direct contrast `c1 - c2` succeeds under CR0 in BOTH Regime B and Regime A-Tiled,
    // matching `OlsModel::estimate(..., 2)` identically!
    let e_direct = stage.estimate_contrast(&c_diff).unwrap();
    let base_col2 = OlsModel::estimate(&s.rows(), x.as_ref(), &y, 2).unwrap();
    assert_inf_0ulp_eq(
        &e_direct.infer(&cr0).unwrap(),
        &base_col2.infer(&cr0).unwrap(),
        "f3 direct cr0",
    );
    let c_diff_mat = Mat::from_fn(3, 1, |j, _| c_diff[j]);
    let batch_ok = stage.infer_contrasts(c_diff_mat.as_ref(), &cr0).unwrap();
    assert_inf_close(
        &batch_ok[0],
        &base_col2.infer(&cr0).unwrap(),
        1e-13,
        "f3 batch direct cr0",
    );

    // Batch containing a restricted contrast fails CR0 with InsufficientObservations(actual=1).
    let c_bad_mat = Mat::from_fn(3, 2, |j, k| if k == 0 { c_diff[j] } else { c1[j] });
    assert!(matches!(
        stage.infer_contrasts(c_bad_mat.as_ref(), &cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));

    // Cross-stage composition of direct stage coef with Stage-2 residual_mean deduplicates
    // the shared OlsStage leaf commutatively!
    let sub_rows = s.select(&ids[4..12]).unwrap();
    let x_sub = Mat::from_fn(8, 3, |i, j| x[(i + 4, j)]);
    let pred_sub = stage.predict(&sub_rows, x_sub.as_ref()).unwrap();
    let rm = residual_mean_estimate(&pred_sub, &y[4..12]).unwrap();
    let combo_a = e_direct.try_add(&rm).unwrap();
    let combo_b = rm.try_add(&e_direct).unwrap();
    let ex_a = combo_a.explain(&cr0).unwrap();
    let ex_b = combo_b.explain(&cr0).unwrap();
    assert_eq!(ex_a.leaves.len(), 2);
    assert_eq!(ex_b.leaves.len(), 2);
    assert!(ex_a.leaves.iter().any(|l| l.label == "cluster_lat"));
    assert!(ex_b.leaves.iter().any(|l| l.label == "cluster_lat"));
}

#[test]
fn f4_exact_degenerate_cancellation_and_zero_contrast() {
    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);

    // Paired binary-treatment within 4 clusters where residuals cancel identically per cluster:
    // y_{g,0} = m0 + d_g, y_{g,1} = m1 + d_g with sum d_g = 0 -> r_{g,0} = r_{g,1} = d_g;
    // slope contrast [0, 1] has u_{g,0} = -d_g/4, u_{g,1} = +d_g/4 -> cluster sum == 0 identically!
    let ids: Vec<i64> = (0..8).collect();
    let cl = [0, 0, 1, 1, 2, 2, 3, 3];
    let s = Sample::new(&ids, Some(&cl)).unwrap();
    let t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { t[i] });
    let d_g = [3.0, -1.0, -5.0, 3.0];
    let y: Vec<f64> = (0..8).map(|i| 10.0 + 2.0 * t[i] + d_g[i / 2]).collect();

    let stage = OlsModel::fit_stage(&s.rows(), x.as_ref(), &y, "paired_cancel").unwrap();
    let contrasts = Mat::from_fn(2, 2, |j, k| match k {
        0 if j == 1 => 1.0, // slope -> exact CR0 Degenerate, nonzero HC0
        _ => 0.0,           // zero contrast -> exact Degenerate under both
    });
    let batch_cr0 = stage.infer_contrasts(contrasts.as_ref(), &cr0).unwrap();
    let batch_hc0 = stage.infer_contrasts(contrasts.as_ref(), &hc0).unwrap();

    for (k, c) in [[0.0, 1.0], [0.0, 0.0]].iter().enumerate() {
        let est = stage.estimate_contrast(c).unwrap();
        let inf_cr0 = est.infer(&cr0).unwrap();
        assert_eq!(inf_cr0.status, InferenceStatus::Degenerate);
        assert_eq!(inf_cr0.std_error, Some(0.0));
        assert!(inf_cr0.conf_int.is_none());
        assert!(inf_cr0.statistic.is_none());
        assert_inf_close(&batch_cr0[k], &inf_cr0, 0.0, "f4 cr0 degenerate");
    }
    assert_eq!(batch_hc0[0].status, InferenceStatus::Ok);
    assert_eq!(batch_hc0[1].status, InferenceStatus::Degenerate);
    assert_eq!(batch_hc0[1].std_error, Some(0.0));
}

#[test]
fn f5_extreme_exponent_scales_tiny_nonzero_and_true_underflow() {
    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);
    let ids: Vec<i64> = (0..8).collect();
    let cl = [0, 0, 1, 1, 2, 2, 3, 3];
    let s = Sample::new(&ids, Some(&cl)).unwrap();

    // 1. Tiny residuals |r_i| = 1e-200 -> true SE is representable nonzero (~3.5e-201),
    //    must NOT underflow to false Degenerate!
    let x1 = Mat::from_fn(8, 1, |_, _| 1.0);
    let y_tiny = [
        1e-200, -1e-200, 1e-200, -1e-200, 1e-200, -1e-200, 1e-200, -1e-200,
    ];
    let st_tiny = OlsModel::fit_stage(&s.rows(), x1.as_ref(), &y_tiny, "tiny200").unwrap();
    let e_tiny = st_tiny.estimate_coef(0).unwrap();
    let inf_b = e_tiny.infer(&hc0).unwrap();
    let inf_a = st_tiny.infer_coefs(&hc0).unwrap();
    assert_eq!(inf_b.status, InferenceStatus::Ok);
    assert!(inf_b.std_error.unwrap() > 0.0);
    assert_inf_close(&inf_a[0], &inf_b, 1e-13, "f5 tiny200 hc0");

    // Also test tiny Cholesky (p=3) with |r_i| ~ 1e-200 under both HC0 & CR0.
    let x3 = Mat::from_fn(8, 3, |i, j| match j {
        0 => 1.0,
        1 => {
            if i % 2 == 0 {
                0.0
            } else {
                1.0
            }
        }
        _ => [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0][i],
    });
    let y3_tiny: Vec<f64> = [1.0, -2.0, 3.0, -1.0, -2.0, 4.0, -1.0, 2.0]
        .iter()
        .map(|&v| v * 1e-200)
        .collect();
    let st3_tiny = OlsModel::fit_stage(&s.rows(), x3.as_ref(), &y3_tiny, "chol_tiny").unwrap();
    let b3_h = st3_tiny.infer_coefs(&hc0).unwrap();
    let b3_c = st3_tiny.infer_coefs(&cr0).unwrap();
    for j in 0..3 {
        let e = st3_tiny.estimate_coef(j).unwrap();
        let ih = e.infer(&hc0).unwrap();
        let ic = e.infer(&cr0).unwrap();
        assert_eq!(ih.status, InferenceStatus::Ok);
        assert_eq!(ic.status, InferenceStatus::Ok);
        assert_inf_close(&b3_h[j], &ih, 1e-13, "f5 chol_tiny hc0");
        assert_inf_close(&b3_c[j], &ic, 1e-13, "f5 chol_tiny cr0");
    }

    // 2. True subnormal product underflow: z_i != 0, r_i != 0, z_i * r_i == 0.0 -> NumericalInstability
    //    identically in Regime B and Regime A-Tiled!
    let c_tiny = [1e-200, 0.0, 0.0];
    let c_tiny_mat = Mat::from_fn(3, 1, |j, _| c_tiny[j]);
    assert!(matches!(
        st3_tiny.estimate_contrast(&c_tiny),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        st3_tiny.infer_contrasts(c_tiny_mat.as_ref(), &hc0),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        st3_tiny.infer_contrasts(c_tiny_mat.as_ref(), &cr0),
        Err(SoError::NumericalInstability(_))
    ));
}

/// Independent raw-space Bernoulli Fisher-sandwich covariance oracle via dense LU solve:
/// `V_HC0 = H^{-1} (sum_i r_i^2 x_i x_i^T) H^{-1}`, `V_CR0 = H^{-1} (sum_g s_g s_g^T) H^{-1}`.
fn raw_logit_sandwich_vcov(
    x: MatRef<'_, f64>,
    y: &[f64],
    beta: &[f64],
    clusters: &[i64],
) -> statoxide::core::SoResult<(Mat<f64>, Mat<f64>)> {
    let n = x.nrows();
    let p = x.ncols();
    let mut h = Mat::<f64>::zeros(p, p);
    let mut meat_hc0 = Mat::<f64>::zeros(p, p);
    let max_g = (clusters.iter().copied().max().unwrap_or(0) + 1) as usize;
    let mut g_scores = vec![vec![0.0_f64; p]; max_g];

    for i in 0..n {
        let mut eta = 0.0;
        for j in 0..p {
            eta += x[(i, j)] * beta[j];
        }
        let mu = 1.0 / (1.0 + (-eta).exp());
        let w = mu * (1.0 - mu);
        let r = y[i] - mu;
        let g = clusters[i] as usize;
        for a in 0..p {
            let xa = x[(i, a)];
            g_scores[g][a] += r * xa;
            for b in 0..p {
                let xb = x[(i, b)];
                h[(a, b)] += w * xa * xb;
                meat_hc0[(a, b)] += (r * r) * xa * xb;
            }
        }
    }
    let mut meat_cr0 = Mat::<f64>::zeros(p, p);
    for sg in &g_scores {
        for a in 0..p {
            for b in 0..p {
                meat_cr0[(a, b)] += sg[a] * sg[b];
            }
        }
    }
    let lu = LuSolver::factor(h.as_ref())?;
    let eye = Mat::from_fn(p, p, |i, j| if i == j { 1.0 } else { 0.0 });
    let h_inv = lu.solve_mat(eye.as_ref())?;
    let v_hc0 = so_linalg::mat_mul(
        so_linalg::mat_mul(h_inv.as_ref(), meat_hc0.as_ref())
            .expect("left product")
            .as_ref(),
        h_inv.as_ref(),
    )
    .expect("sandwich");
    let v_cr0 = so_linalg::mat_mul(
        so_linalg::mat_mul(h_inv.as_ref(), meat_cr0.as_ref())
            .expect("left product")
            .as_ref(),
        h_inv.as_ref(),
    )
    .expect("sandwich");
    Ok((v_hc0, v_cr0))
}

#[test]
fn f6_logit_stage_multiscale_contrasts_composition_and_cr0_lattice() {
    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);

    // 1. Multiscale design (RMS ratio 10^3 across columns) on N = 48, G = 8 clusters.
    let n = 48usize;
    let ids: Vec<i64> = (0..n).map(|i| 100 + 7 * (i as i64)).collect();
    let cl: Vec<i64> = (0..n).map(|i| (i / 6) as i64).collect();
    let s = Sample::new(&ids, Some(&cl)).unwrap();

    let scales = [1.0, 1e3, 1.0, 1e-3];
    let x = Mat::from_fn(n, 4, |i, j| {
        let raw = match j {
            0 => 1.0,
            1 => ((5 * i + i / 6) % 2) as f64,
            2 => (((7 * i + 3) % 11) as f64 - 5.0) / 4.0,
            _ => (((13 * i + 1) % 9) as f64 - 4.0) / 4.0,
        };
        raw * scales[j]
    });
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            let t = ((5 * i + i / 6) % 2) as f64;
            let x1 = (((7 * i + 3) % 11) as f64 - 5.0) / 4.0;
            let z = (((13 * i + 1) % 9) as f64 - 4.0) / 4.0;
            let innov = (((19 * i + 7) % 13) as f64 - 6.0) / 4.0;
            if -0.35 + 1.10 * t + 0.85 * x1 - 0.55 * z + innov > 0.0 {
                1.0
            } else {
                0.0
            }
        })
        .collect();

    let lstage = LogitModel::fit_stage(&s.rows(), x.as_ref(), &y_bin, "logit_ms").unwrap();
    let (v_hc0, v_cr0) =
        raw_logit_sandwich_vcov(x.as_ref(), &y_bin, lstage.coefficients(), &cl).unwrap();

    // K = 8 mixed unit & multiscale linear-predictor contrasts.
    let contrasts = Mat::from_fn(4, 8, |j, k| match k {
        0 => {
            if j == 0 {
                1.0
            } else {
                0.0
            }
        }
        1 => {
            if j == 1 {
                1.0
            } else {
                0.0
            }
        }
        2 => {
            if j == 2 {
                1.0
            } else {
                0.0
            }
        }
        3 => {
            if j == 3 {
                1.0
            } else {
                0.0
            }
        }
        4 => [1.0, 1e-3, 0.5, -500.0][j],
        5 => [0.0, 2e-3, -1.0, 250.0][j],
        6 => [1.0, 0.0, -0.25, 100.0][j],
        _ => [-0.5, 1e-3, 0.75, -100.0][j],
    });
    let batch_h = lstage.infer_contrasts(contrasts.as_ref(), &hc0).unwrap();
    let batch_c = lstage.infer_contrasts(contrasts.as_ref(), &cr0).unwrap();

    for k in 0..8 {
        let c = [
            contrasts[(0, k)],
            contrasts[(1, k)],
            contrasts[(2, k)],
            contrasts[(3, k)],
        ];
        let est = lstage.estimate_contrast(&c).unwrap();
        let inf_h = est.infer(&hc0).unwrap();
        let inf_c = est.infer(&cr0).unwrap();

        let mut var_h = 0.0;
        let mut var_c = 0.0;
        for a in 0..4 {
            for b in 0..4 {
                var_h += c[a] * v_hc0[(a, b)] * c[b];
                var_c += c[a] * v_cr0[(a, b)] * c[b];
            }
        }
        let oracle_h = var_h.sqrt();
        let oracle_c = var_c.sqrt();
        let rel_oh = (inf_h.std_error.unwrap() - oracle_h).abs() / oracle_h;
        let rel_oc = (inf_c.std_error.unwrap() - oracle_c).abs() / oracle_c;
        assert!(rel_oh <= 1e-12, "k={k} HC0 oracle rel_err={rel_oh:e}");
        assert!(rel_oc <= 1e-12, "k={k} CR0 oracle rel_err={rel_oc:e}");
        assert_inf_close(&batch_h[k], &inf_h, 1e-13, "f6 logit batch hc0");
        assert_inf_close(&batch_c[k], &inf_c, 1e-13, "f6 logit batch cr0");
    }

    // 2. Post-hoc cross-model composition with OlsStage & mean_estimate on the same root Sample.
    let y_cont: Vec<f64> = (0..n)
        .map(|i| 1.2 + 0.5 * y_bin[i] + 0.3 * x[(i, 2)] + 0.1 * ((i % 5) as f64 - 2.0))
        .collect();
    let ostage = OlsModel::fit_stage(&s.rows(), x.as_ref(), &y_cont, "ols_ms").unwrap();
    let lb1 = lstage.estimate_coef(1).unwrap();
    let lb2 = lstage.estimate_coef(2).unwrap();
    let ob2 = ostage.estimate_coef(2).unwrap();
    let my = mean_estimate(&s.rows(), &y_cont).unwrap();

    // Shared LogitStage deduplicates to 1 leaf across lb1 - lb2 and lb2 - lb1 commutatively!
    let ex_12 = lb1.try_sub(&lb2).unwrap().explain(&cr0).unwrap();
    let ex_21 = lb2.try_sub(&lb1).unwrap().explain(&cr0).unwrap();
    assert_eq!(ex_12.leaves.len(), 1);
    assert_eq!(ex_12.leaves[0].label, "logit_ms");
    assert_eq!(ex_12.leaves[0], ex_21.leaves[0]);

    // Joint cross-model ratio `(lb2 + ob2) / my` produces 3 distinct leaves & valid CR0 SE.
    let cross = lb2.try_add(&ob2).unwrap().try_div(&my).unwrap();
    let cross_ex = cross.explain(&cr0).unwrap();
    assert_eq!(cross_ex.leaves.len(), 3);
    assert_eq!(cross.infer(&cr0).unwrap().status, InferenceStatus::Ok);

    // 3. Single-cluster dummy in LogitStage: direction-wise CR0 restriction lattice!
    let ids16: Vec<i64> = (0..16).collect();
    let cl16: Vec<i64> = (0..16).map(|i| i / 4).collect();
    let s16 = Sample::new(&ids16, Some(&cl16)).unwrap();
    let x16 = Mat::from_fn(16, 3, |i, j| match j {
        0 => 1.0,
        1 => {
            if i < 4 {
                1.0
            } else {
                0.0
            }
        }
        _ => [0.0, 1.0, 0.0, 1.0][i % 4],
    });
    let y16 = [
        0.0, 1.0, 1.0, 0.0, // cluster 0: both 0 and 1
        0.0, 1.0, 0.0, 1.0, // cluster 1
        1.0, 1.0, 0.0, 0.0, // cluster 2
        0.0, 1.0, 0.0, 0.0, // cluster 3
    ];
    let lst16 = LogitModel::fit_stage(&s16.rows(), x16.as_ref(), &y16, "logit_c0").unwrap();
    let lc1 = lst16.estimate_contrast(&[0.0, 1.0, 1.0]).unwrap();
    let lc2 = lst16.estimate_contrast(&[0.0, 1.0, 0.0]).unwrap();
    let ldiff = lst16.estimate_contrast(&[0.0, 0.0, 1.0]).unwrap();

    assert_eq!(lc1.infer(&hc0).unwrap().status, InferenceStatus::Ok);
    assert!(matches!(
        lc1.infer(&cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));
    assert!(matches!(
        lc1.try_sub(&lc2).unwrap().infer(&cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));
    assert_eq!(ldiff.infer(&cr0).unwrap().status, InferenceStatus::Ok);
    let good_mat = Mat::from_fn(3, 1, |j, _| if j == 2 { 1.0 } else { 0.0 });
    let batch_good = lst16.infer_contrasts(good_mat.as_ref(), &cr0).unwrap();
    assert_inf_close(
        &batch_good[0],
        &ldiff.infer(&cr0).unwrap(),
        1e-13,
        "f6 logit cr0 ok",
    );
    let bad_mat = Mat::from_fn(3, 1, |j, _| if j == 1 { 1.0 } else { 0.0 });
    assert!(matches!(
        lst16.infer_contrasts(bad_mat.as_ref(), &cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));
}

#[test]
fn cholesky_cr0_exact_resum_matches_tiled_fma_addends_and_caller_prefix() {
    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);

    // Orthogonal p = 3 Cholesky design (kappa = 1 < 1e3) with a = 1 + 2^-27 where
    // r0_x^T d = -(1 + 2^-26) + a^2 - 2^-54 == 0 in exact real arithmetic (and under FMA),
    // whereas a scalar non-FMA recomputation rounds a*a prematurely and yields -2^-54 != 0.
    let a = 1.0 + 2.0_f64.powi(-27);
    let r0_x = [1.0, a, -1.0];
    let r1_x = [1.0, -a, -1.0];
    let r2_x = [1.0, a, 1.0];
    let r3_x = [1.0, -a, 1.0];

    let rows_pattern = [
        r0_x, r0_x, r1_x, r1_x, // cluster 0
        r2_x, r2_x, r3_x, r3_x, // cluster 1
        r0_x, r0_x, r1_x, r1_x, // cluster 2
        r2_x, r2_x, r3_x, r3_x, // cluster 3
    ];
    let n = 16usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    let cl: Vec<i64> = (0..n as i64).map(|i| i / 4).collect();
    let s = Sample::new(&ids, Some(&cl)).unwrap();
    let x = Mat::from_fn(n, 3, |i, j| rows_pattern[i][j]);

    // Compute xtx_inv_{1,1} identically to EquilibratedChol::inverse so d_tile = [-(1+2^-26), a, 2^-54].
    let xtx = so_linalg::gram_xtx(x.as_ref()).expect("Gram matrix");
    let inv_s1 = 1.0 / xtx[(1, 1)].sqrt();
    let xtx_inv_11 = inv_s1 * inv_s1;
    let c = [
        -16.0 * (1.0 + 2.0_f64.powi(-26)),
        a / xtx_inv_11,
        16.0 * 2.0_f64.powi(-54),
    ];
    let c_single = Mat::from_fn(3, 1, |j, _| c[j]);
    let c_multi = Mat::from_fn(3, 3, |j, k| match k {
        0 => c[j],
        1 => {
            if j == 0 {
                1.0
            } else {
                0.0
            }
        }
        _ => {
            if j == 2 {
                1.0
            } else {
                0.0
            }
        }
    });

    // Probe whether LinearSpan matmul uses single-rounding FMA on this CPU (true on AVX2/NEON;
    // on pure SSE2 without FMA, both primary and exact-resum paths still produce bit-identical
    // addends with zero HC0-vs-CR0 divergence).
    let d_probe = Mat::from_fn(3, 1, |j, _| {
        [-(1.0 + 2.0_f64.powi(-26)), a, 2.0_f64.powi(-54)][j]
    });
    let z_probe = so_linalg::mat_mul(x.as_ref(), d_probe.as_ref()).expect("FMA probe");
    let matmul_uses_fma = z_probe[(0, 0)] == 0.0;

    // 1. O(1) exact CR0 cancellation: X^T y = 0 => r = y; true CR0 SE is exact 0 (Degenerate).
    //    Clusters 0 & 2 trigger exact re-summation and must stay Degenerate (not false Ok).
    let y_cancel = [
        1.0, 0.0, 1.0, -1.0, // cluster 0
        0.0, 0.0, 0.0, 0.0, // cluster 1
        -1.0, 0.0, 1.0, -1.0, // cluster 2
        0.0, 0.0, 0.0, 0.0, // cluster 3
    ];
    let st_cancel =
        OlsModel::fit_stage(&s.rows(), x.as_ref(), &y_cancel, "chol_fma_cancel").unwrap();
    let res_cr0_1 = st_cancel.infer_contrasts(c_single.as_ref(), &cr0).unwrap();
    let res_cr0_3 = st_cancel.infer_contrasts(c_multi.as_ref(), &cr0).unwrap();
    assert_inf_0ulp_eq(
        &res_cr0_1[0],
        &res_cr0_3[0],
        "chol fma cancel single vs multi",
    );
    if matmul_uses_fma {
        assert_eq!(res_cr0_1[0].status, InferenceStatus::Degenerate);
        assert_eq!(res_cr0_1[0].std_error, Some(0.0));
    }

    // 2. Subnormal HC0-Ok vs CR0-Ok consistency: y has +/-1e-310 on r0_x rows (where exact/FMA
    //    z_i = 0) and +/-1e-290 on r1_x rows (exact cluster cancellation triggering exact resum).
    //    Both HC0 and CR0 must agree with zero NumericalInstability divergence!
    let y_sub = [
        1e-310, 0.0, 1e-290, -1e-290, // cluster 0
        0.0, 0.0, 0.0, 0.0, // cluster 1
        -1e-310, 0.0, 1e-290, -1e-290, // cluster 2
        0.0, 0.0, 0.0, 0.0, // cluster 3
    ];
    let st_sub = OlsModel::fit_stage(&s.rows(), x.as_ref(), &y_sub, "chol_fma_subnormal").unwrap();
    let sub_hc0 = st_sub.infer_contrasts(c_single.as_ref(), &hc0);
    let sub_cr0 = st_sub.infer_contrasts(c_single.as_ref(), &cr0);
    let sub_cr0_multi = st_sub.infer_contrasts(c_multi.as_ref(), &cr0);
    assert_eq!(sub_hc0.is_ok(), sub_cr0.is_ok());
    assert_eq!(sub_cr0.is_ok(), sub_cr0_multi.is_ok());
    if matmul_uses_fma {
        let h = sub_hc0.unwrap();
        let c1 = sub_cr0.unwrap();
        let c3 = sub_cr0_multi.unwrap();
        assert_eq!(h[0].status, InferenceStatus::Ok);
        assert!(h[0].std_error.unwrap() > 0.0);
        assert_eq!(c1[0].status, InferenceStatus::Degenerate);
        assert_eq!(c1[0].std_error, Some(0.0));
        assert_eq!(c3[0].status, InferenceStatus::Degenerate);
        assert_eq!(c3[0].std_error, Some(0.0));
    }

    // 3. Multi-tile Cholesky CR0 exact re-summation (m = 4096 = 2 * CHOL_TILE_ROWS_CR0):
    //    Tile 0 (rows 0..2048) has zero residuals (no exact resum needed, skipped);
    //    Tile 1 (rows 2048..4096) contains the flagged cancelling subnormal clusters!
    let reps = 256usize; // 256 * 16 = 4096 rows
    let n_big = reps * 16;
    let ids_big: Vec<i64> = (0..n_big as i64).collect();
    let cl_big: Vec<i64> = (0..n_big as i64).map(|i| i / 4).collect();
    let s_big = Sample::new(&ids_big, Some(&cl_big)).unwrap();
    let x_big = Mat::from_fn(n_big, 3, |i, j| rows_pattern[i % 16][j]);
    let mut y_big = vec![0.0_f64; n_big];
    // Place the cancelling subnormal block strictly in Tile 1 (rows 2048..2064).
    y_big[2048..2064].copy_from_slice(&y_sub);
    let xtx_big = so_linalg::gram_xtx(x_big.as_ref()).expect("Gram matrix");
    let big_inv_s1 = 1.0 / xtx_big[(1, 1)].sqrt();
    let big_inv_11 = big_inv_s1 * big_inv_s1;
    let c_big = [
        -(n_big as f64) * (1.0 + 2.0_f64.powi(-26)),
        a / big_inv_11,
        (n_big as f64) * 2.0_f64.powi(-54),
    ];
    let c_big_mat = Mat::from_fn(3, 1, |j, _| c_big[j]);
    let st_big =
        OlsModel::fit_stage(&s_big.rows(), x_big.as_ref(), &y_big, "chol_fma_multitile").unwrap();
    let big_hc0 = st_big.infer_contrasts(c_big_mat.as_ref(), &hc0);
    let big_cr0 = st_big.infer_contrasts(c_big_mat.as_ref(), &cr0);
    assert_eq!(big_hc0.is_ok(), big_cr0.is_ok());
    if matmul_uses_fma {
        assert_eq!(big_hc0.unwrap()[0].status, InferenceStatus::Ok);
        let bc = big_cr0.unwrap();
        assert_eq!(bc[0].status, InferenceStatus::Degenerate);
        assert_eq!(bc[0].std_error, Some(0.0));
    }

    // 4. Verify Cholesky contrast overflow reports caller name (`estimate_contrast`), not `pullback`.
    let x_small = Mat::from_fn(n, 3, |i, j| {
        if j == 0 {
            1.0
        } else {
            1e-3 * rows_pattern[i][j]
        }
    });
    let st_small =
        OlsModel::fit_stage(&s.rows(), x_small.as_ref(), &y_cancel, "chol_overflow").unwrap();
    let err = st_small.estimate_contrast(&[0.0, 1e308, 0.0]);
    assert!(
        matches!(err, Err(SoError::NumericalInstability(ref msg)) if msg.contains("OlsStage::estimate_contrast") && !msg.contains("OlsStage::pullback")),
        "expected OlsStage::estimate_contrast caller prefix, got {err:?}"
    );
}
