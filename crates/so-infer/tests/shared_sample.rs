//! Offline frozen reference fixtures, Round 1 review counterexamples, and Step 1–2
//! public API integration tests for `so-infer`.
//!
//! # Frozen Step 0 Reference Verification
//!
//! Conventions:
//! - Root sample has $N = 8$ unique units with one row per unit and 4 clusters (`site`).
//! - Signed contributions are already scaled in the units of each point estimate:
//!   $c_{ij} = \mathbf{1}\{i \in S_j\}\,\hat{\phi}_j(Z_i) / m_j$.
//!   Reducers never divide by $N$ a second time.
//! - Raw HC0 variance is $\sum_i d_i^2$ (no small-sample scaling).
//! - Raw CR0 variance is $\sum_g (\sum_{i \in g} d_i)^2$ (no small-sample scaling).
//!
//! Independent reference runs executed during Step 0:
//! 1. **Exact rational Python 3.14.4 (`fractions.Fraction`)** — generator in
//!    `docs/developer/architecture/autoinference-start.md` Section 1 (shared sample) and
//!    exact rational OLS normal-equation solver (partial overlap):
//!    - Shared sample (`a = slope(y7 ~ t)`, `b = slope(y30 ~ t)`, `m = mean(late | t=0)`,
//!      `d = b - a`, `lift = d / m`):
//!      - Point estimates: `(a, b, m, d, lift) = (2, 4, 4, 2, 1/2)`
//!      - HC0 `(Cov(a, b), Var(d), Var(lift)) = (65/16, 11/8, 1/8)`
//!      - CR0 `(Cov(a, b), Var(d), Var(lift)) = (15/16, 9/8, 13/128)`
//!    - Partial overlap with different designs (`u = slope_t(y7 ~ t)` on rows `1:6`,
//!      `v = slope_t(y30 ~ t + y7)` on shuffled rows `c(6, 8, 3, 7, 4, 5)`):
//!      - Point estimates: `u = 2`, `v = 221/114`, `v - u = -7/114`
//!      - HC0: `Var(u) = 22/9`, `Var(v) = 61932271/28149336`, `Cov(u, v) = 11653/19494`,
//!        `Var(v - u) = 97087895/28149336`
//!      - CR0: `Var(u) = 2/3`, `Var(v) = 83914903/28149336`, `Cov(u, v) = 20761/19494`,
//!        `Var(v - u) = 42723359/28149336`
//! 2. **R 4.5.2 (2025-10-31) + `sandwich` 3.1.3** (`estfun(fit) %*% bread(fit) / nobs(fit)`)
//!    and **Base R 4.5.2 `lm()`** — generator in
//!    `docs/developer/architecture/autoinference-start.md` Section 3:
//!    reproduced all partial-overlap point estimates, signed contributions, HC0, and CR0 values
//!    within `< 1e-12`.

use std::f64::consts::LN_2;

use so_core::{HacKernel, SoError, VcovKind};
use so_infer::{Estimate, InferenceRequest, InferenceStatus, InferenceVcov, Sample};
use so_special::{log_norm_sf, ndtri_exp, norm_isf, norm_sf};

const TOL: f64 = 1e-12;

/// Root unit IDs and cluster labels for both 8-row fixtures.
const IDS: [i64; 8] = [41, 9, 70, 18, 23, 88, 4, 55];
const SITE: [i64; 8] = [8, 8, 2, 2, 7, 7, 3, 3];

/// Exact signed contributions for `y7 ~ t` (`a = 2`), `y30 ~ t` (`b = 4`), and control mean
/// of `late` (`m = 4`, presented in reversed control ID order `[4, 23, 70, 41]`).
const CA: [f64; 8] = [0.75, -1.0, -0.25, 0.0, 0.25, 0.25, -0.75, 0.75];
const CB: [f64; 8] = [1.25, -1.5, -0.75, -0.25, 0.25, 1.0, -0.75, 0.75];
const CTRL_IDS_REVERSED: [i64; 4] = [4, 23, 70, 41];
const CM_REVERSED: [f64; 4] = [0.0, 0.0, 0.5, -0.5];

/// Exact signed contributions for the partial-overlap different-design fixture:
/// - `u`: `y7 ~ t` on rows `0..6` (IDs `[41, 9, 70, 18, 23, 88]`)
/// - `v`: `y30 ~ t + y7` on shuffled rows `[5, 7, 2, 6, 3, 4]` (IDs `[88, 55, 70, 4, 18, 23]`)
const U_IDS: [i64; 6] = [41, 9, 70, 18, 23, 88];
const U_SIGNED: [f64; 6] = [2.0 / 3.0, -1.0, -2.0 / 3.0, 1.0 / 3.0, 0.0, 2.0 / 3.0];

const V_IDS_SHUFFLED: [i64; 6] = [88, 55, 70, 4, 18, 23];
const V_SIGNED_SHUFFLED: [f64; 6] = [
    1335.0 / 1444.0,
    -27.0 / 1444.0,
    -4.0 / 9.0,
    1640.0 / 3249.0,
    -341.0 / 361.0,
    -70.0 / 3249.0,
];
const V_IDS_ROOT: [i64; 6] = [70, 18, 23, 88, 4, 55];
const V_SIGNED_ROOT: [f64; 6] = [
    -4.0 / 9.0,
    -341.0 / 361.0,
    -70.0 / 3249.0,
    1335.0 / 1444.0,
    1640.0 / 3249.0,
    -27.0 / 1444.0,
];

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= TOL,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, diff={:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn shared_sample_difference() {
    let sample = Sample::new(&IDS, Some(&SITE)).expect("valid 8-unit root sample");
    assert_eq!(sample.n_units(), 8);
    assert!(sample.has_clusters());
    assert_eq!(sample.n_clusters(), Some(4));

    let all_rows = sample.rows();
    all_rows.verify_unit_ids(&IDS).expect("root order verified");

    // Select the 4 control IDs in reverse order with reversed contributions.
    let ctrl_rows = sample
        .select(&CTRL_IDS_REVERSED)
        .expect("reversed control selection");
    ctrl_rows
        .verify_unit_ids(&CTRL_IDS_REVERSED)
        .expect("reversed control order verified");

    let control_mask = [true, false, true, false, true, false, true, false];
    let ctrl_filtered = all_rows.filter(&control_mask).expect("control mask filter");
    ctrl_filtered
        .verify_unit_ids(&[41, 70, 23, 4])
        .expect("filtered control IDs");

    let a = Estimate::from_contributions(&all_rows, 2.0, &CA, "ols:y7~t:t").expect("leaf a");
    let b = Estimate::from_contributions(&all_rows, 4.0, &CB, "ols:y30~t:t").expect("leaf b");
    let m = Estimate::from_contributions(&ctrl_rows, 4.0, &CM_REVERSED, "mean:late|ctrl")
        .expect("leaf m");

    // Dropping the root sample and row handles must leave estimates valid.
    drop(all_rows);
    drop(ctrl_rows);
    drop(ctrl_filtered);
    drop(sample);

    let diff = b.try_sub(&a).expect("shared-sample subtraction");
    assert_close(diff.value(), 2.0, "b - a");

    let hc0_req = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0_req = InferenceRequest::new(InferenceVcov::Cr0);

    let diff_hc0 = diff.infer(&hc0_req).expect("diff HC0");
    let diff_cr0 = diff.infer(&cr0_req).expect("diff CR0");
    assert_eq!(diff_hc0.status, InferenceStatus::Ok);
    assert_eq!(diff_cr0.status, InferenceStatus::Ok);

    let var_hc0 = diff_hc0.std_error.expect("hc0 se").powi(2);
    let var_cr0 = diff_cr0.std_error.expect("cr0 se").powi(2);
    assert_close(var_hc0, 11.0 / 8.0, "HC0 Var(b - a)");
    assert_close(var_cr0, 9.0 / 8.0, "CR0 Var(b - a)");

    // Naive marginal variance sum would be 19/2 under HC0; reject that result.
    let naive_hc0 = a.infer(&hc0_req).unwrap().std_error.unwrap().powi(2)
        + b.infer(&hc0_req).unwrap().std_error.unwrap().powi(2);
    assert_close(naive_hc0, 19.0 / 2.0, "naive marginal HC0 sum");
    assert!((var_hc0 - naive_hc0).abs() > 8.0);

    // Step 2 ratio target: lift = (b - a) / m = 1/2; HC0 var = 1/8, CR0 var = 13/128.
    let lift = diff.try_div(&m).expect("lift = (b - a) / m");
    assert_close(lift.value(), 0.5, "lift point estimate");

    let lift_hc0 = lift.infer(&hc0_req).expect("lift HC0");
    let lift_cr0 = lift.infer(&cr0_req).expect("lift CR0");
    assert_eq!(lift_hc0.status, InferenceStatus::Ok);
    assert_eq!(lift_cr0.status, InferenceStatus::Ok);

    let se_lift_hc0 = lift_hc0.std_error.expect("lift HC0 SE");
    let se_lift_cr0 = lift_cr0.std_error.expect("lift CR0 SE");
    assert_close(se_lift_hc0.powi(2), 1.0 / 8.0, "HC0 Var(lift)");
    assert_close(se_lift_cr0.powi(2), 13.0 / 128.0, "CR0 Var(lift)");

    // Verify exact pointwise normal interval, statistic, and two-sided p-value on CR0 lift.
    let z95 = norm_isf(0.025);
    let ci_cr0 = lift_cr0.conf_int.expect("lift CR0 CI");
    assert_close(ci_cr0.lower, 0.5 - z95 * se_lift_cr0, "lift CR0 CI lower");
    assert_close(ci_cr0.upper, 0.5 + z95 * se_lift_cr0, "lift CR0 CI upper");
    assert_close(ci_cr0.level, 0.95, "lift CR0 CI level");
    let expected_z = 0.5 / se_lift_cr0;
    assert_close(lift_cr0.statistic.expect("stat"), expected_z, "lift CR0 z");
    assert_close(
        lift_cr0.p_value.expect("p_value"),
        2.0 * norm_sf(expected_z),
        "lift CR0 p-value",
    );
    assert_close(
        lift_cr0.log_p_value.expect("log_p_value"),
        LN_2 + log_norm_sf(expected_z),
        "lift CR0 log p-value",
    );
    assert!(!lift_cr0.p_value_underflow);

    // Same estimate under tighter alpha = 1e-8 flips denominator `m` to UnstableDenominator.
    let tight = lift
        .infer(&InferenceRequest::new(InferenceVcov::Cr0).with_alpha(1e-8))
        .expect("tight alpha inference");
    assert_eq!(tight.status, InferenceStatus::UnstableDenominator);
    assert_close(tight.estimate, 0.5, "unstable lift point estimate");
    assert!(tight.std_error.is_none());
    assert!(tight.conf_int.is_none());
    assert!(tight.statistic.is_none());
    assert!(tight.p_value.is_none());
    assert_eq!(tight.denominator_checks.len(), 1);
    assert!(!tight.denominator_checks[0].stable);

    // Audit explanation matches request validation and never exposes raw IDs.
    let exp = lift.explain(&cr0_req).expect("lift CR0 explain");
    assert_eq!(exp.n_root, 8);
    assert_eq!(exp.union_support_len, 8);
    assert_eq!(exp.union_active_clusters, Some(4));
    assert_eq!(exp.leaves.len(), 3);
    assert_eq!(exp.denominator_checks.len(), 1);
    assert!(exp.denominator_checks[0].stable);
    assert!(!exp.checked_inputs.is_empty());
    assert!(!exp.assumptions.is_empty());
}

#[test]
fn partial_overlap_permuted() {
    let sample = Sample::new(&IDS, Some(&SITE)).expect("valid root sample");
    let u_rows = sample.select(&U_IDS).expect("first 6 rows");
    let v_rows_shuf = sample
        .select(&V_IDS_SHUFFLED)
        .expect("shuffled last 6 rows");
    let v_rows_root = sample
        .select(&V_IDS_ROOT)
        .expect("root-ordered last 6 rows");

    let u = Estimate::from_contributions(&u_rows, 2.0, &U_SIGNED, "ols:y7~t:t").expect("leaf u");
    let v_shuf = Estimate::from_contributions(
        &v_rows_shuf,
        221.0 / 114.0,
        &V_SIGNED_SHUFFLED,
        "ols:y30~t+y7:t",
    )
    .expect("leaf v shuffled");
    let v_root = Estimate::from_contributions(
        &v_rows_root,
        221.0 / 114.0,
        &V_SIGNED_ROOT,
        "ols:y30~t+y7:t",
    )
    .expect("leaf v root");

    let hc0_req = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0_req = InferenceRequest::new(InferenceVcov::Cr0);

    // Permutation invariance bit-for-bit.
    assert_eq!(
        v_shuf.infer(&hc0_req).unwrap().std_error.unwrap().to_bits(),
        v_root.infer(&hc0_req).unwrap().std_error.unwrap().to_bits()
    );
    assert_eq!(
        v_shuf.infer(&cr0_req).unwrap().std_error.unwrap().to_bits(),
        v_root.infer(&cr0_req).unwrap().std_error.unwrap().to_bits()
    );

    let diff = v_shuf.try_sub(&u).expect("partial-overlap subtraction");
    assert_close(diff.value(), 221.0 / 114.0 - 2.0, "v - u");
    assert_close(
        diff.infer(&hc0_req).unwrap().std_error.unwrap().powi(2),
        97_087_895.0 / 28_149_336.0,
        "HC0 Var(v - u)",
    );
    assert_close(
        diff.infer(&cr0_req).unwrap().std_error.unwrap().powi(2),
        42_723_359.0 / 28_149_336.0,
        "CR0 Var(v - u)",
    );
}

#[test]
fn same_keys_different_roots() {
    let s1 = Sample::new(&IDS, Some(&SITE)).expect("root 1");
    let s2 = Sample::new(&IDS, Some(&SITE)).expect("root 2");
    assert!(!s1.same_root(&s2));

    let s1_cloned = s1.clone();
    assert!(s1.same_root(&s1_cloned));

    let a1 = Estimate::from_contributions(&s1.rows(), 2.0, &CA, "a").expect("a1");
    let b2 = Estimate::from_contributions(&s2.rows(), 4.0, &CB, "b").expect("b2");

    assert!(matches!(b2.try_sub(&a1), Err(SoError::InvalidInput(_))));
    assert!(matches!(b2.try_add(&a1), Err(SoError::InvalidInput(_))));
    assert!(matches!(b2.try_mul(&a1), Err(SoError::InvalidInput(_))));
    assert!(matches!(b2.try_div(&a1), Err(SoError::InvalidInput(_))));

    // O(1) Estimate clone preserves node identity.
    let a1_clone = a1.clone();
    assert!(a1.same_identity(&a1_clone));

    let b1 = Estimate::from_contributions(&s1_cloned.rows(), 4.0, &CB, "b").expect("b1");
    let ok = b1
        .try_sub(&a1)
        .expect("cloned sample preserves root identity");
    assert_close(
        ok.infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap()
            .powi(2),
        11.0 / 8.0,
        "cloned root HC0 var",
    );
}

#[test]
fn invalid_sample() {
    assert!(matches!(
        Sample::new(&[], None),
        Err(SoError::InsufficientObservations {
            required: 1,
            actual: 0,
            ..
        })
    ));
    assert!(matches!(
        Sample::new(&[10, 20, 10], None),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        Sample::new(&[10, 20, 30], Some(&[1, 1])),
        Err(SoError::DimensionMismatch {
            expected: 3,
            actual: 2,
            ..
        })
    ));

    // Missing CR0 labels fail explicitly on both infer and explain.
    let s_noclust = Sample::new(&IDS, None).expect("no-cluster sample");
    assert!(matches!(
        s_noclust.select(&[41, 12345]),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        s_noclust.select(&[41, 9, 41]),
        Err(SoError::InvalidInput(_))
    ));
    let a_nc = Estimate::from_contributions(&s_noclust.rows(), 2.0, &CA, "a").expect("a");
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);
    assert!(matches!(a_nc.infer(&cr0), Err(SoError::InvalidInput(_))));
    assert!(matches!(a_nc.explain(&cr0), Err(SoError::InvalidInput(_))));

    // One active cluster on root OR on a selected subgroup fails CR0 with InsufficientObservations.
    let s_one = Sample::new(&IDS, Some(&[7; 8])).expect("one cluster");
    let a_one = Estimate::from_contributions(&s_one.rows(), 2.0, &CA, "a_one").expect("a_one");
    assert!(matches!(
        a_one.infer(&cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));

    let s_multi = Sample::new(&IDS, Some(&SITE)).expect("4 clusters");
    let full = Estimate::from_contributions(&s_multi.rows(), 2.0, &CA, "full").expect("full");
    let sub_rows = s_multi.select(&[41, 9]).expect("site 8 only");
    let sub = Estimate::from_contributions(&sub_rows, 1.0, &[0.5, -0.5], "site8").expect("sub");
    let combined = full.try_sub(&sub).expect("combined");
    assert!(matches!(
        combined.infer(&cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));

    // Singleton clusters reproduce HC0 bit-for-bit; bijective relabeling preserves CR0 bit-for-bit.
    let s_singleton = Sample::new(&IDS, Some(&IDS)).expect("singletons");
    let a_s = Estimate::from_contributions(&s_singleton.rows(), 2.0, &CA, "a").expect("a_s");
    let b_s = Estimate::from_contributions(&s_singleton.rows(), 4.0, &CB, "b").expect("b_s");
    let d_s = b_s.try_sub(&a_s).expect("d_s");
    assert_eq!(
        d_s.infer(&cr0).unwrap().std_error.unwrap().to_bits(),
        d_s.infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap()
            .to_bits()
    );

    let s_relabel =
        Sample::new(&IDS, Some(&[100, 100, -5, -5, 42, 42, 9999, 9999])).expect("relabeled");
    let d_r = Estimate::from_contributions(&s_relabel.rows(), 4.0, &CB, "b")
        .unwrap()
        .try_sub(&Estimate::from_contributions(&s_relabel.rows(), 2.0, &CA, "a").unwrap())
        .unwrap();
    let d_orig = Estimate::from_contributions(&s_multi.rows(), 4.0, &CB, "b")
        .unwrap()
        .try_sub(&Estimate::from_contributions(&s_multi.rows(), 2.0, &CA, "a").unwrap())
        .unwrap();
    assert_eq!(
        d_r.infer(&cr0).unwrap().std_error.unwrap().to_bits(),
        d_orig.infer(&cr0).unwrap().std_error.unwrap().to_bits()
    );

    // Unsupported VcovKind modes and invalid request parameters fail explicitly.
    for bad_vcov in [
        VcovKind::Homoskedastic,
        VcovKind::HC1,
        VcovKind::HC3,
        VcovKind::Clustered {
            groups: 4,
            small_sample_correction: true,
        },
        VcovKind::HAC {
            kernel: HacKernel::Bartlett,
            lags: Some(4),
            small_sample_correction: true,
        },
        VcovKind::Bootstrap {
            n_boot: 99,
            seed: 1,
        },
    ] {
        assert!(matches!(
            InferenceRequest::from_vcov_kind(bad_vcov),
            Err(SoError::UnsupportedOperation(_))
        ));
    }
    assert_eq!(
        InferenceRequest::from_vcov_kind(VcovKind::HC0)
            .unwrap()
            .vcov,
        InferenceVcov::Hc0
    );
    assert_eq!(
        InferenceRequest::from_vcov_kind(VcovKind::Clustered {
            groups: 0,
            small_sample_correction: false,
        })
        .unwrap()
        .vcov,
        InferenceVcov::Cr0
    );
    assert_eq!(
        InferenceRequest::from_vcov_kind(VcovKind::HAC {
            kernel: HacKernel::Bartlett,
            lags: Some(4),
            small_sample_correction: false,
        })
        .unwrap()
        .vcov,
        InferenceVcov::Hac(so_infer::HacSpec::newey_west(4))
    );
    assert_eq!(
        InferenceRequest::from_vcov_kind(VcovKind::HAC {
            kernel: HacKernel::QuadraticSpectral,
            lags: None,
            small_sample_correction: false,
        })
        .unwrap()
        .vcov,
        InferenceVcov::Hac(so_infer::HacSpec::andrews(HacKernel::QuadraticSpectral))
    );
    assert_eq!(
        InferenceRequest::from_vcov_kind(VcovKind::DriscollKraay { lags: Some(3) })
            .unwrap()
            .vcov,
        InferenceVcov::DriscollKraay(so_infer::HacSpec::newey_west(3))
    );
    assert_eq!(
        InferenceRequest::from_vcov_kind(VcovKind::DriscollKraay { lags: None })
            .unwrap()
            .vcov,
        InferenceVcov::DriscollKraay(so_infer::HacSpec::andrews(HacKernel::Bartlett))
    );

    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    assert!(matches!(
        full.infer(&hc0.with_alpha(0.0)),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        full.infer(&hc0.with_alpha(1.0)),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        full.infer(&hc0.with_alpha(f64::NAN)),
        Err(SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        full.infer(&hc0.with_null(f64::INFINITY)),
        Err(SoError::NonFiniteInput { .. })
    ));
}

#[test]
fn cancellation() {
    let sample = Sample::new(&IDS, Some(&SITE)).expect("valid sample");
    let a = Estimate::from_contributions(&sample.rows(), 2.0, &CA, "a").expect("leaf a");

    let zero = a.try_sub(&a).expect("self subtraction");
    assert_eq!(zero.value(), 0.0);
    assert_eq!(zero.support_len(), 8);
    assert_eq!(zero.leaves().len(), 1);

    for vcov in [InferenceVcov::Hc0, InferenceVcov::Cr0] {
        let out = zero
            .infer(&InferenceRequest::new(vcov))
            .expect("degenerate");
        assert_eq!(out.status, InferenceStatus::Degenerate);
        assert_eq!(out.estimate, 0.0);
        assert_eq!(out.std_error, Some(0.0));
        assert!(out.conf_int.is_none());
        assert!(out.statistic.is_none());
        assert!(out.p_value.is_none());
        assert!(out.log_p_value.is_none());
    }

    // Distinct leaves with identical labels remain distinct in provenance.
    let a_other = Estimate::from_contributions(&sample.rows(), 2.0, &CA, "a").expect("leaf a2");
    let zero_distinct = a.try_sub(&a_other).expect("distinct identical leaves");
    assert_eq!(zero_distinct.leaves().len(), 2);
}

#[test]
fn repeated_self_subtraction_64x_keeps_bounded_label_and_identity() {
    // Review P1 #2 acceptance: 64 iterations of `v = v.try_sub(&v)?` must not blow up label length.
    let sample = Sample::new(&IDS, Some(&SITE)).expect("valid sample");
    let mut v = Estimate::from_contributions(&sample.rows(), 2.0, &CA, "叶_alpha_β").expect("leaf");

    for _ in 0..64 {
        v = v.try_sub(&v).expect("self-sub");
        assert!(
            v.label().len() <= 128,
            "label exceeded 128 bytes: len={}",
            v.label().len()
        );
        assert_eq!(v.leaves().len(), 1);
        assert_eq!(v.support_len(), 8);
        assert_eq!(v.value(), 0.0);
    }

    let out = v
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .expect("degenerate after 64x self-sub");
    assert_eq!(out.status, InferenceStatus::Degenerate);
    assert_eq!(out.std_error, Some(0.0));
}

#[test]
fn severe_cancellation_cr0_both_permutations_and_129_variant() {
    // Review P1 #1 acceptance: A = 2^120, B = 2^60 must never falsely collapse CR0 to Degenerate.
    let a = 2.0_f64.powi(120);
    let b = 2.0_f64.powi(60);
    let ids: [i64; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let clusters: [i64; 10] = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
    let sample = Sample::new(&ids, Some(&clusters)).expect("10-unit 2-cluster sample");
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);

    for (unit, expected_se) in [
        (1.0_f64, 2.0_f64.sqrt()),
        (129.0_f64, 129.0 * 2.0_f64.sqrt()),
    ] {
        let buried = [a, b, unit, -b, -a, -a, -b, -unit, b, a];
        let trailing = [a, b, -b, -a, unit, -a, -b, b, a, -unit];
        for contrib in [buried, trailing] {
            let est =
                Estimate::from_contributions(&sample.rows(), 5.0, &contrib, "c").expect("est");
            let out = est.infer(&cr0).expect("CR0 infer");
            assert_eq!(out.status, InferenceStatus::Ok);
            let se = out.std_error.expect("SE");
            assert!(
                (se - expected_se).abs() < 1e-14 * expected_se.max(1.0),
                "unit={unit}: se={se:.17e}, expected={expected_se:.17e}"
            );
        }
    }

    // Confirmed exact zero remains Degenerate.
    let exact_zero = [a, b, -b, -a, 0.0, -a, -b, b, a, 0.0];
    let est_z =
        Estimate::from_contributions(&sample.rows(), 0.0, &exact_zero, "exact_zero").expect("ez");
    let out_z = est_z.infer(&cr0).expect("CR0 exact zero");
    assert_eq!(out_z.status, InferenceStatus::Degenerate);
    assert_eq!(out_z.std_error, Some(0.0));
}

#[test]
fn denominator_identity_precedence_and_boundary() {
    // Review Section 三 acceptance: `d` and `d - 9` share identical contributions but differ in
    // point value; deduplication MUST key on immutable estimate identity, never buffer address!
    let sample = Sample::new(&[1, 2], Some(&[10, 20])).expect("2-unit 2-cluster sample");
    let rows = sample.rows();
    let a = Estimate::from_contributions(&rows, 5.0, &[0.2, -0.2], "a").expect("a");
    let b = Estimate::from_contributions(&rows, 3.0, &[-0.1, 0.1], "b").expect("b");
    let d = Estimate::from_contributions(&rows, 10.0, &[0.5, -0.5], "d").expect("d");
    let d_shift = d.try_sub_const(9.0).expect("d - 9");
    assert!(!d.same_identity(&d_shift));
    assert_close(d_shift.value(), 1.0, "d - 9");

    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    // Test BOTH traversal orders: (a / d) + (b / (d - 9)) and (b / (d - 9)) + (a / d).
    let lhs_first = a
        .try_div(&d)
        .unwrap()
        .try_add(&b.try_div(&d_shift).unwrap())
        .unwrap();
    let rhs_first = b
        .try_div(&d_shift)
        .unwrap()
        .try_add(&a.try_div(&d).unwrap())
        .unwrap();

    for expr in [&lhs_first, &rhs_first] {
        let out = expr.infer(&hc0).expect("mixed denom infer");
        assert_eq!(out.status, InferenceStatus::UnstableDenominator);
        assert!(out.std_error.is_none());
        assert_eq!(out.denominator_checks.len(), 2);
        assert_eq!(
            out.denominator_checks.iter().filter(|c| c.stable).count(),
            1
        );
        assert_eq!(
            out.denominator_checks.iter().filter(|c| !c.stable).count(),
            1
        );
    }

    // Cloning the same denominator deduplicates cleanly to 1 check.
    let shared_clone = a
        .try_div(&d)
        .unwrap()
        .try_add(&b.try_div(&d.clone()).unwrap())
        .unwrap();
    let shared_out = shared_clone.infer(&hc0).expect("cloned denom");
    assert_eq!(shared_out.status, InferenceStatus::Ok);
    assert_eq!(shared_out.denominator_checks.len(), 1);

    // Unstable denominator takes priority over cancellation: (a/d_shift) - (a/d_shift) & 0*(a/d_shift).
    let ratio_bad = a.try_div(&d_shift).expect("ratio_bad");
    let cancel_bad = ratio_bad.try_sub(&ratio_bad).expect("cancel_bad");
    let zero_bad = ratio_bad.try_mul_const(0.0).expect("0 * ratio_bad");
    for expr in [&cancel_bad, &zero_bad] {
        let out = expr.infer(&hc0).expect("precedence check");
        assert_eq!(out.status, InferenceStatus::UnstableDenominator);
        assert!(out.std_error.is_none());
        assert!(out.conf_int.is_none());
    }

    // Stable denominator with 0 * (a / d) yields Degenerate (and still checks CR0 design first!).
    let zero_good = a
        .try_div(&d)
        .unwrap()
        .try_mul_const(0.0)
        .expect("0 * (a/d)");
    let zg_out = zero_good.infer(&hc0).expect("0 * stable ratio");
    assert_eq!(zg_out.status, InferenceStatus::Degenerate);
    assert_eq!(zg_out.std_error, Some(0.0));
    assert_eq!(zg_out.denominator_checks.len(), 1);
    assert!(zg_out.denominator_checks[0].stable);

    // Exact inclusive boundary: |d| == z * SE(d) MUST return UnstableDenominator.
    let z95 = norm_isf(0.025);
    let exact_se = 1.0_f64; // [1/sqrt(2), -1/sqrt(2)] -> norm = 1.0
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let d_edge = Estimate::from_contributions(&rows, z95 * exact_se, &[inv_s2, -inv_s2], "d_edge")
        .expect("d_edge");
    let r_edge = a.try_div(&d_edge).expect("r_edge");
    let out_edge = r_edge.infer(&hc0).expect("boundary infer");
    assert_eq!(out_edge.status, InferenceStatus::UnstableDenominator);

    // Exact zero division fails immediately at construction.
    let zero_est = Estimate::from_contributions(&rows, 0.0, &[0.1, -0.1], "zero_est").unwrap();
    assert!(matches!(
        a.try_div(&zero_est),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        a.try_div_const(0.0),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        zero_est.try_rdiv_const(1.0),
        Err(SoError::InvalidInput(_))
    ));

    // Constant division adds no random denominator; reverse constant division `1 / d_shift` DOES.
    let div_const = a.try_div_const(2.0).unwrap();
    assert!(div_const.infer(&hc0).unwrap().denominator_checks.is_empty());
    let rdiv_bad = d_shift.try_rdiv_const(1.0).unwrap();
    assert_eq!(
        rdiv_bad.infer(&hc0).unwrap().status,
        InferenceStatus::UnstableDenominator
    );
}

#[test]
fn extreme_numerics_critical_values_z_overflow_and_p_underflow() {
    // Review Section 二.4 acceptance tests.
    let sample = Sample::new(&[1, 2], None).expect("2-unit sample");
    let rows = sample.rows();
    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);

    // 1. Intermediate subtraction overflow in z = (0.75*MAX - (-0.75*MAX)) / (0.125*MAX) = 12.0.
    //    Even at default alpha = 0.05 (z_crit ~ 1.96), 0.75*MAX + 1.96 * 0.125*MAX = 0.995*MAX < MAX.
    let m = f64::MAX;
    let se_target = 0.125 * m;
    let c_half = se_target * std::f64::consts::FRAC_1_SQRT_2;
    let big = Estimate::from_contributions(&rows, 0.75 * m, &[c_half, -c_half], "big").unwrap();
    let out_big = big
        .infer(&hc0.with_null(-0.75 * m))
        .expect("overflow-free z-stat at default alpha=0.05");
    assert_eq!(out_big.status, InferenceStatus::Ok);
    let ci_big = out_big.conf_int.expect("finite 95% CI");
    assert!(ci_big.lower.is_finite() && ci_big.upper.is_finite());
    let z_stat = out_big.statistic.expect("finite z");
    assert!((z_stat - 12.0).abs() < 1e-12, "z_stat={z_stat}");
    let p_big = out_big.p_value.expect("finite p");
    assert!((p_big - 2.0 * norm_sf(12.0)).abs() < 1e-40);

    // 2. Tiny representable subnormal SE = 1e-320 with est - null = 1.0 -> z overflows -> NumericalInstability.
    let c_tiny = 1e-320 * std::f64::consts::FRAC_1_SQRT_2;
    let tiny = Estimate::from_contributions(&rows, 1.0, &[c_tiny, -c_tiny], "tiny").unwrap();
    assert!(matches!(
        tiny.infer(&hc0),
        Err(SoError::NumericalInstability(_))
    ));

    // 3. Extremely small valid alpha (1e-310 and min subnormal 5e-324): uses `-ndtri_exp(ln(alpha) - ln(2))`.
    let regular = Estimate::from_contributions(&rows, 5.0, &[0.5, -0.5], "reg").unwrap();
    for alpha in [1e-310_f64, f64::from_bits(1)] {
        let out = regular
            .infer(&hc0.with_alpha(alpha))
            .expect("extreme tiny alpha");
        assert_eq!(out.status, InferenceStatus::Ok);
        assert_eq!(out.alpha, alpha);
        let z_expected = -ndtri_exp(alpha.ln() - LN_2);
        let se = out.std_error.unwrap();
        let ci = out.conf_int.expect("finite CI");
        assert!(ci.lower.is_finite() && ci.upper.is_finite());
        assert_close(ci.lower, 5.0 - z_expected * se, "tiny alpha CI lower");
        assert_close(ci.upper, 5.0 + z_expected * se, "tiny alpha CI upper");
    }

    // 4. Finite large |z| = 45.0 whose p-value underflows to 0.0 in f64:
    //    p_value is None, p_value_underflow is true, log_p_value is finite and accurate.
    let strong = Estimate::from_contributions(
        &rows,
        45.0,
        &[
            std::f64::consts::FRAC_1_SQRT_2,
            -std::f64::consts::FRAC_1_SQRT_2,
        ],
        "strong",
    )
    .unwrap();
    let out_strong = strong.infer(&hc0).expect("p underflow");
    assert_eq!(out_strong.status, InferenceStatus::Ok);
    assert_close(out_strong.statistic.unwrap(), 45.0, "z = 45");
    assert!(out_strong.p_value.is_none());
    assert!(out_strong.p_value_underflow);
    assert_close(
        out_strong.log_p_value.expect("log_p_value"),
        LN_2 + log_norm_sf(45.0),
        "log p-value at z=45",
    );
}

#[test]
fn scalar_arithmetic_identities_and_case_weight_derivatives() {
    let sample = Sample::new(&IDS, Some(&SITE)).expect("8-row sample");
    let all = sample.rows();
    let ctrl = sample.select(&CTRL_IDS_REVERSED).unwrap();
    let a = Estimate::from_contributions(&all, 2.0, &CA, "a").unwrap();
    let b = Estimate::from_contributions(&all, 4.0, &CB, "b").unwrap();
    let m = Estimate::from_contributions(&ctrl, 4.0, &CM_REVERSED, "m").unwrap();
    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);

    // Identities: a + a doubles SE; -a preserves SE; -3*a triples SE; a + 10 preserves SE.
    let se_a = a.infer(&hc0).unwrap().std_error.unwrap();
    assert_close(
        a.try_add(&a)
            .unwrap()
            .infer(&hc0)
            .unwrap()
            .std_error
            .unwrap(),
        2.0 * se_a,
        "a+a SE",
    );
    assert_close(
        a.try_neg().unwrap().infer(&hc0).unwrap().std_error.unwrap(),
        se_a,
        "-a SE",
    );
    assert_close(
        a.try_mul_const(-3.0)
            .unwrap()
            .infer(&hc0)
            .unwrap()
            .std_error
            .unwrap(),
        3.0 * se_a,
        "-3a SE",
    );
    assert_close(
        a.try_add_const(10.0)
            .unwrap()
            .infer(&hc0)
            .unwrap()
            .std_error
            .unwrap(),
        se_a,
        "a+10 SE",
    );
    assert_close(a.try_rsub_const(10.0).unwrap().value(), 8.0, "10-a value");
    assert_close(
        a.try_rsub_const(10.0)
            .unwrap()
            .infer(&hc0)
            .unwrap()
            .std_error
            .unwrap(),
        se_a,
        "10-a SE",
    );

    // Product rule: (a * b) = 8, d_i = 4*c_a + 2*c_b.
    let prod = a.try_mul(&b).unwrap();
    assert_close(prod.value(), 8.0, "a*b");
    let expected_prod_var: f64 = CA
        .iter()
        .zip(CB.iter())
        .map(|(&u, &v)| (4.0 * u + 2.0 * v).powi(2))
        .sum();
    assert_close(
        prod.infer(&hc0).unwrap().std_error.unwrap().powi(2),
        expected_prod_var,
        "HC0 Var(a*b)",
    );

    // Central case-weight perturbation check (step eps = 1e-5) on lift = (b - a) / m.
    let t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let y7 = [4.0, 5.0, 8.0, 9.0, 6.0, 10.0, 10.0, 12.0];
    let late = [2.0, 4.0, 6.0, 5.0, 4.0, 9.0, 4.0, 6.0];
    let y30: Vec<f64> = y7.iter().zip(late.iter()).map(|(&x, &l)| x + l).collect();

    let eval_lift = |w: &[f64]| -> f64 {
        let wmean = |vals: &[f64], grp: f64| -> f64 {
            let mut num = 0.0;
            let mut den = 0.0;
            for i in 0..8 {
                if (t[i] - grp).abs() < 0.5 {
                    num += w[i] * vals[i];
                    den += w[i];
                }
            }
            num / den
        };
        let a_w = wmean(&y7, 1.0) - wmean(&y7, 0.0);
        let b_w = wmean(&y30, 1.0) - wmean(&y30, 0.0);
        let m_w = wmean(&late, 0.0);
        (b_w - a_w) / m_w
    };

    let eps = 1e-5;
    let mut fd_contribs = [0.0_f64; 8];
    for i in 0..8 {
        let mut wp = [1.0_f64; 8];
        let mut wm = [1.0_f64; 8];
        wp[i] += eps;
        wm[i] -= eps;
        fd_contribs[i] = (eval_lift(&wp) - eval_lift(&wm)) / (2.0 * eps);
    }
    let lift_fd = Estimate::from_contributions(&all, 0.5, &fd_contribs, "lift_fd").unwrap();
    let lift_alg = b.try_sub(&a).unwrap().try_div(&m).unwrap();
    // Analytic vs central finite-difference contributions agree within < 1e-7 (difference norm ~ 0).
    let deriv_gap = lift_alg.try_sub(&lift_fd).unwrap();
    let gap_se = deriv_gap.infer(&hc0).unwrap().std_error.unwrap();
    assert!(gap_se < 1e-7, "case-weight derivative mismatch: {gap_se:e}");

    // Deliberately flipping sign on `a` fails the joint HC0 variance check dramatically.
    let a_flipped =
        Estimate::from_contributions(&all, 2.0, &CA.map(|c| -c), "a_wrong_sign").unwrap();
    let wrong_var = b
        .try_sub(&a_flipped)
        .unwrap()
        .infer(&hc0)
        .unwrap()
        .std_error
        .unwrap()
        .powi(2);
    assert!((wrong_var - 11.0 / 8.0).abs() > 10.0);
}

#[test]
fn deferred_cr0_restriction_and_centering_diagnostics() {
    // Review Section 二.3 single-cluster-arm example:
    // clusters = [0,0,1,1,2,2,3,3], t = (cluster != 0), y = [1,3,3,5,5,7,7,9].
    // Slope = 4, HC0 var = 10/9, raw CR0 var = 8/9, cluster 0 is the entire control arm.
    let ids = [10, 11, 20, 21, 30, 31, 40, 41];
    let clusters = [0, 0, 1, 1, 2, 2, 3, 3];
    let contrib = [
        0.5,
        -0.5,
        -0.5,
        -1.0 / 6.0,
        -1.0 / 6.0,
        1.0 / 6.0,
        1.0 / 6.0,
        0.5,
    ];
    let sample = Sample::new(&ids, Some(&clusters)).expect("single-arm sample");
    let leaf = Estimate::from_contributions(&sample.rows(), 4.0, &contrib, "ols:y~t:t")
        .expect("leaf")
        .with_cr0_restriction(
            "control arm depends structurally on a single cluster (cluster 0)",
            1,
        )
        .expect("attach deferred CR0 restriction");

    // Point estimate and HC0 succeed cleanly (HC0 var = 10/9).
    let hc0_out = leaf
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .expect("HC0 succeeds");
    assert_eq!(hc0_out.status, InferenceStatus::Ok);
    assert_close(hc0_out.std_error.unwrap().powi(2), 10.0 / 9.0, "HC0 var");

    // CR0 infer & explain reject with InsufficientObservations (even after combining with another leaf).
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);
    assert!(matches!(
        leaf.infer(&cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));
    assert!(matches!(
        leaf.explain(&cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));

    let other = Estimate::from_contributions(&sample.rows(), 1.0, &CA, "other").unwrap();
    let combined = leaf.try_sub(&other).unwrap();
    assert!(matches!(
        combined.infer(&cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));

    // Deferred CR0 numerical uncertainty keeps point & HC0 intact, reports NumericalInstability
    // on CR0 (including after self-subtraction and * 0), never fabricates effective_clusters,
    // and yields to structural InsufficientObservations regardless of operand order.
    let uncertain = Estimate::from_contributions(&sample.rows(), 2.0, &CA, "uncertain")
        .unwrap()
        .with_cr0_numerical_uncertainty("borderline leave-one-cluster-out rank")
        .unwrap();
    let u_rest = uncertain
        .leaves()
        .next()
        .unwrap()
        .cr0_restriction
        .as_ref()
        .unwrap();
    assert_eq!(u_rest.effective_clusters(), None);
    assert_eq!(
        leaf.leaves()
            .next()
            .unwrap()
            .cr0_restriction
            .as_ref()
            .unwrap()
            .effective_clusters(),
        Some(1)
    );
    assert_eq!(
        uncertain
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .status,
        InferenceStatus::Ok
    );
    for derived in [
        uncertain.clone(),
        uncertain.try_sub(&uncertain).unwrap(),
        uncertain.try_mul_const(0.0).unwrap(),
    ] {
        assert!(matches!(
            derived.infer(&cr0),
            Err(SoError::NumericalInstability(_))
        ));
        assert!(matches!(
            derived.explain(&cr0),
            Err(SoError::NumericalInstability(_))
        ));
    }
    for ordered in [
        uncertain.try_add(&leaf).unwrap(),
        leaf.try_add(&uncertain).unwrap(),
    ] {
        assert!(matches!(
            ordered.infer(&cr0),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            ordered.explain(&cr0),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));
    }

    // Relative centering diagnostic: absent for all-zero leaf, exact ratio for nonzero leaf.
    let zero_leaf = Estimate::from_contributions(&sample.rows(), 3.0, &[0.0; 8], "const_leaf")
        .expect("zero leaf");
    let zl_info = zero_leaf.leaves().next().unwrap();
    assert!(zl_info.all_zero_contributions);
    assert!(zl_info.relative_centering_residual.is_none());
    let zl_exp = zero_leaf
        .explain(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    assert!(zl_exp.diagnostics.iter().any(|d| d.contains("all-zero")));

    let uncentered = Estimate::from_contributions(
        &sample.select(&[10, 11]).unwrap(),
        1.0,
        &[3.0, 4.0],
        "uncentered",
    )
    .unwrap();
    let uc_info = uncentered.leaves().next().unwrap();
    assert!(!uc_info.all_zero_contributions);
    assert_close(uc_info.centering_residual, 7.0, "centering residual");
    assert_close(
        uc_info.relative_centering_residual.unwrap(),
        7.0 / 5.0,
        "relative centering residual",
    );
}

#[test]
fn round2_quotient_cancellation_underflow_cross_bucket_tail_and_explain_parity() {
    let s4 = Sample::new(&[0, 1, 2, 3], Some(&[1, 2, 3, 4])).expect("4-unit sample");
    let leaf = |val: f64, c: f64| -> Estimate {
        Estimate::from_contributions(&s4.rows(), val, &[c, -c, c, -c], "leaf").expect("leaf")
    };
    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);

    // 1. Exact ratio a / (k * a) for k = 1..=1000 must be Degenerate (0 false non-degeneracies).
    let a = leaf(1.0, 0.125);
    for k in 1..=1000 {
        let b = a.try_mul_const(f64::from(k)).expect("k*a");
        for req in [hc0, cr0] {
            let out = a.try_div(&b).expect("a/(k*a)").infer(&req).expect("infer");
            assert_eq!(out.status, InferenceStatus::Degenerate, "k={k}");
            assert_eq!(out.std_error, Some(0.0));
            assert!(out.conf_int.is_none() && out.statistic.is_none());
            assert_eq!(out.denominator_checks.len(), 1);
        }
    }

    // 2. 1-ULP neighbor of 49/8 must NOT be clamped to zero.
    let v = 49.0_f64 / 8.0;
    for w in [v.next_up(), v.next_down()] {
        let b = leaf(49.0, w);
        let r = a
            .try_div(&b)
            .expect("div")
            .try_sub_const(1.0 / 49.0)
            .expect("shift")
            .infer(&hc0)
            .expect("infer");
        let expected_se = 2.0 * (v - w).abs() / (49.0 * 49.0);
        assert_eq!(r.status, InferenceStatus::Ok);
        assert!((r.std_error.expect("se") / expected_se - 1.0).abs() < 1e-13);
    }

    // 3. Intermediate underflow in k / d and leaf(k, 0) / d preserves exact derivative.
    let d = leaf(2.0_f64.powi(-500), 2.0_f64.powi(-503));
    let k = f64::from_bits(2);
    for r in [
        d.try_rdiv_const(k).expect("k/d"),
        leaf(k, 0.0).try_div(&d).expect("leaf(k,0)/d"),
    ] {
        let out = r.infer(&hc0).expect("infer");
        assert_eq!(out.status, InferenceStatus::Ok);
        assert_eq!(out.std_error, Some(2.0_f64.powi(-575)));
        assert_eq!(out.statistic, Some(4.0));
    }

    // 4. Nonzero scaling underflow fails explicitly rather than pretending exact cancellation.
    let min_leaf = leaf(0.0, f64::from_bits(1));
    assert_eq!(
        min_leaf
            .try_mul_const(0.0)
            .expect("0*a")
            .infer(&hc0)
            .expect("infer")
            .status,
        InferenceStatus::Degenerate
    );
    assert!(matches!(
        min_leaf.try_mul_const(0.5),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        min_leaf.try_div_const(2.0),
        Err(SoError::NumericalInstability(_))
    ));

    // 5. Cross-bucket cancellation (2^256 - 2^255 - 2^255 + 2^-950) preserves exact 2^-950
    //    and keeps 0/e stable -> Degenerate under CR0.
    let big = 2.0_f64.powi(256);
    let tiny = 2.0_f64.powi(-950);
    let x = [
        big,
        -big / 2.0,
        -big / 2.0,
        tiny,
        -big,
        big / 2.0,
        big / 2.0,
        -tiny,
    ];
    let s8 = Sample::new(&[0, 1, 2, 3, 4, 5, 6, 7], Some(&[0, 0, 0, 0, 1, 1, 1, 1])).unwrap();
    let cross = Estimate::from_contributions(&s8.rows(), 4.0 * tiny, &x, "cross").unwrap();
    let cross_cr0 = cross.try_rdiv_const(0.0).unwrap().infer(&cr0).unwrap();
    assert_eq!(cross_cr0.status, InferenceStatus::Degenerate);
    assert!(cross_cr0.denominator_checks[0].stable);

    // 6. Direct erfc avoids premature two-sided p-value underflow at z = 38.48.
    let tail_sub = leaf(38.48, 0.5).infer(&hc0).expect("z=38.48");
    assert_eq!(tail_sub.p_value, Some(f64::from_bits(1)));
    assert!(!tail_sub.p_value_underflow);

    // 7. infer and explain fail identically on unrepresentable z-statistic.
    let unrep = leaf(1.0, 1e-320);
    assert!(matches!(
        unrep.infer(&hc0),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        unrep.explain(&hc0),
        Err(SoError::NumericalInstability(_))
    ));

    // 8. Positive half-width collapsing both CI endpoints reports ci_resolution_loss and retains half_width.
    let collapsed = leaf(1e16, 0.125)
        .infer(&hc0.with_null(1e16))
        .expect("collapsed CI");
    assert_eq!(collapsed.status, InferenceStatus::Ok);
    assert!(collapsed.ci_resolution_loss);
    let hw = collapsed.half_width.expect("positive half_width");
    assert!((hw - norm_isf(0.025) * 0.25).abs() < 1e-12);
    let ci = collapsed.conf_int.expect("CI");
    assert_eq!(ci.lower, 1e16);
    assert_eq!(ci.upper, 1e16);
    assert!(
        collapsed
            .diagnostics
            .iter()
            .any(|d| d.contains("collapsed"))
    );
}

#[test]
fn round4_same_leaf_restriction_precedence_and_two_part_precision_boundaries() {
    let sample = Sample::new(&IDS, Some(&SITE)).expect("8-row sample");
    let rows = sample.rows();
    let hc = InferenceRequest::new(InferenceVcov::Hc0);
    let cr = InferenceRequest::new(InferenceVcov::Cr0);

    // 1. Same-leaf repeated CR0 restriction attachment preserves structural > numerical priority
    //    and smaller effective_clusters regardless of order, keeping HC0 unaffected.
    let base = Estimate::from_contributions(&rows, 2.0, &CA, "base").unwrap();
    let struct_then_num = base
        .with_cr0_restriction("structural", 1)
        .unwrap()
        .with_cr0_numerical_uncertainty("ambiguous")
        .unwrap();
    let num_then_struct = base
        .with_cr0_numerical_uncertainty("ambiguous")
        .unwrap()
        .with_cr0_restriction("structural", 1)
        .unwrap();
    for est in [&struct_then_num, &num_then_struct] {
        assert_eq!(est.infer(&hc).unwrap().status, InferenceStatus::Ok);
        assert!(matches!(
            est.infer(&cr),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            est.explain(&cr),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));
    }
    let zero_then_one = base
        .with_cr0_restriction("zero clusters", 0)
        .unwrap()
        .with_cr0_restriction("one cluster", 1)
        .unwrap();
    let one_then_zero = base
        .with_cr0_restriction("one cluster", 1)
        .unwrap()
        .with_cr0_restriction("zero clusters", 0)
        .unwrap();
    for est in [&zero_then_one, &one_then_zero] {
        assert!(matches!(
            est.infer(&cr),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 0,
                ..
            })
        ));
    }

    // 2. Three-tier scalar precision loss beyond two f64 limbs refuses precision-critical CR0
    //    synchronously on infer & explain while keeping large-SE HC0 available.
    let q = 2.0_f64.powi(-53);
    // Contributions have HC0 SE ~ 1.0 (large), CR0 SE = sqrt(2) * q (tiny):
    // cluster sums = [+q, -q, 0, 0] while within-cluster pairs are ±0.5.
    let c_mixed = [0.5 + q, -0.5, 0.5 - q, -0.5, 0.5, -0.5, 0.5, -0.5];
    let leaf = Estimate::from_contributions_two_part(&rows, 1.0, q, 0.0, &c_mixed, "mixed")
        .expect("two-part leaf");
    // 2-tier cancellation retains exact signal `q` for CR0.
    let two_tier = leaf.try_sub_const(1.0).unwrap();
    assert_eq!(two_tier.value(), q);
    let cr_ok = two_tier.infer(&cr).unwrap();
    assert_eq!(cr_ok.status, InferenceStatus::Ok);
    assert_close(
        cr_ok.statistic.unwrap(),
        std::f64::consts::FRAC_1_SQRT_2,
        "2-tier CR0 z",
    );

    // 3-tier round-trip `((leaf - 1 + 2^60) + 1) - 2^60 - 1` exceeds two f64 limbs (`err = q`).
    let big = 2.0_f64.powi(60);
    let three_tier = two_tier
        .try_add_const(big)
        .unwrap()
        .try_add_const(1.0)
        .unwrap()
        .try_sub_const(big)
        .unwrap()
        .try_sub_const(1.0)
        .unwrap();
    // Large-SE HC0 remains available because `q << 1e-3 * SE_HC0`.
    assert_eq!(three_tier.infer(&hc).unwrap().status, InferenceStatus::Ok);
    // Tiny-SE CR0 (`SE = sqrt(2) * q`) refuses synchronously on infer and explain.
    assert!(matches!(
        three_tier.infer(&cr),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        three_tier.explain(&cr),
        Err(SoError::NumericalInstability(_))
    ));

    // 3. Two-part denominator stability resolves `|threshold + quarter_ulp| > threshold` cleanly
    //    even though `d.value() == threshold` in single f64 (independent of LSB parity under RNE),
    //    while exact `threshold` stays unstable.
    let z95 = norm_isf(0.025);
    let exact_se = 0.5_f64; // l2_norm([0.25, -0.25, 0.25, -0.25]) == 0.5 exactly
    let threshold = z95 * exact_se; // in (0.5, 1.0), so 1 ULP is 2^-53 and 0.25 ULP is 2^-55
    let quarter_ulp = 2.0_f64.powi(-55);
    let d_two_part = Estimate::from_contributions_two_part(
        &rows,
        threshold,
        quarter_ulp,
        0.0,
        &[0.25, -0.25, 0.25, -0.25, 0.0, 0.0, 0.0, 0.0],
        "denom_threshold_plus_quarter_ulp",
    )
    .unwrap();
    assert_eq!(d_two_part.value(), threshold);
    let ratio = base.try_div(&d_two_part).unwrap();
    let r_out = ratio.infer(&hc).unwrap();
    assert_eq!(r_out.status, InferenceStatus::Ok);
    assert!(r_out.denominator_checks[0].stable);

    // Exact boundary `|threshold + 0.0| == z * SE` stays unstable.
    let d_exact_edge = Estimate::from_contributions(
        &rows,
        threshold,
        &[0.25, -0.25, 0.25, -0.25, 0.0, 0.0, 0.0, 0.0],
        "denom_threshold",
    )
    .unwrap();
    assert_eq!(
        base.try_div(&d_exact_edge)
            .unwrap()
            .infer(&hc)
            .unwrap()
            .status,
        InferenceStatus::UnstableDenominator
    );

    // 4. Review 5 P3: minimum positive/negative subnormal constant divisor `±2^-1074` with
    //    `b_err == 0` must succeed (not hit `0 >= 0.5 * 2^-1074 == 0`), while `2 * b_err == |b|`
    //    at the exact boundary refuses with NumericalInstability.
    let s2 = Sample::new(&[1, 2], None).unwrap();
    let r2 = s2.rows();
    for sign in [1.0_f64, -1.0_f64] {
        for bits in [1_u64, 2] {
            let k = sign * f64::from_bits(bits);
            let e = Estimate::from_contributions(&r2, k, &[-k, k], "subnormal").unwrap();
            let q_out = e.try_div_const(k).unwrap().infer(&hc).unwrap();
            assert_eq!(q_out.status, InferenceStatus::Ok);
            assert_close(q_out.estimate, 1.0, "subnormal divided point");
            assert_close(
                q_out.std_error.unwrap(),
                std::f64::consts::SQRT_2,
                "subnormal divided SE",
            );
        }
    }
    // Exact boundary `2 * b_err == |b|` refuses division.
    let num = Estimate::from_contributions(&r2, 1.0, &[0.1, -0.1], "num").unwrap();
    let den_boundary =
        Estimate::from_contributions_two_part(&r2, 2.0, 0.0, 1.0, &[0.1, -0.1], "den_err").unwrap();
    assert!(matches!(
        num.try_div(&den_boundary),
        Err(SoError::NumericalInstability(_))
    ));
    let den_huge_err =
        Estimate::from_contributions_two_part(&r2, 2.0, 0.0, f64::MAX, &[0.1, -0.1], "den_max")
            .unwrap();
    assert!(matches!(
        num.try_div(&den_huge_err),
        Err(SoError::NumericalInstability(_))
    ));
}

#[test]
fn phase2_same_selection_stage_identity_dedup_and_cr0_lattice_merge() {
    use so_infer::{Cr0RestrictionKind, StageIdentity};

    let sample = Sample::new(&IDS, Some(&SITE)).expect("8-unit sample");
    let full = sample.rows();
    let full_mapped = sample.select(&IDS).expect("mapped full");
    let reversed = sample
        .select(&[55, 4, 88, 23, 18, 70, 9, 41])
        .expect("reversed");
    let sub1 = sample.select(&[18, 9, 70, 41]).expect("sub1");
    let sub1_dup = sample.select(&[18, 9, 70, 41]).expect("sub1 dup");
    let sub1_reordered = sample.select(&[41, 70, 9, 18]).expect("sub1 reordered");
    let other_sample = Sample::new(&IDS, Some(&SITE)).expect("other root");

    assert!(full.same_selection(&full));
    assert!(full.same_selection(&full_mapped));
    assert!(full_mapped.same_selection(&full));
    assert!(!full.same_selection(&reversed));
    assert!(sub1.same_selection(&sub1_dup));
    assert!(!sub1.same_selection(&sub1_reordered));
    assert!(!full.same_selection(&other_sample.rows()));

    // Shared StageIdentity deduplicates provenance across branches while preserving BOTH
    // numerical paths AND lattice-merging any direction-specific CR0 restriction.
    let stage = StageIdentity::new();
    let stage_clone = stage.clone();
    let other_stage = StageIdentity::new();
    assert!(stage.same_stage(&stage_clone));
    assert!(!stage.same_stage(&other_stage));

    let up_a = Estimate::from_upstream_pullback(&full, &stage, &[0.1; 8], "stage1").unwrap();
    let up_b_restricted =
        Estimate::from_upstream_pullback(&full, &stage_clone, &[0.2; 8], "stage1")
            .unwrap()
            .with_cr0_restriction("direction b depends on single cluster", 1)
            .unwrap();

    let loc_a = Estimate::from_contributions(&sub1, 2.0, &[0.25, -0.25, 0.5, -0.5], "a").unwrap();
    let loc_b = Estimate::from_contributions(&sub1, 5.0, &[-0.25, 0.25, 0.25, -0.25], "b").unwrap();

    let a = loc_a.try_add_upstream(&up_a).unwrap();
    let b = loc_b.try_add_upstream(&up_b_restricted).unwrap();
    assert_eq!(a.label(), "a");
    assert_eq!(b.label(), "b");
    assert_eq!(a.leaves().len(), 2);
    assert_eq!(b.leaves().len(), 2);

    // Combine b - a: 3 leaves (stage1 deduplicated, a, b), numerical upstream path = 0.2 - 0.1 = 0.1,
    // and CR0 restriction from branch b survives on the merged stage1 leaf!
    let diff = b.try_sub(&a).unwrap();
    assert_eq!(diff.leaves().len(), 3);
    assert_eq!(diff.support_len(), 8);
    let stage_leaf = diff
        .leaves()
        .find(|l| l.label == "stage1")
        .expect("stage1 leaf present");
    assert_eq!(
        stage_leaf.cr0_restriction.as_ref().map(|r| r.kind),
        Some(Cr0RestrictionKind::InsufficientIndependentClusters {
            effective_clusters: 1
        })
    );
    // HC0 succeeds, CR0 fails with InsufficientObservations.
    assert_eq!(
        diff.infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .status,
        InferenceStatus::Ok
    );
    assert!(matches!(
        diff.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));

    // Trying to pass a nonzero estimate to `try_add_upstream` fails explicitly.
    assert!(matches!(
        loc_a.try_add_upstream(&loc_b),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn shared_stage_identity_merge_active_clusters_and_centering_are_commutative() {
    use so_infer::{GeneratedColumn, Rows, StageIdentity, UpstreamPullback};
    use std::sync::Arc;

    // 1. Shared StageIdentity attached to a 2-cluster selection on one branch and a 1-cluster
    //    selection on another branch must merge `active_clusters` and `selected_count`
    //    commutatively via `min`, rejecting CR0 regardless of operand order.
    let sample = Sample::new(&[1, 2, 3, 4], Some(&[0, 0, 1, 1])).expect("4-unit sample");
    let rows_2c = sample.rows();
    let rows_1c = sample.select(&[1, 2]).expect("single-cluster subset");
    let stage = StageIdentity::new();

    let u_2c =
        Estimate::from_upstream_pullback(&rows_2c, &stage, &[0.1, -0.1, 0.1, -0.1], "ext").unwrap();
    let u_1c = Estimate::from_upstream_pullback(&rows_1c, &stage, &[0.1, -0.1], "ext").unwrap();

    let e1 = Estimate::from_contributions(&rows_2c, 2.0, &[0.2, -0.2, 0.3, -0.3], "e1").unwrap();
    let e2 = Estimate::from_contributions(&rows_2c, 3.0, &[-0.1, 0.1, 0.2, -0.2], "e2").unwrap();
    let b1 = e1.try_add_upstream(&u_2c).unwrap();
    let b2 = e2.try_add_upstream(&u_1c).unwrap();

    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);
    let ab = b1.try_add(&b2).unwrap();
    let ba = b2.try_add(&b1).unwrap();

    for combo in [&ab, &ba] {
        assert_eq!(combo.infer(&hc0).unwrap().status, InferenceStatus::Ok);
        assert!(matches!(
            combo.infer(&cr0),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            combo.explain(&cr0),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));
        let ext_leaf = combo
            .leaves()
            .find(|l| l.label == "ext")
            .expect("merged ext leaf");
        assert_eq!(ext_leaf.active_clusters, Some(1));
        assert_eq!(ext_leaf.selected_count, 2);
    }

    // 2. Deterministic tie-breaking on equal-magnitude opposite-sign `centering_residual`.
    let stage_tie = StageIdentity::new();
    let u_pos =
        Estimate::from_upstream_pullback(&rows_2c, &stage_tie, &[0.25, 0.0, 0.0, 0.0], "tie")
            .unwrap();
    let u_neg =
        Estimate::from_upstream_pullback(&rows_2c, &stage_tie, &[-0.25, 0.0, 0.0, 0.0], "tie")
            .unwrap();
    let p_branch = e1.try_add_upstream(&u_pos).unwrap();
    let n_branch = e2.try_add_upstream(&u_neg).unwrap();
    let pn_leaf = p_branch
        .try_add(&n_branch)
        .unwrap()
        .leaves()
        .find(|l| l.label == "tie")
        .unwrap()
        .clone();
    let np_leaf = n_branch
        .try_add(&p_branch)
        .unwrap()
        .leaves()
        .find(|l| l.label == "tie")
        .unwrap()
        .clone();
    assert_eq!(pn_leaf.centering_residual, np_leaf.centering_residual);
    assert_close(pn_leaf.centering_residual, 0.25, "positive tie-break");

    // 3. GeneratedColumn::new_two_part normalization, zero-lo collapse, and validation.
    struct ZeroPullback {
        rows: Rows,
        stage: StageIdentity,
    }
    impl UpstreamPullback for ZeroPullback {
        fn pullback(&self, _adjoint: &[f64]) -> so_core::SoResult<Estimate> {
            Estimate::from_upstream_pullback(
                &self.rows,
                &self.stage,
                &vec![0.0; self.rows.len()],
                "zero",
            )
        }
    }
    let pb: Arc<dyn UpstreamPullback> = Arc::new(ZeroPullback {
        rows: rows_2c.clone(),
        stage: StageIdentity::new(),
    });
    let b53 = 2.0_f64.powi(53);

    // All-zero `values_lo` collapses to `None` while retaining `err_bound`.
    let collapsed = GeneratedColumn::new_two_part(
        rows_2c.clone(),
        vec![1.0, 2.0, 3.0, 4.0],
        Some(vec![0.0; 4]),
        1e-12,
        "collapsed",
        Arc::clone(&pb),
    )
    .unwrap();
    assert!(collapsed.values_lo().is_none());
    assert_eq!(collapsed.err_bound(), 1e-12);

    // Nonzero `values_lo` is normalized via TwoSum and preserved.
    let two_part = GeneratedColumn::new_two_part(
        rows_2c.clone(),
        vec![b53, b53, b53, b53],
        Some(vec![1.0, 1.0, 1.0, 1.0]),
        0.0,
        "two_part",
        Arc::clone(&pb),
    )
    .unwrap();
    assert_eq!(two_part.values(), &[b53, b53, b53, b53]);
    assert_eq!(two_part.values_lo(), Some(&[1.0, 1.0, 1.0, 1.0][..]));
    assert_eq!(two_part.err_bound(), 0.0);

    // Invalid err_bound or mismatched/non-finite values_lo fail loudly.
    assert!(matches!(
        GeneratedColumn::new_two_part(
            rows_2c.clone(),
            vec![1.0, 2.0, 3.0, 4.0],
            None,
            -1e-12,
            "neg_err",
            Arc::clone(&pb),
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        GeneratedColumn::new_two_part(
            rows_2c.clone(),
            vec![1.0, 2.0, 3.0, 4.0],
            None,
            f64::NAN,
            "nan_err",
            Arc::clone(&pb),
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        GeneratedColumn::new_two_part(
            rows_2c.clone(),
            vec![1.0, 2.0, 3.0, 4.0],
            Some(vec![0.0; 3]),
            0.0,
            "bad_len",
            Arc::clone(&pb),
        ),
        Err(SoError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        GeneratedColumn::new_two_part(
            rows_2c,
            vec![1.0, 2.0, 3.0, 4.0],
            Some(vec![0.0, f64::INFINITY, 0.0, 0.0]),
            0.0,
            "inf_lo",
            pb,
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
}
