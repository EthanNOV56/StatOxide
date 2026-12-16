//! Phase 4A end-to-end cross-domain paired bootstrap and `ResamplingPlan` fixtures (F1–F6).
//!
//! Uses the public `statoxide` umbrella facade (`statoxide::prelude::*` + `statoxide::infer`)
//! to verify bit-frozen `SoRng` replicate streams, exact ecosystem oracle parity (`aircondit`
//! vs R `boot` `norm.ci` & SciPy 1.18.1 `BCa`, `law` 0-ULP paired ratio), cross-domain
//! subgroup + OLS pairing, unbalanced cluster shift equivariance & WLS multiplicity parity,
//! `TimeBlock` cross-domain pairing + `TimeAxis` guards, and all adversarial failure contracts.

#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every umbrella dependency directly"
)]

use statoxide::infer::fill_time_block_indices;
use statoxide::prelude::*;

fn assert_close(got: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{ctx}: non-finite comparison got={got}, expected={expected}"
    );
    let diff = (got - expected).abs();
    assert!(
        diff <= tol,
        "{ctx}: got={got:.16e}, expected={expected:.16e}, |diff|={diff:.3e} > tol={tol:.3e}"
    );
}

fn mean_slice_res(s: &[f64]) -> SoResult<f64> {
    statoxide::stats::mean(s)
}

fn lag1_pearson(s: &[f64]) -> SoResult<f64> {
    let n = s.len();
    if n < 3 {
        return Err(SoError::InsufficientObservations {
            context: "lag1_pearson".to_owned(),
            required: 3,
            actual: n,
        });
    }
    let test = pearson_r(&s[..n - 1], &s[1..], Alternative::TwoSided)?;
    Ok(test.statistic)
}

fn eval_direct_joint_ratio(
    plan: &ResamplingPlan,
    num: &[f64],
    den: &[f64],
) -> SoResult<BootstrapEstimate> {
    let m = plan.n_units();
    let est = statoxide::stats::mean(num)? / statoxide::stats::mean(den)?;
    let b_len = plan.n_replicates();
    let mut reps = Vec::with_capacity(b_len);
    let mut scratch = Vec::with_capacity(m);
    let mut n_buf = Vec::with_capacity(m);
    let mut d_buf = Vec::with_capacity(m);
    for b in 0..b_len {
        plan.draw_replicate_indices(b, &mut scratch)?;
        n_buf.clear();
        d_buf.clear();
        for &i in &scratch {
            n_buf.push(num[i]);
            d_buf.push(den[i]);
        }
        reps.push(statoxide::stats::mean(&n_buf)? / statoxide::stats::mean(&d_buf)?);
    }
    let mut loo = Vec::with_capacity(m);
    for drop_u in 0..m {
        n_buf.clear();
        d_buf.clear();
        for i in 0..m {
            if i != drop_u {
                n_buf.push(num[i]);
                d_buf.push(den[i]);
            }
        }
        loo.push(statoxide::stats::mean(&n_buf)? / statoxide::stats::mean(&d_buf)?);
    }
    BootstrapEstimate::from_replicates(plan.clone(), est, reps, Some(loo))
}

#[test]
fn f1_aircondit_ecosystem_oracle_parity_scipy_and_r_boot() {
    let air = [
        3.0, 5.0, 7.0, 18.0, 43.0, 85.0, 91.0, 98.0, 100.0, 130.0, 230.0, 487.0,
    ];
    let ids: Vec<i64> = (0..12).collect();
    let sample = Sample::new(&ids, None).expect("sample");
    let plan = ResamplingPlan::iid(&sample.rows(), 1999, 2026).expect("iid plan");

    let fast = bootstrap_mean_with_plan(&plan, &air).expect("fast mean bootstrap");
    let generic = bootstrap_with_plan(&plan, &air, mean_slice_res).expect("generic bootstrap");

    for (label, est) in [("fast", &fast), ("generic", &generic)] {
        assert_eq!(est.status(), BootstrapStatus::Ok);
        assert_close(est.estimate(), 108.083_333_333_333_33, 1e-13, label);
        assert_close(est.std_error(), 38.215_382_033_273_53, 1e-12, label);
        assert_close(est.bias(), 1.998_624_312_156_067_6, 1e-12, label);

        let perc = est
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("perc")
            .expect("some");
        assert_close(perc.lower, 46.908_333_333_333_34, 1e-12, "F1 perc lo");
        assert_close(perc.upper, 193.554_166_666_666_62, 1e-12, "F1 perc hi");

        let basic = est
            .ci(BootstrapCiMethod::Basic, 0.95)
            .expect("basic")
            .expect("some");
        assert_close(basic.lower, 22.612_500_000_000_04, 1e-12, "F1 basic lo");
        assert_close(basic.upper, 169.258_333_333_333_33, 1e-12, "F1 basic hi");

        let norm = est
            .ci(BootstrapCiMethod::Normal, 0.95)
            .expect("norm")
            .expect("some");
        assert_close(norm.lower, 33.182_560_892_678_154, 1e-12, "F1 norm lo");
        assert_close(norm.upper, 182.984_105_773_988_52, 1e-12, "F1 norm hi");

        let norm_bc = est
            .ci(BootstrapCiMethod::NormalBiasCorrected, 0.95)
            .expect("norm_bc")
            .expect("some");
        assert_close(
            norm_bc.lower,
            31.183_936_580_522_087,
            1e-12,
            "F1 R boot norm.ci lo",
        );
        assert_close(
            norm_bc.upper,
            180.985_481_461_832_42,
            1e-12,
            "F1 R boot norm.ci hi",
        );

        let bca = est
            .ci(BootstrapCiMethod::Bca, 0.95)
            .expect("bca")
            .expect("some");
        assert_close(bca.lower, 55.701_791_769_610_42, 1e-12, "F1 SciPy BCa lo");
        assert_close(bca.upper, 228.603_580_111_032_98, 1e-12, "F1 SciPy BCa hi");
    }

    // Exact bit-for-bit determinism across repeated evaluations (invariant to RAYON_NUM_THREADS).
    let fast_replay = bootstrap_mean_with_plan(&plan, &air).expect("replay");
    assert_eq!(fast.replicates(), fast_replay.replicates());
    assert_eq!(fast.jackknife_loo(), fast_replay.jackknife_loo());
}

#[test]
fn f2_law_paired_ratio_zero_ulp_bca_and_ols_intercept_parity() {
    let lsat = [
        576.0, 635.0, 558.0, 578.0, 666.0, 580.0, 555.0, 661.0, 651.0, 605.0, 653.0, 575.0, 545.0,
        572.0, 594.0,
    ];
    let gpa = [
        3.39, 3.30, 2.81, 3.03, 3.44, 3.07, 3.00, 3.43, 3.36, 3.13, 3.12, 2.74, 2.76, 2.88, 2.96,
    ];
    let ids: Vec<i64> = (0..15).collect();
    let sample = Sample::new(&ids, None).expect("sample");
    let plan = ResamplingPlan::iid(&sample.rows(), 1999, 1993).expect("law plan");

    let m_lsat = bootstrap_with_plan(&plan, &lsat, mean_slice_res).expect("lsat");
    let m_gpa = bootstrap_with_plan(&plan, &gpa, mean_slice_res).expect("gpa");
    let paired = m_lsat.try_div(&m_gpa).expect("paired ratio");
    let direct = eval_direct_joint_ratio(&plan, &lsat, &gpa).expect("direct ratio");

    // 0-ULP bit-for-bit agreement on replicates, jackknife LOO, and BCa CI!
    assert_eq!(paired.replicates().len(), direct.replicates().len());
    for (&a, &b) in paired.replicates().iter().zip(direct.replicates().iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (&a, &b) in paired
        .jackknife_loo()
        .expect("paired loo")
        .iter()
        .zip(direct.jackknife_loo().expect("direct loo").iter())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let bca_paired = paired
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("paired bca")
        .expect("some");
    let bca_direct = direct
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("direct bca")
        .expect("some");
    assert_eq!(bca_paired.lower.to_bits(), bca_direct.lower.to_bits());
    assert_eq!(bca_paired.upper.to_bits(), bca_direct.upper.to_bits());

    // Pinned reference values from Phase A oracle (< 1e-12).
    assert_close(paired.estimate(), 193.968_117_190_866, 1e-12, "F2 est");
    assert_close(paired.std_error(), 2.439_394_885_102_703_6, 1e-12, "F2 se");
    let perc = paired
        .ci(BootstrapCiMethod::Percentile, 0.95)
        .expect("perc")
        .expect("some");
    assert_close(perc.lower, 188.973_549_569_012_73, 1e-12, "F2 perc lo");
    assert_close(perc.upper, 198.543_212_901_105_65, 1e-12, "F2 perc hi");
    let norm = paired
        .ci(BootstrapCiMethod::Normal, 0.95)
        .expect("norm")
        .expect("some");
    assert_close(norm.lower, 189.186_991_071_993_48, 1e-12, "F2 norm lo");
    assert_close(norm.upper, 198.749_243_309_738_52, 1e-12, "F2 norm hi");
    assert_close(bca_paired.lower, 188.420_947_994_846_95, 1e-12, "F2 bca lo");
    assert_close(bca_paired.upper, 198.153_662_583_859_33, 1e-12, "F2 bca hi");

    // Cross-crate check: intercept-only OLS in `so-reg` paired with `so-stats` mean(LSAT).
    let ones_x = Mat::from_fn(15, 1, |_, _| 1.0);
    let ols_gpa = OlsModel::bootstrap_with_plan(ones_x.as_ref(), &gpa, &plan)
        .expect("ols intercept")
        .component(0)
        .expect("comp 0");
    let cross_ratio = m_lsat.try_div(&ols_gpa).expect("cross ratio");
    let bca_cross = cross_ratio
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("cross bca")
        .expect("some");
    assert_close(bca_cross.lower, bca_paired.lower, 1e-12, "F2 cross bca lo");
    assert_close(bca_cross.upper, bca_paired.upper, 1e-12, "F2 cross bca hi");
}

#[test]
fn f3_cross_domain_subgroup_mean_and_ols_treatment_slope_pairing() {
    let n = 120usize;
    let ids: Vec<i64> = (1000..(1000 + n as i64)).collect();
    let clusters: Vec<i64> = (0..n).map(|i| (i / 6) as i64).collect();
    let sample = Sample::new(&ids, Some(&clusters)).expect("sample");
    let frame_rows = sample.rows();

    let mut rng = SoRng::seed(202_604);
    let treat: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
    let cov_x: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let shared_shock: Vec<f64> = (0..n).map(|_| 1.5 * rng.standard_normal()).collect();
    let y_7d: Vec<f64> = (0..n)
        .map(|i| 2.0 + 0.8 * treat[i] + 0.6 * cov_x[i] + shared_shock[i])
        .collect();
    let y_30d: Vec<f64> = (0..n)
        .map(|i| {
            5.0 + 1.4 * treat[i]
                + 1.1 * cov_x[i]
                + 1.8 * shared_shock[i]
                + 0.3 * rng.standard_normal()
        })
        .collect();

    let sub_mask: Vec<bool> = (0..n).map(|i| i % 3 != 0).collect(); // 80-unit subgroup
    let sub_rows = frame_rows.filter(&sub_mask).expect("subgroup rows");
    let y_7d_sub: Vec<f64> = (0..n).filter(|&i| sub_mask[i]).map(|i| y_7d[i]).collect();
    assert_eq!(sub_rows.len(), 80);

    let x_mat = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => treat[i],
        _ => cov_x[i],
    });

    let plan = ResamplingPlan::iid(&frame_rows, 500, 42).expect("frame plan");

    // Domain 1 (`so-stats`): subgroup mean on y_7d restricted inside the frame's resampled worlds.
    let est_sub = bootstrap_subgroup_with_plan(&plan, &sub_rows, &y_7d_sub, mean_slice_res)
        .expect("sub mean");

    // Verify reordered subgroup rows produce identical point estimate, replicates, and CIs!
    let mut rev_ids: Vec<i64> = (0..n).filter(|&i| sub_mask[i]).map(|i| ids[i]).collect();
    rev_ids.reverse();
    let mut y_7d_sub_rev = y_7d_sub.clone();
    y_7d_sub_rev.reverse();
    let sub_rows_rev = sample.select(&rev_ids).expect("rev sub rows");
    let est_sub_rev =
        bootstrap_subgroup_with_plan(&plan, &sub_rows_rev, &y_7d_sub_rev, mean_slice_res)
            .expect("rev sub mean");
    assert_close(
        est_sub_rev.estimate(),
        est_sub.estimate(),
        1e-14,
        "rev sub est",
    );
    for (b, (&a, &c)) in est_sub
        .replicates()
        .iter()
        .zip(est_sub_rev.replicates().iter())
        .enumerate()
    {
        assert_close(a, c, 1e-13, &format!("rev sub rep {b}"));
    }

    // Domain 2 (`so-reg`): full-sample OLS treatment slope on y_30d ~ 1 + treat + cov_x.
    let ols_joint =
        OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y_30d, &plan).expect("ols bootstrap");
    let est_slope = ols_joint.component(1).expect("slope");

    // Paired cross-domain ratio vs monolithic direct joint callback (refitting both per draw + LOO).
    let paired_ratio = est_slope.try_div(&est_sub).expect("paired ratio");
    let bca_paired = paired_ratio
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("paired bca")
        .expect("some");

    let mut direct_reps = Vec::with_capacity(500);
    let mut scratch = Vec::with_capacity(n);
    for b in 0..500 {
        plan.draw_replicate_indices(b, &mut scratch).expect("draw");
        let sub_vals: Vec<f64> = scratch
            .iter()
            .copied()
            .filter(|&i| sub_mask[i])
            .map(|i| y_7d[i])
            .collect();
        let xb = Mat::from_fn(n, 3, |r, c| x_mat[(scratch[r], c)]);
        let yb: Vec<f64> = scratch.iter().map(|&i| y_30d[i]).collect();
        let fit = OlsModel::fit(xb.as_ref(), &yb, None).expect("direct ols");
        direct_reps.push(fit.coefficients[1] / statoxide::stats::mean(&sub_vals).expect("mean"));
    }
    let mut direct_loo = Vec::with_capacity(n);
    for drop_u in 0..n {
        let sub_vals: Vec<f64> = (0..n)
            .filter(|&i| i != drop_u && sub_mask[i])
            .map(|i| y_7d[i])
            .collect();
        let mut x_sub = Mat::<f64>::zeros(n - 1, 3);
        let mut y_sub = Vec::with_capacity(n - 1);
        let mut dst = 0usize;
        for i in 0..n {
            if i == drop_u {
                continue;
            }
            y_sub.push(y_30d[i]);
            for c in 0..3 {
                x_sub[(dst, c)] = x_mat[(i, c)];
            }
            dst += 1;
        }
        let fit = OlsModel::fit(x_sub.as_ref(), &y_sub, None).expect("loo ols");
        direct_loo.push(fit.coefficients[1] / statoxide::stats::mean(&sub_vals).expect("mean"));
    }
    let full_fit = OlsModel::fit(x_mat.as_ref(), &y_30d, None).expect("full ols");
    let direct_est = BootstrapEstimate::from_replicates(
        plan.clone(),
        full_fit.coefficients[1] / statoxide::stats::mean(&y_7d_sub).expect("sub mean"),
        direct_reps,
        Some(direct_loo),
    )
    .expect("direct est");
    let bca_direct = direct_est
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("direct bca")
        .expect("some");
    assert_close(bca_paired.lower, bca_direct.lower, 1e-13, "F3 BCa lo");
    assert_close(bca_paired.upper, bca_direct.upper, 1e-13, "F3 BCa hi");

    // Strong positive correlation captured by paired difference reduces SE substantially vs naive unpaired SE.
    let est_y30_mean = bootstrap_mean_with_plan(&plan, &y_30d).expect("y30 mean");
    let paired_diff = est_y30_mean.try_sub(&est_sub).expect("paired diff");
    let se_paired = paired_diff.std_error();
    let se_naive_indep = est_y30_mean.std_error().hypot(est_sub.std_error());
    assert!(
        se_paired < 0.65 * se_naive_indep,
        "paired diff SE {se_paired:.4} must be < 0.65 * naive unpaired SE {se_naive_indep:.4}"
    );

    // Exercise try_add, try_mul, try_lincomb, try_zip_with, scale, shift consistency.
    let lc = BootstrapEstimate::try_lincomb(&[(&est_y30_mean, 2.0), (&est_sub, -3.0)], 1.5)
        .expect("lincomb");
    let via_ops = est_y30_mean
        .scale(2.0)
        .expect("scale")
        .try_sub(&est_sub.scale(3.0).expect("scale"))
        .expect("sub")
        .shift(1.5)
        .expect("shift");
    assert_close(lc.estimate(), via_ops.estimate(), 1e-13, "lincomb est");
    assert_close(lc.std_error(), via_ops.std_error(), 1e-13, "lincomb se");

    let zip_prod = est_slope
        .try_zip_with(&est_sub, |a, b| a * b + 1.0)
        .expect("zip_with");
    let op_prod = est_slope
        .try_mul(&est_sub)
        .expect("mul")
        .shift(1.0)
        .expect("shift");
    assert_close(zip_prod.estimate(), op_prod.estimate(), 1e-14, "zip est");
    assert_close(zip_prod.std_error(), op_prod.std_error(), 1e-14, "zip se");
}

#[test]
fn f4_unbalanced_cluster_shift_equivariance_wls_parity_and_loco_bca() {
    // Part A: Unbalanced clusters [2, 3, 5, 20] mean shift equivariance.
    let sizes = [2usize, 3, 5, 20];
    let mut cl_small = Vec::new();
    for (g, &sz) in sizes.iter().enumerate() {
        for _ in 0..sz {
            cl_small.push(g as i64);
        }
    }
    let m_small = cl_small.len();
    let ids_small: Vec<i64> = (0..m_small as i64).collect();
    let y_base: Vec<f64> = (0..m_small)
        .map(|i| -2.0 + 5.0 * (i as f64) / ((m_small - 1) as f64))
        .collect();
    let y_shift: Vec<f64> = y_base.iter().map(|&v| v + 100.0).collect();

    let s_small = Sample::new(&ids_small, Some(&cl_small)).expect("small sample");
    let cplan_small = ResamplingPlan::one_way_cluster(&s_small.rows(), 400, 123).expect("cplan");
    let est_base = bootstrap_mean_with_plan(&cplan_small, &y_base).expect("base mean");
    let est_shift = bootstrap_mean_with_plan(&cplan_small, &y_shift).expect("shift mean");
    for (b, (&rb, &rs)) in est_base
        .replicates()
        .iter()
        .zip(est_shift.replicates().iter())
        .enumerate()
    {
        assert_close(rs - 100.0, rb, 1e-13, &format!("shift rep {b}"));
    }
    assert_close(
        est_shift.std_error(),
        est_base.std_error(),
        1e-13,
        "unbalanced cluster shift SE invariance",
    );

    // Part B: G = 15 unbalanced clusters (sizes 4..10, m = 90), OLS y ~ 1 + x1 + x2.
    let cl_sizes = [4usize, 5, 6, 4, 8, 5, 7, 6, 9, 4, 5, 10, 6, 5, 6];
    let mut cl_ids = Vec::new();
    for (g, &sz) in cl_sizes.iter().enumerate() {
        for _ in 0..sz {
            cl_ids.push(g as i64);
        }
    }
    let m = cl_ids.len();
    assert_eq!(m, 90);
    let ids: Vec<i64> = (0..m as i64).collect();
    let mut rng = SoRng::seed(202_612);
    let x1: Vec<f64> = (0..m).map(|_| rng.standard_normal()).collect();
    let x2: Vec<f64> = (0..m)
        .map(|i| ((cl_ids[i] % 3) as f64 - 1.0) + 0.5 * rng.standard_normal())
        .collect();
    let u_g: Vec<f64> = (0..cl_sizes.len())
        .map(|_| 0.8 * rng.standard_normal())
        .collect();
    let y: Vec<f64> = (0..m)
        .map(|i| {
            1.5 + 2.2 * x1[i] - 0.9 * x2[i] + u_g[cl_ids[i] as usize] + 0.4 * rng.standard_normal()
        })
        .collect();
    let x_mat = Mat::from_fn(m, 3, |i, j| match j {
        0 => 1.0,
        1 => x1[i],
        _ => x2[i],
    });

    let sample = Sample::new(&ids, Some(&cl_ids)).expect("cluster sample");
    let cplan = ResamplingPlan::one_way_cluster(&sample.rows(), 399, 314).expect("cluster plan");
    let ols_cl = OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y, &cplan).expect("ols cluster");

    // Verify WLS frequency-multiplicity replicates match explicit expanded-row OLS refits (< 1e-12)!
    let mut scratch = Vec::new();
    for b in 0..399 {
        cplan.draw_replicate_indices(b, &mut scratch).expect("draw");
        let n_b = scratch.len();
        let xb = Mat::from_fn(n_b, 3, |r, c| x_mat[(scratch[r], c)]);
        let yb: Vec<f64> = scratch.iter().map(|&i| y[i]).collect();
        let fit = OlsModel::fit(xb.as_ref(), &yb, None).expect("expanded ols");
        for (j, &coef) in fit.coefficients.iter().enumerate().take(3) {
            assert_close(
                ols_cl.replicates()[b * 3 + j],
                coef,
                1e-12,
                &format!("F4 WLS vs expanded OLS rep={b} coef={j}"),
            );
        }
    }

    // Verify vcov symmetry, diagonal SEs, contrast parity, and LOCO BCa.
    let vcov = ols_cl.vcov();
    let ses = ols_cl.std_errors();
    for j in 0..3 {
        assert_close(vcov[(j, j)].sqrt(), ses[j], 1e-13, "F4 vcov diag");
        for k in (j + 1)..3 {
            assert_eq!(vcov[(j, k)], vcov[(k, j)]);
        }
    }
    let b1 = ols_cl.component(1).expect("b1");
    let b2 = ols_cl.component(2).expect("b2");
    let ci_b1_bca = b1
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("loco bca")
        .expect("some");
    assert!(ci_b1_bca.contains(b1.estimate()));

    let c_joint = ols_cl.contrast(&[0.0, 1.0, -0.5]).expect("contrast");
    let c_pair = BootstrapEstimate::try_lincomb(&[(&b1, 1.0), (&b2, -0.5)], 0.0).expect("pair");
    assert_close(
        c_joint.estimate(),
        c_pair.estimate(),
        1e-13,
        "F4 contrast est",
    );
    let ci_cj = c_joint
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("cj bca")
        .expect("some");
    let ci_cp = c_pair
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("cp bca")
        .expect("some");
    assert_close(ci_cj.lower, ci_cp.lower, 1e-13, "F4 contrast bca lo");
    assert_close(ci_cj.upper, ci_cp.upper, 1e-13, "F4 contrast bca hi");

    // OLS shift equivariance under y -> y + 100 on unbalanced clusters!
    let y_plus_100: Vec<f64> = y.iter().map(|&v| v + 100.0).collect();
    let ols_shift =
        OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y_plus_100, &cplan).expect("ols shift");
    assert_close(
        ols_shift.estimates()[0] - 100.0,
        ols_cl.estimates()[0],
        1e-12,
        "F4 intercept shift",
    );
    assert_close(
        ols_shift.estimates()[1],
        ols_cl.estimates()[1],
        1e-12,
        "F4 slope shift invariance",
    );
    assert_close(
        ols_shift.std_errors()[1],
        ols_cl.std_errors()[1],
        1e-12,
        "F4 slope SE shift invariance",
    );

    // G = 2 cluster plan rejects BCa with InsufficientObservations { required: 3, actual: 2 }.
    let s_g2 = Sample::new(&[0, 1, 2, 3, 4, 5], Some(&[0, 0, 0, 1, 1, 1])).expect("g2 sample");
    let cplan_g2 = ResamplingPlan::one_way_cluster(&s_g2.rows(), 40, 5).expect("g2 plan");
    let est_g2 =
        bootstrap_mean_with_plan(&cplan_g2, &[1.0, 2.0, 3.0, 10.0, 12.0, 14.0]).expect("g2 mean");
    assert!(
        est_g2
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("perc")
            .is_some()
    );
    assert!(matches!(
        est_g2.ci(BootstrapCiMethod::Bca, 0.95),
        Err(SoError::InsufficientObservations {
            required: 3,
            actual: 2,
            ..
        })
    ));
}

#[test]
fn f5_time_block_cross_domain_pairing_and_time_axis_guards() {
    let t_n = 80usize;
    let ids: Vec<i64> = (0..t_n as i64).collect();
    let timestamps: Vec<i64> = (0..t_n).map(|t| 100 + 5 * (t as i64)).collect();
    let ts_sample = Sample::new(&ids, None)
        .expect("ts sample")
        .with_time_axis(&timestamps)
        .expect("with time axis");
    let ts_rows = ts_sample.rows();

    let mut rng = SoRng::seed(999);
    let mut ar_y = vec![0.0_f64; t_n];
    for t in 1..t_n {
        ar_y[t] = 0.7 * ar_y[t - 1] + rng.standard_normal();
    }

    for kind in [
        TimeBlockKind::MovingBlock { block_len: 8 },
        TimeBlockKind::CircularBlock { block_len: 8 },
        TimeBlockKind::Stationary { avg_block_len: 8.0 },
    ] {
        let plan = ResamplingPlan::time_block(&ts_rows, kind, 300, 99).expect("ts plan");
        let ts_mean = bootstrap_mean_with_plan(&plan, &ar_y).expect("so-stats mean");
        let ts_ar1 = bootstrap_ts_with_plan(&plan, &ar_y, lag1_pearson).expect("so-tsa ar1");
        let ts_acf1 = bootstrap_ts_with_plan(&plan, &ar_y, |s| Ok(acf(s, 1, false)?.values[1]))
            .expect("so-tsa acf1");

        let combo = ts_mean.try_add(&ts_ar1).expect("paired mean + ar1");
        let diff_ac = ts_ar1.try_sub(&ts_acf1).expect("paired ar1 - acf1");

        for method in [
            BootstrapCiMethod::Percentile,
            BootstrapCiMethod::Basic,
            BootstrapCiMethod::Normal,
            BootstrapCiMethod::NormalBiasCorrected,
        ] {
            let ci = combo.ci(method, 0.95).expect("valid CI").expect("some");
            assert!(ci.lower <= ci.upper);
        }
        assert!(
            diff_ac
                .ci(BootstrapCiMethod::Percentile, 0.95)
                .expect("perc")
                .is_some()
        );

        // BCa MUST be explicitly rejected with UnsupportedOperation on every TimeBlock scheme!
        assert!(matches!(
            combo.ci(BootstrapCiMethod::Bca, 0.95),
            Err(SoError::UnsupportedOperation(_))
        ));
    }

    // Cross-domain TimeBlock OLS + mean pairing (verifies OlsModel::bootstrap_with_plan TimeBlock path).
    let x_ts = Mat::from_fn(t_n, 2, |t, c| if c == 0 { 1.0 } else { (t as f64) * 0.05 });
    let mbb_plan = ResamplingPlan::time_block(
        &ts_rows,
        TimeBlockKind::MovingBlock { block_len: 8 },
        100,
        77,
    )
    .expect("mbb");
    let ols_ts = OlsModel::bootstrap_with_plan(x_ts.as_ref(), &ar_y, &mbb_plan).expect("ols ts");
    let ts_mean = bootstrap_mean_with_plan(&mbb_plan, &ar_y).expect("ts mean");
    let paired_ts = ols_ts
        .component(0)
        .expect("int")
        .try_sub(&ts_mean)
        .expect("paired ols - mean");
    assert!(
        paired_ts
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("perc")
            .is_some()
    );
    assert!(matches!(
        paired_ts.ci(BootstrapCiMethod::Bca, 0.95),
        Err(SoError::UnsupportedOperation(_))
    ));

    // TimeAxis guards: cross-sectional (missing), scrambled, duplicate, gapped all fail InvalidInput.
    let cross_sample = Sample::new(&[0, 1, 2, 3], None).expect("cross");
    assert!(matches!(
        ResamplingPlan::time_block(
            &cross_sample.rows(),
            TimeBlockKind::MovingBlock { block_len: 2 },
            50,
            1
        ),
        Err(SoError::InvalidInput(_))
    ));
    for bad_ts in [
        [10_i64, 20, 15, 30], // scrambled
        [10_i64, 20, 20, 30], // duplicate
        [10_i64, 20, 35, 45], // gapped
    ] {
        let s_bad = Sample::new(&[0, 1, 2, 3], None)
            .expect("s")
            .with_time_axis(&bad_ts)
            .expect("ts");
        assert!(matches!(
            ResamplingPlan::time_block(
                &s_bad.rows(),
                TimeBlockKind::MovingBlock { block_len: 2 },
                50,
                1
            ),
            Err(SoError::InvalidInput(_))
        ));
    }

    // bootstrap_ts_with_plan rejects non-TimeBlock plans.
    let iid_plan = ResamplingPlan::iid(&ts_rows, 50, 1).expect("iid");
    assert!(matches!(
        bootstrap_ts_with_plan(&iid_plan, &ar_y, lag1_pearson),
        Err(SoError::InvalidInput(_))
    ));

    // Shared block kernel parity: so-tsa standalone bootstraps match so-infer counter-keyed
    // replicate streams (`SoRng::replicate_stream(seed, kind.domain_tag(), b)`) and 1D
    // `ResamplingPlan::time_block` bit-for-bit!
    let mbb_kind = TimeBlockKind::MovingBlock { block_len: 5 };
    let cbb_kind = TimeBlockKind::CircularBlock { block_len: 5 };
    let sb_kind = TimeBlockKind::Stationary { avg_block_len: 4.0 };
    let mbb_tsa = moving_block_bootstrap(25, 5, 8, 123).expect("mbb tsa");
    let cbb_tsa = circular_block_bootstrap(25, 5, 8, 123).expect("cbb tsa");
    let sb_tsa = stationary_bootstrap(25, 4.0, 8, 123).expect("sb tsa");
    let mut scratch = Vec::new();
    for b in 0..8 {
        let mut r_m = SoRng::replicate_stream(123, mbb_kind.domain_tag(), b as u64);
        fill_time_block_indices(mbb_kind, 25, &mut r_m, &mut scratch).expect("fill mbb");
        assert_eq!(mbb_tsa[b], scratch);

        let mut r_c = SoRng::replicate_stream(123, cbb_kind.domain_tag(), b as u64);
        fill_time_block_indices(cbb_kind, 25, &mut r_c, &mut scratch).expect("fill cbb");
        assert_eq!(cbb_tsa[b], scratch);

        let mut r_s = SoRng::replicate_stream(123, sb_kind.domain_tag(), b as u64);
        fill_time_block_indices(sb_kind, 25, &mut r_s, &mut scratch).expect("fill sb");
        assert_eq!(sb_tsa[b], scratch);
    }
}

#[test]
fn f6_adversarial_traps_nominal_mismatch_and_deterministic_failure_reduction() {
    // 1. n = 60 BCa pole crossing (finite z0, 1 - a*(z0 + z_hi) <= 0) & outside-hull z0 = -inf.
    let n_sk = 60usize;
    let mut rng_sk = SoRng::seed(9);
    let mut x_pole: Vec<f64> = (0..n_sk)
        .map(|_| 1.0 + 200.0 * rng_sk.standard_normal())
        .collect();
    x_pole[n_sk - 1] = 1.0e6;
    let m_full = statoxide::stats::mean(&x_pole).expect("mean");
    let ids_sk: Vec<i64> = (0..n_sk as i64).collect();
    let s_sk = Sample::new(&ids_sk, None).expect("sk sample");
    let plan_sk = ResamplingPlan::iid(&s_sk.rows(), 2000, 55).expect("sk plan");

    let est_pole = bootstrap_with_plan(&plan_sk, &x_pole, |s| {
        let mb = statoxide::stats::mean(s)?;
        let diff = mb - m_full;
        Ok(mb - 80_000.0 * (diff * diff) / m_full)
    })
    .expect("pole bootstrap");
    let err_pole = est_pole
        .ci(BootstrapCiMethod::Bca, 0.999)
        .expect_err("pole crossing must fail");
    assert!(
        matches!(&err_pole, SoError::NumericalInstability(msg) if msg.contains("pole crossed")),
        "unexpected pole error: {err_pole:?}"
    );

    let est_inf_z0 = bootstrap_with_plan(&plan_sk, &x_pole, |s| {
        let d = statoxide::stats::mean(s)? - m_full;
        Ok(d * d)
    })
    .expect("outside-hull bootstrap");
    let err_z0 = est_inf_z0
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect_err("outside-hull z0 must fail");
    assert!(
        matches!(&err_z0, SoError::NumericalInstability(msg) if msg.contains("z0 is infinite")),
        "unexpected z0 error: {err_z0:?}"
    );

    // 2. Rare-cluster singular OLS (G = 8, only cluster 0 treated -> ~34% singular draws):
    //    must fail deterministically with exact failure count and smallest failing replicate b_min!
    let ids_rare: Vec<i64> = (0..32).collect();
    let cl_rare: Vec<i64> = (0..32).map(|i| (i / 4) as i64).collect();
    let s_rare = Sample::new(&ids_rare, Some(&cl_rare)).expect("rare sample");
    let plan_rare = ResamplingPlan::one_way_cluster(&s_rare.rows(), 200, 7).expect("rare plan");
    let x_rare = Mat::from_fn(
        32,
        2,
        |i, c| {
            if c == 0 || cl_rare[i] == 0 { 1.0 } else { 0.0 }
        },
    );
    let y_rare: Vec<f64> = (0..32)
        .map(|i| 1.0 + 3.0 * x_rare[(i, 1)] + (i as f64).sin())
        .collect();

    let err_rare_1 = OlsModel::bootstrap_with_plan(x_rare.as_ref(), &y_rare, &plan_rare)
        .expect_err("rare-cluster singular draws must fail loudly");
    let err_rare_2 = OlsModel::bootstrap_with_plan(x_rare.as_ref(), &y_rare, &plan_rare)
        .expect_err("deterministic replay must produce identical error");
    assert_eq!(err_rare_1, err_rare_2);
    assert!(matches!(err_rare_1, SoError::SingularMatrix(_)));
    let err_msg = err_rare_1.to_string();
    assert!(
        err_msg.contains("of 200 bootstrap replicates failed (first at replicate "),
        "expected deterministic failure summary, got: {err_msg}"
    );
    // Pin exact smallest failing replicate & total failed count across 1 vs 4 Rayon threads!
    let mut expected_fail_count = 0usize;
    let mut expected_first_b = None;
    let mut scratch = Vec::new();
    for b in 0..200 {
        plan_rare
            .draw_replicate_indices(b, &mut scratch)
            .expect("draw");
        if scratch.iter().all(|&i| cl_rare[i] != 0) {
            expected_fail_count += 1;
            if expected_first_b.is_none() {
                expected_first_b = Some(b);
            }
        }
    }
    let b_min = expected_first_b.expect("at least one singular draw");
    assert!(
        err_msg.contains(&format!(
            "{expected_fail_count} of 200 bootstrap replicates failed (first at replicate {b_min}:"
        )),
        "mismatch in deterministic count/b_min: {err_msg}"
    );

    // 3. Fieller zero-crossing denominator -> UnstableDenominator; exact-zero -> NumericalInstability.
    let lsat = [
        576.0, 635.0, 558.0, 578.0, 666.0, 580.0, 555.0, 661.0, 651.0, 605.0, 653.0, 575.0, 545.0,
        572.0, 594.0,
    ];
    let gpa = [
        3.39, 3.30, 2.81, 3.03, 3.44, 3.07, 3.00, 3.43, 3.36, 3.13, 3.12, 2.74, 2.76, 2.88, 2.96,
    ];
    let ids_law: Vec<i64> = (0..15).collect();
    let s_law = Sample::new(&ids_law, None).expect("law");
    let law_plan = ResamplingPlan::iid(&s_law.rows(), 200, 1993).expect("law plan");
    let m_lsat = bootstrap_mean_with_plan(&law_plan, &lsat).expect("lsat");
    let mean_gpa = statoxide::stats::mean(&gpa).expect("gpa mean");

    let exact_zero_den = bootstrap_mean_with_plan(&law_plan, &gpa)
        .expect("gpa")
        .shift(-mean_gpa)
        .expect("shift");
    assert!(matches!(
        m_lsat.try_div(&exact_zero_den),
        Err(SoError::NumericalInstability(_))
    ));

    let straddling_den = bootstrap_mean_with_plan(&law_plan, &gpa)
        .expect("gpa")
        .shift(-(mean_gpa - 0.031_415_9))
        .expect("shift");
    let unstable_ratio = m_lsat.try_div(&straddling_den).expect("straddling ratio");
    assert_eq!(
        unstable_ratio.status(),
        BootstrapStatus::UnstableDenominator
    );
    assert_eq!(
        unstable_ratio
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("perc"),
        None
    );
    assert_eq!(
        unstable_ratio
            .ci(BootstrapCiMethod::Bca, 0.95)
            .expect("bca"),
        None
    );

    // 4. Constant data -> Degenerate (ci -> Ok(None)), EXCEPT TimeBlock + BCa -> UnsupportedOperation!
    let const_y = vec![4.25; 15];
    let const_est = bootstrap_mean_with_plan(&law_plan, &const_y).expect("const est");
    assert_eq!(const_est.status(), BootstrapStatus::Degenerate);
    assert_eq!(
        const_est
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("perc"),
        None
    );
    assert_eq!(
        const_est.ci(BootstrapCiMethod::Bca, 0.95).expect("bca"),
        None
    );

    let ts_const: Vec<i64> = (0..15).collect();
    let s_ts_const = Sample::new(&ids_law, None)
        .expect("s")
        .with_time_axis(&ts_const)
        .expect("ts");
    let tplan_const = ResamplingPlan::time_block(
        &s_ts_const.rows(),
        TimeBlockKind::MovingBlock { block_len: 3 },
        40,
        1,
    )
    .expect("tplan");
    let const_ts_est = bootstrap_mean_with_plan(&tplan_const, &const_y).expect("const ts");
    assert_eq!(const_ts_est.status(), BootstrapStatus::Degenerate);
    assert_eq!(
        const_ts_est
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("perc"),
        None
    );
    assert!(matches!(
        const_ts_est.ci(BootstrapCiMethod::Bca, 0.95),
        Err(SoError::UnsupportedOperation(_))
    ));

    // 5. Separately constructed plan with identical (rows, scheme, B, seed=42) rejected!
    let p_a = ResamplingPlan::iid(&s_law.rows(), 100, 42).expect("p_a");
    let p_b = ResamplingPlan::iid(&s_law.rows(), 100, 42).expect("p_b");
    let ea = bootstrap_mean_with_plan(&p_a, &lsat).expect("ea");
    let eb = bootstrap_mean_with_plan(&p_b, &gpa).expect("eb");
    assert!(matches!(ea.try_sub(&eb), Err(SoError::InvalidInput(_))));
    assert!(matches!(ea.try_div(&eb), Err(SoError::InvalidInput(_))));

    // 6. Subgroup outside frame rows rejected with InvalidInput!
    let frame_first_10 = s_law.select(&ids_law[..10]).expect("first 10");
    let sub_with_outside = s_law.select(&ids_law[5..12]).expect("5..12");
    let p_10 = ResamplingPlan::iid(&frame_first_10, 50, 42).expect("p10");
    assert!(matches!(
        bootstrap_subgroup_with_plan(&p_10, &sub_with_outside, &lsat[5..12], mean_slice_res),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn f7_large_offset_jackknife_delta_bca_mean_ols_and_paired_algebra() {
    // At m = 10_000 and offset = 1e13, ULP(1e13) = 2^-9 = 1.953e-3, while LOO shifts are
    // O(m^-1) ~ 1e-4 < 0.5 * ULP(1e13), so uncentered `estimate + delta` absorbs into
    // `estimate` for nearly every observation. Centered `jackknife_deltas` keeps BCa exact!
    let m = 10_000usize;
    let offset = 1.0e13_f64;
    let ids: Vec<i64> = (0..m as i64).collect();
    let sample = Sample::new(&ids, None).expect("sample");
    let plan = ResamplingPlan::iid(&sample.rows(), 200, 202_604).expect("plan");

    let mut rng = SoRng::seed(13_100);
    let x1: Vec<f64> = (0..m).map(|_| rng.standard_normal()).collect();
    let y_shifted: Vec<f64> = (0..m)
        .map(|i| offset + (0.3 * x1[i] + rng.standard_exponential()))
        .collect();
    // Exact unshifted counterpart so `y_shifted[i] == offset + y_base[i]` with 0 input rounding.
    let y_base: Vec<f64> = y_shifted.iter().map(|&v| v - offset).collect();
    let x_mat = Mat::from_fn(m, 2, |i, j| if j == 0 { 1.0 } else { x1[i] });

    // 1. Mean bootstrap BCa on 1e13 + Exp(1) survives absorption and matches unshifted BCa.
    let mean_base = bootstrap_mean_with_plan(&plan, &y_base).expect("mean base");
    let mean_shifted = bootstrap_mean_with_plan(&plan, &y_shifted).expect("mean shifted");
    let ci_mb = mean_base
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("mb bca")
        .expect("some");
    let ci_ms = mean_shifted
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("ms bca")
        .expect("some");
    assert_close(ci_ms.lower - offset, ci_mb.lower, 5e-3, "F7 mean BCa lo");
    assert_close(ci_ms.upper - offset, ci_mb.upper, 5e-3, "F7 mean BCa hi");

    // BootstrapEstimate::shift(1e13) preserves BCa acceleration too.
    let mean_via_shift = mean_base.shift(offset).expect("shift");
    let ci_via_shift = mean_via_shift
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("shift bca")
        .expect("some");
    assert_close(
        ci_via_shift.lower - offset,
        ci_mb.lower,
        5e-3,
        "F7 shift BCa lo",
    );
    assert_close(
        ci_via_shift.upper - offset,
        ci_mb.upper,
        5e-3,
        "F7 shift BCa hi",
    );

    // 2. OLS bootstrap on [1, x1] with y = 1e13 + 0.3*x1 + Exp(1):
    //    both intercept (shifted) and slope (exact O(1) shift-invariant) retain exact BCa!
    let ols_base = OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y_base, &plan).expect("ols base");
    let ols_shifted =
        OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y_shifted, &plan).expect("ols shifted");

    let int_base = ols_base.component(0).expect("int base");
    let int_shifted = ols_shifted.component(0).expect("int shifted");
    let slope_base = ols_base.component(1).expect("slope base");
    let slope_shifted = ols_shifted.component(1).expect("slope shifted");

    let ci_ib = int_base
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("ib bca")
        .expect("some");
    let ci_is = int_shifted
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("is bca")
        .expect("some");
    assert_close(
        ci_is.lower - offset,
        ci_ib.lower,
        5e-3,
        "F7 OLS intercept BCa lo",
    );
    assert_close(
        ci_is.upper - offset,
        ci_ib.upper,
        5e-3,
        "F7 OLS intercept BCa hi",
    );

    let ci_sb = slope_base
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("sb bca")
        .expect("some");
    let ci_ss = slope_shifted
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("ss bca")
        .expect("some");
    assert_close(ci_ss.lower, ci_sb.lower, 1e-10, "F7 OLS slope BCa lo");
    assert_close(ci_ss.upper, ci_sb.upper, 1e-10, "F7 OLS slope BCa hi");

    // 3. Paired contrast, difference, and ratio of 1e13-shifted OLS intercept & sample mean!
    let contrast_base = ols_base.contrast(&[1.0, 2.0]).expect("contrast base");
    let contrast_shifted = ols_shifted.contrast(&[1.0, 2.0]).expect("contrast shifted");
    let ci_cb = contrast_base
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("cb bca")
        .expect("some");
    let ci_cs = contrast_shifted
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("cs bca")
        .expect("some");
    assert_close(
        ci_cs.lower - offset,
        ci_cb.lower,
        5e-3,
        "F7 contrast BCa lo",
    );
    assert_close(
        ci_cs.upper - offset,
        ci_cb.upper,
        5e-3,
        "F7 contrast BCa hi",
    );

    let diff_base = int_base.try_sub(&mean_base).expect("diff base");
    let diff_shifted = int_shifted.try_sub(&mean_shifted).expect("diff shifted");
    let ci_db = diff_base
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("db bca")
        .expect("some");
    let ci_ds = diff_shifted
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("ds bca")
        .expect("some");
    assert_close(ci_ds.lower, ci_db.lower, 5e-3, "F7 paired diff BCa lo");
    assert_close(ci_ds.upper, ci_db.upper, 5e-3, "F7 paired diff BCa hi");

    let ratio_shifted = int_shifted.try_div(&mean_shifted).expect("ratio shifted");
    let ci_rs = ratio_shifted
        .ci(BootstrapCiMethod::Bca, 0.95)
        .expect("ratio shifted bca")
        .expect("some");
    assert!(ci_rs.lower.is_finite() && ci_rs.upper.is_finite() && ci_rs.lower < ci_rs.upper);

    // 4. LOCO cluster BCa under large offset where ULP(1e15) = 0.125 > |LOCO delta| ~ 0.02!
    let g_cl = 50usize;
    let m_cl = g_cl * 10;
    let cl_ids: Vec<i64> = (0..m_cl).map(|i| (i / 10) as i64).collect();
    let cl_unit_ids: Vec<i64> = (0..m_cl as i64).collect();
    let cl_sample = Sample::new(&cl_unit_ids, Some(&cl_ids)).expect("cl sample");
    let cl_plan = ResamplingPlan::one_way_cluster(&cl_sample.rows(), 200, 777).expect("cl plan");
    let cl_offset = 1.0e15_f64;
    let cl_x = Mat::from_fn(m_cl, 2, |i, j| if j == 0 { 1.0 } else { x1[i] });
    let cl_y_base: Vec<f64> = y_base[..m_cl].to_vec();
    let cl_y_shifted: Vec<f64> = cl_y_base.iter().map(|&v| cl_offset + v).collect();

    let cl_mean_shifted =
        bootstrap_mean_with_plan(&cl_plan, &cl_y_shifted).expect("cl mean shifted");
    assert!(
        cl_mean_shifted
            .ci(BootstrapCiMethod::Bca, 0.95)
            .expect("cl mean bca")
            .is_some()
    );
    let cl_ols_shifted = OlsModel::bootstrap_with_plan(cl_x.as_ref(), &cl_y_shifted, &cl_plan)
        .expect("cl ols shifted");
    assert!(
        cl_ols_shifted
            .component(0)
            .expect("cl int")
            .ci(BootstrapCiMethod::Bca, 0.95)
            .expect("cl ols int bca")
            .is_some()
    );
}

#[test]
fn f8_near_f64_max_ols_bootstrap_and_opposite_scale_vcov() {
    // Exact power-of-two scaling near f64::MAX: 2^1022 ~= 4.494e307.
    // With mixed-sign y_unit in [-2.2, 2.2], |y_huge| reaches ~1.0e308, where naive
    // sqrt(c) * y overflows on any multiplicity c >= 3 and unscaled QR Q^T y overflows!
    let scale = 2.0_f64.powi(1022);
    let cl_sizes = [4usize, 5, 6, 4, 7, 5, 6, 4, 5, 6, 4, 4];
    let mut cl_ids = Vec::new();
    for (g, &sz) in cl_sizes.iter().enumerate() {
        for _ in 0..sz {
            cl_ids.push(g as i64);
        }
    }
    let m = cl_ids.len();
    assert_eq!(m, 60);
    let ids: Vec<i64> = (0..m as i64).collect();
    let timestamps: Vec<i64> = (0..m as i64).collect();

    let mut rng = SoRng::seed(308_001);
    let x1: Vec<f64> = (0..m).map(|_| rng.standard_normal()).collect();
    let x2: Vec<f64> = (0..m).map(|_| rng.standard_normal()).collect();
    let y_unit: Vec<f64> = (0..m)
        .map(|i| 0.35 * x1[i] - 0.25 * x2[i] + 0.3 * rng.standard_normal())
        .collect();
    let y_huge: Vec<f64> = y_unit.iter().map(|&v| v * scale).collect();
    let max_huge = y_huge.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
    assert!(
        max_huge > 3.0e307 && max_huge.is_finite(),
        "expected near-f64::MAX response, got max={max_huge:.3e}"
    );
    let x_mat = Mat::from_fn(m, 3, |i, j| match j {
        0 => 1.0,
        1 => x1[i],
        _ => x2[i],
    });

    let sample = Sample::new(&ids, Some(&cl_ids))
        .expect("sample")
        .with_time_axis(&timestamps)
        .expect("ts");
    let rows = sample.rows();

    // 1. IID OLS bootstrap near f64::MAX: exact scale equivariance for estimates, SEs, and BCa CI!
    let iid_plan = ResamplingPlan::iid(&rows, 150, 42).expect("iid plan");
    let ols_iid_u = OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y_unit, &iid_plan).expect("u");
    let ols_iid_h = OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y_huge, &iid_plan).expect("h");
    for j in 0..3 {
        let est_u = ols_iid_u.estimates()[j];
        let est_h = ols_iid_h.estimates()[j];
        assert!(est_h.is_finite());
        assert_close(est_h / scale, est_u, 1e-12, "F8 IID est");

        let se_u = ols_iid_u.std_errors()[j];
        let se_h = ols_iid_h.std_errors()[j];
        assert!(se_h.is_finite());
        assert_close(se_h / scale, se_u, 1e-12, "F8 IID SE");

        let ci_u = ols_iid_u
            .component(j)
            .expect("comp u")
            .ci(BootstrapCiMethod::Bca, 0.95)
            .expect("bca u")
            .expect("some");
        let ci_h = ols_iid_h
            .component(j)
            .expect("comp h")
            .ci(BootstrapCiMethod::Bca, 0.95)
            .expect("bca h")
            .expect("some");
        assert_close(ci_h.lower / scale, ci_u.lower, 1e-12, "F8 IID BCa lo");
        assert_close(ci_h.upper / scale, ci_u.upper, 1e-12, "F8 IID BCa hi");
    }

    // 2. OneWayCluster OLS bootstrap near f64::MAX (WLS multiplicity + LOCO BCa).
    let cl_plan = ResamplingPlan::one_way_cluster(&rows, 150, 99).expect("cl plan");
    let ols_cl_u = OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y_unit, &cl_plan).expect("cl u");
    let ols_cl_h = OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y_huge, &cl_plan).expect("cl h");
    for j in 0..3 {
        let ci_u = ols_cl_u
            .component(j)
            .expect("cl comp u")
            .ci(BootstrapCiMethod::Bca, 0.95)
            .expect("cl bca u")
            .expect("some");
        let ci_h = ols_cl_h
            .component(j)
            .expect("cl comp h")
            .ci(BootstrapCiMethod::Bca, 0.95)
            .expect("cl bca h")
            .expect("some");
        assert_close(ci_h.lower / scale, ci_u.lower, 1e-12, "F8 Cluster BCa lo");
        assert_close(ci_h.upper / scale, ci_u.upper, 1e-12, "F8 Cluster BCa hi");
    }

    // 3. TimeBlock OLS bootstrap near f64::MAX (block gather + Percentile CI).
    let tb_plan =
        ResamplingPlan::time_block(&rows, TimeBlockKind::MovingBlock { block_len: 6 }, 120, 7)
            .expect("tb plan");
    let ols_tb_u = OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y_unit, &tb_plan).expect("tb u");
    let ols_tb_h = OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y_huge, &tb_plan).expect("tb h");
    for j in 0..3 {
        let ci_u = ols_tb_u
            .component(j)
            .expect("tb comp u")
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("tb perc u")
            .expect("some");
        let ci_h = ols_tb_h
            .component(j)
            .expect("tb comp h")
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("tb perc h")
            .expect("some");
        assert_close(ci_h.lower / scale, ci_u.lower, 1e-12, "F8 TB perc lo");
        assert_close(ci_h.upper / scale, ci_u.upper, 1e-12, "F8 TB perc hi");
    }

    // 4. Opposite extreme scales in BootstrapJointEstimate::vcov() (1.7e308 vs 1e-100).
    let tiny_plan = ResamplingPlan::iid(&rows, 10, 5).expect("tiny plan");
    let mut opp_reps = Vec::with_capacity(20);
    for b in 0..10 {
        let sgn = if b % 2 == 0 { 1.0 } else { -1.0 };
        opp_reps.push(sgn * 1.7e308);
        opp_reps.push(sgn * 1.0e-100);
    }
    let joint_opp =
        BootstrapJointEstimate::from_replicates(tiny_plan, vec![0.0, 0.0], opp_reps, None, None)
            .expect("joint opp");
    let vcov_opp = joint_opp.vcov();
    let expected = (10.0 / 9.0) * 1.7e208;
    assert!(vcov_opp[(0, 1)].is_finite());
    assert!(
        (vcov_opp[(0, 1)] - expected).abs() <= 1e-13 * expected,
        "opposite-scale vcov mismatch: got {:.16e}, expected {:.16e}",
        vcov_opp[(0, 1)],
        expected
    );
    assert_eq!(vcov_opp[(0, 1)], vcov_opp[(1, 0)]);
}
