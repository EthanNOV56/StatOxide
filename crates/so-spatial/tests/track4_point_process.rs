use std::f64::consts::PI;

use so_core::SoRng;
use so_linalg::{Mat, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_spatial::{
    CsrEnvelopeConfig, CsrEnvelopeSummary, CsrProcessKind, EdgeCorrection, RectWindow,
    csr_envelope, pair_correlation_g, ripley_k, ripley_l,
};

fn mat_to_col_major(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

#[test]
fn ripley_k_exact_two_point_isotropic_weights_and_layout_parity() {
    let win = RectWindow::unit_square();

    // Case 1: Two interior points well away from boundary at exact dyadic distance d = 0.125
    // -> both isotropic weights = 1.0, K_hat(r) = A / (n(n-1)) * (1 + 1) = 1.0 for r >= 0.125.
    let pts_int = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => 0.4375,
        (0, 1) => 0.50,
        (1, 0) => 0.5625,
        _ => 0.50,
    });
    let res_int = ripley_k(
        pts_int.as_ref(),
        &win,
        &[0.0625, 0.125, 0.25],
        EdgeCorrection::Isotropic,
    )
    .expect("interior K ok");
    assert_eq!(res_int.k_hat[0], 0.0);
    assert!((res_int.k_hat[1] - 1.0).abs() < 1e-14);
    assert!((res_int.k_hat[2] - 1.0).abs() < 1e-14);

    // Case 2: One point on the left edge (0.0, 0.5) (w=2.0) and one interior (0.1, 0.5) (w=1.0).
    // K_hat(0.1) = 1 / 2 * (2.0 + 1.0) = 1.5 exactly!
    let pts_edge = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => 0.0,
        (0, 1) => 0.5,
        (1, 0) => 0.1,
        _ => 0.5,
    });
    let res_edge = ripley_k(
        pts_edge.as_ref(),
        &win,
        &[0.05, 0.10],
        EdgeCorrection::Isotropic,
    )
    .expect("edge K ok");
    assert_eq!(res_edge.k_hat[0], 0.0);
    assert!((res_edge.k_hat[1] - 1.5).abs() < 1e-13);

    // Case 3: Corner point (0.0, 0.0) (w=4.0) + edge point (0.1, 0.0) (w=2.0) -> K_hat(0.1) = 3.0.
    let pts_corner = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => 0.0,
        (0, 1) => 0.0,
        (1, 0) => 0.1,
        _ => 0.0,
    });
    let res_corner = ripley_k(
        pts_corner.as_ref(),
        &win,
        &[0.10],
        EdgeCorrection::Isotropic,
    )
    .expect("corner K ok");
    assert!((res_corner.k_hat[0] - 3.0).abs() < 1e-13);

    // Row-major vs col-major layout parity across all edge corrections.
    let mut rng = SoRng::seed(123);
    let coords = Mat::from_fn(80, 2, |_, _| rng.next_f64());
    let row_buf = mat_to_row_major(coords.as_ref());
    let col_buf = mat_to_col_major(&coords);
    let c_row = mat_ref_row_major(&row_buf, 80, 2).expect("row view");
    let c_col = mat_ref_col_major(&col_buf, 80, 2).expect("col view");
    let radii = [0.02, 0.05, 0.10, 0.15, 0.20];

    for corr in [
        EdgeCorrection::Isotropic,
        EdgeCorrection::Translation,
        EdgeCorrection::Border,
        EdgeCorrection::None,
    ] {
        let kr = ripley_k(c_row, &win, &radii, corr).expect("k row");
        let kc = ripley_k(c_col, &win, &radii, corr).expect("k col");
        let gr = pair_correlation_g(c_row, &win, &radii, corr, Some(0.08)).expect("g row");
        let gc = pair_correlation_g(c_col, &win, &radii, corr, Some(0.08)).expect("g col");
        for g in 0..radii.len() {
            assert!((kr.k_hat[g] - kc.k_hat[g]).abs() < 1e-13);
            assert!((gr.g_hat[g] - gc.g_hat[g]).abs() < 1e-13);
        }
    }
}

#[test]
fn pair_correlation_g_is_unbiased_near_zero_under_csr_catch_331_1() {
    // Verify surgical catch #331 #1: moving d_ij inside the sum (`divisor = "d"`) guarantees
    // E[g_hat(r)] === 1.0 even at tiny r = 0.01 with h = 0.15 (legacy `divisor = "r"` gave 6.069!).
    let win = RectWindow::unit_square();
    let radii = [0.01, 0.03, 0.06, 0.12, 0.20];
    let h = 0.15;
    let n_pts = 120usize;
    let n_reps = 120usize;

    let mut mean_g = vec![0.0_f64; radii.len()];
    let mut rng = SoRng::seed(2026);

    for _ in 0..n_reps {
        let pts = Mat::from_fn(n_pts, 2, |_, _| rng.next_f64());
        let res = pair_correlation_g(
            pts.as_ref(),
            &win,
            &radii,
            EdgeCorrection::Isotropic,
            Some(h),
        )
        .expect("pcf ok");
        for (acc, &gv) in mean_g.iter_mut().zip(res.g_hat.iter()) {
            *acc += gv;
        }
    }
    for v in &mut mean_g {
        *v /= n_reps as f64;
    }

    for (idx, &mg) in mean_g.iter().enumerate() {
        assert!(
            (mg - 1.0).abs() < 0.08,
            "CSR unbiasedness violated at r={}: mean g_hat = {mg} (expected ~1.0)",
            radii[idx]
        );
    }
}

#[test]
fn csr_envelope_distinguishes_clustered_regular_and_csr_patterns() {
    let win = RectWindow::unit_square();
    let radii = [0.02, 0.05, 0.08, 0.12, 0.16, 0.20];

    // 1. Strongly clustered pattern (5 tight clusters of 20 points each).
    let mut rng = SoRng::seed(77);
    let centers = [(0.2, 0.2), (0.8, 0.2), (0.5, 0.5), (0.2, 0.8), (0.8, 0.8)];
    let clustered = Mat::from_fn(100, 2, |i, j| {
        let (cx, cy) = centers[i % 5];
        let base = if j == 0 { cx } else { cy };
        (base + 0.025 * rng.standard_normal()).clamp(0.001, 0.999)
    });
    let l_clust =
        ripley_l(clustered.as_ref(), &win, &radii, EdgeCorrection::Isotropic).expect("l clust");
    assert!(
        l_clust.l_centered[1] > 0.04,
        "clustered pattern must have L(r) - r > 0"
    );
    let env_clust = csr_envelope(
        clustered.as_ref(),
        &win,
        &radii,
        &CsrEnvelopeConfig::default().with_n_sim(99).with_seed(11),
    )
    .expect("env clust ok");
    assert!(env_clust.mad_test.p_value <= 0.02);
    assert!(env_clust.dclf_test.p_value <= 0.02);

    // 2. Strongly regular 10x10 jittered lattice.
    let regular = Mat::from_fn(100, 2, |i, j| {
        let gx = (i % 10) as f64;
        let gy = (i / 10) as f64;
        let base = if j == 0 { gx } else { gy };
        (0.05 + 0.1 * base + 0.005 * (rng.next_f64() - 0.5)).clamp(0.001, 0.999)
    });
    let l_reg =
        ripley_l(regular.as_ref(), &win, &radii, EdgeCorrection::Translation).expect("l reg");
    assert!(
        l_reg.l_centered[1] < -0.02,
        "regular lattice must have L(r) - r < 0 at short range"
    );
    let env_reg = csr_envelope(
        regular.as_ref(),
        &win,
        &radii,
        &CsrEnvelopeConfig::default()
            .with_n_sim(99)
            .with_summary(CsrEnvelopeSummary::RipleyK)
            .with_process(CsrProcessKind::Poisson)
            .with_seed(22),
    )
    .expect("env reg ok");
    assert!(env_reg.mad_test.p_value <= 0.02);
    assert!(env_reg.dclf_test.p_value <= 0.02);
    assert!((env_reg.theoretical[2] - PI * radii[2] * radii[2]).abs() < 1e-14);

    // 3. Deterministic repeatability check for CSR envelope.
    let csr_pts = Mat::from_fn(100, 2, |_, _| rng.next_f64());
    let cfg_rep = CsrEnvelopeConfig::default()
        .with_n_sim(39)
        .with_rank(2)
        .with_summary(CsrEnvelopeSummary::PairCorrelationG)
        .with_seed(333);
    let e1 = csr_envelope(csr_pts.as_ref(), &win, &radii, &cfg_rep).expect("e1");
    let e2 = csr_envelope(csr_pts.as_ref(), &win, &radii, &cfg_rep).expect("e2");
    assert_eq!(e1.pointwise_lower, e2.pointwise_lower);
    assert_eq!(e1.global_upper, e2.global_upper);
    assert_eq!(e1.mad_test.p_value, e2.mad_test.p_value);
    assert_eq!(e1.dclf_test.p_value, e2.dclf_test.p_value);

    // Window helper check.
    let padded = RectWindow::from_points_padded(csr_pts.as_ref(), 0.05).expect("padded win");
    assert!(padded.area() > 0.0);
    for i in 0..csr_pts.nrows() {
        assert!(padded.contains(csr_pts[(i, 0)], csr_pts[(i, 1)]));
    }
}
