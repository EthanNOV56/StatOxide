//! Track 4 Slice 4B integration & mathematical-invariant tests for:
//! - Pillar 3 (`so_reg::highdim`): `GroupLasso`, `SparseGroupLasso`, `flsa_1d`, `FusedLasso`,
//!   `ScadRegression`, `McpRegression`, `FixedXKnockoffs`, `ModelXKnockoffs`,
//!   `selective_inference_lasso`, `selective_inference_polyhedral`.
//! - Pillar 4 (`so_reg::fda`): `Fpca` (dense, smooth, sparse PACE), `ScalarOnFunctionReg`,
//!   `FunctionOnScalarReg`, `modified_band_depth`, `fraiman_muniz_depth`, `register_landmark`,
//!   `register_srvf`.

use std::f64::consts::PI;

use so_core::{SoError, SoResult, SoRng};
use so_linalg::{Mat, mat_ref_row_major, mat_to_row_major};
use so_reg::{
    FixedXKnockoffs, FosrConfig, Fpca, FpcaConfig, FunctionOnScalarReg, FunctionalPredictor,
    FusedLasso, FusedLassoConfig, FusedLassoSolver, GamSmoothingMethod, GlmFamily, GroupLasso,
    GroupLassoConfig, KnockoffConfig, KnockoffFdrMode, KnockoffMethod, KnockoffStat,
    LassoLambdaScale, McpRegression, ModelXKnockoffs, NonconvexConfig, NonconvexMethod, PaceConfig,
    PenalizedLoss, QuadratureRule, ScadRegression, ScalarOnFunctionReg, SelectiveInferenceConfig,
    SofrConfig, SparseCurve, SparseGroupLasso, SparseGroupLassoConfig, SrvfConfig, flsa_1d,
    fraiman_muniz_depth, knockoff_threshold, modified_band_depth, quadrature_weights,
    register_landmark, register_srvf, selective_inference_lasso, selective_inference_polyhedral,
    solve_knockoff_s,
};
use so_special::expit;

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

// ============================================================================
// 1. GroupLasso (GMD & Orthonormalized, Squared & Logistic, Path, CV, Parity)
// ============================================================================

#[test]
fn group_lasso_kkt_lambda_max_orthonormal_and_cv() -> SoResult<()> {
    let mut rng = SoRng::seed(4101);
    let n = 180usize;
    let p = 15usize;
    let groups = vec![
        vec![0, 1, 2],
        vec![3, 4, 5],
        vec![6, 7, 8],
        vec![9, 10, 11],
        vec![12, 13, 14],
    ];
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut beta_true = vec![0.0_f64; p];
    beta_true[0] = 1.8;
    beta_true[1] = -1.2;
    beta_true[2] = 0.9;
    beta_true[6] = -1.5;
    beta_true[7] = 1.1;
    beta_true[8] = -0.8;

    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            1.25 + mu + 0.4 * rng.standard_normal()
        })
        .collect();

    // 1. Exact lambda_max boundary & KKT for GMD (orthonormalize = false)
    let cfg = GroupLassoConfig::default();
    let lmax = GroupLasso::lambda_max(x.as_ref(), &y, &groups, &cfg)?;
    assert!(lmax > 0.0 && lmax.is_finite());
    let fit_zero = GroupLasso::fit(x.as_ref(), &y, &groups, lmax * (1.0 + 1e-6), &cfg)?;
    assert!(fit_zero.converged && fit_zero.max_kkt_violation <= 1e-8);
    assert!(fit_zero.coefficients.iter().all(|&b| b == 0.0));

    let fit_act = GroupLasso::fit(x.as_ref(), &y, &groups, lmax * 0.2, &cfg)?;
    assert!(fit_act.converged && fit_act.max_kkt_violation <= 1e-8);
    let act = fit_act.active_groups();
    assert!(act.contains(&0) && act.contains(&2));

    // Row-major vs col-major parity
    let x_rm_buf = mat_to_row_major(x.as_ref());
    let x_rm = mat_ref_row_major(&x_rm_buf, n, p)?;
    let fit_rm = GroupLasso::fit(x_rm, &y, &groups, lmax * 0.2, &cfg)?;
    assert!(max_abs_diff(&fit_act.coefficients, &fit_rm.coefficients) < 1e-12);
    assert!((fit_act.intercept - fit_rm.intercept).abs() < 1e-12);

    // 2. Simon-Tibshirani orthonormalized mode
    let cfg_orth = GroupLassoConfig {
        orthonormalize: true,
        ..GroupLassoConfig::default()
    };
    let fit_orth = GroupLasso::fit(x.as_ref(), &y, &groups, 0.2, &cfg_orth)?;
    assert!(fit_orth.converged && fit_orth.max_kkt_violation <= 1e-8);
    assert!(fit_orth.active_groups().contains(&0));

    // 3. K-fold CV & path
    let cv = GroupLasso::fit_cv(x.as_ref(), &y, &groups, None, 5, 77, &cfg)?;
    assert!(cv.lambda_1se >= cv.lambda_min);
    assert!(cv.best_fit.active_groups().contains(&0) && cv.best_fit.active_groups().contains(&2));

    // 4. Logistic loss KKT
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            let eta: f64 = 0.2 + (0..p).map(|j| x[(i, j)] * beta_true[j]).sum::<f64>();
            if rng.next_f64() < expit(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let cfg_log = GroupLassoConfig {
        loss: PenalizedLoss::Logistic,
        ..GroupLassoConfig::default()
    };
    let lmax_log = GroupLasso::lambda_max(x.as_ref(), &y_bin, &groups, &cfg_log)?;
    let fit_log = GroupLasso::fit(x.as_ref(), &y_bin, &groups, lmax_log * 0.25, &cfg_log)?;
    assert!(fit_log.converged && fit_log.max_kkt_violation <= 1e-7);
    let probs = fit_log.predict(x.as_ref())?;
    assert!(probs.iter().all(|&pr| pr > 0.0 && pr < 1.0));
    Ok(())
}

// ============================================================================
// 2. SparseGroupLasso (#295 #1 Linear-Root Guard + Composite KKT + CV)
// ============================================================================

#[test]
fn sparse_group_lasso_linear_root_guard_and_kkt() -> SoResult<()> {
    let mut rng = SoRng::seed(4102);
    let n = 160usize;
    let p = 12usize;
    let groups = vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10, 11]];
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    // Sparse within group 0 (only indices 0 and 1 active), groups 1 & 2 zero.
    let y: Vec<f64> = (0..n)
        .map(|i| 0.5 + 2.2 * x[(i, 0)] - 1.7 * x[(i, 1)] + 0.4 * rng.standard_normal())
        .collect();

    // Exact default alpha = 0.5, w_g = sqrt(p_g): triggers #295 #1 A == 0 linear-root guard!
    let cfg = SparseGroupLassoConfig::default();
    assert_eq!(cfg.alpha, 0.5);
    let lmax = SparseGroupLasso::lambda_max(x.as_ref(), &y, &groups, &cfg)?;
    assert!(lmax.is_finite() && lmax > 0.0);

    let fit_zero = SparseGroupLasso::fit(x.as_ref(), &y, &groups, lmax * (1.0 + 1e-5), &cfg)?;
    assert!(fit_zero.converged && fit_zero.max_kkt_violation <= 1e-8);
    assert!(fit_zero.coefficients.iter().all(|&b| b == 0.0));

    let fit_mid = SparseGroupLasso::fit(x.as_ref(), &y, &groups, lmax * 0.15, &cfg)?;
    assert!(fit_mid.converged && fit_mid.max_kkt_violation <= 1e-8);
    assert!(fit_mid.coefficients[0].abs() > 1.0 && fit_mid.coefficients[1].abs() > 0.8);
    // Within-group sparsity or smaller coefficients on noise features 2, 3.
    assert!(fit_mid.coefficients[2].abs() < 0.3 && fit_mid.coefficients[3].abs() < 0.3);

    // Also test Logistic loss and K-fold CV.
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            let eta = 1.5 * x[(i, 0)] - 1.2 * x[(i, 1)];
            if rng.next_f64() < expit(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let cfg_log = SparseGroupLassoConfig {
        loss: PenalizedLoss::Logistic,
        alpha: 0.5,
        ..SparseGroupLassoConfig::default()
    };
    let lmax_log = SparseGroupLasso::lambda_max(x.as_ref(), &y_bin, &groups, &cfg_log)?;
    let fit_log = SparseGroupLasso::fit(x.as_ref(), &y_bin, &groups, lmax_log * 0.3, &cfg_log)?;
    assert!(fit_log.converged && fit_log.max_kkt_violation <= 1e-7);

    let cv = SparseGroupLasso::fit_cv(x.as_ref(), &y, &groups, None, 4, 99, &cfg)?;
    assert!(cv.lambda_1se >= cv.lambda_min);
    assert!(cv.best_fit.active_groups().contains(&0));
    Ok(())
}

// ============================================================================
// 3. FusedLasso (Exact Condat 1D FLSA KKT + 1D ADMM/FISTA + General Graph)
// ============================================================================

#[test]
fn condat_flsa_1d_exact_kkt_and_regression_fused_lasso() -> SoResult<()> {
    let mut rng = SoRng::seed(4103);

    // 1. Verify exact Condat TV KKT across 50 random trials.
    for trial in 0..50 {
        let n = 20 + (trial % 45);
        let y: Vec<f64> = (0..n)
            .map(|i| (if i < n / 2 { -2.0 } else { 3.0 }) + 1.5 * rng.standard_normal())
            .collect();
        let lam2 = 0.2 + 0.15 * ((trial % 10) as f64);
        let beta_tv = flsa_1d(&y, 0.0, lam2)?;

        // Check cumulative residual dual variables s_k = sum_{j=0}^k (y_j - beta_j):
        // |s_k| <= lam2, s_{n-1} == 0, and s_k == +lam2 if beta_{k+1} < beta_k, -lam2 if beta_{k+1} > beta_k.
        let mut s_cum = 0.0_f64;
        for k in 0..(n - 1) {
            s_cum += y[k] - beta_tv[k];
            assert!(
                s_cum.abs() <= lam2 + 1e-11,
                "trial {trial} k={k}: |s_cum|={} > lam2={lam2}",
                s_cum.abs()
            );
            let jump = beta_tv[k + 1] - beta_tv[k];
            if jump > 1e-10 {
                assert!((s_cum + lam2).abs() <= 1e-10);
            } else if jump < -1e-10 {
                assert!((s_cum - lam2).abs() <= 1e-10);
            }
        }
        s_cum += y[n - 1] - beta_tv[n - 1];
        assert!(s_cum.abs() <= 1e-11);

        // Friedman Theorem 1: flsa_1d(y, lam1, lam2) == soft_thresh(flsa_1d(y, 0, lam2), lam1).
        let lam1 = 0.4;
        let beta_flsa = flsa_1d(&y, lam1, lam2)?;
        for (&bf, &bt) in beta_flsa.iter().zip(beta_tv.iter()) {
            let expected = if bt > lam1 {
                bt - lam1
            } else if bt < -lam1 {
                bt + lam1
            } else {
                0.0
            };
            assert!((bf - expected).abs() <= 1e-14);
        }
    }

    // 2. Regression Fused Lasso: ADMM == FISTA == General-Graph ADMM with D = Delta_1.
    let n = 100usize;
    let p = 20usize;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let beta_true: Vec<f64> = (0..p)
        .map(|j| {
            if j < 6 {
                1.5
            } else if j < 14 {
                0.0
            } else {
                -1.2
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            0.7 + mu + 0.3 * rng.standard_normal()
        })
        .collect();

    let cfg_admm = FusedLassoConfig {
        lambda_1: 0.05,
        lambda_2: 0.15,
        fit_intercept: true,
        solver: FusedLassoSolver::Admm,
        rho: None,
        max_iter: 4_000,
        tol: 1e-9,
    };
    let fit_admm = FusedLasso::fit(x.as_ref(), &y, &cfg_admm)?;
    assert!(fit_admm.converged);

    let cfg_fista = FusedLassoConfig {
        solver: FusedLassoSolver::Fista,
        max_iter: 8_000,
        tol: 1e-9,
        ..cfg_admm.clone()
    };
    let fit_fista = FusedLasso::fit(x.as_ref(), &y, &cfg_fista)?;
    assert!(max_abs_diff(&fit_admm.coefficients, &fit_fista.coefficients) < 1e-4);

    // General-graph D = Delta_1 matches 1D chain ADMM.
    let mut d1 = Mat::zeros(p - 1, p);
    for j in 0..(p - 1) {
        d1[(j, j)] = -1.0;
        d1[(j, j + 1)] = 1.0;
    }
    let fit_graph = FusedLasso::fit_graph(x.as_ref(), &y, d1.as_ref(), &cfg_admm)?;
    assert!(fit_graph.converged);
    assert!(max_abs_diff(&fit_admm.coefficients, &fit_graph.coefficients) < 1e-4);

    // High-dimensional p > n Woodbury path in ADMM.
    let x_hi = Mat::from_fn(25, 40, |_, _| rng.standard_normal());
    let y_hi: Vec<f64> = (0..25)
        .map(|i| 1.5 * x_hi[(i, 0)] + 1.5 * x_hi[(i, 1)] + 0.2 * rng.standard_normal())
        .collect();
    let fit_wb = FusedLasso::fit(x_hi.as_ref(), &y_hi, &cfg_admm)?;
    assert!(fit_wb.converged && fit_wb.coefficients.iter().all(|v| v.is_finite()));
    Ok(())
}

// ============================================================================
// 4. ScadRegression & McpRegression (CD, LLA w/ alpha < 1 #295 #2, Convexity)
// ============================================================================

#[test]
fn scad_and_mcp_cd_lla_alpha_lt_one_and_convexity() -> SoResult<()> {
    let mut rng = SoRng::seed(4104);
    let n = 220usize;
    let p = 20usize;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut beta_true = vec![0.0_f64; p];
    beta_true[0] = 3.0;
    beta_true[1] = -2.5;
    beta_true[2] = 2.0;

    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            1.0 + mu + 0.5 * rng.standard_normal()
        })
        .collect();

    // 1. SCAD & MCP firm-thresholding CD unbiased recovery on strong signals.
    let cfg_cd = NonconvexConfig::default();
    let scad_fit = ScadRegression::fit(x.as_ref(), &y, 0.25, &cfg_cd)?;
    let mcp_fit = McpRegression::fit(x.as_ref(), &y, 0.25, &cfg_cd)?;
    assert!(scad_fit.converged && mcp_fit.converged);
    assert!((scad_fit.coefficients[0] - 3.0).abs() < 0.25);
    assert!((mcp_fit.coefficients[0] - 3.0).abs() < 0.25);
    // Noise features should be zeroed out cleanly.
    let scad_noise_nz = scad_fit.coefficients[3..]
        .iter()
        .filter(|&&b| b != 0.0)
        .count();
    assert!(scad_noise_nz <= 2);

    // 2. #295 #2 catch: LLA with alpha = 0.6 (< 1.0) must match CD with alpha = 0.6
    //    (verifying unweighted L2 penalty is NOT scaled by LLA weights).
    let cfg_cd_a = NonconvexConfig {
        alpha: 0.6,
        method: NonconvexMethod::CoordinateDescent,
        ..NonconvexConfig::default()
    };
    let cfg_lla_a = NonconvexConfig {
        alpha: 0.6,
        method: NonconvexMethod::Lla,
        lla_steps: 10,
        ..NonconvexConfig::default()
    };
    let mcp_cd_a = McpRegression::fit(x.as_ref(), &y, 0.3, &cfg_cd_a)?;
    let mcp_lla_a = McpRegression::fit(x.as_ref(), &y, 0.3, &cfg_lla_a)?;
    assert!(
        max_abs_diff(&mcp_cd_a.coefficients, &mcp_lla_a.coefficients) < 1e-3,
        "MCP CD vs LLA (alpha=0.6) mismatch: cd={:?}, lla={:?}",
        &mcp_cd_a.coefficients[..4],
        &mcp_lla_a.coefficients[..4]
    );

    // 3. Regularization path convexity diagnostic & HBIC + K-fold CV.
    let path = ScadRegression::fit_path(x.as_ref(), &y, None, 25, &cfg_cd)?;
    assert_eq!(path.fits.len(), 25);
    assert!(path.convex_min_idx.is_some());
    assert!(path.fits[path.hbic_best_idx].hbic.is_finite());

    let cv = McpRegression::fit_cv(x.as_ref(), &y, None, 5, 55, &cfg_cd)?;
    assert!(cv.lambda_1se >= cv.lambda_min);
    assert!((cv.best_fit.coefficients[0] - 3.0).abs() < 0.3);
    Ok(())
}

// ============================================================================
// 5. FixedXKnockoffs & ModelXKnockoffs (#295 #4 Collinearity Guard + Invariants)
// ============================================================================

#[test]
fn knockoffs_sdp_collinearity_guard_gram_invariants_and_selection() -> SoResult<()> {
    // 1. #295 #4 regression: genuinely PSD near-collinear correlation matrix (min eig < 1e-8) under Sdp!
    let p_col = 6usize;
    let mut rng_col = SoRng::seed(4199);
    let a_raw = Mat::from_fn(40, p_col, |_, _| rng_col.standard_normal());
    // Force column 1 = column 0 + 1e-5 * noise so R is strictly PSD with lambda_min ~ 1e-10 < 1e-8.
    let a_col = Mat::from_fn(40, p_col, |i, j| {
        if j == 1 {
            a_raw[(i, 0)] + 1e-5 * a_raw[(i, 1)]
        } else {
            a_raw[(i, j)]
        }
    });
    let g_col = so_linalg::gram_xtx(a_col.as_ref())?;
    let r_col = Mat::from_fn(p_col, p_col, |i, j| {
        if i == j {
            1.0
        } else {
            g_col[(i, j)] / (g_col[(i, i)] * g_col[(j, j)]).sqrt()
        }
    });
    let s_col = solve_knockoff_s(r_col.as_ref(), KnockoffMethod::Sdp, 100)?;
    assert!(
        s_col
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
    );
    // Non-collinear features should still obtain positive s_j!
    assert!(s_col[4] > 0.3 && s_col[5] > 0.3);

    // 2. SDP sum >= Equi sum on Toeplitz covariance; Asdp feasibility for p > max_block.
    let p_toe = 12usize;
    let r_toe = Mat::from_fn(p_toe, p_toe, |i, j| {
        0.5_f64.powi((i as i32 - j as i32).abs())
    });
    let s_equi = solve_knockoff_s(r_toe.as_ref(), KnockoffMethod::Equi, 100)?;
    let s_sdp = solve_knockoff_s(r_toe.as_ref(), KnockoffMethod::Sdp, 100)?;
    let s_asdp = solve_knockoff_s(r_toe.as_ref(), KnockoffMethod::Asdp, 4)?;
    let sum_equi: f64 = s_equi.iter().sum();
    let sum_sdp: f64 = s_sdp.iter().sum();
    assert!(sum_sdp >= sum_equi - 1e-5);
    assert!(s_asdp.iter().all(|&v| v >= 0.0 && v <= 1.0));

    // 3. FixedXKnockoffs exact Gram invariants & InsufficientObservations check.
    let mut rng = SoRng::seed(4105);
    let n = 120usize;
    let p = 15usize;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let (x_tilde, s_vec) =
        FixedXKnockoffs::construct(x.as_ref(), KnockoffMethod::Sdp, true, 100, 17)?;

    // Center X and X_tilde and verify exact Gram invariants.
    let mut xc = Mat::zeros(n, p);
    let mut xtc = Mat::zeros(n, p);
    for j in 0..p {
        let mx: f64 = (0..n).map(|i| x[(i, j)]).sum::<f64>() / (n as f64);
        let mxt: f64 = (0..n).map(|i| x_tilde[(i, j)]).sum::<f64>() / (n as f64);
        for i in 0..n {
            xc[(i, j)] = x[(i, j)] - mx;
            xtc[(i, j)] = x_tilde[(i, j)] - mxt;
        }
    }
    let mut max_gram_err = 0.0_f64;
    let mut max_cross_err = 0.0_f64;
    for a in 0..p {
        for b in 0..p {
            let g_ab: f64 = (0..n).map(|i| xc[(i, a)] * xc[(i, b)]).sum();
            let gt_ab: f64 = (0..n).map(|i| xtc[(i, a)] * xtc[(i, b)]).sum();
            let gc_ab: f64 = (0..n).map(|i| xc[(i, a)] * xtc[(i, b)]).sum();
            let target_cross = g_ab - if a == b { s_vec[a] } else { 0.0 };
            max_gram_err = max_gram_err.max((gt_ab - g_ab).abs());
            max_cross_err = max_cross_err.max((gc_ab - target_cross).abs());
        }
    }
    assert!(max_gram_err < 1e-9, "max_gram_err={max_gram_err:.3e}");
    assert!(max_cross_err < 1e-9, "max_cross_err={max_cross_err:.3e}");

    // InsufficientObservations when n < 2p + 1
    let x_small = Mat::from_fn(10, 6, |_, _| rng.standard_normal());
    let err = FixedXKnockoffs::construct(x_small.as_ref(), KnockoffMethod::Equi, true, 100, 1);
    assert!(matches!(err, Err(SoError::InsufficientObservations { .. })));

    // 4. Signal recovery with FixedX (LassoSignedMax) & ModelX (LassoCoefDiff + Ledoit-Wolf).
    let y: Vec<f64> = (0..n)
        .map(|i| {
            3.5 * x[(i, 0)] - 3.2 * x[(i, 1)]
                + 3.0 * x[(i, 2)]
                + 2.8 * x[(i, 3)]
                + 0.5 * rng.standard_normal()
        })
        .collect();
    let cfg_fx = KnockoffConfig {
        method: KnockoffMethod::Sdp,
        stat: KnockoffStat::LassoSignedMax,
        fdr_mode: KnockoffFdrMode::KnockoffPlus,
        fdr: 0.2,
        seed: 23,
        ..KnockoffConfig::default()
    };
    let res_fx = FixedXKnockoffs::select(x.as_ref(), &y, &cfg_fx)?;
    assert!(res_fx.selected.contains(&0) && res_fx.selected.contains(&1));

    let cfg_mx = KnockoffConfig {
        method: KnockoffMethod::Sdp,
        stat: KnockoffStat::LassoCoefDiff,
        fdr_mode: KnockoffFdrMode::Knockoff,
        fdr: 0.2,
        seed: 29,
        ..KnockoffConfig::default()
    };
    let res_mx = ModelXKnockoffs::select(x.as_ref(), &y, None, None, &cfg_mx)?;
    assert!(res_mx.selected.contains(&0) && res_mx.selected.contains(&1));

    // Exact knockoff_threshold check
    let t_k = knockoff_threshold(&[5.0, 4.0, 3.0, -1.0, 0.2], 0.2, KnockoffFdrMode::Knockoff)?;
    assert_eq!(t_k, 3.0);
    Ok(())
}

// ============================================================================
// 6. Selective Inference (Lee–Sun–Sun–Taylor Polyhedron + #295 #3 + Duality)
// ============================================================================

#[test]
fn selective_inference_lasso_matches_full_polyhedron_and_duality() -> SoResult<()> {
    let mut rng = SoRng::seed(4106);
    let n = 80usize;
    let p = 10usize;
    let sigma = 1.0_f64;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let y: Vec<f64> = (0..n)
        .map(|i| 1.4 * x[(i, 0)] - 1.1 * x[(i, 1)] + sigma * rng.standard_normal())
        .collect();

    let cfg = SelectiveInferenceConfig {
        lambda_scale: LassoLambdaScale::NormalizedOverN,
        fit_intercept: false,
        alpha: 0.05,
        ..SelectiveInferenceConfig::default()
    };
    let res = selective_inference_lasso(x.as_ref(), &y, 0.35, sigma, None, &cfg)?;
    assert!(!res.rows.is_empty());

    // Build explicit full polyhedron A y <= b and verify O(k) shortcut matches to < 1e-10!
    let k = res.active_set.len();
    let x_e = Mat::from_fn(n, k, |i, a| x[(i, res.active_set[a])]);
    let xte_xe = so_linalg::gram_xtx(x_e.as_ref())?;
    let c_mat = so_linalg::CholeskySolver::factor(xte_xe.as_ref())?.inverse()?;
    let x_e_pinv = so_linalg::mat_mul(c_mat.as_ref(), x_e.as_ref().transpose())?;
    let s_e: Vec<f64> = res.signs.iter().map(|&s| f64::from(s)).collect();
    let c_se = so_linalg::mat_vec_mul(c_mat.as_ref(), &s_e)?;

    // Build A_1 (k x n) and b_1 (k).
    let a1 = Mat::from_fn(k, n, |m, i| -s_e[m] * x_e_pinv[(m, i)]);
    let b1: Vec<f64> = (0..k).map(|m| -res.lambda_raw * s_e[m] * c_se[m]).collect();

    for (a, row) in res.rows.iter().enumerate() {
        let eta: Vec<f64> = (0..n).map(|i| x_e_pinv[(a, i)]).collect();
        let poly = selective_inference_polyhedral(&y, a1.as_ref(), &b1, &eta, sigma, cfg.alpha)?;
        assert!((row.estimate - poly.estimate).abs() < 1e-11);
        assert!((row.std_error - poly.std_error).abs() < 1e-11);
        if row.v_minus.is_finite() {
            assert!((row.v_minus - poly.v_minus).abs() < 1e-10);
        }
        if row.v_plus.is_finite() {
            assert!((row.v_plus - poly.v_plus).abs() < 1e-10);
        }
        assert!((row.p_value - poly.p_value).abs() < 1e-10);
        assert!((row.conf_int.lower - poly.conf_int.lower).abs() < 1e-9);
        assert!((row.conf_int.upper - poly.conf_int.upper).abs() < 1e-9);

        // Exact test/CI duality: p_value < alpha iff 0 is strictly outside [lower, upper].
        if row.p_value < cfg.alpha - 1e-6 {
            assert!(row.conf_int.lower > 0.0 || row.conf_int.upper < 0.0);
        } else if row.p_value > cfg.alpha + 1e-6 {
            assert!(row.conf_int.lower <= 0.0 && 0.0 <= row.conf_int.upper);
        }
    }

    // Extreme-tail & straddling-0 stability test (#295 #3): 1D truncated normal at 25 sigma & straddling 0.
    let y_ext = vec![25.0005];
    let a_ext = Mat::from_fn(2, 1, |r, _| if r == 0 { -1.0 } else { 1.0 });
    let b_ext = vec![-25.0, 25.001];
    let poly_ext =
        selective_inference_polyhedral(&y_ext, a_ext.as_ref(), &b_ext, &[1.0], 1.0, 0.05)?;
    assert!(poly_ext.p_value.is_finite() && (0.0..=1.0).contains(&poly_ext.p_value));
    assert!(poly_ext.conf_int.lower.is_finite() && poly_ext.conf_int.upper.is_finite());

    let y_str = vec![0.1];
    let b_str = vec![1.5, 1.5]; // [-1.5, 1.5] straddling 0 with p_out < 0.75
    let poly_str =
        selective_inference_polyhedral(&y_str, a_ext.as_ref(), &b_str, &[1.0], 1.0, 0.05)?;
    assert!(
        poly_str.p_value > 0.8 && poly_str.conf_int.lower < 0.0 && poly_str.conf_int.upper > 0.0
    );
    Ok(())
}

// ============================================================================
// 7. Fpca (Dense, Smooth, Sparse PACE + #295 #3 Pair Guard)
// ============================================================================

#[test]
fn fpca_dense_smooth_and_pace_sparse_with_guard() -> SoResult<()> {
    let mut rng = SoRng::seed(4107);
    let m = 41usize;
    let grid: Vec<f64> = (0..m).map(|k| (k as f64) / ((m - 1) as f64)).collect();
    let phi1_true: Vec<f64> = grid
        .iter()
        .map(|&t| (2.0_f64).sqrt() * (2.0 * PI * t).sin())
        .collect();
    let phi2_true: Vec<f64> = grid
        .iter()
        .map(|&t| (2.0_f64).sqrt() * (2.0 * PI * t).cos())
        .collect();

    let n = 80usize;
    let mut curves = Mat::zeros(n, m);
    for i in 0..n {
        let s1 = 2.0 * rng.standard_normal();
        let s2 = 0.8 * rng.standard_normal();
        for j in 0..m {
            curves[(i, j)] = 1.0 + 0.5 * grid[j] + s1 * phi1_true[j] + s2 * phi2_true[j];
        }
    }

    // 1. Dense FPCA (Simpson rule) exact W-orthonormality & reconstruction.
    let cfg = FpcaConfig {
        n_components: Some(2),
        quadrature: QuadratureRule::Simpson,
        ..FpcaConfig::default()
    };
    let fit = Fpca::fit(curves.as_ref(), &grid, &cfg)?;
    assert_eq!(fit.eigenvalues.len(), 2);
    // Check Phi^T W Phi == I_2
    let w = quadrature_weights(&grid, QuadratureRule::Simpson)?;
    for a in 0..2 {
        for b in 0..2 {
            let ip: f64 = (0..m)
                .map(|j| w[j] * fit.eigenfunctions[(j, a)] * fit.eigenfunctions[(j, b)])
                .sum();
            let target = if a == b { 1.0 } else { 0.0 };
            assert!((ip - target).abs() < 1e-12, "Phi^T W Phi[{a},{b}] = {ip}");
        }
    }
    let scores_proj = fit.project(curves.as_ref())?;
    let recon = fit.reconstruct(scores_proj.as_ref())?;
    let mut max_rec_err = 0.0_f64;
    for i in 0..n {
        for j in 0..m {
            max_rec_err = max_rec_err.max((recon[(i, j)] - curves[(i, j)]).abs());
        }
    }
    assert!(max_rec_err < 1e-10, "max_rec_err={max_rec_err:.3e}");

    // 2. Silverman smooth FPCA strictly smooths noisy eigenfunctions.
    let noisy = Mat::from_fn(n, m, |i, j| curves[(i, j)] + 0.35 * rng.standard_normal());
    let fit_raw = Fpca::fit(
        noisy.as_ref(),
        &grid,
        &FpcaConfig {
            n_components: Some(2),
            smoothing_lambda: 0.0,
            ..FpcaConfig::default()
        },
    )?;
    let fit_sm = Fpca::fit(
        noisy.as_ref(),
        &grid,
        &FpcaConfig {
            n_components: Some(2),
            smoothing_lambda: 1e-3,
            ..FpcaConfig::default()
        },
    )?;
    let roughness = |phi: &Mat<f64>| -> f64 {
        (1..(m - 1))
            .map(|j| {
                let d2 = phi[(j + 1, 0)] - 2.0 * phi[(j, 0)] + phi[(j - 1, 0)];
                d2 * d2
            })
            .sum()
    };
    assert!(roughness(&fit_sm.eigenfunctions) < roughness(&fit_raw.eigenfunctions));

    // 3. PACE sparse FPCA + #295 #3 pair guard!
    let singleton_subjects: Vec<SparseCurve> = (0..10)
        .map(|i| SparseCurve {
            times: vec![(i as f64) / 10.0],
            values: vec![1.0],
        })
        .collect();
    let err_guard = Fpca::fit_sparse(&singleton_subjects, &PaceConfig::default());
    assert!(matches!(
        err_guard,
        Err(SoError::InsufficientObservations { .. })
    ));

    let mut sparse_subjects = Vec::with_capacity(60);
    for _ in 0..60 {
        let s1 = 1.8 * rng.standard_normal();
        let ni = 5usize;
        let mut times = Vec::with_capacity(ni);
        let mut values = Vec::with_capacity(ni);
        for _ in 0..ni {
            let t = rng.next_f64();
            let val =
                0.5 + (2.0_f64).sqrt() * (2.0 * PI * t).sin() * s1 + 0.25 * rng.standard_normal();
            times.push(t);
            values.push(val);
        }
        sparse_subjects.push(SparseCurve { times, values });
    }
    let pace = Fpca::fit_sparse(
        &sparse_subjects,
        &PaceConfig {
            grid_size: 31,
            n_components: Some(2),
            ..PaceConfig::default()
        },
    )?;
    assert!(pace.noise_variance > 0.0 && pace.noise_variance < 0.5);
    assert!(pace.eigenvalues[0] > 1.0);
    let (sc, om, rec, se) = pace.predict_subject(&sparse_subjects[0])?;
    assert_eq!(sc.len(), 2);
    assert_eq!(om.nrows(), 2);
    assert_eq!(rec.len(), 31);
    assert!(se.iter().all(|&s| s.is_finite() && s >= 0.0));
    Ok(())
}

// ============================================================================
// 8. ScalarOnFunctionReg (`SoFR`) & FunctionOnScalarReg (`FoSR`)
// ============================================================================

#[test]
fn sofr_gaussian_binomial_and_fosr_gls_recovery() -> SoResult<()> {
    let mut rng = SoRng::seed(4108);
    let n = 120usize;
    let m = 31usize;
    let grid: Vec<f64> = (0..m).map(|k| (k as f64) / ((m - 1) as f64)).collect();
    let w = quadrature_weights(&grid, QuadratureRule::Trapezoidal)?;
    let beta_true: Vec<f64> = grid.iter().map(|&t| (2.0 * PI * t).sin()).collect();

    // Smooth random functional covariates spanning level, slope, and Fourier harmonics.
    let mut x_func = Mat::zeros(n, m);
    for i in 0..n {
        let a0 = rng.standard_normal();
        let a_lin = rng.standard_normal();
        let a1 = rng.standard_normal();
        let a2 = rng.standard_normal();
        let a3 = rng.standard_normal();
        let a4 = rng.standard_normal();
        for j in 0..m {
            let t = grid[j];
            x_func[(i, j)] = a0
                + a_lin * (t - 0.5)
                + a1 * (2.0 * PI * t).sin()
                + a2 * (2.0 * PI * t).cos()
                + 0.5 * a3 * (4.0 * PI * t).sin()
                + 0.5 * a4 * (4.0 * PI * t).cos();
        }
    }
    let z_scalar = Mat::from_fn(n, 1, |_, _| rng.standard_normal());
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let integral: f64 = (0..m).map(|j| x_func[(i, j)] * w[j] * beta_true[j]).sum();
            1.5 + 0.8 * z_scalar[(i, 0)] + integral + 0.15 * rng.standard_normal()
        })
        .collect();

    let fp = FunctionalPredictor::new(x_func.as_ref(), &grid);
    let sofr = ScalarOnFunctionReg::fit(
        &y,
        Some(z_scalar.as_ref()),
        &[fp],
        &SofrConfig {
            family: GlmFamily::Gaussian,
            method: GamSmoothingMethod::Reml,
            n_sim_draws: 500,
            ..SofrConfig::default()
        },
    )?;
    assert!(sofr.converged);
    assert!((sofr.scalar_coefs[0] - 0.8).abs() < 0.1);
    let eff = &sofr.functional_effects[0];
    let l2_err: f64 = (0..m)
        .map(|j| w[j] * (eff.beta[j] - beta_true[j]).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(l2_err < 0.25, "SoFR L2 beta error = {l2_err:.3e}");
    assert!(eff.simultaneous_crit >= 1.95);
    for j in 0..m {
        assert!(eff.simultaneous_lower[j] <= eff.pointwise_lower[j] + 1e-12);
        assert!(eff.simultaneous_upper[j] >= eff.pointwise_upper[j] - 1e-12);
    }
    let pred = sofr.predict(Some(z_scalar.as_ref()), &[x_func.as_ref()])?;
    assert!(max_abs_diff(&pred, &sofr.fitted) < 1e-10);

    // Binomial SoFR via Laplace-REML.
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            let integral: f64 = (0..m).map(|j| x_func[(i, j)] * w[j] * beta_true[j]).sum();
            let eta = 0.2 + 2.0 * integral;
            if rng.next_f64() < expit(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let sofr_bin = ScalarOnFunctionReg::fit(
        &y_bin,
        None,
        &[FunctionalPredictor::new(x_func.as_ref(), &grid)],
        &SofrConfig {
            family: GlmFamily::Binomial,
            method: GamSmoothingMethod::Reml,
            n_sim_draws: 300,
            ..SofrConfig::default()
        },
    )?;
    assert!(sofr_bin.converged && sofr_bin.fitted.iter().all(|&p| p > 0.0 && p < 1.0));

    // Function-on-Scalar Regression (`FoSR`) with correlated functional errors.
    let x_fosr = Mat::from_fn(
        n,
        2,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let b0_true: Vec<f64> = grid.iter().map(|&t| 1.0 + (PI * t).cos()).collect();
    let b1_true: Vec<f64> = grid.iter().map(|&t| 1.5 * (2.0 * PI * t).sin()).collect();
    let mut y_curves = Mat::zeros(n, m);
    for i in 0..n {
        let u_err = 0.3 * rng.standard_normal();
        for j in 0..m {
            y_curves[(i, j)] = b0_true[j]
                + x_fosr[(i, 1)] * b1_true[j]
                + u_err * (PI * grid[j]).sin()
                + 0.1 * rng.standard_normal();
        }
    }
    let fosr = FunctionOnScalarReg::fit(
        y_curves.as_ref(),
        x_fosr.as_ref(),
        &grid,
        &FosrConfig {
            n_basis: 12,
            n_sim_draws: 500,
            ..FosrConfig::default()
        },
    )?;
    assert_eq!(fosr.predictors.len(), 2);
    let err_b1: f64 = (0..m)
        .map(|j| w[j] * (fosr.predictors[1].beta[j] - b1_true[j]).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(err_b1 < 0.2, "FoSR beta_1 L2 error = {err_b1:.3e}");
    let fosr_pred = fosr.predict(x_fosr.as_ref())?;
    let mut pred_diff = 0.0_f64;
    for i in 0..n {
        for j in 0..m {
            pred_diff = pred_diff.max((fosr_pred[(i, j)] - fosr.fitted[(i, j)]).abs());
        }
    }
    assert!(pred_diff < 1e-11);
    Ok(())
}

// ============================================================================
// 9. Functional Depth (Tie-Exact MBD & FMD) & Curve Registration (Landmark & SRVF)
// ============================================================================

#[test]
fn functional_depth_tie_exact_and_curve_registration() -> SoResult<()> {
    // 1. Tie-exact MBD vs brute-force O(n^2 M) definition with deliberate ties.
    let n = 12usize;
    let m = 8usize;
    let curves = Mat::from_fn(n, m, |i, j| ((i % 4) as f64) + 0.5 * ((i + j) % 3) as f64);
    let mbd_fast = modified_band_depth(curves.as_ref(), None)?;

    let comb_n2 = 0.5 * (n as f64) * ((n - 1) as f64);
    let mut mbd_brute = vec![0.0_f64; n];
    for i in 0..n {
        let mut tot = 0.0_f64;
        for a in 0..n {
            for b in (a + 1)..n {
                let mut inside = 0usize;
                for t in 0..m {
                    let lo = curves[(a, t)].min(curves[(b, t)]);
                    let hi = curves[(a, t)].max(curves[(b, t)]);
                    if curves[(i, t)] >= lo && curves[(i, t)] <= hi {
                        inside += 1;
                    }
                }
                tot += (inside as f64) / (m as f64);
            }
        }
        mbd_brute[i] = tot / comb_n2;
    }
    assert!(
        max_abs_diff(&mbd_fast, &mbd_brute) < 1e-13,
        "MBD tie-exact mismatch: fast={mbd_fast:?}, brute={mbd_brute:?}"
    );

    let fmd = fraiman_muniz_depth(curves.as_ref(), None)?;
    assert!(fmd.iter().all(|&d| (0.5..=1.0).contains(&d)));

    // 2. Landmark registration aligns shifted peaks exactly & keeps warps strictly monotone.
    let m_reg = 41usize;
    let grid: Vec<f64> = (0..m_reg)
        .map(|k| (k as f64) / ((m_reg - 1) as f64))
        .collect();
    let peaks = [0.32, 0.45, 0.55, 0.68];
    let n_reg = peaks.len();
    let bump_curves = Mat::from_fn(n_reg, m_reg, |i, j| {
        let d = grid[j] - peaks[i];
        (-40.0 * d * d).exp()
    });
    let landmarks = Mat::from_fn(n_reg, 1, |i, _| peaks[i]);
    let lm_res = register_landmark(bump_curves.as_ref(), &grid, landmarks.as_ref())?;
    for i in 0..n_reg {
        for j in 1..m_reg {
            assert!(lm_res.warps[(i, j)] > lm_res.warps[(i, j - 1)]);
        }
        // Peak of registered curve should sit at target mean landmark 0.50!
        let argmax = (0..m_reg)
            .max_by(|&a, &b| lm_res.registered[(i, a)].total_cmp(&lm_res.registered[(i, b)]))
            .unwrap_or(0);
        assert!((grid[argmax] - 0.5).abs() <= 0.03);
    }

    // 3. Elastic SRVF registration aligns shifted Gaussian bumps and shrinks cross-sectional variance.
    let var_before: f64 = (0..m_reg)
        .map(|j| {
            let mean_j: f64 = (0..n_reg).map(|i| bump_curves[(i, j)]).sum::<f64>() / (n_reg as f64);
            (0..n_reg)
                .map(|i| (bump_curves[(i, j)] - mean_j).powi(2))
                .sum::<f64>()
        })
        .sum();
    let srvf_res = register_srvf(
        bump_curves.as_ref(),
        &grid,
        &SrvfConfig {
            lambda_warp: 0.0,
            max_karcher_iter: 4,
            dp_nbhd: 5,
            tol: 1e-4,
        },
    )?;
    let var_after: f64 = (0..m_reg)
        .map(|j| {
            let mean_j: f64 =
                (0..n_reg).map(|i| srvf_res.registered[(i, j)]).sum::<f64>() / (n_reg as f64);
            (0..n_reg)
                .map(|i| (srvf_res.registered[(i, j)] - mean_j).powi(2))
                .sum::<f64>()
        })
        .sum();
    assert!(
        var_after < 0.25 * var_before,
        "SRVF failed to reduce phase variance: before={var_before:.3e}, after={var_after:.3e}"
    );
    for i in 0..n_reg {
        assert!((srvf_res.warps[(i, 0)] - grid[0]).abs() < 1e-12);
        assert!((srvf_res.warps[(i, m_reg - 1)] - grid[m_reg - 1]).abs() < 1e-12);
        for j in 1..m_reg {
            assert!(srvf_res.warps[(i, j)] >= srvf_res.warps[(i, j - 1)] - 1e-12);
        }
    }
    Ok(())
}
