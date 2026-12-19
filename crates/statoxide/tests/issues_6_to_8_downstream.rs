//! Integration, oracle parity, adversarial boundary, and release performance-budget tests for
//! lightweight slice primitives (`quantile_sorted`, `pearson_corr`, `spearman_corr`,
//! `hac_mean_test`), Gram-matrix sufficient-statistic solvers & non-negative Ridge
//! (`GramSufficientStats`, `center_gram_sufficient_stats`, `solve_elastic_net_gram_cd`,
//! `solve_elastic_net_gram_path`, `solve_ridge_gram`, `RidgeModel::{fit_non_negative, fit_cv_with_options}`),
//! and high-dimensional covariance / fast ARMA primitives (`ledoit_wolf_cov_low_rank`,
//! `ledoit_wolf_cov_pairwise_nan`, `ewma_cov`, `is_ar_stationary`, `hannan_rissanen_arma`).

#![cfg(all(
    feature = "stats",
    feature = "infer",
    feature = "optim",
    feature = "reg",
    feature = "multivar",
    feature = "tsa"
))]

use std::hint::black_box;
use std::time::Instant;

use statoxide::linalg::{ColPivQrSolver, ColRef, Par, gram_xtx, woodbury_update};
use statoxide::optim::{solve_elastic_net_cd, solve_elastic_net_path};
use statoxide::prelude::*;
use statoxide::stats::{cov_matrix, mean_estimate, quantile, t_test_1samp};

fn max_abs_diff_slice(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn max_abs_diff_mat(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> f64 {
    assert_eq!(a.nrows(), b.nrows());
    assert_eq!(a.ncols(), b.ncols());
    let mut m = 0.0_f64;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            m = m.max((a[(i, j)] - b[(i, j)]).abs());
        }
    }
    m
}

// ============================================================================
// 1. Lightweight Slice Quantile, Correlation, & 1D HAC Primitives
// ============================================================================

#[test]
fn quantile_sorted_matches_r1_to_r9_and_enforces_o1_safety_guards() {
    let sorted: Vec<f64> = (1..=2520).map(|i| i as f64).collect();
    // Exact Hyndman-Fan R7 oracle on [1.0, ..., 2520.0] at q = 0.95: 1 + 0.95 * 2519 = 2394.05.
    let q95 = quantile_sorted(&sorted, 0.95, QuantileMethod::R7).unwrap();
    assert!((q95 - 2394.05).abs() <= 1e-12, "q95={q95}");

    let methods = [
        QuantileMethod::R1,
        QuantileMethod::R2,
        QuantileMethod::R3,
        QuantileMethod::R4,
        QuantileMethod::R5,
        QuantileMethod::R6,
        QuantileMethod::R7,
        QuantileMethod::R8,
        QuantileMethod::R9,
    ];
    let sample_sorted = [-5.0, -2.25, 0.0, 0.0, 1.5, 4.0, 9.75, 14.0, 22.5];
    for &method in &methods {
        for &q in &[0.0, 0.1, 0.25, 0.5, 0.73, 0.95, 1.0] {
            let fast = quantile_sorted(&sample_sorted, q, method).unwrap();
            let full = quantile(&sample_sorted, q, method).unwrap();
            assert!(
                (fast - full).abs() <= 1e-14,
                "method={method:?}, q={q}, fast={fast}, full={full}"
            );
        }
    }

    // Opposite-sign extreme interpolation must avoid hi - lo overflow and 0.0 * inf NaN.
    let extreme = [-1.0e308, 1.0e308];
    assert_eq!(
        quantile_sorted(&extreme, 0.0, QuantileMethod::R7).unwrap(),
        -1.0e308
    );
    assert_eq!(
        quantile_sorted(&extreme, 0.5, QuantileMethod::R7).unwrap(),
        0.0
    );
    assert_eq!(
        quantile_sorted(&extreme, 1.0, QuantileMethod::R7).unwrap(),
        1.0e308
    );

    // Negative / boundary guards.
    assert!(matches!(
        quantile_sorted(&[], 0.5, QuantileMethod::R7),
        Err(SoError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        quantile_sorted(&[1.0, 2.0], -0.01, QuantileMethod::R7),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        quantile_sorted(&[1.0, 2.0], f64::NAN, QuantileMethod::R7),
        Err(SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        quantile_sorted(&[5.0, 2.0, 1.0], 0.5, QuantileMethod::R7),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        quantile_sorted(&[f64::NAN, 1.0, 2.0], 0.5, QuantileMethod::R7),
        Err(SoError::NonFiniteInput { index: 0, .. })
    ));
    assert!(matches!(
        quantile_sorted(&[0.0, 1.0, f64::INFINITY], 0.5, QuantileMethod::R7),
        Err(SoError::NonFiniteInput { index: 2, .. })
    ));
    // Local bracket inversion caught in O(1).
    assert!(matches!(
        quantile_sorted(&[0.0, 3.0, 2.0, 5.0], 0.5, QuantileMethod::R7),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        quantile_sorted(&[0.0, f64::NAN, 2.0, 5.0], 0.5, QuantileMethod::R7),
        Err(SoError::NonFiniteInput { index: 1, .. })
    ));
}

#[test]
fn pearson_and_spearman_corr_support_n2_scale_invariance_and_constant_guards() {
    // n = 2 edge case (pearson_r / spearman_r require n >= 3).
    assert!((pearson_corr(&[1.0, 2.0], &[3.0, 5.0]).unwrap() - 1.0).abs() <= 1e-15);
    assert!((pearson_corr(&[1.0, 2.0], &[5.0, 3.0]).unwrap() + 1.0).abs() <= 1e-15);
    assert!((spearman_corr(&[1.0, 2.0], &[3.0, 5.0]).unwrap() - 1.0).abs() <= 1e-15);
    assert!((spearman_corr(&[1.0, 2.0], &[5.0, 3.0]).unwrap() + 1.0).abs() <= 1e-15);

    // Exact parity with full hypothesis-test wrappers and scale invariance across 1e+-100 & 2^+-300.
    let x = [1.2, 2.5, 2.5, 4.1, 5.7, 6.0, 8.3, 9.9];
    let y = [0.8, 1.9, 2.4, 3.0, 6.2, 5.5, 7.1, 10.4];
    let pr_ref = pearson_r(&x, &y, Alternative::TwoSided).unwrap().statistic;
    let sr_ref = spearman_r(&x, &y, Alternative::TwoSided).unwrap().statistic;
    let pr = pearson_corr(&x, &y).unwrap();
    let sr = spearman_corr(&x, &y).unwrap();
    assert!((pr - pr_ref).abs() <= 1e-15);
    assert!((sr - sr_ref).abs() <= 1e-15);

    for &scale in &[1e-100, 2.0_f64.powi(-300), 2.0_f64.powi(300), 1e100] {
        let xs: Vec<f64> = x.iter().map(|&v| v * scale).collect();
        let ys: Vec<f64> = y.iter().map(|&v| v * scale).collect();
        assert!((pearson_corr(&xs, &ys).unwrap() - pr).abs() <= 1e-14);
        assert!((spearman_corr(&xs, &ys).unwrap() - sr).abs() <= 1e-14);
    }

    // Constant slices (including binary-inexact 0.1) and n < 2 must error cleanly.
    assert!(matches!(
        pearson_corr(&[0.1; 7], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        spearman_corr(&[0.1; 7], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        pearson_corr(&[1.0], &[2.0]),
        Err(SoError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        spearman_corr(&[1.0, 2.0], &[1.0, 2.0, 3.0]),
        Err(SoError::DimensionMismatch { .. })
    ));
}

#[test]
fn hac_mean_test_matches_sandwich_newey_west_and_estimate_infer_oracles() {
    // Pinned R sandwich::NeweyWest(lm(x ~ 1), lag=L, prewhite=FALSE, adjust=TRUE/FALSE) oracle.
    let x = [0.01, -0.02, 0.03, 0.01, 0.04, -0.01, 0.02, 0.00];

    let spec_l0 = HacSpec {
        kernel: HacKernel::Bartlett,
        bandwidth: HacBandwidth::FixedLags(0),
    };
    let r_l0_raw = hac_mean_test(&x, spec_l0, false).unwrap();
    assert!((r_l0_raw.mean - 0.01).abs() <= 1e-15);
    assert!((r_l0_raw.se - 0.006614378277661475).abs() <= 1e-14);
    assert!((r_l0_raw.t_stat - 1.5118578920369092).abs() <= 1e-14);
    assert_eq!(r_l0_raw.n, 8);

    let r_l0_adj = hac_mean_test(&x, spec_l0, true).unwrap();
    let iid_t = t_test_1samp(&x, 0.0, Alternative::TwoSided).unwrap();
    assert!((r_l0_adj.se - 0.007071067811865473).abs() <= 1e-14);
    assert!((r_l0_adj.t_stat - 1.4142135623730956).abs() <= 1e-14);
    assert!((r_l0_adj.t_stat - iid_t.statistic).abs() <= 1e-14);
    assert!(
        (r_l0_adj.long_run_variance - (x.len() as f64) * r_l0_adj.se * r_l0_adj.se).abs() <= 1e-15
    );

    let spec_l2 = HacSpec {
        kernel: HacKernel::Bartlett,
        bandwidth: HacBandwidth::FixedLags(2),
    };
    let r_l2_raw = hac_mean_test(&x, spec_l2, false).unwrap();
    assert!((r_l2_raw.se - 0.004894725051862802).abs() <= 1e-14);
    assert!((r_l2_raw.t_stat - 2.0430156738209977).abs() <= 1e-14);

    let r_l2_adj = hac_mean_test(&x, spec_l2, true).unwrap();
    assert!((r_l2_adj.se - 0.005232681184722834).abs() <= 1e-14);
    assert!((r_l2_adj.t_stat - 1.9110661718118191).abs() <= 1e-14);

    // Serde round-trip check.
    let json = serde_json::to_string(&r_l2_adj).unwrap();
    let back: MeanHacResult = serde_json::from_str(&json).unwrap();
    assert_eq!(back, r_l2_adj);

    // Heap path (n = 600 > 512) + AutoAndrews1991 parity vs Sample / Estimate::infer(Hac).
    let mut rng = SoRng::seed(1234);
    let n_big = 600usize;
    let mut series = vec![0.0_f64; n_big];
    let mut prev = 0.0_f64;
    for slot in &mut series {
        let e = rng.standard_normal();
        prev = 0.55 * prev + e;
        *slot = 0.15 + prev;
    }
    let unit_ids: Vec<i64> = (0..n_big as i64).collect();
    let time_ids: Vec<i64> = (0..n_big as i64).collect();
    let sample = Sample::new(&unit_ids, None)
        .unwrap()
        .with_time_axis(&time_ids)
        .unwrap();
    let est = mean_estimate(&sample.rows(), &series).unwrap();

    for spec in [
        HacSpec {
            kernel: HacKernel::Bartlett,
            bandwidth: HacBandwidth::AutoNeweyWest1994,
        },
        HacSpec {
            kernel: HacKernel::QuadraticSpectral,
            bandwidth: HacBandwidth::AutoAndrews1991,
        },
    ] {
        let inf = est
            .infer(&InferenceRequest::new(InferenceVcov::Hac(spec)))
            .unwrap();
        let fast = hac_mean_test(&series, spec, false).unwrap();
        assert!((fast.mean - inf.estimate).abs() <= 1e-14);
        assert!((fast.se - inf.std_error.unwrap()).abs() <= 1e-13);
        assert!((fast.t_stat - inf.statistic.unwrap()).abs() <= 1e-13);
        assert!((fast.p_value - inf.p_value.unwrap()).abs() <= 1e-13);
    }

    // Negative / invalid guards.
    assert!(matches!(
        hac_mean_test(&[0.5; 10], spec_l0, true),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        hac_mean_test(&[1.0], spec_l0, false),
        Err(SoError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        hac_mean_test(
            &[1.0, 2.0, 3.0],
            HacSpec {
                kernel: HacKernel::Bartlett,
                bandwidth: HacBandwidth::FixedLags(3),
            },
            false,
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        hac_mean_test(
            &[1.0, 2.0],
            HacSpec {
                kernel: HacKernel::Bartlett,
                bandwidth: HacBandwidth::AutoAndrews1991,
            },
            false,
        ),
        Err(SoError::InsufficientObservations { .. })
    ));
}

// ============================================================================
// 2. Gram-Matrix Sufficient-Statistic Solvers & Non-Negative Ridge
// ============================================================================

#[test]
fn gram_sufficient_stats_validation_guards_and_benign_jitter_projection() {
    // 1. Asymmetry -> InvalidInput.
    let asym = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) | (1, 1) => 4.0,
        (0, 1) => 1.0,
        _ => 1.05,
    });
    let g_asym = GramSufficientStats {
        xtx: asym.as_ref(),
        xty: &[1.0, 1.0],
        n: 10,
        x_mean: None,
        y_mean: None,
    };
    assert!(matches!(
        g_asym.validate_psd(),
        Err(SoError::InvalidInput(_))
    ));

    // 2. Negative diagonal -> NumericalInstability (including tiny scale 1e-20).
    let neg_diag = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => 1e-20,
        (1, 1) => -1e-20,
        _ => 0.0,
    });
    let g_neg = GramSufficientStats {
        xtx: neg_diag.as_ref(),
        xty: &[0.0, 0.0],
        n: 10,
        x_mean: None,
        y_mean: None,
    };
    assert!(matches!(
        g_neg.validate_psd(),
        Err(SoError::NumericalInstability(_))
    ));

    // 3. Cauchy-Schwarz violation -> NumericalInstability.
    let cs_bad = Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 1.5 });
    let g_cs = GramSufficientStats {
        xtx: cs_bad.as_ref(),
        xty: &[1.0, 1.0],
        n: 10,
        x_mean: None,
        y_mean: None,
    };
    assert!(matches!(
        g_cs.validate_psd(),
        Err(SoError::NumericalInstability(_))
    ));

    // 4. Indefinite matrix (passes diag & 2x2 CS, fails spectral guard: lambda_min = -0.2).
    // Diagonal = 1, off-diagonal = -0.6 => eigenvalues [1 - 1.2 = -0.2, 1.6, 1.6].
    let indef = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else { -0.6 });
    let g_indef = GramSufficientStats {
        xtx: indef.as_ref(),
        xty: &[1.0, 1.0, 1.0],
        n: 10,
        x_mean: None,
        y_mean: None,
    };
    assert!(matches!(
        g_indef.validate_psd(),
        Err(SoError::NumericalInstability(_))
    ));

    // 5. Benign subtraction jitter in [-1e-11, 0) is cleanly projected to PSD.
    let jitter = Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 1.0 + 1e-11 });
    let g_jit = GramSufficientStats {
        xtx: jitter.as_ref(),
        xty: &[1.0, 1.0],
        n: 10,
        x_mean: None,
        y_mean: None,
    };
    let validated = g_jit.validate_psd().unwrap();
    assert!(validated.eigenvalues[0] >= 0.0);
    let eig_check = SymEigSolver::factor_with_par(validated.g_psd.as_ref(), Par::Seq).unwrap();
    assert!(eig_check.eigenvalues()[0] >= -1e-14);

    // 6. Mismatched x_mean / y_mean & fit_intercept=false conflict.
    let ok_mat = Mat::<f64>::identity(2, 2);
    let bad_pair = GramSufficientStats {
        xtx: ok_mat.as_ref(),
        xty: &[1.0, 2.0],
        n: 10,
        x_mean: Some(&[0.0, 0.0]),
        y_mean: None,
    };
    assert!(matches!(
        bad_pair.validate_psd(),
        Err(SoError::InvalidInput(_))
    ));
    let good_centered = GramSufficientStats {
        xtx: ok_mat.as_ref(),
        xty: &[1.0, 2.0],
        n: 10,
        x_mean: Some(&[0.5, -0.5]),
        y_mean: Some(1.0),
    };
    let cfg_no_int = CoordinateDescentConfig {
        fit_intercept: false,
        ..CoordinateDescentConfig::default()
    };
    assert!(matches!(
        solve_elastic_net_gram_cd(&good_centered, 0.1, None, &cfg_no_int),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn gram_elastic_net_and_non_negative_ridge_match_raw_and_sklearn_oracles() {
    // Deterministic 8 x 4 fixture with pinned scikit-learn ElasticNet & Ridge(positive=True) oracles.
    let x_rows = [
        [1.0, 0.5, -1.2, 0.3],
        [2.0, -0.8, 0.4, 1.1],
        [-1.5, 1.2, 0.7, -0.5],
        [0.3, 2.1, -0.9, 0.8],
        [1.7, -1.4, 1.5, -0.2],
        [-0.6, 0.9, -0.3, 1.6],
        [0.9, 0.2, 1.1, -1.3],
        [-1.1, -0.7, 0.2, 0.5],
    ];
    let n = x_rows.len();
    let p = 4usize;
    let x = Mat::from_fn(n, p, |i, j| x_rows[i][j]);
    let y = [1.2, 2.5, -0.4, 0.9, 1.8, 0.3, 1.1, -0.9];

    // Build raw uncentered sufficient stats and center via center_gram_sufficient_stats.
    let xtx_raw = gram_xtx(x.as_ref()).expect("finite Gram matrix");
    let mut xty_raw = vec![0.0_f64; p];
    let mut sum_x = vec![0.0_f64; p];
    let sum_y: f64 = y.iter().sum();
    for i in 0..n {
        for j in 0..p {
            xty_raw[j] += x[(i, j)] * y[i];
            sum_x[j] += x[(i, j)];
        }
    }
    let (g_c, c_c, x_mean, y_mean) =
        center_gram_sufficient_stats(xtx_raw.as_ref(), &xty_raw, &sum_x, sum_y, n).unwrap();
    let gram = GramSufficientStats {
        xtx: g_c.as_ref(),
        xty: &c_c,
        n,
        x_mean: Some(&x_mean),
        y_mean: Some(y_mean),
    };

    // 1. ElasticNet CD + path parity against raw solve_elastic_net_cd & sklearn.linear_model.ElasticNet.
    let cfg = CoordinateDescentConfig {
        alpha: 0.5,
        fit_intercept: true,
        non_negative: false,
        penalty_factors: None,
        max_iter: 20_000,
        tol: 1e-13,
    };
    let enet_gram = solve_elastic_net_gram_cd(&gram, 0.15, None, &cfg).unwrap();
    let enet_raw = solve_elastic_net_cd(x.as_ref(), &y, None, 0.15, &cfg).unwrap();
    assert!(enet_gram.converged);
    assert!((enet_gram.intercept - enet_raw.intercept).abs() <= 1e-10);
    assert!(max_abs_diff_slice(&enet_gram.coef, &enet_raw.coef) <= 1e-10);

    // Pinned sklearn.linear_model.ElasticNet(alpha=0.15, l1_ratio=0.5) oracle:
    let sk_enet_coef = [
        0.7445797529299932,
        0.004063246694962615,
        0.0,
        0.0038510329536672046,
    ];
    assert!((enet_gram.intercept - 0.5590813497382072).abs() <= 1e-10);
    assert!(max_abs_diff_slice(&enet_gram.coef, &sk_enet_coef) <= 1e-10);

    // Warm-started Gram path vs raw path across decreasing lambdas.
    let lambdas = [1.0, 0.5, 0.25, 0.15, 0.05, 0.01];
    let path_gram = solve_elastic_net_gram_path(&gram, &lambdas, &cfg).unwrap();
    let path_raw = solve_elastic_net_path(x.as_ref(), &y, None, &lambdas, &cfg).unwrap();
    assert_eq!(path_gram.len(), lambdas.len());
    for (k, res) in path_gram.iter().enumerate() {
        assert!(res.converged);
        assert!((res.intercept - path_raw.intercepts[k]).abs() <= 1e-10);
        assert!(max_abs_diff_slice(&res.coef, &path_raw.coefs[k]) <= 1e-10);
    }

    // 2. Unconstrained Ridge from Gram vs RidgeModel::fit (both lambda > 0 and rank-deficient lambda = 0).
    let r_gram = solve_ridge_gram(&gram, 2.5, false).unwrap();
    let r_raw = RidgeModel::fit(x.as_ref(), &y, 2.5, true).unwrap();
    assert!(r_gram.converged);
    assert!((r_gram.intercept - r_raw.intercept).abs() <= 1e-11);
    assert!(max_abs_diff_slice(&r_gram.coefficients, &r_raw.coefficients) <= 1e-11);
    assert!((r_gram.effective_df - r_raw.effective_df).abs() <= 1e-11);

    let json = serde_json::to_string(&r_gram).unwrap();
    let back: RidgeGramFit = serde_json::from_str(&json).unwrap();
    assert_eq!(back, r_gram);

    // Rank-deficient collinear design at lambda = 0.0: col2 = col0 + col1.
    let x1 = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x2 = [1.0_f64, -1.0, 2.0, -2.0, 1.0, -1.0];
    let x_col = Mat::from_fn(6, 3, |i, j| match j {
        0 => x1[i],
        1 => x2[i],
        _ => x1[i] + x2[i],
    });
    let y_col = [5.1, 1.8, 13.05, 3.15, 13.9, 10.0];
    let xtx_col = gram_xtx(x_col.as_ref()).expect("finite Gram matrix");
    let mut xty_col = [0.0; 3];
    let mut sx_col = [0.0; 3];
    for i in 0..6 {
        for j in 0..3 {
            xty_col[j] += x_col[(i, j)] * y_col[i];
            sx_col[j] += x_col[(i, j)];
        }
    }
    let (gc_col, cc_col, xm_col, ym_col) =
        center_gram_sufficient_stats(xtx_col.as_ref(), &xty_col, &sx_col, y_col.iter().sum(), 6)
            .unwrap();
    let gram_col = GramSufficientStats {
        xtx: gc_col.as_ref(),
        xty: &cc_col,
        n: 6,
        x_mean: Some(&xm_col),
        y_mean: Some(ym_col),
    };
    let r0_gram = solve_ridge_gram(&gram_col, 0.0, false).unwrap();
    let r0_svd = RidgeModel::fit(x_col.as_ref(), &y_col, 0.0, true).unwrap();
    assert!((r0_gram.intercept - r0_svd.intercept).abs() <= 1e-11);
    assert!(max_abs_diff_slice(&r0_gram.coefficients, &r0_svd.coefficients) <= 1e-11);
    assert!((r0_gram.effective_df - 3.0).abs() <= 1e-11);

    // 3. Non-negative Ridge with active-set boundary clamping vs pinned sklearn oracle!
    let y_neg = [1.0, 2.0, -2.5, -1.5, 4.5, -2.0, 3.0, -0.5];
    let mut xty_neg = vec![0.0_f64; p];
    for i in 0..n {
        for j in 0..p {
            xty_neg[j] += x[(i, j)] * y_neg[i];
        }
    }
    let (gc_neg, cc_neg, xm_neg, ym_neg) =
        center_gram_sufficient_stats(xtx_raw.as_ref(), &xty_neg, &sum_x, y_neg.iter().sum(), n)
            .unwrap();
    let gram_neg = GramSufficientStats {
        xtx: gc_neg.as_ref(),
        xty: &cc_neg,
        n,
        x_mean: Some(&xm_neg),
        y_mean: Some(ym_neg),
    };

    let nn_gram = solve_ridge_gram(&gram_neg, 1.5, true).unwrap();
    let nn_raw = RidgeModel::fit_non_negative(x.as_ref(), &y_neg, 1.5, true).unwrap();
    // Exact analytical active-set KKT oracle on active set A = {0, 2}:
    let exact_nn_coef = [1.3522104093023184, 0.0, 0.9440729030194482, 0.0];
    let exact_nn_int = -0.13338468245567903;
    // Reference sklearn.linear_model.Ridge(alpha=1.5, positive=True, tol=1e-13) (L-BFGS stops ~1e-10):
    let sk_nn_coef = [1.3522104092539498, 0.0, 0.9440729031184247, 0.0];

    assert!(nn_gram.coefficients.iter().all(|&b| b >= 0.0));
    assert!((nn_gram.intercept - exact_nn_int).abs() <= 1e-11);
    assert!(max_abs_diff_slice(&nn_gram.coefficients, &exact_nn_coef) <= 1e-11);
    assert!(max_abs_diff_slice(&nn_gram.coefficients, &sk_nn_coef) <= 1e-9);
    assert!((nn_raw.intercept - nn_gram.intercept).abs() <= 1e-11);
    assert!(max_abs_diff_slice(&nn_raw.coefficients, &nn_gram.coefficients) <= 1e-11);
    assert!((nn_raw.effective_df - nn_gram.effective_df).abs() <= 1e-11);

    // Non-negative CV (GCV + LOOCV) on an unsorted grid preserves grid order and matches fit_non_negative.
    let cv_grid = [0.5, 5.0, 1.5, 10.0];
    let cv_nn = RidgeModel::fit_cv_with_options(
        x.as_ref(),
        &y_neg,
        Some(&cv_grid),
        RidgeCvCriterion::Loocv,
        true,
        true,
    )
    .unwrap();
    assert_eq!(cv_nn.lambdas, cv_grid);
    assert!(cv_nn.best_fit.coefficients.iter().all(|&b| b >= 0.0));
    let direct_best =
        RidgeModel::fit_non_negative(x.as_ref(), &y_neg, cv_nn.best_lambda, true).unwrap();
    assert!(max_abs_diff_slice(&cv_nn.best_fit.coefficients, &direct_best.coefficients) <= 1e-11);
    assert!((cv_nn.best_fit.loocv - direct_best.loocv).abs() <= 1e-12);

    // Automatic grid with non_negative = true works cleanly too.
    let cv_auto = RidgeModel::fit_cv_with_options(
        x.as_ref(),
        &y_neg,
        None,
        RidgeCvCriterion::Gcv,
        true,
        true,
    )
    .unwrap();
    assert_eq!(cv_auto.lambdas.len(), 60);
    assert!(cv_auto.best_fit.coefficients.iter().all(|&b| b >= 0.0));
}

// ============================================================================
// 3. Low-Rank & NaN/EWMA Covariance + Schur-Cohn & Hannan-Rissanen ARMA
// ============================================================================

#[test]
fn ledoit_wolf_cov_low_rank_matches_dense_across_regimes_and_scales() {
    let mut rng = SoRng::seed(77);
    // 1. High-dimensional N > T (T = 30, N = 80) + scale equivariance at 1e+-50.
    let x_wide = Mat::from_fn(30, 80, |_, _| rng.standard_normal());
    let dense = ledoit_wolf_cov(x_wide.as_ref()).unwrap();
    let lr = ledoit_wolf_cov_low_rank(x_wide.as_ref()).unwrap();
    assert!((lr.shrinkage - dense.shrinkage).abs() <= 1e-13);
    assert!((lr.target_scale - dense.target_scale).abs() <= 1e-13);
    assert!((lr.diag_shift - lr.shrinkage * lr.target_scale).abs() <= 1e-15);

    let mut recon = gram_xtx(lr.factor.as_ref()).expect("finite Gram matrix");
    for i in 0..80 {
        recon[(i, i)] += lr.diag_shift;
    }
    assert!(max_abs_diff_mat(recon.as_ref(), dense.covariance.as_ref()) <= 1e-13);

    // Serde round-trip.
    let json = serde_json::to_string(&lr).unwrap();
    let back: LowRankLedoitWolfResult = serde_json::from_str(&json).unwrap();
    assert_eq!(back.factor.nrows(), 30);
    assert_eq!(back.factor.ncols(), 80);
    assert!((back.diag_shift - lr.diag_shift).abs() <= 1e-15);

    for &c in &[1e-50, 2.0_f64.powi(-300), 2.0_f64.powi(300), 1e50] {
        let xs = Mat::from_fn(30, 80, |i, j| x_wide[(i, j)] * c);
        let lrs = ledoit_wolf_cov_low_rank(xs.as_ref()).unwrap();
        assert!((lrs.shrinkage - lr.shrinkage).abs() <= 1e-13);
        let rel_ts =
            (lrs.target_scale - lr.target_scale * c * c).abs() / (lr.target_scale * c * c).abs();
        assert!(rel_ts <= 1e-13, "c={c}, rel_ts={rel_ts}");
    }

    // 2. Small-N (N < T) near-isotropic & exact isotropic regimes.
    let iso = Mat::from_fn(4, 2, |i, j| {
        [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]][i][j]
    });
    let lr_iso = ledoit_wolf_cov_low_rank(iso.as_ref()).unwrap();
    let d_iso = ledoit_wolf_cov(iso.as_ref()).unwrap();
    assert!((lr_iso.shrinkage - d_iso.shrinkage).abs() <= 1e-15);
    assert!((lr_iso.target_scale - d_iso.target_scale).abs() <= 1e-15);

    let near_iso = Mat::from_fn(4, 2, |i, j| {
        let base = [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]][i][j];
        if i == 0 && j == 0 { base + 1e-7 } else { base }
    });
    let lr_near = ledoit_wolf_cov_low_rank(near_iso.as_ref()).unwrap();
    let d_near = ledoit_wolf_cov(near_iso.as_ref()).unwrap();
    assert!((lr_near.shrinkage - d_near.shrinkage).abs() <= 1e-12);

    // 3. Cross-estimator continuity trajectory eps -> 0, N = 1 / isotropic / constant parity,
    //    and isotropic Woodbury solve invariant (diag_shift = mu > 0, factor = 0).
    let base_iso = [[1.0_f64, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]];
    for &eps in &[1e-2_f64, 1e-5, 1e-8, 1e-12, 0.0] {
        let x_eps = Mat::from_fn(4, 2, |i, j| {
            if i == 0 && j == 0 {
                base_iso[i][j] + eps
            } else {
                base_iso[i][j]
            }
        });
        assert_eq!(ledoit_wolf_cov(x_eps.as_ref()).unwrap().shrinkage, 1.0);
        assert_eq!(
            ledoit_wolf_cov_low_rank(x_eps.as_ref()).unwrap().shrinkage,
            1.0
        );
        assert_eq!(
            ledoit_wolf_cov_pairwise_nan(x_eps.as_ref(), 2)
                .unwrap()
                .shrinkage,
            1.0
        );
        assert_eq!(oas_cov(x_eps.as_ref()).unwrap().shrinkage, 1.0);
    }

    let n1 = Mat::from_fn(5, 1, |i, _| (i as f64) * 2.0 - 1.0);
    let constant = Mat::from_fn(5, 3, |_, j| (j as f64) + 0.5);
    for mat in [&n1, &iso, &constant] {
        assert_eq!(ledoit_wolf_cov(mat.as_ref()).unwrap().shrinkage, 1.0);
        assert_eq!(
            ledoit_wolf_cov_low_rank(mat.as_ref()).unwrap().shrinkage,
            1.0
        );
        assert_eq!(
            ledoit_wolf_cov_pairwise_nan(mat.as_ref(), 2)
                .unwrap()
                .shrinkage,
            1.0
        );
        assert_eq!(oas_cov(mat.as_ref()).unwrap().shrinkage, 1.0);
    }

    assert!((lr_iso.diag_shift - 1.0).abs() <= 1e-15);
    assert!(
        so_linalg::frobenius_norm(lr_iso.factor.as_ref()).expect("finite isotropic factor") == 0.0,
        "isotropic low-rank factor must be identically zero"
    );
    let a_inv = Mat::from_fn(
        2,
        2,
        |i, j| {
            if i == j { 1.0 / lr_iso.diag_shift } else { 0.0 }
        },
    );
    let c_inv = Mat::<f64>::identity(4, 4);
    let inv_iso = woodbury_update(
        a_inv.as_ref(),
        lr_iso.factor.as_ref().transpose(),
        c_inv.as_ref(),
        lr_iso.factor.as_ref(),
    )
    .unwrap();
    let rhs = [2.5_f64, -4.0];
    for i in 0..2 {
        let sol: f64 = (0..2).map(|j| inv_iso[(i, j)] * rhs[j]).sum();
        assert!((sol - rhs[i]).abs() <= 1e-14);
    }
}

#[test]
fn ledoit_wolf_cov_pairwise_nan_enforces_psd_floor_and_guards() {
    // Construct a 3-column NaN-masked matrix whose pairwise-complete covariance S is strictly indefinite:
    // pair (0,1) observed on rows 0..4 with corr ~ +1, pair (1,2) on rows 4..8 with corr ~ +1,
    // pair (0,2) on rows 8..12 with corr ~ -1 => correlation matrix [[1, 1, -1], [1, 1, 1], [-1, 1, 1]]
    // has eigenvalue -1!
    let data = [
        [1.0, 1.0, f64::NAN],
        [-1.0, -1.0, f64::NAN],
        [2.0, 2.0, f64::NAN],
        [-2.0, -2.0, f64::NAN],
        [f64::NAN, 1.0, 1.0],
        [f64::NAN, -1.0, -1.0],
        [f64::NAN, 2.0, 2.0],
        [f64::NAN, -2.0, -2.0],
        [1.0, f64::NAN, -1.0],
        [-1.0, f64::NAN, 1.0],
        [2.0, f64::NAN, -2.0],
        [-2.0, f64::NAN, 2.0],
    ];
    let x = Mat::from_fn(data.len(), 3, |i, j| data[i][j]);
    let res = ledoit_wolf_cov_pairwise_nan(x.as_ref(), 3).unwrap();

    // PSD guarantee on shrunk estimate even when raw pairwise S has lambda_min < 0!
    let eig = SymEigSolver::factor_with_par(res.covariance.as_ref(), Par::Seq).unwrap();
    assert!(
        eig.eigenvalues()[0] >= -1e-13,
        "min eig = {}",
        eig.eigenvalues()[0]
    );
    // Exact consistency: Sigma = (1 - rho) * S + rho * mu * I.
    // On this symmetric construction, S_ii = 20/7, S_01 = S_12 = 10/3, S_02 = -10/3.
    let s_diag = 20.0 / 7.0;
    let s_off = 10.0 / 3.0;
    assert!((res.target_scale - s_diag).abs() <= 1e-13);
    assert!((res.covariance[(0, 0)] - s_diag).abs() <= 1e-13);
    assert!((res.covariance[(0, 1)] - (1.0 - res.shrinkage) * s_off).abs() <= 1e-13);
    assert!((res.covariance[(0, 2)] - (1.0 - res.shrinkage) * (-s_off)).abs() <= 1e-13);

    // Reject +/-Inf, min_periods < 2, and insufficient pairwise overlap.
    let mut x_inf = x.clone();
    x_inf[(0, 0)] = f64::INFINITY;
    assert!(matches!(
        ledoit_wolf_cov_pairwise_nan(x_inf.as_ref(), 3),
        Err(SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        ledoit_wolf_cov_pairwise_nan(x.as_ref(), 1),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        ledoit_wolf_cov_pairwise_nan(x.as_ref(), 5),
        Err(SoError::InsufficientObservations { .. })
    ));

    // Constant columns with zero pairwise overlap must still reject InsufficientObservations!
    let const_disjoint = Mat::from_fn(6, 2, |i, j| match (i < 3, j) {
        (true, 0) | (false, 1) => 1.0,
        _ => f64::NAN,
    });
    assert!(matches!(
        ledoit_wolf_cov_pairwise_nan(const_disjoint.as_ref(), 2),
        Err(SoError::InsufficientObservations { .. })
    ));
}

#[test]
fn ewma_cov_matches_pandas_oracle_and_handles_tiny_half_life() {
    let x_rows = [
        [1.0, 2.0, -0.5],
        [1.5, 1.2, 0.3],
        [0.8, 2.5, 0.1],
        [2.1, 1.9, -0.4],
        [1.7, 2.8, 0.6],
        [2.4, 2.2, -0.2],
    ];
    let x = Mat::from_fn(6, 3, |i, j| x_rows[i][j]);

    // Pinned pandas.DataFrame(X).ewm(halflife=2.5, adjust=True).cov().iloc[-3:] oracle.
    let pd_oracle = [
        [
            0.39083669139402827,
            -0.03310334867041003,
            -0.07755682315325176,
        ],
        [
            -0.03310334867041003,
            0.2633180234725656,
            0.10500074536326032,
        ],
        [
            -0.07755682315325176,
            0.10500074536326032,
            0.18748905184648154,
        ],
    ];
    let oracle_mat = Mat::from_fn(3, 3, |i, j| pd_oracle[i][j]);

    let cov = ewma_cov(x.as_ref(), 2.5, 0.0).unwrap();
    assert!(max_abs_diff_mat(cov.as_ref(), oracle_mat.as_ref()) <= 1e-13);

    // Variance-preserving diagonal shrinkage: diagonals untouched, off-diagonals scaled by 1 - alpha.
    let cov_shrunk = ewma_cov(x.as_ref(), 2.5, 0.4).unwrap();
    for i in 0..3 {
        assert!((cov_shrunk[(i, i)] - cov[(i, i)]).abs() <= 1e-15);
        for j in 0..3 {
            if i != j {
                assert!((cov_shrunk[(i, j)] - 0.6 * cov[(i, j)]).abs() <= 1e-15);
            }
        }
    }

    // Large half-life limit matches exact unweighted sample covariance (ddof = 1).
    let cov_inf_hl = ewma_cov(x.as_ref(), 1e15, 0.0).unwrap();
    let cov_sample = cov_matrix(x.as_ref(), 1).unwrap();
    assert!(max_abs_diff_mat(cov_inf_hl.as_ref(), cov_sample.as_ref()) <= 1e-12);

    // Shift invariance (+1e9) and tiny half_life = 0.001 (cancellation-free D_rel).
    let x_shifted = Mat::from_fn(6, 3, |i, j| x[(i, j)] + 1e9);
    let cov_sh = ewma_cov(x_shifted.as_ref(), 2.5, 0.0).unwrap();
    assert!(max_abs_diff_mat(cov_sh.as_ref(), oracle_mat.as_ref()) <= 1e-6);

    let cov_tiny = ewma_cov(x.as_ref(), 0.001, 0.0).unwrap();
    assert!(so_linalg::validate_finite_mat("cov_tiny", cov_tiny.as_ref()).is_ok());
    // At half_life = 0.001, limit as lam -> 0+ is 0.5 * (x_{T-1} - x_{T-2})(x_{T-1} - x_{T-2})^T.
    for i in 0..3 {
        let diff_i = x[(5, i)] - x[(4, i)];
        for j in 0..3 {
            let diff_j = x[(5, j)] - x[(4, j)];
            assert!((cov_tiny[(i, j)] - 0.5 * diff_i * diff_j).abs() <= 1e-12);
        }
    }

    // Underflowed half_life = 1e-6 -> NumericalInstability (effective sample size = 1).
    assert!(matches!(
        ewma_cov(x.as_ref(), 1e-6, 0.0),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        ewma_cov(x.as_ref(), 2.5, 1.5),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        ewma_cov(x.as_ref(), 0.0, 0.0),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn schur_cohn_and_hannan_rissanen_arma_match_oracles_and_enforce_stability() {
    // 1. Exact Schur-Cohn stationarity checks.
    assert!(is_ar_stationary(&[]));
    assert!(is_ar_stationary(&[0.5, -0.2]));
    assert!(is_ar_stationary(&[0.5, -0.2, 0.0, 0.0]));
    assert!(is_ar_stationary(&[0.4, 0.17, -0.06]));
    assert!(is_ar_stationary(&[0.0, -0.25]));

    // Real unit roots z = +1, z = -1, complex unit-circle roots, inside-disk roots, non-finite.
    assert!(!is_ar_stationary(&[1.0]));
    assert!(!is_ar_stationary(&[-1.0]));
    assert!(!is_ar_stationary(&[1.2, -0.2]));
    assert!(!is_ar_stationary(&[0.7, 0.3]));
    assert!(!is_ar_stationary(&[-1.2, -0.2]));
    assert!(!is_ar_stationary(&[0.0, -1.0]));
    assert!(!is_ar_stationary(&[1.0, -1.0]));
    assert!(!is_ar_stationary(&[1.6, -1.76, 0.605]));
    assert!(!is_ar_stationary(&[0.5, f64::NAN]));
    assert!(!is_ar_stationary(&[f64::INFINITY]));

    // 2. Synthetic ARMA(1, 1): phi = 0.6, theta = -0.3, n = 2000.
    let mut rng = SoRng::seed(2026);
    let n = 2000usize;
    let eps: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let mut y = vec![0.0_f64; n];
    for t in 1..n {
        y[t] = 0.25 + 0.6 * y[t - 1] + eps[t] - 0.3 * eps[t - 1];
    }

    let fit = hannan_rissanen_arma(&y, 1, 1, false).unwrap();
    assert!((fit.ar[0] - 0.6).abs() <= 0.06, "ar={:?}", fit.ar);
    assert!((fit.ma[0] - (-0.3)).abs() <= 0.06, "ma={:?}", fit.ma);
    assert!((fit.sigma2 - 1.0).abs() <= 0.12, "sigma2={}", fit.sigma2);
    assert_eq!(fit.residuals.len(), n);

    // Exact <= 1e-12 parity against an independent two-stage QR OLS reference.
    let y_mean = y.iter().sum::<f64>() / (n as f64);
    let z: Vec<f64> = y.iter().map(|&v| v - y_mean).collect();
    let m = (1 + 1 + 4)
        .max((n as f64).ln().ceil() as usize + 2)
        .min(n / 3);
    let n_m = n - m;
    let x_m = Mat::from_fn(n_m, m, |r, c| z[m + r - 1 - c]);
    let qr1 = ColPivQrSolver::factor_with_par(x_m.as_ref(), None, Par::Seq).unwrap();
    let b1 = qr1.solve_ls(ColRef::from_slice(&z[m..])).unwrap();
    let mut e_hat = vec![0.0_f64; n_m];
    for r in 0..n_m {
        let mut pred = 0.0;
        for c in 0..m {
            pred += b1[c] * z[m + r - 1 - c];
        }
        e_hat[r] = z[m + r] - pred;
    }
    let n2 = n_m - 1;
    let x2 = Mat::from_fn(n2, 2, |r, c| if c == 0 { z[m + r] } else { e_hat[r] });
    let qr2 = ColPivQrSolver::factor_with_par(x2.as_ref(), None, Par::Seq).unwrap();
    let b2 = qr2.solve_ls(ColRef::from_slice(&z[(m + 1)..])).unwrap();
    assert!((fit.ar[0] - b2[0]).abs() <= 1e-12);
    assert!((fit.ma[0] - b2[1]).abs() <= 1e-12);

    // Serde round-trip (allowing 1-ULP decimal formatting tolerance).
    let json = serde_json::to_string(&fit).unwrap();
    let back: HannanRissanenFit = serde_json::from_str(&json).unwrap();
    assert!(max_abs_diff_slice(&back.ar, &fit.ar) <= 1e-15);
    assert!(max_abs_diff_slice(&back.ma, &fit.ma) <= 1e-15);
    assert!((back.intercept - fit.intercept).abs() <= 1e-15);
    assert!((back.sigma2 - fit.sigma2).abs() <= 1e-15);
    assert!(max_abs_diff_slice(&back.residuals, &fit.residuals) <= 1e-15);

    // 3. Explosive series with enforce_stability = true guarantees stationary AR & invertible MA.
    let mut rw = vec![0.0_f64; 120];
    for t in 1..120 {
        rw[t] = 1.03 * rw[t - 1] + 0.1 * ((t as f64).sin());
    }
    let stable = hannan_rissanen_arma(&rw, 2, 1, true).unwrap();
    assert!(is_ar_stationary(&stable.ar));
    let neg_ma: Vec<f64> = stable.ma.iter().map(|&v| -v).collect();
    assert!(is_ar_stationary(&neg_ma));

    // 4. Constant series & short series guards.
    let cfit = hannan_rissanen_arma(&[3.5; 60], 1, 1, true).unwrap();
    assert_eq!(cfit.ar, vec![0.0]);
    assert_eq!(cfit.ma, vec![0.0]);
    assert!((cfit.intercept - 3.5).abs() <= 1e-14);
    assert_eq!(cfit.sigma2, 0.0);

    assert!(matches!(
        hannan_rissanen_arma(&[1.0, 2.0, 3.0, 4.0], 2, 1, true),
        Err(SoError::InsufficientObservations { .. })
    ));
}

// ============================================================================
// 3b. Phase C Adversarial Audit Regression Tests (F1 - F5)
// ============================================================================

#[test]
fn audit_f1_hac_mean_test_huge_offset_subnormal_and_overflow_guards() {
    // 1. Huge offset 1e15 + small binary-exact increments matches Estimate::infer to <= 1e-14.
    let x_big = [
        1e15,
        1e15 + 0.25,
        1e15 + 0.25,
        1e15,
        1e15 + 0.25,
        1e15 + 0.25,
    ];
    let spec_l1 = HacSpec {
        kernel: HacKernel::Bartlett,
        bandwidth: HacBandwidth::FixedLags(1),
    };
    let fast = hac_mean_test(&x_big, spec_l1, false).unwrap();
    let unit_ids: Vec<i64> = (0..6).collect();
    let sample = Sample::new(&unit_ids, None)
        .unwrap()
        .with_time_axis(&unit_ids)
        .unwrap();
    let est = mean_estimate(&sample.rows(), &x_big).unwrap();
    let inf = est
        .infer(&InferenceRequest::new(InferenceVcov::Hac(spec_l1)))
        .unwrap();
    assert!((fast.se - inf.std_error.unwrap()).abs() <= 1e-14);
    assert!((fast.se - 0.039283710065919304).abs() <= 1e-14);

    // 2. Subnormal series k * 5e-324 (n = 252) preserves positive finite se (no dev_scale/n underflow).
    let x_sub: Vec<f64> = (1..=252).map(|k| (k as f64) * 5.0e-324).collect();
    let sub_res = hac_mean_test(
        &x_sub,
        HacSpec {
            kernel: HacKernel::Bartlett,
            bandwidth: HacBandwidth::FixedLags(0),
        },
        false,
    )
    .unwrap();
    assert!(sub_res.se > 0.0 && sub_res.se.is_finite());
    assert!(sub_res.t_stat.is_finite() && sub_res.t_stat > 10.0);

    // 3. Overflowing long_run_variance at 1e200 must reject with NumericalInstability (never +Inf).
    let x_ovf = [1e200, 2e200, 3e200, 4e200];
    assert!(matches!(
        hac_mean_test(&x_ovf, spec_l1, false),
        Err(SoError::NumericalInstability(_))
    ));
}

#[test]
fn audit_f2_gram_elastic_net_scale_equivariance_and_asymmetric_xy_scales() {
    let x_rows = [
        [1.0, 0.5, -1.2, 0.3],
        [2.0, -0.8, 0.4, 1.1],
        [-1.5, 1.2, 0.7, -0.5],
        [0.3, 2.1, -0.9, 0.8],
        [1.7, -1.4, 1.5, -0.2],
        [-0.6, 0.9, -0.3, 1.6],
        [0.9, 0.2, 1.1, -1.3],
        [-1.1, -0.7, 0.2, 0.5],
    ];
    let n = x_rows.len();
    let p = 4usize;
    let x = Mat::from_fn(n, p, |i, j| x_rows[i][j]);
    let y = [1.2, 2.5, -0.4, 0.9, 1.8, 0.3, 1.1, -0.9];

    let xtx_raw = gram_xtx(x.as_ref()).expect("finite Gram matrix");
    let mut xty_raw = vec![0.0_f64; p];
    let mut sum_x = vec![0.0_f64; p];
    for i in 0..n {
        for j in 0..p {
            xty_raw[j] += x[(i, j)] * y[i];
            sum_x[j] += x[(i, j)];
        }
    }
    let (gc, cc, xm, ym) =
        center_gram_sufficient_stats(xtx_raw.as_ref(), &xty_raw, &sum_x, y.iter().sum(), n)
            .unwrap();
    let base_gram = GramSufficientStats {
        xtx: gc.as_ref(),
        xty: &cc,
        n,
        x_mean: Some(&xm),
        y_mean: Some(ym),
    };
    let cfg = CoordinateDescentConfig {
        alpha: 0.5,
        fit_intercept: true,
        non_negative: false,
        penalty_factors: None,
        max_iter: 10_000,
        tol: 1e-10,
    };
    let base_res = solve_elastic_net_gram_cd(&base_gram, 0.15, None, &cfg).unwrap();
    assert!(base_res.converged);

    // 1. Equivariance across c in {1e-50, 1e-10, 1e10, 1e50}: (G, c, lambda) -> c^2 (G, c, lambda).
    for &c in &[1e-50_f64, 1e-10, 1e10, 1e50] {
        let c2 = c * c;
        let gc_s = Mat::from_fn(p, p, |i, j| gc[(i, j)] * c2);
        let cc_s: Vec<f64> = cc.iter().map(|&v| v * c2).collect();
        let xm_s: Vec<f64> = xm.iter().map(|&v| v * c).collect();
        let g_s = GramSufficientStats {
            xtx: gc_s.as_ref(),
            xty: &cc_s,
            n,
            x_mean: Some(&xm_s),
            y_mean: Some(ym * c),
        };
        let res_s = solve_elastic_net_gram_cd(&g_s, 0.15 * c2, None, &cfg).unwrap();
        assert!(res_s.converged, "failed to converge at scale c={c:e}");
        assert!(
            max_abs_diff_slice(&res_s.coef, &base_res.coef) <= 1e-9,
            "scale c={c:e} coef mismatch: {:?} vs {:?}",
            res_s.coef,
            base_res.coef
        );
    }

    // 2. Asymmetric X ~ 1e-10, y ~ 1.0 (beta ~ 1e10) must converge quickly in pure gradient units.
    let sx = 1e-10_f64;
    let gc_asym = Mat::from_fn(p, p, |i, j| gc[(i, j)] * sx * sx);
    let cc_asym: Vec<f64> = cc.iter().map(|&v| v * sx).collect();
    let g_asym = GramSufficientStats {
        xtx: gc_asym.as_ref(),
        xty: &cc_asym,
        n,
        x_mean: None,
        y_mean: None,
    };
    let ridge_nn_asym = solve_ridge_gram(&g_asym, 1.5 * sx * sx, true).unwrap();
    assert!(ridge_nn_asym.converged);
    assert!(
        ridge_nn_asym.iterations < 500,
        "iters={}",
        ridge_nn_asym.iterations
    );
    let ridge_nn_base = solve_ridge_gram(
        &GramSufficientStats {
            xtx: gc.as_ref(),
            xty: &cc,
            n,
            x_mean: None,
            y_mean: None,
        },
        1.5,
        true,
    )
    .unwrap();
    for j in 0..p {
        let expected = ridge_nn_base.coefficients[j] / sx;
        let rel = (ridge_nn_asym.coefficients[j] - expected).abs() / expected.abs().max(1.0);
        assert!(rel <= 1e-10, "j={j}, rel={rel}");
    }
}

#[test]
fn audit_f3_ridge_gram_and_nn_extreme_scales_and_small_auto_grid() {
    let x_rows = [
        [1.0, 0.5, -1.2, 0.3],
        [2.0, -0.8, 0.4, 1.1],
        [-1.5, 1.2, 0.7, -0.5],
        [0.3, 2.1, -0.9, 0.8],
        [1.7, -1.4, 1.5, -0.2],
        [-0.6, 0.9, -0.3, 1.6],
        [0.9, 0.2, 1.1, -1.3],
        [-1.1, -0.7, 0.2, 0.5],
    ];
    let n = x_rows.len();
    let p = 4usize;
    let x = Mat::from_fn(n, p, |i, j| x_rows[i][j]);
    let y = [1.0, 2.0, -2.5, -1.5, 4.5, -2.0, 3.0, -0.5];
    let base_nn = RidgeModel::fit_non_negative(x.as_ref(), &y, 1.5, true).unwrap();

    // 1. Extreme feature scales c = 1e-100 and c = 1e100 (G ~ 1e+-200) + X ~ 1e-165 / 1e155.
    for &c in &[1e-100_f64, 1e100] {
        let xs = Mat::from_fn(n, p, |i, j| x[(i, j)] * c);
        let ys: Vec<f64> = y.iter().map(|&v| v * c).collect();
        let fit_s = RidgeModel::fit_non_negative(xs.as_ref(), &ys, 1.5 * c * c, true).unwrap();
        assert!(max_abs_diff_slice(&fit_s.coefficients, &base_nn.coefficients) <= 1e-10);
        assert!((fit_s.effective_df - base_nn.effective_df).abs() <= 1e-10);
    }
    // 1e155 / 1e-165 (where un-equilibrated X^T X overflows/underflows f64):
    let x_huge = Mat::from_fn(n, p, |i, j| x[(i, j)] * 1e155);
    let fit_huge = RidgeModel::fit_non_negative(x_huge.as_ref(), &y, 0.0, true).unwrap();
    let base_zero = RidgeModel::fit_non_negative(x.as_ref(), &y, 0.0, true).unwrap();
    for j in 0..p {
        assert!((fit_huge.coefficients[j] * 1e155 - base_zero.coefficients[j]).abs() <= 1e-10);
    }

    // 2. Small scale c = 1e-6: auto-grid (lambdas = None) must NOT be clamped to 1e-4 floor.
    let c_small = 1e-6_f64;
    let x_sm = Mat::from_fn(n, p, |i, j| x[(i, j)] * c_small);
    let y_sm: Vec<f64> = y.iter().map(|&v| v * c_small).collect();
    let cv_base =
        RidgeModel::fit_cv_with_options(x.as_ref(), &y, None, RidgeCvCriterion::Gcv, true, true)
            .unwrap();
    let cv_sm = RidgeModel::fit_cv_with_options(
        x_sm.as_ref(),
        &y_sm,
        None,
        RidgeCvCriterion::Gcv,
        true,
        true,
    )
    .unwrap();
    assert!(cv_sm.lambdas[0] < 1e-12);
    assert!(
        max_abs_diff_slice(&cv_sm.best_fit.coefficients, &cv_base.best_fit.coefficients) <= 1e-8
    );
}

#[test]
fn audit_f4_ewma_cov_skips_zero_weight_historical_outliers() {
    // Counterexample: weights = [0.0, 9.33e-302, 1.0]; row 0 has 1e100 outlier with exact 0 weight.
    let x = Mat::from_fn(3, 1, |i, _| match i {
        0 => 1e100,
        1 => 1e-80,
        _ => 0.0,
    });
    let cov = ewma_cov(x.as_ref(), 0.001, 0.0).unwrap();
    let expected = 0.5 * 1e-160;
    let rel = (cov[(0, 0)] - expected).abs() / expected;
    assert!(rel <= 1e-12, "cov={}, expected={expected}", cov[(0, 0)]);
}

#[test]
fn audit_f5_hannan_rissanen_monotone_required_huge_offset_and_scale_guards() {
    // 1. Monotone InsufficientObservations: for (p=1, q=1), required = 18; n = 17 fails, n = 18 succeeds.
    for &(p, q) in &[(1usize, 1usize), (5, 1)] {
        let req = 3 * (p + q + 4);
        let short: Vec<f64> = (0..(req - 1)).map(|i| (i as f64).sin()).collect();
        match hannan_rissanen_arma(&short, p, q, true) {
            Err(SoError::InsufficientObservations {
                required, actual, ..
            }) => {
                assert_eq!(required, req);
                assert_eq!(actual, req - 1);
            }
            other => panic!("expected InsufficientObservations(required={req}), got {other:?}"),
        }
        let ok_len: Vec<f64> = (0..req)
            .map(|i| (i as f64 * 0.7).sin() + 0.1 * (i as f64).cos())
            .collect();
        assert!(hannan_rissanen_arma(&ok_len, p, q, true).is_ok());
    }

    // 2. Huge offset 1e15 + small increments preserves exact AR(1) estimate.
    let base_y = [
        0.0, 0.25, 0.25, 0.5, 0.25, 0.0, 0.25, 0.5, 0.25, 0.25, 0.0, 0.25,
    ];
    let shift_y: Vec<f64> = base_y.iter().map(|&v| 1e15 + v).collect();
    let fit_base = hannan_rissanen_arma(&base_y, 1, 0, false).unwrap();
    let fit_shift = hannan_rissanen_arma(&shift_y, 1, 0, false).unwrap();
    assert!(
        (fit_shift.ar[0] - fit_base.ar[0]).abs() <= 1e-12,
        "shift ar={} vs base ar={}",
        fit_shift.ar[0],
        fit_base.ar[0]
    );

    // 3. Scale invariance across 1e+-100 and explicit overflow rejection at 1e200.
    let mut rng = SoRng::seed(99);
    let y_std: Vec<f64> = (0..60).map(|_| rng.standard_normal()).collect();
    let f_std = hannan_rissanen_arma(&y_std, 1, 1, true).unwrap();
    for &c in &[1e-100_f64, 1e100] {
        let ys: Vec<f64> = y_std.iter().map(|&v| v * c).collect();
        let fs = hannan_rissanen_arma(&ys, 1, 1, true).unwrap();
        assert!((fs.ar[0] - f_std.ar[0]).abs() <= 1e-12);
        assert!((fs.ma[0] - f_std.ma[0]).abs() <= 1e-12);
    }
    let y_ovf: Vec<f64> = y_std.iter().map(|&v| v * 1e200).collect();
    assert!(matches!(
        hannan_rissanen_arma(&y_ovf, 1, 1, true),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        hannan_rissanen_arma(&y_ovf, 0, 0, true),
        Err(SoError::NumericalInstability(_))
    ));
}

// ============================================================================
// 4. Release Performance Budget Harness (run with --release -- --ignored --nocapture)
// ============================================================================

#[test]
#[ignore = "Release latency budget benchmark; run with RAYON_NUM_THREADS=1 cargo test --release -- --ignored --nocapture"]
fn release_latency_budgets_for_issues_6_to_8() {
    // 1. quantile_sorted(n = 2520) <= 30 ns
    let sorted: Vec<f64> = (1..=2520).map(|i| i as f64).collect();
    for _ in 0..10_000 {
        black_box(quantile_sorted(black_box(&sorted), 0.95, QuantileMethod::R7).unwrap());
    }
    let iters_q = 1_000_000usize;
    let t0 = Instant::now();
    let mut acc_q = 0.0_f64;
    for _ in 0..iters_q {
        acc_q += quantile_sorted(black_box(&sorted), 0.95, QuantileMethod::R7).unwrap();
    }
    black_box(acc_q);
    let ns_quantile = t0.elapsed().as_nanos() as f64 / (iters_q as f64);

    // 2. pearson_corr(n = 1000) <= 1.5 us
    let mut rng = SoRng::seed(11);
    let px: Vec<f64> = (0..1000).map(|_| rng.standard_normal()).collect();
    let py: Vec<f64> = (0..1000).map(|_| rng.standard_normal()).collect();
    for _ in 0..1000 {
        black_box(pearson_corr(black_box(&px), black_box(&py)).unwrap());
    }
    let iters_p = 50_000usize;
    let t1 = Instant::now();
    let mut acc_p = 0.0_f64;
    for _ in 0..iters_p {
        acc_p += pearson_corr(black_box(&px), black_box(&py)).unwrap();
    }
    black_box(acc_p);
    let us_pearson = t1.elapsed().as_secs_f64() * 1e6 / (iters_p as f64);

    // 3. hac_mean_test(n = 252, L = 5) <= 1.5 us
    let hx: Vec<f64> = (0..252)
        .map(|_| 0.001 + 0.02 * rng.standard_normal())
        .collect();
    let hspec = HacSpec {
        kernel: HacKernel::Bartlett,
        bandwidth: HacBandwidth::FixedLags(5),
    };
    for _ in 0..1000 {
        black_box(hac_mean_test(black_box(&hx), hspec, true).unwrap());
    }
    let iters_h = 50_000usize;
    let t2 = Instant::now();
    let mut acc_h = 0.0_f64;
    for _ in 0..iters_h {
        acc_h += hac_mean_test(black_box(&hx), hspec, true).unwrap().t_stat;
    }
    black_box(acc_h);
    let us_hac = t2.elapsed().as_secs_f64() * 1e6 / (iters_h as f64);

    // 4. 5-fold x 20-lambda (p = 10) warm-started Gram sweep <= 0.2 ms (200 us)
    let p = 10usize;
    let n_fold = 40_000usize;
    let x_syn = Mat::from_fn(200, p, |_, _| rng.standard_normal());
    let g_base = gram_xtx(x_syn.as_ref()).expect("finite Gram matrix");
    let mut g_scaled = Mat::from_fn(p, p, |i, j| g_base[(i, j)] * 200.0);
    for i in 0..p {
        g_scaled[(i, i)] += 10.0;
    }
    let c_vec: Vec<f64> = (0..p).map(|j| ((j as f64) - 4.5) * 4000.0).collect();
    let xm = vec![0.0_f64; p];
    let gram = GramSufficientStats {
        xtx: g_scaled.as_ref(),
        xty: &c_vec,
        n: n_fold,
        x_mean: Some(&xm),
        y_mean: Some(0.25),
    };
    let lambdas: Vec<f64> = (0..20)
        .map(|k| (0.5_f64.ln() + (-6.0_f64 - 0.5_f64.ln()) * (k as f64) / 19.0).exp())
        .collect();
    let cd_cfg = CoordinateDescentConfig {
        alpha: 0.5,
        fit_intercept: true,
        non_negative: false,
        penalty_factors: None,
        max_iter: 2000,
        tol: 1e-10,
    };
    for _ in 0..20 {
        for _ in 0..5 {
            black_box(solve_elastic_net_gram_path(&gram, &lambdas, &cd_cfg).unwrap());
        }
    }
    let iters_g = 200usize;
    let t3 = Instant::now();
    let mut acc_g = 0.0_f64;
    for _ in 0..iters_g {
        for _ in 0..5 {
            let path = solve_elastic_net_gram_path(black_box(&gram), &lambdas, &cd_cfg).unwrap();
            acc_g += path[19].intercept;
        }
    }
    black_box(acc_g);
    let ms_gram_cv = t3.elapsed().as_secs_f64() * 1e3 / (iters_g as f64);

    // 5. ledoit_wolf_cov_low_rank(250 x 3000) <= 35 ms
    let x_panel = Mat::from_fn(250, 3000, |_, _| rng.standard_normal());
    black_box(ledoit_wolf_cov_low_rank(x_panel.as_ref()).unwrap());
    let iters_lw = 5usize;
    let t4 = Instant::now();
    let mut acc_lw = 0.0_f64;
    for _ in 0..iters_lw {
        acc_lw += ledoit_wolf_cov_low_rank(black_box(x_panel.as_ref()))
            .unwrap()
            .shrinkage;
    }
    black_box(acc_lw);
    let ms_lw = t4.elapsed().as_secs_f64() * 1e3 / (iters_lw as f64);

    // 6. hannan_rissanen_arma(n = 252, p = 2, q = 1) <= 50 us
    let mut y_hr = vec![0.0_f64; 252];
    let e_hr: Vec<f64> = (0..252).map(|_| rng.standard_normal()).collect();
    for t in 2..252 {
        y_hr[t] = 0.5 * y_hr[t - 1] - 0.2 * y_hr[t - 2] + e_hr[t] + 0.3 * e_hr[t - 1];
    }
    for _ in 0..200 {
        black_box(hannan_rissanen_arma(black_box(&y_hr), 2, 1, true).unwrap());
    }
    let iters_hr = 2000usize;
    let t5 = Instant::now();
    let mut acc_hr = 0.0_f64;
    for _ in 0..iters_hr {
        acc_hr += hannan_rissanen_arma(black_box(&y_hr), 2, 1, true)
            .unwrap()
            .ar[0];
    }
    black_box(acc_hr);
    let us_hr = t5.elapsed().as_secs_f64() * 1e6 / (iters_hr as f64);

    eprintln!(
        "RELEASE BUDGETS (1T): quantile_sorted(2520)={ns_quantile:.2} ns (<=30), \
         pearson_corr(1000)={us_pearson:.3} us (<=1.5), \
         hac_mean_test(252,L=5)={us_hac:.3} us (<=1.5), \
         gram_cv_5x20(p=10)={ms_gram_cv:.4} ms (<=0.2), \
         lw_low_rank(250x3000)={ms_lw:.2} ms (<=35), \
         hr_arma(252,2,1)={us_hr:.2} us (<=50)"
    );

    assert!(
        ns_quantile <= 30.0,
        "quantile_sorted took {ns_quantile:.2} ns"
    );
    assert!(us_pearson <= 1.5, "pearson_corr took {us_pearson:.3} us");
    assert!(us_hac <= 1.5, "hac_mean_test took {us_hac:.3} us");
    assert!(ms_gram_cv <= 0.2, "gram 5x20 sweep took {ms_gram_cv:.4} ms");
    assert!(ms_lw <= 35.0, "ledoit_wolf_cov_low_rank took {ms_lw:.2} ms");
    assert!(us_hr <= 50.0, "hannan_rissanen_arma took {us_hr:.2} us");
}

#[test]
fn ridge_coefficient_json_roundtrip_preserves_last_bit() {
    let value = 0.09380460727562143_f64;
    let json = serde_json::to_string(&value).expect("finite ridge coefficient");
    let parsed: f64 = serde_json::from_str(&json).expect("serialized coefficient");
    assert_eq!(parsed.to_bits(), value.to_bits());
}
