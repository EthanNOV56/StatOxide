//! Comprehensive first-principles verification tests for `so-multivar`.

use so_core::{Alternative, SoRng};
use so_dist::{ContinuousDist, GeneralizedExtremeValue, GeneralizedPareto};
use so_linalg::{
    CholeskySolver, Mat, frobenius_norm, mat_from_row_major, mat_mul, mat_mul_t, woodbury_update,
};
use so_stats::{KendallVariant, cov_matrix, kendall_tau};

use crate::*;

fn ppca_two_features() -> ProbabilisticPca {
    let x = Mat::from_fn(4, 2, |i, j| [[1., 2.], [2., 3.], [3., 3.], [4., 5.]][i][j]);
    ProbabilisticPca::fit(x.as_ref(), 1).expect("two-feature PPCA")
}

#[test]
fn ppca_covariance_checks_loading_dimensions_before_indexing() {
    let mut model = ppca_two_features();
    model.n_features = 3;
    assert!(matches!(
        model.covariance(),
        Err(so_core::SoError::DimensionMismatch {
            expected: 3,
            actual: 2,
            ..
        })
    ));
    model.n_features = 2;
    model.n_components = 2;
    assert!(matches!(
        model.covariance(),
        Err(so_core::SoError::DimensionMismatch {
            expected: 2,
            actual: 1,
            ..
        })
    ));
}

#[test]
fn ppca_covariance_preserves_large_finite_off_diagonals() {
    let mut model = ppca_two_features();
    model.w_loadings = Mat::from_fn(2, 1, |_, _| 1e154);
    let covariance = model.covariance().expect("representable Gram matrix");
    assert_eq!(covariance[(0, 1)], 1e308);
    assert_eq!(covariance[(1, 0)], 1e308);
}

#[test]
fn pca_randomized_ppca_and_sparse_pca_recovery() {
    let mut rng = SoRng::seed(2026);
    let n = 250;
    let p = 6;
    // Rank-2 latent structure with isotropic noise sigma = 0.5 (sigma^2 = 0.25)
    let w_true = [
        [2.0, 0.0],
        [1.8, 0.0],
        [1.6, 0.0],
        [0.0, 1.9],
        [0.0, 1.7],
        [0.0, 1.5],
    ];
    let mut x = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        let z1 = rng.standard_normal();
        let z2 = rng.standard_normal();
        for j in 0..p {
            x[(i, j)] =
                w_true[j][0] * z1 + w_true[j][1] * z2 + 0.5 * rng.standard_normal() + (j as f64);
        }
    }

    // 1. Exact PCA (unstandardized & standardized)
    let pca_full = Pca::fit(x.as_ref(), p, false).unwrap();
    let ratio_sum: f64 = pca_full.explained_variance_ratio.iter().sum();
    assert!((ratio_sum - 1.0).abs() < 1e-12);
    let recon = pca_full
        .inverse_transform(pca_full.scores.as_ref())
        .unwrap();
    let mut max_err = 0.0_f64;
    for j in 0..p {
        for i in 0..n {
            max_err = max_err.max((recon[(i, j)] - x[(i, j)]).abs());
        }
    }
    assert!(max_err < 1e-11, "PCA full reconstruction error={max_err}");

    // Deterministic sign convention: largest abs entry in each component column is >= 0
    for k in 0..p {
        let mut best_abs = 0.0_f64;
        let mut best_val = 0.0_f64;
        for i in 0..p {
            let v = pca_full.components[(i, k)];
            if v.abs() > best_abs {
                best_abs = v.abs();
                best_val = v;
            }
        }
        assert!(best_val >= 0.0);
    }

    let pca_std = Pca::fit(x.as_ref(), p, true).unwrap();
    assert!((pca_std.total_variance - (p as f64)).abs() < 1e-11);

    // 2. Randomized PCA matches exact thin-SVD PCA
    let rpca = RandomizedPca::fit(x.as_ref(), 2, 4, 4, 77).unwrap();
    let rpca_again = RandomizedPca::fit(x.as_ref(), 2, 4, 4, 77).unwrap();
    for k in 0..2 {
        assert_eq!(
            rpca.singular_values[k].to_bits(),
            rpca_again.singular_values[k].to_bits()
        );
        assert!(
            (rpca.singular_values[k] - pca_full.singular_values[k]).abs() < 1e-10,
            "RandomizedPca sv mismatch at {k}"
        );
    }

    // 3. Probabilistic PCA recovers sigma^2 ~ 0.25 and selects true q = 2 by BIC
    let ppca2 = ProbabilisticPca::fit(x.as_ref(), 2).unwrap();
    assert!(
        (ppca2.noise_variance - 0.25).abs() < 0.08,
        "PPCA noise_variance={}",
        ppca2.noise_variance
    );
    let cov = ppca2.covariance().expect("finite PPCA covariance");
    for i in 0..ppca2.n_features {
        let variance = ppca2.noise_variance
            + ppca2.w_loadings[(i, 0)].powi(2)
            + ppca2.w_loadings[(i, 1)].powi(2);
        assert!((cov[(i, i)] - variance).abs() < 1e-12);
    }
    let mut invalid = ppca2.clone();
    invalid.w_loadings[(0, 0)] = f64::MAX;
    assert!(invalid.covariance().is_err());
    invalid.w_loadings[(0, 0)] = f64::MAX.sqrt() * 0.5;
    invalid.noise_variance = f64::MAX;
    assert!(invalid.covariance().is_err());
    let ppca1 = ProbabilisticPca::fit(x.as_ref(), 1).unwrap();
    let ppca3 = ProbabilisticPca::fit(x.as_ref(), 3).unwrap();
    assert!(ppca2.bic < ppca1.bic, "BIC(2) should beat BIC(1)");
    assert!(ppca2.bic < ppca3.bic, "BIC(2) should beat BIC(3)");

    // 4. Sparse PCA induces exact zeros on irrelevant variables
    let spca = SparsePca::fit(x.as_ref(), 2, 0.35, 100).unwrap();
    let mut zero_count = 0usize;
    for j in 0..2 {
        for i in 0..p {
            if spca.components[(i, j)].abs() < 1e-10 {
                zero_count += 1;
            }
        }
    }
    assert!(
        zero_count >= 4,
        "expected sparse zeros on block-diagonal structure, got {zero_count}"
    );
    let spca_var_ratio: f64 = spca.explained_variance_ratio.iter().sum();
    assert!(
        spca_var_ratio > 0.70,
        "SparsePca retained ratio={spca_var_ratio}"
    );
}

#[test]
fn efa_ml_paf_minres_rotations_and_cca() {
    let mut rng = SoRng::seed(1337);
    let n = 600;
    let p = 6;
    // Two moderately correlated factors (corr = 0.4) with clean 3+3 simple structure
    let mut x = Mat::<f64>::zeros(n, p);
    let mut f_true = Mat::<f64>::zeros(n, 2);
    for i in 0..n {
        let z1 = rng.standard_normal();
        let z2 = 0.4 * z1 + (1.0 - 0.16_f64).sqrt() * rng.standard_normal();
        f_true[(i, 0)] = z1;
        f_true[(i, 1)] = z2;
        for j in 0..3 {
            x[(i, j)] = 0.8 * z1 + 0.6 * rng.standard_normal();
        }
        for j in 3..6 {
            x[(i, j)] = 0.8 * z2 + 0.6 * rng.standard_normal();
        }
    }

    // ML + Varimax
    let fa_ml =
        FactorAnalysis::fit(x.as_ref(), 2, FactorMethod::Ml, FactorRotation::Varimax).unwrap();
    assert!(fa_ml.converged);
    assert_eq!(fa_ml.df, Some(4));
    assert!(
        fa_ml.p_value.unwrap() > 0.01,
        "well-specified 2-factor ML p-value={:?}",
        fa_ml.p_value
    );
    for &h2 in &fa_ml.communalities {
        assert!((0.45..0.85).contains(&h2), "communality={h2}");
    }

    // Factor scores (Regression & Bartlett) strongly track true latent factors
    let s_reg = fa_ml
        .scores(x.as_ref(), FactorScoreMethod::Regression)
        .unwrap();
    let s_bart = fa_ml
        .scores(x.as_ref(), FactorScoreMethod::Bartlett)
        .unwrap();
    assert_eq!(s_reg.shape(), (n, 2));
    assert_eq!(s_bart.shape(), (n, 2));
    let f0: Vec<f64> = (0..n).map(|i| f_true[(i, 0)]).collect();
    let r0: Vec<f64> = (0..n).map(|i| s_reg[(i, 0)]).collect();
    let r1: Vec<f64> = (0..n).map(|i| s_reg[(i, 1)]).collect();
    let c00 = so_stats::pearson_r(&f0, &r0, Alternative::TwoSided)
        .unwrap()
        .statistic
        .abs();
    let c01 = so_stats::pearson_r(&f0, &r1, Alternative::TwoSided)
        .unwrap()
        .statistic
        .abs();
    assert!(
        c00.max(c01) > 0.85,
        "regression factor scores should track true factor 0: max_r={}",
        c00.max(c01)
    );

    // PAF & MinRes + oblique Promax & Oblimin preserve exact reproduced covariance L Phi L^T = L0 L0^T
    for (method, rot) in [
        (FactorMethod::Paf, FactorRotation::Promax),
        (FactorMethod::MinRes, FactorRotation::Oblimin),
        (FactorMethod::Ml, FactorRotation::Promax),
        (FactorMethod::Ml, FactorRotation::Oblimin),
    ] {
        let fa = FactorAnalysis::fit(x.as_ref(), 2, method, rot).unwrap();
        let repro_unrot = mat_mul_t(
            fa.unrotated_loadings.as_ref(),
            fa.unrotated_loadings.as_ref(),
        )
        .expect("finite reference matrix product");
        let l_phi = mat_mul(fa.loadings.as_ref(), fa.factor_corr.as_ref())
            .expect("finite reference matrix product");
        let repro_rot = mat_mul_t(l_phi.as_ref(), fa.loadings.as_ref())
            .expect("finite reference matrix product");
        let diff = Mat::from_fn(p, p, |i, j| repro_unrot[(i, j)] - repro_rot[(i, j)]);
        assert!(
            frobenius_norm(diff.as_ref()).expect("finite Frobenius norm") < 1e-9,
            "rotation covariance invariance violated for ({method:?}, {rot:?})"
        );
        // Oblique factor correlation recovers positive ~0.4 correlation
        assert!(
            fa.factor_corr[(0, 1)].abs() > 0.15,
            "expected positive oblique factor corr, got {}",
            fa.factor_corr[(0, 1)]
        );
    }

    // Regularized CCA + Wilks' Lambda Rao F-test
    let mut x_blk = Mat::<f64>::zeros(300, 3);
    let mut y_blk = Mat::<f64>::zeros(300, 3);
    for i in 0..300 {
        let u = rng.standard_normal();
        x_blk[(i, 0)] = u + 0.4 * rng.standard_normal();
        x_blk[(i, 1)] = 0.5 * u + 0.8 * rng.standard_normal();
        x_blk[(i, 2)] = rng.standard_normal();
        y_blk[(i, 0)] = 1.2 * u + 0.45 * rng.standard_normal();
        y_blk[(i, 1)] = -0.4 * u + 0.9 * rng.standard_normal();
        y_blk[(i, 2)] = rng.standard_normal();
    }
    let cca = Cca::fit(x_blk.as_ref(), y_blk.as_ref(), 3, 0.0, 0.0).unwrap();
    assert!(
        cca.correlations[0] > 0.75,
        "first canonical corr={}",
        cca.correlations[0]
    );
    assert!(
        cca.wilks_tests[0].p_value < 1e-10,
        "first Wilks test should reject strongly: p={}",
        cca.wilks_tests[0].p_value
    );
    assert!(
        cca.wilks_tests[1].p_value > 0.01,
        "second canonical dim is pure noise: p={}",
        cca.wilks_tests[1].p_value
    );

    let rcca = Cca::fit(x_blk.as_ref(), y_blk.as_ref(), 2, 0.25, 0.25).unwrap();
    assert!(rcca.correlations[0] < cca.correlations[0]);
}

#[test]
fn sem_two_factor_cfa_gradient_check_and_mediation() {
    let mut rng = SoRng::seed(2027);
    let n = 800;

    // 1. 2-Factor CFA DGP: f1 =~ x1 + 0.8*x2 + 0.9*x3, f2 =~ x4 + 0.75*x5 + 1.1*x6, cov(f1,f2)=0.4
    let mut data_cfa = Mat::<f64>::zeros(n, 6);
    for i in 0..n {
        let f1 = rng.standard_normal();
        let f2 = 0.4 * f1 + (1.0 - 0.16_f64).sqrt() * rng.standard_normal();
        let e = |r: &mut SoRng| 0.6 * r.standard_normal();
        data_cfa[(i, 0)] = 1.0 * f1 + e(&mut rng);
        data_cfa[(i, 1)] = 0.8 * f1 + e(&mut rng);
        data_cfa[(i, 2)] = 0.9 * f1 + e(&mut rng);
        data_cfa[(i, 3)] = 1.0 * f2 + e(&mut rng);
        data_cfa[(i, 4)] = 0.75 * f2 + e(&mut rng);
        data_cfa[(i, 5)] = 1.1 * f2 + e(&mut rng);
    }
    let cfa_syntax = r#"
        # Two-factor CFA model
        f1 =~ x1 + x2 + x3
        f2 =~ x4 + x5 + x6
    "#;
    let cfa_spec = SemModelSpec::parse(cfa_syntax).unwrap();
    let cols_cfa = ["x1", "x2", "x3", "x4", "x5", "x6"];
    let cov_cfa = cov_matrix(data_cfa.as_ref(), 1).unwrap();

    // Analytical ML/GLS/ULS/DWLS gradient verification against 4-point Richardson FD (< 1e-10!)
    for est in [
        SemEstimator::Ml,
        SemEstimator::Gls,
        SemEstimator::Uls,
        SemEstimator::Dwls,
    ] {
        let cfg = SemConfig {
            estimator: est,
            ..SemConfig::default()
        };
        let theta_test = vec![
            0.85, 0.95, 0.8, 1.05, 0.4, 0.35, 0.45, 0.38, 0.42, 0.36, 0.95, 1.05, 0.35,
        ];
        let (_, grad_an) = SemModel::discrepancy_and_grad(
            &cfa_spec,
            cov_cfa.as_ref(),
            &cols_cfa,
            &cfg,
            &theta_test,
        )
        .unwrap();
        let h = 1e-4;
        let mut max_g_err = 0.0_f64;
        for k in 0..theta_test.len() {
            let mut tm2 = theta_test.clone();
            let mut tm1 = theta_test.clone();
            let mut tp1 = theta_test.clone();
            let mut tp2 = theta_test.clone();
            tm2[k] -= 2.0 * h;
            tm1[k] -= h;
            tp1[k] += h;
            tp2[k] += 2.0 * h;
            let (fm2, _) =
                SemModel::discrepancy_and_grad(&cfa_spec, cov_cfa.as_ref(), &cols_cfa, &cfg, &tm2)
                    .unwrap();
            let (fm1, _) =
                SemModel::discrepancy_and_grad(&cfa_spec, cov_cfa.as_ref(), &cols_cfa, &cfg, &tm1)
                    .unwrap();
            let (fp1, _) =
                SemModel::discrepancy_and_grad(&cfa_spec, cov_cfa.as_ref(), &cols_cfa, &cfg, &tp1)
                    .unwrap();
            let (fp2, _) =
                SemModel::discrepancy_and_grad(&cfa_spec, cov_cfa.as_ref(), &cols_cfa, &cfg, &tp2)
                    .unwrap();
            let fd4 = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
            max_g_err = max_g_err.max((grad_an[k] - fd4).abs());
        }
        assert!(
            max_g_err < 1e-10,
            "SEM {est:?} analytical gradient mismatch vs 4-pt Richardson FD: {max_g_err:.3e}"
        );
    }

    // Fit 2-factor CFA with ML & Satorra-Bentler robust SEs
    let cfg_robust = SemConfig {
        estimator: SemEstimator::Ml,
        se_kind: SemSeKind::Robust,
        ..SemConfig::default()
    };
    let fit_cfa = SemModel::fit(&cfa_spec, data_cfa.as_ref(), &cols_cfa, &cfg_robust).unwrap();
    assert!(fit_cfa.converged);
    assert_eq!(fit_cfa.fit_indices.df, 8);
    assert!(
        fit_cfa.fit_indices.cfi > 0.99,
        "CFA CFI={}",
        fit_cfa.fit_indices.cfi
    );
    assert!(
        fit_cfa.fit_indices.tli > 0.98,
        "CFA TLI={}",
        fit_cfa.fit_indices.tli
    );
    assert!(
        fit_cfa.fit_indices.rmsea < 0.05,
        "CFA RMSEA={}",
        fit_cfa.fit_indices.rmsea
    );
    assert!(
        fit_cfa.fit_indices.srmr < 0.05,
        "CFA SRMR={}",
        fit_cfa.fit_indices.srmr
    );
    assert!(fit_cfa.fit_indices.rmsea_ci_lower <= fit_cfa.fit_indices.rmsea + 1e-12);
    assert!(fit_cfa.fit_indices.rmsea <= fit_cfa.fit_indices.rmsea_ci_upper + 1e-12);
    let sb_c = fit_cfa.fit_indices.sb_scaling_factor.unwrap();
    assert!(
        (sb_c - 1.0).abs() < 0.15,
        "under MVN Satorra-Bentler c_SB should be ~1.0, got {sb_c}"
    );
    assert!(!fit_cfa.modification_indices.is_empty());

    let find_param = |fit: &SemFit, lhs: &str, op: SemOperator, rhs: &str| -> f64 {
        fit.params
            .iter()
            .find(|p| p.lhs == lhs && p.op == op && p.rhs == rhs)
            .unwrap()
            .estimate
    };
    assert!((find_param(&fit_cfa, "f1", SemOperator::Measure, "x2") - 0.8).abs() < 0.12);
    assert!((find_param(&fit_cfa, "f1", SemOperator::Measure, "x3") - 0.9).abs() < 0.12);
    assert!((find_param(&fit_cfa, "f2", SemOperator::Measure, "x5") - 0.75).abs() < 0.12);
    assert!((find_param(&fit_cfa, "f2", SemOperator::Measure, "x6") - 1.1).abs() < 0.14);

    // Under MVN, Expected, Observed, and Satorra-Bentler Robust SEs must all closely agree!
    let fit_exp = SemModel::fit_cov(
        &cfa_spec,
        cov_cfa.as_ref(),
        n,
        &cols_cfa,
        &SemConfig {
            se_kind: SemSeKind::Expected,
            ..SemConfig::default()
        },
    )
    .unwrap();
    let fit_obs = SemModel::fit_cov(
        &cfa_spec,
        cov_cfa.as_ref(),
        n,
        &cols_cfa,
        &SemConfig {
            se_kind: SemSeKind::Observed,
            ..SemConfig::default()
        },
    )
    .unwrap();
    assert!(fit_exp.converged && fit_obs.converged);
    for ((p_rob, p_exp), p_obs) in fit_cfa
        .params
        .iter()
        .zip(fit_exp.params.iter())
        .zip(fit_obs.params.iter())
    {
        if p_exp.free {
            let r_sb = p_rob.std_error / p_exp.std_error;
            let r_obs = p_obs.std_error / p_exp.std_error;
            assert!(
                (0.80..=1.25).contains(&r_sb),
                "Expected vs SB Robust SE mismatch on {} {:?} {}: exp={}, rob={}, ratio={r_sb}",
                p_exp.lhs,
                p_exp.op,
                p_exp.rhs,
                p_exp.std_error,
                p_rob.std_error
            );
            assert!(
                (0.85..=1.18).contains(&r_obs),
                "Expected vs Observed SE mismatch on {} {:?} {}: exp={}, obs={}, ratio={r_obs}",
                p_exp.lhs,
                p_exp.op,
                p_exp.rhs,
                p_exp.std_error,
                p_obs.std_error
            );
        }
    }

    // 2. Latent Structural Mediation SEM: f2 ~ 0.7*f1; f3 ~ 0.6*f2 + 0.25*f1
    let mut data_med = Mat::<f64>::zeros(n, 9);
    for i in 0..n {
        let f1 = rng.standard_normal();
        let f2 = 0.7 * f1 + 0.7 * rng.standard_normal();
        let f3 = 0.6 * f2 + 0.25 * f1 + 0.7 * rng.standard_normal();
        let eps = |r: &mut SoRng| 0.55 * r.standard_normal();
        data_med[(i, 0)] = 1.0 * f1 + eps(&mut rng);
        data_med[(i, 1)] = 0.85 * f1 + eps(&mut rng);
        data_med[(i, 2)] = 0.95 * f1 + eps(&mut rng);
        data_med[(i, 3)] = 1.0 * f2 + eps(&mut rng);
        data_med[(i, 4)] = 0.9 * f2 + eps(&mut rng);
        data_med[(i, 5)] = 0.8 * f2 + eps(&mut rng);
        data_med[(i, 6)] = 1.0 * f3 + eps(&mut rng);
        data_med[(i, 7)] = 0.85 * f3 + eps(&mut rng);
        data_med[(i, 8)] = 1.05 * f3 + eps(&mut rng);
    }
    let med_syntax = "
        f1 =~ x1 + x2 + x3
        f2 =~ m1 + m2 + m3
        f3 =~ y1 + y2 + y3
        f2 ~ f1
        f3 ~ f2 + f1
    ";
    let med_spec = SemModelSpec::parse(med_syntax).unwrap();
    let cols_med = ["x1", "x2", "x3", "m1", "m2", "m3", "y1", "y2", "y3"];
    let fit_med = SemModel::fit(
        &med_spec,
        data_med.as_ref(),
        &cols_med,
        &SemConfig::default(),
    )
    .unwrap();
    assert!(fit_med.converged);
    assert_eq!(fit_med.fit_indices.df, 24);
    assert!(fit_med.fit_indices.cfi > 0.99);
    assert!(fit_med.fit_indices.rmsea < 0.05);
    assert!(fit_med.fit_indices.srmr < 0.05);
    let a_hat = find_param(&fit_med, "f2", SemOperator::Regress, "f1");
    let b_hat = find_param(&fit_med, "f3", SemOperator::Regress, "f2");
    let c_hat = find_param(&fit_med, "f3", SemOperator::Regress, "f1");
    assert!((a_hat - 0.7).abs() < 0.12, "a_hat={a_hat}");
    assert!((b_hat - 0.6).abs() < 0.12, "b_hat={b_hat}");
    assert!((c_hat - 0.25).abs() < 0.12, "c_hat={c_hat}");
}

#[test]
fn multivariate_inference_manova_box_m_and_normality() {
    let mut rng = SoRng::seed(9001);
    let g1 = Mat::from_fn(60, 3, |_, _| rng.standard_normal());
    let g2 = Mat::from_fn(60, 3, |_, j| {
        rng.standard_normal() + if j == 0 { 1.2 } else { 0.3 }
    });
    let g3 = Mat::from_fn(60, 3, |_, j| {
        2.5 * rng.standard_normal() + if j == 1 { -1.3 } else { 0.0 }
    });

    // Hotelling 1-sample
    let h1_null = hotelling_t2_1samp(g1.as_ref(), &[0.0, 0.0, 0.0]).unwrap();
    assert!(h1_null.p_value > 0.01);
    let h1_alt = hotelling_t2_1samp(g1.as_ref(), &[1.5, -1.0, 0.5]).unwrap();
    assert!(h1_alt.p_value < 1e-8);

    // Exact identity: 2-group MANOVA (all 4 stats) == Two-sample Hotelling T^2 F-test!
    let h2 = hotelling_t2_2samp(g1.as_ref(), g2.as_ref()).unwrap();
    let y12 = Mat::from_fn(
        120,
        3,
        |i, j| if i < 60 { g1[(i, j)] } else { g2[(i - 60, j)] },
    );
    let labels12: Vec<usize> = (0..120).map(|i| usize::from(i >= 60)).collect();
    let m12 = manova(y12.as_ref(), &labels12).unwrap();
    for stat in [&m12.pillai, &m12.wilks, &m12.hotelling_lawley, &m12.roy] {
        assert!(
            (stat.f_stat - h2.f_stat).abs() < 1e-10,
            "2-group MANOVA F={} != Hotelling F={}",
            stat.f_stat,
            h2.f_stat
        );
        assert!((stat.p_value - h2.p_value).abs() < 1e-11);
    }

    // 3-group MANOVA strongly rejects
    let y123 = Mat::from_fn(180, 3, |i, j| {
        if i < 60 {
            g1[(i, j)]
        } else if i < 120 {
            g2[(i - 60, j)]
        } else {
            g3[(i - 120, j)]
        }
    });
    let labels123: Vec<usize> = (0..180).map(|i| i / 60).collect();
    let m123 = manova(y123.as_ref(), &labels123).unwrap();
    assert!(m123.pillai.p_value < 1e-8);
    assert!(m123.wilks.p_value < 1e-8);
    assert!(m123.hotelling_lawley.p_value < 1e-8);
    assert!(m123.roy.p_value < 1e-8);

    // Box's M test: equal cov (g1 vs g2) does not reject; unequal cov (g1 vs g3) strongly rejects
    let bm_eq = box_m_test(&[g1.as_ref(), g2.as_ref()]).unwrap();
    assert!(bm_eq.p_value > 0.01, "Box M equal cov p={}", bm_eq.p_value);
    let bm_neq = box_m_test(&[g1.as_ref(), g3.as_ref()]).unwrap();
    assert!(
        bm_neq.p_value < 1e-6,
        "Box M unequal cov p={}",
        bm_neq.p_value
    );

    // Mardia & Henze-Zirkler normality tests
    let mvn = Mat::from_fn(200, 3, |_, _| rng.standard_normal());
    let mardia_ok = mardia_normality_test(mvn.as_ref()).unwrap();
    let hz_ok = henze_zirkler_test(mvn.as_ref()).unwrap();
    assert!(mardia_ok.skewness_p_value > 0.01);
    assert!(mardia_ok.kurtosis_p_value > 0.01);
    assert!(hz_ok.p_value > 0.01);

    let skewed = Mat::from_fn(200, 3, |_, _| rng.standard_exponential());
    let mardia_bad = mardia_normality_test(skewed.as_ref()).unwrap();
    let hz_bad = henze_zirkler_test(skewed.as_ref()).unwrap();
    assert!(mardia_bad.skewness_p_value < 1e-6);
    assert!(hz_bad.p_value < 1e-6);
}

#[test]
fn lda_qda_gmm_shrinkage_and_graphical_lasso() {
    let mut rng = SoRng::seed(4242);
    // 3 well-separated 2D Gaussian clusters (120 obs each)
    let centers_true = [[-4.0, -3.0], [0.0, 4.5], [4.5, -2.5]];
    let n_per = 120;
    let n = 3 * n_per;
    let mut x = Mat::<f64>::zeros(n, 2);
    let mut y = vec![0usize; n];
    for (c, &[cx, cy]) in centers_true.iter().enumerate() {
        for i in 0..n_per {
            let row = c * n_per + i;
            let s = if c == 1 { 0.85 } else { 0.55 };
            x[(row, 0)] = cx + s * rng.standard_normal();
            x[(row, 1)] = cy + s * rng.standard_normal();
            y[row] = c;
        }
    }

    // LDA & QDA
    let lda = LdaModel::fit(x.as_ref(), &y, Some(0.05)).unwrap();
    let qda = QdaModel::fit(x.as_ref(), &y, 0.05).unwrap();
    let lda_pred = lda.predict(x.as_ref()).unwrap();
    let qda_pred = qda.predict(x.as_ref()).unwrap();
    let lda_acc = lda_pred
        .iter()
        .zip(y.iter())
        .filter(|&(a, b)| a == b)
        .count() as f64
        / (n as f64);
    let qda_acc = qda_pred
        .iter()
        .zip(y.iter())
        .filter(|&(a, b)| a == b)
        .count() as f64
        / (n as f64);
    assert!(lda_acc > 0.98, "LDA accuracy={lda_acc}");
    assert!(qda_acc > 0.98, "QDA accuracy={qda_acc}");

    // GMM-EM recovers 3 centers, selects K = 3 by BIC & ICL, and tests all 4 cov types
    let cfg = GmmConfig {
        n_init: 4,
        seed: 99,
        ..GmmConfig::default()
    };
    let gmm2 = GaussianMixture::fit(x.as_ref(), 2, GmmCovType::Full, &cfg).unwrap();
    let gmm3 = GaussianMixture::fit(x.as_ref(), 3, GmmCovType::Full, &cfg).unwrap();
    let gmm4 = GaussianMixture::fit(x.as_ref(), 4, GmmCovType::Full, &cfg).unwrap();
    assert!(gmm3.converged);
    assert!(gmm3.bic < gmm2.bic, "BIC(3) should beat BIC(2)");
    assert!(gmm3.bic < gmm4.bic, "BIC(3) should beat BIC(4)");
    assert!(gmm3.icl >= gmm3.bic - 1e-10, "ICL must be >= BIC");
    assert!(gmm3.icl < gmm4.icl, "ICL(3) should beat ICL(4)");

    // Match each true center to its nearest recovered GMM center
    for &[cx, cy] in &centers_true {
        let mut best_d = f64::INFINITY;
        for k in 0..3 {
            let d = (gmm3.means[(k, 0)] - cx).hypot(gmm3.means[(k, 1)] - cy);
            best_d = best_d.min(d);
        }
        assert!(
            best_d < 0.25,
            "GMM missed center ({cx}, {cy}): dist={best_d}"
        );
    }
    for cov_t in [GmmCovType::Tied, GmmCovType::Diag, GmmCovType::Spherical] {
        let g = GaussianMixture::fit(x.as_ref(), 3, cov_t, &cfg).unwrap();
        assert!(g.log_likelihood.is_finite());
        let probs = g.predict_proba(x.as_ref()).unwrap();
        for i in 0..10 {
            let s: f64 = (0..3).map(|k| probs[(i, k)]).sum();
            assert!((s - 1.0).abs() < 1e-12);
        }
    }

    // Ledoit-Wolf & OAS shrinkage improve estimation in small-n high-p regime
    let x_hd = Mat::from_fn(25, 20, |_, _| rng.standard_normal());
    let lw = ledoit_wolf_cov(x_hd.as_ref()).unwrap();
    let oas = oas_cov(x_hd.as_ref()).unwrap();
    assert!(lw.shrinkage > 0.2 && lw.shrinkage <= 1.0);
    assert!(oas.shrinkage > 0.2 && oas.shrinkage <= 1.0);
    assert!(CholeskySolver::factor(lw.covariance.as_ref()).is_ok());
    assert!(CholeskySolver::factor(oas.covariance.as_ref()).is_ok());
    let s_raw = cov_matrix(x_hd.as_ref(), 0).unwrap();
    let eye = Mat::<f64>::identity(20, 20);
    let err_raw = frobenius_norm(Mat::from_fn(20, 20, |i, j| s_raw[(i, j)] - eye[(i, j)]).as_ref())
        .expect("finite Frobenius norm");
    let err_lw =
        frobenius_norm(Mat::from_fn(20, 20, |i, j| lw.covariance[(i, j)] - eye[(i, j)]).as_ref())
            .expect("finite Frobenius norm");
    assert!(
        err_lw < err_raw,
        "LW err={err_lw} should beat raw={err_raw}"
    );

    // Graphical Lasso: verify exact KKT subgradient optimality & exact support recovery on
    // population Sigma_true, plus finite-sample tridiagonal recovery
    let p_gl = 6;
    let mut theta_true = Mat::<f64>::identity(p_gl, p_gl);
    for i in 0..(p_gl - 1) {
        theta_true[(i, i + 1)] = 0.35;
        theta_true[(i + 1, i)] = 0.35;
    }
    let sigma_true = CholeskySolver::factor(theta_true.as_ref())
        .unwrap()
        .inverse()
        .expect("invertible test matrix");

    // 1. Exact KKT optimality & 10/10 distant-zero support recovery on population Sigma_true
    let alpha_gl = 0.08;
    let gl_pop = graphical_lasso(sigma_true.as_ref(), alpha_gl, 1e-8, 300).unwrap();
    assert!(gl_pop.converged);
    assert!(
        gl_pop.dual_gap < 1e-6,
        "pop glasso dual_gap={}",
        gl_pop.dual_gap
    );
    let wt_pop = mat_mul(gl_pop.covariance.as_ref(), gl_pop.precision.as_ref())
        .expect("finite reference matrix product");
    let eye_gl = Mat::<f64>::identity(p_gl, p_gl);
    let inv_err =
        frobenius_norm(Mat::from_fn(p_gl, p_gl, |i, j| wt_pop[(i, j)] - eye_gl[(i, j)]).as_ref())
            .expect("finite Frobenius norm");
    assert!(inv_err < 1e-6, "pop glasso ||W*Theta - I||_F={inv_err}");
    // Verify KKT: -W + S + alpha * sign(Theta) == 0 on active entries, |W - S| <= alpha on zeros
    for j in 0..p_gl {
        assert!((gl_pop.covariance[(j, j)] - sigma_true[(j, j)]).abs() < 1e-10);
        for i in (j + 1)..p_gl {
            let th = gl_pop.precision[(i, j)];
            let diff = gl_pop.covariance[(i, j)] - sigma_true[(i, j)];
            if th.abs() > 1e-9 {
                let kkt = (diff - alpha_gl * th.signum()).abs();
                assert!(kkt < 1e-6, "active KKT violation at ({i},{j}): {kkt}");
            } else {
                assert!(
                    diff.abs() <= alpha_gl + 1e-6,
                    "inactive KKT violation at ({i},{j}): |W-S|={}",
                    diff.abs()
                );
            }
        }
    }
    for j in 0..p_gl {
        for i in (j + 2)..p_gl {
            assert!(
                gl_pop.precision[(i, j)].abs() < 1e-9,
                "population distant entry ({i},{j}) should be exact zero, got {}",
                gl_pop.precision[(i, j)]
            );
        }
    }

    // 2. Finite-sample (n = 1500) support & KKT recovery
    let chol_sig = CholeskySolver::factor(sigma_true.as_ref()).unwrap();
    let l_sig = chol_sig.lower_factor();
    let n_gl = 1_500;
    let mut x_gl = Mat::<f64>::zeros(n_gl, p_gl);
    for row in 0..n_gl {
        let eps: Vec<f64> = (0..p_gl).map(|_| rng.standard_normal()).collect();
        for i in 0..p_gl {
            let mut acc = 0.0_f64;
            for j in 0..=i {
                acc += l_sig[(i, j)] * eps[j];
            }
            x_gl[(row, i)] = acc;
        }
    }
    let s_gl = cov_matrix(x_gl.as_ref(), 0).unwrap();
    let gl = graphical_lasso(s_gl.as_ref(), 0.10, 1e-7, 200).unwrap();
    assert!(gl.converged);
    assert!(gl.dual_gap < 1e-4, "glasso dual_gap={}", gl.dual_gap);
    for i in 0..(p_gl - 1) {
        assert!(
            gl.precision[(i, i + 1)] > 0.15,
            "tridiagonal edge ({i}, {}) should be recovered: {}",
            i + 1,
            gl.precision[(i, i + 1)]
        );
    }
    let mut distant_zeros = 0usize;
    let mut distant_total = 0usize;
    for j in 0..p_gl {
        for i in (j + 2)..p_gl {
            distant_total += 1;
            if gl.precision[(i, j)].abs() < 1e-6 {
                distant_zeros += 1;
            }
        }
    }
    assert!(
        distant_zeros >= 8,
        "expected sparse distant zeros (>= 8/10): {distant_zeros}/{distant_total}"
    );
}

#[test]
fn bivariate_copulas_h_roundtrip_derivatives_and_mle() {
    let copulas = [
        BivariateCopula::Independence,
        BivariateCopula::Gaussian { rho: 0.65 },
        BivariateCopula::StudentT { rho: 0.6, df: 5.0 },
        BivariateCopula::Clayton { theta: 2.5 },
        BivariateCopula::Gumbel { theta: 2.5 },
        BivariateCopula::Frank { theta: 5.0 },
        BivariateCopula::Frank { theta: -4.0 },
        BivariateCopula::Joe { theta: 3.0 },
    ];

    for cop in copulas {
        // 1. h_func / h_inv roundtrip accuracy < 1e-11 across interior grid
        for &u in &[0.12, 0.43, 0.87] {
            for &v in &[0.15, 0.52, 0.81] {
                let h = cop.h_func(u, v).unwrap();
                let u_rec = cop.h_inv(h, v).unwrap();
                assert!(
                    (u_rec - u).abs() < 1e-11,
                    "{cop:?}: h_inv(h_func({u}, {v})) = {u_rec} (err={:.2e})",
                    (u_rec - u).abs()
                );
                let h_rec = cop.h_func(cop.h_inv(u, v).unwrap(), v).unwrap();
                assert!(
                    (h_rec - u).abs() < 1e-11,
                    "{cop:?}: h_func(h_inv({u}, {v})) = {h_rec}"
                );
            }
        }

        // 2. Central FD checks: dC/dv == h(u|v) and dh/du == c(u, v)
        let u0 = 0.37;
        let v0 = 0.61;
        let eps = 1e-6;
        let dc_dv = (cop.cdf(u0, v0 + eps).unwrap() - cop.cdf(u0, v0 - eps).unwrap()) / (2.0 * eps);
        let h_val = cop.h_func(u0, v0).unwrap();
        assert!(
            (dc_dv - h_val).abs() < 1e-6,
            "{cop:?}: dC/dv={dc_dv} vs h={h_val}"
        );
        let dh_du =
            (cop.h_func(u0 + eps, v0).unwrap() - cop.h_func(u0 - eps, v0).unwrap()) / (2.0 * eps);
        let pdf_val = cop.pdf(u0, v0).unwrap();
        assert!(
            (dh_du - pdf_val).abs() < 1e-5,
            "{cop:?}: dh/du={dh_du} vs pdf={pdf_val}"
        );
    }

    // 3. Analytical Kendall's tau & tail dependence identities
    assert!(
        (BivariateCopula::Clayton { theta: 2.0 }
            .kendall_tau()
            .unwrap()
            - 0.5)
            .abs()
            < 1e-14
    );
    let (cl_l, cl_u) = BivariateCopula::Clayton { theta: 2.0 }
        .tail_dependence()
        .unwrap();
    assert!((cl_l - 2.0_f64.powf(-0.5)).abs() < 1e-14 && cl_u == 0.0);

    assert!(
        (BivariateCopula::Gumbel { theta: 2.0 }
            .kendall_tau()
            .unwrap()
            - 0.5)
            .abs()
            < 1e-14
    );
    let (gu_l, gu_u) = BivariateCopula::Gumbel { theta: 2.0 }
        .tail_dependence()
        .unwrap();
    assert!(gu_l == 0.0 && (gu_u - (2.0 - 2.0_f64.sqrt())).abs() < 1e-14);

    // Exact Joe(4) Kendall's tau == 2 - 2 ln 2
    let tau_joe4 = BivariateCopula::Joe { theta: 4.0 }.kendall_tau().unwrap();
    assert!((tau_joe4 - (2.0 - 2.0 * std::f64::consts::LN_2)).abs() < 1e-13);

    // Student-t has symmetric positive tail dependence; Gaussian has zero
    let (st_l, st_u) = BivariateCopula::StudentT { rho: 0.6, df: 4.0 }
        .tail_dependence()
        .unwrap();
    assert!(st_l > 0.2 && (st_l - st_u).abs() < 1e-14);
    assert_eq!(
        BivariateCopula::Gaussian { rho: 0.9 }
            .tail_dependence()
            .unwrap(),
        (0.0, 0.0)
    );

    // 4. MLE recovery from synthetic copula samples
    let mut rng = SoRng::seed(777);
    let n = 800;
    let cases = [
        BivariateCopula::Gaussian { rho: 0.7 },
        BivariateCopula::Clayton { theta: 2.5 },
        BivariateCopula::Gumbel { theta: 2.4 },
        BivariateCopula::Frank { theta: 5.5 },
        BivariateCopula::Joe { theta: 2.8 },
    ];
    for true_cop in cases {
        let pairs = true_cop.sample(n, &mut rng).unwrap();
        let u: Vec<f64> = pairs.iter().map(|&(a, _)| a).collect();
        let v: Vec<f64> = pairs.iter().map(|&(_, b)| b).collect();
        let est = BivariateCopula::fit_mle(true_cop.family(), &u, &v).unwrap();
        let tau_true = true_cop.kendall_tau().unwrap();
        let tau_est = est.kendall_tau().unwrap();
        assert!(
            (tau_est - tau_true).abs() < 0.08,
            "{true_cop:?}: tau_true={tau_true:.3}, tau_est={tau_est:.3}, est={est:?}"
        );
    }
}

#[test]
fn multivariate_elliptical_and_4d_vine_copulas() {
    let mut rng = SoRng::seed(31415);

    // Pseudo-observations exact check
    let raw = mat_from_row_major(&[10.0, 4.0, 20.0, 2.0, 30.0, 6.0], 3, 2).unwrap();
    let po = pseudo_observations(raw.as_ref()).unwrap();
    assert!((po[(0, 0)] - 0.25).abs() < 1e-14);
    assert!((po[(1, 0)] - 0.50).abs() < 1e-14);
    assert!((po[(2, 0)] - 0.75).abs() < 1e-14);
    assert!((po[(1, 1)] - 0.25).abs() < 1e-14);

    // 4D correlation matrix
    let corr4 = mat_from_row_major(
        &[
            1.0, 0.7, 0.5, 0.3, //
            0.7, 1.0, 0.65, 0.45, //
            0.5, 0.65, 1.0, 0.75, //
            0.3, 0.45, 0.75, 1.0,
        ],
        4,
        4,
    )
    .unwrap();

    // 4D GaussianCopula sample & refit
    let gcop = GaussianCopula::new(corr4.as_ref()).unwrap();
    let u_gauss = gcop.sample(800, &mut rng).unwrap();
    let gcop_hat = GaussianCopula::fit(u_gauss.as_ref()).unwrap();
    for j in 0..4 {
        for i in 0..4 {
            assert!(
                (gcop_hat.corr[(i, j)] - corr4[(i, j)]).abs() < 0.12,
                "GaussianCopula corr({i},{j})={}",
                gcop_hat.corr[(i, j)]
            );
        }
    }

    // 4D StudentTCopula beats GaussianCopula on heavy-tailed t(df=4) copula data
    let tcop = StudentTCopula::new(corr4.as_ref(), 4.0).unwrap();
    let u_t = tcop.sample(800, &mut rng).unwrap();
    let tcop_hat = StudentTCopula::fit(u_t.as_ref()).unwrap();
    let gcop_on_t = GaussianCopula::fit(u_t.as_ref()).unwrap();
    assert!(
        tcop_hat.df < 15.0,
        "StudentTCopula should detect heavy tails, got df={}",
        tcop_hat.df
    );
    assert!(
        tcop_hat.total_log_likelihood(u_t.as_ref()).unwrap()
            > gcop_on_t.total_log_likelihood(u_t.as_ref()).unwrap(),
        "StudentTCopula LL should exceed GaussianCopula LL on t(4) data"
    );

    // 4D C-Vine, D-Vine, and Dißmann R-Vine fitting, log_pdf & Rosenblatt sampling
    for structure in [
        VineStructure::CVine,
        VineStructure::DVine,
        VineStructure::RVine,
    ] {
        let vine = VineCopula::fit(u_gauss.as_ref(), structure, VineCriterion::Bic, None).unwrap();
        assert_eq!(vine.dim, 4);
        assert!(
            vine.log_likelihood > 100.0,
            "{structure:?} LL={}",
            vine.log_likelihood
        );
        assert!(vine.aic.is_finite() && vine.bic.is_finite());

        // Rosenblatt inverse sampling reproduces dependence structure!
        let sim = vine.sample(600, &mut rng).unwrap();
        let c0: Vec<f64> = (0..600).map(|i| sim[(i, 0)]).collect();
        let c1: Vec<f64> = (0..600).map(|i| sim[(i, 1)]).collect();
        let c2: Vec<f64> = (0..600).map(|i| sim[(i, 2)]).collect();
        let c3: Vec<f64> = (0..600).map(|i| sim[(i, 3)]).collect();
        let tau01 = kendall_tau(&c0, &c1, KendallVariant::TauB, Alternative::TwoSided)
            .unwrap()
            .statistic;
        let tau23 = kendall_tau(&c2, &c3, KendallVariant::TauB, Alternative::TwoSided)
            .unwrap()
            .statistic;
        let expected_tau01 = (2.0 / std::f64::consts::PI) * 0.7_f64.asin();
        let expected_tau23 = (2.0 / std::f64::consts::PI) * 0.75_f64.asin();
        assert!(
            (tau01 - expected_tau01).abs() < 0.12,
            "{structure:?}: tau01={tau01:.3} vs {expected_tau01:.3}"
        );
        assert!(
            (tau23 - expected_tau23).abs() < 0.12,
            "{structure:?}: tau23={tau23:.3} vs {expected_tau23:.3}"
        );
    }
}

#[test]
fn evt_gev_gpd_return_levels_mrl_hill_and_pickands() {
    let mut rng = SoRng::seed(5555);

    // 1. Block Maxima GEV (MLE & PWM recovery + Delta & Profile-Likelihood 50-year return level CI)
    let gev_true = GeneralizedExtremeValue::new(10.0, 2.0, 0.2).unwrap();
    let maxima = gev_true.sample_vec(&mut rng, 600);
    let gev_mle = GevFit::fit(&maxima, EvtMethod::Mle).unwrap();
    let gev_pwm = GevFit::fit(&maxima, EvtMethod::Pwm).unwrap();
    assert!(gev_mle.converged);
    assert!((gev_mle.loc - 10.0).abs() < 0.35, "mle loc={}", gev_mle.loc);
    assert!(
        (gev_mle.scale - 2.0).abs() < 0.3,
        "mle scale={}",
        gev_mle.scale
    );
    assert!(
        (gev_mle.shape - 0.2).abs() < 0.12,
        "mle shape={}",
        gev_mle.shape
    );
    assert!((gev_pwm.loc - 10.0).abs() < 0.4, "pwm loc={}", gev_pwm.loc);
    assert!(
        (gev_pwm.shape - 0.2).abs() < 0.15,
        "pwm shape={}",
        gev_pwm.shape
    );

    let rl_true = gev_true.isf(1.0 / 50.0);
    let rl_delta = gev_mle.return_level(50.0, 0.05).unwrap();
    let rl_prof = gev_mle
        .profile_return_level_ci(&maxima, 50.0, 0.05)
        .unwrap();
    assert!((rl_delta.level - rl_true).abs() < 4.0);
    assert!(rl_delta.ci_lower < rl_delta.level && rl_delta.level < rl_delta.ci_upper);
    assert!(rl_prof.ci_lower < rl_prof.level && rl_prof.level < rl_prof.ci_upper);
    // Profile CI on heavy-tailed GEV (xi > 0) has wider upper half-width than lower half-width!
    let upper_hw = rl_prof.ci_upper - rl_prof.level;
    let lower_hw = rl_prof.level - rl_prof.ci_lower;
    assert!(
        upper_hw > lower_hw,
        "expected right-skewed profile CI for xi > 0: lower_hw={lower_hw}, upper_hw={upper_hw}"
    );

    // Gumbel limit (xi = 0) MLE recovery
    let gumbel_true = GeneralizedExtremeValue::new(5.0, 1.5, 0.0).unwrap();
    let gumbel_data = gumbel_true.sample_vec(&mut rng, 500);
    let gumbel_fit = GevFit::fit(&gumbel_data, EvtMethod::Mle).unwrap();
    assert!(gumbel_fit.converged);
    assert!(
        gumbel_fit.shape.abs() < 0.12,
        "gumbel shape={}",
        gumbel_fit.shape
    );

    // 2. POT GPD (MLE & PWM + Return Level + Mean Residual Life)
    let gpd_true = GeneralizedPareto::new(1.0, 2.0, 0.25).unwrap();
    let mut pot_data = Vec::with_capacity(1_500);
    for _ in 0..750 {
        pot_data.push(rng.next_f64()); // below threshold u = 1.0
    }
    for _ in 0..750 {
        pot_data.push(gpd_true.sample(&mut rng)); // above threshold u = 1.0
    }
    let gpd_mle = GpdFit::fit(&pot_data, 1.0, EvtMethod::Mle).unwrap();
    let gpd_pwm = GpdFit::fit(&pot_data, 1.0, EvtMethod::Pwm).unwrap();
    assert!(gpd_mle.converged);
    assert!((gpd_mle.exceed_rate - 0.5).abs() < 1e-12);
    assert!(
        (gpd_mle.scale - 2.0).abs() < 0.35,
        "gpd mle scale={}",
        gpd_mle.scale
    );
    assert!(
        (gpd_mle.shape - 0.25).abs() < 0.12,
        "gpd mle shape={}",
        gpd_mle.shape
    );
    assert!(
        (gpd_pwm.scale - 2.0).abs() < 0.4,
        "gpd pwm scale={}",
        gpd_pwm.scale
    );
    let gpd_rl = gpd_mle.return_level(100.0, 0.05).unwrap();
    assert!(gpd_rl.ci_lower < gpd_rl.level && gpd_rl.level < gpd_rl.ci_upper);

    // Mean Residual Life increases linearly with threshold for xi = 0.25 > 0
    let mrl = mean_residual_life(&pot_data, &[1.0, 2.0, 3.0, 4.0], 0.05).unwrap();
    assert_eq!(mrl.len(), 4);
    assert!(mrl[3].mean_excess > mrl[0].mean_excess);

    // 3. Hill & Pickands tail-index estimators on exact Pareto(gamma = 0.5, alpha = 2.0)
    // X = U^{-0.5} has P(X > x) = x^{-2} => gamma = 0.5
    let pareto_sample: Vec<f64> = (0..2_000)
        .map(|_| rng.next_f64().max(1e-12).powf(-0.5))
        .collect();
    let hill = hill_estimator(&pareto_sample, 250).unwrap();
    let pick = pickands_estimator(&pareto_sample, 120).unwrap();
    assert!(
        (hill.gamma - 0.5).abs() < 0.1,
        "Hill gamma={} (expected 0.5)",
        hill.gamma
    );
    assert!(
        (pick.gamma - 0.5).abs() < 0.2,
        "Pickands gamma={} (expected 0.5)",
        pick.gamma
    );
    assert!(hill.std_error > 0.0 && pick.std_error > 0.0);
}

#[test]
fn serde_json_roundtrips_for_public_contracts() {
    let mut rng = SoRng::seed(101);
    let x = Mat::from_fn(40, 3, |_, _| rng.standard_normal());
    let pca = Pca::fit(x.as_ref(), 2, true).unwrap();
    let pca_back: Pca = serde_json::from_str(&serde_json::to_string(&pca).unwrap()).unwrap();
    assert_eq!(pca.n_components, pca_back.n_components);

    let gmm = GaussianMixture::fit(x.as_ref(), 2, GmmCovType::Diag, &GmmConfig::default()).unwrap();
    let gmm_back: GaussianMixture =
        serde_json::from_str(&serde_json::to_string(&gmm).unwrap()).unwrap();
    assert_eq!(gmm.n_components, gmm_back.n_components);

    let cop = BivariateCopula::StudentT { rho: 0.5, df: 6.0 };
    let cop_back: BivariateCopula =
        serde_json::from_str(&serde_json::to_string(&cop).unwrap()).unwrap();
    assert_eq!(cop, cop_back);

    let gev_data = GeneralizedExtremeValue::new(0.0, 1.0, 0.1)
        .unwrap()
        .sample_vec(&mut rng, 40);
    let gev = GevFit::fit(&gev_data, EvtMethod::Pwm).unwrap();
    let gev_back: GevFit = serde_json::from_str(&serde_json::to_string(&gev).unwrap()).unwrap();
    assert!((gev.loc - gev_back.loc).abs() < 1e-14);
}

#[test]
fn ledoit_wolf_and_oas_cov_are_scale_equivariant_across_1e_minus_100_to_1e_plus_100() {
    let rows = [
        [1.0_f64, 2.0, -1.0],
        [2.0, 3.5, -1.5],
        [3.0, 5.5, -2.0],
        [4.0, 8.0, -3.5],
        [5.0, 9.5, -4.0],
        [6.0, 12.0, -5.0],
    ];
    let base = Mat::from_fn(6, 3, |i, j| rows[i][j]);
    let lw_ref = ledoit_wolf_cov(base.as_ref()).unwrap();
    let oas_ref = oas_cov(base.as_ref()).unwrap();

    // Verify exact agreement with scikit-learn 1.9.0 LedoitWolf & Chen et al. (2010) Eq. 23 OAS.
    assert!((lw_ref.shrinkage - 0.172_041_770_723).abs() < 1e-11);
    assert!((lw_ref.covariance[(0, 1)] - 4.864_254_597_002).abs() < 1e-11);
    assert!((oas_ref.shrinkage - 0.317_505_847_014).abs() < 1e-11);
    assert!((oas_ref.covariance[(0, 1)] - 4.009_653_148_793).abs() < 1e-11);

    // Decimal scale invariance across 200 orders of magnitude.
    for &c in &[1e-100_f64, 1e-9, 1e-8, 1.0, 1e8, 1e100] {
        let scaled = Mat::from_fn(6, 3, |i, j| rows[i][j] * c);
        let lw = ledoit_wolf_cov(scaled.as_ref()).unwrap();
        let oas = oas_cov(scaled.as_ref()).unwrap();
        let c2 = c * c;

        assert!(
            (lw.shrinkage - lw_ref.shrinkage).abs() < 1e-13,
            "LW shrinkage drift at c={c:e}: got {}, ref {}",
            lw.shrinkage,
            lw_ref.shrinkage
        );
        assert!(
            (oas.shrinkage - oas_ref.shrinkage).abs() < 1e-13,
            "OAS shrinkage drift at c={c:e}: got {}, ref {}",
            oas.shrinkage,
            oas_ref.shrinkage
        );
        assert!(
            ((lw.target_scale - lw_ref.target_scale * c2) / (lw_ref.target_scale * c2)).abs()
                < 1e-12
        );
        assert!(
            ((oas.target_scale - oas_ref.target_scale * c2) / (oas_ref.target_scale * c2)).abs()
                < 1e-12
        );

        for i in 0..3 {
            for j in 0..3 {
                let lw_exp = lw_ref.covariance[(i, j)] * c2;
                let oas_exp = oas_ref.covariance[(i, j)] * c2;
                assert!(
                    ((lw.covariance[(i, j)] - lw_exp) / lw_exp.abs().max(1e-300)).abs() < 1e-12,
                    "LW cov({i},{j}) rel err at c={c:e}"
                );
                assert!(
                    ((oas.covariance[(i, j)] - oas_exp) / oas_exp.abs().max(1e-300)).abs() < 1e-12,
                    "OAS cov({i},{j}) rel err at c={c:e}"
                );
            }
        }
    }

    // Exact 0-ULP shrinkage invariance under dyadic scaling c = 2^m.
    for &pow in &[-50_i32, 50_i32] {
        let c = 2.0_f64.powi(pow);
        let scaled = Mat::from_fn(6, 3, |i, j| rows[i][j] * c);
        assert_eq!(
            ledoit_wolf_cov(scaled.as_ref())
                .unwrap()
                .shrinkage
                .to_bits(),
            lw_ref.shrinkage.to_bits()
        );
        assert_eq!(
            oas_cov(scaled.as_ref()).unwrap().shrinkage.to_bits(),
            oas_ref.shrinkage.to_bits()
        );
    }

    // Documented degenerate isotropy / p = 1 / constant matrix convention: shrinkage == 1.0.
    let p1 = Mat::from_fn(4, 1, |i, _| (i + 1) as f64);
    assert_eq!(ledoit_wolf_cov(p1.as_ref()).unwrap().shrinkage, 1.0);
    assert_eq!(oas_cov(p1.as_ref()).unwrap().shrinkage, 1.0);

    let iso = Mat::from_fn(4, 2, |i, j| {
        [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]][i][j]
    });
    assert_eq!(ledoit_wolf_cov(iso.as_ref()).unwrap().shrinkage, 1.0);
    assert_eq!(oas_cov(iso.as_ref()).unwrap().shrinkage, 1.0);

    let zero_var = Mat::from_fn(5, 3, |_, j| (j as f64 + 1.0) * 0.1);
    let lw_zv = ledoit_wolf_cov(zero_var.as_ref()).unwrap();
    let oas_zv = oas_cov(zero_var.as_ref()).unwrap();
    assert_eq!(lw_zv.shrinkage, 1.0);
    assert_eq!(lw_zv.target_scale, 0.0);
    assert_eq!(oas_zv.shrinkage, 1.0);
    assert_eq!(oas_zv.target_scale, 0.0);

    // Shift invariance under large constant column offsets (+1e13, +1e15) via Sterbenz anchor.
    for &offset in &[1.0e13_f64, 1.0e15] {
        let shifted = Mat::from_fn(6, 3, |i, j| rows[i][j] + offset);
        let lw_s = ledoit_wolf_cov(shifted.as_ref()).unwrap();
        let oas_s = oas_cov(shifted.as_ref()).unwrap();
        assert!(
            (lw_s.shrinkage - lw_ref.shrinkage).abs() < 1e-11,
            "offset={offset:e}, lw shrinkage={} vs {}",
            lw_s.shrinkage,
            lw_ref.shrinkage
        );
        assert!(
            (oas_s.shrinkage - oas_ref.shrinkage).abs() < 1e-11,
            "offset={offset:e}, oas shrinkage={} vs {}",
            oas_s.shrinkage,
            oas_ref.shrinkage
        );
        assert!(
            (lw_s.target_scale - lw_ref.target_scale).abs() < 1e-11,
            "offset={offset:e}, lw target_scale={} vs {}",
            lw_s.target_scale,
            lw_ref.target_scale
        );
        assert!(
            (oas_s.target_scale - oas_ref.target_scale).abs() < 1e-11,
            "offset={offset:e}, oas target_scale={} vs {}",
            oas_s.target_scale,
            oas_ref.target_scale
        );
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    (lw_s.covariance[(r, c)] - lw_ref.covariance[(r, c)]).abs() < 1e-11,
                    "offset={offset:e}, lw cov[({r},{c})]"
                );
                assert!(
                    (oas_s.covariance[(r, c)] - oas_ref.covariance[(r, c)]).abs() < 1e-11,
                    "offset={offset:e}, oas cov[({r},{c})]"
                );
            }
        }
    }

    // Overflowing true covariance (near f64::MAX or 1e200-scaled) must reject explicitly
    // with NumericalInstability instead of silently returning Ok(0.0), Ok(NaN), or Ok(+Inf).
    let near_max_1 = Mat::from_fn(4, 1, |i, _| (1.0 + 0.1 * (i as f64)) * 1.0e308);
    let near_max_2 = Mat::from_fn(4, 2, |i, j| {
        if j == 0 {
            (1.0 + 0.1 * (i as f64)) * 1.0e308
        } else {
            (i + 1) as f64
        }
    });
    let huge_200 = Mat::from_fn(6, 3, |i, j| rows[i][j] * 1.0e200);
    for mat in [&near_max_1, &near_max_2, &huge_200] {
        assert!(matches!(
            ledoit_wolf_cov(mat.as_ref()),
            Err(so_core::SoError::NumericalInstability(_))
        ));
        assert!(matches!(
            oas_cov(mat.as_ref()),
            Err(so_core::SoError::NumericalInstability(_))
        ));
    }
}

#[test]
fn shrinkage_estimators_share_canonical_unity_limit_and_woodbury_safety() {
    let base_iso = [[1.0_f64, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]];

    // 1. Continuous perturbation limit eps -> 0 across all 4 shrinkage estimators:
    //    every step including exact isotropy eps == 0.0 yields shrinkage == 1.0 smoothly.
    for &eps in &[1e-2_f64, 1e-5, 1e-8, 1e-12, 0.0] {
        let x = Mat::from_fn(4, 2, |i, j| {
            if i == 0 && j == 0 {
                base_iso[i][j] + eps
            } else {
                base_iso[i][j]
            }
        });
        let lw = ledoit_wolf_cov(x.as_ref()).unwrap();
        let lr = ledoit_wolf_cov_low_rank(x.as_ref()).unwrap();
        let pw = ledoit_wolf_cov_pairwise_nan(x.as_ref(), 2).unwrap();
        let oas = oas_cov(x.as_ref()).unwrap();

        assert_eq!(lw.shrinkage, 1.0, "lw eps={eps:e}");
        assert_eq!(lr.shrinkage, 1.0, "lr eps={eps:e}");
        assert_eq!(pw.shrinkage, 1.0, "pw eps={eps:e}");
        assert_eq!(oas.shrinkage, 1.0, "oas eps={eps:e}");
    }

    // 2. N = 1, exact isotropic 4x2 (scaled by 2.5 => mu = 6.25), and constant 5x3 parity
    //    across all 4 estimators.
    let p1 = Mat::from_fn(4, 1, |i, _| (i + 1) as f64);
    assert_eq!(ledoit_wolf_cov(p1.as_ref()).unwrap().shrinkage, 1.0);
    let lr_p1 = ledoit_wolf_cov_low_rank(p1.as_ref()).unwrap();
    assert_eq!(lr_p1.shrinkage, 1.0);
    assert!((lr_p1.diag_shift - lr_p1.target_scale).abs() <= 1e-15);
    assert_eq!(
        frobenius_norm(lr_p1.factor.as_ref()).expect("finite Frobenius norm"),
        0.0
    );
    assert_eq!(
        ledoit_wolf_cov_pairwise_nan(p1.as_ref(), 2)
            .unwrap()
            .shrinkage,
        1.0
    );
    assert_eq!(oas_cov(p1.as_ref()).unwrap().shrinkage, 1.0);

    let iso_scaled = Mat::from_fn(4, 2, |i, j| 2.5 * base_iso[i][j]);
    let mu_expected = 6.25_f64;
    let lw_iso = ledoit_wolf_cov(iso_scaled.as_ref()).unwrap();
    let lr_iso = ledoit_wolf_cov_low_rank(iso_scaled.as_ref()).unwrap();
    let pw_iso = ledoit_wolf_cov_pairwise_nan(iso_scaled.as_ref(), 2).unwrap();
    let oas_iso = oas_cov(iso_scaled.as_ref()).unwrap();
    assert_eq!(lw_iso.shrinkage, 1.0);
    assert_eq!(lr_iso.shrinkage, 1.0);
    assert_eq!(pw_iso.shrinkage, 1.0);
    assert_eq!(oas_iso.shrinkage, 1.0);
    assert!((lw_iso.target_scale - mu_expected).abs() <= 1e-15);
    assert!((lr_iso.target_scale - mu_expected).abs() <= 1e-15);
    assert!((lr_iso.diag_shift - mu_expected).abs() <= 1e-15);
    assert_eq!(
        frobenius_norm(lr_iso.factor.as_ref()).expect("finite Frobenius norm"),
        0.0
    );
    // Pairwise NaN uses unbiased ddof=1, so mu_pw = (4/3) * 6.25.
    assert!((pw_iso.target_scale - (4.0 / 3.0) * mu_expected).abs() <= 1e-14);
    assert!((oas_iso.target_scale - mu_expected).abs() <= 1e-15);

    // 3. Isotropic LowRankLedoitWolfResult Woodbury solve:
    //    (diag_shift * I_N + F^T F)^{-1} b == mu^{-1} b with zero singularity.
    let n_vars = 2usize;
    let t_obs = 4usize;
    let a_inv = Mat::from_fn(n_vars, n_vars, |i, j| {
        if i == j { 1.0 / lr_iso.diag_shift } else { 0.0 }
    });
    let c_inv = Mat::<f64>::identity(t_obs, t_obs);
    let sigma_inv = woodbury_update(
        a_inv.as_ref(),
        lr_iso.factor.as_ref().transpose(),
        c_inv.as_ref(),
        lr_iso.factor.as_ref(),
    )
    .unwrap();
    let b = [3.0_f64, -7.5];
    for i in 0..n_vars {
        let solved: f64 = (0..n_vars).map(|j| sigma_inv[(i, j)] * b[j]).sum();
        assert!(
            (solved - b[i] / mu_expected).abs() <= 1e-14,
            "Woodbury solve mismatch at {i}: {solved} vs {}",
            b[i] / mu_expected
        );
    }

    // 4. All-constant matrix parity across all 4 estimators.
    let constant = Mat::from_fn(5, 3, |_, j| (j + 1) as f64 * 0.1);
    let lw_c = ledoit_wolf_cov(constant.as_ref()).unwrap();
    let lr_c = ledoit_wolf_cov_low_rank(constant.as_ref()).unwrap();
    let pw_c = ledoit_wolf_cov_pairwise_nan(constant.as_ref(), 2).unwrap();
    let oas_c = oas_cov(constant.as_ref()).unwrap();
    for (name, shr, ts) in [
        ("lw", lw_c.shrinkage, lw_c.target_scale),
        ("lr", lr_c.shrinkage, lr_c.target_scale),
        ("pw", pw_c.shrinkage, pw_c.target_scale),
        ("oas", oas_c.shrinkage, oas_c.target_scale),
    ] {
        assert_eq!(shr, 1.0, "{name} constant shrinkage");
        assert_eq!(ts, 0.0, "{name} constant target_scale");
    }
    assert_eq!(lr_c.diag_shift, 0.0);
    assert_eq!(
        frobenius_norm(lr_c.factor.as_ref()).expect("finite Frobenius norm"),
        0.0
    );
    assert_eq!(
        frobenius_norm(lw_c.covariance.as_ref()).expect("finite Frobenius norm"),
        0.0
    );
    assert_eq!(
        frobenius_norm(pw_c.covariance.as_ref()).expect("finite Frobenius norm"),
        0.0
    );
    assert_eq!(
        frobenius_norm(oas_c.covariance.as_ref()).expect("finite Frobenius norm"),
        0.0
    );

    // 5. Negative guard: constant columns with insufficient pairwise overlap still fail.
    let const_disjoint = Mat::from_fn(6, 2, |i, j| match (i < 3, j) {
        (true, 0) | (false, 1) => 1.0,
        _ => f64::NAN,
    });
    assert!(matches!(
        ledoit_wolf_cov_pairwise_nan(const_disjoint.as_ref(), 2),
        Err(so_core::SoError::InsufficientObservations { .. })
    ));
}

#[test]
fn low_rank_plus_diag_operators_match_dense_matvec_and_quad_form() {
    let x = Mat::from_fn(14, 5, |i, j| {
        let a = (i + 1) as f64;
        let b = (j + 1) as f64;
        (a * 0.41 + b * 0.73).sin() + 0.25 * a / b
    });
    let v = [1.2, -0.7, 0.5, 2.1, -1.4];

    // 1. LowRankLedoitWolfResult operator vs dense ledoit_wolf_cov
    for ddof in [0usize, 1usize] {
        let dense = ledoit_wolf_cov_with_ddof(x.as_ref(), ddof).unwrap();
        let lr = ledoit_wolf_cov_low_rank_with_ddof(x.as_ref(), ddof).unwrap();
        let mv_dense = so_linalg::mat_vec_mul(dense.covariance.as_ref(), &v).unwrap();
        let mv_lr = lr.matvec(&v).unwrap();
        for j in 0..v.len() {
            let rel = (mv_lr[j] - mv_dense[j]).abs() / mv_dense[j].abs().max(1.0);
            assert!(
                rel <= 1e-13,
                "LW LowRankPlusDiag matvec mismatch (ddof={ddof}, j={j}): rel={rel:.3e}"
            );
        }
        let q_dense = so_linalg::quad_form(&v, dense.covariance.as_ref()).unwrap();
        let q_lr = lr.quad_form(&v).unwrap();
        let rel_q = (q_lr - q_dense).abs() / q_dense.abs().max(1.0);
        assert!(
            rel_q <= 1e-13,
            "LW LowRankPlusDiag quad_form mismatch (ddof={ddof}): rel={rel_q:.3e}"
        );
    }

    // 2. Isotropic LowRankLedoitWolfResult preserves shrinkage == 1.0, diag_shift == mu > 0, factor == 0
    let iso_x = mat_from_row_major(
        &[
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0,
        ],
        6,
        3,
    )
    .unwrap();
    let lr_iso = ledoit_wolf_cov_low_rank_with_ddof(iso_x.as_ref(), 0).unwrap();
    let mu_expected = 2.0 / 6.0;
    assert_eq!(lr_iso.shrinkage, 1.0);
    assert!((lr_iso.diag_shift - mu_expected).abs() <= 1e-15);
    assert_eq!(frobenius_norm(lr_iso.factor.as_ref()).unwrap(), 0.0);
    let v3 = [2.0, -3.0, 1.5];
    let mv_iso = lr_iso.matvec(&v3).unwrap();
    for j in 0..3 {
        assert!((mv_iso[j] - mu_expected * v3[j]).abs() <= 1e-14);
    }
    let q_iso = lr_iso.quad_form(&v3).unwrap();
    let v3_sq: f64 = v3.iter().map(|&a| a * a).sum();
    assert!((q_iso - mu_expected * v3_sq).abs() <= 1e-14);

    // 3. ProbabilisticPca::covariance_operator vs ProbabilisticPca::covariance
    let ppca = ProbabilisticPca::fit(x.as_ref(), 2).unwrap();
    let c_dense = ppca.covariance().unwrap();
    let op = ppca.covariance_operator().unwrap();
    let mv_p_dense = so_linalg::mat_vec_mul(c_dense.as_ref(), &v).unwrap();
    let mv_p_op = op.matvec(&v).unwrap();
    for j in 0..v.len() {
        let rel = (mv_p_op[j] - mv_p_dense[j]).abs() / mv_p_dense[j].abs().max(1.0);
        assert!(
            rel <= 1e-13,
            "PPCA LowRankPlusDiag matvec mismatch (j={j}): rel={rel:.3e}"
        );
    }
    let q_p_dense = so_linalg::quad_form(&v, c_dense.as_ref()).unwrap();
    let q_p_op = op.quad_form(&v).unwrap();
    let rel_qp = (q_p_op - q_p_dense).abs() / q_p_dense.abs().max(1.0);
    assert!(
        rel_qp <= 1e-13,
        "PPCA LowRankPlusDiag quad_form mismatch: rel={rel_qp:.3e}"
    );
}

#[test]
fn ledoit_wolf_ddof_three_way_parity_invariance_and_low_overlap_policy() {
    let mut rng = SoRng::seed(14_001);
    let t_obs = 18;
    let n_vars = 5;
    let x = Mat::from_fn(t_obs, n_vars, |i, j| {
        let common = (i as f64 * 0.37).sin();
        common * (1.0 + 0.4 * j as f64) + rng.standard_normal() * (0.5 + 0.3 * j as f64)
    });

    // 1. 3-way complete-data parity for both ddof = 0 and ddof = 1.
    for ddof in [0usize, 1usize] {
        let dense = ledoit_wolf_cov_with_ddof(x.as_ref(), ddof).unwrap();
        let lr = ledoit_wolf_cov_low_rank_with_ddof(x.as_ref(), ddof).unwrap();
        let pw =
            ledoit_wolf_cov_pairwise_nan_with_options(x.as_ref(), 2, ddof, LowOverlapPolicy::Error)
                .unwrap();

        assert!(
            (dense.shrinkage - lr.shrinkage).abs() <= 1e-13,
            "ddof={ddof}: dense vs lr shrinkage"
        );
        assert!(
            (dense.shrinkage - pw.shrinkage).abs() <= 1e-13,
            "ddof={ddof}: dense vs pw shrinkage"
        );
        assert!(
            (dense.target_scale - lr.target_scale).abs() <= 1e-13 * dense.target_scale.max(1.0),
            "ddof={ddof}: dense vs lr target_scale"
        );
        assert!(
            (dense.target_scale - pw.target_scale).abs() <= 1e-13 * dense.target_scale.max(1.0),
            "ddof={ddof}: dense vs pw target_scale"
        );

        let ftf = so_linalg::gram_xtx(lr.factor.as_ref()).unwrap();
        for i in 0..n_vars {
            for j in 0..n_vars {
                let rec = ftf[(i, j)] + if i == j { lr.diag_shift } else { 0.0 };
                let scale = dense.covariance[(i, j)].abs().max(1.0);
                assert!(
                    (dense.covariance[(i, j)] - rec).abs() <= 1e-13 * scale,
                    "ddof={ddof}: dense vs lr cov ({i},{j})"
                );
                assert!(
                    (dense.covariance[(i, j)] - pw.covariance[(i, j)]).abs() <= 1e-13 * scale,
                    "ddof={ddof}: dense vs pw cov ({i},{j})"
                );
            }
        }
    }

    // Verify 0-config wrappers preserve exact defaults (ddof=0 for dense/lr, ddof=1 for pairwise).
    let def_dense = ledoit_wolf_cov(x.as_ref()).unwrap();
    let d0_dense = ledoit_wolf_cov_with_ddof(x.as_ref(), 0).unwrap();
    assert_eq!(def_dense.shrinkage, d0_dense.shrinkage);
    assert_eq!(def_dense.target_scale, d0_dense.target_scale);
    let def_pw = ledoit_wolf_cov_pairwise_nan(x.as_ref(), 2).unwrap();
    let d1_pw =
        ledoit_wolf_cov_pairwise_nan_with_options(x.as_ref(), 2, 1, LowOverlapPolicy::Error)
            .unwrap();
    assert_eq!(def_pw.shrinkage, d1_pw.shrinkage);
    assert_eq!(def_pw.target_scale, d1_pw.target_scale);

    // 2. Shift & extreme scale invariance for ddof = 1.
    // Compare X_shifted = X_q + 1e9 against X_q = (X + 1e9) - 1e9 (exact +1e9 shift with zero
    // IEEE-754 input quantization) to verify exact Sterbenz-anchored shift invariance to 1e-13.
    let shifted = Mat::from_fn(t_obs, n_vars, |i, j| x[(i, j)] + 1e9);
    let x_unshifted = Mat::from_fn(t_obs, n_vars, |i, j| shifted[(i, j)] - 1e9);
    let base_q = ledoit_wolf_cov_with_ddof(x_unshifted.as_ref(), 1).unwrap();
    let res_shift = ledoit_wolf_cov_with_ddof(shifted.as_ref(), 1).unwrap();
    assert!(
        (res_shift.shrinkage - base_q.shrinkage).abs() <= 1e-13,
        "shift invariance failed: base={} shifted={}",
        base_q.shrinkage,
        res_shift.shrinkage
    );
    for i in 0..n_vars {
        for j in 0..n_vars {
            let scale = base_q.covariance[(i, j)].abs().max(1.0);
            assert!(
                (res_shift.covariance[(i, j)] - base_q.covariance[(i, j)]).abs() <= 1e-13 * scale,
                "shift cov invariance failed at ({i},{j})"
            );
        }
    }
    let base = ledoit_wolf_cov_with_ddof(x.as_ref(), 1).unwrap();
    for c in [1e-100_f64, 1e100_f64] {
        let scaled = Mat::from_fn(t_obs, n_vars, |i, j| x[(i, j)] * c);
        let res_s = ledoit_wolf_cov_with_ddof(scaled.as_ref(), 1).unwrap();
        assert!(
            (res_s.shrinkage - base.shrinkage).abs() <= 1e-13,
            "scale {c:e} shrinkage drift"
        );
        let c2 = c * c;
        for i in 0..n_vars {
            for j in 0..n_vars {
                let want = base.covariance[(i, j)] * c2;
                let rel = (res_s.covariance[(i, j)] - want).abs() / want.abs().max(1e-300);
                assert!(rel <= 1e-12, "scale {c:e} cov ({i},{j}) rel={rel:.3e}");
            }
        }
    }

    // 3. LowOverlapPolicy::ZeroOffDiag vs Error on low off-diagonal overlap + diagonal guard.
    let mut x_sparse = Mat::from_fn(10, 3, |i, j| {
        (i as f64) * (j as f64 + 1.0) + 0.1 * (i % 3) as f64
    });
    // Make col 0 observed on rows 0..5 and col 1 observed on rows 5..10 (0 overlap!), col 2 on all 10.
    for i in 5..10 {
        x_sparse[(i, 0)] = f64::NAN;
    }
    for i in 0..5 {
        x_sparse[(i, 1)] = f64::NAN;
    }
    assert!(matches!(
        ledoit_wolf_cov_pairwise_nan_with_options(x_sparse.as_ref(), 3, 1, LowOverlapPolicy::Error),
        Err(so_core::SoError::InsufficientObservations { .. })
    ));
    let zero_off = ledoit_wolf_cov_pairwise_nan_with_options(
        x_sparse.as_ref(),
        3,
        1,
        LowOverlapPolicy::ZeroOffDiag,
    )
    .unwrap();
    assert!(zero_off.covariance[(0, 1)].abs() <= 1e-15);
    let eig = so_linalg::SymEigSolver::factor(zero_off.covariance.as_ref()).unwrap();
    assert!(
        eig.eigenvalues()[0] >= -1e-13 * eig.eigenvalues()[2].max(1.0),
        "ZeroOffDiag result must be PSD, got min eig {}",
        eig.eigenvalues()[0]
    );

    // Diagonal column with < min_periods finite entries MUST still fail even under ZeroOffDiag.
    let mut x_bad_diag = x_sparse.clone();
    for i in 0..9 {
        x_bad_diag[(i, 2)] = f64::NAN;
    }
    assert!(matches!(
        ledoit_wolf_cov_pairwise_nan_with_options(
            x_bad_diag.as_ref(),
            3,
            1,
            LowOverlapPolicy::ZeroOffDiag
        ),
        Err(so_core::SoError::InsufficientObservations { .. })
    ));

    // 4. Negative guards: ddof = 2 -> InvalidInput; +-Inf -> NonFiniteInput.
    assert!(matches!(
        ledoit_wolf_cov_with_ddof(x.as_ref(), 2),
        Err(so_core::SoError::InvalidInput(_))
    ));
    assert!(matches!(
        ledoit_wolf_cov_low_rank_with_ddof(x.as_ref(), 2),
        Err(so_core::SoError::InvalidInput(_))
    ));
    assert!(matches!(
        ledoit_wolf_cov_pairwise_nan_with_options(x.as_ref(), 2, 2, LowOverlapPolicy::Error),
        Err(so_core::SoError::InvalidInput(_))
    ));
    let mut x_inf = x.clone();
    x_inf[(0, 0)] = f64::INFINITY;
    assert!(matches!(
        ledoit_wolf_cov_pairwise_nan_with_options(
            x_inf.as_ref(),
            2,
            1,
            LowOverlapPolicy::ZeroOffDiag
        ),
        Err(so_core::SoError::NonFiniteInput { .. })
    ));
}

#[test]
fn sample_cov_low_rank_parity_shift_invariance_and_guards() {
    let x = Mat::from_fn(12, 6, |i, j| {
        ((i + 1) as f64 * 0.53 + (j + 1) as f64 * 0.29).cos() * 2.5 + (j as f64)
    });

    for ddof in [0usize, 1usize] {
        let factor = sample_cov_low_rank(x.as_ref(), ddof).unwrap();
        assert_eq!(factor.nrows(), 12);
        assert_eq!(factor.ncols(), 6);
        let gram = so_linalg::gram_xtx(factor.as_ref()).unwrap();
        let ref_cov = cov_matrix(x.as_ref(), ddof).unwrap();
        for i in 0..6 {
            for j in 0..6 {
                let scale = ref_cov[(i, j)].abs().max(1.0);
                assert!(
                    (gram[(i, j)] - ref_cov[(i, j)]).abs() <= 1e-13 * scale,
                    "sample_cov_low_rank parity failed (ddof={ddof}, {i},{j})"
                );
            }
        }
    }

    // Constant-offset X_q + 1e9 exact shift invariance (zero IEEE-754 input quantization).
    let x_shifted = Mat::from_fn(12, 6, |i, j| x[(i, j)] + 1e9);
    let x_unshifted = Mat::from_fn(12, 6, |i, j| x_shifted[(i, j)] - 1e9);
    let b_orig = sample_cov_low_rank(x_unshifted.as_ref(), 1).unwrap();
    let b_shift = sample_cov_low_rank(x_shifted.as_ref(), 1).unwrap();
    let g_orig = so_linalg::gram_xtx(b_orig.as_ref()).unwrap();
    let g_shift = so_linalg::gram_xtx(b_shift.as_ref()).unwrap();
    for i in 0..6 {
        for j in 0..6 {
            assert!(
                (g_orig[(i, j)] - g_shift[(i, j)]).abs() <= 1e-13 * g_orig[(i, j)].abs().max(1.0),
                "shift invariance failed at ({i},{j})"
            );
        }
    }

    // T = 1, ddof = 0 returns exact zero matrix.
    let one_row = mat_from_row_major(&[3.0, -2.0, 5.0], 1, 3).unwrap();
    let b1 = sample_cov_low_rank(one_row.as_ref(), 0).unwrap();
    assert_eq!(frobenius_norm(b1.as_ref()).unwrap(), 0.0);

    // Negative guards: t_obs <= ddof -> InsufficientObservations, non-finite -> NonFiniteInput.
    assert!(matches!(
        sample_cov_low_rank(one_row.as_ref(), 1),
        Err(so_core::SoError::InsufficientObservations { .. })
    ));
    let mut bad = x.clone();
    bad[(1, 1)] = f64::NAN;
    assert!(matches!(
        sample_cov_low_rank(bad.as_ref(), 1),
        Err(so_core::SoError::NonFiniteInput { .. })
    ));
}

#[test]
fn gpd_mom_analytical_vcov_invariance_bounded_tail_and_guards() {
    // 1. Exact Hosking-Wallis (1987) analytical V_MoM at xi = 0:
    // y = [2 - sqrt(3), 2 + sqrt(3), 2 - sqrt(3), 2 + sqrt(3)] => y_bar = 2, s_y = 2 => r = 1, xi = 0, sigma = 2.
    let s3 = 3.0_f64.sqrt();
    let y_xi0 = [2.0 - s3, 2.0 + s3, 2.0 - s3, 2.0 + s3];
    let fit0 = GpdFit::fit(&y_xi0, 0.0, EvtMethod::Mom).unwrap();
    assert_eq!(fit0.method, EvtMethod::Mom);
    assert!(
        fit0.shape.abs() <= 1e-14,
        "expected xi=0, got {}",
        fit0.shape
    );
    assert!(
        (fit0.scale - 2.0).abs() <= 1e-14,
        "expected sigma=2, got {}",
        fit0.scale
    );
    let n0 = 4.0_f64;
    let sig0 = fit0.scale;
    assert!((fit0.vcov[(0, 0)] - (2.0 * sig0 * sig0) / n0).abs() <= 1e-13);
    assert!((fit0.vcov[(0, 1)] - (-sig0 / n0)).abs() <= 1e-13);
    assert!((fit0.vcov[(1, 0)] - (-sig0 / n0)).abs() <= 1e-13);
    assert!((fit0.vcov[(1, 1)] - (1.0 / n0)).abs() <= 1e-13);

    // 2. Exact Hosking-Wallis (1987) analytical V_MoM at xi = -1:
    // y = [1, 3, 1, 3] => y_bar = 2, s_y^2 = 4/3 => r = 3, xi = -1, sigma = 4.
    let y_xim1 = [1.0, 3.0, 1.0, 3.0];
    let fitm1 = GpdFit::fit(&y_xim1, 0.0, EvtMethod::Mom).unwrap();
    assert!((fitm1.shape - (-1.0)).abs() <= 1e-14);
    assert!((fitm1.scale - 4.0).abs() <= 1e-14);
    let sigm1 = fitm1.scale;
    assert!((fitm1.vcov[(0, 0)] - ((38.0 / 15.0) * sigm1 * sigm1 / n0)).abs() <= 1e-12);
    assert!((fitm1.vcov[(0, 1)] - (-(17.0 / 5.0) * sigm1 / n0)).abs() <= 1e-12);
    assert!((fitm1.vcov[(1, 0)] - (-(17.0 / 5.0) * sigm1 / n0)).abs() <= 1e-12);
    assert!((fitm1.vcov[(1, 1)] - ((24.0 / 5.0) / n0)).abs() <= 1e-12);

    // 3. Scale (c * data, c * u) equivariance & shift (data + c, u + c) invariance.
    let sample = [0.2, 0.5, 1.1, 1.8, 2.4, 3.3, 4.9, 6.2, 8.5, 12.0];
    let u = 1.0;
    let base = GpdFit::fit(&sample, u, EvtMethod::Mom).unwrap();
    for c in [1e-100_f64, 7.5_f64, 1e100_f64] {
        let scaled: Vec<f64> = sample.iter().map(|&v| v * c).collect();
        let fit_s = GpdFit::fit(&scaled, u * c, EvtMethod::Mom).unwrap();
        assert!(
            (fit_s.shape - base.shape).abs() <= 1e-13,
            "scale {c:e} shape drift"
        );
        assert!(
            (fit_s.scale - base.scale * c).abs() <= 1e-13 * (base.scale * c).abs(),
            "scale {c:e} scale drift"
        );
        assert!(
            (fit_s.se_shape - base.se_shape).abs() <= 1e-13,
            "scale {c:e} se_shape drift"
        );
        assert!(
            (fit_s.se_scale - base.se_scale * c).abs() <= 1e-13 * (base.se_scale * c).abs(),
            "scale {c:e} se_scale drift"
        );
    }
    let shifted: Vec<f64> = sample.iter().map(|&v| v + 1e6).collect();
    let fit_sh = GpdFit::fit(&shifted, u + 1e6, EvtMethod::Mom).unwrap();
    assert!((fit_sh.shape - base.shape).abs() <= 1e-10);
    assert!((fit_sh.scale - base.scale).abs() <= 1e-10 * base.scale);

    // 4. Bounded-tail sample [1.0; 9] ++ [1.6] where y_max > -sigma / xi succeeds with finite SEs.
    let bounded = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.6];
    let fit_b = GpdFit::fit(&bounded, 0.0, EvtMethod::Mom).unwrap();
    assert!(fit_b.shape < 0.0);
    assert!(1.6 > -fit_b.scale / fit_b.shape);
    assert!(fit_b.scale > 0.0 && fit_b.scale.is_finite());
    assert!(fit_b.se_scale > 0.0 && fit_b.se_scale.is_finite());
    assert!(fit_b.se_shape > 0.0 && fit_b.se_shape.is_finite());

    // 5. Infinite 4th moment regime (0.25 <= xi < 0.5) sets vcov & SEs to NaN cleanly.
    let heavy = [0.1, 0.1, 0.1, 0.1, 0.1, 10.0];
    let fit_h = GpdFit::fit(&heavy, 0.0, EvtMethod::Mom).unwrap();
    assert!(fit_h.shape >= 0.25 && fit_h.shape < 0.5);
    assert!(fit_h.se_scale.is_nan() && fit_h.se_shape.is_nan());
    assert!(fit_h.vcov[(0, 0)].is_nan() && fit_h.vcov[(1, 1)].is_nan());

    // 6. Negative guards: constant exceedances -> InvalidInput; GevFit(..., Mom) -> UnsupportedOperation.
    let const_exc = [2.0, 2.0, 2.0, 2.0, 2.0];
    assert!(matches!(
        GpdFit::fit(&const_exc, 0.0, EvtMethod::Mom),
        Err(so_core::SoError::InvalidInput(_))
    ));
    assert!(matches!(
        GevFit::fit(&sample, EvtMethod::Mom),
        Err(so_core::SoError::UnsupportedOperation(_))
    ));
}

#[test]
fn subnormal_equilibration_graphical_lasso_and_low_rank_underflow_regressions() {
    // Finding #4a: subnormal data (~1e-310) where 1.0 / exact_pow2_scale overflows must not fail.
    let x_sub = mat_from_row_major(&[0.0, 0.0, 1e-310, 2e-310, -1e-310, -2e-310], 3, 2).unwrap();
    let lw_sub = ledoit_wolf_cov_with_ddof(x_sub.as_ref(), 0).unwrap();
    assert!(lw_sub.shrinkage.is_finite() && lw_sub.target_scale.is_finite());
    assert!(lw_sub.covariance[(0, 0)].is_finite() && lw_sub.covariance[(1, 1)].is_finite());
    let lr_sub = ledoit_wolf_cov_low_rank_with_ddof(x_sub.as_ref(), 0).unwrap();
    assert!(lr_sub.shrinkage.is_finite() && lr_sub.diag_shift.is_finite());
    let b_sub = sample_cov_low_rank(x_sub.as_ref(), 1).unwrap();
    assert!(frobenius_norm(b_sub.as_ref()).unwrap().is_finite());
    let oas_sub = oas_cov(x_sub.as_ref()).unwrap();
    assert!(oas_sub.shrinkage.is_finite() && oas_sub.target_scale.is_finite());

    // Finding #4b: graphical_lasso on subnormal diagonal covariance must return NumericalInstability,
    // never Ok with NaN dual_gap or Inf precision.
    let s_sub = mat_from_row_major(&[1e-310, 0.0, 0.0, 1e-310], 2, 2).unwrap();
    let gl_res = graphical_lasso(s_sub.as_ref(), 1.0, 1e-6, 100);
    assert!(
        matches!(gl_res, Err(so_core::SoError::NumericalInstability(_))),
        "expected NumericalInstability on subnormal graphical_lasso, got {gl_res:?}"
    );

    // Finding #5: LowRankLedoitWolfResult matvec/quad_form underflow on tiny factor or tiny v.
    let x_tiny = mat_from_row_major(&[0.0, 0.0, 1e-180, 2e-180, -1e-180, -2e-180], 3, 2).unwrap();
    let lr_tiny = ledoit_wolf_cov_low_rank_with_ddof(x_tiny.as_ref(), 0).unwrap();
    assert_eq!(lr_tiny.quad_form(&[1.0, 1.0]).unwrap(), 0.0);
    let mv_tiny = lr_tiny.matvec(&[1.0, 1.0]).unwrap();
    assert_eq!(mv_tiny.as_slice(), &[0.0, 0.0]);

    let x_norm = mat_from_row_major(&[0.0, 0.0, 1.0, 2.0, -1.0, -2.0], 3, 2).unwrap();
    let lr_norm = ledoit_wolf_cov_low_rank_with_ddof(x_norm.as_ref(), 0).unwrap();
    assert_eq!(lr_norm.quad_form(&[1e-170, 1e-170]).unwrap(), 0.0);
    let mv_norm = lr_norm.matvec(&[1e-170, 1e-170]).unwrap();
    assert!(mv_norm.as_slice().iter().all(|v| v.is_finite()));

    // Mixed-scale columns [O(1), O(1e-200)] must not fail in safe_gram_xtx during shrinkage cov.
    let x_mix = mat_from_row_major(&[0.0, 0.0, 1.0, 2e-200, -1.0, -2e-200], 3, 2).unwrap();
    let lw_mix = ledoit_wolf_cov_with_ddof(x_mix.as_ref(), 0).unwrap();
    assert!(lw_mix.shrinkage.is_finite() && lw_mix.covariance[(0, 0)].is_finite());
    let lr_mix = ledoit_wolf_cov_low_rank_with_ddof(x_mix.as_ref(), 0).unwrap();
    assert!(lr_mix.shrinkage.is_finite() && lr_mix.diag_shift.is_finite());
}

#[test]
fn gpd_mom_return_level_extreme_scale_equivariance_regression() {
    // Finding #6: GpdFit::return_level(EvtMethod::Mom) must remain scale-equivariant across
    // c = 1e-200 and c = 1e200 without vcov[(0,0)] = sigma^2 underflow or overflow.
    let base = [0.0, 1.0, 2.0, 4.0, 7.0, 11.0];
    let u = 0.5;
    let fit_ref = GpdFit::fit(&base, u, EvtMethod::Mom).unwrap();
    let rl_ref = fit_ref.return_level(10.0, 0.05).unwrap();
    assert!(rl_ref.std_error.is_finite() && rl_ref.std_error > 0.0);

    for c in [1e-200_f64, 1e200_f64] {
        let scaled: Vec<f64> = base.iter().map(|&v| v * c).collect();
        let fit_s = GpdFit::fit(&scaled, u * c, EvtMethod::Mom).unwrap();
        let rl_s = fit_s.return_level(10.0, 0.05).unwrap();
        assert!(
            rl_s.level.is_finite() && rl_s.std_error.is_finite() && rl_s.std_error > 0.0,
            "scale {c:e} produced non-finite or non-positive return level SE: {rl_s:?}"
        );
        let rel_lvl = (rl_s.level - rl_ref.level * c).abs() / (rl_ref.level * c).abs();
        let rel_se = (rl_s.std_error - rl_ref.std_error * c).abs() / (rl_ref.std_error * c).abs();
        assert!(
            rel_lvl <= 1e-12 && rel_se <= 1e-12,
            "scale {c:e} drift: rel_lvl={rel_lvl:.3e}, rel_se={rel_se:.3e}"
        );
    }
}
