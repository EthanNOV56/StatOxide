//! Comprehensive Wave C4 integration tests for `so-multivar`:
//! - `bivariate_normal_cdf`, `polychoric_corr`, `tetrachoric_corr`, `polyserial_corr`, `polychoric_matrix`
//! - Ordinal `WLSMV` SEM (`SemEstimator::Wlsmv`, `SemModel::fit_ordinal`)
//! - Missing-data `FIML` SEM (`SemMissing::Fiml`, `SemModel::fit_fiml`)
//! - Multidimensional IRT (`MirtModel` EM + SQUAREM + MHRM, 1PL/2PL/3PL/4PL/GRM/GPCM,
//!   EAP/MAP/MLE with boundary guard `#217 #4`, item/test info, $S\text{-}\chi^2$, $M_2$,
//!   Mantel–Haenszel DIF & LR DIF)
//! - Dual-layout (`ColMajor` vs `RowMajor`) exact parity checks.

use std::f64::consts::PI;

use so_core::{SoError, SoRng};
use so_linalg::{Mat, mat_ref_row_major, mat_to_row_major};
use so_multivar::{
    DifType, EtsDifFlag, ItemType, MirtAlgorithm, MirtConfig, MirtModel, SemConfig, SemEstimator,
    SemMissing, SemModel, SemModelSpec, bivariate_normal_cdf, fit_fiml, fit_wlsmv, lr_dif,
    mantel_haenszel_dif, polychoric_corr, polychoric_matrix, polychoric_matrix_from_mat,
    polyserial_corr, tetrachoric_corr,
};
use so_special::{expit, norm_cdf};

#[test]
fn bivariate_normal_cdf_high_rho_and_polychoric_suite() {
    // 1. Exact closed-form B(0, 0; rho) = 1/4 + asin(rho)/(2*pi) across interior & high-|rho|.
    for &rho in &[-0.999, -0.95, -0.5, 0.0, 0.5, 0.95, 0.999] {
        let got = bivariate_normal_cdf(0.0, 0.0, rho);
        let expected = 0.25 + rho.asin() / (2.0 * PI);
        assert!(
            (got - expected).abs() < 1e-13,
            "B(0,0;{rho}) err={:.3e}",
            (got - expected).abs()
        );
    }

    // Symmetry & Fréchet bounds at extreme |rho| = 0.98.
    for &rho in &[-0.98, -0.7, 0.7, 0.98] {
        let a = bivariate_normal_cdf(1.2, -0.6, rho);
        let b = bivariate_normal_cdf(-0.6, 1.2, rho);
        assert!((a - b).abs() < 1e-13, "symmetry failed at rho={rho}");
        assert!(a >= (norm_cdf(1.2) + norm_cdf(-0.6) - 1.0).max(0.0) - 1e-12);
        assert!(a <= norm_cdf(-0.6) + 1e-12);
    }

    // High-|rho| small-delta knee regression: B(h, k; -rho) + B(h, -k; rho) == Phi(h).
    for &(h, k, rho) in &[
        (1.1_f64, -0.9_f64, -0.95_f64),
        (1.1, -0.9, -0.99),
        (0.5, -0.45, -0.96),
        (-1.2, 1.15, -0.98),
    ] {
        let lhs = bivariate_normal_cdf(h, k, rho) + bivariate_normal_cdf(h, -k, -rho);
        assert!(
            (lhs - norm_cdf(h)).abs() < 1e-14,
            "high-|rho| reflection identity failed at ({h}, {k}, {rho}): err={:.3e}",
            (lhs - norm_cdf(h)).abs()
        );
    }

    // 2. Discretized bivariate normal recovery for polychoric, tetrachoric, polyserial.
    let n = 2_000;
    let rho_true = 0.65;
    let mut rng = SoRng::seed(5005);
    let mut x_cont = Vec::with_capacity(n);
    let mut y_ord = Vec::with_capacity(n);
    let mut x_ord = Vec::with_capacity(n);
    let mut x_bin = Vec::with_capacity(n);
    let mut y_bin = Vec::with_capacity(n);

    for _ in 0..n {
        let z1 = rng.standard_normal();
        let z2 = rho_true * z1 + (1.0 - rho_true * rho_true).sqrt() * rng.standard_normal();
        x_cont.push(2.0 * z1 + 1.0);
        let cx = if z1 < -0.6 {
            0
        } else if z1 < 0.4 {
            1
        } else {
            2
        };
        let cy = if z2 < -0.4 {
            0
        } else if z2 < 0.5 {
            1
        } else {
            2
        };
        x_ord.push(cx);
        y_ord.push(cy);
        x_bin.push(z1 >= 0.0);
        y_bin.push(z2 >= 0.1);
    }

    let poly = polychoric_corr(&x_ord, &y_ord, None).expect("polychoric_corr");
    assert!(
        (poly.rho - rho_true).abs() < 0.06,
        "polychoric rho={} vs {rho_true}",
        poly.rho
    );
    assert!(poly.std_error > 0.0 && poly.std_error < 0.1);

    let tetra = tetrachoric_corr(&x_bin, &y_bin, Some(0.5)).expect("tetrachoric_corr");
    assert!(
        (tetra.rho - rho_true).abs() < 0.08,
        "tetrachoric rho={} vs {rho_true}",
        tetra.rho
    );

    let ps = polyserial_corr(&x_cont, &y_ord).expect("polyserial_corr");
    assert!(
        (ps.rho - rho_true).abs() < 0.06,
        "polyserial rho={} vs {rho_true}",
        ps.rho
    );

    // 3. Polychoric matrix + exact Gamma + RowMajor parity.
    let cols = vec![
        x_ord.clone(),
        y_ord.clone(),
        x_bin.iter().map(|&b| usize::from(b)).collect(),
    ];
    let pmat = polychoric_matrix(&cols, Some(0.5)).expect("polychoric_matrix");
    assert_eq!(pmat.corr.nrows(), 3);
    assert!((pmat.corr[(0, 1)] - poly.rho).abs() < 1e-12);
    assert_eq!(pmat.gamma_corr.nrows(), 3);

    let mat_f = Mat::from_fn(n, 3, |i, j| cols[j][i] as f64);
    let rm_buf = mat_to_row_major(mat_f.as_ref());
    let mat_rm = mat_ref_row_major(&rm_buf, n, 3).expect("RM");
    let pmat_rm = polychoric_matrix_from_mat(mat_rm, Some(0.5)).expect("polychoric RM");
    for i in 0..3 {
        for j in 0..3 {
            assert!((pmat.corr[(i, j)] - pmat_rm.corr[(i, j)]).abs() < 1e-12);
        }
    }
}

#[test]
fn sem_wlsmv_ordinal_and_fiml_missing_with_row_major_parity() {
    let syntax = "f1 =~ x1 + x2 + x3\nf2 =~ x4 + x5 + x6";
    let spec = SemModelSpec::parse(syntax).expect("parse SEM");
    let cols = ["x1", "x2", "x3", "x4", "x5", "x6"];

    // 1. Ordinal WLSMV 2-factor CFA.
    let n = 1_000;
    let mut rng = SoRng::seed(6006);
    let mut cont = Mat::<f64>::zeros(n, 6);
    let mut ord = Mat::<f64>::zeros(n, 6);
    for i in 0..n {
        let f1 = rng.standard_normal();
        let f2 = 0.45 * f1 + (1.0 - 0.45_f64 * 0.45).sqrt() * rng.standard_normal();
        let vals = [
            0.75 * f1 + 0.66 * rng.standard_normal(),
            0.80 * f1 + 0.60 * rng.standard_normal(),
            0.70 * f1 + 0.71 * rng.standard_normal(),
            0.78 * f2 + 0.63 * rng.standard_normal(),
            0.72 * f2 + 0.69 * rng.standard_normal(),
            0.82 * f2 + 0.57 * rng.standard_normal(),
        ];
        for j in 0..6 {
            cont[(i, j)] = vals[j] + 0.5 * (j as f64);
            ord[(i, j)] = if vals[j] < -0.7 {
                0.0
            } else if vals[j] < 0.0 {
                1.0
            } else if vals[j] < 0.7 {
                2.0
            } else {
                3.0
            };
        }
    }

    let wlsmv_cfg = SemConfig {
        estimator: SemEstimator::Wlsmv,
        ..SemConfig::default()
    };
    let w_fit =
        SemModel::fit_ordinal(&spec, ord.as_ref(), &cols, &wlsmv_cfg).expect("WLSMV fit_ordinal");
    let w_free = fit_wlsmv(&spec, ord.as_ref(), &cols, &wlsmv_cfg).expect("fit_wlsmv direct");
    assert!((w_fit.wlsmv_chi2 - w_free.wlsmv_chi2).abs() < 1e-12);
    assert!(w_fit.sem_fit.converged);
    assert_eq!(w_fit.sem_fit.fit_indices.df, 8);
    assert!(w_fit.shift_b >= 0.0);
    assert!(w_fit.wlsmv_chi2 >= 0.0 && w_fit.wlsmv_chi2.is_finite());
    assert!(
        w_fit.sem_fit.fit_indices.cfi > 0.94,
        "WLSMV CFI={}",
        w_fit.sem_fit.fit_indices.cfi
    );
    assert!(
        w_fit.sem_fit.fit_indices.rmsea < 0.08,
        "WLSMV RMSEA={}",
        w_fit.sem_fit.fit_indices.rmsea
    );

    // Unified SemModel::fit dispatch & RowMajor parity for WLSMV.
    let ord_rm_buf = mat_to_row_major(ord.as_ref());
    let ord_rm = mat_ref_row_major(&ord_rm_buf, n, 6).expect("ord RM");
    let w_via_fit = SemModel::fit(&spec, ord_rm, &cols, &wlsmv_cfg).expect("WLSMV via fit RM");
    for (a, b) in w_fit
        .sem_fit
        .free_theta
        .iter()
        .zip(w_via_fit.free_theta.iter())
    {
        assert!((a - b).abs() < 1e-10);
    }

    // 2. FIML on complete data matches ML closely, and on 20% missing data recovers true structure.
    let ml_fit = SemModel::fit(&spec, cont.as_ref(), &cols, &SemConfig::default()).expect("ML");
    let fiml_cfg = SemConfig {
        missing: SemMissing::Fiml,
        ..SemConfig::default()
    };
    let fiml_complete =
        SemModel::fit_fiml(&spec, cont.as_ref(), &cols, &fiml_cfg).expect("FIML complete");
    assert!(fiml_complete.sem_fit.converged);
    assert_eq!(fiml_complete.n_patterns, 1);
    for (a, b) in ml_fit
        .free_theta
        .iter()
        .zip(fiml_complete.sem_fit.free_theta.iter())
    {
        assert!(
            (a - b).abs() < 0.03,
            "complete-data FIML vs ML drift: {a} vs {b}"
        );
    }

    // Inject ~18% missing values (guaranteeing no all-NaN rows).
    let mut cont_miss = cont.clone();
    for i in 0..n {
        if i % 5 == 0 {
            cont_miss[(i, 2)] = f64::NAN;
        }
        if i % 7 == 0 {
            cont_miss[(i, 4)] = f64::NAN;
        }
        if i % 11 == 0 {
            cont_miss[(i, 1)] = f64::NAN;
            cont_miss[(i, 5)] = f64::NAN;
        }
    }
    let fiml_miss =
        SemModel::fit_fiml(&spec, cont_miss.as_ref(), &cols, &fiml_cfg).expect("FIML missing");
    let fiml_free = fit_fiml(&spec, cont_miss.as_ref(), &cols, &fiml_cfg).expect("fit_fiml direct");
    assert!(
        (fiml_miss.sem_fit.fit_indices.log_likelihood
            - fiml_free.sem_fit.fit_indices.log_likelihood)
            .abs()
            < 1e-12
    );
    assert!(fiml_miss.sem_fit.converged);
    assert!(fiml_miss.n_patterns >= 4);
    assert!(fiml_miss.h1_log_likelihood >= fiml_miss.sem_fit.fit_indices.log_likelihood - 1e-6);
    assert!(
        fiml_miss.sem_fit.fit_indices.cfi > 0.94,
        "FIML CFI={}",
        fiml_miss.sem_fit.fit_indices.cfi
    );
    assert!(
        fiml_miss.sem_fit.fit_indices.rmsea < 0.08,
        "FIML RMSEA={}",
        fiml_miss.sem_fit.fit_indices.rmsea
    );

    // RowMajor parity for FIML.
    let miss_rm_buf = mat_to_row_major(cont_miss.as_ref());
    let miss_rm = mat_ref_row_major(&miss_rm_buf, n, 6).expect("miss RM");
    let fiml_rm = SemModel::fit(&spec, miss_rm, &cols, &fiml_cfg).expect("FIML RM");
    for (a, b) in fiml_miss
        .sem_fit
        .free_theta
        .iter()
        .zip(fiml_rm.free_theta.iter())
    {
        assert!((a - b).abs() < 1e-9);
    }

    // All-NaN row must be rejected cleanly with InvalidInput.
    let mut bad = cont_miss.clone();
    for j in 0..6 {
        bad[(0, j)] = f64::NAN;
    }
    assert!(matches!(
        SemModel::fit_fiml(&spec, bad.as_ref(), &cols, &fiml_cfg),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn mirt_models_scoring_fit_stats_mhrm_and_dif() {
    // 1. Unidimensional 2PL simulation + EAP/MAP/MLE boundary guard + S-chi2 + M2.
    let n = 600;
    let j_cnt = 8;
    let mut rng = SoRng::seed(7007);
    let true_a = [1.2, 1.5, 0.9, 1.4, 1.1, 1.6, 0.8, 1.3];
    let true_d = [-0.8, -0.4, 0.0, 0.4, 0.8, -0.5, 0.5, 0.1];
    let mut thetas = Vec::with_capacity(n);
    let mut resp = Mat::<f64>::zeros(n, j_cnt);
    for i in 0..n {
        let th = rng.standard_normal();
        thetas.push(th);
        for j in 0..j_cnt {
            let p = expit(true_a[j] * th + true_d[j]);
            resp[(i, j)] = if rng.next_f64() < p { 1.0 } else { 0.0 };
        }
    }
    // Force extreme rows 0 (all-0) and 1 (all-1) to verify `#217 #4` MLE boundary guard!
    for j in 0..j_cnt {
        resp[(0, j)] = 0.0;
        resp[(1, j)] = 1.0;
    }

    let cfg_2pl = MirtConfig {
        n_factors: 1,
        item_types: vec![ItemType::TwoPl],
        n_quad: Some(15),
        tol: 1e-5,
        ..MirtConfig::default()
    };
    let fit = MirtModel::fit(resp.as_ref(), &cfg_2pl).expect("2PL fit");
    assert!(fit.converged);
    assert!(fit.log_likelihood.is_finite());

    // RowMajor parity.
    let rm_buf = mat_to_row_major(resp.as_ref());
    let resp_rm = mat_ref_row_major(&rm_buf, n, j_cnt).expect("resp RM");
    let fit_rm = MirtModel::fit(resp_rm, &cfg_2pl).expect("2PL RM fit");
    assert!((fit.log_likelihood - fit_rm.log_likelihood).abs() < 1e-8);

    // Scoring: EAP, MAP, MLE.
    let eap = fit.score_eap(resp.as_ref()).expect("score_eap");
    let map = fit.score_map(resp.as_ref()).expect("score_map");
    let mle = fit.score_mle(resp.as_ref()).expect("score_mle");
    assert!(mle.at_boundary[0], "all-0 row must set at_boundary");
    assert!(mle.at_boundary[1], "all-1 row must set at_boundary");
    assert!(eap.scores.nrows() == n && map.scores.nrows() == n);

    // Item & test Fisher information additivity.
    let t_info = fit.test_information(&[0.0]).expect("test_information");
    let mut sum_info = 0.0_f64;
    for j in 0..j_cnt {
        sum_info += fit.item_information(j, &[0.0]).expect("item_info")[(0, 0)];
    }
    assert!((t_info[(0, 0)] - sum_info).abs() < 1e-12);

    // S-chi2 & M2 global fit.
    let s_chi2 = fit.item_fit_s_chi2(resp.as_ref()).expect("item_fit_s_chi2");
    assert_eq!(s_chi2.len(), j_cnt);
    assert!(
        s_chi2
            .iter()
            .all(|r| r.s_chi2.is_finite() && r.s_chi2 >= 0.0)
    );
    let m2 = fit.m2_fit(resp.as_ref()).expect("m2_fit");
    assert!(m2.df > 0 && m2.m2.is_finite() && m2.rmsea2 < 0.08);

    // 1b. Rasch1Pl, ThreePl, and FourPl convergence checks.
    for itype in [ItemType::Rasch1Pl, ItemType::ThreePl, ItemType::FourPl] {
        let fit_alt = MirtModel::fit(
            resp.as_ref(),
            &MirtConfig {
                n_factors: 1,
                item_types: vec![itype],
                n_quad: Some(11),
                max_iter: 80,
                tol: 1e-4,
                ..MirtConfig::default()
            },
        )
        .expect("alt dichotomous IRT fit");
        assert!(fit_alt.log_likelihood.is_finite());
    }

    // 2. Polytomous GRM & GPCM + extreme-theta log1mexp stability check (`#217 #4`).
    let mut poly_resp = Mat::<f64>::zeros(400, 5);
    for i in 0..400 {
        let th = rng.standard_normal();
        for j in 0..5 {
            let p1 = expit(1.3 * th + 1.0);
            let p2 = expit(1.3 * th - 0.8);
            let u = rng.next_f64();
            poly_resp[(i, j)] = if u < 1.0 - p1 {
                0.0
            } else if u < 1.0 - p2 {
                1.0
            } else {
                2.0
            };
        }
    }
    let grm_fit = MirtModel::fit(
        poly_resp.as_ref(),
        &MirtConfig {
            item_types: vec![ItemType::Grm],
            n_quad: Some(15),
            ..MirtConfig::default()
        },
    )
    .expect("GRM fit");
    let probs_ext = grm_fit.item_probs(0, &[25.0]).expect("GRM extreme theta");
    let p_sum: f64 = probs_ext.iter().sum();
    assert!((p_sum - 1.0).abs() < 1e-10 && probs_ext.iter().all(|p| p.is_finite()));

    let gpcm_fit = MirtModel::fit(
        poly_resp.as_ref(),
        &MirtConfig {
            item_types: vec![ItemType::Gpcm],
            n_quad: Some(15),
            ..MirtConfig::default()
        },
    )
    .expect("GPCM fit");
    assert!(gpcm_fit.log_likelihood.is_finite());

    // 3. 2D confirmatory correlated factors (SQUAREM SPD check `#217 #4`) + MHRM.
    let n2 = 500;
    let j2 = 8;
    let rho_f = 0.5_f64;
    let mut resp2 = Mat::<f64>::zeros(n2, j2);
    for i in 0..n2 {
        let f1 = rng.standard_normal();
        let f2 = rho_f * f1 + (1.0 - rho_f * rho_f).sqrt() * rng.standard_normal();
        for j in 0..4 {
            resp2[(i, j)] = if rng.next_f64() < expit(1.4 * f1) {
                1.0
            } else {
                0.0
            };
        }
        for j in 4..8 {
            resp2[(i, j)] = if rng.next_f64() < expit(1.4 * f2) {
                1.0
            } else {
                0.0
            };
        }
    }
    let mask = vec![
        vec![true, false],
        vec![true, false],
        vec![true, false],
        vec![true, false],
        vec![false, true],
        vec![false, true],
        vec![false, true],
        vec![false, true],
    ];
    let fit_2d = MirtModel::fit(
        resp2.as_ref(),
        &MirtConfig {
            n_factors: 2,
            item_types: vec![ItemType::TwoPl],
            factor_mask: Some(mask.clone()),
            estimate_factor_cov: true,
            n_quad: Some(9),
            max_iter: 120,
            tol: 1e-4,
            ..MirtConfig::default()
        },
    )
    .expect("2D correlated EM fit");
    assert!((fit_2d.factor_cov[(0, 0)] - 1.0).abs() < 1e-12);
    assert!(
        fit_2d.factor_cov[(0, 1)] > 0.25 && fit_2d.factor_cov[(0, 1)] < 0.80,
        "estimated factor corr={}",
        fit_2d.factor_cov[(0, 1)]
    );

    let fit_mhrm = MirtModel::fit(
        resp2.as_ref(),
        &MirtConfig {
            n_factors: 2,
            item_types: vec![ItemType::TwoPl],
            factor_mask: Some(mask),
            algorithm: MirtAlgorithm::Mhrm,
            mhrm_burnin: 25,
            mhrm_iter: 50,
            mhrm_avg: 25,
            seed: 99,
            ..MirtConfig::default()
        },
    )
    .expect("2D MHRM fit");
    assert!(fit_mhrm.converged);
    assert!(fit_mhrm.items[0].slopes[0] > 0.3 && fit_mhrm.items[4].slopes[1] > 0.3);

    // 4. DIF detection: inject large uniform DIF on item 0 (focal shift = -1.6).
    let n_dif = 600;
    let mut dif_resp = Mat::<f64>::zeros(n_dif, 6);
    let mut focal = vec![false; n_dif];
    for i in 0..n_dif {
        let is_foc = i >= n_dif / 2;
        focal[i] = is_foc;
        let th = rng.standard_normal();
        for j in 0..6 {
            let shift = if j == 0 && is_foc { -1.6 } else { 0.0 };
            dif_resp[(i, j)] = if rng.next_f64() < expit(1.3 * th + shift) {
                1.0
            } else {
                0.0
            };
        }
    }
    let mh = mantel_haenszel_dif(dif_resp.as_ref(), &focal, true).expect("MH DIF");
    assert_eq!(mh.len(), 6);
    assert!(mh[0].p_value < 0.001, "MH must detect DIF on item 0");
    assert_ne!(mh[0].ets_flag, EtsDifFlag::A);

    let lr = lr_dif(
        dif_resp.as_ref(),
        &focal,
        &MirtConfig {
            n_factors: 1,
            item_types: vec![ItemType::TwoPl],
            n_quad: Some(11),
            max_iter: 60,
            tol: 1e-4,
            ..MirtConfig::default()
        },
        DifType::Uniform,
    )
    .expect("LR DIF");
    assert_eq!(lr.len(), 6);
    assert!(lr[0].p_value_adj < 0.01, "LR DIF must detect item 0");
    assert!(lr[0].g2 > lr[1].g2 + 5.0);
}
