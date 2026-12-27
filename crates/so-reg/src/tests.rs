#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "unit tests unwrap validated synthetic fixtures and check exact assertions"
)]

use std::f64::consts::PI;

use so_core::{HacKernel, MissingPolicy, OwnedColumn, SoError, SoRng, Table, VcovKind};
use so_linalg::{Mat, mat_from_row_major};
use so_optim::CoordinateDescentConfig;
use so_special::{expit, norm_cdf};

use crate::*;

#[test]
fn ols_qr_recovers_estimates_and_standard_errors_when_gram_overflows() {
    let scale = 2.0_f64.powi(510);
    let x = Mat::from_fn(
        16,
        2,
        |i, j| if j == 0 { 1.0 } else { [scale, -scale][i % 2] },
    );
    let y: Vec<_> = (0..16).map(|i| [1.0, 0.0, 2.0, 4.0][i % 4]).collect();
    let fit = OlsModel::fit(x.as_ref(), &y, None).unwrap();
    // Two balanced arms with means 1.5 and 2, RSS = 34 and 14 residual df.
    let se = (34.0_f64 / (14.0 * 16.0)).sqrt();
    assert!((fit.coefficients[0] - 1.75).abs() < 1e-14);
    assert!((fit.coefficients[1] * scale + 0.25).abs() < 1e-14);
    assert!((fit.std_errors[0] - se).abs() < 1e-14);
    assert!((fit.std_errors[1] * scale - se).abs() < 1e-14);
}

#[test]
fn ols_nist_strd_longley_10_digit_parity_and_formula_predict() {
    let y = [
        60323.0, 61122.0, 60171.0, 61187.0, 63221.0, 63639.0, 64989.0, 63761.0, 66019.0, 67857.0,
        68169.0, 66513.0, 68655.0, 69564.0, 69331.0, 70551.0,
    ];
    let x1 = [
        83.0, 88.5, 88.2, 89.5, 96.2, 98.1, 99.0, 100.0, 101.2, 104.6, 108.4, 110.8, 112.6, 114.2,
        115.7, 116.9,
    ];
    let x2 = [
        234289.0, 259426.0, 258054.0, 284599.0, 328975.0, 346999.0, 365385.0, 363112.0, 397469.0,
        419180.0, 442769.0, 444546.0, 482704.0, 502601.0, 518173.0, 554894.0,
    ];
    let x3 = [
        2356.0, 2325.0, 3682.0, 3351.0, 2099.0, 1932.0, 1870.0, 3578.0, 2904.0, 2822.0, 2936.0,
        4681.0, 3813.0, 3931.0, 4806.0, 4007.0,
    ];
    let x4 = [
        1590.0, 1456.0, 1616.0, 1650.0, 3099.0, 3594.0, 3547.0, 3350.0, 3048.0, 2857.0, 2798.0,
        2637.0, 2552.0, 2514.0, 2572.0, 2827.0,
    ];
    let x5 = [
        107608.0, 108632.0, 109773.0, 110929.0, 112075.0, 113270.0, 115094.0, 116219.0, 117388.0,
        118734.0, 120445.0, 121950.0, 123366.0, 125368.0, 127852.0, 130081.0,
    ];
    let x6 = [
        1947.0, 1948.0, 1949.0, 1950.0, 1951.0, 1952.0, 1953.0, 1954.0, 1955.0, 1956.0, 1957.0,
        1958.0, 1959.0, 1960.0, 1961.0, 1962.0,
    ];

    let x = Mat::from_fn(16, 7, |i, j| match j {
        0 => 1.0,
        1 => x1[i],
        2 => x2[i],
        3 => x3[i],
        4 => x4[i],
        5 => x5[i],
        _ => x6[i],
    });

    let fit = OlsModel::fit(x.as_ref(), &y, None).unwrap();
    let cert_beta = [
        -3_482_258.634_595_82,
        15.061_872_271_373_3,
        -0.035_819_179_292_591,
        -2.020_229_803_816_83,
        -1.033_226_867_173_59,
        -0.051_104_105_653_580_7,
        1_829.151_464_613_55,
    ];
    let cert_se = [
        890_420.383_607_373,
        84.914_925_774_766_9,
        0.033_491_007_772_243_2,
        0.488_399_681_651_699,
        0.214_274_163_161_675,
        0.226_073_200_069_37,
        455.478_499_142_212,
    ];

    assert_eq!(fit.rank, 7);
    assert!((fit.sigma - 304.854_073_561_965).abs() / 304.854_073_561_965 < 1e-10);
    assert!((fit.r_squared - 0.995_479_004_577_296).abs() < 1e-12);
    for (j, (&got, &exp)) in fit.coefficients.iter().zip(cert_beta.iter()).enumerate() {
        let rel = (got - exp).abs() / exp.abs();
        assert!(rel < 1e-10, "Longley beta[{j}] rel err = {rel:.3e}");
    }
    for (j, (&got, &exp)) in fit.std_errors.iter().zip(cert_se.iter()).enumerate() {
        let rel = (got - exp).abs() / exp.abs();
        assert!(rel < 1e-9, "Longley se[{j}] rel err = {rel:.3e}");
    }
    assert!((fit.hat_diag.iter().sum::<f64>() - 7.0).abs() < 1e-11);
    assert!(fit.vif[2] > 100.0); // severe multicollinearity on GNP

    // Wald test of overall slopes equals F-statistic!
    let r_mat = Mat::from_fn(6, 7, |i, j| if j == i + 1 { 1.0 } else { 0.0 });
    let wald = fit.wald_test(r_mat.as_ref(), &[0.0; 6]).unwrap();
    assert!((wald.statistic - fit.f_statistic).abs() / fit.f_statistic < 1e-10);
    assert!(
        fit.summary()
            .to_string()
            .contains("Linear Regression Results")
    );

    // Formula API + stateful out-of-sample prediction.
    let tbl = Table::from_columns([
        ("y", OwnedColumn::F64(y.to_vec())),
        ("x1", OwnedColumn::F64(x1.to_vec())),
        ("x2", OwnedColumn::F64(x2.to_vec())),
        ("x3", OwnedColumn::F64(x3.to_vec())),
        ("x4", OwnedColumn::F64(x4.to_vec())),
        ("x5", OwnedColumn::F64(x5.to_vec())),
        ("x6", OwnedColumn::F64(x6.to_vec())),
    ])
    .unwrap();
    let f_fit = OlsModel::fit_formula(
        "y ~ x1 + x2 + x3 + x4 + x5 + x6",
        &tbl.as_view(),
        MissingPolicy::Raise,
    )
    .unwrap();
    let preds = f_fit.predict_table(&tbl.as_view()).unwrap();
    for (&p, &f) in preds.iter().zip(fit.fitted.iter()) {
        assert!((p - f).abs() < 1e-6);
    }

    // Fast O(n p) VIF parity across intercept, WLS Gram-path, no-intercept, and rank-deficient X:
    // On Longley, intercept VIF == 1.0 and GNP/Year exhibit severe multicollinearity (VIF > 500).
    assert!((fit.vif[0] - 1.0).abs() < 1e-12);
    assert!(fit.vif[2] > 1000.0 && fit.vif[6] > 500.0);

    let unit_w = vec![1.0_f64; x.nrows()];
    let wls_same = WlsModel::fit(x.as_ref(), &y, &unit_w, None).unwrap();
    for (&vo, &vw) in fit.vif.iter().zip(wls_same.vif.iter()) {
        assert!((vo - vw).abs() / vo.max(1.0) < 1e-8);
    }

    // No-intercept & rank-deficient VIF checks: x3 = x1 + x2 collinear, x4 orthogonal.
    let mut rng_v = SoRng::seed(77);
    let nv = 60usize;
    let v1: Vec<f64> = (0..nv).map(|_| rng_v.standard_normal()).collect();
    let v2: Vec<f64> = (0..nv).map(|_| rng_v.standard_normal()).collect();
    let v4: Vec<f64> = (0..nv).map(|_| rng_v.standard_normal()).collect();
    let x_no_int = Mat::from_fn(nv, 2, |i, j| {
        if j == 0 {
            v1[i]
        } else {
            0.8 * v1[i] + 0.6 * v2[i]
        }
    });
    let y_v: Vec<f64> = (0..nv)
        .map(|i| 1.5 * v1[i] + rng_v.standard_normal() * 0.1)
        .collect();
    let fit_no_int = OlsModel::fit(x_no_int.as_ref(), &y_v, None).unwrap();
    assert!(fit_no_int.vif[0] > 1.5 && fit_no_int.vif[1] > 1.5);
    assert!((fit_no_int.vif[0] - fit_no_int.vif[1]).abs() < 0.25);

    let x_collinear = Mat::from_fn(nv, 5, |i, j| match j {
        0 => 1.0,
        1 => v1[i],
        2 => v2[i],
        3 => v1[i] + v2[i],
        _ => v4[i],
    });
    let fit_col = OlsModel::fit(x_collinear.as_ref(), &y_v, None).unwrap();
    assert_eq!(fit_col.rank, 4);
    assert!((fit_col.vif[0] - 1.0).abs() < 1e-12);
    assert!(fit_col.vif[1].is_infinite());
    assert!(fit_col.vif[2].is_infinite());
    assert!(fit_col.vif[3].is_infinite());
    assert!(fit_col.vif[4].is_finite() && fit_col.vif[4] >= 1.0 && fit_col.vif[4] < 2.0);
}

#[test]
fn vcov_hc0_to_hc4_hac_multiway_dk_cr2_and_wild_bootstrap() {
    let mut rng = SoRng::seed(101);
    let n = 120usize;
    let g_count = 12usize;
    let t_count = 10usize;
    let mut firm = Vec::with_capacity(n);
    let mut time = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * 3);
    let mut y = Vec::with_capacity(n);

    for f in 0..g_count {
        let firm_shock = rng.standard_normal() * 0.8;
        for t in 0..t_count {
            firm.push(f);
            time.push(t);
            let x1 = rng.standard_normal();
            let x2 = rng.standard_normal();
            x_data.extend_from_slice(&[1.0, x1, x2]);
            let het = (1.0 + 0.5 * x1 * x1).sqrt();
            y.push(1.5 + 2.0 * x1 - 0.5 * x2 + firm_shock + het * rng.standard_normal());
        }
    }
    let x = mat_from_row_major(&x_data, n, 3).unwrap();
    let fit = OlsModel::fit(x.as_ref(), &y, None).unwrap();

    // HC0 <= HC1, and HC2/HC3/HC4 all produce strictly positive finite SEs.
    let f_hc0 = fit
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC0, fit.df_resid))
        .unwrap();
    let f_hc1 = fit
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC1, fit.df_resid))
        .unwrap();
    let f_hc2 = fit
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC2, fit.df_resid))
        .unwrap();
    let f_hc3 = fit
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC3, fit.df_resid))
        .unwrap();
    let f_hc4 = fit
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC4, fit.df_resid))
        .unwrap();

    for j in 0..3 {
        assert!(f_hc1.std_errors[j] > f_hc0.std_errors[j]);
        assert!(f_hc3.std_errors[j] > f_hc2.std_errors[j]);
        assert!(f_hc4.std_errors[j] > 0.0 && f_hc4.std_errors[j].is_finite());
    }

    // HAC Bartlett, Parzen, and Quadratic Spectral with Andrews automatic bandwidth.
    for kernel in [
        HacKernel::Bartlett,
        HacKernel::Parzen,
        HacKernel::QuadraticSpectral,
    ] {
        let req = VcovRequest::new(
            VcovKind::HAC {
                kernel,
                lags: None,
                small_sample_correction: false,
            },
            fit.df_resid,
        );
        let f_hac = fit.with_vcov(x.as_ref(), &req).unwrap();
        assert!(f_hac.std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));
    }

    // One-way, Two-way CGM multi-way cluster, and Driscoll-Kraay.
    let req_1w = VcovRequest::new(
        VcovKind::Clustered {
            groups: g_count,
            small_sample_correction: true,
        },
        fit.df_resid,
    )
    .with_cluster(ClusterSpec::OneWay(&firm));
    let f_cl1 = fit.with_vcov(x.as_ref(), &req_1w).unwrap();
    assert!(f_cl1.std_errors[0] > fit.std_errors[0]); // firm shock inflates intercept SE

    let req_2w = VcovRequest::new(
        VcovKind::Clustered {
            groups: g_count,
            small_sample_correction: true,
        },
        fit.df_resid,
    )
    .with_cluster(ClusterSpec::MultiWay(vec![&firm, &time]));
    let f_cl2 = fit.with_vcov(x.as_ref(), &req_2w).unwrap();
    assert!(f_cl2.std_errors.iter().all(|&s| s >= 0.0 && s.is_finite()));

    let req_dk = VcovRequest::new(VcovKind::DriscollKraay { lags: Some(2) }, fit.df_resid)
        .with_cluster(ClusterSpec::DriscollKraay {
            time_ids: &time,
            lags: Some(2),
        });
    let f_dk = fit.with_vcov(x.as_ref(), &req_dk).unwrap();
    assert!(f_dk.std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));

    // Bell-McCaffrey CR2 exact Satterthwaite df = G - 1 on balanced one-way intercept-only model!
    let x_int = Mat::from_fn(n, 1, |_, _| 1.0);
    let fit_int = OlsModel::fit(x_int.as_ref(), &y, None).unwrap();
    let cr2 = compute_cr2_vcov(x_int.as_ref(), &fit_int.residuals, &firm, None).unwrap();
    assert_eq!(cr2.n_clusters, g_count);
    assert!(
        (cr2.satterthwaite_df[0] - ((g_count - 1) as f64)).abs() < 1e-10,
        "CR2 Satterthwaite df = {}, expected {}",
        cr2.satterthwaite_df[0],
        g_count - 1
    );

    // Deterministic Rayon-parallel Wild Cluster Bootstrap (Rademacher & Webb6).
    let wcb_cfg = WildBootstrapConfig {
        n_boot: 399,
        weight: WildBootstrapWeight::Webb6,
        seed: 777,
        small_sample_correction: true,
    };
    let b1 =
        wild_cluster_bootstrap(x.as_ref(), &y, &firm, &[0.0, 1.0, 0.0], 0.0, &wcb_cfg).unwrap();
    let b2 =
        wild_cluster_bootstrap(x.as_ref(), &y, &firm, &[0.0, 1.0, 0.0], 0.0, &wcb_cfg).unwrap();
    assert_eq!(b1.p_value.to_bits(), b2.p_value.to_bits());
    assert!(b1.p_value < 0.02); // true beta1 = 2.0 != 0.0

    let b_null =
        wild_cluster_bootstrap(x.as_ref(), &y, &firm, &[0.0, 1.0, 0.0], 2.0, &wcb_cfg).unwrap();
    assert!(b_null.p_value > 0.05); // true beta1 == 2.0
}

#[test]
fn wls_gls_glsar_restricted_rolling_and_recursive_ls() {
    let mut rng = SoRng::seed(202);
    let n = 80usize;
    let x = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => (i as f64) * 0.1,
        _ => ((i as f64) * 0.25).sin(),
    });
    let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64).collect();
    let y_w: Vec<f64> = (0..n)
        .map(|i| {
            1.0 + 0.5 * x[(i, 1)] - 1.2 * x[(i, 2)]
                + rng.standard_normal() / weights[i].sqrt() * 0.2
        })
        .collect();

    let wls = WlsModel::fit(x.as_ref(), &y_w, &weights, None).unwrap();
    // Diagonal GLS with Sigma = diag(1 / w_i) matches WLS coefficients identically!
    let sigma_diag = Mat::from_fn(n, n, |i, j| if i == j { 1.0 / weights[i] } else { 0.0 });
    let gls = GlsModel::fit(x.as_ref(), &y_w, sigma_diag.as_ref(), None).unwrap();
    for (&bw, &bg) in wls.coefficients.iter().zip(gls.coefficients.iter()) {
        assert!((bw - bg).abs() < 1e-11);
    }

    // GLSAR AR(1) Prais-Winsten recovers strong autocorrelation rho ~ 0.75 and matches
    // exact dense Toeplitz GLS at the converged rho_hat to 1e-11!
    let mut rng_ar = SoRng::seed(2020);
    let n_ar = 200usize;
    let x_ar = Mat::from_fn(n_ar, 3, |i, j| match j {
        0 => 1.0,
        1 => (i as f64) * 0.05,
        _ => ((i as f64) * 0.25).sin(),
    });
    let mut e_ar = vec![0.0_f64; n_ar];
    e_ar[0] = rng_ar.standard_normal() * 0.5;
    for t in 1..n_ar {
        e_ar[t] = 0.75 * e_ar[t - 1] + rng_ar.standard_normal() * 0.35;
    }
    let y_ar: Vec<f64> = (0..n_ar)
        .map(|i| 2.0 + 1.5 * x_ar[(i, 1)] + 0.8 * x_ar[(i, 2)] + e_ar[i])
        .collect();
    let glsar = GlsarModel::fit(x_ar.as_ref(), &y_ar, 1, 50, 1e-8).unwrap();
    assert!(glsar.converged);
    assert!((glsar.rho[0] - 0.75).abs() < 0.15);
    let r_hat = glsar.rho[0];
    let sigma_ar = Mat::from_fn(n_ar, n_ar, |i, j| {
        r_hat.powi(i.abs_diff(j) as i32) / (1.0 - r_hat * r_hat)
    });
    let gls_exact = GlsModel::fit(x_ar.as_ref(), &y_ar, sigma_ar.as_ref(), None).unwrap();
    for (&ba, &bg) in glsar
        .fit
        .coefficients
        .iter()
        .zip(gls_exact.coefficients.iter())
    {
        assert!((ba - bg).abs() < 1e-11);
    }
    assert!((glsar.fit.log_likelihood - gls_exact.log_likelihood).abs() < 1e-10);

    // Restricted LS enforces R * beta == q to machine precision.
    let r_mat = mat_from_row_major(&[0.0, 1.0, 1.0], 1, 3).unwrap();
    let rls = RestrictedLsModel::fit(x.as_ref(), &y_w, r_mat.as_ref(), &[0.0]).unwrap();
    assert!((rls.coefficients[1] + rls.coefficients[2]).abs() < 1e-12);

    // Rolling OLS & Recursive LS CUSUM structural break detection.
    let roll = RollingOls::fit(x.as_ref(), &y_w, 20).unwrap();
    assert_eq!(roll.params.nrows(), n - 20 + 1);

    let y_break: Vec<f64> = (0..n)
        .map(|i| {
            let shift = if i >= 45 { 6.0 } else { 0.0 };
            1.0 + shift + 0.5 * x[(i, 1)] + rng.standard_normal() * 0.2
        })
        .collect();
    let rec = RecursiveLs::fit(x.as_ref(), &y_break).unwrap();
    assert!(rec.cusum_rejects_5pct);
    assert!((*rec.cusum_squares.last().unwrap() - 1.0).abs() < 1e-12);
}

#[test]
fn diagnostics_suite_and_delta_method() {
    let mut rng = SoRng::seed(303);
    let n = 150usize;
    let x = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            (i as f64) / (n as f64) * 5.0
        }
    });

    // Heteroskedastic DGP: variance grows strongly with x1.
    let y_het: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * x[(i, 1)] + (0.2 + 1.2 * x[(i, 1)]) * rng.standard_normal())
        .collect();
    let ols_het = OlsModel::fit(x.as_ref(), &y_het, None).unwrap();
    let bp = breusch_pagan_test(x.as_ref(), &ols_het.residuals).unwrap();
    let wh = white_test(x.as_ref(), &ols_het.residuals).unwrap();
    let gq = goldfeld_quandt_test(x.as_ref(), &y_het, 0.5).unwrap();
    assert!(bp.lm.p_value < 0.01 && bp.f_test.p_value < 0.01);
    assert!(wh.lm.p_value < 0.01);
    assert!(gq.p_value < 0.01);

    // Autocorrelated residuals -> DW << 2 and Breusch-Godfrey rejects.
    let mut u = vec![0.0_f64; n];
    u[0] = rng.standard_normal();
    for t in 1..n {
        u[t] = 0.8 * u[t - 1] + rng.standard_normal() * 0.4;
    }
    let y_ac: Vec<f64> = (0..n).map(|i| 1.0 + 0.5 * x[(i, 1)] + u[i]).collect();
    let ols_ac = OlsModel::fit(x.as_ref(), &y_ac, None).unwrap();
    let dw = durbin_watson(&ols_ac.residuals).unwrap();
    let bg = breusch_godfrey_test(x.as_ref(), &ols_ac.residuals, 2).unwrap();
    assert!(dw < 1.0);
    assert!(bg.lm.p_value < 1e-6);

    // Nonlinear quadratic DGP -> Ramsey RESET rejects.
    let y_quad: Vec<f64> = (0..n)
        .map(|i| 1.0 + x[(i, 1)] + 0.6 * x[(i, 1)].powi(2) + rng.standard_normal() * 0.2)
        .collect();
    let reset = ramsey_reset_test(x.as_ref(), &y_quad, 3).unwrap();
    assert!(reset.p_value < 1e-6);

    // Structural break -> Chow test rejects.
    let y_chow: Vec<f64> = (0..n)
        .map(|i| {
            let slope = if i < 75 { 1.0 } else { 3.5 };
            1.0 + slope * x[(i, 1)] + rng.standard_normal() * 0.3
        })
        .collect();
    let chow = chow_test(x.as_ref(), &y_chow, 75).unwrap();
    assert!(chow.p_value < 1e-6);

    // Likelihood ratio test & exact Delta method for g(b) = [b0 / b1].
    let lr = likelihood_ratio_test(-100.0, -106.0, 2.0).unwrap();
    assert!((lr.statistic - 12.0).abs() < 1e-12);
    assert!(lr.p_value < 0.005);

    let dm = delta_method(
        &[4.0, 2.0],
        mat_from_row_major(&[0.04, 0.0, 0.0, 0.01], 2, 2)
            .unwrap()
            .as_ref(),
        |b| Ok(vec![b[0] / b[1]]),
        |b| mat_from_row_major(&[1.0 / b[1], -b[0] / (b[1] * b[1])], 1, 2),
        0.05,
    )
    .unwrap();
    // Var(b0/b1) = (1/2)^2 * 0.04 + (-1)^2 * 0.01 = 0.01 + 0.01 = 0.02.
    assert!((dm.estimates[0] - 2.0).abs() < 1e-14);
    assert!((dm.vcov[(0, 0)] - 0.02).abs() < 1e-14);
}

#[test]
fn glm_families_ame_mem_and_gee_working_correlations() {
    let mut rng = SoRng::seed(404);
    let n = 200usize;
    let x = Mat::from_fn(n, 3, |_, j| match j {
        0 => 1.0,
        _ => rng.standard_normal(),
    });

    // Gaussian GLM matches OLS exactly (coefficients, deviance == RSS, log-likelihood).
    let y_g: Vec<f64> = (0..n)
        .map(|i| 1.2 - 0.7 * x[(i, 1)] + 1.5 * x[(i, 2)] + rng.standard_normal() * 0.4)
        .collect();
    let ols = OlsModel::fit(x.as_ref(), &y_g, None).unwrap();
    let glm_g =
        GlmModel::fit(x.as_ref(), &y_g, &GlmConfig::new(GlmFamily::Gaussian), None).unwrap();
    for (&bo, &bg) in ols.coefficients.iter().zip(glm_g.coefficients.iter()) {
        assert!((bo - bg).abs() < 1e-10);
    }
    assert!((ols.rss - glm_g.deviance).abs() < 1e-10);
    assert!((ols.log_likelihood - glm_g.log_likelihood).abs() < 1e-10);

    // Binomial Logit + AME/MEM Delta method.
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            let p = expit(-0.3 + 1.2 * x[(i, 1)] - 0.8 * x[(i, 2)]);
            if rng.next_f64() < p { 1.0 } else { 0.0 }
        })
        .collect();
    let glm_b = GlmModel::fit(
        x.as_ref(),
        &y_bin,
        &GlmConfig::new(GlmFamily::Binomial).with_vcov_kind(VcovKind::HC1),
        None,
    )
    .unwrap();
    assert!(glm_b.converged);
    assert!(glm_b.coefficients[1] > 0.6 && glm_b.coefficients[2] < -0.3);
    let ame = glm_b.average_marginal_effects(x.as_ref()).unwrap();
    let mem = glm_b.marginal_effects_at_means(x.as_ref()).unwrap();
    assert!(ame.effects[1] > 0.0 && ame.std_errors[1] > 0.0);
    assert!(mem.effects[2] < 0.0 && mem.std_errors[2] > 0.0);

    // Poisson + Gamma + Tweedie(1.5) + QuasiPoisson.
    let y_pos: Vec<f64> = (0..n)
        .map(|i| (0.5 + 0.6 * x[(i, 1)] + 0.1 * rng.standard_normal()).exp())
        .collect();
    let glm_gam = GlmModel::fit(
        x.as_ref(),
        &y_pos,
        &GlmConfig::new(GlmFamily::Gamma).with_link(GlmLink::Log),
        None,
    )
    .unwrap();
    assert!(glm_gam.converged);
    assert!((glm_gam.coefficients[1] - 0.6).abs() < 0.15);

    let glm_tw = GlmModel::fit(
        x.as_ref(),
        &y_pos,
        &GlmConfig::new(GlmFamily::Tweedie { var_power: 1.5 }),
        None,
    )
    .unwrap();
    assert!(glm_tw.converged);

    // GEE Exchangeable & AR(1) on clustered Gaussian panel with within-cluster correlation.
    let n_cl = 40usize;
    let t_len = 5usize;
    let n_p = n_cl * t_len;
    let mut groups = Vec::with_capacity(n_p);
    let mut x_gee = Mat::<f64>::zeros(n_p, 2);
    let mut y_gee = Vec::with_capacity(n_p);
    for g in 0..n_cl {
        let u_g = rng.standard_normal() * 1.2;
        for t in 0..t_len {
            let row = g * t_len + t;
            groups.push(g);
            let xv = rng.standard_normal();
            x_gee[(row, 0)] = 1.0;
            x_gee[(row, 1)] = xv;
            y_gee.push(1.0 + 2.0 * xv + u_g + rng.standard_normal() * 0.5);
        }
    }
    let gee_ex = GeeModel::fit(
        x_gee.as_ref(),
        &y_gee,
        &groups,
        &GeeConfig::new(GlmFamily::Gaussian, WorkingCorrelation::Exchangeable),
        None,
    )
    .unwrap();
    assert!(gee_ex.converged);
    assert!(gee_ex.corr_param > 0.5);
    assert!((gee_ex.coefficients[1] - 2.0).abs() < 0.15);
    assert!(gee_ex.qic.is_finite());

    let gee_ar = GeeModel::fit(
        x_gee.as_ref(),
        &y_gee,
        &groups,
        &GeeConfig::new(GlmFamily::Gaussian, WorkingCorrelation::Ar1),
        None,
    )
    .unwrap();
    assert!(gee_ar.converged && gee_ar.corr_param > 0.4);
}

#[test]
fn discrete_models_mnlogit_ordered_nb2_zip_hurdle_tobit_heckman() {
    let mut rng = SoRng::seed(505);
    let cfg = DiscreteConfig::default();

    // 1. Multinomial Logit (3 classes).
    let n = 300usize;
    let x = Mat::from_fn(
        n,
        2,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let mut y_cls = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = x[(i, 1)];
        let l1 = 0.2 + 1.5 * x1;
        let l2 = -0.3 - 1.2 * x1;
        let m = 0.0_f64.max(l1).max(l2);
        let z = (-m).exp() + (l1 - m).exp() + (l2 - m).exp();
        let p0 = (-m).exp() / z;
        let p1 = (l1 - m).exp() / z;
        let u = rng.next_f64();
        y_cls.push(if u < p0 {
            0
        } else if u < p0 + p1 {
            1
        } else {
            2
        });
    }
    let mnl = MultinomialLogit::fit(x.as_ref(), &y_cls, 3, &cfg).unwrap();
    assert!(mnl.converged);
    assert!(mnl.coefficients[(0, 1)] > 0.8);
    assert!(mnl.coefficients[(1, 1)] < -0.6);
    let probs = mnl.predict_proba(x.as_ref()).unwrap();
    for i in 0..n {
        let row_sum = probs[(i, 0)] + probs[(i, 1)] + probs[(i, 2)];
        assert!((row_sum - 1.0).abs() < 1e-12);
    }

    // 2. Ordered Logit (no intercept column, 3 ordered levels).
    let x_ord = Mat::from_fn(n, 1, |i, _| x[(i, 1)]);
    let mut y_ord = Vec::with_capacity(n);
    for i in 0..n {
        let eta = 1.4 * x_ord[(i, 0)];
        let u = rng.next_f64();
        let eps = (u / (1.0 - u)).ln();
        let y_star = eta + eps;
        y_ord.push(if y_star < -0.8 {
            0
        } else if y_star < 1.0 {
            1
        } else {
            2
        });
    }
    let ord = OrderedModel::fit(x_ord.as_ref(), &y_ord, OrderedLink::Logit, &cfg).unwrap();
    assert!(ord.converged);
    assert!(ord.cutpoints[0] < ord.cutpoints[1]);
    assert!((ord.coefficients[0] - 1.4).abs() < 0.45);

    // 3. NB2 joint MLE, ZIP + Vuong, and Hurdle Poisson.
    let mut y_nb = Vec::with_capacity(n);
    let mut y_zip = Vec::with_capacity(n);
    for i in 0..n {
        let mu = (0.7 + 0.6 * x[(i, 1)]).exp();
        // Overdispersed count via log-normal multiplicative shock.
        let rate = mu * (rng.standard_normal() * 0.7 - 0.245).exp();
        // Poisson draw via Knuth/normal approx for moderate rate.
        let mut cnt = 0usize;
        let lim = (-rate).exp();
        let mut prod = rng.next_f64();
        while prod > lim && cnt < 200 {
            cnt += 1;
            prod *= rng.next_f64();
        }
        y_nb.push(cnt as f64);

        // Zero-inflated Poisson: 40% structural zeros.
        if rng.next_f64() < 0.4 {
            y_zip.push(0.0);
        } else {
            let mu_z = (1.1 + 0.5 * x[(i, 1)]).exp();
            let lim_z = (-mu_z).exp();
            let mut c_z = 0usize;
            let mut pr = rng.next_f64();
            while pr > lim_z && c_z < 200 {
                c_z += 1;
                pr *= rng.next_f64();
            }
            y_zip.push(c_z as f64);
        }
    }
    let nb_fit = NegBinModel::fit(x.as_ref(), &y_nb, &cfg).unwrap();
    assert!(nb_fit.alpha > 0.1);
    assert!((nb_fit.coefficients[1] - 0.6).abs() < 0.35);

    let x_inf = Mat::from_fn(n, 1, |_, _| 1.0);
    let zip_fit = ZeroInflatedModel::fit(
        x.as_ref(),
        x_inf.as_ref(),
        &y_zip,
        ZeroInflatedKind::Zip,
        &cfg,
    )
    .unwrap();
    assert!(zip_fit.vuong_stat > 2.0); // strongly favors ZIP over standard Poisson
    let pi_hat = expit(zip_fit.inflate_coefs[0]);
    assert!((pi_hat - 0.4).abs() < 0.15);

    let hurdle_fit = HurdleModel::fit(
        x.as_ref(),
        x_inf.as_ref(),
        &y_zip,
        HurdleKind::Poisson,
        &cfg,
    )
    .unwrap();
    assert!(hurdle_fit.converged);
    assert!(hurdle_fit.count_coefs[1] > 0.2);

    // 4. Tobit left-censored at 0.0 recovers true slope accurately (while OLS is attenuated).
    let y_tobit: Vec<f64> = (0..n)
        .map(|i| (0.2 + 2.0 * x[(i, 1)] + rng.standard_normal() * 1.0).max(0.0))
        .collect();
    let tobit = TobitModel::fit(x.as_ref(), &y_tobit, Some(0.0), None, &cfg).unwrap();
    assert!(tobit.converged);
    assert!(tobit.n_left_censored > 40);
    assert!((tobit.coefficients[1] - 2.0).abs() < 0.25);
    assert!((tobit.sigma - 1.0).abs() < 0.2);

    // 5. Heckman Two-Step recovers slope under strong positive selection bias.
    let n_h = 500usize;
    let mut x_out = Mat::<f64>::zeros(n_h, 2);
    let mut z_sel = Mat::<f64>::zeros(n_h, 3);
    let mut y_out = vec![0.0_f64; n_h];
    let mut selected = vec![false; n_h];
    for i in 0..n_h {
        let x1 = rng.standard_normal();
        let z_excl = rng.standard_normal();
        let e1 = rng.standard_normal();
        let e2 = 0.7 * e1 + (1.0 - 0.49_f64).sqrt() * rng.standard_normal();
        x_out[(i, 0)] = 1.0;
        x_out[(i, 1)] = x1;
        z_sel[(i, 0)] = 1.0;
        z_sel[(i, 1)] = x1;
        z_sel[(i, 2)] = z_excl;
        let s_star = 0.2 + 0.6 * x1 + 1.0 * z_excl + e2;
        selected[i] = s_star > 0.0;
        y_out[i] = 1.0 + 1.5 * x1 + 1.2 * e1;
    }
    let heck =
        HeckmanTwoStep::fit(x_out.as_ref(), z_sel.as_ref(), &y_out, &selected, None).unwrap();
    assert!((heck.beta[1] - 1.5).abs() < 0.35);
    assert!(heck.rho > 0.25);
    assert!(heck.summary().to_string().contains("Heckman Two-Step"));
}

#[test]
fn robust_rlm_mm_theil_sen_and_quantile_regression() {
    let mut rng = SoRng::seed(606);
    let n = 100usize;
    let x = Mat::from_fn(
        n,
        2,
        |i, j| {
            if j == 0 { 1.0 } else { (i as f64) * 0.1 - 5.0 }
        },
    );
    let mut y: Vec<f64> = (0..n)
        .map(|i| 2.0 + 1.5 * x[(i, 1)] + rng.standard_normal() * 0.25)
        .collect();
    // Corrupt 25% of observations with massive vertical outliers.
    for yi in y.iter_mut().take(25) {
        *yi += 40.0;
    }

    let ols = OlsModel::fit(x.as_ref(), &y, None).unwrap();
    let rlm = RlmModel::fit(
        x.as_ref(),
        &y,
        &RlmConfig {
            norm: RobustNorm::HuberT(1.345),
            cov_type: RlmCovType::H2,
            ..RlmConfig::default()
        },
        None,
    )
    .unwrap();
    let mm = MmEstimator::fit(x.as_ref(), &y, 42, None).unwrap();

    // OLS is wrecked by 25% gross outliers, while MM-estimator recovers true slope ~ 1.5!
    assert!((ols.coefficients[1] - 1.5).abs() > 1.0);
    assert!((mm.coefficients[1] - 1.5).abs() < 0.15);
    assert!((mm.coefficients[0] - 2.0).abs() < 0.25);
    assert!(rlm.std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));

    // Theil-Sen 1D exact median slope survives outliers cleanly.
    let xs: Vec<f64> = (0..n).map(|i| x[(i, 1)]).collect();
    let ts = theil_sen_1d(&xs, &y, 0.05).unwrap();
    assert!((ts.slope - 1.5).abs() < 0.5);
    assert!(ts.slope_conf_int.lower <= ts.slope && ts.slope <= ts.slope_conf_int.upper);

    // Quantile regression on heteroskedastic DGP: upper quantile has steeper slope!
    let n_q = 160usize;
    let x_q = Mat::from_fn(n_q, 2, |i, j| if j == 0 { 1.0 } else { (i as f64) * 0.05 });
    let y_q: Vec<f64> = (0..n_q)
        .map(|i| 1.0 + 2.0 * x_q[(i, 1)] + (0.2 + 0.5 * x_q[(i, 1)]) * rng.standard_normal())
        .collect();
    let q_fits = QuantRegModel::fit_multi(
        x_q.as_ref(),
        &y_q,
        &[0.25, 0.5, 0.75],
        &QuantRegConfig::default(),
        None,
    )
    .unwrap();
    assert!(q_fits.iter().all(|f| f.converged && f.std_errors[1] > 0.0));
    assert!(q_fits[2].coefficients[1] > q_fits[0].coefficients[1]);
    assert!(q_fits[1].pseudo_r2 > 0.5);

    // Bootstrap SE mode on QuantReg.
    let q_boot = QuantRegModel::fit(
        x_q.as_ref(),
        &y_q,
        0.5,
        &QuantRegConfig {
            se_method: QuantRegSeMethod::Bootstrap {
                n_boot: 40,
                seed: 99,
            },
            ..QuantRegConfig::default()
        },
        None,
    )
    .unwrap();
    assert!(q_boot.std_errors[1] > 0.0 && q_boot.std_errors[1].is_finite());
}

#[test]
fn mixed_lmm_reml_exact_anova_parity_and_glmm_laplace_agq() {
    // Exact balanced one-way random-intercept panel: REML matches closed-form ANOVA to < 1e-8!
    let mut rng = SoRng::seed(707);
    let g_count = 15usize;
    let m = 8usize;
    let n = g_count * m;
    let mut groups = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut group_means = vec![0.0_f64; g_count];

    for (g, gm) in group_means.iter_mut().enumerate() {
        let b_g = rng.standard_normal() * 2.0;
        let mut s = 0.0_f64;
        for _ in 0..m {
            let val = 5.0 + b_g + rng.standard_normal() * 1.0;
            groups.push(g);
            y.push(val);
            s += val;
        }
        *gm = s / (m as f64);
    }
    let grand_mean = y.iter().sum::<f64>() / (n as f64);
    let msb = (m as f64)
        * group_means
            .iter()
            .map(|&gm| (gm - grand_mean).powi(2))
            .sum::<f64>()
        / ((g_count - 1) as f64);
    let mut ssw = 0.0_f64;
    for (i, &yi) in y.iter().enumerate() {
        let gm = group_means[groups[i]];
        ssw += (yi - gm).powi(2);
    }
    let msw = ssw / ((n - g_count) as f64);
    let exact_sigma2 = msw;
    let exact_tau2 = ((msb - msw) / (m as f64)).max(0.0);

    let x = Mat::from_fn(n, 1, |_, _| 1.0);
    let z = Mat::from_fn(n, 1, |_, _| 1.0);
    let lmm = LmmModel::fit(
        x.as_ref(),
        &y,
        z.as_ref(),
        &groups,
        &LmmConfig::default(),
        None,
    )
    .unwrap();
    assert!(lmm.converged);
    assert!((lmm.beta[0] - grand_mean).abs() < 1e-10);
    assert!(
        (lmm.sigma2 - exact_sigma2).abs() < 1e-8,
        "REML sigma2={} vs exact MSW={exact_sigma2}",
        lmm.sigma2
    );
    assert!(
        (lmm.random_cov[(0, 0)] - exact_tau2).abs() < 1e-7,
        "REML tau2={} vs exact ANOVA={exact_tau2}",
        lmm.random_cov[(0, 0)]
    );
    assert!(lmm.icc > 0.5 && lmm.r2_conditional > 0.5);

    // Random-intercept + random-slope LMM (q = 2).
    let x2 = Mat::from_fn(
        n,
        2,
        |i, j| if j == 0 { 1.0 } else { ((i % m) as f64) - 3.5 },
    );
    let mut y2 = Vec::with_capacity(n);
    for g in 0..g_count {
        let b0 = rng.standard_normal() * 1.5;
        let b1 = rng.standard_normal() * 0.6;
        for t in 0..m {
            let row = g * m + t;
            let xv = x2[(row, 1)];
            y2.push(2.0 + 1.0 * xv + b0 + b1 * xv + rng.standard_normal() * 0.5);
        }
    }
    let lmm2 = LmmModel::fit(
        x2.as_ref(),
        &y2,
        x2.as_ref(),
        &groups,
        &LmmConfig::default(),
        None,
    )
    .unwrap();
    assert_eq!(lmm2.random_cov.nrows(), 2);
    assert!(lmm2.random_cov[(0, 0)] > 0.2 && lmm2.random_cov[(1, 1)] > 0.05);

    // GLMM Binomial (Laplace n_agq=1 and AGQ n_agq=7).
    let mut y_glmm = Vec::with_capacity(n);
    for g in 0..g_count {
        let b_g = rng.standard_normal() * 1.1;
        for t in 0..m {
            let row = g * m + t;
            let p = expit(-0.2 + 0.8 * x2[(row, 1)] + b_g);
            y_glmm.push(if rng.next_f64() < p { 1.0 } else { 0.0 });
        }
    }
    let glmm_lap = GlmmModel::fit(
        x2.as_ref(),
        &y_glmm,
        &groups,
        GlmmFamily::Binomial,
        1,
        &GlmmConfig::default(),
        None,
    )
    .unwrap();
    let glmm_agq = GlmmModel::fit(
        x2.as_ref(),
        &y_glmm,
        &groups,
        GlmmFamily::Binomial,
        7,
        &GlmmConfig::default(),
        None,
    )
    .unwrap();
    assert!(glmm_lap.beta[1] > 0.3 && glmm_agq.beta[1] > 0.3);
    assert!(glmm_agq.tau > 0.1 && glmm_agq.log_likelihood.is_finite());
}

#[test]
fn penalized_ridge_elastic_net_logit_and_debiased_lasso() {
    let mut rng = SoRng::seed(808);
    let n = 60usize;
    let p = 20usize;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut beta_true = vec![0.0_f64; p];
    beta_true[0] = 3.0;
    beta_true[1] = -2.5;
    let y: Vec<f64> = (0..n)
        .map(|i| {
            1.0 + beta_true[0] * x[(i, 0)] + beta_true[1] * x[(i, 1)] + rng.standard_normal() * 0.5
        })
        .collect();

    // Ridge exact SVD GCV & LOOCV.
    let ridge_gcv = RidgeModel::fit_cv(x.as_ref(), &y, None, RidgeCvCriterion::Gcv, true).unwrap();
    let ridge_loo =
        RidgeModel::fit_cv(x.as_ref(), &y, None, RidgeCvCriterion::Loocv, true).unwrap();
    assert!(ridge_gcv.best_fit.coefficients[0] > 2.0);
    assert!(ridge_loo.best_fit.coefficients[1] < -1.5);

    // ElasticNet K-fold CV: lambda_1se >= lambda_min and deterministic repeatability.
    let cd_cfg = CoordinateDescentConfig {
        max_iter: 2_000,
        tol: 1e-7,
        ..CoordinateDescentConfig::default()
    };
    let en1 = ElasticNetModel::fit_cv(x.as_ref(), &y, None, 4, 42, &cd_cfg).unwrap();
    let en2 = ElasticNetModel::fit_cv(x.as_ref(), &y, None, 4, 42, &cd_cfg).unwrap();
    assert_eq!(en1.lambda_min.to_bits(), en2.lambda_min.to_bits());
    assert!(en1.lambda_1se >= en1.lambda_min);
    assert!((en1.fit_min.coef[0] - 3.0).abs() < 0.4);
    assert!((en1.fit_min.coef[1] - (-2.5)).abs() < 0.4);

    // Penalized Logistic Regression recovers active signal and shrinks noise features.
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            let prob = expit(2.0 * x[(i, 0)] - 1.5 * x[(i, 1)]);
            if rng.next_f64() < prob { 1.0 } else { 0.0 }
        })
        .collect();
    let plogit = PenalizedLogitModel::fit(
        x.as_ref(),
        &y_bin,
        &PenalizedLogitConfig {
            lambda: 0.04,
            alpha: 1.0,
            ..PenalizedLogitConfig::default()
        },
    )
    .unwrap();
    assert!(plogit.coefficients[0] > 0.5 && plogit.coefficients[1] < -0.3);

    // Debiased Lasso on high-dimensional p >= n design!
    let n_hd = 40usize;
    let p_hd = 45usize;
    let x_hd = Mat::from_fn(n_hd, p_hd, |_, _| rng.standard_normal());
    let y_hd: Vec<f64> = (0..n_hd)
        .map(|i| 0.5 + 2.5 * x_hd[(i, 0)] - 2.0 * x_hd[(i, 1)] + rng.standard_normal() * 0.5)
        .collect();
    let db = DebiasedLasso::fit(
        x_hd.as_ref(),
        &y_hd,
        &DebiasedLassoConfig {
            n_folds: 3,
            seed: 123,
            ..DebiasedLassoConfig::default()
        },
        None,
    )
    .unwrap();
    // Active features strongly significant; debiased estimates accurate with valid CIs.
    assert!(db.p_values[0] < 1e-4 && db.p_values[1] < 1e-4);
    assert!((db.coefficients[0] - 2.5).abs() < 0.6);
    assert!((db.coefficients[1] - (-2.0)).abs() < 0.6);
    assert!(db.std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));
    // Null feature coverage sanity check: majority of null 95% CIs contain 0.0.
    let covered_nulls = db.conf_int[2..]
        .iter()
        .filter(|ci| ci.contains(0.0))
        .count();
    assert!(covered_nulls >= (p_hd - 2) * 75 / 100);
}

#[test]
fn nonparametric_lowess_kernel_reg_smoothing_spline_and_gam() {
    let mut rng = SoRng::seed(909);
    let n = 80usize;
    let x: Vec<f64> = (0..n).map(|i| (i as f64) * 2.0 * PI / (n as f64)).collect();
    let y_clean: Vec<f64> = x.iter().map(|&xi| xi.sin()).collect();
    let mut y_noisy: Vec<f64> = y_clean
        .iter()
        .map(|&yi| yi + rng.standard_normal() * 0.12)
        .collect();
    // Inject a gross outlier to test LOWESS robustness iterations.
    let mut y_outlier = y_noisy.clone();
    y_outlier[n / 2] = 15.0;

    let lw1 = lowess(&x, &y_outlier, 0.25, 3, 1).unwrap();
    let lw2 = lowess(&x, &y_noisy, 0.3, 2, 2).unwrap();
    assert!(lw1.robustness_weights[n / 2] < 1e-6);
    let mse_lw1: f64 = lw1
        .fitted
        .iter()
        .zip(y_clean.iter())
        .map(|(&f, &t)| (f - t).powi(2))
        .sum::<f64>()
        / (n as f64);
    let mse_lw2: f64 = lw2
        .fitted
        .iter()
        .zip(y_clean.iter())
        .map(|(&f, &t)| (f - t).powi(2))
        .sum::<f64>()
        / (n as f64);
    assert!(mse_lw1 < 0.03 && mse_lw2 < 0.02);

    // KernelReg Nadaraya-Watson & LocalLinear with automatic LOO-CV bandwidth.
    let kr_ll = KernelReg::fit(
        &x,
        &y_noisy,
        KernelRegKind::LocalLinear,
        SmoothKernel::Gaussian,
        None,
    )
    .unwrap();
    let kr_nw = KernelReg::fit(
        &x,
        &y_noisy,
        KernelRegKind::NadarayaWatson,
        SmoothKernel::Epanechnikov,
        Some(0.6),
    )
    .unwrap();
    let pred_mid = kr_ll.predict(&[0.5 * PI, 1.5 * PI]).unwrap();
    assert!((pred_mid[0] - 1.0).abs() < 0.2);
    assert!((pred_mid[1] - (-1.0)).abs() < 0.2);
    assert!(kr_nw.loocv_mse < 0.15);

    // Reinsch O(n) SmoothingSpline: exact interpolation at lambda=0, exact Takahashi trace at
    // moderate/heavy lambda (span = 2*pi => span^3 ~= 248), linear preservation, and GCV recovery.
    let sp_interp = SmoothingSpline::fit(&x, &y_noisy, Some(0.0)).unwrap();
    assert!((sp_interp.effective_df - (n as f64)).abs() < 1e-9);
    for (&f, &t) in sp_interp.fitted.iter().zip(y_noisy.iter()) {
        assert!((f - t).abs() < 1e-10);
    }

    let y_lin: Vec<f64> = x.iter().map(|&xi| 2.5 - 1.3 * xi).collect();
    let sp_mod = SmoothingSpline::fit(&x, &y_lin, Some(10.0)).unwrap();
    for (&f, &t) in sp_mod.fitted.iter().zip(y_lin.iter()) {
        assert!((f - t).abs() < 1e-10);
    }
    assert!((sp_mod.effective_df - 3.360_283_62).abs() < 1e-5);

    let sp_heavy = SmoothingSpline::fit(&x, &y_lin, Some(1e4)).unwrap();
    for (&f, &t) in sp_heavy.fitted.iter().zip(y_lin.iter()) {
        assert!((f - t).abs() < 1e-10);
    }
    assert!(sp_heavy.effective_df >= 2.0 && sp_heavy.effective_df < 2.01);

    let sp_sin = SmoothingSpline::fit(&x, &y_noisy, None).unwrap();
    let sp_mse: f64 = sp_sin
        .fitted
        .iter()
        .zip(y_clean.iter())
        .map(|(&f, &t)| (f - t).powi(2))
        .sum::<f64>()
        / (n as f64);
    assert!(sp_mse < 0.015);
    let sp_pred = sp_sin.predict(&[0.5 * PI, 1.5 * PI]).unwrap();
    assert!((sp_pred[0] - 1.0).abs() < 0.2 && (sp_pred[1] - (-1.0)).abs() < 0.2);

    // P-spline GAM (2 additive smooths) with automatic GCV & out-of-sample prediction.
    let x2: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let mut x2_perm = x2.clone();
    rng.shuffle(&mut x2_perm);
    let y_gam: Vec<f64> = x
        .iter()
        .zip(x2_perm.iter())
        .map(|(&a, &b)| 1.0 + a.sin() + 0.8 * (b * b - 0.33) + rng.standard_normal() * 0.1)
        .collect();
    let gam = GamModel::fit(
        &[&x, &x2_perm],
        &y_gam,
        GlmFamily::Gaussian,
        &GamConfig::default(),
    )
    .unwrap();
    assert!(gam.converged);
    assert!(gam.edf_total > 3.0 && gam.edf_total < (n as f64) * 0.5);
    let gam_pred = gam.predict(&[&[0.5 * PI], &[0.0]]).unwrap();
    // 1.0 + sin(pi/2) + 0.8 * (0 - 0.33) = 1.736
    assert!((gam_pred[0] - 1.736).abs() < 0.25);

    // Keep unused import check clean across test helper distributions.
    let _ = norm_cdf(0.0);
    y_noisy.clear();
}

#[test]
fn gls_robust_vcov_matches_wls_and_hurdle_negbin_converges() {
    let mut rng = SoRng::seed(3002);
    let n = 60usize;
    let x = Mat::from_fn(
        n,
        3,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * x[(i, 1)] - 0.5 * x[(i, 2)] + rng.standard_normal())
        .collect();
    let w: Vec<f64> = (0..n).map(|_| 0.5 + 3.5 * rng.next_f64()).collect();
    let sigma_diag = Mat::from_fn(n, n, |i, j| if i == j { 1.0 / w[i] } else { 0.0 });
    let clusters: Vec<usize> = (0..n).map(|i| i / 6).collect();

    let wls = WlsModel::fit(x.as_ref(), &y, &w, None).unwrap();
    let gls = GlsModel::fit(x.as_ref(), &y, sigma_diag.as_ref(), None).unwrap();

    let wls_hc3 = wls
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC3, wls.df_resid))
        .unwrap();
    let gls_hc3 = gls
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC3, gls.df_resid))
        .unwrap();
    for (&a, &b) in gls_hc3.std_errors.iter().zip(wls_hc3.std_errors.iter()) {
        assert!((a - b).abs() <= 1e-13, "GLS/WLS HC3 mismatch: {a} vs {b}");
    }

    let cl_req = VcovRequest::new(
        VcovKind::Clustered {
            groups: 10,
            small_sample_correction: true,
        },
        wls.df_resid,
    )
    .with_cluster(ClusterSpec::OneWay(&clusters));
    let wls_cl = wls.with_vcov(x.as_ref(), &cl_req).unwrap();
    let gls_cl = gls.with_vcov(x.as_ref(), &cl_req).unwrap();
    for (&a, &b) in gls_cl.std_errors.iter().zip(wls_cl.std_errors.iter()) {
        assert!(
            (a - b).abs() <= 1e-13,
            "GLS/WLS cluster mismatch: {a} vs {b}"
        );
    }

    // Hurdle NegBin regression: must converge cleanly with finite negative log-likelihood.
    let nh = 240usize;
    let xh = Mat::from_fn(
        nh,
        2,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let mut yh = vec![0.0_f64; nh];
    for (i, slot) in yh.iter_mut().enumerate() {
        let p_pos = 1.0 / (1.0 + (-(0.3 + 0.7 * xh[(i, 1)])).exp());
        if rng.next_f64() < p_pos {
            let mu = (0.6 + 0.5 * xh[(i, 1)]).exp();
            let u = rng.next_f64();
            *slot = (1.0 + (mu * (-u.max(1e-12).ln())).floor()).min(30.0);
        }
    }
    let hfit = HurdleModel::fit(
        xh.as_ref(),
        xh.as_ref(),
        &yh,
        HurdleKind::NegBin,
        &DiscreteConfig::default(),
    )
    .unwrap();
    assert!(hfit.converged);
    assert!(hfit.log_likelihood.is_finite() && hfit.log_likelihood < 0.0);
    assert!(hfit.alpha.unwrap() > 1e-4);
}

#[test]
fn one_way_cluster_vcov_matches_exact_raw_and_ssc_eight_row_fixture() {
    // 8-row exact fixture from `docs/developer/algorithms/kernel/influence-functions.md`:
    // y7 ~ 1 + t with 4 clusters `site = [8, 8, 2, 2, 7, 7, 3, 3]`.
    let t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let y7 = [4.0, 5.0, 8.0, 9.0, 6.0, 10.0, 10.0, 12.0];
    let site = [8usize, 8, 2, 2, 7, 7, 3, 3];
    let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { t[i] });

    let fit = OlsModel::fit(x.as_ref(), &y7, None).unwrap();
    assert!((fit.coefficients[1] - 2.0).abs() < 1e-12);

    // HC0 slope variance = 46/16 = 23/8.
    let hc0 = fit
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC0, fit.df_resid))
        .unwrap();
    assert!((hc0.vcov[(1, 1)] - 46.0 / 16.0).abs() < 1e-12);

    // Uncorrected one-way CR0 slope variance = 6/16 = 3/8.
    let req_cr0 = VcovRequest::new(
        VcovKind::Clustered {
            groups: 0,
            small_sample_correction: false,
        },
        fit.df_resid,
    )
    .with_cluster(ClusterSpec::OneWay(&site));
    let cr0 = fit.with_vcov(x.as_ref(), &req_cr0).unwrap();
    assert!((cr0.vcov[(1, 1)] - 6.0 / 16.0).abs() < 1e-12);

    // Corrected one-way CR1 slope variance = (G/(G-1)) * ((n-1)/(n-p)) * (3/8) = (4/3)*(7/6)*(3/8) = 7/12.
    let req_cr1 = VcovRequest::new(
        VcovKind::Clustered {
            groups: 0,
            small_sample_correction: true,
        },
        fit.df_resid,
    )
    .with_cluster(ClusterSpec::OneWay(&site));
    let cr1 = fit.with_vcov(x.as_ref(), &req_cr1).unwrap();
    assert!((cr1.vcov[(1, 1)] - 7.0 / 12.0).abs() < 1e-12);
}

#[test]
fn ols_estimate_cholesky_and_pivoted_qr_paths_and_error_guards() {
    use so_infer::{InferenceRequest, InferenceStatus, InferenceVcov, Sample};

    // 1. Guarded Cholesky path (p = 2, m = 8 >= 4*p): exact 8-row fixture.
    let ids = [101, 102, 103, 104, 105, 106, 107, 108];
    let site = [8, 8, 2, 2, 7, 7, 3, 3];
    let t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let y7 = [4.0, 5.0, 8.0, 9.0, 6.0, 10.0, 10.0, 12.0];
    let sample = Sample::new(&ids, Some(&site)).unwrap();
    let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { t[i] });

    let est = OlsModel::estimate(&sample.rows(), x.as_ref(), &y7, 1).unwrap();
    assert!((est.value() - 2.0).abs() < 1e-12);
    let hc0 = est
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    let cr0 = est
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    assert_eq!(hc0.status, InferenceStatus::Ok);
    assert_eq!(cr0.status, InferenceStatus::Ok);
    assert!((hc0.std_error.unwrap().powi(2) - 23.0 / 8.0).abs() < 1e-12);
    assert!((cr0.std_error.unwrap().powi(2) - 3.0 / 8.0).abs() < 1e-12);

    // 2. Forced ColPivQrSolver path (ill-conditioned design with kappa ~ 2e6 where
    //    EquilibratedChol declines and pivoted QR runs): compare against exact rational
    //    reference values (avoiding explicit B M B condition-number squaring).
    let n_qr = 12usize;
    let ids_qr: Vec<i64> = (1..=n_qr as i64).collect();
    let s_qr = Sample::new(&ids_qr, None).unwrap();
    let x_qr = Mat::from_fn(n_qr, 3, |i, j| {
        let u = (i as f64 + 1.0) / (n_qr as f64);
        match j {
            0 => 1.0,
            1 => u,
            _ => u + 1e-5 * (u * u - 0.5),
        }
    });
    let y_qr: Vec<f64> = (0..n_qr)
        .map(|i| {
            let u = (i as f64 + 1.0) / (n_qr as f64);
            1.5 + 2.0 * u - 0.5 * (u * u) + if i % 2 == 0 { 0.3 } else { -0.3 }
        })
        .collect();
    // Exact rational reference (fractions.Fraction on Q):
    let exact_betas = [1.331_818_181_818_181_8, 50_001.848_951_048_95, -50_000.0];
    let exact_hc0_ses = [
        0.783_363_377_875_432_2,
        108_347.434_333_886_05,
        108_346.260_582_347_78,
    ];
    for col in 0..3 {
        let est_qr = OlsModel::estimate(&s_qr.rows(), x_qr.as_ref(), &y_qr, col).unwrap();
        let inf_qr = est_qr
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap();
        let ref_beta = exact_betas[col];
        let ref_se = exact_hc0_ses[col];
        assert!(
            (est_qr.value() - ref_beta).abs() <= 1e-9 * ref_beta.abs().max(1.0),
            "col {col}: {} vs {ref_beta}",
            est_qr.value()
        );
        assert!(
            (inf_qr.std_error.unwrap() - ref_se).abs() <= 1e-9 * ref_se.abs().max(1.0),
            "col {col} SE: {} vs {ref_se}",
            inf_qr.std_error.unwrap()
        );
    }

    // 3. Rank-deficient / aliased matrix rejected with SingularMatrix (unlike fit's aliasing).
    let x_alias = Mat::from_fn(8, 3, |i, j| match j {
        0 => 1.0,
        1 => t[i],
        _ => 2.0 * t[i] + 3.0,
    });
    assert!(matches!(
        OlsModel::estimate(&sample.rows(), x_alias.as_ref(), &y7, 1),
        Err(SoError::SingularMatrix(_))
    ));

    // 4. Insufficient degrees of freedom (m == p) rejected with InsufficientObservations.
    let s2 = Sample::new(&[1, 2], None).unwrap();
    let x2 = Mat::from_fn(2, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    assert!(matches!(
        OlsModel::estimate(&s2.rows(), x2.as_ref(), &[1.0, 2.0], 1),
        Err(SoError::InsufficientObservations {
            required: 3,
            actual: 2,
            ..
        })
    ));

    // 5. Out-of-bounds column_index and row count mismatch.
    assert!(matches!(
        OlsModel::estimate(&sample.rows(), x.as_ref(), &y7, 2),
        Err(SoError::InvalidInput(_))
    ));
    let sub7 = sample.select(&ids[..7]).unwrap();
    assert!(matches!(
        OlsModel::estimate(&sub7, x.as_ref(), &y7, 1),
        Err(SoError::DimensionMismatch { .. })
    ));
}

#[test]
fn ols_estimate_information_preservation_identical_gram_counterexample() {
    use so_infer::{InferenceRequest, InferenceVcov, Sample};

    // Exact 6-row counterexample from autoinference-plan.md:
    // Both regressions share identical augmented Gram matrices [X, y]^T [X, y],
    // yet have distinct HC0 slope variances 0.08 and 0.02.
    let ids = [1, 2, 3, 4, 5, 6];
    let x_vals = [-2.0, -1.0, 0.0, 0.0, 1.0, 2.0];
    let y1 = [-2.0, -1.0, 0.0, 0.0, 3.0, 6.0];
    let y2 = [-3.0, 0.0, 0.0, 0.0, 4.0, 5.0];
    let x = Mat::from_fn(6, 2, |i, j| if j == 0 { 1.0 } else { x_vals[i] });
    let sample = Sample::new(&ids, None).unwrap();

    let e1 = OlsModel::estimate(&sample.rows(), x.as_ref(), &y1, 1).unwrap();
    let e2 = OlsModel::estimate(&sample.rows(), x.as_ref(), &y2, 1).unwrap();
    assert!((e1.value() - e2.value()).abs() < 1e-14);

    let v1 = e1
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap()
        .std_error
        .unwrap()
        .powi(2);
    let v2 = e2
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap()
        .std_error
        .unwrap()
        .powi(2);
    assert!((v1 - 0.08).abs() < 1e-13, "v1={v1}");
    assert!((v2 - 0.02).abs() < 1e-13, "v2={v2}");
}

#[test]
fn ols_estimate_single_cluster_arm_irrelevant_drop_and_ambiguous_rank() {
    use so_infer::{InferenceRequest, InferenceStatus, InferenceVcov, Sample};

    // 1. Single-cluster control arm (Round 1 review example):
    // clusters = [0, 0, 1, 1, 2, 2, 3, 3], t = (cluster != 0), y = [1, 3, 3, 5, 5, 7, 7, 9].
    // Point slope = 4, HC0 var = 10/9, CR0 rejected (only cluster 0 identifies control arm).
    let ids = [1, 2, 3, 4, 5, 6, 7, 8];
    let clusters = [0, 0, 1, 1, 2, 2, 3, 3];
    let t = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let y = [1.0, 3.0, 3.0, 5.0, 5.0, 7.0, 7.0, 9.0];
    let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { t[i] });
    let s1 = Sample::new(&ids, Some(&clusters)).unwrap();

    let slope = OlsModel::estimate(&s1.rows(), x.as_ref(), &y, 1).unwrap();
    assert!((slope.value() - 4.0).abs() < 1e-12);
    let hc0 = slope
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    assert_eq!(hc0.status, InferenceStatus::Ok);
    assert!((hc0.std_error.unwrap().powi(2) - 10.0 / 9.0).abs() < 1e-12);
    assert!(matches!(
        slope.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
        Err(SoError::InsufficientObservations { .. })
    ));

    // 2. Irrelevant control column loses rank when cluster 0 is dropped, while target
    //    slope `t` remains estimable after dropping any single cluster (clusters 1 & 2
    //    identify control arm without `d0`; clusters 3 & 4 identify treated arm).
    let s10 = Sample::new(
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        Some(&[0, 0, 1, 1, 2, 2, 3, 3, 4, 4]),
    )
    .unwrap();
    let t_bal = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let d0 = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let y_bal = [2.0, 4.0, 1.0, 5.0, 3.0, 5.0, 6.0, 8.0, 7.0, 11.0];
    let x_irrel = Mat::from_fn(10, 3, |i, j| match j {
        0 => 1.0,
        1 => t_bal[i],
        _ => d0[i],
    });
    let slope_bal = OlsModel::estimate(&s10.rows(), x_irrel.as_ref(), &y_bal, 1).unwrap();
    let intercept_bal = OlsModel::estimate(&s10.rows(), x_irrel.as_ref(), &y_bal, 0).unwrap();
    let d0_est = OlsModel::estimate(&s10.rows(), x_irrel.as_ref(), &y_bal, 2).unwrap();

    assert_eq!(
        slope_bal
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap()
            .status,
        InferenceStatus::Ok
    );
    assert_eq!(
        intercept_bal
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap()
            .status,
        InferenceStatus::Ok
    );
    // Cluster-0-specific indicator `d0` is fine on HC0 but rejected on CR0.
    assert_eq!(
        d0_est
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .status,
        InferenceStatus::Ok
    );
    assert!(matches!(
        d0_est.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
        Err(SoError::InsufficientObservations { .. })
    ));

    // Conversely, when only 2 control clusters exist and `d0` absorbs cluster 0 completely,
    // dropping cluster 1 leaves `[1,0,1]` and `[1,1,0]` (only 2 distinct rows for 3 params),
    // so `t` truly depends structurally on cluster 1 and CR0 must reject it too.
    let x_absorbed = Mat::from_fn(8, 3, |i, j| match j {
        0 => 1.0,
        1 => {
            if i < 4 {
                0.0
            } else {
                1.0
            }
        }
        _ => {
            if i < 2 {
                1.0
            } else {
                0.0
            }
        }
    });
    let slope_absorbed = OlsModel::estimate(&s1.rows(), x_absorbed.as_ref(), &y, 1).unwrap();
    assert!(matches!(
        slope_absorbed.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
        Err(SoError::InsufficientObservations { .. })
    ));

    // 3. Remaining rows fewer than p (m_{-g} = 2 < p = 3) with irrelevant column still
    //    allows estimable target slope `t` and rejects cluster-specific `d0`.
    let s5 = Sample::new(&[1, 2, 3, 4, 5], Some(&[0, 0, 0, 1, 1])).unwrap();
    let x5 = Mat::from_fn(5, 3, |i, j| match (i, j) {
        (_, 0) => 1.0,
        (0 | 3, 1) => 0.0,
        (_, 1) => 1.0,
        (0..=2, 2) => 1.0,
        _ => 0.0,
    });
    let y5 = [1.0, 4.0, 2.0, 3.0, 7.0];
    let slope5 = OlsModel::estimate(&s5.rows(), x5.as_ref(), &y5, 1).unwrap();
    let d0_5 = OlsModel::estimate(&s5.rows(), x5.as_ref(), &y5, 2).unwrap();
    assert_eq!(
        slope5
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap()
            .status,
        InferenceStatus::Ok
    );
    assert!(matches!(
        d0_5.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
        Err(SoError::InsufficientObservations { .. })
    ));

    // 4. Numerically ambiguous leave-one-cluster-out rank cutoff is deferred strictly to CR0:
    //    point value & HC0 remain valid, while CR0 infer/explain (including e-e and 0*e) report
    //    NumericalInstability without fabricating an effective cluster count.
    let eps_border = 5e-14_f64;
    let x_ambig = Mat::from_fn(8, 2, |i, j| match j {
        0 => 1.0,
        _ => {
            if i < 2 {
                0.0
            } else if i == 2 {
                1.0 - eps_border
            } else {
                1.0
            }
        }
    });
    let ambig = OlsModel::estimate(&s1.rows(), x_ambig.as_ref(), &y, 1).unwrap();
    assert!((ambig.value() - 4.0).abs() < 1e-11);
    let ambig_hc0 = ambig
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    assert_eq!(ambig_hc0.status, InferenceStatus::Ok);
    assert!((ambig_hc0.std_error.unwrap().powi(2) - 10.0 / 9.0).abs() < 1e-11);
    for derived in [
        ambig.clone(),
        ambig.try_sub(&ambig).unwrap(),
        ambig.try_mul_const(0.0).unwrap(),
    ] {
        assert!(matches!(
            derived.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
            Err(SoError::NumericalInstability(_))
        ));
        assert!(matches!(
            derived.explain(&InferenceRequest::new(InferenceVcov::Cr0)),
            Err(SoError::NumericalInstability(_))
        ));
    }
}

#[test]
fn ols_estimate_formula_subset_guards_and_array_parity() {
    use so_infer::{InferenceRequest, InferenceVcov, Sample};

    let ids = [101, 102, 103, 104, 105, 106, 107, 108];
    let site = [8, 8, 2, 2, 7, 7, 3, 3];
    let t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let x_cov = [1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 5.0, 2.0];
    let y = [4.0, 5.0, 8.0, 9.0, 6.0, 10.0, 10.0, 12.0];
    let cat = ["a", "b", "a", "b", "a", "b", "a", "b"];
    let table = Table::from_columns([
        ("id", OwnedColumn::I64(ids.to_vec())),
        ("y", OwnedColumn::F64(y.to_vec())),
        ("t", OwnedColumn::F64(t.to_vec())),
        ("x", OwnedColumn::F64(x_cov.to_vec())),
        ("grp", OwnedColumn::from_strings(&cat)),
    ])
    .unwrap();
    let sample = Sample::new(&ids, Some(&site)).unwrap();
    let rows = sample.rows();
    let view = table.as_view();

    // Parity between formula path and direct array path.
    let f_est = OlsModel::estimate_formula(&rows, &view, "y ~ t + x", "t").unwrap();
    let x_mat = Mat::from_fn(8, 3, |i, j| match j {
        0 => 1.0,
        1 => t[i],
        _ => x_cov[i],
    });
    let a_est = OlsModel::estimate(&rows, x_mat.as_ref(), &y, 1).unwrap();
    assert!((f_est.value() - a_est.value()).abs() < 1e-14);
    assert!(
        (f_est
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap()
            .std_error
            .unwrap()
            - a_est
                .infer(&InferenceRequest::new(InferenceVcov::Cr0))
                .unwrap()
                .std_error
                .unwrap())
        .abs()
            < 1e-14
    );

    // Unsupported formula features fail explicitly with UnsupportedOperation.
    for bad_formula in [
        "y ~ t + grp",
        "y ~ t * x",
        "y ~ log(x)",
        "y ~ center(x)",
        "y ~ .",
        "y ~ t + offset(x)",
        "y ~ t | grp",
        "log(y) ~ t",
    ] {
        assert!(
            matches!(
                OlsModel::estimate_formula(&rows, &view, bad_formula, "t"),
                Err(SoError::UnsupportedOperation(_))
            ),
            "expected UnsupportedOperation for `{bad_formula}`"
        );
    }

    // Missing LHS fails with FormulaError; unknown term fails with InvalidInput.
    assert!(matches!(
        OlsModel::estimate_formula(&rows, &view, "~ t", "t"),
        Err(SoError::FormulaError(_))
    ));
    assert!(matches!(
        OlsModel::estimate_formula(&rows, &view, "y ~ t", "unknown_col"),
        Err(SoError::InvalidInput(_))
    ));

    // MissingPolicy::Raise rejects NaN instead of silently dropping rows.
    let mut y_nan = y.to_vec();
    y_nan[3] = f64::NAN;
    let tbl_nan = Table::from_columns([
        ("y", OwnedColumn::F64(y_nan)),
        ("t", OwnedColumn::F64(t.to_vec())),
    ])
    .unwrap();
    assert!(OlsModel::estimate_formula(&rows, &tbl_nan.as_view(), "y ~ t", "t").is_err());
}

#[test]
fn round3_ols_response_shift_intercept_only_cluster_order_and_weak_link() {
    use so_infer::{InferenceRequest, InferenceStatus, InferenceVcov, Sample};

    let hc = InferenceRequest::new(InferenceVcov::Hc0);
    let cr = InferenceRequest::new(InferenceVcov::Cr0);
    let b53 = 2.0_f64.powi(53);

    let paired_rows = |n: usize| {
        let ids: Vec<i64> = (0..n as i64).collect();
        let groups: Vec<i64> = ids.iter().map(|i| i / 2).collect();
        Sample::new(&ids, Some(&groups)).unwrap().rows()
    };

    // 1. Intercept-preserving shift for fit, estimate, and estimate_formula (incl. non-first intercept).
    let x_arms = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { (i % 2) as f64 });
    let x_swapped = Mat::from_fn(8, 2, |i, j| if j == 1 { 1.0 } else { (i % 2) as f64 });
    let rows8 = paired_rows(8);

    for (raw, truth, hc_var, cr_var) in [
        (
            [0.0, 2.0, 2.0, 6.0, 4.0, 6.0, 6.0, 10.0],
            3.0,
            13.0 / 4.0,
            0.25,
        ),
        ([0.0, 2.0, 2.0, 6.0, 2.0, 4.0, 4.0, 4.0], 2.0, 1.0, 0.5),
    ] {
        for shift in [0.0, 2.0_f64.powi(20), b53] {
            let y: Vec<f64> = raw.iter().map(|&v| shift + v).collect();
            let fit = OlsModel::fit(x_arms.as_ref(), &y, None).unwrap();
            assert!((fit.coefficients[1] - truth).abs() < 1e-12);
            if truth == 2.0 {
                for (&r, exp) in fit
                    .residuals
                    .iter()
                    .zip([-2.0, -2.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0])
                {
                    assert!((r - exp).abs() < 1e-12, "resid {r} vs {exp}");
                }
            }

            let e_arr = OlsModel::estimate(&rows8, x_arms.as_ref(), &y, 1).unwrap();
            let e_swap = OlsModel::estimate(&rows8, x_swapped.as_ref(), &y, 0).unwrap();
            let tbl = Table::from_columns([
                ("y", OwnedColumn::F64(y)),
                (
                    "t",
                    OwnedColumn::F64((0..8).map(|i| (i % 2) as f64).collect()),
                ),
            ])
            .unwrap();
            let e_form = OlsModel::estimate_formula(&rows8, &tbl.as_view(), "y ~ t", "t").unwrap();
            for est in [&e_arr, &e_swap, &e_form] {
                assert!((est.value() - truth).abs() < 1e-12);
                assert!(
                    (est.infer(&hc).unwrap().std_error.unwrap().powi(2) - hc_var).abs() < 1e-12
                );
                assert!(
                    (est.infer(&cr).unwrap().std_error.unwrap().powi(2) - cr_var).abs() < 1e-12
                );
            }
        }
    }

    // Forced ColPivQrSolver path (m = 6 < 4*p = 8) with shifted response preserves exact slope.
    let x_qr = Mat::from_fn(6, 2, |i, j| if j == 0 { 1.0 } else { (i % 2) as f64 });
    let y_qr = [0.0, 2.0, 2.0, 6.0, 4.0, 4.0].map(|v| b53 + v);
    let fit_qr = OlsModel::fit(x_qr.as_ref(), &y_qr, None).unwrap();
    let est_qr = OlsModel::estimate(&paired_rows(6), x_qr.as_ref(), &y_qr, 1).unwrap();
    assert!((fit_qr.coefficients[1] - 2.0).abs() < 1e-12);
    assert!((est_qr.value() - 2.0).abs() < 1e-12);

    // No-intercept negative control: shifting y changes regression-through-origin slope.
    let x_noint = Mat::from_fn(4, 1, |i, _| (i + 1) as f64);
    let y_noint_raw = [2.0, 4.0, 6.0, 8.0];
    let y_noint_shifted = y_noint_raw.map(|v| v + 100.0);
    let fit_noint_raw = OlsModel::fit(x_noint.as_ref(), &y_noint_raw, None).unwrap();
    let fit_noint_shifted = OlsModel::fit(x_noint.as_ref(), &y_noint_shifted, None).unwrap();
    assert!((fit_noint_raw.coefficients[0] - 2.0).abs() < 1e-12);
    assert!((fit_noint_shifted.coefficients[0] - (2.0 + 100.0 * 10.0 / 30.0)).abs() < 1e-11);

    // 2. Single-column exact unit intercept reuses accurate TwoSum mean numerics.
    let x1_3 = Mat::from_fn(3, 1, |_, _| 1.0);
    let fit_const = OlsModel::fit(x1_3.as_ref(), &[1.0; 3], None).unwrap();
    assert_eq!(fit_const.coefficients, vec![1.0]);
    assert_eq!(fit_const.residuals, vec![0.0; 3]);
    let est_const = OlsModel::estimate(&paired_rows(3), x1_3.as_ref(), &[1.0; 3], 0).unwrap();
    assert_eq!(est_const.value(), 1.0);
    assert_eq!(
        est_const.infer(&hc).unwrap().status,
        InferenceStatus::Degenerate
    );
    assert_eq!(
        est_const.infer(&cr).unwrap().status,
        InferenceStatus::Degenerate
    );

    let x1_4 = Mat::from_fn(4, 1, |_, _| 1.0);
    let est_paired =
        OlsModel::estimate(&paired_rows(4), x1_4.as_ref(), &[0.0, 2.0, 0.0, 2.0], 0).unwrap();
    assert_eq!(est_paired.value(), 1.0);
    assert!((est_paired.infer(&hc).unwrap().std_error.unwrap() - 0.5).abs() < 1e-14);
    assert_eq!(
        est_paired.infer(&cr).unwrap().status,
        InferenceStatus::Degenerate
    );
    let est_shifted_1col = OlsModel::estimate(
        &paired_rows(4),
        x1_4.as_ref(),
        &[b53, b53 + 2.0, b53, b53 + 2.0],
        0,
    )
    .unwrap();
    assert_eq!(est_shifted_1col.value(), b53);
    let shifted_hc = est_shifted_1col.infer(&hc.with_null(b53)).unwrap();
    assert_eq!(shifted_hc.status, InferenceStatus::Ok);
    assert!((shifted_hc.std_error.unwrap() - 0.5).abs() < 1e-14);
    assert!((shifted_hc.statistic.unwrap() - 2.0).abs() < 1e-14);
    assert!(
        shifted_hc
            .diagnostics
            .iter()
            .any(|d| d.contains("two-part center"))
    );
    assert_eq!(
        est_shifted_1col.infer(&cr).unwrap().status,
        InferenceStatus::Degenerate
    );

    // 3. Cluster-order invariance: root order cannot change available methods or CR0 error class.
    let ids4 = [0, 1, 2, 3];
    let x_ord = Mat::from_fn(4, 2, |i, j| [[1.0, 1e-8], [0.0, 1.0]][i / 2][j]);
    for reverse in [false, true] {
        let root = if reverse {
            Sample::new(&[2, 3, 0, 1], Some(&[1, 1, 0, 0])).unwrap()
        } else {
            Sample::new(&ids4, Some(&[0, 0, 1, 1])).unwrap()
        };
        let rows = root.select(&ids4).unwrap();
        let e = OlsModel::estimate(&rows, x_ord.as_ref(), &[1.0, 3.0, 2.0, 4.0], 0).unwrap();
        assert!((e.value() - (2.0 - 3e-8)).abs() < 1e-12);
        assert!((e.infer(&hc).unwrap().std_error.unwrap() - 0.5_f64.sqrt()).abs() < 1e-12);
        assert!(matches!(
            e.infer(&cr),
            Err(SoError::InsufficientObservations { .. })
        ));
        assert!(matches!(
            e.explain(&cr),
            Err(SoError::InsufficientObservations { .. })
        ));
    }

    // 4. Tiny nonzero link `e = 2^-36` is caught by unit-column rank-drop check while `e = 0` passes.
    let y_wl = [1.0, 3.0, 3.0, 5.0, 0.0, 2.0_f64.powi(37)];
    let x_zero = Mat::from_fn(6, 2, |i, j| {
        [[1.0, 0.0], [0.0, 1.0]][usize::from(i >= 4)][j]
    });
    let e_zero = OlsModel::estimate(&paired_rows(6), x_zero.as_ref(), &y_wl, 0).unwrap();
    assert!((e_zero.value() - 3.0).abs() < 1e-12);
    assert!((e_zero.infer(&hc).unwrap().std_error.unwrap() - 0.5_f64.sqrt()).abs() < 1e-12);
    assert!((e_zero.infer(&cr).unwrap().std_error.unwrap() - 0.5_f64.sqrt()).abs() < 1e-12);

    let x_tiny = Mat::from_fn(6, 2, |i, j| {
        [[1.0, 2.0_f64.powi(-36)], [0.0, 1.0]][usize::from(i >= 4)][j]
    });
    let e_tiny = OlsModel::estimate(&paired_rows(6), x_tiny.as_ref(), &y_wl, 0).unwrap();
    assert!((e_tiny.value() - 2.0).abs() < 1e-12);
    assert!((e_tiny.infer(&hc).unwrap().std_error.unwrap() - 1.0).abs() < 1e-12);
    assert!(matches!(
        e_tiny.infer(&cr),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        e_tiny.explain(&cr),
        Err(SoError::NumericalInstability(_))
    ));
}

#[test]
fn round4_binary_ols_cr0_invariance_under_within_cluster_row_swap() {
    use so_infer::{InferenceRequest, InferenceStatus, InferenceVcov, Sample};

    let hc = InferenceRequest::new(InferenceVcov::Hc0);
    let cr = InferenceRequest::new(InferenceVcov::Cr0);
    let h_bump = 2.0_f64.powi(-16);

    for n in [4usize, 64usize] {
        let g = (n / 2) as f64;
        let expected_hc_se = ((g * g - 1.0) / (6.0 * g)).sqrt();
        let expected_bump_cr_se = h_bump * ((g - 1.0) / (g * g * g)).sqrt();

        let ids: Vec<i64> = (0..n as i64).collect();
        let groups: Vec<i64> = ids.iter().map(|i| i / 2).collect();
        let sample = Sample::new(&ids, Some(&groups)).unwrap();

        for bump in [0.0_f64, h_bump] {
            for reverse in [false, true] {
                let mut order = Vec::with_capacity(n);
                let mut t = Vec::with_capacity(n);
                let mut y = Vec::with_capacity(n);
                for pair in 0..(n / 2) {
                    let base = (pair + 1) as f64;
                    let extra = if pair + 1 == n / 2 { bump } else { 0.0 };
                    let ctrl = ((2 * pair) as i64, 0.0, base);
                    let trt = ((2 * pair + 1) as i64, 1.0, base + 2.0 + extra);
                    let pair_rows = if reverse { [trt, ctrl] } else { [ctrl, trt] };
                    for (id, ti, yi) in pair_rows {
                        order.push(id);
                        t.push(ti);
                        y.push(yi);
                    }
                }
                let rows = sample.select(&order).unwrap();
                let x_std = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { t[i] });
                let x_swap = Mat::from_fn(n, 2, |i, j| if j == 1 { 1.0 } else { t[i] });
                let tbl = Table::from_columns([
                    ("y", OwnedColumn::F64(y.clone())),
                    ("t", OwnedColumn::F64(t.clone())),
                ])
                .unwrap();

                let slope_std = OlsModel::estimate(&rows, x_std.as_ref(), &y, 1).unwrap();
                let slope_swap = OlsModel::estimate(&rows, x_swap.as_ref(), &y, 0).unwrap();
                let slope_form =
                    OlsModel::estimate_formula(&rows, &tbl.as_view(), "y ~ t", "t").unwrap();
                let intercept_std = OlsModel::estimate(&rows, x_std.as_ref(), &y, 0).unwrap();
                let intercept_swap = OlsModel::estimate(&rows, x_swap.as_ref(), &y, 1).unwrap();

                for est in [&slope_std, &slope_swap, &slope_form] {
                    assert!((est.value() - (2.0 + bump / g)).abs() < 1e-12);
                    if bump == 0.0 {
                        let h = est.infer(&hc).unwrap();
                        assert_eq!(h.status, InferenceStatus::Ok);
                        assert!((h.std_error.unwrap() - expected_hc_se).abs() < 1e-12);
                        let c = est.infer(&cr).unwrap();
                        assert_eq!(c.status, InferenceStatus::Degenerate);
                        assert_eq!(c.std_error, Some(0.0));
                        assert!(c.statistic.is_none() && c.conf_int.is_none());
                    } else {
                        let c = est.infer(&cr).unwrap();
                        assert_eq!(c.status, InferenceStatus::Ok);
                        assert!((c.std_error.unwrap() - expected_bump_cr_se).abs() < 1e-12);
                    }
                }

                // Intercept target equals exact control arm mean `(g + 1) / 2` with identical
                // HC0 and CR0 SE regardless of column order or within-cluster row order.
                for est in [&intercept_std, &intercept_swap] {
                    assert!((est.value() - (g + 1.0) / 2.0).abs() < 1e-12);
                    let expected_int_se = ((g * g - 1.0) / (12.0 * g)).sqrt();
                    assert!(
                        (est.infer(&hc).unwrap().std_error.unwrap() - expected_int_se).abs()
                            < 1e-12
                    );
                    assert!(
                        (est.infer(&cr).unwrap().std_error.unwrap() - expected_int_se).abs()
                            < 1e-12
                    );
                }
            }
        }
    }

    // Singular binary design (all-control or all-treated) fails with SingularMatrix.
    let s4 = Sample::new(&[0, 1, 2, 3], Some(&[0, 0, 1, 1])).unwrap();
    let x_all_zero = Mat::from_fn(4, 2, |_, j| if j == 0 { 1.0 } else { 0.0 });
    let x_all_one = Mat::from_fn(4, 2, |_, _| 1.0);
    assert!(matches!(
        OlsModel::estimate(&s4.rows(), x_all_zero.as_ref(), &[1.0, 2.0, 3.0, 4.0], 1),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        OlsModel::estimate(&s4.rows(), x_all_one.as_ref(), &[1.0, 2.0, 3.0, 4.0], 1),
        Err(SoError::SingularMatrix(_))
    ));
}

#[test]
fn autoinference_solver_counts_prove_zero_refits_on_infer_and_explain() {
    use crate::linear::{OlsSolverCounts, ols_solver_counts, reset_ols_solver_counts};
    use so_infer::{Estimate, InferenceRequest, InferenceStatus, InferenceVcov, Sample};

    let n = 40usize;
    let mut rng = SoRng::seed(4242);
    let ids: Vec<i64> = (0..n).map(|i| i as i64 + 1).collect();
    let clusters: Vec<i64> = (0..n).map(|i| (i / 4) as i64).collect();
    let x = Mat::from_fn(n, 4, |i, j| match j {
        0 => 1.0,
        1 => {
            if i % 2 == 0 {
                0.0
            } else {
                1.0
            }
        }
        _ => rng.standard_normal(),
    });
    let y1: Vec<f64> = (0..n)
        .map(|i| 2.0 + 1.5 * x[(i, 1)] + 0.4 * x[(i, 2)] + rng.standard_normal())
        .collect();
    let y2: Vec<f64> = (0..n)
        .map(|i| y1[i] + 3.0 + 0.8 * x[(i, 1)] + 0.3 * rng.standard_normal())
        .collect();

    let sample = Sample::new(&ids, Some(&clusters)).unwrap();
    let rows = sample.rows();

    reset_ols_solver_counts();
    let a = OlsModel::estimate(&rows, x.as_ref(), &y1, 1).unwrap();
    let b = OlsModel::estimate(&rows, x.as_ref(), &y2, 1).unwrap();
    let m_vals: Vec<f64> = (0..n).map(|i| 4.0 + 0.2 * (i as f64 / n as f64)).collect();
    let m_mean = m_vals.iter().sum::<f64>() / (n as f64);
    let m_signed: Vec<f64> = m_vals.iter().map(|&v| (v - m_mean) / (n as f64)).collect();
    let m = Estimate::from_contributions(&rows, m_mean, &m_signed, "m").unwrap();

    let after_extract = ols_solver_counts();
    assert_eq!(
        after_extract,
        OlsSolverCounts {
            scalar_solves: 2,
            stage_fits: 0,
            full_fits: 0,
            cholesky_attempts: 2,
            qr_fallbacks: 0,
        }
    );

    let lift = b.try_sub(&a).unwrap().try_div(&m).unwrap();
    drop((a, b, m, x, y1, y2, rows, sample));

    // Repeated inference and explanation across designs, alpha, and null trigger ZERO refits.
    let hc0 = lift
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    let cr0 = lift
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    let cr0_alt = lift
        .infer(
            &InferenceRequest::new(InferenceVcov::Cr0)
                .with_alpha(0.01)
                .with_null(0.05),
        )
        .unwrap();
    let _exp_hc0 = lift
        .explain(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    let _exp_cr0 = lift
        .explain(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    assert_eq!(hc0.status, InferenceStatus::Ok);
    assert_eq!(cr0.status, InferenceStatus::Ok);
    assert_eq!(cr0_alt.status, InferenceStatus::Ok);
    assert_eq!(ols_solver_counts(), after_extract);

    // Positive control: an extra OLS estimate must increment solver counters immediately.
    let s2 = Sample::new(&ids[..20], None).unwrap();
    let x_pos = Mat::from_fn(20, 3, |i, j| match j {
        0 => 1.0,
        1 => i as f64,
        _ => ((i * i) % 7) as f64,
    });
    let y_pos: Vec<f64> = (0..20).map(|i| 1.0 + 0.5 * (i as f64)).collect();
    let _extra = OlsModel::estimate(&s2.rows(), x_pos.as_ref(), &y_pos, 1).unwrap();
    assert_eq!(
        ols_solver_counts(),
        OlsSolverCounts {
            scalar_solves: 3,
            stage_fits: 0,
            full_fits: 0,
            cholesky_attempts: 3,
            qr_fallbacks: 0,
        }
    );

    // Solver entry vs decomposition fallback: near-collinear design enters QR fallback once.
    let x_near = Mat::from_fn(20, 3, |i, j| match j {
        0 => 1.0,
        1 => (i as f64) - 9.5,
        _ => ((i as f64) - 9.5) + 1e-10 * ((i % 3) as f64 - 1.0),
    });
    let _qr_leaf = OlsModel::estimate(&s2.rows(), x_near.as_ref(), &y_pos, 1).unwrap();
    let final_counts = ols_solver_counts();
    assert_eq!(final_counts.scalar_solves, 4);
    assert_eq!(final_counts.full_fits, 0);
    assert_eq!(final_counts.qr_fallbacks, 1);

    // Positive control for full-model counter: `OlsModel::fit` increments `full_fits` without
    // bumping `scalar_solves`.
    let _full = OlsModel::fit(x_pos.as_ref(), &y_pos, None).unwrap();
    let after_full = ols_solver_counts();
    assert_eq!(after_full.scalar_solves, 4);
    assert_eq!(after_full.full_fits, 1);
}

#[test]
fn phase2a_eight_row_residual_mean_exact_solver_counts_and_direction_cr0() {
    use crate::linear::{OlsSolverCounts, ols_solver_counts, reset_ols_solver_counts};
    use so_infer::{Estimate, InferenceRequest, InferenceStatus, InferenceVcov, Sample};
    use so_linalg::mean_estimate_parts;

    // Helper using only `GeneratedColumn::pullback` (keeps `so-reg` independent of `so-stats`).
    fn eval_residual_mean(
        pred: &so_infer::GeneratedColumn,
        y_eval: &[f64],
    ) -> so_core::SoResult<Estimate> {
        let m = pred.len();
        let residuals: Vec<f64> = y_eval
            .iter()
            .zip(pred.values().iter())
            .map(|(&yi, &pi)| yi - pi)
            .collect();
        let parts = mean_estimate_parts(&residuals)?;
        let local = Estimate::from_contributions_two_part(
            pred.rows(),
            parts.mean,
            parts.mean_lo,
            parts.err_bound,
            &parts.contributions,
            "eval:residual_mean",
        )?;
        let adjoint = vec![-1.0 / (m as f64); m];
        let upstream = pred.pullback(&adjoint)?;
        local.try_add_upstream(&upstream)
    }

    let ids = [41, 9, 70, 18, 23, 88, 4, 55];
    let site = [8, 8, 2, 2, 7, 7, 3, 3];
    let t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let y = [4.0, 5.0, 8.0, 9.0, 6.0, 10.0, 10.0, 12.0];

    let sample = Sample::new(&ids, Some(&site)).unwrap();
    let all_rows = sample.rows();
    let x_full = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { t[i] });

    reset_ols_solver_counts();
    let stage1 = OlsModel::fit_stage(&all_rows, x_full.as_ref(), &y, "stage1:y~1+t").unwrap();
    let after_stage1 = ols_solver_counts();
    assert_eq!(
        after_stage1,
        OlsSolverCounts {
            scalar_solves: 0,
            stage_fits: 1,
            full_fits: 0,
            cholesky_attempts: 0,
            qr_fallbacks: 0,
        }
    );

    // 1. Full sample (same units, same weights): exact 0 & Degenerate without threshold.
    let pred_full = stage1.predict(&all_rows, x_full.as_ref()).unwrap();
    let q_full = eval_residual_mean(&pred_full, &y).unwrap();
    assert_eq!(q_full.value(), 0.0);
    assert_eq!(q_full.support_len(), 8);
    assert_eq!(q_full.leaves().len(), 2);
    for vcov in [InferenceVcov::Hc0, InferenceVcov::Cr0] {
        let out = q_full.infer(&InferenceRequest::new(vcov)).unwrap();
        assert_eq!(out.status, InferenceStatus::Degenerate);
        assert_eq!(out.std_error, Some(0.0));
        let exp = q_full.explain(&InferenceRequest::new(vcov)).unwrap();
        assert_eq!(exp.leaves.len(), 2);
        assert_eq!(exp.union_support_len, 8);
    }

    // 2. Subset `[18, 9, 70, 41]` (root indices [3, 1, 2, 0]): q = -3/2, HC0=23/32, CR0=43/32.
    let sub_idx = [3usize, 1, 2, 0];
    let sub_ids: Vec<i64> = sub_idx.iter().map(|&i| ids[i]).collect();
    let sub_rows = sample.select(&sub_ids).unwrap();
    let x_sub = Mat::from_fn(4, 2, |r, c| if c == 0 { 1.0 } else { t[sub_idx[r]] });
    let y_sub: Vec<f64> = sub_idx.iter().map(|&i| y[i]).collect();

    let pred_sub = stage1.predict(&sub_rows, x_sub.as_ref()).unwrap();
    let q_sub = eval_residual_mean(&pred_sub, &y_sub).unwrap();
    assert!((q_sub.value() - (-1.5)).abs() <= 1e-12);

    let hc0_sub = q_sub
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    let cr0_sub = q_sub
        .infer(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();
    assert!((hc0_sub.std_error.unwrap().powi(2) - 23.0 / 32.0).abs() <= 1e-12);
    assert!((cr0_sub.std_error.unwrap().powi(2) - 43.0 / 32.0).abs() <= 1e-12);
    let _exp_sub = q_sub
        .explain(&InferenceRequest::new(InferenceVcov::Cr0))
        .unwrap();

    // Zero additional fits across predictions, evaluations, design switches, and explain!
    assert_eq!(ols_solver_counts(), after_stage1);

    // Positive control: a second stage fit increments `stage_fits` immediately.
    let _stage1_refit =
        OlsModel::fit_stage(&all_rows, x_full.as_ref(), &y, "stage1:refit").unwrap();
    assert_eq!(ols_solver_counts().stage_fits, 2);

    // Cholesky vs QR fallback counting on general continuous designs (p = 3).
    let mut rng = SoRng::seed(9001);
    let n_gen = 24usize;
    let gen_ids: Vec<i64> = (1..=n_gen as i64).collect();
    let gen_clusters: Vec<i64> = (0..n_gen).map(|i| (i / 4) as i64).collect();
    let gen_sample = Sample::new(&gen_ids, Some(&gen_clusters)).unwrap();
    let x_well = Mat::from_fn(n_gen, 3, |i, j| match j {
        0 => 1.0,
        1 => (i as f64) * 0.1 - 1.2,
        _ => rng.standard_normal(),
    });
    let y_gen: Vec<f64> = (0..n_gen)
        .map(|i| 1.0 + 0.5 * x_well[(i, 1)] - 0.3 * x_well[(i, 2)] + rng.standard_normal())
        .collect();
    reset_ols_solver_counts();
    let stage_chol =
        OlsModel::fit_stage(&gen_sample.rows(), x_well.as_ref(), &y_gen, "chol_stage").unwrap();
    assert_eq!(
        ols_solver_counts(),
        OlsSolverCounts {
            scalar_solves: 0,
            stage_fits: 1,
            full_fits: 0,
            cholesky_attempts: 1,
            qr_fallbacks: 0,
        }
    );
    let _p_gen = stage_chol
        .predict(&gen_sample.rows(), x_well.as_ref())
        .unwrap();
    assert_eq!(ols_solver_counts().stage_fits, 1);

    // Near-collinear design enters QR fallback once.
    let x_near = Mat::from_fn(n_gen, 3, |i, j| match j {
        0 => 1.0,
        1 => (i as f64) - 11.5,
        _ => ((i as f64) - 11.5) + 1e-10 * ((i % 3) as f64 - 1.0),
    });
    let _stage_qr =
        OlsModel::fit_stage(&gen_sample.rows(), x_near.as_ref(), &y_gen, "qr_stage").unwrap();
    let qr_counts = ols_solver_counts();
    assert_eq!(qr_counts.stage_fits, 2);
    assert_eq!(qr_counts.qr_fallbacks, 1);

    // Direction-wise CR0 estimability on Stage 1: cluster-0 dummy `d0` is restricted ONLY when
    // the queried evaluation direction touches `d0`, leaving HC0 valid in both cases.
    let s10 = Sample::new(
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        Some(&[0, 0, 1, 1, 2, 2, 3, 3, 4, 4]),
    )
    .unwrap();
    let r10 = s10.rows();
    let t10 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let d0 = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let y10 = [2.0, 4.0, 1.0, 5.0, 3.0, 5.0, 6.0, 8.0, 7.0, 11.0];
    let x10 = Mat::from_fn(10, 3, |i, j| match j {
        0 => 1.0,
        1 => t10[i],
        _ => d0[i],
    });
    let st_d0 = OlsModel::fit_stage(&r10, x10.as_ref(), &y10, "stage1:with_d0").unwrap();
    // Eval on rows 2..10 where `d0 == 0` -> xbar_E has 0 on column 2 -> CR0 estimable!
    let eval_no_d0 = s10.select(&[3, 4, 5, 6, 7, 8, 9, 10]).unwrap();
    let x_eval_no_d0 = Mat::from_fn(8, 3, |i, j| x10[(i + 2, j)]);
    let pred_ok = st_d0.predict(&eval_no_d0, x_eval_no_d0.as_ref()).unwrap();
    let q_ok = eval_residual_mean(&pred_ok, &y10[2..]).unwrap();
    assert_eq!(
        q_ok.infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap()
            .status,
        InferenceStatus::Ok
    );
    // Eval on rows [1, 2, 3, 4] (clusters 0 & 1) where `d0` mean = 0.5 != 0 -> CR0 restricted!
    let eval_has_d0 = s10.select(&[1, 2, 3, 4]).unwrap();
    let x_eval_has_d0 = Mat::from_fn(4, 3, |i, j| x10[(i, j)]);
    let pred_bad = st_d0.predict(&eval_has_d0, x_eval_has_d0.as_ref()).unwrap();
    let q_bad = eval_residual_mean(&pred_bad, &y10[..4]).unwrap();
    assert_eq!(
        q_bad
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .status,
        InferenceStatus::Ok
    );
    assert!(matches!(
        q_bad.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));
}

#[test]
fn phase2b_three_branch_exact_three_fit_reuse_and_qr_fallback_counters() {
    use crate::linear::{OlsSolverCounts, ols_solver_counts, reset_ols_solver_counts};
    use crate::stage::DesignColumn;
    use so_infer::{Estimate, InferenceRequest, InferenceStatus, InferenceVcov, Sample};
    use so_linalg::mean_estimate_parts;

    const UNITS_CSV: &str = include_str!("../tests/fixtures/phase2b_units.csv");
    const TARGETS_CSV: &str = include_str!("../tests/fixtures/phase2b_targets.csv");

    struct UnitRow {
        unit: i64,
        cluster: i64,
        x1: f64,
        x2: f64,
        d: f64,
        z: f64,
        y: f64,
        fit_order: i32,
        a_order: i32,
        b_order: i32,
        m_order: i32,
    }

    let mut rows_data = Vec::with_capacity(96);
    for line in UNITS_CSV.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        assert_eq!(cols.len(), 16);
        // Strictly ignore `c_*` columns (cols[11..16]) during model execution.
        rows_data.push(UnitRow {
            unit: cols[0].parse().unwrap(),
            cluster: cols[1].parse().unwrap(),
            x1: cols[2].parse().unwrap(),
            x2: cols[3].parse().unwrap(),
            d: cols[4].parse().unwrap(),
            z: cols[5].parse().unwrap(),
            y: cols[6].parse().unwrap(),
            fit_order: cols[7].parse().unwrap(),
            a_order: cols[8].parse().unwrap(),
            b_order: cols[9].parse().unwrap(),
            m_order: cols[10].parse().unwrap(),
        });
    }
    assert_eq!(rows_data.len(), 96);

    let ordered_indices = |sel: fn(&UnitRow) -> i32| -> Vec<usize> {
        let mut pairs: Vec<(i32, usize)> = rows_data
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                let ord = sel(r);
                (ord >= 0).then_some((ord, i))
            })
            .collect();
        pairs.sort_by_key(|&(ord, _)| ord);
        pairs.into_iter().map(|(_, i)| i).collect()
    };

    let fit_idx = ordered_indices(|r| r.fit_order);
    let a_idx = ordered_indices(|r| r.a_order);
    let b_idx = ordered_indices(|r| r.b_order);
    let m_idx = ordered_indices(|r| r.m_order);

    let unit_ids: Vec<i64> = rows_data.iter().map(|r| r.unit).collect();
    let clusters: Vec<i64> = rows_data.iter().map(|r| r.cluster).collect();
    let sample = Sample::new(&unit_ids, Some(&clusters)).unwrap();

    let sel_rows = |idx: &[usize]| {
        let ids: Vec<i64> = idx.iter().map(|&i| rows_data[i].unit).collect();
        sample.select(&ids).unwrap()
    };
    let build_x = |idx: &[usize]| {
        Mat::from_fn(idx.len(), 3, |r, c| match c {
            0 => 1.0,
            1 => rows_data[idx[r]].x1,
            _ => rows_data[idx[r]].x2,
        })
    };

    let fit_rows = sel_rows(&fit_idx);
    let a_rows = sel_rows(&a_idx);
    let b_rows = sel_rows(&b_idx);
    let m_rows = sel_rows(&m_idx);

    let x_fit = build_x(&fit_idx);
    let d_fit: Vec<f64> = fit_idx.iter().map(|&i| rows_data[i].d).collect();
    let x_a = build_x(&a_idx);
    let z_a: Vec<f64> = a_idx.iter().map(|&i| rows_data[i].z).collect();
    let y_a: Vec<f64> = a_idx.iter().map(|&i| rows_data[i].y).collect();
    let x_b = build_x(&b_idx);
    let z_b: Vec<f64> = b_idx.iter().map(|&i| rows_data[i].z).collect();
    let y_b: Vec<f64> = b_idx.iter().map(|&i| rows_data[i].y).collect();
    let x_m = build_x(&m_idx);
    let ones_a = vec![1.0; a_idx.len()];
    let ones_b = vec![1.0; b_idx.len()];

    // Measure solver counts across the entire 2B 3-branch pipeline.
    reset_ols_solver_counts();
    let stage1 = OlsModel::fit_stage(&fit_rows, x_fit.as_ref(), &d_fit, "stage1:d~X").unwrap();
    assert_eq!(
        ols_solver_counts(),
        OlsSolverCounts {
            scalar_solves: 0,
            stage_fits: 1,
            full_fits: 0,
            cholesky_attempts: 1,
            qr_fallbacks: 0,
        }
    );

    let p_a = stage1.predict(&a_rows, x_a.as_ref()).unwrap();
    let p_b = stage1.predict(&b_rows, x_b.as_ref()).unwrap();
    let p_m = stage1.predict(&m_rows, x_m.as_ref()).unwrap();
    assert_eq!(ols_solver_counts().stage_fits, 1);
    assert_eq!(ols_solver_counts().scalar_solves, 0);

    let a = OlsModel::estimate_columns(
        &a_rows,
        &[
            DesignColumn::Fixed(&ones_a),
            DesignColumn::Generated(&p_a),
            DesignColumn::Fixed(&z_a),
        ],
        &y_a,
        1,
        "ols[p]:a",
    )
    .unwrap();
    let b = OlsModel::estimate_columns(
        &b_rows,
        &[
            DesignColumn::Fixed(&ones_b),
            DesignColumn::Generated(&p_b),
            DesignColumn::Fixed(&z_b),
        ],
        &y_b,
        1,
        "ols[p]:b",
    )
    .unwrap();

    // Mean branch via public `GeneratedColumn::pullback` (keeps `so-reg` independent of `so-stats`).
    let m_parts = mean_estimate_parts(p_m.values()).unwrap();
    let m_local = Estimate::from_contributions_two_part(
        p_m.rows(),
        m_parts.mean,
        m_parts.mean_lo,
        m_parts.err_bound,
        &m_parts.contributions,
        "mean:p",
    )
    .unwrap();
    let m_up = p_m
        .pullback(&vec![1.0 / (p_m.len() as f64); p_m.len()])
        .unwrap();
    let m = m_local.try_add_upstream(&m_up).unwrap();

    // Exact 3 fits total: 1 upstream stage + 2 downstream OLS (0 QR fallbacks, 0 full fits).
    let after_three_fits = ols_solver_counts();
    assert_eq!(
        after_three_fits,
        OlsSolverCounts {
            scalar_solves: 2,
            stage_fits: 1,
            full_fits: 0,
            cholesky_attempts: 3,
            qr_fallbacks: 0,
        }
    );

    let delta = b.try_sub(&a).unwrap();
    let lift = delta.try_div(&m).unwrap();
    let weak = m.try_sub_const(3.0).unwrap();
    let fragile = delta.try_div(&weak).unwrap();
    let cancel = fragile.try_sub(&fragile).unwrap();

    // Drop Stage 1, predictions, inputs, and sample; infer, recompose, and explain add 0 fits!
    drop((
        stage1, p_a, p_b, p_m, fit_rows, a_rows, b_rows, m_rows, sample,
    ));

    let targets: Vec<(&str, &Estimate)> = vec![
        ("a", &a),
        ("b", &b),
        ("m", &m),
        ("delta", &delta),
        ("lift", &lift),
    ];
    for (line, &(name, est)) in TARGETS_CSV.lines().skip(1).zip(targets.iter()) {
        let cols: Vec<&str> = line.split(',').collect();
        assert_eq!(cols[0], name);
        let exp_pt: f64 = cols[1].parse().unwrap();
        let exp_hc0: f64 = cols[2].parse().unwrap();
        let exp_cr0: f64 = cols[3].parse().unwrap();
        let hc0 = est
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap();
        let cr0 = est
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap();
        let _exp = est
            .explain(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap();
        assert_eq!(hc0.status, InferenceStatus::Ok);
        assert_eq!(cr0.status, InferenceStatus::Ok);
        assert!((hc0.estimate - exp_pt).abs() <= 1e-10 * exp_pt.abs().max(1e-2));
        assert!((hc0.std_error.unwrap() - exp_hc0).abs() <= 1e-10 * exp_hc0);
        assert!((cr0.std_error.unwrap() - exp_cr0).abs() <= 1e-10 * exp_cr0);
    }

    for vcov in [InferenceVcov::Hc0, InferenceVcov::Cr0] {
        let out = cancel.infer(&InferenceRequest::new(vcov)).unwrap();
        assert_eq!(out.status, InferenceStatus::UnstableDenominator);
        let exp = cancel.explain(&InferenceRequest::new(vcov)).unwrap();
        assert_eq!(exp.leaves.len(), 4);
    }

    // Recompose `lift` and query again: ZERO additional fits.
    let _recomp = b.try_sub(&a).unwrap().try_div(&m).unwrap();
    assert_eq!(ols_solver_counts(), after_three_fits);

    // Positive controls: active Stage-1 refit, active Stage-2 refit, and QR fallback increment counters.
    let s_pos = Sample::new(&unit_ids, Some(&clusters)).unwrap();
    let fit_rows_pos = {
        let ids: Vec<i64> = fit_idx.iter().map(|&i| rows_data[i].unit).collect();
        s_pos.select(&ids).unwrap()
    };
    let a_rows_pos = {
        let ids: Vec<i64> = a_idx.iter().map(|&i| rows_data[i].unit).collect();
        s_pos.select(&ids).unwrap()
    };
    let st_refit = OlsModel::fit_stage(&fit_rows_pos, x_fit.as_ref(), &d_fit, "refit").unwrap();
    assert_eq!(ols_solver_counts().stage_fits, 2);
    assert_eq!(ols_solver_counts().cholesky_attempts, 4);

    let p_a_pos = st_refit.predict(&a_rows_pos, x_a.as_ref()).unwrap();
    let _a_refit = OlsModel::estimate_columns(
        &a_rows_pos,
        &[
            DesignColumn::Fixed(&ones_a),
            DesignColumn::Generated(&p_a_pos),
            DesignColumn::Fixed(&z_a),
        ],
        &y_a,
        1,
        "a_refit",
    )
    .unwrap();
    assert_eq!(ols_solver_counts().scalar_solves, 3);
    assert_eq!(ols_solver_counts().cholesky_attempts, 5);

    // Near-collinear downstream design triggers QR fallback once (uses `solve_xtx_inv_bilinear`).
    let z_near: Vec<f64> = p_a_pos
        .values()
        .iter()
        .enumerate()
        .map(|(i, &pi)| pi + 1e-10 * ((i % 3) as f64 - 1.0))
        .collect();
    let a_qr = OlsModel::estimate_columns(
        &a_rows_pos,
        &[
            DesignColumn::Fixed(&ones_a),
            DesignColumn::Generated(&p_a_pos),
            DesignColumn::Fixed(&z_near),
        ],
        &y_a,
        1,
        "a_qr_fallback",
    )
    .unwrap();
    assert_eq!(ols_solver_counts().scalar_solves, 4);
    assert_eq!(ols_solver_counts().qr_fallbacks, 1);
    let a_qr_hc0 = a_qr
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    assert_eq!(a_qr_hc0.status, InferenceStatus::Ok);

    // Stage-1 shift invariance on near-collinear QR fallback: shifting `d_fit` by +10.0
    // activates `exact_shift` and produces sub-ULP `values_lo` with `eta_1 ~ 6.3e-6 <= 1e-3`;
    // Stage-2 estimation and HC0 inference must succeed and match unshifted `a_qr`.
    let d_fit_shifted: Vec<f64> = d_fit.iter().map(|&v| v + 10.0).collect();
    let st_shifted = OlsModel::fit_stage(
        &fit_rows_pos,
        x_fit.as_ref(),
        &d_fit_shifted,
        "refit_shifted",
    )
    .unwrap();
    let p_a_shifted = st_shifted.predict(&a_rows_pos, x_a.as_ref()).unwrap();
    assert!(p_a_shifted.values_lo().is_some());
    let z_near_shifted: Vec<f64> = p_a_shifted
        .values()
        .iter()
        .enumerate()
        .map(|(i, &pi)| pi + 1e-10 * ((i % 3) as f64 - 1.0))
        .collect();
    let a_qr_shifted = OlsModel::estimate_columns(
        &a_rows_pos,
        &[
            DesignColumn::Fixed(&ones_a),
            DesignColumn::Generated(&p_a_shifted),
            DesignColumn::Fixed(&z_near_shifted),
        ],
        &y_a,
        1,
        "a_qr_shifted",
    )
    .unwrap();
    let a_qr_shifted_hc0 = a_qr_shifted
        .infer(&InferenceRequest::new(InferenceVcov::Hc0))
        .unwrap();
    assert_eq!(a_qr_shifted_hc0.status, InferenceStatus::Ok);
    let rel_pt =
        (a_qr_shifted_hc0.estimate - a_qr_hc0.estimate).abs() / a_qr_hc0.estimate.abs().max(1.0);
    let rel_se = (a_qr_shifted_hc0.std_error.unwrap() - a_qr_hc0.std_error.unwrap()).abs()
        / a_qr_hc0.std_error.unwrap();
    assert!(
        rel_pt < 1e-4 && rel_se < 1e-4,
        "Stage-1 shift invariance mismatch on near-collinear QR fallback: rel_pt={rel_pt:.3e}, rel_se={rel_se:.3e}"
    );
}

#[test]
fn stage_cr0_contrast_reparameterization_invariance_and_subspace_closure() {
    use so_infer::{InferenceRequest, InferenceStatus, InferenceVcov, Sample};

    let ids: [i64; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let clusters: [i64; 10] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4];
    let t: [f64; 10] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let d0: [f64; 10] = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let not_d0: [f64; 10] = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let y: [f64; 10] = [3.1, 4.9, 1.2, 2.8, 2.0, 3.6, 5.4, 7.1, 6.2, 8.3];

    let sample = Sample::new(&ids, Some(&clusters)).unwrap();
    let full = sample.rows();
    let eval_out = sample.select(&ids[2..]).unwrap();
    let eval_c0 = sample.select(&ids[..2]).unwrap();

    // 1. Invertible reparameterization `1 + t + d0` vs `1 + t + (1 - d0)`:
    //    both models span the identical column space and yield identical predictions and
    //    CR0-estimable contrasts outside cluster 0 (`rows 2..10`).
    let x_a = Mat::from_fn(10, 3, |i, j| match j {
        0 => 1.0,
        1 => t[i],
        _ => d0[i],
    });
    let x_b = Mat::from_fn(10, 3, |i, j| match j {
        0 => 1.0,
        1 => t[i],
        _ => not_d0[i],
    });
    let stage_a = OlsModel::fit_stage(&full, x_a.as_ref(), &y, "stage_d0").unwrap();
    let stage_b = OlsModel::fit_stage(&full, x_b.as_ref(), &y, "stage_not_d0").unwrap();

    let x_a_out = Mat::from_fn(8, 3, |r, c| x_a[(r + 2, c)]);
    let x_b_out = Mat::from_fn(8, 3, |r, c| x_b[(r + 2, c)]);
    let pred_a_out = stage_a.predict(&eval_out, x_a_out.as_ref()).unwrap();
    let pred_b_out = stage_b.predict(&eval_out, x_b_out.as_ref()).unwrap();
    let adj = [-0.125_f64; 8];
    let up_a = pred_a_out.pullback(&adj).unwrap();
    let up_b = pred_b_out.pullback(&adj).unwrap();
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);
    let out_a = up_a.infer(&cr0).unwrap();
    let out_b = up_b.infer(&cr0).unwrap();
    assert_eq!(out_a.status, InferenceStatus::Ok);
    assert_eq!(out_b.status, InferenceStatus::Ok);
    assert!(
        (out_a.std_error.unwrap() - out_b.std_error.unwrap()).abs() <= 1e-13,
        "reparameterized CR0 SE mismatch: {} vs {}",
        out_a.std_error.unwrap(),
        out_b.std_error.unwrap()
    );

    // Contrasts supported inside cluster 0 (`g_B = [1, 0, 0]` on `1 + t + (1 - d0)`) remain
    // structurally non-estimable under CR0 because col 0 == col 2 on X_{-0}.
    let x_b_c0 = Mat::from_fn(2, 3, |r, c| x_b[(r, c)]);
    let pred_b_c0 = stage_b.predict(&eval_c0, x_b_c0.as_ref()).unwrap();
    let up_b_c0 = pred_b_c0.pullback(&[0.5, 0.5]).unwrap();
    assert!(matches!(
        up_b_c0.infer(&cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));

    // 2. Linear subspace closure on 4-column design `[1, t, x1, x2]` where `x1 == x2` outside
    //    cluster 0 and `x2[0] = x1[0] + 1`: e0, e1, e0 + e1, and e2 + e3 are all in row(X_{-0})
    //    and CR0-estimable, while e2 and e2 - e3 depend structurally on cluster 0.
    let x1 = [1.0, -1.0, 1.0, 2.0, -1.0, 1.0, 2.0, -2.0, 0.5, -0.5];
    let mut x2 = x1;
    x2[0] += 1.0;
    let x4 = Mat::from_fn(10, 4, |i, j| match j {
        0 => 1.0,
        1 => t[i],
        2 => x1[i],
        _ => x2[i],
    });
    let stage4 = OlsModel::fit_stage(&full, x4.as_ref(), &y, "stage4").unwrap();
    let eval_2 = sample.select(&ids[..2]).unwrap();
    let eval_contrast = |g: [f64; 4]| {
        let x_e = Mat::from_fn(2, 4, |r, c| if r == 0 { g[c] } else { 0.0 });
        stage4
            .predict(&eval_2, x_e.as_ref())
            .unwrap()
            .pullback(&[1.0, 0.0])
            .unwrap()
    };
    for estimable in [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
    ] {
        let out = eval_contrast(estimable).infer(&cr0).unwrap();
        assert_eq!(out.status, InferenceStatus::Ok, "contrast {estimable:?}");
    }
    for restricted in [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, -1.0]] {
        assert!(
            matches!(
                eval_contrast(restricted).infer(&cr0),
                Err(SoError::InsufficientObservations {
                    required: 2,
                    actual: 1,
                    ..
                })
            ),
            "expected structural CR0 rejection for {restricted:?}"
        );
    }

    // 3. Hidden tiny-link (2^-36) collinear outside one cluster remains rejected (never falsely Ok).
    //    Outside cluster 2 (rows 0..4), col 1 == 2^-36 * col 0; unit-normalizing A_unit rotates
    //    the null vector to O(1) so g = [1, 0] is rejected instead of slipping through at 2^-36.
    let s6 = Sample::new(&[1, 2, 3, 4, 5, 6], Some(&[0, 0, 1, 1, 2, 2])).unwrap();
    let rows6 = s6.rows();
    let x_tiny = Mat::from_fn(6, 2, |i, j| {
        [[1.0, 2.0_f64.powi(-36)], [0.0, 1.0]][usize::from(i >= 4)][j]
    });
    let y_wl = [1.0, 3.0, 3.0, 5.0, 0.0, 2.0_f64.powi(37)];
    let stage_tiny = OlsModel::fit_stage(&rows6, x_tiny.as_ref(), &y_wl, "stage_tiny").unwrap();
    let x_e_tiny = Mat::from_fn(2, 2, |r, c| if r == 0 && c == 0 { 1.0 } else { 0.0 });
    let up_tiny = stage_tiny
        .predict(&s6.select(&[1, 2]).unwrap(), x_e_tiny.as_ref())
        .unwrap()
        .pullback(&[1.0, 0.0])
        .unwrap();
    assert!(matches!(
        up_tiny.infer(&cr0),
        Err(SoError::InsufficientObservations { .. } | SoError::NumericalInstability(_))
    ));
}

#[test]
fn ill_conditioned_qr_cr0_prescreen_rejects_rank_deficient_leave_one_cluster_out() {
    use so_infer::{InferenceRequest, InferenceStatus, InferenceVcov, Sample};
    use so_linalg::ColPivQrSolver;

    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);

    // 1. Exact rank-1 X_{-0} (bit-for-bit identical columns outside singleton cluster 0) whose
    //    Householder QR hat_diag[0] drops below 1 - 1e-6 due to ill-conditioning: find a
    //    deterministic perturbation accepted as full-rank by `ColPivQrSolver` with
    //    `hat_diag[0] < 1 - 1e-6`, then verify BOTH `OlsModel::estimate` and `OlsStage` reject
    //    CR0 while keeping HC0 valid.
    let ids: [i64; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let clusters_sing: [i64; 10] = [0, 1, 1, 2, 2, 3, 3, 4, 4, 4];
    let sample_sing = Sample::new(&ids, Some(&clusters_sing)).unwrap();
    let rows_sing = sample_sing.rows();
    let mut bypassed_x_sing = None;
    for k in 0..120_i32 {
        let eta = 1e-15_f64 * 1.12_f64.powi(k);
        let cand = Mat::from_fn(10, 2, |i, j| {
            let s = 1.0 + 0.13 * (i as f64);
            if j == 1 && i == 0 { s * (1.0 + eta) } else { s }
        });
        if let Ok(qr) = ColPivQrSolver::factor(cand.as_ref(), None)
            && qr.is_full_rank()
            && qr.hat_diag().expect("valid QR leverage")[0] < 1.0 - 1e-6
        {
            bypassed_x_sing = Some(cand);
            break;
        }
    }
    let x_sing = bypassed_x_sing
        .expect("deterministic exact rank-1 X_{-0} bypassing fixed 1-1e-6 QR leverage must exist");
    let y = [1.2, 2.7, 1.9, 3.4, 2.8, 4.1, 3.6, 5.2, 4.7, 6.0];

    let est_sing = OlsModel::estimate(&rows_sing, x_sing.as_ref(), &y, 1).unwrap();
    assert_eq!(est_sing.infer(&hc0).unwrap().status, InferenceStatus::Ok);
    assert!(matches!(
        est_sing.infer(&cr0),
        Err(SoError::InsufficientObservations { .. } | SoError::NumericalInstability(_))
    ));

    let st_sing = OlsModel::fit_stage(&rows_sing, x_sing.as_ref(), &y, "qr_stage_sing").unwrap();
    let x_e2 = Mat::from_fn(2, 2, |r, c| if r == 0 && c == 1 { 1.0 } else { 0.0 });
    let up_sing = st_sing
        .predict(&sample_sing.select(&[1, 2]).unwrap(), x_e2.as_ref())
        .unwrap()
        .pullback(&[1.0, 0.0])
        .unwrap();
    assert_eq!(up_sing.infer(&hc0).unwrap().status, InferenceStatus::Ok);
    assert!(matches!(
        up_sing.infer(&cr0),
        Err(SoError::InsufficientObservations { .. } | SoError::NumericalInstability(_))
    ));

    // 2. Condition-number amplification across l_0 = 0.9999 < 1 - 1e-6 for theta in {1e-10, 3e-13}:
    //    both OlsModel::estimate and OlsStage must reject CR0 while keeping HC0 valid.
    let clusters_pair: [i64; 10] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4];
    let sample_pair = Sample::new(&ids, Some(&clusters_pair)).unwrap();
    let rows_pair = sample_pair.rows();
    let mut q0 = [0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
    let q0_norm = q0.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut q0 {
        *v /= q0_norm;
    }
    let mut u = [0.0, 0.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];
    let u_norm = u.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut u {
        *v /= u_norm;
    }
    let l0 = 0.9999_f64;
    let mut q1 = [0.0_f64; 10];
    q1[0] = l0.sqrt();
    let tail_scale = (1.0 - l0).sqrt();
    for i in 0..10 {
        q1[i] += tail_scale * u[i];
    }

    for theta in [1e-10_f64, 3e-13_f64] {
        let x_amp = Mat::from_fn(10, 2, |i, j| {
            if j == 0 {
                q0[i]
            } else {
                theta.cos() * q0[i] + theta.sin() * q1[i]
            }
        });
        let est_amp = OlsModel::estimate(&rows_pair, x_amp.as_ref(), &y, 1).unwrap();
        assert_eq!(est_amp.infer(&hc0).unwrap().status, InferenceStatus::Ok);
        assert!(
            matches!(
                est_amp.infer(&cr0),
                Err(SoError::InsufficientObservations { .. } | SoError::NumericalInstability(_))
            ),
            "expected CR0 rejection for theta={theta:e}"
        );

        let st_amp = OlsModel::fit_stage(&rows_pair, x_amp.as_ref(), &y, "qr_stage_amp").unwrap();
        let up_amp = st_amp
            .predict(&sample_pair.select(&[1, 2]).unwrap(), x_e2.as_ref())
            .unwrap()
            .pullback(&[1.0, 0.0])
            .unwrap();
        assert_eq!(up_amp.infer(&hc0).unwrap().status, InferenceStatus::Ok);
        assert!(
            matches!(
                up_amp.infer(&cr0),
                Err(SoError::InsufficientObservations { .. } | SoError::NumericalInstability(_))
            ),
            "expected Stage-1 CR0 rejection for theta={theta:e}"
        );
    }

    // 3. Positive control: well-conditioned QR fallback (m=10 < 4*p=12, 5 balanced clusters)
    //    continues to certify CR0 cleanly.
    let x_well_qr = Mat::from_fn(10, 3, |i, j| match j {
        0 => 1.0,
        1 => (i as f64) - 4.5,
        _ => ((i as f64) * 0.7).sin(),
    });
    let est_well = OlsModel::estimate(&rows_pair, x_well_qr.as_ref(), &y, 1).unwrap();
    assert_eq!(est_well.infer(&cr0).unwrap().status, InferenceStatus::Ok);
    let st_well = OlsModel::fit_stage(&rows_pair, x_well_qr.as_ref(), &y, "qr_stage_well").unwrap();
    let x_e3 = Mat::from_fn(2, 3, |r, c| if r == 0 && c == 1 { 1.0 } else { 0.0 });
    let up_well = st_well
        .predict(&sample_pair.select(&[1, 2]).unwrap(), x_e3.as_ref())
        .unwrap()
        .pullback(&[1.0, 0.0])
        .unwrap();
    assert_eq!(up_well.infer(&cr0).unwrap().status, InferenceStatus::Ok);
}

#[test]
fn fit_stage_formula_error_reports_correct_caller_name() {
    use so_infer::Sample;

    let sample = Sample::new(&[1, 2, 3, 4, 5, 6], None).unwrap();
    let table = Table::from_columns(vec![
        (
            "y".to_owned(),
            OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ),
        (
            "x1".to_owned(),
            OwnedColumn::F64(vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        ),
        (
            "x2".to_owned(),
            OwnedColumn::F64(vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0]),
        ),
    ])
    .unwrap();
    let err = OlsModel::fit_stage_formula(&sample.rows(), &table.as_view(), "y ~ x1:x2")
        .expect_err("interaction term must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("OlsModel::fit_stage_formula"),
        "expected fit_stage_formula caller in error: {msg}"
    );
    assert!(
        !msg.contains("OlsModel::estimate_formula"),
        "unexpected estimate_formula caller in error: {msg}"
    );
}

#[test]
fn phase2c_logit_stage_solver_counts_separation_outlier_convergence_and_cr0() {
    use crate::stage::{
        LogitSolverCounts, fit_logit_stage_with_max_iter, logit_solver_counts,
        reset_logit_solver_counts,
    };
    use so_infer::{Estimate, InferenceRequest, InferenceStatus, InferenceVcov, Sample};
    use so_linalg::mean_estimate_parts;

    // Helper using only `GeneratedColumn::pullback` (keeps `so-reg` independent of `so-stats`).
    fn eval_mean_generated(pred: &so_infer::GeneratedColumn) -> so_core::SoResult<Estimate> {
        let m = pred.len();
        let parts = mean_estimate_parts(pred.values())?;
        let local = Estimate::from_contributions_two_part(
            pred.rows(),
            parts.mean,
            parts.mean_lo,
            parts.err_bound,
            &parts.contributions,
            format!("mean:{}", pred.label()),
        )?;
        let adjoint = vec![1.0 / (m as f64); m];
        let upstream = pred.pullback(&adjoint)?;
        local.try_add_upstream(&upstream)
    }

    // 1. Exact-dyadic 48-unit / 8-cluster fixture: verify 1 Stage-1 fit + zero refits across
    //    predictions, counterfactuals, Stage-2 OLS, infer, explain, and recomposition.
    let n = 48usize;
    let ids: Vec<i64> = (0..n).map(|i| 100 + 7 * (i as i64)).collect();
    let clusters: Vec<i64> = (0..n).map(|i| (i / 6) as i64).collect();
    let t: Vec<f64> = (0..n).map(|i| ((i * 5 + (i / 6)) % 2) as f64).collect();
    let x1: Vec<f64> = (0..n)
        .map(|i| (((i * 7 + 3) % 11) as f64 - 5.0) / 4.0)
        .collect();
    let z: Vec<f64> = (0..n)
        .map(|i| (((i * 13 + 1) % 9) as f64 - 4.0) / 4.0)
        .collect();
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            let latent = -0.35 + 1.10 * t[i] + 0.85 * x1[i] - 0.55 * z[i];
            let innov = (((i * 19 + 7) % 13) as f64 - 6.0) / 4.0;
            if latent + innov > 0.0 { 1.0 } else { 0.0 }
        })
        .collect();
    let y2: Vec<f64> = (0..n)
        .map(|i| {
            let noise2 = (((i * 11 + 2) % 7) as f64 - 3.0) / 8.0;
            1.25 + 1.75 * y_bin[i] - 0.50 * z[i] + 0.25 * x1[i] + noise2
        })
        .collect();

    let fit_idx: Vec<usize> = (0..n).filter(|&i| i % 7 != 2).collect();
    let ols_idx: Vec<usize> = (0..n).filter(|&i| i % 5 != 0).rev().collect();
    let sample = Sample::new(&ids, Some(&clusters)).unwrap();
    let sel = |idx: &[usize]| {
        let u: Vec<i64> = idx.iter().map(|&i| ids[i]).collect();
        sample.select(&u).unwrap()
    };
    let build_x = |idx: &[usize], t_override: Option<f64>| {
        Mat::from_fn(idx.len(), 4, |r, c| match c {
            0 => 1.0,
            1 => t_override.unwrap_or(t[idx[r]]),
            2 => x1[idx[r]],
            _ => z[idx[r]],
        })
    };

    let fit_rows = sel(&fit_idx);
    let ols_rows = sel(&ols_idx);
    let x_fit = build_x(&fit_idx, None);
    let y_fit: Vec<f64> = fit_idx.iter().map(|&i| y_bin[i]).collect();

    reset_logit_solver_counts();
    let stage = LogitModel::fit_stage(&fit_rows, x_fit.as_ref(), &y_fit, "logit_s1").unwrap();
    let after_fit = logit_solver_counts();
    assert_eq!(after_fit.stage_fits, 1);
    assert!(
        (4..=12).contains(&after_fit.newton_iters),
        "expected quadratic convergence in 4..=12 steps, got {}",
        after_fit.newton_iters
    );
    assert_eq!(after_fit.pullbacks, 0);

    let p1 = stage
        .predict(&fit_rows, build_x(&fit_idx, Some(1.0)).as_ref())
        .unwrap();
    let p0 = stage
        .predict(&fit_rows, build_x(&fit_idx, Some(0.0)).as_ref())
        .unwrap();
    let p_ols = stage
        .predict(&ols_rows, build_x(&ols_idx, None).as_ref())
        .unwrap();
    let mu1 = eval_mean_generated(&p1).unwrap();
    let mu0 = eval_mean_generated(&p0).unwrap();
    let ate = mu1.try_sub(&mu0).unwrap();
    let rr = mu1.try_div(&mu0).unwrap();
    let ones_ols = vec![1.0; ols_idx.len()];
    let z_ols: Vec<f64> = ols_idx.iter().map(|&i| z[i]).collect();
    let y2_ols: Vec<f64> = ols_idx.iter().map(|&i| y2[i]).collect();
    let gp = OlsModel::estimate_columns(
        &ols_rows,
        &[
            DesignColumn::Fixed(&ones_ols),
            DesignColumn::Generated(&p_ols),
            DesignColumn::Fixed(&z_ols),
        ],
        &y2_ols,
        1,
        "gp",
    )
    .unwrap();

    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);
    for est in [&ate, &rr, &gp] {
        assert_eq!(est.infer(&hc0).unwrap().status, InferenceStatus::Ok);
        assert_eq!(est.infer(&cr0).unwrap().status, InferenceStatus::Ok);
        let _exp = est.explain(&cr0).unwrap();
    }
    let _recomp = mu1.try_sub(&mu0).unwrap().try_div(&mu0).unwrap();

    // Still 1 Stage-1 fit and 3 pullbacks (p1, p0, p_ols); ZERO refits on infer/explain/recompose!
    assert_eq!(
        logit_solver_counts(),
        LogitSolverCounts {
            stage_fits: 1,
            newton_iters: after_fit.newton_iters,
            pullbacks: 3,
        }
    );

    // Positive control: a second fit increments `stage_fits`.
    let _refit = LogitModel::fit_stage(&fit_rows, x_fit.as_ref(), &y_fit, "refit").unwrap();
    assert_eq!(logit_solver_counts().stage_fits, 2);

    // 2. Deterministic ConvergenceFailure at max_iter = 2 on interior problem.
    assert!(matches!(
        fit_logit_stage_with_max_iter(
            &fit_rows,
            x_fit.as_ref(),
            &y_fit,
            "short_budget".to_owned(),
            2,
        ),
        Err(SoError::ConvergenceFailure { iterations: 2, .. })
    ));

    // 3. Complete, quasi-complete, and rare-exposure separation -> NumericalInstability.
    let s6 = Sample::new(&[1, 2, 3, 4, 5, 6], None).unwrap();
    let x_csep = Mat::from_fn(6, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0][i]
        }
    });
    let err_csep = LogitModel::fit_stage(
        &s6.rows(),
        x_csep.as_ref(),
        &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        "csep",
    )
    .expect_err("complete separation must fail");
    assert!(matches!(err_csep, SoError::NumericalInstability(_)));
    assert!(err_csep.to_string().contains("separation"));

    let s8 = Sample::new(&[1, 2, 3, 4, 5, 6, 7, 8], None).unwrap();
    let x_qsep = Mat::from_fn(8, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            [-2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0][i]
        }
    });
    assert!(matches!(
        LogitModel::fit_stage(
            &s8.rows(),
            x_qsep.as_ref(),
            &[0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
            "qsep",
        ),
        Err(SoError::NumericalInstability(_))
    ));

    let s10 = Sample::new(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], None).unwrap();
    let x_rare = Mat::from_fn(10, 2, |i, j| if j == 0 || i >= 8 { 1.0 } else { 0.0 });
    assert!(matches!(
        LogitModel::fit_stage(
            &s10.rows(),
            x_rare.as_ref(),
            &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
            "rare_sep",
        ),
        Err(SoError::NumericalInstability(_))
    ));

    // 4. Valid interior MLE with single extreme covariate outlier (max |eta| > 25) MUST succeed!
    let mut ids_ext: Vec<i64> = fit_idx.iter().map(|&i| ids[i]).collect();
    ids_ext.push(9999);
    let s_ext = Sample::new(&ids_ext, None).unwrap();
    let m_ext = ids_ext.len();
    let x_ext = Mat::from_fn(m_ext, 4, |r, c| {
        if r + 1 == m_ext {
            [1.0, 1.0, 32.0, -10.0][c]
        } else {
            x_fit[(r, c)]
        }
    });
    let mut y_ext = y_fit.clone();
    y_ext.push(1.0);
    let st_ext = LogitModel::fit_stage(&s_ext.rows(), x_ext.as_ref(), &y_ext, "outlier").unwrap();
    let max_eta: f64 = (0..m_ext)
        .map(|i| {
            (0..4)
                .map(|j| x_ext[(i, j)] * st_ext.coefficients()[j])
                .sum::<f64>()
                .abs()
        })
        .fold(0.0, f64::max);
    assert!(max_eta > 25.0, "expected max |eta| > 25, got {max_eta}");

    // 5. Collinear design / zero column -> SingularMatrix; non-binary / constant y -> InvalidInput.
    let x_sing = Mat::from_fn(8, 3, |i, j| match j {
        0 => 1.0,
        1 => i as f64,
        _ => 2.0 * (i as f64),
    });
    assert!(matches!(
        LogitModel::fit_stage(
            &s8.rows(),
            x_sing.as_ref(),
            &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            "collinear",
        ),
        Err(SoError::SingularMatrix(_))
    ));
    for bad_y in [
        [0.0, 0.5, 1.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 1.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ] {
        assert!(matches!(
            LogitModel::fit_stage(&s6.rows(), x_csep.as_ref(), &bad_y, "bad_y"),
            Err(SoError::InvalidInput(_))
        ));
    }

    // 6. Formula caller diagnostic check for LogitModel::fit_stage_formula.
    let tbl_bad = Table::from_columns(vec![
        (
            "y".to_owned(),
            OwnedColumn::F64(vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        ),
        (
            "x1".to_owned(),
            OwnedColumn::F64(vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        ),
        (
            "x2".to_owned(),
            OwnedColumn::F64(vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0]),
        ),
    ])
    .unwrap();
    let form_err = LogitModel::fit_stage_formula(&s6.rows(), &tbl_bad.as_view(), "y ~ x1:x2")
        .expect_err("interaction term must fail");
    assert!(
        form_err
            .to_string()
            .contains("LogitModel::fit_stage_formula")
    );

    // 7. Direction-wise Fisher CR0 on LogitStage (reparameterization invariance `d0` vs `1 - d0`):
    //    cluster 0 has mixed y = [0, 1] so full-sample Logit converges cleanly while `d0`
    //    depends structurally on cluster 0 under CR0.
    let cl_ids: [i64; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let cl_grp: [i64; 10] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4];
    let s_cl = Sample::new(&cl_ids, Some(&cl_grp)).unwrap();
    let t_cl = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let d0_cl = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let y_cl = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    let x_d0 = Mat::from_fn(10, 3, |i, j| match j {
        0 => 1.0,
        1 => t_cl[i],
        _ => d0_cl[i],
    });
    let x_not_d0 = Mat::from_fn(10, 3, |i, j| match j {
        0 => 1.0,
        1 => t_cl[i],
        _ => 1.0 - d0_cl[i],
    });
    let st_d0 = LogitModel::fit_stage(&s_cl.rows(), x_d0.as_ref(), &y_cl, "logit_d0").unwrap();
    let st_not_d0 =
        LogitModel::fit_stage(&s_cl.rows(), x_not_d0.as_ref(), &y_cl, "logit_not_d0").unwrap();

    // Outside cluster 0 (`rows 2..10`): both parameterizations are CR0-estimable with identical SE!
    let eval_out = s_cl.select(&cl_ids[2..]).unwrap();
    let m_d0_out = eval_mean_generated(
        &st_d0
            .predict(
                &eval_out,
                Mat::from_fn(8, 3, |r, c| x_d0[(r + 2, c)]).as_ref(),
            )
            .unwrap(),
    )
    .unwrap();
    let m_not_d0_out = eval_mean_generated(
        &st_not_d0
            .predict(
                &eval_out,
                Mat::from_fn(8, 3, |r, c| x_not_d0[(r + 2, c)]).as_ref(),
            )
            .unwrap(),
    )
    .unwrap();
    let cr_d0 = m_d0_out.infer(&cr0).unwrap();
    let cr_not_d0 = m_not_d0_out.infer(&cr0).unwrap();
    assert_eq!(cr_d0.status, InferenceStatus::Ok);
    assert_eq!(cr_not_d0.status, InferenceStatus::Ok);
    assert!((cr_d0.std_error.unwrap() - cr_not_d0.std_error.unwrap()).abs() <= 1e-12);

    // Inside cluster 0 (`rows 0..2`): touches single-cluster direction -> HC0 Ok, CR0 rejected!
    // Check both `d0` (exact-zero column short-circuit) and `1 - d0` (SVD structural dependence)
    // and confirm LogitStage CR0 diagnostics name `LogitStage`, never `OlsStage`.
    let eval_c0 = s_cl.select(&cl_ids[..2]).unwrap();
    let p_c0 = st_d0
        .predict(&eval_c0, Mat::from_fn(2, 3, |r, c| x_d0[(r, c)]).as_ref())
        .unwrap();
    let up_c0 = p_c0.pullback(&[0.5, 0.5]).unwrap();
    assert_eq!(up_c0.infer(&hc0).unwrap().status, InferenceStatus::Ok);
    let err_d0 = up_c0
        .infer(&cr0)
        .expect_err("single-cluster d0 direction must fail CR0");
    assert!(matches!(
        err_d0,
        SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        }
    ));
    let err_d0_msg = err_d0.to_string();
    assert!(err_d0_msg.contains("LogitStage") && !err_d0_msg.contains("OlsStage"));

    let p_c0_not = st_not_d0
        .predict(
            &eval_c0,
            Mat::from_fn(2, 3, |r, c| x_not_d0[(r, c)]).as_ref(),
        )
        .unwrap();
    let err_not_d0 = p_c0_not
        .pullback(&[0.5, 0.5])
        .unwrap()
        .infer(&cr0)
        .expect_err("single-cluster 1-d0 direction must fail CR0");
    assert!(matches!(
        err_not_d0,
        SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        }
    ));
    let err_not_d0_msg = err_not_d0.to_string();
    assert!(err_not_d0_msg.contains("LogitStage") && !err_not_d0_msg.contains("OlsStage"));

    // 8. Documented two-layer CR0 scope boundary (12-unit / 6-cluster nonlinear separation):
    //    full-sample Logit has full Fisher rank and moderate weighted leverages (< 0.4), so
    //    first-order CR0 succeeds, whereas explicitly refitting without cluster 5 separates.
    let ids12: Vec<i64> = (0..12).collect();
    let cl12: Vec<i64> = (0..12).map(|i| i / 2).collect();
    let s12 = Sample::new(&ids12, Some(&cl12)).unwrap();
    let x12_vals = [
        -2.0, 2.0, -1.0, 1.0, -2.0, 2.0, -1.0, 1.0, -1.5, 1.5, 1.0, -1.0,
    ];
    let y12 = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let x12 = Mat::from_fn(12, 2, |i, j| if j == 0 { 1.0 } else { x12_vals[i] });
    let st12 = LogitModel::fit_stage(&s12.rows(), x12.as_ref(), &y12, "nl_boundary").unwrap();
    let p12 = st12.predict(&s12.rows(), x12.as_ref()).unwrap();
    // Every cluster contains opposite covariates and one success. The fitted
    // mean has zero cluster influence up to rounding. The slope direction
    // still has genuine between-cluster variation.
    let mean = eval_mean_generated(&p12).unwrap().infer(&cr0).unwrap();
    assert!((mean.estimate - 0.5).abs() < 1e-12);
    assert!(mean.std_error.unwrap() < 1e-12);
    let slope = p12.pullback(&x12_vals).unwrap().infer(&cr0).unwrap();
    assert_eq!(slope.status, InferenceStatus::Ok);
    assert!(slope.std_error.unwrap() > 0.0);
    // Refit excluding cluster 5 (rows 0..10) triggers complete separation loudly.
    let drop5_rows = s12.select(&ids12[..10]).unwrap();
    let x10 = Mat::from_fn(10, 2, |i, j| x12[(i, j)]);
    assert!(matches!(
        LogitModel::fit_stage(&drop5_rows, x10.as_ref(), &y12[..10], "drop_c5"),
        Err(SoError::NumericalInstability(_))
    ));
}

#[test]
fn phase3a_single_fit_solver_counts_0ulp_parity_and_validation() {
    use crate::linear::{OlsSolverCounts, ols_solver_counts, reset_ols_solver_counts};
    use crate::stage::{logit_solver_counts, reset_logit_solver_counts};
    use so_core::{OwnedColumn, Table};
    use so_infer::{InferenceRequest, InferenceStatus, InferenceVcov, Sample};

    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);

    // 1. OlsSolverCounts: S0 runs K=6 fits vs S1/S2/S3 run exactly 1 fit (0 refits!).
    let n = 48usize;
    let p = 6usize;
    let ids: Vec<i64> = (0..n).map(|i| (i as i64) * 3 + 5).collect();
    let clusters: Vec<i64> = (0..n).map(|i| (i / 6) as i64).collect();
    let sample = Sample::new(&ids, Some(&clusters)).unwrap();
    let rows = sample.rows();
    let x = Mat::from_fn(n, p, |i, j| match j {
        0 => 1.0,
        1 => ((i % 7) as f64 - 3.0) * 0.4,
        2 => (((i * 5 + 1) % 11) as f64 - 5.0) * 0.25,
        3 => {
            if i % 2 == 0 {
                1.0
            } else {
                0.0
            }
        }
        4 => (((i * 3 + 2) % 9) as f64 - 4.0) * 0.3,
        _ => (((i * 7 + 4) % 13) as f64 - 6.0) * 0.2,
    });
    let y: Vec<f64> = (0..n)
        .map(|i| {
            1.5 + 0.8 * x[(i, 1)] - 0.5 * x[(i, 2)] + 1.2 * x[(i, 3)] + 0.3 * x[(i, 4)]
                - 0.4 * x[(i, 5)]
                + (((i * 11 + 3) % 7) as f64 - 3.0) * 0.15
        })
        .collect();

    // Baseline S0: K=6 calls to OlsModel::estimate execute 6 scalar solves + 6 cholesky attempts.
    reset_ols_solver_counts();
    let mut base_hc0 = Vec::with_capacity(p);
    let mut base_cr0 = Vec::with_capacity(p);
    for j in 0..p {
        let e = OlsModel::estimate(&rows, x.as_ref(), &y, j).unwrap();
        base_hc0.push(e.infer(&hc0).unwrap());
        base_cr0.push(e.infer(&cr0).unwrap());
    }
    assert_eq!(
        ols_solver_counts(),
        OlsSolverCounts {
            full_fits: 0,
            scalar_solves: p,
            stage_fits: 0,
            cholesky_attempts: p,
            qr_fallbacks: 0,
        }
    );

    // S1 / S2 / S3: single fit_stage + K estimate_coef + K estimate_contrast + infer_coefs = 1 fit!
    reset_ols_solver_counts();
    let stage = OlsModel::fit_stage(&rows, x.as_ref(), &y, "ols6").unwrap();
    let after_fit = ols_solver_counts();
    assert_eq!(after_fit.stage_fits, 1);
    assert_eq!(after_fit.cholesky_attempts, 1);
    assert_eq!(after_fit.scalar_solves, 0);

    for j in 0..p {
        let e_coef = stage.estimate_coef(j).unwrap();
        let mut ej = vec![0.0; p];
        ej[j] = 1.0;
        let e_con = stage.estimate_contrast(&ej).unwrap();

        // 0-ULP bit-exact parity against OlsModel::estimate on estimate, SE, CI, z, p!
        for (req, base) in [(&hc0, &base_hc0[j]), (&cr0, &base_cr0[j])] {
            let inf_c = e_coef.infer(req).unwrap();
            let inf_g = e_con.infer(req).unwrap();
            assert_eq!(inf_c.estimate.to_bits(), base.estimate.to_bits());
            assert_eq!(inf_g.estimate.to_bits(), base.estimate.to_bits());
            assert_eq!(
                inf_c.std_error.unwrap().to_bits(),
                base.std_error.unwrap().to_bits()
            );
            assert_eq!(
                inf_g.std_error.unwrap().to_bits(),
                base.std_error.unwrap().to_bits()
            );
            assert_eq!(
                inf_c.statistic.unwrap().to_bits(),
                base.statistic.unwrap().to_bits()
            );
        }
    }
    let batch_hc0 = stage.infer_coefs(&hc0).unwrap();
    let batch_cr0 = stage.infer_coefs(&cr0).unwrap();
    for j in 0..p {
        assert_eq!(
            batch_hc0[j].estimate.to_bits(),
            base_hc0[j].estimate.to_bits()
        );
        assert_eq!(
            batch_cr0[j].estimate.to_bits(),
            base_cr0[j].estimate.to_bits()
        );
        let rel_h = (batch_hc0[j].std_error.unwrap() - base_hc0[j].std_error.unwrap()).abs()
            / base_hc0[j].std_error.unwrap();
        let rel_c = (batch_cr0[j].std_error.unwrap() - base_cr0[j].std_error.unwrap()).abs()
            / base_cr0[j].std_error.unwrap();
        assert!(rel_h <= 1e-14, "col {j} HC0 rel_err={rel_h:e}");
        assert!(rel_c <= 1e-14, "col {j} CR0 rel_err={rel_c:e}");
    }
    assert_eq!(ols_solver_counts(), after_fit);

    // 2. Formula estimate_term (including "(Intercept)") and array-stage rejection.
    let mut tbl = Table::new();
    tbl.insert("y".to_owned(), OwnedColumn::F64(y.clone()))
        .unwrap();
    tbl.insert(
        "x1".to_owned(),
        OwnedColumn::F64((0..n).map(|i| x[(i, 1)]).collect()),
    )
    .unwrap();
    tbl.insert(
        "x2".to_owned(),
        OwnedColumn::F64((0..n).map(|i| x[(i, 2)]).collect()),
    )
    .unwrap();
    let f_stage = OlsModel::fit_stage_formula(&rows, &tbl.as_view(), "y ~ x1 + x2").unwrap();
    let b0_t = f_stage.estimate_term("(Intercept)").unwrap();
    let b0_i = f_stage.estimate_coef(0).unwrap();
    assert_eq!(b0_t.value().to_bits(), b0_i.value().to_bits());
    assert_eq!(b0_t.label(), "ols_stage(y ~ x1 + x2)[(Intercept)]");
    assert_eq!(b0_i.label(), "ols_stage(y ~ x1 + x2)[0]");
    let b1_t = f_stage.estimate_term("x1").unwrap();
    let b1_i = f_stage.estimate_coef(1).unwrap();
    assert_eq!(b1_t.value().to_bits(), b1_i.value().to_bits());
    assert!(matches!(
        f_stage.estimate_term("missing"),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        stage.estimate_term("x1"),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        stage.estimate_coef(p),
        Err(SoError::InvalidInput(_))
    ));

    // 3. LogitSolverCounts: 1 fit, 0 refits on estimate_coef/term/contrast + infer_coefs.
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            if -0.2 + 0.9 * x[(i, 1)] - 0.7 * x[(i, 2)] + (((i * 17 + 5) % 9) as f64 - 4.0) * 0.45
                > 0.0
            {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    tbl.insert("yb".to_owned(), OwnedColumn::F64(y_bin))
        .unwrap();
    reset_logit_solver_counts();
    let l_stage = LogitModel::fit_stage_formula(&rows, &tbl.as_view(), "yb ~ x1 + x2").unwrap();
    let after_logit = logit_solver_counts();
    assert_eq!(after_logit.stage_fits, 1);
    assert!(after_logit.newton_iters >= 3);
    assert_eq!(after_logit.pullbacks, 0);

    let lb0 = l_stage.estimate_term("(Intercept)").unwrap();
    let lb1 = l_stage.estimate_term("x1").unwrap();
    let ldiff = l_stage.estimate_contrast(&[0.0, 1.0, -1.0]).unwrap();
    let l_batch_h = l_stage.infer_coefs(&hc0).unwrap();
    let l_batch_c = l_stage.infer_coefs(&cr0).unwrap();
    assert_eq!(l_batch_h.len(), 3);
    assert_eq!(l_batch_c.len(), 3);
    assert_eq!(lb0.infer(&hc0).unwrap().status, InferenceStatus::Ok);
    assert_eq!(lb1.infer(&cr0).unwrap().status, InferenceStatus::Ok);
    assert_eq!(ldiff.infer(&cr0).unwrap().status, InferenceStatus::Ok);
    assert_eq!(logit_solver_counts(), after_logit);

    // 4. Empty K=0 contrast matrix still validates req and CR0 cluster metadata.
    let empty_c = Mat::<f64>::zeros(p, 0);
    assert!(
        stage
            .infer_contrasts(empty_c.as_ref(), &hc0)
            .unwrap()
            .is_empty()
    );
    assert!(
        stage
            .infer_contrasts(empty_c.as_ref(), &cr0)
            .unwrap()
            .is_empty()
    );
    assert!(matches!(
        stage.infer_contrasts(empty_c.as_ref(), &hc0.with_alpha(1.5)),
        Err(SoError::InvalidInput(_))
    ));
    let no_cl_sample = Sample::new(&ids, None).unwrap();
    let no_cl_stage = OlsModel::fit_stage(&no_cl_sample.rows(), x.as_ref(), &y, "nocl").unwrap();
    assert!(matches!(
        no_cl_stage.infer_contrasts(empty_c.as_ref(), &cr0),
        Err(SoError::InvalidInput(_))
    ));
    let one_cl_sample = Sample::new(&ids, Some(&vec![7_i64; n])).unwrap();
    let one_cl_stage = OlsModel::fit_stage(&one_cl_sample.rows(), x.as_ref(), &y, "onecl").unwrap();
    assert!(matches!(
        one_cl_stage.infer_contrasts(empty_c.as_ref(), &cr0),
        Err(SoError::InsufficientObservations {
            required: 2,
            actual: 1,
            ..
        })
    ));
}

#[test]
fn test_bug_r1_column_scale_imbalance() {
    let mut rng = SoRng::seed(42);
    let n_short = 10usize; // n < 4*p (10 < 12) forces QR path directly in OlsModel::fit
    let n_tall = 48usize; // n >= 4*p exercises Cholesky + QR consistency

    for &n in &[n_short, n_tall] {
        let z1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let z2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let x_unit = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => z1[i],
            _ => z2[i],
        });
        let y: Vec<f64> = (0..n)
            .map(|i| 3.0 + 1.5 * z1[i] - 2.0 * z2[i] + 0.1 * ((i as f64) * 0.7).sin())
            .collect();
        let ref_fit = OlsModel::fit(x_unit.as_ref(), &y, None).unwrap();
        assert_eq!(ref_fit.rank, 3);

        for &col_scale in &[1e-120_f64, 1e-16, 1e16, 1e120] {
            let x_scaled = Mat::from_fn(n, 3, |i, j| match j {
                0 => 1.0,
                1 => col_scale * z1[i],
                _ => z2[i],
            });
            let fit = OlsModel::fit(x_scaled.as_ref(), &y, None).unwrap();
            assert_eq!(
                fit.rank, 3,
                "false rank truncation at n={n}, scale={col_scale:e}"
            );
            let expected_b = [
                ref_fit.coefficients[0],
                ref_fit.coefficients[1] / col_scale,
                ref_fit.coefficients[2],
            ];
            let expected_se = [
                ref_fit.std_errors[0],
                ref_fit.std_errors[1] / col_scale,
                ref_fit.std_errors[2],
            ];
            for j in 0..3 {
                let rel_b =
                    (fit.coefficients[j] - expected_b[j]).abs() / expected_b[j].abs().max(1e-300);
                let rel_se =
                    (fit.std_errors[j] - expected_se[j]).abs() / expected_se[j].abs().max(1e-300);
                assert!(
                    rel_b <= 1e-12,
                    "coef[{j}] rel err {rel_b:e} at n={n}, scale={col_scale:e}"
                );
                assert!(
                    rel_se <= 1e-12,
                    "se[{j}] rel err {rel_se:e} at n={n}, scale={col_scale:e}"
                );
            }
        }
    }

    // Zero column and exact collinearity under column equilibration.
    let x_zero = Mat::from_fn(10, 3, |i, j| match j {
        0 => 1.0,
        1 => 0.0,
        _ => (i as f64) * 1e16,
    });
    let y_zero: Vec<f64> = (0..10).map(|i| 2.0 + 0.5 * (i as f64)).collect();
    let fit_zero = OlsModel::fit(x_zero.as_ref(), &y_zero, None).unwrap();
    assert_eq!(fit_zero.rank, 2);
    assert!((fit_zero.coefficients[0] - 2.0).abs() <= 1e-12);
    assert_eq!(fit_zero.coefficients[1], 0.0);
    assert!((fit_zero.coefficients[2] - 0.5e-16).abs() <= 1e-28);

    // Extreme sub-scale (1e-160)^-2 > f64::MAX must fail loudly with NumericalInstability.
    let x_ovf = Mat::from_fn(10, 2, |i, j| if j == 0 { 1.0 } else { 1e-160 * (i as f64) });
    assert!(matches!(
        OlsModel::fit(x_ovf.as_ref(), &y_zero, None),
        Err(SoError::NumericalInstability(_))
    ));

    // RollingOls Bug R1 reproduction across both DirectLeanQr (W=10) and TwoStackQr (W=40).
    let n_roll = 60usize;
    let z1: Vec<f64> = (0..n_roll).map(|_| rng.standard_normal()).collect();
    let z2: Vec<f64> = (0..n_roll).map(|_| rng.standard_normal()).collect();
    let x_r1 = Mat::from_fn(n_roll, 3, |i, j| match j {
        0 => 1.0,
        1 => 1e16 * z1[i],
        _ => z2[i],
    });
    let y_r1: Vec<f64> = (0..n_roll)
        .map(|i| 3.0 + 1.5 * z1[i] - 2.0 * z2[i])
        .collect();
    let cfg = RollingOlsConfig::default();

    for &w in &[10usize, 40usize] {
        let res = RollingOls::fit(x_r1.as_ref(), &y_r1, w).unwrap();
        let dir = linear::direct_lean_rolling_ols(x_r1.as_ref(), &y_r1, w, &cfg).unwrap();
        let ts = linear::two_stack_rolling_ols(x_r1.as_ref(), &y_r1, w, &cfg).unwrap();
        let expected = [3.0, 1.5e-16, -2.0];
        for s in 0..(n_roll - w + 1) {
            assert_eq!(res.rank[s], 3);
            assert_eq!(res.n_obs[s], w);
            assert_eq!(dir.rank[s], 3);
            assert_eq!(ts.rank[s], 3);
            for (j, &exp_j) in expected.iter().enumerate() {
                let rel_res = (res.params[(s, j)] - exp_j).abs() / exp_j.abs();
                let rel_dir = (dir.params[(s, j)] - exp_j).abs() / exp_j.abs();
                let rel_ts = (ts.params[(s, j)] - exp_j).abs() / exp_j.abs();
                assert!(
                    rel_res <= 1e-12,
                    "RollingOls rel err {rel_res:e} at w={w}, s={s}, j={j}"
                );
                assert!(rel_dir <= 1e-12, "DirectLeanQr rel err {rel_dir:e}");
                assert!(rel_ts <= 1e-12, "TwoStackQr rel err {rel_ts:e}");
            }
        }
    }
}

#[test]
fn test_contract_r2_rolling_rank_drop_zero_and_recovery() {
    // Construct a series where windows transition through rank 0 -> 1 -> 2 -> 3 -> 1 -> 0
    // without aborting the rolling fit.
    let n = 60usize;
    let window = 10usize;
    let x = Mat::from_fn(n, 3, |i, j| {
        if !(12..48).contains(&i) {
            0.0 // guarantees pure rank-0 windows at both ends
        } else if i < 24 {
            if j == 0 { 1.0 } else { 0.0 } // rank-1 region
        } else if i < 36 {
            match j {
                0 => 1.0,
                1 => (i as f64) * 0.25,
                _ => 2.0 * (i as f64) * 0.25, // exact collinearity -> rank 2
            }
        } else {
            match j {
                0 => 1.0,
                1 => (i as f64) * 0.25,
                _ => ((i as f64) * 0.9).sin(), // full rank 3
            }
        }
    });
    let y: Vec<f64> = (0..n)
        .map(|i| 1.2 + 0.5 * x[(i, 1)] - 0.7 * x[(i, 2)] + 0.1 * ((i as f64) * 0.4).cos())
        .collect();
    let cfg = RollingOlsConfig::default();

    let dir = linear::direct_lean_rolling_ols(x.as_ref(), &y, window, &cfg).unwrap();
    let ts = linear::two_stack_rolling_ols(x.as_ref(), &y, window, &cfg).unwrap();

    let mut seen_ranks = std::collections::BTreeSet::new();
    for s in 0..(n - window + 1) {
        assert_eq!(dir.rank[s], ts.rank[s], "rank mismatch at window {s}");
        assert_eq!(dir.n_obs[s], window);
        assert_eq!(ts.n_obs[s], window);
        seen_ranks.insert(dir.rank[s]);

        if dir.rank[s] == 0 {
            assert!(dir.sigma[s].is_nan() && ts.sigma[s].is_nan());
            assert!(dir.r_squared[s].is_nan() && ts.r_squared[s].is_nan());
            for j in 0..3 {
                assert!(dir.params[(s, j)].is_nan() && ts.params[(s, j)].is_nan());
                assert!(dir.std_errors[(s, j)].is_nan() && ts.std_errors[(s, j)].is_nan());
            }
        } else {
            assert!(dir.sigma[s].is_finite() && ts.sigma[s].is_finite());
            assert!((dir.sigma[s] - ts.sigma[s]).abs() <= 1e-12);
            assert!((dir.r_squared[s] - ts.r_squared[s]).abs() <= 1e-12);
            if dir.rank[s] < 3 {
                // On rank-deficient windows with collinear columns (e.g. col 2 == 2 * col 1 or
                // fewer than 3 nonzero rows), pivoted QR may choose any full-rank basic subset;
                // fitted values, residual scale, R^2, and basic sparsity must match identically.
                let dir_zeros = (0..3).filter(|&j| dir.params[(s, j)] == 0.0).count();
                let ts_zeros = (0..3).filter(|&j| ts.params[(s, j)] == 0.0).count();
                assert!(dir_zeros >= 3 - dir.rank[s]);
                assert!(ts_zeros >= 3 - ts.rank[s]);
                for t in s..(s + window) {
                    let yhat_dir = (0..3).map(|j| x[(t, j)] * dir.params[(s, j)]).sum::<f64>();
                    let yhat_ts = (0..3).map(|j| x[(t, j)] * ts.params[(s, j)]).sum::<f64>();
                    assert!(
                        (yhat_dir - yhat_ts).abs() <= 1e-12 * yhat_dir.abs().max(1.0),
                        "fitted mismatch at rank-deficient window {s}, row {t}: dir={yhat_dir} ts={yhat_ts}"
                    );
                }
            } else {
                for j in 0..3 {
                    let b_tol = 1e-12 * dir.params[(s, j)].abs().max(1.0);
                    assert!(
                        (dir.params[(s, j)] - ts.params[(s, j)]).abs() <= b_tol,
                        "param mismatch at window {s}, col {j}: dir={} ts={}",
                        dir.params[(s, j)],
                        ts.params[(s, j)]
                    );
                    let se_tol = 1e-12 * dir.std_errors[(s, j)].abs().max(1.0);
                    assert!(
                        (dir.std_errors[(s, j)] - ts.std_errors[(s, j)]).abs() <= se_tol,
                        "se mismatch at window {s}, col {j}: dir={} ts={} diff={:e}",
                        dir.std_errors[(s, j)],
                        ts.std_errors[(s, j)],
                        (dir.std_errors[(s, j)] - ts.std_errors[(s, j)]).abs()
                    );
                }
            }
        }
    }
    assert_eq!(seen_ranks, [0, 1, 2, 3].into_iter().collect());

    // Also verify `m_eff <= rank` emits NaN with exact `n_obs` and `rank` rather than erroring.
    let mut y_sparse = y.clone();
    for slot in y_sparse.iter_mut().take(46).skip(38) {
        *slot = f64::NAN;
    }
    let cfg_sparse = RollingOlsConfig {
        missing_policy: MissingPolicy::Omit,
        weights: None,
        min_n_obs: Some(2),
    };
    let dir_s =
        linear::direct_lean_rolling_ols(x.as_ref(), &y_sparse, window, &cfg_sparse).unwrap();
    let ts_s = linear::two_stack_rolling_ols(x.as_ref(), &y_sparse, window, &cfg_sparse).unwrap();
    assert_eq!(dir_s.n_obs, ts_s.n_obs);
    assert_eq!(dir_s.rank, ts_s.rank);
    let mut found_zero_df = false;
    for s in 0..(n - window + 1) {
        if dir_s.n_obs[s] >= 2 && dir_s.n_obs[s] <= dir_s.rank[s] {
            found_zero_df = true;
            assert!(dir_s.sigma[s].is_nan() && ts_s.sigma[s].is_nan());
        }
    }
    assert!(
        found_zero_df,
        "expected at least one window with 2 <= n_obs <= rank"
    );
}

#[test]
fn test_bug_r3_recursive_ls_givens_qr() {
    // Exact Bug R3 counterexample where Sherman-Morrison crashed with f_t = -43.6 at step 11.
    let mut rng = SoRng::seed(7);
    let n = 30usize;
    let mut x = Mat::from_fn(
        n,
        2,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    x[(10, 0)] = 1e9;
    x[(10, 1)] = 1e9 + 1.0;
    x[(11, 0)] = 1e9;
    x[(11, 1)] = 1e9 - 1.0;
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let lin = -1.0 + 2.0 * (i as f64) / ((n - 1) as f64);
            2.0 * x[(i, 0)] - 1.5 * x[(i, 1)] + lin
        })
        .collect();

    let rls = RecursiveLs::fit(x.as_ref(), &y).unwrap();
    assert_eq!(rls.start_index, 2);
    assert_eq!(rls.params.nrows(), n - rls.start_index + 1);
    assert_eq!(rls.recursive_residuals.len(), n - rls.start_index);
    assert!(rls.recursive_residuals.iter().all(|v| v.is_finite()));
    assert!(rls.cusum.iter().all(|v| v.is_finite()));
    assert!(rls.cusum_squares.iter().all(|v| v.is_finite()));

    // Verify step-by-step agreement against independent prefix column-equilibrated QR.
    for step in 0..rls.params.nrows() {
        let t_end = rls.start_index + step;
        if t_end <= 2 {
            continue;
        }
        let x_pref = x.as_ref().subrows(0, t_end).expect("valid rolling window");
        let ols_pref = OlsModel::fit(x_pref, &y[..t_end], None).unwrap();
        for j in 0..2 {
            let err = (rls.params[(step, j)] - ols_pref.coefficients[j]).abs();
            // After the kappa ~ 7e8 spike at t = 10..11, Wedin eps bound is ~1e-7.
            let tol = if t_end <= 10 { 1e-12 } else { 1e-6 };
            assert!(
                err <= tol,
                "Bug R3 step={step} (t_end={t_end}) col={j} err={err:e} > {tol:e}"
            );
        }
    }

    // Multiscale columns [1, 1e16*z1, z2], extreme y scales 1e-120..1e120, and 2^52 offset.
    let n_m = 25usize;
    let z1: Vec<f64> = (0..n_m).map(|_| rng.standard_normal()).collect();
    let z2: Vec<f64> = (0..n_m).map(|_| rng.standard_normal()).collect();
    let x_base = Mat::from_fn(n_m, 3, |i, j| match j {
        0 => 1.0,
        1 => z1[i],
        _ => z2[i],
    });
    let y_base: Vec<f64> = (0..n_m)
        .map(|i| 1.5 + 2.0 * z1[i] - 0.75 * z2[i] + 0.1 * ((i as f64) * 0.5).sin())
        .collect();
    let rls_base = RecursiveLs::fit(x_base.as_ref(), &y_base).unwrap();

    // Column scale 1e16
    let x_col16 = Mat::from_fn(n_m, 3, |i, j| match j {
        0 => 1.0,
        1 => 1e16 * z1[i],
        _ => z2[i],
    });
    let rls_col16 = RecursiveLs::fit(x_col16.as_ref(), &y_base).unwrap();
    assert_eq!(rls_col16.start_index, rls_base.start_index);
    for (r_a, r_b) in rls_col16
        .recursive_residuals
        .iter()
        .zip(rls_base.recursive_residuals.iter())
    {
        assert!((r_a - r_b).abs() <= 1e-12);
    }

    // Extreme response scale equivariance (1e-120 and 1e120)
    for &sy in &[1e-120_f64, 1e120] {
        let y_s: Vec<f64> = y_base.iter().map(|&v| v * sy).collect();
        let rls_s = RecursiveLs::fit(x_base.as_ref(), &y_s).unwrap();
        for i in 0..rls_base.cusum.len() {
            assert!((rls_s.cusum[i] - rls_base.cusum[i]).abs() <= 1e-12);
            assert!((rls_s.cusum_squares[i] - rls_base.cusum_squares[i]).abs() <= 1e-12);
            let rel_w = (rls_s.recursive_residuals[i] - sy * rls_base.recursive_residuals[i]).abs()
                / (sy * rls_base.recursive_residuals[i].abs()).max(1e-300);
            assert!(rel_w <= 1e-12);
        }
    }

    // Exact 2^52 dyadic offset invariance on slopes, recursive residuals, CUSUM, CUSUM-SQ
    let b52 = (1_u64 << 52) as f64;
    let y_int: Vec<f64> = (0..n_m)
        .map(|i| (i % 5) as f64 + 2.0 * ((i * 3) % 4) as f64)
        .collect();
    let y_52: Vec<f64> = y_int.iter().map(|&v| b52 + v).collect();
    let rls_0 = RecursiveLs::fit(x_base.as_ref(), &y_int).unwrap();
    let rls_52 = RecursiveLs::fit(x_base.as_ref(), &y_52).unwrap();
    for i in 0..rls_0.recursive_residuals.len() {
        assert!((rls_52.recursive_residuals[i] - rls_0.recursive_residuals[i]).abs() <= 1e-11);
        assert!((rls_52.cusum[i] - rls_0.cusum[i]).abs() <= 1e-11);
        assert!((rls_52.cusum_squares[i] - rls_0.cusum_squares[i]).abs() <= 1e-11);
    }

    // Delayed full-rank prefix (rows 0..4 collinear, row 4 breaks collinearity -> start_index = 5)
    let x_delay = Mat::from_fn(12, 2, |i, j| {
        if j == 0 || i < 4 {
            1.0
        } else {
            (i as f64) - 2.0
        }
    });
    let y_delay: Vec<f64> = (0..12)
        .map(|i| 1.0 + 2.0 * x_delay[(i, 1)] + 0.05 * (i as f64))
        .collect();
    let rls_delay = RecursiveLs::fit(x_delay.as_ref(), &y_delay).unwrap();
    assert_eq!(rls_delay.start_index, 5);

    // Globally rank-deficient design -> SingularMatrix
    let x_sing = Mat::from_fn(10, 2, |_, _| 1.0);
    assert!(matches!(
        RecursiveLs::fit(x_sing.as_ref(), &y_delay[..10]),
        Err(SoError::SingularMatrix(_))
    ));
}

#[test]
fn test_rolling_f1_outlier_exit_zero_drift() {
    let mut rng = SoRng::seed(20261216);
    let n = 80usize;
    let w = 20usize;
    let x1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x2: Vec<f64> = (0..n)
        .map(|i| 0.4 * x1[i] + rng.standard_normal())
        .collect();

    for &spike in &[1e8_f64, 1e12_f64] {
        let mut x = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => x1[i],
            _ => x2[i],
        });
        let mut y: Vec<f64> = (0..n)
            .map(|i| 1.5 + 2.5 * x1[i] - 1.2 * x2[i] + 0.25 * rng.standard_normal())
            .collect();
        x[(15, 1)] = spike;
        y[15] = 1.5 + 2.5 * spike - 1.2 * x[(15, 2)];

        let cfg = RollingOlsConfig::default();
        let dir = linear::direct_lean_rolling_ols(x.as_ref(), &y, w, &cfg).unwrap();
        let ts = linear::two_stack_rolling_ols(x.as_ref(), &y, w, &cfg).unwrap();

        // Post-exit windows (start >= 16): row 15 has exited -> ZERO permanent drift!
        let mut max_post_b = 0.0_f64;
        let mut max_post_se = 0.0_f64;
        let mut max_post_r2 = 0.0_f64;
        let mut max_post_sig = 0.0_f64;
        for s in 16..(n - w + 1) {
            for j in 0..3 {
                max_post_b = max_post_b.max((ts.params[(s, j)] - dir.params[(s, j)]).abs());
                max_post_se =
                    max_post_se.max((ts.std_errors[(s, j)] - dir.std_errors[(s, j)]).abs());
            }
            max_post_r2 = max_post_r2.max((ts.r_squared[s] - dir.r_squared[s]).abs());
            max_post_sig = max_post_sig.max((ts.sigma[s] - dir.sigma[s]).abs());
        }
        assert!(
            max_post_b <= 1e-13,
            "F1 spike={spike:e} post-exit beta drift={max_post_b:e}"
        );
        assert!(
            max_post_se <= 1e-13,
            "F1 spike={spike:e} post-exit SE drift={max_post_se:e}"
        );
        assert!(
            max_post_r2 <= 1e-13,
            "F1 spike={spike:e} post-exit R2 drift={max_post_r2:e}"
        );
        assert!(
            max_post_sig <= 1e-13,
            "F1 spike={spike:e} post-exit sigma drift={max_post_sig:e}"
        );
    }
}

#[test]
fn test_rolling_f2_ill_conditioned_high_offset() {
    let n = 60usize;
    let w = 25usize;
    let x = Mat::from_fn(n, 3, |i, j| {
        let t = (i as f64) / ((n - 1) as f64);
        let delta = 1e-7 * (i as f64).sin();
        match j {
            0 => 1.0,
            1 => t,
            _ => t + delta,
        }
    });
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / ((n - 1) as f64);
            let delta = 1e-7 * (i as f64).sin();
            1e8 + 2.0 * t - 0.5 * delta + 0.1 * (i as f64).cos()
        })
        .collect();
    let cfg = RollingOlsConfig::default();
    let dir = linear::direct_lean_rolling_ols(x.as_ref(), &y, w, &cfg).unwrap();
    let ts = linear::two_stack_rolling_ols(x.as_ref(), &y, w, &cfg).unwrap();

    let mut max_param_rel = 0.0_f64;
    let mut max_sig_rel = 0.0_f64;
    for s in 0..(n - w + 1) {
        assert!(dir.sigma[s].is_finite() && ts.sigma[s].is_finite());
        assert_eq!(dir.rank[s], 3);
        assert_eq!(ts.rank[s], 3);
        for j in 0..3 {
            let rel =
                (ts.params[(s, j)] - dir.params[(s, j)]).abs() / dir.params[(s, j)].abs().max(1.0);
            max_param_rel = max_param_rel.max(rel);
        }
        max_sig_rel = max_sig_rel.max((ts.sigma[s] - dir.sigma[s]).abs() / dir.sigma[s]);
    }
    assert!(max_param_rel <= 1e-5, "F2 param rel err={max_param_rel:e}");
    assert!(max_sig_rel <= 1e-10, "F2 sigma rel err={max_sig_rel:e}");
}

#[test]
fn test_rolling_f3_dyadic_2pow52_offset() {
    let b52 = (1_u64 << 52) as f64;
    let n = 30usize;
    let w = 12usize;
    let pattern = [0.0, 2.0, 1.0, 3.0];

    // 1. Standard unit intercept, unweighted and WLS
    let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { (i % 2) as f64 });
    let y: Vec<f64> = (0..n).map(|i| b52 + pattern[i % 4]).collect();
    let weights: Vec<f64> = (0..n).map(|i| 0.5 + 0.3 * ((i % 5) as f64)).collect();

    for cfg in [
        RollingOlsConfig::default(),
        RollingOlsConfig {
            weights: Some(weights.clone()),
            ..RollingOlsConfig::default()
        },
    ] {
        let dir = linear::direct_lean_rolling_ols(x.as_ref(), &y, w, &cfg).unwrap();
        let ts = linear::two_stack_rolling_ols(x.as_ref(), &y, w, &cfg).unwrap();
        for s in 0..(n - w + 1) {
            let int_rel = (ts.params[(s, 0)] - dir.params[(s, 0)]).abs() / dir.params[(s, 0)].abs();
            assert!(int_rel <= 1e-15, "F3 intercept rel err={int_rel:e}");
            assert!((ts.params[(s, 1)] - dir.params[(s, 1)]).abs() <= 1e-13);
            assert!((ts.std_errors[(s, 0)] - dir.std_errors[(s, 0)]).abs() <= 1e-13);
            assert!((ts.std_errors[(s, 1)] - dir.std_errors[(s, 1)]).abs() <= 1e-13);
            assert!((ts.sigma[s] - dir.sigma[s]).abs() <= 1e-13);
            assert!((ts.r_squared[s] - dir.r_squared[s]).abs() <= 1e-13);
        }
    }

    // 2. Non-unit exact constant column (2.5) + near-zero residual on 1e9 offset
    //    (directly exercises saved `beta_rel_ac` in the TwoStack near-zero fallback).
    let x_c = Mat::from_fn(n, 2, |i, j| if j == 0 { 2.5 } else { (i as f64) * 0.2 });
    let y_near: Vec<f64> = (0..n)
        .map(|i| 1e9 + 2.0 * x_c[(i, 1)] + 1e-12 * ((i as f64) * 0.7).sin())
        .collect();
    let cfg = RollingOlsConfig::default();
    let dir_c = linear::direct_lean_rolling_ols(x_c.as_ref(), &y_near, w, &cfg).unwrap();
    let ts_c = linear::two_stack_rolling_ols(x_c.as_ref(), &y_near, w, &cfg).unwrap();
    for s in 0..(n - w + 1) {
        let int_rel =
            (ts_c.params[(s, 0)] - dir_c.params[(s, 0)]).abs() / dir_c.params[(s, 0)].abs();
        assert!(
            int_rel <= 1e-14,
            "non-unit const intercept rel err={int_rel:e}"
        );
        assert!((ts_c.params[(s, 1)] - dir_c.params[(s, 1)]).abs() <= 1e-12);
        assert!(ts_c.sigma[s] <= 1e-6 && dir_c.sigma[s] <= 1e-6);
        assert!((ts_c.sigma[s] - dir_c.sigma[s]).abs() <= 1e-12);
        assert!((ts_c.r_squared[s] - 1.0).abs() <= 1e-12);
    }
}

#[test]
fn test_rolling_f4_transient_rank_drop() {
    let n = 45usize;
    let w = 12usize;
    let mut d_reg = vec![0.0_f64; n];
    for (k, slot) in d_reg.iter_mut().take(32).skip(18).enumerate() {
        *slot = (k % 2) as f64;
    }
    let x = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => ((i as f64) * 0.3).sin(),
        _ => d_reg[i],
    });
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 - 0.8 * x[(i, 1)] + 2.2 * d_reg[i] + 0.15 * ((i as f64) * 0.7).cos())
        .collect();
    let cfg = RollingOlsConfig::default();
    let dir = linear::direct_lean_rolling_ols(x.as_ref(), &y, w, &cfg).unwrap();
    let ts = linear::two_stack_rolling_ols(x.as_ref(), &y, w, &cfg).unwrap();

    assert_eq!(dir.rank, ts.rank);
    let unique_ranks: std::collections::BTreeSet<usize> = dir.rank.iter().copied().collect();
    assert_eq!(unique_ranks, [2, 3].into_iter().collect());
    for s in 0..(n - w + 1) {
        for j in 0..3 {
            assert!((ts.params[(s, j)] - dir.params[(s, j)]).abs() <= 1e-13);
            assert!((ts.std_errors[(s, j)] - dir.std_errors[(s, j)]).abs() <= 1e-13);
        }
        assert!((ts.sigma[s] - dir.sigma[s]).abs() <= 1e-13);
        assert!((ts.r_squared[s] - dir.r_squared[s]).abs() <= 1e-13);
    }

    // Duplicate constant columns [1.0, 1.0, x2] with high response offset exercises non-basic
    // anchor unshifting in both DirectLeanQr and TwoStackQr.
    let x_dup = Mat::from_fn(24, 3, |i, j| if j < 2 { 1.0 } else { (i as f64) * 0.3 });
    let y_dup: Vec<f64> = (0..24)
        .map(|i| 1e6 + 1.5 * x_dup[(i, 2)] + 0.1 * (i as f64).sin())
        .collect();
    let dir_d = linear::direct_lean_rolling_ols(x_dup.as_ref(), &y_dup, 10, &cfg).unwrap();
    let ts_d = linear::two_stack_rolling_ols(x_dup.as_ref(), &y_dup, 10, &cfg).unwrap();
    assert_eq!(dir_d.rank, ts_d.rank);
    for s in 0..15 {
        assert_eq!(dir_d.rank[s], 2);
        // Sum of duplicate intercept columns + slope must match exactly even if pivot tie breaks.
        let sum_int_dir = dir_d.params[(s, 0)] + dir_d.params[(s, 1)];
        let sum_int_ts = ts_d.params[(s, 0)] + ts_d.params[(s, 1)];
        assert!((sum_int_dir - sum_int_ts).abs() <= 1e-8);
        assert!((dir_d.params[(s, 2)] - ts_d.params[(s, 2)]).abs() <= 1e-11);
        assert!((dir_d.sigma[s] - ts_d.sigma[s]).abs() <= 1e-11);
    }
}

#[test]
fn test_rolling_f5_omit_nan_and_weights() {
    let n = 40usize;
    let w = 10usize;
    let mut x = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => -2.0 + 4.0 * (i as f64) / ((n - 1) as f64),
        _ => ((i as f64) * 0.5).cos(),
    });
    let mut y: Vec<f64> = (0..n)
        .map(|i| 0.7 + 1.4 * x[(i, 1)] - 0.9 * x[(i, 2)] + 0.1 * (i as f64).sin())
        .collect();
    let mut weights: Vec<f64> = (0..n).map(|i| 0.5 + 0.4 * ((i % 5) as f64)).collect();

    y[5] = f64::NAN;
    for i in 14..22 {
        x[(i, 1)] = f64::NAN; // 8 consecutive NaNs inside W=10 -> n_eff=2 <= p=3
    }
    weights[28] = 0.0;

    let cfg = RollingOlsConfig {
        missing_policy: MissingPolicy::Omit,
        weights: Some(weights.clone()),
        min_n_obs: None,
    };
    let dir = linear::direct_lean_rolling_ols(x.as_ref(), &y, w, &cfg).unwrap();
    let ts = linear::two_stack_rolling_ols(x.as_ref(), &y, w, &cfg).unwrap();
    assert_eq!(dir.n_obs, ts.n_obs);
    assert_eq!(dir.rank, ts.rank);

    let mut n_valid = 0usize;
    let mut n_insufficient = 0usize;
    for s in 0..(n - w + 1) {
        if dir.sigma[s].is_nan() {
            assert!(ts.sigma[s].is_nan());
            n_insufficient += 1;
        } else {
            assert!(ts.sigma[s].is_finite());
            n_valid += 1;
            for j in 0..3 {
                assert!((ts.params[(s, j)] - dir.params[(s, j)]).abs() <= 1e-13);
                assert!((ts.std_errors[(s, j)] - dir.std_errors[(s, j)]).abs() <= 1e-13);
            }
            assert!((ts.sigma[s] - dir.sigma[s]).abs() <= 1e-13);
            assert!((ts.r_squared[s] - dir.r_squared[s]).abs() <= 1e-13);

            // Cross-check valid window against independent WlsModel::fit!
            let active_idx: Vec<usize> = (s..(s + w))
                .filter(|&t| {
                    y[t].is_finite()
                        && x[(t, 0)].is_finite()
                        && x[(t, 1)].is_finite()
                        && x[(t, 2)].is_finite()
                        && weights[t] > 0.0
                })
                .collect();
            let xw = Mat::from_fn(active_idx.len(), 3, |r, c| x[(active_idx[r], c)]);
            let yw: Vec<f64> = active_idx.iter().map(|&t| y[t]).collect();
            let ww: Vec<f64> = active_idx.iter().map(|&t| weights[t]).collect();
            let wls = WlsModel::fit(xw.as_ref(), &yw, &ww, None).unwrap();
            for j in 0..3 {
                assert!((ts.params[(s, j)] - wls.coefficients[j]).abs() <= 1e-12);
                assert!((ts.std_errors[(s, j)] - wls.std_errors[j]).abs() <= 1e-12);
            }
            assert!((ts.sigma[s] - wls.sigma).abs() <= 1e-12);
            assert!((ts.r_squared[s] - wls.r_squared).abs() <= 1e-12);
        }
    }
    assert!(n_insufficient > 0 && n_valid > 20);

    // Proportional weight invariance across extreme magnitudes c in {1e-160, 1e-80, 7.5, 1e80, 1e160}.
    for &c_w in &[1e-160_f64, 1e-80, 7.5, 1e80, 1e160] {
        let w_scaled: Vec<f64> = weights.iter().map(|&wi| wi * c_w).collect();
        let cfg_s = RollingOlsConfig {
            missing_policy: MissingPolicy::Omit,
            weights: Some(w_scaled),
            min_n_obs: None,
        };
        let ts_s = linear::two_stack_rolling_ols(x.as_ref(), &y, w, &cfg_s).unwrap();
        let dir_s = linear::direct_lean_rolling_ols(x.as_ref(), &y, w, &cfg_s).unwrap();
        for s in 0..(n - w + 1) {
            if dir.sigma[s].is_nan() {
                assert!(ts_s.sigma[s].is_nan() && dir_s.sigma[s].is_nan());
            } else {
                for j in 0..3 {
                    assert!((ts_s.params[(s, j)] - ts.params[(s, j)]).abs() <= 1e-12);
                    assert!((dir_s.params[(s, j)] - dir.params[(s, j)]).abs() <= 1e-12);
                    assert!((ts_s.std_errors[(s, j)] - ts.std_errors[(s, j)]).abs() <= 1e-12);
                }
                assert!((ts_s.r_squared[s] - ts.r_squared[s]).abs() <= 1e-12);
                let exp_sig = ts.sigma[s] * c_w.sqrt();
                assert!((ts_s.sigma[s] - exp_sig).abs() / exp_sig <= 1e-12);
            }
        }
    }

    // Heterogeneous window response scales (1e-200 window inside O(1) series) must not underflow.
    let x_het = Mat::from_fn(60, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            ((i as f64) * 0.4).sin()
        }
    });
    let y_het: Vec<f64> = (0..60)
        .map(|i| {
            let base = 0.5 + 1.2 * x_het[(i, 1)] + 0.1 * ((i as f64) * 0.9).cos();
            if i < 25 { base * 1e-200 } else { base }
        })
        .collect();
    let cfg_def = RollingOlsConfig::default();
    let dir_h = linear::direct_lean_rolling_ols(x_het.as_ref(), &y_het, 12, &cfg_def).unwrap();
    let ts_h = linear::two_stack_rolling_ols(x_het.as_ref(), &y_het, 12, &cfg_def).unwrap();
    for s in 0..14 {
        assert!(dir_h.sigma[s] > 0.0 && ts_h.sigma[s] > 0.0);
        let rel_sig = (ts_h.sigma[s] - dir_h.sigma[s]).abs() / dir_h.sigma[s];
        assert!(
            rel_sig <= 1e-12,
            "heterogeneous 1e-200 window sigma rel err={rel_sig:e}"
        );
        assert!((ts_h.r_squared[s] - dir_h.r_squared[s]).abs() <= 1e-12);
    }

    // Explicit failure contracts: Raise rejects NaN, Omit rejects +-Inf, Propagate rejected,
    // negative/non-finite weights rejected, invalid min_n_obs rejected.
    assert!(matches!(
        RollingOls::fit(x.as_ref(), &y, w),
        Err(SoError::NonFiniteInput { .. })
    ));
    let mut y_inf = vec![1.0; n];
    y_inf[3] = f64::INFINITY;
    let x_clean = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    assert!(matches!(
        RollingOls::fit_with_config(
            x_clean.as_ref(),
            &y_inf,
            w,
            &RollingOlsConfig {
                missing_policy: MissingPolicy::Omit,
                ..RollingOlsConfig::default()
            },
        ),
        Err(SoError::NonFiniteInput { index: 3, .. })
    ));
    assert!(matches!(
        RollingOls::fit_with_config(
            x_clean.as_ref(),
            &vec![1.0; n],
            w,
            &RollingOlsConfig {
                missing_policy: MissingPolicy::Propagate,
                ..RollingOlsConfig::default()
            },
        ),
        Err(SoError::InvalidInput(_))
    ));
    let mut w_neg = vec![1.0; n];
    w_neg[4] = -0.1;
    assert!(matches!(
        RollingOls::fit_with_config(
            x_clean.as_ref(),
            &vec![1.0; n],
            w,
            &RollingOlsConfig {
                weights: Some(w_neg),
                ..RollingOlsConfig::default()
            },
        ),
        Err(SoError::InvalidInput(_))
    ));
    let mut w_nan = vec![1.0; n];
    w_nan[4] = f64::NAN;
    assert!(matches!(
        RollingOls::fit_with_config(
            x_clean.as_ref(),
            &vec![1.0; n],
            w,
            &RollingOlsConfig {
                weights: Some(w_nan),
                ..RollingOlsConfig::default()
            },
        ),
        Err(SoError::NonFiniteInput { index: 4, .. })
    ));
    assert!(matches!(
        RollingOls::fit_with_config(
            x_clean.as_ref(),
            &vec![1.0; n],
            w,
            &RollingOlsConfig {
                min_n_obs: Some(1),
                ..RollingOlsConfig::default()
            },
        ),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn test_rolling_f6_crossover_parity_and_qr_sufficiency() {
    let mut rng = SoRng::seed(999);
    let cfg = RollingOlsConfig::default();

    // Exact DirectLeanQr == TwoStackQr == RollingOls::fit across crossover W*(p) = max(20, 2*p).
    for &(p, w_star) in &[
        (2usize, 20usize),
        (8usize, 20usize),
        (12usize, 24usize),
        (16usize, 32usize),
    ] {
        let n = w_star + 25;
        let x = Mat::from_fn(
            n,
            p,
            |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
        );
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let mut acc = 1.0 + 0.2 * rng.standard_normal();
                for j in 1..p {
                    acc += ((j as f64) * 0.3 - 0.7) * x[(i, j)];
                }
                acc
            })
            .collect();
        for w in [w_star - 1, w_star, w_star + 1] {
            let hybrid = RollingOls::fit(x.as_ref(), &y, w).unwrap();
            let dir = linear::direct_lean_rolling_ols(x.as_ref(), &y, w, &cfg).unwrap();
            let ts = linear::two_stack_rolling_ols(x.as_ref(), &y, w, &cfg).unwrap();
            assert_eq!(hybrid.rank, dir.rank);
            assert_eq!(dir.rank, ts.rank);
            assert_eq!(hybrid.n_obs, dir.n_obs);
            for s in 0..(n - w + 1) {
                for j in 0..p {
                    assert!((dir.params[(s, j)] - ts.params[(s, j)]).abs() <= 1e-12);
                    assert!((hybrid.params[(s, j)] - dir.params[(s, j)]).abs() <= 1e-12);
                    assert!((dir.std_errors[(s, j)] - ts.std_errors[(s, j)]).abs() <= 1e-12);
                    assert!((hybrid.std_errors[(s, j)] - dir.std_errors[(s, j)]).abs() <= 1e-12);
                }
                assert!((dir.sigma[s] - ts.sigma[s]).abs() <= 1e-12);
                assert!((dir.r_squared[s] - ts.r_squared[s]).abs() <= 1e-12);
            }
        }
    }

    // F6 Second-Order QR Sufficiency witness: identical augmented QR & homoskedastic SE,
    // yet 4x different HC0 slope variance (0.08 vs 0.02).
    let x_f6 = Mat::from_fn(6, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            [-2.0, -1.0, 0.0, 0.0, 1.0, 2.0][i]
        }
    });
    let y1 = [-2.0, -1.0, 0.0, 0.0, 3.0, 6.0];
    let y2 = [-3.0, 0.0, 0.0, 0.0, 4.0, 5.0];
    let r1 = RollingOls::fit(x_f6.as_ref(), &y1, 6).unwrap();
    let r2 = RollingOls::fit(x_f6.as_ref(), &y2, 6).unwrap();
    assert!((r1.params[(0, 0)] - r2.params[(0, 0)]).abs() <= 1e-14);
    assert!((r1.params[(0, 1)] - r2.params[(0, 1)]).abs() <= 1e-14);
    assert!((r1.std_errors[(0, 1)] - r2.std_errors[(0, 1)]).abs() <= 1e-14);
    assert!((r1.sigma[0] - r2.sigma[0]).abs() <= 1e-14);

    let f1_base = OlsModel::fit(x_f6.as_ref(), &y1, None).unwrap();
    let f1 = f1_base
        .with_vcov(
            x_f6.as_ref(),
            &VcovRequest::new(VcovKind::HC0, f1_base.df_resid),
        )
        .unwrap();
    let f2_base = OlsModel::fit(x_f6.as_ref(), &y2, None).unwrap();
    let f2 = f2_base
        .with_vcov(
            x_f6.as_ref(),
            &VcovRequest::new(VcovKind::HC0, f2_base.df_resid),
        )
        .unwrap();
    assert!((f1.vcov[(1, 1)] - 0.08).abs() <= 1e-14);
    assert!((f2.vcov[(1, 1)] - 0.02).abs() <= 1e-14);
}

#[test]
fn test_statsmodels_absorbed_rolling_and_recursive_ls_fixtures() {
    // Absorbed numerical reference fixtures computed with statsmodels 0.15.0:
    //   x = [1, 1..12, sin(0..11)], y = [2.5, 4.1, ..., 24.5].
    let n = 12usize;
    let x = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => (i + 1) as f64,
        _ => (i as f64).sin(),
    });
    let y = [
        2.5, 4.1, 6.8, 8.2, 10.9, 12.1, 14.7, 16.3, 18.4, 20.8, 22.1, 24.5,
    ];

    // 1. statsmodels RollingOLS(window=6) reference parity across both rolling engines.
    let sm_roll_params = [
        [
            0.483_773_374_689_362_4,
            1.985_828_298_163_645_3,
            -0.028_578_919_308_570_316,
        ],
        [
            -0.026_354_686_373_023_78,
            2.110_274_032_539_266,
            0.186_634_789_948_824_63,
        ],
        [
            0.775_339_410_448_108_7,
            1.950_110_651_019_408_2,
            0.019_767_780_731_560_335,
        ],
        [
            0.242_740_989_369_965_8,
            2.028_623_393_033_917,
            -0.131_173_317_463_703_67,
        ],
        [
            0.274_411_462_267_167_06,
            2.034_658_107_142_316,
            -0.096_075_378_017_280_36,
        ],
        [
            0.481_260_722_224_648_8,
            1.989_513_315_013_212_7,
            0.171_156_038_350_211_8,
        ],
        [
            0.865_387_386_598_881_8,
            1.958_169_302_554_967_1,
            -0.033_929_048_126_674_33,
        ],
    ];
    let sm_roll_bse = [
        [
            0.583_668_648_715_057_7,
            0.155_702_814_628_581_32,
            0.373_457_622_899_290_1,
        ],
        [
            0.866_285_941_438_590_1,
            0.189_433_056_069_222_42,
            0.448_395_807_810_891_56,
        ],
        [
            0.588_139_848_564_427_5,
            0.102_665_281_639_297_18,
            0.255_077_183_051_125_9,
        ],
        [
            0.792_207_730_884_038_2,
            0.118_499_122_001_677_16,
            0.286_510_903_782_993_15,
        ],
        [
            1.375_922_545_526_237_2,
            0.182_660_217_307_575_3,
            0.430_534_717_573_760_9,
        ],
        [
            0.754_782_650_589_535_3,
            0.087_579_423_754_571_98,
            0.216_595_608_933_264_74,
        ],
        [
            0.883_797_780_803_477_7,
            0.091_497_011_790_300_97,
            0.223_036_176_306_297_93,
        ],
    ];
    let sm_roll_r2 = [
        0.991_008_128_084_672_5,
        0.991_597_272_703_230_5,
        0.992_047_656_677_457_8,
        0.993_693_928_324_479_7,
        0.993_115_971_505_885_7,
        0.994_914_330_798_101_7,
        0.995_431_288_919_349_1,
    ];
    let sm_roll_ssr: [f64; 7] = [
        0.631_529_137_519_83,
        0.620_905_529_049_284_9,
        0.532_647_955_743_877_1,
        0.441_887_462_542_628_7,
        0.485_278_115_311_761_57,
        0.362_303_073_943_236_96,
        0.310_367_772_745_555_3,
    ];

    let cfg = RollingOlsConfig::default();
    for res in [
        RollingOls::fit(x.as_ref(), &y, 6).unwrap(),
        linear::direct_lean_rolling_ols(x.as_ref(), &y, 6, &cfg).unwrap(),
        linear::two_stack_rolling_ols(x.as_ref(), &y, 6, &cfg).unwrap(),
    ] {
        assert_eq!(res.params.nrows(), 7);
        for s in 0..7 {
            assert_eq!(res.rank[s], 3);
            assert_eq!(res.n_obs[s], 6);
            for j in 0..3 {
                assert!((res.params[(s, j)] - sm_roll_params[s][j]).abs() <= 1e-12);
                assert!((res.std_errors[(s, j)] - sm_roll_bse[s][j]).abs() <= 1e-12);
            }
            assert!((res.r_squared[s] - sm_roll_r2[s]).abs() <= 1e-12);
            let expected_sigma = (sm_roll_ssr[s] / 3.0).sqrt();
            assert!((res.sigma[s] - expected_sigma).abs() <= 1e-12);
        }
    }

    // 2. statsmodels RecursiveLS reference parity.
    let sm_rls_params = [
        [
            -0.296_438_457_318_513_7,
            2.796_438_457_318_514,
            -1.421_841_607_042_048_8,
        ],
        [
            0.402_459_263_099_102_96,
            1.973_331_524_525_831_2,
            0.135_762_606_119_704_8,
        ],
        [
            0.365_387_623_252_125_87,
            2.056_366_595_663_215_3,
            -0.151_915_416_713_691_7,
        ],
        [
            0.483_773_374_689_356_5,
            1.985_828_298_163_644_4,
            -0.028_578_919_308_567_832,
        ],
        [
            0.338_658_172_682_019_14,
            2.033_333_541_693_402,
            0.038_220_136_562_676_34,
        ],
        [
            0.465_345_244_084_606_54,
            1.997_440_184_013_405,
            -0.055_276_804_823_358_24,
        ],
        [
            0.462_170_179_755_520_27,
            1.998_268_549_822_502_3,
            -0.052_891_475_601_941_18,
        ],
        [
            0.384_970_728_462_704_3,
            2.018_656_182_169_904_5,
            -0.038_766_845_530_068_83,
        ],
        [
            0.461_667_597_461_648_4,
            1.996_861_890_456_704_4,
            0.020_388_247_498_491_35,
        ],
        [
            0.450_988_138_945_967_2,
            1.999_805_214_299_903_2,
            0.008_111_945_875_652_019,
        ],
    ];
    let sm_rls_rec_resid = [
        -0.534_843_499_788_978_8,
        0.317_963_739_661_373_3,
        -0.494_338_576_801_225,
        0.206_490_103_172_698_5,
        -0.189_391_373_920_694_7,
        0.008_431_440_210_412_564,
        0.303_547_646_865_980_85,
        -0.401_986_432_221_833_1,
        0.075_701_606_996_594_19,
    ];
    let sm_rls_cusum_sq = [
        0.295_034_744_611_689_44,
        0.399_308_475_289_438_9,
        0.651_348_042_566_228_8,
        0.695_324_293_492_23,
        0.732_319_044_503_079_2,
        0.732_392_364_636_877,
        0.827_425_150_466_616_1,
        0.994_089_422_487_615_9,
        1.0,
    ];

    let rls = RecursiveLs::fit(x.as_ref(), &y).unwrap();
    assert_eq!(rls.start_index, 3);
    for (step, exp_row) in sm_rls_params.iter().enumerate() {
        for (j, &exp_val) in exp_row.iter().enumerate() {
            assert!(
                (rls.params[(step, j)] - exp_val).abs() <= 1e-12,
                "RLS param[{step}, {j}] mismatch"
            );
        }
    }
    for i in 0..9 {
        assert!((rls.recursive_residuals[i] - sm_rls_rec_resid[i]).abs() <= 1e-12);
        assert!((rls.cusum_squares[i] - sm_rls_cusum_sq[i]).abs() <= 1e-12);
    }

    // 3. Exact noiseless fit & constant y edge cases across DirectLeanQr and TwoStackQr.
    let y_exact: Vec<f64> = (0..n)
        .map(|i| 1.25 - 0.5 * x[(i, 1)] + 2.0 * x[(i, 2)])
        .collect();
    for res in [
        linear::direct_lean_rolling_ols(x.as_ref(), &y_exact, 6, &cfg).unwrap(),
        linear::two_stack_rolling_ols(x.as_ref(), &y_exact, 6, &cfg).unwrap(),
    ] {
        for s in 0..7 {
            assert!(res.sigma[s] <= 1e-13);
            assert!((res.r_squared[s] - 1.0).abs() <= 1e-13);
        }
    }
    let y_const = vec![5.0; n];
    for res in [
        linear::direct_lean_rolling_ols(x.as_ref(), &y_const, 6, &cfg).unwrap(),
        linear::two_stack_rolling_ols(x.as_ref(), &y_const, 6, &cfg).unwrap(),
    ] {
        for s in 0..7 {
            assert!((res.params[(s, 0)] - 5.0).abs() <= 1e-13);
            assert!(res.params[(s, 1)].abs() <= 1e-13);
            assert!(res.params[(s, 2)].abs() <= 1e-13);
            assert_eq!(res.sigma[s], 0.0);
            assert_eq!(res.r_squared[s], 1.0);
        }
    }

    // 4. CUSUM structural break detection under Givens-QR RLS.
    let x_brk = Mat::from_fn(40, 2, |i, j| if j == 0 { 1.0 } else { (i as f64) * 0.1 });
    let y_brk: Vec<f64> = (0..40)
        .map(|i| {
            let level = if i < 20 { 1.0 } else { 8.0 };
            level + 0.5 * x_brk[(i, 1)] + 0.1 * ((i as f64) * 1.3).sin()
        })
        .collect();
    let rls_brk = RecursiveLs::fit(x_brk.as_ref(), &y_brk).unwrap();
    assert!(rls_brk.cusum_rejects_5pct);
}

#[test]
fn test_rolling_post_exit_extreme_1e300_spikes_and_opposite_scale_residuals() {
    let mut rng = SoRng::seed(20261217);
    let n = 50usize;
    let z1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let eps: Vec<f64> = (0..n).map(|_| 0.1 * rng.standard_normal()).collect();
    let cfg = RollingOlsConfig::default();

    // 1. X-spike `1e300` at t = 5 alongside `1e-25` regular rows: post-exit windows `start >= 6`
    //    must recover exact rank=2, beta=[3.0, ~2e25], SE, sigma, and R^2 to <= 1e-12.
    let mut x_spike = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { 1e-25 * z1[i] });
    let mut y_xspike: Vec<f64> = (0..n).map(|i| 3.0 + 2.0 * z1[i] + eps[i]).collect();
    x_spike[(5, 1)] = 1e300;
    y_xspike[5] = 3.0;

    for &w in &[20usize, 24usize] {
        let dir = linear::direct_lean_rolling_ols(x_spike.as_ref(), &y_xspike, w, &cfg).unwrap();
        let ts = linear::two_stack_rolling_ols(x_spike.as_ref(), &y_xspike, w, &cfg).unwrap();
        let hyb = RollingOls::fit(x_spike.as_ref(), &y_xspike, w).unwrap();

        for s in 6..(n - w + 1) {
            let ols = OlsModel::fit(
                x_spike
                    .as_ref()
                    .subrows(s, w)
                    .expect("valid rolling window"),
                &y_xspike[s..(s + w)],
                None,
            )
            .unwrap();
            assert_eq!(ols.rank, 2);
            for res in [&dir, &ts, &hyb] {
                assert_eq!(
                    res.rank[s], 2,
                    "false rank drop after X-spike exit at w={w}, s={s}"
                );
                for j in 0..2 {
                    let rel_b = (res.params[(s, j)] - ols.coefficients[j]).abs()
                        / ols.coefficients[j].abs().max(1.0);
                    let rel_se = (res.std_errors[(s, j)] - ols.std_errors[j]).abs()
                        / ols.std_errors[j].abs().max(1.0);
                    assert!(rel_b <= 1e-12, "X-spike post-exit beta rel err={rel_b:e}");
                    assert!(rel_se <= 1e-12, "X-spike post-exit SE rel err={rel_se:e}");
                }
                assert!((res.sigma[s] - ols.sigma).abs() / ols.sigma <= 1e-12);
                assert!((res.r_squared[s] - ols.r_squared).abs() <= 1e-12);
            }
        }
    }

    // 2. Y-spike `1e300` at t = 5 alongside `1e-25` regular responses: post-exit windows
    //    `start >= 6` must retain full 53-bit precision (never flushed to 0.0).
    let x_yspike = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { z1[i] });
    let mut y_yspike: Vec<f64> = (0..n)
        .map(|i| 1e-25 * (3.0 + 2.0 * z1[i] + eps[i]))
        .collect();
    y_yspike[5] = 1e300;

    for &w in &[20usize, 24usize] {
        let dir = linear::direct_lean_rolling_ols(x_yspike.as_ref(), &y_yspike, w, &cfg).unwrap();
        let ts = linear::two_stack_rolling_ols(x_yspike.as_ref(), &y_yspike, w, &cfg).unwrap();
        let hyb = RollingOls::fit(x_yspike.as_ref(), &y_yspike, w).unwrap();

        for s in 6..(n - w + 1) {
            let ols = OlsModel::fit(
                x_yspike
                    .as_ref()
                    .subrows(s, w)
                    .expect("valid rolling window"),
                &y_yspike[s..(s + w)],
                None,
            )
            .unwrap();
            for res in [&dir, &ts, &hyb] {
                assert_eq!(res.rank[s], 2);
                for j in 0..2 {
                    let rel_b = (res.params[(s, j)] - ols.coefficients[j]).abs()
                        / ols.coefficients[j].abs();
                    let rel_se = (res.std_errors[(s, j)] - ols.std_errors[j]).abs()
                        / ols.std_errors[j].abs();
                    assert!(rel_b <= 1e-12, "Y-spike post-exit beta rel err={rel_b:e}");
                    assert!(rel_se <= 1e-12, "Y-spike post-exit SE rel err={rel_se:e}");
                }
                assert!((res.sigma[s] - ols.sigma).abs() / ols.sigma <= 1e-12);
                assert!((res.r_squared[s] - ols.r_squared).abs() <= 1e-12);
            }
        }
    }

    // 3. Opposite-scale window (`x[:, 1] ~ 1e200`, `y ~ 1e-115` => subnormal `beta[1] ~ 1e-315`)
    //    must evaluate residuals in equilibrated O(1) coordinates so sigma & R^2 retain full
    //    precision (zero subnormal mantissa loss).
    let n_opp = 36usize;
    let w_opp = 22usize;
    let x_unit = Mat::from_fn(n_opp, 2, |i, j| if j == 0 { 1.0 } else { z1[i] });
    let y_unit: Vec<f64> = (0..n_opp).map(|i| 3.0 + 2.0 * z1[i] + eps[i]).collect();
    let ref_roll = RollingOls::fit(x_unit.as_ref(), &y_unit, w_opp).unwrap();

    // Include one `O(1)` row at index 0 in x[:, 1] and y so global scaling stays 1.0 (testing
    // window-local equilibrated residual accumulation on post-row-0 windows!).
    let mut x_opp = Mat::from_fn(n_opp, 2, |i, j| if j == 0 { 1.0 } else { 1e200 * z1[i] });
    let mut y_opp: Vec<f64> = (0..n_opp).map(|i| 1e-115 * y_unit[i]).collect();
    x_opp[(0, 1)] = 1e-120;
    y_opp[0] = 1e200;

    let dir_opp = linear::direct_lean_rolling_ols(x_opp.as_ref(), &y_opp, w_opp, &cfg).unwrap();
    let ts_opp = linear::two_stack_rolling_ols(x_opp.as_ref(), &y_opp, w_opp, &cfg).unwrap();
    for s in 1..(n_opp - w_opp + 1) {
        let exp_sig = 1e-115 * ref_roll.sigma[s];
        for res in [&dir_opp, &ts_opp] {
            assert_eq!(res.rank[s], 2);
            let rel_sig = (res.sigma[s] - exp_sig).abs() / exp_sig;
            assert!(
                rel_sig <= 1e-12,
                "opposite-scale sigma rel err={rel_sig:e} at s={s}"
            );
            assert!(
                (res.r_squared[s] - ref_roll.r_squared[s]).abs() <= 1e-12,
                "opposite-scale R^2 err at s={s}"
            );
        }
    }
}

#[test]
fn test_recursive_ls_strict_causal_prefix_invariance() {
    let mut rng = SoRng::seed(20261218);
    let n = 30usize;
    let m = 29usize; // strict prefix length prior to terminal shock at t = 29
    let z1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let eps: Vec<f64> = (0..n).map(|_| 0.1 * rng.standard_normal()).collect();

    // 1. Terminal X-shock `x[(29, 1)] = 1e300` after `1e-25` history:
    //    must succeed AND produce 0-ULP bit-identical prefix vs `RecursiveLs::fit(x[..29], y[..29])`.
    let mut x_xshock = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { 1e-25 * z1[i] });
    let mut y_xshock: Vec<f64> = (0..n).map(|i| 3.0 + 2.0 * z1[i] + eps[i]).collect();
    x_xshock[(29, 1)] = 1e300;
    y_xshock[29] = 3.0;

    let rls_pref_x = RecursiveLs::fit(
        x_xshock
            .as_ref()
            .subrows(0, m)
            .expect("valid rolling window"),
        &y_xshock[..m],
    )
    .unwrap();
    let rls_full_x = RecursiveLs::fit(x_xshock.as_ref(), &y_xshock).unwrap();
    assert_eq!(rls_full_x.start_index, rls_pref_x.start_index);
    assert!(rls_full_x.recursive_residuals.iter().all(|v| v.is_finite()));
    assert!(rls_full_x.cusum.iter().all(|v| v.is_finite()));
    assert!(rls_full_x.cusum_squares.iter().all(|v| v.is_finite()));
    for row in 0..rls_pref_x.params.nrows() {
        for j in 0..2 {
            assert_eq!(
                rls_full_x.params[(row, j)].to_bits(),
                rls_pref_x.params[(row, j)].to_bits(),
                "X-shock broke strict causality at params[{row}, {j}]"
            );
        }
    }
    for i in 0..rls_pref_x.recursive_residuals.len() {
        assert_eq!(
            rls_full_x.recursive_residuals[i].to_bits(),
            rls_pref_x.recursive_residuals[i].to_bits(),
            "X-shock broke strict causality at recursive_residuals[{i}]"
        );
    }

    // 2. Terminal Y-shock `y[29] = 1e300` after `1e-25` history:
    //    must succeed AND produce 0-ULP bit-identical prefix vs `RecursiveLs::fit(x[..29], y[..29])`.
    let x_yshock = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { z1[i] });
    let mut y_yshock: Vec<f64> = (0..n)
        .map(|i| 1e-25 * (3.0 + 2.0 * z1[i] + eps[i]))
        .collect();
    y_yshock[29] = 1e300;

    let rls_pref_y = RecursiveLs::fit(
        x_yshock
            .as_ref()
            .subrows(0, m)
            .expect("valid rolling window"),
        &y_yshock[..m],
    )
    .unwrap();
    let rls_full_y = RecursiveLs::fit(x_yshock.as_ref(), &y_yshock).unwrap();
    assert_eq!(rls_full_y.start_index, rls_pref_y.start_index);
    assert!(rls_full_y.recursive_residuals.iter().all(|v| v.is_finite()));
    for row in 0..rls_pref_y.params.nrows() {
        for j in 0..2 {
            assert_eq!(
                rls_full_y.params[(row, j)].to_bits(),
                rls_pref_y.params[(row, j)].to_bits(),
                "Y-shock broke strict causality at params[{row}, {j}]"
            );
        }
    }
    for i in 0..rls_pref_y.recursive_residuals.len() {
        assert_eq!(
            rls_full_y.recursive_residuals[i].to_bits(),
            rls_pref_y.recursive_residuals[i].to_bits(),
            "Y-shock broke strict causality at recursive_residuals[{i}]"
        );
    }

    // 3. Terminal intercept/shift break on 2^52 dyadic baseline (`x[(29, 0)] = -5.0, y[29] = 1e300`):
    //    causal active_shift unshift must leave prefix 0..29 0-ULP bit-identical!
    let b52 = (1_u64 << 52) as f64;
    let mut x_brk = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { z1[i] });
    let mut y_brk_52: Vec<f64> = (0..n)
        .map(|i| b52 + ((i % 5) as f64) + 2.0 * (((i * 3) % 4) as f64))
        .collect();
    x_brk[(29, 0)] = -5.0;
    y_brk_52[29] = 1e300;

    let rls_pref_b = RecursiveLs::fit(
        x_brk.as_ref().subrows(0, m).expect("valid rolling window"),
        &y_brk_52[..m],
    )
    .unwrap();
    let rls_full_b = RecursiveLs::fit(x_brk.as_ref(), &y_brk_52).unwrap();
    assert_eq!(rls_full_b.start_index, rls_pref_b.start_index);
    assert!(rls_full_b.recursive_residuals.iter().all(|v| v.is_finite()));
    for row in 0..rls_pref_b.params.nrows() {
        for j in 0..2 {
            assert_eq!(
                rls_full_b.params[(row, j)].to_bits(),
                rls_pref_b.params[(row, j)].to_bits(),
                "2^52 shift-break violated causality at params[{row}, {j}]"
            );
        }
    }
    for i in 0..rls_pref_b.recursive_residuals.len() {
        assert_eq!(
            rls_full_b.recursive_residuals[i].to_bits(),
            rls_pref_b.recursive_residuals[i].to_bits(),
            "2^52 shift-break violated causality at recursive_residuals[{i}]"
        );
    }
}

#[test]
fn bootstrap_formula_with_plan_enforces_raw_numeric_contract_and_matches_xy() {
    use so_infer::{ResamplingPlan, Sample};

    let n = 24usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    let x: Vec<f64> = (0..n).map(|i| -2.0 + 0.2 * (i as f64)).collect();
    let z: Vec<f64> = (0..n).map(|i| ((i * 5) % 7) as f64 - 3.0).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.5 + 2.25 * x[i] + 0.4 * z[i] + (((i * 3) % 5) as f64 - 2.0) * 0.1)
        .collect();

    let sample = Sample::new(&ids, None).unwrap();
    let plan = ResamplingPlan::iid(&sample.rows(), 79, 2026).unwrap();
    let table = Table::from_columns(vec![
        ("y".to_owned(), OwnedColumn::F64(y.clone())),
        ("x".to_owned(), OwnedColumn::F64(x.clone())),
        ("z".to_owned(), OwnedColumn::F64(z.clone())),
    ])
    .unwrap();

    // Parity against direct OlsModel::bootstrap_with_plan(...).component(1).
    let b_formula =
        OlsModel::bootstrap_formula_with_plan(&table.as_view(), "y ~ x", "x", &plan).unwrap();
    let x_mat = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x[i] });
    let b_xy = OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y, &plan)
        .unwrap()
        .component(1)
        .unwrap();
    assert!((b_formula.estimate() - b_xy.estimate()).abs() < 1e-14);
    assert!((b_formula.std_error() - b_xy.std_error()).abs() < 1e-14);

    // Rejects offset(...) (no silent drop) and stateful transforms (no frozen preprocessing).
    let err_offset =
        OlsModel::bootstrap_formula_with_plan(&table.as_view(), "y ~ x + offset(z)", "x", &plan)
            .expect_err("offset must be rejected");
    assert!(matches!(err_offset, SoError::UnsupportedOperation(_)));

    let err_scale =
        OlsModel::bootstrap_formula_with_plan(&table.as_view(), "y ~ scale(x)", "scale(x)", &plan)
            .expect_err("scale(x) must be rejected");
    assert!(matches!(err_scale, SoError::UnsupportedOperation(_)));

    let err_interact =
        OlsModel::bootstrap_formula_with_plan(&table.as_view(), "y ~ x:z", "x:z", &plan)
            .expect_err("interaction must be rejected");
    assert!(matches!(err_interact, SoError::UnsupportedOperation(_)));
}

#[test]
fn ridge_rank_deficient_truncates_roundoff_singular_values_at_zero_and_tiny_lambda() {
    let x1 = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x2 = [1.0_f64, -1.0, 2.0, -2.0, 1.0, -1.0];
    let noise = [0.1_f64, -0.2, 0.05, 0.15, -0.1, 0.0];

    // Rank-2 collinear design matrix: col2 = col0 + col1.
    let x = Mat::from_fn(6, 3, |i, j| match j {
        0 => x1[i],
        1 => x2[i],
        2 => x1[i] + x2[i],
        _ => unreachable!(),
    });
    let y: Vec<f64> = (0..6)
        .map(|i| 1.0 + 2.0 * x1[i] + 3.0 * x2[i] + noise[i])
        .collect();

    // Independent numpy.linalg.lstsq(..., rcond=None) oracles.
    let oracle_int_true = 1.010_824_742_268_042_f64;
    let oracle_coef_true = [
        0.331_615_120_274_914_24_f64,
        1.333_676_975_945_017,
        1.665_292_096_219_931,
    ];
    let oracle_rss_true = 0.084_845_360_824_742_41_f64;

    let oracle_coef_false = [
        0.463_135_068_153_655_2_f64,
        1.307_372_986_369_268_7,
        1.770_508_054_522_923_7,
    ];
    let oracle_rss_false = 1.190_176_579_925_649_8_f64;

    // Must match Moore-Penrose limit smoothly at lambda = 0.0, 1e-300, and 1e-35.
    for &lam in &[0.0_f64, 1e-300, 1e-35] {
        let fit_t = RidgeModel::fit(x.as_ref(), &y, lam, true).unwrap();
        let rss_t: f64 = fit_t.residuals.iter().map(|r| r * r).sum();
        assert!(
            (fit_t.intercept - oracle_int_true).abs() < 1e-12,
            "lam={lam:e}: intercept={}",
            fit_t.intercept
        );
        for (j, (&got, &exp)) in fit_t
            .coefficients
            .iter()
            .zip(oracle_coef_true.iter())
            .enumerate()
        {
            assert!(
                (got - exp).abs() < 1e-12,
                "lam={lam:e}, fit_intercept=true, coef[{j}]={got} vs {exp}"
            );
        }
        assert!((rss_t - oracle_rss_true).abs() < 1e-12);
        // Effective df = 1 (intercept) + 2 (true rank) = 3.0 (NOT 4.0!).
        assert!((fit_t.effective_df - 3.0).abs() < 1e-12);
        let expected_gcv_t = (oracle_rss_true / 6.0) / (1.0 - 3.0 / 6.0_f64).powi(2);
        assert!((fit_t.gcv - expected_gcv_t).abs() < 1e-12);
        assert!(fit_t.loocv.is_finite() && fit_t.loocv > 0.0);

        let fit_f = RidgeModel::fit(x.as_ref(), &y, lam, false).unwrap();
        let rss_f: f64 = fit_f.residuals.iter().map(|r| r * r).sum();
        assert_eq!(fit_f.intercept, 0.0);
        for (j, (&got, &exp)) in fit_f
            .coefficients
            .iter()
            .zip(oracle_coef_false.iter())
            .enumerate()
        {
            assert!(
                (got - exp).abs() < 1e-12,
                "lam={lam:e}, fit_intercept=false, coef[{j}]={got} vs {exp}"
            );
        }
        assert!((rss_f - oracle_rss_false).abs() < 1e-12);
        assert!((fit_f.effective_df - 2.0).abs() < 1e-12);
        let expected_gcv_f = (oracle_rss_false / 6.0) / (1.0 - 2.0 / 6.0_f64).powi(2);
        assert!((fit_f.gcv - expected_gcv_f).abs() < 1e-12);
        assert!(fit_f.loocv.is_finite() && fit_f.loocv > 0.0);
    }

    // Extreme-scale full-rank matrices (1e-200 and 1e200) at lambda = 0 must preserve full
    // precision without SVD underflow/overflow or sc^2 underflow -> NaN.
    for &scale in &[1e-200_f64, 1e200] {
        let x_sc = Mat::from_fn(
            6,
            2,
            |i, j| {
                if j == 0 { x1[i] * scale } else { x2[i] * scale }
            },
        );
        let fit_sc = RidgeModel::fit(x_sc.as_ref(), &y, 0.0, true).unwrap();
        assert!(fit_sc.coefficients.iter().all(|v| v.is_finite()));
        assert!(
            (fit_sc.intercept - oracle_int_true).abs() < 1e-11,
            "scale={scale:e}: intercept={} vs {oracle_int_true}",
            fit_sc.intercept
        );
        assert!((fit_sc.effective_df - 3.0).abs() < 1e-12);
    }

    // Large-offset shifted rank-deficient design with non-dyadic column mean (1/6):
    // two-part compensated centering in RidgeSvdCache must preserve exact collinearity
    // (effective_df == 3.0, matching unshifted coefficients and RSS instead of spurious rank 3).
    let x2_nd = [1.0_f64, -1.0, 2.0, -2.0, 1.0, 0.0];
    let y_nd: Vec<f64> = (0..6)
        .map(|i| 1.0 + 2.0 * x1[i] + 3.0 * x2_nd[i] + noise[i])
        .collect();
    let x_nd = Mat::from_fn(6, 3, |i, j| match j {
        0 => x1[i],
        1 => x2_nd[i],
        2 => x1[i] + x2_nd[i],
        _ => unreachable!(),
    });
    let s1 = 2.0_f64.powi(48);
    let s2 = 2.0_f64.powi(46);
    let x_sh = Mat::from_fn(6, 3, |i, j| match j {
        0 => x1[i] + s1,
        1 => x2_nd[i] + s2,
        2 => (x1[i] + x2_nd[i]) + (s1 + s2),
        _ => unreachable!(),
    });
    let fit_nd = RidgeModel::fit(x_nd.as_ref(), &y_nd, 0.0, true).unwrap();
    let fit_sh = RidgeModel::fit(x_sh.as_ref(), &y_nd, 0.0, true).unwrap();
    let rss_nd: f64 = fit_nd.residuals.iter().map(|r| r * r).sum();
    let rss_sh: f64 = fit_sh.residuals.iter().map(|r| r * r).sum();
    assert!(
        (fit_sh.effective_df - 3.0).abs() < 1e-12,
        "shifted collinear effective_df={} (expected 3.0)",
        fit_sh.effective_df
    );
    for (j, (&got, &exp)) in fit_sh
        .coefficients
        .iter()
        .zip(fit_nd.coefficients.iter())
        .enumerate()
    {
        assert!(
            (got - exp).abs() < 1e-11,
            "shifted collinear coef[{j}]={got} vs {exp}"
        );
    }
    assert!(
        (rss_sh - rss_nd).abs() < 1e-11,
        "shifted collinear rss={rss_sh} vs {rss_nd}"
    );
}

#[test]
fn beta_logit_methylation_converges_at_high_precision() {
    // statsmodels 0.15.0 BetaModel on results_meth.y with constant precision.
    let y = [
        0.815, 0.803, 0.803, 0.808, 0.855, 0.813, 0.816, 0.827, 0.829, 0.776, 0.786, 0.822, 0.891,
        0.894, 0.894, 0.869, 0.914, 0.889, 0.885, 0.898, 0.896, 0.860, 0.887, 0.880, 0.936, 0.913,
        0.900, 0.912, 0.935, 0.928, 0.915, 0.916, 0.929, 0.920, 0.916, 0.926,
    ];
    let x = Mat::from_fn(y.len(), 4, |i, j| match j {
        0 => 1.0,
        1 => f64::from(u8::from(matches!(i % 12, 1 | 2 | 4 | 5 | 11))),
        _ => f64::from(u8::from(i / 12 == j - 1)),
    });
    let fit = BetaRegModel::fit(x.as_ref(), &y, &BetaRegConfig::default(), None).unwrap();
    for (b, expected) in fit
        .coefficients
        .iter()
        .zip([1.44128991, 0.06785508, 0.60117258, 0.97818165])
    {
        assert!((b - expected).abs() < 1e-4);
    }
    assert!((fit.phi - 554.896141291067).abs() < 0.01);
}

#[test]
fn ordered_logit_housing_converges_with_repeated_rows() {
    // MASS 7.3-65 polr(Sat ~ Infl + Type + Cont, weights = Freq, data = housing).
    let freq = [
        21, 21, 28, 34, 22, 36, 10, 11, 36, 61, 23, 17, 43, 35, 40, 26, 18, 54, 13, 9, 10, 8, 8,
        12, 6, 7, 9, 18, 6, 7, 15, 13, 13, 7, 5, 11, 14, 19, 37, 17, 23, 40, 3, 5, 23, 78, 46, 43,
        48, 45, 86, 15, 25, 62, 20, 23, 20, 10, 22, 24, 7, 10, 21, 57, 23, 13, 31, 21, 13, 5, 6,
        13,
    ];
    let rows: Vec<_> = freq
        .into_iter()
        .enumerate()
        .flat_map(|(k, n)| std::iter::repeat_n(k, n))
        .collect();
    let y: Vec<_> = rows.iter().map(|k| k % 3).collect();
    let x = Mat::from_fn(rows.len(), 6, |i, j| {
        let k = rows[i];
        let selected = match j {
            0 | 1 => k / 3 % 3 == j + 1,
            2..=4 => k / 9 % 4 == j - 1,
            _ => k >= 36,
        };
        f64::from(u8::from(selected))
    });
    let fit = OrderedModel::fit(
        x.as_ref(),
        &y,
        OrderedLink::Logit,
        &DiscreteConfig::default(),
    )
    .unwrap();
    for (b, expected) in fit.coefficients.iter().chain(&fit.cutpoints).zip([
        0.5663937, 1.2888191, -0.5723501, -0.3661866, -1.0910149, 0.3602841, -0.4961353, 0.6907083,
    ]) {
        assert!((b - expected).abs() < 1e-4);
    }
}

#[test]
fn streaming_twostack_qr_anchor_shift_1e12_matches_batch_qr() {
    // p = 3 => TwoStackQr activates for window > max(20, 2*p) = 20.
    let n = 60usize;
    let p = 3usize;
    let window = 28usize;
    let shift = 1e12_f64;

    let mut rng = SoRng::seed(202_701);
    let x = Mat::from_fn(n, p, |t, j| match j {
        0 => 1.0,
        1 => ((t as f64) * 0.17).sin() + 0.3 * rng.standard_normal(),
        _ => ((t as f64) * 0.29).cos() + 0.4 * rng.standard_normal(),
    });
    // Include an offset jump halfway through so merged blocks carry differing anchors (`right_diff != 0`).
    let y_base: Vec<f64> = (0..n)
        .map(|t| {
            let regime_jump = if t >= n / 2 { 50.0 } else { 0.0 };
            2.5 + regime_jump + 1.3 * x[(t, 1)] - 0.7 * x[(t, 2)] + 0.25 * rng.standard_normal()
        })
        .collect();
    let y_shifted: Vec<f64> = y_base.iter().map(|&v| v + shift).collect();

    let roll = RollingOls::fit(x.as_ref(), &y_shifted, window).unwrap();
    let n_win = n - window + 1;
    assert_eq!(roll.params.shape(), (n_win, p));

    for start in 0..n_win {
        let xw = x.as_ref().subrows(start, window).unwrap();
        // Sterbenz-exact recentering of the actual f64-rounded shifted responses passed to RollingOls.
        let yw_centered: Vec<f64> = y_shifted[start..start + window]
            .iter()
            .map(|&v| v - shift)
            .collect();
        let qr = so_linalg::ColPivQrSolver::factor(xw, None).unwrap();
        let beta_ref = qr
            .solve_ls(so_linalg::col_ref_from_slice(&yw_centered))
            .unwrap();
        let fitted = so_linalg::mat_vec_mul(xw, beta_ref.as_slice()).unwrap();
        let resid: Vec<f64> = yw_centered
            .iter()
            .zip(fitted.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();
        let sigma_ref = so_linalg::l2_norm(&resid) / ((window - p) as f64).sqrt();
        let xtx_inv = qr.xtx_pinv().unwrap();

        // Intercept recovers exact +1e12 shift; slopes, sigma, and SEs match to <= 1e-11 rel.
        let int_rel = (roll.params[(start, 0)] - (beta_ref[0] + shift)).abs() / shift;
        assert!(
            int_rel <= 1e-11,
            "window {start} intercept rel err={int_rel:e}"
        );
        for j in 1..p {
            let rel = (roll.params[(start, j)] - beta_ref[j]).abs() / beta_ref[j].abs().max(1.0);
            assert!(
                rel <= 1e-11,
                "window {start} slope {j} rel err={rel:e}: got {}, ref {}",
                roll.params[(start, j)],
                beta_ref[j]
            );
        }
        let sig_rel = (roll.sigma[start] - sigma_ref).abs() / sigma_ref.max(1.0);
        assert!(sig_rel <= 1e-11, "window {start} sigma rel err={sig_rel:e}");
        for j in 0..p {
            let se_ref = sigma_ref * xtx_inv[(j, j)].sqrt();
            let se_rel = (roll.std_errors[(start, j)] - se_ref).abs() / se_ref.max(1.0);
            assert!(se_rel <= 1e-11, "window {start} se[{j}] rel err={se_rel:e}");
        }
    }
}

#[test]
fn column_pow2_scaling_invariance_hat_diag_and_cr2() {
    // n = 140 > 64 exercises multi-panel blocked Cholesky `row_quad_form_inv_into` hat_diag.
    let n = 140usize;
    let p = 4usize;
    let n_clusters = 10usize;
    let mut rng = SoRng::seed(202_702);

    let x = Mat::from_fn(n, p, |i, j| match j {
        0 => 1.0,
        _ => rng.standard_normal() + 0.15 * ((i % 7) as f64 - 3.0),
    });
    let y: Vec<f64> = (0..n)
        .map(|i| {
            1.2 + 0.8 * x[(i, 1)] - 0.5 * x[(i, 2)] + 0.3 * x[(i, 3)] + 0.7 * rng.standard_normal()
        })
        .collect();
    let clusters: Vec<usize> = (0..n).map(|i| i % n_clusters).collect();

    let fit = OlsModel::fit(x.as_ref(), &y, None).unwrap();
    let qr_ref = so_linalg::ColPivQrSolver::factor(x.as_ref(), None).unwrap();
    let hat_ref = qr_ref.hat_diag().unwrap();

    let mut hat_sum = 0.0_f64;
    for (i, (&h, &hr)) in fit.hat_diag.iter().zip(hat_ref.iter()).enumerate() {
        assert!(
            h >= -1e-13 && h <= 1.0 + 1e-13,
            "hat_diag[{i}] out of [0,1]: {h}"
        );
        assert!(
            (h - hr).abs() <= 1e-13,
            "hat_diag[{i}] mismatch: got {h}, qr ref {hr}"
        );
        hat_sum += h;
    }
    assert!((hat_sum - (p as f64)).abs() <= 1e-12);

    let cr2_base = compute_cr2_vcov(x.as_ref(), &fit.residuals, &clusters, None).unwrap();

    // Rescale columns by exact powers of two across [-300, 300].
    let exps = [0_i32, 300, -300, 150];
    let x_scaled = Mat::from_fn(n, p, |i, j| {
        so_linalg::scale_by_pow2_exp(x[(i, j)], exps[j])
    });
    let fit_scaled = OlsModel::fit(x_scaled.as_ref(), &y, None).unwrap();
    for (i, (&h_sc, &h_base)) in fit_scaled
        .hat_diag
        .iter()
        .zip(fit.hat_diag.iter())
        .enumerate()
    {
        assert!(
            (h_sc - h_base).abs() <= 1e-12,
            "pow2-scaled hat_diag[{i}] drift: {h_sc} vs {h_base}"
        );
    }

    let cr2_scaled =
        compute_cr2_vcov(x_scaled.as_ref(), &fit_scaled.residuals, &clusters, None).unwrap();
    for j in 0..p {
        let t_base = fit.coefficients[j] / cr2_base.std_errors[j];
        let t_scaled = fit_scaled.coefficients[j] / cr2_scaled.std_errors[j];
        let t_rel = (t_scaled - t_base).abs() / t_base.abs().max(1.0);
        assert!(
            t_rel <= 1e-12,
            "CR2 t-stat[{j}] pow2 invariance err={t_rel:e}: {t_scaled} vs {t_base}"
        );
        let df_rel = (cr2_scaled.satterthwaite_df[j] - cr2_base.satterthwaite_df[j]).abs()
            / cr2_base.satterthwaite_df[j].max(1.0);
        assert!(
            df_rel <= 1e-12,
            "CR2 Satterthwaite df[{j}] pow2 invariance err={df_rel:e}"
        );
    }
}

#[test]
fn low_r2_observation_space_refinement_preserves_qr_parity() {
    // Tall-skinny design with equilibrated kappa(X) ~ 200 (accepted by EquilibratedChol)
    // and R^2 ~ 1e-8 (huge orthogonal residual ||r|| ~ 1e4 * ||X beta||).
    let n = 400usize;
    let p = 4usize;
    let mut rng = SoRng::seed(202_703);

    let x = Mat::from_fn(n, p, |i, j| match j {
        0 => 1.0,
        1 => rng.standard_normal(),
        2 => {
            let z = ((i as f64) * 0.13).sin();
            z + 1e-2 * rng.standard_normal()
        }
        _ => {
            // Moderately correlated with col 2 so kappa(X_eq) ~ 200 (< 1e3 guard).
            let z = ((i as f64) * 0.13).sin();
            z + 5e-3 * rng.standard_normal()
        }
    });
    let beta_true = [1.0, -0.5, 0.75, -0.25];
    let signal = so_linalg::mat_vec_mul(x.as_ref(), &beta_true).unwrap();

    // Generate pure noise orthogonalized to X so exact OLS solution equals beta_true while R^2 ~ 1e-8.
    let qr_ref = so_linalg::ColPivQrSolver::factor(x.as_ref(), None).unwrap();
    let raw_noise: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let noise_proj = qr_ref
        .solve_ls(so_linalg::col_ref_from_slice(&raw_noise))
        .unwrap();
    let noise_fit = so_linalg::mat_vec_mul(x.as_ref(), noise_proj.as_slice()).unwrap();
    let mut orth_noise: Vec<f64> = raw_noise
        .iter()
        .zip(noise_fit.iter())
        .map(|(&a, &b)| a - b)
        .collect();
    let sig_norm = so_linalg::l2_norm(&signal);
    let noise_norm = so_linalg::l2_norm(&orth_noise);
    let scale = (1e4 * sig_norm) / noise_norm;
    so_linalg::scal(scale, &mut orth_noise);
    let y: Vec<f64> = signal
        .iter()
        .zip(orth_noise.iter())
        .map(|(&s, &e)| s + e)
        .collect();

    let beta_qr = qr_ref.solve_ls(so_linalg::col_ref_from_slice(&y)).unwrap();

    crate::linear::reset_ols_solver_counts();
    let ols_fit = OlsModel::fit(x.as_ref(), &y, None).unwrap();
    let counts = crate::linear::ols_solver_counts();
    assert!(
        counts.cholesky_attempts > 0 && counts.qr_fallbacks == 0,
        "expected EquilibratedChol fast path with observation-space refinement, got {counts:?}"
    );
    assert!(
        ols_fit.r_squared < 1e-6,
        "expected low-R^2 regime, got R^2={}",
        ols_fit.r_squared
    );

    let glm_fit =
        GlmModel::fit(x.as_ref(), &y, &GlmConfig::new(GlmFamily::Gaussian), None).unwrap();

    for j in 0..p {
        let denom = beta_qr[j].abs().max(1.0);
        let ols_rel = (ols_fit.coefficients[j] - beta_qr[j]).abs() / denom;
        let glm_rel = (glm_fit.coefficients[j] - beta_qr[j]).abs() / denom;
        assert!(
            ols_rel <= 1e-8,
            "low-R^2 OLS beta[{j}] rel err={ols_rel:e}: got {}, qr={}",
            ols_fit.coefficients[j],
            beta_qr[j]
        );
        assert!(
            glm_rel <= 1e-8,
            "low-R^2 GLM beta[{j}] rel err={glm_rel:e}: got {}, qr={}",
            glm_fit.coefficients[j],
            beta_qr[j]
        );
    }
}

#[test]
fn cr2_cluster_dummy_zero_imh_yields_zero_adjustment_matrix() {
    // 6 clusters of size 2 (n = 12). Columns 2 and 3 span cluster 0 completely, so
    // H_{00} = I_2 and I_2 - H_{00} = 0 (up to ~1e-15 roundoff). Absolute 1e-10 cutoff
    // must yield A_0 = 0 instead of blowing up roundoff eigenvalues by 1e7.
    let n = 12usize;
    let p = 4usize;
    let clusters: Vec<usize> = (0..n).map(|i| i / 2).collect();
    let x = Mat::from_fn(n, p, |i, j| match j {
        0 => 1.0,
        1 => (i as f64) * 0.25 - 1.5,
        2 => {
            if i == 0 {
                1.0
            } else {
                0.0
            }
        }
        _ => {
            if i == 1 {
                1.0
            } else {
                0.0
            }
        }
    });
    let y: Vec<f64> = (0..n)
        .map(|i| 2.0 + 0.5 * x[(i, 1)] + if i % 2 == 0 { 0.4 } else { -0.4 })
        .collect();
    let fit = OlsModel::fit(x.as_ref(), &y, None).unwrap();

    // Perturb residuals slightly on cluster 0 to verify A_0 == 0 zeroes cluster 0's contribution.
    let mut resid_a = fit.residuals.clone();
    resid_a[0] = 0.0;
    resid_a[1] = 0.0;
    let mut resid_b = fit.residuals.clone();
    resid_b[0] = 5.0;
    resid_b[1] = -3.0;

    let cr2_a = compute_cr2_vcov(x.as_ref(), &resid_a, &clusters, None).unwrap();
    let cr2_b = compute_cr2_vcov(x.as_ref(), &resid_b, &clusters, None).unwrap();

    for j in 0..p {
        assert!(cr2_a.std_errors[j].is_finite());
        assert!(cr2_b.std_errors[j].is_finite());
        assert!(cr2_a.satterthwaite_df[j].is_finite());
        for i in 0..p {
            assert!(
                (cr2_a.vcov[(i, j)] - cr2_b.vcov[(i, j)]).abs() <= 1e-12,
                "cluster 0 with I - H_00 = 0 must yield A_0 = 0; vcov({i},{j}) differed: {} vs {}",
                cr2_a.vcov[(i, j)],
                cr2_b.vcov[(i, j)]
            );
        }
    }
}

#[test]
fn linear_sandwich_vcov_and_elastic_net_predict_contracts() {
    let n = 40usize;
    let p = 3usize;
    let mut rng = SoRng::seed(202_704);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y: Vec<f64> = (0..n)
        .map(|i| 1.5 - 0.8 * x[(i, 1)] + 1.2 * x[(i, 2)] + 0.5 * rng.standard_normal())
        .collect();
    let clusters: Vec<usize> = (0..n).map(|i| i % 8).collect();
    let weights: Vec<f64> = (0..n).map(|i| 0.5 + (i % 5) as f64).collect();

    let ols = OlsModel::fit(x.as_ref(), &y, None).unwrap();
    for kind in [VcovKind::HC0, VcovKind::HC1, VcovKind::HC2, VcovKind::HC3] {
        let req = VcovRequest::new(kind, ols.df_resid);
        let expected = ols.with_vcov(x.as_ref(), &req).unwrap().vcov;
        let actual =
            compute_linear_sandwich_vcov(x.as_ref(), &ols.residuals, None, kind, None, false)
                .unwrap();
        for i in 0..p {
            for j in 0..p {
                let rel =
                    (actual[(i, j)] - expected[(i, j)]).abs() / expected[(i, j)].abs().max(1.0);
                assert!(rel <= 1e-12, "{kind} mismatch at ({i},{j}): {rel:e}");
            }
        }
    }

    let cl_kind = VcovKind::Clustered {
        groups: 8,
        small_sample_correction: true,
    };
    let cl_expected = ols
        .with_vcov(
            x.as_ref(),
            &VcovRequest::new(cl_kind, ols.df_resid).with_cluster(ClusterSpec::OneWay(&clusters)),
        )
        .unwrap()
        .vcov;
    let cl_actual = compute_linear_sandwich_vcov(
        x.as_ref(),
        &ols.residuals,
        None,
        cl_kind,
        Some(ClusterSpec::OneWay(&clusters)),
        false,
    )
    .unwrap();
    for i in 0..p {
        for j in 0..p {
            let rel = (cl_actual[(i, j)] - cl_expected[(i, j)]).abs()
                / cl_expected[(i, j)].abs().max(1.0);
            assert!(rel <= 1e-12, "Clustered mismatch at ({i},{j}): {rel:e}");
        }
    }

    // Weighted path + negative/non-finite weight rejection.
    let wls = WlsModel::fit(x.as_ref(), &y, &weights, None).unwrap();
    let wls_vcov = compute_linear_sandwich_vcov(
        x.as_ref(),
        &wls.residuals,
        Some(&weights),
        VcovKind::Homoskedastic,
        None,
        false,
    )
    .unwrap();
    for i in 0..p {
        for j in 0..p {
            let rel = (wls_vcov[(i, j)] - wls.vcov[(i, j)]).abs() / wls.vcov[(i, j)].abs().max(1.0);
            assert!(
                rel <= 1e-12,
                "WLS homoskedastic mismatch at ({i},{j}): {rel:e}"
            );
        }
    }
    let mut bad_w = weights.clone();
    bad_w[3] = -1.0;
    assert!(matches!(
        compute_linear_sandwich_vcov(
            x.as_ref(),
            &ols.residuals,
            Some(&bad_w),
            VcovKind::HC0,
            None,
            false,
        ),
        Err(SoError::InvalidInput(_))
    ));
    bad_w[3] = f64::NAN;
    assert!(matches!(
        compute_linear_sandwich_vcov(
            x.as_ref(),
            &ols.residuals,
            Some(&bad_w),
            VcovKind::HC0,
            None,
            false,
        ),
        Err(SoError::NonFiniteInput { .. })
    ));

    // ElasticNetModel::predict contract.
    let x_en = Mat::from_fn(n, 2, |i, j| x[(i, j + 1)]);
    let en_cfg = CoordinateDescentConfig::default();
    let en_fit = ElasticNetModel::fit(x_en.as_ref(), &y, 0.1, &en_cfg).unwrap();
    let preds = ElasticNetModel::predict(&en_fit, x_en.as_ref()).unwrap();
    assert_eq!(preds.len(), n);
    for (i, &pi) in preds.iter().enumerate() {
        let manual =
            en_fit.intercept + x_en[(i, 0)] * en_fit.coef[0] + x_en[(i, 1)] * en_fit.coef[1];
        assert!((pi - manual).abs() <= 1e-13);
    }
    assert!(matches!(
        ElasticNetModel::predict(&en_fit, x.as_ref()),
        Err(SoError::DimensionMismatch { .. })
    ));
    let mut x_nan = x_en.clone();
    x_nan[(0, 0)] = f64::NAN;
    assert!(matches!(
        ElasticNetModel::predict(&en_fit, x_nan.as_ref()),
        Err(SoError::NonFiniteInput { .. })
    ));
}

#[test]
fn solve_ridge_gram_path_parity_permutation_and_pow2_scaling_invariance() {
    let n = 64usize;
    let p = 4usize;
    let mut rng = SoRng::seed(202_705);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let beta_true = [1.5, 0.0, 0.8, -0.6];
    let y: Vec<f64> = (0..n)
        .map(|i| {
            2.25 + (0..p).map(|j| x[(i, j)] * beta_true[j]).sum::<f64>()
                + 0.2 * rng.standard_normal()
        })
        .collect();

    let mut acc = so_optim::GramAccumulator::zeros(p).unwrap();
    let mut row = vec![0.0_f64; p];
    for (i, &yi) in y.iter().enumerate() {
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = x[(i, j)];
        }
        acc.add_row(&row, yi).unwrap();
    }
    let centered = acc.center().unwrap();
    let gram = centered.as_stats();

    let lambdas = [0.0, 1e-4, 0.25, 5.0, 100.0];
    let perm = [3usize, 0, 4, 1, 2];
    let lambdas_perm: Vec<f64> = perm.iter().map(|&idx| lambdas[idx]).collect();

    for non_negative in [false, true] {
        let path = solve_ridge_gram_path(&gram, &lambdas, non_negative).unwrap();
        let path_perm = solve_ridge_gram_path(&gram, &lambdas_perm, non_negative).unwrap();
        assert_eq!(path.len(), lambdas.len());

        for (m, &lam) in lambdas.iter().enumerate() {
            let single = solve_ridge_gram(&gram, lam, non_negative).unwrap();
            let direct = if non_negative {
                RidgeModel::fit_non_negative(x.as_ref(), &y, lam, true).unwrap()
            } else {
                RidgeModel::fit(x.as_ref(), &y, lam, true).unwrap()
            };

            // Bit-exact single-point vs path parity for unconstrained; <= 1e-12 for non-negative.
            if !non_negative {
                assert_eq!(path[m].intercept.to_bits(), single.intercept.to_bits());
                assert_eq!(
                    path[m].effective_df.to_bits(),
                    single.effective_df.to_bits()
                );
                for j in 0..p {
                    assert_eq!(
                        path[m].coefficients[j].to_bits(),
                        single.coefficients[j].to_bits()
                    );
                }
            }
            assert!((path[m].intercept - direct.intercept).abs() <= 1e-11);
            assert!((path[m].effective_df - direct.effective_df).abs() <= 1e-11);
            for j in 0..p {
                assert!(
                    (path[m].coefficients[j] - direct.coefficients[j]).abs() <= 1e-11,
                    "nn={non_negative} lam={lam} coef[{j}] mismatch: {} vs {}",
                    path[m].coefficients[j],
                    direct.coefficients[j]
                );
            }
        }

        // Permutation invariance across lambdas.
        for (pos, &orig_idx) in perm.iter().enumerate() {
            assert!((path_perm[pos].intercept - path[orig_idx].intercept).abs() <= 1e-12);
            assert!((path_perm[pos].effective_df - path[orig_idx].effective_df).abs() <= 1e-12);
            for j in 0..p {
                assert!(
                    (path_perm[pos].coefficients[j] - path[orig_idx].coefficients[j]).abs()
                        <= 1e-12
                );
            }
        }
    }

    // Power-of-two scaling equivariance across extreme scales [1e-70, 1e70] in Gram (s_x = 2^{+-120}).
    for exp_x in [-120_i32, 120] {
        let sx = so_linalg::scale_by_pow2_exp(1.0, exp_x);
        let sy = so_linalg::scale_by_pow2_exp(1.0, -exp_x);
        let xtx_s = Mat::from_fn(p, p, |i, j| gram.xtx[(i, j)] * sx * sx);
        let xty_s: Vec<f64> = gram.xty.iter().map(|&v| v * sx * sy).collect();
        let gram_s = so_optim::GramSufficientStats {
            xtx: xtx_s.as_ref(),
            xty: &xty_s,
            n,
            x_mean: None,
            y_mean: None,
        };
        let gram_unint = so_optim::GramSufficientStats {
            xtx: gram.xtx,
            xty: gram.xty,
            n,
            x_mean: None,
            y_mean: None,
        };
        let lams_base = [0.0, 0.5, 10.0];
        let lams_s: Vec<f64> = lams_base.iter().map(|&l| l * sx * sx).collect();
        for non_negative in [false, true] {
            let base = solve_ridge_gram_path(&gram_unint, &lams_base, non_negative).unwrap();
            let scaled = solve_ridge_gram_path(&gram_s, &lams_s, non_negative).unwrap();
            for m in 0..lams_base.len() {
                for j in 0..p {
                    let recovered = scaled[m].coefficients[j] * sx / sy;
                    let ref_v = base[m].coefficients[j];
                    let err = (recovered - ref_v).abs() / ref_v.abs().max(1.0);
                    assert!(
                        err <= 1e-11,
                        "pow2 scale exp_x={exp_x} nn={non_negative} m={m} j={j}: err={err:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn non_negative_ridge_collinear_active_set_hardening_and_negatives() {
    // Strongly collinear pair rho = 1 - 1e-9 with both true weights strictly positive at lambda = 0.
    let n = 64usize;
    let rho = 1.0 - 1e-9_f64;
    let ortho_scale = (1.0 - rho * rho).sqrt();
    let mut u = vec![0.0_f64; n];
    let mut v = vec![0.0_f64; n];
    for i in 0..n {
        let t = (i as f64 + 0.5) * PI / (n as f64);
        u[i] = t.cos();
        v[i] = (2.0 * t).cos();
    }
    // Orthonormalize u and v exactly.
    let u_norm = so_linalg::l2_norm(&u);
    so_linalg::scal(1.0 / u_norm, &mut u);
    let uv = so_linalg::dot(&u, &v).unwrap();
    so_linalg::axpy(-uv, &u, &mut v).unwrap();
    let v_norm = so_linalg::l2_norm(&v);
    so_linalg::scal(1.0 / v_norm, &mut v);

    let x = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            u[i]
        } else {
            rho * u[i] + ortho_scale * v[i]
        }
    });
    let y: Vec<f64> = (0..n).map(|i| 2.0 * x[(i, 0)] + 3.0 * x[(i, 1)]).collect();

    let g = so_linalg::gram_xtx(x.as_ref()).unwrap();
    let c = so_linalg::mat_vec_mul(x.as_ref().transpose(), &y).unwrap();
    let gram = so_optim::GramSufficientStats {
        xtx: g.as_ref(),
        xty: &c,
        n,
        x_mean: None,
        y_mean: None,
    };

    let fit_gram = solve_ridge_gram(&gram, 0.0, true).unwrap();
    assert!(fit_gram.converged);
    assert!(fit_gram.coefficients.iter().all(|&b| b >= 0.0));
    let grad = {
        let mut g_b = so_linalg::mat_vec_mul(g.as_ref(), &fit_gram.coefficients).unwrap();
        so_linalg::axpy(-1.0, &c, &mut g_b).unwrap();
        g_b
    };
    let c_scale = so_linalg::inf_norm(&c).max(1.0);
    for j in 0..2 {
        assert!(
            grad[j] >= -1e-11 * c_scale,
            "KKT dual feasibility failed at {j}: grad={}",
            grad[j]
        );
        assert!(
            (fit_gram.coefficients[j] * grad[j]).abs() <= 1e-11 * c_scale,
            "KKT complementarity failed at {j}"
        );
    }

    // Exact consistency with RidgeModel::fit_non_negative and RidgeModel::fit_cv_with_options.
    let fit_direct = RidgeModel::fit_non_negative(x.as_ref(), &y, 0.0, false).unwrap();
    for j in 0..2 {
        assert!((fit_direct.coefficients[j] - fit_gram.coefficients[j]).abs() <= 1e-11);
    }
    let cv_nn = RidgeModel::fit_cv_with_options(
        x.as_ref(),
        &y,
        Some(&[1.0, 0.0]),
        RidgeCvCriterion::Gcv,
        false,
        true,
    )
    .unwrap();
    assert_eq!(cv_nn.lambdas.len(), 2);

    // Synthetic inconsistent zero-penalty non-negative system: G = [[1,-1],[-1,1]], c = [1, 1], lambda = 0 -> SingularMatrix.
    let g_bad = mat_from_row_major(&[1.0, -1.0, -1.0, 1.0], 2, 2).unwrap();
    let c_bad = [1.0, 1.0];
    let gram_bad = so_optim::GramSufficientStats {
        xtx: g_bad.as_ref(),
        xty: &c_bad,
        n: 4,
        x_mean: None,
        y_mean: None,
    };
    assert!(matches!(
        solve_ridge_gram(&gram_bad, 0.0, true),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        solve_ridge_gram_path(&gram_bad, &[1.0, 0.0], true),
        Err(SoError::SingularMatrix(_))
    ));

    // Invalid lambda & default_ridge_lambdas boundary contracts.
    assert!(matches!(
        solve_ridge_gram_path(&gram, &[], false),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        solve_ridge_gram_path(&gram, &[-1.0], false),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        solve_ridge_gram_path(&gram, &[f64::NAN], false),
        Err(SoError::NonFiniteInput { .. })
    ));

    let grid = default_ridge_lambdas(10.0, 20).unwrap();
    assert_eq!(grid.len(), 20);
    assert!((grid[0] - 1000.0).abs() <= 1e-11);
    assert!((grid[19] - 1e-4).abs() <= 1e-15);
    assert!(grid.windows(2).all(|w| w[0] >= w[1]));
    assert!(
        default_ridge_lambdas(0.0, 10)
            .unwrap()
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
    );
    assert!(
        default_ridge_lambdas(1e308, 10)
            .unwrap()
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
    );
    assert!(
        default_ridge_lambdas(1e-308, 10)
            .unwrap()
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
    );
    assert!(matches!(
        default_ridge_lambdas(-1.0, 10),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        default_ridge_lambdas(1.0, 0),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        default_ridge_lambdas(f64::NAN, 10),
        Err(SoError::NonFiniteInput { .. })
    ));

    // RidgeModel::fit_cv_with_options preserves ascending default lambda grid order (both paths).
    for non_negative in [false, true] {
        let cv = RidgeModel::fit_cv_with_options(
            x.as_ref(),
            &y,
            None,
            RidgeCvCriterion::Gcv,
            true,
            non_negative,
        )
        .unwrap();
        assert_eq!(cv.lambdas.len(), 60);
        assert!(cv.lambdas.windows(2).all(|w| w[0] <= w[1]));
        assert!(cv.lambdas[0] < cv.lambdas[59]);
    }
}

#[test]
fn phase_c_75_logit_stage_fit_and_predict_subnormal_underflow_counterexamples() {
    // Finding #1a: exact score entry = 2.5e-324 < 2^-1075 at it=0 must not abort LogitModel::fit_stage.
    let ids4 = [0_i64, 1, 2, 3];
    let sample4 = so_infer::Sample::new(&ids4, None).unwrap();
    let rows4 = sample4.rows();
    let x4 = mat_from_row_major(
        &[1.0, 1.0, 1.0, 1.0, 1.0, f64::from_bits(1), 1.0, 0.0],
        4,
        2,
    )
    .unwrap();
    let y4 = [1.0, 0.0, 1.0, 0.0];
    let stage4 = LogitModel::fit_stage(&rows4, x4.as_ref(), &y4, "logit_sub_score").unwrap();
    let pred4 = stage4.predict(&rows4, x4.as_ref()).unwrap();
    assert!(pred4.values().iter().all(|v| v.is_finite()));

    // Finding #1b: LogitStage::predict on subnormal x_eval yielding 0 < |eta| < 2^-1075 must return p = 0.5.
    // Exact finite non-separated MLE: 5 rows x1=+1 (3 ones, 2 zeros) & 5 rows x1=-1 (2 ones, 3 zeros)
    // => beta = [0, ln(1.5) ~= 0.4055], so |beta_1 * f64::from_bits(1)| ~= 2.0e-324 < 2^-1075.
    let ids10: [i64; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    let sample10 = so_infer::Sample::new(&ids10, None).unwrap();
    let rows10 = sample10.rows();
    let x10 = mat_from_row_major(
        &[
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0,
            -1.0, 1.0, -1.0,
        ],
        10,
        2,
    )
    .unwrap();
    let y10 = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    let stage10 = LogitModel::fit_stage(&rows10, x10.as_ref(), &y10, "logit_sub_pred").unwrap();
    let eval_row = sample10.select(&[0_i64]).unwrap();
    let x_eval = mat_from_row_major(&[0.0, f64::from_bits(1)], 1, 2).unwrap();
    let pred_sub = stage10.predict(&eval_row, x_eval.as_ref()).unwrap();
    assert!((pred_sub.values()[0] - 0.5).abs() <= 1e-15);
}

#[test]
fn phase_c_75_gam_lmm_and_cr2_subnormal_quad_form_and_dot_underflow() {
    // Finding #2a: GamModel::fit on nearly constant y_i = 1.0 + 1e-170 * sin(i) must not fail
    // with NumericalInstability when smooth penalty b^T P b underflows < 2^-1075.
    let n = 20usize;
    let x_smooth: Vec<f64> = (0..n).map(|i| (i as f64) / ((n - 1) as f64)).collect();
    let y_flat: Vec<f64> = (0..n).map(|i| 1.0 + 1e-170 * (i as f64).sin()).collect();
    let gam = GamModel::fit(
        &[&x_smooth],
        &y_flat,
        GlmFamily::Gaussian,
        &GamConfig::default(),
    )
    .unwrap();
    assert!(
        gam.fitted
            .iter()
            .all(|v| v.is_finite() && (v - 1.0).abs() < 1e-10)
    );

    // Finding #2b: LmmModel::fit with q = 1 at y scale 1e-170 must not crash on quad_form underflow.
    let n_lmm = 24usize;
    let groups: Vec<usize> = (0..n_lmm).map(|i| i / 4).collect();
    let x_lmm = Mat::from_fn(n_lmm, 2, |i, j| if j == 0 { 1.0 } else { (i as f64) * 0.1 });
    let z_lmm = Mat::from_fn(n_lmm, 1, |_, _| 1.0);
    let y_lmm: Vec<f64> = (0..n_lmm)
        .map(|i| {
            let g_eff = ((groups[i] as f64) - 2.5) * 0.5;
            let eps = ((i % 4) as f64 - 1.5) * 0.25;
            (1.0 + 0.5 * x_lmm[(i, 1)] + g_eff + eps) * 1e-170
        })
        .collect();
    let lmm = LmmModel::fit(
        x_lmm.as_ref(),
        &y_lmm,
        z_lmm.as_ref(),
        &groups,
        &LmmConfig::default(),
        None,
    )
    .unwrap();
    assert!(lmm.beta.iter().all(|v| v.is_finite()));
    assert!(lmm.r2_marginal.is_finite() && lmm.r2_conditional.is_finite());
}

#[test]
fn phase_c_75_compensated_intercept_overflow_and_debiased_lasso_guards() {
    // Finding #3a: x_mean * coef overflow in compensated_intercept must return NumericalInstability
    // rather than silently returning Ok with intercept = NaN.
    let xtx = mat_from_row_major(&[1.0], 1, 1).unwrap();
    let xty = [1e200_f64];
    let xm = [1e200_f64];
    let gram = so_optim::GramSufficientStats {
        xtx: xtx.as_ref(),
        xty: &xty,
        n: 2,
        x_mean: Some(&xm),
        y_mean: Some(0.0),
    };
    assert!(matches!(
        solve_ridge_gram_path(&gram, &[0.0], false),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        solve_ridge_gram(&gram, 0.0, false),
        Err(SoError::NumericalInstability(_))
    ));

    // Finding #3b: DebiasedLasso::fit at n = 512 with collinear features (vanished nodewise
    // residual variance ~ 1e-340) must return SingularMatrix, not NumericalInstability.
    let n = 512usize;
    let mut rng = SoRng::seed(202_706);
    let x = Mat::from_fn(n, 2, |i, j| {
        let base = ((i as f64) * 0.17).sin();
        if j == 0 {
            base
        } else {
            base + 1e-170 * ((i as f64) * 0.31).cos()
        }
    });
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * x[(i, 0)] + 0.1 * rng.standard_normal())
        .collect();
    let cfg = DebiasedLassoConfig {
        lambda_init: Some(0.05),
        lambda_nodewise: Some(0.0),
        ..DebiasedLassoConfig::default()
    };
    assert!(matches!(
        DebiasedLasso::fit(x.as_ref(), &y, &cfg, None),
        Err(SoError::SingularMatrix(_))
    ));
}

#[test]
fn phase_c_84_sandwich_vcov_subnormal_score_gram_xtx_underflow() {
    // Phase C #84 Finding #2: noiseless 1e-155 OLS and subnormal score matrices must not crash
    // in gram_xtx(scores) / gram_xtx(group_sums) when score inner products underflow < 2^-1075.
    let n = 24usize;
    let x = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            ((i as f64) * 0.37).sin() + 0.25 * (i as f64)
        }
    });
    let y: Vec<f64> = (0..n).map(|i| (1.0 + 2.0 * x[(i, 1)]) * 1e-155).collect();
    let clusters: Vec<usize> = (0..n).map(|i| i / 4).collect();
    let time_ids: Vec<usize> = (0..n).map(|i| i % 4).collect();

    let fit = OlsModel::fit(x.as_ref(), &y, None).unwrap();
    for kind in [
        VcovKind::HC0,
        VcovKind::HC1,
        VcovKind::HC3,
        VcovKind::HAC {
            kernel: HacKernel::Bartlett,
            lags: Some(2),
            small_sample_correction: false,
        },
        VcovKind::Bootstrap {
            n_boot: 32,
            seed: 42,
        },
    ] {
        let req = VcovRequest::new(kind, fit.df_resid);
        let updated = fit.with_vcov(x.as_ref(), &req).unwrap();
        assert!(
            updated
                .std_errors
                .iter()
                .all(|&s| s.is_finite() && s >= 0.0)
        );
    }

    let req_1w = VcovRequest::new(
        VcovKind::Clustered {
            groups: 6,
            small_sample_correction: true,
        },
        fit.df_resid,
    )
    .with_cluster(ClusterSpec::OneWay(&clusters));
    let f_1w = fit.with_vcov(x.as_ref(), &req_1w).unwrap();
    assert!(f_1w.std_errors.iter().all(|&s| s.is_finite() && s >= 0.0));

    let req_2w = VcovRequest::new(
        VcovKind::Clustered {
            groups: 6,
            small_sample_correction: true,
        },
        fit.df_resid,
    )
    .with_cluster(ClusterSpec::MultiWay(vec![&clusters, &time_ids]));
    let f_2w = fit.with_vcov(x.as_ref(), &req_2w).unwrap();
    assert!(f_2w.std_errors.iter().all(|&s| s.is_finite() && s >= 0.0));

    let req_dk = VcovRequest::new(VcovKind::DriscollKraay { lags: Some(1) }, fit.df_resid)
        .with_cluster(ClusterSpec::DriscollKraay {
            time_ids: &time_ids,
            lags: Some(1),
        });
    let f_dk = fit.with_vcov(x.as_ref(), &req_dk).unwrap();
    assert!(f_dk.std_errors.iter().all(|&s| s.is_finite() && s >= 0.0));

    // Direct subnormal score matrix (including smallest positive subnormal) -> exact 0 meat, finite vcov.
    let bread = Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 0.0 });
    let sub_scores = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            f64::from_bits(1) * if i % 2 == 0 { 1.0 } else { -1.0 }
        } else {
            1e-170 * ((i as f64) + 1.0)
        }
    });
    let v_hc1 = compute_sandwich_vcov(
        bread.as_ref(),
        sub_scores.as_ref(),
        &VcovRequest::new(VcovKind::HC1, (n - 2) as f64),
    )
    .unwrap();
    let v_cl = compute_sandwich_vcov(
        bread.as_ref(),
        sub_scores.as_ref(),
        &VcovRequest::new(
            VcovKind::Clustered {
                groups: 6,
                small_sample_correction: true,
            },
            (n - 2) as f64,
        )
        .with_cluster(ClusterSpec::OneWay(&clusters)),
    )
    .unwrap();
    for v in [&v_hc1, &v_cl] {
        for r in 0..2 {
            for c in 0..2 {
                assert!(v[(r, c)].is_finite() && v[(r, c)].abs() <= 1e-300);
            }
        }
    }

    // Negative test: overflow-scale scores must still fail closed with NumericalInstability.
    let huge_scores = Mat::from_fn(n, 2, |_, _| 1e200);
    assert!(matches!(
        compute_sandwich_vcov(
            bread.as_ref(),
            huge_scores.as_ref(),
            &VcovRequest::new(VcovKind::HC1, (n - 2) as f64),
        ),
        Err(SoError::NumericalInstability(_))
    ));
}

#[test]
fn mnlogit_multiseed_reliability_kkt_scale_shift_and_adversarial_guards() {
    let cfg = DiscreteConfig::default();
    let p = 8usize;
    let k = 3usize;

    // 1. Multi-seed stress sweep across 30 seeds (25 at N=2,000 + 5 at N=10,000, p=8, K=3):
    //    100% must converge cleanly in <= 15 iterations with exact zero-score KKT condition.
    for seed_idx in 0..30u64 {
        let n = if seed_idx < 25 {
            2_000usize
        } else {
            10_000usize
        };
        let mut rng = SoRng::seed(1_000 + seed_idx);
        let x = Mat::from_fn(
            n,
            p,
            |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
        );
        let mut b_true = vec![0.0_f64; (k - 1) * p];
        for slot in &mut b_true {
            *slot = 0.35 * rng.standard_normal();
        }
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let mut l1 = 0.0_f64;
            let mut l2 = 0.0_f64;
            for j in 0..p {
                l1 += x[(i, j)] * b_true[j];
                l2 += x[(i, j)] * b_true[p + j];
            }
            let m = 0.0_f64.max(l1).max(l2);
            let e0 = (-m).exp();
            let e1 = (l1 - m).exp();
            let e2 = (l2 - m).exp();
            let inv_z = 1.0 / (e0 + e1 + e2);
            let u = rng.next_f64();
            y.push(if u < e0 * inv_z {
                0
            } else if u < (e0 + e1) * inv_z {
                1
            } else {
                2
            });
        }

        let fit = MultinomialLogit::fit(x.as_ref(), &y, k, &cfg).unwrap();
        assert!(
            fit.converged,
            "MNLogit failed to converge on seed {seed_idx} (N={n})"
        );
        assert!(
            fit.iterations <= 15,
            "MNLogit took {} iterations on seed {seed_idx} (expected <= 15)",
            fit.iterations
        );

        // Independent textbook score verification matching `solve_mnlogit_objective`'s
        // `1/N`-scaled tolerance `(grad_tol / N).max(1e-12)` (with 2x margin for unstandardization).
        let mut score_inf = 0.0_f64;
        let probs = fit.predict_proba(x.as_ref()).unwrap();
        for c in 0..(k - 1) {
            for j in 0..p {
                let mut acc = so_special::NeumaierSum::new();
                for (i, &yi) in y.iter().enumerate() {
                    let target = if yi == c + 1 { 1.0 } else { 0.0 };
                    acc.add(x[(i, j)] * (probs[(i, c + 1)] - target));
                }
                score_inf = score_inf.max((acc.sum() / (n as f64)).abs());
            }
        }
        let kkt_tol = (2.0 * cfg.optim.grad_tol / (n as f64)).max(2e-12);
        assert!(
            score_inf <= kkt_tol,
            "MNLogit seed {seed_idx} (N={n}) KKT score_inf/N = {score_inf:.3e} > {kkt_tol:.3e}"
        );
        for c in 0..(k - 1) {
            for j in 0..p {
                assert!(fit.std_errors[(c, j)].is_finite() && fit.std_errors[(c, j)] > 0.0);
            }
        }
    }

    // 2. Extreme shift (+1e7) and scale (1e6 and 1e-6) invariance + ridge penalty path.
    let mut rng = SoRng::seed(42_001);
    let n_s = 300usize;
    let x_base = Mat::from_fn(
        n_s,
        3,
        |_, j| {
            if j == 0 { 1.0 } else { rng.standard_normal() }
        },
    );
    let mut y_s = Vec::with_capacity(n_s);
    for i in 0..n_s {
        let l1 = 0.2 + 0.8 * x_base[(i, 1)] - 0.5 * x_base[(i, 2)];
        let l2 = -0.3 - 0.6 * x_base[(i, 1)] + 0.9 * x_base[(i, 2)];
        let m = 0.0_f64.max(l1).max(l2);
        let z = (-m).exp() + (l1 - m).exp() + (l2 - m).exp();
        let u = rng.next_f64();
        y_s.push(if u < (-m).exp() / z {
            0
        } else if u < ((-m).exp() + (l1 - m).exp()) / z {
            1
        } else {
            2
        });
    }
    let scale1 = 1e6_f64;
    let scale2 = 1e-6_f64;
    let x_shifted = Mat::from_fn(n_s, 3, |i, j| match j {
        0 => 1.0,
        1 => 1e7 + scale1 * x_base[(i, 1)],
        _ => scale2 * x_base[(i, 2)],
    });
    let f_base = MultinomialLogit::fit(x_base.as_ref(), &y_s, 3, &cfg).unwrap();
    let f_shift = MultinomialLogit::fit(x_shifted.as_ref(), &y_s, 3, &cfg).unwrap();
    assert!((f_base.log_likelihood - f_shift.log_likelihood).abs() <= 1e-8);
    for c in 0..2 {
        assert!(
            (f_shift.coefficients[(c, 1)] * scale1 - f_base.coefficients[(c, 1)]).abs() <= 1e-6
        );
        assert!(
            (f_shift.coefficients[(c, 2)] * scale2 - f_base.coefficients[(c, 2)]).abs() <= 1e-6
        );
        assert!((f_shift.std_errors[(c, 1)] * scale1 - f_base.std_errors[(c, 1)]).abs() <= 1e-6);
        assert!((f_shift.std_errors[(c, 2)] * scale2 - f_base.std_errors[(c, 2)]).abs() <= 1e-6);
    }

    let ridge_cfg = DiscreteConfig {
        ridge: 0.5,
        ..DiscreteConfig::default()
    };
    let f_ridge = MultinomialLogit::fit(x_base.as_ref(), &y_s, 3, &ridge_cfg).unwrap();
    assert!(f_ridge.converged);
    assert!(f_ridge.log_likelihood <= f_base.log_likelihood + 1e-10);

    // 3. Adversarial guards: separation, collinearity, NaN/Inf rejection.
    let n_sep = 24usize;
    let x_sep = Mat::from_fn(
        n_sep,
        2,
        |i, j| {
            if j == 0 { 1.0 } else { (i as f64) - 11.5 }
        },
    );
    let y_sep: Vec<usize> = (0..n_sep)
        .map(|i| {
            if i < 8 {
                0
            } else if i < 16 {
                1
            } else {
                2
            }
        })
        .collect();
    assert!(matches!(
        MultinomialLogit::fit(x_sep.as_ref(), &y_sep, 3, &cfg),
        Err(SoError::NumericalInstability(_))
    ));

    let x_col = Mat::from_fn(n_s, 3, |i, j| match j {
        0 => 1.0,
        1 => x_base[(i, 1)],
        _ => 2.0 * x_base[(i, 1)],
    });
    assert!(matches!(
        MultinomialLogit::fit(x_col.as_ref(), &y_s, 3, &cfg),
        Err(SoError::SingularMatrix(_))
    ));

    let mut x_nan = x_base.clone();
    x_nan[(5, 1)] = f64::NAN;
    assert!(matches!(
        MultinomialLogit::fit(x_nan.as_ref(), &y_s, 3, &cfg),
        Err(SoError::NonFiniteInput { .. })
    ));
    let mut x_inf = x_base.clone();
    x_inf[(5, 2)] = f64::INFINITY;
    assert!(matches!(
        MultinomialLogit::fit(x_inf.as_ref(), &y_s, 3, &cfg),
        Err(SoError::NonFiniteInput { .. })
    ));
}

#[test]
fn negbin_nb2_damped_newton_kkt_scale_shift_and_adversarial_guards() {
    use so_dist::{ContinuousDist, DiscreteDist};

    let cfg = DiscreteConfig::default();
    let mut rng = SoRng::seed(42_002);
    let n = 1_200usize;
    let p = 5usize;
    let x = Mat::from_fn(n, p, |_, j| {
        if j == 0 {
            1.0
        } else {
            0.5 * rng.standard_normal()
        }
    });
    let beta_true = [0.8, 0.5, -0.35, 0.25, -0.2];
    let alpha_true = 0.55_f64;
    let r_true = 1.0 / alpha_true;
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let eta: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
        let mu = eta.exp();
        // Gamma-Poisson mixture for exact NB2 counts.
        let gamma_rate = so_dist::Gamma::new(r_true, r_true / mu)
            .unwrap()
            .sample(&mut rng);
        let cnt = so_dist::Poisson::new(gamma_rate.max(1e-12))
            .unwrap()
            .sample(&mut rng) as f64;
        y.push(cnt);
    }

    let fit = NegBinModel::fit(x.as_ref(), &y, &cfg).unwrap();
    assert!(fit.converged);
    assert!(
        fit.iterations <= 20,
        "NB2 damped Newton took {} iterations (expected <= 20)",
        fit.iterations
    );
    assert!((fit.alpha - alpha_true).abs() < 0.15);
    assert!(fit.alpha_std_error > 0.0 && fit.alpha_std_error.is_finite());
    assert!(fit.std_errors.iter().all(|&s| s > 0.0 && s.is_finite()));

    // Independent textbook NB2 score KKT verification (d(-ll)/d(beta) / N and d(-ll)/d(phi) / N).
    let r_hat = 1.0 / fit.alpha;
    let mut max_score = 0.0_f64;
    let mut g_phi = 0.0_f64;
    let mut g_beta = vec![0.0_f64; p];
    for (i, &yi) in y.iter().enumerate() {
        let eta: f64 = (0..p).map(|j| x[(i, j)] * fit.coefficients[j]).sum();
        let mu = eta.exp();
        let g_eta = (mu - yi) / (1.0 + fit.alpha * mu);
        for j in 0..p {
            g_beta[j] += x[(i, j)] * g_eta;
        }
        let dll_dphi = yi - r_hat * (so_special::digamma(yi + r_hat) - so_special::digamma(r_hat))
            + r_hat * ((fit.alpha * mu).ln_1p() - (fit.alpha * mu) / (1.0 + fit.alpha * mu))
            - yi * (fit.alpha * mu) / (1.0 + fit.alpha * mu);
        g_phi -= dll_dphi;
    }
    for &gb in &g_beta {
        max_score = max_score.max((gb / (n as f64)).abs());
    }
    max_score = max_score.max((g_phi / (n as f64)).abs());
    assert!(
        max_score <= 1e-10,
        "NB2 KKT score_inf/N = {max_score:.3e} > 1e-10"
    );

    // Shift (+1e7) and scale (1e6 / 1e-6) invariance.
    let s1 = 1e6_f64;
    let s2 = 1e-6_f64;
    let x_scaled = Mat::from_fn(n, p, |i, j| match j {
        1 => 1e7 + s1 * x[(i, 1)],
        2 => s2 * x[(i, 2)],
        _ => x[(i, j)],
    });
    let fit_s = NegBinModel::fit(x_scaled.as_ref(), &y, &cfg).unwrap();
    assert!((fit_s.log_likelihood - fit.log_likelihood).abs() <= 1e-7);
    assert!((fit_s.alpha - fit.alpha).abs() <= 1e-7);
    assert!((fit_s.alpha_std_error - fit.alpha_std_error).abs() <= 1e-7);
    assert!((fit_s.coefficients[1] * s1 - fit.coefficients[1]).abs() <= 1e-6);
    assert!((fit_s.coefficients[2] * s2 - fit.coefficients[2]).abs() <= 1e-6);
    assert!((fit_s.std_errors[1] * s1 - fit.std_errors[1]).abs() <= 1e-6);
    assert!((fit_s.std_errors[2] * s2 - fit.std_errors[2]).abs() <= 1e-6);

    // Large counts (including y > 300) converge cleanly.
    let mut y_big = y.clone();
    y_big[0] = 350.0;
    y_big[1] = 600.0;
    let fit_big = NegBinModel::fit(x.as_ref(), &y_big, &cfg).unwrap();
    assert!(fit_big.converged && fit_big.alpha > 0.0 && fit_big.log_likelihood.is_finite());

    // Adversarial: underdispersed counts -> NumericalInstability (Poisson boundary).
    let n_u = 80usize;
    let x_u = Mat::from_fn(n_u, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            (i as f64) / (n_u as f64)
        }
    });
    let y_u: Vec<f64> = (0..n_u).map(|i| 1.0 + ((i / 20) as f64)).collect();
    assert!(matches!(
        NegBinModel::fit(x_u.as_ref(), &y_u, &cfg),
        Err(SoError::NumericalInstability(_))
    ));

    // Adversarial: collinear design, negative counts, NaN/Inf.
    let x_col = Mat::from_fn(n_u, 3, |i, j| match j {
        0 => 1.0,
        1 => x_u[(i, 1)],
        _ => 3.0 * x_u[(i, 1)],
    });
    assert!(matches!(
        NegBinModel::fit(x_col.as_ref(), &y_u, &cfg),
        Err(SoError::SingularMatrix(_))
    ));
    let mut y_neg = y[..n_u].to_vec();
    y_neg[0] = -1.0;
    assert!(matches!(
        NegBinModel::fit(x_u.as_ref(), &y_neg, &cfg),
        Err(SoError::InvalidInput(_))
    ));
    let mut y_nan = y[..n_u].to_vec();
    y_nan[1] = f64::NAN;
    assert!(matches!(
        NegBinModel::fit(x_u.as_ref(), &y_nan, &cfg),
        Err(SoError::NonFiniteInput { .. })
    ));
    let mut x_inf = x_u.clone();
    x_inf[(2, 1)] = f64::NEG_INFINITY;
    assert!(matches!(
        NegBinModel::fit(x_inf.as_ref(), &y_u, &cfg),
        Err(SoError::NonFiniteInput { .. })
    ));
}

#[test]
fn zip_damped_newton_kkt_scale_shift_ridge_and_adversarial_guards() {
    use so_dist::DiscreteDist;

    let cfg = DiscreteConfig::default();
    let mut rng = SoRng::seed(42_003);
    let n = 1_500usize;
    let pc = 4usize;
    let pz = 3usize;
    let x_c = Mat::from_fn(n, pc, |_, j| {
        if j == 0 {
            1.0
        } else {
            0.5 * rng.standard_normal()
        }
    });
    let x_z = Mat::from_fn(n, pz, |_, j| {
        if j == 0 {
            1.0
        } else {
            0.5 * rng.standard_normal()
        }
    });
    let beta_true = [0.9, 0.45, -0.3, 0.25];
    let gamma_true = [-0.6, 0.7, -0.5];
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let ez: f64 = (0..pz).map(|j| x_z[(i, j)] * gamma_true[j]).sum();
        let pi = expit(ez);
        if rng.next_f64() < pi {
            y.push(0.0);
        } else {
            let ec: f64 = (0..pc).map(|j| x_c[(i, j)] * beta_true[j]).sum();
            let mu = ec.exp();
            let cnt = so_dist::Poisson::new(mu).unwrap().sample(&mut rng) as f64;
            y.push(cnt);
        }
    }

    let fit = ZeroInflatedModel::fit(x_c.as_ref(), x_z.as_ref(), &y, ZeroInflatedKind::Zip, &cfg)
        .unwrap();
    assert!(fit.converged);
    assert!(
        fit.iterations <= 25,
        "ZIP damped Newton took {} iterations (expected <= 25)",
        fit.iterations
    );
    assert!(fit.alpha.is_none());
    assert!(fit.vuong_stat > 4.0 && fit.vuong_p_value < 1e-4);
    assert!(
        fit.count_std_errors
            .iter()
            .all(|&s| s > 0.0 && s.is_finite())
    );
    assert!(
        fit.inflate_std_errors
            .iter()
            .all(|&s| s > 0.0 && s.is_finite())
    );
    let preds = fit.predict_mean(x_c.as_ref(), x_z.as_ref()).unwrap();
    assert!(preds.iter().all(|&v| v > 0.0 && v.is_finite()));

    // Independent textbook ZIP score KKT verification: ||grad||_inf / N <= 1e-10.
    let mut g_c = vec![0.0_f64; pc];
    let mut g_z = vec![0.0_f64; pz];
    for (i, &yi) in y.iter().enumerate() {
        let ec: f64 = (0..pc).map(|j| x_c[(i, j)] * fit.count_coefs[j]).sum();
        let ez: f64 = (0..pz).map(|j| x_z[(i, j)] * fit.inflate_coefs[j]).sum();
        let mu = ec.exp();
        let pi = expit(ez);
        let (dc, dz) = if yi == 0.0 {
            let denom = pi + (1.0 - pi) * (-mu).exp();
            let tau = pi / denom;
            ((1.0 - tau) * mu, pi - tau)
        } else {
            (mu - yi, pi)
        };
        for j in 0..pc {
            g_c[j] += x_c[(i, j)] * dc;
        }
        for j in 0..pz {
            g_z[j] += x_z[(i, j)] * dz;
        }
    }
    let score_inf = g_c
        .iter()
        .chain(g_z.iter())
        .fold(0.0_f64, |acc, &v| acc.max((v / (n as f64)).abs()));
    assert!(
        score_inf <= 1e-10,
        "ZIP KKT score_inf/N = {score_inf:.3e} > 1e-10"
    );

    // Shift (+1e7) and scale (1e6 / 1e-6) invariance on both x_count and x_inflate.
    let sc = 1e6_f64;
    let sz = 1e-6_f64;
    let x_c_s = Mat::from_fn(n, pc, |i, j| match j {
        1 => 1e7 + sc * x_c[(i, 1)],
        2 => sz * x_c[(i, 2)],
        _ => x_c[(i, j)],
    });
    let x_z_s = Mat::from_fn(n, pz, |i, j| match j {
        1 => 1e7 + sc * x_z[(i, 1)],
        2 => sz * x_z[(i, 2)],
        _ => x_z[(i, j)],
    });
    let fit_s = ZeroInflatedModel::fit(
        x_c_s.as_ref(),
        x_z_s.as_ref(),
        &y,
        ZeroInflatedKind::Zip,
        &cfg,
    )
    .unwrap();
    assert!((fit_s.log_likelihood - fit.log_likelihood).abs() <= 1e-7);
    assert!((fit_s.vuong_stat - fit.vuong_stat).abs() <= 1e-6);
    assert!((fit_s.count_coefs[1] * sc - fit.count_coefs[1]).abs() <= 1e-6);
    assert!((fit_s.count_std_errors[1] * sc - fit.count_std_errors[1]).abs() <= 1e-6);
    assert!((fit_s.count_coefs[2] * sz - fit.count_coefs[2]).abs() <= 1e-6);
    assert!((fit_s.count_std_errors[2] * sz - fit.count_std_errors[2]).abs() <= 1e-6);
    assert!((fit_s.inflate_coefs[1] * sc - fit.inflate_coefs[1]).abs() <= 1e-6);
    assert!((fit_s.inflate_std_errors[1] * sc - fit.inflate_std_errors[1]).abs() <= 1e-6);
    assert!((fit_s.inflate_coefs[2] * sz - fit.inflate_coefs[2]).abs() <= 1e-6);
    assert!((fit_s.inflate_std_errors[2] * sz - fit.inflate_std_errors[2]).abs() <= 1e-6);

    // Ridge penalized ZIP path.
    let ridge_cfg = DiscreteConfig {
        ridge: 0.25,
        ..DiscreteConfig::default()
    };
    let fit_r = ZeroInflatedModel::fit(
        x_c.as_ref(),
        x_z.as_ref(),
        &y,
        ZeroInflatedKind::Zip,
        &ridge_cfg,
    )
    .unwrap();
    assert!(fit_r.converged);
    assert!(fit_r.log_likelihood <= fit.log_likelihood + 1e-10);

    // Adversarial: collinear x_count / x_inflate, negative count, NaN/Inf.
    let x_c_col = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => x_c[(i, 1)],
        _ => -2.0 * x_c[(i, 1)],
    });
    assert!(matches!(
        ZeroInflatedModel::fit(
            x_c_col.as_ref(),
            x_z.as_ref(),
            &y,
            ZeroInflatedKind::Zip,
            &cfg
        ),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        ZeroInflatedModel::fit(
            x_c.as_ref(),
            x_c_col.as_ref(),
            &y,
            ZeroInflatedKind::Zip,
            &cfg
        ),
        Err(SoError::SingularMatrix(_))
    ));
    let mut y_neg = y.clone();
    y_neg[0] = -2.0;
    assert!(matches!(
        ZeroInflatedModel::fit(
            x_c.as_ref(),
            x_z.as_ref(),
            &y_neg,
            ZeroInflatedKind::Zip,
            &cfg
        ),
        Err(SoError::InvalidInput(_))
    ));
    let mut x_z_nan = x_z.clone();
    x_z_nan[(3, 1)] = f64::NAN;
    assert!(matches!(
        ZeroInflatedModel::fit(
            x_c.as_ref(),
            x_z_nan.as_ref(),
            &y,
            ZeroInflatedKind::Zip,
            &cfg
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
}

#[test]
fn batch2_gam_wood_svd_analytic_grad_parity_and_adversarial() -> so_core::SoResult<()> {
    let mut rng = SoRng::seed(202_601);
    let n = 160usize;
    let x1: Vec<f64> = (0..n)
        .map(|i| (i as f64) * 2.0 * PI / ((n - 1) as f64))
        .collect();
    let mut x2: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    rng.shuffle(&mut x2);
    let y: Vec<f64> = x1
        .iter()
        .zip(x2.iter())
        .map(|(&a, &b)| 2.0 + a.sin() + 0.6 * (2.0 * b).cos() + 0.15 * rng.standard_normal())
        .collect();
    let cfg = GamConfig::default();

    // 1. Central finite-difference verification of exact analytic Wood GCV gradient (< 1e-8).
    let h_fd = 1e-6_f64;
    for rho in [[0.5, -1.5], [-4.0, 6.0], [2.5, 1.0]] {
        let (_, grad) =
            nonparametric::wood_gcv_value_and_grad_for_test(&[&x1, &x2], &y, &cfg, &rho)?;
        for s in 0..2 {
            let mut rho_p = rho;
            let mut rho_m = rho;
            rho_p[s] += h_fd;
            rho_m[s] -= h_fd;
            let (vp, _) =
                nonparametric::wood_gcv_value_and_grad_for_test(&[&x1, &x2], &y, &cfg, &rho_p)?;
            let (vm, _) =
                nonparametric::wood_gcv_value_and_grad_for_test(&[&x1, &x2], &y, &cfg, &rho_m)?;
            let fd = (vp - vm) / (2.0 * h_fd);
            let rel = (grad[s] - fd).abs() / fd.abs().max(1.0);
            assert!(
                rel < 1e-8,
                "Wood GCV grad mismatch at rho={rho:?}, s={s}: analytic={}, fd={}, rel={rel:.3e}",
                grad[s],
                fd
            );
        }
    }

    // 2. Auto-GCV parity vs direct full-N solve_gam_pirls at selected lambdas (< 1e-12)
    //    plus non-homologous optimality check against an explicit full-N grid.
    let gam = GamModel::fit(&[&x1, &x2], &y, GlmFamily::Gaussian, &cfg)?;
    assert!(gam.converged);
    let (pirls_gcv, pirls_dev, pirls_edf, pirls_mu) = nonparametric::direct_pirls_gcv_for_test(
        &[&x1, &x2],
        &y,
        GlmFamily::Gaussian,
        &cfg,
        &gam.lambdas,
    )?;
    assert!((gam.gcv - pirls_gcv).abs() / pirls_gcv.abs().max(1.0) < 1e-12);
    assert!((gam.deviance - pirls_dev).abs() / pirls_dev.abs().max(1.0) < 1e-12);
    assert!((gam.edf_total - pirls_edf).abs() < 1e-12);
    for (&f_w, &f_p) in gam.fitted.iter().zip(pirls_mu.iter()) {
        assert!((f_w - f_p).abs() < 1e-12);
    }
    for l1 in [1e-3, 1e-1, 1.0, 10.0, 1e3] {
        for l2 in [1e-3, 1e-1, 1.0, 10.0, 1e3] {
            let (grid_gcv, _, _, _) = nonparametric::direct_pirls_gcv_for_test(
                &[&x1, &x2],
                &y,
                GlmFamily::Gaussian,
                &cfg,
                &[l1, l2],
            )?;
            assert!(
                gam.gcv <= grid_gcv + 1e-10,
                "Wood GCV {} exceeded grid GCV {} at [{l1}, {l2}]",
                gam.gcv,
                grid_gcv
            );
        }
    }

    // 3. +1e7 constant shift invariance on y.
    let y_shift: Vec<f64> = y.iter().map(|&yi| yi + 1e7).collect();
    let gam_shift = GamModel::fit(&[&x1, &x2], &y_shift, GlmFamily::Gaussian, &cfg)?;
    assert!(gam_shift.converged);
    assert!((gam_shift.intercept - (gam.intercept + 1e7)).abs() < 1e-6);
    assert!((gam_shift.deviance - gam.deviance).abs() / gam.deviance.max(1.0) < 1e-9);
    assert!((gam_shift.gcv - gam.gcv).abs() / gam.gcv.max(1.0) < 1e-9);
    assert!((gam_shift.edf_total - gam.edf_total).abs() < 1e-5);

    // 4. 1e-140 and 1e140 y-scale equivariance.
    for scale in [1e-140_f64, 1e140_f64] {
        let y_s: Vec<f64> = y.iter().map(|&yi| yi * scale).collect();
        let gam_s = GamModel::fit(&[&x1, &x2], &y_s, GlmFamily::Gaussian, &cfg)?;
        assert!(gam_s.converged);
        assert!(gam_s.deviance.is_finite() && gam_s.gcv.is_finite());
        assert!((gam_s.edf_total - gam.edf_total).abs() < 1e-5);
        for (&fs, &f0) in gam_s.fitted.iter().zip(gam.fitted.iter()) {
            let rel = (fs / scale - f0).abs() / f0.abs().max(1.0);
            assert!(
                rel < 1e-8,
                "GAM scale {scale:.1e} fitted rel err = {rel:.3e}"
            );
        }
    }

    // 5. Rank-deficient duplicate knots and collinear smooths.
    let n_dup = 80usize;
    let x_dup: Vec<f64> = (0..n_dup).map(|i| (i % 5) as f64 * 0.25).collect();
    let y_dup: Vec<f64> = x_dup
        .iter()
        .map(|&xi| 1.0 + 2.0 * xi * xi + 0.05 * rng.standard_normal())
        .collect();
    let gam_dup1 = GamModel::fit(&[&x_dup], &y_dup, GlmFamily::Gaussian, &cfg)?;
    let gam_dup2 = GamModel::fit(&[&x_dup, &x_dup], &y_dup, GlmFamily::Gaussian, &cfg)?;
    let gam_dup_zero = GamModel::fit(
        &[&x_dup],
        &y_dup,
        GlmFamily::Gaussian,
        &GamConfig {
            lambdas: Some(vec![0.0]),
            ..GamConfig::default()
        },
    )?;
    for fit in [&gam_dup1, &gam_dup2, &gam_dup_zero] {
        assert!(fit.converged);
        assert!(fit.gcv.is_finite() && fit.deviance.is_finite() && fit.edf_total.is_finite());
        assert!(fit.fitted.iter().all(|v| v.is_finite()));
    }

    // 6. Non-Gaussian Performance Iteration (Poisson & Binomial) exact parity with direct PIRLS.
    let y_bin: Vec<f64> = x1
        .iter()
        .map(|&a| {
            let p = expit(0.2 + 1.2 * a.sin());
            if rng.next_f64() < p { 1.0 } else { 0.0 }
        })
        .collect();
    let gam_bin = GamModel::fit(&[&x1], &y_bin, GlmFamily::Binomial, &cfg)?;
    assert!(gam_bin.converged && gam_bin.gcv.is_finite());
    let (bin_gcv, bin_dev, bin_edf, _) = nonparametric::direct_pirls_gcv_for_test(
        &[&x1],
        &y_bin,
        GlmFamily::Binomial,
        &cfg,
        &gam_bin.lambdas,
    )?;
    assert!((gam_bin.gcv - bin_gcv).abs() / bin_gcv.abs().max(1.0) < 1e-10);
    assert!((gam_bin.deviance - bin_dev).abs() / bin_dev.abs().max(1.0) < 1e-10);
    assert!((gam_bin.edf_total - bin_edf).abs() < 1e-10);

    // 7. NaN / Inf rejection.
    let mut y_nan = y.clone();
    y_nan[3] = f64::NAN;
    assert!(matches!(
        GamModel::fit(&[&x1, &x2], &y_nan, GlmFamily::Gaussian, &cfg),
        Err(SoError::NonFiniteInput { .. })
    ));
    let mut x_inf = x1.clone();
    x_inf[7] = f64::INFINITY;
    assert!(matches!(
        GamModel::fit(&[&x_inf, &x2], &y, GlmFamily::Gaussian, &cfg),
        Err(SoError::NonFiniteInput { .. })
    ));
    Ok(())
}

#[test]
fn batch2_mm_fast_s_breakdown_scales_layout_and_adversarial() -> so_core::SoResult<()> {
    let mut rng = SoRng::seed(202_602);
    let n = 200usize;
    let p = 5usize;
    let beta_true = [1.5, 2.0, -1.5, 0.8, -1.2];
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let mut y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            mu + 0.15 * rng.standard_normal()
        })
        .collect();
    // Corrupt 40% (80 / 200) of observations with gross outliers (testing 50% breakdown point).
    for yi in y.iter_mut().take(80) {
        *yi += 80.0;
    }

    let ols = OlsModel::fit(x.as_ref(), &y, None)?;
    let mm = MmEstimator::fit(x.as_ref(), &y, 2026, None)?;
    assert!(mm.converged);
    let ols_err = ols
        .coefficients
        .iter()
        .zip(beta_true.iter())
        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
    let mm_err = mm
        .coefficients
        .iter()
        .zip(beta_true.iter())
        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(ols_err > 5.0, "expected OLS corruption, got err={ols_err}");
    assert!(mm_err < 0.12, "MM 40% outlier error too large: {mm_err}");
    // At 40% gross contamination with sigma = 0.15, the exact 50%-breakdown M-scale satisfies
    // 0.40 + 0.60 * E[rho_tilde(0.15 Z / (1.54764 s))] = 0.50 => theoretical s* ≈ 0.373.
    assert!(
        mm.scale > 0.15 && mm.scale < 0.55,
        "unexpected 40%-contaminated M-scale: mm.scale={:.6}",
        mm.scale
    );
    assert!(mm.weights.iter().take(80).all(|&w| w == 0.0));

    // Independent textbook MM first-order M-estimating equation check (Tukey biweight c1 = 4.685):
    // (1 / n) * sum_i psi_{4.685}(r_i / s_hat) * x_{ij} == 0.
    let tukey = RobustNorm::TukeyBiweight(4.685);
    for j in 0..p {
        let score: f64 = (0..n)
            .map(|i| tukey.psi(mm.residuals[i] / mm.scale) * x[(i, j)])
            .sum::<f64>()
            / (n as f64);
        assert!(
            score.abs() < 1e-7,
            "MM M-estimating score[{j}] = {score:.3e} >= 1e-7"
        );
    }

    // Exact zero-residual (s == 0) subsample recovery under 30% gross outliers.
    let n_ex = 60usize;
    let p_ex = 3usize;
    let beta_ex = [2.0, 3.0, -1.5];
    let x_ex = Mat::from_fn(
        n_ex,
        p_ex,
        |_, j| {
            if j == 0 { 1.0 } else { rng.standard_normal() }
        },
    );
    let mut y_ex: Vec<f64> = (0..n_ex)
        .map(|i| beta_ex[0] + beta_ex[1] * x_ex[(i, 1)] + beta_ex[2] * x_ex[(i, 2)])
        .collect();
    for yi in y_ex.iter_mut().take(18) {
        *yi += 50.0;
    }
    let mm_ex = MmEstimator::fit(x_ex.as_ref(), &y_ex, 77, None)?;
    assert!(mm_ex.scale <= 1e-12);
    for (&b, &bt) in mm_ex.coefficients.iter().zip(beta_ex.iter()) {
        assert!((b - bt).abs() < 1e-11);
    }

    // Near-collinear design hitting QR fallback + exact collinear rejection.
    let x_near_col = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => x[(i, 1)],
        _ => x[(i, 1)] + 1e-4 * x[(i, 2)],
    });
    let y_near_col: Vec<f64> = (0..n)
        .map(|i| {
            1.0 + 2.0 * x_near_col[(i, 1)] - 0.5 * x_near_col[(i, 2)] + 0.05 * rng.standard_normal()
        })
        .collect();
    let mm_near = MmEstimator::fit(x_near_col.as_ref(), &y_near_col, 99, None)?;
    assert!(mm_near.converged && mm_near.coefficients.iter().all(|v| v.is_finite()));
    assert!((mm_near.coefficients[0] - 1.0).abs() < 0.1);

    let x_exact_col = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => x[(i, 1)],
        _ => 2.0 * x[(i, 1)],
    });
    assert!(matches!(
        MmEstimator::fit(x_exact_col.as_ref(), &y_near_col, 99, None),
        Err(SoError::SingularMatrix(_))
    ));

    // Extreme 1e-140 and 1e140 scale equivariance (both y-only and (x, y)-scaled).
    for scale in [1e-140_f64, 1e140_f64] {
        let y_s: Vec<f64> = y.iter().map(|&yi| yi * scale).collect();
        let mm_ys = MmEstimator::fit(x.as_ref(), &y_s, 2026, None)?;
        assert!(mm_ys.converged);
        assert!((mm_ys.scale / scale - mm.scale).abs() / mm.scale < 1e-10);
        for (j, (&bs, &b0)) in mm_ys
            .coefficients
            .iter()
            .zip(mm.coefficients.iter())
            .enumerate()
        {
            let rel_b = (bs / scale - b0).abs() / b0.abs().max(1.0);
            assert!(
                rel_b < 1e-10,
                "MM y-scale {scale:.1e} beta[{j}] rel={rel_b:.3e}"
            );
            assert!((mm_ys.z_values[j] - mm.z_values[j]).abs() < 1e-8);
        }

        let x_s = Mat::from_fn(n, p, |i, j| x[(i, j)] * scale);
        let mm_xys = MmEstimator::fit(x_s.as_ref(), &y_s, 2026, None)?;
        assert!(mm_xys.converged);
        for (j, (&bs, &b0)) in mm_xys
            .coefficients
            .iter()
            .zip(mm.coefficients.iter())
            .enumerate()
        {
            let rel_b = (bs - b0).abs() / b0.abs().max(1.0);
            assert!(
                rel_b < 1e-10,
                "MM xy-scale {scale:.1e} beta[{j}] rel={rel_b:.3e}"
            );
        }
    }

    // C-order == F-order parity and deterministic bit-exact repeatability.
    let x_row_data = so_linalg::mat_to_row_major(x.as_ref());
    let x_row = so_linalg::mat_ref_row_major(&x_row_data, n, p)?;
    let mm_row = MmEstimator::fit(x_row, &y, 2026, None)?;
    let mm_rep = MmEstimator::fit(x.as_ref(), &y, 2026, None)?;
    assert_eq!(mm.scale.to_bits(), mm_rep.scale.to_bits());
    for (j, (&bc, &br)) in mm
        .coefficients
        .iter()
        .zip(mm_rep.coefficients.iter())
        .enumerate()
    {
        assert_eq!(bc.to_bits(), br.to_bits());
        assert!((bc - mm_row.coefficients[j]).abs() < 1e-12);
        assert!((mm.std_errors[j] - mm_row.std_errors[j]).abs() < 1e-12);
    }
    assert!((mm.scale - mm_row.scale).abs() < 1e-12);

    // NaN / Inf rejection.
    let mut y_nan = y.clone();
    y_nan[10] = f64::NAN;
    assert!(matches!(
        MmEstimator::fit(x.as_ref(), &y_nan, 42, None),
        Err(SoError::NonFiniteInput { .. })
    ));
    Ok(())
}

#[test]
fn batch2_penalized_logit_schur_newton_kkt_parity_and_adversarial() -> so_core::SoResult<()> {
    let mut rng = SoRng::seed(202_607);
    let n = 400usize;
    let p = 8usize;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let true_b = [1.2, -0.9, 0.7, -0.5, 0.0, 0.0, 0.3, -0.2];
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mut eta = 0.25_f64;
            for j in 0..p {
                eta += x[(i, j)] * true_b[j];
            }
            if rng.next_f64() < expit(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let x_row_data = so_linalg::mat_to_row_major(x.as_ref());
    let x_row = so_linalg::mat_ref_row_major(&x_row_data, n, p)?;

    // 1. Exact textbook KKT check + non-homologous parity vs alpha = 1e-15 CD limit (< 1e-9)
    //    + C-order == F-order parity for both fit_intercept = true and false.
    let lam = 0.05_f64;
    for fit_intercept in [true, false] {
        let cfg_l2 = PenalizedLogitConfig {
            lambda: lam,
            alpha: 0.0,
            fit_intercept,
            max_iter: 100,
            tol: 1e-10,
        };
        let cfg_cd = PenalizedLogitConfig {
            lambda: lam,
            alpha: 1e-15,
            fit_intercept,
            max_iter: 100,
            tol: 1e-10,
        };
        let fit_col = PenalizedLogitModel::fit(x.as_ref(), &y, &cfg_l2)?;
        let fit_row = PenalizedLogitModel::fit(x_row, &y, &cfg_l2)?;
        let fit_cd = PenalizedLogitModel::fit(x.as_ref(), &y, &cfg_cd)?;
        assert!(fit_col.converged && fit_row.converged && fit_cd.converged);

        // Textbook first-order KKT optimality: ||grad F||_inf <= 1e-10.
        let nf = n as f64;
        let mut g0 = 0.0_f64;
        let mut gb = vec![0.0_f64; p];
        for (i, &yi) in y.iter().enumerate() {
            let mut eta = fit_col.intercept;
            for j in 0..p {
                eta += x[(i, j)] * fit_col.coefficients[j];
            }
            let diff = expit(eta) - yi;
            g0 += diff;
            for j in 0..p {
                gb[j] += x[(i, j)] * diff;
            }
        }
        if fit_intercept {
            assert!(
                (g0 / nf).abs() < 1e-10,
                "L2 logit intercept KKT = {:.3e}",
                g0 / nf
            );
        } else {
            assert_eq!(fit_col.intercept, 0.0);
        }
        for (j, (&gbj, &bj)) in gb.iter().zip(fit_col.coefficients.iter()).enumerate() {
            let gj = gbj / nf + lam * bj;
            assert!(gj.abs() < 1e-10, "L2 logit KKT[{j}] = {gj:.3e}");
        }

        // Parity vs alpha = 1e-15 CD limit (< 1e-9) and C-order vs F-order (< 1e-12).
        assert!((fit_col.intercept - fit_cd.intercept).abs() < 1e-9);
        assert!((fit_col.objective - fit_cd.objective).abs() < 1e-11);
        assert!((fit_col.intercept - fit_row.intercept).abs() < 1e-12);
        assert!((fit_col.objective - fit_row.objective).abs() < 1e-12);
        for ((&bc, &bcd), &br) in fit_col
            .coefficients
            .iter()
            .zip(fit_cd.coefficients.iter())
            .zip(fit_row.coefficients.iter())
        {
            assert!((bc - bcd).abs() < 1e-9);
            assert!((bc - br).abs() < 1e-12);
        }
    }

    // Also verify C-order == F-order parity on L1 / ElasticNet (alpha > 0).
    for alpha in [0.5_f64, 1.0_f64] {
        let cfg_en = PenalizedLogitConfig {
            lambda: 0.04,
            alpha,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-9,
        };
        let fc = PenalizedLogitModel::fit(x.as_ref(), &y, &cfg_en)?;
        let fr = PenalizedLogitModel::fit(x_row, &y, &cfg_en)?;
        assert!(fc.converged && fr.converged);
        assert!((fc.intercept - fr.intercept).abs() < 1e-11);
        for (&bc, &br) in fc.coefficients.iter().zip(fr.coefficients.iter()) {
            assert!((bc - br).abs() < 1e-11);
        }
    }

    // 2. +1e7 feature shift invariance (both alpha = 0.0 and alpha = 0.5).
    let x_shift = Mat::from_fn(n, p, |i, j| x[(i, j)] + 1e7);
    for alpha in [0.0_f64, 0.5_f64] {
        let cfg = PenalizedLogitConfig {
            lambda: 0.05,
            alpha,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-9,
        };
        let f_base = PenalizedLogitModel::fit(x.as_ref(), &y, &cfg)?;
        let f_sh = PenalizedLogitModel::fit(x_shift.as_ref(), &y, &cfg)?;
        assert!(f_base.converged && f_sh.converged);
        assert!((f_base.log_likelihood - f_sh.log_likelihood).abs() < 1e-7);
        for (&bb, &bs) in f_base.coefficients.iter().zip(f_sh.coefficients.iter()) {
            assert!((bb - bs).abs() < 1e-7);
        }
        let p_base = f_base.predict_proba(x.as_ref())?;
        let p_sh = f_sh.predict_proba(x_shift.as_ref())?;
        for (&pb, &ps) in p_base.iter().zip(p_sh.iter()) {
            assert!((pb - ps).abs() < 1e-7);
        }
    }

    // 3. Extreme 1e-140 and 1e140 feature scales (lambda = 0.0 equivariance and lambda = 0.05).
    let cfg_unreg = PenalizedLogitConfig {
        lambda: 0.0,
        alpha: 0.0,
        fit_intercept: true,
        max_iter: 100,
        tol: 1e-9,
    };
    let f_unreg = PenalizedLogitModel::fit(x.as_ref(), &y, &cfg_unreg)?;
    assert!(f_unreg.converged);
    for scale in [1e-140_f64, 1e140_f64] {
        let x_s = Mat::from_fn(n, p, |i, j| x[(i, j)] * scale);
        let f_s0 = PenalizedLogitModel::fit(x_s.as_ref(), &y, &cfg_unreg)?;
        assert!(f_s0.converged);
        assert!((f_s0.log_likelihood - f_unreg.log_likelihood).abs() < 1e-7);
        assert!((f_s0.intercept - f_unreg.intercept).abs() < 1e-7);
        for (j, (&bs, &b0)) in f_s0
            .coefficients
            .iter()
            .zip(f_unreg.coefficients.iter())
            .enumerate()
        {
            assert!(
                (bs * scale - b0).abs() < 1e-6,
                "Logit scale {scale:.1e} coef[{j}] mismatch"
            );
        }
        let cfg_pen = PenalizedLogitConfig {
            lambda: 0.05,
            alpha: 0.0,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-9,
        };
        let f_sp = PenalizedLogitModel::fit(x_s.as_ref(), &y, &cfg_pen)?;
        assert!(
            f_sp.converged
                && f_sp.intercept.is_finite()
                && f_sp.objective.is_finite()
                && f_sp.coefficients.iter().all(|v| v.is_finite())
        );
    }

    // 4. Collinear columns with lambda > 0 and lambda = 0.
    let x_col = Mat::from_fn(n, 3, |i, j| match j {
        0 => x[(i, 0)],
        1 => x[(i, 1)],
        _ => 2.0 * x[(i, 1)],
    });
    let f_col_pen = PenalizedLogitModel::fit(
        x_col.as_ref(),
        &y,
        &PenalizedLogitConfig {
            lambda: 0.05,
            alpha: 0.0,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-10,
        },
    )?;
    assert!(f_col_pen.converged);
    // Exact ridge symmetry for x_2 = 2 * x_1 => beta_2 == 2 * beta_1.
    assert!((f_col_pen.coefficients[2] - 2.0 * f_col_pen.coefficients[1]).abs() < 1e-10);

    let f_col_zero = PenalizedLogitModel::fit(x_col.as_ref(), &y, &cfg_unreg)?;
    assert!(
        f_col_zero.converged
            && f_col_zero.intercept.is_finite()
            && f_col_zero.coefficients.iter().all(|v| v.is_finite())
    );
    let nf = n as f64;
    for j in 0..3 {
        let g_j: f64 = (0..n)
            .map(|i| {
                let eta = f_col_zero.intercept
                    + x_col[(i, 0)] * f_col_zero.coefficients[0]
                    + x_col[(i, 1)] * f_col_zero.coefficients[1]
                    + x_col[(i, 2)] * f_col_zero.coefficients[2];
                x_col[(i, j)] * (expit(eta) - y[i])
            })
            .sum::<f64>()
            / nf;
        assert!(
            g_j.abs() < 1e-7,
            "Collinear lambda=0 logit score[{j}] = {g_j:.3e}"
        );
    }

    // 5. Complete separation with lambda > 0 and lambda = 0.
    let n_sep = 40usize;
    let x_sep = Mat::from_fn(n_sep, 1, |i, _| (i as f64) - 19.5);
    let y_sep: Vec<f64> = (0..n_sep).map(|i| if i < 20 { 0.0 } else { 1.0 }).collect();
    let f_sep_pen = PenalizedLogitModel::fit(
        x_sep.as_ref(),
        &y_sep,
        &PenalizedLogitConfig {
            lambda: 0.05,
            alpha: 0.0,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-9,
        },
    )?;
    assert!(f_sep_pen.converged && f_sep_pen.coefficients[0] > 0.5);
    let f_sep_zero = PenalizedLogitModel::fit(x_sep.as_ref(), &y_sep, &cfg_unreg)?;
    assert!(
        f_sep_zero.intercept.is_finite()
            && f_sep_zero.coefficients[0].is_finite()
            && f_sep_zero.coefficients[0] > 0.5
            && f_sep_zero.objective.is_finite()
    );
    let probs_sep = f_sep_zero.predict_proba(x_sep.as_ref())?;
    assert!(probs_sep[0] < 1e-3 && probs_sep[n_sep - 1] > 1.0 - 1e-3);

    // 6. NaN / Inf / out-of-range y rejection.
    let mut x_nan = x.clone();
    x_nan[(2, 1)] = f64::NAN;
    assert!(matches!(
        PenalizedLogitModel::fit(x_nan.as_ref(), &y, &cfg_unreg),
        Err(SoError::NonFiniteInput { .. })
    ));
    let mut y_bad = y.clone();
    y_bad[0] = 1.5;
    assert!(matches!(
        PenalizedLogitModel::fit(x.as_ref(), &y_bad, &cfg_unreg),
        Err(SoError::InvalidInput(_))
    ));

    // 7. Phase C Finding #2 regression: X = 1e15 * Z (zero-copy band [1e-100, 1e100]),
    // tol = 1e-10 must converge fully (iterations > 1) rather than exiting at Iteration 1.
    let z4 = Mat::from_fn(n, 4, |_, _| rng.standard_normal());
    let b4 = [1.2_f64, -0.9, 0.7, -0.5];
    let y4: Vec<f64> = (0..n)
        .map(|i| {
            let eta =
                b4[0] * z4[(i, 0)] + b4[1] * z4[(i, 1)] + b4[2] * z4[(i, 2)] + b4[3] * z4[(i, 3)];
            if rng.next_f64() < expit(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let x_1e15 = Mat::from_fn(n, 4, |i, j| 1e15 * z4[(i, j)]);
    for fit_int in [false, true] {
        let cfg15 = PenalizedLogitConfig {
            lambda: 0.0,
            alpha: 0.0,
            fit_intercept: fit_int,
            max_iter: 100,
            tol: 1e-10,
        };
        let f_ref = PenalizedLogitModel::fit(z4.as_ref(), &y4, &cfg15)?;
        let f_big = PenalizedLogitModel::fit(x_1e15.as_ref(), &y4, &cfg15)?;
        assert!(f_big.converged && f_big.iterations > 1);
        assert!((f_big.intercept - f_ref.intercept).abs() < 1e-8);
        for j in 0..4 {
            assert!(
                (f_big.coefficients[j] * 1e15 - f_ref.coefficients[j]).abs() < 1e-8,
                "1e15 fit_int={fit_int} coef[{j}] mismatch: got={}, ref={}",
                f_big.coefficients[j] * 1e15,
                f_ref.coefficients[j]
            );
        }
    }

    // 8. 1T == 4T bitwise determinism and C-order == F-order parity on parallel chunked L2 path (n >= 2048).
    let n_par = 2_500usize;
    let p_par = 12usize;
    let x_par_f = Mat::from_fn(n_par, p_par, |_, _| rng.standard_normal());
    let x_par_c_data = so_linalg::mat_to_row_major(x_par_f.as_ref());
    let x_par_c = so_linalg::mat_ref_row_major(&x_par_c_data, n_par, p_par)?;
    let y_par: Vec<f64> = (0..n_par)
        .map(|i| {
            let eta = -0.2 + 0.7 * x_par_f[(i, 0)] - 0.5 * x_par_f[(i, 1)] + 0.4 * x_par_f[(i, 2)];
            if rng.next_f64() < expit(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let cfg_par = PenalizedLogitConfig {
        lambda: 1e-3,
        alpha: 0.0,
        fit_intercept: true,
        max_iter: 100,
        tol: 1e-10,
    };
    let run_in_pool =
        |threads: usize, mat: so_linalg::MatRef<'_, f64>| -> so_core::SoResult<PenalizedLogitFit> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|e| SoError::InvalidInput(e.to_string()))?;
            pool.install(|| PenalizedLogitModel::fit(mat, &y_par, &cfg_par))
        };
    let f_c_1t = run_in_pool(1, x_par_c)?;
    let f_c_4t = run_in_pool(4, x_par_c)?;
    let f_f_4t = run_in_pool(4, x_par_f.as_ref())?;
    assert_eq!(f_c_1t.intercept.to_bits(), f_c_4t.intercept.to_bits());
    for (j, (&a, &b)) in f_c_1t
        .coefficients
        .iter()
        .zip(f_c_4t.coefficients.iter())
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "1T vs 4T coef[{j}] bit drift");
        assert!((a - f_f_4t.coefficients[j]).abs() < 1e-11);
    }
    assert!((f_c_4t.intercept - f_f_4t.intercept).abs() < 1e-11);
    Ok(())
}

#[test]
fn batch2_mm_phase_c_small_scale_vcov_and_overflow_guards() -> so_core::SoResult<()> {
    let mut rng = SoRng::seed(202_698);
    let n = 150usize;
    let p = 4usize;
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta_true = [1.5, 2.0, -1.2, 0.8];
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            mu + 0.15 * rng.standard_normal()
        })
        .collect();

    let base = MmEstimator::fit(x.as_ref(), &y, 123, None)?;
    assert!(base.std_errors.iter().all(|&se| se > 0.0 && se.is_finite()));

    // Phase C Finding #3A: Intermediate small scale y = 1e-20 * y_base (inside [1e-100, 1e100],
    // so s_y == 1.0) must preserve exact non-zero std_errors and scale-invariant z_values.
    let sc_small = 1e-20_f64;
    let y_small: Vec<f64> = y.iter().map(|&v| v * sc_small).collect();
    let fit_small = MmEstimator::fit(x.as_ref(), &y_small, 123, None)?;
    assert!(fit_small.converged);
    for j in 0..p {
        assert!(
            fit_small.std_errors[j] > 0.0,
            "y=1e-20 std_errors[{j}] zeroed out!"
        );
        let rel_se =
            (fit_small.std_errors[j] / sc_small - base.std_errors[j]).abs() / base.std_errors[j];
        assert!(rel_se < 1e-8, "y=1e-20 std_errors[{j}] rel={rel_se:.3e}");
        assert!(
            (fit_small.z_values[j] - base.z_values[j]).abs() < 1e-6,
            "y=1e-20 z_values[{j}] mismatch: got={}, base={}",
            fit_small.z_values[j],
            base.z_values[j]
        );
    }

    // Phase C Finding #3B: y = 1e160 * y_base with x ~ 1 makes vcov ~ 1e320 overflow f64::MAX
    // and must return Err(SoError::NumericalInstability) rather than Ok with ±Inf in vcov.
    let y_huge: Vec<f64> = y.iter().map(|&v| v * 1e160).collect();
    assert!(matches!(
        MmEstimator::fit(x.as_ref(), &y_huge, 123, None),
        Err(SoError::NumericalInstability(_))
    ));
    Ok(())
}

#[test]
fn ols_parallel_layout_parity_and_1t_4t_determinism() -> so_core::SoResult<()> {
    let run_in_pool = |threads: usize,
                       mat: so_linalg::MatRef<'_, f64>,
                       y: &[f64]|
     -> so_core::SoResult<LinearFit> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| SoError::InvalidInput(e.to_string()))?;
        pool.install(|| OlsModel::fit(mat, y, None))
    };

    // Exercise both single-band (p = 20 < 48) and two-band (p = 51 >= 48) parallel BLAS-3
    // leverage kernels, plus moderate-kappa (kappa ~ 25, cond_sq_bound > 100) direct TRSM
    // + compensated refinement fallback.
    for &(n, p, correlated) in &[
        (5_200usize, 20usize, false),
        (4_096, 51, false),
        (4_096, 12, true),
    ] {
        let mut rng = SoRng::seed(202_800 + (p as u64) * 17 + u64::from(correlated));
        let x_f = Mat::from_fn(n, p, |i, j| {
            if j == 0 {
                1.0
            } else if correlated && j == p - 1 {
                let z = ((i as f64) * 0.07).sin();
                z + 0.03 * rng.standard_normal()
            } else if correlated && j == p - 2 {
                let z = ((i as f64) * 0.07).sin();
                z + 0.04 * rng.standard_normal()
            } else {
                rng.standard_normal()
            }
        });
        let x_c_data = so_linalg::mat_to_row_major(x_f.as_ref());
        let x_c = so_linalg::mat_ref_row_major(&x_c_data, n, p)?;
        let beta_true: Vec<f64> = (0..p)
            .map(|j| {
                if j == 0 {
                    1.5
                } else {
                    rng.standard_normal() * 0.5
                }
            })
            .collect();
        let signal = so_linalg::mat_vec_mul(x_f.as_ref(), &beta_true)?;
        let y: Vec<f64> = signal.iter().map(|&s| s + rng.standard_normal()).collect();

        let fit_c_1t = run_in_pool(1, x_c, &y)?;
        let fit_c_4t = run_in_pool(4, x_c, &y)?;
        let fit_f_1t = run_in_pool(1, x_f.as_ref(), &y)?;
        let fit_f_4t = run_in_pool(4, x_f.as_ref(), &y)?;

        // 1. Exact bitwise 1T == 4T determinism on BOTH C-order and F-order.
        for (tag, a, b) in [
            ("C-order", &fit_c_1t, &fit_c_4t),
            ("F-order", &fit_f_1t, &fit_f_4t),
        ] {
            assert_eq!(
                a.rss.to_bits(),
                b.rss.to_bits(),
                "{tag} p={p} rss bit drift"
            );
            assert_eq!(
                a.tss.to_bits(),
                b.tss.to_bits(),
                "{tag} p={p} tss bit drift"
            );
            assert_eq!(
                a.r_squared.to_bits(),
                b.r_squared.to_bits(),
                "{tag} p={p} r2 bit drift"
            );
            for j in 0..p {
                assert_eq!(
                    a.coefficients[j].to_bits(),
                    b.coefficients[j].to_bits(),
                    "{tag} p={p} coef[{j}] 1T!=4T"
                );
                assert_eq!(
                    a.std_errors[j].to_bits(),
                    b.std_errors[j].to_bits(),
                    "{tag} p={p} se[{j}] 1T!=4T"
                );
                assert_eq!(
                    a.vif[j].to_bits(),
                    b.vif[j].to_bits(),
                    "{tag} p={p} vif[{j}] 1T!=4T"
                );
            }
            for i in 0..n {
                assert_eq!(
                    a.hat_diag[i].to_bits(),
                    b.hat_diag[i].to_bits(),
                    "{tag} p={p} hat_diag[{i}] 1T!=4T"
                );
                assert_eq!(
                    a.fitted[i].to_bits(),
                    b.fitted[i].to_bits(),
                    "{tag} p={p} fitted[{i}] 1T!=4T"
                );
                assert_eq!(
                    a.residuals[i].to_bits(),
                    b.residuals[i].to_bits(),
                    "{tag} p={p} residuals[{i}] 1T!=4T"
                );
                assert_eq!(
                    a.cooks_distance[i].to_bits(),
                    b.cooks_distance[i].to_bits(),
                    "{tag} p={p} cooks_distance[{i}] 1T!=4T"
                );
                assert_eq!(
                    a.dffits[i].to_bits(),
                    b.dffits[i].to_bits(),
                    "{tag} p={p} dffits[{i}] 1T!=4T"
                );
                assert_eq!(
                    a.studentized_residuals[i].to_bits(),
                    b.studentized_residuals[i].to_bits(),
                    "{tag} p={p} studentized_residuals[{i}] 1T!=4T"
                );
            }
        }

        // 2. C-order == F-order parity (<= 1e-14 on well-conditioned designs) across all diagnostics.
        let layout_tol = if correlated { 1e-13 } else { 1e-14 };
        let qr_tol = if correlated { 1e-12 } else { 1e-13 };
        for j in 0..p {
            let coef_err = (fit_c_4t.coefficients[j] - fit_f_4t.coefficients[j]).abs();
            assert!(
                coef_err <= layout_tol * fit_f_4t.coefficients[j].abs().max(1.0),
                "p={p} C vs F coef[{j}] err={coef_err:e}"
            );
            let se_err = (fit_c_4t.std_errors[j] - fit_f_4t.std_errors[j]).abs();
            assert!(
                se_err <= layout_tol * fit_f_4t.std_errors[j].abs().max(1.0),
                "p={p} C vs F se[{j}] err={se_err:e}"
            );
            let vif_err = (fit_c_4t.vif[j] - fit_f_4t.vif[j]).abs();
            assert!(
                vif_err <= 1e-12 * fit_f_4t.vif[j].abs().max(1.0),
                "p={p} C vs F vif[{j}] err={vif_err:e}"
            );
        }
        for i in 0..n {
            let h_err = (fit_c_4t.hat_diag[i] - fit_f_4t.hat_diag[i]).abs();
            assert!(
                h_err <= layout_tol,
                "p={p} C vs F hat_diag[{i}] err={h_err:e}"
            );
            let fit_err = (fit_c_4t.fitted[i] - fit_f_4t.fitted[i]).abs();
            assert!(
                fit_err <= 1e-13 * fit_f_4t.fitted[i].abs().max(1.0),
                "p={p} C vs F fitted[{i}] err={fit_err:e}"
            );
            let res_err = (fit_c_4t.residuals[i] - fit_f_4t.residuals[i]).abs();
            assert!(
                res_err <= 1e-13 * fit_f_4t.residuals[i].abs().max(1.0),
                "p={p} C vs F residuals[{i}] err={res_err:e}"
            );
            let cd_err = (fit_c_4t.cooks_distance[i] - fit_f_4t.cooks_distance[i]).abs();
            assert!(
                cd_err <= 1e-13 * fit_f_4t.cooks_distance[i].abs().max(1.0),
                "p={p} C vs F cooks_distance[{i}] err={cd_err:e}"
            );
            let df_err = (fit_c_4t.dffits[i] - fit_f_4t.dffits[i]).abs();
            assert!(
                df_err <= 1e-13 * fit_f_4t.dffits[i].abs().max(1.0),
                "p={p} C vs F dffits[{i}] err={df_err:e}"
            );
            let sr_err =
                (fit_c_4t.studentized_residuals[i] - fit_f_4t.studentized_residuals[i]).abs();
            assert!(
                sr_err <= 1e-13 * fit_f_4t.studentized_residuals[i].abs().max(1.0),
                "p={p} C vs F studentized_residuals[{i}] err={sr_err:e}"
            );
        }

        // 3. Non-homologous independent textbook Householder QR oracle parity.
        let qr_ref = so_linalg::ColPivQrSolver::factor(x_f.as_ref(), None)?;
        let beta_qr = qr_ref.solve_ls(so_linalg::col_ref_from_slice(&y))?;
        let hat_qr = qr_ref.hat_diag()?;
        let xtx_inv_qr = qr_ref.xtx_pinv()?;
        let fit_qr = so_linalg::mat_vec_mul(x_f.as_ref(), beta_qr.as_slice())?;
        let rss_qr: f64 = y
            .iter()
            .zip(fit_qr.iter())
            .map(|(&yi, &fi)| {
                let d = yi - fi;
                d * d
            })
            .sum();
        let sigma2_qr = rss_qr / ((n - p) as f64);

        for j in 0..p {
            let b_err = (fit_c_4t.coefficients[j] - beta_qr[j]).abs();
            assert!(
                b_err <= qr_tol * beta_qr[j].abs().max(1.0),
                "p={p} vs QR beta[{j}] err={b_err:e}"
            );
            let se_qr = (sigma2_qr * xtx_inv_qr[(j, j)]).max(0.0).sqrt();
            let se_err = (fit_c_4t.std_errors[j] - se_qr).abs();
            assert!(
                se_err <= qr_tol * se_qr.max(1.0),
                "p={p} vs QR se[{j}] err={se_err:e}"
            );
        }
        for i in 0..n {
            let h_err = (fit_c_4t.hat_diag[i] - hat_qr[i]).abs();
            assert!(h_err <= qr_tol, "p={p} vs QR hat_diag[{i}] err={h_err:e}");
        }
        let hat_sum: f64 = fit_c_4t.hat_diag.iter().sum();
        assert!((hat_sum - (p as f64)).abs() <= 1e-11);
    }

    Ok(())
}

#[test]
fn ols_shift_invariance_extreme_scales_and_ill_conditioned_poly_qr_parity() -> so_core::SoResult<()>
{
    let mut rng = SoRng::seed(202_855);

    // 1. +1e7 response shift invariance on BOTH exact-unit intercept and non-unit constant (2.0)
    //    design matrices (C-order & F-order) vs independent textbook QR.
    let n_shift = 400usize;
    let p_shift = 6usize;
    let shift = 1e7_f64;
    for &c0 in &[1.0_f64, 2.0_f64] {
        let x_f = Mat::from_fn(n_shift, p_shift, |_, j| {
            if j == 0 { c0 } else { rng.standard_normal() }
        });
        let x_c_data = so_linalg::mat_to_row_major(x_f.as_ref());
        let x_c = so_linalg::mat_ref_row_major(&x_c_data, n_shift, p_shift)?;
        let beta_true = [1.2 / c0, -0.7, 0.45, -1.1, 0.3, 0.85];
        let sig = so_linalg::mat_vec_mul(x_f.as_ref(), &beta_true)?;
        let y_base: Vec<f64> = sig
            .iter()
            .map(|&s| s + 0.5 * rng.standard_normal())
            .collect();
        let y_shifted: Vec<f64> = y_base.iter().map(|&v| v + shift).collect();
        // Recover the exact Sterbenz-unshifted response (`y_exact_base + shift == y_shifted` to
        // 0 ULP) so the oracle compares true solver shift invariance without measuring the
        // ~1 ULP(1e7) = 1.86e-9 input quantization lost when forming `y_base + shift`.
        let y_exact_base: Vec<f64> = y_shifted.iter().map(|&v| v - shift).collect();

        let qr_ref = so_linalg::ColPivQrSolver::factor(x_f.as_ref(), None)?;
        let beta_base_qr = qr_ref.solve_ls(so_linalg::col_ref_from_slice(&y_exact_base))?;
        let hat_qr = qr_ref.hat_diag()?;

        let fit_c = OlsModel::fit(x_c, &y_shifted, None)?;
        let fit_f = OlsModel::fit(x_f.as_ref(), &y_shifted, None)?;
        for (tag, fit) in [("C-order", &fit_c), ("F-order", &fit_f)] {
            let int_expected = beta_base_qr[0] + shift / c0;
            let int_rel = (fit.coefficients[0] - int_expected).abs() / int_expected.abs();
            assert!(
                int_rel <= 1e-13,
                "c0={c0} {tag} +1e7 intercept rel err={int_rel:e}"
            );
            for j in 1..p_shift {
                let slope_err = (fit.coefficients[j] - beta_base_qr[j]).abs();
                assert!(
                    slope_err <= 1e-11 * beta_base_qr[j].abs().max(1.0),
                    "c0={c0} {tag} +1e7 slope[{j}] err={slope_err:e}: got={}, ref={}",
                    fit.coefficients[j],
                    beta_base_qr[j]
                );
            }
            for i in 0..n_shift {
                assert!(
                    (fit.hat_diag[i] - hat_qr[i]).abs() <= 1e-13,
                    "c0={c0} {tag} +1e7 hat_diag[{i}] mismatch"
                );
            }
        }
    }

    // 2. Ill-conditioned polynomial LRE parity against independent textbook QR:
    //    (a) degree-6 polynomial on [-1, 1] (kappa ~ 50 -> EquilibratedChol + compensated refinement)
    //    (b) degree-3 shifted polynomial on [5, 6] (kappa ~ 8e3 -> automatic QR fallback).
    let n_poly = 120usize;
    let p_deg6 = 7usize;
    let x_deg6_f = Mat::from_fn(n_poly, p_deg6, |i, j| {
        let t = -1.0 + 2.0 * (i as f64) / ((n_poly - 1) as f64);
        t.powi(j as i32)
    });
    let x_deg6_c_data = so_linalg::mat_to_row_major(x_deg6_f.as_ref());
    let x_deg6_c = so_linalg::mat_ref_row_major(&x_deg6_c_data, n_poly, p_deg6)?;
    let beta_deg6 = [1.0, -2.0, 3.0, -1.5, 0.75, -0.5, 0.25];
    let y_deg6 = so_linalg::mat_vec_mul(x_deg6_f.as_ref(), &beta_deg6)?;
    let qr_deg6 = so_linalg::ColPivQrSolver::factor(x_deg6_f.as_ref(), None)?;
    let beta_deg6_qr = qr_deg6.solve_ls(so_linalg::col_ref_from_slice(&y_deg6))?;
    let fit_deg6_c = OlsModel::fit(x_deg6_c, &y_deg6, None)?;
    let fit_deg6_f = OlsModel::fit(x_deg6_f.as_ref(), &y_deg6, None)?;
    for j in 0..p_deg6 {
        let denom = beta_deg6[j].abs().max(1.0);
        assert!(
            (fit_deg6_c.coefficients[j] - beta_deg6[j]).abs() / denom <= 1e-12,
            "deg6 C-order LRE < 12 on beta[{j}]"
        );
        assert!(
            (fit_deg6_f.coefficients[j] - beta_deg6[j]).abs() / denom <= 1e-12,
            "deg6 F-order LRE < 12 on beta[{j}]"
        );
        assert!(
            (fit_deg6_c.coefficients[j] - beta_deg6_qr[j]).abs() / denom <= 1e-12,
            "deg6 C-order vs QR mismatch on beta[{j}]"
        );
    }

    let p_deg3 = 4usize;
    let x_deg3_f = Mat::from_fn(n_poly, p_deg3, |i, j| {
        let t = 5.0 + (i as f64) / ((n_poly - 1) as f64);
        t.powi(j as i32)
    });
    let x_deg3_c_data = so_linalg::mat_to_row_major(x_deg3_f.as_ref());
    let x_deg3_c = so_linalg::mat_ref_row_major(&x_deg3_c_data, n_poly, p_deg3)?;
    let beta_deg3 = [2.5, -1.25, 0.5, -0.125];
    let y_deg3 = so_linalg::mat_vec_mul(x_deg3_f.as_ref(), &beta_deg3)?;
    let qr_deg3 = so_linalg::ColPivQrSolver::factor_equilibrated(x_deg3_f.as_ref())?;
    let beta_deg3_qr = qr_deg3.solve_ls(so_linalg::col_ref_from_slice(&y_deg3))?;
    let fit_deg3_c = OlsModel::fit(x_deg3_c, &y_deg3, None)?;
    let fit_deg3_f = OlsModel::fit(x_deg3_f.as_ref(), &y_deg3, None)?;
    for j in 0..p_deg3 {
        let denom = beta_deg3[j].abs().max(1.0);
        assert!(
            (fit_deg3_c.coefficients[j] - beta_deg3[j]).abs() / denom <= 1e-9,
            "shifted deg3 C-order vs exact mismatch on beta[{j}]"
        );
        assert!(
            (fit_deg3_c.coefficients[j] - beta_deg3_qr[j]).abs() / denom <= 1e-9,
            "shifted deg3 C-order vs equilibrated QR mismatch on beta[{j}]"
        );
        assert_eq!(
            fit_deg3_c.coefficients[j].to_bits(),
            fit_deg3_f.coefficients[j].to_bits(),
            "shifted deg3 QR fallback C vs F bit drift on beta[{j}]"
        );
    }

    // 3. Extreme scale invariance (1e-140 and 1e140) across C-order & F-order.
    let n_sc = 80usize;
    let p_sc = 4usize;
    let x_base = Mat::from_fn(
        n_sc,
        p_sc,
        |_, j| {
            if j == 0 { 1.0 } else { rng.standard_normal() }
        },
    );
    let y_sc: Vec<f64> = (0..n_sc)
        .map(|i| {
            1.0 + 0.8 * x_base[(i, 1)] - 0.6 * x_base[(i, 2)]
                + 0.4 * x_base[(i, 3)]
                + 0.3 * rng.standard_normal()
        })
        .collect();
    let base_fit = OlsModel::fit(x_base.as_ref(), &y_sc, None)?;
    for &scale in &[1e-14_f64, 1e-140_f64, 1e140_f64] {
        let x_s_f = Mat::from_fn(n_sc, p_sc, |i, j| x_base[(i, j)] * scale);
        let x_s_c_data = so_linalg::mat_to_row_major(x_s_f.as_ref());
        let x_s_c = so_linalg::mat_ref_row_major(&x_s_c_data, n_sc, p_sc)?;
        for fit_s in [
            OlsModel::fit(x_s_c, &y_sc, None)?,
            OlsModel::fit(x_s_f.as_ref(), &y_sc, None)?,
        ] {
            assert!((fit_s.r_squared - base_fit.r_squared).abs() <= 1e-12);
            for j in 0..p_sc {
                let b_rel = (fit_s.coefficients[j] * scale - base_fit.coefficients[j]).abs()
                    / base_fit.coefficients[j].abs().max(1.0);
                assert!(b_rel <= 1e-12, "scale={scale:e} beta[{j}] rel={b_rel:e}");
                let se_rel = (fit_s.std_errors[j] * scale - base_fit.std_errors[j]).abs()
                    / base_fit.std_errors[j].abs().max(1.0);
                assert!(se_rel <= 1e-12, "scale={scale:e} se[{j}] rel={se_rel:e}");
                let vif_rel = (fit_s.vif[j] - base_fit.vif[j]).abs() / base_fit.vif[j].max(1.0);
                assert!(
                    vif_rel <= 1e-12,
                    "scale={scale:e} vif[{j}] rel={vif_rel:e} (got={}, base={})",
                    fit_s.vif[j],
                    base_fit.vif[j]
                );
            }
            for i in 0..n_sc {
                assert!(
                    (fit_s.hat_diag[i] - base_fit.hat_diag[i]).abs() <= 1e-12,
                    "scale={scale:e} hat_diag[{i}] drift"
                );
            }
        }
    }

    // 4. Canonical NaN/Inf reporting and x-before-y error precedence on fused Pass 1 (n >= 4*p).
    let mut x_nan_f = x_base.clone();
    x_nan_f[(7, 2)] = f64::NAN;
    let x_nan_c_data = so_linalg::mat_to_row_major(x_nan_f.as_ref());
    let x_nan_c = so_linalg::mat_ref_row_major(&x_nan_c_data, n_sc, p_sc)?;
    let mut y_nan = y_sc.clone();
    y_nan[3] = f64::INFINITY;
    let expected_idx = 2 * n_sc + 7;
    for x_view in [x_nan_c, x_nan_f.as_ref()] {
        assert!(matches!(
            OlsModel::fit(x_view, &y_sc, None),
            Err(SoError::NonFiniteInput { ref name, index }) if name == "x" && index == expected_idx
        ));
        assert!(matches!(
            OlsModel::fit(x_view, &y_nan, None),
            Err(SoError::NonFiniteInput { ref name, index }) if name == "x" && index == expected_idx
        ));
    }
    assert!(matches!(
        OlsModel::fit(x_base.as_ref(), &y_nan, None),
        Err(SoError::NonFiniteInput { ref name, index }) if name == "y" && index == 3
    ));

    Ok(())
}

#[test]
fn phase_c_231_multiscale_refinement_and_vif_scale_invariance() -> so_core::SoResult<()> {
    // 1. Finding #2: Multi-scale zero-mean coefficient vector (`beta_true = [0, 2^38, 1]`)
    //    on a well-conditioned correlated dyadic design (`cond_sq_bound ~ 4.58 <= 64`, `mean(y) == 0`).
    //    `needs_compensated_refinement` must escalate via dynamic-range ratio so `beta[2]` and `rss`
    //    preserve full precision instead of suffering ~6.5% RSS corruption.
    let n = 512usize;
    let p = 3usize;
    let mut z0 = vec![0.0_f64; n];
    let mut z1 = vec![0.0_f64; n];
    let mut e_true = vec![0.0_f64; n];
    // Construct exact dyadic zero-mean u_i orthogonal to [1, z0], and e_true orthogonal to
    // [1, z0, z1]: on each 4-row sub-block z0 = (+1,-1,+1,-1) and u = (+0.5,+0.5,-0.5,-0.5),
    // while e_true is constant per 4-row sub-block and alternates (+1/64, -1/64, 0, 0) across
    // 16-row blocks so sum(e) = sum(z0*e) = sum(z1*e) = 0 identically.
    for i in 0..n {
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        let u_sub = if (i % 4) < 2 { 0.5 } else { -0.5 };
        let w_e = match (i / 4) % 4 {
            0 => 1.0 / 64.0,
            1 => -1.0 / 64.0,
            _ => 0.0,
        };
        z0[i] = s;
        z1[i] = 0.5 * s + u_sub;
        e_true[i] = w_e;
    }
    // Verify exact orthogonality of e_true to [1, z0, z1] (all dyadic sums exact 0.0).
    let sum_e: f64 = e_true.iter().sum();
    let dot_z0_e: f64 = z0.iter().zip(e_true.iter()).map(|(&a, &b)| a * b).sum();
    let dot_z1_e: f64 = z1.iter().zip(e_true.iter()).map(|(&a, &b)| a * b).sum();
    assert_eq!(sum_e, 0.0);
    assert_eq!(dot_z0_e, 0.0);
    assert_eq!(dot_z1_e, 0.0);

    let rss_true: f64 = e_true.iter().map(|&e| e * e).sum();
    let big = (1u64 << 38) as f64;
    let x_f = Mat::from_fn(n, p, |i, j| match j {
        0 => 1.0,
        1 => z0[i],
        _ => z1[i],
    });
    let x_c_data = so_linalg::mat_to_row_major(x_f.as_ref());
    let x_c = so_linalg::mat_ref_row_major(&x_c_data, n, p)?;
    let y: Vec<f64> = (0..n)
        .map(|i| big * z0[i] + 1.0 * z1[i] + e_true[i])
        .collect();

    for (tag, xv) in [("C-order", x_c), ("F-order", x_f.as_ref())] {
        let fit = OlsModel::fit(xv, &y, None)?;
        assert!(
            fit.coefficients[0].abs() <= 1e-12,
            "{tag} multi-scale intercept drift: {}",
            fit.coefficients[0]
        );
        assert!(
            (fit.coefficients[1] - big).abs() / big <= 1e-14,
            "{tag} multi-scale beta[1] drift: {}",
            fit.coefficients[1]
        );
        assert!(
            (fit.coefficients[2] - 1.0).abs() <= 1e-12,
            "{tag} multi-scale beta[2] LRE loss: got={}",
            fit.coefficients[2]
        );
        assert!(
            (fit.rss - rss_true).abs() / rss_true <= 1e-10,
            "{tag} multi-scale RSS corruption: got={}, true={rss_true}",
            fit.rss
        );
    }

    // 2. Finding #3: VIF scale invariance at 1e-14, 1e-140, and 1e140 on strongly correlated
    //    predictors (VIF ~ 55.5) AND on rank-deficient collinear micro-scale predictors (VIF = inf).
    let mut rng = SoRng::seed(202_899);
    let n_v = 80usize;
    let z_a: Vec<f64> = (0..n_v).map(|_| rng.standard_normal()).collect();
    let z_b: Vec<f64> = (0..n_v).map(|_| rng.standard_normal()).collect();
    let rho = 0.99_f64;
    let s_rho = (1.0 - rho * rho).sqrt();
    let x_corr_base = Mat::from_fn(n_v, 3, |i, j| match j {
        0 => 1.0,
        1 => z_a[i],
        _ => rho * z_a[i] + s_rho * z_b[i],
    });
    let y_v: Vec<f64> = (0..n_v)
        .map(|i| {
            1.0 + 0.5 * x_corr_base[(i, 1)] - 0.3 * x_corr_base[(i, 2)]
                + 0.2 * rng.standard_normal()
        })
        .collect();
    let base_corr_fit = OlsModel::fit(x_corr_base.as_ref(), &y_v, None)?;
    assert!(base_corr_fit.vif[1] > 40.0 && base_corr_fit.vif[2] > 40.0);

    for &scale in &[1e-14_f64, 1e-140_f64, 1e140_f64] {
        let x_s_f = Mat::from_fn(n_v, 3, |i, j| x_corr_base[(i, j)] * scale);
        let x_s_c_data = so_linalg::mat_to_row_major(x_s_f.as_ref());
        let x_s_c = so_linalg::mat_ref_row_major(&x_s_c_data, n_v, 3)?;
        for (tag, xv) in [("C-order", x_s_c), ("F-order", x_s_f.as_ref())] {
            let fit = OlsModel::fit(xv, &y_v, None)?;
            assert_eq!(fit.vif[0], 1.0, "{tag} scale={scale:e} intercept VIF");
            for j in 1..3 {
                let rel = (fit.vif[j] - base_corr_fit.vif[j]).abs() / base_corr_fit.vif[j];
                assert!(
                    rel <= 1e-12,
                    "{tag} scale={scale:e} correlated VIF[{j}] rel={rel:e} (got={}, base={})",
                    fit.vif[j],
                    base_corr_fit.vif[j]
                );
            }
        }
    }

    // Collinear micro-scale predictors (`x_2 = 2 * x_1` scaled by `1e-140`): VIF must be `[1.0, inf, inf]`.
    let x_collin_micro = Mat::from_fn(n_v, 3, |i, j| match j {
        0 => 1e-140,
        1 => z_a[i] * 1e-140,
        _ => (2.0 * z_a[i]) * 1e-140,
    });
    let fit_collin = OlsModel::fit(x_collin_micro.as_ref(), &y_v, None)?;
    assert_eq!(fit_collin.vif[0], 1.0);
    assert!(fit_collin.vif[1].is_infinite());
    assert!(fit_collin.vif[2].is_infinite());

    Ok(())
}

#[test]
fn hac_small_sample_correction_scaling_and_df_resid_guard() -> so_core::SoResult<()> {
    let mut rng = SoRng::seed(202_617);
    let n = 64usize;
    let p = 3usize;
    let x = Mat::from_fn(n, p, |i, j| match j {
        0 => 1.0,
        1 => rng.standard_normal(),
        _ => 0.4 * ((i as f64) * 0.2).sin() + rng.standard_normal(),
    });
    let mut eps = vec![0.0_f64; n];
    for t in 0..n {
        let prev = if t > 0 { eps[t - 1] } else { 0.0 };
        eps[t] = 0.55 * prev + rng.standard_normal();
    }
    let y: Vec<f64> = (0..n)
        .map(|i| 1.25 - 0.75 * x[(i, 1)] + 2.1 * x[(i, 2)] + eps[i])
        .collect();

    let fit = OlsModel::fit(x.as_ref(), &y, None)?;
    let expected_ratio = (n as f64) / fit.df_resid;
    let expected_se_ratio = expected_ratio.sqrt();

    for kernel in [
        HacKernel::Bartlett,
        HacKernel::Parzen,
        HacKernel::QuadraticSpectral,
    ] {
        for lags in [Some(0), Some(4), None] {
            let req_unadj = VcovRequest::new(VcovKind::hac(kernel, lags), fit.df_resid);
            let req_adj = VcovRequest::new(
                VcovKind::hac_with_correction(kernel, lags, true),
                fit.df_resid,
            );
            let fit_unadj = fit.with_vcov(x.as_ref(), &req_unadj)?;
            let fit_adj = fit.with_vcov(x.as_ref(), &req_adj)?;

            for i in 0..p {
                for j in 0..p {
                    let expected = fit_unadj.vcov[(i, j)] * expected_ratio;
                    assert!(
                        (fit_adj.vcov[(i, j)] - expected).abs() <= 1e-13 * expected.abs().max(1.0),
                        "kernel={kernel:?} lags={lags:?} vcov({i},{j}): got {}, expected {expected}",
                        fit_adj.vcov[(i, j)]
                    );
                }
                let expected_se = fit_unadj.std_errors[i] * expected_se_ratio;
                assert!(
                    (fit_adj.std_errors[i] - expected_se).abs() <= 1e-13 * expected_se.max(1.0),
                    "kernel={kernel:?} lags={lags:?} se[{i}]: got {}, expected {expected_se}",
                    fit_adj.std_errors[i]
                );
            }
        }
    }

    // Explicit `df_resid <= 0` / non-finite rejection when `small_sample_correction = true`.
    let scores = Mat::from_fn(n, p, |i, j| x[(i, j)] * fit.residuals[i]);
    let bread = so_linalg::ColPivQrSolver::factor(x.as_ref(), None)?.xtx_pinv()?;
    for bad_df in [0.0, -2.0, f64::NAN, f64::INFINITY] {
        let bad_req = VcovRequest::new(
            VcovKind::hac_with_correction(HacKernel::Bartlett, Some(2), true),
            bad_df,
        );
        assert!(matches!(
            compute_sandwich_vcov(bread.as_ref(), scores.as_ref(), &bad_req),
            Err(SoError::InvalidInput(_))
        ));
    }
    // Unadjusted HAC with `df_resid == 0.0` remains valid (no division by df_resid).
    let ok_req = VcovRequest::new(VcovKind::hac(HacKernel::Bartlett, Some(2)), 0.0);
    assert!(compute_sandwich_vcov(bread.as_ref(), scores.as_ref(), &ok_req).is_ok());

    // Saturated design (`n == p`, `df_resid == 0`) rejects HAC SSC cleanly in `compute_linear_sandwich_vcov`.
    let x_sat = Mat::from_fn(p, p, |i, j| x[(i, j)]);
    let resid_sat = vec![0.25_f64; p];
    assert!(matches!(
        compute_linear_sandwich_vcov(
            x_sat.as_ref(),
            &resid_sat,
            None,
            VcovKind::hac_with_correction(HacKernel::Bartlett, Some(1), true),
            None,
            true,
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(
        compute_linear_sandwich_vcov(
            x_sat.as_ref(),
            &resid_sat,
            None,
            VcovKind::hac(HacKernel::Bartlett, Some(1)),
            None,
            true,
        )
        .is_ok()
    );

    Ok(())
}

#[test]
fn adr005_linear_15digit_fixtures_and_invariances() {
    use so_core::{MissingPolicy, WeightKind, Weights};
    use so_linalg::{mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

    let x_rows: [[f64; 2]; 6] = [
        [1.0, 0.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [1.0, 3.0],
        [1.0, 4.0],
        [1.0, 99.0],
    ];
    let x = Mat::from_fn(6, 2, |i, j| x_rows[i][j]);
    let y = vec![1.2, 2.1, 2.9, 4.2, 5.1, -500.0];
    let fw = vec![2.0, 1.0, 3.0, 2.0, 1.0, 0.0];
    let aw = vec![0.5, 1.5, 2.0, 0.8, 1.2, 0.0];

    // 1. Frequency OLS: 15-digit fixtures + exact row-replication identity across Homoskedastic & HC0..HC4.
    let w_freq = Weights::frequency(fw.clone()).expect("valid frequency weights");
    let fit_f =
        OlsModel::fit_with_options(x.as_ref(), &y, &w_freq, MissingPolicy::Raise, None, None)
            .expect("freq OLS fit");
    assert_eq!(fit_f.weight_kind, WeightKind::Frequency);
    assert_eq!(fit_f.n_active, 5);
    assert!((fit_f.n_eff - 9.0).abs() <= 1e-14);
    assert!((fit_f.df_resid - 7.0).abs() <= 1e-14);
    assert_eq!(fit_f.hat_diag[5], 0.0);
    assert!((fit_f.coefficients[0] - 1.105_970_149_253_732_4).abs() <= 1e-12);
    assert!((fit_f.coefficients[1] - 0.985_074_626_865_671_2).abs() <= 1e-12);
    assert!((fit_f.sigma - 0.147_473_390_321_368).abs() <= 1e-12);
    assert!((fit_f.std_errors[0] - 0.087_339_398_030_886_93).abs() <= 1e-12);
    assert!((fit_f.std_errors[1] - 0.038_219_281_653_619_65).abs() <= 1e-12);

    // Expanded unweighted dataset matching fw = [2,1,3,2,1,0].
    let mut x_exp_rows = Vec::new();
    let mut y_exp = Vec::new();
    let mut cl_exp = Vec::new();
    let cl_comp = vec![0usize, 0, 1, 1, 2, 99];
    for i in 0..6 {
        let reps = fw[i] as usize;
        for _ in 0..reps {
            x_exp_rows.push(x_rows[i]);
            y_exp.push(y[i]);
            cl_exp.push(cl_comp[i]);
        }
    }
    let x_exp = Mat::from_fn(y_exp.len(), 2, |i, j| x_exp_rows[i][j]);
    let fit_exp = OlsModel::fit(x_exp.as_ref(), &y_exp, None).expect("expanded OLS");
    assert!((fit_f.log_likelihood - fit_exp.log_likelihood).abs() <= 1e-12);
    assert!((fit_f.aic - fit_exp.aic).abs() <= 1e-12);
    assert!((fit_f.bic - fit_exp.bic).abs() <= 1e-12);

    for kind in [
        VcovKind::HC0,
        VcovKind::HC1,
        VcovKind::HC2,
        VcovKind::HC3,
        VcovKind::HC4,
    ] {
        let req_f = VcovRequest::new(kind, 0.0);
        let f_opt = OlsModel::fit_with_options(
            x.as_ref(),
            &y,
            &w_freq,
            MissingPolicy::Raise,
            Some(&req_f),
            None,
        )
        .expect("freq HC fit");
        let f_wv = fit_f.with_vcov(x.as_ref(), &req_f).expect("freq with_vcov");
        let e_wv = fit_exp
            .with_vcov(x_exp.as_ref(), &VcovRequest::new(kind, fit_exp.df_resid))
            .expect("expanded HC");
        for j in 0..2 {
            assert!(
                (f_opt.std_errors[j] - e_wv.std_errors[j]).abs() <= 1e-12,
                "freq {kind} SE mismatch at {j}: {} vs {}",
                f_opt.std_errors[j],
                e_wv.std_errors[j]
            );
            assert!((f_wv.std_errors[j] - e_wv.std_errors[j]).abs() <= 1e-12);
        }
        if kind == VcovKind::HC3 {
            assert!((f_opt.std_errors[0] - 0.080_832_929_500_050_89).abs() <= 1e-12);
            assert!((f_opt.std_errors[1] - 0.034_344_254_051_826_25).abs() <= 1e-12);
        }
    }
    // Clustered frequency weights vs expanded (including dead cluster 99 with w=0).
    let req_cl_f = VcovRequest::new(
        VcovKind::Clustered {
            groups: 3,
            small_sample_correction: true,
        },
        0.0,
    )
    .with_cluster(ClusterSpec::OneWay(&cl_comp));
    let f_cl = OlsModel::fit_with_options(
        x.as_ref(),
        &y,
        &w_freq,
        MissingPolicy::Raise,
        Some(&req_cl_f),
        None,
    )
    .expect("freq clustered");
    let e_cl = fit_exp
        .with_vcov(
            x_exp.as_ref(),
            &VcovRequest::new(
                VcovKind::Clustered {
                    groups: 3,
                    small_sample_correction: true,
                },
                fit_exp.df_resid,
            )
            .with_cluster(ClusterSpec::OneWay(&cl_exp)),
        )
        .expect("expanded clustered");
    for j in 0..2 {
        assert!((f_cl.std_errors[j] - e_cl.std_errors[j]).abs() <= 1e-12);
    }

    // 2. Analytic WLS: 15-digit fixtures + scale invariance (7.5, 1e120, dyadic 0-ULP 8.0).
    let w_an = Weights::analytic(aw.clone()).expect("valid analytic weights");
    let fit_a = WlsModel::fit_weighted(x.as_ref(), &y, &w_an, MissingPolicy::Raise, None, None)
        .expect("analytic WLS");
    assert_eq!(fit_a.n_active, 5);
    assert!((fit_a.df_resid - 3.0).abs() <= 1e-14);
    assert!((fit_a.coefficients[0] - 1.052_300_868_600_997_8).abs() <= 1e-12);
    assert!((fit_a.coefficients[1] - 1.001_275_180_188_504_7).abs() <= 1e-12);
    assert!((fit_a.log_likelihood - 3.399_576_395_356_001).abs() <= 1e-12);
    assert!((fit_a.std_errors[0] - 0.133_705_247_528_481_17).abs() <= 1e-12);
    assert!((fit_a.std_errors[1] - 0.054_660_909_453_481_86).abs() <= 1e-12);

    let fit_a_hc2 = fit_a
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC2, 0.0))
        .expect("analytic HC2");
    assert!((fit_a_hc2.std_errors[0] - 0.106_343_425_071_002_13).abs() <= 1e-12);
    assert!((fit_a_hc2.std_errors[1] - 0.033_429_900_636_153_545).abs() <= 1e-12);

    let fit_a_hc3 = fit_a
        .with_vcov(x.as_ref(), &VcovRequest::new(VcovKind::HC3, 0.0))
        .expect("analytic HC3");
    assert!((fit_a_hc3.std_errors[0] - 0.135_939_745_085_366_27).abs() <= 1e-12);
    assert!((fit_a_hc3.std_errors[1] - 0.047_123_306_090_063_05).abs() <= 1e-12);

    // Scale invariance: w -> 7.5*w, w -> 1e120*w, dyadic w -> 8.0*w (0 ULP!).
    let x_pred = Mat::from_fn(2, 2, |i, j| if j == 0 { 1.0 } else { (i + 1) as f64 });
    let pred_a = fit_a
        .predict_with_intervals(x_pred.as_ref(), 0.05)
        .expect("predict_with_intervals");
    for &c in &[7.5_f64, 1e120_f64, 8.0_f64] {
        let w_sc = Weights::analytic(aw.iter().map(|&v| v * c).collect()).expect("scaled weights");
        let fit_s = WlsModel::fit_weighted(x.as_ref(), &y, &w_sc, MissingPolicy::Raise, None, None)
            .expect("scaled analytic WLS");
        let pred_s = fit_s
            .predict_with_intervals(x_pred.as_ref(), 0.05)
            .expect("scaled predict");
        for j in 0..2 {
            if c == 8.0 {
                assert_eq!(
                    fit_s.coefficients[j].to_bits(),
                    fit_a.coefficients[j].to_bits()
                );
                assert_eq!(fit_s.std_errors[j].to_bits(), fit_a.std_errors[j].to_bits());
            } else {
                assert!((fit_s.coefficients[j] - fit_a.coefficients[j]).abs() <= 1e-13);
                assert!((fit_s.std_errors[j] - fit_a.std_errors[j]).abs() <= 1e-13);
            }
        }
        assert!((fit_s.log_likelihood - fit_a.log_likelihood).abs() <= 1e-12);
        assert!((fit_s.aic - fit_a.aic).abs() <= 1e-12);
        assert!((fit_s.bic - fit_a.bic).abs() <= 1e-12);
        for i in 0..2 {
            assert!((pred_s.se_obs[i] - pred_a.se_obs[i]).abs() <= 1e-13);
        }
    }

    // 3. Sampling weights: normalized sigma^2, None in FitDiagnostics, scale-invariant HC1.
    let w_samp = Weights::sampling(aw.clone()).expect("sampling weights");
    let fit_p = WlsModel::fit_weighted(
        x.as_ref(),
        &y,
        &w_samp,
        MissingPolicy::Raise,
        Some(&VcovRequest::new(VcovKind::HC1, 0.0)),
        None,
    )
    .expect("sampling HC1");
    let diag_p = fit_p.diagnostics();
    assert!(diag_p.log_likelihood.is_none());
    assert!(diag_p.aic.is_none());
    assert!(diag_p.bic.is_none());
    let w_samp_8 =
        Weights::sampling(aw.iter().map(|&v| v * 8.0).collect()).expect("scaled pweight");
    let fit_p8 = WlsModel::fit_weighted(
        x.as_ref(),
        &y,
        &w_samp_8,
        MissingPolicy::Raise,
        Some(&VcovRequest::new(VcovKind::HC1, 0.0)),
        None,
    )
    .expect("scaled sampling HC1");
    assert_eq!(fit_p.sigma.to_bits(), fit_p8.sigma.to_bits());
    for j in 0..2 {
        assert_eq!(
            fit_p.coefficients[j].to_bits(),
            fit_p8.coefficients[j].to_bits()
        );
        assert_eq!(
            fit_p.std_errors[j].to_bits(),
            fit_p8.std_errors[j].to_bits()
        );
    }

    // 4. RowMajor == ColMajor parity for weighted WLS.
    let x_row_buf = mat_to_row_major(x.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, 6, 2).expect("row major view");
    let x_ref = x.as_ref();
    let x_col_buf: Vec<f64> = (0..2)
        .flat_map(|j| (0..6).map(move |i| x_ref[(i, j)]))
        .collect();
    let x_col = mat_ref_col_major(&x_col_buf, 6, 2).expect("col major view");
    let fit_rm = WlsModel::fit_weighted(x_row, &y, &w_an, MissingPolicy::Raise, None, None)
        .expect("row major WLS");
    let fit_cm = WlsModel::fit_weighted(x_col, &y, &w_an, MissingPolicy::Raise, None, None)
        .expect("col major WLS");
    for j in 0..2 {
        assert!((fit_rm.coefficients[j] - fit_cm.coefficients[j]).abs() <= 1e-13);
        assert!((fit_rm.std_errors[j] - fit_cm.std_errors[j]).abs() <= 1e-13);
    }
}

#[test]
fn adr005_glm_15digit_fixtures_and_refusals() {
    use so_core::{MissingPolicy, Weights};
    use so_linalg::{mat_ref_row_major, mat_to_row_major};

    let x_rows: [[f64; 2]; 6] = [
        [1.0, 0.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [1.0, 3.0],
        [1.0, 4.0],
        [1.0, 99.0],
    ];
    let x = Mat::from_fn(6, 2, |i, j| x_rows[i][j]);
    let y_pos = vec![1.0, 3.0, 2.0, 6.0, 8.0, 999.0];
    let fw = vec![2.0, 1.0, 3.0, 2.0, 1.0, 0.0];
    let aw = vec![0.5, 1.5, 2.0, 0.8, 1.2, 0.0];

    // 1. Gamma(log) Frequency 15-digit fixture + exact row-replication identity.
    let cfg_gf = GlmConfig::new(GlmFamily::Gamma)
        .with_link(GlmLink::Log)
        .with_weights(Weights::frequency(fw.clone()).expect("fw"));
    let fit_gf = GlmModel::fit(x.as_ref(), &y_pos, &cfg_gf, None).expect("Gamma freq fit");
    assert!((fit_gf.coefficients[0] - 0.071_299_366_594_706_2).abs() <= 1e-9);
    assert!((fit_gf.coefficients[1] - 0.506_620_337_768_670_4).abs() <= 1e-9);
    assert!((fit_gf.std_errors[0] - 0.211_168_784_710_080_5).abs() <= 1e-9);
    assert!((fit_gf.std_errors[1] - 0.092_406_398_959_069_84).abs() <= 1e-9);
    assert!((fit_gf.scale - 0.127_135_367_132_232).abs() <= 1e-9);

    let mut x_exp_rows = Vec::new();
    let mut y_exp = Vec::new();
    for i in 0..6 {
        for _ in 0..(fw[i] as usize) {
            x_exp_rows.push(x_rows[i]);
            y_exp.push(y_pos[i]);
        }
    }
    let x_exp = Mat::from_fn(y_exp.len(), 2, |i, j| x_exp_rows[i][j]);
    for (family, link) in [
        (GlmFamily::Gaussian, GlmLink::Identity),
        (GlmFamily::Poisson, GlmLink::Log),
        (GlmFamily::Gamma, GlmLink::Log),
        (GlmFamily::InverseGaussian, GlmLink::Log),
    ] {
        let cf = GlmConfig::new(family)
            .with_link(link)
            .with_weights(Weights::frequency(fw.clone()).expect("fw"));
        let ce = GlmConfig::new(family).with_link(link);
        let ff = GlmModel::fit(x.as_ref(), &y_pos, &cf, None).expect("freq GLM");
        let fe = GlmModel::fit(x_exp.as_ref(), &y_exp, &ce, None).expect("expanded GLM");
        for j in 0..2 {
            assert!((ff.coefficients[j] - fe.coefficients[j]).abs() <= 1e-9);
            assert!((ff.std_errors[j] - fe.std_errors[j]).abs() <= 1e-9);
        }
        assert!((ff.log_likelihood - fe.log_likelihood).abs() <= 1e-9);
        assert!((ff.aic - fe.aic).abs() <= 1e-9);
        assert!((ff.bic - fe.bic).abs() <= 1e-9);
    }

    // 2. Gamma(log) Analytic 15-digit SE + scale invariance (7.5, 1e120, dyadic 8.0) + RowMajor parity.
    let cfg_ga = GlmConfig::new(GlmFamily::Gamma)
        .with_link(GlmLink::Log)
        .with_weights(Weights::analytic(aw.clone()).expect("aw"));
    let fit_ga = GlmModel::fit(x.as_ref(), &y_pos, &cfg_ga, None).expect("Gamma analytic");
    assert!((fit_ga.std_errors[0] - 0.375_234_220_573_918_5).abs() <= 1e-9);
    assert!((fit_ga.std_errors[1] - 0.153_401_935_479_531_04).abs() <= 1e-9);

    let x_row_buf = mat_to_row_major(x.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, 6, 2).expect("row major");
    let fit_ga_rm = GlmModel::fit(x_row, &y_pos, &cfg_ga, None).expect("row major Gamma");
    for j in 0..2 {
        assert!((fit_ga_rm.coefficients[j] - fit_ga.coefficients[j]).abs() <= 1e-12);
        assert!((fit_ga_rm.std_errors[j] - fit_ga.std_errors[j]).abs() <= 1e-12);
    }

    for &c in &[7.5_f64, 1e120_f64, 8.0_f64] {
        let cfg_sc = GlmConfig::new(GlmFamily::Gamma)
            .with_link(GlmLink::Log)
            .with_weights(Weights::analytic(aw.iter().map(|&v| v * c).collect()).expect("scaled"));
        let fit_sc = GlmModel::fit(x.as_ref(), &y_pos, &cfg_sc, None).expect("scaled Gamma");
        for j in 0..2 {
            assert!((fit_sc.coefficients[j] - fit_ga.coefficients[j]).abs() <= 1e-12);
            assert!((fit_sc.std_errors[j] - fit_ga.std_errors[j]).abs() <= 1e-12);
        }
    }

    // 3. Mandatory GLM refusals.
    // 3a. Analytic + fixed-dispersion (Poisson/Binomial/Fixed) + Homoskedastic -> InvalidInput; HC0 succeeds.
    let cfg_pois_bad = GlmConfig::new(GlmFamily::Poisson)
        .with_link(GlmLink::Log)
        .with_weights(Weights::analytic(aw.clone()).expect("aw"));
    assert!(matches!(
        GlmModel::fit(x.as_ref(), &y_pos, &cfg_pois_bad, None),
        Err(SoError::InvalidInput(_))
    ));
    let mut cfg_pois_hc0 = cfg_pois_bad.clone();
    cfg_pois_hc0.vcov_kind = VcovKind::HC0;
    assert!(GlmModel::fit(x.as_ref(), &y_pos, &cfg_pois_hc0, None).is_ok());

    let mut cfg_fixed_bad = GlmConfig::new(GlmFamily::Gaussian)
        .with_weights(Weights::analytic(aw.clone()).expect("aw"));
    cfg_fixed_bad.scale_method = ScaleMethod::Fixed(1.0);
    assert!(matches!(
        GlmModel::fit(x.as_ref(), &y_pos, &cfg_fixed_bad, None),
        Err(SoError::InvalidInput(_))
    ));

    // 3b. Mutual exclusion: both non-Uniform weights AND Some(prior_weights) -> InvalidInput.
    let cfg_both = GlmConfig::new(GlmFamily::Gaussian)
        .with_weights(Weights::analytic(aw.clone()).expect("aw"))
        .with_prior_weights(vec![1.0; 6]);
    assert!(matches!(
        GlmModel::fit(x.as_ref(), &y_pos, &cfg_both, None),
        Err(SoError::InvalidInput(_))
    ));

    // 3c. Sampling + Homoskedastic -> InvalidInput; Sampling + HC2 -> UnsupportedOperation; Sampling + HC1 -> Ok with None diagnostics.
    let cfg_samp_hom = GlmConfig::new(GlmFamily::Poisson)
        .with_link(GlmLink::Log)
        .with_weights(Weights::sampling(aw.clone()).expect("pw"));
    assert!(matches!(
        GlmModel::fit(x.as_ref(), &y_pos, &cfg_samp_hom, None),
        Err(SoError::InvalidInput(_))
    ));
    let mut cfg_samp_hc2 = cfg_samp_hom.clone();
    cfg_samp_hc2.vcov_kind = VcovKind::HC2;
    assert!(matches!(
        GlmModel::fit(x.as_ref(), &y_pos, &cfg_samp_hc2, None),
        Err(SoError::UnsupportedOperation(_))
    ));
    let mut cfg_samp_hc1 = cfg_samp_hom;
    cfg_samp_hc1.vcov_kind = VcovKind::HC1;
    let fit_sp = GlmModel::fit(x.as_ref(), &y_pos, &cfg_samp_hc1, None).expect("sampling HC1 GLM");
    assert!(fit_sp.diagnostics().log_likelihood.is_none());
    assert!(fit_sp.diagnostics().aic.is_none());
    assert!(fit_sp.diagnostics().bic.is_none());

    // 3d. MissingPolicy::Propagate rejected.
    let cfg_prop = GlmConfig::new(GlmFamily::Gaussian).with_missing(MissingPolicy::Propagate);
    assert!(matches!(
        GlmModel::fit(x.as_ref(), &y_pos, &cfg_prop, None),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn adr005_missing_policy_and_vcov_refusal_matrix() {
    use so_core::{MissingPolicy, Table, Weights};

    let x = Mat::from_fn(6, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    let y = vec![1.0, 2.1, 2.9, 4.2, 5.0, 6.1];
    let aw = vec![1.0, 2.0, 1.5, 0.5, 1.0, 2.0];

    // Propagate rejected.
    assert!(matches!(
        OlsModel::fit_with_options(
            x.as_ref(),
            &y,
            &Weights::Uniform,
            MissingPolicy::Propagate,
            None,
            None,
        ),
        Err(SoError::InvalidInput(_))
    ));

    // +-Inf rejected under Omit (in y, X, weights).
    let mut y_inf = y.clone();
    y_inf[2] = f64::INFINITY;
    assert!(matches!(
        OlsModel::fit_with_options(
            x.as_ref(),
            &y_inf,
            &Weights::Uniform,
            MissingPolicy::Omit,
            None,
            None,
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
    let mut w_inf = aw.clone();
    w_inf[1] = f64::NEG_INFINITY;
    assert!(matches!(
        OlsModel::fit_with_options(
            x.as_ref(),
            &y,
            &Weights::Analytic(w_inf),
            MissingPolicy::Omit,
            None,
            None,
        ),
        Err(SoError::NonFiniteInput { .. })
    ));

    // All-zero retained weights after Omit -> InvalidInput.
    let mut y_nan = y.clone();
    y_nan[0] = f64::NAN;
    y_nan[1] = f64::NAN;
    let w_zero_rest = Weights::Analytic(vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    assert!(matches!(
        OlsModel::fit_with_options(
            x.as_ref(),
            &y_nan,
            &w_zero_rest,
            MissingPolicy::Omit,
            None,
            None,
        ),
        Err(SoError::InvalidInput(_))
    ));

    // Interior-gapped Omit + HAC -> InvalidInput; leading-only Omit + HAC -> Ok.
    let mut y_mid = y.clone();
    y_mid[2] = f64::NAN;
    let hac_req = VcovRequest::new(VcovKind::hac(HacKernel::Bartlett, Some(1)), 0.0);
    assert!(matches!(
        OlsModel::fit_with_options(
            x.as_ref(),
            &y_mid,
            &Weights::Uniform,
            MissingPolicy::Omit,
            Some(&hac_req),
            None,
        ),
        Err(SoError::InvalidInput(_))
    ));
    let mut y_lead = y.clone();
    y_lead[0] = f64::NAN;
    assert!(
        OlsModel::fit_with_options(
            x.as_ref(),
            &y_lead,
            &Weights::Uniform,
            MissingPolicy::Omit,
            Some(&hac_req),
            None,
        )
        .is_ok()
    );

    // Zero-weight Analytic + HAC -> InvalidInput.
    let w_has_zero = Weights::analytic(vec![1.0, 2.0, 0.0, 1.0, 1.0, 1.0]).expect("w");
    assert!(matches!(
        OlsModel::fit_with_options(
            x.as_ref(),
            &y,
            &w_has_zero,
            MissingPolicy::Raise,
            Some(&hac_req),
            None,
        ),
        Err(SoError::InvalidInput(_))
    ));

    // Sampling + Homoskedastic -> InvalidInput; Sampling + HC2/HC3/HC4/HAC -> UnsupportedOperation.
    let w_s = Weights::sampling(aw.clone()).expect("s");
    assert!(matches!(
        OlsModel::fit_with_options(x.as_ref(), &y, &w_s, MissingPolicy::Raise, None, None),
        Err(SoError::InvalidInput(_))
    ));
    for bad_kind in [
        VcovKind::HC2,
        VcovKind::HC3,
        VcovKind::HC4,
        VcovKind::hac(HacKernel::Bartlett, Some(1)),
    ] {
        assert!(matches!(
            OlsModel::fit_with_options(
                x.as_ref(),
                &y,
                &w_s,
                MissingPolicy::Raise,
                Some(&VcovRequest::new(bad_kind, 0.0)),
                None,
            ),
            Err(SoError::UnsupportedOperation(_))
        ));
    }

    // Frequency + HAC / Bootstrap -> UnsupportedOperation.
    let w_f = Weights::frequency(vec![1.0, 2.0, 1.0, 2.0, 1.0, 1.0]).expect("f");
    for bad_kind in [
        VcovKind::hac(HacKernel::Bartlett, Some(1)),
        VcovKind::Bootstrap {
            n_boot: 50,
            seed: 1,
        },
    ] {
        assert!(matches!(
            OlsModel::fit_with_options(
                x.as_ref(),
                &y,
                &w_f,
                MissingPolicy::Raise,
                Some(&VcovRequest::new(bad_kind, 0.0)),
                None,
            ),
            Err(SoError::UnsupportedOperation(_))
        ));
    }

    // Formula finite-input domain error log(-2.0) refused even under MissingPolicy::Omit.
    let tbl = Table::from_columns([
        ("y".to_owned(), so_core::OwnedColumn::F64(y)),
        (
            "x".to_owned(),
            so_core::OwnedColumn::F64(vec![1.0, -2.0, 3.0, 4.0, 5.0, 6.0]),
        ),
    ])
    .expect("table");
    assert!(
        OlsModel::fit_formula_weighted(
            "y ~ log(x)",
            &tbl.as_view(),
            &Weights::Uniform,
            MissingPolicy::Omit,
            None,
        )
        .is_err()
    );
}

#[test]
fn adr005_round2_audit_regressions() {
    use so_core::{MissingPolicy, Weights};

    // S5(a): Weighted active-row VIF excludes w=0 dead rows, matches Frequency row replication,
    // and is scale-invariant under Analytic weights.
    let x_base_rows = [
        [1.0, 0.0, 0.1],
        [1.0, 1.0, 0.9],
        [1.0, 2.0, 2.3],
        [1.0, 3.0, 2.8],
        [1.0, 4.0, 4.2],
        [1.0, 5.0, 4.7],
    ];
    let y_base = vec![1.1, 2.3, 3.0, 4.4, 5.2, 6.1];
    let fw_base = vec![2.0, 1.0, 3.0, 2.0, 1.0, 2.0];
    let aw_base = vec![0.5, 1.5, 2.0, 0.8, 1.2, 0.9];

    let x_pad = Mat::from_fn(7, 3, |i, j| {
        if i < 6 {
            x_base_rows[i][j]
        } else if j == 0 {
            1.0
        } else {
            1e7
        }
    });
    let mut y_pad = y_base.clone();
    y_pad.push(-1e7);
    let mut fw_pad = fw_base.clone();
    fw_pad.push(0.0);
    let mut aw_pad = aw_base.clone();
    aw_pad.push(0.0);

    let x_base = Mat::from_fn(6, 3, |i, j| x_base_rows[i][j]);
    let mut x_exp_rows = Vec::new();
    let mut y_exp = Vec::new();
    for i in 0..6 {
        for _ in 0..(fw_base[i] as usize) {
            x_exp_rows.push(x_base_rows[i]);
            y_exp.push(y_base[i]);
        }
    }
    let x_exp = Mat::from_fn(y_exp.len(), 3, |i, j| x_exp_rows[i][j]);

    let fit_exp = OlsModel::fit(x_exp.as_ref(), &y_exp, None).expect("expanded OLS");
    let fit_f_clean = OlsModel::fit_with_options(
        x_base.as_ref(),
        &y_base,
        &Weights::frequency(fw_base.clone()).expect("fw"),
        MissingPolicy::Raise,
        None,
        None,
    )
    .expect("freq clean");
    let fit_f_pad = OlsModel::fit_with_options(
        x_pad.as_ref(),
        &y_pad,
        &Weights::frequency(fw_pad).expect("fw_pad"),
        MissingPolicy::Raise,
        None,
        None,
    )
    .expect("freq pad");
    for j in 0..3 {
        assert!(
            (fit_f_clean.vif[j] - fit_exp.vif[j]).abs() <= 1e-11,
            "S5(a) freq VIF mismatch at {j}: {} vs {}",
            fit_f_clean.vif[j],
            fit_exp.vif[j]
        );
        assert_eq!(
            fit_f_pad.vif[j].to_bits(),
            fit_f_clean.vif[j].to_bits(),
            "S5(a) w=0 dead row corrupted VIF at {j}"
        );
    }

    let fit_a_clean = WlsModel::fit_weighted(
        x_base.as_ref(),
        &y_base,
        &Weights::analytic(aw_base.clone()).expect("aw"),
        MissingPolicy::Raise,
        None,
        None,
    )
    .expect("analytic clean");
    let fit_a_pad = WlsModel::fit_weighted(
        x_pad.as_ref(),
        &y_pad,
        &Weights::analytic(aw_pad).expect("aw_pad"),
        MissingPolicy::Raise,
        None,
        None,
    )
    .expect("analytic pad");
    let fit_a_scaled = WlsModel::fit_weighted(
        x_base.as_ref(),
        &y_base,
        &Weights::analytic(aw_base.iter().map(|&v| v * 1e120).collect()).expect("aw_1e120"),
        MissingPolicy::Raise,
        None,
        None,
    )
    .expect("analytic 1e120");
    for j in 0..3 {
        assert_eq!(fit_a_pad.vif[j].to_bits(), fit_a_clean.vif[j].to_bits());
        assert!((fit_a_scaled.vif[j] - fit_a_clean.vif[j]).abs() <= 1e-11);
    }

    // S5(b): dfbetas & covratio under Frequency match row-expanded unweighted values.
    let dfb_f = dfbetas(x_pad.as_ref(), &fit_f_pad).expect("dfbetas freq");
    let dfb_e = dfbetas(x_exp.as_ref(), &fit_exp).expect("dfbetas exp");
    let cov_f = covratio(&fit_f_pad).expect("covratio freq");
    let cov_e = covratio(&fit_exp).expect("covratio exp");
    let mut exp_row = 0usize;
    for i in 0..6 {
        for j in 0..3 {
            assert!(
                (dfb_f[(i, j)] - dfb_e[(exp_row, j)]).abs() <= 1e-11,
                "S5(b) freq dfbetas mismatch at ({i},{j}): {} vs {}",
                dfb_f[(i, j)],
                dfb_e[(exp_row, j)]
            );
        }
        assert!((cov_f[i] - cov_e[exp_row]).abs() <= 1e-11);
        exp_row += fw_base[i] as usize;
    }
    for j in 0..3 {
        assert_eq!(dfb_f[(6, j)], 0.0);
    }

    // S5(c): anova_lm_nested rejects Sampling, rejects mismatched/non-proportional weights,
    // matches row-expanded Frequency, and stays invariant under Analytic rescaling.
    let x_small = Mat::from_fn(6, 2, |i, j| x_base_rows[i][j]);
    let x_small_exp = Mat::from_fn(y_exp.len(), 2, |i, j| x_exp_rows[i][j]);
    let m0_f = OlsModel::fit_with_options(
        x_small.as_ref(),
        &y_base,
        &Weights::frequency(fw_base.clone()).expect("fw"),
        MissingPolicy::Raise,
        None,
        None,
    )
    .expect("m0 freq");
    let m0_e = OlsModel::fit(x_small_exp.as_ref(), &y_exp, None).expect("m0 exp");
    let an_f = anova_lm_nested(&[&m0_f, &fit_f_clean]).expect("anova freq");
    let an_e = anova_lm_nested(&[&m0_e, &fit_exp]).expect("anova exp");
    assert!((an_f.rows[1].f_statistic.unwrap() - an_e.rows[1].f_statistic.unwrap()).abs() <= 1e-11);
    assert!((an_f.rows[1].p_value.unwrap() - an_e.rows[1].p_value.unwrap()).abs() <= 1e-11);

    let m0_a = WlsModel::fit_weighted(
        x_small.as_ref(),
        &y_base,
        &Weights::analytic(aw_base.clone()).expect("aw"),
        MissingPolicy::Raise,
        None,
        None,
    )
    .expect("m0 analytic");
    let an_a1 = anova_lm_nested(&[&m0_a, &fit_a_clean]).expect("anova analytic");
    let an_a2 = anova_lm_nested(&[&m0_a, &fit_a_scaled]).expect("anova proportional analytic");
    assert!(
        (an_a1.rows[1].f_statistic.unwrap() - an_a2.rows[1].f_statistic.unwrap()).abs() <= 1e-11
    );

    let m0_s = WlsModel::fit_weighted(
        x_small.as_ref(),
        &y_base,
        &Weights::sampling(aw_base.clone()).expect("pw"),
        MissingPolicy::Raise,
        Some(&VcovRequest::new(VcovKind::HC1, 0.0)),
        None,
    )
    .expect("m0 sampling");
    let m1_s = WlsModel::fit_weighted(
        x_base.as_ref(),
        &y_base,
        &Weights::sampling(aw_base.clone()).expect("pw"),
        MissingPolicy::Raise,
        Some(&VcovRequest::new(VcovKind::HC1, 0.0)),
        None,
    )
    .expect("m1 sampling");
    assert!(matches!(
        anova_lm_nested(&[&m0_s, &m1_s]),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        anova_lm_nested(&[&m0_a, &fit_f_clean]),
        Err(SoError::InvalidInput(_))
    ));
    let aw_diff = vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
    let m1_diff = WlsModel::fit_weighted(
        x_base.as_ref(),
        &y_base,
        &Weights::analytic(aw_diff).expect("aw_diff"),
        MissingPolicy::Raise,
        None,
        None,
    )
    .expect("m1 diff");
    assert!(matches!(
        anova_lm_nested(&[&m0_a, &m1_diff]),
        Err(SoError::InvalidInput(_))
    ));

    // M1: predict_with_intervals_weighted rejects new_weights on non-Analytic fits.
    let x_new = Mat::from_fn(2, 3, |i, j| x_base_rows[i][j]);
    let nw = [1.0, 2.0];
    assert!(
        fit_a_clean
            .predict_with_intervals_weighted(x_new.as_ref(), 0.05, Some(&nw))
            .is_ok()
    );
    assert!(matches!(
        fit_f_clean.predict_with_intervals_weighted(x_new.as_ref(), 0.05, Some(&nw)),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        m1_s.predict_with_intervals_weighted(x_new.as_ref(), 0.05, Some(&nw)),
        Err(SoError::InvalidInput(_))
    ));
    let fit_u = OlsModel::fit(x_base.as_ref(), &y_base, None).expect("uniform OLS");
    assert!(matches!(
        fit_u.predict_with_intervals_weighted(x_new.as_ref(), 0.05, Some(&nw)),
        Err(SoError::InvalidInput(_))
    ));

    // S6: GlmFit AME & MEM weight by active weights, exclude w=0 dead rows, and include offset.
    let xb_rows = [
        [1.0, -2.0],
        [1.0, -1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [1.0, 99.0],
    ];
    let xb = Mat::from_fn(6, 2, |i, j| xb_rows[i][j]);
    let yb = vec![0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let fwb = vec![3.0, 2.0, 4.0, 2.0, 3.0, 0.0];
    let offb = vec![-0.2, 0.1, 0.0, 0.3, -0.1, 50.0];
    let mut xb_exp_rows = Vec::new();
    let mut yb_exp = Vec::new();
    let mut offb_exp = Vec::new();
    for i in 0..6 {
        for _ in 0..(fwb[i] as usize) {
            xb_exp_rows.push(xb_rows[i]);
            yb_exp.push(yb[i]);
            offb_exp.push(offb[i]);
        }
    }
    let xb_exp = Mat::from_fn(yb_exp.len(), 2, |i, j| xb_exp_rows[i][j]);
    let cfg_bf = GlmConfig::new(GlmFamily::Binomial)
        .with_link(GlmLink::Logit)
        .with_weights(Weights::frequency(fwb).expect("fwb"))
        .with_offset(offb);
    let cfg_be = GlmConfig::new(GlmFamily::Binomial)
        .with_link(GlmLink::Logit)
        .with_offset(offb_exp);
    let fit_bf = GlmModel::fit(xb.as_ref(), &yb, &cfg_bf, None).expect("binom freq");
    let fit_be = GlmModel::fit(xb_exp.as_ref(), &yb_exp, &cfg_be, None).expect("binom exp");
    let ame_f = fit_bf.average_marginal_effects(xb.as_ref()).expect("ame f");
    let ame_e = fit_be
        .average_marginal_effects(xb_exp.as_ref())
        .expect("ame e");
    let mem_f = fit_bf
        .marginal_effects_at_means(xb.as_ref())
        .expect("mem f");
    let mem_e = fit_be
        .marginal_effects_at_means(xb_exp.as_ref())
        .expect("mem e");
    for j in 0..2 {
        assert!(
            (ame_f.effects[j] - ame_e.effects[j]).abs() <= 1e-10,
            "S6 AME effect mismatch at {j}: {} vs {}",
            ame_f.effects[j],
            ame_e.effects[j]
        );
        assert!((ame_f.std_errors[j] - ame_e.std_errors[j]).abs() <= 1e-10);
        assert!(
            (mem_f.effects[j] - mem_e.effects[j]).abs() <= 1e-10,
            "S6 MEM effect mismatch at {j}: {} vs {}",
            mem_f.effects[j],
            mem_e.effects[j]
        );
        assert!((mem_f.std_errors[j] - mem_e.std_errors[j]).abs() <= 1e-10);
    }
}
