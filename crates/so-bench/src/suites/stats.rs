use std::f64::consts::{FRAC_2_PI, SQRT_2};
use std::hint::black_box;

use so_core::{Alternative, ConfigBuilder, MissingPolicy, SoRng, Weights};
use so_dist::{ContinuousDist, Normal};
use so_infer::RubinConfig;
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_stats::{
    AciMethod, BandwidthRule, BarnardStatistic, EnsembleAggregation, HaltonScramble,
    HaltonSequence, IccType, Kde1d, KendallVariant, KernelKind, KrippendorffScale, LatinHypercube,
    LhsMode, MiceConfig, MiceEngine, MiceMethod, OaxacaFold, OaxacaReference, OaxacaVcov,
    OnlineCov, OnlineGroupBy, OnlineMeanVar, OnlineOls, OnlineQr, OnlineStat, P2Quantile,
    PmmMatchType, QuantileMethod, RcpsBound, SobolScramble, SobolSequence, VisitSequence,
    WeightedStatsConfig, WelfordAccumulator, aci_conformal, barnard_exact_2x2, boschloo_exact_2x2,
    centered_discrepancy, circular_mean, circular_resultant_length, conformal_predictive_system,
    cqr_intervals, cronbach_alpha, cv_plus_intervals, enbpi_intervals, icc,
    jackknife_plus_after_bootstrap, jackknife_plus_intervals, jonckheere_terpstra_test,
    kendall_tau, krippendorff_alpha, mann_whitney_u, mean, mondrian_aps,
    mondrian_conformal_regression, oaxaca_blinder, page_trend_test, pearson_corr, pearson_r,
    power_anova_oneway, power_chi2_gof, power_correlation, power_one_sample_mean,
    power_paired_mean, qmc_integrate, qmc_scale, quantile_sorted, r2_oos, raps_prediction_sets,
    rayleigh_test, rcps_threshold, rm_anova, romano_wolf_stepdown, sample_size_anova_oneway,
    sample_size_chi2_gof, sample_size_correlation, sample_size_one_sample_mean,
    sample_size_paired_mean, sobol_sensitivity_indices, tost_1samp, tost_correlation, tost_paired,
    tost_two_proportions, variance, watson_williams_test, weighted_conformal_regression,
};

use crate::harness::{BenchCaseResult, RunConfig, run_case};

const CRATE_NAME: &str = "so-stats";
const BENCH_NAME: &str = "stats_kernels";

fn mat_to_col_major(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

fn bench_kendall_tau_n20k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 5_000 } else { 20_000 };
    let rho = 0.6_f64;
    let scale = (1.0 - rho * rho).sqrt();
    let tau_true = FRAC_2_PI * rho.asin();
    let mut rng = SoRng::seed(101);
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let z1 = rng.standard_normal();
        let z2 = rng.standard_normal();
        x.push(z1);
        y.push(rho * z1 + scale * z2);
    }
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "kendall_tau_n20k",
        warmup,
        iters,
        || {
            let res = kendall_tau(
                black_box(&x),
                black_box(&y),
                KendallVariant::TauB,
                Alternative::TwoSided,
            )
            .map_err(|e| e.to_string())?;
            let err = (res.statistic - tau_true).abs();
            if !res.statistic.is_finite() || !res.p_value.is_finite() || err > 0.08 {
                return Err(format!(
                    "kendall_tau_n20k failed: tau={:.4}, err={err:.3e}",
                    res.statistic
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_mann_whitney_u_n50k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n_half = if cfg.quick { 5_000 } else { 25_000 };
    let shift = 0.3_f64;
    let p_true = Normal::standard().cdf(-shift / SQRT_2);
    let mut rng = SoRng::seed(202);
    let x: Vec<f64> = (0..n_half).map(|_| rng.standard_normal()).collect();
    let y: Vec<f64> = (0..n_half).map(|_| shift + rng.standard_normal()).collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "mann_whitney_u_n50k",
        warmup,
        iters,
        || {
            let res = mann_whitney_u(black_box(&x), black_box(&y), Alternative::TwoSided, true)
                .map_err(|e| e.to_string())?;
            let est = res
                .estimate
                .ok_or_else(|| "mann_whitney_u missing estimate".to_owned())?;
            let err = (est - p_true).abs();
            if !res.statistic.is_finite()
                || !res.p_value.is_finite()
                || res.p_value > 1e-6
                || err > 0.06
            {
                return Err(format!(
                    "mann_whitney_u_n50k failed: est={est:.4}, p={:.3e}, err={err:.3e}",
                    res.p_value
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_kde1d_fft_n50k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 10_000 } else { 50_000 };
    let mut rng = SoRng::seed(303);
    let data: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "kde1d_fft_n50k",
        warmup,
        iters,
        || {
            let kde = Kde1d::fit(
                black_box(&data),
                KernelKind::Gaussian,
                BandwidthRule::Silverman,
            )
            .map_err(|e| e.to_string())?;
            let (grid, dens) = kde
                .evaluate_grid_fft(-5.0, 5.0, 1_024)
                .map_err(|e| e.to_string())?;
            let mut integral = 0.0_f64;
            for (gw, dw) in grid.windows(2).zip(dens.windows(2)) {
                let d0 = dw[0];
                let d1 = dw[1];
                if !d0.is_finite() || !d1.is_finite() || d0 < -1e-12 || d1 < -1e-12 {
                    return Err("kde1d_fft_n50k produced non-finite or negative density".to_owned());
                }
                integral += 0.5 * (d0 + d1) * (gw[1] - gw[0]);
            }
            let err = (integral - 1.0).abs();
            if !err.is_finite() || err > 0.03 {
                return Err(format!(
                    "kde1d_fft_n50k integral failed: integral={integral:.4}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_quantile_sorted_and_pearson(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 20_000 } else { 100_000 };
    let rho = 0.7_f64;
    let scale = (1.0 - rho * rho).sqrt();
    let mut rng = SoRng::seed(404);
    let mut u = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let a = rng.standard_normal();
        let b = rng.standard_normal();
        u.push(a);
        v.push(rho * a + scale * b);
    }
    let mut sorted = u.clone();
    sorted.sort_by(f64::total_cmp);
    let qs: Vec<f64> = (1..100).map(|k| (k as f64) * 0.01).collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "quantile_sorted_and_pearson",
        warmup,
        iters,
        || {
            let mut prev = f64::NEG_INFINITY;
            for &q in &qs {
                let val = quantile_sorted(black_box(&sorted), q, QuantileMethod::R7)
                    .map_err(|e| e.to_string())?;
                if !val.is_finite() || val < prev {
                    return Err("quantile_sorted_and_pearson monotonicity failed".to_owned());
                }
                prev = val;
            }
            let r_fast = pearson_corr(black_box(&u), black_box(&v)).map_err(|e| e.to_string())?;
            let r_test = pearson_r(black_box(&u), black_box(&v), Alternative::TwoSided)
                .map_err(|e| e.to_string())?;
            let parity_err = (r_fast - r_test.statistic).abs();
            if !r_fast.is_finite()
                || !r_test.p_value.is_finite()
                || parity_err > 1e-12
                || (r_fast - rho).abs() > 0.05
            {
                return Err(format!(
                    "quantile_sorted_and_pearson failed: r={r_fast:.4}, parity={parity_err:.3e}"
                ));
            }
            Ok(Some(parity_err))
        },
    )
}

fn bench_conformal_cqr_and_jackknife_plus(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n_cal, n_test) = if cfg.quick {
        (2_000, 1_000)
    } else {
        (10_000, 4_000)
    };
    let (n_loo, m_test) = if cfg.quick { (160, 160) } else { (500, 400) };
    let mut rng = SoRng::seed(505);

    let mut cal_y = Vec::with_capacity(n_cal);
    let mut cal_q_lo = Vec::with_capacity(n_cal);
    let mut cal_q_hi = Vec::with_capacity(n_cal);
    for _ in 0..n_cal {
        let mu = 2.0 * rng.standard_normal();
        cal_y.push(mu + rng.standard_normal());
        cal_q_lo.push(mu - 1.2);
        cal_q_hi.push(mu + 1.2);
    }
    let mut test_q_lo = Vec::with_capacity(n_test);
    let mut test_q_hi = Vec::with_capacity(n_test);
    for _ in 0..n_test {
        let mu = 2.0 * rng.standard_normal();
        test_q_lo.push(mu - 1.2);
        test_q_hi.push(mu + 1.2);
    }

    let loo_residuals: Vec<f64> = (0..n_loo).map(|_| rng.standard_normal().abs()).collect();
    let loo_preds_mat = Mat::from_fn(m_test, n_loo, |i, _| {
        0.01 * (i as f64) + 0.15 * rng.standard_normal()
    });
    let loo_preds_col_buf = mat_to_col_major(loo_preds_mat.as_ref());
    let loo_preds_col =
        mat_ref_col_major(&loo_preds_col_buf, m_test, n_loo).map_err(|e| e.to_string())?;
    let loo_preds_row_buf = mat_to_row_major(loo_preds_mat.as_ref());
    let loo_preds_row =
        mat_ref_row_major(&loo_preds_row_buf, m_test, n_loo).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "conformal_cqr_and_jackknife_plus",
        warmup,
        iters,
        || {
            let cqr = cqr_intervals(
                black_box(&cal_y),
                &cal_q_lo,
                &cal_q_hi,
                &test_q_lo,
                &test_q_hi,
                0.1,
            )
            .map_err(|e| e.to_string())?;
            let jp_col = jackknife_plus_intervals(black_box(&loo_residuals), loo_preds_col, 0.1)
                .map_err(|e| e.to_string())?;
            let jp_row = jackknife_plus_intervals(black_box(&loo_residuals), loo_preds_row, 0.1)
                .map_err(|e| e.to_string())?;

            let mut max_diff = 0.0_f64;
            for ((&lo_c, &hi_c), (&lo_r, &hi_r)) in jp_col
                .lower
                .iter()
                .zip(jp_col.upper.iter())
                .zip(jp_row.lower.iter().zip(jp_row.upper.iter()))
            {
                if lo_c > hi_c || !lo_c.is_finite() || !hi_c.is_finite() {
                    return Err("jackknife_plus invalid interval ordering".to_owned());
                }
                max_diff = max_diff.max((lo_c - lo_r).abs()).max((hi_c - hi_r).abs());
            }
            if cqr.len() != n_test
                || cqr.quantile.is_none_or(|q| !q.is_finite())
                || !max_diff.is_finite()
                || max_diff > 1e-12
            {
                return Err(format!(
                    "conformal_cqr_and_jackknife_plus failed: layout_diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_romano_wolf_stepdown(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (b_boot, s_hyp) = if cfg.quick { (1_000, 20) } else { (4_000, 50) };
    let mut rng = SoRng::seed(606);
    let t_obs: Vec<f64> = (0..s_hyp)
        .map(|k| if k < 5 { 4.2 - 0.15 * (k as f64) } else { 0.4 })
        .collect();
    let t_boot_mat = Mat::from_fn(b_boot, s_hyp, |_, _| rng.standard_normal().abs());
    let t_boot_col_buf = mat_to_col_major(t_boot_mat.as_ref());
    let t_boot_col =
        mat_ref_col_major(&t_boot_col_buf, b_boot, s_hyp).map_err(|e| e.to_string())?;
    let t_boot_row_buf = mat_to_row_major(t_boot_mat.as_ref());
    let t_boot_row =
        mat_ref_row_major(&t_boot_row_buf, b_boot, s_hyp).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "romano_wolf_stepdown",
        warmup,
        iters,
        || {
            let p_col = romano_wolf_stepdown(black_box(&t_obs), black_box(t_boot_col))
                .map_err(|e| e.to_string())?;
            let p_row = romano_wolf_stepdown(black_box(&t_obs), black_box(t_boot_row))
                .map_err(|e| e.to_string())?;
            let max_diff = p_col
                .iter()
                .zip(p_row.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let valid_probs = p_col
                .iter()
                .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p));
            if !valid_probs || p_col[0] > 0.05 || !max_diff.is_finite() || max_diff > 1e-13 {
                return Err(format!(
                    "romano_wolf_stepdown failed: p0={:.4}, layout_diff={max_diff:.3e}",
                    p_col[0]
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_welford_accumulator_100k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 25_000 } else { 100_000 };
    let mut rng = SoRng::seed(707);
    let data: Vec<f64> = (0..n).map(|_| 1e9 + rng.standard_normal()).collect();
    let ref_mean = mean(&data).map_err(|e| e.to_string())?;
    let ref_var = variance(&data, 1).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "welford_accumulator_100k",
        warmup,
        iters,
        || {
            let mut acc = WelfordAccumulator::new();
            for &v in black_box(&data) {
                acc.update(v).map_err(|e| e.to_string())?;
            }
            let m = acc.mean().map_err(|e| e.to_string())?;
            let v = acc.variance(1).map_err(|e| e.to_string())?;
            let err = ((m - ref_mean).abs() / ref_mean.abs().max(1.0)).max((v - ref_var).abs());
            if !err.is_finite() || err > 1e-6 {
                return Err(format!("welford_accumulator_100k failed: err={err:.3e}"));
            }
            Ok(Some(err))
        },
    )
}

fn bench_r2_oos_100k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 25_000 } else { 100_000 };
    let mut rng = SoRng::seed(808);
    let y_true: Vec<f64> = (0..n).map(|_| 1.5 + 3.0 * rng.standard_normal()).collect();
    let y_pred: Vec<f64> = y_true
        .iter()
        .map(|&y| y + 0.7 * rng.standard_normal())
        .collect();
    let y_bar = mean(&y_true).map_err(|e| e.to_string())?;
    let sse: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&yt, &yp)| (yt - yp).powi(2))
        .sum();
    let sst: f64 = y_true.iter().map(|&yt| (yt - y_bar).powi(2)).sum();
    let r2_ref = 1.0 - sse / sst;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "r2_oos_100k",
        warmup,
        iters,
        || {
            let r2 =
                r2_oos(black_box(&y_true), black_box(&y_pred), false).map_err(|e| e.to_string())?;
            let err = (r2 - r2_ref).abs();
            if !r2.is_finite() || !err.is_finite() || err > 1e-12 {
                return Err(format!("r2_oos_100k failed: r2={r2:.6}, err={err:.3e}"));
            }
            Ok(Some(err))
        },
    )
}

fn bench_weighted_stats_cov_dual_layout(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 16) } else { (10_000, 32) };
    let mut rng = SoRng::seed(909);
    let x_mat = Mat::from_fn(n, p, |i, j| {
        if i % 500 == 17 && j == 0 {
            f64::NAN
        } else {
            0.2 * (j as f64) + rng.standard_normal()
        }
    });
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;

    let w_raw: Vec<f64> = (0..n)
        .map(|i| {
            if i % 25 == 0 {
                0.0
            } else {
                0.5 + 2.0 * rng.next_f64()
            }
        })
        .collect();
    let cfg_aw = WeightedStatsConfig::new()
        .with_weights(Weights::analytic(w_raw.clone()).map_err(|e| e.to_string())?)
        .with_missing(MissingPolicy::Omit);
    let cfg_aw_scaled = WeightedStatsConfig::new()
        .with_weights(
            Weights::analytic(w_raw.iter().map(|&v| v * 7.5).collect())
                .map_err(|e| e.to_string())?,
        )
        .with_missing(MissingPolicy::Omit);
    let col0: Vec<f64> = (0..n).map(|i| x_mat[(i, 1)]).collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "weighted_stats_cov_dual_layout",
        warmup,
        iters,
        || {
            let cov_cm = cfg_aw
                .cov_matrix(black_box(x_col))
                .map_err(|e| e.to_string())?;
            let cov_rm = cfg_aw
                .cov_matrix(black_box(x_row))
                .map_err(|e| e.to_string())?;
            let var1 = cfg_aw
                .variance(black_box(&col0))
                .map_err(|e| e.to_string())?;
            let var1_sc = cfg_aw_scaled
                .variance(black_box(&col0))
                .map_err(|e| e.to_string())?;
            let mut max_diff = (var1 - var1_sc).abs();
            for j in 0..p {
                for i in 0..p {
                    max_diff = max_diff.max((cov_cm[(i, j)] - cov_rm[(i, j)]).abs());
                }
            }
            if !max_diff.is_finite() || max_diff > 1e-11 {
                return Err(format!(
                    "weighted_stats_cov_dual_layout failed: max_diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_raps_conformal_n50k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_cal, n_test, k) = if cfg.quick {
        (10_000, 2_000, 10)
    } else {
        (50_000, 5_000, 10)
    };
    let mut rng = SoRng::seed(1111);
    let mut cal_p_mat = Mat::<f64>::zeros(n_cal, k);
    let mut cal_y = Vec::with_capacity(n_cal);
    let mut test_p_mat = Mat::<f64>::zeros(n_test, k);
    let mut test_y = Vec::with_capacity(n_test);
    let mut logits = vec![0.0_f64; k];

    for (mat, labels, n_rows) in [
        (&mut cal_p_mat, &mut cal_y, n_cal),
        (&mut test_p_mat, &mut test_y, n_test),
    ] {
        for i in 0..n_rows {
            logits[0] = 1.6 + 0.7 * rng.standard_normal();
            for slot in logits.iter_mut().skip(1) {
                *slot = 0.7 * rng.standard_normal();
            }
            let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0_f64;
            for c in 0..k {
                let e = (logits[c] - max_l).exp();
                mat[(i, c)] = e;
                sum += e;
            }
            let u = rng.next_f64();
            let mut cum = 0.0_f64;
            let mut lbl = k - 1;
            for c in 0..k {
                let p = mat[(i, c)] / sum;
                mat[(i, c)] = p;
                cum += p;
                if lbl == k - 1 && u < cum {
                    lbl = c;
                }
            }
            labels.push(lbl);
        }
    }

    let cal_col_buf = mat_to_col_major(cal_p_mat.as_ref());
    let cal_col = mat_ref_col_major(&cal_col_buf, n_cal, k).map_err(|e| e.to_string())?;
    let cal_row_buf = mat_to_row_major(cal_p_mat.as_ref());
    let cal_row = mat_ref_row_major(&cal_row_buf, n_cal, k).map_err(|e| e.to_string())?;
    let test_col_buf = mat_to_col_major(test_p_mat.as_ref());
    let test_col = mat_ref_col_major(&test_col_buf, n_test, k).map_err(|e| e.to_string())?;
    let test_row_buf = mat_to_row_major(test_p_mat.as_ref());
    let test_row = mat_ref_row_major(&test_row_buf, n_test, k).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "raps_conformal_n50k",
        warmup,
        iters,
        || {
            let rc = raps_prediction_sets(
                black_box(cal_col),
                &cal_y,
                black_box(test_col),
                0.10,
                0.05,
                2,
                false,
                true,
                None,
            )
            .map_err(|e| e.to_string())?;
            let rr = raps_prediction_sets(
                black_box(cal_row),
                &cal_y,
                black_box(test_row),
                0.10,
                0.05,
                2,
                false,
                true,
                None,
            )
            .map_err(|e| e.to_string())?;
            let cov = rc.coverage(&test_y).map_err(|e| e.to_string())?;
            let q_diff = (rc.quantile - rr.quantile).abs();
            if rc.sets != rr.sets || cov < 0.87 || !q_diff.is_finite() || q_diff > 1e-12 {
                return Err(format!(
                    "raps_conformal_n50k failed: cov={cov:.4}, q_diff={q_diff:.3e}"
                ));
            }
            Ok(Some(q_diff))
        },
    )
}

fn bench_rcps_wsr_ucb(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, m) = if cfg.quick { (2_000, 30) } else { (10_000, 50) };
    let mut rng = SoRng::seed(1212);
    let lambdas: Vec<f64> = (0..m).map(|k| (k as f64) / ((m - 1) as f64)).collect();
    let losses = Mat::from_fn(n, m, |_, col| {
        let p = (0.30 * (1.0 - lambdas[col])).clamp(0.0, 1.0);
        if rng.next_f64() < p { 1.0 } else { 0.0 }
    });
    let col_buf = mat_to_col_major(losses.as_ref());
    let l_col = mat_ref_col_major(&col_buf, n, m).map_err(|e| e.to_string())?;
    let row_buf = mat_to_row_major(losses.as_ref());
    let l_row = mat_ref_row_major(&row_buf, n, m).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "rcps_wsr_ucb",
        warmup,
        iters,
        || {
            let rc = rcps_threshold(
                black_box(l_col),
                &lambdas,
                0.10,
                0.05,
                RcpsBound::WaudbySmithRamdas,
            )
            .map_err(|e| e.to_string())?;
            let rr = rcps_threshold(
                black_box(l_row),
                &lambdas,
                0.10,
                0.05,
                RcpsBound::WaudbySmithRamdas,
            )
            .map_err(|e| e.to_string())?;
            let max_diff = rc
                .upper_confidence_bounds
                .iter()
                .zip(rr.upper_confidence_bounds.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if rc.selected_index != rr.selected_index
                || rc.lambda_hat.is_none()
                || !max_diff.is_finite()
                || max_diff > 1e-12
            {
                return Err(format!(
                    "rcps_wsr_ucb failed: sel={:?}/{:?}, diff={max_diff:.3e}",
                    rc.selected_index, rr.selected_index
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_conformal_cv_jab_enbpi_suite(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, m, b_models) = if cfg.quick {
        (120, 120, 24)
    } else {
        (300, 200, 40)
    };
    let k_folds = 5usize;
    let mut rng = SoRng::seed(1313);
    let y_tr: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let y_te: Vec<f64> = (0..m).map(|_| rng.standard_normal()).collect();
    let fold_ids: Vec<usize> = (0..n).map(|i| i % k_folds).collect();
    let oof_resids: Vec<f64> = y_tr.iter().map(|&v| v.abs()).collect();
    let fold_preds = Mat::from_fn(m, k_folds, |_, f| 0.02 * (f as f64));

    let mut in_bag = Mat::<f64>::zeros(b_models, n);
    let mut b_tr = Mat::<f64>::zeros(b_models, n);
    let mut b_te = Mat::<f64>::zeros(b_models, m);
    for b in 0..b_models {
        for i in 0..n {
            if (i + b) % 3 != 0 {
                in_bag[(b, i)] = 1.0;
            }
            b_tr[(b, i)] = 0.05 * rng.standard_normal();
        }
        for j in 0..m {
            b_te[(b, j)] = 0.05 * rng.standard_normal();
        }
    }
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "conformal_cv_jab_enbpi_suite",
        warmup,
        iters,
        || {
            let cvp =
                cv_plus_intervals(black_box(&oof_resids), &fold_ids, fold_preds.as_ref(), 0.10)
                    .map_err(|e| e.to_string())?;
            let jab = jackknife_plus_after_bootstrap(
                black_box(&y_tr),
                in_bag.as_ref(),
                b_tr.as_ref(),
                b_te.as_ref(),
                0.10,
                EnsembleAggregation::Mean,
            )
            .map_err(|e| e.to_string())?;
            let enb = enbpi_intervals(
                black_box(&y_tr),
                in_bag.as_ref(),
                b_tr.as_ref(),
                b_te.as_ref(),
                Some(&y_te),
                0.10,
                EnsembleAggregation::Median,
                true,
                Some(n),
                5,
            )
            .map_err(|e| e.to_string())?;
            if cvp.len() != m || jab.len() != m || enb.len() != m {
                return Err("conformal_cv_jab_enbpi_suite length mismatch".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_conformal_mondrian_weighted_aci_cps(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n_cal, n_test, k) = if cfg.quick {
        (300, 150, 4)
    } else {
        (1_000, 300, 4)
    };
    let mut rng = SoRng::seed(1414);
    let cal_y: Vec<f64> = (0..n_cal).map(|_| rng.standard_normal()).collect();
    let cal_pred = vec![0.0_f64; n_cal];
    let cal_grp: Vec<usize> = (0..n_cal).map(|i| i % 2).collect();
    let cal_w: Vec<f64> = (0..n_cal).map(|_| 0.5 + rng.next_f64()).collect();
    let cal_scores: Vec<f64> = cal_y.iter().map(|&v| v.abs()).collect();

    let test_y: Vec<f64> = (0..n_test).map(|_| rng.standard_normal()).collect();
    let test_pred = vec![0.0_f64; n_test];
    let test_grp: Vec<usize> = (0..n_test).map(|i| i % 2).collect();
    let test_w: Vec<f64> = (0..n_test).map(|_| 0.5 + rng.next_f64()).collect();

    let cal_p = Mat::from_fn(n_cal, k, |i, c| if c == i % k { 0.7 } else { 0.1 });
    let cal_lbl: Vec<usize> = (0..n_cal).map(|i| i % k).collect();
    let test_p = Mat::from_fn(n_test, k, |j, c| if c == j % k { 0.7 } else { 0.1 });
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "conformal_mondrian_weighted_aci_cps",
        warmup,
        iters,
        || {
            let mon = mondrian_conformal_regression(
                black_box(&cal_y),
                &cal_pred,
                &cal_grp,
                &test_pred,
                &test_grp,
                0.10,
                false,
            )
            .map_err(|e| e.to_string())?;
            let maps = mondrian_aps(
                black_box(cal_p.as_ref()),
                &cal_lbl,
                &cal_grp,
                test_p.as_ref(),
                &test_grp,
                0.10,
                false,
                false,
                None,
            )
            .map_err(|e| e.to_string())?;
            let wcr = weighted_conformal_regression(
                black_box(&cal_y),
                &cal_pred,
                &cal_w,
                &test_pred,
                &test_w,
                0.10,
            )
            .map_err(|e| e.to_string())?;
            let aci = aci_conformal(
                black_box(&cal_scores),
                &test_pred,
                &test_y,
                0.10,
                AciMethod::Aci { gamma: 0.05 },
                Some(100),
            )
            .map_err(|e| e.to_string())?;
            let cps =
                conformal_predictive_system(black_box(&cal_y), &cal_pred, None, &test_pred, None)
                    .map_err(|e| e.to_string())?;
            let q95 = cps.quantile(0, 0.95).map_err(|e| e.to_string())?;
            if mon.intervals.len() != n_test
                || maps.aps.sets.len() != n_test
                || wcr.len() != n_test
                || aci.intervals.len() != n_test
                || !q95.is_finite()
            {
                return Err("conformal_mondrian_weighted_aci_cps invariant failed".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_mice_pmm_n5k_p10_m5(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, m) = if cfg.quick {
        (1_000, 10, 3)
    } else {
        (5_000, 10, 5)
    };
    let mut rng = SoRng::seed(1601);
    let x_mat = Mat::from_fn(n, p, |i, j| {
        let base = 0.2 * (j as f64) + rng.standard_normal();
        if j > 0 && (i + 3 * j) % 10 == 0 {
            f64::NAN
        } else {
            base
        }
    });
    let col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&col_buf, n, p).map_err(|e| e.to_string())?;
    let row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&row_buf, n, p).map_err(|e| e.to_string())?;
    let mcfg = MiceConfig::builder()
        .with_m(m)
        .with_max_iter(if cfg.quick { 3 } else { 5 })
        .with_seed(42)
        .with_default_method(MiceMethod::Pmm {
            donors: 5,
            match_type: PmmMatchType::Type1,
        })
        .with_column_method(2, MiceMethod::BayesianLinear)
        .with_visit_sequence(VisitSequence::Monotone)
        .build()
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "mice_pmm_n5k_p10_m5",
        warmup,
        iters,
        || {
            let rc = MiceEngine::fit(black_box(x_col), &mcfg).map_err(|e| e.to_string())?;
            let rr = MiceEngine::fit(black_box(x_row), &mcfg).map_err(|e| e.to_string())?;
            let mut max_diff = 0.0_f64;
            for i in 0..n {
                for j in 0..p {
                    max_diff = max_diff.max(
                        (rc.imputed_datasets[0][(i, j)] - rr.imputed_datasets[0][(i, j)]).abs(),
                    );
                }
            }
            let pooled = rc
                .pool_rubin(
                    |ds| {
                        let col: Vec<f64> = (0..ds.nrows()).map(|i| ds[(i, 1)]).collect();
                        let mu = mean(&col)?;
                        let var = variance(&col, 1)? / (col.len() as f64);
                        Ok((mu, var))
                    },
                    &RubinConfig::new(),
                )
                .map_err(|e| e.to_string())?;
            if !pooled.pooled_estimate.is_finite() || !max_diff.is_finite() || max_diff > 1e-12 {
                return Err(format!("mice_pmm_n5k_p10_m5 failed: diff={max_diff:.3e}"));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_online_ols_qr_n1m_p32(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick {
        (40_000, 16)
    } else {
        (1_000_000, 32)
    };
    let chunk = if cfg.quick { 10_000 } else { 50_000 };
    let mut rng = SoRng::seed(1602);
    let beta_true: Vec<f64> = (0..p).map(|j| 0.1 * ((j as f64) - 4.0)).collect();
    let x_chunk = Mat::from_fn(chunk, p, |_, _| rng.standard_normal());
    let mut y_chunk = Vec::with_capacity(chunk);
    for i in 0..chunk {
        let mut mu = 1.5;
        for (j, &bj) in beta_true.iter().enumerate() {
            mu += x_chunk[(i, j)] * bj;
        }
        y_chunk.push(mu + 0.5 * rng.standard_normal());
    }
    let col_buf = mat_to_col_major(x_chunk.as_ref());
    let x_col = mat_ref_col_major(&col_buf, chunk, p).map_err(|e| e.to_string())?;
    let row_buf = mat_to_row_major(x_chunk.as_ref());
    let x_row = mat_ref_row_major(&row_buf, chunk, p).map_err(|e| e.to_string())?;
    let n_chunks = n / chunk;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "online_ols_qr_n1m_p32",
        warmup,
        iters,
        || {
            let mut ols_c = OnlineOls::new(p, true).map_err(|e| e.to_string())?;
            let mut ols_r = OnlineOls::new(p, true).map_err(|e| e.to_string())?;
            for _ in 0..n_chunks {
                ols_c
                    .fit_slice((black_box(x_col), black_box(&y_chunk)))
                    .map_err(|e| e.to_string())?;
                ols_r
                    .fit_slice((black_box(x_row), black_box(&y_chunk)))
                    .map_err(|e| e.to_string())?;
            }
            let fit_c = ols_c.solve_default().map_err(|e| e.to_string())?;
            let fit_r = ols_r.solve_default().map_err(|e| e.to_string())?;

            // Exercise remaining online primitives on a compact slice.
            let mut omv = OnlineMeanVar::new();
            omv.fit_slice(&y_chunk[..256]).map_err(|e| e.to_string())?;
            let mut ocov = OnlineCov::new(4).map_err(|e| e.to_string())?;
            let sub4 = Mat::from_fn(64, 4, |i, j| x_chunk[(i, j)]);
            ocov.fit_slice(sub4.as_ref()).map_err(|e| e.to_string())?;
            let mut p2 = P2Quantile::new(0.5).map_err(|e| e.to_string())?;
            p2.fit_slice(&y_chunk[..256]).map_err(|e| e.to_string())?;
            let mut oqr = OnlineQr::new(4).map_err(|e| e.to_string())?;
            oqr.fit_slice(sub4.as_ref()).map_err(|e| e.to_string())?;
            let mut ogb: OnlineGroupBy<usize, OnlineMeanVar> = OnlineGroupBy::new();
            ogb.fit_one(0, y_chunk[0]).map_err(|e| e.to_string())?;

            let max_diff = fit_c
                .coefficients
                .iter()
                .zip(fit_r.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !max_diff.is_finite()
                || max_diff > 1e-10
                || !p2.quantile().map_err(|e| e.to_string())?.is_finite()
                || ogb.n_obs() != 1
            {
                return Err(format!("online_ols_qr_n1m_p32 failed: diff={max_diff:.3e}"));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_sobol_owen_d32_n65k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (d, pow2) = if cfg.quick { (16, 12) } else { (32, 16) };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "sobol_owen_d32_n65k",
        warmup,
        iters,
        || {
            let mut sob = SobolSequence::new(d, SobolScramble::Owen { seed: 42 })
                .map_err(|e| e.to_string())?;
            let pts = sob.generate_pow2(pow2).map_err(|e| e.to_string())?;
            let mut hal =
                HaltonSequence::new(4, HaltonScramble::Faure).map_err(|e| e.to_string())?;
            let hpts = hal.generate(32);
            let mut lhs =
                LatinHypercube::new(3, LhsMode::Centered, 7).map_err(|e| e.to_string())?;
            let lpts = lhs.generate(16).map_err(|e| e.to_string())?;
            let sc = qmc_scale(lpts.as_ref(), &[0.0; 3], &[2.0; 3]).map_err(|e| e.to_string())?;
            let cd = centered_discrepancy(hpts.as_ref()).map_err(|e| e.to_string())?;
            let integ = qmc_integrate(
                |x| 4.0 * x[0] * x[1],
                &[0.0, 0.0],
                &[1.0, 1.0],
                7,
                4,
                0.05,
                9,
            )
            .map_err(|e| e.to_string())?;
            let sens = sobol_sensitivity_indices(
                |x| x[0] + 2.0 * x[1],
                &[0.0, 0.0],
                &[1.0, 1.0],
                6,
                20,
                0.05,
                11,
            )
            .map_err(|e| e.to_string())?;
            if pts.nrows() != (1usize << pow2)
                || sc.nrows() != 16
                || !cd.is_finite()
                || (integ.estimate - 1.0).abs() > 0.05
                || sens.first_order.len() != 2
            {
                return Err("sobol_owen_d32_n65k invariant failed".to_owned());
            }
            Ok(Some((integ.estimate - 1.0).abs()))
        },
    )
}

fn bench_applied_stats_c4_coverage(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let ratings = Mat::from_fn(8, 4, |i, j| {
        (i as f64) + 0.5 * (j as f64) + ((i * j) % 3) as f64
    });
    let ratings_cm_buf = mat_to_col_major(ratings.as_ref());
    let ratings_cm = mat_ref_col_major(&ratings_cm_buf, 8, 4).map_err(|e| e.to_string())?;
    let ratings_rm_buf = mat_to_row_major(ratings.as_ref());
    let ratings_rm = mat_ref_row_major(&ratings_rm_buf, 8, 4).map_err(|e| e.to_string())?;

    let mut rng = SoRng::seed(1604);
    let xa = Mat::from_fn(40, 2, |_, j| 1.0 + 0.3 * (j as f64) + rng.standard_normal());
    let xb = Mat::from_fn(35, 2, |_, j| 0.2 + 0.1 * (j as f64) + rng.standard_normal());
    let ya: Vec<f64> = (0..40)
        .map(|i| 1.5 + xa[(i, 0)] - 0.5 * xa[(i, 1)] + 0.3 * rng.standard_normal())
        .collect();
    let yb: Vec<f64> = (0..35)
        .map(|i| 0.8 + 0.8 * xb[(i, 0)] - 0.4 * xb[(i, 1)] + 0.3 * rng.standard_normal())
        .collect();
    let xa_rm_buf = mat_to_row_major(xa.as_ref());
    let xa_rm = mat_ref_row_major(&xa_rm_buf, 40, 2).map_err(|e| e.to_string())?;
    let xb_rm_buf = mat_to_row_major(xb.as_ref());
    let xb_rm = mat_ref_row_major(&xb_rm_buf, 35, 2).map_err(|e| e.to_string())?;

    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };
    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "applied_stats_c4_coverage",
        warmup,
        iters,
        || {
            let br = barnard_exact_2x2(
                [[7, 2], [3, 8]],
                Alternative::TwoSided,
                BarnardStatistic::Score,
            )
            .map_err(|e| e.to_string())?;
            let bo = boschloo_exact_2x2([[7, 2], [3, 8]], Alternative::TwoSided)
                .map_err(|e| e.to_string())?;
            let jt = jonckheere_terpstra_test(
                &[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]],
                Alternative::Greater,
            )
            .map_err(|e| e.to_string())?;
            let pg = page_trend_test(black_box(ratings_cm)).map_err(|e| e.to_string())?;
            let t1 = tost_1samp(&[0.01, -0.02, 0.02, 0.0], -0.2, 0.2).map_err(|e| e.to_string())?;
            let tp = tost_paired(&[1.0, 2.0, 3.0, 4.0], &[1.01, 1.99, 3.02, 3.98], -0.2, 0.2)
                .map_err(|e| e.to_string())?;
            let t2p = tost_two_proportions(40, 80, 41, 80, -0.2, 0.2).map_err(|e| e.to_string())?;
            let tc = tost_correlation(0.05, 120, -0.3, 0.3).map_err(|e| e.to_string())?;
            let p1 = power_one_sample_mean(25, 0.5, 0.05, Alternative::TwoSided)
                .map_err(|e| e.to_string())?;
            let pp = power_paired_mean(25, 0.5, 0.05, Alternative::TwoSided)
                .map_err(|e| e.to_string())?;
            let pa = power_anova_oneway(3, 20, 0.25, 0.05).map_err(|e| e.to_string())?;
            let pc = power_chi2_gof(80, 3, 0.3, 0.05).map_err(|e| e.to_string())?;
            let pr = power_correlation(80, 0.3, 0.05, Alternative::TwoSided)
                .map_err(|e| e.to_string())?;
            let n1 = sample_size_one_sample_mean(0.5, 0.05, 0.8, Alternative::TwoSided)
                .map_err(|e| e.to_string())?;
            let np = sample_size_paired_mean(0.5, 0.05, 0.8, Alternative::TwoSided)
                .map_err(|e| e.to_string())?;
            let na = sample_size_anova_oneway(3, 0.25, 0.05, 0.8).map_err(|e| e.to_string())?;
            let nc = sample_size_chi2_gof(3, 0.3, 0.05, 0.8).map_err(|e| e.to_string())?;
            let nr = sample_size_correlation(0.3, 0.05, 0.8, Alternative::TwoSided)
                .map_err(|e| e.to_string())?;
            let ic = icc(black_box(ratings_cm), IccType::Icc21, 0.05).map_err(|e| e.to_string())?;
            let ca = cronbach_alpha(black_box(ratings_rm), 0.05).map_err(|e| e.to_string())?;
            let kr = krippendorff_alpha(black_box(ratings_cm), KrippendorffScale::Interval)
                .map_err(|e| e.to_string())?;
            let rm_c = rm_anova(black_box(ratings_cm)).map_err(|e| e.to_string())?;
            let rm_r = rm_anova(black_box(ratings_rm)).map_err(|e| e.to_string())?;
            let ob_c = oaxaca_blinder(
                black_box(xa.as_ref()),
                &ya,
                black_box(xb.as_ref()),
                &yb,
                OaxacaFold::TwoFold(OaxacaReference::NeumarkPooled),
                OaxacaVcov::Hc1,
                0.05,
            )
            .map_err(|e| e.to_string())?;
            let ob_r = oaxaca_blinder(
                black_box(xa_rm),
                &ya,
                black_box(xb_rm),
                &yb,
                OaxacaFold::TwoFold(OaxacaReference::NeumarkPooled),
                OaxacaVcov::Hc1,
                0.05,
            )
            .map_err(|e| e.to_string())?;
            let cm = circular_mean(&[0.1, 0.2, 0.15, 0.05]).map_err(|e| e.to_string())?;
            let rl =
                circular_resultant_length(&[0.1, 0.2, 0.15, 0.05]).map_err(|e| e.to_string())?;
            let ray = rayleigh_test(&[0.1, 0.2, 0.15, 0.05]).map_err(|e| e.to_string())?;
            let ww = watson_williams_test(&[&[0.1, 0.2, 0.15], &[1.5, 1.6, 1.55]])
                .map_err(|e| e.to_string())?;

            let diff = (rm_c.f_stat - rm_r.f_stat)
                .abs()
                .max((ob_c.explained.estimate - ob_r.explained.estimate).abs());
            if !br.p_value.is_finite()
                || !bo.p_value.is_finite()
                || !jt.p_value.is_finite()
                || !pg.p_value.is_finite()
                || !t1.p_value.is_finite()
                || !tp.p_value.is_finite()
                || !t2p.p_value.is_finite()
                || !tc.p_value.is_finite()
                || !(p1 > 0.0 && pp > 0.0 && pa > 0.0 && pc > 0.0 && pr > 0.0)
                || !(n1 >= 2 && np >= 2 && na >= 2 && nc >= 1 && nr >= 4)
                || !ic.icc.is_finite()
                || !ca.alpha.is_finite()
                || !kr.alpha.is_finite()
                || !cm.is_finite()
                || !rl.is_finite()
                || !ray.p_value.is_finite()
                || !ww.p_value.is_finite()
                || diff > 1e-11
            {
                return Err(format!("applied_stats_c4_coverage failed: diff={diff:.3e}"));
            }
            Ok(Some(diff))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 17] = [
        bench_kendall_tau_n20k,
        bench_mann_whitney_u_n50k,
        bench_kde1d_fft_n50k,
        bench_quantile_sorted_and_pearson,
        bench_conformal_cqr_and_jackknife_plus,
        bench_romano_wolf_stepdown,
        bench_welford_accumulator_100k,
        bench_r2_oos_100k,
        bench_weighted_stats_cov_dual_layout,
        bench_raps_conformal_n50k,
        bench_rcps_wsr_ucb,
        bench_conformal_cv_jab_enbpi_suite,
        bench_conformal_mondrian_weighted_aci_cps,
        bench_mice_pmm_n5k_p10_m5,
        bench_online_ols_qr_n1m_p32,
        bench_sobol_owen_d32_n65k,
        bench_applied_stats_c4_coverage,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
