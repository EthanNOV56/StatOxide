use std::f64::consts::{FRAC_2_PI, SQRT_2};
use std::hint::black_box;

use so_core::{Alternative, ConfigBuilder, MissingPolicy, SoRng, Weights};
use so_dist::{ContinuousDist, Normal};
use so_infer::RubinConfig;
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_stats::{
    AciMethod, AucCiMethod, BandwidthRule, BarnardStatistic, CcdAlpha, CcdKind, CutoffCriterion,
    DesignModel, EggerModel, EnsembleAggregation, HaltonScramble, HaltonSequence, IccType, Kde1d,
    KendallVariant, KernelKind, KrippendorffScale, LatinHypercube, LhsMode, MetaMethod,
    MetaRegMethod, MetaRegression, MetaRegressionConfig, MiceConfig, MiceEngine, MiceMethod,
    MmdKernel, MmdNullMethod, NmaConfig, NmaModel, NmaSmallValues, NmaStudy, OaxacaFold,
    OaxacaReference, OaxacaVcov, OnlineCov, OnlineGroupBy, OnlineMeanVar, OnlineOls, OnlineQr,
    OnlineStat, OptimalDesignConfig, OptimalityCriterion, P2Quantile, PartialAucFocus,
    PmmMatchType, PrcAucMethod, QuantileMethod, RcpsBound, RocDirection, SinkhornConfig,
    SobolScramble, SobolSequence, SpcPhase, SpcRulePreset, SpearmanNanScratch, TieMethod,
    TrimFillEstimator, TrimFillSide, VisitSequence, WeightedStatsConfig, WelfordAccumulator,
    aci_conformal, adjust_pvalues_dd, barnard_exact_2x2, begg_mazumdar_test, boschloo_exact_2x2,
    box_behnken, c_chart, centered_discrepancy, central_composite, circular_mean,
    circular_resultant_length, conformal_predictive_system, cqr_intervals, cronbach_alpha,
    cusum_chart, cv_plus_intervals, delong_covariance_matrix, delong_roc_ci, delong_roc_test,
    delong_test_paired, delong_test_unpaired, egger_test, enbpi_intervals, energy_distance_1d,
    energy_distance_test, evaluate_spc_rules, ewma_chart, expand_design_model,
    fractional_factorial, full_factorial, full_factorial_2level, gage_rr_anova, hotelling_t2_chart,
    i_mr_chart, icc, jackknife_plus_after_bootstrap, jackknife_plus_intervals,
    jonckheere_terpstra_test, kendall_tau, krippendorff_alpha, mann_whitney_u, mean,
    meta_analysis_hksj, mewma_chart, mmd_test, mmd_u2, mondrian_aps, mondrian_conformal_regression,
    np_chart, nri_idi, oaxaca_blinder, optimal_design, optimal_roc_cutoff, p_chart,
    page_trend_test, partial_auc, pearson_corr, pearson_corr_nan, pearson_r, plackett_burman,
    power_anova_oneway, power_chi2_gof, power_correlation, power_one_sample_mean,
    power_paired_mean, prc_auc, prc_curve, process_capability, qmc_integrate, qmc_scale, quantile,
    quantile_sorted, r2_oos, rank_data_into, raps_prediction_sets, rayleigh_test, rcps_threshold,
    rm_anova, roc_curve, romano_wolf_stepdown, sample_size_anova_oneway, sample_size_chi2_gof,
    sample_size_correlation, sample_size_one_sample_mean, sample_size_paired_mean,
    sinkhorn_divergence, sinkhorn_ot, sobol_sensitivity_indices, spc_constants,
    spearman_corr_from_ranks, spearman_corr_matrix, spearman_corr_nan_into, tost_1samp,
    tost_correlation, tost_paired, tost_two_proportions, trim_and_fill, u_chart, variance,
    wasserstein_1d, watson_williams_test, weighted_conformal_regression, xbar_r_chart,
    xbar_s_chart,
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

fn bench_roc_delong_prc_nri(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 4_000 } else { 20_000 };
    let mut rng = SoRng::seed(4101);
    let mut labels = Vec::with_capacity(n);
    let mut s1 = Vec::with_capacity(n);
    let mut s2 = Vec::with_capacity(n);
    let mut p1 = Vec::with_capacity(n);
    let mut p2 = Vec::with_capacity(n);
    for i in 0..n {
        let pos = i >= n / 2;
        labels.push(u8::from(pos));
        let mu = if pos { 0.9 } else { -0.9 };
        let v1 = mu + rng.standard_normal();
        let v2 = 1.25 * mu + rng.standard_normal();
        s1.push(v1);
        s2.push(v2);
        p1.push(1.0 / (1.0 + (-v1).exp()));
        p2.push(1.0 / (1.0 + (-v2).exp()));
    }
    let m_small = 400usize;
    let labels_s = &labels[(n / 2 - m_small / 2)..(n / 2 + m_small / 2)];
    let mut smat = Mat::<f64>::zeros(m_small, 2);
    for i in 0..m_small {
        let idx = n / 2 - m_small / 2 + i;
        smat[(i, 0)] = s1[idx];
        smat[(i, 1)] = s2[idx];
    }
    let smat_cm_buf = mat_to_col_major(smat.as_ref());
    let smat_cm = mat_ref_col_major(&smat_cm_buf, m_small, 2).map_err(|e| e.to_string())?;
    let smat_rm_buf = mat_to_row_major(smat.as_ref());
    let smat_rm = mat_ref_row_major(&smat_rm_buf, m_small, 2).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "roc_delong_prc_nri",
        warmup,
        iters,
        || {
            let rc = roc_curve(
                black_box(&labels),
                black_box(&s1),
                RocDirection::ControlsLtCases,
            )
            .map_err(|e| e.to_string())?;
            let ci = delong_roc_ci(
                black_box(&labels),
                black_box(&s1),
                RocDirection::ControlsLtCases,
                AucCiMethod::DeLong,
                0.05,
            )
            .map_err(|e| e.to_string())?;
            let cov_cm = delong_covariance_matrix(
                labels_s,
                black_box(smat_cm),
                RocDirection::ControlsLtCases,
            )
            .map_err(|e| e.to_string())?;
            let cov_rm = delong_covariance_matrix(
                labels_s,
                black_box(smat_rm),
                RocDirection::ControlsLtCases,
            )
            .map_err(|e| e.to_string())?;
            let tp = delong_test_paired(
                &labels,
                &s1,
                &s2,
                RocDirection::ControlsLtCases,
                Alternative::TwoSided,
                0.05,
            )
            .map_err(|e| e.to_string())?;
            let tu = delong_test_unpaired(
                labels_s,
                &s1[(n / 2 - m_small / 2)..(n / 2 + m_small / 2)],
                labels_s,
                &s2[(n / 2 - m_small / 2)..(n / 2 + m_small / 2)],
                RocDirection::ControlsLtCases,
                Alternative::TwoSided,
                0.05,
            )
            .map_err(|e| e.to_string())?;
            let td = delong_roc_test(
                labels_s,
                &s1[(n / 2 - m_small / 2)..(n / 2 + m_small / 2)],
                None,
                &s2[(n / 2 - m_small / 2)..(n / 2 + m_small / 2)],
                true,
                RocDirection::ControlsLtCases,
                Alternative::TwoSided,
                0.05,
            )
            .map_err(|e| e.to_string())?;
            let pauc = partial_auc(
                labels_s,
                &s1[(n / 2 - m_small / 2)..(n / 2 + m_small / 2)],
                RocDirection::ControlsLtCases,
                PartialAucFocus::Specificity,
                (0.8, 1.0),
                true,
            )
            .map_err(|e| e.to_string())?;
            let prc = prc_curve(
                labels_s,
                &s1[(n / 2 - m_small / 2)..(n / 2 + m_small / 2)],
                RocDirection::ControlsLtCases,
            )
            .map_err(|e| e.to_string())?;
            let pa = prc_auc(
                labels_s,
                &s1[(n / 2 - m_small / 2)..(n / 2 + m_small / 2)],
                RocDirection::ControlsLtCases,
                PrcAucMethod::DavisGoadrich,
            )
            .map_err(|e| e.to_string())?;
            let cut = optimal_roc_cutoff(
                labels_s,
                &s1[(n / 2 - m_small / 2)..(n / 2 + m_small / 2)],
                RocDirection::ControlsLtCases,
                CutoffCriterion::Youden,
            )
            .map_err(|e| e.to_string())?;
            let nri = nri_idi(
                labels_s,
                &p1[(n / 2 - m_small / 2)..(n / 2 + m_small / 2)],
                &p2[(n / 2 - m_small / 2)..(n / 2 + m_small / 2)],
                None,
                0.05,
            )
            .map_err(|e| e.to_string())?;

            let diff = (rc.auc - ci.auc)
                .abs()
                .max((cov_cm.covariance[(0, 1)] - cov_rm.covariance[(0, 1)]).abs())
                .max((prc.auc_davis_goadrich - pa).abs());
            if !tp.p_value.is_finite()
                || !tu.p_value.is_finite()
                || !td.p_value.is_finite()
                || !pauc.partial_auc.is_finite()
                || !cut.threshold.is_finite()
                || !nri.idi.is_finite()
                || diff > 1e-12
            {
                return Err(format!("roc_delong_prc_nri failed: diff={diff:.3e}"));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_meta_ext_and_nma(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let k = if cfg.quick { 24 } else { 60 };
    let mut rng = SoRng::seed(4102);
    let mut effects = Vec::with_capacity(k);
    let mut variances = Vec::with_capacity(k);
    let mut mods = Mat::<f64>::zeros(k, 2);
    for i in 0..k {
        let m0 = (i as f64) / (k as f64);
        let m1 = rng.standard_normal();
        mods[(i, 0)] = m0;
        mods[(i, 1)] = m1;
        let v = 0.02 + 0.08 * rng.next_f64();
        variances.push(v);
        effects.push(0.3 + 0.8 * m0 - 0.2 * m1 + (v + 0.04).sqrt() * rng.standard_normal());
    }
    let mods_cm_buf = mat_to_col_major(mods.as_ref());
    let mods_cm = mat_ref_col_major(&mods_cm_buf, k, 2).map_err(|e| e.to_string())?;
    let mods_rm_buf = mat_to_row_major(mods.as_ref());
    let mods_rm = mat_ref_row_major(&mods_rm_buf, k, 2).map_err(|e| e.to_string())?;

    let studies = vec![
        NmaStudy::from_arms("m1", &[(0, 1.0, 0.04), (1, 0.5, 0.05), (2, 0.1, 0.04)])
            .map_err(|e| e.to_string())?,
        NmaStudy::two_arm("s1", 0, 1, 0.45, 0.20),
        NmaStudy::two_arm("s2", 1, 2, 0.35, 0.22),
        NmaStudy::two_arm("s3", 0, 2, 0.85, 0.24),
        NmaStudy::two_arm("s4", 2, 3, 0.25, 0.18),
        NmaStudy::two_arm("s5", 0, 3, 1.15, 0.25),
    ];
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "meta_ext_and_nma",
        warmup,
        iters,
        || {
            let hksj = meta_analysis_hksj(
                black_box(&effects),
                &variances,
                MetaMethod::Reml,
                0.05,
                false,
            )
            .map_err(|e| e.to_string())?;
            let mcfg = MetaRegressionConfig::new()
                .with_method(MetaRegMethod::Reml)
                .with_knha(true);
            let mr_cm = MetaRegression::fit(&effects, &variances, black_box(mods_cm), &mcfg)
                .map_err(|e| e.to_string())?;
            let mr_rm = MetaRegression::fit(&effects, &variances, black_box(mods_rm), &mcfg)
                .map_err(|e| e.to_string())?;
            let preds = mr_cm.predict(mods_rm).map_err(|e| e.to_string())?;
            let egg = egger_test(&effects, &variances, EggerModel::ClassicalLm, 0.05)
                .map_err(|e| e.to_string())?;
            let bm = begg_mazumdar_test(&effects, &variances).map_err(|e| e.to_string())?;
            let tf = trim_and_fill(
                &effects,
                &variances,
                MetaMethod::DerSimonianLaird,
                TrimFillEstimator::L0,
                TrimFillSide::Auto,
                0.05,
            )
            .map_err(|e| e.to_string())?;
            let nma = NmaModel::fit(
                black_box(&studies),
                &NmaConfig::new().with_small_values(NmaSmallValues::Undesirable),
            )
            .map_err(|e| e.to_string())?;

            let diff = (mr_cm.coefficients[1] - mr_rm.coefficients[1])
                .abs()
                .max((preds[0] - mr_cm.fitted_values[0]).abs());
            if !hksj.p_value.is_finite()
                || !egg.p_value.is_finite()
                || !bm.p_value.is_finite()
                || !tf.filled.effect.is_finite()
                || nma.n_treatments != 4
                || diff > 1e-11
            {
                return Err(format!("meta_ext_and_nma failed: diff={diff:.3e}"));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_doe_and_optimal_design(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let cand_f = full_factorial(&[3, 3, 3]).map_err(|e| e.to_string())?;
    let cand_f_cm_buf = mat_to_col_major(cand_f.as_ref());
    let cand_f_cm = mat_ref_col_major(&cand_f_cm_buf, cand_f.nrows(), cand_f.ncols())
        .map_err(|e| e.to_string())?;
    let cand_f_rm_buf = mat_to_row_major(cand_f.as_ref());
    let cand_f_rm = mat_ref_row_major(&cand_f_rm_buf, cand_f.nrows(), cand_f.ncols())
        .map_err(|e| e.to_string())?;
    let cand_m =
        expand_design_model(cand_f_cm, DesignModel::Quadratic).map_err(|e| e.to_string())?;
    let cand_m_cm_buf = mat_to_col_major(cand_m.as_ref());
    let cand_m_cm = mat_ref_col_major(&cand_m_cm_buf, cand_m.nrows(), cand_m.ncols())
        .map_err(|e| e.to_string())?;
    let cand_m_rm_buf = mat_to_row_major(cand_m.as_ref());
    let cand_m_rm = mat_ref_row_major(&cand_m_rm_buf, cand_m.nrows(), cand_m.ncols())
        .map_err(|e| e.to_string())?;
    let n_starts = if cfg.quick { 4 } else { 8 };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "doe_and_optimal_design",
        warmup,
        iters,
        || {
            let ff2 = full_factorial_2level(4).map_err(|e| e.to_string())?;
            let frac = fractional_factorial(8, 4, None).map_err(|e| e.to_string())?;
            let pb = plackett_burman(19).map_err(|e| e.to_string())?;
            let ccd = central_composite(4, CcdKind::Circumscribed(CcdAlpha::Rotatable), 4, 0)
                .map_err(|e| e.to_string())?;
            let bb = box_behnken(6, 4).map_err(|e| e.to_string())?;
            let xm_r = expand_design_model(black_box(cand_f_rm), DesignModel::Quadratic)
                .map_err(|e| e.to_string())?;

            let ocfg_d = OptimalDesignConfig::new(12)
                .with_criterion(OptimalityCriterion::D)
                .with_n_starts(n_starts);
            let opt_cm =
                optimal_design(black_box(cand_m_cm), &ocfg_d, None).map_err(|e| e.to_string())?;
            let opt_rm =
                optimal_design(black_box(cand_m_rm), &ocfg_d, None).map_err(|e| e.to_string())?;
            let opt_a = optimal_design(
                black_box(cand_m_cm),
                &ocfg_d.with_criterion(OptimalityCriterion::A),
                None,
            )
            .map_err(|e| e.to_string())?;

            let diff = (opt_cm.log_det - opt_rm.log_det)
                .abs()
                .max((xm_r[(0, 1)] - cand_m[(0, 1)]).abs());
            if ff2.nrows() != 16
                || frac.resolution != 4
                || pb.nrows() != 20
                || ccd.design.nrows() != 28
                || bb.nrows() != 52
                || !opt_a.a_eff.is_finite()
                || diff > 1e-10
            {
                return Err(format!("doe_and_optimal_design failed: diff={diff:.3e}"));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_spc_charts_capability_grr(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let mut rng = SoRng::seed(4104);
    let m_sub = if cfg.quick { 40 } else { 100 };
    let sub = Mat::from_fn(m_sub, 5, |_, _| 10.0 + rng.standard_normal());
    let sub_cm_buf = mat_to_col_major(sub.as_ref());
    let sub_cm = mat_ref_col_major(&sub_cm_buf, m_sub, 5).map_err(|e| e.to_string())?;
    let sub_rm_buf = mat_to_row_major(sub.as_ref());
    let sub_rm = mat_ref_row_major(&sub_rm_buf, m_sub, 5).map_err(|e| e.to_string())?;

    let mv = Mat::from_fn(m_sub, 4, |_, _| rng.standard_normal());
    let mv_cm_buf = mat_to_col_major(mv.as_ref());
    let mv_cm = mat_ref_col_major(&mv_cm_buf, m_sub, 4).map_err(|e| e.to_string())?;
    let mv_rm_buf = mat_to_row_major(mv.as_ref());
    let mv_rm = mat_ref_row_major(&mv_rm_buf, m_sub, 4).map_err(|e| e.to_string())?;
    let eye4 = Mat::from_fn(4, 4, |r, c| if r == c { 1.0 } else { 0.0 });

    let indiv: Vec<f64> = (0..m_sub).map(|_| 10.0 + rng.standard_normal()).collect();
    let grr_data: Vec<f64> = (0..60)
        .map(|i| 5.0 + ((i / 6) as f64) + 0.1 * rng.standard_normal())
        .collect();
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "spc_charts_capability_grr",
        warmup,
        iters,
        || {
            let cst = spc_constants(10).map_err(|e| e.to_string())?;
            let xr_c = xbar_r_chart(black_box(sub_cm)).map_err(|e| e.to_string())?;
            let xr_r = xbar_r_chart(black_box(sub_rm)).map_err(|e| e.to_string())?;
            let xs_c = xbar_s_chart(black_box(sub_cm)).map_err(|e| e.to_string())?;
            let xs_r = xbar_s_chart(black_box(sub_rm)).map_err(|e| e.to_string())?;
            let imr = i_mr_chart(&indiv).map_err(|e| e.to_string())?;
            let pc = p_chart(&[2, 3, 1, 2, 4], &[50, 50, 40, 60, 50]).map_err(|e| e.to_string())?;
            let npc = np_chart(&[2, 3, 1, 2, 4], 50).map_err(|e| e.to_string())?;
            let cc = c_chart(&[3, 4, 2, 5, 3]).map_err(|e| e.to_string())?;
            let uc =
                u_chart(&[3, 4, 2, 5, 3], &[1.0, 1.2, 0.8, 1.5, 1.0]).map_err(|e| e.to_string())?;
            let rules = evaluate_spc_rules(
                &xr_c.primary.values,
                &vec![xr_c.primary.center; m_sub],
                &vec![xr_c.primary.sigma_hat / 5.0_f64.sqrt(); m_sub],
                SpcRulePreset::Nelson,
            )
            .map_err(|e| e.to_string())?;
            let ew = ewma_chart(&indiv, 0.2, 3.0, None, None).map_err(|e| e.to_string())?;
            let cu = cusum_chart(&indiv, 0.5, 5.0, None, None).map_err(|e| e.to_string())?;
            let t2_c = hotelling_t2_chart(black_box(mv_cm), 1, SpcPhase::PhaseI, 0.05, None)
                .map_err(|e| e.to_string())?;
            let t2_r = hotelling_t2_chart(black_box(mv_rm), 1, SpcPhase::PhaseI, 0.05, None)
                .map_err(|e| e.to_string())?;
            let mew_c = mewma_chart(black_box(mv_cm), 0.2, &[0.0; 4], eye4.as_ref(), None, 0.05)
                .map_err(|e| e.to_string())?;
            let mew_r = mewma_chart(black_box(mv_rm), 0.2, &[0.0; 4], eye4.as_ref(), None, 0.05)
                .map_err(|e| e.to_string())?;
            let cap = process_capability(&indiv, 6.0, 14.0, Some(10.0), None, 0.05)
                .map_err(|e| e.to_string())?;
            let grr = gage_rr_anova(&grr_data, 10, 2, 3, Some(0.25)).map_err(|e| e.to_string())?;

            let diff = (xr_c.primary.sigma_hat - xr_r.primary.sigma_hat)
                .abs()
                .max((xs_c.primary.sigma_hat - xs_r.primary.sigma_hat).abs())
                .max((t2_c.t2[0] - t2_r.t2[0]).abs())
                .max((mew_c.t2[0] - mew_r.t2[0]).abs());
            if !cst.d3.is_finite()
                || !imr.primary.center.is_finite()
                || !pc.center.is_finite()
                || !npc.center.is_finite()
                || !cc.center.is_finite()
                || !uc.center.is_finite()
                || rules.len() > m_sub * 8
                || !ew.sigma.is_finite()
                || !cu.sigma.is_finite()
                || !cap.cpk_ci_exact_nct.lower.is_finite()
                || !grr.pct_grr.is_finite()
                || diff > 1e-12
            {
                return Err(format!("spc_charts_capability_grr failed: diff={diff:.3e}"));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_ot_energy_mmd_wasserstein_sinkhorn(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let mut rng = SoRng::seed(4105);
    let n_1d = if cfg.quick { 2_000 } else { 10_000 };
    let u_1d: Vec<f64> = (0..n_1d).map(|_| rng.standard_normal()).collect();
    let v_1d: Vec<f64> = (0..n_1d).map(|_| 0.4 + rng.standard_normal()).collect();

    let (n_ot, d_ot, perms) = if cfg.quick { (32, 3, 99) } else { (60, 4, 199) };
    let x_mat = Mat::from_fn(n_ot, d_ot, |_, _| rng.standard_normal());
    let y_mat = Mat::from_fn(n_ot, d_ot, |_, _| 0.5 + rng.standard_normal());
    let x_cm_buf = mat_to_col_major(x_mat.as_ref());
    let x_cm = mat_ref_col_major(&x_cm_buf, n_ot, d_ot).map_err(|e| e.to_string())?;
    let x_rm_buf = mat_to_row_major(x_mat.as_ref());
    let x_rm = mat_ref_row_major(&x_rm_buf, n_ot, d_ot).map_err(|e| e.to_string())?;
    let y_cm_buf = mat_to_col_major(y_mat.as_ref());
    let y_cm = mat_ref_col_major(&y_cm_buf, n_ot, d_ot).map_err(|e| e.to_string())?;
    let y_rm_buf = mat_to_row_major(y_mat.as_ref());
    let y_rm = mat_ref_row_major(&y_rm_buf, n_ot, d_ot).map_err(|e| e.to_string())?;

    let m_sink = if cfg.quick { 24 } else { 48 };
    let a = vec![1.0 / (m_sink as f64); m_sink];
    let b = vec![1.0 / (m_sink as f64); m_sink];
    let pa: Vec<f64> = (0..m_sink).map(|i| (i as f64) / (m_sink as f64)).collect();
    let pb: Vec<f64> = (0..m_sink)
        .map(|i| 0.2 + (i as f64) / (m_sink as f64))
        .collect();
    let c_ab = Mat::from_fn(m_sink, m_sink, |i, j| (pa[i] - pb[j]).powi(2));
    let c_aa = Mat::from_fn(m_sink, m_sink, |i, j| (pa[i] - pa[j]).powi(2));
    let c_bb = Mat::from_fn(m_sink, m_sink, |i, j| (pb[i] - pb[j]).powi(2));
    let cab_cm_buf = mat_to_col_major(c_ab.as_ref());
    let cab_cm = mat_ref_col_major(&cab_cm_buf, m_sink, m_sink).map_err(|e| e.to_string())?;
    let cab_rm_buf = mat_to_row_major(c_ab.as_ref());
    let cab_rm = mat_ref_row_major(&cab_rm_buf, m_sink, m_sink).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "ot_energy_mmd_wasserstein_sinkhorn",
        warmup,
        iters,
        || {
            let ed = energy_distance_1d(black_box(&u_1d), black_box(&v_1d), None, None)
                .map_err(|e| e.to_string())?;
            let w1 = wasserstein_1d(black_box(&u_1d), black_box(&v_1d), 1.0, None, None)
                .map_err(|e| e.to_string())?;
            let et_c = energy_distance_test(black_box(x_cm), black_box(y_cm), perms, 11)
                .map_err(|e| e.to_string())?;
            let et_r = energy_distance_test(black_box(x_rm), black_box(y_rm), perms, 11)
                .map_err(|e| e.to_string())?;
            let u2_c = mmd_u2(
                black_box(x_cm),
                black_box(y_cm),
                MmdKernel::Rbf { sigma: None },
            )
            .map_err(|e| e.to_string())?;
            let u2_r = mmd_u2(
                black_box(x_rm),
                black_box(y_rm),
                MmdKernel::Rbf { sigma: None },
            )
            .map_err(|e| e.to_string())?;
            let mt_g = mmd_test(
                black_box(x_cm),
                black_box(y_cm),
                MmdKernel::Rbf { sigma: None },
                MmdNullMethod::GammaApprox,
            )
            .map_err(|e| e.to_string())?;
            let scfg = SinkhornConfig::new(0.05)
                .with_tol(1e-8)
                .with_max_iter(1_000);
            let ot_c = sinkhorn_ot(&a, &b, black_box(cab_cm), &scfg).map_err(|e| e.to_string())?;
            let ot_r = sinkhorn_ot(&a, &b, black_box(cab_rm), &scfg).map_err(|e| e.to_string())?;
            let sdiv = sinkhorn_divergence(
                &a,
                &b,
                black_box(cab_cm),
                c_aa.as_ref(),
                c_bb.as_ref(),
                &scfg,
            )
            .map_err(|e| e.to_string())?;

            let diff = (et_c.t_statistic - et_r.t_statistic)
                .abs()
                .max((u2_c - u2_r).abs())
                .max((ot_c.transport_cost - ot_r.transport_cost).abs());
            if !ed.is_finite()
                || !w1.is_finite()
                || !mt_g.p_value.is_finite()
                || !ot_c.converged
                || !sdiv.converged
                || diff > 1e-11
            {
                return Err(format!(
                    "ot_energy_mmd_wasserstein_sinkhorn failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_issues_21_22_23_rank_corr_fdr(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 1_000 } else { 5_000 };
    let p = 16usize;
    let m_fdr = if cfg.quick { 2_000 } else { 10_000 };
    let mut rng = SoRng::seed(2026_0921);
    let x: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 0.65 * x[i] + 0.35 * rng.standard_normal())
        .collect();
    let mut x_nan = x.clone();
    let mut y_nan = y.clone();
    for i in (0..n).step_by(11) {
        x_nan[i] = f64::NAN;
    }
    for i in (3..n).step_by(13) {
        y_nan[i] = f64::NAN;
    }
    let mat = Mat::from_fn(n.min(500), p, |_, _| rng.standard_normal());
    let pvals: Vec<f64> = (0..m_fdr).map(|_| rng.next_f64().clamp(0.0, 1.0)).collect();
    let mut order = vec![0usize; n];
    let mut rx = vec![0.0_f64; n];
    let mut ry = vec![0.0_f64; n];
    let mut scratch = SpearmanNanScratch::with_capacity(n);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "issues_21_22_23_rank_corr_fdr",
        warmup,
        iters,
        || {
            rank_data_into(black_box(&x), TieMethod::Average, true, &mut order, &mut rx)
                .map_err(|e| e.to_string())?;
            rank_data_into(black_box(&y), TieMethod::Average, true, &mut order, &mut ry)
                .map_err(|e| e.to_string())?;
            let rho = spearman_corr_from_ranks(black_box(&rx), black_box(&ry))
                .map_err(|e| e.to_string())?;
            let q50 =
                quantile(black_box(&x), 0.5, QuantileMethod::R7).map_err(|e| e.to_string())?;
            let sm = spearman_corr_matrix(black_box(mat.as_ref())).map_err(|e| e.to_string())?;
            let rp_nan = pearson_corr_nan(black_box(&x_nan), black_box(&y_nan))
                .map_err(|e| e.to_string())?;
            let rs_nan = spearman_corr_nan_into(black_box(&x_nan), black_box(&y_nan), &mut scratch)
                .map_err(|e| e.to_string())?;
            let fdr = adjust_pvalues_dd(
                black_box(&pvals),
                0.05,
                so_stats::MultipleTestingMethod::BenjaminiYekutieli,
            )
            .map_err(|e| e.to_string())?;
            if !rho.is_finite()
                || !q50.is_finite()
                || !sm[(0, 1)].is_finite()
                || !rp_nan.is_finite()
                || !rs_nan.is_finite()
                || fdr.adjusted_pvalues.len() != m_fdr
            {
                return Err("issues_21_22_23_rank_corr_fdr non-finite output".to_owned());
            }
            Ok(Some((rho - rs_nan).abs()))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 23] = [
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
        bench_roc_delong_prc_nri,
        bench_meta_ext_and_nma,
        bench_doe_and_optimal_design,
        bench_spc_charts_capability_grr,
        bench_ot_energy_mmd_wasserstein_sinkhorn,
        bench_issues_21_22_23_rank_corr_fdr,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
