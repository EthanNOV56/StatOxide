use std::hint::black_box;

use so_autodiff::Dual;
use so_core::{OwnedColumn, SoRng, Table, Weights};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_panel::{
    AdGmmMoments, CallawaySantAnna, CallawaySantAnnaConfig, DidAggregation, ElConfig, FeGlmConfig,
    FeGlmModel, FeNegBinModel, FeOlsConfig, FeOlsModel, FePoissonModel, GmmWeighting, IvConfig,
    IvEstimator, IvModel, MultiSplitMode, NonlinearGmmConfig, NonlinearGmmModel, PanelVcovSpec,
    RddConfig, RddModel, RiPermutationScheme, RiStatKind, RiTestConfig, el_mean_ci,
    empirical_likelihood_estimating_eq, empirical_likelihood_mean, empirical_likelihood_mean_1d,
    feglm_multi, fenegbin_multi, feols_multi, fepois_multi, ritest_feols, ritest_ols,
};
use so_reg::{GlmFamily, GlmLink};

use crate::harness::{BenchCaseResult, RunConfig, run_case};

const CRATE_NAME: &str = "so-panel";
const BENCH_NAME: &str = "panel_hot";

fn mat_to_col_major(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

type TwoWayHdfeData = (Mat<f64>, Vec<f64>, Vec<usize>, Vec<usize>, Vec<f64>);

fn make_two_way_hdfe_data(n_firms: usize, n_years: usize, p: usize, seed: u64) -> TwoWayHdfeData {
    let n = n_firms * n_years;
    let mut rng = SoRng::seed(seed);
    let firm_fe: Vec<f64> = (0..n_firms).map(|_| 1.5 * rng.standard_normal()).collect();
    let year_fe: Vec<f64> = (0..n_years).map(|_| 0.8 * rng.standard_normal()).collect();
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.7 * if j.is_multiple_of(2) { 1.0 } else { -1.0 })
        .collect();

    let mut firms = Vec::with_capacity(n);
    let mut years = Vec::with_capacity(n);
    let mut x = Mat::<f64>::zeros(n, p);
    let mut y = Vec::with_capacity(n);
    for (f, &fe_f) in firm_fe.iter().enumerate() {
        for (t, &fe_t) in year_fe.iter().enumerate() {
            let row = f * n_years + t;
            firms.push(f);
            years.push(t);
            let mut lin = fe_f + fe_t;
            for (j, &bj) in beta_true.iter().enumerate() {
                let xij = rng.standard_normal() + 0.25 * fe_f;
                x[(row, j)] = xij;
                lin += bj * xij;
            }
            y.push(lin + 0.5 * rng.standard_normal());
        }
    }
    (x, y, firms, years, beta_true)
}

fn bench_fe_ols_two_way_hdfe(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years, p) = if cfg.quick {
        (200, 20, 5)
    } else {
        (1_000, 20, 8)
    };
    let (x, y, firms, years, beta_true) = make_two_way_hdfe_data(n_firms, n_years, p, 101);
    let fe_cfg = FeOlsConfig {
        vcov: PanelVcovSpec::OneWayCluster {
            clusters: firms.clone(),
            small_sample_correction: true,
        },
        ..FeOlsConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fe_ols_two_way_hdfe",
        warmup,
        iters,
        || {
            let fit = FeOlsModel::fit(
                black_box(&y),
                black_box(x.as_ref()),
                &[&firms, &years],
                &fe_cfg,
            )
            .map_err(|e| e.to_string())?;
            let coef_err = fit
                .coefficients
                .iter()
                .zip(beta_true.iter())
                .map(|(&b, &bt)| (b - bt).abs())
                .fold(0.0_f64, f64::max);
            if !coef_err.is_finite()
                || coef_err > 0.2
                || fit.std_errors.iter().any(|&s| !s.is_finite() || s <= 0.0)
            {
                return Err(format!(
                    "fe_ols_two_way_hdfe accuracy failed: coef_err={coef_err:.3e}"
                ));
            }
            Ok(Some(coef_err))
        },
    )
}

fn bench_fe_ols_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years, p) = if cfg.quick {
        (200, 20, 5)
    } else {
        (1_000, 20, 8)
    };
    let n = n_firms * n_years;
    let (x_mat, y, firms, years, beta_true) = make_two_way_hdfe_data(n_firms, n_years, p, 101);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let fe_cfg = FeOlsConfig::default();
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fe_ols_col_major",
        warmup,
        iters,
        || {
            let fit = FeOlsModel::fit(black_box(&y), black_box(x_col), &[&firms, &years], &fe_cfg)
                .map_err(|e| e.to_string())?;
            let coef_err = fit
                .coefficients
                .iter()
                .zip(beta_true.iter())
                .map(|(&b, &bt)| (b - bt).abs())
                .fold(0.0_f64, f64::max);
            if !coef_err.is_finite()
                || coef_err > 0.2
                || fit.std_errors.iter().any(|&s| !s.is_finite() || s <= 0.0)
            {
                return Err(format!(
                    "fe_ols_col_major accuracy failed: coef_err={coef_err:.3e}"
                ));
            }
            Ok(Some(coef_err))
        },
    )
}

fn bench_fe_ols_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years, p) = if cfg.quick {
        (200, 20, 5)
    } else {
        (1_000, 20, 8)
    };
    let n = n_firms * n_years;
    let (x_mat, y, firms, years, _) = make_two_way_hdfe_data(n_firms, n_years, p, 101);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let fe_cfg = FeOlsConfig::default();
    let ref_fit = FeOlsModel::fit(&y, x_mat.as_ref(), &[&firms, &years], &fe_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fe_ols_row_major",
        warmup,
        iters,
        || {
            let fit = FeOlsModel::fit(black_box(&y), black_box(x_row), &[&firms, &years], &fe_cfg)
                .map_err(|e| e.to_string())?;
            let coef_diff = fit
                .coefficients
                .iter()
                .zip(ref_fit.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let se_diff = fit
                .std_errors
                .iter()
                .zip(ref_fit.std_errors.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let layout_diff = coef_diff.max(se_diff);
            if !layout_diff.is_finite() || layout_diff > 1e-10 {
                return Err(format!(
                    "fe_ols_row_major layout parity failed: diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

fn bench_fe_ols_prepared_multi_outcome(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years, p, k_out) = if cfg.quick {
        (160, 20, 4, 8)
    } else {
        (600, 20, 6, 16)
    };
    let n = n_firms * n_years;
    let mut rng = SoRng::seed(202);
    let firm_fe: Vec<f64> = (0..n_firms).map(|_| rng.standard_normal()).collect();
    let year_fe: Vec<f64> = (0..n_years).map(|_| 0.5 * rng.standard_normal()).collect();
    let mut firms = Vec::with_capacity(n);
    let mut years = Vec::with_capacity(n);
    let mut x = Mat::<f64>::zeros(n, p);
    for (f, &fe_f) in firm_fe.iter().enumerate() {
        for t in 0..n_years {
            let row = f * n_years + t;
            firms.push(f);
            years.push(t);
            for j in 0..p {
                x[(row, j)] = rng.standard_normal() + 0.2 * fe_f;
            }
        }
    }
    let ys: Vec<Vec<f64>> = (0..k_out)
        .map(|k| {
            let slope = 0.5 + 0.1 * (k as f64);
            (0..n)
                .map(|row| {
                    firm_fe[firms[row]] + year_fe[years[row]] + slope * x[(row, 0)]
                        - 0.4 * x[(row, 1)]
                        + 0.5 * rng.standard_normal()
                })
                .collect()
        })
        .collect();

    let fe_cfg = FeOlsConfig::default();
    let ref_fit0 = FeOlsModel::fit(&ys[0], x.as_ref(), &[&firms, &years], &fe_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fe_ols_prepared_multi_outcome",
        warmup,
        iters,
        || {
            let prepared = FeOlsModel::prepare(black_box(x.as_ref()), &[&firms, &years], &fe_cfg)
                .map_err(|e| e.to_string())?;
            let mut max_diff = 0.0_f64;
            for (k, yk) in ys.iter().enumerate() {
                let fit = prepared
                    .fit_outcome(black_box(yk), None)
                    .map_err(|e| e.to_string())?;
                if k == 0 {
                    for (&a, &b) in fit.coefficients.iter().zip(ref_fit0.coefficients.iter()) {
                        max_diff = max_diff.max((a - b).abs());
                    }
                }
                if fit.coefficients.iter().any(|c| !c.is_finite()) {
                    return Err("non-finite prepared FE-OLS coefficient".to_owned());
                }
            }
            if !max_diff.is_finite() || max_diff > 1e-11 {
                return Err(format!(
                    "fe_ols_prepared_multi_outcome parity failed: max_diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_iv_2sls_clustered(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, n_clusters, k_exog, k_excl) = if cfg.quick {
        (2_000, 100, 4, 3)
    } else {
        (10_000, 250, 6, 4)
    };
    let mut rng = SoRng::seed(303);
    let mut x_exog = Mat::<f64>::zeros(n, k_exog);
    let mut x_endog = Mat::<f64>::zeros(n, 1);
    let mut z_excl = Mat::<f64>::zeros(n, k_excl);
    let mut y = Vec::with_capacity(n);
    let clusters: Vec<usize> = (0..n).map(|i| i % n_clusters).collect();

    let true_endog = 2.0_f64;
    for i in 0..n {
        x_exog[(i, 0)] = 1.0;
        let mut exog_lin = 1.0_f64;
        for j in 1..k_exog {
            let v = rng.standard_normal();
            x_exog[(i, j)] = v;
            exog_lin += 0.3 * v;
        }
        let mut z_sig = 0.0_f64;
        for j in 0..k_excl {
            let zv = rng.standard_normal();
            z_excl[(i, j)] = zv;
            z_sig += 0.6 * zv;
        }
        let u = rng.standard_normal();
        let v_err = 0.6 * u + 0.8 * rng.standard_normal();
        let d = 0.3 * x_exog[(i, 1)] + z_sig + v_err;
        x_endog[(i, 0)] = d;
        y.push(exog_lin + true_endog * d + u);
    }

    let iv_cfg = IvConfig {
        estimator: IvEstimator::TwoSls,
        vcov: PanelVcovSpec::OneWayCluster {
            clusters,
            small_sample_correction: true,
        },
        ..IvConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "iv_2sls_clustered",
        warmup,
        iters,
        || {
            let fit = IvModel::fit(
                black_box(&y),
                Some(x_exog.as_ref()),
                x_endog.as_ref(),
                z_excl.as_ref(),
                &iv_cfg,
            )
            .map_err(|e| e.to_string())?;
            let endog_hat = fit.coefficients[k_exog];
            let err = (endog_hat - true_endog).abs();
            if !err.is_finite()
                || err > 0.25
                || fit.std_errors.iter().any(|&s| !s.is_finite() || s <= 0.0)
            {
                return Err(format!("iv_2sls_clustered accuracy failed: err={err:.3e}"));
            }
            Ok(Some(err))
        },
    )
}

fn bench_did_callaway_santanna(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_units, t_periods, n_boot) = if cfg.quick {
        (120, 6, 99)
    } else {
        (400, 8, 299)
    };
    let n = n_units * t_periods;
    let mut rng = SoRng::seed(404);
    let mut y = Vec::with_capacity(n);
    let mut unit_id = Vec::with_capacity(n);
    let mut time_id = Vec::with_capacity(n);
    let mut first_treat = Vec::with_capacity(n);
    let true_att = 2.5_f64;

    for u in 0..n_units {
        let cohort = match u % 3 {
            0 => None,
            1 => Some(3_usize),
            _ => Some(5_usize),
        };
        let alpha_u = rng.standard_normal();
        for t in 1..=t_periods {
            unit_id.push(u);
            time_id.push(t);
            first_treat.push(cohort);
            let treated = cohort.is_some_and(|g| t >= g);
            let eff = if treated { true_att } else { 0.0 };
            y.push(alpha_u + 0.3 * (t as f64) + eff + 0.6 * rng.standard_normal());
        }
    }

    let did_cfg = CallawaySantAnnaConfig {
        n_boot,
        seed: 42,
        ..CallawaySantAnnaConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "did_callaway_santanna",
        warmup,
        iters,
        || {
            let fit = CallawaySantAnna::fit(
                black_box(&y),
                &unit_id,
                &time_id,
                &first_treat,
                None,
                &did_cfg,
            )
            .map_err(|e| e.to_string())?;
            let agg = fit
                .aggregate(DidAggregation::Simple)
                .map_err(|e| e.to_string())?;
            let err = (agg.overall_att - true_att).abs();
            if !err.is_finite()
                || !agg.overall_se.is_finite()
                || agg.overall_se <= 0.0
                || err > 0.45
            {
                return Err(format!(
                    "did_callaway_santanna accuracy failed: att={}, err={err:.3e}",
                    agg.overall_att
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_rdd_sharp_cct(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 1_500 } else { 6_000 };
    let mut rng = SoRng::seed(505);
    let true_tau = 1.8_f64;
    let mut running = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let r = -1.5 + 3.0 * rng.next_f64();
        let jump = if r >= 0.0 { true_tau } else { 0.0 };
        running.push(r);
        y.push(0.5 + 1.2 * r + 0.4 * r * r + jump + 0.6 * rng.standard_normal());
    }
    let rdd_cfg = RddConfig::default();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "rdd_sharp_cct",
        warmup,
        iters,
        || {
            let fit = RddModel::fit(black_box(&y), black_box(&running), None, 0.0, &rdd_cfg)
                .map_err(|e| e.to_string())?;
            let err = (fit.tau_bias_corrected - true_tau).abs();
            if !err.is_finite() || !fit.se_robust.is_finite() || fit.se_robust <= 0.0 || err > 0.5 {
                return Err(format!(
                    "rdd_sharp_cct accuracy failed: tau_bc={}, err={err:.3e}",
                    fit.tau_bias_corrected
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_fe_ols_weighted_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years, p) = if cfg.quick {
        (200, 20, 5)
    } else {
        (1_000, 20, 8)
    };
    let n = n_firms * n_years;
    let (x_mat, y, firms, years, beta_true) = make_two_way_hdfe_data(n_firms, n_years, p, 107);
    let mut wrng = SoRng::seed(108);
    let w: Vec<f64> = (0..n).map(|_| 0.25 + 2.5 * wrng.next_f64()).collect();
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let fe_cfg = FeOlsConfig {
        weights: Weights::Analytic(w),
        ..FeOlsConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fe_ols_weighted_col_major",
        warmup,
        iters,
        || {
            let fit = FeOlsModel::fit(black_box(&y), black_box(x_col), &[&firms, &years], &fe_cfg)
                .map_err(|e| e.to_string())?;
            let coef_err = fit
                .coefficients
                .iter()
                .zip(beta_true.iter())
                .map(|(&b, &bt)| (b - bt).abs())
                .fold(0.0_f64, f64::max);
            if !coef_err.is_finite()
                || coef_err > 0.25
                || fit.std_errors.iter().any(|&s| !s.is_finite() || s <= 0.0)
            {
                return Err(format!(
                    "fe_ols_weighted_col_major accuracy failed: coef_err={coef_err:.3e}"
                ));
            }
            Ok(Some(coef_err))
        },
    )
}

fn bench_fe_ols_weighted_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years, p) = if cfg.quick {
        (200, 20, 5)
    } else {
        (1_000, 20, 8)
    };
    let n = n_firms * n_years;
    let (x_mat, y, firms, years, _) = make_two_way_hdfe_data(n_firms, n_years, p, 107);
    let mut wrng = SoRng::seed(108);
    let w: Vec<f64> = (0..n).map(|_| 0.25 + 2.5 * wrng.next_f64()).collect();
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let fe_cfg = FeOlsConfig {
        weights: Weights::Analytic(w),
        ..FeOlsConfig::default()
    };
    let ref_fit = FeOlsModel::fit(&y, x_mat.as_ref(), &[&firms, &years], &fe_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fe_ols_weighted_row_major",
        warmup,
        iters,
        || {
            let fit = FeOlsModel::fit(black_box(&y), black_box(x_row), &[&firms, &years], &fe_cfg)
                .map_err(|e| e.to_string())?;
            let coef_diff = fit
                .coefficients
                .iter()
                .zip(ref_fit.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let se_diff = fit
                .std_errors
                .iter()
                .zip(ref_fit.std_errors.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let layout_diff = coef_diff.max(se_diff);
            if !layout_diff.is_finite() || layout_diff > 1e-10 {
                return Err(format!(
                    "fe_ols_weighted_row_major layout parity failed: diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

fn make_two_way_feglm_count_data(
    n_firms: usize,
    n_years: usize,
    p: usize,
    seed: u64,
    overdispersed: bool,
) -> TwoWayHdfeData {
    let n = n_firms * n_years;
    let mut rng = SoRng::seed(seed);
    let firm_fe: Vec<f64> = (0..n_firms).map(|_| 0.4 * rng.standard_normal()).collect();
    let year_fe: Vec<f64> = (0..n_years).map(|_| 0.3 * rng.standard_normal()).collect();
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.35 * if j.is_multiple_of(2) { 1.0 } else { -1.0 })
        .collect();

    let mut firms = Vec::with_capacity(n);
    let mut years = Vec::with_capacity(n);
    let mut x = Mat::<f64>::zeros(n, p);
    let mut y = Vec::with_capacity(n);
    for (f, &fe_f) in firm_fe.iter().enumerate() {
        for (t, &fe_t) in year_fe.iter().enumerate() {
            let row = f * n_years + t;
            firms.push(f);
            years.push(t);
            let mut eta = 0.6 + fe_f + fe_t;
            for (j, &bj) in beta_true.iter().enumerate() {
                let xij = 0.6 * rng.standard_normal() + 0.15 * fe_f;
                x[(row, j)] = xij;
                eta += bj * xij;
            }
            let mu = eta.clamp(-3.0, 3.0).exp();
            // Deterministic overdispersed vs Poisson-like non-negative count generator.
            let u = rng.next_f64().clamp(1e-6, 1.0 - 1e-6);
            let mult = if overdispersed {
                (-u.ln()).powf(1.35)
            } else {
                0.5 + u
            };
            let yi = (mu * mult).round();
            y.push(yi.max(0.0));
        }
    }
    (x, y, firms, years, beta_true)
}

fn make_two_way_feglm_binary_data(
    n_firms: usize,
    n_years: usize,
    p: usize,
    seed: u64,
) -> TwoWayHdfeData {
    let n = n_firms * n_years;
    let mut rng = SoRng::seed(seed);
    let firm_fe: Vec<f64> = (0..n_firms).map(|_| 0.4 * rng.standard_normal()).collect();
    let year_fe: Vec<f64> = (0..n_years).map(|_| 0.3 * rng.standard_normal()).collect();
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.5 * if j.is_multiple_of(2) { 1.0 } else { -1.0 })
        .collect();

    let mut firms = Vec::with_capacity(n);
    let mut years = Vec::with_capacity(n);
    let mut x = Mat::<f64>::zeros(n, p);
    let mut y = Vec::with_capacity(n);
    for (f, &fe_f) in firm_fe.iter().enumerate() {
        for (t, &fe_t) in year_fe.iter().enumerate() {
            let row = f * n_years + t;
            firms.push(f);
            years.push(t);
            let mut eta = fe_f + fe_t;
            for (j, &bj) in beta_true.iter().enumerate() {
                let xij = rng.standard_normal() + 0.1 * fe_f;
                x[(row, j)] = xij;
                eta += bj * xij;
            }
            let prob = 1.0 / (1.0 + (-eta).exp());
            y.push(if rng.next_f64() < prob { 1.0 } else { 0.0 });
        }
    }
    (x, y, firms, years, beta_true)
}

fn bench_fe_poisson_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years, p) = if cfg.quick { (80, 12, 4) } else { (300, 15, 6) };
    let n = n_firms * n_years;
    let (x_mat, y, firms, years, _) =
        make_two_way_feglm_count_data(n_firms, n_years, p, 601, false);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let glm_cfg = FeGlmConfig::default();
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fe_poisson_col_major",
        warmup,
        iters,
        || {
            let fit =
                FePoissonModel::fit(black_box(&y), black_box(x_col), &[&firms, &years], &glm_cfg)
                    .map_err(|e| e.to_string())?;
            if !fit.converged
                || fit.coefficients.iter().any(|c| !c.is_finite())
                || fit.std_errors.iter().any(|&s| !s.is_finite() || s <= 0.0)
            {
                return Err("fe_poisson_col_major failed convergence/finiteness".to_owned());
            }
            Ok(Some(fit.deviance))
        },
    )
}

fn bench_fe_poisson_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years, p) = if cfg.quick { (80, 12, 4) } else { (300, 15, 6) };
    let n = n_firms * n_years;
    let (x_mat, y, firms, years, _) =
        make_two_way_feglm_count_data(n_firms, n_years, p, 601, false);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let glm_cfg = FeGlmConfig::default();
    let ref_fit = FePoissonModel::fit(&y, x_mat.as_ref(), &[&firms, &years], &glm_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fe_poisson_row_major",
        warmup,
        iters,
        || {
            let fit =
                FePoissonModel::fit(black_box(&y), black_box(x_row), &[&firms, &years], &glm_cfg)
                    .map_err(|e| e.to_string())?;
            let layout_diff = fit
                .coefficients
                .iter()
                .zip(ref_fit.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .chain(
                    fit.std_errors
                        .iter()
                        .zip(ref_fit.std_errors.iter())
                        .map(|(&a, &b)| (a - b).abs()),
                )
                .fold(0.0_f64, f64::max);
            if !layout_diff.is_finite() || layout_diff > 1e-10 {
                return Err(format!(
                    "fe_poisson_row_major layout parity failed: diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

fn bench_fe_glm_logit_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years, p) = if cfg.quick { (60, 12, 4) } else { (200, 15, 5) };
    let n = n_firms * n_years;
    let (x_mat, y, firms, years, _) = make_two_way_feglm_binary_data(n_firms, n_years, p, 602);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let glm_cfg = FeGlmConfig::new(GlmFamily::Binomial).with_link(GlmLink::Logit);
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fe_glm_logit_col_major",
        warmup,
        iters,
        || {
            let fit = FeGlmModel::fit(black_box(&y), black_box(x_col), &[&firms, &years], &glm_cfg)
                .map_err(|e| e.to_string())?;
            if !fit.converged
                || fit.coefficients.iter().any(|c| !c.is_finite())
                || fit.std_errors.iter().any(|&s| !s.is_finite() || s <= 0.0)
            {
                return Err("fe_glm_logit_col_major failed convergence/finiteness".to_owned());
            }
            Ok(Some(fit.deviance))
        },
    )
}

fn bench_fe_glm_logit_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years, p) = if cfg.quick { (60, 12, 4) } else { (200, 15, 5) };
    let n = n_firms * n_years;
    let (x_mat, y, firms, years, _) = make_two_way_feglm_binary_data(n_firms, n_years, p, 602);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let glm_cfg = FeGlmConfig::new(GlmFamily::Binomial).with_link(GlmLink::Logit);
    let ref_fit = FeGlmModel::fit(&y, x_mat.as_ref(), &[&firms, &years], &glm_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fe_glm_logit_row_major",
        warmup,
        iters,
        || {
            let fit = FeGlmModel::fit(black_box(&y), black_box(x_row), &[&firms, &years], &glm_cfg)
                .map_err(|e| e.to_string())?;
            let layout_diff = fit
                .coefficients
                .iter()
                .zip(ref_fit.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .chain(
                    fit.std_errors
                        .iter()
                        .zip(ref_fit.std_errors.iter())
                        .map(|(&a, &b)| (a - b).abs()),
                )
                .fold(0.0_f64, f64::max);
            if !layout_diff.is_finite() || layout_diff > 1e-10 {
                return Err(format!(
                    "fe_glm_logit_row_major layout parity failed: diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

fn bench_fe_negbin_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years, p) = if cfg.quick { (50, 10, 3) } else { (160, 12, 4) };
    let n = n_firms * n_years;
    let (x_mat, y, firms, years, _) = make_two_way_feglm_count_data(n_firms, n_years, p, 603, true);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let glm_cfg = FeGlmConfig::default();
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fe_negbin_col_major",
        warmup,
        iters,
        || {
            let fit =
                FeNegBinModel::fit(black_box(&y), black_box(x_col), &[&firms, &years], &glm_cfg)
                    .map_err(|e| e.to_string())?;
            if !fit.glm.converged
                || fit.glm.coefficients.iter().any(|c| !c.is_finite())
                || fit
                    .glm
                    .std_errors
                    .iter()
                    .any(|&s| !s.is_finite() || s <= 0.0)
            {
                return Err("fe_negbin_col_major failed convergence/finiteness".to_owned());
            }
            Ok(Some(fit.alpha))
        },
    )
}

fn bench_fe_negbin_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years, p) = if cfg.quick { (50, 10, 3) } else { (160, 12, 4) };
    let n = n_firms * n_years;
    let (x_mat, y, firms, years, _) = make_two_way_feglm_count_data(n_firms, n_years, p, 603, true);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let glm_cfg = FeGlmConfig::default();
    let ref_fit = FeNegBinModel::fit(&y, x_mat.as_ref(), &[&firms, &years], &glm_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fe_negbin_row_major",
        warmup,
        iters,
        || {
            let fit =
                FeNegBinModel::fit(black_box(&y), black_box(x_row), &[&firms, &years], &glm_cfg)
                    .map_err(|e| e.to_string())?;
            let layout_diff = fit
                .glm
                .coefficients
                .iter()
                .zip(ref_fit.glm.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .chain(
                    fit.glm
                        .std_errors
                        .iter()
                        .zip(ref_fit.glm.std_errors.iter())
                        .map(|(&a, &b)| (a - b).abs()),
                )
                .chain(std::iter::once((fit.alpha - ref_fit.alpha).abs()))
                .fold(0.0_f64, f64::max);
            if !layout_diff.is_finite() || layout_diff > 1e-10 {
                return Err(format!(
                    "fe_negbin_row_major layout parity failed: diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

fn bench_ritest_feols(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years, p, n_reps) = if cfg.quick {
        (60, 10, 4, 99)
    } else {
        (160, 12, 5, 299)
    };
    let (x, y, firms, years, _) = make_two_way_hdfe_data(n_firms, n_years, p, 701);
    let ri_cfg = RiTestConfig {
        target_col: 0,
        n_reps,
        seed: 42,
        scheme: RiPermutationScheme::Unrestricted,
        stat_kind: RiStatKind::TStat,
        vcov: PanelVcovSpec::HC1,
        ..RiTestConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "ritest_feols_2way",
        warmup,
        iters,
        || {
            let res = ritest_feols(
                black_box(&y),
                black_box(x.as_ref()),
                &[&firms, &years],
                &ri_cfg,
            )
            .map_err(|e| e.to_string())?;
            if !res.p_value.is_finite() || res.n_reps_valid == 0 {
                return Err("ritest_feols returned invalid result".to_owned());
            }
            Ok(Some(res.p_value))
        },
    )
}

fn bench_ritest_ols(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_reps) = if cfg.quick {
        (600, 4, 99)
    } else {
        (2_000, 6, 299)
    };
    let mut rng = SoRng::seed(702);
    let mut x = Mat::<f64>::zeros(n, p);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        x[(i, 0)] = 1.0;
        let d = rng.standard_normal();
        x[(i, 1)] = d;
        let mut lin = 1.0 + 0.5 * d;
        for j in 2..p {
            let v = rng.standard_normal();
            x[(i, j)] = v;
            lin += 0.3 * v;
        }
        y.push(lin + rng.standard_normal());
    }
    let ri_cfg = RiTestConfig {
        target_col: 1,
        n_reps,
        seed: 42,
        scheme: RiPermutationScheme::Unrestricted,
        stat_kind: RiStatKind::TStat,
        vcov: PanelVcovSpec::HC1,
        ..RiTestConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "ritest_ols_tstat",
        warmup,
        iters,
        || {
            let res = ritest_ols(black_box(&y), black_box(x.as_ref()), &ri_cfg)
                .map_err(|e| e.to_string())?;
            if !res.p_value.is_finite() || res.n_reps_valid == 0 {
                return Err("ritest_ols returned invalid result".to_owned());
            }
            Ok(Some(res.p_value))
        },
    )
}

fn bench_feols_multi_stepwise(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years) = if cfg.quick { (80, 10) } else { (250, 12) };
    let (x, y1, firms, years, _) = make_two_way_hdfe_data(n_firms, n_years, 3, 703);
    let n = y1.len();
    let mut rng = SoRng::seed(704);
    let y2: Vec<f64> = (0..n)
        .map(|i| 0.5 * y1[i] - 0.8 * x[(i, 1)] + 0.4 * rng.standard_normal())
        .collect();
    let x1: Vec<f64> = (0..n).map(|i| x[(i, 0)]).collect();
    let x2: Vec<f64> = (0..n).map(|i| x[(i, 1)]).collect();
    let x3: Vec<f64> = (0..n).map(|i| x[(i, 2)]).collect();
    let f_col: Vec<i64> = firms.iter().map(|&f| f as i64).collect();
    let t_col: Vec<i64> = years.iter().map(|&t| t as i64).collect();

    let table = Table::from_columns([
        ("y1", OwnedColumn::F64(y1)),
        ("y2", OwnedColumn::F64(y2)),
        ("x1", OwnedColumn::F64(x1)),
        ("x2", OwnedColumn::F64(x2)),
        ("x3", OwnedColumn::F64(x3)),
        ("firm", OwnedColumn::I64(f_col)),
        ("year", OwnedColumn::I64(t_col)),
    ])
    .map_err(|e| e.to_string())?;
    let view = table.as_view();
    let fe_cfg = FeOlsConfig::default();
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "feols_multi_stepwise",
        warmup,
        iters,
        || {
            let res = feols_multi(
                black_box("y1 + y2 ~ x1 + sw0(x2, x3) | csw0(firm, year)"),
                &view,
                &fe_cfg,
                &MultiSplitMode::None,
            )
            .map_err(|e| e.to_string())?;
            if res.len() != 18 {
                return Err(format!("feols_multi expected 18 models, got {}", res.len()));
            }
            Ok(Some(res.fits[17].within_r2))
        },
    )
}

fn bench_feglm_multi_stepwise(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years) = if cfg.quick { (30, 8) } else { (80, 10) };
    let (x, y_cnt, firms, years, _) = make_two_way_feglm_count_data(n_firms, n_years, 2, 705, true);
    let n = y_cnt.len();
    let x1: Vec<f64> = (0..n).map(|i| x[(i, 0)]).collect();
    let x2: Vec<f64> = (0..n).map(|i| x[(i, 1)]).collect();
    let y_bin: Vec<f64> = y_cnt
        .iter()
        .map(|&v| if v > 0.0 { 1.0 } else { 0.0 })
        .collect();
    let f_col: Vec<i64> = firms.iter().map(|&f| f as i64).collect();
    let t_col: Vec<i64> = years.iter().map(|&t| t as i64).collect();

    let table = Table::from_columns([
        ("y_cnt", OwnedColumn::F64(y_cnt)),
        ("y_bin", OwnedColumn::F64(y_bin)),
        ("x1", OwnedColumn::F64(x1)),
        ("x2", OwnedColumn::F64(x2)),
        ("firm", OwnedColumn::I64(f_col)),
        ("year", OwnedColumn::I64(t_col)),
    ])
    .map_err(|e| e.to_string())?;
    let view = table.as_view();
    let pois_cfg = FeGlmConfig::default();
    let bin_cfg = FeGlmConfig::new(GlmFamily::Binomial).with_link(GlmLink::Logit);
    let (warmup, iters) = if cfg.quick { (1, 2) } else { (1, 3) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "feglm_fepois_fenegbin_multi",
        warmup,
        iters,
        || {
            let p_res = fepois_multi(
                black_box("y_cnt ~ x1 + sw0(x2) | firm + year"),
                &view,
                &pois_cfg,
                &MultiSplitMode::None,
            )
            .map_err(|e| e.to_string())?;
            let g_res = feglm_multi(
                black_box("y_bin ~ x1 + sw0(x2) | firm"),
                &view,
                &bin_cfg,
                &MultiSplitMode::None,
            )
            .map_err(|e| e.to_string())?;
            let nb_res = fenegbin_multi(
                black_box("y_cnt ~ x1 | firm"),
                &view,
                &pois_cfg,
                &MultiSplitMode::None,
            )
            .map_err(|e| e.to_string())?;
            if p_res.len() != 2 || g_res.len() != 2 || nb_res.len() != 1 {
                return Err("feglm/fepois/fenegbin_multi unexpected model count".to_owned());
            }
            Ok(Some(
                p_res.fits[1].deviance + g_res.fits[1].deviance + nb_res.fits[0].alpha,
            ))
        },
    )
}

fn make_nonlinear_gmm_data(n: usize, seed: u64) -> (Mat<f64>, [f64; 2]) {
    let mut rng = SoRng::seed(seed);
    let true_theta = [0.4_f64, 0.65];
    let mut data = Mat::<f64>::zeros(n, 5);
    for i in 0..n {
        let z1 = rng.standard_normal();
        let z2 = rng.standard_normal();
        let z3 = rng.standard_normal();
        let eps = 0.4 * rng.standard_normal();
        let x = 0.6 * z1 - 0.5 * z2 + 0.4 * z3 + 0.4 * eps + 0.5 * rng.standard_normal();
        let y = (true_theta[0] + true_theta[1] * x).exp() + eps;
        data[(i, 0)] = y;
        data[(i, 1)] = x;
        data[(i, 2)] = z1;
        data[(i, 3)] = z2;
        data[(i, 4)] = z3;
    }
    (data, true_theta)
}

fn bench_nonlinear_gmm_twostep_col_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 400 } else { 1_500 };
    let (data_mat, true_theta) = make_nonlinear_gmm_data(n, 801);
    let col_buf = mat_to_col_major(data_mat.as_ref());
    let data_col = mat_ref_col_major(&col_buf, n, 5).map_err(|e| e.to_string())?;
    let moments = AdGmmMoments::new(4, |row: &[f64], th: &[Dual], out: &mut [Dual]| {
        let resid = Dual::constant(row[0]) - (th[0] + th[1] * Dual::constant(row[1])).exp();
        out[0] = resid;
        out[1] = resid * row[2];
        out[2] = resid * row[3];
        out[3] = resid * row[4];
    });
    let gmm_cfg = NonlinearGmmConfig {
        weighting: GmmWeighting::TwoStep,
        ..NonlinearGmmConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "nonlinear_gmm_twostep_col_major",
        warmup,
        iters,
        || {
            let fit =
                NonlinearGmmModel::fit(black_box(data_col), &moments, &[0.1, 0.2], &gmm_cfg, None)
                    .map_err(|e| e.to_string())?;
            let err = (fit.params[0] - true_theta[0])
                .abs()
                .max((fit.params[1] - true_theta[1]).abs());
            if !fit.converged || !err.is_finite() || err > 0.25 {
                return Err(format!(
                    "nonlinear_gmm_twostep_col_major accuracy failed: err={err:.3e}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_nonlinear_gmm_twostep_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 400 } else { 1_500 };
    let (data_mat, _) = make_nonlinear_gmm_data(n, 801);
    let row_buf = mat_to_row_major(data_mat.as_ref());
    let data_row = mat_ref_row_major(&row_buf, n, 5).map_err(|e| e.to_string())?;
    let moments = AdGmmMoments::new(4, |row: &[f64], th: &[Dual], out: &mut [Dual]| {
        let resid = Dual::constant(row[0]) - (th[0] + th[1] * Dual::constant(row[1])).exp();
        out[0] = resid;
        out[1] = resid * row[2];
        out[2] = resid * row[3];
        out[3] = resid * row[4];
    });
    let gmm_cfg = NonlinearGmmConfig {
        weighting: GmmWeighting::TwoStep,
        ..NonlinearGmmConfig::default()
    };
    let ref_fit = NonlinearGmmModel::fit(data_mat.as_ref(), &moments, &[0.1, 0.2], &gmm_cfg, None)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "nonlinear_gmm_twostep_row_major",
        warmup,
        iters,
        || {
            let fit =
                NonlinearGmmModel::fit(black_box(data_row), &moments, &[0.1, 0.2], &gmm_cfg, None)
                    .map_err(|e| e.to_string())?;
            let diff = fit
                .params
                .iter()
                .zip(ref_fit.params.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!(
                    "nonlinear_gmm_twostep_row_major parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_nonlinear_gmm_cue_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 300 } else { 1_000 };
    let (data_mat, true_theta) = make_nonlinear_gmm_data(n, 802);
    let col_buf = mat_to_col_major(data_mat.as_ref());
    let data_col = mat_ref_col_major(&col_buf, n, 5).map_err(|e| e.to_string())?;
    let moments = AdGmmMoments::new(4, |row: &[f64], th: &[Dual], out: &mut [Dual]| {
        let resid = Dual::constant(row[0]) - (th[0] + th[1] * Dual::constant(row[1])).exp();
        out[0] = resid;
        out[1] = resid * row[2];
        out[2] = resid * row[3];
        out[3] = resid * row[4];
    });
    let gmm_cfg = NonlinearGmmConfig {
        weighting: GmmWeighting::Cue,
        ..NonlinearGmmConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "nonlinear_gmm_cue_col_major",
        warmup,
        iters,
        || {
            let fit =
                NonlinearGmmModel::fit(black_box(data_col), &moments, &[0.1, 0.2], &gmm_cfg, None)
                    .map_err(|e| e.to_string())?;
            let err = (fit.params[0] - true_theta[0])
                .abs()
                .max((fit.params[1] - true_theta[1]).abs());
            if !fit.converged || !err.is_finite() || err > 0.25 {
                return Err(format!(
                    "nonlinear_gmm_cue_col_major accuracy failed: err={err:.3e}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_nonlinear_gmm_cue_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 300 } else { 1_000 };
    let (data_mat, _) = make_nonlinear_gmm_data(n, 802);
    let row_buf = mat_to_row_major(data_mat.as_ref());
    let data_row = mat_ref_row_major(&row_buf, n, 5).map_err(|e| e.to_string())?;
    let moments = AdGmmMoments::new(4, |row: &[f64], th: &[Dual], out: &mut [Dual]| {
        let resid = Dual::constant(row[0]) - (th[0] + th[1] * Dual::constant(row[1])).exp();
        out[0] = resid;
        out[1] = resid * row[2];
        out[2] = resid * row[3];
        out[3] = resid * row[4];
    });
    let gmm_cfg = NonlinearGmmConfig {
        weighting: GmmWeighting::Cue,
        ..NonlinearGmmConfig::default()
    };
    let ref_fit = NonlinearGmmModel::fit(data_mat.as_ref(), &moments, &[0.1, 0.2], &gmm_cfg, None)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "nonlinear_gmm_cue_row_major",
        warmup,
        iters,
        || {
            let fit =
                NonlinearGmmModel::fit(black_box(data_row), &moments, &[0.1, 0.2], &gmm_cfg, None)
                    .map_err(|e| e.to_string())?;
            let diff = fit
                .params
                .iter()
                .zip(ref_fit.params.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!(
                    "nonlinear_gmm_cue_row_major parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_emp_lik_mean_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, q) = if cfg.quick { (500, 4) } else { (2_000, 6) };
    let mut rng = SoRng::seed(803);
    let x_mat = Mat::from_fn(n, q, |_, _| rng.standard_normal());
    let col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&col_buf, n, q).map_err(|e| e.to_string())?;
    let mu0 = vec![0.05_f64; q];
    let el_cfg = ElConfig {
        bartlett: true,
        ..ElConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "empirical_likelihood_mean_col_major",
        warmup,
        iters,
        || {
            let res = empirical_likelihood_mean(black_box(x_col), &mu0, &el_cfg)
                .map_err(|e| e.to_string())?;
            if !res.in_convex_hull || !res.neg_two_log_r.is_finite() || res.moment_residual > 1e-8 {
                return Err("empirical_likelihood_mean_col_major failed".to_owned());
            }
            Ok(Some(res.neg_two_log_r))
        },
    )
}

fn bench_emp_lik_mean_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, q) = if cfg.quick { (500, 4) } else { (2_000, 6) };
    let mut rng = SoRng::seed(803);
    let x_mat = Mat::from_fn(n, q, |_, _| rng.standard_normal());
    let row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&row_buf, n, q).map_err(|e| e.to_string())?;
    let mu0 = vec![0.05_f64; q];
    let el_cfg = ElConfig {
        bartlett: true,
        ..ElConfig::default()
    };
    let ref_res =
        empirical_likelihood_mean(x_mat.as_ref(), &mu0, &el_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "empirical_likelihood_mean_row_major",
        warmup,
        iters,
        || {
            let res = empirical_likelihood_mean(black_box(x_row), &mu0, &el_cfg)
                .map_err(|e| e.to_string())?;
            let diff = (res.neg_two_log_r - ref_res.neg_two_log_r).abs();
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!(
                    "empirical_likelihood_mean_row_major parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_emp_lik_ee_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, q) = if cfg.quick { (500, 4) } else { (2_000, 6) };
    let mut rng = SoRng::seed(804);
    let g_mat = Mat::from_fn(n, q, |_, _| rng.standard_normal() - 0.03);
    let col_buf = mat_to_col_major(g_mat.as_ref());
    let g_col = mat_ref_col_major(&col_buf, n, q).map_err(|e| e.to_string())?;
    let el_cfg = ElConfig::default();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "empirical_likelihood_ee_col_major",
        warmup,
        iters,
        || {
            let res = empirical_likelihood_estimating_eq(black_box(g_col), &el_cfg)
                .map_err(|e| e.to_string())?;
            if !res.in_convex_hull || !res.neg_two_log_r.is_finite() {
                return Err("empirical_likelihood_ee_col_major failed".to_owned());
            }
            Ok(Some(res.neg_two_log_r))
        },
    )
}

fn bench_emp_lik_ee_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, q) = if cfg.quick { (500, 4) } else { (2_000, 6) };
    let mut rng = SoRng::seed(804);
    let g_mat = Mat::from_fn(n, q, |_, _| rng.standard_normal() - 0.03);
    let row_buf = mat_to_row_major(g_mat.as_ref());
    let g_row = mat_ref_row_major(&row_buf, n, q).map_err(|e| e.to_string())?;
    let el_cfg = ElConfig::default();
    let ref_res =
        empirical_likelihood_estimating_eq(g_mat.as_ref(), &el_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "empirical_likelihood_ee_row_major",
        warmup,
        iters,
        || {
            let res = empirical_likelihood_estimating_eq(black_box(g_row), &el_cfg)
                .map_err(|e| e.to_string())?;
            let diff = (res.neg_two_log_r - ref_res.neg_two_log_r).abs();
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!(
                    "empirical_likelihood_ee_row_major parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_el_mean_ci_1d(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 400 } else { 2_000 };
    let mut rng = SoRng::seed(805);
    let x: Vec<f64> = (0..n).map(|_| 1.5 + 0.8 * rng.standard_normal()).collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "el_mean_ci_1d",
        warmup,
        iters,
        || {
            let ci = el_mean_ci(black_box(&x), 0.05, true).map_err(|e| e.to_string())?;
            if !ci.lower.is_finite() || !ci.upper.is_finite() || ci.lower >= ci.upper {
                return Err("el_mean_ci_1d produced invalid interval".to_owned());
            }
            Ok(Some(ci.width()))
        },
    )
}

fn bench_emp_lik_mean_1d(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 500 } else { 2_000 };
    let mut rng = SoRng::seed(806);
    let x: Vec<f64> = (0..n).map(|_| 1.5 + 0.8 * rng.standard_normal()).collect();
    let el_cfg = ElConfig {
        bartlett: true,
        ..ElConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "empirical_likelihood_mean_1d",
        warmup,
        iters,
        || {
            let res = empirical_likelihood_mean_1d(black_box(&x), 1.55, &el_cfg)
                .map_err(|e| e.to_string())?;
            if !res.in_convex_hull || !res.neg_two_log_r.is_finite() {
                return Err("empirical_likelihood_mean_1d failed".to_owned());
            }
            Ok(Some(res.neg_two_log_r))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 29] = [
        bench_fe_ols_two_way_hdfe,
        bench_fe_ols_col_major,
        bench_fe_ols_row_major,
        bench_fe_ols_weighted_col_major,
        bench_fe_ols_weighted_row_major,
        bench_fe_ols_prepared_multi_outcome,
        bench_fe_poisson_col_major,
        bench_fe_poisson_row_major,
        bench_fe_glm_logit_col_major,
        bench_fe_glm_logit_row_major,
        bench_fe_negbin_col_major,
        bench_fe_negbin_row_major,
        bench_ritest_feols,
        bench_ritest_ols,
        bench_feols_multi_stepwise,
        bench_feglm_multi_stepwise,
        bench_iv_2sls_clustered,
        bench_did_callaway_santanna,
        bench_rdd_sharp_cct,
        bench_nonlinear_gmm_twostep_col_major,
        bench_nonlinear_gmm_twostep_row_major,
        bench_nonlinear_gmm_cue_col_major,
        bench_nonlinear_gmm_cue_row_major,
        bench_emp_lik_mean_col_major,
        bench_emp_lik_mean_row_major,
        bench_emp_lik_ee_col_major,
        bench_emp_lik_ee_row_major,
        bench_emp_lik_mean_1d,
        bench_el_mean_ci_1d,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
