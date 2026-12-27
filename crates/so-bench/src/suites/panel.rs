use std::hint::black_box;

use so_core::{SoRng, Weights};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_panel::{
    CallawaySantAnna, CallawaySantAnnaConfig, DidAggregation, FeOlsConfig, FeOlsModel, IvConfig,
    IvEstimator, IvModel, PanelVcovSpec, RddConfig, RddModel,
};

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

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 9] = [
        bench_fe_ols_two_way_hdfe,
        bench_fe_ols_col_major,
        bench_fe_ols_row_major,
        bench_fe_ols_weighted_col_major,
        bench_fe_ols_weighted_row_major,
        bench_fe_ols_prepared_multi_outcome,
        bench_iv_2sls_clustered,
        bench_did_callaway_santanna,
        bench_rdd_sharp_cct,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
