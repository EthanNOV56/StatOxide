use std::hint::black_box;

use so_core::{MissingPolicy, SoRng, VcovKind, Weights};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_optim::CoordinateDescentConfig;
use so_reg::{
    ElasticNetModel, GlmConfig, GlmFamily, GlmLink, GlmModel, LmmConfig, LmmModel, OlsModel,
    QuantRegConfig, QuantRegModel, RidgeModel, VcovRequest, WlsModel,
};
use so_special::expit;

use crate::harness::{BenchCaseResult, RunConfig, run_case};

const CRATE_NAME: &str = "so-reg";
const BENCH_NAME: &str = "reg_hot";

fn sample_poisson(rng: &mut SoRng, lambda: f64) -> f64 {
    let limit = (-lambda).exp();
    let mut k = 0_u32;
    let mut p = 1.0_f64;
    loop {
        k += 1;
        p *= rng.next_f64_open01();
        if p <= limit {
            return f64::from(k - 1);
        }
    }
}

fn mat_to_col_major(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

fn make_ols_data(n: usize, p: usize, seed: u64) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta_true: Vec<f64> = (0..p)
        .map(|j| {
            if j == 0 {
                1.5
            } else {
                0.4 * if j.is_multiple_of(2) { 1.0 } else { -1.0 }
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            mu + 0.8 * rng.standard_normal()
        })
        .collect();
    (x, y, beta_true)
}

fn bench_ols_fit_hc3(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 12) } else { (10_000, 24) };
    let (x, y, beta_true) = make_ols_data(n, p, 101);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "ols_fit_hc3",
        warmup,
        iters,
        || {
            let fit = OlsModel::fit(black_box(x.as_ref()), black_box(&y), None)
                .map_err(|e| e.to_string())?;
            let req = VcovRequest::new(VcovKind::HC3, fit.df_resid).with_hat_diag(&fit.hat_diag);
            let fit_hc3 = fit.with_vcov(x.as_ref(), &req).map_err(|e| e.to_string())?;

            // Check exact normal-equation orthogonality ||X^T e||_inf / n.
            let mut max_orth = 0.0_f64;
            for j in 0..p {
                let dot_je: f64 = (0..n).map(|i| x[(i, j)] * fit_hc3.residuals[i]).sum();
                max_orth = max_orth.max(dot_je.abs() / (n as f64));
            }
            let coef_err = fit_hc3
                .coefficients
                .iter()
                .zip(beta_true.iter())
                .map(|(&b, &bt)| (b - bt).abs())
                .fold(0.0_f64, f64::max);
            if !max_orth.is_finite()
                || max_orth > 1e-10
                || coef_err > 0.25
                || fit_hc3
                    .std_errors
                    .iter()
                    .any(|&s| !s.is_finite() || s <= 0.0)
            {
                return Err(format!(
                    "ols_fit_hc3 accuracy failed: orth={max_orth:.3e}, coef_err={coef_err:.3e}"
                ));
            }
            Ok(Some(max_orth))
        },
    )
}

fn bench_ols_fit_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 12) } else { (10_000, 24) };
    let (x_mat, y, beta_true) = make_ols_data(n, p, 101);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "ols_fit_col_major",
        warmup,
        iters,
        || {
            let fit =
                OlsModel::fit(black_box(x_col), black_box(&y), None).map_err(|e| e.to_string())?;
            let mut max_orth = 0.0_f64;
            for j in 0..p {
                let dot_je: f64 = (0..n).map(|i| x_col[(i, j)] * fit.residuals[i]).sum();
                max_orth = max_orth.max(dot_je.abs() / (n as f64));
            }
            let coef_err = fit
                .coefficients
                .iter()
                .zip(beta_true.iter())
                .map(|(&b, &bt)| (b - bt).abs())
                .fold(0.0_f64, f64::max);
            if !max_orth.is_finite()
                || max_orth > 1e-10
                || coef_err > 0.25
                || fit.std_errors.iter().any(|&s| !s.is_finite() || s <= 0.0)
            {
                return Err(format!(
                    "ols_fit_col_major accuracy failed: orth={max_orth:.3e}, coef_err={coef_err:.3e}"
                ));
            }
            Ok(Some(max_orth))
        },
    )
}

fn bench_ols_fit_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 12) } else { (10_000, 24) };
    let (x_mat, y, _) = make_ols_data(n, p, 101);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let ref_fit = OlsModel::fit(x_mat.as_ref(), &y, None).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "ols_fit_row_major",
        warmup,
        iters,
        || {
            let fit =
                OlsModel::fit(black_box(x_row), black_box(&y), None).map_err(|e| e.to_string())?;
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
                    "ols_fit_row_major layout parity failed: diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

fn bench_glm_binomial_logit_irls(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 10) } else { (10_000, 16) };
    let mut rng = SoRng::seed(202);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta_true: Vec<f64> = (0..p)
        .map(|j| {
            if j == 0 {
                -0.2
            } else {
                0.35 * if j.is_multiple_of(2) { 1.0 } else { -1.0 }
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            if rng.next_f64() < expit(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let glm_cfg = GlmConfig::new(GlmFamily::Binomial).with_link(GlmLink::Logit);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "glm_binomial_logit_irls",
        warmup,
        iters,
        || {
            let fit = GlmModel::fit(black_box(x.as_ref()), black_box(&y), &glm_cfg, None)
                .map_err(|e| e.to_string())?;
            // Canonical logit MLE score condition: X^T (y - mu) = 0.
            let mut max_score = 0.0_f64;
            for j in 0..p {
                let s: f64 = (0..n).map(|i| x[(i, j)] * (y[i] - fit.mu[i])).sum();
                max_score = max_score.max(s.abs() / (n as f64));
            }
            if !fit.converged || !max_score.is_finite() || max_score > 1e-6 {
                return Err(format!(
                    "glm_binomial_logit_irls failed: converged={}, score={max_score:.3e}",
                    fit.converged
                ));
            }
            Ok(Some(max_score))
        },
    )
}

fn bench_glm_poisson_log_irls(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 10) } else { (10_000, 16) };
    let mut rng = SoRng::seed(303);
    let x = Mat::from_fn(n, p, |_, j| {
        if j == 0 {
            1.0
        } else {
            0.35 * rng.standard_normal()
        }
    });
    let beta_true: Vec<f64> = (0..p)
        .map(|j| {
            if j == 0 {
                0.8
            } else {
                0.25 * if j.is_multiple_of(2) { 1.0 } else { -1.0 }
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            sample_poisson(&mut rng, eta.clamp(-2.0, 2.2).exp())
        })
        .collect();
    let glm_cfg = GlmConfig::new(GlmFamily::Poisson).with_link(GlmLink::Log);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "glm_poisson_log_irls",
        warmup,
        iters,
        || {
            let fit = GlmModel::fit(black_box(x.as_ref()), black_box(&y), &glm_cfg, None)
                .map_err(|e| e.to_string())?;
            // Canonical Poisson log-link MLE score condition: X^T (y - mu) = 0.
            let mut max_score = 0.0_f64;
            for j in 0..p {
                let s: f64 = (0..n).map(|i| x[(i, j)] * (y[i] - fit.mu[i])).sum();
                max_score = max_score.max(s.abs() / (n as f64));
            }
            if !fit.converged || !max_score.is_finite() || max_score > 1e-6 {
                return Err(format!(
                    "glm_poisson_log_irls failed: converged={}, score={max_score:.3e}",
                    fit.converged
                ));
            }
            Ok(Some(max_score))
        },
    )
}

fn bench_lmm_reml_random_intercept(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_groups, per_group, p) = if cfg.quick { (50, 20, 4) } else { (100, 40, 6) };
    let n = n_groups * per_group;
    let mut rng = SoRng::seed(404);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let z = Mat::from_fn(n, 1, |_, _| 1.0);
    let groups: Vec<usize> = (0..n).map(|i| i / per_group).collect();
    let re: Vec<f64> = (0..n_groups).map(|_| 0.9 * rng.standard_normal()).collect();
    let beta_true: Vec<f64> = (0..p)
        .map(|j| if j == 0 { 2.0 } else { 0.6 * (j as f64) })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            mu + re[groups[i]] + 0.7 * rng.standard_normal()
        })
        .collect();
    let lmm_cfg = LmmConfig::default();
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "lmm_reml_random_intercept",
        warmup,
        iters,
        || {
            let fit = LmmModel::fit(
                black_box(x.as_ref()),
                black_box(&y),
                z.as_ref(),
                &groups,
                &lmm_cfg,
                None,
            )
            .map_err(|e| e.to_string())?;
            let slope_err = fit
                .beta
                .iter()
                .skip(1)
                .zip(beta_true.iter().skip(1))
                .map(|(&b, &bt)| (b - bt).abs())
                .fold(0.0_f64, f64::max);
            if !fit.sigma2.is_finite()
                || fit.sigma2 <= 0.0
                || !slope_err.is_finite()
                || slope_err > 0.3
            {
                return Err(format!(
                    "lmm_reml_random_intercept failed: sigma2={}, slope_err={slope_err:.3e}",
                    fit.sigma2
                ));
            }
            Ok(Some(slope_err))
        },
    )
}

fn bench_ridge_and_elastic_net(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_000, 32) } else { (4_000, 64) };
    let mut rng = SoRng::seed(505);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let beta_true: Vec<f64> = (0..p)
        .map(|j| {
            if j < 6 {
                0.8 * if j.is_multiple_of(2) { 1.0 } else { -1.0 }
            } else {
                0.0
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            1.2 + mu + 0.6 * rng.standard_normal()
        })
        .collect();
    let lambda = 5.0_f64;
    let cd_cfg = CoordinateDescentConfig {
        alpha: 0.5,
        ..CoordinateDescentConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "ridge_and_elastic_net",
        warmup,
        iters,
        || {
            let ridge = RidgeModel::fit(black_box(x.as_ref()), black_box(&y), lambda, true)
                .map_err(|e| e.to_string())?;
            let enet = ElasticNetModel::fit(black_box(x.as_ref()), black_box(&y), 0.08, &cd_cfg)
                .map_err(|e| e.to_string())?;

            // Check Ridge first-order optimality: X_c^T (y_c - X_c beta) - lambda * beta = 0.
            let mut x_means = vec![0.0_f64; p];
            for (j, xm) in x_means.iter_mut().enumerate() {
                let s: f64 = (0..n).map(|i| x[(i, j)]).sum();
                *xm = s / (n as f64);
            }
            let mut max_kkt = 0.0_f64;
            for (j, &xm) in x_means.iter().enumerate() {
                let grad_j: f64 = (0..n)
                    .map(|i| (x[(i, j)] - xm) * ridge.residuals[i])
                    .sum::<f64>()
                    - lambda * ridge.coefficients[j];
                max_kkt = max_kkt.max(grad_j.abs() / (n as f64));
            }
            if !enet.converged
                || !enet.intercept.is_finite()
                || !max_kkt.is_finite()
                || max_kkt > 1e-8
            {
                return Err(format!(
                    "ridge_and_elastic_net failed: enet_conv={}, kkt={max_kkt:.3e}",
                    enet.converged
                ));
            }
            Ok(Some(max_kkt))
        },
    )
}

fn bench_quantreg_ipm_median(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (800, 6) } else { (2_500, 10) };
    let mut rng = SoRng::seed(606);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta_true: Vec<f64> = (0..p)
        .map(|j| {
            if j == 0 {
                1.0
            } else {
                0.5 * if j.is_multiple_of(2) { 1.0 } else { -1.0 }
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            mu + 0.7 * rng.standard_normal()
        })
        .collect();
    let qr_cfg = QuantRegConfig::default();
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "quantreg_ipm_median",
        warmup,
        iters,
        || {
            let fit = QuantRegModel::fit(black_box(x.as_ref()), black_box(&y), 0.5, &qr_cfg, None)
                .map_err(|e| e.to_string())?;
            let coef_err = fit
                .coefficients
                .iter()
                .zip(beta_true.iter())
                .map(|(&b, &bt)| (b - bt).abs())
                .fold(0.0_f64, f64::max);
            if !fit.converged || !fit.check_loss.is_finite() || coef_err > 0.35 {
                return Err(format!(
                    "quantreg_ipm_median failed: converged={}, coef_err={coef_err:.3e}",
                    fit.converged
                ));
            }
            Ok(Some(coef_err))
        },
    )
}

fn make_positive_weights(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = SoRng::seed(seed);
    (0..n).map(|_| 0.25 + 2.5 * rng.next_f64()).collect()
}

fn bench_wls_weighted_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 12) } else { (10_000, 24) };
    let (x_mat, y, beta_true) = make_ols_data(n, p, 109);
    let weights = Weights::Analytic(make_positive_weights(n, 110));
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "wls_weighted_col_major",
        warmup,
        iters,
        || {
            let fit = WlsModel::fit_weighted(
                black_box(x_col),
                black_box(&y),
                &weights,
                MissingPolicy::Raise,
                None,
                None,
            )
            .map_err(|e| e.to_string())?;
            let coef_err = fit
                .coefficients
                .iter()
                .zip(beta_true.iter())
                .map(|(&b, &bt)| (b - bt).abs())
                .fold(0.0_f64, f64::max);
            if !coef_err.is_finite()
                || coef_err > 0.3
                || fit.std_errors.iter().any(|&s| !s.is_finite() || s <= 0.0)
            {
                return Err(format!(
                    "wls_weighted_col_major accuracy failed: coef_err={coef_err:.3e}"
                ));
            }
            Ok(Some(coef_err))
        },
    )
}

fn bench_wls_weighted_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 12) } else { (10_000, 24) };
    let (x_mat, y, _) = make_ols_data(n, p, 109);
    let weights = Weights::Analytic(make_positive_weights(n, 110));
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let ref_fit = WlsModel::fit_weighted(
        x_mat.as_ref(),
        &y,
        &weights,
        MissingPolicy::Raise,
        None,
        None,
    )
    .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "wls_weighted_row_major",
        warmup,
        iters,
        || {
            let fit = WlsModel::fit_weighted(
                black_box(x_row),
                black_box(&y),
                &weights,
                MissingPolicy::Raise,
                None,
                None,
            )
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
                    "wls_weighted_row_major layout parity failed: diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

fn bench_glm_weighted_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 10) } else { (8_000, 16) };
    let mut rng = SoRng::seed(311);
    let x_mat = Mat::from_fn(n, p, |_, j| {
        if j == 0 {
            1.0
        } else {
            0.35 * rng.standard_normal()
        }
    });
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta = 0.5 + 0.25 * x_mat[(i, 1)] - 0.2 * x_mat[(i, 2)];
            let mu = eta.clamp(-2.0, 2.0).exp();
            mu * (0.6 + 0.8 * rng.next_f64())
        })
        .collect();
    let weights = Weights::Analytic(make_positive_weights(n, 312));
    let glm_cfg = GlmConfig::new(GlmFamily::Gamma)
        .with_link(GlmLink::Log)
        .with_weights(weights);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "glm_weighted_col_major",
        warmup,
        iters,
        || {
            let fit = GlmModel::fit(black_box(x_col), black_box(&y), &glm_cfg, None)
                .map_err(|e| e.to_string())?;
            if !fit.converged
                || !fit.deviance.is_finite()
                || fit.std_errors.iter().any(|&s| !s.is_finite() || s <= 0.0)
            {
                return Err(format!(
                    "glm_weighted_col_major failed: converged={}, dev={}",
                    fit.converged, fit.deviance
                ));
            }
            Ok(Some(fit.deviance / (n as f64)))
        },
    )
}

fn bench_glm_weighted_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 10) } else { (8_000, 16) };
    let mut rng = SoRng::seed(311);
    let x_mat = Mat::from_fn(n, p, |_, j| {
        if j == 0 {
            1.0
        } else {
            0.35 * rng.standard_normal()
        }
    });
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta = 0.5 + 0.25 * x_mat[(i, 1)] - 0.2 * x_mat[(i, 2)];
            let mu = eta.clamp(-2.0, 2.0).exp();
            mu * (0.6 + 0.8 * rng.next_f64())
        })
        .collect();
    let weights = Weights::Analytic(make_positive_weights(n, 312));
    let glm_cfg = GlmConfig::new(GlmFamily::Gamma)
        .with_link(GlmLink::Log)
        .with_weights(weights);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let ref_fit = GlmModel::fit(x_mat.as_ref(), &y, &glm_cfg, None).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "glm_weighted_row_major",
        warmup,
        iters,
        || {
            let fit = GlmModel::fit(black_box(x_row), black_box(&y), &glm_cfg, None)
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
            if !fit.converged || !layout_diff.is_finite() || layout_diff > 1e-10 {
                return Err(format!(
                    "glm_weighted_row_major layout parity failed: diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 12] = [
        bench_ols_fit_hc3,
        bench_ols_fit_col_major,
        bench_ols_fit_row_major,
        bench_wls_weighted_col_major,
        bench_wls_weighted_row_major,
        bench_glm_binomial_logit_irls,
        bench_glm_poisson_log_irls,
        bench_glm_weighted_col_major,
        bench_glm_weighted_row_major,
        bench_lmm_reml_random_intercept,
        bench_ridge_and_elastic_net,
        bench_quantreg_ipm_median,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
