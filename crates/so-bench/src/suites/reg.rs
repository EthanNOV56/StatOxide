use std::f64::consts::PI;
use std::hint::black_box;

use so_autodiff::Dual;
use so_core::{ConfigBuilder, MissingPolicy, SoRng, VcovKind, Weights};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_optim::CoordinateDescentConfig;
use so_reg::{
    AdNlmeFunction, AdNlsFunction, BamConfig, BamModel, ElasticNetModel, FixedXKnockoffs,
    FosrConfig, Fpca, FpcaConfig, FunctionOnScalarReg, FunctionalPredictor, FusedLasso,
    FusedLassoConfig, GamModel, GamSmoothingMethod, GamSpec, GamlssConfig, GamlssFamily,
    GamlssModel, GamlssParamDesign, GlmConfig, GlmFamily, GlmLink, GlmModel, GlmmApprox,
    GlmmFamily, GlmmModel, GlmmRandomTerm, GlmmSpec, GroupLasso, GroupLassoConfig, KnockoffConfig,
    KnockoffFdrMode, KnockoffMethod, KnockoffStat, LmmConfig, LmmModel, McpRegression,
    MixedLogitConfig, MixedLogitModel, ModelXKnockoffs, NestedLogitConfig, NestedLogitModel,
    NlmeConfig, NlmeModel, NlsConfig, NlsModel, NonconvexConfig, OlsModel, PaceConfig,
    QuadratureRule, QuantRegConfig, QuantRegModel, RandomCoefDist, RandomCovStructure, RidgeModel,
    ScadRegression, ScalarOnFunctionReg, SelectiveInferenceConfig, SmoothBasis, SmoothTerm,
    SofrConfig, SparseCurve, SparseGroupLasso, SparseGroupLassoConfig, SrvfConfig, VcovRequest,
    WlsModel, flsa_1d, fraiman_muniz_depth, knockoff_threshold, modified_band_depth,
    quadrature_weights, register_landmark, register_srvf, selective_inference_lasso,
    selective_inference_polyhedral, solve_knockoff_s,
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

fn bench_gam_tp_reml_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 600 } else { 2_000 };
    let mut rng = SoRng::seed(701);
    let x_mat = Mat::from_fn(n, 2, |_, _| rng.next_f64() * 2.0 - 1.0);
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let x0 = x_mat[(i, 0)];
            let x1 = x_mat[(i, 1)];
            1.0 + (2.5 * x0).sin() + 0.8 * (x1 * x1 - 0.33) + 0.35 * rng.standard_normal()
        })
        .collect();
    let terms = vec![
        SmoothTerm::new("tp(x0)", SmoothBasis::thin_plate(12), vec![0]),
        SmoothTerm::new("tp(x1)", SmoothBasis::thin_plate(12), vec![1]),
    ];
    let spec = GamSpec::builder()
        .with_method(GamSmoothingMethod::Reml)
        .build()
        .map_err(|e| e.to_string())?;
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, 2).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, 2).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        Some(
            GamModel::fit_spec(
                None,
                Some(x_mat.as_ref()),
                &terms,
                &y,
                GlmFamily::Gaussian,
                None,
                None,
                &spec,
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "gam_tp_reml_row_major"
    } else {
        "gam_tp_reml"
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (2, 7) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let fit = GamModel::fit_spec(
            None,
            Some(black_box(x_ref)),
            &terms,
            black_box(&y),
            GlmFamily::Gaussian,
            None,
            None,
            &spec,
        )
        .map_err(|e| e.to_string())?;
        if !fit.converged || !fit.edf_total.is_finite() {
            return Err(format!("{name} failed to converge"));
        }
        if let Some(ref rf) = ref_fit {
            let diff = fit
                .fitted
                .iter()
                .zip(rf.fitted.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(fit.deviance / (n as f64)))
    })
}

fn bench_bam_discrete_n100k_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 10_000 } else { 100_000 };
    let mut rng = SoRng::seed(702);
    let x_mat = Mat::from_fn(n, 2, |_, _| rng.next_f64() * 2.0 - 1.0);
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let x0 = x_mat[(i, 0)];
            let x1 = x_mat[(i, 1)];
            0.5 + (2.0 * x0).sin() + 0.6 * (3.0 * x1).cos() + 0.5 * rng.standard_normal()
        })
        .collect();
    let terms = vec![
        SmoothTerm::new("ps(x0)", SmoothBasis::p_spline(12, 3, 2), vec![0]),
        SmoothTerm::new("ps(x1)", SmoothBasis::p_spline(12, 3, 2), vec![1]),
    ];
    let bam_cfg = BamConfig::builder()
        .with_method(GamSmoothingMethod::Reml)
        .with_discrete(true)
        .with_n_discrete_bins(500)
        .build()
        .map_err(|e| e.to_string())?;
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, 2).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, 2).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        Some(
            BamModel::fit_spec(
                None,
                Some(x_mat.as_ref()),
                &terms,
                &y,
                GlmFamily::Gaussian,
                None,
                None,
                &bam_cfg,
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "bam_discrete_n100k_row_major"
    } else {
        "bam_discrete_n100k"
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let fit = BamModel::fit_spec(
            None,
            Some(black_box(x_ref)),
            &terms,
            black_box(&y),
            GlmFamily::Gaussian,
            None,
            None,
            &bam_cfg,
        )
        .map_err(|e| e.to_string())?;
        if !fit.gam.converged || !fit.gam.edf_total.is_finite() {
            return Err(format!("{name} failed"));
        }
        if let Some(ref rf) = ref_fit {
            let diff = fit
                .gam
                .coefficients
                .iter()
                .zip(rf.gam.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(fit.gam.deviance / (n as f64)))
    })
}

fn bench_glmm_laplace_analytic_grad_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n_groups, per_g) = if cfg.quick { (40, 15) } else { (120, 25) };
    let n = n_groups * per_g;
    let mut rng = SoRng::seed(703);
    let x_mat = Mat::from_fn(
        n,
        3,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let z_mat = Mat::from_fn(n, 1, |_, _| 1.0);
    let groups: Vec<usize> = (0..n).map(|i| i / per_g).collect();
    let re: Vec<f64> = (0..n_groups).map(|_| 0.7 * rng.standard_normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta = -0.2 + 0.6 * x_mat[(i, 1)] - 0.4 * x_mat[(i, 2)] + re[groups[i]];
            if rng.next_f64() < expit(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let spec = GlmmSpec::builder()
        .with_family(GlmmFamily::Binomial)
        .with_approx(GlmmApprox::Laplace)
        .build()
        .map_err(|e| e.to_string())?;
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, 3).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, 3).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        let term = GlmmRandomTerm {
            z: z_mat.as_ref(),
            groups: &groups,
            cov_structure: RandomCovStructure::Unstructured,
            time_coords: None,
        };
        Some(
            GlmmModel::fit_spec(x_mat.as_ref(), &y, &[term], None, None, None, None, &spec)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "glmm_laplace_analytic_grad_row_major"
    } else {
        "glmm_laplace_analytic_grad"
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let term = GlmmRandomTerm {
            z: z_mat.as_ref(),
            groups: &groups,
            cov_structure: RandomCovStructure::Unstructured,
            time_coords: None,
        };
        let fit = GlmmModel::fit_spec(
            black_box(x_ref),
            black_box(&y),
            &[term],
            None,
            None,
            None,
            None,
            &spec,
        )
        .map_err(|e| e.to_string())?;
        if !fit.log_likelihood.is_finite() {
            return Err(format!("{name} produced non-finite log-likelihood"));
        }
        if let Some(ref rf) = ref_fit {
            let diff = fit
                .beta
                .iter()
                .zip(rf.beta.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-8 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(-fit.log_likelihood / (n as f64)))
    })
}

fn bench_glmm_ar1_zinb2_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n_groups, per_g) = if cfg.quick { (24, 12) } else { (60, 18) };
    let n = n_groups * per_g;
    let q = 3usize;
    let mut rng = SoRng::seed(704);
    let x_mat = Mat::from_fn(
        n,
        2,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let z_mat = Mat::from_fn(n, q, |i, j| if i % q == j { 1.0 } else { 0.0 });
    let zi_mat = Mat::from_fn(n, 1, |_, _| 1.0);
    let groups: Vec<usize> = (0..n).map(|i| i / per_g).collect();
    let mut b_ar = vec![vec![0.0_f64; q]; n_groups];
    for b_g in &mut b_ar {
        b_g[0] = 0.45 * rng.standard_normal();
        for t in 1..q {
            b_g[t] = 0.65 * b_g[t - 1] + 0.35 * rng.standard_normal();
        }
    }
    let y: Vec<f64> = (0..n)
        .map(|i| {
            if rng.next_f64() < 0.2 {
                0.0
            } else {
                let mu = (0.9 + 0.45 * x_mat[(i, 1)] + b_ar[groups[i]][i % q])
                    .clamp(-2.0, 2.5)
                    .exp();
                sample_poisson(&mut rng, mu)
            }
        })
        .collect();
    let spec = GlmmSpec::builder()
        .with_family(GlmmFamily::NegBin2)
        .with_approx(GlmmApprox::Laplace)
        .build()
        .map_err(|e| e.to_string())?;
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, 2).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, 2).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        let term = GlmmRandomTerm {
            z: z_mat.as_ref(),
            groups: &groups,
            cov_structure: RandomCovStructure::Ar1,
            time_coords: None,
        };
        Some(
            GlmmModel::fit_spec(
                x_mat.as_ref(),
                &y,
                &[term],
                None,
                None,
                Some(zi_mat.as_ref()),
                None,
                &spec,
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "glmm_ar1_zinb2_row_major"
    } else {
        "glmm_ar1_zinb2"
    };
    let (warmup, iters) = if cfg.quick { (1, 2) } else { (1, 4) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let term = GlmmRandomTerm {
            z: z_mat.as_ref(),
            groups: &groups,
            cov_structure: RandomCovStructure::Ar1,
            time_coords: None,
        };
        let fit = GlmmModel::fit_spec(
            black_box(x_ref),
            black_box(&y),
            &[term],
            None,
            None,
            Some(zi_mat.as_ref()),
            None,
            &spec,
        )
        .map_err(|e| e.to_string())?;
        if !fit.log_likelihood.is_finite() {
            return Err(format!("{name} produced non-finite log-likelihood"));
        }
        if let Some(ref rf) = ref_fit {
            let diff = fit
                .beta
                .iter()
                .zip(rf.beta.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-8 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(-fit.log_likelihood / (n as f64)))
    })
}

fn bench_gam_tp_reml(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_gam_tp_reml_layout(cfg, false)
}

fn bench_gam_tp_reml_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_gam_tp_reml_layout(cfg, true)
}

fn bench_bam_discrete_n100k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_bam_discrete_n100k_layout(cfg, false)
}

fn bench_bam_discrete_n100k_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_bam_discrete_n100k_layout(cfg, true)
}

fn bench_glmm_laplace_analytic_grad(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_glmm_laplace_analytic_grad_layout(cfg, false)
}

fn bench_glmm_laplace_analytic_grad_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    bench_glmm_laplace_analytic_grad_layout(cfg, true)
}

fn bench_glmm_ar1_zinb2(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_glmm_ar1_zinb2_layout(cfg, false)
}

fn bench_glmm_ar1_zinb2_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_glmm_ar1_zinb2_layout(cfg, true)
}

fn bench_group_lasso_gmd_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, g_cnt, g_sz) = if cfg.quick {
        (400, 10, 4)
    } else {
        (1_500, 16, 4)
    };
    let p = g_cnt * g_sz;
    let mut rng = SoRng::seed(4201);
    let x_mat = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let groups: Vec<Vec<usize>> = (0..g_cnt)
        .map(|g| (g * g_sz..(g + 1) * g_sz).collect())
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            0.8 + 1.4 * x_mat[(i, 0)] - 1.1 * x_mat[(i, 1)] + 0.9 * x_mat[(i, 2)]
                - 1.3 * x_mat[(i, 4)]
                + 0.6 * rng.standard_normal()
        })
        .collect();
    let gl_cfg = GroupLassoConfig::default();
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, p).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, p).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        Some(
            GroupLasso::fit(x_mat.as_ref(), &y, &groups, 0.15, &gl_cfg)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "group_lasso_gmd_row_major"
    } else {
        "group_lasso_gmd"
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let fit = GroupLasso::fit(black_box(x_ref), black_box(&y), &groups, 0.15, &gl_cfg)
            .map_err(|e| e.to_string())?;
        if !fit.converged || fit.max_kkt_violation > 1e-7 {
            return Err(format!(
                "{name} failed KKT: viol={:.3e}",
                fit.max_kkt_violation
            ));
        }
        if let Some(ref rf) = ref_fit {
            let diff = fit
                .coefficients
                .iter()
                .zip(rf.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(fit.max_kkt_violation))
    })
}

fn bench_sparse_group_lasso_fista_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, g_cnt, g_sz) = if cfg.quick {
        (350, 8, 4)
    } else {
        (1_200, 12, 4)
    };
    let p = g_cnt * g_sz;
    let mut rng = SoRng::seed(4202);
    let x_mat = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let groups: Vec<Vec<usize>> = (0..g_cnt)
        .map(|g| (g * g_sz..(g + 1) * g_sz).collect())
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 0.5 + 1.8 * x_mat[(i, 0)] - 1.5 * x_mat[(i, 1)] + 0.5 * rng.standard_normal())
        .collect();
    let sgl_cfg = SparseGroupLassoConfig::default();
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, p).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, p).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        Some(
            SparseGroupLasso::fit(x_mat.as_ref(), &y, &groups, 0.2, &sgl_cfg)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "sparse_group_lasso_fista_row_major"
    } else {
        "sparse_group_lasso_fista"
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let fit = SparseGroupLasso::fit(black_box(x_ref), black_box(&y), &groups, 0.2, &sgl_cfg)
            .map_err(|e| e.to_string())?;
        if !fit.converged || fit.max_kkt_violation > 1e-7 {
            return Err(format!(
                "{name} failed KKT: viol={:.3e}",
                fit.max_kkt_violation
            ));
        }
        if let Some(ref rf) = ref_fit {
            let diff = fit
                .coefficients
                .iter()
                .zip(rf.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(fit.max_kkt_violation))
    })
}

fn bench_fused_lasso_admm_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (200, 32) } else { (600, 64) };
    let mut rng = SoRng::seed(4203);
    let x_mat = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let s1: f64 = (0..8).map(|j| x_mat[(i, j)]).sum();
            0.4 + 0.6 * s1 + 0.5 * rng.standard_normal()
        })
        .collect();
    let fl_cfg = FusedLassoConfig {
        lambda_1: 0.05,
        lambda_2: 0.12,
        ..FusedLassoConfig::default()
    };
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, p).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, p).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        Some(FusedLasso::fit(x_mat.as_ref(), &y, &fl_cfg).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let name = if row_major {
        "fused_lasso_admm_row_major"
    } else {
        "fused_lasso_admm"
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let _tv = flsa_1d(black_box(&y), 0.1, 0.2).map_err(|e| e.to_string())?;
        let fit =
            FusedLasso::fit(black_box(x_ref), black_box(&y), &fl_cfg).map_err(|e| e.to_string())?;
        if !fit.converged || !fit.objective.is_finite() {
            return Err(format!("{name} failed to converge"));
        }
        if let Some(ref rf) = ref_fit {
            let diff = fit
                .coefficients
                .iter()
                .zip(rf.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(fit.primal_residual))
    })
}

fn bench_scad_mcp_path_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (300, 24) } else { (1_000, 48) };
    let mut rng = SoRng::seed(4204);
    let x_mat = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let y: Vec<f64> = (0..n)
        .map(|i| {
            1.0 + 2.5 * x_mat[(i, 0)] - 2.0 * x_mat[(i, 1)]
                + 1.5 * x_mat[(i, 2)]
                + 0.6 * rng.standard_normal()
        })
        .collect();
    let nc_cfg = NonconvexConfig::default();
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, p).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, p).map_err(|e| e.to_string())?
    };
    let ref_scad = if row_major {
        Some(
            ScadRegression::fit_path(x_mat.as_ref(), &y, None, 20, &nc_cfg)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "scad_mcp_path_row_major"
    } else {
        "scad_mcp_path"
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let scad = ScadRegression::fit_path(black_box(x_ref), black_box(&y), None, 20, &nc_cfg)
            .map_err(|e| e.to_string())?;
        let mcp = McpRegression::fit_path(black_box(x_ref), black_box(&y), None, 20, &nc_cfg)
            .map_err(|e| e.to_string())?;
        if scad.fits.is_empty() || mcp.fits.is_empty() {
            return Err(format!("{name} returned empty path"));
        }
        if let Some(ref rs) = ref_scad {
            let a = &scad.fits[scad.hbic_best_idx].coefficients;
            let b = &rs.fits[rs.hbic_best_idx].coefficients;
            let diff = a
                .iter()
                .zip(b.iter())
                .map(|(&u, &v)| (u - v).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(scad.fits[scad.hbic_best_idx].objective))
    })
}

fn bench_knockoffs_sdp_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (120, 14) } else { (240, 24) };
    let mut rng = SoRng::seed(4205);
    let x_mat = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let y: Vec<f64> = (0..n)
        .map(|i| {
            3.0 * x_mat[(i, 0)] - 2.8 * x_mat[(i, 1)]
                + 2.5 * x_mat[(i, 2)]
                + 0.6 * rng.standard_normal()
        })
        .collect();
    let k_cfg = KnockoffConfig {
        method: KnockoffMethod::Sdp,
        stat: KnockoffStat::LassoSignedMax,
        fdr: 0.2,
        seed: 42,
        ..KnockoffConfig::default()
    };
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, p).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, p).map_err(|e| e.to_string())?
    };
    let ref_res = if row_major {
        Some(FixedXKnockoffs::select(x_mat.as_ref(), &y, &k_cfg).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let name = if row_major {
        "knockoffs_sdp_row_major"
    } else {
        "knockoffs_sdp"
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let fx = FixedXKnockoffs::select(black_box(x_ref), black_box(&y), &k_cfg)
            .map_err(|e| e.to_string())?;
        let (_mx_xt, _mx_s) =
            ModelXKnockoffs::construct(black_box(x_ref), None, None, KnockoffMethod::Sdp, 100, 42)
                .map_err(|e| e.to_string())?;
        if let Some(ref rf) = ref_res {
            let diff = fx
                .w_stats
                .iter()
                .zip(rf.w_stats.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-8 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(fx.selected.len() as f64))
    })
}

fn bench_selective_inference_lasso_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (150, 20) } else { (400, 40) };
    let mut rng = SoRng::seed(4206);
    let x_mat = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let y: Vec<f64> = (0..n)
        .map(|i| {
            1.8 * x_mat[(i, 0)] - 1.5 * x_mat[(i, 1)] + 1.2 * x_mat[(i, 2)] + rng.standard_normal()
        })
        .collect();
    let si_cfg = SelectiveInferenceConfig::default();
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, p).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, p).map_err(|e| e.to_string())?
    };
    let ref_si = if row_major {
        Some(
            selective_inference_lasso(x_mat.as_ref(), &y, 0.3, 1.0, None, &si_cfg)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "selective_inference_lasso_row_major"
    } else {
        "selective_inference_lasso"
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let res =
            selective_inference_lasso(black_box(x_ref), black_box(&y), 0.3, 1.0, None, &si_cfg)
                .map_err(|e| e.to_string())?;
        if res.rows.is_empty() || res.rows.iter().any(|r| !r.p_value.is_finite()) {
            return Err(format!("{name} produced invalid selective inference rows"));
        }
        if let Some(ref rf) = ref_si {
            let diff = res
                .rows
                .iter()
                .zip(rf.rows.iter())
                .map(|(a, b)| (a.p_value - b.p_value).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(res.rows[0].p_value))
    })
}

fn bench_fpca_dense_and_pace_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, m) = if cfg.quick { (80, 41) } else { (240, 61) };
    let grid: Vec<f64> = (0..m).map(|k| (k as f64) / ((m - 1) as f64)).collect();
    let mut rng = SoRng::seed(4207);
    let mut x_mat = Mat::zeros(n, m);
    for i in 0..n {
        let s1 = 1.8 * rng.standard_normal();
        let s2 = 0.7 * rng.standard_normal();
        for j in 0..m {
            let t = grid[j];
            x_mat[(i, j)] = s1 * (2.0 * PI * t).sin() + s2 * (2.0 * PI * t).cos();
        }
    }
    let sparse_subjects: Vec<SparseCurve> = (0..40)
        .map(|_| {
            let s1 = 1.5 * rng.standard_normal();
            let times: Vec<f64> = (0..5).map(|_| rng.next_f64()).collect();
            let values: Vec<f64> = times
                .iter()
                .map(|&t| s1 * (2.0 * PI * t).sin() + 0.2 * rng.standard_normal())
                .collect();
            SparseCurve { times, values }
        })
        .collect();
    let fpca_cfg = FpcaConfig {
        n_components: Some(3),
        ..FpcaConfig::default()
    };
    let pace_cfg = PaceConfig {
        grid_size: 25,
        n_components: Some(2),
        ..PaceConfig::default()
    };
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, m).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, m).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        Some(Fpca::fit(x_mat.as_ref(), &grid, &fpca_cfg).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let name = if row_major {
        "fpca_dense_and_pace_row_major"
    } else {
        "fpca_dense_and_pace"
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let fit = Fpca::fit(black_box(x_ref), &grid, &fpca_cfg).map_err(|e| e.to_string())?;
        let pace =
            Fpca::fit_sparse(black_box(&sparse_subjects), &pace_cfg).map_err(|e| e.to_string())?;
        if !pace.noise_variance.is_finite() || fit.eigenvalues.is_empty() {
            return Err(format!("{name} failed"));
        }
        if let Some(ref rf) = ref_fit {
            let diff = fit
                .eigenvalues
                .iter()
                .zip(rf.eigenvalues.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(fit.eigenvalues[0]))
    })
}

fn bench_sofr_reml_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, m) = if cfg.quick { (120, 31) } else { (300, 51) };
    let grid: Vec<f64> = (0..m).map(|k| (k as f64) / ((m - 1) as f64)).collect();
    let w = quadrature_weights(&grid, QuadratureRule::Trapezoidal).map_err(|e| e.to_string())?;
    let mut rng = SoRng::seed(4208);
    let mut x_mat = Mat::zeros(n, m);
    for i in 0..n {
        let a0 = rng.standard_normal();
        let a_lin = rng.standard_normal();
        let a1 = rng.standard_normal();
        let a2 = rng.standard_normal();
        for j in 0..m {
            let t = grid[j];
            x_mat[(i, j)] =
                a0 + a_lin * (t - 0.5) + a1 * (2.0 * PI * t).sin() + a2 * (2.0 * PI * t).cos();
        }
    }
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let intg: f64 = (0..m)
                .map(|j| x_mat[(i, j)] * w[j] * (2.0 * PI * grid[j]).sin())
                .sum();
            1.0 + intg + 0.2 * rng.standard_normal()
        })
        .collect();
    let sofr_cfg = SofrConfig {
        n_sim_draws: 400,
        ..SofrConfig::default()
    };
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, m).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, m).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        Some(
            ScalarOnFunctionReg::fit(
                &y,
                None,
                &[FunctionalPredictor::new(x_mat.as_ref(), &grid)],
                &sofr_cfg,
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "sofr_reml_row_major"
    } else {
        "sofr_reml"
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (2, 7) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let fit = ScalarOnFunctionReg::fit(
            black_box(&y),
            None,
            &[FunctionalPredictor::new(black_box(x_ref), &grid)],
            &sofr_cfg,
        )
        .map_err(|e| e.to_string())?;
        if !fit.converged || !fit.edf_total.is_finite() {
            return Err(format!("{name} failed"));
        }
        if let Some(ref rf) = ref_fit {
            let diff = fit.functional_effects[0]
                .beta
                .iter()
                .zip(rf.functional_effects[0].beta.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(fit.edf_total))
    })
}

fn bench_fosr_gls_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, m) = if cfg.quick { (80, 25) } else { (200, 41) };
    let grid: Vec<f64> = (0..m).map(|k| (k as f64) / ((m - 1) as f64)).collect();
    let mut rng = SoRng::seed(4209);
    let x_mat = Mat::from_fn(
        n,
        2,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y_mat = Mat::from_fn(n, m, |i, j| {
        let t = grid[j];
        1.0 + x_mat[(i, 1)] * (2.0 * PI * t).sin() + 0.2 * rng.standard_normal()
    });
    let fosr_cfg = FosrConfig {
        n_basis: 10,
        n_sim_draws: 300,
        ..FosrConfig::default()
    };
    let y_buf = if row_major {
        mat_to_row_major(y_mat.as_ref())
    } else {
        mat_to_col_major(y_mat.as_ref())
    };
    let y_ref = if row_major {
        mat_ref_row_major(&y_buf, n, m).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&y_buf, n, m).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        Some(
            FunctionOnScalarReg::fit(y_mat.as_ref(), x_mat.as_ref(), &grid, &fosr_cfg)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "fosr_gls_row_major"
    } else {
        "fosr_gls"
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let fit = FunctionOnScalarReg::fit(
            black_box(y_ref),
            black_box(x_mat.as_ref()),
            &grid,
            &fosr_cfg,
        )
        .map_err(|e| e.to_string())?;
        if !fit.dispersion.is_finite() {
            return Err(format!("{name} failed"));
        }
        if let Some(ref rf) = ref_fit {
            let diff = fit.predictors[1]
                .beta
                .iter()
                .zip(rf.predictors[1].beta.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(fit.dispersion))
    })
}

fn bench_fda_depth_and_reg_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, m) = if cfg.quick { (20, 31) } else { (40, 41) };
    let grid: Vec<f64> = (0..m).map(|k| (k as f64) / ((m - 1) as f64)).collect();
    let peaks: Vec<f64> = (0..n)
        .map(|i| 0.35 + 0.3 * (i as f64) / ((n - 1) as f64))
        .collect();
    let c_mat = Mat::from_fn(n, m, |i, j| {
        let d = grid[j] - peaks[i];
        (-35.0 * d * d).exp()
    });
    let lm_mat = Mat::from_fn(n, 1, |i, _| peaks[i]);
    let srvf_cfg = SrvfConfig {
        max_karcher_iter: 2,
        dp_nbhd: 4,
        ..SrvfConfig::default()
    };
    let c_buf = if row_major {
        mat_to_row_major(c_mat.as_ref())
    } else {
        mat_to_col_major(c_mat.as_ref())
    };
    let c_ref = if row_major {
        mat_ref_row_major(&c_buf, n, m).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&c_buf, n, m).map_err(|e| e.to_string())?
    };
    let ref_mbd = if row_major {
        Some(modified_band_depth(c_mat.as_ref(), Some(&grid)).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let name = if row_major {
        "fda_depth_and_reg_row_major"
    } else {
        "fda_depth_and_reg"
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let mbd = modified_band_depth(black_box(c_ref), Some(&grid)).map_err(|e| e.to_string())?;
        let fmd = fraiman_muniz_depth(black_box(c_ref), Some(&grid)).map_err(|e| e.to_string())?;
        let lm = register_landmark(black_box(c_ref), &grid, lm_mat.as_ref())
            .map_err(|e| e.to_string())?;
        let srvf = register_srvf(black_box(c_ref), &grid, &srvf_cfg).map_err(|e| e.to_string())?;
        if fmd.len() != n || lm.template.len() != m || srvf.template.len() != m {
            return Err(format!("{name} invalid output dimensions"));
        }
        if let Some(ref rm) = ref_mbd {
            let diff = mbd
                .iter()
                .zip(rm.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-12 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(mbd[0]))
    })
}

fn bench_group_lasso_gmd(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_group_lasso_gmd_layout(cfg, false)
}

fn bench_group_lasso_gmd_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_group_lasso_gmd_layout(cfg, true)
}

fn bench_sparse_group_lasso_fista(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_sparse_group_lasso_fista_layout(cfg, false)
}

fn bench_sparse_group_lasso_fista_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    bench_sparse_group_lasso_fista_layout(cfg, true)
}

fn bench_fused_lasso_admm(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_fused_lasso_admm_layout(cfg, false)
}

fn bench_fused_lasso_admm_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_fused_lasso_admm_layout(cfg, true)
}

fn bench_scad_mcp_path(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_scad_mcp_path_layout(cfg, false)
}

fn bench_scad_mcp_path_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_scad_mcp_path_layout(cfg, true)
}

fn bench_knockoffs_sdp(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_knockoffs_sdp_layout(cfg, false)
}

fn bench_knockoffs_sdp_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_knockoffs_sdp_layout(cfg, true)
}

fn bench_selective_inference_lasso(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_selective_inference_lasso_layout(cfg, false)
}

fn bench_selective_inference_lasso_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    bench_selective_inference_lasso_layout(cfg, true)
}

fn bench_fpca_dense_and_pace(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_fpca_dense_and_pace_layout(cfg, false)
}

fn bench_fpca_dense_and_pace_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_fpca_dense_and_pace_layout(cfg, true)
}

fn bench_sofr_reml(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_sofr_reml_layout(cfg, false)
}

fn bench_sofr_reml_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_sofr_reml_layout(cfg, true)
}

fn bench_fosr_gls(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_fosr_gls_layout(cfg, false)
}

fn bench_fosr_gls_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_fosr_gls_layout(cfg, true)
}

fn bench_fda_depth_and_reg(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_fda_depth_and_reg_layout(cfg, false)
}

fn bench_fda_depth_and_reg_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_fda_depth_and_reg_layout(cfg, true)
}

fn bench_nls_michaelis_menten_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 200 } else { 800 };
    let mut rng = SoRng::seed(4210);
    let x_mat = Mat::from_fn(n, 1, |i, _| 0.2 + 20.0 * (i as f64) / ((n - 1) as f64));
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let xi = x_mat[(i, 0)];
            12.5 * xi / (3.2 + xi) + 0.25 * rng.standard_normal()
        })
        .collect();
    let func = AdNlsFunction::new(|xi: &[f64], th: &[Dual]| {
        let s = Dual::constant(xi[0]);
        (th[0] * s) / (th[1] + s)
    });
    let nls_cfg = NlsConfig::builder()
        .with_conv_tol(1e-8)
        .build()
        .map_err(|e| e.to_string())?;
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, 1).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, 1).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        Some(
            NlsModel::fit(x_mat.as_ref(), &y, &func, &[8.0, 1.5], &nls_cfg, None)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "nls_michaelis_menten_row_major"
    } else {
        "nls_michaelis_menten"
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let fit = NlsModel::fit(
            black_box(x_ref),
            black_box(&y),
            &func,
            &[8.0, 1.5],
            &nls_cfg,
            None,
        )
        .map_err(|e| e.to_string())?;
        if !fit.converged {
            return Err(format!("{name} failed to converge"));
        }
        if let Some(ref rf) = ref_fit {
            let diff = fit
                .params
                .iter()
                .zip(rf.params.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(fit.relative_offset))
    })
}

fn bench_nlme_asymptotic_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n_groups, per_g) = if cfg.quick { (12, 8) } else { (24, 10) };
    let n = n_groups * per_g;
    let mut rng = SoRng::seed(4211);
    let groups: Vec<usize> = (0..n).map(|i| i / per_g).collect();
    let re: Vec<f64> = (0..n_groups).map(|_| 1.2 * rng.standard_normal()).collect();
    let x_mat = Mat::from_fn(n, 1, |i, _| 0.4 + 0.5 * ((i % per_g) as f64));
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let t = x_mat[(i, 0)];
            (10.0 + re[groups[i]]) * (1.0 - (-0.65 * t).exp()) + 0.3 * rng.standard_normal()
        })
        .collect();
    let func = AdNlmeFunction::new(|xi: &[f64], beta: &[Dual], b: &[Dual]| {
        let t = Dual::constant(xi[0]);
        let one = Dual::constant(1.0);
        (beta[0] + b[0]) * (one - (-(beta[1] * t)).exp())
    });
    let nlme_cfg = NlmeConfig::builder().build().map_err(|e| e.to_string())?;
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, 1).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, 1).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        Some(
            NlmeModel::fit(
                x_mat.as_ref(),
                &y,
                &groups,
                &func,
                &[8.0, 0.4],
                1,
                &nlme_cfg,
                None,
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "nlme_asymptotic_row_major"
    } else {
        "nlme_asymptotic"
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let fit = NlmeModel::fit(
            black_box(x_ref),
            black_box(&y),
            &groups,
            &func,
            &[8.0, 0.4],
            1,
            &nlme_cfg,
            None,
        )
        .map_err(|e| e.to_string())?;
        if !fit.sigma2.is_finite() {
            return Err(format!("{name} failed"));
        }
        if let Some(ref rf) = ref_fit {
            let diff = fit
                .beta
                .iter()
                .zip(rf.beta.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-8 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(fit.sigma2))
    })
}

fn bench_gamlss_normal_rs_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 200 } else { 600 };
    let mut rng = SoRng::seed(4212);
    let x_mat = Mat::from_fn(n, 1, |i, _| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64));
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let xv = x_mat[(i, 0)];
            let mu = 1.0 + 1.5 * xv;
            let sd = (-0.4 + 0.5 * xv).exp();
            mu + sd * rng.standard_normal()
        })
        .collect();
    let g_cfg = GamlssConfig::builder(GamlssFamily::Normal)
        .build()
        .map_err(|e| e.to_string())?;
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n, 1).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n, 1).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        Some(
            GamlssModel::fit(
                &y,
                &[
                    GamlssParamDesign::parametric(x_mat.as_ref()),
                    GamlssParamDesign::parametric(x_mat.as_ref()),
                ],
                &g_cfg,
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "gamlss_normal_rs_row_major"
    } else {
        "gamlss_normal_rs"
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let fit = GamlssModel::fit(
            black_box(&y),
            &[
                GamlssParamDesign::parametric(black_box(x_ref)),
                GamlssParamDesign::parametric(black_box(x_ref)),
            ],
            &g_cfg,
        )
        .map_err(|e| e.to_string())?;
        if !fit.converged || !fit.global_deviance.is_finite() {
            return Err(format!("{name} failed"));
        }
        if let Some(ref rf) = ref_fit {
            let diff = (fit.global_deviance - rf.global_deviance).abs();
            if !diff.is_finite() || diff > 1e-8 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(fit.global_deviance / (n as f64)))
    })
}

fn bench_nested_logit_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let n_obs = if cfg.quick { 300 } else { 800 };
    let n_alts = 3usize;
    let nests = vec![vec![0, 1], vec![2]];
    let mut rng = SoRng::seed(4213);
    let mut x_mat = Mat::zeros(n_obs * n_alts, 2);
    let mut choices = Vec::with_capacity(n_obs);
    for n in 0..n_obs {
        let mut v = [0.0_f64; 3];
        for j in 0..n_alts {
            let x0 = rng.standard_normal();
            let x1 = rng.standard_normal();
            x_mat[(n * n_alts + j, 0)] = x0;
            x_mat[(n * n_alts + j, 1)] = x1;
            v[j] = 1.1 * x0 - 0.8 * x1;
        }
        let lam0 = 0.5_f64;
        let iv0 = ((v[0] / lam0).exp() + (v[1] / lam0).exp()).ln();
        let a0 = (lam0 * iv0).exp();
        let a1 = v[2].exp();
        let p_n0 = a0 / (a0 + a1);
        let p0 = p_n0 * (v[0] / lam0 - iv0).exp();
        let p1 = p_n0 - p0;
        let u = rng.next_f64();
        choices.push(if u < p0 {
            0
        } else if u < p0 + p1 {
            1
        } else {
            2
        });
    }
    let nl_cfg = NestedLogitConfig::builder()
        .build()
        .map_err(|e| e.to_string())?;
    let x_buf = if row_major {
        mat_to_row_major(x_mat.as_ref())
    } else {
        mat_to_col_major(x_mat.as_ref())
    };
    let x_ref = if row_major {
        mat_ref_row_major(&x_buf, n_obs * n_alts, 2).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&x_buf, n_obs * n_alts, 2).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        Some(
            NestedLogitModel::fit(x_mat.as_ref(), &choices, &nests, &nl_cfg, None)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "nested_logit_row_major"
    } else {
        "nested_logit"
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let fit = NestedLogitModel::fit(black_box(x_ref), &choices, &nests, &nl_cfg, None)
            .map_err(|e| e.to_string())?;
        if !fit.converged || !fit.log_likelihood.is_finite() {
            return Err(format!("{name} failed"));
        }
        if let Some(ref rf) = ref_fit {
            let diff = fit
                .beta
                .iter()
                .zip(rf.beta.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-8 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(-fit.log_likelihood / (n_obs as f64)))
    })
}

fn bench_mixed_logit_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n_ind, t_per) = if cfg.quick { (40, 3) } else { (80, 4) };
    let m_occ = n_ind * t_per;
    let n_alts = 3usize;
    let mut rng = SoRng::seed(4214);
    let mut x_fixed = Mat::zeros(m_occ * n_alts, 1);
    let mut x_rand = Mat::zeros(m_occ * n_alts, 1);
    let mut choices = Vec::with_capacity(m_occ);
    let mut ind_ids = Vec::with_capacity(m_occ);
    for n in 0..n_ind {
        let b0 = 1.2 + 0.6 * rng.standard_normal();
        for t in 0..t_per {
            let occ = n * t_per + t;
            ind_ids.push(n);
            let mut best_j = 0usize;
            let mut best_u = f64::NEG_INFINITY;
            for j in 0..n_alts {
                let price = 0.5 + 1.5 * rng.next_f64();
                let a0 = rng.standard_normal();
                x_fixed[(occ * n_alts + j, 0)] = price;
                x_rand[(occ * n_alts + j, 0)] = a0;
                let u = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
                let util = -0.9 * price + b0 * a0 - (-u.ln()).ln();
                if util > best_u {
                    best_u = util;
                    best_j = j;
                }
            }
            choices.push(best_j);
        }
    }
    let ml_cfg = MixedLogitConfig::builder(vec![RandomCoefDist::Normal])
        .with_n_draws(40)
        .build()
        .map_err(|e| e.to_string())?;
    let xr_buf = if row_major {
        mat_to_row_major(x_rand.as_ref())
    } else {
        mat_to_col_major(x_rand.as_ref())
    };
    let xr_ref = if row_major {
        mat_ref_row_major(&xr_buf, m_occ * n_alts, 1).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&xr_buf, m_occ * n_alts, 1).map_err(|e| e.to_string())?
    };
    let ref_fit = if row_major {
        Some(
            MixedLogitModel::fit(
                Some(x_fixed.as_ref()),
                x_rand.as_ref(),
                &choices,
                n_alts,
                Some(&ind_ids),
                &ml_cfg,
                None,
                None,
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "mixed_logit_row_major"
    } else {
        "mixed_logit"
    };
    let (warmup, iters) = if cfg.quick { (1, 2) } else { (1, 4) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let fit = MixedLogitModel::fit(
            Some(x_fixed.as_ref()),
            black_box(xr_ref),
            &choices,
            n_alts,
            Some(&ind_ids),
            &ml_cfg,
            None,
            None,
        )
        .map_err(|e| e.to_string())?;
        if !fit.log_likelihood.is_finite() {
            return Err(format!("{name} failed"));
        }
        if let Some(ref rf) = ref_fit {
            let diff = (fit.log_likelihood - rf.log_likelihood).abs();
            if !diff.is_finite() || diff > 1e-8 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(-fit.log_likelihood / (m_occ as f64)))
    })
}

fn bench_nls_michaelis_menten(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_nls_michaelis_menten_layout(cfg, false)
}

fn bench_nls_michaelis_menten_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    bench_nls_michaelis_menten_layout(cfg, true)
}

fn bench_nlme_asymptotic(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_nlme_asymptotic_layout(cfg, false)
}

fn bench_nlme_asymptotic_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_nlme_asymptotic_layout(cfg, true)
}

fn bench_gamlss_normal_rs(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_gamlss_normal_rs_layout(cfg, false)
}

fn bench_gamlss_normal_rs_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_gamlss_normal_rs_layout(cfg, true)
}

fn bench_nested_logit(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_nested_logit_layout(cfg, false)
}

fn bench_nested_logit_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_nested_logit_layout(cfg, true)
}

fn bench_mixed_logit(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_mixed_logit_layout(cfg, false)
}

fn bench_mixed_logit_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_mixed_logit_layout(cfg, true)
}

fn bench_knockoff_s_and_threshold_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let p = if cfg.quick { 20 } else { 40 };
    let sigma = Mat::from_fn(p, p, |i, j| 0.5_f64.powi((i as i32 - j as i32).abs()));
    let w_stats: Vec<f64> = (0..p)
        .map(|j| {
            if j < 6 {
                3.0 - 0.2 * (j as f64)
            } else if j.is_multiple_of(2) {
                0.2
            } else {
                -0.15
            }
        })
        .collect();
    let s_buf = if row_major {
        mat_to_row_major(sigma.as_ref())
    } else {
        mat_to_col_major(sigma.as_ref())
    };
    let s_ref = if row_major {
        mat_ref_row_major(&s_buf, p, p).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&s_buf, p, p).map_err(|e| e.to_string())?
    };
    let ref_s = if row_major {
        Some(
            solve_knockoff_s(sigma.as_ref(), KnockoffMethod::Sdp, 100)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "knockoff_s_and_threshold_row_major"
    } else {
        "knockoff_s_and_threshold"
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let s_vec = solve_knockoff_s(black_box(s_ref), KnockoffMethod::Sdp, 100)
            .map_err(|e| e.to_string())?;
        let thresh = knockoff_threshold(black_box(&w_stats), 0.2, KnockoffFdrMode::KnockoffPlus)
            .map_err(|e| e.to_string())?;
        if !thresh.is_finite() || s_vec.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(format!("{name} failed: thresh={thresh}"));
        }
        if let Some(ref rs) = ref_s {
            let diff = s_vec
                .iter()
                .zip(rs.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(s_vec.iter().sum::<f64>()))
    })
}

fn bench_selective_inference_polyhedral_layout(
    cfg: &RunConfig,
    row_major: bool,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, m) = if cfg.quick { (80, 16) } else { (200, 32) };
    let mut rng = SoRng::seed(4215);
    let y: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let eta: Vec<f64> = (0..n)
        .map(|i| {
            if i < 10 {
                0.3
            } else {
                0.05 * rng.standard_normal()
            }
        })
        .collect();
    let a_mat = Mat::from_fn(m, n, |_, _| rng.standard_normal());
    let b_vec: Vec<f64> = (0..m)
        .map(|r| {
            let ay: f64 = (0..n).map(|c| a_mat[(r, c)] * y[c]).sum();
            ay + 0.5 + 0.5 * rng.next_f64()
        })
        .collect();
    let a_buf = if row_major {
        mat_to_row_major(a_mat.as_ref())
    } else {
        mat_to_col_major(a_mat.as_ref())
    };
    let a_ref = if row_major {
        mat_ref_row_major(&a_buf, m, n).map_err(|e| e.to_string())?
    } else {
        mat_ref_col_major(&a_buf, m, n).map_err(|e| e.to_string())?
    };
    let ref_res = if row_major {
        Some(
            selective_inference_polyhedral(&y, a_mat.as_ref(), &b_vec, &eta, 1.0, 0.05)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let name = if row_major {
        "selective_inference_polyhedral_row_major"
    } else {
        "selective_inference_polyhedral"
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(cfg, CRATE_NAME, BENCH_NAME, name, warmup, iters, || {
        let res = selective_inference_polyhedral(
            black_box(&y),
            black_box(a_ref),
            black_box(&b_vec),
            black_box(&eta),
            1.0,
            0.05,
        )
        .map_err(|e| e.to_string())?;
        if !res.p_value.is_finite() || !res.conf_int.lower.is_finite() {
            return Err(format!("{name} produced non-finite output"));
        }
        if let Some(ref rf) = ref_res {
            let diff = (res.p_value - rf.p_value)
                .abs()
                .max((res.conf_int.lower - rf.conf_int.lower).abs())
                .max((res.conf_int.upper - rf.conf_int.upper).abs());
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("{name} layout parity failed: diff={diff:.3e}"));
            }
            return Ok(Some(diff));
        }
        Ok(Some(res.p_value))
    })
}

fn bench_knockoff_s_and_threshold(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    bench_knockoff_s_and_threshold_layout(cfg, false)
}

fn bench_knockoff_s_and_threshold_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    bench_knockoff_s_and_threshold_layout(cfg, true)
}

fn bench_selective_inference_polyhedral(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    bench_selective_inference_polyhedral_layout(cfg, false)
}

fn bench_selective_inference_polyhedral_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    bench_selective_inference_polyhedral_layout(cfg, true)
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 54] = [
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
        bench_gam_tp_reml,
        bench_gam_tp_reml_row_major,
        bench_bam_discrete_n100k,
        bench_bam_discrete_n100k_row_major,
        bench_glmm_laplace_analytic_grad,
        bench_glmm_laplace_analytic_grad_row_major,
        bench_glmm_ar1_zinb2,
        bench_glmm_ar1_zinb2_row_major,
        bench_group_lasso_gmd,
        bench_group_lasso_gmd_row_major,
        bench_sparse_group_lasso_fista,
        bench_sparse_group_lasso_fista_row_major,
        bench_fused_lasso_admm,
        bench_fused_lasso_admm_row_major,
        bench_scad_mcp_path,
        bench_scad_mcp_path_row_major,
        bench_knockoffs_sdp,
        bench_knockoffs_sdp_row_major,
        bench_selective_inference_lasso,
        bench_selective_inference_lasso_row_major,
        bench_fpca_dense_and_pace,
        bench_fpca_dense_and_pace_row_major,
        bench_sofr_reml,
        bench_sofr_reml_row_major,
        bench_fosr_gls,
        bench_fosr_gls_row_major,
        bench_fda_depth_and_reg,
        bench_fda_depth_and_reg_row_major,
        bench_nls_michaelis_menten,
        bench_nls_michaelis_menten_row_major,
        bench_nlme_asymptotic,
        bench_nlme_asymptotic_row_major,
        bench_gamlss_normal_rs,
        bench_gamlss_normal_rs_row_major,
        bench_nested_logit,
        bench_nested_logit_row_major,
        bench_mixed_logit,
        bench_mixed_logit_row_major,
        bench_knockoff_s_and_threshold,
        bench_knockoff_s_and_threshold_row_major,
        bench_selective_inference_polyhedral,
        bench_selective_inference_polyhedral_row_major,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
