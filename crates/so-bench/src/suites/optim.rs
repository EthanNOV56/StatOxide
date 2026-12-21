//! Layer-1 benchmark suite for `so-optim` (including explicit `RowMajor` + `ColMajor` layouts).

use std::hint::black_box;

use so_core::{SoError, SoResult, SoRng};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_optim::{
    Bounds, CoordinateDescentConfig, DiffObjective, IpmConfig, IrlsConfig, IrlsModel, LbfgsConfig,
    OptimConfig, ScalarObjective, compute_lambda_max, log_lambda_grid, minimize_lbfgs_b,
    solve_elastic_net_cd, solve_elastic_net_path, solve_irls, solve_quantile_lp,
};

use crate::harness::{BenchCaseResult, RunConfig, matches_filter, run_case};

const CRATE_NAME: &str = "so-optim";
const BENCH_NAME: &str = "optim_solvers";

fn sigmoid(e: f64) -> f64 {
    if e >= 0.0 {
        1.0 / (1.0 + (-e).exp())
    } else {
        let ex = e.exp();
        ex / (1.0 + ex)
    }
}

fn make_sparse_regression_data(n: usize, p: usize, seed: u64) -> (Mat<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let beta_true: Vec<f64> = (0..p)
        .map(|j| {
            if j < 8 {
                0.75 * if j.is_multiple_of(2) { 1.0 } else { -1.0 }
            } else {
                0.0
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            1.1 + mu + 0.6 * rng.standard_normal()
        })
        .collect();
    (x, y)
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

fn bench_elastic_net_cd_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 32) } else { (10_000, 64) };
    let (x_mat, y) = make_sparse_regression_data(n, p, 101);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let cd_cfg = CoordinateDescentConfig {
        alpha: 0.5,
        ..CoordinateDescentConfig::default()
    };
    let lambda = 0.08_f64;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "elastic_net_cd_col_major",
        warmup,
        iters,
        || {
            let res = solve_elastic_net_cd(black_box(x_col), black_box(&y), None, lambda, &cd_cfg)
                .map_err(|e| e.to_string())?;
            if !res.converged
                || !res.intercept.is_finite()
                || !res.max_kkt_violation.is_finite()
                || res.max_kkt_violation > 1e-8
            {
                return Err(format!(
                    "elastic_net_cd_col_major failed: conv={}, kkt={:.3e}",
                    res.converged, res.max_kkt_violation
                ));
            }
            Ok(Some(res.max_kkt_violation))
        },
    )
}

fn bench_elastic_net_cd_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 32) } else { (10_000, 64) };
    let (x_col, y) = make_sparse_regression_data(n, p, 101);
    let x_row_buf = mat_to_row_major(x_col.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let cd_cfg = CoordinateDescentConfig {
        alpha: 0.5,
        ..CoordinateDescentConfig::default()
    };
    let lambda = 0.08_f64;
    let ref_res = solve_elastic_net_cd(x_col.as_ref(), &y, None, lambda, &cd_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "elastic_net_cd_row_major",
        warmup,
        iters,
        || {
            let res = solve_elastic_net_cd(black_box(x_row), black_box(&y), None, lambda, &cd_cfg)
                .map_err(|e| e.to_string())?;
            let layout_diff = res
                .coef
                .iter()
                .zip(ref_res.coef.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold((res.intercept - ref_res.intercept).abs(), f64::max);
            let err = res.max_kkt_violation.max(layout_diff);
            if !res.converged
                || !err.is_finite()
                || res.max_kkt_violation > 1e-8
                || layout_diff > 1e-7
            {
                return Err(format!(
                    "elastic_net_cd_row_major failed: conv={}, kkt={:.3e}, layout_diff={layout_diff:.3e}",
                    res.converged, res.max_kkt_violation
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_elastic_net_path_20lam(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_500, 32) } else { (6_000, 64) };
    let (x, y) = make_sparse_regression_data(n, p, 202);
    let cd_cfg = CoordinateDescentConfig {
        alpha: 0.5,
        ..CoordinateDescentConfig::default()
    };
    let lam_max = compute_lambda_max(x.as_ref(), &y, None, &cd_cfg).map_err(|e| e.to_string())?;
    let lambdas =
        log_lambda_grid((lam_max * 0.02).max(1e-6), lam_max, 20).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "elastic_net_path_20lam",
        warmup,
        iters,
        || {
            let path = solve_elastic_net_path(
                black_box(x.as_ref()),
                black_box(&y),
                None,
                &lambdas,
                &cd_cfg,
            )
            .map_err(|e| e.to_string())?;
            let all_conv = path.converged.iter().all(|&c| c);
            let max_kkt = path
                .max_kkt_violations
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            if !all_conv || !max_kkt.is_finite() || max_kkt > 1e-8 {
                return Err(format!(
                    "elastic_net_path_20lam failed: all_conv={all_conv}, max_kkt={max_kkt:.3e}"
                ));
            }
            Ok(Some(max_kkt))
        },
    )
}

/// Moré–Garbow–Hillstrom Extended Rosenbrock objective in even dimension `d`.
struct ExtendedRosenbrock;

impl ScalarObjective for ExtendedRosenbrock {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        if x.is_empty() || !x.len().is_multiple_of(2) {
            return Err(SoError::InvalidInput(
                "ExtendedRosenbrock requires positive even dimension".to_owned(),
            ));
        }
        let mut sum = 0.0_f64;
        for &[x0, x1] in x.as_chunks::<2>().0 {
            let a = 1.0 - x0;
            let b = x1 - x0 * x0;
            sum += a * a + 100.0 * b * b;
        }
        Ok(sum)
    }
}

impl DiffObjective for ExtendedRosenbrock {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        if grad.len() != x.len() {
            return Err(SoError::DimensionMismatch {
                context: "ExtendedRosenbrock::value_and_grad".to_owned(),
                expected: x.len(),
                actual: grad.len(),
            });
        }
        if x.is_empty() || !x.len().is_multiple_of(2) {
            return Err(SoError::InvalidInput(
                "ExtendedRosenbrock requires positive even dimension".to_owned(),
            ));
        }
        let mut sum = 0.0_f64;
        for (&[x0, x1], gpair) in x.as_chunks::<2>().0.iter().zip(grad.as_chunks_mut::<2>().0) {
            let a = 1.0 - x0;
            let b = x1 - x0 * x0;
            sum += a * a + 100.0 * b * b;
            gpair[0] = -2.0 * a - 400.0 * x0 * b;
            gpair[1] = 200.0 * b;
        }
        Ok(sum)
    }
}

fn bench_lbfgs_b_rosenbrock_d100(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let d: usize = if cfg.quick { 40 } else { 100 };
    let x0: Vec<f64> = (0..d)
        .map(|i| if i.is_multiple_of(2) { -1.2 } else { 1.0 })
        .collect();
    let bounds = Bounds::uniform(d, Some(-2.0), Some(2.0)).map_err(|e| e.to_string())?;
    let lbfgs_cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter: 500,
            grad_tol: 1e-8,
            ..OptimConfig::default()
        },
        ..LbfgsConfig::default()
    };
    let obj = ExtendedRosenbrock;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "lbfgs_b_rosenbrock_d100",
        warmup,
        iters,
        || {
            let res = minimize_lbfgs_b(&obj, black_box(&x0), &bounds, &lbfgs_cfg)
                .map_err(|e| e.to_string())?;
            let max_err = res
                .x
                .iter()
                .map(|&v| (v - 1.0).abs())
                .fold(0.0_f64, f64::max);
            if !res.converged || !res.value.is_finite() || !max_err.is_finite() || max_err > 1e-5 {
                return Err(format!(
                    "lbfgs_b_rosenbrock_d100 failed: conv={}, f={:.3e}, max_err={max_err:.3e}",
                    res.converged, res.value
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_quantile_ipm_n5k_p10(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_000, 8) } else { (5_000, 10) };
    let mut rng = SoRng::seed(404);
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
            mu + 0.6 * rng.standard_normal()
        })
        .collect();
    let ipm_cfg = IpmConfig::default();
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "quantile_ipm_n5k_p10",
        warmup,
        iters,
        || {
            let res = solve_quantile_lp(black_box(x.as_ref()), black_box(&y), 0.5, &ipm_cfg)
                .map_err(|e| e.to_string())?;
            let kkt = res
                .lp_result
                .primal_residual
                .max(res.lp_result.dual_residual)
                .max(res.lp_result.duality_gap);
            let coef_err = res
                .coef
                .iter()
                .zip(beta_true.iter())
                .map(|(&b, &bt)| (b - bt).abs())
                .fold(0.0_f64, f64::max);
            if !res.converged
                || !res.check_loss.is_finite()
                || !kkt.is_finite()
                || kkt > 1e-6
                || coef_err > 0.35
            {
                return Err(format!(
                    "quantile_ipm_n5k_p10 failed: conv={}, kkt={kkt:.3e}, coef_err={coef_err:.3e}",
                    res.converged
                ));
            }
            Ok(Some(kkt))
        },
    )
}

struct BinomialLogitIrls {
    y: Vec<f64>,
}

impl IrlsModel for BinomialLogitIrls {
    fn working_weights_and_response(&self, eta: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)> {
        let mut w = Vec::with_capacity(eta.len());
        let mut z = Vec::with_capacity(eta.len());
        for (&e, &yi) in eta.iter().zip(self.y.iter()) {
            let mu = sigmoid(e).clamp(1e-15, 1.0 - 1e-15);
            let wi = (mu * (1.0 - mu)).max(1e-15);
            w.push(wi);
            z.push(e + (yi - mu) / wi);
        }
        Ok((w, z))
    }

    fn deviance(&self, eta: &[f64]) -> SoResult<f64> {
        let mut dev = 0.0_f64;
        for (&e, &yi) in eta.iter().zip(self.y.iter()) {
            let mu = sigmoid(e).clamp(1e-15, 1.0 - 1e-15);
            if yi > 0.0 {
                dev += 2.0 * yi * (yi / mu).ln();
            }
            if yi < 1.0 {
                dev += 2.0 * (1.0 - yi) * ((1.0 - yi) / (1.0 - mu)).ln();
            }
        }
        Ok(dev)
    }

    fn is_valid_eta(&self, eta: &[f64]) -> bool {
        eta.iter().all(|&e| e.is_finite() && e.abs() < 35.0)
    }
}

fn bench_irls_binomial_n10k_p15(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 10) } else { (10_000, 15) };
    let mut rng = SoRng::seed(505);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta_true: Vec<f64> = (0..p)
        .map(|j| {
            if j == 0 {
                -0.15
            } else {
                0.35 * if j.is_multiple_of(2) { 1.0 } else { -1.0 }
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            if rng.next_f64() < sigmoid(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let model = BinomialLogitIrls { y: y.clone() };
    let beta_init = vec![0.0_f64; p];
    let irls_cfg = IrlsConfig::default();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "irls_binomial_n10k_p15",
        warmup,
        iters,
        || {
            let res = solve_irls(
                &model,
                black_box(x.as_ref()),
                black_box(&beta_init),
                None,
                None,
                &irls_cfg,
            )
            .map_err(|e| e.to_string())?;
            let mut max_score = 0.0_f64;
            for j in 0..p {
                let s: f64 = (0..n)
                    .map(|i| x[(i, j)] * (y[i] - sigmoid(res.eta[i])))
                    .sum();
                max_score = max_score.max(s.abs() / (n as f64));
            }
            if !res.converged
                || !res.deviance.is_finite()
                || !max_score.is_finite()
                || max_score > 1e-6
            {
                return Err(format!(
                    "irls_binomial_n10k_p15 failed: conv={}, score={max_score:.3e}",
                    res.converged
                ));
            }
            Ok(Some(max_score))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [(&str, CaseFn); 6] = [
        ("elastic_net_cd_col_major", bench_elastic_net_cd_col_major),
        ("elastic_net_cd_row_major", bench_elastic_net_cd_row_major),
        ("elastic_net_path_20lam", bench_elastic_net_path_20lam),
        ("lbfgs_b_rosenbrock_d100", bench_lbfgs_b_rosenbrock_d100),
        ("quantile_ipm_n5k_p10", bench_quantile_ipm_n5k_p10),
        ("irls_binomial_n10k_p15", bench_irls_binomial_n10k_p15),
    ];

    let mut out = Vec::with_capacity(cases.len());
    for (name, func) in cases {
        if !matches_filter(cfg, CRATE_NAME, BENCH_NAME, name) {
            continue;
        }
        if let Some(res) = func(cfg)? {
            out.push(res);
        }
    }
    Ok(out)
}
