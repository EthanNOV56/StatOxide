//! Layer-1 benchmark suite for `so-optim` (including explicit `RowMajor` + `ColMajor` layouts).

use std::hint::black_box;

use so_core::{SoError, SoResult, SoRng};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_optim::{
    AdmmQpConfig, Bounds, CoordinateDescentConfig, DiffObjective, IpmConfig, IrlsConfig, IrlsModel,
    LbfgsConfig, LogBarrierQpConfig, OptimConfig, ScalarObjective, compute_lambda_max,
    log_lambda_grid, minimize_lbfgs_b, solve_elastic_net_cd, solve_elastic_net_path, solve_irls,
    solve_log_barrier_qp, solve_quantile_lp, solve_woodbury_admm_qp,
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

struct WoodburyAdmmFixture {
    diag_q: Vec<f64>,
    b: Mat<f64>,
    c: Vec<f64>,
    lb: Vec<f64>,
    ub: Vec<f64>,
    a: Mat<f64>,
    a_lo: Vec<f64>,
    a_hi: Vec<f64>,
}

fn make_woodbury_admm_fixture(n: usize, k: usize, m: usize, seed: u64) -> WoodburyAdmmFixture {
    let mut rng = SoRng::seed(seed);
    let diag_q: Vec<f64> = (0..n).map(|i| 0.25 + 0.01 * ((i % 17) as f64)).collect();
    let b = Mat::from_fn(k, n, |_, _| 0.35 * rng.standard_normal());
    let c: Vec<f64> = (0..n).map(|_| 0.5 * rng.standard_normal()).collect();
    let lb = vec![0.0_f64; n];
    let ub = vec![4.0 / (n as f64); n];
    let a = Mat::from_fn(m, n, |r, j| {
        if r == 0 {
            1.0
        } else {
            0.25 * rng.standard_normal() + ((j % 5) as f64 - 2.0) * 0.05
        }
    });
    let mut a_lo = vec![-0.15_f64; m];
    let mut a_hi = vec![0.15_f64; m];
    a_lo[0] = 1.0;
    a_hi[0] = 1.0;
    WoodburyAdmmFixture {
        diag_q,
        b,
        c,
        lb,
        ub,
        a,
        a_lo,
        a_hi,
    }
}

fn bench_woodbury_admm_qp_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, k, m) = if cfg.quick { (128, 8, 4) } else { (512, 16, 6) };
    let WoodburyAdmmFixture {
        diag_q,
        b: b_mat,
        c,
        lb,
        ub,
        a: a_mat,
        a_lo,
        a_hi,
    } = make_woodbury_admm_fixture(n, k, m, 606);
    let b_col_buf = mat_to_col_major(b_mat.as_ref());
    let b_col = mat_ref_col_major(&b_col_buf, k, n).map_err(|e| e.to_string())?;
    let a_col_buf = mat_to_col_major(a_mat.as_ref());
    let a_col = mat_ref_col_major(&a_col_buf, m, n).map_err(|e| e.to_string())?;
    let admm_cfg = AdmmQpConfig::default();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "woodbury_admm_qp_col_major",
        warmup,
        iters,
        || {
            let res = solve_woodbury_admm_qp(
                black_box(&diag_q),
                Some(black_box(b_col)),
                1.0,
                black_box(&c),
                0.01,
                None,
                &lb,
                &ub,
                Some(black_box(a_col)),
                Some(&a_lo),
                Some(&a_hi),
                &admm_cfg,
                None,
            )
            .map_err(|e| e.to_string())?;
            if !res.converged
                || !res.objective.is_finite()
                || !res.max_constraint_violation.is_finite()
                || res.max_constraint_violation > 1e-6
            {
                return Err(format!(
                    "woodbury_admm_qp_col_major failed: conv={}, viol={:.3e}",
                    res.converged, res.max_constraint_violation
                ));
            }
            Ok(Some(res.max_constraint_violation))
        },
    )
}

fn bench_woodbury_admm_qp_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, k, m) = if cfg.quick { (128, 8, 4) } else { (512, 16, 6) };
    let WoodburyAdmmFixture {
        diag_q,
        b: b_mat,
        c,
        lb,
        ub,
        a: a_mat,
        a_lo,
        a_hi,
    } = make_woodbury_admm_fixture(n, k, m, 606);
    let b_row_buf = mat_to_row_major(b_mat.as_ref());
    let b_row = mat_ref_row_major(&b_row_buf, k, n).map_err(|e| e.to_string())?;
    let a_row_buf = mat_to_row_major(a_mat.as_ref());
    let a_row = mat_ref_row_major(&a_row_buf, m, n).map_err(|e| e.to_string())?;
    let admm_cfg = AdmmQpConfig::default();
    let ref_res = solve_woodbury_admm_qp(
        &diag_q,
        Some(b_mat.as_ref()),
        1.0,
        &c,
        0.01,
        None,
        &lb,
        &ub,
        Some(a_mat.as_ref()),
        Some(&a_lo),
        Some(&a_hi),
        &admm_cfg,
        None,
    )
    .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "woodbury_admm_qp_row_major",
        warmup,
        iters,
        || {
            let res = solve_woodbury_admm_qp(
                black_box(&diag_q),
                Some(black_box(b_row)),
                1.0,
                black_box(&c),
                0.01,
                None,
                &lb,
                &ub,
                Some(black_box(a_row)),
                Some(&a_lo),
                Some(&a_hi),
                &admm_cfg,
                None,
            )
            .map_err(|e| e.to_string())?;
            let layout_diff = res
                .x
                .iter()
                .zip(ref_res.x.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let err = res.max_constraint_violation.max(layout_diff);
            if !res.converged || !err.is_finite() || layout_diff > 1e-10 {
                return Err(format!(
                    "woodbury_admm_qp_row_major failed: conv={}, layout_diff={layout_diff:.3e}",
                    res.converged
                ));
            }
            Ok(Some(err))
        },
    )
}

fn make_log_barrier_qp_fixture(n: usize, seed: u64) -> (Mat<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let k = 8usize;
    let f_mat = Mat::from_fn(k, n, |_, _| 0.3 * rng.standard_normal());
    let mut q = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        let diag_scale = 0.5 + ((i % 11) as f64) * 0.25;
        q[(i, i)] = diag_scale;
        for j in 0..=i {
            let mut dot = 0.0_f64;
            for r in 0..k {
                dot += f_mat[(r, i)] * f_mat[(r, j)];
            }
            q[(i, j)] += dot;
            if i != j {
                q[(j, i)] = q[(i, j)];
            }
        }
    }
    let b: Vec<f64> = (0..n).map(|i| 0.5 + ((i % 7) as f64) * 0.2).collect();
    (q, b)
}

fn bench_log_barrier_qp_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 48 } else { 128 };
    let (q_mat, b) = make_log_barrier_qp_fixture(n, 707);
    let q_col_buf = mat_to_col_major(q_mat.as_ref());
    let q_col = mat_ref_col_major(&q_col_buf, n, n).map_err(|e| e.to_string())?;
    let lb_cfg = LogBarrierQpConfig::default();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "log_barrier_qp_col_major",
        warmup,
        iters,
        || {
            let res = solve_log_barrier_qp(black_box(q_col), black_box(&b), &lb_cfg)
                .map_err(|e| e.to_string())?;
            if !res.converged || !res.max_kkt_error.is_finite() || res.max_kkt_error > 1e-10 {
                return Err(format!(
                    "log_barrier_qp_col_major failed: conv={}, kkt={:.3e}",
                    res.converged, res.max_kkt_error
                ));
            }
            Ok(Some(res.max_kkt_error))
        },
    )
}

fn bench_log_barrier_qp_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 48 } else { 128 };
    let (q_mat, b) = make_log_barrier_qp_fixture(n, 707);
    let q_row_buf = mat_to_row_major(q_mat.as_ref());
    let q_row = mat_ref_row_major(&q_row_buf, n, n).map_err(|e| e.to_string())?;
    let lb_cfg = LogBarrierQpConfig::default();
    let ref_res = solve_log_barrier_qp(q_mat.as_ref(), &b, &lb_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "log_barrier_qp_row_major",
        warmup,
        iters,
        || {
            let res = solve_log_barrier_qp(black_box(q_row), black_box(&b), &lb_cfg)
                .map_err(|e| e.to_string())?;
            let layout_diff = res
                .weights
                .iter()
                .zip(ref_res.weights.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let err = res.max_kkt_error.max(layout_diff);
            if !res.converged || !err.is_finite() || layout_diff > 1e-12 {
                return Err(format!(
                    "log_barrier_qp_row_major failed: conv={}, layout_diff={layout_diff:.3e}",
                    res.converged
                ));
            }
            Ok(Some(err))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [(&str, CaseFn); 10] = [
        ("elastic_net_cd_col_major", bench_elastic_net_cd_col_major),
        ("elastic_net_cd_row_major", bench_elastic_net_cd_row_major),
        ("elastic_net_path_20lam", bench_elastic_net_path_20lam),
        ("lbfgs_b_rosenbrock_d100", bench_lbfgs_b_rosenbrock_d100),
        ("quantile_ipm_n5k_p10", bench_quantile_ipm_n5k_p10),
        ("irls_binomial_n10k_p15", bench_irls_binomial_n10k_p15),
        (
            "woodbury_admm_qp_col_major",
            bench_woodbury_admm_qp_col_major,
        ),
        (
            "woodbury_admm_qp_row_major",
            bench_woodbury_admm_qp_row_major,
        ),
        ("log_barrier_qp_col_major", bench_log_barrier_qp_col_major),
        ("log_barrier_qp_row_major", bench_log_barrier_qp_row_major),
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
