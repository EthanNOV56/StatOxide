//! Layer-1 benchmark suite for `so-autodiff`.

use std::hint::black_box;

use so_autodiff::{
    GraphBuilder, HyperDual, forward_value_grad_hessian, lower_tri_index, lower_tri_len,
    powell_toint_star_coloring,
};
use so_core::SoRng;
use so_linalg::{CholeskySolver, Mat, gram_xtx};
use so_special::expit;

use crate::harness::{BenchCaseResult, RunConfig, matches_filter, run_case};

const CRATE_NAME: &str = "so-autodiff";
const BENCH_NAME: &str = "autodiff_graph";

fn bench_graph_logistic_val_grad(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_000, 16) } else { (5_000, 32) };
    let mut rng = SoRng::seed(101);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta: Vec<f64> = (0..p)
        .map(|j| 0.15 * if j.is_multiple_of(2) { 1.0 } else { -1.0 })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
            if rng.next_f64() < expit(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();

    let prior_var = 4.0_f64;
    let mut gb = GraphBuilder::new();
    let b_vars = gb.params("beta", p);
    let ll = gb
        .linear_bernoulli_logit_logpmf_sum(&b_vars, x.as_ref(), &y)
        .map_err(|e| e.to_string())?;
    let b_sq = gb.dot(&b_vars, &b_vars).map_err(|e| e.to_string())?;
    let inv_2v = gb.constant(-0.5 / prior_var);
    let prior = gb.mul(inv_2v, b_sq);
    let out = gb.add(ll, prior);
    let graph = gb.compile(out).map_err(|e| e.to_string())?;
    let mut ws = graph.new_workspace();

    // Analytic gradient at `beta` for verification.
    let mut g_exact = vec![0.0_f64; p];
    for (i, &yi) in y.iter().enumerate() {
        let eta: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
        let diff = yi - expit(eta);
        for (j, gj) in g_exact.iter_mut().enumerate() {
            *gj += diff * x[(i, j)];
        }
    }
    for (j, gj) in g_exact.iter_mut().enumerate() {
        *gj -= beta[j] / prior_var;
    }

    // Prime workspace once before verifying zero reallocation.
    let _ = graph
        .eval_value_and_grad(&beta, &mut ws)
        .map_err(|e| e.to_string())?;
    let caps_initial = ws.buffer_capacities();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "graph_logistic_val_grad",
        warmup,
        iters,
        || {
            let (val, grad) = graph
                .eval_value_and_grad(black_box(&beta), &mut ws)
                .map_err(|e| e.to_string())?;
            let max_err = grad
                .iter()
                .zip(g_exact.iter())
                .map(|(&g, &ge)| (g - ge).abs())
                .fold(0.0_f64, f64::max);
            if ws.buffer_capacities() != caps_initial {
                return Err("workspace reallocated in graph_logistic_val_grad".to_owned());
            }
            if !val.is_finite() || !max_err.is_finite() || max_err > 1e-9 {
                return Err(format!(
                    "graph_logistic_val_grad accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_graph_normal_val_grad(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_000, 16) } else { (5_000, 32) };
    let mut rng = SoRng::seed(202);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta: Vec<f64> = (0..p).map(|j| 0.25 * ((j as f64) % 3.0 - 1.0)).collect();
    let sigma = 1.35_f64;
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
            mu + sigma * rng.standard_normal()
        })
        .collect();

    let mut gb = GraphBuilder::new();
    let b_vars = gb.params("beta", p);
    let log_sigma = gb.param("log_sigma");
    let sigma_v = gb.exp(log_sigma);
    let ll = gb
        .linear_normal_logpdf_sum(&b_vars, sigma_v, x.as_ref(), &y)
        .map_err(|e| e.to_string())?;
    let graph = gb.compile(ll).map_err(|e| e.to_string())?;
    let mut ws = graph.new_workspace();

    let mut params = beta.clone();
    params.push(sigma.ln());

    let inv_s2 = 1.0 / (sigma * sigma);
    let mut g_exact = vec![0.0_f64; p + 1];
    let mut rss = 0.0_f64;
    for (i, &yi) in y.iter().enumerate() {
        let mu: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
        let r = yi - mu;
        rss += r * r;
        for (j, gj) in g_exact.iter_mut().enumerate().take(p) {
            *gj += r * x[(i, j)] * inv_s2;
        }
    }
    g_exact[p] = -(n as f64) + rss * inv_s2;

    let _ = graph
        .eval_value_and_grad(&params, &mut ws)
        .map_err(|e| e.to_string())?;
    let caps_initial = ws.buffer_capacities();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "graph_normal_val_grad",
        warmup,
        iters,
        || {
            let (val, grad) = graph
                .eval_value_and_grad(black_box(&params), &mut ws)
                .map_err(|e| e.to_string())?;
            let max_err = grad
                .iter()
                .zip(g_exact.iter())
                .map(|(&g, &ge)| (g - ge).abs())
                .fold(0.0_f64, f64::max);
            if ws.buffer_capacities() != caps_initial {
                return Err("workspace reallocated in graph_normal_val_grad".to_owned());
            }
            if !val.is_finite() || !max_err.is_finite() || max_err > 1e-8 {
                return Err(format!(
                    "graph_normal_val_grad accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_graph_logistic_hvp(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (500, 16) } else { (2_500, 32) };
    let mut rng = SoRng::seed(303);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta: Vec<f64> = (0..p)
        .map(|j| 0.1 * ((j as f64) - 4.0) / (p as f64))
        .collect();
    let tangent: Vec<f64> = (0..p).map(|_| rng.standard_normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
            if rng.next_f64() < expit(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();

    let mut gb = GraphBuilder::new();
    let b_vars = gb.params("beta", p);
    let ll = gb
        .linear_bernoulli_logit_logpmf_sum(&b_vars, x.as_ref(), &y)
        .map_err(|e| e.to_string())?;
    let graph = gb.compile(ll).map_err(|e| e.to_string())?;
    let mut ws = graph.new_workspace();

    // Analytic Hessian-vector product: H*v = -X^T diag(p_i (1 - p_i)) (X v).
    let mut hv_exact = vec![0.0_f64; p];
    for i in 0..n {
        let mut eta = 0.0_f64;
        let mut xv = 0.0_f64;
        for j in 0..p {
            let xij = x[(i, j)];
            eta += xij * beta[j];
            xv += xij * tangent[j];
        }
        let prob = expit(eta);
        let w = prob * (1.0 - prob);
        for (j, hvj) in hv_exact.iter_mut().enumerate() {
            *hvj -= w * xv * x[(i, j)];
        }
    }

    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "graph_logistic_hvp",
        warmup,
        iters,
        || {
            let (val, _grad, hv) = graph
                .eval_hvp(black_box(&beta), black_box(&tangent), &mut ws)
                .map_err(|e| e.to_string())?;
            let max_err = hv
                .iter()
                .zip(hv_exact.iter())
                .map(|(&h, &he)| (h - he).abs())
                .fold(0.0_f64, f64::max);
            if !val.is_finite() || !max_err.is_finite() || max_err > 1e-8 {
                return Err(format!(
                    "graph_logistic_hvp accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_graph_cholesky_logdet_quad(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let d = if cfg.quick { 8 } else { 16 };
    let mut rng = SoRng::seed(404);
    let m = Mat::from_fn(d, d, |_, _| rng.standard_normal() / (d as f64).sqrt());
    let mut a = gram_xtx(m.as_ref()).map_err(|e| e.to_string())?;
    for i in 0..d {
        a[(i, i)] += 2.5;
    }
    let vec_d: Vec<f64> = (0..d).map(|_| rng.standard_normal()).collect();

    let mut gb = GraphBuilder::new();
    let a_vars = gb.params("A", lower_tri_len(d));
    let d_vars = gb.params("d", d);
    let (logdet, quad) = gb
        .cholesky_logdet_and_quad(d, &a_vars, &d_vars)
        .map_err(|e| e.to_string())?;
    let out = gb.add(logdet, quad);
    let graph = gb.compile(out).map_err(|e| e.to_string())?;
    let mut ws = graph.new_workspace();

    let mut pt = vec![0.0_f64; lower_tri_len(d) + d];
    for i in 0..d {
        for j in 0..=i {
            pt[lower_tri_index(i, j)] = a[(i, j)];
        }
    }
    pt[lower_tri_len(d)..].copy_from_slice(&vec_d);

    let chol = CholeskySolver::factor(a.as_ref()).map_err(|e| e.to_string())?;
    let a_inv = chol.inverse().map_err(|e| e.to_string())?;
    let mut a_inv_d = vec![0.0_f64; d];
    let mut q_exact = 0.0_f64;
    for (i, (&vd_i, aid_i)) in vec_d.iter().zip(a_inv_d.iter_mut()).enumerate() {
        for (j, &vd_j) in vec_d.iter().enumerate() {
            *aid_i += a_inv[(i, j)] * vd_j;
        }
        q_exact += vd_i * *aid_i;
    }
    let val_exact = chol.log_det() + q_exact;

    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "graph_cholesky_logdet_quad",
        warmup,
        iters,
        || {
            let (val, grad) = graph
                .eval_value_and_grad(black_box(&pt), &mut ws)
                .map_err(|e| e.to_string())?;
            let mut max_err = (val - val_exact).abs();
            let offset = lower_tri_len(d);
            for (i, &aid) in a_inv_d.iter().enumerate() {
                max_err = max_err.max((grad[offset + i] - 2.0 * aid).abs());
            }
            if !max_err.is_finite() || max_err > 1e-9 {
                return Err(format!(
                    "graph_cholesky_logdet_quad accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_forward_hyperdual_hessian(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let d = if cfg.quick { 8 } else { 14 };
    let pt: Vec<f64> = (0..d)
        .map(|i| 0.25 + 0.1 * ((i % 5) as f64) - 0.15)
        .collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "forward_hyperdual_hessian",
        warmup,
        iters,
        || {
            let (val, grad, hess) = forward_value_grad_hessian(
                |p: &[HyperDual]| {
                    let mut acc = HyperDual::constant(0.0);
                    for (i, &xi) in p.iter().enumerate() {
                        acc += (xi.square() + 1.5).lgamma() + xi.softplus();
                        if i + 1 < p.len() {
                            acc += (xi * p[i + 1]).sin() * 0.5;
                        }
                    }
                    acc
                },
                black_box(&pt),
            )
            .map_err(|e| e.to_string())?;

            let mut max_asym = 0.0_f64;
            for i in 0..d {
                for j in (i + 1)..d {
                    max_asym = max_asym.max((hess[(i, j)] - hess[(j, i)]).abs());
                }
            }
            let all_finite = val.is_finite() && grad.iter().all(|v| v.is_finite());
            if !all_finite || !max_asym.is_finite() || max_asym > 1e-12 {
                return Err(format!(
                    "forward_hyperdual_hessian accuracy failed: max_asym={max_asym:.3e}"
                ));
            }
            Ok(Some(max_asym))
        },
    )
}

fn bench_sparse_hessian_star_color_and_third_dir(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let d_u = if cfg.quick { 200 } else { 1_000 };
    let mut gb = GraphBuilder::new();
    let beta0 = gb.param("beta0");
    let log_tau = gb.param("log_tau");
    let atanh_rho = gb.param("atanh_rho");
    let u = gb.params("u", d_u);

    let tau = gb.exp(log_tau);
    let rho = gb.tanh(atanh_rho);
    let c1 = gb.constant(1.0);
    let c05 = gb.constant(0.5);
    let neg05 = gb.constant(-0.5);
    let rho2 = gb.square(rho);
    let omr2 = gb.sub(c1, rho2);
    let inv_omr2 = gb.div(c1, omr2);
    let tau2 = gb.square(tau);
    let inv_tau2 = gb.div(c1, tau2);
    let inv_innov = gb.mul(inv_tau2, inv_omr2);

    let mut terms = Vec::with_capacity(2 * d_u + 1);
    let u0_sq = gb.square(u[0]);
    let t0 = gb.mul(u0_sq, inv_tau2);
    terms.push(gb.mul(neg05, t0));
    for i in 1..d_u {
        let ru = gb.mul(rho, u[i - 1]);
        let diff = gb.sub(u[i], ru);
        let d2 = gb.square(diff);
        let q = gb.mul(d2, inv_innov);
        terms.push(gb.mul(neg05, q));
    }
    for (i, &ui) in u.iter().enumerate() {
        let yi = ((i % 5) + 1) as f64;
        let eta = gb.add(beta0, ui);
        let c_y = gb.constant(yi);
        let y_eta = gb.mul(c_y, eta);
        let exp_eta = gb.exp(eta);
        terms.push(gb.sub(y_eta, exp_eta));
    }
    let _ = c05;
    let out = gb.sum(&terms);
    let graph = gb.compile(out).map_err(|e| e.to_string())?;
    let latent_indices: Vec<usize> = (3..3 + d_u).collect();
    let pattern = graph
        .hessian_sparsity_subspace(&latent_indices)
        .map_err(|e| e.to_string())?;
    let coloring = powell_toint_star_coloring(&pattern).map_err(|e| e.to_string())?;
    let mut ws3 = graph.new_third_dir_workspace();

    let mut pt = vec![0.1_f64; 3 + d_u];
    pt[0] = 0.2;
    pt[1] = -0.3;
    pt[2] = 0.4;
    let mut v1 = vec![0.0_f64; 3 + d_u];
    let mut v2 = vec![0.0_f64; 3 + d_u];
    for i in 0..d_u {
        if i % 3 == 0 {
            v1[3 + i] = 1.0;
        }
        v2[3 + i] = if i % 2 == 0 { 0.5 } else { -0.25 };
    }
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "sparse_hessian_star_color_and_third_dir",
        warmup,
        iters,
        || {
            let c_check =
                powell_toint_star_coloring(black_box(&pattern)).map_err(|e| e.to_string())?;
            let out3 = graph
                .eval_third_dir(black_box(&pt), black_box(&v1), black_box(&v2), &mut ws3)
                .map_err(|e| e.to_string())?;
            let norm3: f64 = out3
                .third_dir
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            if c_check.n_colors() != coloring.n_colors()
                || c_check.n_colors() > 4
                || !out3.value.is_finite()
                || !norm3.is_finite()
                || norm3 == 0.0
            {
                return Err(format!(
                    "sparse_hessian_star_color_and_third_dir failed: colors={}, norm3={norm3:.3e}",
                    c_check.n_colors()
                ));
            }
            Ok(Some(0.0))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [(&str, CaseFn); 6] = [
        ("graph_logistic_val_grad", bench_graph_logistic_val_grad),
        ("graph_normal_val_grad", bench_graph_normal_val_grad),
        ("graph_logistic_hvp", bench_graph_logistic_hvp),
        (
            "graph_cholesky_logdet_quad",
            bench_graph_cholesky_logdet_quad,
        ),
        ("forward_hyperdual_hessian", bench_forward_hyperdual_hessian),
        (
            "sparse_hessian_star_color_and_third_dir",
            bench_sparse_hessian_star_color_and_third_dir,
        ),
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
