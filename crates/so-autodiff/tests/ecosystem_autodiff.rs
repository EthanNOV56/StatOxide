#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use so_autodiff::{
    Dual, GraphBuilder, HyperDual, forward_grad, forward_value_grad_hessian, lower_tri_index,
    lower_tri_len,
};
use so_linalg::{CholeskySolver, mat_from_row_major};

fn assert_close(got: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{ctx}: non-finite got={got}, expected={expected}"
    );
    let scale = expected.abs().max(1.0);
    assert!(
        (got - expected).abs() <= tol * scale,
        "{ctx}: got={got:.16e}, expected={expected:.16e}"
    );
}

#[test]
fn forward_dual_and_hyperdual_match_central_fd_on_statistical_kernels() {
    let pt = [1.3, -0.7, 0.42];
    let eval_f64 = |p: &[f64]| -> f64 {
        let d = [
            Dual::constant(p[0]),
            Dual::constant(p[1]),
            Dual::constant(p[2]),
        ];
        (d[0].square() + 1.5).lgamma().val
            + (d[0] * d[1]).softplus().val
            + d[2].logit().val
            + (d[1] - 1.5).log_ndtr().val
    };
    let (v_d, g_d) = forward_grad(
        |d| {
            (d[0].square() + 1.5).lgamma()
                + (d[0] * d[1]).softplus()
                + d[2].logit()
                + (d[1] - 1.5).log_ndtr()
        },
        &pt,
    )
    .expect("forward_grad");
    let (v_hd, g_hd, h_hd) = forward_value_grad_hessian(
        |d| {
            (d[0].square() + 1.5).lgamma()
                + (d[0] * d[1]).softplus()
                + d[2].logit()
                + (d[1] - 1.5).log_ndtr()
        },
        &pt,
    )
    .expect("forward_value_grad_hessian");

    assert_close(v_d, v_hd, 1e-14, "val parity");
    let h = 1e-5;
    let mut work = pt;
    for i in 0..3 {
        work[i] = pt[i] + h;
        let fp = eval_f64(&work);
        work[i] = pt[i] - h;
        let fm = eval_f64(&work);
        work[i] = pt[i];
        let fd_i = (fp - fm) / (2.0 * h);
        assert_close(g_d[i], fd_i, 1e-8, "Dual grad vs FD");
        assert_close(g_hd[i], g_d[i], 1e-13, "HyperDual grad parity");
        for j in 0..3 {
            assert_close(h_hd[(i, j)], h_hd[(j, i)], 1e-13, "Hessian symmetry");
        }
    }
}

#[test]
fn compiled_graph_fused_likelihood_hvp_and_workspace_zero_realloc() {
    let x_data = [
        1.0, -0.8, 0.5, 1.0, 0.9, -0.4, 1.0, 1.4, 0.7, 1.0, -1.2, -0.6, 1.0, 0.2, 1.1, 1.0, -0.3,
        0.8,
    ];
    let y_data = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0];
    let x_mat = mat_from_row_major(&x_data, 6, 3).expect("design matrix");

    let mut gb = GraphBuilder::new();
    let beta = gb.params("beta", 3);
    let log_prior_sd = gb.param("log_prior_sd");
    let ll = gb
        .linear_bernoulli_logit_logpmf_sum(&beta, x_mat.as_ref(), &y_data)
        .expect("logistic ll");
    let b_sq = gb.dot(&beta, &beta).expect("dot");
    let sd = gb.exp(log_prior_sd);
    let sd_sq = gb.square(sd);
    let c2 = gb.constant(2.0);
    let two_var = gb.mul(c2, sd_sq);
    let quad = gb.div(b_sq, two_var);
    let neg_quad = gb.neg(quad);
    let c3 = gb.constant(-3.0);
    let norm_term = gb.mul(c3, log_prior_sd);
    let out = gb.sum(&[ll, neg_quad, norm_term]);

    let graph = gb.compile(out).expect("compile graph");
    let mut ws = graph.new_workspace();
    let caps_initial = ws.buffer_capacities();

    let pt = [0.2, -0.5, 0.7, 0.4];
    let tangent = [0.5, -0.3, 0.8, -0.2];
    let (v_g, g_g) = graph
        .eval_value_and_grad(&pt, &mut ws)
        .expect("eval_value_and_grad");
    let g_vec = g_g.to_vec();
    let (v_hvp, _g_hvp, hv_ref) = graph.eval_hvp(&pt, &tangent, &mut ws).expect("eval_hvp");
    let hv = hv_ref.to_vec();
    let (_v_h, _g_h, h_mat) = graph.eval_hessian(&pt, &mut ws).expect("eval_hessian");
    assert_eq!(
        ws.buffer_capacities(),
        caps_initial,
        "workspace must not reallocate across repeated evaluations"
    );

    let (v_hd, g_hd, h_hd) = forward_value_grad_hessian(
        |p| {
            let mut acc = HyperDual::constant(0.0);
            for i in 0..6 {
                let eta =
                    p[0] * x_data[i * 3] + p[1] * x_data[i * 3 + 1] + p[2] * x_data[i * 3 + 2];
                acc += eta * y_data[i] - eta.softplus();
            }
            let sd = p[3].exp();
            let b_sq = p[0].square() + p[1].square() + p[2].square();
            acc - b_sq / (sd.square() * 2.0) - p[3] * 3.0
        },
        &pt,
    )
    .expect("HyperDual reference");

    assert_close(v_g, v_hd, 1e-12, "graph vs HyperDual val");
    assert_close(v_hvp, v_hd, 1e-12, "hvp val");
    for i in 0..4 {
        assert_close(g_vec[i], g_hd[i], 1e-12, "graph vs HyperDual grad");
        let mut expected_hv = 0.0;
        for j in 0..4 {
            assert_close(
                h_mat[(i, j)],
                h_hd[(i, j)],
                1e-10,
                "graph vs HyperDual hess",
            );
            expected_hv += h_hd[(i, j)] * tangent[j];
        }
        assert_close(hv[i], expected_hv, 1e-10, "HVP vs H*v");
    }
}

#[test]
fn cholesky_logdet_and_quad_graph_matches_analytic_inverse() {
    let mut gb = GraphBuilder::new();
    let a_vars = gb.params("A", lower_tri_len(3));
    let d_vars = gb.params("d", 3);
    let (logdet, quad) = gb
        .cholesky_logdet_and_quad(3, &a_vars, &d_vars)
        .expect("cholesky_logdet_and_quad");
    let out = gb.add(logdet, quad);
    let graph = gb.compile(out).expect("compile");
    let mut ws = graph.new_workspace();

    let a_packed = [4.0, 0.8, 3.0, -0.4, 0.5, 2.5];
    let d = [1.2, -0.6, 0.9];
    let mut pt = a_packed.to_vec();
    pt.extend_from_slice(&d);

    let (val, grad) = graph.eval_value_and_grad(&pt, &mut ws).expect("eval");
    let a_mat = mat_from_row_major(&[4.0, 0.8, -0.4, 0.8, 3.0, 0.5, -0.4, 0.5, 2.5], 3, 3)
        .expect("SPD mat");
    let chol = CholeskySolver::factor(a_mat.as_ref()).expect("Cholesky");
    let a_inv = chol.inverse().expect("invertible test matrix");

    let mut q_exact = 0.0;
    let mut a_inv_d = [0.0; 3];
    for i in 0..3 {
        for j in 0..3 {
            a_inv_d[i] += a_inv[(i, j)] * d[j];
        }
        q_exact += d[i] * a_inv_d[i];
    }
    assert_close(val, chol.log_det() + q_exact, 1e-13, "logdet + quad val");
    for i in 0..3 {
        assert_close(grad[6 + i], 2.0 * a_inv_d[i], 1e-12, "d/dd (d^T A^{-1} d)");
        for j in 0..=i {
            let idx = lower_tri_index(i, j);
            let deriv = a_inv[(i, j)] - a_inv_d[i] * a_inv_d[j];
            let expected = if i == j { deriv } else { 2.0 * deriv };
            assert_close(
                grad[idx],
                expected,
                1e-12,
                "d/dA_ij (log|A| + d^T A^{-1} d)",
            );
        }
    }
}
