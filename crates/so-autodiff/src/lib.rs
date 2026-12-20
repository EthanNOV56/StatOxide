//! Pure-Rust forward-mode dual/hyper-dual numbers and compiled static
//! reverse-mode automatic differentiation graph for StatOxide.
//!
//! `so-autodiff` powers gradient- and Hessian-informed statistical inference across
//! `so-optim`, custom MLE estimators, and `so-bayes` (NUTS/HMC, ADVI, Pathfinder,
//! and Laplace approximation):
//!
//! - [`dual`]: [`Dual`] (exact first derivatives) and [`HyperDual`] (exact mixed
//!   second partial derivatives) arithmetic with tail-stable special-function
//!   derivatives delegated to `so-special`.
//! - [`graph`]: [`GraphBuilder`] -> [`CompiledGraph`] static tape with constant
//!   folding, dead-code elimination, zero-allocation [`EvalWorkspace`], fused
//!   vector/Cholesky/likelihood primitives, and exact Forward-over-Reverse HVP.
//! - [`backend`]: [`ComputeBackend`] trait and zero-overhead [`CpuBackend`].

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod backend;
pub mod dual;
pub mod graph;

pub use backend::{ComputeBackend, CpuBackend};
pub use dual::{Dual, HyperDual, forward_grad, forward_hessian, forward_value_grad_hessian};
pub use graph::{CompiledGraph, EvalWorkspace, GraphBuilder, Var, lower_tri_index, lower_tri_len};

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use so_core::SoError;
    use so_linalg::{CholeskySolver, Mat, mat_from_row_major};

    use super::*;

    fn assert_close(got: f64, expected: f64, tol: f64, ctx: &str) {
        assert!(
            got.is_finite() && expected.is_finite(),
            "{ctx}: non-finite comparison got={got}, expected={expected}"
        );
        let scale = expected.abs().max(1.0);
        let err = (got - expected).abs();
        assert!(
            err <= tol * scale,
            "{ctx}: got={got:.16e}, expected={expected:.16e}, err={err:.3e}, tol={:.3e}",
            tol * scale
        );
    }

    /// 4-point central finite difference with $O(h^4)$ truncation error ($\sim 10^{-12}$ accuracy).
    fn central_fd_grad<F>(mut f: F, x: &[f64], h: f64) -> Vec<f64>
    where
        F: FnMut(&[f64]) -> f64,
    {
        let mut pt = x.to_vec();
        let mut grad = vec![0.0_f64; x.len()];
        for i in 0..x.len() {
            let x0 = x[i];
            pt[i] = x0 + 2.0 * h;
            let fp2 = f(&pt);
            pt[i] = x0 + h;
            let fp1 = f(&pt);
            pt[i] = x0 - h;
            let fm1 = f(&pt);
            pt[i] = x0 - 2.0 * h;
            let fm2 = f(&pt);
            pt[i] = x0;
            grad[i] = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h);
        }
        grad
    }

    /// Helper: compute HyperDual 3x3 Cholesky logdet directly for independent reference verification.
    fn hyperdual_cholesky_logdet_3x3(a: &[HyperDual]) -> HyperDual {
        let l00 = a[lower_tri_index(0, 0)].sqrt();
        let l10 = a[lower_tri_index(1, 0)] / l00;
        let l11 = (a[lower_tri_index(1, 1)] - l10.square()).sqrt();
        let l20 = a[lower_tri_index(2, 0)] / l00;
        let l21 = (a[lower_tri_index(2, 1)] - l20 * l10) / l11;
        let l22 = (a[lower_tri_index(2, 2)] - l20.square() - l21.square()).sqrt();
        (l00.ln() + l11.ln() + l22.ln()) * 2.0
    }

    /// Helper: compute HyperDual 3x3 Cholesky quadratic form $d^\top A^{-1} d$.
    fn hyperdual_cholesky_quad_3x3(a: &[HyperDual], d: &[HyperDual]) -> HyperDual {
        let l00 = a[lower_tri_index(0, 0)].sqrt();
        let l10 = a[lower_tri_index(1, 0)] / l00;
        let l11 = (a[lower_tri_index(1, 1)] - l10.square()).sqrt();
        let l20 = a[lower_tri_index(2, 0)] / l00;
        let l21 = (a[lower_tri_index(2, 1)] - l20 * l10) / l11;
        let l22 = (a[lower_tri_index(2, 2)] - l20.square() - l21.square()).sqrt();

        let z0 = d[0] / l00;
        let z1 = (d[1] - l10 * z0) / l11;
        let z2 = (d[2] - l20 * z0 - l21 * z1) / l22;
        z0.square() + z1.square() + z2.square()
    }

    #[test]
    fn dual_and_hyperdual_all_elementary_and_special_ops() {
        type DualFn = fn(Dual) -> Dual;
        type HyperFn = fn(HyperDual) -> HyperDual;

        let cases: &[(&str, f64, DualFn, HyperFn)] = &[
            ("abs_pos", 1.7, Dual::abs, HyperDual::abs),
            ("abs_neg", -1.7, Dual::abs, HyperDual::abs),
            ("recip", 2.3, Dual::recip, HyperDual::recip),
            ("square", -1.4, Dual::square, HyperDual::square),
            ("sqrt", 2.7, Dual::sqrt, HyperDual::sqrt),
            ("powf", 1.8, |x| x.powf(2.75), |x| x.powf(2.75)),
            ("powi_pos", 1.6, |x| x.powi(4), |x| x.powi(4)),
            ("powi_neg", 1.6, |x| x.powi(-3), |x| x.powi(-3)),
            ("exp", 0.9, Dual::exp, HyperDual::exp),
            ("exp_m1", 0.05, Dual::exp_m1, HyperDual::exp_m1),
            ("ln", 2.4, Dual::ln, HyperDual::ln),
            ("ln_1p", 0.25, Dual::ln_1p, HyperDual::ln_1p),
            ("sin", 0.7, Dual::sin, HyperDual::sin),
            ("cos", 0.7, Dual::cos, HyperDual::cos),
            ("tan", 0.6, Dual::tan, HyperDual::tan),
            ("sinh", 0.8, Dual::sinh, HyperDual::sinh),
            ("cosh", 0.8, Dual::cosh, HyperDual::cosh),
            ("tanh", 0.8, Dual::tanh, HyperDual::tanh),
            ("asin", 0.45, Dual::asin, HyperDual::asin),
            ("acos", 0.45, Dual::acos, HyperDual::acos),
            ("atan", 1.2, Dual::atan, HyperDual::atan),
            ("softplus_pos", 1.8, Dual::softplus, HyperDual::softplus),
            ("softplus_neg", -2.5, Dual::softplus, HyperDual::softplus),
            ("expit_pos", 1.3, Dual::expit, HyperDual::expit),
            ("expit_neg", -1.9, Dual::expit, HyperDual::expit),
            ("logit", 0.37, Dual::logit, HyperDual::logit),
            ("lgamma", 3.4, Dual::lgamma, HyperDual::lgamma),
            ("digamma", 3.4, Dual::digamma, HyperDual::digamma),
            ("erf", 0.85, Dual::erf, HyperDual::erf),
            ("erfc", 0.85, Dual::erfc, HyperDual::erfc),
            ("norm_cdf", -0.65, Dual::norm_cdf, HyperDual::norm_cdf),
            ("log_ndtr_pos", 1.4, Dual::log_ndtr, HyperDual::log_ndtr),
            ("log_ndtr_neg", -3.2, Dual::log_ndtr, HyperDual::log_ndtr),
            (
                "log_norm_sf",
                2.1,
                Dual::log_norm_sf,
                HyperDual::log_norm_sf,
            ),
        ];

        for &(name, x0, fd_op, hd_op) in cases {
            let d = fd_op(Dual::variable(x0));
            let hd = hd_op(HyperDual::new(x0, 1.0, 1.0, 0.0));
            let fd1 = central_fd_grad(|p| fd_op(Dual::constant(p[0])).val, &[x0], 1e-4)[0];
            let fd2 = central_fd_grad(|p| fd_op(Dual::variable(p[0])).deriv, &[x0], 1e-4)[0];

            assert_close(d.val, hd.val, 1e-13, &format!("{name} val"));
            assert_close(d.deriv, fd1, 1e-10, &format!("{name} Dual deriv vs FD"));
            assert_close(hd.d1, d.deriv, 1e-13, &format!("{name} HyperDual d1"));
            assert_close(hd.d2, d.deriv, 1e-13, &format!("{name} HyperDual d2"));
            assert_close(hd.d12, fd2, 1e-10, &format!("{name} HyperDual d12 vs FD"));
        }

        // Binary arithmetic, f64 interop, and general power a^b
        let x = [1.8, 2.3];
        let (val, grad, hess) = forward_value_grad_hessian(
            |p| (p[0].pow(p[1]) + 2.5 * p[0] / (p[1] + 1.0)) - (3.0 - p[0] * p[1]),
            &x,
        )
        .unwrap();
        let (val_d, grad_d) = forward_grad(
            |p| (p[0].pow(p[1]) + 2.5 * p[0] / (p[1] + 1.0)) - (3.0 - p[0] * p[1]),
            &x,
        )
        .unwrap();
        assert_close(val, val_d, 1e-14, "binary val");
        for (&g1, &g2) in grad.iter().zip(grad_d.iter()) {
            assert_close(g1, g2, 1e-13, "binary grad");
        }
        let h_fd = forward_hessian(
            |p| (p[0].pow(p[1]) + 2.5 * p[0] / (p[1] + 1.0)) - (3.0 - p[0] * p[1]),
            &x,
        )
        .unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert_close(hess[(i, j)], h_fd[(i, j)], 1e-14, "forward_hessian parity");
            }
        }
    }

    #[test]
    fn log_ndtr_extreme_left_tail_is_accurate_and_finite() {
        // At x = -40:
        // ln Phi(-t) ~ -t^2/2 - 0.5*ln(2*pi) - ln(t) - 1/t^2 + 5/(2 t^4)
        // d/dx ln Phi(-t) = t + 1/t - 2/t^3 + 10/t^5 - 74/t^7
        // d^2/dx^2 ln Phi(-t) = -(1 - 1/t^2 + 6/t^4 - 50/t^6 + 518/t^8)
        for &t in &[40.0_f64, 150.0, 1000.0] {
            let x = -t;
            let expected_val = -0.5 * t * t - 0.5 * (2.0 * PI).ln() - t.ln() - 1.0 / (t * t)
                + 2.5 / t.powi(4)
                - (37.0 / 3.0) / t.powi(6);
            let expected_d1 = t + 1.0 / t - 2.0 / t.powi(3) + 10.0 / t.powi(5) - 74.0 / t.powi(7);
            let expected_d2 =
                -(1.0 - 1.0 / (t * t) + 6.0 / t.powi(4) - 50.0 / t.powi(6) + 518.0 / t.powi(8));

            let d = Dual::variable(x).log_ndtr();
            assert!(d.is_finite(), "Dual::log_ndtr({x}) must be finite");
            assert_close(d.val, expected_val, 1e-11, "Dual::log_ndtr tail val");
            assert_close(d.deriv, expected_d1, 1e-11, "Dual::log_ndtr tail deriv");

            let hd = HyperDual::new(x, 1.0, 1.0, 0.0).log_ndtr();
            assert!(hd.is_finite(), "HyperDual::log_ndtr({x}) must be finite");
            assert_close(hd.d12, expected_d2, 1e-10, "HyperDual::log_ndtr tail d2");

            // Also verify through CompiledGraph eval_value_and_grad and eval_hvp!
            let mut gb = GraphBuilder::new();
            let xv = gb.param("x");
            let out = gb.log_ndtr(xv);
            let graph = gb.compile(out).unwrap();
            let mut ws = graph.new_workspace();
            let (v, g) = graph.eval_value_and_grad(&[x], &mut ws).unwrap();
            assert_close(v, expected_val, 1e-11, "graph log_ndtr tail val");
            assert_close(g[0], expected_d1, 1e-11, "graph log_ndtr tail grad");

            let (vh, gh, hv) = graph.eval_hvp(&[x], &[1.0], &mut ws).unwrap();
            assert_close(vh, expected_val, 1e-11, "graph log_ndtr tail hvp val");
            assert_close(gh[0], expected_d1, 1e-11, "graph log_ndtr tail hvp grad");
            assert_close(hv[0], expected_d2, 1e-10, "graph log_ndtr tail hvp d2");
        }
    }

    #[test]
    fn compiled_graph_all_scalar_ops_match_dual_and_fd() {
        let mut gb = GraphBuilder::new();
        let x = gb.param("x");
        let y = gb.param("y");
        let p = gb.param("p"); // in (0, 1) for logit

        // Exercise every single scalar op in one connected DAG.
        let c03 = gb.constant(0.3);
        let c05 = gb.constant(0.5);
        let c10 = gb.constant(1.0);
        let c12 = gb.constant(1.2);
        let c15 = gb.constant(1.5);
        let c20 = gb.constant(2.0);
        let c25 = gb.constant(2.5);
        let c30 = gb.constant(3.0);

        let x_sq = gb.square(x);
        let t1 = gb.add(x, y);
        let t2 = gb.sub(x, y);
        let neg_t2 = gb.neg(t2);
        let t3 = gb.mul(t1, neg_t2);

        let abs_y = gb.abs(y);
        let abs_y_p = gb.add(abs_y, c15);
        let t4 = gb.div(x_sq, abs_y_p);

        let x_sq_p2 = gb.add(x_sq, c20);
        let t5 = gb.sqrt(x_sq_p2);

        let x_03 = gb.mul(x, c03);
        let t6 = gb.exp(x_03);

        let exp_y = gb.exp(y);
        let exp_y_p1 = gb.add(exp_y, c10);
        let t7 = gb.ln(exp_y_p1);

        let p_05 = gb.mul(p, c05);
        let t8 = gb.ln_1p(p_05);

        let x_p3 = gb.add(x, c30);
        let t9 = gb.pow_const(x_p3, 2.4);

        let x_sq_p12 = gb.add(x_sq, c12);
        let t10 = gb.pow(x_sq_p12, y);

        let sin_x = gb.sin(x);
        let cos_y = gb.cos(y);
        let t11 = gb.add(sin_x, cos_y);

        let xy = gb.mul(x, y);
        let t12 = gb.tanh(xy);

        let t13 = gb.softplus(t2);
        let t14 = gb.expit(t1);
        let t15 = gb.logit(p);

        let x_sq_p25 = gb.add(x_sq, c25);
        let t16 = gb.lgamma(x_sq_p25);

        let x_m2 = gb.sub(x, c20);
        let t17 = gb.log_ndtr(x_m2);

        let y_p1 = gb.add(y, c10);
        let t18 = gb.log_norm_sf(y_p1);

        let out = gb.sum(&[
            t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18,
        ]);
        let graph = gb.compile(out).unwrap();
        let mut ws = graph.new_workspace();

        let eval_dual = |v: &[Dual]| -> Dual {
            let (x, y, p) = (v[0], v[1], v[2]);
            let t3 = (x + y) * -(x - y);
            let t4 = x.square() / (y.abs() + 1.5);
            let t5 = (x.square() + 2.0).sqrt();
            let t6 = (x * 0.3).exp();
            let t7 = (y.exp() + 1.0).ln();
            let t8 = (p * 0.5).ln_1p();
            let t9 = (x + 3.0).powf(2.4);
            let t10 = (x.square() + 1.2).pow(y);
            let t11 = x.sin() + y.cos();
            let t12 = (x * y).tanh();
            let t13 = (x - y).softplus();
            let t14 = (x + y).expit();
            let t15 = p.logit();
            let t16 = (x.square() + 2.5).lgamma();
            let t17 = (x - 2.0).log_ndtr();
            let t18 = (y + 1.0).log_norm_sf();
            t3 + t4 + t5 + t6 + t7 + t8 + t9 + t10 + t11 + t12 + t13 + t14 + t15 + t16 + t17 + t18
        };
        let eval_hd = |v: &[HyperDual]| -> HyperDual {
            let (x, y, p) = (v[0], v[1], v[2]);
            let t3 = (x + y) * -(x - y);
            let t4 = x.square() / (y.abs() + 1.5);
            let t5 = (x.square() + 2.0).sqrt();
            let t6 = (x * 0.3).exp();
            let t7 = (y.exp() + 1.0).ln();
            let t8 = (p * 0.5).ln_1p();
            let t9 = (x + 3.0).powf(2.4);
            let t10 = (x.square() + 1.2).pow(y);
            let t11 = x.sin() + y.cos();
            let t12 = (x * y).tanh();
            let t13 = (x - y).softplus();
            let t14 = (x + y).expit();
            let t15 = p.logit();
            let t16 = (x.square() + 2.5).lgamma();
            let t17 = (x - 2.0).log_ndtr();
            let t18 = (y + 1.0).log_norm_sf();
            t3 + t4 + t5 + t6 + t7 + t8 + t9 + t10 + t11 + t12 + t13 + t14 + t15 + t16 + t17 + t18
        };

        let pt = [0.75, -0.45, 0.32];
        let (g_val, g_grad) = graph.eval_value_and_grad(&pt, &mut ws).unwrap();
        let (d_val, d_grad) = forward_grad(eval_dual, &pt).unwrap();
        let mut fd_ws = graph.new_workspace();
        let fd_grad = central_fd_grad(|z| graph.eval_value(z, &mut fd_ws).unwrap(), &pt, 1e-4);

        assert_close(g_val, d_val, 1e-12, "all scalar ops val");
        for i in 0..3 {
            assert_close(g_grad[i], d_grad[i], 1e-12, "all scalar ops grad vs Dual");
            assert_close(g_grad[i], fd_grad[i], 1e-10, "all scalar ops grad vs FD");
        }

        let (h_val, h_grad, h_mat) = graph.eval_hessian(&pt, &mut ws).unwrap();
        let (hd_val, hd_grad, hd_mat) = forward_value_grad_hessian(eval_hd, &pt).unwrap();
        assert_close(h_val, hd_val, 1e-12, "all scalar ops hess val");
        for i in 0..3 {
            assert_close(h_grad[i], hd_grad[i], 1e-12, "all scalar ops hess grad");
            for j in 0..3 {
                assert_close(
                    h_mat[(i, j)],
                    hd_mat[(i, j)],
                    1e-10,
                    &format!("all scalar ops hess ({i},{j})"),
                );
            }
        }
    }

    #[test]
    fn fused_vector_and_quad_form_primitives_match_dual_and_fd() {
        let mut gb = GraphBuilder::new();
        let u = gb.params("u", 3);
        let v = gb.params("v", 3);

        // SPD covariance Sigma = L L^T
        let sigma_mat =
            mat_from_row_major(&[4.0, 1.2, -0.6, 1.2, 3.0, 0.8, -0.6, 0.8, 2.5], 3, 3).unwrap();
        let chol = CholeskySolver::factor(sigma_mat.as_ref()).unwrap();
        let l_ref = chol.lower_factor();

        let lse = gb.logsumexp(&u);
        let dp = gb.dot(&u, &v).unwrap();
        let lc = gb.linear_combination(&[1.5, -2.0, 0.75], &v).unwrap();
        let qf = gb.quad_form_inv_chol(&u, l_ref).unwrap();
        let out = gb.sum(&[lse, dp, lc, qf]);

        let graph = gb.compile(out).unwrap();
        let mut ws = graph.new_workspace();

        let pt = [0.6, -1.1, 2.3, -0.4, 0.9, 1.2];
        let (val, grad) = graph.eval_value_and_grad(&pt, &mut ws).unwrap();

        let sigma_inv = chol.inverse().expect("invertible test matrix");
        let eval_dual = |p: &[Dual]| -> Dual {
            let max_u = p[0].val.max(p[1].val).max(p[2].val);
            let lse = Dual::constant(max_u)
                + ((p[0] - max_u).exp() + (p[1] - max_u).exp() + (p[2] - max_u).exp()).ln();
            let dp = p[0] * p[3] + p[1] * p[4] + p[2] * p[5];
            let lc = p[3] * 1.5 - p[4] * 2.0 + p[5] * 0.75;
            let mut qf = Dual::constant(0.0);
            for i in 0..3 {
                for j in 0..3 {
                    qf += p[i] * p[j] * sigma_inv[(i, j)];
                }
            }
            lse + dp + lc + qf
        };
        let eval_hd = |p: &[HyperDual]| -> HyperDual {
            let max_u = p[0].val.max(p[1].val).max(p[2].val);
            let lse = HyperDual::constant(max_u)
                + ((p[0] - max_u).exp() + (p[1] - max_u).exp() + (p[2] - max_u).exp()).ln();
            let dp = p[0] * p[3] + p[1] * p[4] + p[2] * p[5];
            let lc = p[3] * 1.5 - p[4] * 2.0 + p[5] * 0.75;
            let mut qf = HyperDual::constant(0.0);
            for i in 0..3 {
                for j in 0..3 {
                    qf += p[i] * p[j] * sigma_inv[(i, j)];
                }
            }
            lse + dp + lc + qf
        };

        let (d_val, d_grad) = forward_grad(eval_dual, &pt).unwrap();
        let mut fd_ws = graph.new_workspace();
        let fd_grad = central_fd_grad(|z| graph.eval_value(z, &mut fd_ws).unwrap(), &pt, 1e-4);

        assert_close(val, d_val, 1e-12, "fused vector val");
        for i in 0..6 {
            assert_close(grad[i], d_grad[i], 1e-12, "fused vector grad vs Dual");
            assert_close(grad[i], fd_grad[i], 1e-10, "fused vector grad vs FD");
        }

        let (_, _, h_graph) = graph.eval_hessian(&pt, &mut ws).unwrap();
        let h_hd = forward_hessian(eval_hd, &pt).unwrap();
        for i in 0..6 {
            for j in 0..6 {
                assert_close(
                    h_graph[(i, j)],
                    h_hd[(i, j)],
                    1e-10,
                    &format!("fused vector hess ({i},{j})"),
                );
            }
        }
    }

    #[test]
    fn sym_cholesky_logdet_and_quad_match_exact_inverse_fd_and_hyperdual() {
        let mut gb = GraphBuilder::new();
        let cov_lower = gb.params("A", lower_tri_len(3));
        let diff = gb.params("d", 3);
        let (logdet, quad) = gb.cholesky_logdet_and_quad(3, &cov_lower, &diff).unwrap();
        // Negative MVN log-density kernel: 0.5 * (log|A| + d^T A^{-1} d)
        let sum = gb.add(logdet, quad);
        let half = gb.constant(0.5);
        let out = gb.mul(half, sum);

        let graph = gb.compile(out).unwrap();
        let mut ws = graph.new_workspace();

        // Packed lower triangle of SPD 3x3 matrix:
        // [ 4.5,  0.9, -0.5]
        // [ 0.9,  3.2,  0.7]
        // [-0.5,  0.7,  2.8]
        let a_lower = [4.5, 0.9, 3.2, -0.5, 0.7, 2.8];
        let d_vec = [1.1, -0.8, 0.6];
        let mut pt = Vec::new();
        pt.extend_from_slice(&a_lower);
        pt.extend_from_slice(&d_vec);

        // Verify standalone sym_cholesky_logdet gradient equals A^{-1} (diag) and 2*A^{-1} (off-diag)
        let mut gb_ld = GraphBuilder::new();
        let a_vars = gb_ld.params("A", lower_tri_len(3));
        let ld_var = gb_ld.sym_cholesky_logdet(3, &a_vars).unwrap();
        let g_ld = gb_ld.compile(ld_var).unwrap();
        let mut ws_ld = g_ld.new_workspace();
        let (ld_val, ld_grad) = g_ld.eval_value_and_grad(&a_lower, &mut ws_ld).unwrap();

        let a_mat =
            mat_from_row_major(&[4.5, 0.9, -0.5, 0.9, 3.2, 0.7, -0.5, 0.7, 2.8], 3, 3).unwrap();
        let chol = CholeskySolver::factor(a_mat.as_ref()).unwrap();
        let a_inv = chol.inverse().expect("invertible test matrix");
        assert_close(ld_val, chol.log_det(), 1e-13, "cholesky log_det parity");
        for i in 0..3 {
            for j in 0..=i {
                let idx = lower_tri_index(i, j);
                let expected = if i == j {
                    a_inv[(i, i)]
                } else {
                    2.0 * a_inv[(i, j)]
                };
                assert_close(
                    ld_grad[idx],
                    expected,
                    1e-12,
                    &format!("sym_cholesky_logdet grad ({i},{j})"),
                );
            }
        }

        // Verify full MVN kernel value, gradient vs FD, and Hessian vs HyperDual!
        let (val, grad) = graph.eval_value_and_grad(&pt, &mut ws).unwrap();
        let mut fd_ws = graph.new_workspace();
        let fd_grad = central_fd_grad(|z| graph.eval_value(z, &mut fd_ws).unwrap(), &pt, 1e-4);
        for i in 0..9 {
            assert_close(
                grad[i],
                fd_grad[i],
                1e-10,
                &format!("cholesky mvn grad[{i}]"),
            );
        }

        let (h_val, h_grad, h_graph) = graph.eval_hessian(&pt, &mut ws).unwrap();
        let (hd_val, hd_grad, h_hd) = forward_value_grad_hessian(
            |p| {
                let ld = hyperdual_cholesky_logdet_3x3(&p[..6]);
                let q = hyperdual_cholesky_quad_3x3(&p[..6], &p[6..9]);
                (ld + q) * 0.5
            },
            &pt,
        )
        .unwrap();

        assert_close(val, hd_val, 1e-12, "cholesky mvn val vs HyperDual");
        assert_close(h_val, hd_val, 1e-12, "cholesky mvn hess val");
        for i in 0..9 {
            assert_close(
                h_grad[i],
                hd_grad[i],
                1e-12,
                "cholesky mvn grad vs HyperDual",
            );
            for j in 0..9 {
                assert_close(
                    h_graph[(i, j)],
                    h_hd[(i, j)],
                    1e-10,
                    &format!("cholesky mvn hess ({i},{j})"),
                );
            }
        }
    }

    #[test]
    fn hvp_and_hessian_match_hyperdual_on_rosenbrock_logistic_and_hierarchical_normal() {
        // 1. 4D Rosenbrock function
        {
            let mut gb = GraphBuilder::new();
            let x = gb.params("x", 4);
            let mut terms = Vec::new();
            let c1 = gb.constant(1.0);
            let c100 = gb.constant(100.0);
            for i in 0..3 {
                let t1 = gb.sub(c1, x[i]);
                let xi_sq = gb.square(x[i]);
                let t2 = gb.sub(x[i + 1], xi_sq);
                let s1 = gb.square(t1);
                let t2_sq = gb.square(t2);
                let s2 = gb.mul(c100, t2_sq);
                let term = gb.add(s1, s2);
                terms.push(term);
            }
            let out = gb.sum(&terms);
            let graph = gb.compile(out).unwrap();
            let mut ws = graph.new_workspace();

            let pt = [-1.2, 0.8, 1.3, -0.5];
            let tangent = [0.3, -0.7, 1.1, 0.4];
            let (v_hvp, g_hvp_ref, hv_ref) = graph.eval_hvp(&pt, &tangent, &mut ws).unwrap();
            let g_hvp = g_hvp_ref.to_vec();
            let hv = hv_ref.to_vec();
            let (v_h, g_h, h_graph) = graph.eval_hessian(&pt, &mut ws).unwrap();
            let (v_hd, g_hd, h_hd) = forward_value_grad_hessian(
                |p| {
                    let mut acc = HyperDual::constant(0.0);
                    for i in 0..3 {
                        acc += (1.0 - p[i]).square() + (p[i + 1] - p[i].square()).square() * 100.0;
                    }
                    acc
                },
                &pt,
            )
            .unwrap();

            assert_close(v_hvp, v_hd, 1e-12, "Rosenbrock hvp val");
            assert_close(v_h, v_hd, 1e-12, "Rosenbrock hess val");
            for i in 0..4 {
                assert_close(g_hvp[i], g_hd[i], 1e-12, "Rosenbrock hvp grad");
                assert_close(g_h[i], g_hd[i], 1e-12, "Rosenbrock hess grad");
                let mut exact_hv = 0.0;
                for j in 0..4 {
                    assert_close(h_graph[(i, j)], h_hd[(i, j)], 1e-10, "Rosenbrock hess");
                    exact_hv += h_hd[(i, j)] * tangent[j];
                }
                assert_close(hv[i], exact_hv, 1e-10, "Rosenbrock HVP vs H*v");
            }
        }

        // 2. Bayesian logistic regression log-posterior (fused likelihood + Gaussian prior)
        {
            let x_data = [
                1.0, -1.2, 0.5, 1.0, 0.4, -0.8, 1.0, 1.5, 1.1, 1.0, -0.3, 0.9, 1.0, 0.8, -1.3, 1.0,
                -1.6, -0.2,
            ];
            let y_data = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0];
            let x_mat = mat_from_row_major(&x_data, 6, 3).unwrap();

            let mut gb = GraphBuilder::new();
            let beta = gb.params("beta", 3);
            let ll = gb
                .linear_bernoulli_logit_logpmf_sum(&beta, x_mat.as_ref(), &y_data)
                .unwrap();
            let b_sq = gb.dot(&beta, &beta).unwrap();
            let neg_eighth = gb.constant(-0.125);
            let prior = gb.mul(neg_eighth, b_sq); // N(0, 2^2) kernel
            let out = gb.add(ll, prior);
            let graph = gb.compile(out).unwrap();
            let mut ws = graph.new_workspace();

            let pt = [0.25, -0.6, 0.85];
            let (_, _, h_graph) = graph.eval_hessian(&pt, &mut ws).unwrap();
            let (hd_val, hd_grad, h_hd) = forward_value_grad_hessian(
                |b| {
                    let mut acc = HyperDual::constant(0.0);
                    for i in 0..6 {
                        let eta = b[0] * x_data[i * 3]
                            + b[1] * x_data[i * 3 + 1]
                            + b[2] * x_data[i * 3 + 2];
                        acc += eta * y_data[i] - eta.softplus();
                    }
                    acc - (b[0].square() + b[1].square() + b[2].square()) * 0.125
                },
                &pt,
            )
            .unwrap();

            let (val, grad) = graph.eval_value_and_grad(&pt, &mut ws).unwrap();
            assert_close(val, hd_val, 1e-12, "logistic val");
            for i in 0..3 {
                assert_close(grad[i], hd_grad[i], 1e-12, "logistic grad");
                for j in 0..3 {
                    assert_close(h_graph[(i, j)], h_hd[(i, j)], 1e-10, "logistic hess");
                }
            }
        }

        // 3. Hierarchical normal log-posterior combining normal_logpdf_sum +
        //    linear_normal_logpdf_sum + log-scale reparameterization
        {
            let group_obs = [1.2, 1.8, 0.9, 2.4, 1.5, 2.1, 1.1, 1.9];
            let x_data = [1.0, 0.5, 1.0, -0.7, 1.0, 1.3, 1.0, 0.2, 1.0, -1.1, 1.0, 0.8];
            let y_reg = [2.1, 0.8, 3.4, 1.7, 0.3, 2.6];
            let x_mat = mat_from_row_major(&x_data, 6, 2).unwrap();

            let mut gb = GraphBuilder::new();
            let mu_0 = gb.param("mu_0");
            let log_tau = gb.param("log_tau");
            let beta = gb.params("beta", 2);
            let log_sigma = gb.param("log_sigma");

            let tau = gb.exp(log_tau);
            let sigma = gb.exp(log_sigma);

            let ll_group = gb.normal_logpdf_sum(mu_0, tau, &group_obs).unwrap();
            let ll_reg = gb
                .linear_normal_logpdf_sum(&beta, sigma, x_mat.as_ref(), &y_reg)
                .unwrap();

            // Hierarchical prior: beta_0 ~ N(mu_0, tau^2), weakly informative hyperpriors
            let diff_b0 = gb.sub(beta[0], mu_0);
            let ln_tau = gb.ln(tau);
            let neg_ln_tau = gb.neg(ln_tau);
            let diff_b0_sq = gb.square(diff_b0);
            let c2 = gb.constant(2.0);
            let tau_sq = gb.square(tau);
            let two_tau_sq = gb.mul(c2, tau_sq);
            let quad_b0 = gb.div(diff_b0_sq, two_tau_sq);
            let prior_b0 = gb.sub(neg_ln_tau, quad_b0);

            let mu0_sq = gb.square(mu_0);
            let lt_sq = gb.square(log_tau);
            let b1_sq = gb.square(beta[1]);
            let ls_sq = gb.square(log_sigma);
            let sum_sq = gb.sum(&[mu0_sq, lt_sq, b1_sq, ls_sq]);
            let neg_half = gb.constant(-0.5);
            let prior_hyper = gb.mul(neg_half, sum_sq);
            let out = gb.sum(&[ll_group, ll_reg, prior_b0, prior_hyper]);
            let graph = gb.compile(out).unwrap();
            let mut ws = graph.new_workspace();

            let pt = [1.4, -0.35, 1.5, 1.1, -0.6];
            let (val, grad_ref) = graph.eval_value_and_grad(&pt, &mut ws).unwrap();
            let grad = grad_ref.to_vec();
            let mut fd_ws = graph.new_workspace();
            let fd_grad = central_fd_grad(|z| graph.eval_value(z, &mut fd_ws).unwrap(), &pt, 1e-4);
            let (_, _, h_graph) = graph.eval_hessian(&pt, &mut ws).unwrap();

            let half_ln_2pi = 0.5 * (2.0 * PI).ln();
            let (hd_val, hd_grad, h_hd) = forward_value_grad_hessian(
                |p| {
                    let (mu_0, log_tau, b0, b1, log_sigma) = (p[0], p[1], p[2], p[3], p[4]);
                    let tau = log_tau.exp();
                    let sigma = log_sigma.exp();

                    let mut ll_g = HyperDual::constant(0.0);
                    for &y in &group_obs {
                        ll_g -= tau.ln() + half_ln_2pi + (mu_0 - y).square() / (tau.square() * 2.0);
                    }
                    let mut ll_r = HyperDual::constant(0.0);
                    for i in 0..6 {
                        let pred = b0 * x_data[i * 2] + b1 * x_data[i * 2 + 1];
                        ll_r -= sigma.ln()
                            + half_ln_2pi
                            + (pred - y_reg[i]).square() / (sigma.square() * 2.0);
                    }
                    let prior_b0 = -tau.ln() - (b0 - mu_0).square() / (tau.square() * 2.0);
                    let prior_h =
                        -(mu_0.square() + log_tau.square() + b1.square() + log_sigma.square())
                            * 0.5;
                    ll_g + ll_r + prior_b0 + prior_h
                },
                &pt,
            )
            .unwrap();

            assert_close(val, hd_val, 1e-12, "hierarchical normal val");
            for i in 0..5 {
                assert_close(grad[i], hd_grad[i], 1e-11, "hierarchical normal grad vs HD");
                assert_close(grad[i], fd_grad[i], 1e-10, "hierarchical normal grad vs FD");
                for j in 0..5 {
                    assert_close(
                        h_graph[(i, j)],
                        h_hd[(i, j)],
                        1e-10,
                        &format!("hierarchical normal hess ({i},{j})"),
                    );
                }
            }
        }
    }

    #[test]
    fn dead_code_elimination_constant_folding_data_slots_and_zero_realloc_workspace() {
        let mut gb = GraphBuilder::new();
        let x = gb.param("x");
        let unused_y = gb.param("unused_y");
        let scale = gb.data_slot("scale", 2.0);

        // Constant subtree that folds completely to a single constant (2 + 3)^2 = 25.0
        let c2 = gb.constant(2.0);
        let c3 = gb.constant(3.0);
        let c5 = gb.add(c2, c3);
        let c25 = gb.square(c5);

        // Dead subtree referencing unused_y
        let _dead1 = gb.exp(unused_y);
        let dead_xy = gb.mul(x, unused_y);
        let _dead2 = gb.sin(dead_xy);

        // Live output: scale * x^2 + 25.0
        let x2 = gb.square(x);
        let scaled = gb.mul(scale, x2);
        let out = gb.add(scaled, c25);

        assert!(gb.n_builder_nodes() >= 12);
        let mut graph = gb.compile(out).unwrap();

        // Parameter count stays 2 (stable indices), while live nodes collapse to 6:
        // [Param(0), DataSlot(0), Const(25.0), Square(x), Mul(scale, x^2), Add(..., 25.0)]
        assert_eq!(graph.n_params(), 2);
        assert_eq!(graph.param_names(), &["x", "unused_y"]);
        assert_eq!(graph.n_nodes(), 6);
        assert_eq!(graph.n_data_slots(), 1);
        assert_eq!(graph.data_slot_names(), &["scale"]);

        let mut ws = graph.new_workspace();
        let caps_before = ws.buffer_capacities();
        assert_eq!(ws.n_nodes(), 6);
        assert_eq!(ws.n_params(), 2);

        for k in 0..200 {
            let xv = -2.0 + 0.02 * f64::from(k);
            let (v, g) = graph.eval_value_and_grad(&[xv, 99.0], &mut ws).unwrap();
            assert_close(v, 2.0 * xv * xv + 25.0, 1e-13, "dce val");
            assert_close(g[0], 4.0 * xv, 1e-13, "dce grad x");
            assert_eq!(g[1], 0.0, "unused parameter must have exact 0.0 gradient");
            assert_eq!(ws.buffer_capacities(), caps_before);
        }

        // Update data_slot without recompiling!
        graph.set_data_slot_by_name("scale", 5.0).unwrap();
        assert_eq!(graph.data_slot_values(), &[5.0]);
        let (v2, g2, hv2) = graph.eval_hvp(&[3.0, -7.0], &[1.0, 1.0], &mut ws).unwrap();
        assert_close(v2, 5.0 * 9.0 + 25.0, 1e-13, "updated data_slot val");
        assert_close(g2[0], 30.0, 1e-13, "updated data_slot grad");
        assert_eq!(g2[1], 0.0);
        assert_close(hv2[0], 10.0, 1e-13, "updated data_slot hvp");
        assert_eq!(hv2[1], 0.0);
        assert_eq!(ws.buffer_capacities(), caps_before);
    }

    #[test]
    fn backend_trait_send_sync_and_error_diagnostics() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CompiledGraph>();
        assert_send_sync::<CpuBackend>();

        let mut gb = GraphBuilder::new();
        let x = gb.param("x");
        let y = gb.ln(x);
        let graph = gb.compile(y).unwrap();
        let mut ws = graph.new_workspace();

        let backend = CpuBackend::new();
        assert_eq!(backend.name(), "cpu");
        let v = backend.eval_value(&graph, &[2.0], &mut ws).unwrap();
        assert_close(v, 2.0_f64.ln(), 1e-15, "CpuBackend eval_value");
        let (vg, g) = backend
            .eval_value_and_grad(&graph, &[2.0], &mut ws)
            .unwrap();
        assert_close(
            vg,
            2.0_f64.ln(),
            1e-15,
            "CpuBackend eval_value_and_grad val",
        );
        assert_close(g[0], 0.5, 1e-15, "CpuBackend eval_value_and_grad grad");
        let (vh, gh, hv) = backend.eval_hvp(&graph, &[2.0], &[3.0], &mut ws).unwrap();
        assert_close(vh, 2.0_f64.ln(), 1e-15, "CpuBackend eval_hvp val");
        assert_close(gh[0], 0.5, 1e-15, "CpuBackend eval_hvp grad");
        assert_close(hv[0], -0.75, 1e-15, "CpuBackend eval_hvp hv");

        // Error diagnostics
        assert!(matches!(
            graph.eval_value_and_grad(&[f64::NAN], &mut ws),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));
        assert!(matches!(
            graph.eval_value_and_grad(&[1.0, 2.0], &mut ws),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            graph.eval_value_and_grad(&[-1.0], &mut ws),
            Err(SoError::NumericalInstability(_))
        ));

        // Mismatched workspace rejected cleanly
        let mut gb2 = GraphBuilder::new();
        let z = gb2.param("z");
        let g2 = gb2.compile(z).unwrap();
        assert!(matches!(
            g2.eval_value(&[1.0], &mut ws),
            Err(SoError::InvalidInput(_))
        ));

        // Non-SPD matrix rejected with SingularMatrix in sym_cholesky_logdet
        let mut gb_chol = GraphBuilder::new();
        let a = gb_chol.params("a", lower_tri_len(2));
        let ld = gb_chol.sym_cholesky_logdet(2, &a).unwrap();
        let g_chol = gb_chol.compile(ld).unwrap();
        let mut ws_chol = g_chol.new_workspace();
        assert!(matches!(
            g_chol.eval_value_and_grad(&[1.0, 2.0, 1.0], &mut ws_chol),
            Err(SoError::SingularMatrix(_))
        ));

        // Ensure Mat type from so_linalg is exercised cleanly
        let m: Mat<f64> =
            forward_hessian(|p| p[0].square() + p[1].square() * 3.0, &[1.0, 2.0]).unwrap();
        assert_close(m[(0, 0)], 2.0, 1e-15, "diag 0");
        assert_close(m[(1, 1)], 6.0, 1e-15, "diag 1");
        assert_close(m[(0, 1)], 0.0, 1e-15, "off-diag");
    }

    #[test]
    fn packed_cholesky_permutation_congruence_invariance_and_indefinite_pivots() {
        const DIM: usize = 4;
        const PACKED: usize = lower_tri_len(DIM);
        let perm = [2usize, 0, 3, 1];

        // 4x4 SPD matrix A and vector y
        let a_full = [
            5.0, 0.8, -0.4, 0.3, // row 0
            0.8, 4.2, 0.6, -0.5, // row 1
            -0.4, 0.6, 3.8, 0.7, // row 2
            0.3, -0.5, 0.7, 3.1, // row 3
        ];
        let y_vec = [1.2, -0.7, 0.9, -1.4];

        // Tangent (dA, dy) for HVP congruence check
        let da_full = [
            0.4, -0.2, 0.15, -0.1, // row 0
            -0.2, 0.3, -0.25, 0.2, // row 1
            0.15, -0.25, 0.5, 0.12, // row 2
            -0.1, 0.2, 0.12, 0.35, // row 3
        ];
        let dy_vec = [-0.5, 0.8, -0.3, 0.6];

        let pack_lower = |full: &[f64; DIM * DIM]| -> Vec<f64> {
            let mut out = Vec::with_capacity(PACKED);
            for i in 0..DIM {
                for j in 0..=i {
                    out.push(full[i * DIM + j]);
                }
            }
            out
        };
        let pack_perm_lower = |full: &[f64; DIM * DIM]| -> Vec<f64> {
            let mut out = Vec::with_capacity(PACKED);
            for i in 0..DIM {
                for j in 0..=i {
                    out.push(full[perm[i] * DIM + perm[j]]);
                }
            }
            out
        };

        let mut gb = GraphBuilder::new();
        let a_vars = gb.params("A", PACKED);
        let y_vars = gb.params("y", DIM);
        let (logdet, quad) = gb.cholesky_logdet_and_quad(DIM, &a_vars, &y_vars).unwrap();
        let obj = gb.add(logdet, quad);
        let graph = gb.compile(obj).unwrap();
        let mut ws = graph.new_workspace();

        let mut pt = pack_lower(&a_full);
        pt.extend_from_slice(&y_vec);
        let mut tangent = pack_lower(&da_full);
        tangent.extend_from_slice(&dy_vec);

        let mut pt_perm = pack_perm_lower(&a_full);
        pt_perm.extend(perm.iter().map(|&idx| y_vec[idx]));
        let mut tangent_perm = pack_perm_lower(&da_full);
        tangent_perm.extend(perm.iter().map(|&idx| dy_vec[idx]));

        // Verify dense CholeskySolver reference parity <= 1e-13 rel
        let a_mat = mat_from_row_major(&a_full, DIM, DIM).unwrap();
        let chol = CholeskySolver::factor(a_mat.as_ref()).unwrap();
        let y_col = so_linalg::col_ref_from_slice(&y_vec);
        let a_inv_y = chol.solve(y_col).unwrap();
        let expected_quad = so_linalg::dot(&y_vec, a_inv_y.as_slice()).unwrap();
        let expected_val = chol.log_det() + expected_quad;

        let (val, grad_ref) = graph.eval_value_and_grad(&pt, &mut ws).unwrap();
        let grad = grad_ref.to_vec();
        assert_close(val, expected_val, 1e-13, "packed vs dense Cholesky value");

        let (val_p, grad_p_ref) = graph.eval_value_and_grad(&pt_perm, &mut ws).unwrap();
        let grad_p = grad_p_ref.to_vec();
        assert_close(val_p, val, 1e-13, "permutation congruence value invariance");

        let (val_h, g_h_ref, hv_ref) = graph.eval_hvp(&pt, &tangent, &mut ws).unwrap();
        let g_h = g_h_ref.to_vec();
        let hv = hv_ref.to_vec();
        let (val_hp, g_hp_ref, hv_p_ref) =
            graph.eval_hvp(&pt_perm, &tangent_perm, &mut ws).unwrap();
        let g_hp = g_hp_ref.to_vec();
        let hv_p = hv_p_ref.to_vec();

        assert_close(val_h, val, 1e-13, "HVP value parity");
        assert_close(val_hp, val_h, 1e-13, "permutation congruence HVP value");

        for i in 0..DIM {
            assert_close(
                grad_p[PACKED + i],
                grad[PACKED + perm[i]],
                1e-12,
                "perm grad y",
            );
            assert_close(
                g_hp[PACKED + i],
                g_h[PACKED + perm[i]],
                1e-12,
                "perm HVP grad y",
            );
            assert_close(hv_p[PACKED + i], hv[PACKED + perm[i]], 1e-11, "perm HVP y");
            for j in 0..=i {
                let pi = perm[i];
                let pj = perm[j];
                let (r, c) = if pi >= pj { (pi, pj) } else { (pj, pi) };
                let idx_p = lower_tri_index(i, j);
                let idx_orig = lower_tri_index(r, c);
                assert_close(grad_p[idx_p], grad[idx_orig], 1e-12, "perm grad A");
                assert_close(g_hp[idx_p], g_h[idx_orig], 1e-12, "perm HVP grad A");
                assert_close(hv_p[idx_p], hv[idx_orig], 1e-11, "perm HVP A");
            }
        }

        // Negative tests: zero/negative pivots at k = 0, 1, 2 must return SingularMatrix
        let bad_cases: [(&str, [f64; 6]); 5] = [
            ("pivot_0_zero", [0.0, 0.0, 2.0, 0.0, 0.0, 2.0]),
            ("pivot_0_neg", [-1.0, 0.0, 2.0, 0.0, 0.0, 2.0]),
            ("pivot_1_indef", [2.0, 2.0, 1.5, 0.0, 0.0, 2.0]),
            ("pivot_2_zero", [4.0, 0.0, 4.0, 2.0, 2.0, 2.0]),
            ("pivot_2_indef", [4.0, 0.0, 4.0, 2.0, 2.0, 1.5]),
        ];
        let mut gb_bad = GraphBuilder::new();
        let ab = gb_bad.params("A", lower_tri_len(3));
        let yb = gb_bad.params("y", 3);
        let (ld_b, q_b) = gb_bad.cholesky_logdet_and_quad(3, &ab, &yb).unwrap();
        let out_b = gb_bad.add(ld_b, q_b);
        let g_bad = gb_bad.compile(out_b).unwrap();
        let mut ws_bad = g_bad.new_workspace();

        for (label, lower_bad) in bad_cases {
            let mut input = lower_bad.to_vec();
            input.extend_from_slice(&[1.0, -0.5, 0.25]);
            let res_val = g_bad.eval_value(&input, &mut ws_bad);
            assert!(
                matches!(res_val, Err(SoError::SingularMatrix(_))),
                "{label} eval_value expected SingularMatrix, got {res_val:?}"
            );
            let res_grad = g_bad.eval_value_and_grad(&input, &mut ws_bad);
            assert!(
                matches!(res_grad, Err(SoError::SingularMatrix(_))),
                "{label} eval_value_and_grad expected SingularMatrix, got {res_grad:?}"
            );
            let ones = [1.0_f64; 9];
            let res_hvp = g_bad.eval_hvp(&input, &ones, &mut ws_bad);
            assert!(
                matches!(res_hvp, Err(SoError::SingularMatrix(_))),
                "{label} eval_hvp expected SingularMatrix, got {res_hvp:?}"
            );
        }

        // NaN in input vars must fail with NonFiniteInput
        let mut nan_input = vec![2.0, 0.0, 2.0, 0.0, 0.0, 2.0, 1.0, f64::NAN, 0.5];
        assert!(matches!(
            g_bad.eval_value_and_grad(&nan_input, &mut ws_bad),
            Err(SoError::NonFiniteInput { index: 7, .. })
        ));
        nan_input[7] = 0.0;
        nan_input[2] = f64::NAN;
        assert!(matches!(
            g_bad.eval_value(&nan_input, &mut ws_bad),
            Err(SoError::NonFiniteInput { index: 2, .. })
        ));
    }

    #[test]
    fn quad_form_512d_subnormal_squared_norm_at_minimum_succeeds() {
        // Phase C #43 Finding #2: dim = 512 with diff = [1e-170, 0, ...] has ||z||^2 < 2^-1075.
        let dim = 512usize;
        let eye = Mat::<f64>::identity(dim, dim);
        let mut tiny = vec![0.0_f64; dim];
        tiny[0] = 1e-170;

        // 1. QuadFormInvChol
        let mut gb1 = GraphBuilder::new();
        let d1 = gb1.params("d", dim);
        let q1 = gb1.quad_form_inv_chol(&d1, eye.as_ref()).unwrap();
        let g1 = gb1.compile(q1).unwrap();
        let mut ws1 = g1.new_workspace();
        let (v1, grad1) = g1.eval_value_and_grad(&tiny, &mut ws1).unwrap();
        assert_eq!(v1, 0.0);
        assert_close(grad1[0], 2e-170, 1e-14, "QuadFormInvChol 512d grad[0]");

        // 2. SymCholeskyQuadForm (constant identity lower triangle + diff params)
        let mut gb2 = GraphBuilder::new();
        let c0 = gb2.constant(0.0);
        let c1 = gb2.constant(1.0);
        let mut lower_vars = Vec::with_capacity(lower_tri_len(dim));
        for i in 0..dim {
            for j in 0..=i {
                lower_vars.push(if i == j { c1 } else { c0 });
            }
        }
        let d2 = gb2.params("d", dim);
        let q2 = gb2.sym_cholesky_quad_form(dim, &lower_vars, &d2).unwrap();
        let g2 = gb2.compile(q2).unwrap();
        let mut ws2 = g2.new_workspace();
        let (v2, grad2) = g2.eval_value_and_grad(&tiny, &mut ws2).unwrap();
        assert_eq!(v2, 0.0);
        assert_close(grad2[0], 2e-170, 1e-14, "SymCholeskyQuadForm 512d grad[0]");
    }
}
