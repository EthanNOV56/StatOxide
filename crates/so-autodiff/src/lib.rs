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
//! - [`quad`]: Differentiable 15-point Gauss–Kronrod `(G7, K15)` quadrature over
//!   `f64`, [`Dual`], [`HyperDual`], and static [`GraphBuilder`] tapes with exact
//!   Leibniz boundary differentiation.
//! - [`ode`]: Explicit 7-stage FSAL Dormand–Prince RK45 solver with 4th-order
//!   Shampine `CONTD5` dense Hermite interpolation, forward sensitivity equations,
//!   checkpointed reverse continuous adjoints, and [`GraphBuilder::ode_rk45`].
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
pub mod dual2;
pub mod graph;
pub mod ode;
pub mod quad;
pub mod sparse_hessian;

pub use backend::{ComputeBackend, CpuBackend};
pub use dual::{Dual, HyperDual, forward_grad, forward_hessian, forward_value_grad_hessian};
pub use dual2::{Dual2, ThirdDirOutput, ThirdDirWorkspace};
pub use graph::{CompiledGraph, EvalWorkspace, GraphBuilder, Var, lower_tri_index, lower_tri_len};
pub use ode::{
    OdeAdjointResult, OdeConfig, OdeConfigBuilder, OdeForwardSensResult, OdeRhs, OdeSolution,
    OdeSystem, OdeTrajectory, ode_rk45, ode_rk45_adjoint, ode_rk45_forward_sens,
};
pub use quad::{
    GK15_W7, GK15_W15, GK15_X, QuadConfig, QuadConfigBuilder, QuadDomain, QuadResult, QuadScalar,
    quad_gk15, quad_gk15_adaptive,
};
pub use sparse_hessian::{
    DirectRecoveryEntry, SparseHessianPattern, SymmetricStarColoring, powell_toint_star_coloring,
};

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use so_core::{SoError, SoResult};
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

    fn assert_rel_close(got: f64, expected: f64, rel_tol: f64, abs_tol: f64, ctx: &str) {
        assert!(
            got.is_finite() && expected.is_finite(),
            "{ctx}: non-finite comparison got={got}, expected={expected}"
        );
        let bound = (expected.abs() * rel_tol).max(abs_tol);
        let err = (got - expected).abs();
        assert!(
            err <= bound,
            "{ctx}: got={got:.16e}, expected={expected:.16e}, err={err:.3e}, bound={bound:.3e}"
        );
    }

    /// Standalone non-homologous textbook reference for Bernoulli-logit log-likelihood,
    /// gradient, and Hessian-vector product (zero shared helpers with `graph.rs`).
    fn textbook_bernoulli_logit(
        x_row_major: &[f64],
        y: &[f64],
        beta: &[f64],
        tangent: &[f64],
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let d = beta.len();
        let mut ll = so_special::NeumaierSum::new();
        let mut grad = vec![0.0_f64; d];
        let mut hvp = vec![0.0_f64; d];
        for (i, &yi) in y.iter().enumerate() {
            let row = &x_row_major[i * d..(i + 1) * d];
            let mut eta = 0.0_f64;
            let mut d_eta = 0.0_f64;
            for j in 0..d {
                eta += row[j] * beta[j];
                d_eta += row[j] * tangent[j];
            }
            ll.add(yi * eta - so_special::softplus(eta));
            let p = so_special::expit(eta);
            let q = so_special::expit(-eta);
            let w = yi - p;
            let pq = p * q;
            for j in 0..d {
                grad[j] += w * row[j];
                hvp[j] -= pq * d_eta * row[j];
            }
        }
        (ll.sum(), grad, hvp)
    }

    /// Standalone non-homologous textbook reference for linear-Gaussian log-likelihood,
    /// gradient, and Hessian-vector product (zero shared helpers with `graph.rs`).
    fn textbook_linear_normal(
        x_row_major: &[f64],
        y: &[f64],
        beta: &[f64],
        sigma: f64,
        tangent_beta: &[f64],
        tangent_sigma: f64,
    ) -> (f64, Vec<f64>, f64, Vec<f64>, f64) {
        let n = y.len();
        let d = beta.len();
        let half_ln_2pi = 0.5 * (2.0 * PI).ln();
        let mut sum_z2 = so_special::NeumaierSum::new();
        let mut sum_z_dz = so_special::NeumaierSum::new();
        let mut grad_beta = vec![0.0_f64; d];
        let mut hvp_beta = vec![0.0_f64; d];
        for (i, &yi) in y.iter().enumerate() {
            let row = &x_row_major[i * d..(i + 1) * d];
            let mut pred = 0.0_f64;
            let mut d_pred = 0.0_f64;
            for j in 0..d {
                pred += row[j] * beta[j];
                d_pred += row[j] * tangent_beta[j];
            }
            let z = (pred - yi) / sigma;
            let dz = (d_pred - z * tangent_sigma) / sigma;
            sum_z2.add(z * z);
            sum_z_dz.add(z * dz);
            let w_g = -z / sigma;
            let w_h = (z * (tangent_sigma / sigma) - dz) / sigma;
            for j in 0..d {
                grad_beta[j] += w_g * row[j];
                hvp_beta[j] += w_h * row[j];
            }
        }
        let nf = n as f64;
        let q_z = sum_z2.sum();
        let ll = -nf * (half_ln_2pi + sigma.ln()) - 0.5 * q_z;
        let grad_sigma = (-nf + q_z) / sigma;
        let hvp_sigma =
            (2.0 * sum_z_dz.sum()) / sigma - ((-nf + q_z) * (tangent_sigma / sigma)) / sigma;
        (ll, grad_beta, grad_sigma, hvp_beta, hvp_sigma)
    }

    fn synth_design_and_targets(n: usize, d: usize, seed_shift: f64) -> (Vec<f64>, Vec<f64>) {
        let mut x = Vec::with_capacity(n * d);
        let scale = if d > 1 { 1.0 / (d as f64).sqrt() } else { 1.0 };
        for i in 0..n {
            for j in 0..d {
                if j == 0 && d > 1 {
                    x.push(1.0);
                } else {
                    let arg = 0.37 * (i as f64 + 1.0) + 0.73 * (j as f64 + 1.0) + seed_shift;
                    x.push(arg.sin() * scale);
                }
            }
        }
        let y: Vec<f64> = (0..n)
            .map(|i| match i % 5 {
                0 | 2 => 1.0,
                1 | 3 => 0.0,
                _ => 0.35,
            })
            .collect();
        (x, y)
    }

    #[test]
    fn linear_bernoulli_logit_parity_across_dimensions_and_workspace_zero_alloc() -> SoResult<()> {
        let shapes: &[(usize, usize)] = &[
            (1, 1),
            (3, 5),
            (37, 0),
            (64, 1),
            (48, 2),
            (48, 3),
            (120, 20),
            (128, 100),
            (1050, 20),
        ];

        for &(n, d) in shapes {
            let (x_data, y_data) = synth_design_and_targets(n, d, 0.25);
            let x_mat = if d == 0 {
                Mat::<f64>::zeros(n, 0)
            } else {
                mat_from_row_major(&x_data, n, d)?
            };

            let mut gb = GraphBuilder::new();
            let beta_vars = gb.params("beta", d);
            let ll = gb.linear_bernoulli_logit_logpmf_sum(&beta_vars, x_mat.as_ref(), &y_data)?;
            let scale_c = gb.constant(1.75);
            let out = gb.mul(scale_c, ll);
            let graph = gb.compile(out)?;
            let mut ws = graph.new_workspace();

            let caps0 = ws.buffer_capacities();
            let lin_caps0 = ws.linear_buffer_capacities();

            let beta: Vec<f64> = (0..d)
                .map(|j| 0.3 * ((j as f64 * 0.41 + 0.17).cos()))
                .collect();
            let tangent: Vec<f64> = (0..d)
                .map(|j| 0.5 * ((j as f64 * 0.29 - 0.11).sin()))
                .collect();

            let (ref_ll, ref_grad, ref_hvp) =
                textbook_bernoulli_logit(&x_data, &y_data, &beta, &tangent);
            let ref_val = 1.75 * ref_ll;

            let v_only = graph.eval_value(&beta, &mut ws)?;
            assert_rel_close(v_only, ref_val, 1e-13, 1e-13, &format!("val n={n} d={d}"));

            let (v_g, grad_ref) = graph.eval_value_and_grad(&beta, &mut ws)?;
            let grad = grad_ref.to_vec();
            assert_rel_close(v_g, ref_val, 1e-13, 1e-13, &format!("vg val n={n} d={d}"));
            for j in 0..d {
                assert_rel_close(
                    grad[j],
                    1.75 * ref_grad[j],
                    1e-13,
                    1e-13,
                    &format!("grad[{j}] n={n} d={d}"),
                );
            }

            let (v_h, g_h_ref, hv_ref) = graph.eval_hvp(&beta, &tangent, &mut ws)?;
            let g_h = g_h_ref.to_vec();
            let hv = hv_ref.to_vec();
            assert_rel_close(v_h, ref_val, 1e-13, 1e-13, &format!("hvp val n={n} d={d}"));
            for j in 0..d {
                assert_rel_close(
                    g_h[j],
                    1.75 * ref_grad[j],
                    1e-13,
                    1e-13,
                    &format!("hvp grad[{j}] n={n} d={d}"),
                );
                assert_rel_close(
                    hv[j],
                    1.75 * ref_hvp[j],
                    1e-13,
                    1e-13,
                    &format!("hvp[{j}] n={n} d={d}"),
                );
            }

            // Repeated leapfrog-style workspace reuse must perform zero reallocations.
            let mut pt = beta.clone();
            for step in 0..24 {
                for (j, slot) in pt.iter_mut().enumerate() {
                    *slot = beta[j] + 0.01 * f64::from(step) * tangent[j];
                }
                let _ = graph.eval_value(&pt, &mut ws)?;
                let _ = graph.eval_value_and_grad(&pt, &mut ws)?;
                let _ = graph.eval_hvp(&pt, &tangent, &mut ws)?;
                assert_eq!(ws.buffer_capacities(), caps0);
                assert_eq!(ws.linear_buffer_capacities(), lin_caps0);
            }
        }
        Ok(())
    }

    #[test]
    fn linear_bernoulli_and_normal_extreme_scales_and_large_shifts() -> SoResult<()> {
        // 1. Extreme complementary scales (x ~ 1e-100, beta ~ 1e100) and (x ~ 1e100, beta ~ 1e-100)
        //    across D = 1, 20, 100 verifying true relative accuracy <= 1e-13.
        for &d in &[1usize, 20, 100] {
            let n = 48usize;
            let (base_x, y_data) = synth_design_and_targets(n, d, 0.6);
            let base_beta: Vec<f64> = (0..d)
                .map(|j| 0.25 * ((j as f64 * 0.53 + 0.2).cos()))
                .collect();
            let base_tan: Vec<f64> = (0..d)
                .map(|j| 0.2 * ((j as f64 * 0.31 + 0.1).sin()))
                .collect();

            for &(x_scale, b_scale, label) in &[
                (1e-100_f64, 1e100_f64, "tiny_x_huge_beta"),
                (1e100_f64, 1e-100_f64, "huge_x_tiny_beta"),
                (1.0_f64, 1e-100_f64, "unit_x_tiny_beta"),
                (1.0_f64, 1e100_f64, "unit_x_huge_beta"),
            ] {
                let x_scaled: Vec<f64> = base_x.iter().map(|&v| v * x_scale).collect();
                let beta_scaled: Vec<f64> = base_beta.iter().map(|&v| v * b_scale).collect();
                let tan_scaled: Vec<f64> = base_tan.iter().map(|&v| v * b_scale).collect();
                let x_mat = mat_from_row_major(&x_scaled, n, d)?;

                let mut gb = GraphBuilder::new();
                let b_vars = gb.params("beta", d);
                let ll = gb.linear_bernoulli_logit_logpmf_sum(&b_vars, x_mat.as_ref(), &y_data)?;
                let graph = gb.compile(ll)?;
                let mut ws = graph.new_workspace();

                let (ref_v, ref_g, _) =
                    textbook_bernoulli_logit(&x_scaled, &y_data, &beta_scaled, &tan_scaled);
                let (val, grad) = graph.eval_value_and_grad(&beta_scaled, &mut ws)?;
                assert_rel_close(val, ref_v, 1e-13, 0.0, &format!("{label} val d={d}"));
                let grad_scale = ref_g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                for j in 0..d {
                    assert_rel_close(
                        grad[j],
                        ref_g[j],
                        1e-13,
                        grad_scale * 1e-13,
                        &format!("{label} grad[{j}] d={d}"),
                    );
                }
            }
        }

        // 2. Benign subnormal underflow in product (x ~ 1e-200, beta ~ 1e-200 => eta rounds to 0.0).
        {
            let n = 16usize;
            let d = 20usize;
            let (base_x, y_data) = synth_design_and_targets(n, d, 0.4);
            let x_tiny: Vec<f64> = base_x.iter().map(|&v| v * 1e-200).collect();
            let beta_tiny = vec![1e-200_f64; d];
            let x_mat = mat_from_row_major(&x_tiny, n, d)?;

            let mut gb = GraphBuilder::new();
            let b_vars = gb.params("beta", d);
            let ll = gb.linear_bernoulli_logit_logpmf_sum(&b_vars, x_mat.as_ref(), &y_data)?;
            let graph = gb.compile(ll)?;
            let mut ws = graph.new_workspace();

            let (val, grad) = graph.eval_value_and_grad(&beta_tiny, &mut ws)?;
            let expected_val = -(n as f64) * std::f64::consts::LN_2;
            assert_rel_close(val, expected_val, 1e-14, 0.0, "subnormal underflow val");
            for j in 0..d {
                let expected_g: f64 = (0..n).map(|i| (y_data[i] - 0.5) * x_tiny[i * d + j]).sum();
                assert_rel_close(
                    grad[j],
                    expected_g,
                    1e-13,
                    1e-213,
                    &format!("subnormal underflow grad[{j}]"),
                );
            }
        }

        // 3. Cancellation-free moderate/large positive tail (eta = 25, 40, -40) with binary y.
        {
            let x_mat = mat_from_row_major(&[1.0, 1.0, -1.0], 3, 1)?;
            let y_bin = [1.0, 1.0, 0.0];
            let mut gb = GraphBuilder::new();
            let b = gb.params("beta", 1);
            let ll = gb.linear_bernoulli_logit_logpmf_sum(&b, x_mat.as_ref(), &y_bin)?;
            let graph = gb.compile(ll)?;
            let mut ws = graph.new_workspace();

            for &eta0 in &[25.0_f64, 40.0] {
                let (val, grad) = graph.eval_value_and_grad(&[eta0], &mut ws)?;
                // Exact: ln(expit(eta0)) + ln(expit(eta0)) + ln(1 - expit(-eta0)) = -3 * ln1p(exp(-eta0))
                let e = (-eta0).exp();
                let exact_v = -3.0 * e.ln_1p();
                // Exact grad: 2 * expit(-eta0) + (-expit(-eta0)) * (-1) = 3 * e / (1 + e)
                let exact_g = 3.0 * (e / (1.0 + e));
                assert_rel_close(val, exact_v, 1e-14, 0.0, &format!("tail val eta={eta0}"));
                assert_rel_close(
                    grad[0],
                    exact_g,
                    1e-14,
                    0.0,
                    &format!("tail grad eta={eta0}"),
                );
            }
        }

        // 4. +1e7 intercept shift and +1e7 feature shift across D = 20 and D = 100.
        for &d in &[20usize, 100] {
            let n = 64usize;
            let (base_x, y_data) = synth_design_and_targets(n, d, 0.9);
            let y_bin: Vec<f64> = y_data
                .iter()
                .map(|&v| if v >= 0.5 { 1.0 } else { 0.0 })
                .collect();

            // 4a. +1e7 intercept shift
            let mut beta_int: Vec<f64> = (0..d).map(|j| 0.2 * ((j as f64 * 0.37).cos())).collect();
            beta_int[0] = 1e7;
            let zero_tan = vec![0.0_f64; d];
            let x_mat = mat_from_row_major(&base_x, n, d)?;
            let mut gb = GraphBuilder::new();
            let b_vars = gb.params("beta", d);
            let ll = gb.linear_bernoulli_logit_logpmf_sum(&b_vars, x_mat.as_ref(), &y_bin)?;
            let graph = gb.compile(ll)?;
            let mut ws = graph.new_workspace();

            let (ref_v, ref_g, _) = textbook_bernoulli_logit(&base_x, &y_bin, &beta_int, &zero_tan);
            let (val, grad) = graph.eval_value_and_grad(&beta_int, &mut ws)?;
            assert_rel_close(val, ref_v, 1e-13, 0.0, &format!("+1e7 intercept val d={d}"));
            let g_scale = ref_g.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            for j in 0..d {
                assert_rel_close(
                    grad[j],
                    ref_g[j],
                    1e-13,
                    g_scale * 1e-13,
                    &format!("+1e7 intercept grad[{j}] d={d}"),
                );
            }

            // 4b. +1e7 feature shift on X
            let x_shifted: Vec<f64> = base_x.iter().map(|&v| v + 1e7).collect();
            let beta_pos: Vec<f64> = (0..d)
                .map(|j| (0.1 + 0.01 * ((j % 7) as f64)) / (d as f64))
                .collect();
            let x_shift_mat = mat_from_row_major(&x_shifted, n, d)?;
            let mut gb_s = GraphBuilder::new();
            let b_s = gb_s.params("beta", d);
            let ll_s =
                gb_s.linear_bernoulli_logit_logpmf_sum(&b_s, x_shift_mat.as_ref(), &y_bin)?;
            let graph_s = gb_s.compile(ll_s)?;
            let mut ws_s = graph_s.new_workspace();

            let (ref_vs, ref_gs, _) =
                textbook_bernoulli_logit(&x_shifted, &y_bin, &beta_pos, &zero_tan);
            let (vs, gs) = graph_s.eval_value_and_grad(&beta_pos, &mut ws_s)?;
            assert_rel_close(vs, ref_vs, 1e-13, 0.0, &format!("+1e7 x-shift val d={d}"));
            let gs_scale = ref_gs.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            for j in 0..d {
                assert_rel_close(
                    gs[j],
                    ref_gs[j],
                    1e-13,
                    gs_scale * 1e-13,
                    &format!("+1e7 x-shift grad[{j}] d={d}"),
                );
            }
        }

        // 5. LinearNormalLogpdfSum extreme scales (1e-100 and 1e100) & +1e7 intercept shift.
        for &d in &[1usize, 20, 100] {
            let n = 48usize;
            let (x_data, _) = synth_design_and_targets(n, d, 1.3);
            let x_mat = mat_from_row_major(&x_data, n, d)?;
            let base_beta: Vec<f64> = (0..d)
                .map(|j| 0.3 * ((j as f64 * 0.27 + 0.1).sin()))
                .collect();

            for &(scale, label) in &[(1e-100_f64, "normal_1e-100"), (1e100_f64, "normal_1e100")] {
                let beta: Vec<f64> = base_beta.iter().map(|&v| v * scale).collect();
                let sigma = 1.4 * scale;
                let y: Vec<f64> = (0..n)
                    .map(|i| {
                        let pred: f64 = (0..d).map(|j| x_data[i * d + j] * beta[j]).sum();
                        pred + (0.25 * ((i as f64 * 0.7).cos())) * sigma
                    })
                    .collect();

                let mut gb = GraphBuilder::new();
                let b_vars = gb.params("beta", d);
                let s_var = gb.param("sigma");
                let ll = gb.linear_normal_logpdf_sum(&b_vars, s_var, x_mat.as_ref(), &y)?;
                let graph = gb.compile(ll)?;
                let mut ws = graph.new_workspace();

                let mut params = beta.clone();
                params.push(sigma);
                let zero_tb = vec![0.0_f64; d];
                let (ref_v, ref_gb, ref_gs, _, _) =
                    textbook_linear_normal(&x_data, &y, &beta, sigma, &zero_tb, 0.0);
                let (val, grad) = graph.eval_value_and_grad(&params, &mut ws)?;

                assert_rel_close(val, ref_v, 1e-13, 0.0, &format!("{label} val d={d}"));
                let gb_scale = ref_gb.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                for j in 0..d {
                    assert_rel_close(
                        grad[j],
                        ref_gb[j],
                        1e-13,
                        gb_scale * 1e-13,
                        &format!("{label} grad_beta[{j}] d={d}"),
                    );
                }
                assert_rel_close(
                    grad[d],
                    ref_gs,
                    1e-13,
                    0.0,
                    &format!("{label} grad_sigma d={d}"),
                );
            }
        }
        Ok(())
    }

    #[test]
    fn linear_normal_parity_multi_node_and_aliased_vars() -> SoResult<()> {
        // 1. LinearNormalLogpdfSum value, grad, and HVP parity across D = 1, 2, 3, 20, 100 and N > 1024.
        let shapes: &[(usize, usize)] = &[
            (3, 5),
            (48, 1),
            (48, 2),
            (48, 3),
            (120, 20),
            (128, 100),
            (1050, 20),
        ];
        for &(n, d) in shapes {
            let (x_data, _) = synth_design_and_targets(n, d, 2.1);
            let x_mat = mat_from_row_major(&x_data, n, d)?;
            let beta: Vec<f64> = (0..d)
                .map(|j| 0.35 * ((j as f64 * 0.43 + 0.1).cos()))
                .collect();
            let sigma = 1.25_f64;
            let y: Vec<f64> = (0..n)
                .map(|i| {
                    let pred: f64 = (0..d).map(|j| x_data[i * d + j] * beta[j]).sum();
                    pred + 0.6 * ((i as f64 * 0.51).sin())
                })
                .collect();
            let tan_beta: Vec<f64> = (0..d)
                .map(|j| 0.25 * ((j as f64 * 0.19 - 0.3).sin()))
                .collect();
            let tan_sigma = 0.4_f64;

            let mut gb = GraphBuilder::new();
            let b_vars = gb.params("beta", d);
            let s_var = gb.param("sigma");
            let ll = gb.linear_normal_logpdf_sum(&b_vars, s_var, x_mat.as_ref(), &y)?;
            let graph = gb.compile(ll)?;
            let mut ws = graph.new_workspace();
            let caps0 = ws.buffer_capacities();
            let lin_caps0 = ws.linear_buffer_capacities();

            let mut params = beta.clone();
            params.push(sigma);
            let mut tangent = tan_beta.clone();
            tangent.push(tan_sigma);

            let (ref_v, ref_gb, ref_gs, ref_hb, ref_hs) =
                textbook_linear_normal(&x_data, &y, &beta, sigma, &tan_beta, tan_sigma);

            let (v_g, g_ref) = graph.eval_value_and_grad(&params, &mut ws)?;
            let g = g_ref.to_vec();
            assert_rel_close(v_g, ref_v, 1e-13, 1e-13, &format!("normal val n={n} d={d}"));
            let gb_scale = ref_gb.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            for j in 0..d {
                assert_rel_close(
                    g[j],
                    ref_gb[j],
                    1e-13,
                    gb_scale * 1e-13,
                    &format!("normal grad_beta[{j}] n={n} d={d}"),
                );
            }
            assert_rel_close(
                g[d],
                ref_gs,
                1e-13,
                1e-13,
                &format!("normal grad_sigma n={n} d={d}"),
            );

            let (v_h, g_h_ref, hv_ref) = graph.eval_hvp(&params, &tangent, &mut ws)?;
            let g_h = g_h_ref.to_vec();
            let hv = hv_ref.to_vec();
            assert_rel_close(
                v_h,
                ref_v,
                1e-13,
                1e-13,
                &format!("normal hvp val n={n} d={d}"),
            );
            let hb_scale = ref_hb.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            for j in 0..d {
                assert_rel_close(
                    g_h[j],
                    ref_gb[j],
                    1e-13,
                    gb_scale * 1e-13,
                    &format!("normal hvp grad_beta[{j}] n={n} d={d}"),
                );
                assert_rel_close(
                    hv[j],
                    ref_hb[j],
                    1e-13,
                    hb_scale * 1e-13,
                    &format!("normal hvp_beta[{j}] n={n} d={d}"),
                );
            }
            assert_rel_close(
                hv[d],
                ref_hs,
                1e-13,
                1e-13,
                &format!("normal hvp_sigma n={n} d={d}"),
            );
            assert_eq!(ws.buffer_capacities(), caps0);
            assert_eq!(ws.linear_buffer_capacities(), lin_caps0);
        }

        // 2. Multiple fused linear ops in ONE CompiledGraph + aliased/duplicate beta Vars.
        let (x1_data, y1) = synth_design_and_targets(60, 20, 0.3);
        let (x2_data, y2) = synth_design_and_targets(80, 100, 1.7);
        let (x3_data, _) = synth_design_and_targets(50, 6, 3.1);
        let y3: Vec<f64> = (0..50).map(|i| 0.8 * ((i as f64 * 0.4).sin())).collect();

        let x1_mat = mat_from_row_major(&x1_data, 60, 20)?;
        let x2_mat = mat_from_row_major(&x2_data, 80, 100)?;
        let x3_mat = mat_from_row_major(&x3_data, 50, 6)?;

        let mut gb = GraphBuilder::new();
        let b1 = gb.params("b1", 20);
        let b2 = gb.params("b2", 100);
        let b3 = gb.params("b3", 4);
        let sigma_v = gb.param("sigma");

        // Tie parameters across columns of x3: [b3[0], b3[1], b3[0], b3[2], b3[1], b3[3]]
        let b3_tied = [b3[0], b3[1], b3[0], b3[2], b3[1], b3[3]];
        let ll1 = gb.linear_bernoulli_logit_logpmf_sum(&b1, x1_mat.as_ref(), &y1)?;
        let ll2 = gb.linear_bernoulli_logit_logpmf_sum(&b2, x2_mat.as_ref(), &y2)?;
        let ll3 = gb.linear_normal_logpdf_sum(&b3_tied, sigma_v, x3_mat.as_ref(), &y3)?;
        let w1 = gb.constant(1.2);
        let w2 = gb.constant(0.75);
        let w3 = gb.constant(0.5);
        let t1 = gb.mul(w1, ll1);
        let t2 = gb.mul(w2, ll2);
        let t3 = gb.mul(w3, ll3);
        let out = gb.sum(&[t1, t2, t3]);
        let graph = gb.compile(out)?;
        let mut ws = graph.new_workspace();
        let caps0 = ws.buffer_capacities();
        let lin_caps0 = ws.linear_buffer_capacities();

        let p_b1: Vec<f64> = (0..20).map(|j| 0.2 * ((j as f64 * 0.3).sin())).collect();
        let p_b2: Vec<f64> = (0..100).map(|j| 0.15 * ((j as f64 * 0.2).cos())).collect();
        let p_b3 = [0.4, -0.3, 0.25, -0.5];
        let p_sig = 1.15_f64;

        let t_b1: Vec<f64> = (0..20).map(|j| 0.1 * ((j as f64 * 0.5).cos())).collect();
        let t_b2: Vec<f64> = (0..100).map(|j| 0.1 * ((j as f64 * 0.4).sin())).collect();
        let t_b3 = [0.2, 0.3, -0.15, 0.4];
        let t_sig = 0.25_f64;

        let mut params = Vec::with_capacity(125);
        params.extend_from_slice(&p_b1);
        params.extend_from_slice(&p_b2);
        params.extend_from_slice(&p_b3);
        params.push(p_sig);

        let mut tangent = Vec::with_capacity(125);
        tangent.extend_from_slice(&t_b1);
        tangent.extend_from_slice(&t_b2);
        tangent.extend_from_slice(&t_b3);
        tangent.push(t_sig);

        let (v1, g1, h1) = textbook_bernoulli_logit(&x1_data, &y1, &p_b1, &t_b1);
        let (v2, g2, h2) = textbook_bernoulli_logit(&x2_data, &y2, &p_b2, &t_b2);
        let p_b3_exp = [p_b3[0], p_b3[1], p_b3[0], p_b3[2], p_b3[1], p_b3[3]];
        let t_b3_exp = [t_b3[0], t_b3[1], t_b3[0], t_b3[2], t_b3[1], t_b3[3]];
        let (v3, g3_exp, g3_s, h3_exp, h3_s) =
            textbook_linear_normal(&x3_data, &y3, &p_b3_exp, p_sig, &t_b3_exp, t_sig);

        let ref_val = 1.2 * v1 + 0.75 * v2 + 0.5 * v3;
        let mut ref_grad = vec![0.0_f64; 125];
        let mut ref_hvp = vec![0.0_f64; 125];
        for j in 0..20 {
            ref_grad[j] = 1.2 * g1[j];
            ref_hvp[j] = 1.2 * h1[j];
        }
        for j in 0..100 {
            ref_grad[20 + j] = 0.75 * g2[j];
            ref_hvp[20 + j] = 0.75 * h2[j];
        }
        let tie_map = [0usize, 1, 0, 2, 1, 3];
        for (col, &slot) in tie_map.iter().enumerate() {
            ref_grad[120 + slot] += 0.5 * g3_exp[col];
            ref_hvp[120 + slot] += 0.5 * h3_exp[col];
        }
        ref_grad[124] = 0.5 * g3_s;
        ref_hvp[124] = 0.5 * h3_s;

        let (val, grad_ref) = graph.eval_value_and_grad(&params, &mut ws)?;
        let grad = grad_ref.to_vec();
        let (val_h, g_h_ref, hv_ref) = graph.eval_hvp(&params, &tangent, &mut ws)?;
        let g_h = g_h_ref.to_vec();
        let hv = hv_ref.to_vec();

        assert_rel_close(val, ref_val, 1e-13, 1e-13, "multi-node val");
        assert_rel_close(val_h, ref_val, 1e-13, 1e-13, "multi-node hvp val");
        for i in 0..125 {
            assert_rel_close(
                grad[i],
                ref_grad[i],
                1e-13,
                1e-13,
                &format!("multi-node grad[{i}]"),
            );
            assert_rel_close(
                g_h[i],
                ref_grad[i],
                1e-13,
                1e-13,
                &format!("multi-node hvp grad[{i}]"),
            );
            assert_rel_close(
                hv[i],
                ref_hvp[i],
                1e-13,
                1e-13,
                &format!("multi-node hvp[{i}]"),
            );
        }
        assert_eq!(ws.buffer_capacities(), caps0);
        assert_eq!(ws.linear_buffer_capacities(), lin_caps0);
        Ok(())
    }

    #[test]
    fn phase_c_231_linear_normal_subnormal_large_sigma_and_small_d_overflow() -> SoResult<()> {
        // 1a. Subnormal sigma = 1e-310 in eval_value_and_grad: 1/s overflows to +inf, yet exact
        //     gradient (grad_beta, grad_sigma) = (1.0, 0.0) is O(1) finite.
        {
            let x_mat = mat_from_row_major(&[1e-310_f64], 1, 1)?;
            let y = [2e-310_f64];
            let mut gb = GraphBuilder::new();
            let b = gb.params("b", 1);
            let s = gb.param("s");
            let ll = gb.linear_normal_logpdf_sum(&b, s, x_mat.as_ref(), &y)?;
            let g = gb.compile(ll)?;
            let mut ws = g.new_workspace();
            let (val, grad) = g.eval_value_and_grad(&[1.0, 1e-310], &mut ws)?;
            let expected_val = -(0.5 * (2.0 * PI).ln() + (1e-310_f64).ln()) - 0.5;
            assert_rel_close(val, expected_val, 1e-13, 1e-13, "subnormal sigma val");
            assert_rel_close(grad[0], 1.0, 1e-13, 1e-13, "subnormal sigma grad_beta");
            assert_rel_close(grad[1], 0.0, 1e-13, 1e-13, "subnormal sigma grad_sigma");
        }

        // 1b. Subnormal sigma = 1e-310 in eval_hvp with scaled output `out = 1e-20 * ll`.
        {
            let x_mat = mat_from_row_major(&[1e-310_f64], 1, 1)?;
            let y = [1e-310_f64];
            let mut gb = GraphBuilder::new();
            let b = gb.params("b", 1);
            let s = gb.param("s");
            let ll = gb.linear_normal_logpdf_sum(&b, s, x_mat.as_ref(), &y)?;
            let c = gb.constant(1e-20);
            let out = gb.mul(c, ll);
            let g = gb.compile(out)?;
            let mut ws = g.new_workspace();
            let (_, grad_ref, hv_ref) = g.eval_hvp(&[1.0, 1e-310], &[1.0, 0.0], &mut ws)?;
            let grad = grad_ref.to_vec();
            let hv = hv_ref.to_vec();
            assert_rel_close(grad[0], 0.0, 1e-13, 1e-13, "subnormal hvp grad_beta");
            assert_rel_close(grad[1], -1e290, 1e-13, 1e-13, "subnormal hvp grad_sigma");
            assert_rel_close(hv[0], -1e-20, 1e-13, 1e-33, "subnormal hvp hv_beta");
            assert_rel_close(hv[1], 0.0, 1e-13, 1e-13, "subnormal hvp hv_sigma");
        }

        // 2. Large-scale sigma = 1.4e165 (and 1e160): avoids Dual::recip squaring s^2 underflow,
        //    preserving exact off-diagonal Hessian H_{beta,sigma} and Schwarz symmetry.
        for &(x0, y0, beta0, sig0) in &[
            (1e165_f64, 0.65e165_f64, 0.3_f64, 1.4e165_f64),
            (1e160_f64, 0.65e160_f64, 0.3_f64, 1.4e160_f64),
        ] {
            let x_mat = mat_from_row_major(&[x0], 1, 1)?;
            let y = [y0];
            let mut gb = GraphBuilder::new();
            let b = gb.params("b", 1);
            let s = gb.param("s");
            let ll = gb.linear_normal_logpdf_sum(&b, s, x_mat.as_ref(), &y)?;
            let g = gb.compile(ll)?;
            let mut ws = g.new_workspace();

            // Analytic H_{beta, sigma} = 2 * x0 * (x0 * beta0 - y0) / sig0^3
            //                          = 2 * (x0 / sig0) * ((x0 * beta0 - y0) / sig0) / sig0
            let expected_h_bs = 2.0 * (x0 / sig0) * ((x0 * beta0 - y0) / sig0) / sig0;

            let (_, _, hv_e1_ref) = g.eval_hvp(&[beta0, sig0], &[0.0, 1.0], &mut ws)?;
            let hv_e1 = hv_e1_ref.to_vec();
            let (_, _, hv_e0_ref) = g.eval_hvp(&[beta0, sig0], &[1.0, 0.0], &mut ws)?;
            let hv_e0 = hv_e0_ref.to_vec();

            assert_rel_close(
                hv_e1[0],
                expected_h_bs,
                1e-13,
                0.0,
                "large sigma HVP H_{beta,sigma} (tangent e_sigma)",
            );
            assert_rel_close(
                hv_e0[1],
                expected_h_bs,
                1e-13,
                0.0,
                "large sigma HVP H_{sigma,beta} (tangent e_beta)",
            );
            assert_rel_close(
                hv_e1[0],
                hv_e0[1],
                1e-13,
                0.0,
                "large sigma HVP Schwarz symmetry",
            );
        }

        // 3. Small-d (n_feat in 1..=3) transposed GEMV overflow fallback parity:
        //    x = [[1e160, 1.0, ...]], y = [1e250], beta = 0, sigma = 1e100 => grad_beta[0] = 1e210.
        for d in 1..=3usize {
            let mut x_row = vec![1.0_f64; d];
            x_row[0] = 1e160;
            let x_mat = mat_from_row_major(&x_row, 1, d)?;
            let y = [1e250_f64];
            let mut gb = GraphBuilder::new();
            let b = gb.params("b", d);
            let s = gb.param("s");
            let ll = gb.linear_normal_logpdf_sum(&b, s, x_mat.as_ref(), &y)?;
            let g = gb.compile(ll)?;
            let mut ws = g.new_workspace();
            let mut params = vec![0.0_f64; d + 1];
            params[d] = 1e100;
            let (_, grad) = g.eval_value_and_grad(&params, &mut ws)?;
            assert_rel_close(
                grad[0],
                1e210,
                1e-13,
                0.0,
                &format!("small-d (d={d}) overflow fallback grad[0]"),
            );
            for j in 1..d {
                assert_rel_close(
                    grad[j],
                    1e50,
                    1e-13,
                    0.0,
                    &format!("small-d (d={d}) overflow fallback grad[{j}]"),
                );
            }
        }
        Ok(())
    }
}
