//! Comprehensive Track 3 Slice 3D tests for `so-autodiff::{quad, ode}`:
//! - Exact 21-digit `(G7, K15)` polynomial exactness up to degree 23
//! - Exact Leibniz boundary differentiation via `Dual`, `HyperDual`, and `GraphBuilder::quad_gk15`
//!   (including zero-width primal intervals $a(\theta_0) = b(\theta_0)$ and vanishing-primal
//!   derivative convergence)
//! - Semi-infinite and infinite domains + fail-closed non-finite sample guard before `BinaryHeap`
//! - 7-stage FSAL Dormand–Prince RK45 + 4th-order `CONTD5` dense interpolation
//! - Stiff/dissipative exponential & 2-compartment PK ODE adjoint vs forward-sensitivity parity
//!   ($\le 10^{-10}$)
//! - `GraphBuilder::ode_rk45` zero-reallocation workspace, partial state observation accumulation,
//!   0-step fast path when `t_obs == [t0]`, and HVP/Dual2 `UnsupportedOperation` error guard.

use std::f64::consts::PI;
use std::sync::Arc;

use so_autodiff::{
    Dual, GK15_W7, GK15_W15, GraphBuilder, HyperDual, OdeConfig, OdeRhs, QuadConfig, QuadDomain,
    QuadScalar, ode_rk45, ode_rk45_adjoint, ode_rk45_forward_sens, quad_gk15, quad_gk15_adaptive,
};
use so_core::{ConfigBuilder, SoError, SoResult};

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

// =============================================================================
// 1. Differentiable Gauss-Kronrod (G7, K15) Quadrature Tests
// =============================================================================

#[test]
fn gk15_weights_sum_to_two_and_integrates_degree_23_polynomial_exactly() {
    let sum_w15 = GK15_W15[7] + 2.0 * GK15_W15[..7].iter().sum::<f64>();
    let sum_w7 = GK15_W7[3] + 2.0 * GK15_W7[..3].iter().sum::<f64>();
    assert_close(sum_w15, 2.0, 1e-15, "GK15 weight sum");
    assert_close(sum_w7, 2.0, 1e-15, "G7 weight sum");

    // Integral of t^22 + 3*t^14 - 5*t^4 + 2 over [-1, 1] is 2/23 + 6/15 - 2 + 4
    let expected = 2.0 / 23.0 + 6.0 / 15.0 - 2.0 + 4.0;
    let res = quad_gk15(
        |t: f64| Ok(t.powi(22) + 3.0 * t.powi(14) - 5.0 * t.powi(4) + 2.0),
        -1.0,
        1.0,
    )
    .expect("gk15 polynomial");
    assert_eq!(res.n_evals, 15);
    assert_close(res.value, expected, 1e-14, "GK15 degree 22 polynomial");
}

#[test]
fn gk15_exact_leibniz_dual_hyperdual_and_zero_width_guard() {
    // F(theta) = int_{theta^2}^{2*theta + 1} exp(-theta * t) * cos(t) dt
    // Evaluate at theta = 0.65 using Dual, HyperDual, and analytical antiderivative.
    // Antiderivative of exp(-a t) cos(t) is exp(-a t) * (-a cos(t) + sin(t)) / (a^2 + 1).
    let antideriv_hd = |a: HyperDual, t: HyperDual| -> HyperDual {
        (-(a * t)).exp() * (-a * t.cos() + t.sin()) / (a.square() + 1.0)
    };
    let theta0 = 0.65_f64;
    let th_hd = HyperDual::new(theta0, 1.0, 1.0, 0.0);
    let a_hd = th_hd.square();
    let b_hd = th_hd * 2.0 + 1.0;
    let exact_hd = antideriv_hd(th_hd, b_hd) - antideriv_hd(th_hd, a_hd);

    let cfg = QuadConfig::builder()
        .with_abs_tol(1e-12)
        .with_rel_tol(1e-12)
        .with_max_subdivisions(128)
        .build()
        .expect("valid QuadConfig");

    let th_d = Dual::variable(theta0);
    let res_d = quad_gk15_adaptive(
        |t: Dual| Ok((-(th_d * t)).exp() * t.cos()),
        QuadDomain::Finite(th_d.square(), th_d * 2.0 + 1.0),
        &cfg,
    )
    .expect("Dual Leibniz adaptive");
    assert_close(res_d.value.val, exact_hd.val, 1e-12, "Leibniz Dual val");
    assert_close(res_d.value.deriv, exact_hd.d1, 1e-11, "Leibniz Dual deriv");

    let res_hd = quad_gk15_adaptive(
        |t: HyperDual| Ok((-(th_hd * t)).exp() * t.cos()),
        QuadDomain::Finite(a_hd, b_hd),
        &cfg,
    )
    .expect("HyperDual Leibniz adaptive");
    assert_close(res_hd.value.val, exact_hd.val, 1e-12, "Leibniz HD val");
    assert_close(res_hd.value.d1, exact_hd.d1, 1e-11, "Leibniz HD d1");
    assert_close(res_hd.value.d2, exact_hd.d2, 1e-11, "Leibniz HD d2");
    assert_close(res_hd.value.d12, exact_hd.d12, 1e-11, "Leibniz HD d12");

    // CRITICAL ZERO-WIDTH LEIBNIZ GUARD:
    // G(theta) = int_0^theta exp(t^2 + 0.5*t) dt at theta = 0.0
    // G(0) = 0, G'(0) = exp(0) = 1.0, G''(0) = (2*0 + 0.5)*exp(0) = 0.5.
    let zero_d = Dual::constant(0.0);
    let th0_d = Dual::variable(0.0);
    let z_res_d = quad_gk15_adaptive(
        |t: Dual| Ok((t.square() + t * 0.5).exp()),
        QuadDomain::Finite(zero_d, th0_d),
        &cfg,
    )
    .expect("zero-width Dual Leibniz");
    assert_close(z_res_d.value.val, 0.0, 1e-15, "zero-width Dual val");
    assert_close(z_res_d.value.deriv, 1.0, 1e-14, "zero-width Dual deriv");

    let zero_hd = HyperDual::constant(0.0);
    let th0_hd = HyperDual::new(0.0, 1.0, 1.0, 0.0);
    let z_res_hd = quad_gk15_adaptive(
        |t: HyperDual| Ok((t.square() + t * 0.5).exp()),
        QuadDomain::Finite(zero_hd, th0_hd),
        &cfg,
    )
    .expect("zero-width HyperDual Leibniz");
    assert_close(z_res_hd.value.val, 0.0, 1e-15, "zero-width HD val");
    assert_close(z_res_hd.value.d1, 1.0, 1e-14, "zero-width HD d1");
    assert_close(z_res_hd.value.d12, 0.5, 1e-13, "zero-width HD d12");
}

#[test]
fn gk15_adaptive_converges_derivative_when_primal_vanishes_and_rejects_non_finite() {
    // H(theta) = int_0^1 theta * sin(40 * t) dt at theta = 0.0
    // Primal integrand is identically 0, while derivative is (1 - cos(40))/40.
    let th = Dual::new(0.0, 1.0);
    let cfg = QuadConfig {
        abs_tol: 1e-11,
        rel_tol: 1e-11,
        max_subdivisions: 128,
    };
    let res = quad_gk15_adaptive(
        |t: Dual| Ok(th * (t * 40.0).sin()),
        QuadDomain::Finite(Dual::constant(0.0), Dual::constant(1.0)),
        &cfg,
    )
    .expect("vanishing primal derivative adaptive");
    let expected_d = (1.0 - 40.0_f64.cos()) / 40.0;
    assert_close(res.value.val, 0.0, 1e-15, "vanishing primal val");
    assert_close(res.value.deriv, expected_d, 1e-11, "vanishing primal deriv");
    assert!(
        res.n_subdivisions > 0,
        "must subdivide to converge oscillatory derivative even when primal == 0"
    );

    // Non-finite sample must immediately return Err before touching BinaryHeap.
    let err = quad_gk15_adaptive(
        |t: f64| Ok(if t > 0.4 { f64::NAN } else { t }),
        QuadDomain::Finite(0.0, 1.0),
        &cfg,
    );
    assert!(matches!(err, Err(SoError::NumericalInstability(_))));
}

#[test]
fn gk15_semi_infinite_and_infinite_domains_with_leibniz_derivatives() {
    let cfg = QuadConfig {
        abs_tol: 1e-11,
        rel_tol: 1e-11,
        max_subdivisions: 256,
    };

    // Upper semi-infinite: int_a^inf exp(-2 t) dt = 0.5 * exp(-2 a), deriv = -exp(-2 a)
    let a = Dual::variable(0.7);
    let res_up = quad_gk15_adaptive(
        |t: Dual| Ok((t * -2.0).exp()),
        QuadDomain::SemiInfiniteUpper(a),
        &cfg,
    )
    .expect("SemiInfiniteUpper Dual");
    assert_close(
        res_up.value.val,
        0.5 * (-1.4_f64).exp(),
        1e-11,
        "SemiInfiniteUpper val",
    );
    assert_close(
        res_up.value.deriv,
        -(-1.4_f64).exp(),
        1e-11,
        "SemiInfiniteUpper deriv",
    );

    // Lower semi-infinite: int_{-inf}^b exp(1.5 t) dt = (2/3) exp(1.5 b), deriv = exp(1.5 b)
    let b = Dual::variable(-0.4);
    let res_lo = quad_gk15_adaptive(
        |t: Dual| Ok((t * 1.5).exp()),
        QuadDomain::SemiInfiniteLower(b),
        &cfg,
    )
    .expect("SemiInfiniteLower Dual");
    assert_close(
        res_lo.value.val,
        (2.0 / 3.0) * (-0.6_f64).exp(),
        1e-11,
        "SemiInfiniteLower val",
    );
    assert_close(
        res_lo.value.deriv,
        (-0.6_f64).exp(),
        1e-11,
        "SemiInfiniteLower deriv",
    );

    // Infinite: int_{-inf}^{inf} exp(-theta * t^2) dt = sqrt(pi / theta),
    // deriv = -0.5 * sqrt(pi) * theta^{-3/2}
    let theta = Dual::variable(1.75);
    let res_inf = quad_gk15_adaptive(
        |t: Dual| Ok((-(theta * t.square())).exp()),
        QuadDomain::Infinite,
        &cfg,
    )
    .expect("Infinite Dual");
    assert_close(
        res_inf.value.val,
        (PI / 1.75).sqrt(),
        1e-10,
        "Infinite Gaussian val",
    );
    assert_close(
        res_inf.value.deriv,
        -0.5 * PI.sqrt() * 1.75_f64.powf(-1.5),
        1e-10,
        "Infinite Gaussian deriv",
    );
}

#[test]
fn graph_builder_quad_gk15_matches_hyperdual_with_zero_workspace_realloc() {
    // F(theta, a, b) = int_a^b exp(-theta * t) * sin(t + theta) dt
    let mut gb = GraphBuilder::new();
    let theta = gb.param("theta");
    let a = gb.param("a");
    let b = gb.param("b");
    let out = gb
        .quad_gk15(a, b, 6, |g, t| {
            let neg_th = g.neg(theta);
            let nt = g.mul(neg_th, t);
            let e = g.exp(nt);
            let sum = g.add(t, theta);
            let s = g.sin(sum);
            Ok(g.mul(e, s))
        })
        .expect("GraphBuilder::quad_gk15");
    let graph = gb.compile(out).expect("compile quad graph");
    let mut ws = graph.new_workspace();

    let pt = [0.8, 0.25, 2.1];
    let (v0, g0_ref) = graph.eval_value_and_grad(&pt, &mut ws).expect("eval quad");
    let g0 = g0_ref.to_vec();
    let caps_before = ws.buffer_capacities();
    for _ in 0..25 {
        let _ = graph
            .eval_value_and_grad(&pt, &mut ws)
            .expect("repeat eval quad");
    }
    assert_eq!(
        ws.buffer_capacities(),
        caps_before,
        "EvalWorkspace must not reallocate during repeated GraphBuilder::quad_gk15 sweeps"
    );

    // Compare against adaptive Dual / HyperDual reference to <= 1e-11
    let cfg = QuadConfig {
        abs_tol: 1e-13,
        rel_tol: 1e-13,
        max_subdivisions: 128,
    };
    let mut ref_grad = [0.0_f64; 3];
    for i in 0..3 {
        let th_d = Dual::new(pt[0], if i == 0 { 1.0 } else { 0.0 });
        let a_d = Dual::new(pt[1], if i == 1 { 1.0 } else { 0.0 });
        let b_d = Dual::new(pt[2], if i == 2 { 1.0 } else { 0.0 });
        let r = quad_gk15_adaptive(
            |t: Dual| Ok((-(th_d * t)).exp() * (t + th_d).sin()),
            QuadDomain::Finite(a_d, b_d),
            &cfg,
        )
        .expect("adaptive ref");
        if i == 0 {
            assert_close(v0, r.value.val, 1e-12, "GraphBuilder::quad_gk15 val");
        }
        ref_grad[i] = r.value.deriv;
    }
    for i in 0..3 {
        assert_close(
            g0[i],
            ref_grad[i],
            1e-11,
            &format!("GraphBuilder::quad_gk15 grad[{i}]"),
        );
    }

    // Exact HVP & Hessian through GraphBuilder::quad_gk15
    let (_, _, hess) = graph.eval_hessian(&pt, &mut ws).expect("quad hessian");
    let th_hd = HyperDual::new(pt[0], 1.0, 0.0, 0.0);
    let a_hd = HyperDual::new(pt[1], 0.0, 1.0, 0.0);
    let b_hd = HyperDual::constant(pt[2]);
    let mixed_hd = quad_gk15_adaptive(
        |t: HyperDual| Ok((-(th_hd * t)).exp() * (t + th_hd).sin()),
        QuadDomain::Finite(a_hd, b_hd),
        &cfg,
    )
    .expect("mixed HD ref");
    assert_close(
        hess[(0, 1)],
        mixed_hd.value.d12,
        1e-10,
        "GraphBuilder::quad_gk15 mixed Hessian d2F/dtheta da",
    );
}

// =============================================================================
// 2. DOPRI5 RK45, CONTD5, Forward Sensitivity, Checkpointed Adjoint & Graph ODE
// =============================================================================

/// Strongly dissipative 1D decay dy/dt = -k * y testing checkpointed adjoint stability
/// (where naive backward re-integration of y(t) explodes by exp(+k*T)!).
struct ExponentialDecayOde;

impl OdeRhs for ExponentialDecayOde {
    fn state_dim(&self) -> usize {
        1
    }

    fn param_dim(&self) -> usize {
        1
    }

    fn eval<S: QuadScalar>(&self, _t: f64, y: &[S], theta: &[S], dy: &mut [S]) -> SoResult<()> {
        dy[0] = (S::zero() - theta[0]) * y[0];
        Ok(())
    }
}

/// 2-compartment pharmacokinetic ODE with oral absorption (3 states, 5 params):
/// - y0: gut depot
/// - y1: central compartment
/// - y2: peripheral compartment
/// theta = [k_a, k_el, k_12, k_21, dose_rate_scale]
struct PkTwoCompOde;

impl OdeRhs for PkTwoCompOde {
    fn state_dim(&self) -> usize {
        3
    }

    fn param_dim(&self) -> usize {
        5
    }

    fn eval<S: QuadScalar>(&self, _t: f64, y: &[S], theta: &[S], dy: &mut [S]) -> SoResult<()> {
        let ka = theta[0];
        let kel = theta[1];
        let k12 = theta[2];
        let k21 = theta[3];
        let scale = theta[4];

        let absorb = ka * y[0];
        dy[0] = S::zero() - absorb;
        dy[1] = scale * absorb - (kel + k12) * y[1] + k21 * y[2];
        dy[2] = k12 * y[1] - k21 * y[2];
        Ok(())
    }
}

#[test]
fn ode_rk45_dissipative_checkpointed_adjoint_stays_exact_under_extreme_decay() {
    // k * T = 50 => exp(+50) ~ 5e21 would completely destroy naive backward y(t) re-integration!
    let k = 10.0_f64;
    let y0 = [2.5_f64];
    let t_obs = [0.0, 0.5, 1.5, 5.0];
    let adj_y = vec![vec![0.3], vec![1.2], vec![-0.7], vec![4.0]];

    let cfg = OdeConfig::builder()
        .with_abs_tol(1e-12)
        .with_rel_tol(1e-12)
        .build()
        .expect("valid OdeConfig");

    let sol = ode_rk45(&ExponentialDecayOde, 0.0, &y0, &[k], &t_obs, &cfg).expect("ode_rk45");
    for (m, &tm) in t_obs.iter().enumerate() {
        let exact = y0[0] * (-k * tm).exp();
        assert_close(sol.y_obs[m][0], exact, 1e-11, &format!("decay y({tm})"));
    }

    // Also test dense CONTD5 interpolation at an arbitrary interior midpoint.
    let mid = sol.trajectory.eval(0.275).expect("dense eval");
    assert_close(
        mid[0],
        y0[0] * (-k * 0.275).exp(),
        1e-10,
        "CONTD5 interior eval",
    );

    let adj = ode_rk45_adjoint(&ExponentialDecayOde, 0.0, &y0, &[k], &t_obs, &adj_y, &cfg)
        .expect("ode_rk45_adjoint");
    // Analytical L = sum_m w_m * y0 * exp(-k * t_m)
    let mut exact_gy0 = 0.0;
    let mut exact_gk = 0.0;
    for (m, &tm) in t_obs.iter().enumerate() {
        let e = (-k * tm).exp();
        exact_gy0 += adj_y[m][0] * e;
        exact_gk += adj_y[m][0] * (-tm * y0[0] * e);
    }
    assert_close(adj.grad_y0[0], exact_gy0, 1e-11, "dissipative grad_y0");
    assert_close(adj.grad_theta[0], exact_gk, 1e-11, "dissipative grad_k");
}

#[test]
fn ode_rk45_pk2comp_adjoint_matches_forward_sens_and_graph_builder() {
    let y0 = [10.0, 0.0, 0.0];
    let theta = [1.4, 0.35, 0.25, 0.15, 0.95];
    let t_obs = [0.25, 0.75, 1.5, 3.0, 6.0, 12.0];
    let cfg = OdeConfig::builder()
        .with_abs_tol(1e-12)
        .with_rel_tol(1e-12)
        .build()
        .expect("valid OdeConfig");

    let fs =
        ode_rk45_forward_sens(&PkTwoCompOde, 0.0, &y0, &theta, &t_obs, &cfg).expect("forward sens");

    // Partial state observation loss: L = sum_m 0.5 * (y1(t_m) - target_m)^2 + 0.2 * y2(t_last)
    let target_c = [2.0, 4.1, 3.8, 2.2, 0.9, 0.2];
    let mut adj_y_obs = vec![vec![0.0; 3]; t_obs.len()];
    for m in 0..t_obs.len() {
        adj_y_obs[m][1] = fs.y_obs[m][1] - target_c[m];
    }
    adj_y_obs[t_obs.len() - 1][2] += 0.2;

    // Exact reference gradients contracted from forward sensitivities
    let mut ref_gy0 = [0.0_f64; 3];
    let mut ref_gth = [0.0_f64; 5];
    for m in 0..t_obs.len() {
        for i in 0..3 {
            let w = adj_y_obs[m][i];
            if w != 0.0 {
                for j in 0..3 {
                    ref_gy0[j] += w * fs.dy_dy0[m][(i, j)];
                }
                for k in 0..5 {
                    ref_gth[k] += w * fs.dy_dtheta[m][(i, k)];
                }
            }
        }
    }

    let adj = ode_rk45_adjoint(&PkTwoCompOde, 0.0, &y0, &theta, &t_obs, &adj_y_obs, &cfg)
        .expect("pk adjoint");
    for j in 0..3 {
        assert_close(
            adj.grad_y0[j],
            ref_gy0[j],
            1e-10,
            &format!("PK adjoint vs forward_sens grad_y0[{j}]"),
        );
    }
    for k in 0..5 {
        assert_close(
            adj.grad_theta[k],
            ref_gth[k],
            1e-10,
            &format!("PK adjoint vs forward_sens grad_theta[{k}]"),
        );
    }

    // Now embed the EXACT same PK ODE inside GraphBuilder::ode_rk45!
    let mut gb = GraphBuilder::new();
    let y0_vars = gb.params("y0", 3);
    let th_vars = gb.params("theta", 5);
    let states = gb
        .ode_rk45(Arc::new(PkTwoCompOde), 0.0, &y0_vars, &th_vars, &t_obs, cfg)
        .expect("GraphBuilder::ode_rk45");
    let mut terms = Vec::new();
    let half = gb.constant(0.5);
    for (m, &tc) in target_c.iter().enumerate() {
        let tc_v = gb.constant(tc);
        let diff = gb.sub(states[m][1], tc_v);
        let sq = gb.square(diff);
        terms.push(gb.mul(half, sq));
    }
    let c02 = gb.constant(0.2);
    terms.push(gb.mul(c02, states[t_obs.len() - 1][2]));
    let loss = gb.sum(&terms);

    let graph = gb.compile(loss).expect("compile ODE graph");
    let mut ws = graph.new_workspace();
    let mut pt = Vec::new();
    pt.extend_from_slice(&y0);
    pt.extend_from_slice(&theta);

    let (val, grad_ref) = graph.eval_value_and_grad(&pt, &mut ws).expect("graph ode");
    let grad = grad_ref.to_vec();
    let mut expected_loss = 0.2 * fs.y_obs[t_obs.len() - 1][2];
    for (m, &tc) in target_c.iter().enumerate() {
        let d = fs.y_obs[m][1] - tc;
        expected_loss += 0.5 * d * d;
    }
    assert_close(val, expected_loss, 1e-11, "GraphBuilder::ode_rk45 loss");
    for j in 0..3 {
        assert_close(
            grad[j],
            ref_gy0[j],
            1e-10,
            &format!("GraphBuilder::ode_rk45 grad_y0[{j}]"),
        );
    }
    for k in 0..5 {
        assert_close(
            grad[3 + k],
            ref_gth[k],
            1e-10,
            &format!("GraphBuilder::ode_rk45 grad_theta[{k}]"),
        );
    }

    // Verify 2nd-order HVP cleanly returns UnsupportedOperation rather than panicking.
    let tangent = vec![1.0; 8];
    let hvp_res = graph.eval_hvp(&pt, &tangent, &mut ws);
    assert!(matches!(hvp_res, Err(SoError::UnsupportedOperation(_))));

    // Verify Hessian sparsity conservatively links all (y0, theta) parameters.
    let pat = graph
        .hessian_sparsity_subspace(&[0, 1, 2, 3, 4, 5, 6, 7])
        .expect("sparsity with ODE");
    assert_eq!(pat.dim(), 8);
    assert_eq!(pat.n_off_diag_edges(), 8 * 7 / 2);
}

#[test]
fn ode_rk45_zero_step_fast_path_when_t_obs_equals_t0() {
    let y0 = [1.5, -2.0, 0.75];
    let theta = [1.0, 0.2, 0.1, 0.1, 1.0];
    let cfg = OdeConfig::default();

    let sol = ode_rk45(&PkTwoCompOde, 2.0, &y0, &theta, &[2.0], &cfg).expect("0-step ode_rk45");
    assert_eq!(sol.trajectory.n_steps(), 0);
    assert_eq!(sol.y_obs[0], y0);

    let fs = ode_rk45_forward_sens(&PkTwoCompOde, 2.0, &y0, &theta, &[2.0], &cfg)
        .expect("0-step forward sens");
    assert_eq!(fs.n_steps, 0);
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_close(fs.dy_dy0[0][(i, j)], expected, 1e-15, "0-step dy_dy0");
        }
        for k in 0..5 {
            assert_close(fs.dy_dtheta[0][(i, k)], 0.0, 1e-15, "0-step dy_dtheta");
        }
    }

    let adj_y = vec![vec![0.4, -1.2, 3.3]];
    let adj = ode_rk45_adjoint(&PkTwoCompOde, 2.0, &y0, &theta, &[2.0], &adj_y, &cfg)
        .expect("0-step adjoint");
    assert_eq!(adj.n_forward_steps, 0);
    assert_eq!(adj.n_backward_steps, 0);
    assert_eq!(adj.grad_y0, adj_y[0]);
    assert_eq!(adj.grad_theta, vec![0.0; 5]);
}
