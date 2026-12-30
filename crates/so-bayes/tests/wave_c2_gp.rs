#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use std::f64::consts::PI;

use so_bayes::{
    ArdBaseKernel, ExactGp, ExactGpConfig, GpKernel, HsgpConfig, HsgpKernel, HsgpModel,
    HsgpPriorSpec, LogDensity, MarkovKernel1d, ModelBuilder, NutsConfig, Param, QuasiseparableGp1d,
    QuasiseparableGp1dConfig, SparseGp, SparseGpConfig, SparseGpMethod,
    hsgp_rq_spectral_density_quad, hsgp_spectral_density, r_hat, sample_nuts,
};
use so_core::{ConfigBuilder, Predictable, SoResult, SoRng};
use so_linalg::{Mat, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

/// 4-point central finite difference ($O(h^4)$ truncation error).
fn central_fd_4pt<F>(mut f: F, x: &[f64], h: f64) -> SoResult<Vec<f64>>
where
    F: FnMut(&[f64]) -> SoResult<f64>,
{
    let mut pt = x.to_vec();
    let mut grad = vec![0.0_f64; x.len()];
    for i in 0..x.len() {
        let x0 = x[i];
        pt[i] = x0 + 2.0 * h;
        let fp2 = f(&pt)?;
        pt[i] = x0 + h;
        let fp1 = f(&pt)?;
        pt[i] = x0 - h;
        let fm1 = f(&pt)?;
        pt[i] = x0 - 2.0 * h;
        let fm2 = f(&pt)?;
        pt[i] = x0;
        grad[i] = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h);
    }
    Ok(grad)
}

fn assert_close(got: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{ctx}: non-finite values got={got}, expected={expected}"
    );
    let scale = expected.abs().max(1.0);
    let err = (got - expected).abs();
    assert!(
        err <= tol * scale,
        "{ctx}: got={got:.15e}, expected={expected:.15e}, abs_err={err:.3e}, limit={:.3e}",
        tol * scale
    );
}

#[test]
fn kernel_all_13_variants_analytic_vs_central_fd_gradients() -> SoResult<()> {
    let x1 = [0.35, -0.82, 1.15];
    let x2 = [-0.45, 0.28, -0.10];

    let kernels: Vec<(&str, GpKernel)> = vec![
        ("rbf", GpKernel::rbf(1.3)),
        ("matern12", GpKernel::matern12(0.9)),
        ("matern32", GpKernel::matern32(1.1)),
        ("matern52", GpKernel::matern52(1.4)),
        ("rq", GpKernel::rational_quadratic(1.2, 2.3)),
        ("rq_tiny_t", GpKernel::rational_quadratic(1e4, 5.0)),
        ("periodic", GpKernel::periodic(0.85, 2.4)),
        ("linear", GpKernel::linear(0.7)),
        ("white_noise", GpKernel::white_noise(0.15)),
        ("constant", GpKernel::constant(2.2)),
        (
            "ard_rbf",
            GpKernel::ard(ArdBaseKernel::Rbf, vec![0.7, 1.3, 2.1]),
        ),
        (
            "ard_matern12",
            GpKernel::ard(ArdBaseKernel::Matern12, vec![0.8, 1.5, 0.6]),
        ),
        (
            "ard_matern32",
            GpKernel::ard(ArdBaseKernel::Matern32, vec![1.2, 0.9, 1.8]),
        ),
        (
            "ard_matern52",
            GpKernel::ard(ArdBaseKernel::Matern52, vec![0.9, 1.4, 1.1]),
        ),
        (
            "ard_rq",
            GpKernel::ard(
                ArdBaseKernel::RationalQuadratic { alpha: 1.7 },
                vec![0.75, 1.25, 1.6],
            ),
        ),
        ("scale_m52", GpKernel::matern52(1.2).scale(2.5)),
        (
            "sum_rbf_lin",
            GpKernel::rbf(1.1).scale(1.8).add(GpKernel::linear(0.6)),
        ),
        (
            "prod_m32_per",
            GpKernel::matern32(1.5).mul(GpKernel::periodic(0.9, 2.0)),
        ),
        (
            "nested_all",
            GpKernel::ard(
                ArdBaseKernel::RationalQuadratic { alpha: 1.8 },
                vec![0.8, 1.4, 1.1],
            )
            .mul(GpKernel::periodic(1.1, 2.7))
            .scale(2.1)
            .add(GpKernel::linear(0.5).mul(GpKernel::constant(1.3)))
            .add(GpKernel::white_noise(0.2)),
        ),
    ];

    for (name, kernel) in &kernels {
        let theta = kernel.pack_log_params()?;
        assert_eq!(theta.len(), kernel.n_params());
        assert_eq!(kernel.param_names().len(), kernel.n_params());

        // Cross-pair hyperparameter gradient check.
        let (val, grad) = kernel.eval_with_grads(&x1, &x2)?;
        assert_close(val, kernel.eval(&x1, &x2)?, 1e-14, &format!("{name} eval"));
        let fd = central_fd_4pt(|p| kernel.with_log_params(p)?.eval(&x1, &x2), &theta, 1e-4)?;
        for (idx, (&g, &f)) in grad.iter().zip(fd.iter()).enumerate() {
            assert_close(g, f, 1e-8, &format!("{name} cross param[{idx}]"));
        }

        // Self-diagonal hyperparameter gradient check (exercises WhiteNoise & r0 == 0).
        let (dval, dgrad) = kernel.eval_diag_with_grads(&x1)?;
        let fd_diag = central_fd_4pt(
            |p| Ok(kernel.with_log_params(p)?.eval_diag_with_grads(&x1)?.0),
            &theta,
            1e-4,
        )?;
        assert!(dval.is_finite());
        for (idx, (&g, &f)) in dgrad.iter().zip(fd_diag.iter()).enumerate() {
            assert_close(g, f, 1e-8, &format!("{name} diag param[{idx}]"));
        }

        // Spatial gradient d/dx1 k(x1, x2) check.
        let (sval, sgrad) = kernel.eval_spatial_grad(&x1, &x2)?;
        assert_close(sval, val, 1e-14, &format!("{name} spatial val"));
        let fd_sp = central_fd_4pt(|px| kernel.eval(px, &x2), &x1, 1e-5)?;
        for (idx, (&g, &f)) in sgrad.iter().zip(fd_sp.iter()).enumerate() {
            assert_close(g, f, 1e-8, &format!("{name} spatial[{idx}]"));
        }

        // Zero-distance spatial gradient must be finite (0/0-free).
        let (_, zgrad) = kernel.eval_spatial_grad(&x1, &x1)?;
        assert!(
            zgrad.iter().all(|v| v.is_finite()),
            "{name}: non-finite zero-distance spatial grad"
        );
    }
    Ok(())
}

#[test]
fn exact_gp_analytic_grad_lml_posterior_and_predictable() -> SoResult<()> {
    let mut rng = SoRng::seed(101);
    let n = 32usize;
    let d = 2usize;
    let x = Mat::from_fn(n, d, |_, _| 2.0 * rng.standard_normal());
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let x0 = x[(i, 0)];
            let x1 = x[(i, 1)];
            (1.2 * x0).sin() + 0.6 * (0.8 * x1).cos() + 0.1 * rng.standard_normal()
        })
        .collect();

    let kernel = GpKernel::ard(ArdBaseKernel::Matern52, vec![1.1, 1.5])
        .scale(1.6)
        .add(GpKernel::linear(0.5))
        .add(GpKernel::white_noise(0.02));
    let noise_var = 0.08;
    let jitter = 1e-8;

    let (lml, g_k, g_n) =
        ExactGp::log_marginal_likelihood_and_grad(x.as_ref(), &y, &kernel, noise_var, jitter)?;
    let mut theta = kernel.pack_log_params()?;
    theta.push(noise_var.ln());
    let n_k = kernel.n_params();

    let fd = central_fd_4pt(
        |p| {
            let k_p = kernel.with_log_params(&p[..n_k])?;
            let nv_p = p[n_k].exp();
            Ok(ExactGp::log_marginal_likelihood_and_grad(x.as_ref(), &y, &k_p, nv_p, jitter)?.0)
        },
        &theta,
        1e-4,
    )?;
    for p in 0..n_k {
        assert_close(g_k[p], fd[p], 1e-8, &format!("ExactGp grad_k[{p}]"));
    }
    assert_close(g_n, fd[n_k], 1e-8, "ExactGp grad_noise");
    assert!(lml.is_finite());

    // Fit via ConfigBuilder + L-BFGS-B and verify convergence, prediction, Predictable, summary, and layout parity.
    let cfg = ExactGp::builder(GpKernel::matern52(0.5).scale(0.5))
        .with_noise_variance(0.5)
        .with_max_iter(250)
        .build()?;
    let fit = ExactGp::fit(x.as_ref(), &y, &cfg)?;
    assert!(fit.converged, "ExactGp L-BFGS-B fit should converge");
    assert!(fit.log_marginal_likelihood.is_finite());

    let x_row_buf = mat_to_row_major(x.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, d)?;
    let fit_rm = ExactGp::fit(x_row, &y, &cfg)?;
    assert_close(
        fit.log_marginal_likelihood,
        fit_rm.log_marginal_likelihood,
        1e-12,
        "ExactGp row_major vs col_major LML",
    );

    let x_star = Mat::from_fn(8, d, |i, j| -1.5 + 0.4 * (i as f64) + 0.2 * (j as f64));
    let pred = fit.predict(x_star.as_ref())?;
    let pred_trait = Predictable::predict(&fit, &x_star.as_ref())?;
    assert_eq!(pred, pred_trait);
    let (mean_c, cov_c) = fit.predict_cov(x_star.as_ref())?;
    for i in 0..8 {
        assert_close(pred.mean[i], mean_c[i], 1e-13, "ExactGp cov mean");
        assert_close(pred.variance[i], cov_c[(i, i)], 1e-13, "ExactGp cov diag");
        assert!(pred.variance[i] >= 0.0);
        for j in 0..8 {
            assert_close(cov_c[(i, j)], cov_c[(j, i)], 1e-14, "ExactGp cov sym");
        }
    }
    let summary = fit.summary();
    assert!(summary.title.contains("Exact Gaussian Process"));
    assert!(!summary.rows.is_empty());
    Ok(())
}

#[test]
fn quasiseparable_gp1d_exact_match_to_exact_gp_and_grad_matern_12_32_52_and_sum() -> SoResult<()> {
    // Irregular, unsorted 1D training times including an exact duplicate timestamp!
    let t_train: [f64; 16] = [
        2.10, -1.40, 0.35, 3.80, -0.55, 0.35, 1.22, -2.15, 2.95, 0.05, 4.50, -0.90, 1.75, 0.80,
        -1.85, 3.15,
    ];
    let y_train: Vec<f64> = t_train
        .iter()
        .enumerate()
        .map(|(i, &t)| (1.1 * t).sin() + 0.4 * (0.5 * t).cos() + 0.05 * ((i as f64) - 7.5) * 0.1)
        .collect();
    let x_mat = Mat::from_fn(t_train.len(), 1, |i, _| t_train[i]);

    // Irregular unsorted query times: before t_min, between, at exact train point,
    // within 1e-13 of a train point (tests tiny dt < 1e-12 guard), and after t_max.
    let t_star = [
        5.20,
        -3.10,
        0.35,
        0.35 + 1e-13,
        1.50,
        -0.10,
        2.55,
        -1.40 - 2e-13,
    ];
    let x_star = Mat::from_fn(t_star.len(), 1, |i, _| t_star[i]);
    let noise_var = 0.12;

    let kernels: Vec<(&str, MarkovKernel1d)> = vec![
        ("matern12", MarkovKernel1d::matern12(1.7, 1.3)),
        ("matern32", MarkovKernel1d::matern32(2.1, 0.85)),
        ("matern52", MarkovKernel1d::matern52(1.4, 1.15)),
        (
            "sum_12_32_52",
            MarkovKernel1d::matern12(0.8, 0.7)
                .add(MarkovKernel1d::matern32(1.1, 1.4))
                .add(MarkovKernel1d::matern52(0.6, 2.2)),
        ),
    ];

    for (name, mk) in &kernels {
        let gp_k = mk.to_gp_kernel();
        // Roundtrip conversion check.
        let mk_back = MarkovKernel1d::from_gp_kernel(&gp_k)?;
        assert_eq!(mk.state_dim(), mk_back.state_dim());

        // 1. Exact LML & analytic gradient match to ExactGp and to 4-point central FD.
        let (lml_q, gk_q, gn_q) = QuasiseparableGp1d::log_marginal_likelihood_and_grad(
            &t_train, &y_train, mk, noise_var,
        )?;
        let (lml_e, gk_e, gn_e) = ExactGp::log_marginal_likelihood_and_grad(
            x_mat.as_ref(),
            &y_train,
            &gp_k,
            noise_var,
            0.0,
        )?;

        assert_close(lml_q, lml_e, 1e-10, &format!("{name} LML vs ExactGp"));
        assert_close(gn_q, gn_e, 1e-8, &format!("{name} grad_noise vs ExactGp"));
        assert_eq!(gk_q.len(), gk_e.len());
        for p in 0..gk_q.len() {
            assert_close(
                gk_q[p],
                gk_e[p],
                1e-8,
                &format!("{name} grad_k[{p}] vs ExactGp"),
            );
        }

        // Independent central-FD verification of forward-sensitivity gradient.
        let mut theta = mk.pack_log_params()?;
        theta.push(noise_var.ln());
        let n_k = mk.n_params();
        let fd = central_fd_4pt(
            |p| {
                let k_p = mk.with_log_params(&p[..n_k])?;
                let nv_p = p[n_k].exp();
                Ok(QuasiseparableGp1d::log_marginal_likelihood_and_grad(
                    &t_train, &y_train, &k_p, nv_p,
                )?
                .0)
            },
            &theta,
            1e-4,
        )?;
        for p in 0..n_k {
            assert_close(gk_q[p], fd[p], 1e-8, &format!("{name} grad_k[{p}] vs FD"));
        }
        assert_close(gn_q, fd[n_k], 1e-8, &format!("{name} grad_noise vs FD"));

        // 2. Exact RTS smoother posterior (mean & variance) match to ExactGp!
        let q_cfg = QuasiseparableGp1d::builder(mk.clone())
            .with_noise_variance(noise_var)
            .with_optimize_hyperparams(false)
            .with_optimize_noise(false)
            .build()?;
        let q_fit = QuasiseparableGp1d::fit(&t_train, &y_train, &q_cfg)?;

        let e_cfg = ExactGp::builder(gp_k)
            .with_noise_variance(noise_var)
            .with_optimize_hyperparams(false)
            .with_optimize_noise(false)
            .with_jitter(0.0)
            .build()?;
        let e_fit = ExactGp::fit(x_mat.as_ref(), &y_train, &e_cfg)?;

        let q_pred = q_fit.predict(&t_star)?;
        let e_pred = e_fit.predict(x_star.as_ref())?;
        for i in 0..t_star.len() {
            assert_close(
                q_pred.mean[i],
                e_pred.mean[i],
                1e-10,
                &format!("{name} RTS mean[{i}] vs ExactGp"),
            );
            assert_close(
                q_pred.variance[i],
                e_pred.variance[i],
                1e-10,
                &format!("{name} RTS var[{i}] vs ExactGp"),
            );
        }
    }

    // 3. L-BFGS-B optimization, Predictable traits, and summary check.
    let fit_cfg = QuasiseparableGp1dConfig::builder(MarkovKernel1d::matern52(0.5, 0.5))
        .with_noise_variance(0.5)
        .with_max_iter(100)
        .build()?;
    let fit = QuasiseparableGp1d::fit(&t_train, &y_train, &fit_cfg)?;
    let p_slice = Predictable::predict(&fit, t_star.as_slice())?;
    let p_mat = Predictable::predict(&fit, &x_star.as_ref())?;
    assert_eq!(p_slice, p_mat);
    let summary = fit.summary();
    assert!(summary.title.contains("Quasiseparable"));
    Ok(())
}

#[test]
fn sparse_gp_vfe_dtc_fitc_grads_z_and_exact_gp_equivalence() -> SoResult<()> {
    let mut rng = SoRng::seed(303);
    let n = 24usize;
    let m = 8usize;
    let d = 2usize;
    let x = Mat::from_fn(n, d, |_, _| 1.5 * rng.standard_normal());
    let z = Mat::from_fn(m, d, |_, _| 1.2 * rng.standard_normal());
    let y: Vec<f64> = (0..n)
        .map(|i| (x[(i, 0)]).sin() + 0.5 * x[(i, 1)] + 0.1 * rng.standard_normal())
        .collect();

    // Test both stationary (mean_diag = 2.5 > 1.0 -> exercises adaptive jitter chain rule!)
    // and non-stationary Linear + Rbf composite (exercises d_z k(z, z) != 0!).
    let test_kernels = [
        ("scaled_matern52", GpKernel::matern52(1.1).scale(2.5)),
        (
            "linear_plus_rbf",
            GpKernel::rbf(1.2).scale(1.5).add(GpKernel::linear(0.7)),
        ),
    ];
    let noise_var: f64 = 0.09;
    let jitter: f64 = 1e-6;

    for (k_name, kernel) in &test_kernels {
        let n_k = kernel.n_params();
        let mut pack = kernel.pack_log_params()?;
        pack.push(noise_var.ln());
        let z_rm = mat_to_row_major(z.as_ref());
        pack.extend_from_slice(&z_rm);

        for method in [
            SparseGpMethod::Vfe,
            SparseGpMethod::Dtc,
            SparseGpMethod::Fitc,
        ] {
            let res = SparseGp::objective_and_grad(
                x.as_ref(),
                z.as_ref(),
                &y,
                kernel,
                noise_var,
                method,
                jitter,
            )?;
            let fd = central_fd_4pt(
                |p| {
                    let k_p = kernel.with_log_params(&p[..n_k])?;
                    let nv_p = p[n_k].exp();
                    let z_p = Mat::from_fn(m, d, |a, r| p[n_k + 1 + a * d + r]);
                    Ok(SparseGp::objective_and_grad(
                        x.as_ref(),
                        z_p.as_ref(),
                        &y,
                        &k_p,
                        nv_p,
                        method,
                        jitter,
                    )?
                    .objective)
                },
                &pack,
                1e-4,
            )?;

            for p in 0..n_k {
                assert_close(
                    res.grad_log_kernel[p],
                    fd[p],
                    1e-8,
                    &format!("{k_name}/{method:?} grad_k[{p}]"),
                );
            }
            assert_close(
                res.grad_log_noise,
                fd[n_k],
                1e-8,
                &format!("{k_name}/{method:?} grad_noise"),
            );
            for a in 0..m {
                for r in 0..d {
                    let got = res.grad_inducing[(a, r)];
                    let exp = fd[n_k + 1 + a * d + r];
                    assert_close(
                        got,
                        exp,
                        1e-8,
                        &format!("{k_name}/{method:?} grad_Z[{a},{r}]"),
                    );
                }
            }
        }
    }

    // Exact match to ExactGp when Z = X for all 3 methods (Vfe, Dtc, Fitc)!
    let k_eq = GpKernel::matern52(1.2).scale(1.4);
    let exact_cfg = ExactGpConfig::builder(k_eq.clone())
        .with_noise_variance(noise_var)
        .with_optimize_hyperparams(false)
        .with_optimize_noise(false)
        .with_jitter(1e-10)
        .build()?;
    let exact_fit = ExactGp::fit(x.as_ref(), &y, &exact_cfg)?;
    let x_star = Mat::from_fn(6, d, |i, j| -1.0 + 0.4 * (i as f64) + 0.3 * (j as f64));
    let exact_pred = exact_fit.predict(x_star.as_ref())?;

    for method in [
        SparseGpMethod::Vfe,
        SparseGpMethod::Dtc,
        SparseGpMethod::Fitc,
    ] {
        let sp_cfg = SparseGpConfig::builder(k_eq.clone(), method)
            .with_inducing_points(x.clone())
            .with_noise_variance(noise_var)
            .with_optimize_hyperparams(false)
            .with_optimize_noise(false)
            .with_jitter(1e-10)
            .build()?;
        let sp_fit = SparseGp::fit(x.as_ref(), &y, &sp_cfg)?;
        assert_close(
            sp_fit.objective,
            exact_fit.log_marginal_likelihood,
            1e-7,
            &format!("SparseGp({method:?}) Z=X objective vs ExactGp"),
        );
        let sp_pred = sp_fit.predict(x_star.as_ref())?;
        for q in 0..6 {
            assert_close(
                sp_pred.mean[q],
                exact_pred.mean[q],
                1e-7,
                &format!("SparseGp({method:?}) Z=X mean[{q}]"),
            );
            assert_close(
                sp_pred.variance[q],
                exact_pred.variance[q],
                1e-7,
                &format!("SparseGp({method:?}) Z=X var[{q}]"),
            );
        }
    }

    // VFE variational lower bound inequality: ELBO(Z) <= Exact LML when M < N.
    let vfe_sub = SparseGp::objective_and_grad(
        x.as_ref(),
        z.as_ref(),
        &y,
        &k_eq,
        noise_var,
        SparseGpMethod::Vfe,
        1e-8,
    )?;
    assert!(
        vfe_sub.objective <= exact_fit.log_marginal_likelihood + 1e-8,
        "VFE ELBO ({}) must lower-bound Exact LML ({})",
        vfe_sub.objective,
        exact_fit.log_marginal_likelihood
    );

    // Joint optimization with optimize_inducing = true strictly improves ELBO.
    let fit_cfg = SparseGp::builder(GpKernel::rbf(0.6).scale(0.8), SparseGpMethod::Vfe)
        .with_inducing_points(z.clone())
        .with_noise_variance(0.3)
        .with_optimize_inducing(true)
        .with_max_iter(80)
        .build()?;
    let init_elbo = SparseGp::objective_and_grad(
        x.as_ref(),
        z.as_ref(),
        &y,
        &fit_cfg.kernel,
        fit_cfg.noise_variance,
        SparseGpMethod::Vfe,
        fit_cfg.jitter,
    )?
    .objective;
    let sp_fit = SparseGp::fit(x.as_ref(), &y, &fit_cfg)?;
    assert!(
        sp_fit.objective > init_elbo,
        "joint VFE optimization should increase ELBO: {} vs {init_elbo}",
        sp_fit.objective
    );
    let pred = Predictable::predict(&sp_fit, &x_star.as_ref())?;
    let (mc, cov) = sp_fit.predict_cov(x_star.as_ref())?;
    for q in 0..6 {
        assert_close(pred.mean[q], mc[q], 1e-13, "SparseGp cov mean");
        assert_close(pred.variance[q], cov[(q, q)], 1e-13, "SparseGp cov diag");
    }
    assert!(sp_fit.summary().title.contains("VFE"));
    Ok(())
}

#[test]
fn hsgp_rq_saddle_quadrature_extreme_regimes_and_var_graph_ad() -> SoResult<()> {
    // Verify exact saddle-centered adaptive-width quadrature (< 1e-13 rel error vs Bessel)
    // across extreme regimes including nu <= 0 with tiny Omega and large alpha.
    let cases: &[(&str, &[f64], &[f64], f64)] = &[
        ("d2_alpha1_tiny_omega", &[1e-3, 0.0], &[1.0, 1.0], 1.0),
        (
            "d3_alpha05_tiny_omega",
            &[1e-3, 0.0, 0.0],
            &[1.0, 1.0, 1.0],
            0.5,
        ),
        ("d1_alpha03_small", &[1e-2], &[1.0], 0.3),
        ("d2_alpha25_moderate", &[1.5, 2.0], &[0.8, 1.3], 2.5),
        ("d3_alpha25_large", &[0.4, 0.5, 0.6], &[1.2, 0.9, 1.1], 25.0),
        ("d1_alpha50_high_freq", &[8.0], &[1.25], 50.0),
    ];

    for &(label, omega, ls, alpha) in cases {
        let s_bessel =
            hsgp_spectral_density(HsgpKernel::RationalQuadratic, omega, 1.8, ls, Some(alpha))?;
        let s_quad = hsgp_rq_spectral_density_quad(omega, 1.8, ls, alpha)?;
        let rel_err = (s_quad - s_bessel).abs() / s_bessel.abs().max(1e-300);
        assert!(
            rel_err < 1e-12,
            "{label}: quad={s_quad:.16e}, bessel={s_bessel:.16e}, rel_err={rel_err:.3e}"
        );
    }

    // Verify ModelBuilder::add_hsgp with RationalQuadratic and differentiable Var hyperparameters
    // compiles and produces exact reverse-mode AD gradients matching central FD!
    let x = Mat::from_fn(12, 2, |i, j| -1.5 + 0.27 * (i as f64) + 0.3 * (j as f64));
    let y: Vec<f64> = (0..12).map(|i| (0.6 * (i as f64)).sin()).collect();

    let mut mb = ModelBuilder::new();
    let var = mb.half_normal("variance", 2.0)?;
    let ls = mb.half_normal("length_scale", 2.0)?;
    let alpha = mb.gamma("alpha", 2.0, 1.0)?;
    let sigma = mb.half_normal("sigma", 1.0)?;
    let spec = HsgpPriorSpec::isotropic(HsgpKernel::RationalQuadratic, 5, var, ls)
        .with_n_basis(vec![4, 4])
        .with_alpha(alpha);
    let hsgp = mb.add_hsgp("f", x.as_ref(), &spec)?;
    mb.observe_hsgp_normal("y", &hsgp, None, sigma, &y)?;
    let model = mb.compile()?;

    // Evaluate at alpha = exp(-0.7) < d/2 = 1.0 (nu < 0!) AND at alpha = exp(1.0) > d/2 (nu > 0!).
    for &log_alpha in &[-0.7_f64, 1.0_f64] {
        let mut z = vec![0.15_f64; model.dim()];
        z[0] = 0.3; // log variance
        z[1] = 0.2; // log length_scale
        z[2] = log_alpha; // log alpha
        z[3] = -0.8; // log sigma
        let mut grad = vec![0.0_f64; model.dim()];
        let lp = model.logp_and_grad(&z, &mut grad)?;
        assert!(lp.is_finite());
        let fd = central_fd_4pt(|p| model.logp(p), &z, 1e-4)?;
        for idx in 0..model.dim() {
            assert_close(
                grad[idx],
                fd[idx],
                1e-7,
                &format!("add_hsgp RQ AD grad[{idx}] at log_alpha={log_alpha}"),
            );
        }
    }
    Ok(())
}

#[test]
fn hsgp_standalone_grads_and_convergence_to_exact_gp_1d_and_2d() -> SoResult<()> {
    // 1. Analytic vs central-FD gradient check for all 5 HSGP kernels in 1D & 2D ARD.
    let mut rng = SoRng::seed(404);
    let x1d = Mat::from_fn(25, 1, |i, _| -2.0 + 4.0 * (i as f64) / 24.0);
    let y1d: Vec<f64> = (0..25)
        .map(|i| (1.5 * x1d[(i, 0)]).sin() + 0.1 * rng.standard_normal())
        .collect();
    let x2d = Mat::from_fn(24, 2, |_, _| rng.standard_normal());
    let y2d: Vec<f64> = (0..24)
        .map(|i| (x2d[(i, 0)]).sin() + 0.5 * (x2d[(i, 1)]).cos() + 0.1 * rng.standard_normal())
        .collect();

    for kernel in [
        HsgpKernel::Rbf,
        HsgpKernel::Matern12,
        HsgpKernel::Matern32,
        HsgpKernel::Matern52,
        HsgpKernel::RationalQuadratic,
    ] {
        // 1D gradient check
        let cfg1 = HsgpConfig::builder(kernel)
            .with_n_basis(vec![16])
            .with_variance(1.5)
            .with_length_scale(0.9)
            .with_alpha(1.8)
            .with_noise_variance(0.08)
            .build()?;
        let (lml1, grad1) = HsgpModel::log_marginal_likelihood_and_grad(x1d.as_ref(), &y1d, &cfg1)?;
        assert!(lml1.is_finite());
        let mut p1 = vec![cfg1.variance.ln(), cfg1.length_scales[0].ln()];
        if kernel == HsgpKernel::RationalQuadratic {
            p1.push(cfg1.alpha.ln());
        }
        p1.push(cfg1.noise_variance.ln());
        let fd1 = central_fd_4pt(
            |p| {
                let mut c = cfg1.clone();
                c.variance = p[0].exp();
                c.length_scales = vec![p[1].exp()];
                let mut idx = 2;
                if kernel == HsgpKernel::RationalQuadratic {
                    c.alpha = p[idx].exp();
                    idx += 1;
                }
                c.noise_variance = p[idx].exp();
                Ok(HsgpModel::log_marginal_likelihood_and_grad(x1d.as_ref(), &y1d, &c)?.0)
            },
            &p1,
            1e-4,
        )?;
        for j in 0..grad1.len() {
            assert_close(
                grad1[j],
                fd1[j],
                1e-8,
                &format!("Hsgp 1D {kernel:?} g[{j}]"),
            );
        }

        // 2D ARD gradient check
        let cfg2 = HsgpConfig::builder(kernel)
            .with_n_basis(vec![6, 6])
            .with_variance(1.3)
            .with_ard_length_scales(vec![0.8, 1.4])
            .with_alpha(2.1)
            .with_noise_variance(0.1)
            .build()?;
        let (_, grad2) = HsgpModel::log_marginal_likelihood_and_grad(x2d.as_ref(), &y2d, &cfg2)?;
        let mut p2 = vec![
            cfg2.variance.ln(),
            cfg2.length_scales[0].ln(),
            cfg2.length_scales[1].ln(),
        ];
        if kernel == HsgpKernel::RationalQuadratic {
            p2.push(cfg2.alpha.ln());
        }
        p2.push(cfg2.noise_variance.ln());
        let fd2 = central_fd_4pt(
            |p| {
                let mut c = cfg2.clone();
                c.variance = p[0].exp();
                c.length_scales = vec![p[1].exp(), p[2].exp()];
                let mut idx = 3;
                if kernel == HsgpKernel::RationalQuadratic {
                    c.alpha = p[idx].exp();
                    idx += 1;
                }
                c.noise_variance = p[idx].exp();
                Ok(HsgpModel::log_marginal_likelihood_and_grad(x2d.as_ref(), &y2d, &c)?.0)
            },
            &p2,
            1e-4,
        )?;
        for j in 0..grad2.len() {
            assert_close(
                grad2[j],
                fd2[j],
                1e-8,
                &format!("Hsgp 2D {kernel:?} g[{j}]"),
            );
        }
    }

    // 2. Convergence of 1D HSGP to ExactGp as M increases.
    let exact_cfg = ExactGpConfig::builder(GpKernel::rbf(0.8).scale(1.2))
        .with_noise_variance(0.1)
        .with_optimize_hyperparams(false)
        .with_optimize_noise(false)
        .with_jitter(1e-9)
        .build()?;
    let exact_fit = ExactGp::fit(x1d.as_ref(), &y1d, &exact_cfg)?;
    let x_test = Mat::from_fn(10, 1, |i, _| -1.5 + 3.0 * (i as f64) / 9.0);
    let exact_pred = exact_fit.predict(x_test.as_ref())?;

    let mut prev_err = f64::INFINITY;
    for &m in &[8usize, 18, 36] {
        let h_cfg = HsgpConfig::builder(HsgpKernel::Rbf)
            .with_n_basis(vec![m])
            .with_boundary_factors(vec![2.5])
            .with_variance(1.2)
            .with_length_scale(0.8)
            .with_noise_variance(0.1)
            .with_optimize_hyperparams(false)
            .with_optimize_noise(false)
            .build()?;
        let h_fit = HsgpModel::fit(x1d.as_ref(), &y1d, &h_cfg)?;
        let h_pred = Predictable::predict(&h_fit, &x_test.as_ref())?;
        let lml_err = (h_fit.log_marginal_likelihood - exact_fit.log_marginal_likelihood).abs();
        let mean_err = h_pred
            .mean
            .iter()
            .zip(exact_pred.mean.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            lml_err < prev_err,
            "HSGP LML error should decrease with M={m}: {lml_err} vs {prev_err}"
        );
        prev_err = lml_err;
        if m == 36 {
            assert!(lml_err < 1e-4, "HSGP M=36 LML err too large: {lml_err}");
            assert!(mean_err < 1e-4, "HSGP M=36 mean err too large: {mean_err}");
        }
    }

    // 3. Standalone HSGP L-BFGS-B optimization & summary.
    let fit_cfg = HsgpModel::builder(HsgpKernel::Matern52)
        .with_n_basis(vec![20])
        .with_variance(0.5)
        .with_length_scale(0.5)
        .with_noise_variance(0.5)
        .build()?;
    let fit = HsgpModel::fit(x1d.as_ref(), &y1d, &fit_cfg)?;
    let (mc, cov) = fit.predict_cov(x_test.as_ref())?;
    let pred = fit.predict(x_test.as_ref())?;
    for i in 0..10 {
        assert_close(pred.mean[i], mc[i], 1e-13, "Hsgp cov mean");
        assert_close(pred.variance[i], cov[(i, i)], 1e-13, "Hsgp cov diag");
    }
    assert!(fit.summary().title.contains("HSGP"));
    Ok(())
}

#[test]
fn hsgp_model_builder_nuts_1d_gaussian_and_bernoulli() -> SoResult<()> {
    // 1. Gaussian HSGP with learned variance, length_scale, and noise sigma sampled via NUTS!
    let mut rng = SoRng::seed(505);
    let n = 60usize;
    let x_vec: Vec<f64> = (0..n)
        .map(|i| -PI + 2.0 * PI * (i as f64) / ((n - 1) as f64))
        .collect();
    let x_mat = Mat::from_fn(n, 1, |i, _| x_vec[i]);
    let f_true: Vec<f64> = x_vec.iter().map(|&xi| (1.2 * xi).sin()).collect();
    let y: Vec<f64> = f_true
        .iter()
        .map(|&fi| fi + 0.25 * rng.standard_normal())
        .collect();

    let mut mb = ModelBuilder::new();
    let gp_var = mb.half_normal("gp_var", 2.0)?;
    let gp_ls = mb.gamma("gp_ls", 3.0, 2.0)?;
    let sigma = mb.half_normal("sigma", 1.0)?;
    let spec = HsgpPriorSpec::isotropic(HsgpKernel::Matern52, 16, gp_var, gp_ls)
        .with_boundary_factors(vec![1.5]);
    let hsgp = mb.add_hsgp("gp", x_mat.as_ref(), &spec)?;
    mb.observe_hsgp_normal("y", &hsgp, None, sigma, &y)?;
    for (j, &bj) in hsgp.beta.iter().enumerate() {
        mb.deterministic(format!("beta[{j}]"), bj);
    }
    let model = mb.compile()?;

    let nuts_cfg = NutsConfig {
        n_chains: 2,
        n_warmup: 200,
        n_draws: 200,
        target_accept: 0.88,
        max_treedepth: 8,
        compute_log_lik: false,
        seed: 77,
        ..NutsConfig::default()
    };
    let idata = sample_nuts(&model, &nuts_cfg)?;
    assert!(
        idata.total_divergences() <= 10,
        "non-centered HSGP should avoid funnel divergences, got {}",
        idata.total_divergences()
    );
    let rhat_sigma = r_hat(&idata.param_chains("sigma")?)?;
    assert!(rhat_sigma < 1.15, "rhat_sigma={rhat_sigma}");

    // Reconstruct posterior mean of f = Phi * E[beta] and check RMSE against sin(1.2 x).
    let m = hsgp.basis.n_basis_total();
    let mut beta_mean = Vec::with_capacity(m);
    for j in 0..m {
        let draws = idata.param_flat(&format!("beta[{j}]"))?;
        beta_mean.push(draws.iter().sum::<f64>() / (draws.len() as f64));
    }
    let phi = hsgp.basis.phi();
    let mut sq_err = 0.0_f64;
    for i in 0..n {
        let mut f_hat = 0.0_f64;
        for j in 0..m {
            f_hat += phi[(i, j)] * beta_mean[j];
        }
        let diff = f_hat - f_true[i];
        sq_err += diff * diff;
    }
    let rmse = (sq_err / (n as f64)).sqrt();
    assert!(
        rmse < 0.25,
        "HSGP NUTS posterior mean RMSE too high: {rmse:.4}"
    );

    // 2. Non-Gaussian HSGP: Bernoulli-logit using hsgp.f directly!
    let x_cls = Mat::from_fn(24, 1, |i, _| -2.0 + 4.0 * (i as f64) / 23.0);
    let y_cls: Vec<f64> = (0..24)
        .map(|i| if x_cls[(i, 0)] > 0.0 { 1.0 } else { 0.0 })
        .collect();
    let mut mb_cls = ModelBuilder::new();
    let spec_cls =
        HsgpPriorSpec::isotropic(HsgpKernel::Rbf, 8, Param::Const(2.0), Param::Const(1.2));
    let hsgp_cls = mb_cls.add_hsgp("logit_gp", x_cls.as_ref(), &spec_cls)?;
    mb_cls.observe_bernoulli_logit("y_cls", &hsgp_cls.f, &y_cls)?;
    let model_cls = mb_cls.compile()?;
    let idata_cls = sample_nuts(
        &model_cls,
        &NutsConfig {
            n_chains: 2,
            n_warmup: 80,
            n_draws: 80,
            max_treedepth: 7,
            compute_log_lik: false,
            seed: 91,
            ..NutsConfig::default()
        },
    )?;
    assert_eq!(idata_cls.n_chains, 2);

    // Dual-layout parity check on HsgpBasis::new
    let x_col_buf: Vec<f64> = x_vec.clone();
    let x_col = mat_ref_col_major(&x_col_buf, n, 1)?;
    let x_row = mat_ref_row_major(&x_col_buf, n, 1)?;
    let b_col = so_bayes::HsgpBasis::new(x_col, &[12], &[1.5])?;
    let b_row = so_bayes::HsgpBasis::new(x_row, &[12], &[1.5])?;
    for i in 0..n {
        for j in 0..12 {
            assert_close(
                b_col.phi()[(i, j)],
                b_row.phi()[(i, j)],
                1e-15,
                "HsgpBasis col vs row",
            );
        }
    }
    Ok(())
}
