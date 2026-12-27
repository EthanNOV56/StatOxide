use std::f64::consts::PI;

use so_autodiff::lower_tri_index;
use so_core::SoRng;
use so_dist::{ContinuousDist, Normal};
use so_linalg::mat_from_row_major;

use crate::*;

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / (xs.len() as f64)
}

fn sd(xs: &[f64]) -> f64 {
    let m = mean(xs);
    let var = xs.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / ((xs.len() - 1) as f64);
    var.sqrt()
}

fn assert_close(got: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{ctx}: non-finite got={got}, expected={expected}"
    );
    let err = (got - expected).abs();
    assert!(
        err <= tol,
        "{ctx}: got={got:.8}, expected={expected:.8}, err={err:.3e} > tol={tol:.3e}"
    );
}

#[test]
fn conjugate_normal_normal_all_inference_engines_and_exact_log_z() {
    // Conjugate model: mu ~ N(2.0, 1.5^2), y_i ~ N(mu, 1.2^2), n = 25.
    let mu0 = 2.0_f64;
    let tau0 = 1.5_f64;
    let sigma = 1.2_f64;
    let mut rng = SoRng::seed(101);
    let n = 25usize;
    let y: Vec<f64> = (0..n)
        .map(|_| 4.5 + sigma * rng.standard_normal())
        .collect();

    // Exact closed-form posterior and log marginal likelihood.
    let y_bar = mean(&y);
    let s_yy: f64 = y.iter().map(|&yi| (yi - y_bar).powi(2)).sum();
    let prec_post = 1.0 / (tau0 * tau0) + (n as f64) / (sigma * sigma);
    let var_post = 1.0 / prec_post;
    let sd_post = var_post.sqrt();
    let mean_post = var_post * (mu0 / (tau0 * tau0) + (n as f64) * y_bar / (sigma * sigma));

    let denom_z = sigma * sigma + (n as f64) * tau0 * tau0;
    let exact_log_z = -0.5 * (n as f64) * (2.0 * PI).ln()
        - ((n - 1) as f64) * sigma.ln()
        - 0.5 * denom_z.ln()
        - s_yy / (2.0 * sigma * sigma)
        - (n as f64) * (y_bar - mu0).powi(2) / (2.0 * denom_z);

    let mut mb = ModelBuilder::new();
    let mu = mb.normal("mu", mu0, tau0).unwrap();
    mb.observe_normal("y", mu, sigma, &y).unwrap();
    let model = mb.compile().unwrap();

    // Cross-check pointwise log-likelihood sum == compiled lik_graph to machine precision.
    let test_z = [mean_post];
    let (_, ll_graph) = model.eval_prior_and_lik(&test_z).unwrap();
    let pw = model
        .eval_pointwise_log_lik(&[vec![test_z.to_vec()]])
        .unwrap();
    let pw_sum: f64 = pw[0][0].iter().sum();
    assert_close(
        pw_sum,
        ll_graph,
        1e-12,
        "pointwise log_lik sum vs fused graph",
    );

    // 1. Laplace Approximation (exact for Gaussian-Gaussian to machine precision!)
    let lap = fit_laplace(
        &model,
        &LaplaceConfig {
            n_draws: 800,
            seed: 1,
            ..LaplaceConfig::default()
        },
    )
    .unwrap();
    assert!(lap.converged);
    assert_close(lap.mode_constrained[0], mean_post, 1e-10, "Laplace mean");
    assert_close(lap.std_unconstrained[0], sd_post, 1e-10, "Laplace sd");
    assert_close(
        lap.log_marginal_likelihood,
        exact_log_z,
        1e-10,
        "Laplace exact log Z",
    );

    // 2. NUTS (Diagonal mass matrix)
    let nuts = sample_nuts(
        &model,
        &NutsConfig {
            n_chains: 4,
            n_warmup: 300,
            n_draws: 400,
            seed: 2,
            ..NutsConfig::default()
        },
    )
    .unwrap();
    assert_eq!(nuts.total_divergences(), 0);
    let nuts_s = summarize(&nuts, 0.94).unwrap();
    let mu_nuts = nuts_s.get("mu").unwrap();
    assert!(mu_nuts.r_hat < 1.02, "NUTS r_hat={}", mu_nuts.r_hat);
    assert_close(mu_nuts.mean, mean_post, 0.04, "NUTS mean");
    assert_close(mu_nuts.sd, sd_post, 0.03, "NUTS sd");

    // 3. Static HMC
    let hmc = sample_hmc(
        &model,
        &HmcConfig {
            n_chains: 2,
            n_warmup: 250,
            n_draws: 400,
            n_leapfrog: 8,
            seed: 3,
            ..HmcConfig::default()
        },
    )
    .unwrap();
    let hmc_mu = hmc.param_flat("mu").unwrap();
    assert_close(mean(&hmc_mu), mean_post, 0.05, "HMC mean");
    assert_close(sd(&hmc_mu), sd_post, 0.04, "HMC sd");

    // 4. Slice Sampler (gradient-free)
    let slice = sample_slice(
        &model,
        &SliceConfig {
            n_chains: 2,
            n_warmup: 150,
            n_draws: 400,
            seed: 4,
            ..SliceConfig::default()
        },
    )
    .unwrap();
    let slice_mu = slice.param_flat("mu").unwrap();
    assert_close(mean(&slice_mu), mean_post, 0.05, "Slice mean");
    assert_close(sd(&slice_mu), sd_post, 0.04, "Slice sd");

    // 5. Adaptive Metropolis-Hastings
    let mh = sample_metropolis(
        &model,
        &MetropolisConfig {
            n_chains: 2,
            n_warmup: 400,
            n_draws: 800,
            seed: 5,
            ..MetropolisConfig::default()
        },
    )
    .unwrap();
    let mh_mu = mh.param_flat("mu").unwrap();
    assert_close(mean(&mh_mu), mean_post, 0.06, "Adaptive MH mean");
    assert_close(sd(&mh_mu), sd_post, 0.05, "Adaptive MH sd");

    // 6. Mean-Field ADVI
    let advi_mf = fit_advi(
        &model,
        &AdviConfig {
            mode: AdviMode::MeanField,
            max_iter: 1500,
            learning_rate: 0.08,
            mc_samples: 8,
            n_draws: 600,
            seed: 6,
            ..AdviConfig::default()
        },
    )
    .unwrap();
    assert_close(advi_mf.mean[0], mean_post, 0.04, "ADVI MF mean");
    assert_close(advi_mf.std[0], sd_post, 0.04, "ADVI MF sd");
    assert_close(
        advi_mf.final_elbo,
        exact_log_z,
        0.05,
        "ADVI MF ELBO == log Z",
    );

    // 7. Full-Rank ADVI
    let advi_fr = fit_advi(
        &model,
        &AdviConfig {
            mode: AdviMode::FullRank,
            max_iter: 1500,
            learning_rate: 0.08,
            mc_samples: 8,
            n_draws: 600,
            seed: 7,
            ..AdviConfig::default()
        },
    )
    .unwrap();
    assert_close(advi_fr.mean[0], mean_post, 0.04, "ADVI FR mean");
    assert_close(advi_fr.std[0], sd_post, 0.04, "ADVI FR sd");

    // 8. Multi-Path Pathfinder
    let pf = fit_pathfinder(
        &model,
        &PathfinderConfig {
            n_paths: 4,
            draws_per_path: 250,
            n_draws: 800,
            seed: 8,
            ..PathfinderConfig::default()
        },
    )
    .unwrap();
    assert!(pf.pareto_k < 0.7, "Pathfinder pareto_k={}", pf.pareto_k);
    assert_close(pf.mean[0], mean_post, 0.05, "Pathfinder mean");
    assert_close(pf.std[0], sd_post, 0.04, "Pathfinder sd");

    // 9. Adaptive Tempering SMC (both RandomWalkMh and Hmc kernels) + exact log Z!
    for kernel in [SmcKernel::RandomWalkMh, SmcKernel::Hmc] {
        let smc = sample_smc(
            &model,
            &SmcConfig {
                n_chains: 2,
                n_particles: 400,
                ess_threshold: 0.5,
                n_rejuvenation_steps: 6,
                kernel,
                seed: 9,
                ..SmcConfig::default()
            },
        )
        .unwrap();
        let smc_mu = smc.draws.param_flat("mu").unwrap();
        assert_close(mean(&smc_mu), mean_post, 0.06, "SMC mean");
        assert_close(sd(&smc_mu), sd_post, 0.05, "SMC sd");
        assert_close(
            smc.log_marginal_likelihood,
            exact_log_z,
            0.12,
            "SMC log marginal likelihood",
        );
        assert_eq!(*smc.beta_schedule[0].last().unwrap(), 1.0);
    }

    // Savage-Dickey Bayes factor vs exact analytical conjugate BF at null mu = 4.0
    let null_val = 4.0_f64;
    let prior_d = Normal::new(mu0, tau0).unwrap().pdf(null_val);
    let exact_post_d = Normal::new(mean_post, sd_post).unwrap().pdf(null_val);
    let exact_bf10 = prior_d / exact_post_d;
    let sd_bf = savage_dickey_bf(&nuts.param_flat("mu").unwrap(), prior_d, null_val).unwrap();
    assert!(
        (sd_bf.log_bf_10 - exact_bf10.ln()).abs() < 0.35,
        "Savage-Dickey log BF10={} vs exact={}",
        sd_bf.log_bf_10,
        exact_bf10.ln()
    );

    let bf = bayes_factor(exact_log_z, exact_log_z - 5.0).unwrap();
    assert_close(bf.log_bf_10, 5.0, 1e-12, "bayes_factor log_bf");
    assert!(bf.evidence.contains("very strong"));
}

#[test]
fn bayesian_linear_and_logistic_regression_fused_parity_and_recovery() {
    // 1. Linear regression: fused vs explicit AD parity + NUTS parameter recovery.
    let n = 45usize;
    let mut rng = SoRng::seed(202);
    let mut x_data = Vec::with_capacity(n * 2);
    let mut y_lin = Vec::with_capacity(n);
    let true_alpha = 1.5;
    let true_b0 = 2.2;
    let true_b1 = -1.3;
    let true_sigma = 0.55;
    for _ in 0..n {
        let x0 = rng.standard_normal();
        let x1 = rng.standard_normal();
        x_data.push(x0);
        x_data.push(x1);
        y_lin.push(true_alpha + true_b0 * x0 + true_b1 * x1 + true_sigma * rng.standard_normal());
    }
    let x_mat = mat_from_row_major(&x_data, n, 2).unwrap();

    // Verify fused observe_linear_normal matches explicit per-observation sum to 1e-13.
    let mut mb_fused = ModelBuilder::new();
    let a_f = mb_fused.normal("intercept", 0.0, 10.0).unwrap();
    let b_f = mb_fused.normal_vec("beta", 2, 0.0, 5.0).unwrap();
    let s_f = mb_fused.half_normal("sigma", 5.0).unwrap();
    mb_fused
        .observe_linear_normal(
            "y",
            x_mat.as_ref(),
            b_f.vars(),
            Some(a_f.var()),
            s_f,
            &y_lin,
        )
        .unwrap();
    let mod_fused = mb_fused.compile().unwrap();

    let mut mb_expl = ModelBuilder::new();
    let a_e = mb_expl.normal("intercept", 0.0, 10.0).unwrap();
    let b_e = mb_expl.normal_vec("beta", 2, 0.0, 5.0).unwrap();
    let s_e = mb_expl.half_normal("sigma", 5.0).unwrap();
    let mut mus = Vec::with_capacity(n);
    for i in 0..n {
        let lc = mb_expl
            .linear_combination(&[x_data[2 * i], x_data[2 * i + 1]], b_e.vars())
            .unwrap();
        mus.push(mb_expl.add(a_e.var(), lc));
    }
    mb_expl.observe_normal_vec("y", &mus, s_e, &y_lin).unwrap();
    let mod_expl = mb_expl.compile().unwrap();

    let pt = [1.1, 1.9, -0.8, -0.4];
    let mut g_f = vec![0.0; 4];
    let mut g_e = vec![0.0; 4];
    let v_f = mod_fused.logp_and_grad(&pt, &mut g_f).unwrap();
    let v_e = mod_expl.logp_and_grad(&pt, &mut g_e).unwrap();
    assert_close(v_f, v_e, 1e-12, "fused vs explicit linear normal val");
    for i in 0..4 {
        assert_close(
            g_f[i],
            g_e[i],
            1e-12,
            "fused vs explicit linear normal grad",
        );
    }

    // Fit preset Bayesian linear regression.
    let lin_fit = bayesian_linear_regression(
        x_mat.as_ref(),
        &y_lin,
        &BayesLinearConfig {
            nuts: NutsConfig {
                n_chains: 4,
                n_warmup: 300,
                n_draws: 350,
                seed: 11,
                ..NutsConfig::default()
            },
            ..BayesLinearConfig::default()
        },
    )
    .unwrap();
    assert_eq!(lin_fit.summary.n_divergences, 0);
    for row in &lin_fit.summary.params {
        assert!(
            row.r_hat < 1.03,
            "linear reg {} r_hat={}",
            row.name,
            row.r_hat
        );
    }
    assert_close(
        lin_fit.summary.get("intercept").unwrap().mean,
        true_alpha,
        0.25,
        "linreg intercept",
    );
    assert_close(
        lin_fit.summary.get("beta[0]").unwrap().mean,
        true_b0,
        0.25,
        "linreg beta[0]",
    );
    assert_close(
        lin_fit.summary.get("beta[1]").unwrap().mean,
        true_b1,
        0.25,
        "linreg beta[1]",
    );
    assert_close(
        lin_fit.summary.get("sigma").unwrap().mean,
        true_sigma,
        0.18,
        "linreg sigma",
    );
    assert_close(
        lin_fit.loo.elpd_loo,
        lin_fit.waic.elpd_waic,
        0.8,
        "linreg LOO vs WAIC agreement",
    );

    // 2. Logistic regression: fused vs explicit parity + NUTS recovery + posterior predictive.
    let n_log = 70usize;
    let mut x_log_data = Vec::with_capacity(n_log * 2);
    let mut y_log = Vec::with_capacity(n_log);
    let log_a = -0.2;
    let log_b0 = 1.6;
    let log_b1 = -1.2;
    for _ in 0..n_log {
        let x0 = rng.standard_normal();
        let x1 = rng.standard_normal();
        x_log_data.push(x0);
        x_log_data.push(x1);
        let p = so_special::expit(log_a + log_b0 * x0 + log_b1 * x1);
        y_log.push(if rng.next_f64() < p { 1.0 } else { 0.0 });
    }
    let x_log = mat_from_row_major(&x_log_data, n_log, 2).unwrap();

    // Fused vs explicit logistic parity.
    let mut mb_lf = ModelBuilder::new();
    let la_f = mb_lf.normal("intercept", 0.0, 5.0).unwrap();
    let lb_f = mb_lf.normal_vec("beta", 2, 0.0, 2.5).unwrap();
    mb_lf
        .observe_linear_bernoulli_logit("y", x_log.as_ref(), lb_f.vars(), Some(la_f.var()), &y_log)
        .unwrap();
    let m_lf = mb_lf.compile().unwrap();

    let mut mb_le = ModelBuilder::new();
    let la_e = mb_le.normal("intercept", 0.0, 5.0).unwrap();
    let lb_e = mb_le.normal_vec("beta", 2, 0.0, 2.5).unwrap();
    let mut etas = Vec::with_capacity(n_log);
    for i in 0..n_log {
        let lc = mb_le
            .linear_combination(&[x_log_data[2 * i], x_log_data[2 * i + 1]], lb_e.vars())
            .unwrap();
        etas.push(mb_le.add(la_e.var(), lc));
    }
    mb_le.observe_bernoulli_logit("y", &etas, &y_log).unwrap();
    let m_le = mb_le.compile().unwrap();

    let pt_l = [0.1, 1.2, -0.9];
    let mut gl_f = vec![0.0; 3];
    let mut gl_e = vec![0.0; 3];
    assert_close(
        m_lf.logp_and_grad(&pt_l, &mut gl_f).unwrap(),
        m_le.logp_and_grad(&pt_l, &mut gl_e).unwrap(),
        1e-12,
        "fused vs explicit logistic val",
    );
    for i in 0..3 {
        assert_close(gl_f[i], gl_e[i], 1e-12, "fused vs explicit logistic grad");
    }

    let log_fit = bayesian_logistic_regression(
        x_log.as_ref(),
        &y_log,
        &BayesLogisticConfig {
            nuts: NutsConfig {
                n_chains: 4,
                n_warmup: 300,
                n_draws: 350,
                seed: 12,
                ..NutsConfig::default()
            },
            ..BayesLogisticConfig::default()
        },
    )
    .unwrap();
    assert_eq!(log_fit.summary.n_divergences, 0);
    for row in &log_fit.summary.params {
        assert!(
            row.r_hat < 1.03,
            "logistic {} r_hat={}",
            row.name,
            row.r_hat
        );
    }
    assert!(log_fit.summary.get("beta[0]").unwrap().mean > 0.7);
    assert!(log_fit.summary.get("beta[1]").unwrap().mean < -0.5);

    // Posterior predictive check produces valid binary observations.
    let ppc = m_lf
        .sample_posterior_predictive(&log_fit.inference_data.unconstrained_draws, 99)
        .unwrap();
    assert_eq!(ppc.obs_draws.len(), 4 * 350);
    assert_eq!(ppc.obs_draws[0].len(), n_log);
    assert!(ppc.obs_draws[0].iter().all(|&v| v == 0.0 || v == 1.0));
}

#[test]
fn hierarchical_eight_schools_non_centered_vs_centered() {
    // Classic Rubin (1981) / Gelman BDA3 Eight Schools benchmark.
    let y = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
    let sigma = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];

    let ncp_fit = fit_hierarchical_normal(
        &y,
        &sigma,
        &HierarchicalNormalConfig {
            centered: false,
            nuts: NutsConfig {
                n_chains: 4,
                n_warmup: 400,
                n_draws: 400,
                target_accept: 0.90,
                seed: 88,
                ..NutsConfig::default()
            },
            ..HierarchicalNormalConfig::default()
        },
    )
    .unwrap();

    // Non-centered NUTS cleanly explores the Eight Schools posterior without funnel collapse!
    assert!(
        ncp_fit.summary.n_divergences <= 5,
        "too many divergences in non-centered Eight Schools: {}",
        ncp_fit.summary.n_divergences
    );
    for row in &ncp_fit.summary.params {
        assert!(
            row.r_hat < 1.03,
            "Eight Schools NCP {} r_hat={:.4}",
            row.name,
            row.r_hat
        );
    }
    for &b in &ncp_fit.summary.bfmi {
        assert!(b > 0.4, "Eight Schools NCP low BFMI={b}");
    }
    let mu_s = ncp_fit.summary.get("mu").unwrap();
    let tau_s = ncp_fit.summary.get("tau").unwrap();
    let th0_s = ncp_fit.summary.get("theta[0]").unwrap();
    assert!(mu_s.ess_bulk > 300.0, "mu ess_bulk={}", mu_s.ess_bulk);
    assert!(tau_s.ess_bulk > 250.0, "tau ess_bulk={}", tau_s.ess_bulk);
    // Gelman BDA3 reference: E[mu|y] ~ 4.4, E[tau|y] ~ 3.6, E[theta_0|y] ~ 6.2 (shrunk from 28!)
    assert!(
        (2.5..=6.5).contains(&mu_s.mean),
        "Eight Schools mu mean={} outside BDA3 range",
        mu_s.mean
    );
    assert!(
        (1.8..=5.5).contains(&tau_s.mean),
        "Eight Schools tau mean={} outside BDA3 range",
        tau_s.mean
    );
    assert!(
        (3.5..=10.5).contains(&th0_s.mean),
        "School A theta[0] mean={} should show strong shrinkage from 28",
        th0_s.mean
    );

    // Centered model builds & evaluates cleanly as well.
    let cp_model = hierarchical_normal_model(&y, &sigma, true).unwrap();
    assert_eq!(cp_model.unconstrained_dim(), 10);
    let cp_idata = sample_nuts(
        &cp_model,
        &NutsConfig {
            n_chains: 2,
            n_warmup: 150,
            n_draws: 150,
            target_accept: 0.90,
            seed: 89,
            ..NutsConfig::default()
        },
    )
    .unwrap();
    assert_eq!(cp_idata.n_draws, 150);
}

#[test]
fn constrained_bijector_priors_conjugate_beta_dirichlet_gamma_lkj_and_dense_nuts() {
    // 1. Conjugate Beta-Binomial: p ~ Beta(2, 3), k=14 of n=20 => Beta(16, 9)
    {
        let mut mb = ModelBuilder::new();
        let p = mb.beta("p", 2.0, 3.0).unwrap();
        mb.observe_binomial("k", 20, p.var(), 14).unwrap();
        let model = mb.compile().unwrap();
        let idata = sample_nuts(
            &model,
            &NutsConfig {
                n_chains: 4,
                n_warmup: 300,
                n_draws: 400,
                seed: 21,
                ..NutsConfig::default()
            },
        )
        .unwrap();
        let ps = idata.param_flat("p").unwrap();
        let exact_mean = 16.0 / 25.0;
        let exact_sd = (16.0_f64 * 9.0 / (25.0 * 25.0 * 26.0)).sqrt();
        assert_close(mean(&ps), exact_mean, 0.02, "Beta-Binomial mean");
        assert_close(sd(&ps), exact_sd, 0.015, "Beta-Binomial sd");
        assert!(ps.iter().all(|&v| v > 0.0 && v < 1.0));
    }

    // 2. Conjugate Dirichlet-Multinomial: w ~ Dir(2,2,2), counts=[15,8,5] => Dir(17,10,7)
    {
        let mut mb = ModelBuilder::new();
        let w = mb.dirichlet("w", &[2.0, 2.0, 2.0]).unwrap();
        mb.observe_multinomial("counts", w.vars(), &[15, 8, 5])
            .unwrap();
        let model = mb.compile().unwrap();
        let idata = sample_nuts(
            &model,
            &NutsConfig {
                n_chains: 4,
                n_warmup: 300,
                n_draws: 400,
                seed: 22,
                ..NutsConfig::default()
            },
        )
        .unwrap();
        // Every draw lies strictly on the simplex.
        for chain in &idata.draws {
            for draw in chain {
                let s: f64 = draw.iter().sum();
                assert_close(s, 1.0, 1e-13, "Dirichlet simplex sum");
                assert!(draw.iter().all(|&x| x > 0.0));
            }
        }
        let post_alpha = [17.0_f64, 10.0, 7.0];
        let a0: f64 = post_alpha.iter().sum();
        for (i, &ai) in post_alpha.iter().enumerate() {
            let draws_i = idata.param_flat(&format!("w[{i}]")).unwrap();
            let ex_m = ai / a0;
            let ex_sd = (ai * (a0 - ai) / (a0 * a0 * (a0 + 1.0))).sqrt();
            assert_close(mean(&draws_i), ex_m, 0.02, "Dirichlet mean");
            assert_close(sd(&draws_i), ex_sd, 0.015, "Dirichlet sd");
        }
    }

    // 3. Conjugate Gamma-Exponential: rate ~ Gamma(3, 2), sum(y) = 8.0, n = 12 => Gamma(15, 10)
    {
        let y_exp = [0.5, 0.8, 0.4, 1.1, 0.6, 0.7, 0.9, 0.3, 0.8, 0.6, 0.7, 0.6]; // sum = 8.0
        let mut mb = ModelBuilder::new();
        let rate = mb.gamma("rate", 3.0, 2.0).unwrap();
        let rates = vec![rate.var(); y_exp.len()];
        mb.observe_exponential("y", &rates, &y_exp).unwrap();
        let model = mb.compile().unwrap();
        let idata = sample_nuts(
            &model,
            &NutsConfig {
                n_chains: 4,
                n_warmup: 300,
                n_draws: 400,
                seed: 23,
                ..NutsConfig::default()
            },
        )
        .unwrap();
        let rs = idata.param_flat("rate").unwrap();
        assert_close(mean(&rs), 1.5, 0.05, "Gamma-Exponential mean");
        assert_close(
            sd(&rs),
            15.0_f64.sqrt() / 10.0,
            0.04,
            "Gamma-Exponential sd",
        );
    }

    // 4. LKJ Cholesky prior + Ordered + Prior Predictive + unconstrain_point roundtrip.
    {
        let mut mb = ModelBuilder::new();
        let _l = mb.lkj_cholesky("L", 3, 2.0).unwrap();
        let _ord = mb.ordered_normal("cut", 3, 0.0, 2.0).unwrap();
        let _sig = mb.half_normal("sig", 1.0).unwrap();
        let model = mb.compile().unwrap();
        let pp = model.sample_prior_predictive(40, 24).unwrap();
        assert_eq!(pp.param_draws.len(), 40);
        for draw in &pp.param_draws {
            // Check 3x3 LKJ Cholesky row norms == 1
            for i in 0..3 {
                let mut sq = 0.0;
                for j in 0..=i {
                    sq += draw[lower_tri_index(i, j)].powi(2);
                }
                assert_close(sq, 1.0, 1e-10, "LKJ unit row norm");
            }
            // Check strictly ordered cutpoints (indices 6, 7, 8)
            assert!(draw[6] < draw[7] && draw[7] < draw[8]);
            assert!(draw[9] > 0.0);
            // Roundtrip unconstrain -> constrain
            let z = model.unconstrain_point(draw).unwrap();
            let back = model.constrain_draw(&z).unwrap();
            for (&a, &b) in draw.iter().zip(back.iter()) {
                assert_close(a, b, 1e-11, "constrain/unconstrain roundtrip");
            }
        }
    }

    // 5. Dense mass-matrix NUTS on highly correlated 2D Gaussian (rho = 0.92) via ClosureLogDensity.
    {
        let rho = 0.92_f64;
        let inv_det = 1.0 / (1.0 - rho * rho);
        let target = ClosureLogDensity::new(2, move |z: &[f64], g: &mut [f64]| {
            let x = z[0];
            let y = z[1];
            let lp = -0.5 * inv_det * (x * x - 2.0 * rho * x * y + y * y);
            g[0] = -inv_det * (x - rho * y);
            g[1] = -inv_det * (y - rho * x);
            Ok(lp)
        })
        .unwrap();

        let idata = sample_nuts(
            &target,
            &NutsConfig {
                n_chains: 4,
                n_warmup: 400,
                n_draws: 400,
                mass_matrix: MassMatrixKind::Dense,
                seed: 25,
                ..NutsConfig::default()
            },
        )
        .unwrap();
        let sum = summarize(&idata, 0.95).unwrap();
        assert_eq!(sum.n_divergences, 0);
        assert!(sum.params[0].r_hat < 1.02);
        assert!(
            sum.params[0].ess_bulk > 600.0,
            "Dense NUTS should mix fast on rho=0.92"
        );
        let xs = idata.param_flat("z[0]").unwrap();
        let ys = idata.param_flat("z[1]").unwrap();
        let mx = mean(&xs);
        let my = mean(&ys);
        let cov_xy = xs
            .iter()
            .zip(ys.iter())
            .map(|(&a, &b)| (a - mx) * (b - my))
            .sum::<f64>()
            / ((xs.len() - 1) as f64);
        let corr = cov_xy / (sd(&xs) * sd(&ys));
        assert_close(corr, rho, 0.04, "Dense NUTS correlation recovery");
    }
}

#[test]
fn diagnostics_arviz_rhat_ar1_ess_hdi_psis_loo_waic_and_stacking() {
    // 1. Rank-normalized split R-hat: converged vs shifted vs scale-mismatched (folded tail!).
    let mut rng = SoRng::seed(301);
    let converged: Vec<Vec<f64>> = (0..4)
        .map(|_| (0..400).map(|_| rng.standard_normal()).collect())
        .collect();
    let rh_conv = r_hat(&converged).unwrap();
    assert!(rh_conv < 1.02, "converged r_hat={rh_conv}");

    // Two chains shifted by +4.0 => theoretical rank-normal R-hat = sqrt(1 / (1 - 2/pi)) ~ 1.66 > 1.5
    let mut shifted = converged.clone();
    for ch in shifted.iter_mut().take(2) {
        for x in ch.iter_mut() {
            *x += 4.0;
        }
    }
    let rh_shift = r_hat(&shifted).unwrap();
    assert!(rh_shift > 1.5, "shifted r_hat={rh_shift} must exceed 1.5");

    // Equal mean = 0 across all chains, but chain 0 has 5x variance => folded-tail R-hat catches it!
    let mut diff_scale = converged.clone();
    for x in &mut diff_scale[0] {
        *x *= 5.0;
    }
    let rh_scale = r_hat(&diff_scale).unwrap();
    assert!(
        rh_scale > 1.15,
        "folded-tail R-hat must detect scale mismatch, got {rh_scale}"
    );

    // 2. AR(1) exact analytical ESS = (1 - phi) / (1 + phi) * S
    let phi = 0.7_f64;
    let innov_sd = (1.0 - phi * phi).sqrt();
    let ar1_chains: Vec<Vec<f64>> = (0..4)
        .map(|c| {
            let mut r = SoRng::seed(400 + c);
            let mut x = r.standard_normal();
            let mut ch = Vec::with_capacity(1500);
            for _ in 0..1500 {
                x = phi * x + innov_sd * r.standard_normal();
                ch.push(x);
            }
            ch
        })
        .collect();
    let s_tot = 6000.0_f64;
    let exact_ar1_ess = ((1.0 - phi) / (1.0 + phi)) * s_tot;
    let got_ess_bulk = ess_bulk(&ar1_chains).unwrap();
    let got_ess_tail = ess_tail(&ar1_chains).unwrap();
    assert!(
        (got_ess_bulk - exact_ar1_ess).abs() / exact_ar1_ess < 0.20,
        "AR(1) bulk ESS got={got_ess_bulk:.1}, expected={exact_ar1_ess:.1}"
    );
    assert!(got_ess_tail > 400.0 && got_ess_tail < s_tot);

    // 3. HDI vs ETI on standard normal and skewed exponential.
    let norm_draws: Vec<f64> = (0..10_000).map(|_| rng.standard_normal()).collect();
    let (h_lo, h_hi) = hdi(&norm_draws, 0.95).unwrap();
    assert_close(h_hi - h_lo, 2.0 * 1.959_964, 0.12, "Normal 95% HDI width");

    let exp_draws: Vec<f64> = (0..8_000).map(|_| rng.standard_exponential()).collect();
    let (eh_lo, eh_hi) = hdi(&exp_draws, 0.90).unwrap();
    let (ee_lo, ee_hi) = eti(&exp_draws, 0.90).unwrap();
    assert!(
        (eh_hi - eh_lo) < (ee_hi - ee_lo),
        "Exponential HDI ({:.3}) must be strictly narrower than ETI ({:.3})",
        eh_hi - eh_lo,
        ee_hi - ee_lo
    );

    // 4. PSIS-LOO vs exact analytical LOO-CV + outlier Pareto-k detection + WAIC agreement.
    let mu0 = 0.0_f64;
    let tau0 = 5.0_f64;
    let sigma = 1.0_f64;
    let mut y_clean: Vec<f64> = (0..20)
        .map(|_| 1.0 + sigma * rng.standard_normal())
        .collect();

    let exact_loo_elpd = |data: &[f64]| -> f64 {
        let mut total = 0.0;
        let m = (data.len() - 1) as f64;
        for i in 0..data.len() {
            let sum_other: f64 = data
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(_, &v)| v)
                .sum();
            let prec_m = 1.0 / (tau0 * tau0) + m / (sigma * sigma);
            let var_m = 1.0 / prec_m;
            let mean_m = var_m * (mu0 / (tau0 * tau0) + sum_other / (sigma * sigma));
            let pred_sd = (sigma * sigma + var_m).sqrt();
            total += Normal::new(mean_m, pred_sd).unwrap().log_pdf(data[i]);
        }
        total
    };

    let run_normal_loo = |data: &[f64], seed: u64| -> (PsisLooResult, WaicResult) {
        let mut mb = ModelBuilder::new();
        let mu = mb.normal("mu", mu0, tau0).unwrap();
        mb.observe_normal("y", mu, sigma, data).unwrap();
        let model = mb.compile().unwrap();
        let idata = sample_nuts(
            &model,
            &NutsConfig {
                n_chains: 4,
                n_warmup: 250,
                n_draws: 500,
                seed,
                ..NutsConfig::default()
            },
        )
        .unwrap();
        let ll = idata.log_likelihood.as_ref().unwrap();
        (psis_loo(ll).unwrap(), waic(ll).unwrap())
    };

    let (loo_clean, waic_clean) = run_normal_loo(&y_clean, 302);
    let exact_clean = exact_loo_elpd(&y_clean);
    assert_close(
        loo_clean.elpd_loo,
        exact_clean,
        0.25,
        "PSIS-LOO vs exact analytical LOO",
    );
    assert_close(
        waic_clean.elpd_waic,
        loo_clean.elpd_loo,
        0.25,
        "WAIC vs PSIS-LOO",
    );
    assert_eq!(loo_clean.n_bad + loo_clean.n_very_bad, 0);

    // Inject extreme outlier at index 0 -> Pareto-k must spike specifically at index 0!
    y_clean[0] = 12.0;
    let (loo_out, _) = run_normal_loo(&y_clean, 303);
    let k0 = loo_out.pareto_k[0];
    let max_other_k = loo_out.pareto_k[1..]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        k0 > max_other_k && k0 > 0.35,
        "outlier obs 0 should have highest elevated Pareto k: k0={k0:.3}, max_other={max_other_k:.3}"
    );

    // 5. Bayesian Stacking & Pseudo-BMA+ assign dominant weight to true model over misspecified model.
    let n_cmp = 35usize;
    let mut x_cmp_data = Vec::with_capacity(n_cmp * 2);
    let mut y_cmp = Vec::with_capacity(n_cmp);
    for _ in 0..n_cmp {
        let x1 = rng.standard_normal();
        let x2 = rng.standard_normal();
        x_cmp_data.push(x1);
        x_cmp_data.push(x2);
        y_cmp.push(1.0 + 2.5 * x1 + 0.5 * rng.standard_normal());
    }
    let x_true = mat_from_row_major(
        &x_cmp_data.iter().step_by(2).copied().collect::<Vec<_>>(),
        n_cmp,
        1,
    )
    .unwrap();
    let x_wrong = mat_from_row_major(
        &x_cmp_data
            .iter()
            .skip(1)
            .step_by(2)
            .copied()
            .collect::<Vec<_>>(),
        n_cmp,
        1,
    )
    .unwrap();

    let fit_good = bayesian_linear_regression(
        x_true.as_ref(),
        &y_cmp,
        &BayesLinearConfig {
            nuts: NutsConfig {
                n_chains: 2,
                n_warmup: 200,
                n_draws: 300,
                seed: 304,
                ..NutsConfig::default()
            },
            ..BayesLinearConfig::default()
        },
    )
    .unwrap();
    let fit_bad = bayesian_linear_regression(
        x_wrong.as_ref(),
        &y_cmp,
        &BayesLinearConfig {
            nuts: NutsConfig {
                n_chains: 2,
                n_warmup: 200,
                n_draws: 300,
                seed: 305,
                ..NutsConfig::default()
            },
            ..BayesLinearConfig::default()
        },
    )
    .unwrap();

    let cmp_stack = compare_models(
        &[
            ("misspecified", &fit_bad.loo),
            ("true_model", &fit_good.loo),
        ],
        WeightMethod::Stacking,
    )
    .unwrap();
    assert_eq!(cmp_stack.rows[0].name, "true_model");
    assert_eq!(cmp_stack.rows[0].rank, 0);
    assert!(
        cmp_stack.rows[0].weight > 0.90,
        "Stacking weight on true_model={}",
        cmp_stack.rows[0].weight
    );
    let w_sum: f64 = cmp_stack.rows.iter().map(|r| r.weight).sum();
    assert_close(w_sum, 1.0, 1e-10, "Stacking weights sum to 1");

    let cmp_pbma = compare_models(
        &[
            ("misspecified", &fit_bad.loo),
            ("true_model", &fit_good.loo),
        ],
        WeightMethod::PseudoBma,
    )
    .unwrap();
    assert!(cmp_pbma.rows[0].weight > 0.95);

    let cmp_bb = compare_models(
        &[
            ("misspecified", &fit_bad.loo),
            ("true_model", &fit_good.loo),
        ],
        WeightMethod::PseudoBmaBb {
            n_boot: 400,
            seed: 306,
        },
    )
    .unwrap();
    assert!(cmp_bb.rows[0].weight > 0.90);
}

#[test]
fn determinism_and_serde_roundtrips() {
    let mut mb = ModelBuilder::new();
    let mu = mb.normal("mu", 0.0, 3.0).unwrap();
    let sig = mb.half_normal("sigma", 2.0).unwrap();
    mb.observe_normal("y", mu, sig, &[1.2, 1.9, 2.4, 1.5, 2.1, 1.7])
        .unwrap();
    let model = mb.compile().unwrap();

    // Bit-identical multi-chain NUTS
    let nuts_cfg = NutsConfig {
        n_chains: 4,
        n_warmup: 120,
        n_draws: 120,
        seed: 777,
        ..NutsConfig::default()
    };
    let n1 = sample_nuts(&model, &nuts_cfg).unwrap();
    let n2 = sample_nuts(&model, &nuts_cfg).unwrap();
    for c in 0..4 {
        for d in 0..120 {
            for p in 0..2 {
                assert_eq!(n1.draws[c][d][p].to_bits(), n2.draws[c][d][p].to_bits());
            }
        }
    }

    // Bit-identical SMC
    let smc_cfg = SmcConfig {
        n_chains: 2,
        n_particles: 120,
        n_rejuvenation_steps: 4,
        seed: 778,
        ..SmcConfig::default()
    };
    let s1 = sample_smc(&model, &smc_cfg).unwrap();
    let s2 = sample_smc(&model, &smc_cfg).unwrap();
    assert_eq!(
        s1.log_marginal_likelihood.to_bits(),
        s2.log_marginal_likelihood.to_bits()
    );

    // Bit-identical ADVI & Pathfinder
    let advi_cfg = AdviConfig {
        max_iter: 200,
        n_draws: 80,
        seed: 779,
        ..AdviConfig::default()
    };
    let a1 = fit_advi(&model, &advi_cfg).unwrap();
    let a2 = fit_advi(&model, &advi_cfg).unwrap();
    assert_eq!(a1.mean[0].to_bits(), a2.mean[0].to_bits());

    let pf_cfg = PathfinderConfig {
        n_paths: 2,
        draws_per_path: 60,
        n_draws: 80,
        seed: 780,
        ..PathfinderConfig::default()
    };
    let p1 = fit_pathfinder(&model, &pf_cfg).unwrap();
    let p2 = fit_pathfinder(&model, &pf_cfg).unwrap();
    assert_eq!(p1.best_elbo.to_bits(), p2.best_elbo.to_bits());

    // Serde JSON roundtrips across all core public result types
    let sum = summarize(&n1, 0.94).unwrap();
    let loo = psis_loo(n1.log_likelihood.as_ref().unwrap()).unwrap();
    let w = waic(n1.log_likelihood.as_ref().unwrap()).unwrap();
    let cmp = compare_models(&[("m1", &loo)], WeightMethod::Stacking).unwrap();
    let lap = fit_laplace(
        &model,
        &LaplaceConfig {
            n_draws: 40,
            seed: 781,
            ..LaplaceConfig::default()
        },
    )
    .unwrap();

    let idata_back: InferenceData =
        serde_json::from_str(&serde_json::to_string(&n1).unwrap()).unwrap();
    assert_eq!(idata_back.param_names, n1.param_names);
    let sum_back: PosteriorSummary =
        serde_json::from_str(&serde_json::to_string(&sum).unwrap()).unwrap();
    assert_eq!(sum_back.params.len(), sum.params.len());
    let loo_back: PsisLooResult =
        serde_json::from_str(&serde_json::to_string(&loo).unwrap()).unwrap();
    assert_close(loo_back.elpd_loo, loo.elpd_loo, 1e-12, "LOO serde");
    let waic_back: WaicResult = serde_json::from_str(&serde_json::to_string(&w).unwrap()).unwrap();
    assert_close(waic_back.waic, w.waic, 1e-12, "WAIC serde");
    let cmp_back: ModelComparisonResult =
        serde_json::from_str(&serde_json::to_string(&cmp).unwrap()).unwrap();
    assert_eq!(cmp_back.rows.len(), 1);
    let lap_back: LaplaceResult =
        serde_json::from_str(&serde_json::to_string(&lap).unwrap()).unwrap();
    assert_close(
        lap_back.log_marginal_likelihood,
        lap.log_marginal_likelihood,
        1e-12,
        "Laplace serde",
    );
    let smc_back: SmcResult = serde_json::from_str(&serde_json::to_string(&s1).unwrap()).unwrap();
    assert_close(
        smc_back.log_marginal_likelihood,
        s1.log_marginal_likelihood,
        1e-12,
        "SMC serde",
    );
    let advi_back: AdviResult = serde_json::from_str(&serde_json::to_string(&a1).unwrap()).unwrap();
    assert_eq!(advi_back.mode, AdviMode::MeanField);
    let pf_back: PathfinderResult =
        serde_json::from_str(&serde_json::to_string(&p1).unwrap()).unwrap();
    assert_close(pf_back.pareto_k, p1.pareto_k, 1e-12, "Pathfinder serde");
}

#[test]
fn ppl_poisson_student_t_gamma_beta_and_zero_alloc_workspace() {
    // 1. Poisson log-linear regression recovery + pointwise log-likelihood parity
    let mut rng = SoRng::seed(555);
    let n = 40usize;
    let mut x_vals = Vec::with_capacity(n);
    let mut y_pois = Vec::with_capacity(n);
    for _ in 0..n {
        let x = rng.standard_normal() * 0.6;
        x_vals.push(x);
        let rate = (0.8 + 0.9 * x).exp();
        let k = so_dist::DiscreteDist::sample(&so_dist::Poisson::new(rate).unwrap(), &mut rng);
        y_pois.push(k as f64);
    }
    let x_mat = mat_from_row_major(&x_vals, n, 1).unwrap();
    let mut mb = ModelBuilder::new();
    let a = mb.normal("alpha", 0.0, 3.0).unwrap();
    let b = mb.normal_vec("beta", 1, 0.0, 3.0).unwrap();
    mb.observe_linear_poisson_log("y", x_mat.as_ref(), b.vars(), Some(a.var()), &y_pois)
        .unwrap();
    let pois_model = mb.compile().unwrap();

    // Verify EvalWorkspace zero-reallocation across 200 evaluations
    let mut ws = pois_model.new_joint_workspace();
    let caps0 = ws.buffer_capacities();
    let mut grad = vec![0.0_f64; 2];
    for k in 0..200 {
        let t = -0.5 + 0.01 * (k as f64);
        let _ = pois_model
            .eval_unconstrained_logp_and_grad(&[t, 0.5], &mut grad, &mut ws)
            .unwrap();
        assert_eq!(ws.buffer_capacities(), caps0);
    }

    let idata = sample_nuts(
        &pois_model,
        &NutsConfig {
            n_chains: 2,
            n_warmup: 200,
            n_draws: 250,
            seed: 556,
            ..NutsConfig::default()
        },
    )
    .unwrap();
    let sum = summarize(&idata, 0.94).unwrap();
    assert_eq!(sum.n_divergences, 0);
    let lap_p = fit_laplace(
        &pois_model,
        &LaplaceConfig {
            n_draws: 200,
            seed: 558,
            ..LaplaceConfig::default()
        },
    )
    .unwrap();
    let alpha_row = sum.get("alpha").unwrap();
    let beta_row = sum.get("beta[0]").unwrap();
    assert!(alpha_row.r_hat < 1.03 && beta_row.r_hat < 1.03);
    assert_close(
        alpha_row.mean,
        lap_p.mode_constrained[0],
        0.06,
        "Poisson NUTS vs MAP alpha",
    );
    assert_close(
        beta_row.mean,
        lap_p.mode_constrained[1],
        0.08,
        "Poisson NUTS vs MAP beta[0]",
    );
    assert!(
        (alpha_row.mean - 0.8).abs() < 3.0 * alpha_row.sd,
        "Poisson alpha {} outside 3 SD of 0.8",
        alpha_row.mean
    );
    assert!(
        (beta_row.mean - 0.9).abs() < 3.0 * beta_row.sd,
        "Poisson beta[0] {} outside 3 SD of 0.9",
        beta_row.mean
    );

    // Verify pointwise log-likelihood sum matches compiled lik_graph
    let pt = [0.7, 0.85];
    let (_, ll_tot) = pois_model.eval_prior_and_lik(&pt).unwrap();
    let pw = pois_model
        .eval_pointwise_log_lik(&[vec![pt.to_vec()]])
        .unwrap();
    assert_close(
        pw[0][0].iter().sum::<f64>(),
        ll_tot,
        1e-12,
        "Poisson pointwise log_lik sum",
    );

    // 2. Robust Student-t likelihood + Gamma/Beta/Laplace/LogNormal/Uniform/InverseGamma priors + add_potential
    let mut mb2 = ModelBuilder::new();
    let loc = mb2.laplace("loc", 0.0, 2.0).unwrap();
    let sc = mb2.inverse_gamma("scale", 3.0, 2.0).unwrap();
    let df = mb2.log_normal("df", 1.5, 0.4).unwrap();
    let rate = mb2.exponential("rate", 1.0).unwrap();
    let shape = mb2.uniform("shape", 1.0, 5.0).unwrap();
    let p_obs = mb2.beta("p", 2.0, 2.0).unwrap();
    let _c = mb2.cauchy("c", 0.0, 2.0).unwrap();
    mb2.observe_student_t("y_t", df, &[loc.var(); 4], sc, &[0.2, -0.3, 0.5, 4.0])
        .unwrap();
    mb2.observe_gamma("y_g", shape, &[rate.var(); 3], &[1.2, 2.1, 0.9])
        .unwrap();
    mb2.observe_beta("y_b", &[shape.var(); 3], &[rate.var(); 3], &[0.3, 0.6, 0.5])
        .unwrap();
    mb2.observe_bernoulli("y_bern", p_obs.var(), &[1.0, 0.0, 1.0, 1.0])
        .unwrap();
    let pen_sq = mb2.square(loc.var());
    let neg_001 = mb2.constant(-0.01);
    let pot = mb2.mul(neg_001, pen_sq);
    mb2.add_potential("weak_reg", pot);
    let m2 = mb2.compile().unwrap();

    let pp2 = m2.sample_prior_predictive(10, 557).unwrap();
    assert_eq!(pp2.param_draws.len(), 10);
    assert_eq!(pp2.obs_draws[0].len(), 14);
    let z0 = m2.sample_prior_unconstrained(&mut rng).unwrap();
    let mut g2 = vec![0.0; m2.unconstrained_dim()];
    let lp2 = m2.logp_and_grad(&z0, &mut g2).unwrap();
    assert!(lp2.is_finite() && g2.iter().all(|v| v.is_finite()));
}

#[test]
fn psis_extreme_range_avoids_overflow_and_silent_zero_k() {
    // Span > 750 log-units (previously overflowed (shifted - cutoff).exp_m1() to +inf -> k = 0.0)
    let mut lw = vec![0.0_f64; 500];
    for (i, slot) in lw.iter_mut().enumerate().take(420) {
        *slot = -1.0 + 0.005 * (i as f64);
    }
    for (j, slot) in lw[420..499].iter_mut().enumerate() {
        *slot = 50.0 + 4.5 * (j as f64);
    }
    lw[499] = 850.0;

    let (smoothed, k_hat) = psis_smooth_log_weights(&lw, 1.0).unwrap();
    assert!(
        k_hat.is_finite() && k_hat > 1.0,
        "expected k > 1, got {k_hat}"
    );
    assert!(smoothed.iter().all(|v| v.is_finite()));
    let w_sum: f64 = smoothed.iter().map(|v| v.exp()).sum();
    assert!((w_sum - 1.0).abs() < 1e-12);

    // Ultra-extreme span > 5000 log-units where lower tail quartile underflows in linear space
    let mut lw_ultra = vec![0.0_f64; 500];
    for (i, slot) in lw_ultra.iter_mut().enumerate().take(499) {
        *slot = 0.01 * (i as f64);
    }
    lw_ultra[499] = 6000.0;
    let (smoothed_u, k_u) = psis_smooth_log_weights(&lw_ultra, 1.0).unwrap();
    assert!(k_u.is_finite() && k_u > 1.0, "expected k > 1, got {k_u}");
    assert!(smoothed_u.iter().all(|v| v.is_finite()));
    let w_sum_u: f64 = smoothed_u.iter().map(|v| v.exp()).sum();
    assert!((w_sum_u - 1.0).abs() < 1e-12);
}

#[test]
fn proposal_factor_reconstructs_scaled_covariance_and_rejects_nan() {
    let cov = mat_from_row_major(&[1e-24, 0.25, 0.25, 1e24], 2, 2).unwrap();
    let (restored, lower) = crate::mcmc::proposal_factor(cov.clone(), 0.0).unwrap();
    let check = so_linalg::gram_xtx(lower.as_ref().transpose()).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert_eq!(restored[(i, j)], cov[(i, j)]);
            assert!((check[(i, j)] / cov[(i, j)] - 1.0).abs() < 1e-14);
        }
    }
    let mut bad = cov;
    bad[(0, 1)] = f64::NAN;
    assert!(crate::mcmc::proposal_factor(bad, 0.0).is_err());
}

struct QuadraticTarget {
    mode: Vec<f64>,
    prec: so_linalg::Mat<f64>,
    const_term: f64,
}

impl LogDensity for QuadraticTarget {
    fn dim(&self) -> usize {
        self.mode.len()
    }

    fn logp_and_grad(&self, z: &[f64], grad: &mut [f64]) -> so_core::SoResult<f64> {
        let d = self.dim();
        let delta: Vec<f64> = (0..d).map(|i| z[i] - self.mode[i]).collect();
        let mut p_delta = vec![0.0_f64; d];
        so_linalg::mat_vec_mul_into(self.prec.as_ref(), &delta, &mut p_delta)?;
        let quad = so_linalg::dot(&delta, &p_delta)?;
        for (g, &pd) in grad.iter_mut().zip(p_delta.iter()) {
            *g = -pd;
        }
        Ok(self.const_term - 0.5 * quad)
    }

    fn hessian(&self, _z: &[f64]) -> so_core::SoResult<so_linalg::Mat<f64>> {
        let mut h = self.prec.clone();
        so_linalg::mat_scal_in_place(-1.0, h.as_mut())?;
        Ok(h)
    }
}

#[test]
fn fit_laplace_extreme_diagonal_invariance_and_draw_covariance() {
    // 1. Moderate 3x3 correlated SPD precision: verify log_marginal_likelihood & cov vs dense Cholesky inverse (<= 1e-12 rel).
    let prec_3 =
        mat_from_row_major(&[4.0, 1.2, -0.8, 1.2, 3.0, 0.6, -0.8, 0.6, 2.5], 3, 3).unwrap();
    let target_3 = QuadraticTarget {
        mode: vec![1.5, -0.5, 2.0],
        prec: prec_3.clone(),
        const_term: -1.25,
    };
    let lap_3 = fit_laplace(
        &target_3,
        &LaplaceConfig {
            init: Some(vec![0.0, 0.0, 0.0]),
            n_draws: 100,
            seed: 901,
            ..LaplaceConfig::default()
        },
    )
    .unwrap();
    let dense_chol = so_linalg::CholeskySolver::factor(prec_3.as_ref()).unwrap();
    let dense_inv = dense_chol.inverse().unwrap();
    let expected_lml_3 = -1.25 + 1.5 * (2.0 * PI).ln() - 0.5 * dense_chol.log_det();
    let rel_lml_3 = (lap_3.log_marginal_likelihood - expected_lml_3).abs() / expected_lml_3.abs();
    assert!(
        rel_lml_3 <= 1e-12,
        "3x3 Laplace LML rel err {rel_lml_3:.3e} > 1e-12"
    );
    for i in 0..3 {
        for j in 0..3 {
            let got = lap_3.cov_row_major[i * 3 + j];
            let want = dense_inv[(i, j)];
            let rel = (got - want).abs() / want.abs().max(1e-15);
            assert!(
                rel <= 1e-12,
                "3x3 cov[{i},{j}] rel err {rel:.3e} > 1e-12 (got={got:.15e}, want={want:.15e})"
            );
        }
    }

    // 2. Extreme 1e-120..1e120 diagonal span with rho = 0.5 off-diagonal coupling:
    // P = [[1e-120, 0.5], [0.5, 1e120]], det(P) = 0.75, P^{-1} = (4/3) * [[1e120, -0.5], [-0.5, 1e-120]].
    let prec_ext = mat_from_row_major(&[1e-120, 0.5, 0.5, 1e120], 2, 2).unwrap();
    let target_ext = QuadraticTarget {
        mode: vec![0.0, 0.0],
        prec: prec_ext,
        const_term: 2.5,
    };
    let n_draws = 20_000usize;
    let lap_ext = fit_laplace(
        &target_ext,
        &LaplaceConfig {
            init: Some(vec![1e59, -1e-61]),
            n_draws,
            seed: 902,
            ..LaplaceConfig::default()
        },
    )
    .unwrap();
    let expected_lml_ext = 2.5 + (2.0 * PI).ln() - 0.5 * (0.75_f64).ln();
    let rel_lml_ext =
        (lap_ext.log_marginal_likelihood - expected_lml_ext).abs() / expected_lml_ext.abs();
    assert!(
        rel_lml_ext <= 1e-12,
        "extreme-diagonal Laplace LML rel err {rel_lml_ext:.3e} > 1e-12"
    );
    let expected_cov = [1e120 / 0.75, -0.5 / 0.75, -0.5 / 0.75, 1e-120 / 0.75];
    for (idx, (&got, &want)) in lap_ext
        .cov_row_major
        .iter()
        .zip(expected_cov.iter())
        .enumerate()
    {
        let rel = (got - want).abs() / want.abs();
        assert!(
            rel <= 1e-12,
            "extreme-diagonal cov[{idx}] rel err {rel:.3e} > 1e-12 (got={got:.15e}, want={want:.15e})"
        );
    }

    // Verify draw covariance at B = 20,000 matches standardized [[1.0, -0.5], [-0.5, 1.0]] within MC SE.
    let s0 = expected_cov[0].sqrt();
    let s1 = expected_cov[3].sqrt();
    let draws = &lap_ext.draws.unconstrained_draws[0];
    let mut sum00 = 0.0_f64;
    let mut sum01 = 0.0_f64;
    let mut sum11 = 0.0_f64;
    for d in draws {
        let u0 = d[0] / s0;
        let u1 = d[1] / s1;
        sum00 += u0 * u0;
        sum01 += u0 * u1;
        sum11 += u1 * u1;
    }
    let nf = n_draws as f64;
    let var0 = sum00 / nf;
    let cov01 = sum01 / nf;
    let var1 = sum11 / nf;
    // MC SE at B = 20,000: sqrt(2/B) = 0.01 for variances, sqrt((1 + rho^2)/B) ~ 0.0079 for cov01.
    assert!(
        (var0 - 1.0).abs() < 0.05,
        "standardized draw var0={var0:.4} outside 5 MC SE of 1.0"
    );
    assert!(
        (var1 - 1.0).abs() < 0.05,
        "standardized draw var1={var1:.4} outside 5 MC SE of 1.0"
    );
    assert!(
        (cov01 - (-0.5)).abs() < 0.04,
        "standardized draw cov01={cov01:.4} outside 5 MC SE of -0.5"
    );
}

#[test]
fn fit_laplace_rejects_non_pd_and_ill_conditioned_map_hessian() {
    let cases = [
        ("negative diagonal", [1.0, 0.0, 0.0, -1.0]),
        ("zero diagonal", [1.0, 0.0, 0.0, 0.0]),
        ("ill-conditioned", [1.0, 1.0 - 1e-14, 1.0 - 1e-14, 1.0]),
    ];
    for (label, entries) in cases {
        let target = QuadraticTarget {
            mode: vec![0.0, 0.0],
            prec: mat_from_row_major(&entries, 2, 2).unwrap(),
            const_term: 0.0,
        };
        let err = fit_laplace(
            &target,
            &LaplaceConfig {
                init: Some(vec![0.0, 0.0]),
                n_draws: 10,
                seed: 903,
                ..LaplaceConfig::default()
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, so_core::SoError::NumericalInstability(_)),
            "{label}: expected NumericalInstability, got {err:?}"
        );
    }
}

#[test]
fn build_lbfgs_inv_hessian_atomic_fallback_preserves_spd_on_subnormal_step() {
    // Regression test for half-applied BFGS secant update when syr_into underflows < 2^-1075
    // on s = [1e-5, 1e-322], y = [1e5, 1e5]: true H_1 = [[1.5e-10, -5e-11], [-5e-11, 5e-11]] is SPD.
    let s_hist = vec![vec![1e-5, 1e-322]];
    let y_hist = vec![vec![1e5, 1e5]];
    let init_diag = [1.0, 1.0];

    let h = crate::vi::build_lbfgs_inv_hessian(2, &s_hist, &y_hist, &init_diag);
    assert_close(h[(0, 0)], 1.5e-10, 1e-22, "H[0,0]");
    assert_close(h[(0, 1)], -5e-11, 1e-22, "H[0,1]");
    assert_close(h[(1, 0)], -5e-11, 1e-22, "H[1,0]");
    assert_close(h[(1, 1)], 5e-11, 1e-22, "H[1,1]");
    assert_eq!(h[(0, 1)], h[(1, 0)]);
    let det = h[(0, 0)] * h[(1, 1)] - h[(0, 1)] * h[(1, 0)];
    assert!(det > 0.0, "expected strictly positive det, got {det:.3e}");
    assert!(
        so_linalg::CholeskySolver::factor(h.as_ref()).is_ok(),
        "L-BFGS inverse Hessian must remain strictly SPD"
    );
}

#[test]
fn fit_laplace_quadratic_surrogate_lp_matches_exact_logp_and_deterministic_seed() {
    // 1. Correlated 3x3 QuadraticTarget: Laplace quadratic surrogate lp must match
    // independent target.logp(&z_s) to <= 1e-13 across all draws, with bit-identical
    // deterministic seed reproducibility.
    let prec_3 =
        mat_from_row_major(&[4.0, 1.2, -0.8, 1.2, 3.0, 0.6, -0.8, 0.6, 2.5], 3, 3).unwrap();
    let target_3 = QuadraticTarget {
        mode: vec![1.5, -0.5, 2.0],
        prec: prec_3.clone(),
        const_term: -1.25,
    };
    let cfg = LaplaceConfig {
        init: Some(vec![0.0, 0.0, 0.0]),
        grad_tol: 1e-14,
        n_draws: 250,
        seed: 1901,
        ..LaplaceConfig::default()
    };
    let lap_a = fit_laplace(&target_3, &cfg).unwrap();
    let lap_b = fit_laplace(&target_3, &cfg).unwrap();

    assert_eq!(
        lap_a.log_marginal_likelihood.to_bits(),
        lap_b.log_marginal_likelihood.to_bits()
    );
    assert_eq!(lap_a.logp_at_mode.to_bits(), lap_b.logp_at_mode.to_bits());
    for (&a, &b) in lap_a
        .mode_unconstrained
        .iter()
        .zip(lap_b.mode_unconstrained.iter())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (&a, &b) in lap_a.cov_row_major.iter().zip(lap_b.cov_row_major.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    assert!(lap_a.draws.log_likelihood.is_none());
    let mut p_delta = vec![0.0_f64; 3];
    for s in 0..cfg.n_draws {
        let z_s = &lap_a.draws.unconstrained_draws[0][s];
        let z_b = &lap_b.draws.unconstrained_draws[0][s];
        for (&va, &vb) in z_s.iter().zip(z_b.iter()) {
            assert_eq!(va.to_bits(), vb.to_bits());
        }
        let lp_got = lap_a.draws.sample_stats.lp[0][s];
        assert_eq!(
            lp_got.to_bits(),
            lap_b.draws.sample_stats.lp[0][s].to_bits()
        );
        assert_eq!(
            lap_a.draws.sample_stats.energy[0][s].to_bits(),
            (-lp_got).to_bits()
        );

        let delta: Vec<f64> = (0..3)
            .map(|i| z_s[i] - lap_a.mode_unconstrained[i])
            .collect();
        so_linalg::mat_vec_mul_into(prec_3.as_ref(), &delta, &mut p_delta).unwrap();
        let lp_quad_direct = lap_a.logp_at_mode - 0.5 * so_linalg::dot(&delta, &p_delta).unwrap();
        assert_close(
            lp_got,
            lp_quad_direct,
            1e-13,
            "Laplace lp vs direct quadratic form",
        );

        let lp_exact = target_3.logp(z_s).unwrap();
        assert_close(lp_got, lp_exact, 1e-13, "Laplace lp vs exact target.logp");
    }

    // 2. Extreme 1e-120..1e120 diagonal precision: surrogate lp stays finite and matches
    // both direct quadratic evaluation and exact target logp.
    let prec_ext = mat_from_row_major(&[1e-120, 0.5, 0.5, 1e120], 2, 2).unwrap();
    let target_ext = QuadraticTarget {
        mode: vec![0.0, 0.0],
        prec: prec_ext.clone(),
        const_term: 2.5,
    };
    let lap_ext = fit_laplace(
        &target_ext,
        &LaplaceConfig {
            init: Some(vec![1e59, -1e-61]),
            n_draws: 100,
            seed: 1902,
            ..LaplaceConfig::default()
        },
    )
    .unwrap();
    let mut p_delta_ext = vec![0.0_f64; 2];
    for s in 0..100 {
        let z_s = &lap_ext.draws.unconstrained_draws[0][s];
        let lp_got = lap_ext.draws.sample_stats.lp[0][s];
        let delta: Vec<f64> = (0..2)
            .map(|i| z_s[i] - lap_ext.mode_unconstrained[i])
            .collect();
        so_linalg::mat_vec_mul_into(prec_ext.as_ref(), &delta, &mut p_delta_ext).unwrap();
        let lp_quad_direct =
            lap_ext.logp_at_mode - 0.5 * so_linalg::dot(&delta, &p_delta_ext).unwrap();
        assert_close(
            lp_got,
            lp_quad_direct,
            1e-13,
            "extreme-diagonal Laplace lp vs direct quadratic form",
        );
        let lp_exact = target_ext.logp(z_s).unwrap();
        assert_close(
            lp_got,
            lp_exact,
            1e-8,
            "extreme-diagonal Laplace lp vs exact target.logp",
        );
    }
}

#[test]
fn fit_laplace_constrain_batch_bit_identical_across_bijectors_and_deterministics() {
    // 1. Contiguous Bijector::Identity fast path (no deterministics):
    // draws must be bit-identical to unconstrained_draws and per-draw constrain_draw.
    {
        let mut mb = ModelBuilder::new();
        let a = mb.normal("a", 0.5, 2.0).unwrap();
        let b = mb.normal_vec("b", 3, -0.25, 1.5).unwrap();
        let x = mat_from_row_major(
            &[
                1.0, -0.5, 0.2, -0.4, 0.8, 0.3, 0.7, 0.1, -0.9, -0.2, -0.6, 0.5, 0.3, 0.4, 0.6,
                -0.8, 0.2, -0.1,
            ],
            6,
            3,
        )
        .unwrap();
        let y = [0.6, 0.1, 0.9, -0.2, 0.8, -0.4];
        mb.observe_linear_normal("y", x.as_ref(), b.vars(), Some(a.var()), 1.0, &y)
            .unwrap();
        let model = mb.compile().unwrap();

        let lap = fit_laplace(
            &model,
            &LaplaceConfig {
                n_draws: 120,
                seed: 1903,
                ..LaplaceConfig::default()
            },
        )
        .unwrap();
        assert!(lap.converged);
        assert!(lap.draws.log_likelihood.is_none());
        for s in 0..120 {
            let z = &lap.draws.unconstrained_draws[0][s];
            let got = &lap.draws.draws[0][s];
            let ref_c = model.constrain_draw(z).unwrap();
            assert_eq!(got.len(), z.len());
            for ((&g, &u), &r) in got.iter().zip(z.iter()).zip(ref_c.iter()) {
                assert_eq!(g.to_bits(), u.to_bits());
                assert_eq!(g.to_bits(), r.to_bits());
            }
        }

        // Empty batch & validation errors on contiguous identity fast path
        assert!(model.constrain_batch(&[]).unwrap().is_empty());
        assert!(matches!(
            model.constrain_batch(&[vec![0.0; 3]]),
            Err(so_core::SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            model.constrain_batch(&[vec![0.0, f64::NAN, 0.0, 0.0]]),
            Err(so_core::SoError::NonFiniteInput { .. })
        ));
    }

    // 2. Mixed transforms: Identity + Exp (positive) + Interval (bounded) + Ordered +
    // Simplex (Dirichlet) + trailing Identity + deterministic expressions (det_graphs),
    // verifying bit-for-bit parity with per-draw constrain_draw and compute_log_lik false vs true.
    {
        let mut mb = ModelBuilder::new();
        let mu = mb.normal("mu", 0.5, 2.0).unwrap();
        let sigma = mb.half_normal("sigma", 2.0).unwrap();
        let bounded = mb.uniform("bounded", -1.0, 3.0).unwrap();
        let cut = mb.ordered_normal("cut", 3, 0.0, 2.0).unwrap();
        let pi = mb.dirichlet("pi", &[2.0, 3.0, 4.0]).unwrap();
        let beta = mb.normal_vec("beta", 2, 0.0, 2.0).unwrap();
        let mu_plus_sigma = mb.add(mu.var(), sigma.var());
        mb.deterministic("mu_plus_sigma", mu_plus_sigma);
        let prod = mb.mul(bounded.var(), cut.vars()[1]);
        mb.deterministic("bounded_times_cut1", prod);
        let weighted = mb.add(pi.vars()[0], beta.vars()[0]);
        mb.deterministic("pi0_plus_beta0", weighted);
        mb.observe_normal("y", mu, sigma, &[0.3, 0.7, 0.9, 1.1, 0.4])
            .unwrap();
        let model = mb.compile().unwrap();

        let cfg_no_ll = LaplaceConfig {
            n_draws: 150,
            compute_log_lik: false,
            seed: 1904,
            ..LaplaceConfig::default()
        };
        let cfg_with_ll = LaplaceConfig {
            compute_log_lik: true,
            ..cfg_no_ll.clone()
        };
        let lap_no_ll = fit_laplace(&model, &cfg_no_ll).unwrap();
        let lap_with_ll = fit_laplace(&model, &cfg_with_ll).unwrap();

        assert!(lap_no_ll.converged && lap_with_ll.converged);
        assert!(lap_no_ll.draws.log_likelihood.is_none());
        let ll = lap_with_ll.draws.log_likelihood.as_ref().unwrap();
        assert_eq!(ll.len(), 1);
        assert_eq!(ll[0].len(), 150);
        assert_eq!(ll[0][0].len(), 5);

        for s in 0..150 {
            let z = &lap_no_ll.draws.unconstrained_draws[0][s];
            let c_got = &lap_no_ll.draws.draws[0][s];
            let c_ll = &lap_with_ll.draws.draws[0][s];
            let c_ref = model.constrain_draw(z).unwrap();

            assert_eq!(c_got.len(), c_ref.len());
            for ((&g, &r), &cl) in c_got.iter().zip(c_ref.iter()).zip(c_ll.iter()) {
                assert_eq!(g.to_bits(), r.to_bits());
                assert_eq!(g.to_bits(), cl.to_bits());
            }
            assert_eq!(
                lap_no_ll.draws.sample_stats.lp[0][s].to_bits(),
                lap_with_ll.draws.sample_stats.lp[0][s].to_bits()
            );

            // [0]=mu, [1]=sigma, [2]=bounded, [3..6]=cut[0..3], [6..9]=pi[0..3],
            // [9..11]=beta[0..2], [11]=mu_plus_sigma, [12]=bounded_times_cut1, [13]=pi0_plus_beta0
            assert!(c_got[1] > 0.0, "Exp bijector must produce positive sigma");
            assert!(
                c_got[2] > -1.0 && c_got[2] < 3.0,
                "Interval bijector must lie in (-1, 3)"
            );
            assert!(
                c_got[3] < c_got[4] && c_got[4] < c_got[5],
                "Ordered bijector must be strictly increasing"
            );
            assert!(c_got[6] > 0.0 && c_got[7] > 0.0 && c_got[8] > 0.0);
            assert_close(c_got[6] + c_got[7] + c_got[8], 1.0, 1e-14, "Simplex sum");
            assert_close(c_got[11], c_got[0] + c_got[1], 1e-15, "det mu_plus_sigma");
            assert_close(
                c_got[12],
                c_got[2] * c_got[4],
                1e-15,
                "det bounded_times_cut1",
            );
            assert_close(c_got[13], c_got[6] + c_got[9], 1e-15, "det pi0_plus_beta0");
        }

        let ll_ref = model
            .eval_pointwise_log_lik(&lap_with_ll.draws.unconstrained_draws)
            .unwrap();
        for s in 0..150 {
            for i in 0..5 {
                assert_eq!(ll[0][s][i].to_bits(), ll_ref[0][s][i].to_bits());
            }
        }
        let loo_res = psis_loo(ll).unwrap();
        let waic_res = waic(ll).unwrap();
        assert!(loo_res.elpd_loo.is_finite() && waic_res.waic.is_finite());

        // Negative validation on general constrain_batch path
        let d = model.unconstrained_dim();
        assert!(matches!(
            model.constrain_batch(&[vec![0.0; d - 1]]),
            Err(so_core::SoError::DimensionMismatch { .. })
        ));
        let mut bad = vec![0.0_f64; d];
        bad[0] = f64::INFINITY;
        assert!(matches!(
            model.constrain_batch(&[bad]),
            Err(so_core::SoError::NonFiniteInput { .. })
        ));
    }
}

#[test]
fn fit_laplace_logistic_regression_exact_newton_oracle_parity_and_log_lik() {
    // Non-homologous logistic regression parity test (matching the SciPy BFGS + cho_factor
    // Tier-A benchmark workload): verify MAP, covariance, std_unconstrained, logp_at_mode,
    // log_marginal_likelihood, quadratic surrogate sample_stats.lp, empirical draw moments,
    // deterministic seed reproducibility, and both compute_log_lik=false and true.
    let n = 250usize;
    let p = 4usize;
    let d = p + 1;
    let beta_true = [0.9, -0.5, 0.35, -0.7];
    let alpha_true = -0.2_f64;

    let mut rng = SoRng::seed(202_604);
    let mut x_flat = Vec::with_capacity(n * p);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let mut eta = alpha_true;
        for &bj in &beta_true {
            let xij = rng.standard_normal();
            x_flat.push(xij);
            eta += xij * bj;
        }
        let prob = so_special::expit(eta);
        y.push(if rng.next_f64() < prob { 1.0 } else { 0.0 });
    }
    let x_mat = mat_from_row_major(&x_flat, n, p).unwrap();

    // Independent textbook Newton-Raphson + dense Cholesky oracle for
    // intercept ~ N(0, 5^2), beta[j] ~ N(0, 2.5^2), y_i ~ Bernoulli(expit(eta_i)).
    let prior_sd = [5.0_f64, 2.5, 2.5, 2.5, 2.5];
    let prior_prec: Vec<f64> = prior_sd.iter().map(|&s| 1.0 / (s * s)).collect();
    let mut x_aug = vec![0.0_f64; n * d];
    for i in 0..n {
        x_aug[i * d] = 1.0;
        for j in 0..p {
            x_aug[i * d + 1 + j] = x_flat[i * p + j];
        }
    }

    let mut theta_ref = vec![0.0_f64; d];
    let mut h_neg = so_linalg::Mat::<f64>::zeros(d, d);
    for _ in 0..40 {
        let mut grad = vec![0.0_f64; d];
        for i in 0..d {
            for j in 0..d {
                h_neg[(i, j)] = if i == j { prior_prec[i] } else { 0.0 };
            }
            grad[i] = prior_prec[i] * theta_ref[i];
        }
        for i in 0..n {
            let row = &x_aug[i * d..(i + 1) * d];
            let mut eta = 0.0_f64;
            for j in 0..d {
                eta += row[j] * theta_ref[j];
            }
            let prob = so_special::expit(eta);
            let diff = prob - y[i];
            let w = prob * (1.0 - prob);
            for j in 0..d {
                grad[j] += row[j] * diff;
                for k in 0..d {
                    h_neg[(j, k)] += w * row[j] * row[k];
                }
            }
        }
        let g_inf = grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if g_inf <= 1e-13 {
            break;
        }
        let chol = so_linalg::CholeskySolver::factor(h_neg.as_ref()).unwrap();
        let step = chol.solve(so_linalg::col_ref_from_slice(&grad)).unwrap();
        for j in 0..d {
            theta_ref[j] -= step[j];
        }
    }

    // Recompute exact observed negative Hessian and log-posterior at theta_ref.
    for i in 0..d {
        for j in 0..d {
            h_neg[(i, j)] = if i == j { prior_prec[i] } else { 0.0 };
        }
    }
    let mut ll_ref = 0.0_f64;
    for i in 0..n {
        let row = &x_aug[i * d..(i + 1) * d];
        let mut eta = 0.0_f64;
        for j in 0..d {
            eta += row[j] * theta_ref[j];
        }
        ll_ref += y[i] * eta - so_special::softplus(eta);
        let prob = so_special::expit(eta);
        let w = prob * (1.0 - prob);
        for j in 0..d {
            for k in 0..d {
                h_neg[(j, k)] += w * row[j] * row[k];
            }
        }
    }
    let mut lp_prior_ref = 0.0_f64;
    for j in 0..d {
        lp_prior_ref += -0.5 * (2.0 * PI).ln()
            - prior_sd[j].ln()
            - 0.5 * theta_ref[j] * theta_ref[j] * prior_prec[j];
    }
    let logp_ref = ll_ref + lp_prior_ref;
    let chol_ref = so_linalg::CholeskySolver::factor(h_neg.as_ref()).unwrap();
    let cov_ref = chol_ref.inverse().unwrap();
    let std_ref: Vec<f64> = (0..d).map(|j| cov_ref[(j, j)].sqrt()).collect();
    let lml_ref = logp_ref + 0.5 * (d as f64) * (2.0 * PI).ln() - 0.5 * chol_ref.log_det();

    let mut mb = ModelBuilder::new();
    let alpha = mb.normal("intercept", 0.0, 5.0).unwrap();
    let beta = mb.normal_vec("beta", p, 0.0, 2.5).unwrap();
    mb.observe_linear_bernoulli_logit("y", x_mat.as_ref(), beta.vars(), Some(alpha.var()), &y)
        .unwrap();
    let model = mb.compile().unwrap();

    let n_draws = 1000usize;
    let cfg_no_ll = LaplaceConfig {
        max_iter: 500,
        grad_tol: 1e-10,
        n_draws,
        compute_log_lik: false,
        seed: 42,
        ..LaplaceConfig::default()
    };
    let cfg_with_ll = LaplaceConfig {
        compute_log_lik: true,
        ..cfg_no_ll.clone()
    };
    let lap_a = fit_laplace(&model, &cfg_no_ll).unwrap();
    let lap_b = fit_laplace(&model, &cfg_no_ll).unwrap();
    let lap_ll = fit_laplace(&model, &cfg_with_ll).unwrap();

    assert!(lap_a.converged);
    assert!(lap_a.draws.log_likelihood.is_none());
    assert_close(lap_a.logp_at_mode, logp_ref, 1e-10, "LogReg logp_at_mode");
    assert_close(
        lap_a.log_marginal_likelihood,
        lml_ref,
        1e-9,
        "LogReg log_marginal_likelihood",
    );
    for j in 0..d {
        assert_close(
            lap_a.mode_unconstrained[j],
            theta_ref[j],
            1e-9,
            "LogReg MAP",
        );
        assert_close(
            lap_a.mode_constrained[j],
            theta_ref[j],
            1e-9,
            "LogReg MAP constrained",
        );
        assert_close(lap_a.std_unconstrained[j], std_ref[j], 1e-9, "LogReg SD");
        for k in 0..d {
            assert_close(
                lap_a.cov_row_major[j * d + k],
                cov_ref[(j, k)],
                1e-9,
                "LogReg cov",
            );
        }
    }

    let mut h_delta = vec![0.0_f64; d];
    let mut sum_draws = vec![0.0_f64; d];
    for s in 0..n_draws {
        let z_s = &lap_a.draws.unconstrained_draws[0][s];
        let c_s = &lap_a.draws.draws[0][s];
        let z_b = &lap_b.draws.unconstrained_draws[0][s];
        let z_l = &lap_ll.draws.unconstrained_draws[0][s];
        for j in 0..d {
            assert_eq!(z_s[j].to_bits(), c_s[j].to_bits());
            assert_eq!(z_s[j].to_bits(), z_b[j].to_bits());
            assert_eq!(z_s[j].to_bits(), z_l[j].to_bits());
            sum_draws[j] += z_s[j];
        }
        let delta: Vec<f64> = (0..d).map(|j| z_s[j] - theta_ref[j]).collect();
        so_linalg::mat_vec_mul_into(h_neg.as_ref(), &delta, &mut h_delta).unwrap();
        let quad_ref = so_linalg::dot(&delta, &h_delta).unwrap();
        let lp_quad_ref = logp_ref - 0.5 * quad_ref;
        let lp_got = lap_a.draws.sample_stats.lp[0][s];
        assert_eq!(
            lp_got.to_bits(),
            lap_b.draws.sample_stats.lp[0][s].to_bits()
        );
        assert_eq!(
            lp_got.to_bits(),
            lap_ll.draws.sample_stats.lp[0][s].to_bits()
        );
        assert_close(lp_got, lp_quad_ref, 1e-8, "LogReg quadratic surrogate lp");
    }

    let nf = n_draws as f64;
    for j in 0..d {
        let emp_mean = sum_draws[j] / nf;
        let mc_se = std_ref[j] / nf.sqrt();
        assert!(
            (emp_mean - theta_ref[j]).abs() <= 5.0 * mc_se,
            "LogReg draw mean[{j}]={emp_mean:.4} outside 5 MCSE of {:.4}",
            theta_ref[j]
        );
        let emp_var = lap_a.draws.unconstrained_draws[0]
            .iter()
            .map(|z| (z[j] - emp_mean).powi(2))
            .sum::<f64>()
            / (nf - 1.0);
        assert!(
            (emp_var.sqrt() / std_ref[j] - 1.0).abs() < 0.15,
            "LogReg draw SD[{j}]={} vs ref {}",
            emp_var.sqrt(),
            std_ref[j]
        );
    }

    let ll = lap_ll.draws.log_likelihood.as_ref().unwrap();
    assert_eq!(ll.len(), 1);
    assert_eq!(ll[0].len(), n_draws);
    assert_eq!(ll[0][0].len(), n);
    for s in [0usize, 17, 499, n_draws - 1] {
        let z_s = &lap_ll.draws.unconstrained_draws[0][s];
        for i in 0..n {
            let row = &x_aug[i * d..(i + 1) * d];
            let mut eta = 0.0_f64;
            for j in 0..d {
                eta += row[j] * z_s[j];
            }
            let expected = y[i] * eta - so_special::softplus(eta);
            assert_close(ll[0][s][i], expected, 1e-13, "LogReg pointwise log_lik");
        }
    }
    let loo_res = psis_loo(ll).unwrap();
    let waic_res = waic(ll).unwrap();
    assert!(loo_res.elpd_loo.is_finite() && waic_res.waic.is_finite());
}

// =============================================================================
// Wave A4a: FisherDiag, LowRank, WALNUTS, MCLMC, Columnar Traces & Refusals
// =============================================================================

#[test]
fn test_fixture_f1_fisher_diag_and_low_rank() {
    // ADR-008 Fixture F1: d = 4, m = 4 (columns of Z are samples z_t).
    let d = 4usize;
    let m = 4usize;
    let z_cols = [
        [1.0_f64, 0.2, 10.0, 0.5],
        [-1.0, 0.4, -10.0, -0.5],
        [2.0, -0.2, 5.0, -0.5],
        [-2.0, -0.4, -5.0, 0.5],
    ];
    let prec = [
        [0.5_f64, -0.3, 0.0, 0.0],
        [-0.3, 10.0, 0.0, 0.0],
        [0.0, 0.0, 0.02, -0.01],
        [0.0, 0.0, -0.01, 2.0],
    ];

    let mut z_flat = Vec::with_capacity(m * d);
    let mut g_flat = Vec::with_capacity(m * d);
    for zt in &z_cols {
        z_flat.extend_from_slice(zt);
        for row in &prec {
            let mut g_j = 0.0_f64;
            for k in 0..d {
                g_j -= row[k] * zt[k];
            }
            g_flat.push(g_j);
        }
    }

    let prev_d = [1.0_f64; 4];
    let p = [1.0_f64, -2.0, 0.5, 1.5];

    let probe = crate::mcmc::probe_fisher_low_rank(d, m, &z_flat, &g_flat, &prev_d, 2, &p).unwrap();

    let expected_d = [
        2.009_669_677_645_352,
        0.100_377_122_645_699_1,
        50.481_877_734_615_22,
        0.511_309_992_564_913_6,
    ];
    let expected_sigma = [1.075_917_733_522_541, 0.930_835_178_386_103_3];
    let expected_v = [
        1.944_645_115_447_655,
        -0.154_910_326_493_296_5,
        25.014_958_616_047_15,
        0.788_804_079_134_673_8,
    ];
    let expected_ke = 7.972_575_597_579_915;

    for j in 0..d {
        assert_close(
            probe.d_diag[j],
            expected_d[j],
            1e-13 * expected_d[j].abs().max(1.0),
            &format!("F1 d_diag[{j}]"),
        );
        assert_close(
            probe.velocity[j],
            expected_v[j],
            1e-13 * expected_v[j].abs().max(1.0),
            &format!("F1 velocity[{j}]"),
        );
    }
    assert_eq!(probe.sigma.len(), 2);
    for i in 0..2 {
        assert_close(
            probe.sigma[i],
            expected_sigma[i],
            1e-13,
            &format!("F1 sigma[{i}]"),
        );
    }
    assert_close(
        probe.kinetic_energy,
        expected_ke,
        1e-13 * expected_ke,
        "F1 kinetic energy K(p)",
    );
}

#[test]
fn test_i1_fisher_extreme_scale_equivariance() {
    // ADR-008 I1: Rescaling z_j -> 10^{s_j} z_j (s_j in [-40, +40]) scales
    // FisherDiag d_j -> 10^{2 s_j} d_j (rel_err <= 1e-14) and leaves LowRank
    // preconditioned spectrum invariant (<= 1e-12).
    let d = 4usize;
    let m = 4usize;
    let z_cols = [
        [1.0_f64, 0.2, 10.0, 0.5],
        [-1.0, 0.4, -10.0, -0.5],
        [2.0, -0.2, 5.0, -0.5],
        [-2.0, -0.4, -5.0, 0.5],
    ];
    let prec = [
        [0.5_f64, -0.3, 0.0, 0.0],
        [-0.3, 10.0, 0.0, 0.0],
        [0.0, 0.0, 0.02, -0.01],
        [0.0, 0.0, -0.01, 2.0],
    ];
    let scales = [1e-40_f64, 1e-15, 1e20, 1e40];

    let mut z_base = Vec::with_capacity(m * d);
    let mut g_base = Vec::with_capacity(m * d);
    let mut z_scaled = Vec::with_capacity(m * d);
    let mut g_scaled = Vec::with_capacity(m * d);
    for zt in &z_cols {
        for j in 0..d {
            z_base.push(zt[j]);
            z_scaled.push(zt[j] * scales[j]);
            let mut g_j = 0.0_f64;
            for k in 0..d {
                g_j -= prec[j][k] * zt[k];
            }
            g_base.push(g_j);
            g_scaled.push(g_j / scales[j]);
        }
    }

    let prev_d = [1.0_f64; 4];
    let p_base = [1.0_f64, -2.0, 0.5, 1.5];
    let p_scaled: Vec<f64> = p_base
        .iter()
        .zip(scales.iter())
        .map(|(&pi, &si)| pi / si)
        .collect();

    let base =
        crate::mcmc::probe_fisher_low_rank(d, m, &z_base, &g_base, &prev_d, 2, &p_base).unwrap();
    let scaled =
        crate::mcmc::probe_fisher_low_rank(d, m, &z_scaled, &g_scaled, &prev_d, 2, &p_scaled)
            .unwrap();

    for j in 0..d {
        let expected_d = base.d_diag[j] * scales[j] * scales[j];
        let rel_err = (scaled.d_diag[j] - expected_d).abs() / expected_d;
        assert!(
            rel_err <= 1e-14,
            "I1 FisherDiag coord {j} scale equivariance rel_err={rel_err:.3e}"
        );
    }
    assert_eq!(scaled.sigma.len(), base.sigma.len());
    for i in 0..base.sigma.len() {
        assert_close(
            scaled.sigma[i],
            base.sigma[i],
            1e-12,
            &format!("I1 LowRank sigma[{i}] invariance"),
        );
    }
    assert_close(
        scaled.kinetic_energy,
        base.kinetic_energy,
        1e-12 * base.kinetic_energy,
        "I1 LowRank K(p) invariance",
    );
}

fn neals_funnel_target(
    dim: usize,
) -> ClosureLogDensity<impl Fn(&[f64], &mut [f64]) -> so_core::SoResult<f64> + Sync> {
    ClosureLogDensity::new(dim, move |z: &[f64], grad: &mut [f64]| {
        let v = z[0];
        let n_x = (dim - 1) as f64;
        let inv_var = (-v).exp();
        if !inv_var.is_finite() {
            return Err(so_core::SoError::NumericalInstability(
                "funnel exp(-v) overflow".into(),
            ));
        }
        let mut lp = -0.5 * (v / 3.0) * (v / 3.0) - 0.5 * n_x * v;
        let mut sum_x2 = 0.0_f64;
        for j in 1..dim {
            let xj = z[j];
            sum_x2 += xj * xj;
            lp -= 0.5 * xj * xj * inv_var;
            grad[j] = -xj * inv_var;
        }
        grad[0] = -v / 9.0 - 0.5 * n_x + 0.5 * sum_x2 * inv_var;
        Ok(lp)
    })
    .unwrap()
}

#[test]
fn test_walnuts_detailed_balance_and_neals_funnel() {
    let funnel = neals_funnel_target(10);

    // 1. Pointwise detailed balance (<= 1e-14) across mouth-to-neck jumps and levels ell=0..=3.
    let q_mouth = [1.2, 0.4, -0.3, 0.8, -0.5, 0.2, 0.6, -0.1, 0.3, -0.4];
    let p_inward = [-1.8, 0.5, -0.4, 0.2, -0.6, 0.3, -0.2, 0.7, -0.3, 0.1];
    let q_neck = [
        -3.2, 0.08, -0.05, 0.12, -0.09, 0.04, 0.07, -0.03, 0.06, -0.02,
    ];
    let p_neck = [-0.7, 1.1, -0.9, 0.8, -1.2, 0.6, -0.5, 0.9, -0.4, 0.7];

    for (label, q0, p0, eps) in [
        ("mouth_to_neck", &q_mouth[..], &p_inward[..], 0.35),
        ("deep_neck", &q_neck[..], &p_neck[..], 0.25),
    ] {
        for ell in 0..=3 {
            let (db_err, sym_err) = crate::mcmc::probe_walnuts_detailed_balance(
                &funnel, q0, p0, eps, ell, 6, 0.25, 0.85,
            )
            .unwrap();
            assert!(
                db_err <= 1e-14,
                "WALNUTS detailed balance failed ({label}, ell={ell}): db_err={db_err:.3e}"
            );
            assert!(
                sym_err <= 1e-11,
                "WALNUTS symplectic reversibility failed ({label}, ell={ell}): sym_err={sym_err:.3e}"
            );
        }
    }

    // 2. End-to-end 10-D Neal's Funnel recovery with sample_walnuts.
    let cfg = WalnutsConfig {
        n_chains: 4,
        n_warmup: 300,
        n_draws: 350,
        target_accept: 0.85,
        max_treedepth: 8,
        max_halving_level: 8,
        micro_energy_tol: 0.25,
        max_stop_prob: 0.85,
        mass_matrix: MassMatrixKind::FisherDiag,
        compute_log_lik: false,
        seed: 2026,
        ..WalnutsConfig::default()
    };
    let idata = sample_walnuts(&funnel, &cfg).unwrap();
    assert_eq!(idata.total_divergences(), 0);
    let v_slice = idata.param_slice("z[0]").unwrap();
    let v_mean = v_slice.iter().sum::<f64>() / (v_slice.len() as f64);
    let v_var =
        v_slice.iter().map(|&x| (x - v_mean).powi(2)).sum::<f64>() / ((v_slice.len() - 1) as f64);
    let v_sd = v_var.sqrt();
    assert!(
        v_mean.abs() < 0.75,
        "WALNUTS Neal's funnel v_mean={v_mean:.3} drifted from 0.0"
    );
    assert!(
        (2.1..=3.9).contains(&v_sd),
        "WALNUTS Neal's funnel v_sd={v_sd:.3} failed to recover 3.0"
    );
}

#[test]
fn test_mclmc_gaussian_moment_recovery_and_diagnostics() {
    // 10-D anisotropic Gaussian: verifies exact c = d - 1 Sundman measure
    // (c = d would bias SD by +5.4% at d = 10).
    let d = 10usize;
    let mu_true = [0.5, -1.0, 0.25, 1.5, -0.75, 0.0, 2.0, -0.5, 0.8, -1.2];
    let sd_true = [0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0];
    let target = ClosureLogDensity::new(d, move |z: &[f64], grad: &mut [f64]| {
        let mut lp = 0.0_f64;
        for j in 0..d {
            let inv_v = 1.0 / (sd_true[j] * sd_true[j]);
            let diff = z[j] - mu_true[j];
            lp -= 0.5 * diff * diff * inv_v;
            grad[j] = -diff * inv_v;
        }
        Ok(lp)
    })
    .unwrap();

    let cfg = MclmcConfig {
        n_chains: 4,
        n_warmup: 1200,
        n_draws: 3000,
        target_eevpd: 5e-4,
        max_eevpd: 0.05,
        adapt_mass_matrix: true,
        compute_log_lik: false,
        seed: 777,
        ..MclmcConfig::default()
    };
    let idata = sample_mclmc(&target, &cfg).unwrap();
    let diag = idata
        .mclmc_diagnostics()
        .expect("sample_mclmc must populate mclmc_diagnostics");
    assert!(diag.unadjusted);
    assert_eq!(diag.eevpd.len(), 4);
    assert_eq!(diag.l_adapted.len(), 4);
    assert_eq!(diag.step_size.len(), 4);
    for c in 0..4 {
        assert!(diag.eevpd[c].is_finite() && diag.eevpd[c] <= cfg.max_eevpd);
        assert!(diag.l_adapted[c].is_finite() && diag.l_adapted[c] > 0.0);
        assert!(diag.step_size[c].is_finite() && diag.step_size[c] > 0.0);
    }

    let mut mean_sd_ratio = 0.0_f64;
    for j in 0..d {
        let slice = idata.param_slice_at(j).unwrap();
        let m_hat = slice.iter().sum::<f64>() / (slice.len() as f64);
        let v_hat =
            slice.iter().map(|&x| (x - m_hat).powi(2)).sum::<f64>() / ((slice.len() - 1) as f64);
        let sd_hat = v_hat.sqrt();
        assert!(
            (m_hat - mu_true[j]).abs() < 0.18 * sd_true[j],
            "MCLMC mean[{j}]={m_hat:.4} vs true {}",
            mu_true[j]
        );
        let ratio = sd_hat / sd_true[j];
        assert!(
            (ratio - 1.0).abs() < 0.10,
            "MCLMC sd[{j}] ratio={ratio:.4} vs 1.0"
        );
        mean_sd_ratio += ratio;
    }
    mean_sd_ratio /= d as f64;
    assert!(
        (mean_sd_ratio - 1.0).abs() < 0.03,
        "MCLMC average SD ratio={mean_sd_ratio:.4} indicates wrong Sundman measure (c=d biases +5.4%)"
    );

    // Serde round-trip preserves mclmc_diagnostics and columnar buffers.
    let json = serde_json::to_string(&idata).unwrap();
    let back: InferenceData = serde_json::from_str(&json).unwrap();
    assert_eq!(back.mclmc_diagnostics(), idata.mclmc_diagnostics());
    assert_eq!(
        back.param_slice("z[0]").unwrap(),
        idata.param_slice("z[0]").unwrap()
    );
}

#[test]
fn test_i3_1t_vs_4t_bit_determinism_a4a() {
    // Correlated 6-D Gaussian target exercising FisherDiag, LowRank, WALNUTS, and MCLMC
    // under RAYON 1T vs 4T thread pools for bit-identical draws.
    let d = 6usize;
    let target = ClosureLogDensity::new(d, move |z: &[f64], grad: &mut [f64]| {
        let mut lp = 0.0_f64;
        for j in 0..d {
            let scale = (j + 1) as f64;
            let diff = if j == 0 { z[0] } else { z[j] - 0.5 * z[j - 1] };
            let prec = scale;
            lp -= 0.5 * prec * diff * diff;
            grad[j] = -prec * diff;
        }
        for j in 0..(d - 1) {
            let scale_next = (j + 2) as f64;
            let diff_next = z[j + 1] - 0.5 * z[j];
            grad[j] += 0.5 * scale_next * diff_next;
        }
        Ok(lp)
    })
    .unwrap();

    let pool_1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool_4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    // 1. NUTS FisherDiag
    let nuts_fd = NutsConfig {
        n_chains: 4,
        n_warmup: 80,
        n_draws: 40,
        max_treedepth: 6,
        mass_matrix: MassMatrixKind::FisherDiag,
        compute_log_lik: false,
        seed: 101,
        ..NutsConfig::default()
    };
    let a1 = pool_1.install(|| sample_nuts(&target, &nuts_fd).unwrap());
    let a4 = pool_4.install(|| sample_nuts(&target, &nuts_fd).unwrap());
    assert_eq!(
        a1.param_major_draws()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        a4.param_major_draws()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        "NUTS FisherDiag 1T vs 4T must be bit-identical"
    );

    // 2. NUTS LowRank
    let nuts_lr = NutsConfig {
        mass_matrix: MassMatrixKind::LowRank { max_rank: 4 },
        ..nuts_fd
    };
    let b1 = pool_1.install(|| sample_nuts(&target, &nuts_lr).unwrap());
    let b4 = pool_4.install(|| sample_nuts(&target, &nuts_lr).unwrap());
    assert_eq!(
        b1.param_major_draws()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        b4.param_major_draws()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        "NUTS LowRank 1T vs 4T must be bit-identical"
    );

    // 3. WALNUTS
    let w_cfg = WalnutsConfig {
        n_chains: 4,
        n_warmup: 80,
        n_draws: 40,
        max_treedepth: 6,
        max_halving_level: 5,
        mass_matrix: MassMatrixKind::FisherDiag,
        compute_log_lik: false,
        seed: 202,
        ..WalnutsConfig::default()
    };
    let w1 = pool_1.install(|| sample_walnuts(&target, &w_cfg).unwrap());
    let w4 = pool_4.install(|| sample_walnuts(&target, &w_cfg).unwrap());
    assert_eq!(
        w1.param_major_draws()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        w4.param_major_draws()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        "WALNUTS 1T vs 4T must be bit-identical"
    );

    // 4. MCLMC
    let m_cfg = MclmcConfig {
        n_chains: 4,
        n_warmup: 120,
        n_draws: 60,
        compute_log_lik: false,
        seed: 303,
        ..MclmcConfig::default()
    };
    let m1 = pool_1.install(|| sample_mclmc(&target, &m_cfg).unwrap());
    let m4 = pool_4.install(|| sample_mclmc(&target, &m_cfg).unwrap());
    assert_eq!(
        m1.param_major_draws()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        m4.param_major_draws()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        "MCLMC 1T vs 4T must be bit-identical"
    );
}

#[test]
fn test_negative_refusals_n1_n2_n5() {
    // N1: sample_mclmc with dim < 2 (dim = 0 via validate and dim = 1 via sample_mclmc).
    assert!(matches!(
        MclmcConfig::default().validate(0),
        Err(so_core::SoError::InvalidInput(_))
    ));
    let target_1d = ClosureLogDensity::new(1, |z: &[f64], grad: &mut [f64]| {
        grad[0] = -z[0];
        Ok(-0.5 * z[0] * z[0])
    })
    .unwrap();
    assert!(matches!(
        sample_mclmc(&target_1d, &MclmcConfig::default()),
        Err(so_core::SoError::InvalidInput(_))
    ));

    // N2: sample_mclmc with severe energy drift exceeding max_eevpd -> ConvergenceFailure.
    let target_4d = ClosureLogDensity::new(4, |z: &[f64], grad: &mut [f64]| {
        let mut lp = 0.0_f64;
        for j in 0..4 {
            let s = 10.0_f64;
            lp -= 0.5 * s * z[j] * z[j];
            grad[j] = -s * z[j];
        }
        Ok(lp)
    })
    .unwrap();
    let drift_cfg = MclmcConfig {
        n_chains: 2,
        n_warmup: 0,
        n_draws: 100,
        init_step_size: Some(3.5),
        max_eevpd: 0.05,
        adapt_mass_matrix: false,
        compute_log_lik: false,
        seed: 55,
        ..MclmcConfig::default()
    };
    assert!(matches!(
        sample_mclmc(&target_4d, &drift_cfg),
        Err(so_core::SoError::ConvergenceFailure { .. })
    ));

    // N5: FisherDiag & LowRank with flat zero-gradient coordinate (g == 0),
    // stuck coordinate (z == const), and both-constant coordinate -> finite positive metric.
    let d = 4usize;
    let m = 5usize;
    let mut z_flat = Vec::with_capacity(m * d);
    let mut g_flat = Vec::with_capacity(m * d);
    for t in 0..m {
        let tf = (t as f64) - 2.0;
        // coord 0: normal varying z and g
        // coord 1: flat improper zero-gradient (g == 0, z varying)
        // coord 2: stuck coordinate (z == 3.5, g varying)
        // coord 3: both constant (z == 2.0, g == 0.0)
        z_flat.extend_from_slice(&[tf, 0.5 * tf, 3.5, 2.0]);
        g_flat.extend_from_slice(&[-2.0 * tf, 0.0, -0.4 * tf, 0.0]);
    }
    let prev_d = [1.0, 2.0, 3.0, 4.5];
    let p = [1.0, -1.0, 0.5, 0.25];
    let d_only = crate::mcmc::probe_fisher_diag(d, m, &z_flat, &g_flat, &prev_d).unwrap();
    let lr = crate::mcmc::probe_fisher_low_rank(d, m, &z_flat, &g_flat, &prev_d, 2, &p).unwrap();

    for j in 0..d {
        assert!(d_only[j].is_finite() && d_only[j] > 0.0);
        assert!(lr.d_diag[j].is_finite() && lr.d_diag[j] > 0.0);
        assert!(lr.velocity[j].is_finite());
    }
    assert_close(d_only[3], 4.5, 1e-15, "N5 both-constant retains prev_d");
    assert!(lr.kinetic_energy.is_finite() && lr.kinetic_energy > 0.0);
}

#[test]
fn test_columnar_inference_data_and_constrain_into() {
    let y = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
    let sigma = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];
    let model = hierarchical_normal_model(&y, &sigma, false).unwrap();

    let z = vec![0.3_f64; model.unconstrained_dim()];
    let c_alloc = model.constrain_draw(&z).unwrap();
    let mut c_into = vec![0.0_f64; model.total_output_dim()];
    model.constrain_draw_into(&z, &mut c_into).unwrap();
    for (a, b) in c_alloc.iter().zip(c_into.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let cfg = NutsConfig {
        n_chains: 2,
        n_warmup: 60,
        n_draws: 50,
        max_treedepth: 6,
        mass_matrix: MassMatrixKind::FisherDiag,
        compute_log_lik: false,
        seed: 99,
        ..NutsConfig::default()
    };
    let idata = sample_nuts(&model, &cfg).unwrap();
    for (p_idx, name) in idata.param_names.iter().enumerate() {
        let slice = idata.param_slice(name).unwrap();
        let flat = idata.param_flat(name).unwrap();
        assert_eq!(slice.len(), idata.n_chains * idata.n_draws);
        assert_eq!(slice, flat.as_slice());
        assert_eq!(slice, idata.param_slice_at(p_idx).unwrap());
        let rh_mat = r_hat_matrix(slice, idata.n_chains, idata.n_draws).unwrap();
        let rh_ch = r_hat(&idata.param_chains(name).unwrap()).unwrap();
        assert_eq!(rh_mat.to_bits(), rh_ch.to_bits());
    }
}

#[test]
fn test_wave_a4a_phase_c_round1_regressions_s1_s2_s3_s4_m1() {
    // S1a: Highly anisotropic 2-D Gaussian N(0, diag(1e6, 1e-6)) Window-0 trajectory
    // (sigma_0 = 1000, sigma_1 = 0.001, step ~ 0.003 so sd_z[0] * sd_g[0] ~ 1e-11 << 1e-6).
    let d = 2usize;
    let m = 20usize;
    let mut z_aniso = Vec::with_capacity(m * d);
    let mut g_aniso = Vec::with_capacity(m * d);
    for t in 0..m {
        let tf = (t as f64) - 9.5;
        let z0 = 500.0 + 0.003 * tf;
        let z1 = 0.0005 + 0.0003 * (if t % 2 == 0 { 1.0 } else { -1.0 });
        z_aniso.push(z0);
        z_aniso.push(z1);
        g_aniso.push(-z0 / 1e6);
        g_aniso.push(-z1 / 1e-6);
    }
    let d_aniso = crate::mcmc::probe_fisher_diag(d, m, &z_aniso, &g_aniso, &[1.0, 1.0]).unwrap();
    assert!(
        (d_aniso[0] - 1e6).abs() / 1e6 < 1e-10,
        "S1a anisotropic wide coordinate crushed: got {}, expected 1e6",
        d_aniso[0]
    );
    assert!(
        (d_aniso[1] - 1e-6).abs() / 1e-6 < 1e-10,
        "S1a anisotropic narrow coordinate wrong: got {}, expected 1e-6",
        d_aniso[1]
    );

    // S1b: Flat / constant-gradient coordinate (g == 3.0 + FMA roundoff) falls back to sd_z^2
    // without 1e6x per-window exponential runaway.
    let mut z_flat = Vec::with_capacity(m);
    let mut g_flat = Vec::with_capacity(m);
    for t in 0..m {
        let tf = (t as f64) - 9.5;
        z_flat.push(0.5 * tf);
        g_flat.push(3.0 + 1e-16 * tf);
    }
    let d_flat = crate::mcmc::probe_fisher_diag(1, m, &z_flat, &g_flat, &[1.0]).unwrap();
    let z_var: f64 = z_flat.iter().map(|&v| v * v).sum::<f64>() / ((m - 1) as f64);
    assert_close(
        d_flat[0],
        z_var,
        1e-12 * z_var,
        "S1b constant-gradient coordinate must equal sample variance (zero runaway)",
    );

    // S1c: Tiny scale sd_z = 1e-101, sd_g = 1e+95 -> true d = 1e-196 (no premature squaring underflow).
    let z_tiny = [-1e-101_f64, 1e-101_f64];
    let g_tiny = [1e95_f64, -1e95_f64];
    let d_tiny = crate::mcmc::probe_fisher_diag(1, 2, &z_tiny, &g_tiny, &[1.0]).unwrap();
    assert!(
        (d_tiny[0] - 1e-196).abs() / 1e-196 < 1e-13,
        "S1c tiny scale underflowed: got {:e}, expected 1e-196",
        d_tiny[0]
    );

    // S1d: median_diag_scale_ratio must not overflow on o / n > 1e308.
    let med_extreme = crate::mcmc::probe_median_diag_scale_ratio(&[1e200], &[1e-200]);
    assert!(
        (med_extreme - 1e200).abs() / 1e200 < 1e-14,
        "S1d median_diag_scale_ratio overflowed: got {med_extreme:e}"
    );

    // S2: ordered_normal(dim = 1) + Exp + LowerBound + UpperBound + Interval via constrain_draw_into & NUTS.
    let mut mb = ModelBuilder::new();
    let _cut1 = mb.ordered_normal("cut1", 1, 0.0, 1.0).unwrap();
    let _cut3 = mb.ordered_normal("cut3", 3, 0.0, 1.0).unwrap();
    let _sig = mb.half_normal("sig", 2.0).unwrap();
    let _p = mb.beta("p", 2.0, 2.0).unwrap();
    let _u = mb.uniform("u", -2.5, 4.5).unwrap();
    let model = mb.compile().unwrap();
    let z_pt = vec![0.3, -0.4, 0.2, 0.5, 0.7, -0.8, 1.1];
    let c_alloc = model.constrain_draw(&z_pt).unwrap();
    let mut c_into = vec![0.0_f64; model.total_output_dim()];
    model.constrain_draw_into(&z_pt, &mut c_into).unwrap();
    for (i, (&a, &b)) in c_alloc.iter().zip(c_into.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "S2 constrain_draw_into mismatch at {i}"
        );
    }
    assert_eq!(c_into[0].to_bits(), z_pt[0].to_bits());
    let s2_idata = sample_nuts(
        &model,
        &NutsConfig {
            n_chains: 1,
            n_warmup: 20,
            n_draws: 20,
            max_treedepth: 5,
            compute_log_lik: false,
            seed: 12,
            ..NutsConfig::default()
        },
    )
    .unwrap();
    assert_eq!(s2_idata.n_draws, 20);

    // S3a: esh_kick_in_place at dim = 512 with steep radial kick aligning u with e_buf
    // (||u_perp||_2 in (0, 1e-165), triggering linearspan long_dot if dot(u_perp, u_perp) were used).
    let d512 = 512usize;
    let mut u = vec![0.0_f64; d512];
    u[0] = 1.0;
    u[1] = 1e-170;
    let mut g_tilde = vec![0.0_f64; d512];
    g_tilde[0] = 1e6;
    let dk = crate::mcmc::probe_esh_kick(&mut u, &g_tilde, 0.5).unwrap();
    assert!(dk.is_finite());
    assert!((so_linalg::l2_norm(&u) - 1.0).abs() < 1e-14);

    // Also test anti-aligned u_par < 0 with tiny u_perp at dim = 512.
    u.fill(0.0);
    u[0] = -1.0;
    u[1] = 1e-170;
    let dk_anti = crate::mcmc::probe_esh_kick(&mut u, &g_tilde, 0.5).unwrap();
    assert!(dk_anti.is_finite());
    assert!((so_linalg::l2_norm(&u) - 1.0).abs() < 1e-14);

    // S3b: sample_mclmc warmup recovery from catastrophic initial step size & narrow sigma = 1e-7.
    let target_narrow = ClosureLogDensity::new(4, |z: &[f64], grad: &mut [f64]| {
        let inv_v = 1e14_f64;
        let mut lp = 0.0_f64;
        for j in 0..4 {
            lp -= 0.5 * z[j] * z[j] * inv_v;
            grad[j] = -z[j] * inv_v;
        }
        Ok(lp)
    })
    .unwrap();
    let mclmc_narrow = sample_mclmc(
        &target_narrow,
        &MclmcConfig {
            n_chains: 2,
            n_warmup: 600,
            n_draws: 200,
            init_step_size: Some(1.0),
            init: Some(vec![0.0; 4]),
            init_radius: 1e-7,
            adapt_mass_matrix: false,
            compute_log_lik: false,
            seed: 88,
            ..MclmcConfig::default()
        },
    )
    .unwrap();
    let diag = mclmc_narrow.mclmc_diagnostics().unwrap();
    assert!(diag.eevpd.iter().all(|&e| e.is_finite() && e <= 0.05));
    assert!(diag.step_size.iter().all(|&e| e < 1e-6));

    // S4: MassMatrixKind::LowRank { max_rank: usize::MAX } must clamp to dim (no overflow/OOM panic).
    let target_3d = ClosureLogDensity::new(3, |z: &[f64], grad: &mut [f64]| {
        let mut lp = 0.0_f64;
        for j in 0..3 {
            lp -= 0.5 * z[j] * z[j];
            grad[j] = -z[j];
        }
        Ok(lp)
    })
    .unwrap();
    let lr_max = MassMatrixKind::LowRank {
        max_rank: usize::MAX,
    };
    let n_res = sample_nuts(
        &target_3d,
        &NutsConfig {
            n_chains: 1,
            n_warmup: 40,
            n_draws: 20,
            max_treedepth: 5,
            mass_matrix: lr_max,
            compute_log_lik: false,
            seed: 7,
            ..NutsConfig::default()
        },
    )
    .unwrap();
    assert_eq!(n_res.n_draws, 20);
    let w_res = sample_walnuts(
        &target_3d,
        &WalnutsConfig {
            n_chains: 1,
            n_warmup: 40,
            n_draws: 20,
            max_treedepth: 5,
            mass_matrix: lr_max,
            compute_log_lik: false,
            seed: 7,
            ..WalnutsConfig::default()
        },
    )
    .unwrap();
    assert_eq!(w_res.n_draws, 20);
    let h_res = sample_hmc(
        &target_3d,
        &HmcConfig {
            n_chains: 1,
            n_warmup: 40,
            n_draws: 20,
            n_leapfrog: 5,
            mass_matrix: lr_max,
            compute_log_lik: false,
            seed: 7,
            ..HmcConfig::default()
        },
    )
    .unwrap();
    assert_eq!(h_res.n_draws, 20);

    // M1: sample_hmc validates init_radius and init length/finiteness cleanly.
    assert!(matches!(
        sample_hmc(
            &target_3d,
            &HmcConfig {
                init: Some(vec![0.0, 1.0]),
                ..HmcConfig::default()
            }
        ),
        Err(so_core::SoError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        sample_hmc(
            &target_3d,
            &HmcConfig {
                init: Some(vec![0.0, f64::NAN, 0.0]),
                ..HmcConfig::default()
            }
        ),
        Err(so_core::SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        sample_hmc(
            &target_3d,
            &HmcConfig {
                init_radius: -0.5,
                ..HmcConfig::default()
            }
        ),
        Err(so_core::SoError::InvalidInput(_))
    ));
}
