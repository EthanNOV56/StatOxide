use std::hint::black_box;

use so_autodiff::GraphBuilder;
use so_bayes::{
    AdviConfig, AdviMode, BayesFamily, BayesFormulaConfig, BayesFormulaModel, BayesLinearConfig,
    BhCalibrationConfig, ClosureLogDensity, CompiledBayesModel, LaplaceConfig, LooPitConfig,
    MassMatrixKind, MclmcConfig, ModelBuilder, NutsConfig, PathfinderConfig, ReferenceMoments,
    SbcConfig, SparseLaplaceConfig, WalnutsConfig, bayesian_linear_regression,
    ess_adjusted_bh_test, ess_adjusted_bh_test_from_draws, eval_marginal_laplace, fit_advi,
    fit_laplace, fit_marginal_laplace, fit_pathfinder, hierarchical_normal_model, loo_pit,
    loo_pit_continuous, loo_pit_discrete, loo_pit_discrete_cdf, r_hat, sample_mclmc, sample_nuts,
    sample_walnuts, sbc_check, sbc_from_draws, sbc_from_ranks,
};
use so_core::{OwnedColumn, SoRng, Table};
use so_dist::{ContinuousDist, Normal};
use so_linalg::Mat;
use so_special::expit;

use crate::harness::{BenchCaseResult, RunConfig, run_case};

const CRATE_NAME: &str = "so-bayes";
const BENCH_NAME: &str = "bayes_hot";

fn build_logistic_model(
    n: usize,
    p: usize,
    seed: u64,
) -> Result<(CompiledBayesModel, Vec<f64>), String> {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.55 * if j.is_multiple_of(2) { 1.0 } else { -1.0 })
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

    let mut mb = ModelBuilder::new();
    let beta = mb
        .normal_vec("beta", p, 0.0, 2.5)
        .map_err(|e| e.to_string())?;
    mb.observe_linear_bernoulli_logit("y", x.as_ref(), beta.vars(), None, &y)
        .map_err(|e| e.to_string())?;
    let model = mb.compile().map_err(|e| e.to_string())?;
    Ok((model, beta_true))
}

fn bench_nuts_linear_regression(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_chains, n_warmup, n_draws) = if cfg.quick {
        (160, 4, 2, 100, 100)
    } else {
        (400, 6, 4, 250, 250)
    };
    let mut rng = SoRng::seed(101);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let intercept_true = 1.2_f64;
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.7 * if j.is_multiple_of(2) { 1.0 } else { -1.0 })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = intercept_true + (0..p).map(|j| x[(i, j)] * beta_true[j]).sum::<f64>();
            mu + 0.6 * rng.standard_normal()
        })
        .collect();

    let bayes_cfg = BayesLinearConfig {
        nuts: NutsConfig {
            n_chains,
            n_warmup,
            n_draws,
            max_treedepth: 7,
            seed: 42,
            ..NutsConfig::default()
        },
        ..BayesLinearConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "nuts_linear_regression",
        warmup,
        iters,
        || {
            let res = bayesian_linear_regression(black_box(x.as_ref()), black_box(&y), &bayes_cfg)
                .map_err(|e| e.to_string())?;
            let mut max_err = 0.0_f64;
            for (j, &bt) in beta_true.iter().enumerate() {
                let name = format!("beta[{j}]");
                let row = res
                    .summary
                    .get(&name)
                    .ok_or_else(|| format!("missing summary param {name}"))?;
                max_err = max_err.max((row.mean - bt).abs());
            }
            if !max_err.is_finite() || !res.loo.elpd_loo.is_finite() || max_err > 0.45 {
                return Err(format!(
                    "nuts_linear_regression accuracy failed: max_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_nuts_eight_schools_ncp(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let y = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
    let sigma = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];
    let model = hierarchical_normal_model(&y, &sigma, false).map_err(|e| e.to_string())?;
    let nuts_cfg = NutsConfig {
        n_chains: if cfg.quick { 2 } else { 4 },
        n_warmup: if cfg.quick { 150 } else { 400 },
        n_draws: if cfg.quick { 150 } else { 400 },
        target_accept: 0.90,
        max_treedepth: 8,
        seed: 77,
        ..NutsConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "nuts_eight_schools_ncp",
        warmup,
        iters,
        || {
            let idata = sample_nuts(black_box(&model), &nuts_cfg).map_err(|e| e.to_string())?;
            let mu_chains = idata.param_chains("mu").map_err(|e| e.to_string())?;
            let rhat_mu = r_hat(&mu_chains).map_err(|e| e.to_string())?;
            let mu_flat = idata.param_flat("mu").map_err(|e| e.to_string())?;
            let mu_mean = mu_flat.iter().sum::<f64>() / (mu_flat.len() as f64);
            let err = (mu_mean - 4.4).abs();
            if !rhat_mu.is_finite() || rhat_mu > 1.25 || !err.is_finite() || err > 5.0 {
                return Err(format!(
                    "nuts_eight_schools_ncp sanity failed: mu={mu_mean}, rhat={rhat_mu}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_advi_meanfield_logistic(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (240, 5) } else { (600, 8) };
    let (model, beta_true) = build_logistic_model(n, p, 303)?;
    let advi_cfg = AdviConfig {
        mode: AdviMode::MeanField,
        max_iter: if cfg.quick { 400 } else { 1_200 },
        n_draws: if cfg.quick { 200 } else { 500 },
        seed: 42,
        ..AdviConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "advi_meanfield_logistic",
        warmup,
        iters,
        || {
            let res = fit_advi(black_box(&model), &advi_cfg).map_err(|e| e.to_string())?;
            let max_err = res
                .mean
                .iter()
                .zip(beta_true.iter())
                .map(|(&m, &bt)| (m - bt).abs())
                .fold(0.0_f64, f64::max);
            if !res.final_elbo.is_finite() || !max_err.is_finite() || max_err > 0.85 {
                return Err(format!(
                    "advi_meanfield_logistic failed: elbo={}, max_err={max_err:.3e}",
                    res.final_elbo
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_pathfinder_multipath_logistic(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (240, 5) } else { (600, 8) };
    let (model, beta_true) = build_logistic_model(n, p, 404)?;
    let pf_cfg = PathfinderConfig {
        n_paths: if cfg.quick { 2 } else { 4 },
        max_iter: if cfg.quick { 80 } else { 150 },
        draws_per_path: if cfg.quick { 150 } else { 300 },
        n_draws: if cfg.quick { 200 } else { 500 },
        seed: 42,
        ..PathfinderConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "pathfinder_multipath_logistic",
        warmup,
        iters,
        || {
            let res = fit_pathfinder(black_box(&model), &pf_cfg).map_err(|e| e.to_string())?;
            let max_err = res
                .mean
                .iter()
                .zip(beta_true.iter())
                .map(|(&m, &bt)| (m - bt).abs())
                .fold(0.0_f64, f64::max);
            if !res.best_elbo.is_finite() || !max_err.is_finite() || max_err > 0.85 {
                return Err(format!(
                    "pathfinder_multipath_logistic failed: elbo={}, max_err={max_err:.3e}",
                    res.best_elbo
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_laplace_exact_hessian(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (240, 5) } else { (600, 8) };
    let (model, beta_true) = build_logistic_model(n, p, 505)?;
    let lap_cfg = LaplaceConfig {
        n_draws: if cfg.quick { 200 } else { 500 },
        seed: 42,
        ..LaplaceConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "laplace_exact_hessian",
        warmup,
        iters,
        || {
            let res = fit_laplace(black_box(&model), &lap_cfg).map_err(|e| e.to_string())?;
            let max_err = res
                .mode_unconstrained
                .iter()
                .zip(beta_true.iter())
                .map(|(&m, &bt)| (m - bt).abs())
                .fold(0.0_f64, f64::max);
            if !max_err.is_finite() || max_err > 0.75 {
                return Err(format!(
                    "laplace_exact_hessian failed: max_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_nuts_logreg_fisher_diag(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_chains, n_warmup, n_draws) = if cfg.quick {
        (300, 20, 2, 100, 100)
    } else {
        (1_200, 50, 4, 250, 250)
    };
    let (model, beta_true) = build_logistic_model(n, p, 606)?;
    let nuts_cfg = NutsConfig {
        n_chains,
        n_warmup,
        n_draws,
        max_treedepth: 7,
        mass_matrix: MassMatrixKind::FisherDiag,
        compute_log_lik: false,
        seed: 42,
        ..NutsConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "nuts_logreg_fisher_diag",
        warmup,
        iters,
        || {
            let idata = sample_nuts(black_box(&model), &nuts_cfg).map_err(|e| e.to_string())?;
            let mut max_err = 0.0_f64;
            for (j, &bt) in beta_true.iter().enumerate() {
                let s = idata.param_slice_at(j).map_err(|e| e.to_string())?;
                let mean = s.iter().sum::<f64>() / (s.len() as f64);
                max_err = max_err.max((mean - bt).abs());
            }
            if !max_err.is_finite() || max_err > 1.0 {
                return Err(format!(
                    "nuts_logreg_fisher_diag sanity failed: max_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_nuts_logreg_low_rank(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_chains, n_warmup, n_draws) = if cfg.quick {
        (300, 20, 2, 100, 100)
    } else {
        (1_200, 50, 4, 250, 250)
    };
    let (model, beta_true) = build_logistic_model(n, p, 707)?;
    let nuts_cfg = NutsConfig {
        n_chains,
        n_warmup,
        n_draws,
        max_treedepth: 7,
        mass_matrix: MassMatrixKind::LowRank { max_rank: 12 },
        compute_log_lik: false,
        seed: 42,
        ..NutsConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "nuts_logreg_low_rank",
        warmup,
        iters,
        || {
            let idata = sample_nuts(black_box(&model), &nuts_cfg).map_err(|e| e.to_string())?;
            let mut max_err = 0.0_f64;
            for (j, &bt) in beta_true.iter().enumerate() {
                let s = idata.param_slice_at(j).map_err(|e| e.to_string())?;
                let mean = s.iter().sum::<f64>() / (s.len() as f64);
                max_err = max_err.max((mean - bt).abs());
            }
            if !max_err.is_finite() || max_err > 1.0 {
                return Err(format!(
                    "nuts_logreg_low_rank sanity failed: max_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_walnuts_neals_funnel(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let dim = 10usize;
    let funnel = ClosureLogDensity::new(dim, move |z: &[f64], grad: &mut [f64]| {
        let v = z[0];
        let n_x = (dim - 1) as f64;
        let inv_var = (-v).exp();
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
    .map_err(|e| e.to_string())?;

    let w_cfg = WalnutsConfig {
        n_chains: if cfg.quick { 2 } else { 4 },
        n_warmup: if cfg.quick { 150 } else { 300 },
        n_draws: if cfg.quick { 150 } else { 300 },
        max_treedepth: 7,
        max_halving_level: 8,
        compute_log_lik: false,
        seed: 808,
        ..WalnutsConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "walnuts_neals_funnel",
        warmup,
        iters,
        || {
            let idata = sample_walnuts(black_box(&funnel), &w_cfg).map_err(|e| e.to_string())?;
            let v_slice = idata.param_slice_at(0).map_err(|e| e.to_string())?;
            let v_mean = v_slice.iter().sum::<f64>() / (v_slice.len() as f64);
            let err = v_mean.abs();
            if !err.is_finite() || err > 1.5 {
                return Err(format!(
                    "walnuts_neals_funnel sanity failed: v_mean={v_mean:.3}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_mclmc_gaussian_d32(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let dim = 32usize;
    let target = ClosureLogDensity::new(dim, move |z: &[f64], grad: &mut [f64]| {
        let mut lp = 0.0_f64;
        for j in 0..dim {
            let sd = 0.5 + 0.1 * (j as f64);
            let inv_v = 1.0 / (sd * sd);
            lp -= 0.5 * z[j] * z[j] * inv_v;
            grad[j] = -z[j] * inv_v;
        }
        Ok(lp)
    })
    .map_err(|e| e.to_string())?;

    let m_cfg = MclmcConfig {
        n_chains: if cfg.quick { 2 } else { 4 },
        n_warmup: if cfg.quick { 400 } else { 1_000 },
        n_draws: if cfg.quick { 600 } else { 1_500 },
        compute_log_lik: false,
        seed: 909,
        ..MclmcConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "mclmc_gaussian_d32",
        warmup,
        iters,
        || {
            let idata = sample_mclmc(black_box(&target), &m_cfg).map_err(|e| e.to_string())?;
            let s0 = idata.param_slice_at(0).map_err(|e| e.to_string())?;
            let mean0 = s0.iter().sum::<f64>() / (s0.len() as f64);
            let err = mean0.abs();
            if !err.is_finite() || err > 0.5 {
                return Err(format!(
                    "mclmc_gaussian_d32 sanity failed: mean0={mean0:.3}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_sparse_marginal_laplace_ar1(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let d_u = if cfg.quick { 200 } else { 1_000 };
    let mut rng = SoRng::seed(1010);
    let mut u_true = vec![0.0_f64; d_u];
    let rho_true = 0.5_f64;
    let tau_true = 0.6_f64;
    let innov_sd = tau_true * (1.0 - rho_true * rho_true).sqrt();
    u_true[0] = tau_true * rng.standard_normal();
    for i in 1..d_u {
        u_true[i] = rho_true * u_true[i - 1] + innov_sd * rng.standard_normal();
    }
    let y: Vec<f64> = u_true
        .iter()
        .map(|&ui| (0.4 + ui).exp().round().clamp(0.0, 50.0))
        .collect();

    let mut gb = GraphBuilder::new();
    let beta0 = gb.param("beta0");
    let log_tau = gb.param("log_tau");
    let atanh_rho = gb.param("atanh_rho");
    let u = gb.params("u", d_u);

    let tau = gb.exp(log_tau);
    let rho = gb.tanh(atanh_rho);
    let c1 = gb.constant(1.0);
    let neg05 = gb.constant(-0.5);
    let rho2 = gb.square(rho);
    let omr2 = gb.sub(c1, rho2);
    let inv_omr2 = gb.div(c1, omr2);
    let tau2 = gb.square(tau);
    let inv_tau2 = gb.div(c1, tau2);
    let inv_innov = gb.mul(inv_tau2, inv_omr2);

    let mut terms = Vec::with_capacity(2 * d_u + 8);
    // Weakly informative Gaussian priors on theta
    let b0_sq = gb.square(beta0);
    let prior_b = gb.mul(neg05, b0_sq);
    let lt_sq = gb.square(log_tau);
    let prior_lt = gb.mul(neg05, lt_sq);
    let ar_sq = gb.square(atanh_rho);
    let prior_ar = gb.mul(neg05, ar_sq);
    terms.push(prior_b);
    terms.push(prior_lt);
    terms.push(prior_ar);
    // AR(1) precision log-det & quadratic terms
    let neg_du = gb.constant(-(d_u as f64));
    terms.push(gb.mul(neg_du, log_tau));
    let neg_half_dm1 = gb.constant(-0.5 * ((d_u - 1) as f64));
    let ln_omr2 = gb.ln(omr2);
    terms.push(gb.mul(neg_half_dm1, ln_omr2));
    let u0_sq = gb.square(u[0]);
    let u0_q = gb.mul(u0_sq, inv_tau2);
    terms.push(gb.mul(neg05, u0_q));
    for i in 1..d_u {
        let rho_prev = gb.mul(rho, u[i - 1]);
        let diff = gb.sub(u[i], rho_prev);
        let diff_sq = gb.square(diff);
        let q_i = gb.mul(diff_sq, inv_innov);
        terms.push(gb.mul(neg05, q_i));
    }
    for (i, &yi) in y.iter().enumerate() {
        let eta = gb.add(beta0, u[i]);
        let cy = gb.constant(yi);
        let y_eta = gb.mul(cy, eta);
        let exp_eta = gb.exp(eta);
        terms.push(gb.sub(y_eta, exp_eta));
    }
    let out = gb.sum(&terms);
    let graph = gb.compile(out).map_err(|e| e.to_string())?;
    let theta_idx = [0usize, 1, 2];
    let latent_idx: Vec<usize> = (3..3 + d_u).collect();
    let lap_cfg = SparseLaplaceConfig {
        compute_outer_hessian: !cfg.quick,
        outer_max_iter: if cfg.quick { 40 } else { 80 },
        outer_grad_tol: 1e-5,
        ..SparseLaplaceConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 2) } else { (1, 4) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "sparse_marginal_laplace_ar1",
        warmup,
        iters,
        || {
            let ev = eval_marginal_laplace(
                black_box(&graph),
                &theta_idx,
                &latent_idx,
                &[0.3, -0.4, 0.4],
                None,
                &lap_cfg,
            )
            .map_err(|e| e.to_string())?;
            let fit = fit_marginal_laplace(black_box(&graph), &theta_idx, &latent_idx, &lap_cfg)
                .map_err(|e| e.to_string())?;
            let max_g = fit
                .grad_theta
                .iter()
                .map(|g| g.abs())
                .fold(0.0_f64, f64::max);
            if !ev.marginal_logp.is_finite()
                || !fit.marginal_logp.is_finite()
                || !fit.outer_converged
                || fit.n_colors > 4
            {
                return Err(format!(
                    "sparse_marginal_laplace_ar1 failed: converged={}, colors={}, max_g={max_g:.3e}",
                    fit.outer_converged, fit.n_colors
                ));
            }
            Ok(Some(max_g))
        },
    )
}

fn bench_bayes_formula_model(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n_groups = if cfg.quick { 8 } else { 20 };
    let per_group = if cfg.quick { 10 } else { 15 };
    let n = n_groups * per_group;
    let mut rng = SoRng::seed(1111);
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut grp = Vec::with_capacity(n);
    let group_eff: Vec<f64> = (0..n_groups).map(|_| 0.7 * rng.standard_normal()).collect();
    for (g, &eff) in group_eff.iter().enumerate() {
        for _ in 0..per_group {
            let xi = rng.standard_normal();
            let yi = 1.5 + 2.0 * xi + eff + 0.5 * rng.standard_normal();
            x.push(xi);
            y.push(yi);
            grp.push(format!("g{g}"));
        }
    }
    let grp_refs: Vec<&str> = grp.iter().map(String::as_str).collect();
    let table = Table::from_columns([
        ("y", OwnedColumn::F64(y)),
        ("x", OwnedColumn::F64(x)),
        ("g", OwnedColumn::from_strings(&grp_refs)),
    ])
    .map_err(|e| e.to_string())?;
    let fm_cfg = BayesFormulaConfig::default();
    let lap_cfg = LaplaceConfig {
        n_draws: if cfg.quick { 100 } else { 250 },
        seed: 42,
        ..LaplaceConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "bayes_formula_model",
        warmup,
        iters,
        || {
            let fm = BayesFormulaModel::from_formula(
                black_box("y ~ x + (1 | g)"),
                &table.as_view(),
                BayesFamily::Gaussian,
                &fm_cfg,
            )
            .map_err(|e| e.to_string())?;
            let fit = fm.fit_laplace(&lap_cfg).map_err(|e| e.to_string())?;
            let err = (fit.mode_constrained[1] - 2.0).abs();
            if !fit.converged || !err.is_finite() || err > 0.6 {
                return Err(format!("bayes_formula_model failed: slope err={err:.3e}"));
            }
            Ok(Some(err))
        },
    )
}

fn bench_calibration_suite(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n_sims = if cfg.quick { 40 } else { 100 };
    let l_draws = if cfg.quick { 31 } else { 63 };
    let sbc_cfg = SbcConfig {
        n_sims,
        n_post_draws: Some(l_draws),
        alpha: 0.05,
        seed: 42,
        ..SbcConfig::default()
    };

    // Pre-build LOO-PIT and BH calibration test data
    let n_chains = 4usize;
    let n_draws = if cfg.quick { 60 } else { 150 };
    let n_obs = if cfg.quick { 30 } else { 80 };
    let mut rng = SoRng::seed(1212);
    let y: Vec<f64> = (0..n_obs).map(|_| rng.standard_normal()).collect();
    let norm = Normal::standard();
    let mut y_rep = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
    let mut ll = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
    let mut cdf_lo = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
    let mut cdf_hi = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
    for c in 0..n_chains {
        for d in 0..n_draws {
            let mu = 0.05 * rng.standard_normal();
            for i in 0..n_obs {
                y_rep[c][d][i] = mu + rng.standard_normal();
                ll[c][d][i] = norm.log_pdf(y[i] - mu);
                let yi_round = y[i].round();
                cdf_lo[c][d][i] = norm.cdf(yi_round - 0.5 - mu);
                cdf_hi[c][d][i] = norm.cdf(yi_round + 0.5 - mu);
            }
        }
    }
    let mut mb = ModelBuilder::new();
    let _ = mb.normal("a", 0.0, 1.0).map_err(|e| e.to_string())?;
    let _ = mb.normal("b", 2.0, 0.5).map_err(|e| e.to_string())?;
    let cm = mb.compile().map_err(|e| e.to_string())?;
    let id_cand = sample_nuts(
        &cm,
        &NutsConfig {
            n_chains,
            n_warmup: 100,
            n_draws: n_draws.max(120),
            compute_log_lik: false,
            seed: 100,
            ..NutsConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let id_ref = sample_nuts(
        &cm,
        &NutsConfig {
            n_chains,
            n_warmup: 100,
            n_draws: n_draws.max(160),
            compute_log_lik: false,
            seed: 200,
            ..NutsConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let refs = vec![
        ReferenceMoments::exact("a", 0.0, 1.0).map_err(|e| e.to_string())?,
        ReferenceMoments::exact("b", 2.0, 0.5).map_err(|e| e.to_string())?,
    ];
    let bh_cfg = BhCalibrationConfig {
        min_ess: 40.0,
        ..BhCalibrationConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "calibration_suite_sbc_loopit_bh",
        warmup,
        iters,
        || {
            let sbc = sbc_check(1, Some(vec!["theta".to_owned()]), &sbc_cfg, |_, r| {
                let th = r.standard_normal();
                let post = (0..l_draws).map(|_| vec![r.standard_normal()]).collect();
                Ok((vec![th], post))
            })
            .map_err(|e| e.to_string())?;
            let ranks: Vec<Vec<usize>> = sbc.params[0].ranks.iter().map(|&r| vec![r]).collect();
            let sbc_r =
                sbc_from_ranks(&ranks, l_draws, None, &sbc_cfg).map_err(|e| e.to_string())?;
            let prior_d: Vec<Vec<f64>> = (0..n_sims).map(|i| vec![(i as f64) * 0.01]).collect();
            let post_d: Vec<Vec<Vec<f64>>> = (0..n_sims)
                .map(|i| {
                    (0..l_draws)
                        .map(|j| vec![((i + j) % 17) as f64 * 0.02])
                        .collect()
                })
                .collect();
            let _sbc_d =
                sbc_from_draws(&prior_d, &post_d, None, &sbc_cfg).map_err(|e| e.to_string())?;
            let lp0 = loo_pit(black_box(&y), &y_rep, &ll, &LooPitConfig::default())
                .map_err(|e| e.to_string())?;
            let lp_c =
                loo_pit_continuous(black_box(&y), &y_rep, &ll, 0.05).map_err(|e| e.to_string())?;
            let lp_d = loo_pit_discrete(black_box(&y), &y_rep, &ll, 42, 0.05)
                .map_err(|e| e.to_string())?;
            let lp_cdf =
                loo_pit_discrete_cdf(&cdf_lo, &cdf_hi, &ll, 42, 0.05).map_err(|e| e.to_string())?;
            let bh1 = ess_adjusted_bh_test(black_box(&id_cand), &refs, &bh_cfg)
                .map_err(|e| e.to_string())?;
            let bh2 = ess_adjusted_bh_test_from_draws(
                black_box(&id_cand),
                black_box(&id_ref),
                None,
                &bh_cfg,
            )
            .map_err(|e| e.to_string())?;
            if !sbc_r.min_p_value.is_finite()
                || !lp0.ecdf_p_value.is_finite()
                || !lp_c.ecdf_p_value.is_finite()
                || !lp_d.ecdf_p_value.is_finite()
                || !lp_cdf.ecdf_p_value.is_finite()
                || !bh1.passed
                || !bh2.passed
            {
                return Err("calibration_suite sanity check failed".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 12] = [
        bench_nuts_linear_regression,
        bench_nuts_eight_schools_ncp,
        bench_nuts_logreg_fisher_diag,
        bench_nuts_logreg_low_rank,
        bench_walnuts_neals_funnel,
        bench_mclmc_gaussian_d32,
        bench_advi_meanfield_logistic,
        bench_pathfinder_multipath_logistic,
        bench_laplace_exact_hessian,
        bench_sparse_marginal_laplace_ar1,
        bench_bayes_formula_model,
        bench_calibration_suite,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
