use std::f64::consts::PI;
use std::hint::black_box;

use so_autodiff::GraphBuilder;
use so_bayes::{
    AbcDistance, AbcKernel, AdviConfig, AdviMode, BartConfig, BartKind, BartModel, BayesFamily,
    BayesFormulaConfig, BayesFormulaModel, BayesLinearConfig, BhCalibrationConfig,
    ClosureAbcTarget, ClosureLogDensity, CompiledBayesModel, CompoundNutsGibbsConfig,
    CompoundTarget, DiscreteDomain, DiscreteGibbsConfig, DiscreteGibbsTarget, DiscreteKernelKind,
    ExactGp, ExactGpConfig, GpKernel, HsgpConfig, HsgpKernel, HsgpModel, HsgpPriorSpec,
    LaplaceConfig, LooPitConfig, MarkovKernel1d, MassMatrixKind, MclmcConfig, ModelBuilder,
    NutsConfig, PathfinderConfig, QuasiseparableGp1d, QuasiseparableGp1dConfig, ReferenceMoments,
    SbcConfig, SmcAbcConfig, SparseGp, SparseGpConfig, SparseGpMethod, SparseLaplaceConfig,
    WalnutsConfig, bayesian_linear_regression, ess_adjusted_bh_test,
    ess_adjusted_bh_test_from_draws, eval_marginal_laplace, fit_advi, fit_laplace,
    fit_marginal_laplace, fit_pathfinder, hierarchical_normal_model, hsgp_rq_spectral_density_quad,
    hsgp_spectral_density, loo_pit, loo_pit_continuous, loo_pit_discrete, loo_pit_discrete_cdf,
    r_hat, sample_compound_nuts_gibbs, sample_discrete_gibbs, sample_mclmc, sample_nuts,
    sample_smc_abc, sample_walnuts, sbc_check, sbc_from_draws, sbc_from_ranks,
};
use so_core::{OwnedColumn, SoResult, SoRng, Table};
use so_dist::{ContinuousDist, Normal};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_special::{expit, norm_cdf};

use crate::harness::{BenchCaseResult, RunConfig, run_case};

const CRATE_NAME: &str = "so-bayes";
const BENCH_NAME: &str = "bayes_hot";

fn mat_to_col_major(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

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

fn make_gp_exact_data(n: usize, d: usize, seed: u64) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(n, d, |_, _| 2.0 * rng.standard_normal());
    let f_true: Vec<f64> = (0..n)
        .map(|i| (0.9 * x[(i, 0)]).sin() + 0.5 * (0.7 * x[(i, 1)]).cos())
        .collect();
    let y: Vec<f64> = f_true
        .iter()
        .map(|&f| f + 0.2 * rng.standard_normal())
        .collect();
    (x, y, f_true)
}

fn bench_gp_exact_matern52_n500(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, d, max_iter) = if cfg.quick {
        (180, 2, 15)
    } else {
        (500, 2, 25)
    };
    let (x_mat, y, f_true) = make_gp_exact_data(n, d, 2101);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, d).map_err(|e| e.to_string())?;
    let gp_cfg = ExactGpConfig {
        kernel: GpKernel::matern52(1.0).scale(1.0),
        noise_variance: 0.1,
        max_iter,
        ..ExactGpConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gp_exact_matern52_n500",
        warmup,
        iters,
        || {
            let fit = ExactGp::fit(black_box(x_col), black_box(&y), &gp_cfg)
                .map_err(|e| e.to_string())?;
            let pred = fit.predict(black_box(x_col)).map_err(|e| e.to_string())?;
            let rmse = (pred
                .mean
                .iter()
                .zip(f_true.iter())
                .map(|(&p, &t)| (p - t) * (p - t))
                .sum::<f64>()
                / (n as f64))
                .sqrt();
            if !fit.log_marginal_likelihood.is_finite() || !rmse.is_finite() || rmse > 0.35 {
                return Err(format!(
                    "gp_exact_matern52_n500 failed: lml={}, rmse={rmse:.3e}",
                    fit.log_marginal_likelihood
                ));
            }
            Ok(Some(rmse))
        },
    )
}

fn bench_gp_exact_matern52_n500_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, d, max_iter) = if cfg.quick {
        (180, 2, 15)
    } else {
        (500, 2, 25)
    };
    let (x_mat, y, _) = make_gp_exact_data(n, d, 2101);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, d).map_err(|e| e.to_string())?;
    let gp_cfg = ExactGpConfig {
        kernel: GpKernel::matern52(1.0).scale(1.0),
        noise_variance: 0.1,
        max_iter,
        ..ExactGpConfig::default()
    };
    let ref_fit = ExactGp::fit(x_mat.as_ref(), &y, &gp_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gp_exact_matern52_n500_row_major",
        warmup,
        iters,
        || {
            let fit = ExactGp::fit(black_box(x_row), black_box(&y), &gp_cfg)
                .map_err(|e| e.to_string())?;
            let diff = (fit.log_marginal_likelihood - ref_fit.log_marginal_likelihood).abs();
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!(
                    "gp_exact_matern52_n500_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn make_gp_quasiseparable_data(n: usize, seed: u64) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let mut t = Vec::with_capacity(n);
    let mut acc = 0.0_f64;
    let step = 100.0 / (n as f64);
    for _ in 0..n {
        acc += step * (0.5 + rng.next_f64());
        t.push(acc);
    }
    let f_true: Vec<f64> = t
        .iter()
        .map(|&ti| (0.25 * ti).sin() + 0.5 * (0.1 * ti).cos())
        .collect();
    let y: Vec<f64> = f_true
        .iter()
        .map(|&f| f + 0.25 * rng.standard_normal())
        .collect();
    let x = Mat::from_fn(n, 1, |i, _| t[i]);
    (x, y, f_true)
}

fn bench_gp_quasiseparable_matern52_n50k(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 10_000 } else { 50_000 };
    let (x_mat, y, f_true) = make_gp_quasiseparable_data(n, 2202);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, 1).map_err(|e| e.to_string())?;
    let q_cfg = QuasiseparableGp1dConfig {
        kernel: MarkovKernel1d::matern52(1.0, 2.0),
        noise_variance: 0.0625,
        optimize_hyperparams: false,
        optimize_noise: false,
        ..QuasiseparableGp1dConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gp_quasiseparable_matern52_n50k",
        warmup,
        iters,
        || {
            let fit = QuasiseparableGp1d::fit_mat(black_box(x_col), black_box(&y), &q_cfg)
                .map_err(|e| e.to_string())?;
            let pred = fit
                .predict_mat(black_box(x_col))
                .map_err(|e| e.to_string())?;
            let rmse = (pred
                .mean
                .iter()
                .zip(f_true.iter())
                .map(|(&p, &t)| (p - t) * (p - t))
                .sum::<f64>()
                / (n as f64))
                .sqrt();
            if !fit.log_marginal_likelihood.is_finite() || !rmse.is_finite() || rmse > 0.25 {
                return Err(format!(
                    "gp_quasiseparable_matern52_n50k failed: lml={}, rmse={rmse:.3e}",
                    fit.log_marginal_likelihood
                ));
            }
            Ok(Some(rmse))
        },
    )
}

fn bench_gp_quasiseparable_matern52_n50k_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 10_000 } else { 50_000 };
    let (x_mat, y, _) = make_gp_quasiseparable_data(n, 2202);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, 1).map_err(|e| e.to_string())?;
    let q_cfg = QuasiseparableGp1dConfig {
        kernel: MarkovKernel1d::matern52(1.0, 2.0),
        noise_variance: 0.0625,
        optimize_hyperparams: false,
        optimize_noise: false,
        ..QuasiseparableGp1dConfig::default()
    };
    let ref_fit =
        QuasiseparableGp1d::fit_mat(x_mat.as_ref(), &y, &q_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gp_quasiseparable_matern52_n50k_row_major",
        warmup,
        iters,
        || {
            let fit = QuasiseparableGp1d::fit_mat(black_box(x_row), black_box(&y), &q_cfg)
                .map_err(|e| e.to_string())?;
            let diff = (fit.log_marginal_likelihood - ref_fit.log_marginal_likelihood).abs();
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!(
                    "gp_quasiseparable_matern52_n50k_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_gp_sparse_vfe_n10k_m100(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, m, max_iter) = if cfg.quick {
        (2_500, 50, 12)
    } else {
        (10_000, 100, 20)
    };
    let d = 2usize;
    let (x_mat, y, f_true) = make_gp_exact_data(n, d, 2303);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, d).map_err(|e| e.to_string())?;
    let sp_cfg = SparseGpConfig {
        kernel: GpKernel::matern52(1.0).scale(1.0),
        method: SparseGpMethod::Vfe,
        n_inducing: m,
        noise_variance: 0.1,
        max_iter,
        seed: 42,
        ..SparseGpConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gp_sparse_vfe_n10k_m100",
        warmup,
        iters,
        || {
            let fit = SparseGp::fit(black_box(x_col), black_box(&y), &sp_cfg)
                .map_err(|e| e.to_string())?;
            let pred = fit.predict(black_box(x_col)).map_err(|e| e.to_string())?;
            let rmse = (pred
                .mean
                .iter()
                .zip(f_true.iter())
                .map(|(&p, &t)| (p - t) * (p - t))
                .sum::<f64>()
                / (n as f64))
                .sqrt();
            if !fit.objective.is_finite() || !rmse.is_finite() || rmse > 0.35 {
                return Err(format!(
                    "gp_sparse_vfe_n10k_m100 failed: elbo={}, rmse={rmse:.3e}",
                    fit.objective
                ));
            }
            Ok(Some(rmse))
        },
    )
}

fn bench_gp_sparse_vfe_n10k_m100_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, m, max_iter) = if cfg.quick {
        (2_500, 50, 12)
    } else {
        (10_000, 100, 20)
    };
    let d = 2usize;
    let (x_mat, y, _) = make_gp_exact_data(n, d, 2303);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, d).map_err(|e| e.to_string())?;
    let sp_cfg = SparseGpConfig {
        kernel: GpKernel::matern52(1.0).scale(1.0),
        method: SparseGpMethod::Vfe,
        n_inducing: m,
        noise_variance: 0.1,
        max_iter,
        seed: 42,
        ..SparseGpConfig::default()
    };
    let ref_fit = SparseGp::fit(x_mat.as_ref(), &y, &sp_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gp_sparse_vfe_n10k_m100_row_major",
        warmup,
        iters,
        || {
            let fit = SparseGp::fit(black_box(x_row), black_box(&y), &sp_cfg)
                .map_err(|e| e.to_string())?;
            let diff = (fit.objective - ref_fit.objective).abs();
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!(
                    "gp_sparse_vfe_n10k_m100_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn make_hsgp_1d_data(n: usize, seed: u64) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(n, 1, |i, _| {
        -PI + 2.0 * PI * (i as f64) / ((n - 1).max(1) as f64)
    });
    let f_true: Vec<f64> = (0..n).map(|i| (1.2 * x[(i, 0)]).sin()).collect();
    let y: Vec<f64> = f_true
        .iter()
        .map(|&f| f + 0.25 * rng.standard_normal())
        .collect();
    (x, y, f_true)
}

fn build_and_sample_hsgp_nuts(
    x: MatRef<'_, f64>,
    y: &[f64],
    n_basis: usize,
    nuts_cfg: &NutsConfig,
) -> Result<(f64, Vec<f64>), String> {
    let mut mb = ModelBuilder::new();
    let gp_var = mb.half_normal("gp_var", 2.0).map_err(|e| e.to_string())?;
    let gp_ls = mb.gamma("gp_ls", 3.0, 2.0).map_err(|e| e.to_string())?;
    let sigma = mb.half_normal("sigma", 1.0).map_err(|e| e.to_string())?;
    let spec = HsgpPriorSpec::isotropic(HsgpKernel::Matern52, n_basis, gp_var, gp_ls);
    let hsgp = mb.add_hsgp("gp", x, &spec).map_err(|e| e.to_string())?;
    mb.observe_hsgp_normal("y", &hsgp, None, sigma, y)
        .map_err(|e| e.to_string())?;
    for (j, &bj) in hsgp.beta.iter().enumerate() {
        mb.deterministic(format!("beta[{j}]"), bj);
    }
    let model = mb.compile().map_err(|e| e.to_string())?;
    let idata = sample_nuts(black_box(&model), nuts_cfg).map_err(|e| e.to_string())?;
    let sig_flat = idata.param_flat("sigma").map_err(|e| e.to_string())?;
    let sig_mean = sig_flat.iter().sum::<f64>() / (sig_flat.len() as f64);
    let m = hsgp.basis.n_basis_total();
    let mut beta_mean = Vec::with_capacity(m);
    for j in 0..m {
        let draws = idata
            .param_flat(&format!("beta[{j}]"))
            .map_err(|e| e.to_string())?;
        beta_mean.push(draws.iter().sum::<f64>() / (draws.len() as f64));
    }
    let phi = hsgp.basis.phi();
    let n = x.nrows();
    let mut f_hat = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = 0.0_f64;
        for j in 0..m {
            s += phi[(i, j)] * beta_mean[j];
        }
        f_hat[i] = s;
    }
    Ok((sig_mean, f_hat))
}

fn bench_hsgp_nuts_1d_n1k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, n_basis, n_chains, n_warmup, n_draws) = if cfg.quick {
        (300, 14, 2, 100, 100)
    } else {
        (1_000, 20, 2, 150, 150)
    };
    let (x_mat, y, f_true) = make_hsgp_1d_data(n, 2404);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, 1).map_err(|e| e.to_string())?;
    let nuts_cfg = NutsConfig {
        n_chains,
        n_warmup,
        n_draws,
        target_accept: 0.88,
        max_treedepth: 7,
        compute_log_lik: false,
        seed: 42,
        ..NutsConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 2) } else { (1, 3) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "hsgp_nuts_1d_n1k",
        warmup,
        iters,
        || {
            let (sig_mean, f_hat) =
                build_and_sample_hsgp_nuts(black_box(x_col), black_box(&y), n_basis, &nuts_cfg)?;
            let rmse = (f_hat
                .iter()
                .zip(f_true.iter())
                .map(|(&p, &t)| (p - t) * (p - t))
                .sum::<f64>()
                / (n as f64))
                .sqrt();
            if !sig_mean.is_finite() || !rmse.is_finite() || rmse > 0.25 {
                return Err(format!(
                    "hsgp_nuts_1d_n1k failed: sigma={sig_mean:.3}, rmse={rmse:.3e}"
                ));
            }
            Ok(Some(rmse))
        },
    )
}

fn bench_hsgp_nuts_1d_n1k_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, n_basis, n_chains, n_warmup, n_draws) = if cfg.quick {
        (300, 14, 2, 100, 100)
    } else {
        (1_000, 20, 2, 150, 150)
    };
    let (x_mat, y, _) = make_hsgp_1d_data(n, 2404);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, 1).map_err(|e| e.to_string())?;
    let nuts_cfg = NutsConfig {
        n_chains,
        n_warmup,
        n_draws,
        target_accept: 0.88,
        max_treedepth: 7,
        compute_log_lik: false,
        seed: 42,
        ..NutsConfig::default()
    };
    let (ref_sig, _) = build_and_sample_hsgp_nuts(x_mat.as_ref(), &y, n_basis, &nuts_cfg)?;
    let (warmup, iters) = if cfg.quick { (1, 2) } else { (1, 3) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "hsgp_nuts_1d_n1k_row_major",
        warmup,
        iters,
        || {
            let (sig_mean, _) =
                build_and_sample_hsgp_nuts(black_box(x_row), black_box(&y), n_basis, &nuts_cfg)?;
            let diff = (sig_mean - ref_sig).abs();
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!(
                    "hsgp_nuts_1d_n1k_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_hsgp_standalone_spectral_n500(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, n_basis, max_iter) = if cfg.quick {
        (200, 16, 15)
    } else {
        (500, 24, 25)
    };
    let (x_mat, y, f_true) = make_hsgp_1d_data(n, 2505);
    let h_cfg = HsgpConfig {
        kernel: HsgpKernel::RationalQuadratic,
        n_basis: vec![n_basis],
        variance: 1.0,
        length_scales: vec![1.0],
        alpha: 2.0,
        noise_variance: 0.1,
        max_iter,
        ..HsgpConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "hsgp_standalone_spectral_n500",
        warmup,
        iters,
        || {
            let s_bessel = hsgp_spectral_density(
                HsgpKernel::RationalQuadratic,
                black_box(&[1.25]),
                1.5,
                &[0.9],
                Some(2.0),
            )
            .map_err(|e| e.to_string())?;
            let s_quad = hsgp_rq_spectral_density_quad(black_box(&[1.25]), 1.5, &[0.9], 2.0)
                .map_err(|e| e.to_string())?;
            let spec_rel = (s_quad - s_bessel).abs() / s_bessel.abs().max(1e-300);

            let fit = HsgpModel::fit(black_box(x_mat.as_ref()), black_box(&y), &h_cfg)
                .map_err(|e| e.to_string())?;
            let pred = fit
                .predict(black_box(x_mat.as_ref()))
                .map_err(|e| e.to_string())?;
            let rmse = (pred
                .mean
                .iter()
                .zip(f_true.iter())
                .map(|(&p, &t)| (p - t) * (p - t))
                .sum::<f64>()
                / (n as f64))
                .sqrt();
            if !fit.log_marginal_likelihood.is_finite()
                || !spec_rel.is_finite()
                || spec_rel > 1e-12
                || !rmse.is_finite()
                || rmse > 0.25
            {
                return Err(format!(
                    "hsgp_standalone_spectral_n500 failed: spec_rel={spec_rel:.3e}, rmse={rmse:.3e}"
                ));
            }
            Ok(Some(rmse))
        },
    )
}

fn bench_smc_abc_normal_p500(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n_particles = if cfg.quick { 200 } else { 500 };
    let n_chains = if cfg.quick { 1 } else { 2 };
    let tau2 = 4.0_f64;
    let tau = tau2.sqrt();
    let sigma_s = 0.5_f64;
    let s_obs = 2.0_f64;
    let eps_target = 0.25_f64;

    let target = ClosureAbcTarget::new(
        1,
        vec![s_obs],
        move |rng: &mut SoRng| Ok(vec![tau * rng.standard_normal()]),
        move |z: &[f64]| Ok(-0.5 * z[0] * z[0] / tau2),
        move |z: &[f64], rng: &mut SoRng, out: &mut [f64]| {
            out[0] = z[0] + sigma_s * rng.standard_normal();
            Ok(())
        },
    )
    .map_err(|e| e.to_string())?;

    let eff_var = sigma_s * sigma_s + eps_target * eps_target;
    let exact_mean = (1.0 / (1.0 / tau2 + 1.0 / eff_var)) * (s_obs / eff_var);

    let abc_cfg = SmcAbcConfig {
        n_chains,
        n_particles,
        n_replicates: 1,
        eps_target,
        n_rejuvenation_steps: 4,
        distance: AbcDistance::Euclidean,
        kernel: AbcKernel::Gaussian,
        seed: 3101,
        ..SmcAbcConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "smc_abc_normal_p500",
        warmup,
        iters,
        || {
            let res = sample_smc_abc(black_box(&target), &abc_cfg).map_err(|e| e.to_string())?;
            let draws = res
                .draws
                .param_flat("theta[0]")
                .map_err(|e| e.to_string())?;
            let mean = draws.iter().sum::<f64>() / (draws.len() as f64);
            let err = (mean - exact_mean).abs();
            if !err.is_finite() || err > 0.25 {
                return Err(format!(
                    "smc_abc_normal_p500 accuracy failed: mean={mean:.4}, expected={exact_mean:.4}"
                ));
            }
            Ok(Some(err))
        },
    )
}

struct BenchDiscretePair {
    domains: [DiscreteDomain; 2],
}

impl DiscreteGibbsTarget for BenchDiscretePair {
    fn domains(&self) -> &[DiscreteDomain] {
        &self.domains
    }
    fn logp_conditional(&self, coord: usize, cand: i64, state: &[i64]) -> SoResult<f64> {
        let (a, b) = if coord == 0 {
            (cand, state[1])
        } else {
            (state[0], cand)
        };
        Ok(if a == b { 0.8 } else { 0.0 })
    }
}

struct BenchChangepointTarget {
    y: Vec<f64>,
    domains: [DiscreteDomain; 1],
}

impl CompoundTarget for BenchChangepointTarget {
    fn continuous_dim(&self) -> usize {
        2
    }
    fn continuous_param_names(&self) -> Vec<String> {
        vec!["lambda_1".to_owned(), "lambda_2".to_owned()]
    }
    fn discrete_domains(&self) -> &[DiscreteDomain] {
        &self.domains
    }
    fn discrete_param_names(&self) -> Vec<String> {
        vec!["tau".to_owned()]
    }
    fn constrain_continuous(&self, x_unc: &[f64], out: &mut [f64]) -> SoResult<()> {
        out[0] = x_unc[0].exp();
        out[1] = x_unc[1].exp();
        Ok(())
    }
    fn logp_and_grad_continuous(
        &self,
        x_unc: &[f64],
        z: &[i64],
        grad_x: &mut [f64],
    ) -> SoResult<f64> {
        let tau = z[0] as usize;
        let (a1, a2) = (x_unc[0], x_unc[1]);
        let (l1, l2) = (a1.exp(), a2.exp());
        let sum1: f64 = self.y[..tau].iter().sum();
        let sum2: f64 = self.y[tau..].iter().sum();
        let n1 = tau as f64;
        let n2 = (self.y.len() - tau) as f64;
        grad_x[0] = -0.25 * a1 + (sum1 - n1 * l1);
        grad_x[1] = -0.25 * a2 + (sum2 - n2 * l2);
        Ok(-0.125 * (a1 * a1 + a2 * a2) + (sum1 * a1 - n1 * l1) + (sum2 * a2 - n2 * l2))
    }
    fn logp_discrete_conditional(
        &self,
        _j: usize,
        val: i64,
        x_unc: &[f64],
        _z: &[i64],
    ) -> SoResult<f64> {
        let tau = val as usize;
        let (a1, a2) = (x_unc[0], x_unc[1]);
        let (l1, l2) = (a1.exp(), a2.exp());
        let sum1: f64 = self.y[..tau].iter().sum();
        let sum2: f64 = self.y[tau..].iter().sum();
        let n1 = tau as f64;
        let n2 = (self.y.len() - tau) as f64;
        Ok((sum1 * a1 - n1 * l1) + (sum2 * a2 - n2 * l2))
    }
}

fn bench_compound_nuts_gibbs_changepoint(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let y = vec![
        2.0, 1.0, 3.0, 2.0, 2.0, 1.0, 2.0, 3.0, 1.0, 2.0, 8.0, 7.0, 9.0, 6.0, 8.0, 7.0, 8.0, 9.0,
        7.0, 6.0,
    ];
    let target = BenchChangepointTarget {
        domains: [DiscreteDomain::BoundedInt {
            low: 1,
            high: (y.len() as i64) - 1,
        }],
        y,
    };
    let disc_target = BenchDiscretePair {
        domains: [DiscreteDomain::Binary, DiscreteDomain::Binary],
    };
    let disc_cfg = DiscreteGibbsConfig {
        n_chains: 2,
        n_warmup: 50,
        n_draws: if cfg.quick { 150 } else { 300 },
        kernel: DiscreteKernelKind::MetropolizedGibbs,
        seed: 3201,
        ..DiscreteGibbsConfig::default()
    };
    let comp_cfg = CompoundNutsGibbsConfig {
        n_chains: if cfg.quick { 2 } else { 4 },
        n_warmup: if cfg.quick { 120 } else { 250 },
        n_draws: if cfg.quick { 150 } else { 300 },
        max_treedepth: 7,
        discrete_kernel: DiscreteKernelKind::MetropolizedGibbs,
        compute_log_lik: false,
        seed: 3202,
        ..CompoundNutsGibbsConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "compound_nuts_gibbs_changepoint",
        warmup,
        iters,
        || {
            let d_res = sample_discrete_gibbs(black_box(&disc_target), &disc_cfg)
                .map_err(|e| e.to_string())?;
            let c_res = sample_compound_nuts_gibbs(black_box(&target), &comp_cfg)
                .map_err(|e| e.to_string())?;
            let tau_mode = c_res.discrete_diagnostics[0].mode;
            let l1_draws = c_res
                .continuous
                .param_flat("lambda_1")
                .map_err(|e| e.to_string())?;
            let l1_mean = l1_draws.iter().sum::<f64>() / (l1_draws.len() as f64);
            let err = (l1_mean - 1.9).abs();
            if d_res.diagnostics[0].switch_rate <= 0.0
                || tau_mode != 10
                || !err.is_finite()
                || err > 0.5
            {
                return Err(format!(
                    "compound_nuts_gibbs_changepoint failed: tau_mode={tau_mode}, l1_mean={l1_mean:.3}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn make_bart_regression_data(n: usize, p: usize, seed: u64) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(n, p, |_, _| rng.next_f64());
    let f_true: Vec<f64> = (0..n)
        .map(|i| {
            let x0 = x[(i, 0)];
            let x1 = x[(i, 1)];
            let x2 = x[(i, 2)];
            10.0 * (PI * x0 * x1).sin() + 15.0 * (x2 - 0.5) * (x2 - 0.5) + 5.0 * x[(i, 3)]
        })
        .collect();
    let y: Vec<f64> = f_true.iter().map(|&f| f + rng.standard_normal()).collect();
    (x, y, f_true)
}

fn bench_bart_regression_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_trees, n_warmup, n_draws) = if cfg.quick {
        (140, 6, 30, 60, 60)
    } else {
        (300, 8, 50, 120, 120)
    };
    let (x_mat, y, f_true) = make_bart_regression_data(n, p, 3301);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let bart_cfg = BartConfig {
        kind: BartKind::Regression,
        n_trees,
        n_chains: 2,
        n_warmup,
        n_draws,
        numcut: 40,
        min_leaf_obs: 5,
        compute_log_lik: true,
        seed: 42,
        ..BartConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 2) } else { (1, 4) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "bart_regression_col_major",
        warmup,
        iters,
        || {
            let fit = BartModel::fit(black_box(x_col), black_box(&y), &bart_cfg)
                .map_err(|e| e.to_string())?;
            let mut prng = SoRng::seed(99);
            let pred = fit
                .predict(black_box(x_col), 0.05, &mut prng)
                .map_err(|e| e.to_string())?;
            let mean_only = fit
                .predict_mean(black_box(x_col))
                .map_err(|e| e.to_string())?;
            let draws = fit
                .predict_draws(black_box(x_col))
                .map_err(|e| e.to_string())?;
            let rmse = (pred
                .mean
                .iter()
                .zip(f_true.iter())
                .map(|(&p_i, &t_i)| (p_i - t_i) * (p_i - t_i))
                .sum::<f64>()
                / (n as f64))
                .sqrt();
            if !rmse.is_finite() || rmse > 3.0 || mean_only.len() != n || draws.ncols() != n {
                return Err(format!("bart_regression_col_major failed: rmse={rmse:.3}"));
            }
            Ok(Some(rmse))
        },
    )
}

fn bench_bart_regression_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_trees, n_warmup, n_draws) = if cfg.quick {
        (140, 6, 30, 60, 60)
    } else {
        (300, 8, 50, 120, 120)
    };
    let (x_mat, y, _) = make_bart_regression_data(n, p, 3301);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let bart_cfg = BartConfig {
        kind: BartKind::Regression,
        n_trees,
        n_chains: 2,
        n_warmup,
        n_draws,
        numcut: 40,
        min_leaf_obs: 5,
        compute_log_lik: true,
        seed: 42,
        ..BartConfig::default()
    };
    let ref_fit = BartModel::fit(x_mat.as_ref(), &y, &bart_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 2) } else { (1, 4) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "bart_regression_row_major",
        warmup,
        iters,
        || {
            let fit = BartModel::fit(black_box(x_row), black_box(&y), &bart_cfg)
                .map_err(|e| e.to_string())?;
            let max_diff = fit
                .f_hat_train
                .iter()
                .zip(ref_fit.f_hat_train.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !max_diff.is_finite() || max_diff > 1e-11 {
                return Err(format!(
                    "bart_regression_row_major layout parity failed: diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn make_bart_probit_data(n: usize, p: usize, seed: u64) -> (Mat<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(n, p, |_, _| 2.0 * rng.next_f64() - 1.0);
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta = 1.8 * x[(i, 0)] - 1.4 * x[(i, 1)] + 1.2 * x[(i, 0)] * x[(i, 1)];
            if rng.next_f64() < norm_cdf(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    (x, y)
}

fn bench_bart_probit_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_trees, n_warmup, n_draws) = if cfg.quick {
        (120, 4, 25, 50, 50)
    } else {
        (240, 6, 40, 100, 100)
    };
    let (x_mat, y) = make_bart_probit_data(n, p, 3302);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let bart_cfg = BartConfig {
        kind: BartKind::Probit,
        n_trees,
        n_chains: 2,
        n_warmup,
        n_draws,
        numcut: 35,
        min_leaf_obs: 5,
        compute_log_lik: true,
        seed: 77,
        ..BartConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 2) } else { (1, 4) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "bart_probit_col_major",
        warmup,
        iters,
        || {
            let fit = BartModel::fit(black_box(x_col), black_box(&y), &bart_cfg)
                .map_err(|e| e.to_string())?;
            let probs = fit
                .predict_mean(black_box(x_col))
                .map_err(|e| e.to_string())?;
            let acc = probs
                .iter()
                .zip(y.iter())
                .filter(|&(&pr, &yi)| ((pr >= 0.5) as u8 as f64 - yi).abs() < 1e-12)
                .count() as f64
                / (n as f64);
            if !acc.is_finite() || acc < 0.72 {
                return Err(format!("bart_probit_col_major accuracy too low: {acc:.3}"));
            }
            Ok(Some(1.0 - acc))
        },
    )
}

fn bench_bart_probit_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_trees, n_warmup, n_draws) = if cfg.quick {
        (120, 4, 25, 50, 50)
    } else {
        (240, 6, 40, 100, 100)
    };
    let (x_mat, y) = make_bart_probit_data(n, p, 3302);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let bart_cfg = BartConfig {
        kind: BartKind::Probit,
        n_trees,
        n_chains: 2,
        n_warmup,
        n_draws,
        numcut: 35,
        min_leaf_obs: 5,
        compute_log_lik: true,
        seed: 77,
        ..BartConfig::default()
    };
    let ref_fit = BartModel::fit(x_mat.as_ref(), &y, &bart_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 2) } else { (1, 4) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "bart_probit_row_major",
        warmup,
        iters,
        || {
            let fit = BartModel::fit(black_box(x_row), black_box(&y), &bart_cfg)
                .map_err(|e| e.to_string())?;
            let max_diff = fit
                .f_hat_train
                .iter()
                .zip(ref_fit.f_hat_train.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !max_diff.is_finite() || max_diff > 1e-11 {
                return Err(format!(
                    "bart_probit_row_major layout parity failed: diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 27] = [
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
        bench_gp_exact_matern52_n500,
        bench_gp_exact_matern52_n500_row_major,
        bench_gp_quasiseparable_matern52_n50k,
        bench_gp_quasiseparable_matern52_n50k_row_major,
        bench_gp_sparse_vfe_n10k_m100,
        bench_gp_sparse_vfe_n10k_m100_row_major,
        bench_hsgp_nuts_1d_n1k,
        bench_hsgp_nuts_1d_n1k_row_major,
        bench_hsgp_standalone_spectral_n500,
        bench_smc_abc_normal_p500,
        bench_compound_nuts_gibbs_changepoint,
        bench_bart_regression_col_major,
        bench_bart_regression_row_major,
        bench_bart_probit_col_major,
        bench_bart_probit_row_major,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
