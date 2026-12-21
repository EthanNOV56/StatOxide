use std::hint::black_box;

use so_bayes::{
    AdviConfig, AdviMode, BayesLinearConfig, CompiledBayesModel, LaplaceConfig, ModelBuilder,
    NutsConfig, PathfinderConfig, bayesian_linear_regression, fit_advi, fit_laplace,
    fit_pathfinder, hierarchical_normal_model, r_hat, sample_nuts,
};
use so_core::SoRng;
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

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 5] = [
        bench_nuts_linear_regression,
        bench_nuts_eight_schools_ncp,
        bench_advi_meanfield_logistic,
        bench_pathfinder_multipath_logistic,
        bench_laplace_exact_hessian,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
