//! Comprehensive Track 3 Slice 3D tests for `so-bayes::{smc_abc, compound}`:
//! - Del Moral–Doucet–Jasra (2012) adaptive SMC-ABC posterior convergence vs exact
//!   analytical Normal-Normal conjugate posterior (UniformIndicator, log-space Gaussian
//!   for M=1 & M>1, Epanechnikov, WeightedEuclidean MAD, Mahalanobis, non-resampling
//!   cache update, and `eps_target` stop-reason precedence)
//! - Standalone discrete Gibbs & cancellation-free Liu (1996) Metropolized Gibbs
//!   (verifying exact analytical Ising/categorical marginals, strict Peskun switch-rate
//!   dominance over standard Gibbs, and extreme log-conditional stability)
//! - Compound NUTS + discrete Gibbs on a Poisson changepoint model (verifying exact
//!   recovery of changepoint mode & continuous rates, `n_warmup == 0` guard, constant-
//!   category diagnostic guard, `pointwise_log_lik(x, z)`, and `discrete_indicator_estimate`)
//! - End-to-end `GraphBuilder::ode_rk45` embedded inside `ClosureLogDensity` + `sample_nuts`!

use std::sync::Arc;

use so_autodiff::{GraphBuilder, OdeConfig, OdeRhs, QuadScalar};
use so_bayes::{
    AbcDistance, AbcKernel, ClosureAbcTarget, ClosureLogDensity, CompoundNutsGibbsConfig,
    CompoundTarget, DiscreteDomain, DiscreteGibbsConfig, DiscreteGibbsTarget, DiscreteKernelKind,
    DiscreteScanOrder, NutsConfig, SmcAbcConfig, SmcAbcStopReason, r_hat,
    sample_compound_nuts_gibbs, sample_discrete_gibbs, sample_nuts, sample_smc_abc,
};
use so_core::{ConfigBuilder, SoResult, SoRng};

// =============================================================================
// 1. Del Moral-Doucet-Jasra (2012) Adaptive SMC-ABC Tests
// =============================================================================

#[test]
fn smc_abc_normal_normal_converges_to_exact_conjugate_posterior() {
    // Prior: theta ~ N(0, tau^2 = 4.0)
    // Simulator summary: s | theta ~ N(theta, sigma_s^2 = 0.25)
    // Observed summary: s_obs = 2.0
    // Exact ABC posterior with Gaussian kernel of bandwidth eps:
    //   theta | s_obs ~ N(post_mean, post_var)
    //   where lik_var = sigma_s^2 + eps^2
    let tau2 = 4.0_f64;
    let tau = tau2.sqrt();
    let sigma_s = 0.5_f64;
    let s_obs = 2.0_f64;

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
    .expect("abc target")
    .with_names(vec!["theta".to_owned()])
    .expect("names");

    // Test log-space Gaussian kernel with M = 3 replicates + non-resampling threshold (0.3)
    // to exercise BOTH #184 #3 log-space M>1 and non-resampling log_k_prev telescoping!
    let eps_target = 0.25;
    let cfg = SmcAbcConfig::builder()
        .with_n_chains(2)
        .with_n_particles(400)
        .with_n_replicates(3)
        .with_ess_reduction_factor(0.7)
        .with_resample_threshold(0.35)
        .with_eps_target(eps_target)
        .with_n_rejuvenation_steps(5)
        .with_kernel(AbcKernel::Gaussian)
        .with_distance(AbcDistance::Euclidean)
        .with_seed(123)
        .build()
        .expect("valid SmcAbcConfig");

    let res = sample_smc_abc(&target, &cfg).expect("sample_smc_abc Gaussian");
    assert_eq!(res.stop_reason[0], SmcAbcStopReason::ReachedTargetTolerance);
    assert_eq!(res.stop_reason[1], SmcAbcStopReason::ReachedTargetTolerance);

    // Exact posterior with Gaussian kernel at eps_target:
    // effective observation variance = sigma_s^2 + eps_target^2 = 0.25 + 0.0625 = 0.3125
    let eff_var = sigma_s * sigma_s + eps_target * eps_target;
    let post_var = 1.0 / (1.0 / tau2 + 1.0 / eff_var);
    let post_mean = post_var * (s_obs / eff_var);

    let draws = res.draws.param_flat("theta").expect("theta draws");
    let n = draws.len() as f64;
    let mean = draws.iter().sum::<f64>() / n;
    let var = draws.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);

    assert!(
        (mean - post_mean).abs() < 0.12,
        "SMC-ABC Gaussian mean={mean:.4}, expected={post_mean:.4}"
    );
    assert!(
        (var - post_var).abs() < 0.12,
        "SMC-ABC Gaussian var={var:.4}, expected={post_var:.4}"
    );

    // Bit-exact reproducibility check
    let res2 = sample_smc_abc(&target, &cfg).expect("repeat smc_abc");
    assert_eq!(
        res.draws.param_flat("theta").expect("d1"),
        res2.draws.param_flat("theta").expect("d2")
    );
}

#[test]
fn smc_abc_uniform_epanechnikov_weighted_and_mahalanobis_distances() {
    // 2D simulator with very different summary scales (1.0 vs 100.0)
    let target = ClosureAbcTarget::new(
        2,
        vec![1.5, -200.0],
        |rng: &mut SoRng| {
            Ok(vec![
                2.0 * rng.standard_normal(),
                2.0 * rng.standard_normal(),
            ])
        },
        |z: &[f64]| Ok(-0.125 * (z[0] * z[0] + z[1] * z[1])),
        |z: &[f64], rng: &mut SoRng, out: &mut [f64]| {
            out[0] = z[0] + 0.25 * rng.standard_normal();
            out[1] = 100.0 * z[1] + 25.0 * rng.standard_normal();
            Ok(())
        },
    )
    .expect("2d abc target");

    let cfg_w = SmcAbcConfig {
        n_chains: 1,
        n_particles: 250,
        n_replicates: 1,
        eps_target: 0.25,
        n_rejuvenation_steps: 4,
        distance: AbcDistance::WeightedEuclidean {
            scales: None,
            use_mad: true,
        },
        kernel: AbcKernel::UniformIndicator,
        seed: 77,
        ..SmcAbcConfig::default()
    };
    let res_w = sample_smc_abc(&target, &cfg_w).expect("weighted MAD uniform smc_abc");
    let m0 = res_w.draws.param_flat("theta[0]").expect("t0");
    let m1 = res_w.draws.param_flat("theta[1]").expect("t1");
    let mean0 = m0.iter().sum::<f64>() / (m0.len() as f64);
    let mean1 = m1.iter().sum::<f64>() / (m1.len() as f64);
    assert!((mean0 - 1.5).abs() < 0.25, "weighted mean0={mean0}");
    assert!((mean1 - (-2.0)).abs() < 0.25, "weighted mean1={mean1}");

    let cfg_m = SmcAbcConfig {
        n_chains: 1,
        n_particles: 250,
        n_replicates: 2,
        eps_target: 0.35,
        n_rejuvenation_steps: 4,
        distance: AbcDistance::Mahalanobis { cov: None },
        kernel: AbcKernel::Epanechnikov,
        seed: 88,
        ..SmcAbcConfig::default()
    };
    let res_m = sample_smc_abc(&target, &cfg_m).expect("mahalanobis epanechnikov smc_abc");
    let m0_m = res_m.draws.param_flat("theta[0]").expect("t0");
    let m1_m = res_m.draws.param_flat("theta[1]").expect("t1");
    let mean0_m = m0_m.iter().sum::<f64>() / (m0_m.len() as f64);
    let mean1_m = m1_m.iter().sum::<f64>() / (m1_m.len() as f64);
    assert!((mean0_m - 1.5).abs() < 0.3, "mahalanobis mean0={mean0_m}");
    assert!(
        (mean1_m - (-2.0)).abs() < 0.3,
        "mahalanobis mean1={mean1_m}"
    );
}

// =============================================================================
// 2. Standalone Discrete Gibbs & Liu (1996) Metropolized Gibbs Tests
// =============================================================================

/// Exact 2-variable coupled discrete distribution on {0,1} x {-1, 0, 1}.
struct CoupledDiscreteTarget {
    domains: [DiscreteDomain; 2],
    log_weights: [[f64; 3]; 2],
}

impl DiscreteGibbsTarget for CoupledDiscreteTarget {
    fn domains(&self) -> &[DiscreteDomain] {
        &self.domains
    }

    fn param_names(&self) -> Vec<String> {
        vec!["b".to_owned(), "k".to_owned()]
    }

    fn logp_conditional(&self, coord: usize, candidate_val: i64, state: &[i64]) -> SoResult<f64> {
        let (b, k) = if coord == 0 {
            (candidate_val as usize, (state[1] + 1) as usize)
        } else {
            (state[0] as usize, (candidate_val + 1) as usize)
        };
        Ok(self.log_weights[b][k])
    }
}

#[test]
fn discrete_gibbs_exact_marginals_and_metropolized_peskun_dominance() {
    let target = CoupledDiscreteTarget {
        domains: [
            DiscreteDomain::Binary,
            DiscreteDomain::BoundedInt { low: -1, high: 1 },
        ],
        log_weights: [[0.0, 0.7, -0.4], [0.5, 1.2, 0.9]],
    };

    // Exact marginal probabilities
    let mut z = 0.0;
    let mut exact_b = [0.0; 2];
    let mut exact_k = [0.0; 3];
    for b in 0..2 {
        for k in 0..3 {
            let w = target.log_weights[b][k].exp();
            z += w;
            exact_b[b] += w;
            exact_k[k] += w;
        }
    }
    for p in &mut exact_b {
        *p /= z;
    }
    for p in &mut exact_k {
        *p /= z;
    }

    let cfg_std = DiscreteGibbsConfig::builder()
        .with_n_chains(4)
        .with_n_warmup(200)
        .with_n_draws(2000)
        .with_kernel(DiscreteKernelKind::StandardGibbs)
        .with_scan_order(DiscreteScanOrder::Systematic)
        .with_seed(11)
        .build()
        .expect("std cfg");
    let cfg_mg = DiscreteGibbsConfig::builder()
        .with_n_chains(4)
        .with_n_warmup(200)
        .with_n_draws(2000)
        .with_kernel(DiscreteKernelKind::MetropolizedGibbs)
        .with_scan_order(DiscreteScanOrder::RandomPermutation)
        .with_seed(11)
        .build()
        .expect("mg cfg");

    let res_std = sample_discrete_gibbs(&target, &cfg_std).expect("standard gibbs");
    let res_mg = sample_discrete_gibbs(&target, &cfg_mg).expect("metropolized gibbs");

    for (m, &ep) in exact_b.iter().enumerate() {
        assert!(
            (res_std.diagnostics[0].marginal_probs[m] - ep).abs() < 0.03,
            "StandardGibbs b={m}: got {}, expected {ep}",
            res_std.diagnostics[0].marginal_probs[m]
        );
        assert!(
            (res_mg.diagnostics[0].marginal_probs[m] - ep).abs() < 0.025,
            "MetropolizedGibbs b={m}: got {}, expected {ep}",
            res_mg.diagnostics[0].marginal_probs[m]
        );
    }
    for (m, &ep) in exact_k.iter().enumerate() {
        assert!(
            (res_mg.diagnostics[1].marginal_probs[m] - ep).abs() < 0.025,
            "MetropolizedGibbs k={m}: got {}, expected {ep}",
            res_mg.diagnostics[1].marginal_probs[m]
        );
    }

    // Liu (1996) Peskun dominance: MetropolizedGibbs achieves strictly higher switch rate!
    assert!(
        res_mg.diagnostics[0].switch_rate > res_std.diagnostics[0].switch_rate,
        "MetropolizedGibbs switch_rate ({:.4}) should exceed StandardGibbs ({:.4})",
        res_mg.diagnostics[0].switch_rate,
        res_std.diagnostics[0].switch_rate
    );
    assert!(
        res_mg.diagnostics[0].max_indicator_r_hat.unwrap_or(2.0) < 1.05,
        "indicator R-hat must indicate convergence"
    );
}

#[test]
fn metropolized_gibbs_is_cancellation_free_under_extreme_log_odds() {
    // State 0 has log-weight 0.0, state 1 has log-weight -50.0 (1 - p(0) ~ 2e-22 -> 0.0 in f64!)
    // Naive `1.0 - p[0]` would divide by 0.0 and return NaN!
    struct ExtremeTarget {
        domains: [DiscreteDomain; 1],
    }
    impl DiscreteGibbsTarget for ExtremeTarget {
        fn domains(&self) -> &[DiscreteDomain] {
            &self.domains
        }
        fn logp_conditional(&self, _c: usize, val: i64, _s: &[i64]) -> SoResult<f64> {
            Ok(if val == 0 { 0.0 } else { -50.0 })
        }
    }

    let target = ExtremeTarget {
        domains: [DiscreteDomain::Binary],
    };
    let cfg = DiscreteGibbsConfig {
        n_chains: 2,
        n_warmup: 20,
        n_draws: 100,
        init: Some(vec![0]),
        kernel: DiscreteKernelKind::MetropolizedGibbs,
        seed: 99,
        ..DiscreteGibbsConfig::default()
    };
    let res = sample_discrete_gibbs(&target, &cfg).expect("extreme log-odds must not NaN");
    assert_eq!(res.diagnostics[0].mode, 0);
    // Constant 100%-mass category must cleanly yield None rather than erroring!
    assert_eq!(res.diagnostics[0].max_indicator_r_hat, None);
    assert_eq!(res.diagnostics[0].min_indicator_ess, None);
}

// =============================================================================
// 3. Compound NUTS + Discrete Gibbs Changepoint Posterior Tests
// =============================================================================

/// Poisson changepoint model:
///   y_t ~ Poisson(lambda_1) for t < tau,
///   y_t ~ Poisson(lambda_2) for t >= tau,
///   log_lambda_1, log_lambda_2 ~ N(0, 2^2),
///   tau ~ DiscreteUniform({1, ..., T - 1}).
struct PoissonChangepointTarget {
    y: Vec<f64>,
    domains: [DiscreteDomain; 1],
}

impl PoissonChangepointTarget {
    fn new(y: Vec<f64>) -> Self {
        let high = (y.len() as i64) - 1;
        Self {
            y,
            domains: [DiscreteDomain::BoundedInt { low: 1, high }],
        }
    }
}

impl CompoundTarget for PoissonChangepointTarget {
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
        let a1 = x_unc[0];
        let a2 = x_unc[1];
        let l1 = a1.exp();
        let l2 = a2.exp();

        let sum1: f64 = self.y[..tau].iter().sum();
        let sum2: f64 = self.y[tau..].iter().sum();
        let n1 = tau as f64;
        let n2 = (self.y.len() - tau) as f64;

        // N(0, 4) prior on unconstrained log-rates
        let lp_prior = -0.125 * (a1 * a1 + a2 * a2);
        let lp_lik = (sum1 * a1 - n1 * l1) + (sum2 * a2 - n2 * l2);

        grad_x[0] = -0.25 * a1 + (sum1 - n1 * l1);
        grad_x[1] = -0.25 * a2 + (sum2 - n2 * l2);
        Ok(lp_prior + lp_lik)
    }

    fn logp_discrete_conditional(
        &self,
        _j: usize,
        val: i64,
        x_unc: &[f64],
        _z: &[i64],
    ) -> SoResult<f64> {
        let tau = val as usize;
        let a1 = x_unc[0];
        let a2 = x_unc[1];
        let l1 = a1.exp();
        let l2 = a2.exp();
        let sum1: f64 = self.y[..tau].iter().sum();
        let sum2: f64 = self.y[tau..].iter().sum();
        let n1 = tau as f64;
        let n2 = (self.y.len() - tau) as f64;
        Ok((sum1 * a1 - n1 * l1) + (sum2 * a2 - n2 * l2))
    }

    fn pointwise_log_lik(
        &self,
        x_unc_draws: &[Vec<Vec<f64>>],
        z_draws: &[Vec<Vec<i64>>],
    ) -> SoResult<Option<Vec<Vec<Vec<f64>>>>> {
        let mut out = Vec::with_capacity(x_unc_draws.len());
        for (xc, zc) in x_unc_draws.iter().zip(z_draws.iter()) {
            let mut ch_ll = Vec::with_capacity(xc.len());
            for (x, z) in xc.iter().zip(zc.iter()) {
                let tau = z[0] as usize;
                let (a1, a2) = (x[0], x[1]);
                let (l1, l2) = (a1.exp(), a2.exp());
                let mut obs_ll = Vec::with_capacity(self.y.len());
                for (t, &yt) in self.y.iter().enumerate() {
                    let ll = if t < tau { yt * a1 - l1 } else { yt * a2 - l2 };
                    obs_ll.push(ll);
                }
                ch_ll.push(obs_ll);
            }
            out.push(ch_ll);
        }
        Ok(Some(out))
    }
}

#[test]
fn compound_nuts_gibbs_recovers_changepoint_rates_and_handles_n_warmup_zero() {
    // True changepoint at tau = 10: pre-rate ~ 2.0, post-rate ~ 7.5
    let y = vec![
        2.0, 1.0, 3.0, 2.0, 2.0, 1.0, 2.0, 3.0, 1.0, 2.0, 8.0, 7.0, 9.0, 6.0, 8.0, 7.0, 8.0, 9.0,
        7.0, 6.0,
    ];
    let target = PoissonChangepointTarget::new(y);

    let cfg = CompoundNutsGibbsConfig::builder()
        .with_n_chains(2)
        .with_n_warmup(250)
        .with_n_draws(300)
        .with_discrete_kernel(DiscreteKernelKind::MetropolizedGibbs)
        .with_seed(42)
        .build()
        .expect("compound cfg");

    let res = sample_compound_nuts_gibbs(&target, &cfg).expect("compound sampling");
    assert_eq!(res.discrete_diagnostics[0].mode, 10);
    assert!(
        res.discrete_diagnostics[0].marginal_probs[9] > 0.70,
        "posterior mass at true changepoint tau=10 should dominate, got {:.3}",
        res.discrete_diagnostics[0].marginal_probs[9]
    );

    let l1_draws = res.continuous.param_flat("lambda_1").expect("lambda_1");
    let l2_draws = res.continuous.param_flat("lambda_2").expect("lambda_2");
    let l1_mean = l1_draws.iter().sum::<f64>() / (l1_draws.len() as f64);
    let l2_mean = l2_draws.iter().sum::<f64>() / (l2_draws.len() as f64);
    assert!((l1_mean - 1.9).abs() < 0.4, "l1_mean={l1_mean:.3}");
    assert!((l2_mean - 7.5).abs() < 0.6, "l2_mean={l2_mean:.3}");

    // Verify pointwise_log_lik received both (x_unc, z) and populated InferenceData
    let ll = res
        .continuous
        .log_likelihood
        .as_ref()
        .expect("pointwise log_lik");
    assert_eq!(ll.len(), 2);
    assert_eq!(ll[0].len(), 300);
    assert_eq!(ll[0][0].len(), 20);

    // Verify discrete_indicator_estimate shares nominal PosteriorDrawPlan with continuous params!
    let ind_tau10 = res
        .discrete_indicator_estimate("tau", 10)
        .expect("indicator estimate");
    let l1_est = res
        .continuous
        .posterior_estimate("lambda_1")
        .expect("l1 estimate");
    let prod = ind_tau10
        .try_mul(&l1_est)
        .expect("shared plan allows cross-domain algebra");
    assert!(prod.mean().is_finite());

    // Explicit n_warmup == 0 guard (#184 #4)
    let cfg_zero_warmup = CompoundNutsGibbsConfig {
        n_chains: 1,
        n_warmup: 0,
        n_draws: 20,
        init_continuous: Some(vec![2.0_f64.ln(), 7.5_f64.ln()]),
        init_discrete: Some(vec![10]),
        compute_log_lik: false,
        seed: 7,
        ..CompoundNutsGibbsConfig::default()
    };
    let res0 = sample_compound_nuts_gibbs(&target, &cfg_zero_warmup).expect("n_warmup == 0 guard");
    assert_eq!(res0.continuous.n_draws, 20);
}

// =============================================================================
// 4. End-to-End Differentiable ODE Embedded inside NUTS (`GraphBuilder::ode_rk45`)
// =============================================================================

struct DecayOde;

impl OdeRhs for DecayOde {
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

#[test]
fn ode_rk45_embedded_in_graph_builder_samples_cleanly_with_nuts() {
    // True k = 0.65, y0 = 10.0, observations with sigma = 0.25
    let k_true = 0.65_f64;
    let t_obs = [0.5, 1.0, 2.0, 3.0, 4.0];
    let y_data: Vec<f64> = t_obs.iter().map(|&t| 10.0 * (-k_true * t).exp()).collect();
    let sigma = 0.25_f64;

    let mut gb = GraphBuilder::new();
    let log_k = gb.param("log_k");
    let k = gb.exp(log_k);
    let y0 = gb.constant(10.0);
    let states = gb
        .ode_rk45(
            Arc::new(DecayOde),
            0.0,
            &[y0],
            &[k],
            &t_obs,
            OdeConfig::default(),
        )
        .expect("graph ode");

    let mut terms = Vec::new();
    let inv_2s2 = gb.constant(-0.5 / (sigma * sigma));
    for (m, &ym) in y_data.iter().enumerate() {
        let c_y = gb.constant(ym);
        let diff = gb.sub(states[m][0], c_y);
        let sq = gb.square(diff);
        terms.push(gb.mul(inv_2s2, sq));
    }
    // Weak N(0, 1) prior on log_k
    let neg_half = gb.constant(-0.5);
    let lk_sq = gb.square(log_k);
    terms.push(gb.mul(neg_half, lk_sq));
    let logp = gb.sum(&terms);
    let graph = Arc::new(gb.compile(logp).expect("compile ode logp"));

    let g_clone = Arc::clone(&graph);
    let target = ClosureLogDensity::new(1, move |z: &[f64], grad: &mut [f64]| {
        let mut ws = g_clone.new_workspace();
        let (val, g) = g_clone.eval_value_and_grad(z, &mut ws)?;
        grad.copy_from_slice(g);
        Ok(val)
    })
    .expect("closure target")
    .with_names(vec!["log_k".to_owned()])
    .expect("names");

    let nuts_cfg = NutsConfig {
        n_chains: 2,
        n_warmup: 120,
        n_draws: 150,
        max_treedepth: 7,
        compute_log_lik: false,
        seed: 55,
        ..NutsConfig::default()
    };
    let idata = sample_nuts(&target, &nuts_cfg).expect("NUTS on ODE posterior");
    let lk_chains = idata.param_chains("log_k").expect("log_k chains");
    let rh = r_hat(&lk_chains).expect("r_hat");
    let lk_flat = idata.param_flat("log_k").expect("log_k flat");
    let k_hat = (lk_flat.iter().sum::<f64>() / (lk_flat.len() as f64)).exp();
    assert!(rh < 1.1, "ODE NUTS R-hat={rh:.3}");
    assert!(
        (k_hat - k_true).abs() < 0.05,
        "ODE NUTS recovered k={k_hat:.4}, expected {k_true}"
    );
}
