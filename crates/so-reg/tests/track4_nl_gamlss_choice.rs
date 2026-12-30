//! Integration tests for Track 4 Slice 4A (`so-reg`):
//! - `NlsModel` & `NlmeModel` (`so_reg::nls`)
//! - `GamlssModel` (`so_reg::gamlss`)
//! - `NestedLogitModel` & `MixedLogitModel` (`so_reg::discrete_ext`)

use so_autodiff::Dual;
use so_core::{ConfigBuilder, Predictable, SoResult, SoRng, VcovKind};
use so_infer::{InferenceVcov, Sample};
use so_linalg::Mat;
use so_optim::Bounds;
use so_reg::discrete_ext::{
    MixedLogitConfig, MixedLogitModel, NestedLogitConfig, NestedLogitModel, PriceParam,
    RandomCoefDist,
};
use so_reg::gam::{GamSmoothingMethod, SmoothBasis, SmoothTerm};
use so_reg::gamlss::{
    GamlssAlgorithm, GamlssConfig, GamlssFamily, GamlssModel, GamlssParamDesign, GamlssParamSpec,
};
use so_reg::mixed::{LmmConfig, LmmModel, RandomCovStructure};
use so_reg::nls::{
    AdNlmeFunction, AdNlsFunction, NlmeConfig, NlmeMethod, NlmeModel, NlsConfig, NlsModel,
};

// ============================================================================
// 1. NlsModel Tests
// ============================================================================

#[test]
fn nls_michaelis_menten_ad_profile_ci_vcov_and_autoinfer() -> SoResult<()> {
    let mut rng = SoRng::seed(4001);
    let n = 120usize;
    let true_vmax = 12.5_f64;
    let true_km = 3.2_f64;
    let x = Mat::from_fn(n, 1, |i, _| 0.2 + 20.0 * (i as f64) / ((n - 1) as f64));
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let xi = x[(i, 0)];
            true_vmax * xi / (true_km + xi) + 0.25 * rng.standard_normal()
        })
        .collect();

    let func = AdNlsFunction::new(|xi: &[f64], th: &[Dual]| {
        let s = Dual::constant(xi[0]);
        (th[0] * s) / (th[1] + s)
    });

    let cfg = NlsConfig::builder()
        .with_conv_tol(1e-9)
        .with_vcov(VcovKind::Homoskedastic)
        .build()?;
    let names = vec!["Vmax".to_owned(), "Km".to_owned()];
    let fit = NlsModel::fit(x.as_ref(), &y, &func, &[8.0, 1.5], &cfg, Some(&names))?;

    assert!(fit.converged);
    assert!(fit.relative_offset < 1e-8);
    assert!((fit.params[0] - true_vmax).abs() < 0.3);
    assert!((fit.params[1] - true_km).abs() < 0.35);
    assert!(fit.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));

    // Exact Bates-Watts profile-t confidence intervals
    let prof = fit.profile_confint(x.as_ref(), &y, &func, 0.05)?;
    assert_eq!(prof.len(), 2);
    for (j, ci) in prof.iter().enumerate() {
        assert!(!ci.unbounded_lower && !ci.unbounded_upper);
        assert!(ci.lower < fit.params[j] && fit.params[j] < ci.upper);
    }
    assert!(prof[0].lower < true_vmax && true_vmax < prof[0].upper);
    assert!(prof[1].lower < true_km && true_km < prof[1].upper);

    // Delta-method predictions and Predictable trait
    let x_new = Mat::from_fn(4, 1, |i, _| 1.0 + 4.0 * (i as f64));
    let pred = fit.predict_with_se(x_new.as_ref(), &func, None, 0.05)?;
    for i in 0..4 {
        assert!(pred.se_mean[i] > 0.0 && pred.se_pred[i] > pred.se_mean[i]);
        assert!(pred.mean_ci[i].contains(pred.mean[i]));
        assert!(pred.pred_ci[i].width() > pred.mean_ci[i].width());
    }
    let fit_with_fn =
        NlsModel::fit_with_predictor(x.as_ref(), &y, func, &[8.0, 1.5], &cfg, Some(&names))?;
    let preds_trait = fit_with_fn.predict(&x_new.as_ref())?;
    for i in 0..4 {
        assert!((preds_trait[i] - pred.mean[i]).abs() < 1e-12);
    }

    // HC0 VCOV parity with AutoInfer 2.0 to_estimate_vec
    let cfg_hc0 = NlsConfig::builder().with_vcov(VcovKind::HC0).build()?;
    let fit_hc0 = NlsModel::fit(x.as_ref(), &y, &func, &[8.0, 1.5], &cfg_hc0, Some(&names))?;
    let ids: Vec<i64> = (0..n as i64).collect();
    let sample = Sample::new(&ids, None)?;
    let est_vec = fit_hc0.to_estimate_vec(&sample)?;
    assert_eq!(est_vec.len(), 2);
    let joint_vcov = est_vec.vcov(InferenceVcov::Hc0)?;
    for r in 0..2 {
        for c in 0..2 {
            let diff = (joint_vcov[(r, c)] - fit_hc0.vcov[(r, c)]).abs();
            assert!(diff < 1e-10, "HC0 vs to_estimate_vec diff={diff:.3e}");
        }
    }

    // Box-constrained NLS
    let bounds = Bounds::new(vec![(Some(0.1), Some(10.0)), (Some(0.1), Some(20.0))])?;
    let cfg_bnd = NlsConfig::builder().with_bounds(bounds).build()?;
    let fit_bnd = NlsModel::fit(x.as_ref(), &y, &func, &[5.0, 2.0], &cfg_bnd, Some(&names))?;
    assert!(fit_bnd.params[0] <= 10.0 + 1e-9);
    Ok(())
}

// ============================================================================
// 2. NlmeModel Tests (Lindstrom-Bates & Gauss-Newton Laplace)
// ============================================================================

#[test]
fn nlme_lindstrom_bates_and_laplace_recovery_and_linear_parity() -> SoResult<()> {
    // 1. Nonlinear exponential asymptotic model: y = (beta0 + b_g) * (1 - exp(-beta1 * t)) + eps
    let mut rng = SoRng::seed(4002);
    let n_groups = 16usize;
    let m_per = 8usize;
    let n = n_groups * m_per;
    let true_b0 = 10.0_f64;
    let true_b1 = 0.65_f64;
    let true_sd_b = 1.4_f64;

    let mut x = Mat::<f64>::zeros(n, 1);
    let mut y = Vec::with_capacity(n);
    let mut groups = Vec::with_capacity(n);
    for g in 0..n_groups {
        let b_g = true_sd_b * rng.standard_normal();
        for j in 0..m_per {
            let row = g * m_per + j;
            let t = 0.5 + 0.7 * (j as f64);
            x[(row, 0)] = t;
            groups.push(g);
            let mu = (true_b0 + b_g) * (1.0 - (-true_b1 * t).exp());
            y.push(mu + 0.35 * rng.standard_normal());
        }
    }

    let func = AdNlmeFunction::new(|xi: &[f64], beta: &[Dual], b: &[Dual]| {
        let t = Dual::constant(xi[0]);
        (beta[0] + b[0]) * (Dual::constant(1.0) - (-beta[1] * t).exp())
    });

    let cfg_lb = NlmeConfig::builder()
        .with_method(NlmeMethod::LindstromBates)
        .with_reml(true)
        .with_cov_structure(RandomCovStructure::Unstructured)
        .build()?;
    let fit_lb = NlmeModel::fit(
        x.as_ref(),
        &y,
        &groups,
        &func,
        &[8.0, 0.4],
        1,
        &cfg_lb,
        None,
    )?;
    assert!((fit_lb.beta[0] - true_b0).abs() < 1.2);
    assert!((fit_lb.beta[1] - true_b1).abs() < 0.12);
    assert!(fit_lb.random_cov[(0, 0)] > 0.3);
    assert!(fit_lb.sigma2 > 0.0 && fit_lb.sigma2 < 0.6);

    let pred_cond = fit_lb.predict_conditional(x.as_ref(), &groups, &func)?;
    let pred_fix = fit_lb.predict_fixed(x.as_ref(), &func)?;
    assert_eq!(pred_cond.len(), n);
    assert_eq!(pred_fix.len(), n);

    let ids: Vec<i64> = (0..n as i64).collect();
    let sample = Sample::new(&ids, None)?;
    let est = fit_lb.to_estimate_vec(&sample)?;
    assert_eq!(est.len(), 2);

    // 2. On a purely linear mixed model, NlmeMethod::Laplace deviance MUST match LmmModel ML deviance!
    let x_lin = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x[(i, 0)] });
    let z_lin = Mat::from_fn(n, 1, |_, _| 1.0);
    let mut y_lin = Vec::with_capacity(n);
    for g in 0..n_groups {
        let b_g = 0.9 * rng.standard_normal();
        for j in 0..m_per {
            let row = g * m_per + j;
            y_lin.push(2.0 + 1.5 * x[(row, 0)] + b_g + 0.5 * rng.standard_normal());
        }
    }
    let lmm_ml = LmmModel::fit(
        x_lin.as_ref(),
        &y_lin,
        z_lin.as_ref(),
        &groups,
        &LmmConfig::builder().with_reml(false).build()?,
        None,
    )?;
    let lin_func = AdNlmeFunction::new(|xi: &[f64], beta: &[Dual], b: &[Dual]| {
        beta[0] + beta[1] * xi[0] + b[0]
    });
    let cfg_lap = NlmeConfig::builder()
        .with_method(NlmeMethod::Laplace)
        .with_reml(false)
        .build()?;
    let nlme_lap = NlmeModel::fit(
        x.as_ref(),
        &y_lin,
        &groups,
        &lin_func,
        &[1.0, 1.0],
        1,
        &cfg_lap,
        None,
    )?;
    assert!(
        (nlme_lap.deviance - lmm_ml.deviance).abs() < 1e-3,
        "Laplace deviance {} vs LmmModel ML deviance {}",
        nlme_lap.deviance,
        lmm_ml.deviance
    );
    Ok(())
}

// ============================================================================
// 3. GamlssModel Tests (All 6 Families, RS & CG, Smooths, RQ Residuals)
// ============================================================================

#[test]
fn gamlss_heteroskedastic_normal_smooth_and_cg_vs_rs() -> SoResult<()> {
    let mut rng = SoRng::seed(4003);
    let n = 220usize;
    let x = Mat::from_fn(n, 1, |i, _| -2.0 + 4.0 * (i as f64) / ((n - 1) as f64));
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let xi = x[(i, 0)];
            let mu = 1.5 + 0.8 * (1.2 * xi).sin();
            let sigma = (-0.5 + 0.35 * xi).exp();
            mu + sigma * rng.standard_normal()
        })
        .collect();

    let mu_spec = GamlssParamSpec::default()
        .with_smooths(vec![SmoothTerm::new(
            "ps(x)",
            SmoothBasis::p_spline(10, 3, 2),
            vec![0],
        )])
        .with_smoothing_method(GamSmoothingMethod::Reml);
    let sigma_spec = GamlssParamSpec::default();
    let cfg = GamlssConfig::builder(GamlssFamily::Normal)
        .with_algorithm(GamlssAlgorithm::Rs)
        .with_param_specs(vec![mu_spec, sigma_spec])
        .build()?;

    let designs = [
        GamlssParamDesign::smooth(x.as_ref()),
        GamlssParamDesign::parametric(x.as_ref()),
    ];
    let fit = GamlssModel::fit(&y, &designs, &cfg)?;
    assert!(fit.converged);
    // Recover log-sigma slope ~ 0.35
    let slope_sigma = fit.params[1].coefficients[1];
    assert!(
        (slope_sigma - 0.35).abs() < 0.15,
        "sigma slope={slope_sigma}"
    );
    assert!(fit.edf_total > 4.0);
    assert!((fit.gaic(2.0) - fit.aic).abs() < 1e-12);

    // Randomized quantile residuals should be approximately N(0, 1)
    let rq = fit.rq_residuals(&y, None)?;
    let rq_mean: f64 = rq.iter().sum::<f64>() / (n as f64);
    let rq_var: f64 = rq
        .iter()
        .map(|&r| (r - rq_mean) * (r - rq_mean))
        .sum::<f64>()
        / (n as f64);
    assert!(rq_mean.abs() < 0.25);
    assert!((rq_var.sqrt() - 1.0).abs() < 0.25);

    // Prediction via predict_params & Predictable
    let pred = fit.predict_params(&designs)?;
    assert_eq!(pred.mu.len(), n);
    assert_eq!(pred.sigma.len(), n);
    let mu_pred = fit.predict(&x.as_ref())?;
    assert_eq!(mu_pred.len(), n);
    Ok(())
}

#[test]
fn gamlss_all_other_families_and_cg_algorithm() -> SoResult<()> {
    let mut rng = SoRng::seed(4004);
    let n = 180usize;
    let x = Mat::from_fn(n, 1, |i, _| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64));

    // 1. LogNormal
    let y_ln: Vec<f64> = (0..n)
        .map(|i| (0.5 + 0.6 * x[(i, 0)] + 0.3 * rng.standard_normal()).exp())
        .collect();
    let fit_ln = GamlssModel::fit(
        &y_ln,
        &[
            GamlssParamDesign::parametric(x.as_ref()),
            GamlssParamDesign::intercept_only(),
        ],
        &GamlssConfig::builder(GamlssFamily::LogNormal).build()?,
    )?;
    assert!(fit_ln.converged);
    assert!((fit_ln.params[0].coefficients[1] - 0.6).abs() < 0.15);

    // 2. Gamma
    let y_ga: Vec<f64> = (0..n)
        .map(|i| {
            let mu = (0.7 + 0.5 * x[(i, 0)]).exp();
            // Sum of 4 unit exponentials / 4 has mean 1, CV = 0.5
            let g4 = rng.standard_exponential()
                + rng.standard_exponential()
                + rng.standard_exponential()
                + rng.standard_exponential();
            mu * (g4 / 4.0)
        })
        .collect();
    let fit_ga = GamlssModel::fit(
        &y_ga,
        &[
            GamlssParamDesign::parametric(x.as_ref()),
            GamlssParamDesign::intercept_only(),
        ],
        &GamlssConfig::builder(GamlssFamily::Gamma).build()?,
    )?;
    assert!(fit_ga.converged);
    assert!((fit_ga.params[0].coefficients[1] - 0.5).abs() < 0.2);

    // 3. Beta (testing RS and CG with non-zero cross-derivative f_{mu, sigma}!)
    let y_be: Vec<f64> = (0..n)
        .map(|i| {
            let mu = 1.0 / (1.0 + (-(0.2 + 0.8 * x[(i, 0)])).exp());
            let phi = 12.0;
            // Approximate Beta draw via Gamma ratio using integer-sum exponentials
            let a = (mu * phi).round().max(1.0) as usize;
            let b = ((1.0 - mu) * phi).round().max(1.0) as usize;
            let ga: f64 = (0..a).map(|_| rng.standard_exponential()).sum();
            let gb: f64 = (0..b).map(|_| rng.standard_exponential()).sum();
            (ga / (ga + gb)).clamp(1e-5, 1.0 - 1e-5)
        })
        .collect();
    let be_des = [
        GamlssParamDesign::parametric(x.as_ref()),
        GamlssParamDesign::intercept_only(),
    ];
    let fit_be_rs = GamlssModel::fit(
        &y_be,
        &be_des,
        &GamlssConfig::builder(GamlssFamily::Beta)
            .with_algorithm(GamlssAlgorithm::Rs)
            .build()?,
    )?;
    let fit_be_cg = GamlssModel::fit(
        &y_be,
        &be_des,
        &GamlssConfig::builder(GamlssFamily::Beta)
            .with_algorithm(GamlssAlgorithm::Cg)
            .build()?,
    )?;
    assert!(fit_be_rs.converged && fit_be_cg.converged);
    assert!((fit_be_rs.global_deviance - fit_be_cg.global_deviance).abs() < 1e-2);

    // 4. NegBin2 (with Dunn-Smyth randomized quantile residuals)
    let y_nb: Vec<f64> = (0..n)
        .map(|i| {
            let mu = (1.0 + 0.5 * x[(i, 0)]).exp();
            let g = 0.5 * (rng.standard_exponential() + rng.standard_exponential());
            let rate = mu * g;
            // Poisson draw via Knuth product
            let lim = (-rate).exp();
            let mut k = 0u32;
            let mut prod = 1.0;
            loop {
                prod *= rng.next_f64().max(1e-15);
                if prod <= lim || k > 500 {
                    break;
                }
                k += 1;
            }
            f64::from(k)
        })
        .collect();
    let fit_nb = GamlssModel::fit(
        &y_nb,
        &[
            GamlssParamDesign::parametric(x.as_ref()),
            GamlssParamDesign::intercept_only(),
        ],
        &GamlssConfig::builder(GamlssFamily::NegBin2).build()?,
    )?;
    assert!(fit_nb.converged);
    let mut rq_rng = SoRng::seed(99);
    let rq_nb = fit_nb.rq_residuals(&y_nb, Some(&mut rq_rng))?;
    assert!(rq_nb.iter().all(|v| v.is_finite()));

    // 5. StudentT (3 parameters mu, sigma, nu; non-zero f_{sigma, nu} under both RS & CG)
    let y_t: Vec<f64> = (0..n)
        .map(|i| {
            let mu = 1.0 + 0.9 * x[(i, 0)];
            // t_4 draw: Z / sqrt(chi2_4 / 4)
            let chi2_4 = 2.0 * (rng.standard_exponential() + rng.standard_exponential());
            let t4 = rng.standard_normal() / (chi2_4 / 4.0).sqrt();
            mu + 0.7 * t4
        })
        .collect();
    let t_des = [
        GamlssParamDesign::parametric(x.as_ref()),
        GamlssParamDesign::intercept_only(),
        GamlssParamDesign::intercept_only(),
    ];
    let fit_t_rs = GamlssModel::fit(
        &y_t,
        &t_des,
        &GamlssConfig::builder(GamlssFamily::StudentT)
            .with_algorithm(GamlssAlgorithm::Rs)
            .build()?,
    )?;
    let fit_t_cg = GamlssModel::fit(
        &y_t,
        &t_des,
        &GamlssConfig::builder(GamlssFamily::StudentT)
            .with_algorithm(GamlssAlgorithm::Cg)
            .build()?,
    )?;
    assert!(fit_t_rs.converged && fit_t_cg.converged);
    assert!((fit_t_rs.global_deviance - fit_t_cg.global_deviance).abs() < 1e-2);
    assert!(fit_t_rs.params[2].fitted_theta[0] > 1.5 && fit_t_rs.params[2].fitted_theta[0] < 20.0);
    Ok(())
}

// ============================================================================
// 4. NestedLogitModel & MixedLogitModel Tests
// ============================================================================

#[test]
fn nested_logit_recovers_lambda_and_guards_singleton_nest() -> SoResult<()> {
    let mut rng = SoRng::seed(4005);
    let n_obs = 600usize;
    let n_alts = 3usize;
    let nests = vec![vec![0, 1], vec![2]]; // nest 0 has 2 alts, nest 1 is singleton -> lambda_1 == 1!
    let true_beta = [1.2_f64, -0.9];
    let true_lam0 = 0.45_f64;

    let mut x = Mat::<f64>::zeros(n_obs * n_alts, 2);
    let mut choices = Vec::with_capacity(n_obs);
    for n in 0..n_obs {
        let mut v = [0.0_f64; 3];
        for j in 0..n_alts {
            let x0 = rng.standard_normal();
            let x1 = rng.standard_normal();
            x[(n * n_alts + j, 0)] = x0;
            x[(n * n_alts + j, 1)] = x1;
            v[j] = true_beta[0] * x0 + true_beta[1] * x1;
        }
        // Exact Nested Logit choice probabilities
        let iv0 = ((v[0] / true_lam0).exp() + (v[1] / true_lam0).exp()).ln();
        let iv1 = v[2];
        let a0 = (true_lam0 * iv0).exp();
        let a1 = iv1.exp();
        let p_nest0 = a0 / (a0 + a1);
        let p_0_given_0 = (v[0] / true_lam0 - iv0).exp();
        let p0 = p_nest0 * p_0_given_0;
        let p1 = p_nest0 * (1.0 - p_0_given_0);
        let u = rng.next_f64();
        let chosen = if u < p0 {
            0
        } else if u < p0 + p1 {
            1
        } else {
            2
        };
        choices.push(chosen);
    }

    let cfg = NestedLogitConfig::builder().build()?;
    let fit = NestedLogitModel::fit(x.as_ref(), &choices, &nests, &cfg, None)?;
    assert!(fit.converged);
    assert_eq!(fit.lambdas.len(), 2);
    // Singleton nest lambda_1 MUST be fixed identically to 1.0
    assert!((fit.lambdas[1] - 1.0).abs() < 1e-15);
    assert!((fit.lambdas[0] - true_lam0).abs() < 0.15);
    assert!((fit.beta[0] - true_beta[0]).abs() < 0.2);
    assert!((fit.beta[1] - true_beta[1]).abs() < 0.2);
    assert!(fit.rum_consistent);
    // IIA LR test must strongly reject H0: lambda_0 = 1
    let lr = fit.iia_lr_test.as_ref();
    assert!(lr.is_some_and(|t| t.p_value < 0.01));

    // Predicted probabilities sum to 1
    let probs = fit.predict_proba(x.as_ref())?;
    for n in 0..n_obs {
        let s: f64 = (0..n_alts).map(|j| probs[(n, j)]).sum();
        assert!((s - 1.0).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn mixed_logit_panel_normal_lognormal_correlated_and_wtp() -> SoResult<()> {
    let mut rng = SoRng::seed(4006);
    let n_ind = 120usize;
    let t_per = 5usize;
    let m_occ = n_ind * t_per;
    let n_alts = 3usize;

    let true_price = -1.0_f64;
    let true_mu = [1.4_f64, 0.3];
    let true_sd = [0.8_f64, 0.5];

    let mut x_fixed = Mat::<f64>::zeros(m_occ * n_alts, 1);
    let mut x_rand = Mat::<f64>::zeros(m_occ * n_alts, 2);
    let mut choices = Vec::with_capacity(m_occ);
    let mut ind_ids = Vec::with_capacity(m_occ);
    let mut true_beta0 = Vec::with_capacity(n_ind);

    for n in 0..n_ind {
        let b0 = true_mu[0] + true_sd[0] * rng.standard_normal();
        let b1 = (true_mu[1] + true_sd[1] * rng.standard_normal()).exp();
        true_beta0.push(b0);
        for t in 0..t_per {
            let occ = n * t_per + t;
            ind_ids.push(n);
            let mut v = [0.0_f64; 3];
            let mut max_u = f64::NEG_INFINITY;
            let mut best_j = 0usize;
            for j in 0..n_alts {
                let price = 0.5 + 2.0 * rng.next_f64();
                let a0 = rng.standard_normal();
                let a1 = rng.standard_normal();
                x_fixed[(occ * n_alts + j, 0)] = price;
                x_rand[(occ * n_alts + j, 0)] = a0;
                x_rand[(occ * n_alts + j, 1)] = a1;
                v[j] = true_price * price + b0 * a0 + b1 * a1;
                // Gumbel(0, 1) noise: -ln(-ln(U))
                let u = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
                let eps = -(-u.ln()).ln();
                if v[j] + eps > max_u {
                    max_u = v[j] + eps;
                    best_j = j;
                }
            }
            choices.push(best_j);
        }
    }

    let cfg = MixedLogitConfig::builder(vec![RandomCoefDist::Normal, RandomCoefDist::LogNormal])
        .with_n_draws(80)
        .with_correlated(false)
        .build()?;
    let fit = MixedLogitModel::fit(
        Some(x_fixed.as_ref()),
        x_rand.as_ref(),
        &choices,
        n_alts,
        Some(&ind_ids),
        &cfg,
        Some(&["price".to_owned()]),
        Some(&["qual".to_owned(), "speed".to_owned()]),
    )?;
    assert!(fit.converged);
    assert!((fit.fixed_coefs[0] - true_price).abs() < 0.3);
    assert!((fit.random_means[0] - true_mu[0]).abs() < 0.35);
    assert!(fit.cholesky_l[(0, 0)] > 0.3);

    // Individual posterior conditional means should correlate positively with true tastes
    let mut cov_num = 0.0_f64;
    let m_true: f64 = true_beta0.iter().sum::<f64>() / (n_ind as f64);
    let m_hat: f64 = (0..n_ind)
        .map(|n| fit.individual_means[(n, 0)])
        .sum::<f64>()
        / (n_ind as f64);
    for (n, &tb) in true_beta0.iter().enumerate() {
        cov_num += (tb - m_true) * (fit.individual_means[(n, 0)] - m_hat);
    }
    assert!(
        cov_num > 0.0,
        "posterior means should correlate with true individual tastes"
    );

    // Fixed-price WTP with exact Delta-method SE
    let wtp_fix = fit.wtp(PriceParam::Fixed(0))?;
    assert_eq!(wtp_fix.entries.len(), 2);
    assert!(wtp_fix.entries[0].mean > 0.5);
    assert!(
        wtp_fix.entries[0]
            .std_error
            .is_some_and(|se| se > 0.0 && se.is_finite())
    );

    // Random-price WTP (treating random coef 1 as price proxy to test simulation branch)
    let wtp_rnd = fit.wtp(PriceParam::Random(1))?;
    assert_eq!(wtp_rnd.entries.len(), 1);
    assert!(wtp_rnd.entries[0].median.is_some());
    assert!(wtp_rnd.entries[0].q05.is_some() && wtp_rnd.entries[0].q95.is_some());

    // Correlated Triangular + Normal mode + predict_proba
    let cfg_corr =
        MixedLogitConfig::builder(vec![RandomCoefDist::Normal, RandomCoefDist::Triangular])
            .with_correlated(true)
            .with_n_draws(50)
            .with_scramble_seed(Some(77))
            .build()?;
    let fit_corr = MixedLogitModel::fit(
        Some(x_fixed.as_ref()),
        x_rand.as_ref(),
        &choices,
        n_alts,
        Some(&ind_ids),
        &cfg_corr,
        None,
        None,
    )?;
    assert_eq!(fit_corr.cholesky_l.nrows(), 2);
    let probs = fit_corr.predict_proba(Some(x_fixed.as_ref()), x_rand.as_ref())?;
    for t in 0..10 {
        let s: f64 = (0..n_alts).map(|j| probs[(t, j)]).sum();
        assert!((s - 1.0).abs() < 1e-12);
    }
    Ok(())
}
