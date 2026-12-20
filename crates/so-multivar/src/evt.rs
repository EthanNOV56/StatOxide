//! Extreme Value Theory (EVT): Block Maxima Generalized Extreme Value (GEV),
//! Peaks-Over-Threshold Generalized Pareto (GPD), return-level inference (Delta method &
//! profile likelihood), mean residual life diagnostics, and Hill / Pickands tail-index estimators.
//!
//! Uses Coles (2001) / R `ismev` / `so-dist` shape sign convention ($\xi > 0$ Fréchet heavy tail,
//! $\xi = 0$ Gumbel exponential tail, $\xi < 0$ Weibull bounded upper tail).

use std::f64::consts::LN_2;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice, validate_non_empty, validate_positive};
use so_dist::{ChiSquared, ContinuousDist, GeneralizedExtremeValue, GeneralizedPareto};
use so_linalg::{
    Mat, accurate_mean_and_residuals, inf_norm, l2_norm, mat_max_abs, quad_form,
    validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, brent_root, minimize_lbfgs_b,
};
use so_special::{norm_ppf, tgamma};

use crate::utils::{EULER_GAMMA, aic_bic, invert_symmetric_safe, serde_mat, symmetrize};

/// Estimation method for [`GevFit`] and [`GpdFit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvtMethod {
    /// Exact Maximum Likelihood Estimation via L-BFGS-B with analytical gradients.
    #[default]
    Mle,
    /// Probability-Weighted Moments / L-Moments estimator (Hosking–Wallis–Wood 1985 / Hosking–Wallis 1987).
    Pwm,
    /// Method of Moments closed-form estimator (Hosking–Wallis 1987; supported by [`GpdFit`]).
    Mom,
}

/// Estimated $T$-period return level with standard error and $(1 - \alpha)$ confidence interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReturnLevelResult {
    /// Return period $T$ (blocks for GEV; observations for GPD).
    pub return_period: f64,
    /// Point estimate $\hat{z}_T$.
    pub level: f64,
    /// Asymptotic standard error (Delta method; `NaN` for pure profile-likelihood interval).
    pub std_error: f64,
    /// Lower $(1 - \alpha)$ confidence bound.
    pub ci_lower: f64,
    /// Upper $(1 - \alpha)$ confidence bound.
    pub ci_upper: f64,
    /// Significance level $\alpha \in (0, 1)$ (e.g., `0.05` for 95% CI).
    pub alpha: f64,
}

/// Evaluate $s(z, \xi) = -\frac{\ln(1 + \xi z)}{\xi}$ and $\frac{\partial s}{\partial \xi}$
/// without subtractive cancellation as $\xi \to 0$.
#[inline]
fn evt_s_and_ds_dxi(z: f64, xi: f64) -> Option<(f64, f64)> {
    let u = xi * z;
    if u <= -1.0 {
        return None;
    }
    if u.abs() < 1e-4 {
        let z2 = z * z;
        let z3 = z2 * z;
        let z4 = z3 * z;
        let z5 = z4 * z;
        let s = -z * (1.0 - 0.5 * u + (1.0 / 3.0) * u * u - 0.25 * u * u * u + 0.2 * u.powi(4));
        let ds_dxi = 0.5 * z2 - (2.0 / 3.0) * xi * z3 + 0.75 * xi * xi * z4 - 0.8 * xi.powi(3) * z5;
        Some((s, ds_dxi))
    } else {
        let ln1p = u.ln_1p();
        let s = -ln1p / xi;
        let ds_dxi = (ln1p - u / (1.0 + u)) / (xi * xi);
        Some((s, ds_dxi))
    }
}

/// Evaluate $g(a, \xi) = \frac{e^{a \xi} - 1}{\xi}$ and $\frac{\partial g}{\partial \xi}$
/// smoothly across $\xi = 0$.
#[inline]
fn evt_g_and_dg_dxi(a: f64, xi: f64) -> (f64, f64) {
    let x = a * xi;
    if x.abs() < 1e-4 {
        let a2 = a * a;
        let a3 = a2 * a;
        let a4 = a3 * a;
        let g = a + 0.5 * a2 * xi + (1.0 / 6.0) * a3 * xi * xi + (1.0 / 24.0) * a4 * xi.powi(3);
        let dg = 0.5 * a2 + (1.0 / 3.0) * a3 * xi + 0.125 * a4 * xi * xi;
        (g, dg)
    } else {
        let em1 = x.exp_m1();
        let ex = em1 + 1.0;
        let g = em1 / xi;
        let dg = (x * ex - em1) / (xi * xi);
        (g, dg)
    }
}

fn validate_alpha(alpha: f64) -> SoResult<()> {
    if !alpha.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "alpha".to_owned(),
            index: 0,
        });
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "`alpha` must lie strictly in (0, 1), got {alpha}"
        )));
    }
    Ok(())
}

// ============================================================================
// 1. Block Maxima: Generalized Extreme Value (GEV)
// ============================================================================

/// Fitted Generalized Extreme Value distribution $\text{GEV}(\mu, \sigma, \xi)$ for block maxima.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GevFit {
    /// Number of block maxima observations $n$.
    pub n_obs: usize,
    /// Estimation method (`Mle`, `Pwm`, or `Mom`).
    pub method: EvtMethod,
    /// Location parameter $\hat{\mu}$.
    pub loc: f64,
    /// Scale parameter $\hat{\sigma} > 0$.
    pub scale: f64,
    /// Shape parameter $\hat{\xi}$ ($\xi > 0$ Fréchet, $\xi = 0$ Gumbel, $\xi < 0$ Weibull).
    pub shape: f64,
    /// Asymptotic standard error of $\hat{\mu}$.
    pub se_loc: f64,
    /// Asymptotic standard error of $\hat{\sigma}$.
    pub se_scale: f64,
    /// Asymptotic standard error of $\hat{\xi}$.
    pub se_shape: f64,
    /// Observed Fisher information inverse covariance matrix ($3 \times 3$, order `[\mu, \sigma, \xi]`).
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Total GEV log-likelihood at $(\hat{\mu}, \hat{\sigma}, \hat{\xi})$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion ($\text{AIC} = -2\ell + 6$).
    pub aic: f64,
    /// Bayesian Information Criterion ($\text{BIC} = -2\ell + 3 \ln n$).
    pub bic: f64,
    /// Whether the estimator converged cleanly.
    pub converged: bool,
    /// Number of L-BFGS-B iterations (`1` for PWM).
    pub iterations: usize,
}

/// GEV negative log-likelihood & exact analytical gradient in $(\mu, \sigma, \xi)$ coordinates.
fn gev_nll_and_grad_raw(data: &[f64], mu: f64, sigma: f64, xi: f64) -> SoResult<(f64, [f64; 3])> {
    if !mu.is_finite() || !sigma.is_finite() || !xi.is_finite() || sigma <= 0.0 {
        return Err(SoError::InvalidInput("invalid GEV parameter".to_owned()));
    }
    let ln_sig = sigma.ln();
    let inv_sig = 1.0 / sigma;
    let mut ll = 0.0_f64;
    let mut g_mu = 0.0_f64;
    let mut g_sig = 0.0_f64;
    let mut g_xi = 0.0_f64;

    for &x in data {
        let z = (x - mu) * inv_sig;
        let base = 1.0 + xi * z;
        if base <= 1e-12 {
            return Err(SoError::InvalidInput(
                "GEV observation outside parameter support".to_owned(),
            ));
        }
        let Some((s, ds_dxi)) = evt_s_and_ds_dxi(z, xi) else {
            return Err(SoError::InvalidInput(
                "GEV observation outside parameter support".to_owned(),
            ));
        };
        let t = s.exp();
        if !t.is_finite() {
            return Err(SoError::NumericalInstability(
                "GEV exponential term overflowed".to_owned(),
            ));
        }
        ll += -ln_sig + (1.0 + xi) * s - t;
        let factor = 1.0 + xi - t;
        let inv_base = inv_sig / base;
        g_mu += factor * inv_base;
        g_sig += -inv_sig + factor * z * inv_base;
        g_xi += s + factor * ds_dxi;
    }

    if !ll.is_finite() || !g_mu.is_finite() || !g_sig.is_finite() || !g_xi.is_finite() {
        return Err(SoError::NumericalInstability(
            "GEV negative log-likelihood or gradient non-finite".to_owned(),
        ));
    }
    Ok((-ll, [-g_mu, -g_sig, -g_xi]))
}

/// Reparameterized GEV objective in $(\mu, \eta = \ln\sigma, \xi)$ for L-BFGS-B.
struct GevLogScaleObj<'a> {
    data: &'a [f64],
}

impl ScalarObjective for GevLogScaleObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let (mu, eta, xi) = (params[0], params[1], params[2]);
        let sigma = eta.exp();
        let dist = GeneralizedExtremeValue::new(mu, sigma, xi)?;
        let mut ll = 0.0_f64;
        for &x in self.data {
            let lp = dist.log_pdf(x);
            if !lp.is_finite() {
                return Err(SoError::InvalidInput(
                    "GEV observation outside support".to_owned(),
                ));
            }
            ll += lp;
        }
        Ok(-ll)
    }
}

impl DiffObjective for GevLogScaleObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let (mu, eta, xi) = (params[0], params[1], params[2]);
        let sigma = eta.exp();
        let (nll, g_raw) = gev_nll_and_grad_raw(self.data, mu, sigma, xi)?;
        grad[0] = g_raw[0];
        grad[1] = g_raw[1] * sigma;
        grad[2] = g_raw[2];
        Ok(nll)
    }
}

/// Hosking–Wallis–Wood (1985) exact PWM / L-moments GEV estimator.
fn gev_pwm_estimates(data: &[f64]) -> SoResult<(f64, f64, f64)> {
    let mut sorted = data.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let nf = n as f64;
    let b0: f64 = sorted.iter().sum::<f64>() / nf;
    let mut b1_acc = 0.0_f64;
    let mut b2_acc = 0.0_f64;
    for (idx, &x) in sorted.iter().enumerate() {
        let j = idx as f64;
        b1_acc += j * x;
        b2_acc += j * (j - 1.0) * x;
    }
    let b1 = b1_acc / (nf * (nf - 1.0));
    let b2 = b2_acc / (nf * (nf - 1.0) * (nf - 2.0));

    let l1 = b0;
    let l2 = 2.0 * b1 - b0;
    let l3 = 6.0 * b2 - 6.0 * b1 + b0;
    if l2 <= 0.0 || !l2.is_finite() {
        return Err(SoError::InvalidInput(
            "GEV PWM requires non-constant block maxima (L2 <= 0)".to_owned(),
        ));
    }
    let t3 = (l3 / l2).clamp(-0.95, 0.95);
    let target = 0.5 * (3.0 + t3);

    // Solve (1 - 3^{-k}) / (1 - 2^{-k}) = (3 + t3) / 2 for k = -xi
    let ratio_fn = |k: f64| -> f64 {
        if k.abs() < 1e-7 {
            let ln3 = 3.0_f64.ln();
            (ln3 / LN_2) * (1.0 - 0.5 * k * (ln3 - LN_2))
        } else {
            (-(-k * 3.0_f64.ln()).exp_m1()) / (-(-k * LN_2).exp_m1())
        }
    };

    let c = 2.0 / (3.0 + t3) - LN_2 / 3.0_f64.ln();
    let k_approx = (7.8590 * c + 2.9554 * c * c).clamp(-0.95, 4.0);
    let k = brent_root(|kv| ratio_fn(kv) - target, -0.99, 5.0, 1e-13, 200).unwrap_or(k_approx);
    let xi = -k;

    let (loc, scale) = if k.abs() < 1e-8 {
        let sig = l2 / LN_2;
        (l1 - EULER_GAMMA * sig, sig)
    } else {
        let gk = tgamma(1.0 + k);
        let one_minus_2mk = -(-k * LN_2).exp_m1();
        let sig = (l2 * k) / (gk * one_minus_2mk);
        let mu = l1 + sig * (gk - 1.0) / k;
        (mu, sig)
    };
    if !loc.is_finite() || !scale.is_finite() || scale <= 0.0 || !xi.is_finite() {
        return Err(SoError::NumericalInstability(
            "GEV PWM produced invalid parameter estimates".to_owned(),
        ));
    }
    Ok((loc, scale, xi))
}

/// Compute $3 \times 3$ observed Fisher information covariance matrix of $(\hat{\mu}, \hat{\sigma}, \hat{\xi})$
/// via central differences of exact analytical gradients.
fn gev_observed_vcov(data: &[f64], mu: f64, sigma: f64, xi: f64) -> SoResult<Mat<f64>> {
    let p = [mu, sigma, xi];
    let mut hess = Mat::<f64>::zeros(3, 3);
    for j in 0..3 {
        let mut h = 1e-5 * p[j].abs().max(1.0);
        if j == 1 {
            h = h.min(0.1 * sigma);
        }
        let mut p_plus = p;
        let mut p_minus = p;
        p_plus[j] += h;
        p_minus[j] -= h;
        if let (Ok((_, gp)), Ok((_, gm))) = (
            gev_nll_and_grad_raw(data, p_plus[0], p_plus[1], p_plus[2]),
            gev_nll_and_grad_raw(data, p_minus[0], p_minus[1], p_minus[2]),
        ) {
            for i in 0..3 {
                hess[(i, j)] = (gp[i] - gm[i]) / (2.0 * h);
            }
        }
    }
    symmetrize(&mut hess)?;
    invert_symmetric_safe(hess.as_ref())
}

/// Profile negative log-likelihood objective for fixed GEV return level $z_T$.
struct GevProfileObj<'a> {
    data: &'a [f64],
    z_target: f64,
    a_log_yp: f64, // -ln(-ln(1 - 1/T))
}

impl ScalarObjective for GevProfileObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let sigma = params[0].exp();
        let xi = params[1];
        let (g, _) = evt_g_and_dg_dxi(self.a_log_yp, xi);
        let mu = self.z_target - sigma * g;
        let (nll, _) = gev_nll_and_grad_raw(self.data, mu, sigma, xi)?;
        Ok(nll)
    }
}

impl DiffObjective for GevProfileObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let sigma = params[0].exp();
        let xi = params[1];
        let (g, dg) = evt_g_and_dg_dxi(self.a_log_yp, xi);
        let mu = self.z_target - sigma * g;
        let (nll, g_raw) = gev_nll_and_grad_raw(self.data, mu, sigma, xi)?;
        grad[0] = sigma * (-g * g_raw[0] + g_raw[1]);
        grad[1] = -sigma * dg * g_raw[0] + g_raw[2];
        Ok(nll)
    }
}

impl GevFit {
    /// Fit a Generalized Extreme Value distribution to `block_maxima` via MLE or PWM.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `block_maxima.len() < 3`,
    /// [`SoError::NonFiniteInput`] on non-finite observations, or [`SoError::InvalidInput`]
    /// if observations are constant.
    pub fn fit(block_maxima: &[f64], method: EvtMethod) -> SoResult<Self> {
        if method == EvtMethod::Mom {
            return Err(SoError::UnsupportedOperation(
                "GevFit::fit does not support EvtMethod::Mom; use Mle or Pwm".to_owned(),
            ));
        }
        if block_maxima.len() < 3 {
            return Err(SoError::InsufficientObservations {
                context: "GevFit::fit".to_owned(),
                required: 3,
                actual: block_maxima.len(),
            });
        }
        validate_finite_slice("block_maxima", block_maxima)?;
        let n = block_maxima.len();

        let (pwm_mu, pwm_sig, pwm_xi) = gev_pwm_estimates(block_maxima)?;
        let (loc, scale, shape, converged, iterations) = match method {
            EvtMethod::Pwm => (pwm_mu, pwm_sig, pwm_xi, true, 1),
            EvtMethod::Mom => {
                return Err(SoError::UnsupportedOperation(
                    "GevFit::fit does not support EvtMethod::Mom; use Mle or Pwm".to_owned(),
                ));
            }
            EvtMethod::Mle => {
                // Ensure starting point is strictly inside valid support 1 + xi * (x - mu)/sigma > 0.1
                let mut mu0 = pwm_mu;
                let mut sig0 = pwm_sig.max(1e-6);
                let mut xi0 = pwm_xi.clamp(-0.45, 0.85);
                let x_min = block_maxima.iter().copied().fold(f64::INFINITY, f64::min);
                let x_max = block_maxima
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let margin = 0.15_f64;
                if xi0 > 0.0 && 1.0 + xi0 * (x_min - mu0) / sig0 <= margin {
                    sig0 = sig0.max((xi0 * (mu0 - x_min) / (1.0 - margin)).abs() * 1.25);
                } else if xi0 < 0.0 && 1.0 + xi0 * (x_max - mu0) / sig0 <= margin {
                    sig0 = sig0.max((-xi0 * (x_max - mu0) / (1.0 - margin)).abs() * 1.25);
                }
                if gev_nll_and_grad_raw(block_maxima, mu0, sig0, xi0).is_err() {
                    // Fallback to Gumbel start (unbounded support!)
                    let mean_x = block_maxima.iter().sum::<f64>() / (n as f64);
                    let var_x: f64 = block_maxima
                        .iter()
                        .map(|&v| (v - mean_x) * (v - mean_x))
                        .sum::<f64>()
                        / ((n - 1) as f64);
                    sig0 = (var_x.sqrt() * 6.0_f64.sqrt() / std::f64::consts::PI).max(1e-4);
                    mu0 = mean_x - EULER_GAMMA * sig0;
                    xi0 = 0.0;
                }

                let obj = GevLogScaleObj { data: block_maxima };
                let bounds = Bounds::new(vec![
                    (None, None),
                    (Some(-25.0), Some(25.0)),
                    (Some(-0.95), Some(2.5)),
                ])?;
                let cfg = LbfgsConfig {
                    optim: OptimConfig {
                        max_iter: 400,
                        grad_tol: 1e-8,
                        f_tol: 1e-13,
                        x_tol: 1e-12,
                    },
                    ..LbfgsConfig::default()
                };
                let res = minimize_lbfgs_b(&obj, &[mu0, sig0.ln(), xi0], &bounds, &cfg)?;
                (
                    res.x[0],
                    res.x[1].exp(),
                    res.x[2],
                    res.converged,
                    res.iterations,
                )
            }
        };

        let dist = GeneralizedExtremeValue::new(loc, scale, shape)?;
        let log_likelihood: f64 = block_maxima.iter().map(|&x| dist.log_pdf(x)).sum();
        let (aic, bic) = aic_bic(log_likelihood, 3, n);
        let vcov = gev_observed_vcov(block_maxima, loc, scale, shape)?;
        let se_loc = vcov[(0, 0)].max(0.0).sqrt();
        let se_scale = vcov[(1, 1)].max(0.0).sqrt();
        let se_shape = vcov[(2, 2)].max(0.0).sqrt();

        Ok(Self {
            n_obs: n,
            method,
            loc,
            scale,
            shape,
            se_loc,
            se_scale,
            se_shape,
            vcov,
            log_likelihood,
            aic,
            bic,
            converged,
            iterations,
        })
    }

    /// Compute the $T$-block return level $\hat{z}_T$ with Delta-method standard error and
    /// $(1 - \alpha)$ Wald confidence interval.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `return_period <= 1.0` or `alpha` is outside `(0, 1)`.
    pub fn return_level(&self, return_period: f64, alpha: f64) -> SoResult<ReturnLevelResult> {
        validate_positive("return_period", return_period)?;
        if return_period <= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "return_period must be strictly > 1.0, got {return_period}"
            )));
        }
        validate_alpha(alpha)?;

        let p = 1.0 / return_period;
        let yp = -(-p).ln_1p();
        let a = -yp.ln();
        let (g, dg) = evt_g_and_dg_dxi(a, self.shape);
        let level = self.loc + self.scale * g;
        let grad = [1.0, g, self.scale * dg];
        let var = match quad_form(&grad, self.vcov.as_ref()) {
            Ok(v) => v,
            Err(SoError::NumericalInstability(_))
                if inf_norm(&grad) <= 1e80 && mat_max_abs(self.vcov.as_ref())? <= 1e80 =>
            {
                0.0
            }
            Err(e) => return Err(e),
        };
        let std_error = var.max(0.0).sqrt();
        let z_crit = norm_ppf(1.0 - 0.5 * alpha);
        Ok(ReturnLevelResult {
            return_period,
            level,
            std_error,
            ci_lower: level - z_crit * std_error,
            ci_upper: level + z_crit * std_error,
            alpha,
        })
    }

    /// Compute the $T$-block return level with an exact Coles (2001) **profile-likelihood**
    /// $(1 - \alpha)$ confidence interval by inverting the Wilks likelihood-ratio cutoff
    /// $\ell_p(z_T) = \ell(\hat{\theta}) - \frac{1}{2}\chi^2_{1, 1 - \alpha}$.
    ///
    /// # Errors
    ///
    /// Returns validation errors if `block_maxima` is invalid, `return_period <= 1.0`, or
    /// `alpha` is outside `(0, 1)`.
    pub fn profile_return_level_ci(
        &self,
        block_maxima: &[f64],
        return_period: f64,
        alpha: f64,
    ) -> SoResult<ReturnLevelResult> {
        validate_finite_slice("block_maxima", block_maxima)?;
        let delta = self.return_level(return_period, alpha)?;
        let p = 1.0 / return_period;
        let yp = -(-p).ln_1p();
        let a_log_yp = -yp.ln();

        let cutoff = 0.5 * ChiSquared::new(1.0)?.ppf(1.0 - alpha);
        let target_ll = self.log_likelihood - cutoff;
        let bounds = Bounds::new(vec![(Some(-25.0), Some(25.0)), (Some(-0.95), Some(2.5))])?;
        let cfg = LbfgsConfig {
            optim: OptimConfig {
                max_iter: 200,
                grad_tol: 1e-7,
                f_tol: 1e-12,
                x_tol: 1e-11,
            },
            ..LbfgsConfig::default()
        };

        let profile_diff = |z_cand: f64| -> f64 {
            let obj = GevProfileObj {
                data: block_maxima,
                z_target: z_cand,
                a_log_yp,
            };
            // Try MLE (scale, shape) first; if support fails, try Gumbel (xi = 0)
            let starts = [
                [self.scale.ln(), self.shape],
                [(self.scale * 1.5).ln(), 0.0],
                [(self.scale * 3.0).ln(), 0.0],
            ];
            for x0 in starts {
                if obj.value(&x0).is_ok()
                    && let Ok(res) = minimize_lbfgs_b(&obj, &x0, &bounds, &cfg)
                {
                    let prof_ll = -res.value;
                    if prof_ll.is_finite() {
                        return prof_ll - target_ll;
                    }
                }
            }
            -1e6
        };

        let base_step = delta.std_error.max(self.scale * 0.25).max(1e-3);

        // Search left for lower bound
        let mut lo_far = delta.level - base_step;
        let mut step = base_step;
        for _ in 0..30 {
            if profile_diff(lo_far) < 0.0 {
                break;
            }
            step *= 1.8;
            lo_far = delta.level - step;
        }
        let ci_lower = if profile_diff(lo_far) < 0.0 {
            brent_root(&profile_diff, lo_far, delta.level, 1e-7, 100).unwrap_or(delta.ci_lower)
        } else {
            delta.ci_lower
        };

        // Search right for upper bound
        let mut hi_far = delta.level + base_step;
        step = base_step;
        for _ in 0..30 {
            if profile_diff(hi_far) < 0.0 {
                break;
            }
            step *= 1.8;
            hi_far = delta.level + step;
        }
        let ci_upper = if profile_diff(hi_far) < 0.0 {
            brent_root(&profile_diff, delta.level, hi_far, 1e-7, 100).unwrap_or(delta.ci_upper)
        } else {
            delta.ci_upper
        };

        Ok(ReturnLevelResult {
            return_period,
            level: delta.level,
            std_error: delta.std_error,
            ci_lower,
            ci_upper,
            alpha,
        })
    }
}

// ============================================================================
// 2. Peaks-Over-Threshold: Generalized Pareto Distribution (GPD)
// ============================================================================

/// Fitted Peaks-Over-Threshold Generalized Pareto Distribution $\text{GPD}(u, \sigma, \xi)$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpdFit {
    /// Total number of raw observations $n$.
    pub n_total: usize,
    /// Number of strict threshold exceedances $n_u = \#\{i : x_i > u\}$.
    pub n_exceed: usize,
    /// Threshold $u$.
    pub threshold: f64,
    /// Empirical exceedance probability $\hat{\zeta}_u = n_u / n$.
    pub exceed_rate: f64,
    /// Estimation method (`Mle`, `Pwm`, or `Mom`).
    pub method: EvtMethod,
    /// Scale parameter $\hat{\sigma} > 0$.
    pub scale: f64,
    /// Shape parameter $\hat{\xi}$.
    pub shape: f64,
    /// Asymptotic standard error of $\hat{\sigma}$.
    pub se_scale: f64,
    /// Asymptotic standard error of $\hat{\xi}$.
    pub se_shape: f64,
    /// Observed Fisher information inverse covariance matrix ($2 \times 2$, order `[\sigma, \xi]`).
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Total GPD log-likelihood across the $n_u$ exceedances.
    pub log_likelihood: f64,
    /// Akaike Information Criterion ($\text{AIC} = -2\ell + 4$).
    pub aic: f64,
    /// Bayesian Information Criterion ($\text{BIC} = -2\ell + 2 \ln n_u$).
    pub bic: f64,
    /// Whether the estimator converged cleanly.
    pub converged: bool,
    /// Number of L-BFGS-B iterations (`1` for PWM).
    pub iterations: usize,
}

/// GPD negative log-likelihood and exact analytical gradient in $(\sigma, \xi)$ over exceedances $y_i > 0$.
fn gpd_nll_and_grad_raw(exceedances: &[f64], sigma: f64, xi: f64) -> SoResult<(f64, [f64; 2])> {
    if !sigma.is_finite() || !xi.is_finite() || sigma <= 0.0 {
        return Err(SoError::InvalidInput("invalid GPD parameter".to_owned()));
    }
    let ln_sig = sigma.ln();
    let inv_sig = 1.0 / sigma;
    let mut ll = 0.0_f64;
    let mut g_sig = 0.0_f64;
    let mut g_xi = 0.0_f64;

    for &y in exceedances {
        let z = y * inv_sig;
        let base = 1.0 + xi * z;
        if base <= 1e-12 {
            return Err(SoError::InvalidInput(
                "GPD exceedance outside parameter support".to_owned(),
            ));
        }
        let Some((s, ds_dxi)) = evt_s_and_ds_dxi(z, xi) else {
            return Err(SoError::InvalidInput(
                "GPD exceedance outside parameter support".to_owned(),
            ));
        };
        ll += -ln_sig + (1.0 + xi) * s;
        g_sig += -inv_sig + ((1.0 + xi) * z) * inv_sig / base;
        g_xi += s + (1.0 + xi) * ds_dxi;
    }

    if !ll.is_finite() || !g_sig.is_finite() || !g_xi.is_finite() {
        return Err(SoError::NumericalInstability(
            "GPD negative log-likelihood or gradient non-finite".to_owned(),
        ));
    }
    Ok((-ll, [-g_sig, -g_xi]))
}

struct GpdLogScaleObj<'a> {
    exceedances: &'a [f64],
}

impl ScalarObjective for GpdLogScaleObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let sigma = params[0].exp();
        let xi = params[1];
        let dist = GeneralizedPareto::new(0.0, sigma, xi)?;
        let mut ll = 0.0_f64;
        for &y in self.exceedances {
            let lp = dist.log_pdf(y);
            if !lp.is_finite() {
                return Err(SoError::InvalidInput(
                    "GPD exceedance outside support".to_owned(),
                ));
            }
            ll += lp;
        }
        Ok(-ll)
    }
}

impl DiffObjective for GpdLogScaleObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let sigma = params[0].exp();
        let xi = params[1];
        let (nll, g_raw) = gpd_nll_and_grad_raw(self.exceedances, sigma, xi)?;
        grad[0] = g_raw[0] * sigma;
        grad[1] = g_raw[1];
        Ok(nll)
    }
}

/// Hosking & Wallis (1987) closed-form PWM estimator for GPD exceedances.
fn gpd_pwm_estimates(exceedances: &[f64]) -> SoResult<(f64, f64)> {
    let mut sorted = exceedances.to_vec();
    sorted.sort_by(f64::total_cmp);
    let m = sorted.len();
    let mf = m as f64;
    let a0: f64 = sorted.iter().sum::<f64>() / mf;
    let mut a1_acc = 0.0_f64;
    for (idx, &y) in sorted.iter().enumerate() {
        a1_acc += ((m - 1 - idx) as f64) * y;
    }
    let a1 = a1_acc / (mf * (mf - 1.0));
    let denom = a0 - 2.0 * a1;
    if denom <= 1e-15 || a0 <= 0.0 {
        return Err(SoError::InvalidInput(
            "GPD PWM encountered degenerate exceedances".to_owned(),
        ));
    }
    let xi = (a0 - 4.0 * a1) / denom;
    let sigma = (2.0 * a0 * a1) / denom;
    if !sigma.is_finite() || sigma <= 0.0 || !xi.is_finite() {
        return Err(SoError::NumericalInstability(
            "GPD PWM produced non-finite or non-positive scale".to_owned(),
        ));
    }
    Ok((sigma, xi))
}

/// Hosking & Wallis (1987) closed-form Method of Moments estimator for GPD exceedances
/// under Coles (2001) sign convention ($\xi = -k$).
fn gpd_mom_estimates(exceedances: &[f64]) -> SoResult<(f64, f64)> {
    let m = exceedances.len();
    let parts = accurate_mean_and_residuals(exceedances)?;
    let y_bar = parts.mean;
    let s_y = l2_norm(&parts.residuals) / ((m - 1) as f64).sqrt();
    if !s_y.is_finite() || s_y <= 0.0 {
        return Err(SoError::InvalidInput(
            "GPD MoM requires non-constant exceedances".to_owned(),
        ));
    }
    if !y_bar.is_finite() || y_bar <= 0.0 {
        return Err(SoError::NumericalInstability(
            "GPD MoM encountered non-positive or non-finite mean exceedance".to_owned(),
        ));
    }
    let q = y_bar / s_y;
    let r = q * q;
    if !q.is_finite() || !r.is_finite() {
        return Err(SoError::NumericalInstability(
            "GPD MoM mean-to-std ratio overflowed finite precision".to_owned(),
        ));
    }
    let xi = 0.5 * (1.0 - r);
    let sigma = 0.5 * y_bar * (1.0 + r);
    if !sigma.is_finite() || sigma <= 0.0 || !xi.is_finite() || xi >= 0.5 {
        return Err(SoError::NumericalInstability(
            "GPD MoM requires xi < 0.5 and strictly positive finite scale".to_owned(),
        ));
    }
    Ok((sigma, xi))
}

/// Dimensionless Hosking & Wallis (1987, Theorem 2, Eq. 8) MoM covariance coefficients
/// $(c_{00}, c_{01}, c_{11})$ such that $V_{\text{MoM}}(\hat{\sigma}, \hat{\xi}) =
/// \begin{pmatrix} c_{00}\hat{\sigma}^2 & c_{01}\hat{\sigma} \\ c_{01}\hat{\sigma} & c_{11} \end{pmatrix}$.
///
/// Returns `None` when $\hat{\xi} \ge 0.25 - 10^{-12}$ (infinite 4th moment).
fn gpd_mom_unit_cov_coeffs(n_exceed: usize, xi: f64) -> Option<(f64, f64, f64)> {
    if xi >= 0.25 - 1e-12 {
        return None;
    }
    let n_u = n_exceed as f64;
    let omx = 1.0 - xi;
    let om2x = 1.0 - 2.0 * xi;
    let om3x = 1.0 - 3.0 * xi;
    let om4x = 1.0 - 4.0 * xi;
    let pref = (omx * omx) / (n_u * om2x * om3x * om4x);

    let c00 = 2.0 * pref * (1.0 - 6.0 * xi + 12.0 * xi * xi);
    let c01 = -pref * om2x * (1.0 - 4.0 * xi + 12.0 * xi * xi);
    let c11 = pref * om2x * om2x * (1.0 - xi + 6.0 * xi * xi);
    Some((c00, c01, c11))
}

/// Exact Hosking & Wallis (1987, Theorem 2, Eq. 8) analytical asymptotic covariance
/// $V_{\text{MoM}}(\hat{\sigma}, \hat{\xi})$ under Coles ($\xi = -k$) sign convention.
///
/// Returns `(vcov, se_scale, se_shape)`. When $\hat{\xi} \ge 0.25 - 10^{-12}$ (infinite 4th moment),
/// fills `vcov`, `se_scale`, and `se_shape` with `f64::NAN`.
fn gpd_mom_vcov(n_exceed: usize, sigma: f64, xi: f64) -> (Mat<f64>, f64, f64) {
    let Some((c00, c01, c11)) = gpd_mom_unit_cov_coeffs(n_exceed, xi) else {
        return (Mat::from_fn(2, 2, |_, _| f64::NAN), f64::NAN, f64::NAN);
    };

    let v00 = (c00 * sigma) * sigma;
    let v01 = c01 * sigma;
    let v11 = c11;
    let mut vcov = Mat::<f64>::zeros(2, 2);
    vcov[(0, 0)] = v00;
    vcov[(0, 1)] = v01;
    vcov[(1, 0)] = v01;
    vcov[(1, 1)] = v11;
    let se_scale = sigma * c00.max(0.0).sqrt();
    let se_shape = c11.max(0.0).sqrt();
    (vcov, se_scale, se_shape)
}

fn gpd_observed_vcov(exceedances: &[f64], sigma: f64, xi: f64) -> SoResult<Mat<f64>> {
    let p = [sigma, xi];
    let mut hess = Mat::<f64>::zeros(2, 2);
    for j in 0..2 {
        let mut h = 1e-5 * p[j].abs().max(1.0);
        if j == 0 {
            h = h.min(0.1 * sigma);
        }
        let mut p_plus = p;
        let mut p_minus = p;
        p_plus[j] += h;
        p_minus[j] -= h;
        if let (Ok((_, gp)), Ok((_, gm))) = (
            gpd_nll_and_grad_raw(exceedances, p_plus[0], p_plus[1]),
            gpd_nll_and_grad_raw(exceedances, p_minus[0], p_minus[1]),
        ) {
            for i in 0..2 {
                hess[(i, j)] = (gp[i] - gm[i]) / (2.0 * h);
            }
        }
    }
    symmetrize(&mut hess)?;
    invert_symmetric_safe(hess.as_ref())
}

impl GpdFit {
    /// Fit a Peaks-Over-Threshold Generalized Pareto Distribution to strict exceedances
    /// $\{x_i - u : x_i > u\}$ via MLE, PWM, or closed-form Method of Moments (`EvtMethod::Mom`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if fewer than 3 observations strictly
    /// exceed `threshold`, or [`SoError::NonFiniteInput`] on non-finite inputs.
    pub fn fit(data: &[f64], threshold: f64, method: EvtMethod) -> SoResult<Self> {
        validate_non_empty("data", data)?;
        validate_finite_slice("data", data)?;
        if !threshold.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "threshold".to_owned(),
                index: 0,
            });
        }
        let exceedances: Vec<f64> = data
            .iter()
            .filter_map(|&x| {
                if x > threshold {
                    Some(x - threshold)
                } else {
                    None
                }
            })
            .collect();
        let n_exceed = exceedances.len();
        if n_exceed < 3 {
            return Err(SoError::InsufficientObservations {
                context: "GpdFit::fit (exceedances above threshold)".to_owned(),
                required: 3,
                actual: n_exceed,
            });
        }

        let (scale, shape, converged, iterations, vcov, se_scale, se_shape) = match method {
            EvtMethod::Mom => {
                let (mom_sig, mom_xi) = gpd_mom_estimates(&exceedances)?;
                let (vcov, se_scale, se_shape) = gpd_mom_vcov(n_exceed, mom_sig, mom_xi);
                (mom_sig, mom_xi, true, 1, vcov, se_scale, se_shape)
            }
            EvtMethod::Pwm => {
                let (pwm_sig, pwm_xi) = gpd_pwm_estimates(&exceedances)?;
                let vcov = gpd_observed_vcov(&exceedances, pwm_sig, pwm_xi)?;
                let se_scale = vcov[(0, 0)].max(0.0).sqrt();
                let se_shape = vcov[(1, 1)].max(0.0).sqrt();
                (pwm_sig, pwm_xi, true, 1, vcov, se_scale, se_shape)
            }
            EvtMethod::Mle => {
                let (pwm_sig, pwm_xi) = gpd_pwm_estimates(&exceedances)?;
                let y_max = exceedances.iter().copied().fold(0.0_f64, f64::max);
                let mut sig0 = pwm_sig.max(1e-6);
                let mut xi0 = pwm_xi.clamp(-0.45, 1.5);
                if xi0 < 0.0 && 1.0 + xi0 * y_max / sig0 <= 0.15 {
                    sig0 = (-xi0 * y_max / 0.8).max(sig0);
                }
                if gpd_nll_and_grad_raw(&exceedances, sig0, xi0).is_err() {
                    sig0 = exceedances.iter().sum::<f64>() / (n_exceed as f64);
                    xi0 = 0.0;
                }
                let obj = GpdLogScaleObj {
                    exceedances: &exceedances,
                };
                let bounds =
                    Bounds::new(vec![(Some(-25.0), Some(25.0)), (Some(-0.95), Some(3.0))])?;
                let cfg = LbfgsConfig {
                    optim: OptimConfig {
                        max_iter: 400,
                        grad_tol: 1e-8,
                        f_tol: 1e-13,
                        x_tol: 1e-12,
                    },
                    ..LbfgsConfig::default()
                };
                let res = minimize_lbfgs_b(&obj, &[sig0.ln(), xi0], &bounds, &cfg)?;
                let sig = res.x[0].exp();
                let xi = res.x[1];
                let vcov = gpd_observed_vcov(&exceedances, sig, xi)?;
                let se_scale = vcov[(0, 0)].max(0.0).sqrt();
                let se_shape = vcov[(1, 1)].max(0.0).sqrt();
                (
                    sig,
                    xi,
                    res.converged,
                    res.iterations,
                    vcov,
                    se_scale,
                    se_shape,
                )
            }
        };

        let dist = GeneralizedPareto::new(0.0, scale, shape)?;
        let log_likelihood: f64 = exceedances.iter().map(|&y| dist.log_pdf(y)).sum();
        let (aic, bic) = aic_bic(log_likelihood, 2, n_exceed);
        let exceed_rate = (n_exceed as f64) / (data.len() as f64);

        Ok(Self {
            n_total: data.len(),
            n_exceed,
            threshold,
            exceed_rate,
            method,
            scale,
            shape,
            se_scale,
            se_shape,
            vcov,
            log_likelihood,
            aic,
            bic,
            converged,
            iterations,
        })
    }

    /// Compute the $m$-observation return level $\hat{x}_m = u + \frac{\hat{\sigma}}{\hat{\xi}}[(m\hat{\zeta}_u)^{\hat{\xi}} - 1]$
    /// with Delta-method standard error combining parameter covariance and binomial exceedance-rate
    /// uncertainty (Coles 2001, Eq. 4.15).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `m_periods * self.exceed_rate <= 1.0` or `alpha` is invalid.
    pub fn return_level(&self, m_periods: f64, alpha: f64) -> SoResult<ReturnLevelResult> {
        validate_positive("m_periods", m_periods)?;
        validate_alpha(alpha)?;
        let m_zeta = m_periods * self.exceed_rate;
        if m_zeta <= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "GPD return level requires m_periods * exceed_rate > 1, got {m_zeta:.4}"
            )));
        }

        let a = m_zeta.ln();
        let (g, dg) = evt_g_and_dg_dxi(a, self.shape);
        let level = self.threshold + self.scale * g;

        let var_zeta = (self.exceed_rate * (1.0 - self.exceed_rate)) / (self.n_total as f64);
        let std_error = if self.method == EvtMethod::Mom {
            if let Some((c00, c01, c11)) = gpd_mom_unit_cov_coeffs(self.n_exceed, self.shape) {
                let dzeta_unit =
                    m_periods.powf(self.shape) * self.exceed_rate.powf(self.shape - 1.0);
                let unit_var = dzeta_unit * dzeta_unit * var_zeta
                    + c00 * g * g
                    + 2.0 * c01 * g * dg
                    + c11 * dg * dg;
                self.scale * unit_var.max(0.0).sqrt()
            } else {
                f64::NAN
            }
        } else if validate_finite_mat("GpdFit::vcov", self.vcov.as_ref()).is_ok() {
            let dx_dzeta =
                self.scale * m_periods.powf(self.shape) * self.exceed_rate.powf(self.shape - 1.0);
            let grad_p = [g, self.scale * dg];
            let var_p = match quad_form(&grad_p, self.vcov.as_ref()) {
                Ok(v) => v,
                Err(SoError::NumericalInstability(_))
                    if inf_norm(&grad_p) <= 1e80 && mat_max_abs(self.vcov.as_ref())? <= 1e80 =>
                {
                    0.0
                }
                Err(e) => return Err(e),
            };
            (dx_dzeta * dx_dzeta * var_zeta + var_p).max(0.0).sqrt()
        } else {
            f64::NAN
        };
        let z_crit = norm_ppf(1.0 - 0.5 * alpha);

        Ok(ReturnLevelResult {
            return_period: m_periods,
            level,
            std_error,
            ci_lower: level - z_crit * std_error,
            ci_upper: level + z_crit * std_error,
            alpha,
        })
    }
}

/// One threshold point in a Mean Residual Life diagnostic plot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeanResidualLifePoint {
    /// Candidate threshold $u$.
    pub threshold: f64,
    /// Number of observations strictly exceeding $u$.
    pub n_exceed: usize,
    /// Sample mean excess $\hat{e}(u) = \frac{1}{n_u}\sum_{x_i > u} (x_i - u)$.
    pub mean_excess: f64,
    /// Standard error $s_{\text{excess}} / \sqrt{n_u}$.
    pub std_error: f64,
    /// Lower $(1 - \alpha)$ normal confidence bound.
    pub ci_lower: f64,
    /// Upper $(1 - \alpha)$ normal confidence bound.
    pub ci_upper: f64,
}

/// Compute Mean Residual Life (mean excess) diagnostics across candidate `thresholds`
/// for POT threshold selection.
///
/// Above a valid GPD threshold $u_0$, $e(u) = \frac{\sigma_{u_0} + \xi(u - u_0)}{1 - \xi}$
/// is linear in $u$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `data` or `thresholds` is empty,
/// [`SoError::InvalidInput`] if `alpha` is outside `(0, 1)`, or [`SoError::NonFiniteInput`]
/// on non-finite values.
pub fn mean_residual_life(
    data: &[f64],
    thresholds: &[f64],
    alpha: f64,
) -> SoResult<Vec<MeanResidualLifePoint>> {
    validate_non_empty("data", data)?;
    validate_non_empty("thresholds", thresholds)?;
    validate_finite_slice("data", data)?;
    validate_finite_slice("thresholds", thresholds)?;
    validate_alpha(alpha)?;

    let z_crit = norm_ppf(1.0 - 0.5 * alpha);
    let mut out = Vec::with_capacity(thresholds.len());

    for &u in thresholds {
        let exc: Vec<f64> = data
            .iter()
            .filter_map(|&x| if x > u { Some(x - u) } else { None })
            .collect();
        let n_exceed = exc.len();
        if n_exceed < 2 {
            return Err(SoError::InsufficientObservations {
                context: format!("mean_residual_life at threshold {u}"),
                required: 2,
                actual: n_exceed,
            });
        }
        let nf = n_exceed as f64;
        let mean_excess: f64 = exc.iter().sum::<f64>() / nf;
        let var: f64 = exc
            .iter()
            .map(|&y| (y - mean_excess) * (y - mean_excess))
            .sum::<f64>()
            / (nf - 1.0);
        let std_error = (var / nf).max(0.0).sqrt();
        out.push(MeanResidualLifePoint {
            threshold: u,
            n_exceed,
            mean_excess,
            std_error,
            ci_lower: mean_excess - z_crit * std_error,
            ci_upper: mean_excess + z_crit * std_error,
        });
    }
    Ok(out)
}

// ============================================================================
// 3. Nonparametric Tail-Index Estimators (Hill & Pickands)
// ============================================================================

/// Nonparametric extreme-value tail-index estimate $\hat{\gamma}$ with asymptotic SE and 95% CI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TailIndexEstimate {
    /// Number of upper order statistics $k$ used.
    pub k: usize,
    /// Estimated extreme value index $\hat{\gamma} = \hat{\xi}$ ($> 0$ for Pareto heavy tails).
    pub gamma: f64,
    /// Estimated Pareto tail exponent $\hat{\alpha} = 1 / \hat{\gamma}$ when $\hat{\gamma} > 0$.
    pub tail_alpha: Option<f64>,
    /// Asymptotic standard error of $\hat{\gamma}$.
    pub std_error: f64,
    /// Lower 95% asymptotic normal confidence bound for $\gamma$.
    pub ci_lower: f64,
    /// Upper 95% asymptotic normal confidence bound for $\gamma$.
    pub ci_upper: f64,
}

/// Exact Hill (1975) tail-index estimator $\hat{\gamma}_H = \frac{1}{k}\sum_{i=1}^k \ln(X_{(i)} / X_{(k+1)})$
/// for heavy-tailed distributions ($\gamma > 0$) with asymptotic standard error $\hat{\gamma}_H / \sqrt{k}$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `k == 0`, `k >= data.len()`, or $X_{(k+1)} \le 0$,
/// or [`SoError::NonFiniteInput`] on non-finite values.
pub fn hill_estimator(data: &[f64], k: usize) -> SoResult<TailIndexEstimate> {
    validate_non_empty("data", data)?;
    validate_finite_slice("data", data)?;
    let n = data.len();
    if k == 0 || k >= n {
        return Err(SoError::InvalidInput(format!(
            "hill_estimator requires 1 <= k < n ({n}), got k = {k}"
        )));
    }

    let mut desc = data.to_vec();
    desc.sort_by(|a, b| b.total_cmp(a));
    let x_k1 = desc[k];
    if x_k1 <= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "hill_estimator requires positive upper order statistics (X_(k+1) = {x_k1} <= 0)"
        )));
    }

    let ln_xk1 = x_k1.ln();
    let sum_logs: f64 = desc[..k].iter().map(|&x| x.ln() - ln_xk1).sum();
    let gamma = (sum_logs / (k as f64)).max(0.0);
    let std_error = gamma / (k as f64).sqrt();
    let z = norm_ppf(0.975);
    let tail_alpha = if gamma > 1e-12 {
        Some(1.0 / gamma)
    } else {
        None
    };

    Ok(TailIndexEstimate {
        k,
        gamma,
        tail_alpha,
        std_error,
        ci_lower: gamma - z * std_error,
        ci_upper: gamma + z * std_error,
    })
}

/// Exact Pickands (1975) tail-index estimator
/// $\hat{\gamma}_P = \frac{1}{\ln 2} \ln\frac{X_{(k)} - X_{(2k)}}{X_{(2k)} - X_{(4k)}}$
/// valid for all extreme-value domains ($\gamma \in \mathbb{R}$) with Dekkers–de Haan (1989)
/// asymptotic standard error.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `k == 0` or `4 * k > data.len()`,
/// [`SoError::NumericalInstability`] if order-statistic spacings collapse to zero, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn pickands_estimator(data: &[f64], k: usize) -> SoResult<TailIndexEstimate> {
    validate_non_empty("data", data)?;
    validate_finite_slice("data", data)?;
    let n = data.len();
    if k == 0 || 4 * k > n {
        return Err(SoError::InvalidInput(format!(
            "pickands_estimator requires k >= 1 and 4 * k <= n ({n}), got k = {k}"
        )));
    }

    let mut desc = data.to_vec();
    desc.sort_by(|a, b| b.total_cmp(a));
    let x_k = desc[k - 1];
    let x_2k = desc[2 * k - 1];
    let x_4k = desc[4 * k - 1];
    let num = x_k - x_2k;
    let den = x_2k - x_4k;
    if num <= 0.0 || den <= 0.0 {
        return Err(SoError::NumericalInstability(format!(
            "pickands_estimator requires strictly positive spacings (num={num:.3e}, den={den:.3e})"
        )));
    }

    let gamma = (num / den).ln() / LN_2;
    let kf = k as f64;
    // Dekkers & de Haan (1989) asymptotic variance with exact continuous gamma -> 0 limit
    let avar = if gamma.abs() < 1e-5 {
        3.0 / (4.0 * kf * LN_2.powi(4))
    } else {
        let two_g = (gamma * LN_2).exp();
        let num_v = gamma * gamma * (2.0 * two_g * two_g + 1.0);
        let den_v = kf * (2.0 * (two_g - 1.0) * LN_2).powi(2);
        num_v / den_v
    };
    let std_error = avar.max(0.0).sqrt();
    let z = norm_ppf(0.975);
    let tail_alpha = if gamma > 1e-12 {
        Some(1.0 / gamma)
    } else {
        None
    };

    Ok(TailIndexEstimate {
        k,
        gamma,
        tail_alpha,
        std_error,
        ci_lower: gamma - z * std_error,
        ci_upper: gamma + z * std_error,
    })
}
