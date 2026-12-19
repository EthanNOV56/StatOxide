//! Generalized Linear Models (GLM) powered by QR step-halving IRLS (`so_optim::solve_irls`),
//! supporting exponential & quasi-likelihood families, canonical & non-canonical link functions,
//! offsets, prior weights, robust sandwich covariances, and Delta-method AME/MEM marginal effects.

use serde::{Deserialize, Serialize};
use so_core::{
    ConfInt, MissingPolicy, SoError, SoResult, SummaryTable, TableView, VcovKind,
    validate_finite_slice, validate_positive,
};
use so_formula::{Formula, FormulaEncoding};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, SvdSolver, col_ref_from_slice, col_to_vec, gram_xtx, mat_mul,
    mat_mul_t, mat_vec_mul, validate_finite_mat,
};
use so_optim::{IrlsConfig, IrlsModel, solve_irls};
use so_special::{expit, lgamma, log_ndtr, log_norm_sf, logit, norm_cdf, norm_ppf};

use crate::linear::{EquilibratedChol, compute_hat_diag_from_lower_inv};
use crate::utils::{
    CoefTableInput, HALF_LN_2PI, build_summary_table, norm_pdf, normal_inference,
    resolve_col_names, serde_mat, std_errors_from_vcov, symmetrize, validate_xy,
};
use crate::vcov::{ClusterSpec, VcovRequest, compute_sandwich_vcov};

/// Exponential-dispersion or quasi-likelihood GLM family.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "family", rename_all = "snake_case")]
pub enum GlmFamily {
    /// Gaussian linear family ($V(\mu) = 1$).
    Gaussian,
    /// Binomial / Bernoulli family ($V(\mu) = \mu (1 - \mu)$).
    Binomial,
    /// Poisson count family ($V(\mu) = \mu$).
    Poisson,
    /// Gamma positive continuous family ($V(\mu) = \mu^2$).
    Gamma,
    /// Inverse-Gaussian positive skewed family ($V(\mu) = \mu^3$).
    InverseGaussian,
    /// NB2 Negative Binomial family with fixed overdispersion $\alpha > 0$ ($V(\mu) = \mu + \alpha \mu^2$).
    NegativeBinomial {
        /// Overdispersion parameter $\alpha \ge 0$ (`0.0` reduces to Poisson).
        alpha: f64,
    },
    /// Tweedie exponential dispersion family with variance power $p$ ($V(\mu) = \mu^p$).
    Tweedie {
        /// Variance power $p$ ($p = 0$ Gaussian, $p = 1$ Poisson, $1 < p < 2$ compound Poisson-Gamma, $p = 2$ Gamma).
        var_power: f64,
    },
    /// Quasi-Poisson family ($V(\mu) = \mu$ with estimated dispersion $\hat{\phi}$).
    QuasiPoisson,
    /// Quasi-Binomial family ($V(\mu) = \mu (1 - \mu)$ with estimated dispersion $\hat{\phi}$).
    QuasiBinomial,
}

impl GlmFamily {
    /// Validate family hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid family parameters.
    pub fn validate(&self) -> SoResult<()> {
        match *self {
            Self::NegativeBinomial { alpha } => {
                if !alpha.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "NegativeBinomial::alpha".to_owned(),
                        index: 0,
                    });
                }
                if alpha < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "NegativeBinomial alpha must be non-negative, got {alpha}"
                    )));
                }
                Ok(())
            }
            Self::Tweedie { var_power } => {
                if !var_power.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "Tweedie::var_power".to_owned(),
                        index: 0,
                    });
                }
                if var_power > 0.0 && var_power < 1.0 {
                    return Err(SoError::InvalidInput(format!(
                        "Tweedie var_power in (0, 1) does not correspond to a valid distribution, got {var_power}"
                    )));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Canonical / default link function for this family.
    #[must_use]
    pub fn default_link(&self) -> GlmLink {
        match *self {
            Self::Gaussian => GlmLink::Identity,
            Self::Binomial | Self::QuasiBinomial => GlmLink::Logit,
            Self::Poisson | Self::QuasiPoisson | Self::NegativeBinomial { .. } => GlmLink::Log,
            Self::Gamma => GlmLink::Inverse,
            Self::InverseGaussian => GlmLink::InverseSquared,
            Self::Tweedie { var_power } => {
                if var_power == 0.0 {
                    GlmLink::Identity
                } else {
                    GlmLink::Log
                }
            }
        }
    }

    /// Whether the classical dispersion scale $\phi$ is fixed to `1.0` by default.
    #[must_use]
    pub fn has_unit_dispersion(&self) -> bool {
        matches!(
            self,
            Self::Binomial | Self::Poisson | Self::NegativeBinomial { .. }
        )
    }

    /// Variance function $V(\mu)$.
    #[must_use]
    pub fn variance(&self, mu: f64) -> f64 {
        match *self {
            Self::Gaussian => 1.0,
            Self::Binomial | Self::QuasiBinomial => {
                let m = mu.clamp(1e-12, 1.0 - 1e-12);
                m * (1.0 - m)
            }
            Self::Poisson | Self::QuasiPoisson => mu.max(1e-12),
            Self::Gamma => {
                let m = mu.max(1e-12);
                m * m
            }
            Self::InverseGaussian => {
                let m = mu.max(1e-12);
                m * m * m
            }
            Self::NegativeBinomial { alpha } => {
                let m = mu.max(1e-12);
                m + alpha * m * m
            }
            Self::Tweedie { var_power } => {
                if var_power == 0.0 {
                    1.0
                } else {
                    mu.max(1e-12).powf(var_power)
                }
            }
        }
    }

    /// Validate that every observed response $y_i$ lies inside the family support.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any $y_i$ violates support constraints.
    pub fn validate_response(&self, y: &[f64]) -> SoResult<()> {
        for (i, &yi) in y.iter().enumerate() {
            match *self {
                Self::Gaussian => {}
                Self::Binomial | Self::QuasiBinomial => {
                    if !(0.0..=1.0).contains(&yi) {
                        return Err(SoError::InvalidInput(format!(
                            "Binomial response must lie in [0, 1], got y[{i}] = {yi}"
                        )));
                    }
                }
                Self::Poisson | Self::QuasiPoisson | Self::NegativeBinomial { .. } => {
                    if yi < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "count response must be non-negative, got y[{i}] = {yi}"
                        )));
                    }
                }
                Self::Gamma | Self::InverseGaussian => {
                    if yi <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "Gamma/InverseGaussian response must be strictly positive, got y[{i}] = {yi}"
                        )));
                    }
                }
                Self::Tweedie { var_power } => {
                    if var_power >= 2.0 && yi <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "Tweedie(p={var_power}) response must be strictly positive, got y[{i}] = {yi}"
                        )));
                    }
                    if var_power >= 1.0 && yi < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "Tweedie(p={var_power}) response must be non-negative, got y[{i}] = {yi}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Unit deviance contribution $d(y, \mu) \ge 0$.
    #[must_use]
    pub fn unit_deviance(&self, y: f64, mu: f64) -> f64 {
        match *self {
            Self::Gaussian => (y - mu).powi(2),
            Self::Binomial | Self::QuasiBinomial => {
                let m = mu.clamp(1e-15, 1.0 - 1e-15);
                let mut d = 0.0_f64;
                if y > 0.0 {
                    d += 2.0 * y * (y / m).ln();
                }
                if y < 1.0 {
                    d += 2.0 * (1.0 - y) * ((1.0 - y) / (1.0 - m)).ln();
                }
                d.max(0.0)
            }
            Self::Poisson | Self::QuasiPoisson => {
                let m = mu.max(1e-15);
                if y > 0.0 {
                    (2.0 * (y * (y / m).ln() - (y - m))).max(0.0)
                } else {
                    (2.0 * m).max(0.0)
                }
            }
            Self::Gamma => {
                let m = mu.max(1e-15);
                (2.0 * (-(y / m).ln() + (y - m) / m)).max(0.0)
            }
            Self::InverseGaussian => {
                let m = mu.max(1e-15);
                ((y - m).powi(2) / (m * m * y)).max(0.0)
            }
            Self::NegativeBinomial { alpha } => {
                let m = mu.max(1e-15);
                if alpha <= 1e-15 {
                    if y > 0.0 {
                        (2.0 * (y * (y / m).ln() - (y - m))).max(0.0)
                    } else {
                        (2.0 * m).max(0.0)
                    }
                } else {
                    let r = 1.0 / alpha;
                    let t1 = if y > 0.0 { y * (y / m).ln() } else { 0.0 };
                    let t2 = (y + r) * ((1.0 + alpha * y) / (1.0 + alpha * m)).ln();
                    (2.0 * (t1 - t2)).max(0.0)
                }
            }
            Self::Tweedie { var_power: p } => {
                if p.abs() < 1e-12 {
                    (y - mu).powi(2)
                } else if (p - 1.0).abs() < 1e-12 {
                    let m = mu.max(1e-15);
                    if y > 0.0 {
                        (2.0 * (y * (y / m).ln() - (y - m))).max(0.0)
                    } else {
                        (2.0 * m).max(0.0)
                    }
                } else if (p - 2.0).abs() < 1e-12 {
                    let m = mu.max(1e-15);
                    (2.0 * (-(y / m).ln() + (y - m) / m)).max(0.0)
                } else {
                    let m = mu.max(1e-15);
                    let y_pos = y.max(0.0);
                    let t1 = if y_pos > 0.0 {
                        y_pos.powf(2.0 - p) / ((1.0 - p) * (2.0 - p))
                    } else {
                        0.0
                    };
                    let t2 = y * m.powf(1.0 - p) / (1.0 - p);
                    let t3 = m.powf(2.0 - p) / (2.0 - p);
                    (2.0 * (t1 - t2 + t3)).max(0.0)
                }
            }
        }
    }

    /// Evaluate the family log-likelihood (or quasi-log-likelihood for Quasi*/Tweedie families).
    #[must_use]
    pub fn log_likelihood(
        &self,
        y: &[f64],
        mu: &[f64],
        prior_weights: Option<&[f64]>,
        scale: f64,
    ) -> f64 {
        let phi = scale.max(1e-300);
        let mut ll = 0.0_f64;

        match *self {
            Self::Gaussian => {
                let mut rss = 0.0_f64;
                let mut log_w = 0.0_f64;
                let mut n_eff = 0usize;
                for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
                    let wi = prior_weights.map_or(1.0, |w| w[i]);
                    if wi <= 0.0 {
                        continue;
                    }
                    n_eff += 1;
                    rss += wi * (yi - mi).powi(2);
                    log_w += wi.ln();
                }
                let nf = (n_eff.max(1)) as f64;
                let s_mle = (rss / nf).max(1e-300);
                -nf * HALF_LN_2PI - 0.5 * nf * (1.0 + s_mle.ln()) + 0.5 * log_w
            }
            Self::Binomial => {
                for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
                    let wi = prior_weights.map_or(1.0, |w| w[i]);
                    if wi <= 0.0 {
                        continue;
                    }
                    let m = mi.clamp(1e-15, 1.0 - 1e-15);
                    ll += wi * (yi * m.ln() + (1.0 - yi) * (1.0 - m).ln());
                }
                ll
            }
            Self::Poisson => {
                for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
                    let wi = prior_weights.map_or(1.0, |w| w[i]);
                    if wi <= 0.0 {
                        continue;
                    }
                    let m = mi.max(1e-15);
                    ll += wi * (yi * m.ln() - m - lgamma(yi + 1.0));
                }
                ll
            }
            Self::Gamma => {
                for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
                    let wi = prior_weights.map_or(1.0, |w| w[i]);
                    if wi <= 0.0 {
                        continue;
                    }
                    let m = mi.max(1e-15);
                    let k = (wi / phi).max(1e-12);
                    ll += k * (k / m).ln() + (k - 1.0) * yi.ln() - k * yi / m - lgamma(k);
                }
                ll
            }
            Self::InverseGaussian => {
                for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
                    let wi = prior_weights.map_or(1.0, |w| w[i]);
                    if wi <= 0.0 {
                        continue;
                    }
                    let m = mi.max(1e-15);
                    let denom = (phi / wi.max(1e-15)).max(1e-300);
                    ll += -HALF_LN_2PI
                        - 0.5 * (denom * yi.powi(3)).ln()
                        - (yi - m).powi(2) / (2.0 * denom * m * m * yi);
                }
                ll
            }
            Self::NegativeBinomial { alpha } => {
                for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
                    let wi = prior_weights.map_or(1.0, |w| w[i]);
                    if wi <= 0.0 {
                        continue;
                    }
                    let m = mi.max(1e-15);
                    if alpha <= 1e-15 {
                        ll += wi * (yi * m.ln() - m - lgamma(yi + 1.0));
                    } else {
                        let r = 1.0 / alpha;
                        ll += wi
                            * (lgamma(yi + r) - lgamma(r) - lgamma(yi + 1.0)
                                + r * (r / (r + m)).ln()
                                + yi * (m / (r + m)).ln());
                    }
                }
                ll
            }
            Self::Tweedie { .. } | Self::QuasiPoisson | Self::QuasiBinomial => {
                let mut dev = 0.0_f64;
                for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
                    let wi = prior_weights.map_or(1.0, |w| w[i]);
                    if wi <= 0.0 {
                        continue;
                    }
                    dev += wi * self.unit_deviance(yi, mi);
                }
                -0.5 * dev / phi
            }
        }
    }

    /// Evaluate the independence quasi-log-likelihood $Q(y, \mu)$ used by Pan (2001) QIC.
    #[must_use]
    pub(crate) fn quasi_log_likelihood(&self, y: &[f64], mu: &[f64]) -> f64 {
        let mut q = 0.0_f64;
        for (&yi, &mi) in y.iter().zip(mu.iter()) {
            match *self {
                Self::Gaussian => q -= 0.5 * (yi - mi).powi(2),
                Self::Binomial | Self::QuasiBinomial => {
                    let m = mi.clamp(1e-15, 1.0 - 1e-15);
                    q += yi * m.ln() + (1.0 - yi) * (1.0 - m).ln();
                }
                Self::Poisson | Self::QuasiPoisson => {
                    let m = mi.max(1e-15);
                    q += yi * m.ln() - m;
                }
                Self::Gamma => {
                    let m = mi.max(1e-15);
                    q -= yi / m + m.ln();
                }
                Self::InverseGaussian => {
                    let m = mi.max(1e-15);
                    q += -yi / (2.0 * m * m) + 1.0 / m;
                }
                Self::NegativeBinomial { .. } | Self::Tweedie { .. } => {
                    q -= 0.5 * self.unit_deviance(yi, mi);
                }
            }
        }
        q
    }

    /// Safe initial mean vector $\mu_0$ strictly inside the valid domain for starting IRLS.
    pub(crate) fn initial_mu(&self, y: &[f64]) -> Vec<f64> {
        let y_mean = y.iter().sum::<f64>() / (y.len().max(1) as f64);
        match *self {
            Self::Gaussian => y.to_vec(),
            Self::Binomial | Self::QuasiBinomial => y
                .iter()
                .map(|&yi| ((yi + 0.5) * 0.5).clamp(0.05, 0.95))
                .collect(),
            Self::Poisson | Self::QuasiPoisson | Self::NegativeBinomial { .. } => {
                let floor = y_mean.max(0.1) * 0.1;
                y.iter()
                    .map(|&yi| (0.5 * (yi + y_mean)).max(floor).max(1e-2))
                    .collect()
            }
            Self::Gamma | Self::InverseGaussian => {
                let floor = y_mean.max(0.1) * 0.1;
                y.iter().map(|&yi| yi.max(floor).max(1e-2)).collect()
            }
            Self::Tweedie { var_power } => {
                if var_power == 0.0 {
                    y.to_vec()
                } else {
                    let floor = y_mean.abs().max(0.1) * 0.1;
                    y.iter().map(|&yi| yi.max(floor).max(1e-2)).collect()
                }
            }
        }
    }
}

/// GLM link function $g(\mu) = \eta$ with exact inverse, first derivative $d\mu/d\eta$,
/// and second derivative $d^2\mu/d\eta^2$ (used by IRLS and Delta-method marginal effects).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "link", content = "param", rename_all = "snake_case")]
pub enum GlmLink {
    /// Identity link $\eta = \mu$.
    Identity,
    /// Log link $\eta = \ln \mu$.
    Log,
    /// Logit link $\eta = \ln(\mu / (1 - \mu))$.
    Logit,
    /// Probit link $\eta = \Phi^{-1}(\mu)$.
    Probit,
    /// Complementary log-log link $\eta = \ln(-\ln(1 - \mu))$.
    CLogLog,
    /// Inverse (reciprocal) link $\eta = 1 / \mu$.
    Inverse,
    /// Inverse-squared link $\eta = 1 / \mu^2$ (canonical Inverse-Gaussian link).
    InverseSquared,
    /// Square-root link $\eta = \sqrt{\mu}$.
    Sqrt,
    /// Power link $\eta = \mu^p$ ($p \ne 0$; $p = 0$ behaves as `Log`).
    Power(f64),
}

impl GlmLink {
    /// Validate link parameter.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `Power(p)` has non-finite `p`.
    pub fn validate(&self) -> SoResult<()> {
        if let Self::Power(p) = *self
            && !p.is_finite()
        {
            return Err(SoError::NonFiniteInput {
                name: "GlmLink::Power".to_owned(),
                index: 0,
            });
        }
        Ok(())
    }

    /// Forward link $\eta = g(\mu)$.
    #[must_use]
    pub fn link(&self, mu: f64) -> f64 {
        match *self {
            Self::Identity => mu,
            Self::Log => mu.max(1e-15).ln(),
            Self::Logit => logit(mu.clamp(1e-15, 1.0 - 1e-15)),
            Self::Probit => norm_ppf(mu.clamp(1e-15, 1.0 - 1e-15)),
            Self::CLogLog => {
                let m = mu.clamp(1e-15, 1.0 - 1e-15);
                (-(-m).ln_1p()).ln()
            }
            Self::Inverse => 1.0 / mu.max(1e-15),
            Self::InverseSquared => {
                let m = mu.max(1e-15);
                1.0 / (m * m)
            }
            Self::Sqrt => mu.max(1e-15).sqrt(),
            Self::Power(p) => {
                if p == 0.0 {
                    mu.max(1e-15).ln()
                } else {
                    mu.max(1e-15).powf(p)
                }
            }
        }
    }

    /// Inverse link $\mu = g^{-1}(\eta)$.
    #[must_use]
    pub fn inv_link(&self, eta: f64) -> f64 {
        match *self {
            Self::Identity => eta,
            Self::Log => eta.clamp(-300.0, 300.0).exp(),
            Self::Logit => expit(eta).clamp(1e-15, 1.0 - 1e-15),
            Self::Probit => norm_cdf(eta).clamp(1e-15, 1.0 - 1e-15),
            Self::CLogLog => {
                let e = eta.clamp(-35.0, 3.6).exp();
                (-(-e).exp_m1()).clamp(1e-15, 1.0 - 1e-15)
            }
            Self::Inverse => 1.0 / eta,
            Self::InverseSquared => eta.powf(-0.5),
            Self::Sqrt => eta * eta,
            Self::Power(p) => {
                if p == 0.0 {
                    eta.clamp(-300.0, 300.0).exp()
                } else {
                    eta.powf(1.0 / p)
                }
            }
        }
    }

    /// First derivative of the inverse link $\frac{d\mu}{d\eta} = (g^{-1})'(\eta)$.
    #[must_use]
    pub fn dmu_deta(&self, eta: f64) -> f64 {
        self.dmu_deta_with_mean(eta, None)
    }

    /// IRLS already has the clamped inverse link for the same linear predictor.
    #[inline]
    fn dmu_deta_with_mean(&self, eta: f64, mean: Option<f64>) -> f64 {
        match *self {
            Self::Identity => 1.0,
            Self::Log | Self::Power(0.0) => mean.unwrap_or_else(|| self.inv_link(eta)),
            Self::Logit => {
                let m = mean.unwrap_or_else(|| self.inv_link(eta));
                (m * (1.0 - m)).max(1e-15)
            }
            Self::Probit => norm_pdf(eta).max(1e-15),
            Self::CLogLog => {
                let e = eta.clamp(-35.0, 3.6).exp();
                (e * (-e).exp()).max(1e-15)
            }
            Self::Inverse => -1.0 / (eta * eta),
            Self::InverseSquared => -0.5 * eta.powf(-1.5),
            Self::Sqrt => 2.0 * eta,
            Self::Power(p) => (1.0 / p) * eta.powf(1.0 / p - 1.0),
        }
    }

    /// Second derivative of the inverse link $\frac{d^2\mu}{d\eta^2}$ (for Delta-method marginal effects).
    #[must_use]
    pub fn d2mu_deta2(&self, eta: f64) -> f64 {
        match *self {
            Self::Identity => 0.0,
            Self::Log => eta.clamp(-300.0, 300.0).exp(),
            Self::Logit => {
                let m = expit(eta).clamp(1e-15, 1.0 - 1e-15);
                m * (1.0 - m) * (1.0 - 2.0 * m)
            }
            Self::Probit => -eta * norm_pdf(eta),
            Self::CLogLog => {
                let e = eta.clamp(-35.0, 3.6).exp();
                e * (-e).exp() * (1.0 - e)
            }
            Self::Inverse => 2.0 / (eta * eta * eta),
            Self::InverseSquared => 0.75 * eta.powf(-2.5),
            Self::Sqrt => 2.0,
            Self::Power(p) => {
                if p == 0.0 {
                    eta.clamp(-300.0, 300.0).exp()
                } else {
                    let inv_p = 1.0 / p;
                    inv_p * (inv_p - 1.0) * eta.powf(inv_p - 2.0)
                }
            }
        }
    }

    /// Check whether linear predictor `eta` lies inside the strictly valid link/family domain.
    #[must_use]
    pub fn is_valid_eta_for(&self, family: GlmFamily, eta: f64) -> bool {
        is_valid_eta_pair(family, *self, eta)
    }
}

/// Separate domain check for `GlmLink::Identity` against `GlmFamily`.
fn is_valid_eta_pair(family: GlmFamily, link: GlmLink, eta: f64) -> bool {
    if !eta.is_finite() {
        return false;
    }
    match link {
        GlmLink::Identity => match family {
            GlmFamily::Gaussian => true,
            GlmFamily::Binomial | GlmFamily::QuasiBinomial => eta > 1e-9 && eta < 1.0 - 1e-9,
            GlmFamily::Poisson
            | GlmFamily::QuasiPoisson
            | GlmFamily::Gamma
            | GlmFamily::InverseGaussian
            | GlmFamily::NegativeBinomial { .. } => eta > 1e-9,
            GlmFamily::Tweedie { var_power } => var_power == 0.0 || eta > 1e-9,
        },
        GlmLink::Log => eta > -50.0 && eta < 50.0,
        GlmLink::Logit | GlmLink::Probit => eta.abs() < 40.0,
        GlmLink::CLogLog => eta > -35.0 && eta < 3.6,
        GlmLink::Inverse | GlmLink::InverseSquared | GlmLink::Sqrt => eta > 1e-12,
        GlmLink::Power(p) => {
            if p == 0.0 {
                eta > -50.0 && eta < 50.0
            } else {
                eta > 1e-12
            }
        }
    }
}

/// Dispersion scale estimation method for GLM inference.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "method", content = "value", rename_all = "snake_case")]
pub enum ScaleMethod {
    /// Unit dispersion (`1.0`) for Binomial/Poisson/NB; Pearson $\chi^2 / \text{df\_resid}$ otherwise.
    #[default]
    Auto,
    /// Pearson $\chi^2 / \text{df\_resid}$.
    Pearson,
    /// Deviance $D / \text{df\_resid}$.
    Deviance,
    /// User-specified fixed positive dispersion $\phi$.
    Fixed(f64),
}

/// Configuration for [`GlmModel::fit`] and [`GlmModel::fit_formula`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlmConfig {
    /// Exponential-dispersion or quasi-likelihood family.
    pub family: GlmFamily,
    /// Link function (`None` selects the family's canonical/default link).
    pub link: Option<GlmLink>,
    /// Optional fixed offset vector added to the linear predictor $\eta = X \beta + \text{offset}$.
    pub offset: Option<Vec<f64>>,
    /// Optional non-negative prior observation weights.
    pub prior_weights: Option<Vec<f64>>,
    /// Covariance estimator kind (default `Homoskedastic`; supports `HC0`–`HC4`, `HAC`, `Clustered`, `DriscollKraay`).
    pub vcov_kind: VcovKind,
    /// Optional one-way or multi-way cluster identifiers (each vector of length `n`)
    /// used when `vcov_kind` is [`VcovKind::Clustered`].
    #[serde(default)]
    pub clusters: Option<Vec<Vec<usize>>>,
    /// Optional panel time identifiers (length `n`) used when `vcov_kind` is [`VcovKind::DriscollKraay`].
    #[serde(default)]
    pub time_ids: Option<Vec<usize>>,
    /// Dispersion scale estimation method (default `Auto`).
    pub scale_method: ScaleMethod,
    /// Underlying QR step-halving IRLS configuration.
    pub irls: IrlsConfig,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl GlmConfig {
    /// Construct a default GLM configuration for `family` using its canonical link.
    #[must_use]
    pub fn new(family: GlmFamily) -> Self {
        Self {
            family,
            link: None,
            offset: None,
            prior_weights: None,
            vcov_kind: VcovKind::Homoskedastic,
            clusters: None,
            time_ids: None,
            scale_method: ScaleMethod::Auto,
            irls: IrlsConfig::default(),
            alpha: 0.05,
        }
    }

    /// Override the link function.
    #[must_use]
    pub fn with_link(mut self, link: GlmLink) -> Self {
        self.link = Some(link);
        self
    }

    /// Attach an offset vector.
    #[must_use]
    pub fn with_offset(mut self, offset: Vec<f64>) -> Self {
        self.offset = Some(offset);
        self
    }

    /// Attach prior observation weights.
    #[must_use]
    pub fn with_prior_weights(mut self, weights: Vec<f64>) -> Self {
        self.prior_weights = Some(weights);
        self
    }

    /// Set the covariance estimator kind.
    #[must_use]
    pub fn with_vcov_kind(mut self, vcov_kind: VcovKind) -> Self {
        self.vcov_kind = vcov_kind;
        self
    }

    /// Attach one-way or multi-way cluster identifier vectors (each of length `n`).
    #[must_use]
    pub fn with_clusters(mut self, clusters: Vec<Vec<usize>>) -> Self {
        self.clusters = Some(clusters);
        self
    }

    /// Attach a single one-way cluster identifier vector of length `n`.
    #[must_use]
    pub fn with_one_way_clusters(mut self, clusters: Vec<usize>) -> Self {
        self.clusters = Some(vec![clusters]);
        self
    }

    /// Attach panel time identifiers of length `n` for Driscoll–Kraay covariance.
    #[must_use]
    pub fn with_time_ids(mut self, time_ids: Vec<usize>) -> Self {
        self.time_ids = Some(time_ids);
        self
    }
}

/// Kind of marginal effects summary (Average Marginal Effects vs. Marginal Effects at Means).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MarginalEffectKind {
    /// Average Marginal Effects: $\frac{1}{n}\sum_i \frac{\partial \mu_i}{\partial x_{ij}}$.
    Average,
    /// Marginal Effects at Means: $\left.\frac{\partial \mu}{\partial x_j}\right|_{x = \bar{x}}$.
    AtMeans,
}

/// Marginal effects table with exact Delta-method covariance, standard errors, and CIs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarginalEffectsResult {
    /// AME or MEM indicator.
    pub kind: MarginalEffectKind,
    /// Predictor column names.
    pub col_names: Vec<String>,
    /// Point estimates of marginal effects.
    pub effects: Vec<f64>,
    /// Exact Delta-method covariance matrix.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Delta-method standard errors.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Asymptotic confidence intervals.
    pub conf_int: Vec<ConfInt>,
}

impl MarginalEffectsResult {
    /// Format marginal effects as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let title = match self.kind {
            MarginalEffectKind::Average => "Average Marginal Effects (AME)",
            MarginalEffectKind::AtMeans => "Marginal Effects at Means (MEM)",
        };
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.effects,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            title,
            vec![("Method".to_owned(), "Delta Method".to_owned())],
            &coefs,
            Vec::new(),
        )
    }
}

/// Internal adapter plugging GLM family + link into `so_optim::solve_irls`.
struct GlmIrlsAdapter<'a> {
    y: &'a [f64],
    family: GlmFamily,
    link: GlmLink,
    prior_weights: Option<&'a [f64]>,
}

impl IrlsModel for GlmIrlsAdapter<'_> {
    fn working_weights_and_response(&self, eta: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)> {
        let n = eta.len();
        let mut w = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);
        for (i, (&ei, &yi)) in eta.iter().zip(self.y.iter()).enumerate() {
            if self.prior_weights.is_some_and(|pw| pw[i] <= 0.0) {
                w.push(0.0);
                z.push(0.0);
                continue;
            }
            let mu = self.link.inv_link(ei);
            let dmu = self.link.dmu_deta_with_mean(ei, Some(mu));
            let var = self.family.variance(mu).max(1e-15);
            let wi = ((dmu * dmu) / var).max(1e-15);
            let dmu_safe = if dmu.abs() < 1e-15 {
                1e-15_f64.copysign(dmu)
            } else {
                dmu
            };
            let zi = ei + (yi - mu) / dmu_safe;
            w.push(wi);
            z.push(zi);
        }
        Ok((w, z))
    }

    fn deviance(&self, eta: &[f64]) -> SoResult<f64> {
        let mut dev = 0.0_f64;
        for (i, (&ei, &yi)) in eta.iter().zip(self.y.iter()).enumerate() {
            let wi = self.prior_weights.map_or(1.0, |w| w[i]);
            if wi <= 0.0 {
                continue;
            }
            let mu = self.link.inv_link(ei);
            dev += wi * self.family.unit_deviance(yi, mu);
        }
        Ok(dev)
    }

    fn is_valid_eta(&self, eta: &[f64]) -> bool {
        eta.iter().enumerate().all(|(i, &e)| {
            self.prior_weights.is_some_and(|pw| pw[i] <= 0.0)
                || is_valid_eta_pair(self.family, self.link, e)
        })
    }
}

/// Fitted Generalized Linear Model result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlmFit {
    /// Active GLM family.
    pub family: GlmFamily,
    /// Active link function.
    pub link: GlmLink,
    /// Estimated regression coefficients $\hat{\beta}$.
    pub coefficients: Vec<f64>,
    /// Parameter covariance matrix.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Covariance estimator specification.
    pub vcov_kind: VcovKind,
    /// Standard errors.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Asymptotic confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Fitted mean responses $\hat{\mu} = g^{-1}(\hat{\eta})$.
    pub mu: Vec<f64>,
    /// Fitted linear predictor $\hat{\eta} = X \hat{\beta} + \text{offset}$.
    pub eta: Vec<f64>,
    /// Residual model deviance $D(y, \hat{\mu})$.
    pub deviance: f64,
    /// Intercept-only null deviance $D(y, \hat{\mu}_0)$.
    pub null_deviance: f64,
    /// Pearson chi-squared statistic $\sum w_i (y_i - \hat{\mu}_i)^2 / V(\hat{\mu}_i)$.
    pub pearson_chi2: f64,
    /// Estimated (or fixed) dispersion scale $\hat{\phi}$.
    pub scale: f64,
    /// Maximized log-likelihood (or quasi-log-likelihood).
    pub log_likelihood: f64,
    /// Akaike Information Criterion $\text{AIC} = -2 \ell + 2 r$.
    pub aic: f64,
    /// Bayesian Information Criterion $\text{BIC} = -2 \ell + r \ln n$.
    pub bic: f64,
    /// Signed deviance residuals $\operatorname{sgn}(y_i - \hat{\mu}_i) \sqrt{w_i d(y_i, \hat{\mu}_i)}$.
    pub deviance_residuals: Vec<f64>,
    /// Pearson residuals $\sqrt{w_i} (y_i - \hat{\mu}_i) / \sqrt{V(\hat{\mu}_i)}$.
    pub pearson_residuals: Vec<f64>,
    /// Working residuals $(y_i - \hat{\mu}_i) / g'(\hat{\eta}_i)$.
    pub working_residuals: Vec<f64>,
    /// Whether IRLS converged within tolerance.
    pub converged: bool,
    /// Number of IRLS iterations executed.
    pub iterations: usize,
    /// Numerical rank of the weighted design matrix.
    pub rank: usize,
    /// Residual degrees of freedom `n_obs - rank`.
    pub df_resid: f64,
    /// Number of observations.
    pub n_obs: usize,
    /// Predictor column names.
    pub col_names: Vec<String>,
    /// Fitted formula encoding when constructed via `fit_formula`.
    pub encoding: Option<FormulaEncoding>,
    /// Significance level retained for marginal effects.
    alpha: f64,
}

impl GlmFit {
    /// Predict linear predictor $\hat{\eta}_{\text{new}} = X_{\text{new}} \hat{\beta} + \text{offset}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or non-finite inputs.
    pub fn predict_linear(
        &self,
        x_new: MatRef<'_, f64>,
        offset: Option<&[f64]>,
    ) -> SoResult<Vec<f64>> {
        let p = self.coefficients.len();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "GlmFit::predict_linear columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let mut eta = mat_vec_mul(x_new, &self.coefficients)?;
        if let Some(off) = offset {
            if off.len() != x_new.nrows() {
                return Err(SoError::DimensionMismatch {
                    context: "GlmFit::predict_linear offset".to_owned(),
                    expected: x_new.nrows(),
                    actual: off.len(),
                });
            }
            validate_finite_slice("offset", off)?;
            for (e, &o) in eta.iter_mut().zip(off.iter()) {
                *e += o;
            }
        }
        Ok(eta)
    }

    /// Predict expected response $\hat{\mu}_{\text{new}} = g^{-1}(X_{\text{new}} \hat{\beta} + \text{offset})$.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`Self::predict_linear`].
    pub fn predict_mean(
        &self,
        x_new: MatRef<'_, f64>,
        offset: Option<&[f64]>,
    ) -> SoResult<Vec<f64>> {
        let eta = self.predict_linear(x_new, offset)?;
        Ok(eta.into_iter().map(|e| self.link.inv_link(e)).collect())
    }

    /// Compute Average Marginal Effects (AME) $\frac{1}{n} \sum_{i=1}^n g'(\hat{\eta}_i) \hat{\beta}_j$
    /// with exact analytical Delta-method standard errors, $z$-statistics, $p$-values, and CIs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x` dimensions mismatch or contain non-finite entries.
    pub fn average_marginal_effects(&self, x: MatRef<'_, f64>) -> SoResult<MarginalEffectsResult> {
        let n = x.nrows();
        let p = self.coefficients.len();
        if n == 0 || x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "GlmFit::average_marginal_effects design matrix".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("x", x)?;

        let eta = mat_vec_mul(x, &self.coefficients)?;
        let nf = n as f64;
        let mut mean_d1 = 0.0_f64;
        let mut mean_d2_x = vec![0.0_f64; p];

        for (i, &ei) in eta.iter().enumerate() {
            let d1 = self.link.dmu_deta(ei);
            let d2 = self.link.d2mu_deta2(ei);
            mean_d1 += d1;
            for (k, slot) in mean_d2_x.iter_mut().enumerate() {
                *slot += d2 * x[(i, k)];
            }
        }
        mean_d1 /= nf;
        for slot in &mut mean_d2_x {
            *slot /= nf;
        }

        let effects: Vec<f64> = self.coefficients.iter().map(|&b| mean_d1 * b).collect();
        // Exact Jacobian J[j, k] = mean_d1 * delta_{jk} + beta_j * mean(g''(eta_i) * x_{ik}).
        let jac = Mat::from_fn(p, p, |j, k| {
            let diag = if j == k { mean_d1 } else { 0.0 };
            diag + self.coefficients[j] * mean_d2_x[k]
        });

        let jv = mat_mul(jac.as_ref(), self.vcov.as_ref())?;
        let mut me_vcov = mat_mul_t(jv.as_ref(), jac.as_ref())?;
        symmetrize(&mut me_vcov);

        let std_errors = std_errors_from_vcov(me_vcov.as_ref());
        let (z_values, p_values, conf_int) = normal_inference(&effects, &std_errors, self.alpha)?;

        Ok(MarginalEffectsResult {
            kind: MarginalEffectKind::Average,
            col_names: self.col_names.clone(),
            effects,
            vcov: me_vcov,
            std_errors,
            z_values,
            p_values,
            conf_int,
        })
    }

    /// Compute Marginal Effects at Means (MEM) $g'(\bar{x}^\top \hat{\beta}) \hat{\beta}_j$
    /// with exact analytical Delta-method standard errors and confidence intervals.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x` dimensions mismatch or contain non-finite entries.
    pub fn marginal_effects_at_means(&self, x: MatRef<'_, f64>) -> SoResult<MarginalEffectsResult> {
        let n = x.nrows();
        let p = self.coefficients.len();
        if n == 0 || x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "GlmFit::marginal_effects_at_means design matrix".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("x", x)?;

        let nf = n as f64;
        let mut x_bar = vec![0.0_f64; p];
        for (j, slot) in x_bar.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for i in 0..n {
                sum += x[(i, j)];
            }
            *slot = sum / nf;
        }
        let eta_bar: f64 = x_bar
            .iter()
            .zip(self.coefficients.iter())
            .map(|(&xb, &b)| xb * b)
            .sum();
        let d1 = self.link.dmu_deta(eta_bar);
        let d2 = self.link.d2mu_deta2(eta_bar);

        let effects: Vec<f64> = self.coefficients.iter().map(|&b| d1 * b).collect();
        let jac = Mat::from_fn(p, p, |j, k| {
            let diag = if j == k { d1 } else { 0.0 };
            diag + d2 * self.coefficients[j] * x_bar[k]
        });

        let jv = mat_mul(jac.as_ref(), self.vcov.as_ref())?;
        let mut me_vcov = mat_mul_t(jv.as_ref(), jac.as_ref())?;
        symmetrize(&mut me_vcov);

        let std_errors = std_errors_from_vcov(me_vcov.as_ref());
        let (z_values, p_values, conf_int) = normal_inference(&effects, &std_errors, self.alpha)?;

        Ok(MarginalEffectsResult {
            kind: MarginalEffectKind::AtMeans,
            col_names: self.col_names.clone(),
            effects,
            vcov: me_vcov,
            std_errors,
            z_values,
            p_values,
            conf_int,
        })
    }

    /// Construct a formatted [`SummaryTable`] of GLM estimation results.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Family".to_owned(), format!("{:?}", self.family)),
            ("Link".to_owned(), format!("{:?}", self.link)),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Df Residuals".to_owned(), format!("{:.0}", self.df_resid)),
            ("Deviance".to_owned(), format!("{:.4}", self.deviance)),
            (
                "Null Deviance".to_owned(),
                format!("{:.4}", self.null_deviance),
            ),
            (
                "Pearson chi2".to_owned(),
                format!("{:.4}", self.pearson_chi2),
            ),
            (
                "Dispersion (Scale)".to_owned(),
                format!("{:.4}", self.scale),
            ),
            (
                "Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
            ("Iterations".to_owned(), format!("{}", self.iterations)),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        let mut notes = vec![format!("Covariance estimator: {}", self.vcov_kind)];
        if !self.converged {
            notes.push("Warning: IRLS did not reach convergence tolerance.".to_owned());
        }
        build_summary_table("Generalized Linear Model Results", metadata, &coefs, notes)
    }
}

/// Zero-allocation evaluation of $\eta = X \beta + \text{offset}$ into `out`.
fn compute_eta_into(x: MatRef<'_, f64>, beta: &[f64], offset: Option<&[f64]>, out: &mut [f64]) {
    if let Some(off) = offset {
        out.copy_from_slice(off);
    } else {
        out.fill(0.0);
    }
    for (j, &bj) in beta.iter().enumerate().take(x.ncols()) {
        if bj != 0.0 {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot += x[(i, j)] * bj;
            }
        }
    }
}

#[inline]
fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

#[inline]
fn ridge_deviance_penalty(beta: &[f64], config: &IrlsConfig) -> f64 {
    if config.ridge == 0.0 {
        return 0.0;
    }
    let start = usize::from(!config.penalize_first);
    let sq: f64 = beta.iter().skip(start).map(|&b| b * b).sum();
    config.ridge * sq
}

/// Build ridge-augmented QR system $[\sqrt{W} X; \sqrt{\Lambda}]$ only on QR fallback.
fn build_ridge_augmented_system(
    wx: MatRef<'_, f64>,
    wz: &[f64],
    config: &IrlsConfig,
) -> (Mat<f64>, Vec<f64>) {
    let n = wx.nrows();
    let p = wx.ncols();
    let mut wx_aug = Mat::<f64>::zeros(n + p, p);
    for j in 0..p {
        for i in 0..n {
            wx_aug[(i, j)] = wx[(i, j)];
        }
    }
    let sr = config.ridge.sqrt();
    let start = usize::from(!config.penalize_first);
    for i in start..p {
        wx_aug[(n + i, i)] = sr;
    }
    let mut wz_aug = vec![0.0_f64; n + p];
    wz_aug[..n].copy_from_slice(wz);
    (wx_aug, wz_aug)
}

/// Solve one weighted IRLS subproblem $\min_\beta \|\sqrt{W} X \beta - w_z\|_2^2 + \beta^\top \Lambda \beta$
/// via condition-guarded equilibrated Cholesky (with 1-step iterative refinement), seamlessly
/// falling back to [`ColPivQrSolver`] whenever the weighted Gram matrix is ill-conditioned.
fn solve_weighted_ls_step(
    wx: MatRef<'_, f64>,
    wz: &[f64],
    config: &IrlsConfig,
    resid_buf: &mut [f64],
) -> SoResult<(usize, Vec<f64>)> {
    let n = wx.nrows();
    let p = wx.ncols();
    let mut gram = gram_xtx(wx)?;
    let ridge_start = usize::from(!config.penalize_first);
    if config.ridge > 0.0 {
        for j in ridge_start..p {
            gram[(j, j)] += config.ridge;
        }
    }

    if let Some(eq_chol) = EquilibratedChol::try_factor(gram.as_ref()) {
        let rhs = mat_vec_mul(wx.transpose(), wz)?;
        if let Some(mut beta_cand) = eq_chol.solve(&rhs) {
            // One step of fixed-precision normal-equation refinement:
            // (W_X^T W_X + Lambda) delta = W_X^T (w_z - W_X beta) - Lambda beta.
            compute_eta_into(wx, &beta_cand, None, resid_buf);
            for (r, &wzi) in resid_buf.iter_mut().zip(wz.iter()).take(n) {
                *r = wzi - *r;
            }
            let mut dr = mat_vec_mul(wx.transpose(), resid_buf)?;
            if config.ridge > 0.0 {
                for (dr_j, &b_j) in dr.iter_mut().zip(beta_cand.iter()).skip(ridge_start) {
                    *dr_j -= config.ridge * b_j;
                }
            }
            if let Some(delta) = eq_chol.solve(&dr) {
                let mut refined = Vec::with_capacity(p);
                let mut all_finite = true;
                for (&b, &d) in beta_cand.iter().zip(delta.iter()) {
                    let v = b + d;
                    if !v.is_finite() {
                        all_finite = false;
                        break;
                    }
                    refined.push(v);
                }
                if all_finite {
                    beta_cand = refined;
                }
            }
            return Ok((p, beta_cand));
        }
    }

    // Seamless rank-revealing QR fallback on ill-conditioned or rank-deficient steps.
    if config.ridge > 0.0 {
        let (wx_aug, wz_aug) = build_ridge_augmented_system(wx, wz, config);
        let qr = ColPivQrSolver::factor(wx_aug.as_ref(), None)?;
        let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(&wz_aug))?.as_ref());
        Ok((qr.rank(), beta))
    } else {
        let qr = ColPivQrSolver::factor(wx, None)?;
        let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(wz))?.as_ref());
        Ok((qr.rank(), beta))
    }
}

/// Unified output of both the tall-skinny equilibrated Cholesky IRLS fast path and the
/// general `so_optim::solve_irls` QR path.
struct GlmIrlsOutput {
    beta: Vec<f64>,
    eta: Vec<f64>,
    working_weights: Vec<f64>,
    deviance: f64,
    iterations: usize,
    rank: usize,
    converged: bool,
    xtwx_pinv: Option<Mat<f64>>,
    hat_diag: Option<Vec<f64>>,
}

/// Condition-guarded equilibrated Cholesky IRLS engine for well-conditioned tall-skinny
/// GLMs ($p \ge 2, n \ge 4 p$) with automatic per-iteration [`ColPivQrSolver`] fallback.
fn solve_glm_irls_fast(
    adapter: &GlmIrlsAdapter<'_>,
    x: MatRef<'_, f64>,
    beta_init: &[f64],
    offset: Option<&[f64]>,
    config: &IrlsConfig,
    need_hat_diag: bool,
) -> SoResult<GlmIrlsOutput> {
    config.validate()?;
    let n = x.nrows();
    let p = x.ncols();
    let prior_weights = adapter.prior_weights;
    validate_finite_mat("x", x)?;
    validate_finite_slice("beta_init", beta_init)?;

    let mut beta = beta_init.to_vec();
    let mut eta = vec![0.0_f64; n];
    compute_eta_into(x, &beta, offset, &mut eta);
    if !adapter.is_valid_eta(&eta) {
        return Err(SoError::InvalidInput(
            "solve_irls: initial beta produces invalid linear predictor eta".to_owned(),
        ));
    }

    let mut dev = adapter.deviance(&eta)?;
    if !dev.is_finite() {
        return Err(SoError::NumericalInstability(
            "solve_irls: initial deviance is non-finite".to_owned(),
        ));
    }
    let mut dev_pen = dev + ridge_deviance_penalty(&beta, config);

    let mut wx = Mat::<f64>::zeros(n, p);
    let mut wz = vec![0.0_f64; n];
    let mut resid_buf = vec![0.0_f64; n];
    let mut combined_w = vec![0.0_f64; n];
    let mut sqrt_w = vec![0.0_f64; n];
    let mut delta = vec![0.0_f64; p];
    let mut beta_try = vec![0.0_f64; p];
    let mut eta_try = vec![0.0_f64; n];
    let mut actual_step = vec![0.0_f64; p];

    let mut iterations = 0usize;
    let mut converged = false;
    let mut last_rank = 0usize;

    for iter in 0..config.max_iter {
        iterations = iter + 1;

        for i in 0..n {
            let pw = prior_weights.map_or(1.0, |v| v[i]);
            if pw <= 0.0 {
                combined_w[i] = 0.0;
                sqrt_w[i] = 0.0;
                wz[i] = 0.0;
                continue;
            }
            let ei = eta[i];
            let yi = adapter.y[i];
            let mu = adapter.link.inv_link(ei);
            let dmu = adapter.link.dmu_deta_with_mean(ei, Some(mu));
            let var = adapter.family.variance(mu).max(1e-15);
            let ww = ((dmu * dmu) / var).max(1e-15);
            let dmu_safe = if dmu.abs() < 1e-15 {
                1e-15_f64.copysign(dmu)
            } else {
                dmu
            };
            let zi = ei + (yi - mu) / dmu_safe;
            if !ww.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "working_weights".to_owned(),
                    index: i,
                });
            }
            if !zi.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "working_response".to_owned(),
                    index: i,
                });
            }
            let cw = ww * pw;
            let sw = cw.sqrt();
            let off = offset.map_or(0.0, |o| o[i]);
            combined_w[i] = cw;
            sqrt_w[i] = sw;
            wz[i] = sw * (zi - off);
        }

        for j in 0..p {
            for (i, &sw) in sqrt_w.iter().enumerate() {
                wx[(i, j)] = sw * x[(i, j)];
            }
        }

        let (step_rank, beta_cand) =
            solve_weighted_ls_step(wx.as_ref(), &wz, config, &mut resid_buf)?;
        last_rank = step_rank;

        for ((d, &bc), &bo) in delta.iter_mut().zip(beta_cand.iter()).zip(beta.iter()) {
            *d = bc - bo;
        }

        // Exact step-halving safeguard matching `so_optim::solve_irls`.
        let mut step = 1.0_f64;
        let mut accepted: Option<(f64, f64)> = None;
        let wiggle = 1e-12 * dev_pen.abs().max(1.0);

        for _ in 0..=config.max_step_halving {
            for ((bt, &bo), &di) in beta_try.iter_mut().zip(beta.iter()).zip(delta.iter()) {
                *bt = bo + step * di;
            }
            compute_eta_into(x, &beta_try, offset, &mut eta_try);
            if adapter.is_valid_eta(&eta_try)
                && let Ok(d_try) = adapter.deviance(&eta_try)
                && d_try.is_finite()
            {
                let d_pen_try = d_try + ridge_deviance_penalty(&beta_try, config);
                if d_pen_try <= dev_pen + wiggle {
                    accepted = Some((d_try, d_pen_try));
                    break;
                }
            }
            step *= 0.5;
        }

        let Some((dev_new, dev_pen_new)) = accepted else {
            let rel_delta = inf_norm(&delta) / (inf_norm(&beta) + 1.0);
            converged = rel_delta <= config.tol;
            break;
        };

        for ((as_i, &bt), &bo) in actual_step.iter_mut().zip(beta_try.iter()).zip(beta.iter()) {
            *as_i = bt - bo;
        }
        let rel_dev = (dev_pen - dev_pen_new).abs() / (dev_pen_new.abs() + 0.1);
        let rel_step = inf_norm(&actual_step) / (inf_norm(&beta_try) + 1.0);

        beta.copy_from_slice(&beta_try);
        eta.copy_from_slice(&eta_try);
        dev = dev_new;
        dev_pen = dev_pen_new;

        if rel_dev <= config.tol && rel_step <= config.tol {
            converged = true;
            break;
        }
    }

    // Recompute terminal working weights, (X^T W X + Lambda)^+, and optional hat diagonal.
    let mut xtwx_pinv = None;
    let mut hat_diag = None;
    let mut terminal_valid = true;
    for i in 0..n {
        let pw = prior_weights.map_or(1.0, |v| v[i]);
        if pw <= 0.0 {
            combined_w[i] = 0.0;
            sqrt_w[i] = 0.0;
            continue;
        }
        let ei = eta[i];
        let yi = adapter.y[i];
        let mu = adapter.link.inv_link(ei);
        let dmu = adapter.link.dmu_deta_with_mean(ei, Some(mu));
        let var = adapter.family.variance(mu).max(1e-15);
        let ww = ((dmu * dmu) / var).max(1e-15);
        let dmu_safe = if dmu.abs() < 1e-15 {
            1e-15_f64.copysign(dmu)
        } else {
            dmu
        };
        let zi = ei + (yi - mu) / dmu_safe;
        if !ww.is_finite() || ww < 0.0 || !zi.is_finite() {
            terminal_valid = false;
            break;
        }
        let cw = ww * pw;
        combined_w[i] = cw;
        sqrt_w[i] = cw.sqrt();
    }

    if terminal_valid {
        for j in 0..p {
            for (i, &sw) in sqrt_w.iter().enumerate() {
                wx[(i, j)] = sw * x[(i, j)];
            }
        }

        let gram_unpen = gram_xtx(wx.as_ref())?;
        if config.ridge == 0.0 {
            let mut resolved = false;
            if let Some(eq_chol) = EquilibratedChol::try_factor(gram_unpen.as_ref())
                && let Some(inv) = eq_chol.inverse()
            {
                let h_opt = if need_hat_diag {
                    eq_chol
                        .lower_inverse()
                        .map(|li| compute_hat_diag_from_lower_inv(wx.as_ref(), li.as_ref()))
                } else {
                    None
                };
                if !need_hat_diag || h_opt.is_some() {
                    last_rank = p;
                    xtwx_pinv = Some(inv);
                    hat_diag = h_opt;
                    resolved = true;
                }
            }
            if !resolved {
                let qr = ColPivQrSolver::factor(wx.as_ref(), None)?;
                last_rank = qr.rank();
                xtwx_pinv = qr.xtx_pinv().ok();
                if need_hat_diag {
                    hat_diag = Some(qr.hat_diag()?);
                }
            }
        } else {
            let mut gram_pen = gram_unpen.clone();
            let ridge_start = usize::from(!config.penalize_first);
            for j in ridge_start..p {
                gram_pen[(j, j)] += config.ridge;
            }
            if let Some(eq_chol) = EquilibratedChol::try_factor(gram_pen.as_ref())
                && let Some(inv) = eq_chol.inverse()
            {
                last_rank = p;
                xtwx_pinv = Some(inv);
            } else {
                let (wx_aug, _) = build_ridge_augmented_system(wx.as_ref(), &wz, config);
                if let Ok(qr) = ColPivQrSolver::factor(wx_aug.as_ref(), None) {
                    last_rank = qr.rank();
                    xtwx_pinv = qr.xtx_pinv().ok();
                }
            }

            if need_hat_diag {
                hat_diag = Some(
                    if let Some(li) = EquilibratedChol::try_factor(gram_unpen.as_ref())
                        .and_then(|c| c.lower_inverse())
                    {
                        compute_hat_diag_from_lower_inv(wx.as_ref(), li.as_ref())
                    } else {
                        ColPivQrSolver::factor(wx.as_ref(), None)?.hat_diag()?
                    },
                );
            }
        }
    }

    Ok(GlmIrlsOutput {
        beta,
        eta,
        working_weights: combined_w,
        deviance: dev,
        iterations,
        rank: last_rank,
        converged,
        xtwx_pinv,
        hat_diag,
    })
}

/// Compute safe initial coefficients $\beta_0$ whose linear predictor $\eta_0 = X \beta_0 + \text{offset}$
/// lies strictly inside the valid domain of `(family, link)`.
fn compute_initial_beta(
    x: MatRef<'_, f64>,
    y: &[f64],
    family: GlmFamily,
    link: GlmLink,
    offset: Option<&[f64]>,
) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();

    // Factor X once: use equilibrated Cholesky on tall-skinny well-conditioned X, else ColPivQR.
    let eq_chol = if p >= 2 && n >= 4 * p {
        let gram = gram_xtx(x)?;
        EquilibratedChol::try_factor(gram.as_ref())
    } else {
        None
    };
    let qr_fallback = if eq_chol.is_none() {
        Some(ColPivQrSolver::factor(x, None)?)
    } else {
        None
    };

    let mut eta_check = vec![0.0_f64; n];
    let mut try_project = |target: &[f64]| -> SoResult<Option<Vec<f64>>> {
        if !target.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }
        let beta = if let Some(ref chol) = eq_chol {
            let rhs = mat_vec_mul(x.transpose(), target)?;
            let Some(beta) = chol.solve(&rhs) else {
                return Ok(None);
            };
            beta
        } else {
            let Some(qr) = qr_fallback.as_ref() else {
                return Ok(None);
            };
            let b_col = qr.solve_ls(col_ref_from_slice(target))?;
            col_to_vec(b_col.as_ref())
        };
        compute_eta_into(x, &beta, offset, &mut eta_check);
        Ok(
            if eta_check
                .iter()
                .all(|&e| is_valid_eta_pair(family, link, e))
            {
                Some(beta)
            } else {
                None
            },
        )
    };

    // Try projecting link(mu_0) - offset onto column space of X.
    let mu0 = family.initial_mu(y);
    let eta_target: Vec<f64> = mu0
        .iter()
        .enumerate()
        .map(|(i, &m)| link.link(m) - offset.map_or(0.0, |o| o[i]))
        .collect();
    if let Some(beta) = try_project(&eta_target)? {
        return Ok(beta);
    }

    // Fallback: project constant mean link(y_bar) onto X, or zero vector if valid.
    let y_mean = y.iter().sum::<f64>() / (n.max(1) as f64);
    let safe_m = match family {
        GlmFamily::Binomial | GlmFamily::QuasiBinomial => y_mean.clamp(0.05, 0.95),
        GlmFamily::Gaussian => y_mean,
        _ => y_mean.max(0.1),
    };
    let c_eta = link.link(safe_m);
    let const_target: Vec<f64> = (0..n)
        .map(|i| c_eta - offset.map_or(0.0, |o| o[i]))
        .collect();
    if let Some(beta) = try_project(&const_target)? {
        return Ok(beta);
    }

    Ok(vec![0.0_f64; p])
}

/// Compute intercept-only null deviance (respecting offset and prior weights).
fn compute_null_deviance(
    y: &[f64],
    family: GlmFamily,
    link: GlmLink,
    offset: Option<&[f64]>,
    prior_weights: Option<&[f64]>,
    irls_cfg: &IrlsConfig,
) -> SoResult<f64> {
    let n = y.len();
    if offset.is_none() {
        let mut w_sum = 0.0_f64;
        let mut wy_sum = 0.0_f64;
        for (i, &yi) in y.iter().enumerate() {
            let wi = prior_weights.map_or(1.0, |w| w[i]);
            w_sum += wi;
            wy_sum += wi * yi;
        }
        let mu0 = if w_sum > 0.0 { wy_sum / w_sum } else { 0.0 };
        let mut dev = 0.0_f64;
        for (i, &yi) in y.iter().enumerate() {
            let wi = prior_weights.map_or(1.0, |w| w[i]);
            if wi <= 0.0 {
                continue;
            }
            dev += wi * family.unit_deviance(yi, mu0);
        }
        return Ok(dev);
    }

    let active_rows: Vec<usize> = match prior_weights {
        Some(pw) => (0..n).filter(|&i| pw[i] > 0.0).collect(),
        None => (0..n).collect(),
    };
    let x_null = Mat::from_fn(n, 1, |_, _| 1.0);
    let b0 = if active_rows.len() < n && !active_rows.is_empty() {
        let x_act = Mat::from_fn(active_rows.len(), 1, |_, _| 1.0);
        let y_act: Vec<f64> = active_rows.iter().map(|&i| y[i]).collect();
        let off_act: Option<Vec<f64>> = offset.map(|o| active_rows.iter().map(|&i| o[i]).collect());
        compute_initial_beta(x_act.as_ref(), &y_act, family, link, off_act.as_deref())
    } else {
        compute_initial_beta(x_null.as_ref(), y, family, link, offset)
    }?;
    let adapter = GlmIrlsAdapter {
        y,
        family,
        link,
        prior_weights,
    };
    Ok(solve_irls(
        &adapter,
        x_null.as_ref(),
        &b0,
        offset,
        prior_weights,
        irls_cfg,
    )?
    .deviance)
}

/// Generalized Linear Model estimator backed by QR step-halving IRLS.
#[derive(Debug, Clone, Copy, Default)]
pub struct GlmModel;

impl GlmModel {
    /// Fit a Generalized Linear Model on design matrix `x` ($n \times p$) and response `y`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs, family/link domain, weights, offsets, or configuration are invalid.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &GlmConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<GlmFit> {
        let (_, p) = validate_xy("GlmModel::fit", x, y)?;
        config.family.validate()?;
        config.family.validate_response(y)?;
        let link = config.link.unwrap_or_else(|| config.family.default_link());
        link.validate()?;
        if let ScaleMethod::Fixed(s) = config.scale_method {
            validate_positive("ScaleMethod::Fixed", s)?;
        }
        let names = resolve_col_names(p, col_names)?;
        Self::fit_inner(x, y, config, link, names, None)
    }

    /// Parse a Wilkinson–Rogers formula (including any `offset(...)` terms), materialize it
    /// against `table`, and fit a GLM.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on formula errors, missing response, or GLM estimation errors.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        missing: MissingPolicy,
        config: &GlmConfig,
    ) -> SoResult<GlmFit> {
        let parsed = Formula::parse(formula)?;
        let dm = parsed.materialize(table, missing)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError(
                "GlmModel::fit_formula requires a two-sided formula with a response variable"
                    .to_owned(),
            )
        })?;
        let y = col_to_vec(y_col.as_ref());
        let mut cfg = config.clone();
        if cfg.offset.is_none() && dm.offset.is_some() {
            cfg.offset = dm.offset;
        }
        cfg.family.validate()?;
        cfg.family.validate_response(&y)?;
        let link = cfg.link.unwrap_or_else(|| cfg.family.default_link());
        link.validate()?;
        if let ScaleMethod::Fixed(s) = cfg.scale_method {
            validate_positive("ScaleMethod::Fixed", s)?;
        }
        Self::fit_inner(
            dm.x.as_ref(),
            &y,
            &cfg,
            link,
            dm.col_names,
            Some(dm.encoding),
        )
    }

    fn fit_inner(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &GlmConfig,
        link: GlmLink,
        col_names: Vec<String>,
        encoding: Option<FormulaEncoding>,
    ) -> SoResult<GlmFit> {
        let n = x.nrows();
        let p = x.ncols();
        let offset = config.offset.as_deref();
        let prior_weights = config.prior_weights.as_deref();

        if let Some(off) = offset {
            if off.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "GlmModel::fit offset".to_owned(),
                    expected: n,
                    actual: off.len(),
                });
            }
            validate_finite_slice("offset", off)?;
        }
        if let Some(pw) = prior_weights {
            if pw.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "GlmModel::fit prior_weights".to_owned(),
                    expected: n,
                    actual: pw.len(),
                });
            }
            validate_finite_slice("prior_weights", pw)?;
            for (idx, &w) in pw.iter().enumerate() {
                if w < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "GlmModel::fit: prior weight at index {idx} is negative ({w})"
                    )));
                }
            }
        }

        let active_rows: Vec<usize> = match prior_weights {
            Some(pw) => (0..n).filter(|&i| pw[i] > 0.0).collect(),
            None => (0..n).collect(),
        };
        let n_act = active_rows.len();
        if n_act == 0 {
            return Err(SoError::InsufficientObservations {
                context: "GlmModel::fit active observations".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        let beta_init = if n_act < n {
            let x_act = Mat::from_fn(n_act, p, |r, j| x[(active_rows[r], j)]);
            let y_act: Vec<f64> = active_rows.iter().map(|&i| y[i]).collect();
            let off_act: Option<Vec<f64>> =
                offset.map(|o| active_rows.iter().map(|&i| o[i]).collect());
            compute_initial_beta(
                x_act.as_ref(),
                &y_act,
                config.family,
                link,
                off_act.as_deref(),
            )
        } else {
            compute_initial_beta(x, y, config.family, link, offset)
        }?;
        let adapter = GlmIrlsAdapter {
            y,
            family: config.family,
            link,
            prior_weights,
        };
        let need_hat_diag = matches!(
            config.vcov_kind,
            VcovKind::HC2 | VcovKind::HC3 | VcovKind::HC4
        );
        let irls_res = if p >= 2 && n >= 4 * p {
            solve_glm_irls_fast(&adapter, x, &beta_init, offset, &config.irls, need_hat_diag)?
        } else {
            let res = solve_irls(&adapter, x, &beta_init, offset, prior_weights, &config.irls)?;
            GlmIrlsOutput {
                beta: res.beta,
                eta: res.eta,
                working_weights: res.working_weights,
                deviance: res.deviance,
                iterations: res.iterations,
                rank: res.rank,
                converged: res.converged,
                xtwx_pinv: res.xtwx_pinv,
                hat_diag: None,
            }
        };

        let rank = irls_res.rank;
        if rank == 0 {
            return Err(SoError::SingularMatrix(
                "GlmModel::fit: weighted design matrix has numerical rank 0".to_owned(),
            ));
        }

        // Enforce unpenalized Fisher rank & Binomial/QuasiBinomial separation guards
        // BEFORE convergence failure so complete/quasi separation always raises
        // NumericalInstability deterministically (enabling caller ridge fallbacks).
        if config.irls.ridge == 0.0 {
            let x_act = Mat::from_fn(n_act, p, |r, j| x[(active_rows[r], j)]);
            let (qr0, scales0, _is_zero0, x_act_eq) =
                crate::utils::factor_equilibrated_qr_mat(x_act.as_ref(), n_act)?;
            let rank_x0 = qr0.rank();
            if rank < rank_x0 {
                return Err(SoError::NumericalInstability(format!(
                    "GlmModel::fit: Fisher working weights collapsed design rank ({rank} < {rank_x0}); possible separation"
                )));
            }

            if matches!(
                config.family,
                GlmFamily::Binomial | GlmFamily::QuasiBinomial
            ) {
                let mut max_abs_lin = 0.0_f64;
                let mut all_binary = true;
                let mut all_separated = true;
                for &i in &active_rows {
                    let off = offset.map_or(0.0, |o| o[i]);
                    let lin = irls_res.eta[i] - off;
                    max_abs_lin = max_abs_lin.max(lin.abs());
                    let yi = y[i];
                    if yi == 1.0 {
                        if lin < -1e-9 {
                            all_separated = false;
                        }
                    } else if yi == 0.0 {
                        if lin > 1e-9 {
                            all_separated = false;
                        }
                    } else {
                        all_binary = false;
                        all_separated = false;
                    }
                }
                // Albert & Anderson (1984) exact separating-hyperplane certificate for pure
                // binary monotone links: if every active observation lies on the correct side
                // of X beta = 0 (with non-zero linear predictor), no finite MLE exists.
                if all_binary
                    && all_separated
                    && max_abs_lin > 1e-6
                    && matches!(link, GlmLink::Logit | GlmLink::Probit | GlmLink::CLogLog)
                {
                    return Err(SoError::NumericalInstability(format!(
                        "GlmModel::fit: complete or quasi-complete separation detected (exact separating hyperplane, max |eta - offset| = {max_abs_lin:.2})"
                    )));
                }
                if max_abs_lin >= 20.0 || !irls_res.converged {
                    // Check true unfloored Fisher curvature ratio sigma_r(W^{1/2} X_eq) / sigma_r(X_eq)
                    // at index r = rank_x0 - 1 (without the 1e-15 inv_link/dmu_deta clamp) so
                    // converged aliased designs and interior outliers stay allowed while
                    // complete/quasi-complete separation fails loudly.
                    let wx_act_eq = Mat::from_fn(n_act, p, |r, c| {
                        let i = active_rows[r];
                        let ei = irls_res.eta[i];
                        let ww_true = match link {
                            GlmLink::Logit => {
                                let p1 = expit(ei);
                                let p0 = expit(-ei);
                                p1 * p0
                            }
                            GlmLink::Probit => {
                                let ln_w = -ei * ei
                                    - (2.0 * std::f64::consts::PI).ln()
                                    - log_ndtr(ei)
                                    - log_norm_sf(ei);
                                if ln_w.is_finite() && ln_w > -745.0 {
                                    ln_w.exp()
                                } else {
                                    0.0
                                }
                            }
                            GlmLink::CLogLog => {
                                if ei > 30.0 || ei < -300.0 {
                                    0.0
                                } else {
                                    let e = ei.exp();
                                    let denom = -(-e).exp_m1();
                                    if denom > 0.0 {
                                        (e * e * (-e).exp()) / denom
                                    } else {
                                        0.0
                                    }
                                }
                            }
                            _ => {
                                let mi = link.inv_link(ei);
                                let dmu = link.dmu_deta_with_mean(ei, Some(mi));
                                let var = config.family.variance(mi);
                                if var > 0.0 && dmu.is_finite() {
                                    (dmu * dmu) / var
                                } else {
                                    0.0
                                }
                            }
                        };
                        let pw = prior_weights.map_or(1.0, |w| w[i]);
                        (ww_true * pw).max(0.0).sqrt() * x_act_eq[(r, c)]
                    });
                    let svd0 = SvdSolver::factor_thin(x_act_eq.as_ref())?;
                    let svdw = SvdSolver::factor_thin(wx_act_eq.as_ref())?;
                    let s0_min = svd0
                        .singular_values()
                        .get(rank_x0 - 1)
                        .copied()
                        .unwrap_or(0.0);
                    let sw_min = svdw
                        .singular_values()
                        .get(rank_x0 - 1)
                        .copied()
                        .unwrap_or(0.0);
                    let beta_eq_inf = irls_res
                        .beta
                        .iter()
                        .zip(scales0.iter())
                        .fold(0.0_f64, |acc, (&b, &s)| acc.max((b * s).abs()));
                    if s0_min > 0.0
                        && (!sw_min.is_finite() || sw_min <= 1e-5 * s0_min || beta_eq_inf > 200.0)
                    {
                        return Err(SoError::NumericalInstability(format!(
                            "GlmModel::fit: complete or quasi-complete separation detected (Fisher sigma_W/sigma_0 = {:.3e}, max |eta| = {max_abs_lin:.2})",
                            sw_min / s0_min
                        )));
                    }
                }
            }
        }

        if !irls_res.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "GLM IRLS".to_owned(),
                iterations: irls_res.iterations,
                detail: format!(
                    "GLM IRLS failed to converge within {} iterations",
                    config.irls.max_iter
                ),
            });
        }

        let df_resid = ((n_act as f64) - (rank as f64)).max(0.0);
        let mu: Vec<f64> = irls_res.eta.iter().map(|&e| link.inv_link(e)).collect();

        let mut pearson_chi2 = 0.0_f64;
        let mut deviance_residuals = Vec::with_capacity(n);
        let mut pearson_residuals = Vec::with_capacity(n);
        let mut working_residuals = Vec::with_capacity(n);

        for i in 0..n {
            let wi = prior_weights.map_or(1.0, |w| w[i]);
            if wi <= 0.0 {
                pearson_residuals.push(0.0);
                deviance_residuals.push(0.0);
                working_residuals.push(0.0);
                continue;
            }
            let yi = y[i];
            let mi = mu[i];
            let ei = irls_res.eta[i];
            let var = config.family.variance(mi).max(1e-15);
            let diff = yi - mi;
            let p_res = wi.sqrt() * diff / var.sqrt();
            pearson_chi2 += p_res * p_res;
            pearson_residuals.push(p_res);

            let d_unit = (wi * config.family.unit_deviance(yi, mi)).max(0.0);
            let sign = if diff < 0.0 { -1.0 } else { 1.0 };
            deviance_residuals.push(sign * d_unit.sqrt());

            let dmu = link.dmu_deta_with_mean(ei, Some(mi));
            let dmu_safe = if dmu.abs() < 1e-15 {
                1e-15_f64.copysign(dmu)
            } else {
                dmu
            };
            working_residuals.push(diff / dmu_safe);
        }

        let scale = match config.scale_method {
            ScaleMethod::Auto => {
                if config.family.has_unit_dispersion() {
                    1.0
                } else if df_resid > 0.0 {
                    pearson_chi2 / df_resid
                } else {
                    1.0
                }
            }
            ScaleMethod::Pearson => {
                if df_resid > 0.0 {
                    pearson_chi2 / df_resid
                } else {
                    1.0
                }
            }
            ScaleMethod::Deviance => {
                if df_resid > 0.0 {
                    irls_res.deviance / df_resid
                } else {
                    1.0
                }
            }
            ScaleMethod::Fixed(s) => s,
        };

        let bread = irls_res
            .xtwx_pinv
            .unwrap_or_else(|| Mat::<f64>::zeros(p, p));

        let vcov = if matches!(config.vcov_kind, VcovKind::Homoskedastic) {
            let mut v = Mat::from_fn(p, p, |i, j| scale * bread[(i, j)]);
            symmetrize(&mut v);
            v
        } else {
            // Exact GLM score vectors: s_i = w_i * (y_i - mu_i) / V(mu_i) * g'(eta_i) * x_i.
            // For non-HAC estimators, slice to active rows (prior_w > 0) so zero-weight rows
            // and dead zero-weight clusters never distort HC1/HC4/Cluster finite-sample scaling.
            let slice_active = n_act < n && !matches!(config.vcov_kind, VcovKind::HAC { .. });
            let row_indices: Vec<usize> = if slice_active {
                active_rows.clone()
            } else {
                (0..n).collect()
            };
            let n_v = row_indices.len();
            let scores = Mat::from_fn(n_v, p, |r, j| {
                let i = row_indices[r];
                let wi = prior_weights.map_or(1.0, |w| w[i]);
                let mi = mu[i];
                let dmu = link.dmu_deta_with_mean(irls_res.eta[i], Some(mi));
                let var = config.family.variance(mi).max(1e-15);
                wi * (y[i] - mi) * (dmu / var) * x[(i, j)]
            });
            // Reuse equilibrated Cholesky hat diagonal when available; otherwise QR fallback.
            let full_hat = if need_hat_diag {
                if let Some(hat) = irls_res.hat_diag {
                    Some(hat)
                } else {
                    let wx = Mat::from_fn(n, p, |i, j| {
                        irls_res.working_weights[i].max(0.0).sqrt() * x[(i, j)]
                    });
                    Some(ColPivQrSolver::factor(wx.as_ref(), None)?.hat_diag()?)
                }
            } else {
                None
            };
            let hat_diag: Option<Vec<f64>> = full_hat.map(|h| {
                if slice_active {
                    row_indices.iter().map(|&i| h[i]).collect()
                } else {
                    h
                }
            });
            let mut req = VcovRequest::new(config.vcov_kind, df_resid).with_sigma2(scale);
            if let Some(ref h) = hat_diag {
                req = req.with_hat_diag(h);
            }
            let active_clusters: Vec<Vec<usize>> = if slice_active {
                config
                    .clusters
                    .as_ref()
                    .map(|ways| {
                        ways.iter()
                            .map(|w| row_indices.iter().map(|&i| w[i]).collect())
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let active_tids: Vec<usize> = if slice_active {
                config
                    .time_ids
                    .as_ref()
                    .map(|tids| row_indices.iter().map(|&i| tids[i]).collect())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            if let Some(ref ways) = config.clusters {
                let src = if slice_active { &active_clusters } else { ways };
                if src.len() == 1 {
                    req = req.with_cluster(ClusterSpec::OneWay(&src[0]));
                } else if !src.is_empty() {
                    let refs: Vec<&[usize]> = src.iter().map(Vec::as_slice).collect();
                    req = req.with_cluster(ClusterSpec::MultiWay(refs));
                }
            } else if let Some(ref tids) = config.time_ids {
                let lags = match config.vcov_kind {
                    VcovKind::DriscollKraay { lags } => lags,
                    _ => None,
                };
                let tid_slice = if slice_active {
                    active_tids.as_slice()
                } else {
                    tids.as_slice()
                };
                req = req.with_cluster(ClusterSpec::DriscollKraay {
                    time_ids: tid_slice,
                    lags,
                });
            }
            compute_sandwich_vcov(bread.as_ref(), scores.as_ref(), &req)?
        };

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, conf_int) =
            normal_inference(&irls_res.beta, &std_errors, config.alpha)?;

        let null_deviance =
            compute_null_deviance(y, config.family, link, offset, prior_weights, &config.irls)?;
        let log_likelihood = config.family.log_likelihood(y, &mu, prior_weights, scale);
        let rf = rank as f64;
        let aic = -2.0 * log_likelihood + 2.0 * rf;
        let bic = -2.0 * log_likelihood + (n_act as f64).ln() * rf;

        Ok(GlmFit {
            family: config.family,
            link,
            coefficients: irls_res.beta,
            vcov,
            vcov_kind: config.vcov_kind,
            std_errors,
            z_values,
            p_values,
            conf_int,
            mu,
            eta: irls_res.eta,
            deviance: irls_res.deviance,
            null_deviance,
            pearson_chi2,
            scale,
            log_likelihood,
            aic,
            bic,
            deviance_residuals,
            pearson_residuals,
            working_residuals,
            converged: irls_res.converged,
            iterations: irls_res.iterations,
            rank,
            df_resid,
            n_obs: n,
            col_names,
            encoding,
            alpha: config.alpha,
        })
    }
}

#[cfg(test)]
mod derivative_tests {
    use super::*;

    #[test]
    fn cached_inverse_link_derivatives_preserve_bits_at_extreme_predictors() {
        use GlmLink::*;
        for eta in [
            f64::NEG_INFINITY,
            -f64::MAX,
            -301.0,
            -300.0,
            -35.0,
            -34.0,
            -1.25,
            -0.0,
            0.0,
            f64::from_bits(1),
            0.125,
            3.6,
            34.0,
            35.0,
            300.0,
            301.0,
            f64::MAX,
            f64::INFINITY,
        ] {
            let m = expit(eta).clamp(1e-15, 1.0 - 1e-15);
            let log_mean = eta.clamp(-300.0, 300.0).exp();
            let e = eta.clamp(-35.0, 3.6).exp();
            for (link, expected) in [
                (Identity, 1.0),
                (Log, log_mean),
                (Logit, (m * (1.0 - m)).max(1e-15)),
                (Probit, norm_pdf(eta).max(1e-15)),
                (CLogLog, (e * (-e).exp()).max(1e-15)),
                (Inverse, -1.0 / (eta * eta)),
                (InverseSquared, -0.5 * eta.powf(-1.5)),
                (Sqrt, 2.0 * eta),
                (Power(0.0), log_mean),
                (Power(-0.0), log_mean),
                (Power(0.5), 2.0 * eta.powf(1.0)),
                (Power(-2.0), -0.5 * eta.powf(-1.5)),
            ] {
                let cached = link.dmu_deta_with_mean(eta, Some(link.inv_link(eta)));
                for actual in [link.dmu_deta(eta), cached] {
                    assert_eq!(actual.to_bits(), expected.to_bits(), "{link:?}, eta={eta}");
                }
            }
        }
    }
}
