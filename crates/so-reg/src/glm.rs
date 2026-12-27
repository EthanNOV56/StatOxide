//! Generalized Linear Models (GLM) powered by condition-guarded equilibrated Cholesky IRLS
//! with automatic column-equilibrated QR fallback (`so_optim::solve_irls`), supporting
//! exponential & quasi-likelihood families, canonical & non-canonical link functions,
//! offsets, prior weights, robust sandwich covariances, and Delta-method AME/MEM marginal effects.

#[cfg(test)]
use std::cell::Cell;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_autodiff::HyperDual;
use so_core::{
    CoefficientRow, ConfInt, FitDiagnostics, MissingPolicy, OwnedColumn, SoError, SoResult,
    SummaryTable, Table, TableView, TabularFit, VcovKind, WeightKind, Weights,
    validate_finite_slice, validate_positive,
};
use so_formula::{Factor, Formula, FormulaEncoding};
use so_infer::{
    DifferentiablePredictor, HypothesisTarget, PredictScale, SingleIndexPredictor, SlopeKind,
};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, Par, ProductWorkspace, SvdSolver, col_ref_from_slice, col_to_vec,
    compensated_gemv_t_into, get_global_parallelism, gram_xtx, inf_norm, map_error, mat_mul,
    mat_mul_t, mat_vec_mul, mat_vec_mul_into, mat_vec_update, two_sum, validate_finite_mat,
};
use so_optim::{IrlsConfig, IrlsModel, solve_irls};
use so_special::{NeumaierSum, expit, lgamma, log_ndtr, log_norm_sf, logit, norm_cdf, norm_ppf};

use crate::discrete::{Nb2DispCache, nb2_a_terms, nb2_f0_small, nb2_f1_small};

use crate::linear::EquilibratedChol;
use crate::utils::{
    CoefTableInput, HALF_LN_2PI, build_summary_table, norm_pdf, normal_inference,
    resolve_col_names, serde_mat, serde_opt_mat, std_errors_from_vcov, symmetrize, validate_xy,
};
use crate::vcov::{
    ClusterSpec, VcovRequest, compute_sandwich_vcov, equilibrate_full_weights,
    validate_weights_vcov_compatibility,
};

#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct GlmSolverCounts {
    chol_steps: usize,
    qr_fallbacks: usize,
    post_qr_checks: usize,
    compensated_replays: usize,
}

#[cfg(test)]
thread_local! {
    static GLM_SOLVER_COUNTS: Cell<GlmSolverCounts> = const {
        Cell::new(GlmSolverCounts {
            chol_steps: 0,
            qr_fallbacks: 0,
            post_qr_checks: 0,
            compensated_replays: 0,
        })
    };
}

#[cfg(test)]
fn reset_glm_solver_counts() {
    GLM_SOLVER_COUNTS.with(|c| c.set(GlmSolverCounts::default()));
}

#[cfg(test)]
fn glm_solver_counts() -> GlmSolverCounts {
    GLM_SOLVER_COUNTS.with(Cell::get)
}

#[cfg(test)]
fn bump_glm_solver_count(f: impl FnOnce(&mut GlmSolverCounts)) {
    GLM_SOLVER_COUNTS.with(|c| {
        let mut cur = c.get();
        f(&mut cur);
        c.set(cur);
    });
}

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
                if y == 1.0 {
                    (-2.0 * m.ln()).max(0.0)
                } else if y == 0.0 {
                    (-2.0 * (1.0 - m).ln()).max(0.0)
                } else {
                    let mut d = 0.0_f64;
                    if y > 0.0 {
                        d += 2.0 * y * (y / m).ln();
                    }
                    if y < 1.0 {
                        d += 2.0 * (1.0 - y) * ((1.0 - y) / (1.0 - m)).ln();
                    }
                    d.max(0.0)
                }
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
        self.log_likelihood_typed(y, mu, prior_weights, WeightKind::Analytic, scale)
    }

    /// Evaluate the family log-likelihood honoring ADR-005 [`WeightKind`] semantics:
    /// - [`WeightKind::Frequency`]: exact sum of $N_f$ unit log-densities (Gaussian uses $N_f$
    ///   without $+\frac{1}{2}\sum\ln w_i$; Gamma uses unit shape $k = 1/\hat{\phi}$ outside $w_i$;
    ///   InverseGaussian uses unit dispersion $\hat{\phi}$ outside $w_i$).
    /// - [`WeightKind::Analytic`] / [`WeightKind::Uniform`] / EDM `prior_weights`: precision-scaled
    ///   exponential dispersion densities invariant under $(w, \hat{\phi}) \mapsto (c w, c \hat{\phi})$.
    #[must_use]
    pub fn log_likelihood_typed(
        &self,
        y: &[f64],
        mu: &[f64],
        weights: Option<&[f64]>,
        weight_kind: WeightKind,
        scale: f64,
    ) -> f64 {
        let phi = scale.max(1e-300);
        let is_freq = weight_kind == WeightKind::Frequency;
        let mut ll = 0.0_f64;

        match *self {
            Self::Gaussian => {
                let mut rss = 0.0_f64;
                let mut log_w = 0.0_f64;
                let mut n_act = 0usize;
                let mut n_freq = 0.0_f64;
                for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
                    let wi = weights.map_or(1.0, |w| w[i]);
                    if wi <= 0.0 {
                        continue;
                    }
                    n_act += 1;
                    n_freq += wi;
                    rss += wi * (yi - mi).powi(2);
                    if !is_freq {
                        log_w += wi.ln();
                    }
                }
                if is_freq {
                    let nf = n_freq.max(1.0);
                    let s_mle = (rss / nf).max(1e-300);
                    -nf * HALF_LN_2PI - 0.5 * nf * (1.0 + s_mle.ln())
                } else {
                    let nf = (n_act.max(1)) as f64;
                    let s_mle = (rss / nf).max(1e-300);
                    -nf * HALF_LN_2PI - 0.5 * nf * (1.0 + s_mle.ln()) + 0.5 * log_w
                }
            }
            Self::Binomial => {
                for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
                    let wi = weights.map_or(1.0, |w| w[i]);
                    if wi <= 0.0 {
                        continue;
                    }
                    let m = mi.clamp(1e-15, 1.0 - 1e-15);
                    if yi == 1.0 {
                        ll += wi * m.ln();
                    } else if yi == 0.0 {
                        ll += wi * (1.0 - m).ln();
                    } else {
                        ll += wi * (yi * m.ln() + (1.0 - yi) * (1.0 - m).ln());
                    }
                }
                ll
            }
            Self::Poisson => {
                for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
                    let wi = weights.map_or(1.0, |w| w[i]);
                    if wi <= 0.0 {
                        continue;
                    }
                    let m = mi.max(1e-15);
                    ll += wi * (yi * m.ln() - m - lgamma(yi + 1.0));
                }
                ll
            }
            Self::Gamma => {
                let k_unit = (1.0 / phi).max(1e-12);
                for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
                    let wi = weights.map_or(1.0, |w| w[i]);
                    if wi <= 0.0 {
                        continue;
                    }
                    let m = mi.max(1e-15);
                    if is_freq {
                        ll += wi
                            * (k_unit * (k_unit / m).ln() + (k_unit - 1.0) * yi.ln()
                                - k_unit * yi / m
                                - lgamma(k_unit));
                    } else {
                        let k = (wi / phi).max(1e-12);
                        ll += k * (k / m).ln() + (k - 1.0) * yi.ln() - k * yi / m - lgamma(k);
                    }
                }
                ll
            }
            Self::InverseGaussian => {
                for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
                    let wi = weights.map_or(1.0, |w| w[i]);
                    if wi <= 0.0 {
                        continue;
                    }
                    let m = mi.max(1e-15);
                    if is_freq {
                        let denom = phi.max(1e-300);
                        ll += wi
                            * (-HALF_LN_2PI
                                - 0.5 * (denom * yi.powi(3)).ln()
                                - (yi - m).powi(2) / (2.0 * denom * m * m * yi));
                    } else {
                        let denom = (phi / wi.max(1e-15)).max(1e-300);
                        ll += -HALF_LN_2PI
                            - 0.5 * (denom * yi.powi(3)).ln()
                            - (yi - m).powi(2) / (2.0 * denom * m * m * yi);
                    }
                }
                ll
            }
            Self::NegativeBinomial { alpha } => {
                for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
                    let wi = weights.map_or(1.0, |w| w[i]);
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
                    let wi = weights.map_or(1.0, |w| w[i]);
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
    #[must_use]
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
    #[must_use]
    pub fn dmu_deta_with_mean(&self, eta: f64, mean: Option<f64>) -> f64 {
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

    /// Evaluate the exact **unclamped** inverse link $\mu(\eta) = g^{-1}(\eta)$ and its first
    /// and second derivatives in [`HyperDual`] arithmetic (free of the `[1e-15, 1 - 1e-15]` IRLS
    /// clamp used for numerical working-weight stability).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on domain violations (e.g., $\eta = 0$ for `Inverse` or
    /// $\eta \le 0$ for `InverseSquared` / fractional `Power`) or [`SoError::NumericalInstability`]
    /// if evaluation overflows.
    pub fn inv_link_hyperdual(&self, eta: HyperDual) -> SoResult<HyperDual> {
        let out = match *self {
            Self::Identity => eta,
            Self::Log | Self::Power(0.0) => eta.exp(),
            Self::Logit => eta.expit(),
            Self::Probit => eta.norm_cdf(),
            Self::CLogLog => {
                // Exact unclamped 1 - exp(-exp(eta)), overflow-free in both extreme tails.
                if eta.val > 7.0 {
                    HyperDual::constant(1.0)
                } else {
                    let e = eta.val.exp();
                    let f0 = -(-e).exp_m1();
                    let f1 = e * (-e).exp();
                    let f2 = f1 * (1.0 - e);
                    HyperDual::new(
                        f0,
                        f1 * eta.d1,
                        f1 * eta.d2,
                        f1 * eta.d12 + f2 * eta.d1 * eta.d2,
                    )
                }
            }
            Self::Inverse => {
                if eta.val == 0.0 {
                    return Err(SoError::InvalidInput(
                        "GlmLink::Inverse inverse link is undefined at eta == 0.0".to_owned(),
                    ));
                }
                eta.recip()
            }
            Self::InverseSquared => {
                if eta.val <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "GlmLink::InverseSquared inverse link requires eta > 0.0, got {}",
                        eta.val
                    )));
                }
                eta.sqrt().recip()
            }
            Self::Sqrt => {
                if eta.val < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "GlmLink::Sqrt inverse link requires eta >= 0.0, got {}",
                        eta.val
                    )));
                }
                eta.square()
            }
            Self::Power(p) => {
                if !p.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "GlmLink::Power".to_owned(),
                        index: 0,
                    });
                }
                let inv_p = 1.0 / p;
                if eta.val <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "GlmLink::Power({p}) inverse link requires eta > 0.0, got {}",
                        eta.val
                    )));
                }
                eta.powf(inv_p)
            }
        };
        if !out.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "GlmLink::{self:?} inverse link produced non-finite value or derivative at eta = {}",
                eta.val
            )));
        }
        Ok(out)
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

const fn default_glm_missing() -> MissingPolicy {
    MissingPolicy::Raise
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
    /// Optional exact EDM trial/exposure divisors (`var_weights`, e.g., grouped Binomial trials).
    /// Mutually exclusive with non-`Uniform` [`Self::weights`].
    pub prior_weights: Option<Vec<f64>>,
    /// Typed observation weights (`Uniform`, `Frequency`, `Analytic`, or `Sampling`; default `Uniform`).
    #[serde(default)]
    pub weights: Weights,
    /// Missing-value policy (`Raise` or `Omit`; explicit default `Raise`, refuses `Propagate`).
    #[serde(default = "default_glm_missing")]
    pub missing: MissingPolicy,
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
            weights: Weights::Uniform,
            missing: MissingPolicy::Raise,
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

    /// Attach exact EDM trial/exposure divisors (`var_weights`).
    #[must_use]
    pub fn with_prior_weights(mut self, weights: Vec<f64>) -> Self {
        self.prior_weights = Some(weights);
        self
    }

    /// Attach typed observation weights (`Uniform`, `Frequency`, `Analytic`, or `Sampling`).
    #[must_use]
    pub fn with_weights(mut self, weights: Weights) -> Self {
        self.weights = weights;
        self
    }

    /// Set the missing-value handling policy (`Raise` or `Omit`).
    #[must_use]
    pub fn with_missing(mut self, missing: MissingPolicy) -> Self {
        self.missing = missing;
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
    /// Residual degrees of freedom `n_eff - rank`.
    pub df_resid: f64,
    /// Number of retained observations.
    pub n_obs: usize,
    /// Raw input observation count prior to [`MissingPolicy::Omit`].
    #[serde(default)]
    pub n_obs_raw: usize,
    /// Number of strictly positive active observations (`w_i > 0`).
    #[serde(default)]
    pub n_active: usize,
    /// Effective degrees-of-freedom sample size (`N_f` for `Frequency`, `n_active` otherwise).
    #[serde(default)]
    pub n_eff: f64,
    /// Observation weight semantics used in estimation.
    #[serde(default)]
    pub weight_kind: WeightKind,
    /// Whether interior rows were omitted by [`MissingPolicy::Omit`].
    #[serde(default)]
    pub has_interior_omission: bool,
    /// Predictor column names.
    pub col_names: Vec<String>,
    /// Fitted formula encoding when constructed via `fit_formula`.
    pub encoding: Option<FormulaEncoding>,
    /// Optional normalized active observation weights $\tilde{w}_i = w_i / \sum_{r \in \mathcal{A}} w_r$
    /// (`0.0` on inactive `w_i == 0` rows) retained for weighted AME/MEM.
    #[serde(default)]
    normalized_weights: Option<Vec<f64>>,
    /// Optional retained observation offset vector matching `n_obs`, used in AME/MEM.
    #[serde(default)]
    retained_offset: Option<Vec<f64>>,
    /// Stored Fisher bread matrix $(X^\top W X)^+$ retained for refit-free [`Self::with_vcov`].
    #[serde(default, with = "serde_opt_mat")]
    xtwx_pinv: Option<Mat<f64>>,
    /// Equilibrated dispersion scale $\hat{\phi}_{\text{eq}}$ matching `xtwx_pinv`.
    #[serde(default)]
    scale_eq: f64,
    /// Equilibrated/normalized IRLS prior weights retained for refit-free [`Self::with_vcov`].
    #[serde(default)]
    irls_weights: Option<Vec<f64>>,
    /// Whether dispersion scale was fixed (`ScaleMethod::Fixed` or `Auto` on unit-dispersion family).
    #[serde(default)]
    is_fixed_dispersion: bool,
    /// Significance level retained for marginal effects.
    alpha: f64,
}

impl GlmFit {
    /// Recompute parameter covariance, standard errors, $z$-statistics, $p$-values, and
    /// confidence intervals under an alternative covariance specification without refitting IRLS.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x`/`y` dimensions mismatch, non-finite inputs are supplied,
    /// the fitted bread matrix is absent, or the requested `Weights × VcovKind` combination is
    /// mathematically invalid (e.g., `Sampling + Homoskedastic`, `Analytic + fixed dispersion + Homoskedastic`).
    pub fn with_vcov(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        req: &VcovRequest<'_>,
    ) -> SoResult<Self> {
        let n = x.nrows();
        let p = x.ncols();
        if n != self.n_obs || p != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "GlmFit::with_vcov design matrix".to_owned(),
                expected: self.n_obs,
                actual: n,
            });
        }
        if y.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GlmFit::with_vcov response y".to_owned(),
                expected: n,
                actual: y.len(),
            });
        }
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;

        let bread = self.xtwx_pinv.as_ref().ok_or_else(|| {
            SoError::UnsupportedOperation(
                "GlmFit::with_vcov requires stored Fisher bread matrix from GlmModel::fit"
                    .to_owned(),
            )
        })?;
        let has_interior = self.has_interior_omission || req.has_interior_omission;
        let prior_weights = self.irls_weights.as_deref();
        let has_zero_prior = prior_weights.is_some_and(|pw| pw.iter().any(|&w| w <= 0.0));

        if self.weight_kind == WeightKind::Analytic
            && self.is_fixed_dispersion
            && matches!(req.kind, VcovKind::Homoskedastic)
        {
            return Err(SoError::InvalidInput(
                "GLM with Weights::Analytic and fixed dispersion (Binomial/Poisson/NegativeBinomial with ScaleMethod::Auto, or ScaleMethod::Fixed) does not support VcovKind::Homoskedastic because analytic weights are only defined up to a positive scale; use Weights::Frequency for replicate counts, prior_weights (var_weights) for exact trial/exposure divisors, Quasi*/ScaleMethod::Pearson for estimated dispersion, or a sandwich VcovKind (HC0–HC4/Clustered)"
                    .to_owned(),
            ));
        }
        validate_weights_vcov_compatibility(
            self.weight_kind,
            req.kind,
            has_interior,
            has_zero_prior,
        )?;

        let scale_eq = if self.scale_eq > 0.0 {
            self.scale_eq
        } else {
            self.scale
        };
        let vcov = if matches!(req.kind, VcovKind::Homoskedastic) {
            let mut v = Mat::from_fn(p, p, |i, j| scale_eq * bread[(i, j)]);
            symmetrize(&mut v)?;
            v
        } else {
            let scores = Mat::from_fn(n, p, |i, j| {
                let wi = prior_weights.map_or(1.0, |w| w[i]);
                if wi <= 0.0 {
                    return 0.0;
                }
                let mi = self.mu[i];
                let dmu = self.link.dmu_deta_with_mean(self.eta[i], Some(mi));
                let var = self.family.variance(mi).max(1e-15);
                wi * (y[i] - mi) * (dmu / var) * x[(i, j)]
            });
            let need_hat = matches!(req.kind, VcovKind::HC2 | VcovKind::HC3 | VcovKind::HC4);
            let hat_diag: Option<Vec<f64>> = if need_hat {
                let wx = Mat::from_fn(n, p, |i, j| {
                    let wi = prior_weights.map_or(1.0, |w| w[i]);
                    if wi <= 0.0 {
                        return 0.0;
                    }
                    let mi = self.mu[i];
                    let dmu = self.link.dmu_deta_with_mean(self.eta[i], Some(mi));
                    let var = self.family.variance(mi).max(1e-15);
                    let cw = (((dmu * dmu) / var).max(1e-15)) * wi;
                    cw.sqrt() * x[(i, j)]
                });
                let mut h = ColPivQrSolver::factor_equilibrated(wx.as_ref())?.hat_diag()?;
                if let Some(pw) = prior_weights {
                    for (hi, &wi) in h.iter_mut().zip(pw.iter()) {
                        if wi <= 0.0 {
                            *hi = 0.0;
                        } else if self.weight_kind == WeightKind::Frequency {
                            *hi /= wi;
                        }
                    }
                }
                Some(h)
            } else {
                None
            };
            let mut req_eff = req.clone();
            if req_eff.df_resid <= 0.0 {
                req_eff.df_resid = self.df_resid;
            }
            if req_eff.sigma2.is_none() {
                req_eff.sigma2 = Some(scale_eq);
            }
            req_eff.weight_kind = self.weight_kind;
            req_eff.weights = prior_weights;
            req_eff.has_interior_omission = has_interior;
            if let Some(ref h) = hat_diag {
                req_eff.hat_diag = Some(h.as_slice());
            }
            compute_sandwich_vcov(bread.as_ref(), scores.as_ref(), &req_eff)?
        };

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, conf_int) =
            normal_inference(&self.coefficients, &std_errors, self.alpha)?;

        let mut updated = self.clone();
        updated.vcov = vcov;
        updated.vcov_kind = req.kind;
        updated.std_errors = std_errors;
        updated.z_values = z_values;
        updated.p_values = p_values;
        updated.conf_int = conf_int;
        Ok(updated)
    }

    /// Return standardized [`FitDiagnostics`] including ADR-005 weight semantics and sample counts.
    #[must_use]
    pub fn diagnostics(&self) -> FitDiagnostics {
        let has_ll = self.weight_kind != WeightKind::Sampling && self.log_likelihood.is_finite();
        let df_model = (self.rank as f64 - 1.0).max(0.0);
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model,
            df_resid: self.df_resid,
            log_likelihood: has_ll.then_some(self.log_likelihood),
            aic: (has_ll && self.aic.is_finite()).then_some(self.aic),
            bic: (has_ll && self.bic.is_finite()).then_some(self.bic),
            r_squared: None,
            adj_r_squared: None,
            converged: self.converged,
            iterations: self.iterations,
            weight_kind: self.weight_kind,
            n_raw: Some(if self.n_obs_raw > 0 {
                self.n_obs_raw
            } else {
                self.n_obs
            }),
            n_active: Some(if self.n_active > 0 {
                self.n_active
            } else {
                self.n_obs
            }),
            n_eff: Some(if self.n_eff > 0.0 {
                self.n_eff
            } else {
                self.n_obs as f64
            }),
        }
    }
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

    /// Compute Average Marginal Effects (AME) $\sum_{i \in \mathcal{A}} \tilde{w}_i g'(\hat{\eta}_i) \hat{\beta}_j$
    /// (weighted by normalized active observation weights $\tilde{w}_i$ and incorporating any fitted
    /// `offset`, excluding `w_i = 0` dead rows) via exact unclamped `so_infer::post` `HyperDual`
    /// differentiation with Delta-method standard errors, $z$-statistics, $p$-values, and CIs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x` dimensions mismatch or contain non-finite entries.
    pub fn average_marginal_effects(&self, x: MatRef<'_, f64>) -> SoResult<MarginalEffectsResult> {
        self.raw_design_marginal_effects(x, MarginalEffectKind::Average)
    }

    /// Compute Marginal Effects at Means (MEM) $g'(\bar{x}_w^\top \hat{\beta} + \bar{o}_w) \hat{\beta}_j$
    /// (weighted by normalized active observation weights $\tilde{w}_i$ and incorporating any fitted
    /// `offset`, excluding `w_i = 0` dead rows) via exact unclamped `so_infer::post` `HyperDual`
    /// differentiation with Delta-method standard errors and confidence intervals.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x` dimensions mismatch or contain non-finite entries.
    pub fn marginal_effects_at_means(&self, x: MatRef<'_, f64>) -> SoResult<MarginalEffectsResult> {
        self.raw_design_marginal_effects(x, MarginalEffectKind::AtMeans)
    }

    /// Shared raw-design AME/MEM helper delegating all link differentiation and parameter-Jacobian
    /// contraction directly to [`so_infer::post::DifferentiablePredictor::eval_grouped_avg_slopes_and_grad`].
    fn raw_design_marginal_effects(
        &self,
        x: MatRef<'_, f64>,
        kind: MarginalEffectKind,
    ) -> SoResult<MarginalEffectsResult> {
        let ctx = match kind {
            MarginalEffectKind::Average => "GlmFit::average_marginal_effects",
            MarginalEffectKind::AtMeans => "GlmFit::marginal_effects_at_means",
        };
        let n = x.nrows();
        let p = self.coefficients.len();
        if n == 0 || x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: format!("{ctx} design matrix"),
                expected: p,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("x", x)?;

        let nw_slice = self
            .normalized_weights
            .as_deref()
            .filter(|nw| nw.len() == n);
        let off_slice = self.retained_offset.as_deref().filter(|o| o.len() == n);

        let (active_idx, w_norm): (Vec<usize>, Vec<f64>) = if let Some(nw) = nw_slice {
            let active: Vec<usize> = (0..n).filter(|&i| nw[i] > 0.0).collect();
            if active.is_empty() {
                return Err(SoError::InvalidInput(format!(
                    "{ctx} requires at least one positive-weight observation"
                )));
            }
            let w: Vec<f64> = active.iter().map(|&i| nw[i]).collect();
            (active, w)
        } else {
            ((0..n).collect(), vec![1.0 / (n as f64); n])
        };

        let synth_names: Vec<String> = (0..p).map(|j| format!("__col_{j}")).collect();
        let mut eval_table = Table::new();
        let (eval_offset, grp_idx, grp_w): (Option<Vec<f64>>, Vec<usize>, Vec<f64>) = match kind {
            MarginalEffectKind::Average => {
                for (j, name) in synth_names.iter().enumerate() {
                    let col: Vec<f64> = (0..n).map(|i| x[(i, j)]).collect();
                    eval_table.insert(name.as_str(), OwnedColumn::F64(col))?;
                }
                (off_slice.map(<[f64]>::to_vec), active_idx, w_norm)
            }
            MarginalEffectKind::AtMeans => {
                for (j, name) in synth_names.iter().enumerate() {
                    let mut mean_j = 0.0_f64;
                    for (&i, &wi) in active_idx.iter().zip(w_norm.iter()) {
                        mean_j += wi * x[(i, j)];
                    }
                    eval_table.insert(name.as_str(), OwnedColumn::F64(vec![mean_j]))?;
                }
                let off_bar = off_slice.map(|o| {
                    let s: f64 = active_idx
                        .iter()
                        .zip(w_norm.iter())
                        .map(|(&i, &wi)| wi * o[i])
                        .sum();
                    vec![s]
                });
                (off_bar, vec![0], vec![1.0])
            }
        };

        let pred = RawGlmDesignPredictor {
            fit: self,
            synth_names: &synth_names,
        };
        let view = eval_table.as_view();
        let mut effects = Vec::with_capacity(p);
        let mut jac = Mat::<f64>::zeros(p, p);
        for (j, var_name) in synth_names.iter().enumerate() {
            let (avgs, _, _) = pred.eval_grouped_avg_slopes_and_grad(
                &view,
                var_name,
                SlopeKind::DyDx,
                PredictScale::Response,
                MissingPolicy::Raise,
                eval_offset.as_deref(),
                &[(&grp_idx, &grp_w)],
            )?;
            let avg = &avgs[0];
            effects.push(avg.value);
            for k in 0..p {
                jac[(j, k)] = avg.grad[k];
            }
        }

        let jv = mat_mul(jac.as_ref(), self.vcov.as_ref())?;
        let mut me_vcov = mat_mul_t(jv.as_ref(), jac.as_ref())?;
        symmetrize(&mut me_vcov)?;

        let std_errors = std_errors_from_vcov(me_vcov.as_ref());
        let (z_values, p_values, conf_int) = normal_inference(&effects, &std_errors, self.alpha)?;

        Ok(MarginalEffectsResult {
            kind,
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

impl TabularFit for GlmFit {
    fn model_label(&self) -> String {
        match (self.family, self.link) {
            (GlmFamily::Binomial, GlmLink::Logit) => "Logit".to_owned(),
            (GlmFamily::Binomial, GlmLink::Probit) => "Probit".to_owned(),
            (GlmFamily::Poisson, GlmLink::Log) => "Poisson".to_owned(),
            (GlmFamily::Gaussian, GlmLink::Identity) => "GLM (Gaussian)".to_owned(),
            (GlmFamily::Gamma, _) => "Gamma GLM".to_owned(),
            (GlmFamily::InverseGaussian, _) => "Inv. Gaussian GLM".to_owned(),
            (GlmFamily::NegativeBinomial { .. }, _) => "NegBin GLM".to_owned(),
            (GlmFamily::Tweedie { .. }, _) => "Tweedie GLM".to_owned(),
            (GlmFamily::QuasiPoisson, _) => "Quasi-Poisson".to_owned(),
            (GlmFamily::QuasiBinomial, _) => "Quasi-Binomial".to_owned(),
            _ => format!("GLM ({:?})", self.family),
        }
    }

    fn outcome_name(&self) -> Option<String> {
        self.encoding
            .as_ref()
            .and_then(|enc| enc.lhs.as_ref())
            .map(Factor::canonical_name)
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        let p = self.coefficients.len();
        (0..p)
            .map(|j| CoefficientRow {
                name: self.col_names[j].clone(),
                estimate: self.coefficients[j],
                std_error: self.std_errors[j],
                statistic: self.z_values[j],
                p_value: self.p_values[j],
                conf_int: self.conf_int[j],
            })
            .collect()
    }

    fn vcov_kind(&self) -> VcovKind {
        self.vcov_kind
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.diagnostics()
    }

    fn extra_gof_metrics(&self) -> Vec<(String, f64)> {
        let mut metrics = Vec::new();
        if self.null_deviance > 0.0 && self.null_deviance.is_finite() && self.deviance.is_finite() {
            metrics.push((
                "Pseudo R2".to_owned(),
                1.0 - self.deviance / self.null_deviance,
            ));
        }
        metrics
    }
}

impl HypothesisTarget for GlmFit {
    fn param_names(&self) -> &[String] {
        &self.col_names
    }

    fn params(&self) -> &[f64] {
        &self.coefficients
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        Ok(self.vcov.as_ref())
    }

    fn vcov_kind(&self) -> VcovKind {
        self.vcov_kind
    }

    fn weight_kind(&self) -> WeightKind {
        self.weight_kind
    }

    fn residual_df(&self) -> Option<f64> {
        (self.df_resid.is_finite() && self.df_resid > 0.0).then_some(self.df_resid)
    }

    fn is_full_rank(&self) -> bool {
        self.rank == self.coefficients.len()
    }
}

fn validate_glm_mean_support(family: GlmFamily, mu: f64, eta: f64) -> SoResult<()> {
    match family {
        GlmFamily::Gaussian => Ok(()),
        GlmFamily::Binomial | GlmFamily::QuasiBinomial => {
            if (0.0..=1.0).contains(&mu) {
                Ok(())
            } else {
                Err(SoError::InvalidInput(format!(
                    "GLM {family:?} response prediction mu = {mu} (at eta = {eta}) lies outside valid probability support [0, 1]"
                )))
            }
        }
        GlmFamily::Gamma
        | GlmFamily::InverseGaussian
        | GlmFamily::Poisson
        | GlmFamily::QuasiPoisson
        | GlmFamily::NegativeBinomial { .. } => {
            if mu > 0.0 {
                Ok(())
            } else {
                Err(SoError::InvalidInput(format!(
                    "GLM {family:?} response prediction mu = {mu} (at eta = {eta}) lies outside valid positive mean support (0, +inf)"
                )))
            }
        }
        GlmFamily::Tweedie { var_power } => {
            if var_power < 1.0 || mu > 0.0 {
                Ok(())
            } else {
                Err(SoError::InvalidInput(format!(
                    "GLM Tweedie(var_power={var_power}) response prediction mu = {mu} (at eta = {eta}) lies outside valid positive mean support (0, +inf)"
                )))
            }
        }
    }
}

impl SingleIndexPredictor for GlmFit {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        match scale {
            PredictScale::Link => Ok(eta),
            PredictScale::Response => {
                let hd = self.link.inv_link_hyperdual(eta)?;
                validate_glm_mean_support(self.family, hd.val, eta.val)?;
                Ok(hd)
            }
        }
    }

    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        self.encoding.as_ref()
    }
}

/// Internal raw-design adapter delegating `GlmFit::{average_marginal_effects, marginal_effects_at_means}`
/// through `so_infer::post::SingleIndexPredictor` without formula re-encoding.
struct RawGlmDesignPredictor<'a> {
    fit: &'a GlmFit,
    synth_names: &'a [String],
}

impl HypothesisTarget for RawGlmDesignPredictor<'_> {
    fn param_names(&self) -> &[String] {
        self.synth_names
    }

    fn params(&self) -> &[f64] {
        &self.fit.coefficients
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        Ok(self.fit.vcov.as_ref())
    }

    fn vcov_kind(&self) -> VcovKind {
        self.fit.vcov_kind
    }

    fn weight_kind(&self) -> WeightKind {
        self.fit.weight_kind
    }

    fn residual_df(&self) -> Option<f64> {
        self.fit.residual_df()
    }

    fn is_full_rank(&self) -> bool {
        self.fit.is_full_rank()
    }
}

impl SingleIndexPredictor for RawGlmDesignPredictor<'_> {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        self.fit.eval_link_hyperdual(eta, scale)
    }
}

/// Zero-allocation evaluation of $\eta = X \beta + \text{offset}$ into `out`.
fn compute_eta_into(
    x: MatRef<'_, f64>,
    beta: &[f64],
    offset: Option<&[f64]>,
    out: &mut [f64],
) -> SoResult<()> {
    if let Some(off) = offset {
        out.copy_from_slice(off);
        mat_vec_update(1.0, out, 1.0, x, beta)
    } else {
        mat_vec_mul_into(x, beta, out)
    }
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

#[inline]
fn glm_chunk_rows(p: usize) -> usize {
    // Keep each chunk's x_chunk <= 128 KiB (L2-resident) and <= 1024 rows so
    // `mat_vec_mul_into` hits LinearSpan's single-pass checked AVX2+FMA GEMV.
    let target_bytes = 131_072usize;
    let row_bytes = p.saturating_mul(8).max(8);
    (target_bytes / row_bytes).clamp(256, 1024)
}

#[inline]
fn glm_use_par(n: usize, p: usize) -> bool {
    n >= 4096
        && n.saturating_mul(p) >= 32_768
        && get_global_parallelism() != Par::Seq
        && rayon::current_thread_index().is_none()
}

/// Shared immutable context for chunked GLM IRLS and diagnostic passes.
#[derive(Clone, Copy)]
struct GlmEvalCtx<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    family: GlmFamily,
    link: GlmLink,
    offset: Option<&'a [f64]>,
    prior_weights: Option<&'a [f64]>,
    chunk_rows: usize,
    use_par: bool,
}

/// Compute `(combined_weight, working_residual_i, score_i)` at row `i` from cached `mu`.
#[inline]
fn glm_row_weight_and_score(
    ctx: GlmEvalCtx<'_>,
    ei: f64,
    mi: f64,
    yi: f64,
    pw: f64,
    row_idx: usize,
) -> SoResult<(f64, f64, f64)> {
    if pw <= 0.0 {
        return Ok((0.0, 0.0, 0.0));
    }
    let (ww, ri, si) = match (ctx.family, ctx.link) {
        (GlmFamily::Binomial | GlmFamily::QuasiBinomial, GlmLink::Logit)
            if (1e-12..=1.0 - 1e-12).contains(&mi) =>
        {
            let ww = mi * (1.0 - mi);
            let diff = yi - mi;
            let ri = diff / ww;
            (ww, ri, pw * diff)
        }
        (GlmFamily::Poisson | GlmFamily::QuasiPoisson, GlmLink::Log) if mi >= 1e-12 => {
            let diff = yi - mi;
            let ri = diff / mi;
            (mi, ri, pw * diff)
        }
        (GlmFamily::Gaussian, GlmLink::Identity) => {
            let diff = yi - mi;
            (1.0, diff, pw * diff)
        }
        _ => {
            let dmu = ctx.link.dmu_deta_with_mean(ei, Some(mi));
            let var = ctx.family.variance(mi).max(1e-15);
            let ww = ((dmu * dmu) / var).max(1e-15);
            let dmu_safe = if dmu.abs() < 1e-15 {
                1e-15_f64.copysign(dmu)
            } else {
                dmu
            };
            let ri = (yi - mi) / dmu_safe;
            (ww, ri, (ww * pw) * ri)
        }
    };
    if !ww.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "working_weights".to_owned(),
            index: row_idx,
        });
    }
    if !ri.is_finite() || !(ei + ri).is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "working_response".to_owned(),
            index: row_idx,
        });
    }
    let cw = ww * pw;
    Ok((cw, ri, si))
}

/// Evaluate exact single-row terminal working weight without failing on non-finite entries.
#[inline]
fn glm_row_terminal_weight(ctx: GlmEvalCtx<'_>, ei: f64, mi: f64, yi: f64, pw: f64) -> Option<f64> {
    if pw <= 0.0 {
        return Some(0.0);
    }
    let (ww, ri) = match (ctx.family, ctx.link) {
        (GlmFamily::Binomial | GlmFamily::QuasiBinomial, GlmLink::Logit)
            if (1e-12..=1.0 - 1e-12).contains(&mi) =>
        {
            let ww = mi * (1.0 - mi);
            (ww, (yi - mi) / ww)
        }
        (GlmFamily::Poisson | GlmFamily::QuasiPoisson, GlmLink::Log) if mi >= 1e-12 => {
            (mi, (yi - mi) / mi)
        }
        (GlmFamily::Gaussian, GlmLink::Identity) => (1.0, yi - mi),
        _ => {
            let dmu = ctx.link.dmu_deta_with_mean(ei, Some(mi));
            let var = ctx.family.variance(mi).max(1e-15);
            let ww = ((dmu * dmu) / var).max(1e-15);
            let dmu_safe = if dmu.abs() < 1e-15 {
                1e-15_f64.copysign(dmu)
            } else {
                dmu
            };
            (ww, (yi - mi) / dmu_safe)
        }
    };
    if !ww.is_finite() || ww < 0.0 || !ri.is_finite() || !(ei + ri).is_finite() {
        return None;
    }
    Some(ww * pw)
}

/// Thread-local reusable buffers for chunked weighted Gram and RHS assembly.
struct FisherChunkScratch {
    ws: ProductWorkspace,
    w_buf: Vec<f64>,
    s_buf: Vec<f64>,
    local_gram: Mat<f64>,
    local_rhs: Vec<f64>,
}

impl FisherChunkScratch {
    fn new(max_rows: usize, p: usize) -> Self {
        Self {
            ws: ProductWorkspace::default(),
            w_buf: Vec::with_capacity(max_rows),
            s_buf: Vec::with_capacity(max_rows),
            local_gram: Mat::<f64>::zeros(p, p),
            local_rhs: vec![0.0_f64; p],
        }
    }
}

struct ChunkFisher {
    gram: Mat<f64>,
    rhs: Vec<f64>,
    rw_sq: f64,
}

fn assemble_fisher_chunk(
    ctx: GlmEvalCtx<'_>,
    eta: &[f64],
    mu: &[f64],
    start: usize,
    end: usize,
    scratch: &mut FisherChunkScratch,
) -> SoResult<Option<f64>> {
    let len = end - start;
    scratch.w_buf.clear();
    scratch.s_buf.clear();
    let mut rw_sq = 0.0_f64;
    for i in start..end {
        let pw = ctx.prior_weights.map_or(1.0, |v| v[i]);
        let (cw, ri, si) = glm_row_weight_and_score(ctx, eta[i], mu[i], ctx.y[i], pw, i)?;
        scratch.w_buf.push(cw);
        scratch.s_buf.push(si);
        rw_sq += si * ri;
    }

    let x_chunk = ctx.x.subrows(start, len).map_err(map_error)?;
    match scratch
        .ws
        .weighted_into(&mut scratch.local_gram, x_chunk, &scratch.w_buf)
    {
        Ok(()) => {}
        Err(SoError::NumericalInstability(_)) => return Ok(None),
        Err(err) => return Err(err),
    }
    match mat_vec_mul_into(x_chunk.transpose(), &scratch.s_buf, &mut scratch.local_rhs) {
        Ok(()) => {}
        Err(SoError::NumericalInstability(_)) => return Ok(None),
        Err(err) => return Err(err),
    }
    Ok(Some(rw_sq))
}

/// Deterministically merge per-chunk symmetric Gram matrices and RHS vectors using `two_sum`.
fn accumulate_gram_and_rhs(
    gram_hi: &mut Mat<f64>,
    gram_lo: &mut [f64],
    rhs_hi: &mut [f64],
    rhs_lo: &mut [f64],
    part_gram: MatRef<'_, f64>,
    part_rhs: &[f64],
) {
    let p = gram_hi.nrows();
    for r in 0..p {
        let row_off = r * p;
        for c in 0..=r {
            let (s, e) = two_sum(gram_hi[(r, c)], part_gram[(r, c)]);
            gram_hi[(r, c)] = s;
            gram_lo[row_off + c] += e;
        }
    }
    for ((hi, lo), &pr) in rhs_hi
        .iter_mut()
        .zip(rhs_lo.iter_mut())
        .zip(part_rhs.iter())
    {
        let (s, e) = two_sum(*hi, pr);
        *hi = s;
        *lo += e;
    }
}

fn finalize_merged_gram(gram_hi: &mut Mat<f64>, gram_lo: &[f64]) -> bool {
    let p = gram_hi.nrows();
    for r in 0..p {
        let row_off = r * p;
        for c in 0..=r {
            let v = gram_hi[(r, c)] + gram_lo[row_off + c];
            if !v.is_finite() {
                return false;
            }
            gram_hi[(r, c)] = v;
            gram_hi[(c, r)] = v;
        }
    }
    true
}

/// Assemble $G = X^\top W X$ and $g = X^\top s$ in one L2-resident (and Rayon-parallel when large)
/// deterministic chunked pass with zero $n \times p$ temporary matrix allocation.
///
/// Returns `Ok(Some(rw_sq))` on success, or `Ok(None)` when Gram/RHS overflows finite precision
/// (signaling automatic equilibrated QR fallback).
fn assemble_fisher_system(
    ctx: GlmEvalCtx<'_>,
    eta: &[f64],
    mu: &[f64],
    gram_out: &mut Mat<f64>,
    rhs_out: &mut [f64],
    seq_scratch: &mut FisherChunkScratch,
) -> SoResult<Option<f64>> {
    let n = ctx.x.nrows();
    let p = ctx.x.ncols();
    let chunk_rows = ctx.chunk_rows;
    let n_chunks = n.div_ceil(chunk_rows);

    let mut gram_lo = vec![0.0_f64; p * p];
    let mut rhs_lo = vec![0.0_f64; p];
    for r in 0..p {
        for c in 0..=r {
            gram_out[(r, c)] = 0.0;
        }
    }
    rhs_out.fill(0.0);
    let mut rw_sq_total = 0.0_f64;

    if ctx.use_par && n_chunks > 1 {
        let partials: Vec<Option<ChunkFisher>> = (0..n_chunks)
            .into_par_iter()
            .map_init(
                || FisherChunkScratch::new(chunk_rows, p),
                |scratch, c| {
                    let start = c * chunk_rows;
                    let end = (start + chunk_rows).min(n);
                    let Some(rw_sq) = assemble_fisher_chunk(ctx, eta, mu, start, end, scratch)?
                    else {
                        return Ok(None);
                    };
                    Ok(Some(ChunkFisher {
                        gram: scratch.local_gram.clone(),
                        rhs: scratch.local_rhs.clone(),
                        rw_sq,
                    }))
                },
            )
            .collect::<SoResult<Vec<_>>>()?;

        for part_opt in partials {
            let Some(part) = part_opt else {
                return Ok(None);
            };
            accumulate_gram_and_rhs(
                gram_out,
                &mut gram_lo,
                rhs_out,
                &mut rhs_lo,
                part.gram.as_ref(),
                &part.rhs,
            );
            rw_sq_total += part.rw_sq;
        }
    } else {
        for c in 0..n_chunks {
            let start = c * chunk_rows;
            let end = (start + chunk_rows).min(n);
            let Some(rw_sq) = assemble_fisher_chunk(ctx, eta, mu, start, end, seq_scratch)? else {
                return Ok(None);
            };
            accumulate_gram_and_rhs(
                gram_out,
                &mut gram_lo,
                rhs_out,
                &mut rhs_lo,
                seq_scratch.local_gram.as_ref(),
                &seq_scratch.local_rhs,
            );
            rw_sq_total += rw_sq;
        }
    }

    if !finalize_merged_gram(gram_out, &gram_lo) {
        return Ok(None);
    }
    for (hi, &lo) in rhs_out.iter_mut().zip(rhs_lo.iter()) {
        *hi += lo;
        if !hi.is_finite() {
            return Ok(None);
        }
    }
    Ok(Some(rw_sq_total))
}

/// Upper bound on $\|\delta(\Delta \beta)\|_\infty$ caused by floating-point rounding in
/// uncompensated $g = X^\top s$: $|\delta(\Delta \beta_i)| \le \gamma \|\sqrt{W} r\|_2 \sum_j |G^{-1}_{ij}| \sqrt{G_{jj}}$.
fn rhs_rounding_error_bound(
    gram: MatRef<'_, f64>,
    inv: MatRef<'_, f64>,
    norm_rw: f64,
    chunk_rows: usize,
) -> f64 {
    let p = gram.nrows();
    if p == 0 || !norm_rw.is_finite() || norm_rw == 0.0 {
        return 0.0;
    }
    let mut sqrt_diag = Vec::with_capacity(p);
    for j in 0..p {
        let d = gram[(j, j)];
        if !d.is_finite() || d <= 0.0 {
            return f64::INFINITY;
        }
        sqrt_diag.push(d.sqrt());
    }
    let mut max_row_gain = 0.0_f64;
    for i in 0..p {
        let mut row_gain = 0.0_f64;
        for (j, &sd) in sqrt_diag.iter().enumerate() {
            row_gain += inv[(i, j)].abs() * sd;
        }
        max_row_gain = max_row_gain.max(row_gain);
    }
    let gamma = (chunk_rows as f64).sqrt().max(16.0) * f64::EPSILON;
    gamma * norm_rw * max_row_gain
}

/// Build weighted QR system (optionally ridge-augmented) strictly on QR fallback.
fn build_glm_qr_system(
    ctx: GlmEvalCtx<'_>,
    eta: &[f64],
    mu: &[f64],
    config: &IrlsConfig,
    wx: &mut Mat<f64>,
    wz: &mut [f64],
) -> SoResult<()> {
    let n = ctx.x.nrows();
    let p = ctx.x.ncols();
    if ctx.x.is_row_major() {
        for i in 0..n {
            let pw = ctx.prior_weights.map_or(1.0, |v| v[i]);
            let (cw, ri, _) = glm_row_weight_and_score(ctx, eta[i], mu[i], ctx.y[i], pw, i)?;
            let sw = cw.sqrt();
            let off = ctx.offset.map_or(0.0, |o| o[i]);
            wz[i] = sw * ((eta[i] - off) + ri);
            for j in 0..p {
                wx[(i, j)] = sw * ctx.x[(i, j)];
            }
        }
    } else {
        let mut sqrt_w = Vec::with_capacity(n);
        for i in 0..n {
            let pw = ctx.prior_weights.map_or(1.0, |v| v[i]);
            let (cw, ri, _) = glm_row_weight_and_score(ctx, eta[i], mu[i], ctx.y[i], pw, i)?;
            let sw = cw.sqrt();
            let off = ctx.offset.map_or(0.0, |o| o[i]);
            wz[i] = sw * ((eta[i] - off) + ri);
            sqrt_w.push(sw);
        }
        for j in 0..p {
            for (i, &sw) in sqrt_w.iter().enumerate() {
                wx[(i, j)] = sw * ctx.x[(i, j)];
            }
        }
    }
    if config.ridge > 0.0 {
        let sr = config.ridge.sqrt();
        let start = usize::from(!config.penalize_first);
        for i in 0..p {
            wz[n + i] = 0.0;
            for j in 0..p {
                wx[(n + i, j)] = if i == j && i >= start { sr } else { 0.0 };
            }
        }
    }
    Ok(())
}

/// Evaluate `eta_out = X beta + offset`, check active-row link/family domain, cache `mu_out`,
/// and accumulate model deviance in one deterministic L2-resident (or Rayon-parallel) pass.
fn eval_eta_mu_deviance(
    ctx: GlmEvalCtx<'_>,
    beta: &[f64],
    eta_out: &mut [f64],
    mu_out: &mut [f64],
) -> Option<f64> {
    let eval_chunk = |start: usize, eta_c: &mut [f64], mu_c: &mut [f64]| -> Option<f64> {
        let len = eta_c.len();
        let x_chunk = ctx.x.subrows(start, len).ok()?;
        mat_vec_mul_into(x_chunk, beta, eta_c).ok()?;
        if let Some(off) = ctx.offset {
            for (e, &o) in eta_c.iter_mut().zip(off[start..start + len].iter()) {
                *e += o;
            }
        }
        let mut local_dev = 0.0_f64;
        for (k, (&ei, m_slot)) in eta_c.iter().zip(mu_c.iter_mut()).enumerate() {
            let i = start + k;
            let pw = ctx.prior_weights.map_or(1.0, |w| w[i]);
            if pw <= 0.0 {
                continue;
            }
            if !is_valid_eta_pair(ctx.family, ctx.link, ei) {
                return None;
            }
            let mi = ctx.link.inv_link(ei);
            *m_slot = mi;
            local_dev += pw * ctx.family.unit_deviance(ctx.y[i], mi);
        }
        local_dev.is_finite().then_some(local_dev)
    };

    let mut dev_hi = 0.0_f64;
    let mut dev_lo = 0.0_f64;
    if ctx.use_par {
        let partials: Vec<Option<f64>> = eta_out
            .par_chunks_mut(ctx.chunk_rows)
            .zip(mu_out.par_chunks_mut(ctx.chunk_rows))
            .enumerate()
            .map(|(c, (eta_c, mu_c))| eval_chunk(c * ctx.chunk_rows, eta_c, mu_c))
            .collect();
        for part in partials {
            let d = part?;
            let (s, e) = two_sum(dev_hi, d);
            dev_hi = s;
            dev_lo += e;
        }
    } else {
        for (c, (eta_c, mu_c)) in eta_out
            .chunks_mut(ctx.chunk_rows)
            .zip(mu_out.chunks_mut(ctx.chunk_rows))
            .enumerate()
        {
            let d = eval_chunk(c * ctx.chunk_rows, eta_c, mu_c)?;
            let (s, e) = two_sum(dev_hi, d);
            dev_hi = s;
            dev_lo += e;
        }
    }
    let total = dev_hi + dev_lo;
    total.is_finite().then_some(total)
}

/// Evaluate `mu_out = inv_link(eta)` and model deviance from an already computed `eta` vector.
fn eval_mu_deviance_from_eta(
    ctx: GlmEvalCtx<'_>,
    eta: &[f64],
    mu_out: &mut [f64],
) -> SoResult<f64> {
    let eval_chunk = |start: usize, eta_c: &[f64], mu_c: &mut [f64]| -> Option<f64> {
        let mut local_dev = 0.0_f64;
        for (k, (&ei, m_slot)) in eta_c.iter().zip(mu_c.iter_mut()).enumerate() {
            let i = start + k;
            let pw = ctx.prior_weights.map_or(1.0, |w| w[i]);
            if pw <= 0.0 {
                continue;
            }
            if !is_valid_eta_pair(ctx.family, ctx.link, ei) {
                return None;
            }
            let mi = ctx.link.inv_link(ei);
            *m_slot = mi;
            local_dev += pw * ctx.family.unit_deviance(ctx.y[i], mi);
        }
        Some(local_dev)
    };

    let mut dev_hi = 0.0_f64;
    let mut dev_lo = 0.0_f64;
    if ctx.use_par {
        let partials: Vec<Option<f64>> = eta
            .par_chunks(ctx.chunk_rows)
            .zip(mu_out.par_chunks_mut(ctx.chunk_rows))
            .enumerate()
            .map(|(c, (eta_c, mu_c))| eval_chunk(c * ctx.chunk_rows, eta_c, mu_c))
            .collect();
        for part in partials {
            let Some(d) = part else {
                return Err(SoError::InvalidInput(
                    "solve_irls: initial beta produces invalid linear predictor eta".to_owned(),
                ));
            };
            let (s, e) = two_sum(dev_hi, d);
            dev_hi = s;
            dev_lo += e;
        }
    } else {
        for (c, (eta_c, mu_c)) in eta
            .chunks(ctx.chunk_rows)
            .zip(mu_out.chunks_mut(ctx.chunk_rows))
            .enumerate()
        {
            let Some(d) = eval_chunk(c * ctx.chunk_rows, eta_c, mu_c) else {
                return Err(SoError::InvalidInput(
                    "solve_irls: initial beta produces invalid linear predictor eta".to_owned(),
                ));
            };
            let (s, e) = two_sum(dev_hi, d);
            dev_hi = s;
            dev_lo += e;
        }
    }
    let dev = dev_hi + dev_lo;
    if !dev.is_finite() {
        return Err(SoError::NumericalInstability(
            "solve_irls: initial deviance is non-finite".to_owned(),
        ));
    }
    Ok(dev)
}

enum TerminalGramStatus {
    Invalid,
    OverflowFallback,
    Ok,
}

/// Assemble terminal unpenalized Fisher information $X^\top W(\hat{\eta}) X$ directly from
/// cached $(\hat{\eta}, \hat{\mu})$, optionally recording `combined_w` when leverage is needed.
fn assemble_terminal_gram(
    ctx: GlmEvalCtx<'_>,
    eta: &[f64],
    mu: &[f64],
    gram_out: &mut Mat<f64>,
    combined_w_out: &mut Option<Vec<f64>>,
    seq_scratch: &mut FisherChunkScratch,
) -> SoResult<TerminalGramStatus> {
    let n = ctx.x.nrows();
    let p = ctx.x.ncols();
    let chunk_rows = ctx.chunk_rows;
    let n_chunks = n.div_ceil(chunk_rows);
    let need_w = combined_w_out.is_some();

    let mut gram_lo = vec![0.0_f64; p * p];
    for r in 0..p {
        for c in 0..=r {
            gram_out[(r, c)] = 0.0;
        }
    }

    enum ChunkTerm {
        Invalid,
        Overflow(Vec<f64>),
        Ok(Mat<f64>, Vec<f64>),
    }

    if ctx.use_par && n_chunks > 1 {
        let partials: Vec<ChunkTerm> = (0..n_chunks)
            .into_par_iter()
            .map_init(
                || FisherChunkScratch::new(chunk_rows, p),
                |scratch, c| {
                    let start = c * chunk_rows;
                    let end = (start + chunk_rows).min(n);
                    scratch.w_buf.clear();
                    for i in start..end {
                        let pw = ctx.prior_weights.map_or(1.0, |v| v[i]);
                        let Some(cw) = glm_row_terminal_weight(ctx, eta[i], mu[i], ctx.y[i], pw)
                        else {
                            return Ok(ChunkTerm::Invalid);
                        };
                        scratch.w_buf.push(cw);
                    }
                    let x_chunk = ctx.x.subrows(start, end - start).map_err(map_error)?;
                    match scratch
                        .ws
                        .weighted_into(&mut scratch.local_gram, x_chunk, &scratch.w_buf)
                    {
                        Ok(()) => Ok(ChunkTerm::Ok(
                            scratch.local_gram.clone(),
                            if need_w {
                                scratch.w_buf.clone()
                            } else {
                                Vec::new()
                            },
                        )),
                        Err(SoError::NumericalInstability(_)) => {
                            Ok(ChunkTerm::Overflow(if need_w {
                                scratch.w_buf.clone()
                            } else {
                                Vec::new()
                            }))
                        }
                        Err(err) => Err(err),
                    }
                },
            )
            .collect::<SoResult<Vec<_>>>()?;

        let mut any_overflow = false;
        for (c, part) in partials.into_iter().enumerate() {
            match part {
                ChunkTerm::Invalid => return Ok(TerminalGramStatus::Invalid),
                ChunkTerm::Overflow(part_w) => {
                    if let Some(cw_all) = combined_w_out.as_mut() {
                        let start = c * chunk_rows;
                        cw_all[start..start + part_w.len()].copy_from_slice(&part_w);
                    }
                    any_overflow = true;
                }
                ChunkTerm::Ok(part_gram, part_w) => {
                    if let Some(cw_all) = combined_w_out.as_mut() {
                        let start = c * chunk_rows;
                        cw_all[start..start + part_w.len()].copy_from_slice(&part_w);
                    }
                    for r in 0..p {
                        let row_off = r * p;
                        for col in 0..=r {
                            let (s, e) = two_sum(gram_out[(r, col)], part_gram[(r, col)]);
                            gram_out[(r, col)] = s;
                            gram_lo[row_off + col] += e;
                        }
                    }
                }
            }
        }
        if any_overflow {
            return Ok(TerminalGramStatus::OverflowFallback);
        }
    } else {
        let mut any_overflow = false;
        for c in 0..n_chunks {
            let start = c * chunk_rows;
            let end = (start + chunk_rows).min(n);
            seq_scratch.w_buf.clear();
            for i in start..end {
                let pw = ctx.prior_weights.map_or(1.0, |v| v[i]);
                let Some(cw) = glm_row_terminal_weight(ctx, eta[i], mu[i], ctx.y[i], pw) else {
                    return Ok(TerminalGramStatus::Invalid);
                };
                seq_scratch.w_buf.push(cw);
            }
            if let Some(cw_all) = combined_w_out.as_mut() {
                cw_all[start..end].copy_from_slice(&seq_scratch.w_buf);
            }
            if any_overflow {
                continue;
            }
            let x_chunk = ctx.x.subrows(start, end - start).map_err(map_error)?;
            match seq_scratch.ws.weighted_into(
                &mut seq_scratch.local_gram,
                x_chunk,
                &seq_scratch.w_buf,
            ) {
                Ok(()) => {}
                Err(SoError::NumericalInstability(_)) => {
                    any_overflow = true;
                    continue;
                }
                Err(err) => return Err(err),
            }
            for r in 0..p {
                let row_off = r * p;
                for col in 0..=r {
                    let (s, e) = two_sum(gram_out[(r, col)], seq_scratch.local_gram[(r, col)]);
                    gram_out[(r, col)] = s;
                    gram_lo[row_off + col] += e;
                }
            }
        }
        if any_overflow {
            return Ok(TerminalGramStatus::OverflowFallback);
        }
    }

    if !finalize_merged_gram(gram_out, &gram_lo) {
        return Ok(TerminalGramStatus::OverflowFallback);
    }
    Ok(TerminalGramStatus::Ok)
}

/// Compute weighted leverage $h_i = w_i x_i^\top (X^\top W X)^{-1} x_i$ without materializing
/// $\sqrt{W} X$, returning `None` if scaling or triangular solves overflow so callers fall back.
fn weighted_hat_diag(
    eq_chol: &EquilibratedChol,
    x: MatRef<'_, f64>,
    combined_w: &[f64],
) -> Option<Vec<f64>> {
    let mut h = eq_chol.hat_diag(x)?;
    for (hi, &wi) in h.iter_mut().zip(combined_w.iter()) {
        let v = *hi * wi;
        if !v.is_finite() {
            return None;
        }
        *hi = v;
    }
    Some(h)
}

/// Unified output of both the tall-skinny equilibrated Cholesky IRLS fast path and the
/// general `so_optim::solve_irls` path.
struct GlmIrlsOutput {
    beta: Vec<f64>,
    eta: Vec<f64>,
    mu: Vec<f64>,
    working_weights: Vec<f64>,
    deviance: f64,
    iterations: usize,
    rank: usize,
    converged: bool,
    xtwx_pinv: Option<Mat<f64>>,
    hat_diag: Option<Vec<f64>>,
}

/// Optional pre-evaluated initial state passed into [`solve_glm_irls_fast_inner`].
struct GlmInitState {
    beta: Vec<f64>,
    eta: Option<Vec<f64>>,
    mu: Option<Vec<f64>>,
    deviance: Option<f64>,
}

/// Condition-guarded equilibrated Cholesky IRLS engine for well-conditioned tall-skinny
/// GLMs ($p \ge 2, n \ge 4 p$) with zero $n \times p$ temporary matrix allocation on the
/// Cholesky fast path, deterministic Rayon chunking for large $n$, exact cancellation-guarded
/// score refinement, and automatic per-iteration column-equilibrated [`ColPivQrSolver`] fallback.
fn solve_glm_irls_fast_inner<const FORCE_QR: bool>(
    ctx: GlmEvalCtx<'_>,
    init: GlmInitState,
    config: &IrlsConfig,
    need_hat_diag: bool,
) -> SoResult<GlmIrlsOutput> {
    config.validate()?;
    let n = ctx.x.nrows();
    let p = ctx.x.ncols();
    let mut beta = init.beta;
    validate_finite_slice("beta_init", &beta)?;

    let mut eta = match init.eta {
        Some(e) => e,
        None => {
            let mut e = vec![0.0_f64; n];
            compute_eta_into(ctx.x, &beta, ctx.offset, &mut e)?;
            e
        }
    };
    let (mut mu, mut dev) = match (init.mu, init.deviance) {
        (Some(m), Some(d)) => {
            if !d.is_finite() {
                return Err(SoError::NumericalInstability(
                    "solve_irls: initial deviance is non-finite".to_owned(),
                ));
            }
            (m, d)
        }
        _ => {
            let mut m = vec![0.0_f64; n];
            let d = eval_mu_deviance_from_eta(ctx, &eta, &mut m)?;
            (m, d)
        }
    };
    let mut dev_pen = dev + ridge_deviance_penalty(&beta, config);

    let aug_rows = if config.ridge > 0.0 { n + p } else { n };
    let mut qr_wx: Option<Mat<f64>> = None;
    let mut qr_wz: Vec<f64> = Vec::new();
    let mut s_full_buf: Option<Vec<f64>> = None;
    let mut seq_scratch = FisherChunkScratch::new(ctx.chunk_rows, p);
    let mut gram = Mat::<f64>::zeros(p, p);
    let mut rhs = vec![0.0_f64; p];
    let mut delta = vec![0.0_f64; p];
    let mut beta_try = vec![0.0_f64; p];
    let mut eta_try = vec![0.0_f64; n];
    let mut mu_try = vec![0.0_f64; n];
    let mut actual_step = vec![0.0_f64; p];

    let ridge_start = usize::from(!config.penalize_first);
    let mut iterations = 0usize;
    let mut converged = false;
    let mut last_rank = 0usize;

    for iter in 0..config.max_iter {
        iterations = iter + 1;

        let mut resolved_chol = false;
        if !FORCE_QR
            && let Some(rw_sq) =
                assemble_fisher_system(ctx, &eta, &mu, &mut gram, &mut rhs, &mut seq_scratch)?
        {
            if config.ridge > 0.0 {
                for j in ridge_start..p {
                    gram[(j, j)] += config.ridge;
                    rhs[j] -= config.ridge * beta[j];
                }
            }
            if let Some(eq_chol) = EquilibratedChol::try_factor(gram.as_ref())
                && let Some(mut d_chol) = eq_chol.solve(&rhs)
                && let Some(inv) = eq_chol.inverse()
            {
                let err_bound = rhs_rounding_error_bound(
                    gram.as_ref(),
                    inv.as_ref(),
                    rw_sq.sqrt(),
                    ctx.chunk_rows,
                );
                let s = inf_norm(&beta).max(inf_norm(&d_chol));
                let scale = if s > 0.0 { s } else { 1.0 };
                let threshold = 0.1 * config.tol.max(1e-12) * scale;
                if err_bound > threshold {
                    let s_full = s_full_buf.get_or_insert_with(|| vec![0.0_f64; n]);
                    for (i, slot) in s_full.iter_mut().enumerate() {
                        let pw = ctx.prior_weights.map_or(1.0, |v| v[i]);
                        let (_, _, si) =
                            glm_row_weight_and_score(ctx, eta[i], mu[i], ctx.y[i], pw, i)?;
                        *slot = si;
                    }
                    if compensated_gemv_t_into(0.0, &mut rhs, 1.0, ctx.x, s_full).is_ok() {
                        #[cfg(test)]
                        bump_glm_solver_count(|c| c.compensated_replays += 1);
                        if config.ridge > 0.0 {
                            for (rhs_j, &b_j) in rhs.iter_mut().zip(beta.iter()).skip(ridge_start) {
                                *rhs_j -= config.ridge * b_j;
                            }
                        }
                        if let Some(refined) = eq_chol.solve(&rhs) {
                            d_chol = refined;
                        }
                    }
                }
                #[cfg(test)]
                bump_glm_solver_count(|c| c.chol_steps += 1);
                last_rank = p;
                delta.copy_from_slice(&d_chol);
                resolved_chol = true;
            }
        }

        if !resolved_chol {
            #[cfg(test)]
            bump_glm_solver_count(|c| c.qr_fallbacks += 1);
            let wx = qr_wx.get_or_insert_with(|| Mat::<f64>::zeros(aug_rows, p));
            if qr_wz.len() != aug_rows {
                qr_wz.resize(aug_rows, 0.0);
            }
            build_glm_qr_system(ctx, &eta, &mu, config, wx, &mut qr_wz)?;
            let qr = ColPivQrSolver::factor_equilibrated(wx.as_ref())?;
            last_rank = qr.rank();
            let beta_cand = col_to_vec(qr.solve_ls(col_ref_from_slice(&qr_wz))?.as_ref());
            for ((d, &bc), &bo) in delta.iter_mut().zip(beta_cand.iter()).zip(beta.iter()) {
                *d = bc - bo;
            }
        }

        // Exact step-halving safeguard matching `so_optim::solve_irls`.
        let mut step = 1.0_f64;
        let mut accepted: Option<(f64, f64)> = None;
        let wiggle = 1e-12 * dev_pen.abs().max(1.0);

        for _ in 0..=config.max_step_halving {
            for ((bt, &bo), &di) in beta_try.iter_mut().zip(beta.iter()).zip(delta.iter()) {
                *bt = bo + step * di;
            }
            if let Some(d_try) = eval_eta_mu_deviance(ctx, &beta_try, &mut eta_try, &mut mu_try) {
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
        std::mem::swap(&mut eta, &mut eta_try);
        std::mem::swap(&mut mu, &mut mu_try);
        dev = dev_new;
        dev_pen = dev_pen_new;

        if rel_dev <= config.tol && rel_step <= config.tol {
            converged = true;
            break;
        }
    }

    // Recompute terminal (X^T W X + Lambda)^+ and optional hat diagonal directly at terminal eta.
    let mut xtwx_pinv = None;
    let mut hat_diag = None;
    let mut combined_w_opt = need_hat_diag.then(|| vec![0.0_f64; n]);

    let term_status = assemble_terminal_gram(
        ctx,
        &eta,
        &mu,
        &mut gram,
        &mut combined_w_opt,
        &mut seq_scratch,
    )?;

    if !matches!(term_status, TerminalGramStatus::Invalid) {
        let gram_ready = !FORCE_QR && matches!(term_status, TerminalGramStatus::Ok);
        if config.ridge == 0.0 {
            let mut resolved = false;
            if gram_ready
                && let Some(eq_chol) = EquilibratedChol::try_factor(gram.as_ref())
                && let Some(inv) = eq_chol.inverse()
            {
                let h_opt = if let Some(ref cw) = combined_w_opt {
                    weighted_hat_diag(&eq_chol, ctx.x, cw)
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
                let wx = qr_wx.get_or_insert_with(|| Mat::<f64>::zeros(aug_rows, p));
                if qr_wz.len() != aug_rows {
                    qr_wz.resize(aug_rows, 0.0);
                }
                if build_glm_qr_system(ctx, &eta, &mu, config, wx, &mut qr_wz).is_ok()
                    && let Ok(qr) = ColPivQrSolver::factor_equilibrated(wx.as_ref())
                {
                    last_rank = qr.rank();
                    xtwx_pinv = qr.xtx_pinv().ok();
                    if need_hat_diag {
                        hat_diag = qr.hat_diag().ok();
                    }
                }
            }
        } else {
            let mut resolved_pinv = false;
            if gram_ready {
                let mut gram_pen = gram.clone();
                for j in ridge_start..p {
                    gram_pen[(j, j)] += config.ridge;
                }
                if let Some(eq_chol) = EquilibratedChol::try_factor(gram_pen.as_ref())
                    && let Some(inv) = eq_chol.inverse()
                {
                    last_rank = p;
                    xtwx_pinv = Some(inv);
                    resolved_pinv = true;
                }
            }
            if !resolved_pinv {
                let wx = qr_wx.get_or_insert_with(|| Mat::<f64>::zeros(aug_rows, p));
                if qr_wz.len() != aug_rows {
                    qr_wz.resize(aug_rows, 0.0);
                }
                if build_glm_qr_system(ctx, &eta, &mu, config, wx, &mut qr_wz).is_ok()
                    && let Ok(qr) = ColPivQrSolver::factor_equilibrated(wx.as_ref())
                {
                    last_rank = qr.rank();
                    xtwx_pinv = qr.xtx_pinv().ok();
                }
            }
            if need_hat_diag {
                let h_opt = if gram_ready
                    && let Some(ref cw) = combined_w_opt
                    && let Some(eq_chol) = EquilibratedChol::try_factor(gram.as_ref())
                {
                    weighted_hat_diag(&eq_chol, ctx.x, cw)
                } else {
                    None
                };
                if let Some(h) = h_opt {
                    hat_diag = Some(h);
                } else {
                    let unpen_cfg = IrlsConfig {
                        ridge: 0.0,
                        ..config.clone()
                    };
                    let mut wx_unpen = Mat::<f64>::zeros(n, p);
                    let mut wz_unpen = vec![0.0_f64; n];
                    if build_glm_qr_system(ctx, &eta, &mu, &unpen_cfg, &mut wx_unpen, &mut wz_unpen)
                        .is_ok()
                    {
                        hat_diag = Some(
                            ColPivQrSolver::factor_equilibrated(wx_unpen.as_ref())?.hat_diag()?,
                        );
                    }
                }
            }
        }
    }

    // Populate fitted mean `mu` on zero-weight dead rows to preserve exact `inv_link(eta)` parity.
    if let Some(pw) = ctx.prior_weights {
        for (i, &w) in pw.iter().enumerate() {
            if w <= 0.0 {
                mu[i] = ctx.link.inv_link(eta[i]);
            }
        }
    }

    Ok(GlmIrlsOutput {
        beta,
        eta,
        mu,
        working_weights: combined_w_opt.unwrap_or_default(),
        deviance: dev,
        iterations,
        rank: last_rank,
        converged,
        xtwx_pinv,
        hat_diag,
    })
}

/// Compute $X^\top X$ using deterministic chunking when `use_par` is enabled, returning
/// `Ok(None)` on extreme-scale overflow so callers fall back cleanly to equilibrated QR.
fn compute_gram_xtx_candidate(
    x: MatRef<'_, f64>,
    chunk_rows: usize,
    use_par: bool,
) -> SoResult<Option<Mat<f64>>> {
    let n = x.nrows();
    let p = x.ncols();
    if !use_par || n <= chunk_rows {
        return match gram_xtx(x) {
            Ok(g) => Ok(Some(g)),
            Err(SoError::NumericalInstability(_)) => Ok(None),
            Err(err) => Err(err),
        };
    }
    let n_chunks = n.div_ceil(chunk_rows);
    let partials: Vec<Option<Mat<f64>>> = (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            let start = c * chunk_rows;
            let end = (start + chunk_rows).min(n);
            let x_chunk = x.subrows(start, end - start).map_err(map_error)?;
            match gram_xtx(x_chunk) {
                Ok(g) => Ok(Some(g)),
                Err(SoError::NumericalInstability(_)) => Ok(None),
                Err(err) => Err(err),
            }
        })
        .collect::<SoResult<Vec<_>>>()?;

    let mut gram_hi = Mat::<f64>::zeros(p, p);
    let mut gram_lo = vec![0.0_f64; p * p];
    for part_opt in partials {
        let Some(part) = part_opt else {
            return Ok(None);
        };
        for r in 0..p {
            let row_off = r * p;
            for c in 0..=r {
                let (s, e) = two_sum(gram_hi[(r, c)], part[(r, c)]);
                gram_hi[(r, c)] = s;
                gram_lo[row_off + c] += e;
            }
        }
    }
    if !finalize_merged_gram(&mut gram_hi, &gram_lo) {
        return Ok(None);
    }
    Ok(Some(gram_hi))
}

/// Compute safe initial coefficients $\beta_0$ (and optionally precomputed $\eta_0$) whose
/// linear predictor $\eta_0 = X \beta_0 + \text{offset}$ lies strictly inside the valid domain.
fn compute_initial_beta_and_eta(
    x: MatRef<'_, f64>,
    y: &[f64],
    family: GlmFamily,
    link: GlmLink,
    offset: Option<&[f64]>,
) -> SoResult<(Vec<f64>, Option<Vec<f64>>)> {
    let n = x.nrows();
    let p = x.ncols();
    let chunk_rows = glm_chunk_rows(p);
    let use_par = glm_use_par(n, p);

    // Factor X once: equilibrated Cholesky on tall-skinny well-conditioned X, else equilibrated QR.
    let eq_chol = if p >= 2 && n >= 4 * p {
        compute_gram_xtx_candidate(x, chunk_rows, use_par)?
            .and_then(|gram| EquilibratedChol::try_factor(gram.as_ref()))
    } else {
        None
    };
    let qr_fallback = if eq_chol.is_none() {
        Some(ColPivQrSolver::factor_equilibrated(x)?)
    } else {
        None
    };

    let mut eta_check = vec![0.0_f64; n];
    let mut try_project = |target: &[f64]| -> SoResult<Option<(Vec<f64>, Vec<f64>)>> {
        if !target.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }
        let beta = if let Some(ref chol) = eq_chol {
            let rhs = match mat_vec_mul(x.transpose(), target) {
                Ok(v) => v,
                Err(SoError::NumericalInstability(_)) => return Ok(None),
                Err(err) => return Err(err),
            };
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
        if compute_eta_into(x, &beta, offset, &mut eta_check).is_err() {
            return Ok(None);
        }
        if eta_check
            .iter()
            .all(|&e| is_valid_eta_pair(family, link, e))
        {
            Ok(Some((beta, eta_check.clone())))
        } else {
            Ok(None)
        }
    };

    // Try projecting link(mu_0) - offset onto column space of X.
    let mu0 = family.initial_mu(y);
    let eta_target: Vec<f64> = mu0
        .iter()
        .enumerate()
        .map(|(i, &m)| link.link(m) - offset.map_or(0.0, |o| o[i]))
        .collect();
    if let Some((beta, eta)) = try_project(&eta_target)? {
        return Ok((beta, Some(eta)));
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
    if let Some((beta, eta)) = try_project(&const_target)? {
        return Ok((beta, Some(eta)));
    }

    Ok((vec![0.0_f64; p], None))
}

/// Fast deviance evaluation at constant initial mean `mu0` (e.g. `eta = 0` for Binomial).
fn eval_constant_mu_deviance(
    y: &[f64],
    family: GlmFamily,
    mu0: f64,
    prior_weights: Option<&[f64]>,
) -> f64 {
    let d0 = family.unit_deviance(0.0, mu0);
    let d1 = family.unit_deviance(1.0, mu0);
    let mut dev = 0.0_f64;
    for (i, &yi) in y.iter().enumerate() {
        let wi = prior_weights.map_or(1.0, |w| w[i]);
        if wi <= 0.0 {
            continue;
        }
        let du = if yi == 0.0 {
            d0
        } else if yi == 1.0 {
            d1
        } else {
            family.unit_deviance(yi, mu0)
        };
        dev += wi * du;
    }
    dev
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
    let (b0, _) = if active_rows.len() < n && !active_rows.is_empty() {
        let x_act = Mat::from_fn(active_rows.len(), 1, |_, _| 1.0);
        let y_act: Vec<f64> = active_rows.iter().map(|&i| y[i]).collect();
        let off_act: Option<Vec<f64>> = offset.map(|o| active_rows.iter().map(|&i| o[i]).collect());
        compute_initial_beta_and_eta(x_act.as_ref(), &y_act, family, link, off_act.as_deref())
    } else {
        compute_initial_beta_and_eta(x_null.as_ref(), y, family, link, offset)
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

/// Summary accumulators produced by the fused post-fit residual pass.
struct PostFitDiagSummary {
    pearson_chi2: f64,
    binomial_ll: f64,
    w_sum: f64,
    wy_sum: f64,
    all_binary: bool,
    deviance_residuals: Vec<f64>,
    pearson_residuals: Vec<f64>,
    working_residuals: Vec<f64>,
}

struct ChunkPostFit {
    pearson_chi2: f64,
    binomial_ll: f64,
    w_sum: f64,
    wy_sum: f64,
    all_binary: bool,
}

/// Compute deviance/Pearson/working residuals, Pearson $\chi^2$, Binomial log-likelihood, and
/// null-deviance sufficient statistics in a single deterministic chunked (or parallel) pass.
fn compute_post_fit_diagnostics(
    ctx: GlmEvalCtx<'_>,
    eta: &[f64],
    mu: &[f64],
) -> PostFitDiagSummary {
    let n = ctx.y.len();
    let mut deviance_residuals = vec![0.0_f64; n];
    let mut pearson_residuals = vec![0.0_f64; n];
    let mut working_residuals = vec![0.0_f64; n];
    let is_binomial = ctx.family == GlmFamily::Binomial;

    let eval_chunk = |start: usize, dev_c: &mut [f64], pear_c: &mut [f64], work_c: &mut [f64]| {
        let mut p_chi2 = 0.0_f64;
        let mut b_ll = 0.0_f64;
        let mut w_sum = 0.0_f64;
        let mut wy_sum = 0.0_f64;
        let mut all_binary = true;

        for (k, ((d_slot, p_slot), w_slot)) in dev_c
            .iter_mut()
            .zip(pear_c.iter_mut())
            .zip(work_c.iter_mut())
            .enumerate()
        {
            let i = start + k;
            let wi = ctx.prior_weights.map_or(1.0, |w| w[i]);
            if wi <= 0.0 {
                continue;
            }
            let yi = ctx.y[i];
            let mi = mu[i];
            let ei = eta[i];
            w_sum += wi;
            wy_sum += wi * yi;
            if yi != 0.0 && yi != 1.0 {
                all_binary = false;
            }
            let var = ctx.family.variance(mi).max(1e-15);
            let diff = yi - mi;
            let sqrt_wi = if ctx.prior_weights.is_some() {
                wi.sqrt()
            } else {
                1.0
            };
            let p_res = sqrt_wi * diff / var.sqrt();
            p_chi2 += p_res * p_res;
            *p_slot = p_res;

            let d_unit = if is_binomial {
                let m = mi.clamp(1e-15, 1.0 - 1e-15);
                if yi == 1.0 {
                    let lm = m.ln();
                    b_ll += wi * lm;
                    (-2.0 * wi * lm).max(0.0)
                } else if yi == 0.0 {
                    let l1m = (1.0 - m).ln();
                    b_ll += wi * l1m;
                    (-2.0 * wi * l1m).max(0.0)
                } else {
                    let lm = m.ln();
                    let l1m = (1.0 - m).ln();
                    b_ll += wi * (yi * lm + (1.0 - yi) * l1m);
                    (wi * (2.0 * yi * (yi.ln() - lm) + 2.0 * (1.0 - yi) * ((1.0 - yi).ln() - l1m)))
                        .max(0.0)
                }
            } else {
                (wi * ctx.family.unit_deviance(yi, mi)).max(0.0)
            };
            let sign = if diff < 0.0 { -1.0 } else { 1.0 };
            *d_slot = sign * d_unit.sqrt();

            let dmu = ctx.link.dmu_deta_with_mean(ei, Some(mi));
            let dmu_safe = if dmu.abs() < 1e-15 {
                1e-15_f64.copysign(dmu)
            } else {
                dmu
            };
            *w_slot = diff / dmu_safe;
        }

        ChunkPostFit {
            pearson_chi2: p_chi2,
            binomial_ll: b_ll,
            w_sum,
            wy_sum,
            all_binary,
        }
    };

    let partials: Vec<ChunkPostFit> = if ctx.use_par {
        deviance_residuals
            .par_chunks_mut(ctx.chunk_rows)
            .zip(pearson_residuals.par_chunks_mut(ctx.chunk_rows))
            .zip(working_residuals.par_chunks_mut(ctx.chunk_rows))
            .enumerate()
            .map(|(c, ((dev_c, pear_c), work_c))| {
                eval_chunk(c * ctx.chunk_rows, dev_c, pear_c, work_c)
            })
            .collect()
    } else {
        deviance_residuals
            .chunks_mut(ctx.chunk_rows)
            .zip(pearson_residuals.chunks_mut(ctx.chunk_rows))
            .zip(working_residuals.chunks_mut(ctx.chunk_rows))
            .enumerate()
            .map(|(c, ((dev_c, pear_c), work_c))| {
                eval_chunk(c * ctx.chunk_rows, dev_c, pear_c, work_c)
            })
            .collect()
    };

    let mut chi2_hi = 0.0_f64;
    let mut chi2_lo = 0.0_f64;
    let mut ll_hi = 0.0_f64;
    let mut ll_lo = 0.0_f64;
    let mut w_sum = 0.0_f64;
    let mut wy_sum = 0.0_f64;
    let mut all_binary = true;
    for part in partials {
        let (s, e) = two_sum(chi2_hi, part.pearson_chi2);
        chi2_hi = s;
        chi2_lo += e;
        let (ls, le) = two_sum(ll_hi, part.binomial_ll);
        ll_hi = ls;
        ll_lo += le;
        w_sum += part.w_sum;
        wy_sum += part.wy_sum;
        all_binary &= part.all_binary;
    }

    PostFitDiagSummary {
        pearson_chi2: chi2_hi + chi2_lo,
        binomial_ll: ll_hi + ll_lo,
        w_sum,
        wy_sum,
        all_binary,
        deviance_residuals,
        pearson_residuals,
        working_residuals,
    }
}

/// Lazily materialized equilibrated QR factorization of active design rows $X_{\text{act}}$.
struct XActQrCache {
    qr: ColPivQrSolver,
    scales: Vec<f64>,
    x_eq: Mat<f64>,
}

fn ensure_x_act_qr<'a>(
    cache: &'a mut Option<XActQrCache>,
    x: MatRef<'_, f64>,
    active_rows_opt: Option<&[usize]>,
    n_act: usize,
) -> SoResult<&'a XActQrCache> {
    if cache.is_none() {
        #[cfg(test)]
        bump_glm_solver_count(|c| c.post_qr_checks += 1);
        let p = x.ncols();
        let (qr, scales, _is_zero, x_eq) = if let Some(rows) = active_rows_opt {
            let x_act = Mat::from_fn(n_act, p, |r, j| x[(rows[r], j)]);
            crate::utils::factor_equilibrated_qr_mat(x_act.as_ref(), n_act)?
        } else {
            crate::utils::factor_equilibrated_qr_mat(x, n_act)?
        };
        *cache = Some(XActQrCache { qr, scales, x_eq });
    }
    cache.as_ref().ok_or_else(|| {
        SoError::NumericalInstability(
            "GlmModel::fit: failed to materialize equilibrated QR".to_owned(),
        )
    })
}

/// Generalized Linear Model estimator backed by condition-guarded equilibrated Cholesky IRLS
/// with automatic column-equilibrated QR fallback.
#[derive(Debug, Clone, Copy, Default)]
pub struct GlmModel;

impl GlmModel {
    /// Fit a Generalized Linear Model on design matrix `x` ($n \times p$) and response `y`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs, family/link domain, weights, offsets, missing policy,
    /// or configuration are invalid.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &GlmConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<GlmFit> {
        config.missing.validate_for_estimation("GlmModel::fit")?;
        if !config.weights.is_uniform() && config.prior_weights.is_some() {
            return Err(SoError::InvalidInput(
                "GlmConfig cannot specify both non-uniform `weights` and `prior_weights` (var_weights)"
                    .to_owned(),
            ));
        }
        let n_raw = x.nrows();
        let p = x.ncols();
        if n_raw == 0 || p == 0 {
            return Err(SoError::InvalidInput(format!(
                "GlmModel::fit: design matrix must be non-empty, got {n_raw}x{p}"
            )));
        }
        if y.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "GlmModel::fit response y".to_owned(),
                expected: n_raw,
                actual: y.len(),
            });
        }
        validate_glm_aux_lengths(config, n_raw)?;
        config.family.validate()?;
        let link = config.link.unwrap_or_else(|| config.family.default_link());
        link.validate()?;
        if let ScaleMethod::Fixed(s) = config.scale_method {
            validate_positive("ScaleMethod::Fixed", s)?;
        }
        let names = resolve_col_names(p, col_names)?;

        if config.missing == MissingPolicy::Raise {
            validate_finite_mat("x", x)?;
            validate_finite_slice("y", y)?;
            config.family.validate_response(y)?;
            return Self::fit_inner::<false>(x, y, config, link, names, None, n_raw, false);
        }

        // MissingPolicy::Omit: scan y, all columns of X, offset, weights, and prior_weights
        // unconditionally for ±Inf and drop NaN rows listwise.
        let x_cols: Vec<Vec<f64>> = (0..p)
            .map(|j| (0..n_raw).map(|i| x[(i, j)]).collect())
            .collect();
        let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(p + 4);
        scan_cols.push(("y", y));
        for col in &x_cols {
            scan_cols.push(("x", col.as_slice()));
        }
        if let Some(ref off) = config.offset {
            scan_cols.push(("offset", off.as_slice()));
        }
        if let Some(w_raw) = config.weights.as_slice() {
            scan_cols.push(("weights", w_raw));
        }
        if let Some(ref pw) = config.prior_weights {
            scan_cols.push(("prior_weights", pw.as_slice()));
        }
        let kept_rows = config.missing.listwise_kept_rows(n_raw, &scan_cols)?;
        let has_interior = MissingPolicy::has_interior_omission(&kept_rows);
        let mut cfg_sub = subset_glm_config(config, &kept_rows)?;
        cfg_sub.missing = MissingPolicy::Raise;

        if kept_rows.len() == n_raw {
            config.family.validate_response(y)?;
            return Self::fit_inner::<false>(x, y, &cfg_sub, link, names, None, n_raw, false);
        }

        let n_ret = kept_rows.len();
        let x_sub = Mat::from_fn(n_ret, p, |r, j| x[(kept_rows[r], j)]);
        let y_sub: Vec<f64> = kept_rows.iter().map(|&i| y[i]).collect();
        config.family.validate_response(&y_sub)?;
        Self::fit_inner::<false>(
            x_sub.as_ref(),
            &y_sub,
            &cfg_sub,
            link,
            names,
            None,
            n_raw,
            has_interior,
        )
    }

    /// Parse a Wilkinson–Rogers formula (including any `offset(...)` terms), atomically
    /// listwise-align formula columns and auxiliary arrays (`weights`, `prior_weights`,
    /// `offset`, `clusters`, `time_ids`) via [`Formula::materialize_with_aux`], and fit a GLM.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on `MissingPolicy::Propagate`, `±Inf` in formula or auxiliary arrays,
    /// formula errors, missing response, or GLM estimation errors.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        missing: MissingPolicy,
        config: &GlmConfig,
    ) -> SoResult<GlmFit> {
        missing.validate_for_estimation("GlmModel::fit_formula")?;
        if !config.weights.is_uniform() && config.prior_weights.is_some() {
            return Err(SoError::InvalidInput(
                "GlmConfig cannot specify both non-uniform `weights` and `prior_weights` (var_weights)"
                    .to_owned(),
            ));
        }
        let n_raw = table.nrows();
        validate_glm_aux_lengths(config, n_raw)?;

        let parsed = Formula::parse(formula)?;
        let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
        if let Some(ref off) = config.offset {
            aux_numeric.push(("offset", off.as_slice()));
        }
        if let Some(w_raw) = config.weights.as_slice() {
            aux_numeric.push(("weights", w_raw));
        }
        if let Some(ref pw) = config.prior_weights {
            aux_numeric.push(("prior_weights", pw.as_slice()));
        }
        let dm = parsed.materialize_with_aux(table, missing, &aux_numeric, &[])?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError(
                "GlmModel::fit_formula requires a two-sided formula with a response variable"
                    .to_owned(),
            )
        })?;
        let y = col_to_vec(y_col.as_ref());
        validate_xy("GlmModel::fit_formula", dm.x.as_ref(), &y)?;

        let has_interior = dm.has_interior_omission();
        let mut cfg = subset_glm_config(config, &dm.kept_rows)?;
        cfg.missing = MissingPolicy::Raise;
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
        Self::fit_inner::<false>(
            dm.x.as_ref(),
            &y,
            &cfg,
            link,
            dm.col_names,
            Some(dm.encoding),
            n_raw,
            has_interior,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal IRLS fit assembly with full sample-lineage metadata"
    )]
    fn fit_inner<const FORCE_QR: bool>(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &GlmConfig,
        link: GlmLink,
        col_names: Vec<String>,
        encoding: Option<FormulaEncoding>,
        n_obs_raw: usize,
        has_interior_omission: bool,
    ) -> SoResult<GlmFit> {
        let n = x.nrows();
        let p = x.ncols();
        let offset = config.offset.as_deref();

        if !config.weights.is_uniform() && config.prior_weights.is_some() {
            return Err(SoError::InvalidInput(
                "GlmConfig cannot specify both non-uniform `weights` and `prior_weights` (var_weights)"
                    .to_owned(),
            ));
        }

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

        // Resolve typed weight semantics vs legacy EDM `prior_weights` (`var_weights`).
        let (weight_kind, w_irls_owned, weight_scale, n_eff) = if let Some(ref pw) =
            config.prior_weights
        {
            if pw.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "GlmModel::fit prior_weights".to_owned(),
                    expected: n,
                    actual: pw.len(),
                });
            }
            validate_finite_slice("prior_weights", pw)?;
            let mut n_pos = 0usize;
            for (idx, &w) in pw.iter().enumerate() {
                if w < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "GlmModel::fit: prior weight at index {idx} is negative ({w})"
                    )));
                }
                if w > 0.0 {
                    n_pos += 1;
                }
            }
            if n_pos == 0 {
                return Err(SoError::InsufficientObservations {
                    context: "GlmModel::fit active observations".to_owned(),
                    required: 1,
                    actual: 0,
                });
            }
            (WeightKind::Analytic, Some(pw.clone()), 1.0, n_pos as f64)
        } else {
            let wk = config.weights.kind();
            let ne = config.weights.n_eff(n)?;
            match wk {
                WeightKind::Uniform => (WeightKind::Uniform, None, 1.0, ne),
                WeightKind::Frequency => {
                    let (w_opt, _) = equilibrate_full_weights(&config.weights, n)?;
                    (WeightKind::Frequency, w_opt, 1.0, ne)
                }
                WeightKind::Analytic => {
                    let is_fixed_phi = matches!(config.scale_method, ScaleMethod::Fixed(_))
                        || (matches!(config.scale_method, ScaleMethod::Auto)
                            && config.family.has_unit_dispersion());
                    if is_fixed_phi && matches!(config.vcov_kind, VcovKind::Homoskedastic) {
                        return Err(SoError::InvalidInput(
                            "GLM with Weights::Analytic and fixed dispersion (Binomial/Poisson/NegativeBinomial with ScaleMethod::Auto, or ScaleMethod::Fixed) does not support VcovKind::Homoskedastic because analytic weights are only defined up to a positive scale; use Weights::Frequency for replicate counts, prior_weights (var_weights) for exact trial/exposure divisors, Quasi*/ScaleMethod::Pearson for estimated dispersion, or a sandwich VcovKind (HC0–HC4/Clustered)"
                                .to_owned(),
                        ));
                    }
                    let (w_opt, scale_w) = equilibrate_full_weights(&config.weights, n)?;
                    (WeightKind::Analytic, w_opt, scale_w, ne)
                }
                WeightKind::Sampling => {
                    let (w_eq_opt, _) = equilibrate_full_weights(&config.weights, n)?;
                    let w_eq = w_eq_opt.unwrap_or_default();
                    let w_sum: f64 = w_eq.iter().sum();
                    if !w_sum.is_finite() || w_sum <= 0.0 {
                        return Err(SoError::NumericalInstability(
                            "GlmModel::fit: failed to normalize Sampling weights".to_owned(),
                        ));
                    }
                    let norm_factor = ne / w_sum;
                    let w_norm: Vec<f64> = w_eq
                        .into_iter()
                        .map(|wi| if wi > 0.0 { wi * norm_factor } else { 0.0 })
                        .collect();
                    (WeightKind::Sampling, Some(w_norm), 1.0, ne)
                }
            }
        };

        let prior_weights = w_irls_owned.as_deref();
        let has_zero_prior = prior_weights.is_some_and(|pw| pw.iter().any(|&w| w <= 0.0));
        validate_weights_vcov_compatibility(
            weight_kind,
            config.vcov_kind,
            has_interior_omission,
            has_zero_prior,
        )?;
        let active_rows_opt: Option<Vec<usize>> = if has_zero_prior {
            prior_weights.map(|pw| (0..n).filter(|&i| pw[i] > 0.0).collect())
        } else {
            None
        };
        let n_act = active_rows_opt.as_ref().map_or(n, Vec::len);
        if n_act == 0 {
            return Err(SoError::InsufficientObservations {
                context: "GlmModel::fit active observations".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        // For Binomial/QuasiBinomial with monotone links and no offset, beta = 0 (eta = 0)
        // is strictly in domain and globally majorizes Logit/Probit curvature, avoiding an
        // unnecessary initial O(n p^2) OLS projection + 50k link evaluations.
        let zero_init_eligible = offset.is_none()
            && matches!(
                config.family,
                GlmFamily::Binomial | GlmFamily::QuasiBinomial
            )
            && matches!(link, GlmLink::Logit | GlmLink::Probit | GlmLink::CLogLog)
            && config.irls.max_iter >= 15;

        let init_state = if zero_init_eligible {
            let mu0 = link.inv_link(0.0);
            let dev0 = eval_constant_mu_deviance(y, config.family, mu0, prior_weights);
            GlmInitState {
                beta: vec![0.0_f64; p],
                eta: Some(vec![0.0_f64; n]),
                mu: Some(vec![mu0; n]),
                deviance: Some(dev0),
            }
        } else if let Some(ref active_rows) = active_rows_opt {
            let x_act = Mat::from_fn(n_act, p, |r, j| x[(active_rows[r], j)]);
            let y_act: Vec<f64> = active_rows.iter().map(|&i| y[i]).collect();
            let off_act: Option<Vec<f64>> =
                offset.map(|o| active_rows.iter().map(|&i| o[i]).collect());
            let (beta, _) = compute_initial_beta_and_eta(
                x_act.as_ref(),
                &y_act,
                config.family,
                link,
                off_act.as_deref(),
            )?;
            GlmInitState {
                beta,
                eta: None,
                mu: None,
                deviance: None,
            }
        } else {
            let (beta, eta_opt) = compute_initial_beta_and_eta(x, y, config.family, link, offset)?;
            GlmInitState {
                beta,
                eta: eta_opt,
                mu: None,
                deviance: None,
            }
        };

        let need_hat_diag = matches!(
            config.vcov_kind,
            VcovKind::HC2 | VcovKind::HC3 | VcovKind::HC4
        );
        let chunk_rows = glm_chunk_rows(p);
        let use_par = glm_use_par(n, p);

        let ctx = GlmEvalCtx {
            x,
            y,
            family: config.family,
            link,
            offset,
            prior_weights,
            chunk_rows,
            use_par,
        };
        let irls_res = if p >= 2 && n >= 4 * p {
            solve_glm_irls_fast_inner::<FORCE_QR>(ctx, init_state, &config.irls, need_hat_diag)?
        } else {
            let adapter = GlmIrlsAdapter {
                y,
                family: config.family,
                link,
                prior_weights,
            };
            let res = solve_irls(
                &adapter,
                x,
                &init_state.beta,
                offset,
                prior_weights,
                &config.irls,
            )?;
            let mu = res.eta.iter().map(|&e| link.inv_link(e)).collect();
            GlmIrlsOutput {
                beta: res.beta,
                eta: res.eta,
                mu,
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
        //
        // Equilibrated QR on X_act is materialized lazily ONLY when `rank < p` (since
        // rank(X_act) <= p makes rank < rank(X_act) impossible at full rank) or when
        // Binomial/QuasiBinomial hits the high-|eta| / non-convergence SVD check.
        if config.irls.ridge == 0.0 {
            let mut x_act_qr_cache: Option<XActQrCache> = None;

            if rank < p {
                let cached =
                    ensure_x_act_qr(&mut x_act_qr_cache, x, active_rows_opt.as_deref(), n_act)?;
                let rank_x0 = cached.qr.rank();
                if rank < rank_x0 {
                    return Err(SoError::NumericalInstability(format!(
                        "GlmModel::fit: Fisher working weights collapsed design rank ({rank} < {rank_x0}); possible separation"
                    )));
                }
            }

            if matches!(
                config.family,
                GlmFamily::Binomial | GlmFamily::QuasiBinomial
            ) {
                let mut max_abs_lin = 0.0_f64;
                let mut all_binary = true;
                let mut all_separated = true;
                for i in 0..n {
                    if prior_weights.is_some_and(|pw| pw[i] <= 0.0) {
                        continue;
                    }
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
                    let cached =
                        ensure_x_act_qr(&mut x_act_qr_cache, x, active_rows_opt.as_deref(), n_act)?;
                    let rank_x0 = cached.qr.rank();
                    if rank_x0 > 0 {
                        let wx_act_eq = Mat::from_fn(n_act, p, |r, c| {
                            let i = active_rows_opt.as_ref().map_or(r, |rows| rows[r]);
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
                            (ww_true * pw).max(0.0).sqrt() * cached.x_eq[(r, c)]
                        });
                        let svd0 = SvdSolver::factor_thin(cached.x_eq.as_ref())?;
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
                            .zip(cached.scales.iter())
                            .fold(0.0_f64, |acc, (&b, &s)| acc.max((b * s).abs()));
                        if s0_min > 0.0
                            && (!sw_min.is_finite()
                                || sw_min <= 1e-5 * s0_min
                                || beta_eq_inf > 200.0)
                        {
                            return Err(SoError::NumericalInstability(format!(
                                "GlmModel::fit: complete or quasi-complete separation detected (Fisher sigma_W/sigma_0 = {:.3e}, max |eta| = {max_abs_lin:.2})",
                                sw_min / s0_min
                            )));
                        }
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

        let df_resid = (n_eff - (rank as f64)).max(0.0);
        let mu = irls_res.mu;

        let post = compute_post_fit_diagnostics(ctx, &irls_res.eta, &mu);
        let pearson_chi2_eq = post.pearson_chi2;
        let deviance_residuals = post.deviance_residuals;
        let pearson_residuals = post.pearson_residuals;
        let working_residuals = post.working_residuals;

        let scale_eq = match config.scale_method {
            ScaleMethod::Auto => {
                if config.family.has_unit_dispersion() {
                    1.0
                } else if df_resid > 0.0 {
                    pearson_chi2_eq / df_resid
                } else {
                    1.0
                }
            }
            ScaleMethod::Pearson => {
                if df_resid > 0.0 {
                    pearson_chi2_eq / df_resid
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
            ScaleMethod::Fixed(s) => s / weight_scale,
        };
        let scale = match config.scale_method {
            ScaleMethod::Fixed(s) => s,
            _ => scale_eq * weight_scale,
        };
        let deviance = irls_res.deviance * weight_scale;
        let pearson_chi2 = pearson_chi2_eq * weight_scale;

        let bread = irls_res
            .xtwx_pinv
            .unwrap_or_else(|| Mat::<f64>::zeros(p, p));

        let vcov = if matches!(config.vcov_kind, VcovKind::Homoskedastic) {
            let mut v = Mat::from_fn(p, p, |i, j| scale_eq * bread[(i, j)]);
            symmetrize(&mut v)?;
            v
        } else {
            // Exact GLM score vectors: s_i = w_i * (y_i - mu_i) / V(mu_i) * g'(eta_i) * x_i.
            let scores = Mat::from_fn(n, p, |i, j| {
                let wi = prior_weights.map_or(1.0, |w| w[i]);
                if wi <= 0.0 {
                    return 0.0;
                }
                let mi = mu[i];
                let dmu = link.dmu_deta_with_mean(irls_res.eta[i], Some(mi));
                let var = config.family.variance(mi).max(1e-15);
                wi * (y[i] - mi) * (dmu / var) * x[(i, j)]
            });
            // Reuse equilibrated Cholesky hat diagonal when available; otherwise QR fallback.
            // Under Frequency weights, convert aggregated leverage to unit leverage h_i^{agg} / w_i.
            let hat_diag: Option<Vec<f64>> = if need_hat_diag {
                let mut h = if let Some(hat) = irls_res.hat_diag {
                    hat
                } else {
                    let wx = Mat::from_fn(n, p, |i, j| {
                        irls_res.working_weights[i].max(0.0).sqrt() * x[(i, j)]
                    });
                    ColPivQrSolver::factor_equilibrated(wx.as_ref())?.hat_diag()?
                };
                if let Some(pw) = prior_weights {
                    for (hi, &wi) in h.iter_mut().zip(pw.iter()) {
                        if wi <= 0.0 {
                            *hi = 0.0;
                        } else if weight_kind == WeightKind::Frequency {
                            *hi /= wi;
                        }
                    }
                }
                Some(h)
            } else {
                None
            };
            let mut req = VcovRequest::new(config.vcov_kind, df_resid)
                .with_sigma2(scale_eq)
                .with_weight_kind(weight_kind)
                .with_has_interior_omission(has_interior_omission);
            if let Some(pw) = prior_weights {
                req.weights = Some(pw);
            }
            if let Some(ref h) = hat_diag {
                req = req.with_hat_diag(h);
            }
            if let Some(ref ways) = config.clusters {
                if ways.len() == 1 {
                    req = req.with_cluster(ClusterSpec::OneWay(&ways[0]));
                } else if !ways.is_empty() {
                    let refs: Vec<&[usize]> = ways.iter().map(Vec::as_slice).collect();
                    req = req.with_cluster(ClusterSpec::MultiWay(refs));
                }
            } else if let Some(ref tids) = config.time_ids {
                let lags = match config.vcov_kind {
                    VcovKind::DriscollKraay { lags } => lags,
                    _ => None,
                };
                req = req.with_cluster(ClusterSpec::DriscollKraay {
                    time_ids: tids.as_slice(),
                    lags,
                });
            }
            compute_sandwich_vcov(bread.as_ref(), scores.as_ref(), &req)?
        };

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, conf_int) =
            normal_inference(&irls_res.beta, &std_errors, config.alpha)?;

        let null_deviance_eq = if offset.is_none()
            && matches!(
                config.family,
                GlmFamily::Binomial | GlmFamily::QuasiBinomial
            )
            && post.all_binary
        {
            let mu0 = if post.w_sum > 0.0 {
                post.wy_sum / post.w_sum
            } else {
                0.0
            };
            let d1 = config.family.unit_deviance(1.0, mu0);
            let d0 = config.family.unit_deviance(0.0, mu0);
            post.wy_sum * d1 + (post.w_sum - post.wy_sum).max(0.0) * d0
        } else {
            compute_null_deviance(y, config.family, link, offset, prior_weights, &config.irls)?
        };
        let null_deviance = null_deviance_eq * weight_scale;

        let rf = rank as f64;
        let (log_likelihood, aic, bic) = if weight_kind == WeightKind::Sampling {
            (f64::NAN, f64::NAN, f64::NAN)
        } else {
            let ll = if config.family == GlmFamily::Binomial {
                post.binomial_ll
            } else {
                config
                    .family
                    .log_likelihood_typed(y, &mu, prior_weights, weight_kind, scale_eq)
            };
            (ll, -2.0 * ll + 2.0 * rf, -2.0 * ll + n_eff.ln() * rf)
        };

        let normalized_weights = prior_weights.map(|w| {
            let s: f64 = w.iter().copied().filter(|&v| v > 0.0).sum();
            if s > 0.0 && s.is_finite() {
                w.iter()
                    .map(|&v| if v > 0.0 { v / s } else { 0.0 })
                    .collect()
            } else {
                vec![0.0; w.len()]
            }
        });
        let retained_offset = offset.map(<[f64]>::to_vec);

        let is_fixed_dispersion = config.prior_weights.is_none()
            && (matches!(config.scale_method, ScaleMethod::Fixed(_))
                || (matches!(config.scale_method, ScaleMethod::Auto)
                    && config.family.has_unit_dispersion()));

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
            deviance,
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
            n_obs_raw,
            n_active: n_act,
            n_eff,
            weight_kind,
            has_interior_omission,
            col_names,
            encoding,
            normalized_weights,
            retained_offset,
            xtwx_pinv: Some(bread),
            scale_eq,
            irls_weights: w_irls_owned,
            is_fixed_dispersion,
            alpha: config.alpha,
        })
    }
}

fn validate_glm_aux_lengths(config: &GlmConfig, n_raw: usize) -> SoResult<()> {
    if let Some(ref off) = config.offset
        && off.len() != n_raw
    {
        return Err(SoError::DimensionMismatch {
            context: "GlmConfig offset".to_owned(),
            expected: n_raw,
            actual: off.len(),
        });
    }
    if let Some(w_raw) = config.weights.as_slice()
        && w_raw.len() != n_raw
    {
        return Err(SoError::DimensionMismatch {
            context: "GlmConfig weights".to_owned(),
            expected: n_raw,
            actual: w_raw.len(),
        });
    }
    if let Some(ref pw) = config.prior_weights
        && pw.len() != n_raw
    {
        return Err(SoError::DimensionMismatch {
            context: "GlmConfig prior_weights".to_owned(),
            expected: n_raw,
            actual: pw.len(),
        });
    }
    if let Some(ref ways) = config.clusters {
        for (idx, way) in ways.iter().enumerate() {
            if way.len() != n_raw {
                return Err(SoError::DimensionMismatch {
                    context: format!("GlmConfig clusters[{idx}]"),
                    expected: n_raw,
                    actual: way.len(),
                });
            }
        }
    }
    if let Some(ref tids) = config.time_ids
        && tids.len() != n_raw
    {
        return Err(SoError::DimensionMismatch {
            context: "GlmConfig time_ids".to_owned(),
            expected: n_raw,
            actual: tids.len(),
        });
    }
    Ok(())
}

fn subset_glm_config(config: &GlmConfig, kept_rows: &[usize]) -> SoResult<GlmConfig> {
    let mut out = config.clone();
    if !config.weights.is_uniform() {
        out.weights = config.weights.select_rows(kept_rows)?;
    }
    if let Some(ref pw) = config.prior_weights {
        let mut sliced = Vec::with_capacity(kept_rows.len());
        let mut has_pos = false;
        for (pos, &r) in kept_rows.iter().enumerate() {
            let v = pw[r];
            if !v.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "prior_weights".to_owned(),
                    index: pos,
                });
            }
            if v < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "GlmModel::fit: prior weight at index {pos} is negative ({v})"
                )));
            }
            if v > 0.0 {
                has_pos = true;
            }
            sliced.push(v);
        }
        if !has_pos {
            return Err(SoError::InvalidInput(
                "sum of prior_weights must be strictly positive".to_owned(),
            ));
        }
        out.prior_weights = Some(sliced);
    }
    if let Some(ref off) = config.offset {
        out.offset = Some(kept_rows.iter().map(|&r| off[r]).collect());
    }
    if let Some(ref ways) = config.clusters {
        out.clusters = Some(
            ways.iter()
                .map(|w| kept_rows.iter().map(|&r| w[r]).collect())
                .collect(),
        );
    }
    if let Some(ref tids) = config.time_ids {
        out.time_ids = Some(kept_rows.iter().map(|&r| tids[r]).collect());
    }
    Ok(out)
}

/// Cancellation-free NB2 log-likelihood and dispersion derivatives with respect to
/// $\phi = \ln \alpha = -\ln \theta$ ($\operatorname{Var}(Y \mid \mu) = \mu + \alpha \mu^2$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nb2LogLikEval {
    /// Exact cancellation-free log-likelihood excess $\ell_{\text{NB2}}(\mu, \alpha) - \ell_{\text{Pois}}(\mu)$.
    pub delta_ll: f64,
    /// Total NB2 log-likelihood $\ell_{\text{NB2}}(\mu, \alpha) = \ell_{\text{Pois}}(\mu) + \Delta \ell$.
    pub log_likelihood: f64,
    /// First derivative $\partial \ell_{\text{NB2}} / \partial \phi$ (`0.0` when `need_derivs == false`).
    pub d_ll_dphi: f64,
    /// Second derivative $\partial^2 \ell_{\text{NB2}} / \partial \phi^2$ (`0.0` when `need_derivs == false`).
    pub d2_ll_dphi2: f64,
}

/// Evaluate the weighted NB2 log-likelihood excess $\Delta \ell_{\text{NB2}-\text{Pois}}$,
/// total log-likelihood $\ell_{\text{NB2}}(\mu, e^\phi)$, and optional first and second
/// derivatives $(\partial \ell / \partial \phi, \partial^2 \ell / \partial \phi^2)$ at
/// $\phi = \ln \alpha$ using cancellation-free small-count and small-$\alpha$ expansions.
///
/// Shared by `so-reg` discrete NB2 MLE and `so-panel` HDFE Negative Binomial profile MLE
/// with zero duplicated special-function math.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] if inputs are empty, mismatched, negative, or non-finite.
pub fn nb2_loglik_and_derivs(
    y: &[f64],
    mu: &[f64],
    weights: Option<&[f64]>,
    phi: f64,
    need_derivs: bool,
) -> SoResult<Nb2LogLikEval> {
    let n = y.len();
    if n == 0 {
        return Err(SoError::InvalidInput(
            "nb2_loglik_and_derivs requires non-empty slices".to_owned(),
        ));
    }
    if mu.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "nb2_loglik_and_derivs mu".to_owned(),
            expected: n,
            actual: mu.len(),
        });
    }
    if let Some(w) = weights
        && w.len() != n
    {
        return Err(SoError::DimensionMismatch {
            context: "nb2_loglik_and_derivs weights".to_owned(),
            expected: n,
            actual: w.len(),
        });
    }
    if !phi.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "phi".to_owned(),
            index: 0,
        });
    }

    let phi_c = phi.clamp(-40.0, 20.0);
    let alpha = phi_c.exp();
    let cache = Nb2DispCache::new(alpha, need_derivs, need_derivs);
    let r = cache.r;

    let mut delta_acc = NeumaierSum::new();
    let mut pois_acc = NeumaierSum::new();
    let mut g_acc = NeumaierSum::new();
    let mut h_acc = NeumaierSum::new();

    for i in 0..n {
        let wi = match weights {
            Some(w) => {
                let v = w[i];
                if !v.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "weights".to_owned(),
                        index: i,
                    });
                }
                if v < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "nb2_loglik_and_derivs weight at index {i} must be non-negative, got {v}"
                    )));
                }
                v
            }
            None => 1.0,
        };
        if wi == 0.0 {
            continue;
        }
        let yi = y[i];
        if !yi.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "y".to_owned(),
                index: i,
            });
        }
        if yi < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "nb2_loglik_and_derivs response at index {i} must be non-negative, got {yi}"
            )));
        }
        let raw_mu = mu[i];
        if !raw_mu.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "mu".to_owned(),
                index: i,
            });
        }
        if raw_mu <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "nb2_loglik_and_derivs mean at index {i} must be strictly positive, got {raw_mu}"
            )));
        }

        let mui = raw_mu.max(1e-15);
        let u = alpha * mui;
        let ln1p_u = u.ln_1p();
        let (a_val, da_dphi, d2a_dphi2) = nb2_a_terms(yi, &cache, need_derivs, need_derivs);
        let b_plus_mu = if u < 1e-3 {
            -yi * ln1p_u + (u * mui) * nb2_f0_small(u)
        } else {
            -(yi + r) * ln1p_u + mui
        };
        delta_acc.add(wi * (a_val + b_plus_mu));
        pois_acc.add(wi * (yi * mui.ln() - mui - lgamma(yi + 1.0)));

        if need_derivs {
            let inv_1pu = 1.0 / (1.0 + u);
            let f1_term = if u < 1e-3 {
                (u * mui) * nb2_f1_small(u)
            } else {
                r * (ln1p_u - u * inv_1pu)
            };
            let db_dphi = f1_term - yi * u * inv_1pu;
            let d2b_dphi2 = -f1_term + (mui - yi) * u * (inv_1pu * inv_1pu);
            g_acc.add(wi * (da_dphi + db_dphi));
            h_acc.add(wi * (d2a_dphi2 + d2b_dphi2));
        }
    }

    let delta_ll = delta_acc.sum();
    let log_likelihood = pois_acc.sum() + delta_ll;
    Ok(Nb2LogLikEval {
        delta_ll,
        log_likelihood,
        d_ll_dphi: if need_derivs { g_acc.sum() } else { 0.0 },
        d2_ll_dphi2: if need_derivs { h_acc.sum() } else { 0.0 },
    })
}

#[cfg(test)]
mod derivative_tests {
    use super::*;
    use so_core::SoRng;
    use so_linalg::{mat_ref_row_major, mat_to_row_major};

    fn fit_glm_force_qr(x: MatRef<'_, f64>, y: &[f64], config: &GlmConfig) -> SoResult<GlmFit> {
        let (_, p) = validate_xy("fit_glm_force_qr", x, y)?;
        config.family.validate()?;
        config.family.validate_response(y)?;
        let link = config.link.unwrap_or_else(|| config.family.default_link());
        link.validate()?;
        let names = resolve_col_names(p, None)?;
        GlmModel::fit_inner::<true>(x, y, config, link, names, None, x.nrows(), false)
    }

    fn assert_glm_parity(lhs: &GlmFit, rhs: &GlmFit, coef_tol: f64, se_tol: f64, label: &str) {
        assert_eq!(lhs.converged, rhs.converged, "{label}: converged");
        assert_eq!(lhs.rank, rhs.rank, "{label}: rank");
        for (j, (&a, &b)) in lhs
            .coefficients
            .iter()
            .zip(rhs.coefficients.iter())
            .enumerate()
        {
            let err = (a - b).abs();
            let scale = b.abs().max(1.0);
            assert!(
                err <= coef_tol * scale,
                "{label}: coef[{j}] fast={a:.16e}, qr={b:.16e}, err={err:.3e}"
            );
        }
        for (j, (&a, &b)) in lhs.std_errors.iter().zip(rhs.std_errors.iter()).enumerate() {
            let err = (a - b).abs();
            let scale = b.abs().max(1.0);
            assert!(
                err <= se_tol * scale,
                "{label}: se[{j}] fast={a:.16e}, qr={b:.16e}, err={err:.3e}"
            );
        }
        assert!(
            (lhs.deviance - rhs.deviance).abs() <= coef_tol * rhs.deviance.abs().max(1.0),
            "{label}: deviance fast={}, qr={}",
            lhs.deviance,
            rhs.deviance
        );
        assert!(
            (lhs.null_deviance - rhs.null_deviance).abs()
                <= se_tol * rhs.null_deviance.abs().max(1.0),
            "{label}: null_deviance fast={}, qr={}",
            lhs.null_deviance,
            rhs.null_deviance
        );
        assert!(
            (lhs.log_likelihood - rhs.log_likelihood).abs()
                <= se_tol * rhs.log_likelihood.abs().max(1.0),
            "{label}: log_likelihood fast={}, qr={}",
            lhs.log_likelihood,
            rhs.log_likelihood
        );
        assert!(
            (lhs.aic - rhs.aic).abs() <= se_tol * rhs.aic.abs().max(1.0),
            "{label}: aic fast={}, qr={}",
            lhs.aic,
            rhs.aic
        );
        assert!(
            (lhs.bic - rhs.bic).abs() <= se_tol * rhs.bic.abs().max(1.0),
            "{label}: bic fast={}, qr={}",
            lhs.bic,
            rhs.bic
        );
    }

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

    #[test]
    fn glm_cholesky_fast_path_matches_qr_across_families_and_layouts() {
        let mut rng = SoRng::seed(2026_11);
        let n = 400usize;
        let p = 6usize;
        let x = Mat::from_fn(
            n,
            p,
            |_, j| {
                if j == 0 { 1.0 } else { rng.standard_normal() }
            },
        );
        let x_rm_buf = mat_to_row_major(x.as_ref());
        let x_rm = mat_ref_row_major(&x_rm_buf, n, p).unwrap();
        let beta_true = [0.15, -0.45, 0.35, -0.2, 0.5, -0.3];
        let eta_true = mat_vec_mul(x.as_ref(), &beta_true).unwrap();

        let y_bin: Vec<f64> = eta_true
            .iter()
            .map(|&e| if rng.next_f64() < expit(e) { 1.0 } else { 0.0 })
            .collect();
        let y_pois: Vec<f64> = eta_true
            .iter()
            .map(|&e| (0.4 + 0.3 * e).exp().round().max(0.0))
            .collect();
        let y_gam: Vec<f64> = eta_true
            .iter()
            .map(|&e| (0.5 + 0.25 * e + 0.15 * rng.standard_normal()).exp())
            .collect();
        let y_gauss: Vec<f64> = eta_true
            .iter()
            .map(|&e| e + 0.6 * rng.standard_normal())
            .collect();
        let offset: Vec<f64> = (0..n).map(|i| 0.05 * ((i % 7) as f64 - 3.0)).collect();
        let pw: Vec<f64> = (0..n).map(|i| 0.5 + ((i % 3) as f64) * 0.5).collect();

        // 1. Binomial Logit on BOTH column-major and row-major views (incl. HC3 leverage).
        for (layout, x_view) in [("col_major", x.as_ref()), ("row_major", x_rm)] {
            let mut cfg = GlmConfig::new(GlmFamily::Binomial).with_vcov_kind(VcovKind::HC3);
            cfg.irls.tol = 1e-12;
            reset_glm_solver_counts();
            let fast = GlmModel::fit(x_view, &y_bin, &cfg, None).unwrap();
            let counts = glm_solver_counts();
            assert!(
                counts.chol_steps > 0 && counts.qr_fallbacks == 0 && counts.post_qr_checks == 0,
                "{layout}: expected pure Cholesky fast path with zero post-QR, got {counts:?}"
            );
            let qr = fit_glm_force_qr(x_view, &y_bin, &cfg).unwrap();
            assert_glm_parity(&fast, &qr, 1e-13, 1e-12, &format!("binomial_hc3_{layout}"));
        }

        // 2. Poisson Log with offset, prior weights, and HC2 leverage.
        let mut cfg_p = GlmConfig::new(GlmFamily::Poisson)
            .with_link(GlmLink::Log)
            .with_offset(offset)
            .with_prior_weights(pw.clone())
            .with_vcov_kind(VcovKind::HC2);
        cfg_p.irls.tol = 1e-12;
        reset_glm_solver_counts();
        let p_fast = GlmModel::fit(x_rm, &y_pois, &cfg_p, None).unwrap();
        let p_counts = glm_solver_counts();
        assert!(p_counts.chol_steps > 0 && p_counts.qr_fallbacks == 0);
        let p_qr = fit_glm_force_qr(x_rm, &y_pois, &cfg_p).unwrap();
        assert_glm_parity(&p_fast, &p_qr, 1e-13, 1e-12, "poisson_log");

        // 3. Gamma Log + ridge penalty.
        let mut cfg_g = GlmConfig::new(GlmFamily::Gamma).with_link(GlmLink::Log);
        cfg_g.irls.tol = 1e-12;
        cfg_g.irls.ridge = 0.75;
        cfg_g.irls.penalize_first = false;
        reset_glm_solver_counts();
        let g_fast = GlmModel::fit(x.as_ref(), &y_gam, &cfg_g, None).unwrap();
        assert!(glm_solver_counts().qr_fallbacks == 0);
        let g_qr = fit_glm_force_qr(x.as_ref(), &y_gam, &cfg_g).unwrap();
        assert_glm_parity(&g_fast, &g_qr, 1e-13, 1e-12, "gamma_log_ridge");

        // 4. Gaussian Identity with prior weights.
        let mut cfg_n = GlmConfig::new(GlmFamily::Gaussian).with_prior_weights(pw);
        cfg_n.irls.tol = 1e-12;
        reset_glm_solver_counts();
        let n_fast = GlmModel::fit(x_rm, &y_gauss, &cfg_n, None).unwrap();
        assert!(glm_solver_counts().qr_fallbacks == 0);
        let n_qr = fit_glm_force_qr(x_rm, &y_gauss, &cfg_n).unwrap();
        assert_glm_parity(&n_fast, &n_qr, 1e-13, 1e-12, "gaussian_id");
    }

    #[test]
    fn glm_parallel_chunked_matches_sequential_deterministically() {
        let mut rng = SoRng::seed(2026_22);
        let n = 5_000usize;
        let p = 8usize;
        let x = Mat::from_fn(
            n,
            p,
            |_, j| {
                if j == 0 { 1.0 } else { rng.standard_normal() }
            },
        );
        let x_rm_buf = mat_to_row_major(x.as_ref());
        let x_rm = mat_ref_row_major(&x_rm_buf, n, p).unwrap();
        let beta_true = [-0.1, 0.3, -0.25, 0.4, -0.2, 0.15, -0.35, 0.2];
        let eta_true = mat_vec_mul(x_rm, &beta_true).unwrap();
        let y: Vec<f64> = eta_true
            .iter()
            .map(|&e| if rng.next_f64() < expit(e) { 1.0 } else { 0.0 })
            .collect();

        let cfg = GlmConfig::new(GlmFamily::Binomial);
        let chunk_rows = glm_chunk_rows(p);
        let init_par = GlmInitState {
            beta: vec![0.0; p],
            eta: Some(vec![0.0; n]),
            mu: Some(vec![0.5; n]),
            deviance: Some(eval_constant_mu_deviance(
                &y,
                GlmFamily::Binomial,
                0.5,
                None,
            )),
        };
        let init_seq = GlmInitState {
            beta: vec![0.0; p],
            eta: Some(vec![0.0; n]),
            mu: Some(vec![0.5; n]),
            deviance: Some(eval_constant_mu_deviance(
                &y,
                GlmFamily::Binomial,
                0.5,
                None,
            )),
        };
        let ctx_par = GlmEvalCtx {
            x: x_rm,
            y: &y,
            family: GlmFamily::Binomial,
            link: GlmLink::Logit,
            offset: None,
            prior_weights: None,
            chunk_rows,
            use_par: true,
        };
        let ctx_seq = GlmEvalCtx {
            use_par: false,
            ..ctx_par
        };
        let r_par =
            solve_glm_irls_fast_inner::<false>(ctx_par, init_par, &cfg.irls, false).unwrap();
        let r_seq =
            solve_glm_irls_fast_inner::<false>(ctx_seq, init_seq, &cfg.irls, false).unwrap();

        assert_eq!(r_par.iterations, r_seq.iterations);
        assert_eq!(r_par.rank, r_seq.rank);
        for j in 0..p {
            assert_eq!(
                r_par.beta[j].to_bits(),
                r_seq.beta[j].to_bits(),
                "parallel vs sequential beta[{j}] must be bit-identical"
            );
        }
        assert_eq!(r_par.deviance.to_bits(), r_seq.deviance.to_bits());

        // Also compare parallel fast path directly against forced-QR reference (< 1e-13).
        let fit_fast = GlmModel::fit(x_rm, &y, &cfg, None).unwrap();
        let fit_qr = fit_glm_force_qr(x_rm, &y, &cfg).unwrap();
        assert_glm_parity(&fit_fast, &fit_qr, 1e-13, 1e-12, "binomial_5k_par_vs_qr");
    }

    #[test]
    fn glm_adversarial_collinear_ill_conditioned_separated_and_extreme_scales() {
        let mut rng = SoRng::seed(2026_33);
        let n = 160usize;
        let x_base = Mat::from_fn(
            n,
            3,
            |_, j| {
                if j == 0 { 1.0 } else { rng.standard_normal() }
            },
        );
        let y_bin: Vec<f64> = (0..n)
            .map(|i| {
                let lin = -0.1 + 0.6 * x_base[(i, 1)] - 0.5 * x_base[(i, 2)];
                if rng.next_f64() < expit(lin) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let mut cfg = GlmConfig::new(GlmFamily::Binomial);
        cfg.irls.tol = 1e-12;

        // 1. Exact collinearity -> automatic QR fallback with exact rank and SEs.
        let x_col = Mat::from_fn(n, 4, |i, j| match j {
            0 => x_base[(i, 0)],
            1 => x_base[(i, 1)],
            2 => x_base[(i, 2)],
            _ => 2.0 * x_base[(i, 1)] - 0.5 * x_base[(i, 0)],
        });
        reset_glm_solver_counts();
        let f_col = GlmModel::fit(x_col.as_ref(), &y_bin, &cfg, None).unwrap();
        let counts_col = glm_solver_counts();
        assert!(
            counts_col.qr_fallbacks > 0 && counts_col.post_qr_checks > 0,
            "collinear design must trigger QR fallback and rank check, got {counts_col:?}"
        );
        assert_eq!(f_col.rank, 3);
        let f_col_qr = fit_glm_force_qr(x_col.as_ref(), &y_bin, &cfg).unwrap();
        assert_glm_parity(&f_col, &f_col_qr, 1e-12, 1e-11, "collinear");

        // 2. Near-collinear ill-conditioned (kappa ~ 1e5 > 1e3 guard) -> automatic QR fallback.
        let x_ill = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => x_base[(i, 1)],
            _ => x_base[(i, 1)] + 1e-5 * x_base[(i, 2)],
        });
        reset_glm_solver_counts();
        let f_ill = GlmModel::fit(x_ill.as_ref(), &y_bin, &cfg, None).unwrap();
        assert!(glm_solver_counts().qr_fallbacks > 0);
        let f_ill_qr = fit_glm_force_qr(x_ill.as_ref(), &y_bin, &cfg).unwrap();
        assert_glm_parity(&f_ill, &f_ill_qr, 1e-12, 1e-10, "ill_conditioned");

        // 3. Complete separation -> deterministic NumericalInstability.
        let x_sep = Mat::from_fn(40, 2, |i, j| if j == 0 { 1.0 } else { (i as f64) - 19.5 });
        let y_sep: Vec<f64> = (0..40).map(|i| if i >= 20 { 1.0 } else { 0.0 }).collect();
        assert!(matches!(
            GlmModel::fit(x_sep.as_ref(), &y_sep, &cfg, None),
            Err(SoError::NumericalInstability(_))
        ));

        // 4. Near-separated (steep slopes, interior overlap) -> converges matching QR.
        let mut y_ns: Vec<f64> = (0..n)
            .map(|i| {
                let lin = 3.2 * x_base[(i, 1)] - 2.6 * x_base[(i, 2)];
                if rng.next_f64() < expit(lin) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        if let Some(i_pos) = (0..n).find(|&i| 3.2 * x_base[(i, 1)] - 2.6 * x_base[(i, 2)] > 0.5) {
            y_ns[i_pos] = 0.0;
        }
        if let Some(i_neg) = (0..n).find(|&i| 3.2 * x_base[(i, 1)] - 2.6 * x_base[(i, 2)] < -0.5) {
            y_ns[i_neg] = 1.0;
        }
        let f_ns = GlmModel::fit(x_base.as_ref(), &y_ns, &cfg, None).unwrap();
        let f_ns_qr = fit_glm_force_qr(x_base.as_ref(), &y_ns, &cfg).unwrap();
        assert_glm_parity(&f_ns, &f_ns_qr, 1e-12, 1e-11, "near_separated");

        // 5. Extreme mixed scales (1e8 and 1e-8) + Gram-overflow scale (1e150).
        let f_ref = GlmModel::fit(x_base.as_ref(), &y_bin, &cfg, None).unwrap();
        let scales8 = [1.0, 1e8, 1e-8];
        let x_s8 = Mat::from_fn(n, 3, |i, j| x_base[(i, j)] * scales8[j]);
        let f_s8 = GlmModel::fit(x_s8.as_ref(), &y_bin, &cfg, None).unwrap();
        let f_s8_qr = fit_glm_force_qr(x_s8.as_ref(), &y_bin, &cfg).unwrap();
        assert_glm_parity(&f_s8, &f_s8_qr, 1e-12, 1e-11, "scale_1e8");
        for (j, &sc) in scales8.iter().enumerate() {
            assert!(
                (f_s8.coefficients[j] * sc - f_ref.coefficients[j]).abs() < 1e-12,
                "scale 1e8 equivariance coef[{j}]"
            );
            assert!(
                (f_s8.std_errors[j] * sc - f_ref.std_errors[j]).abs() < 1e-11,
                "scale 1e8 equivariance se[{j}]"
            );
        }

        let scales150 = [1.0, 1e150, 1.0];
        let x_s150 = Mat::from_fn(n, 3, |i, j| x_base[(i, j)] * scales150[j]);
        reset_glm_solver_counts();
        let f_s150 = GlmModel::fit(x_s150.as_ref(), &y_bin, &cfg, None).unwrap();
        assert!(
            glm_solver_counts().qr_fallbacks > 0,
            "1e150 scale must trigger equilibrated QR fallback"
        );
        let f_s150_qr = fit_glm_force_qr(x_s150.as_ref(), &y_bin, &cfg).unwrap();
        assert_glm_parity(&f_s150, &f_s150_qr, 1e-12, 1e-11, "scale_1e150");
    }

    #[test]
    fn glm_small_beta_scale_aware_compensated_gemv_trigger() {
        // Low-R^2 Gaussian GLM (kappa ~ 140, ||r|| ~ 2e3 ||X beta||) with tiny beta ~ 1e-8
        // via both `y * 1e-8` and uniform `X * 1e8`: verifies the scale-aware threshold triggers
        // compensated GEMV replay and preserves relative QR parity without a `+ 1.0` floor.
        let mut rng = SoRng::seed(2026_88);
        let n = 400usize;
        let p = 4usize;
        let x = Mat::from_fn(n, p, |i, j| match j {
            0 => 1.0,
            1 => rng.standard_normal(),
            2 => ((i as f64) * 0.13).sin() + 1e-2 * rng.standard_normal(),
            _ => ((i as f64) * 0.13).sin() + 5e-3 * rng.standard_normal(),
        });
        let beta_unit = [1.0, -0.5, 0.75, -0.25];
        let signal = mat_vec_mul(x.as_ref(), &beta_unit).unwrap();

        let qr_ref = ColPivQrSolver::factor_equilibrated(x.as_ref()).unwrap();
        let raw_noise: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let noise_proj = qr_ref.solve_ls(col_ref_from_slice(&raw_noise)).unwrap();
        let noise_fit = mat_vec_mul(x.as_ref(), noise_proj.as_slice()).unwrap();
        let mut orth_noise: Vec<f64> = raw_noise
            .iter()
            .zip(noise_fit.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let sig_norm = so_linalg::dot(&signal, &signal).unwrap().sqrt();
        let noise_norm = so_linalg::dot(&orth_noise, &orth_noise).unwrap().sqrt();
        so_linalg::scal((2e3 * sig_norm) / noise_norm, &mut orth_noise);
        let y_unit: Vec<f64> = signal
            .iter()
            .zip(orth_noise.iter())
            .map(|(&s, &e)| s + e)
            .collect();

        let cfg = GlmConfig::new(GlmFamily::Gaussian);

        // 1. Response scaled by 1e-8 (beta ~ 1e-8).
        let y_tiny: Vec<f64> = y_unit.iter().map(|&v| v * 1e-8).collect();
        reset_glm_solver_counts();
        let fit_tiny = GlmModel::fit(x.as_ref(), &y_tiny, &cfg, None).unwrap();
        let counts_tiny = glm_solver_counts();
        assert!(
            counts_tiny.chol_steps > 0
                && counts_tiny.qr_fallbacks == 0
                && counts_tiny.compensated_replays > 0,
            "GLM y * 1e-8 must run Cholesky with compensated GEMV replay, got {counts_tiny:?}"
        );
        let qr_tiny = fit_glm_force_qr(x.as_ref(), &y_tiny, &cfg).unwrap();
        for j in 0..p {
            let rel = (fit_tiny.coefficients[j] - qr_tiny.coefficients[j]).abs()
                / qr_tiny.coefficients[j].abs();
            assert!(
                rel <= 1e-8,
                "GLM y * 1e-8 coef[{j}] rel err={rel:.3e}: got={:.16e}, qr={:.16e}",
                fit_tiny.coefficients[j],
                qr_tiny.coefficients[j]
            );
        }

        // 2. Uniformly scaled design X * 1e8 (beta ~ 1e-8).
        let x_big = Mat::from_fn(n, p, |i, j| x[(i, j)] * 1e8);
        reset_glm_solver_counts();
        let fit_big = GlmModel::fit(x_big.as_ref(), &y_unit, &cfg, None).unwrap();
        let counts_big = glm_solver_counts();
        assert!(
            counts_big.chol_steps > 0
                && counts_big.qr_fallbacks == 0
                && counts_big.compensated_replays > 0,
            "GLM X * 1e8 must run Cholesky with compensated GEMV replay, got {counts_big:?}"
        );
        let qr_big = fit_glm_force_qr(x_big.as_ref(), &y_unit, &cfg).unwrap();
        for j in 0..p {
            let rel = (fit_big.coefficients[j] - qr_big.coefficients[j]).abs()
                / qr_big.coefficients[j].abs();
            assert!(
                rel <= 1e-8,
                "GLM X * 1e8 coef[{j}] rel err={rel:.3e}: got={:.16e}, qr={:.16e}",
                fit_big.coefficients[j],
                qr_big.coefficients[j]
            );
        }
    }
}
