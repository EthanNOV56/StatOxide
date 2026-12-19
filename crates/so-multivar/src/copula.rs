//! Elliptical, Archimedean, and Regular/C/D-Vine Copulas with exact conditional $h$-functions,
//! Rosenblatt inverse sampling, analytical Kendall's $\tau$, and tail dependence coefficients.
//!
//! Includes:
//! - [`pseudo_observations`]: exact empirical probability integral transform $\frac{\operatorname{rank}_i}{n + 1}$
//! - [`BivariateCopula`]: `Independence`, `Gaussian`, `StudentT`, `Clayton`, `Gumbel`, `Frank`, `Joe`
//!   with exact `pdf`, `log_pdf`, `cdf`, `h_func`, `h_inv`, analytical `kendall_tau`,
//!   `(lambda_lower, lambda_upper)` tail dependence, MLE & inversion-of-$\tau$ estimation, and sampling
//! - [`GaussianCopula`] & [`StudentTCopula`]: arbitrary-dimension $d$ elliptical copulas (MLE + sampling)
//! - [`VineCopula`]: C-Vine, D-Vine, and Dißmann (2013) sequential MST R-Vine construction with
//!   AIC/BIC pair-copula family selection, exact joint `log_pdf`, and exact Rosenblatt inverse sampling

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, PI};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{Alternative, SoError, SoResult, SoRng, validate_finite_slice, validate_positive};
use so_dist::{ChiSquared, ContinuousDist, StudentT};
use so_linalg::{CholeskySolver, Mat, MatRef, col_ref_from_slice};
use so_optim::{brent_min, brent_root};
use so_special::{
    digamma, gauss_legendre_nodes_weights, lgamma, logaddexp, norm_cdf, norm_ppf, polygamma,
    trigamma,
};
use so_stats::{KendallVariant, TieMethod, corr_matrix, kendall_tau, rank_data};

use crate::utils::{
    EULER_GAMMA, aic_bic, nearest_spd_correlation, serde_mat, symmetrize, validate_data_mat,
    validate_square_symmetric,
};

const U_EPS: f64 = 1e-12;

#[inline]
fn validate_unit_prob(name: &str, u: f64) -> SoResult<f64> {
    if !u.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if !(0.0..=1.0).contains(&u) {
        return Err(SoError::InvalidInput(format!(
            "`{name}` must lie in [0, 1], got {u}"
        )));
    }
    Ok(u.clamp(U_EPS, 1.0 - U_EPS))
}

fn validate_unit_slice(name: &str, xs: &[f64]) -> SoResult<()> {
    validate_finite_slice(name, xs)?;
    for (i, &v) in xs.iter().enumerate() {
        if !(0.0..=1.0).contains(&v) {
            return Err(SoError::InvalidInput(format!(
                "`{name}[{i}]` must lie in [0, 1], got {v}"
            )));
        }
    }
    Ok(())
}

fn validate_unit_mat(
    context: &str,
    u: MatRef<'_, f64>,
    min_rows: usize,
    min_cols: usize,
) -> SoResult<()> {
    validate_data_mat(context, u, min_rows, min_cols)?;
    for j in 0..u.ncols() {
        for i in 0..u.nrows() {
            let v = u[(i, j)];
            if !(0.0..=1.0).contains(&v) {
                return Err(SoError::InvalidInput(format!(
                    "{context}: entry ({i}, {j}) = {v} lies outside [0, 1]"
                )));
            }
        }
    }
    Ok(())
}

// ============================================================================
// 1. Empirical Pseudo-Observations
// ============================================================================

/// Compute empirical copula pseudo-observations $u_{ij} = \frac{\operatorname{rank}(x_{ij})}{n + 1} \in (0, 1)$
/// column-wise using average-tie ranking.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.nrows() == 0`, [`SoError::InvalidInput`]
/// if `x.ncols() == 0`, or [`SoError::NonFiniteInput`] if `x` contains non-finite values.
pub fn pseudo_observations(x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    validate_data_mat("pseudo_observations", x, 1, 1)?;
    let n = x.nrows();
    let d = x.ncols();
    let denom = (n + 1) as f64;
    let mut out = Mat::<f64>::zeros(n, d);
    let mut col = vec![0.0_f64; n];

    for j in 0..d {
        for (i, slot) in col.iter_mut().enumerate() {
            *slot = x[(i, j)];
        }
        let ranks = rank_data(&col, TieMethod::Average)?;
        for (i, &r) in ranks.iter().enumerate() {
            out[(i, j)] = r / denom;
        }
    }
    Ok(out)
}

// ============================================================================
// 2. Bivariate Copulas (Elliptical & Archimedean)
// ============================================================================

/// Bivariate copula family selector for estimation and Vine Copula model selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BivariateCopulaFamily {
    /// Independence copula $C(u, v) = u v$.
    Independence,
    /// Bivariate Gaussian copula ($\rho \in (-1, 1)$).
    Gaussian,
    /// Bivariate Student-$t$ copula ($\rho \in (-1, 1)$, $\nu > 0$).
    StudentT,
    /// Clayton Archimedean copula ($\theta > 0$, lower tail dependence).
    Clayton,
    /// Gumbel–Hougaard Archimedean copula ($\theta \ge 1$, upper tail dependence).
    Gumbel,
    /// Frank Archimedean copula ($\theta \ne 0$, symmetric zero tail dependence).
    Frank,
    /// Joe Archimedean copula ($\theta \ge 1$, upper tail dependence).
    Joe,
}

/// Parametric bivariate copula supporting exact density, CDF, conditional $h$-function and
/// inverse $h^{-1}$, analytical Kendall's $\tau$, tail dependence, MLE / inversion-of-$\tau$
/// fitting, and exact Rosenblatt sampling.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BivariateCopula {
    /// Independence copula $C(u, v) = u v$.
    Independence,
    /// Bivariate Gaussian copula with correlation $\rho \in (-1, 1)$.
    Gaussian {
        /// Linear correlation parameter $\rho \in (-1, 1)$.
        rho: f64,
    },
    /// Bivariate Student-$t$ copula with correlation $\rho \in (-1, 1)$ and degrees of freedom $\nu > 0$.
    StudentT {
        /// Correlation parameter $\rho \in (-1, 1)$.
        rho: f64,
        /// Degrees of freedom $\nu > 0$.
        df: f64,
    },
    /// Clayton copula with dependence parameter $\theta > 0$.
    Clayton {
        /// Dependence parameter $\theta > 0$.
        theta: f64,
    },
    /// Gumbel copula with dependence parameter $\theta \ge 1$.
    Gumbel {
        /// Dependence parameter $\theta \ge 1$.
        theta: f64,
    },
    /// Frank copula with dependence parameter $\theta \ne 0$.
    Frank {
        /// Dependence parameter $\theta \ne 0$.
        theta: f64,
    },
    /// Joe copula with dependence parameter $\theta \ge 1$.
    Joe {
        /// Dependence parameter $\theta \ge 1$.
        theta: f64,
    },
}

/// First Debye function $D_1(\theta) = \frac{1}{\theta} \int_0^\theta \frac{t}{e^t - 1}\,dt$
/// evaluated via 32-point Gauss–Legendre quadrature to $< 10^{-14}$ accuracy.
fn debye1(theta: f64) -> f64 {
    if theta.abs() < 1e-8 {
        return 1.0 - 0.25 * theta + (theta * theta) / 36.0;
    }
    if theta < 0.0 {
        let a = -theta;
        return debye1(a) + 0.5 * a;
    }
    let (nodes, weights) = gauss_legendre_nodes_weights(32);
    let half = 0.5 * theta;
    let mut sum = 0.0_f64;
    for (&xi, &wi) in nodes.iter().zip(weights.iter()) {
        let t = half * (xi + 1.0);
        let integrand = if t < 1e-8 {
            1.0 - 0.5 * t + (t * t) / 12.0
        } else {
            t / t.exp_m1()
        };
        sum += wi * integrand;
    }
    0.5 * sum
}

/// Exact bivariate standard normal CDF $\Phi_2(x, y; \rho)$ via Plackett trigonometric
/// Gauss–Legendre quadrature with near-singular tail handling for $|\rho| \to 1$.
fn bivariate_normal_cdf(x: f64, y: f64, rho: f64) -> f64 {
    let u = norm_cdf(x);
    let v = norm_cdf(y);
    if rho.abs() < 1e-15 {
        return u * v;
    }
    let (nodes, weights) = gauss_legendre_nodes_weights(32);
    let eval_integrand = |theta: f64| -> f64 {
        let s = theta.sin();
        let c = theta.cos();
        let c2 = c * c;
        if c2 <= 1e-30 {
            return 0.0;
        }
        let arg = -(x * x - 2.0 * x * y * s + y * y) / (2.0 * c2);
        if arg < -740.0 { 0.0 } else { arg.exp() }
    };

    let asin_r = rho.clamp(-1.0, 1.0).asin();
    if rho.abs() <= 0.925 {
        // Direct integral from 0 to asin(rho)
        let half = 0.5 * asin_r;
        let mut acc = 0.0_f64;
        for (&xi, &wi) in nodes.iter().zip(weights.iter()) {
            acc += wi * eval_integrand(half * (xi + 1.0));
        }
        (u * v + (half * acc) / (2.0 * PI)).clamp(0.0, 1.0)
    } else if rho > 0.0 {
        // Integrate from asin(rho) to +pi/2 starting from upper Frechet bound min(u, v)
        let a = asin_r;
        let b = FRAC_PI_2;
        let half = 0.5 * (b - a);
        let mid = 0.5 * (b + a);
        let mut acc = 0.0_f64;
        for (&xi, &wi) in nodes.iter().zip(weights.iter()) {
            acc += wi * eval_integrand(mid + half * xi);
        }
        (u.min(v) - (half * acc) / (2.0 * PI)).clamp(0.0, 1.0)
    } else {
        // Integrate from -pi/2 to asin(rho) starting from lower Frechet bound max(u + v - 1, 0)
        let a = -FRAC_PI_2;
        let b = asin_r;
        let half = 0.5 * (b - a);
        let mid = 0.5 * (b + a);
        let mut acc = 0.0_f64;
        for (&xi, &wi) in nodes.iter().zip(weights.iter()) {
            acc += wi * eval_integrand(mid + half * xi);
        }
        ((u + v - 1.0).max(0.0) + (half * acc) / (2.0 * PI)).clamp(0.0, 1.0)
    }
}

/// Analytical Kendall's $\tau$ for Joe copula ($\theta \ge 1$) via `so_special::digamma`.
fn joe_tau(theta: f64) -> f64 {
    if (theta - 1.0).abs() < 1e-12 {
        return 0.0;
    }
    let a = 2.0 / theta;
    if (a - 1.0).abs() < 1e-5 {
        // Smooth Taylor expansion around a = 1 (theta = 2):
        // tau = 2 - a * (psi(a) - psi(1)) / (a - 1)
        let d = a - 1.0;
        let ratio =
            trigamma(1.0) + 0.5 * polygamma(2, 1.0) * d + (1.0 / 6.0) * polygamma(3, 1.0) * d * d;
        return (2.0 - a * ratio).clamp(0.0, 1.0);
    }
    (2.0 - (a * (digamma(a) + EULER_GAMMA)) / (a - 1.0)).clamp(0.0, 1.0)
}

/// Subtraction-free Frank denominator factor $B(u, v)$ satisfying
/// $D = (1 - e^{-\alpha}) - (1 - e^{-\alpha u})(1 - e^{-\alpha v}) = e^{-\alpha a} B(u, v)$
/// where $a = \min(u, v)$, $b = \max(u, v)$, and every term in $B(u, v)$ is non-negative.
#[inline]
fn frank_b_pos(u: f64, v: f64, alpha: f64) -> f64 {
    let a = u.min(v);
    let b = u.max(v);
    let t1 = -(-alpha * (1.0 - a)).exp_m1();
    let t2 = (-alpha * (b - a)).exp() * (-(-alpha * a).exp_m1());
    t1 + t2
}

/// Frank copula log-density for strictly positive $\alpha > 0$, exact up to $|\theta| \sim 10^6$.
fn frank_log_pdf_pos(u: f64, v: f64, alpha: f64) -> f64 {
    if alpha < 1e-8 {
        return 0.0;
    }
    let a = u.min(v);
    let b = u.max(v);
    let e1 = -(-alpha).exp_m1();
    let b_val = frank_b_pos(u, v, alpha);
    alpha.ln() + e1.ln() - alpha * (b - a) - 2.0 * b_val.ln()
}

/// Frank copula CDF $C_\alpha(u, v)$ for strictly positive $\alpha > 0$, exact up to $\alpha \sim 10^6$.
fn frank_cdf_pos(u: f64, v: f64, alpha: f64) -> f64 {
    if alpha <= 1.0 {
        if alpha < 1e-8 {
            return u * v;
        }
        let g1 = (-alpha).exp_m1();
        let gu = (-alpha * u).exp_m1();
        let gv = (-alpha * v).exp_m1();
        return (-((gu * gv) / g1).ln_1p() / alpha).clamp(0.0, u.min(v));
    }
    let a = u.min(v);
    let e1 = -(-alpha).exp_m1();
    let b_val = frank_b_pos(u, v, alpha);
    (a - (b_val.ln() - e1.ln()) / alpha).clamp(0.0, a)
}

/// Frank copula CDF $C_{-\alpha}(u, v) = u - C_\alpha(u, 1 - v)$ for strictly negative
/// $\theta = -\alpha < 0$, evaluated without catastrophic cancellation in the lower-left tail.
fn frank_cdf_neg(u: f64, v: f64, alpha: f64) -> f64 {
    if alpha <= 1.0 {
        if alpha < 1e-8 {
            return u * v;
        }
        return (u - frank_cdf_pos(u, 1.0 - v, alpha)).clamp(0.0, u.min(v));
    }
    let e1 = -(-alpha).exp_m1();
    if u + v <= 1.0 {
        // Exact identity: B(u, 1 - v) = E1 + exp(-alpha*(1 - u - v))*(1 - e^{-alpha*u})*(1 - e^{-alpha*v})
        let eu = -(-alpha * u).exp_m1();
        let ev = -(-alpha * v).exp_m1();
        let ratio = (-alpha * (1.0 - u - v)).exp() * (eu * ev / e1);
        (ratio.ln_1p() / alpha).clamp(0.0, u.min(v))
    } else {
        // u + v > 1: C_{-alpha}(u, v) = (u + v - 1) + (ln B(u, 1 - v) - ln E1) / alpha (both terms > 0)
        let b_val = frank_b_pos(u, 1.0 - v, alpha);
        ((u + v - 1.0) + (b_val.ln() - e1.ln()).max(0.0) / alpha).clamp(0.0, u.min(v))
    }
}

/// Frank copula conditional CDF $h(u \mid v) = \partial C_\alpha(u, v)/\partial v$ for $\alpha > 0$.
fn frank_h_pos(u: f64, v: f64, alpha: f64) -> f64 {
    if alpha < 1e-8 {
        return u;
    }
    if u <= 0.0 {
        return 0.0;
    }
    if u >= 1.0 {
        return 1.0;
    }
    let a = u.min(v);
    let b_val = frank_b_pos(u, v, alpha);
    let num = (-alpha * (v - a)).exp() * (-(-alpha * u).exp_m1());
    (num / b_val).clamp(0.0, 1.0)
}

/// Frank copula inverse conditional CDF $h^{-1}(p \mid v)$ solving $h_\alpha(u \mid v) = p$
/// in log-space without $e^{\alpha v}$ overflow or `1e-12` tail truncation.
fn frank_h_inv_pos(p: f64, v: f64, alpha: f64) -> f64 {
    if alpha < 1e-8 {
        return p;
    }
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let ln_p = p.ln();
    let ln_1m_p = (-p).ln_1p();
    let l_num = logaddexp(ln_1m_p - alpha * v, ln_p - alpha);
    let l_den = logaddexp(ln_p, ln_1m_p - alpha * v);
    let l_e = l_num - l_den;
    let u = if l_e < -0.1 {
        -l_e / alpha
    } else {
        let e1 = -(-alpha).exp_m1();
        let term = (ln_p + e1.ln() - l_den).exp();
        -((-term).max(-1.0 + f64::EPSILON).ln_1p()) / alpha
    };
    u.clamp(0.0, 1.0)
}

impl BivariateCopula {
    /// Validate copula parameters lie inside the family's legal domain.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if parameters are invalid.
    pub fn validate(&self) -> SoResult<()> {
        match *self {
            Self::Independence => Ok(()),
            Self::Gaussian { rho } => {
                if !rho.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "Gaussian::rho".to_owned(),
                        index: 0,
                    });
                }
                if rho <= -1.0 || rho >= 1.0 {
                    return Err(SoError::InvalidInput(format!(
                        "Gaussian copula rho must lie in (-1, 1), got {rho}"
                    )));
                }
                Ok(())
            }
            Self::StudentT { rho, df } => {
                if !rho.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "StudentT::rho".to_owned(),
                        index: 0,
                    });
                }
                if rho <= -1.0 || rho >= 1.0 {
                    return Err(SoError::InvalidInput(format!(
                        "StudentT copula rho must lie in (-1, 1), got {rho}"
                    )));
                }
                validate_positive("StudentT::df", df)
            }
            Self::Clayton { theta } => validate_positive("Clayton::theta", theta),
            Self::Gumbel { theta } => {
                if !theta.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "Gumbel::theta".to_owned(),
                        index: 0,
                    });
                }
                if theta < 1.0 {
                    return Err(SoError::InvalidInput(format!(
                        "Gumbel copula theta must be >= 1, got {theta}"
                    )));
                }
                Ok(())
            }
            Self::Frank { theta } => {
                if !theta.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "Frank::theta".to_owned(),
                        index: 0,
                    });
                }
                if theta == 0.0 {
                    return Err(SoError::InvalidInput(
                        "Frank copula theta must be non-zero (use Independence for theta = 0)"
                            .to_owned(),
                    ));
                }
                Ok(())
            }
            Self::Joe { theta } => {
                if !theta.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "Joe::theta".to_owned(),
                        index: 0,
                    });
                }
                if theta < 1.0 {
                    return Err(SoError::InvalidInput(format!(
                        "Joe copula theta must be >= 1, got {theta}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Family tag of this bivariate copula.
    #[must_use]
    pub const fn family(&self) -> BivariateCopulaFamily {
        match self {
            Self::Independence => BivariateCopulaFamily::Independence,
            Self::Gaussian { .. } => BivariateCopulaFamily::Gaussian,
            Self::StudentT { .. } => BivariateCopulaFamily::StudentT,
            Self::Clayton { .. } => BivariateCopulaFamily::Clayton,
            Self::Gumbel { .. } => BivariateCopulaFamily::Gumbel,
            Self::Frank { .. } => BivariateCopulaFamily::Frank,
            Self::Joe { .. } => BivariateCopulaFamily::Joe,
        }
    }

    /// Number of free parameters (`0` for Independence, `2` for StudentT, `1` for others).
    #[must_use]
    pub const fn n_params(&self) -> usize {
        match self {
            Self::Independence => 0,
            Self::StudentT { .. } => 2,
            Self::Gaussian { .. }
            | Self::Clayton { .. }
            | Self::Gumbel { .. }
            | Self::Frank { .. }
            | Self::Joe { .. } => 1,
        }
    }

    /// Natural logarithm of the bivariate copula density $\ln c(u, v)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if parameters or
    /// `(u, v)` are outside $[0, 1]$.
    pub fn log_pdf(&self, u: f64, v: f64) -> SoResult<f64> {
        self.validate()?;
        let u = validate_unit_prob("u", u)?;
        let v = validate_unit_prob("v", v)?;
        self.log_pdf_unchecked(u, v)
    }

    fn log_pdf_unchecked(&self, u: f64, v: f64) -> SoResult<f64> {
        match *self {
            Self::Independence => Ok(0.0),
            Self::Gaussian { rho } => {
                let x = norm_ppf(u);
                let y = norm_ppf(v);
                let r = 1.0 - rho * rho;
                Ok(-0.5 * r.ln() - (rho * rho * (x * x + y * y) - 2.0 * rho * x * y) / (2.0 * r))
            }
            Self::StudentT { rho, df } => {
                let t_dist = StudentT::new(df)?;
                let x = t_dist.ppf(u);
                let y = t_dist.ppf(v);
                let r = 1.0 - rho * rho;
                let c_const = lgamma(0.5 * (df + 2.0)) + lgamma(0.5 * df)
                    - 2.0 * lgamma(0.5 * (df + 1.0))
                    - 0.5 * r.ln();
                let quad = (x * x + y * y - 2.0 * rho * x * y) / (df * r);
                Ok(c_const - 0.5 * (df + 2.0) * quad.ln_1p()
                    + 0.5 * (df + 1.0) * ((x * x / df).ln_1p() + (y * y / df).ln_1p()))
            }
            Self::Clayton { theta } => {
                let lu = u.ln();
                let lv = v.ln();
                let a = -theta * lu;
                let b = -theta * lv;
                let m = a.max(b);
                let inner = ((a - m).exp() + (b - m).exp() - (-m).exp()).max(1e-300);
                let ln_sum = m + inner.ln();
                Ok((1.0 + theta).ln() - (1.0 + theta) * (lu + lv) - (2.0 + 1.0 / theta) * ln_sum)
            }
            Self::Gumbel { theta } => {
                if (theta - 1.0).abs() < 1e-12 {
                    return Ok(0.0);
                }
                let x = -u.ln();
                let y = -v.ln();
                let m = x.max(y);
                let a = m * ((x / m).powf(theta) + (y / m).powf(theta)).powf(1.0 / theta);
                Ok(-a - u.ln() - v.ln()
                    + (theta - 1.0) * (x.ln() + y.ln())
                    + (1.0 - 2.0 * theta) * a.ln()
                    + (a + theta - 1.0).ln())
            }
            Self::Frank { theta } => {
                if theta > 0.0 {
                    Ok(frank_log_pdf_pos(u, v, theta))
                } else {
                    Ok(frank_log_pdf_pos(u, 1.0 - v, -theta))
                }
            }
            Self::Joe { theta } => {
                if (theta - 1.0).abs() < 1e-12 {
                    return Ok(0.0);
                }
                let ub = 1.0 - u;
                let vb = 1.0 - v;
                let a = ub.powf(theta);
                let b = vb.powf(theta);
                let s = (a + b - a * b).max(1e-300);
                Ok((1.0 / theta - 2.0) * s.ln()
                    + (theta - 1.0) * (ub.ln() + vb.ln())
                    + (theta - 1.0 + s).ln())
            }
        }
    }

    /// Bivariate copula density $c(u, v) = \exp(\ln c(u, v))$.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`BivariateCopula::log_pdf`].
    pub fn pdf(&self, u: f64, v: f64) -> SoResult<f64> {
        Ok(self.log_pdf(u, v)?.exp())
    }

    /// Bivariate copula cumulative distribution function $C(u, v) = P(U \le u, V \le v)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if parameters or
    /// `(u, v)` are outside $[0, 1]$.
    pub fn cdf(&self, u: f64, v: f64) -> SoResult<f64> {
        self.validate()?;
        if !u.is_finite() || !v.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "BivariateCopula::cdf".to_owned(),
                index: 0,
            });
        }
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return Err(SoError::InvalidInput(format!(
                "BivariateCopula::cdf inputs must lie in [0, 1], got ({u}, {v})"
            )));
        }
        if u == 0.0 || v == 0.0 {
            return Ok(0.0);
        }
        if u == 1.0 {
            return Ok(v);
        }
        if v == 1.0 {
            return Ok(u);
        }

        match *self {
            Self::Independence => Ok(u * v),
            Self::Gaussian { rho } => Ok(bivariate_normal_cdf(norm_ppf(u), norm_ppf(v), rho)),
            Self::StudentT { .. } => {
                // Exact integral C(u, v) = int_0^v h(u | w) dw split at min(u, v) via 32-pt GL
                let (nodes, weights) = gauss_legendre_nodes_weights(32);
                let integrate_seg = |a: f64, b: f64| -> SoResult<f64> {
                    if b <= a {
                        return Ok(0.0);
                    }
                    let half = 0.5 * (b - a);
                    let mid = 0.5 * (b + a);
                    let mut acc = 0.0_f64;
                    for (&xi, &wi) in nodes.iter().zip(weights.iter()) {
                        let w = (mid + half * xi).clamp(U_EPS, 1.0 - U_EPS);
                        acc += wi * self.h_func_unchecked(u, w)?;
                    }
                    Ok(half * acc)
                };
                let split = u.min(v);
                let val = integrate_seg(0.0, split)? + integrate_seg(split, v)?;
                Ok(val.clamp(0.0, u.min(v)))
            }
            Self::Clayton { theta } => {
                let a = -theta * u.ln();
                let b = -theta * v.ln();
                let m = a.max(b);
                let inner = ((a - m).exp() + (b - m).exp() - (-m).exp()).max(1e-300);
                let ln_sum = m + inner.ln();
                Ok((-ln_sum / theta).exp().clamp(0.0, 1.0))
            }
            Self::Gumbel { theta } => {
                let x = -u.ln();
                let y = -v.ln();
                let m = x.max(y);
                let a = m * ((x / m).powf(theta) + (y / m).powf(theta)).powf(1.0 / theta);
                Ok((-a).exp().clamp(0.0, 1.0))
            }
            Self::Frank { theta } => {
                if theta > 0.0 {
                    Ok(frank_cdf_pos(u, v, theta))
                } else {
                    Ok(frank_cdf_neg(u, v, -theta))
                }
            }
            Self::Joe { theta } => {
                let a = (1.0 - u).powf(theta);
                let b = (1.0 - v).powf(theta);
                let s = (a + b - a * b).clamp(0.0, 1.0);
                Ok((1.0 - s.powf(1.0 / theta)).clamp(0.0, 1.0))
            }
        }
    }

    /// Conditional distribution function ($h$-function) $h(u \mid v) = \frac{\partial C(u, v)}{\partial v} = P(U \le u \mid V = v)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid inputs.
    pub fn h_func(&self, u: f64, v: f64) -> SoResult<f64> {
        self.validate()?;
        if matches!(self, Self::Frank { .. }) {
            if !u.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "u".to_owned(),
                    index: 0,
                });
            }
            if !v.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "v".to_owned(),
                    index: 0,
                });
            }
            if !(0.0..=1.0).contains(&u) {
                return Err(SoError::InvalidInput(format!(
                    "`u` must lie in [0, 1], got {u}"
                )));
            }
            if !(0.0..=1.0).contains(&v) {
                return Err(SoError::InvalidInput(format!(
                    "`v` must lie in [0, 1], got {v}"
                )));
            }
            return self.h_func_unchecked(u, v);
        }
        let u = validate_unit_prob("u", u)?;
        let v = validate_unit_prob("v", v)?;
        self.h_func_unchecked(u, v)
    }

    fn h_func_unchecked(&self, u: f64, v: f64) -> SoResult<f64> {
        match *self {
            Self::Independence => Ok(u),
            Self::Gaussian { rho } => {
                let x = norm_ppf(u);
                let y = norm_ppf(v);
                let z = (x - rho * y) / (1.0 - rho * rho).sqrt();
                Ok(norm_cdf(z).clamp(U_EPS, 1.0 - U_EPS))
            }
            Self::StudentT { rho, df } => {
                let t_df = StudentT::new(df)?;
                let t_df1 = StudentT::new(df + 1.0)?;
                let x = t_df.ppf(u);
                let y = t_df.ppf(v);
                let scale = ((df + y * y) * (1.0 - rho * rho) / (df + 1.0)).sqrt();
                Ok(t_df1.cdf((x - rho * y) / scale).clamp(U_EPS, 1.0 - U_EPS))
            }
            Self::Clayton { theta } => {
                let lu = u.ln();
                let lv = v.ln();
                let a = -theta * lu;
                let b = -theta * lv;
                let m = a.max(b);
                let inner = ((a - m).exp() + (b - m).exp() - (-m).exp()).max(1e-300);
                let ln_sum = m + inner.ln();
                let log_h = -(theta + 1.0) * lv - (1.0 + 1.0 / theta) * ln_sum;
                Ok(log_h.exp().clamp(U_EPS, 1.0 - U_EPS))
            }
            Self::Gumbel { theta } => {
                if (theta - 1.0).abs() < 1e-12 {
                    return Ok(u);
                }
                let x = -u.ln();
                let y = -v.ln();
                let m = x.max(y);
                let a = m * ((x / m).powf(theta) + (y / m).powf(theta)).powf(1.0 / theta);
                let log_h = -a - v.ln() + (1.0 - theta) * a.ln() + (theta - 1.0) * y.ln();
                Ok(log_h.exp().clamp(U_EPS, 1.0 - U_EPS))
            }
            Self::Frank { theta } => {
                if theta > 0.0 {
                    Ok(frank_h_pos(u, v, theta))
                } else {
                    Ok(frank_h_pos(u, 1.0 - v, -theta))
                }
            }
            Self::Joe { theta } => {
                if (theta - 1.0).abs() < 1e-12 {
                    return Ok(u);
                }
                let ub = 1.0 - u;
                let vb = 1.0 - v;
                let a = ub.powf(theta);
                let b = vb.powf(theta);
                let s = (a + b - a * b).max(1e-300);
                let val = s.powf(1.0 / theta - 1.0) * vb.powf(theta - 1.0) * (1.0 - a);
                Ok(val.clamp(U_EPS, 1.0 - U_EPS))
            }
        }
    }

    /// Exact inverse conditional distribution function $h^{-1}(p \mid v)$ returning $u \in (0, 1)$
    /// such that $h(u \mid v) = p$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::NonFiniteInput`], or convergence errors
    /// on invalid arguments.
    pub fn h_inv(&self, p: f64, v: f64) -> SoResult<f64> {
        self.validate()?;
        if matches!(self, Self::Frank { .. }) {
            if !p.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "p".to_owned(),
                    index: 0,
                });
            }
            if !v.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "v".to_owned(),
                    index: 0,
                });
            }
            if !(0.0..=1.0).contains(&p) {
                return Err(SoError::InvalidInput(format!(
                    "`p` must lie in [0, 1], got {p}"
                )));
            }
            if !(0.0..=1.0).contains(&v) {
                return Err(SoError::InvalidInput(format!(
                    "`v` must lie in [0, 1], got {v}"
                )));
            }
            return self.h_inv_unchecked(p, v);
        }
        let p = validate_unit_prob("p", p)?;
        let v = validate_unit_prob("v", v)?;
        self.h_inv_unchecked(p, v)
    }

    fn h_inv_unchecked(&self, p: f64, v: f64) -> SoResult<f64> {
        match *self {
            Self::Independence => Ok(p),
            Self::Gaussian { rho } => {
                let y = norm_ppf(v);
                let x = norm_ppf(p) * (1.0 - rho * rho).sqrt() + rho * y;
                Ok(norm_cdf(x).clamp(U_EPS, 1.0 - U_EPS))
            }
            Self::StudentT { rho, df } => {
                let t_df = StudentT::new(df)?;
                let t_df1 = StudentT::new(df + 1.0)?;
                let y = t_df.ppf(v);
                let scale = ((df + y * y) * (1.0 - rho * rho) / (df + 1.0)).sqrt();
                let x = t_df1.ppf(p) * scale + rho * y;
                Ok(t_df.cdf(x).clamp(U_EPS, 1.0 - U_EPS))
            }
            Self::Clayton { theta } => {
                // u^{-theta} = 1 + v^{-theta} (p^{-theta/(1+theta)} - 1)
                let b = -theta * v.ln();
                let q = -(theta / (1.0 + theta)) * p.ln();
                let m = (b + q).max(b).max(0.0);
                let inner = ((b + q - m).exp() - (b - m).exp() + (-m).exp()).max(1e-300);
                let ln_u_neg_theta = (m + inner.ln()).max(0.0);
                Ok((-ln_u_neg_theta / theta).exp().clamp(U_EPS, 1.0 - U_EPS))
            }
            Self::Gumbel { theta } => {
                if (theta - 1.0).abs() < 1e-12 {
                    return Ok(p);
                }
                let y = -v.ln();
                let ln_p = p.ln();
                // Solve g(A) = -A + y + (1 - theta) * ln(A / y) - ln(p) = 0 on [y, y - ln(p) + 1]
                let hi = y - ln_p + 1.0;
                let a = brent_root(
                    |aa| -aa + y + (1.0 - theta) * (aa / y).ln() - ln_p,
                    y,
                    hi,
                    1e-14,
                    200,
                )?;
                let ratio = (y / a).clamp(0.0, 1.0);
                let diff_pow = if ratio <= 0.0 {
                    1.0
                } else {
                    (-(theta * ratio.ln()).exp_m1()).max(0.0)
                };
                let x = a * diff_pow.powf(1.0 / theta);
                Ok((-x).exp().clamp(U_EPS, 1.0 - U_EPS))
            }
            Self::Frank { theta } => {
                if theta > 0.0 {
                    Ok(frank_h_inv_pos(p, v, theta))
                } else {
                    Ok(frank_h_inv_pos(p, 1.0 - v, -theta))
                }
            }
            Self::Joe { theta } => {
                if (theta - 1.0).abs() < 1e-12 {
                    return Ok(p);
                }
                let vb = 1.0 - v;
                let b = vb.powf(theta);
                let vb_pow = vb.powf(theta - 1.0);
                let exp_s = 1.0 / theta - 1.0;
                // Strictly decreasing h(a) on [0, 1] with h(0) = 1, h(1) = 0
                let a = brent_root(
                    |aa| {
                        let s = (b + (1.0 - b) * aa).max(1e-300);
                        s.powf(exp_s) * vb_pow * (1.0 - aa) - p
                    },
                    0.0,
                    1.0,
                    1e-14,
                    200,
                )?;
                let u = 1.0 - a.max(0.0).powf(1.0 / theta);
                Ok(u.clamp(U_EPS, 1.0 - U_EPS))
            }
        }
    }

    /// Exact analytical Kendall's $\tau \in (-1, 1)$.
    ///
    /// # Errors
    ///
    /// Propagates parameter validation errors.
    pub fn kendall_tau(&self) -> SoResult<f64> {
        self.validate()?;
        let tau = match *self {
            Self::Independence => 0.0,
            Self::Gaussian { rho } | Self::StudentT { rho, .. } => (2.0 / PI) * rho.asin(),
            Self::Clayton { theta } => theta / (theta + 2.0),
            Self::Gumbel { theta } => 1.0 - 1.0 / theta,
            Self::Frank { theta } => 1.0 - (4.0 / theta) * (1.0 - debye1(theta)),
            Self::Joe { theta } => joe_tau(theta),
        };
        Ok(tau)
    }

    /// Exact analytical lower and upper tail dependence coefficients $(\lambda_L, \lambda_U)$.
    ///
    /// # Errors
    ///
    /// Propagates parameter validation errors.
    pub fn tail_dependence(&self) -> SoResult<(f64, f64)> {
        self.validate()?;
        let pair = match *self {
            Self::Independence | Self::Gaussian { .. } | Self::Frank { .. } => (0.0, 0.0),
            Self::StudentT { rho, df } => {
                let t_df1 = StudentT::new(df + 1.0)?;
                let arg = ((df + 1.0) * (1.0 - rho) / (1.0 + rho)).sqrt();
                let lam = (2.0 * t_df1.sf(arg)).clamp(0.0, 1.0);
                (lam, lam)
            }
            Self::Clayton { theta } => (2.0_f64.powf(-1.0 / theta), 0.0),
            Self::Gumbel { theta } | Self::Joe { theta } => {
                (0.0, (2.0 - 2.0_f64.powf(1.0 / theta)).clamp(0.0, 1.0))
            }
        };
        Ok(pair)
    }

    /// Draw `n` exact i.i.d. pairs $(U_i, V_i)$ via Rosenblatt conditional inversion.
    ///
    /// # Errors
    ///
    /// Propagates parameter validation or inversion errors.
    pub fn sample(&self, n: usize, rng: &mut SoRng) -> SoResult<Vec<(f64, f64)>> {
        self.validate()?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let v = rng.next_f64().clamp(U_EPS, 1.0 - U_EPS);
            let p = rng.next_f64().clamp(U_EPS, 1.0 - U_EPS);
            let u = self.h_inv_unchecked(p, v)?;
            out.push((u, v));
        }
        Ok(out)
    }

    /// Total log-likelihood $\sum_{i=1}^n \ln c(u_i, v_i)$ on paired observations `(u, v)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or validation errors.
    pub fn total_log_likelihood(&self, u: &[f64], v: &[f64]) -> SoResult<f64> {
        self.validate()?;
        if u.len() != v.len() {
            return Err(SoError::DimensionMismatch {
                context: "BivariateCopula::total_log_likelihood".to_owned(),
                expected: u.len(),
                actual: v.len(),
            });
        }
        validate_unit_slice("u", u)?;
        validate_unit_slice("v", v)?;
        let mut sum = 0.0_f64;
        for (&ui, &vi) in u.iter().zip(v.iter()) {
            sum +=
                self.log_pdf_unchecked(ui.clamp(U_EPS, 1.0 - U_EPS), vi.clamp(U_EPS, 1.0 - U_EPS))?;
        }
        Ok(sum)
    }

    /// Estimate bivariate copula parameters by Inversion of Kendall's $\tau$
    /// (with 1D profile MLE over $\nu$ for [`BivariateCopulaFamily::StudentT`]).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`], or
    /// [`SoError::InvalidInput`] if sample $\hat{\tau}$ is incompatible with the chosen family.
    pub fn fit_itau(family: BivariateCopulaFamily, u: &[f64], v: &[f64]) -> SoResult<Self> {
        if u.len() != v.len() {
            return Err(SoError::DimensionMismatch {
                context: "BivariateCopula::fit_itau".to_owned(),
                expected: u.len(),
                actual: v.len(),
            });
        }
        if u.len() < 3 {
            return Err(SoError::InsufficientObservations {
                context: "BivariateCopula::fit_itau".to_owned(),
                required: 3,
                actual: u.len(),
            });
        }
        validate_unit_slice("u", u)?;
        validate_unit_slice("v", v)?;
        if family == BivariateCopulaFamily::Independence {
            return Ok(Self::Independence);
        }

        let tau = kendall_tau(u, v, KendallVariant::TauB, Alternative::TwoSided)?
            .statistic
            .clamp(-0.995, 0.995);

        match family {
            BivariateCopulaFamily::Independence => Ok(Self::Independence),
            BivariateCopulaFamily::Gaussian => {
                let rho = (FRAC_PI_2 * tau).sin().clamp(-0.999, 0.999);
                Ok(Self::Gaussian { rho })
            }
            BivariateCopulaFamily::StudentT => {
                let rho = (FRAC_PI_2 * tau).sin().clamp(-0.995, 0.995);
                let (df_opt, _) = brent_min(
                    |nu| {
                        let cop = Self::StudentT { rho, df: nu };
                        -cop.total_log_likelihood(u, v).unwrap_or(-1e30)
                    },
                    2.1,
                    60.0,
                    1e-5,
                    80,
                )?;
                Ok(Self::StudentT { rho, df: df_opt })
            }
            BivariateCopulaFamily::Clayton => {
                if tau <= 1e-6 {
                    return Err(SoError::InvalidInput(format!(
                        "Clayton copula requires positive Kendall's tau, got {tau:.4}"
                    )));
                }
                let theta = ((2.0 * tau) / (1.0 - tau)).clamp(1e-4, 100.0);
                Ok(Self::Clayton { theta })
            }
            BivariateCopulaFamily::Gumbel => {
                let theta = if tau <= 0.0 {
                    1.0
                } else {
                    (1.0 / (1.0 - tau)).clamp(1.0, 50.0)
                };
                Ok(Self::Gumbel { theta })
            }
            BivariateCopulaFamily::Frank => {
                if tau.abs() < 1e-6 {
                    return Ok(Self::Frank {
                        theta: if tau >= 0.0 { 1e-4 } else { -1e-4 },
                    });
                }
                let sign = tau.signum();
                let target = tau.abs();
                let mut hi = 4.0_f64;
                while 1.0 - (4.0 / hi) * (1.0 - debye1(hi)) < target && hi < 200.0 {
                    hi *= 2.0;
                }
                let theta_abs = brent_root(
                    |th| 1.0 - (4.0 / th) * (1.0 - debye1(th)) - target,
                    1e-6,
                    hi,
                    1e-10,
                    200,
                )
                .unwrap_or(hi);
                Ok(Self::Frank {
                    theta: sign * theta_abs,
                })
            }
            BivariateCopulaFamily::Joe => {
                if tau <= 1e-6 {
                    return Ok(Self::Joe { theta: 1.0 });
                }
                let mut hi = 2.0_f64;
                while joe_tau(hi) < tau && hi < 100.0 {
                    hi *= 2.0;
                }
                let theta = brent_root(|th| joe_tau(th) - tau, 1.0, hi, 1e-10, 200).unwrap_or(hi);
                Ok(Self::Joe { theta })
            }
        }
    }

    /// Estimate bivariate copula parameters by exact Maximum Likelihood Estimation.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`], or
    /// validation/optimization errors.
    pub fn fit_mle(family: BivariateCopulaFamily, u: &[f64], v: &[f64]) -> SoResult<Self> {
        if u.len() != v.len() {
            return Err(SoError::DimensionMismatch {
                context: "BivariateCopula::fit_mle".to_owned(),
                expected: u.len(),
                actual: v.len(),
            });
        }
        if u.len() < 3 {
            return Err(SoError::InsufficientObservations {
                context: "BivariateCopula::fit_mle".to_owned(),
                required: 3,
                actual: u.len(),
            });
        }
        validate_unit_slice("u", u)?;
        validate_unit_slice("v", v)?;
        if family == BivariateCopulaFamily::Independence {
            return Ok(Self::Independence);
        }

        let u_clamped: Vec<f64> = u.iter().map(|&x| x.clamp(U_EPS, 1.0 - U_EPS)).collect();
        let v_clamped: Vec<f64> = v.iter().map(|&x| x.clamp(U_EPS, 1.0 - U_EPS)).collect();

        let neg_ll = |cop: Self| -> f64 {
            let mut sum = 0.0_f64;
            for (&ui, &vi) in u_clamped.iter().zip(v_clamped.iter()) {
                match cop.log_pdf_unchecked(ui, vi) {
                    Ok(lp) if lp.is_finite() => sum += lp,
                    _ => return 1e30,
                }
            }
            -sum
        };

        match family {
            BivariateCopulaFamily::Independence => Ok(Self::Independence),
            BivariateCopulaFamily::Gaussian => {
                let (rho, _) = brent_min(
                    |r| neg_ll(Self::Gaussian { rho: r }),
                    -0.999,
                    0.999,
                    1e-8,
                    120,
                )?;
                Ok(Self::Gaussian { rho })
            }
            BivariateCopulaFamily::StudentT => {
                // Alternating exact 1D Brent profile optimization over (rho, df) initialized via iTau
                let init = Self::fit_itau(BivariateCopulaFamily::StudentT, &u_clamped, &v_clamped)?;
                let (mut rho, mut df) = match init {
                    Self::StudentT { rho, df } => (rho, df),
                    _ => (0.0, 8.0),
                };
                for _ in 0..5 {
                    let (r_new, _) = brent_min(
                        |r| neg_ll(Self::StudentT { rho: r, df }),
                        -0.995,
                        0.995,
                        1e-6,
                        80,
                    )?;
                    let (df_new, _) = brent_min(
                        |nu| neg_ll(Self::StudentT { rho: r_new, df: nu }),
                        2.05,
                        80.0,
                        1e-5,
                        80,
                    )?;
                    if (r_new - rho).abs() < 1e-5 && (df_new - df).abs() < 1e-4 {
                        rho = r_new;
                        df = df_new;
                        break;
                    }
                    rho = r_new;
                    df = df_new;
                }
                Ok(Self::StudentT { rho, df })
            }
            BivariateCopulaFamily::Clayton => {
                let (theta, _) = brent_min(
                    |th| neg_ll(Self::Clayton { theta: th }),
                    1e-4,
                    40.0,
                    1e-7,
                    120,
                )?;
                Ok(Self::Clayton { theta })
            }
            BivariateCopulaFamily::Gumbel => {
                let (theta, _) = brent_min(
                    |th| neg_ll(Self::Gumbel { theta: th }),
                    1.0,
                    30.0,
                    1e-7,
                    120,
                )?;
                Ok(Self::Gumbel { theta })
            }
            BivariateCopulaFamily::Frank => {
                let (th_pos, f_pos) = brent_min(
                    |th| neg_ll(Self::Frank { theta: th }),
                    1e-4,
                    40.0,
                    1e-7,
                    120,
                )?;
                let (th_neg, f_neg) = brent_min(
                    |th| neg_ll(Self::Frank { theta: th }),
                    -40.0,
                    -1e-4,
                    1e-7,
                    120,
                )?;
                let theta = if f_pos <= f_neg { th_pos } else { th_neg };
                Ok(Self::Frank { theta })
            }
            BivariateCopulaFamily::Joe => {
                let (theta, _) =
                    brent_min(|th| neg_ll(Self::Joe { theta: th }), 1.0, 30.0, 1e-7, 120)?;
                Ok(Self::Joe { theta })
            }
        }
    }
}

// ============================================================================
// 3. Multivariate Elliptical Copulas (Gaussian & Student-t)
// ============================================================================

/// Multivariate Gaussian Copula in arbitrary dimension $d \ge 2$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GaussianCopula {
    /// Dimension $d$.
    pub dim: usize,
    /// SPD correlation matrix $R \in \mathbb{R}^{d \times d}$.
    #[serde(with = "serde_mat")]
    pub corr: Mat<f64>,
}

impl GaussianCopula {
    /// Construct a $d$-dimensional Gaussian Copula from a validated SPD correlation matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if $d < 2$ or diagonals deviate from `1.0`, or
    /// [`SoError::SingularMatrix`] if `corr` is not SPD.
    pub fn new(corr: MatRef<'_, f64>) -> SoResult<Self> {
        validate_square_symmetric("GaussianCopula::new", corr)?;
        let d = corr.nrows();
        if d < 2 {
            return Err(SoError::InvalidInput(format!(
                "GaussianCopula requires dim >= 2, got {d}"
            )));
        }
        for i in 0..d {
            if (corr[(i, i)] - 1.0).abs() > 1e-6 {
                return Err(SoError::InvalidInput(format!(
                    "GaussianCopula correlation diagonal ({i}, {i}) must equal 1.0, got {}",
                    corr[(i, i)]
                )));
            }
        }
        let _ = CholeskySolver::factor(corr)?;
        Ok(Self {
            dim: d,
            corr: corr.to_owned_mat(),
        })
    }

    /// Fit a $d$-dimensional Gaussian Copula by normal-score MLE on pseudo-observations $U \in (0, 1)^{n \times d}$.
    ///
    /// # Errors
    ///
    /// Returns validation errors if `u` has invalid dimensions, entries outside $[0, 1]$, or
    /// non-finite values.
    pub fn fit(u: MatRef<'_, f64>) -> SoResult<Self> {
        validate_unit_mat("GaussianCopula::fit", u, 3, 2)?;
        let n = u.nrows();
        let d = u.ncols();
        let z = Mat::from_fn(n, d, |i, j| norm_ppf(u[(i, j)].clamp(U_EPS, 1.0 - U_EPS)));
        let raw_corr = corr_matrix(z.as_ref())?;
        let corr = if CholeskySolver::factor(raw_corr.as_ref()).is_ok() {
            raw_corr
        } else {
            nearest_spd_correlation(raw_corr.as_ref(), 1e-5)?
        };
        Ok(Self { dim: d, corr })
    }

    /// Evaluate copula log-density $\ln c(u) = -\frac{1}{2}\ln|R| - \frac{1}{2} z^\top (R^{-1} - I_d) z$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or validation errors.
    pub fn log_pdf(&self, u_row: &[f64]) -> SoResult<f64> {
        if u_row.len() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "GaussianCopula::log_pdf".to_owned(),
                expected: self.dim,
                actual: u_row.len(),
            });
        }
        validate_unit_slice("u_row", u_row)?;
        let chol = CholeskySolver::factor(self.corr.as_ref())?;
        let z: Vec<f64> = u_row
            .iter()
            .map(|&ui| norm_ppf(ui.clamp(U_EPS, 1.0 - U_EPS)))
            .collect();
        let w = chol.solve_lower(col_ref_from_slice(&z))?;
        let q_r: f64 = w.iter().map(|&v| v * v).sum();
        let q_i: f64 = z.iter().map(|&v| v * v).sum();
        Ok(-0.5 * chol.log_det() - 0.5 * (q_r - q_i))
    }

    /// Total log-likelihood across all rows of $U \in [0, 1]^{n \times d}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or validation errors.
    pub fn total_log_likelihood(&self, u: MatRef<'_, f64>) -> SoResult<f64> {
        validate_unit_mat("GaussianCopula::total_log_likelihood", u, 1, self.dim)?;
        if u.ncols() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "GaussianCopula::total_log_likelihood columns".to_owned(),
                expected: self.dim,
                actual: u.ncols(),
            });
        }
        let chol = CholeskySolver::factor(self.corr.as_ref())?;
        let half_ld = -0.5 * chol.log_det();
        let mut z = vec![0.0_f64; self.dim];
        let mut total = 0.0_f64;
        for i in 0..u.nrows() {
            for (j, slot) in z.iter_mut().enumerate() {
                *slot = norm_ppf(u[(i, j)].clamp(U_EPS, 1.0 - U_EPS));
            }
            let w = chol.solve_lower(col_ref_from_slice(&z))?;
            let q_r: f64 = w.iter().map(|&v| v * v).sum();
            let q_i: f64 = z.iter().map(|&v| v * v).sum();
            total += half_ld - 0.5 * (q_r - q_i);
        }
        Ok(total)
    }

    /// Draw `n` exact i.i.d. realizations ($n \times d$) from the Gaussian Copula.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] if the correlation matrix fails Cholesky factorization.
    pub fn sample(&self, n: usize, rng: &mut SoRng) -> SoResult<Mat<f64>> {
        let chol = CholeskySolver::factor(self.corr.as_ref())?;
        let l = chol.lower_factor();
        let d = self.dim;
        let mut out = Mat::<f64>::zeros(n, d);
        let mut eps = vec![0.0_f64; d];
        for row in 0..n {
            for slot in &mut eps {
                *slot = rng.standard_normal();
            }
            for i in 0..d {
                let mut z_i = 0.0_f64;
                for (j, &ej) in eps.iter().enumerate().take(i + 1) {
                    z_i += l[(i, j)] * ej;
                }
                out[(row, i)] = norm_cdf(z_i).clamp(U_EPS, 1.0 - U_EPS);
            }
        }
        Ok(out)
    }
}

/// Multivariate Student-$t$ Copula in arbitrary dimension $d \ge 2$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudentTCopula {
    /// Dimension $d$.
    pub dim: usize,
    /// SPD scale correlation matrix $R \in \mathbb{R}^{d \times d}$.
    #[serde(with = "serde_mat")]
    pub corr: Mat<f64>,
    /// Degrees of freedom $\nu > 0$.
    pub df: f64,
}

impl StudentTCopula {
    /// Construct a $d$-dimensional Student-$t$ Copula from an SPD correlation matrix and `df > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::SingularMatrix`] on invalid parameters.
    pub fn new(corr: MatRef<'_, f64>, df: f64) -> SoResult<Self> {
        validate_square_symmetric("StudentTCopula::new", corr)?;
        validate_positive("StudentTCopula::df", df)?;
        let d = corr.nrows();
        if d < 2 {
            return Err(SoError::InvalidInput(format!(
                "StudentTCopula requires dim >= 2, got {d}"
            )));
        }
        for i in 0..d {
            if (corr[(i, i)] - 1.0).abs() > 1e-6 {
                return Err(SoError::InvalidInput(format!(
                    "StudentTCopula correlation diagonal ({i}, {i}) must equal 1.0, got {}",
                    corr[(i, i)]
                )));
            }
        }
        let _ = CholeskySolver::factor(corr)?;
        Ok(Self {
            dim: d,
            corr: corr.to_owned_mat(),
            df,
        })
    }

    /// Fit a $d$-dimensional Student-$t$ Copula via Kendall-$\tau$ correlation initialization,
    /// profile MLE over $\nu$, and Demarta–McNeil fixed-point correlation refinement.
    ///
    /// # Errors
    ///
    /// Returns validation or optimization errors.
    pub fn fit(u: MatRef<'_, f64>) -> SoResult<Self> {
        validate_unit_mat("StudentTCopula::fit", u, 4, 2)?;
        let n = u.nrows();
        let d = u.ncols();

        // Step 1: Kendall's tau -> sin(pi/2 * tau) initial SPD correlation matrix
        let cols: Vec<Vec<f64>> = (0..d)
            .map(|j| {
                (0..n)
                    .map(|i| u[(i, j)].clamp(U_EPS, 1.0 - U_EPS))
                    .collect()
            })
            .collect();
        let mut r_tau = Mat::<f64>::identity(d, d);
        for j in 0..d {
            for i in (j + 1)..d {
                let tau = kendall_tau(
                    &cols[i],
                    &cols[j],
                    KendallVariant::TauB,
                    Alternative::TwoSided,
                )?
                .statistic
                .clamp(-0.995, 0.995);
                let rho = (FRAC_PI_2 * tau).sin().clamp(-0.995, 0.995);
                r_tau[(i, j)] = rho;
                r_tau[(j, i)] = rho;
            }
        }
        let mut corr = if CholeskySolver::factor(r_tau.as_ref()).is_ok() {
            r_tau
        } else {
            nearest_spd_correlation(r_tau.as_ref(), 1e-4)?
        };

        // Step 2: Profile MLE over df via 1D Brent
        let eval_neg_ll = |r_mat: MatRef<'_, f64>, nu: f64| -> f64 {
            let Ok(cop) = Self::new(r_mat, nu) else {
                return 1e30;
            };
            match cop.total_log_likelihood(u) {
                Ok(ll) if ll.is_finite() => -ll,
                _ => 1e30,
            }
        };

        let (mut df, _) = brent_min(|nu| eval_neg_ll(corr.as_ref(), nu), 2.1, 60.0, 1e-4, 60)?;

        // Step 3: 3 Demarta-McNeil EM correlation refinements + final df update
        let t_dist = StudentT::new(df)?;
        let z = Mat::from_fn(n, d, |i, j| t_dist.ppf(cols[j][i]));
        let mut z_row = vec![0.0_f64; d];
        let df_plus_d = df + (d as f64);
        for _ in 0..3 {
            let Ok(chol) = CholeskySolver::factor(corr.as_ref()) else {
                break;
            };
            let mut next_r = Mat::<f64>::zeros(d, d);
            for i in 0..n {
                for (j, slot) in z_row.iter_mut().enumerate() {
                    *slot = z[(i, j)];
                }
                let Ok(w) = chol.solve_lower(col_ref_from_slice(&z_row)) else {
                    continue;
                };
                let quad: f64 = w.iter().map(|&v| v * v).sum();
                let weight = df_plus_d / (df + quad);
                for c in 0..d {
                    let wzc = weight * z_row[c];
                    for r in c..d {
                        next_r[(r, c)] += z_row[r] * wzc;
                    }
                }
            }
            for c in 0..d {
                for r in c..d {
                    let v = next_r[(r, c)] / (n as f64);
                    next_r[(r, c)] = v;
                    next_r[(c, r)] = v;
                }
            }
            // Rescale to unit-diagonal correlation matrix
            let mut inv_sd = vec![1.0_f64; d];
            for (j, slot) in inv_sd.iter_mut().enumerate() {
                *slot = 1.0 / next_r[(j, j)].max(1e-12).sqrt();
            }
            for c in 0..d {
                for r in 0..d {
                    next_r[(r, c)] = if r == c {
                        1.0
                    } else {
                        (next_r[(r, c)] * inv_sd[r] * inv_sd[c]).clamp(-0.999, 0.999)
                    };
                }
            }
            symmetrize(&mut next_r);
            if CholeskySolver::factor(next_r.as_ref()).is_ok() {
                corr = next_r;
            }
        }
        let (df_final, _) = brent_min(|nu| eval_neg_ll(corr.as_ref(), nu), 2.1, 60.0, 1e-4, 60)?;
        df = df_final;

        Ok(Self { dim: d, corr, df })
    }

    /// Evaluate $d$-dimensional Student-$t$ copula log-density $\ln c(u)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or validation errors.
    pub fn log_pdf(&self, u_row: &[f64]) -> SoResult<f64> {
        if u_row.len() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "StudentTCopula::log_pdf".to_owned(),
                expected: self.dim,
                actual: u_row.len(),
            });
        }
        validate_unit_slice("u_row", u_row)?;
        let chol = CholeskySolver::factor(self.corr.as_ref())?;
        let t_dist = StudentT::new(self.df)?;
        let d = self.dim;
        let df_f = d as f64;
        let z: Vec<f64> = u_row
            .iter()
            .map(|&ui| t_dist.ppf(ui.clamp(U_EPS, 1.0 - U_EPS)))
            .collect();
        let w = chol.solve_lower(col_ref_from_slice(&z))?;
        let quad: f64 = w.iter().map(|&v| v * v).sum();
        let marg_sum: f64 = z.iter().map(|&zi| (zi * zi / self.df).ln_1p()).sum();

        Ok(
            lgamma(0.5 * (self.df + df_f)) + (df_f - 1.0) * lgamma(0.5 * self.df)
                - df_f * lgamma(0.5 * (self.df + 1.0))
                - 0.5 * chol.log_det()
                - 0.5 * (self.df + df_f) * (quad / self.df).ln_1p()
                + 0.5 * (self.df + 1.0) * marg_sum,
        )
    }

    /// Total log-likelihood across all rows of $U \in [0, 1]^{n \times d}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or validation errors.
    pub fn total_log_likelihood(&self, u: MatRef<'_, f64>) -> SoResult<f64> {
        validate_unit_mat("StudentTCopula::total_log_likelihood", u, 1, self.dim)?;
        if u.ncols() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "StudentTCopula::total_log_likelihood columns".to_owned(),
                expected: self.dim,
                actual: u.ncols(),
            });
        }
        let chol = CholeskySolver::factor(self.corr.as_ref())?;
        let t_dist = StudentT::new(self.df)?;
        let d = self.dim;
        let df_f = d as f64;
        let base_const = lgamma(0.5 * (self.df + df_f)) + (df_f - 1.0) * lgamma(0.5 * self.df)
            - df_f * lgamma(0.5 * (self.df + 1.0))
            - 0.5 * chol.log_det();
        let mut z = vec![0.0_f64; d];
        let mut total = 0.0_f64;
        for i in 0..u.nrows() {
            let mut marg_sum = 0.0_f64;
            for (j, slot) in z.iter_mut().enumerate() {
                let zj = t_dist.ppf(u[(i, j)].clamp(U_EPS, 1.0 - U_EPS));
                *slot = zj;
                marg_sum += (zj * zj / self.df).ln_1p();
            }
            let w = chol.solve_lower(col_ref_from_slice(&z))?;
            let quad: f64 = w.iter().map(|&v| v * v).sum();
            total += base_const - 0.5 * (self.df + df_f) * (quad / self.df).ln_1p()
                + 0.5 * (self.df + 1.0) * marg_sum;
        }
        Ok(total)
    }

    /// Draw `n` exact i.i.d. realizations ($n \times d$) from the Student-$t$ Copula.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] or distribution validation errors.
    pub fn sample(&self, n: usize, rng: &mut SoRng) -> SoResult<Mat<f64>> {
        let chol = CholeskySolver::factor(self.corr.as_ref())?;
        let l = chol.lower_factor();
        let chi2 = ChiSquared::new(self.df)?;
        let t_dist = StudentT::new(self.df)?;
        let d = self.dim;
        let mut out = Mat::<f64>::zeros(n, d);
        let mut eps = vec![0.0_f64; d];

        for row in 0..n {
            for slot in &mut eps {
                *slot = rng.standard_normal();
            }
            let g = chi2.sample(rng).max(1e-12);
            let scale = (self.df / g).sqrt();
            for i in 0..d {
                let mut z_i = 0.0_f64;
                for (j, &ej) in eps.iter().enumerate().take(i + 1) {
                    z_i += l[(i, j)] * ej;
                }
                out[(row, i)] = t_dist.cdf(z_i * scale).clamp(U_EPS, 1.0 - U_EPS);
            }
        }
        Ok(out)
    }
}

// ============================================================================
// 4. Regular / C-Vine / D-Vine Copulas (Dißmann 2013 Sequential MST Engine)
// ============================================================================

/// Pair-copula vine topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VineStructure {
    /// Canonical Vine (C-Vine): star tree at every level with highest $|\hat{\tau}|$-sum root.
    CVine,
    /// Drawable Vine (D-Vine): Hamiltonian path in tree 1 uniquely determining all higher trees.
    DVine,
    /// Regular Vine (R-Vine): Dißmann et al. (2013) sequential Maximum Spanning Tree by $|\hat{\tau}|$.
    #[default]
    RVine,
}

/// Information criterion used to select bivariate pair-copula families in [`VineCopula::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VineCriterion {
    /// Akaike Information Criterion ($\text{AIC} = -2\ell + 2k$).
    #[default]
    Aic,
    /// Bayesian Information Criterion ($\text{BIC} = -2\ell + k \ln n$).
    Bic,
}

/// Fitted C-Vine, D-Vine, or Dißmann R-Vine Copula stored in canonical Dißmann lower-triangular
/// matrix representation for exact $O(d^2)$ joint log-density and Rosenblatt inverse sampling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VineCopula {
    /// Dimension $d \ge 2$.
    pub dim: usize,
    /// Selected vine structure (`CVine`, `DVine`, or `RVine`).
    pub structure: VineStructure,
    /// Pair-copula selection criterion (`Aic` or `Bic`).
    pub criterion: VineCriterion,
    /// Original variable index represented by column `k` of `matrix` (`perm.len() == d`).
    pub perm: Vec<usize>,
    /// Natural-order lower-triangular R-Vine matrix $M_{\text{nat}}$ (`d x d`, diagonal `d-1-k`).
    pub matrix: Vec<Vec<usize>>,
    /// Cumulative bottom-up maximum matrix `max_matrix[i][k] = max_{r=i..d} matrix[r][k]`.
    pub max_matrix: Vec<Vec<usize>>,
    /// Fitted pair-copula at each sub-diagonal cell `(i, k)` ($i > k$), `None` on/above diagonal.
    pub pair_copulas: Vec<Vec<Option<BivariateCopula>>>,
    /// Training total log-likelihood $\sum_{r=1}^n \ln c_{\text{vine}}(u_r)$.
    pub log_likelihood: f64,
    /// Total number of free copula parameters across all $\binom{d}{2}$ pair copulas.
    pub n_params: usize,
    /// Total Vine AIC.
    pub aic: f64,
    /// Total Vine BIC.
    pub bic: f64,
}

#[derive(Debug, Clone)]
struct VineTreeEdge {
    /// Endpoints in the previous tree's vertex indexing (`0..n_prev_vertices`).
    v1: usize,
    v2: usize,
    /// Conditioned original variable pair `(a, b)`.
    a: usize,
    b: usize,
    /// Full union of variables covered by this edge (`cond ∪ {a, b}`).
    union: BTreeSet<usize>,
    /// Fitted pair copula for `(a, b | cond)`.
    copula: BivariateCopula,
}

/// Select the best bivariate copula from `candidates` by AIC or BIC.
fn select_pair_copula(
    u: &[f64],
    v: &[f64],
    candidates: &[BivariateCopulaFamily],
    criterion: VineCriterion,
) -> SoResult<BivariateCopula> {
    let n = u.len();
    let mut best_cop = BivariateCopula::Independence;
    let mut best_score = f64::INFINITY;

    for &fam in candidates {
        let Ok(cop) = BivariateCopula::fit_mle(fam, u, v) else {
            continue;
        };
        let Ok(ll) = cop.total_log_likelihood(u, v) else {
            continue;
        };
        if !ll.is_finite() {
            continue;
        }
        let (aic, bic) = aic_bic(ll, cop.n_params(), n);
        let score = match criterion {
            VineCriterion::Aic => aic,
            VineCriterion::Bic => bic,
        };
        if score < best_score {
            best_score = score;
            best_cop = cop;
        }
    }
    Ok(best_cop)
}

/// Prim's Maximum Spanning Tree over an undirected weighted graph on `0..n_nodes`
/// given candidate edges `(u, v, weight)`.
fn prim_max_spanning_tree(n_nodes: usize, edges: &[(usize, usize, f64)]) -> Vec<(usize, usize)> {
    if n_nodes <= 1 {
        return Vec::new();
    }
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_nodes];
    for &(u, v, w) in edges {
        adj[u].push((v, w));
        adj[v].push((u, w));
    }
    let mut in_tree = vec![false; n_nodes];
    in_tree[0] = true;
    let mut chosen = Vec::with_capacity(n_nodes - 1);

    for _ in 0..(n_nodes - 1) {
        let mut best_w = f64::NEG_INFINITY;
        let mut best_edge: Option<(usize, usize)> = None;
        for (u, &u_in) in in_tree.iter().enumerate() {
            if !u_in {
                continue;
            }
            for &(v, w) in &adj[u] {
                if !in_tree[v] && w > best_w {
                    best_w = w;
                    best_edge = Some((u, v));
                }
            }
        }
        if let Some((u, v)) = best_edge {
            in_tree[v] = true;
            chosen.push((u, v));
        } else {
            break;
        }
    }
    chosen
}

/// Build a high-weight Hamiltonian path order on `0..d` from symmetric weights `w[i][j]`
/// using multi-start greedy nearest-neighbor + 2-opt path improvement.
fn max_weight_hamiltonian_path(d: usize, weights: &[Vec<f64>]) -> Vec<usize> {
    if d <= 2 {
        return (0..d).collect();
    }
    let path_weight =
        |path: &[usize]| -> f64 { path.windows(2).map(|w| weights[w[0]][w[1]]).sum() };

    let mut best_path: Vec<usize> = (0..d).collect();
    let mut best_w = path_weight(&best_path);

    for start in 0..d {
        let mut visited = vec![false; d];
        let mut path = Vec::with_capacity(d);
        let mut cur = start;
        visited[cur] = true;
        path.push(cur);
        for _ in 1..d {
            let mut next_best = None;
            let mut next_w = f64::NEG_INFINITY;
            for (cand, &vis) in visited.iter().enumerate() {
                if !vis && weights[cur][cand] > next_w {
                    next_w = weights[cur][cand];
                    next_best = Some(cand);
                }
            }
            if let Some(nb) = next_best {
                visited[nb] = true;
                path.push(nb);
                cur = nb;
            }
        }
        // 2-opt path refinement
        let mut improved = true;
        while improved {
            improved = false;
            for i in 0..(d - 1) {
                for j in (i + 2)..d {
                    let mut cand = path.clone();
                    cand[(i + 1)..=j].reverse();
                    let w = path_weight(&cand);
                    if w > path_weight(&path) + 1e-12 {
                        path = cand;
                        improved = true;
                    }
                }
            }
        }
        let w = path_weight(&path);
        if w > best_w {
            best_w = w;
            best_path = path;
        }
    }
    best_path
}

type Tree0FitItem = (VineTreeEdge, Vec<f64>, Vec<f64>);
type TreeNextFitItem = (VineTreeEdge, BTreeSet<usize>, Vec<f64>, Vec<f64>);

struct RvineMatrixRepr {
    perm: Vec<usize>,
    matrix: Vec<Vec<usize>>,
    max_matrix: Vec<Vec<usize>>,
    pair_copulas: Vec<Vec<Option<BivariateCopula>>>,
}

struct ProxCandidate {
    u_i: usize,
    v_i: usize,
    a: usize,
    b: usize,
    cond: BTreeSet<usize>,
    abs_tau: f64,
}

/// Convert Dißmann tree sequence `T_0 .. T_{d-2}` into canonical natural-order R-Vine matrix
/// representation (`perm`, `matrix`, `max_matrix`, `pair_copulas`).
fn trees_to_rvine_matrix(d: usize, trees: &[Vec<VineTreeEdge>]) -> SoResult<RvineMatrixRepr> {
    let mut rem: Vec<Vec<VineTreeEdge>> = trees.to_vec();
    let mut m_orig = vec![vec![0usize; d]; d];
    let mut pair_copulas = vec![vec![None; d]; d];
    let mut used = vec![false; d];

    for k in 0..(d - 1) {
        let top_tree = d - 2 - k;
        let Some(top_edge) = rem[top_tree].first() else {
            return Err(SoError::NumericalInstability(
                "vine tree-to-matrix conversion encountered empty top tree".to_owned(),
            ));
        };
        let x_star = top_edge.a.min(top_edge.b);
        m_orig[k][k] = x_star;
        used[x_star] = true;

        for i in (k + 1)..d {
            let tree_idx = d - 1 - i;
            let Some(pos) = rem[tree_idx]
                .iter()
                .position(|e| e.a == x_star || e.b == x_star)
            else {
                return Err(SoError::NumericalInstability(format!(
                    "vine tree-to-matrix conversion could not locate variable {x_star} in tree {tree_idx}"
                )));
            };
            let edge = rem[tree_idx].remove(pos);
            let partner = if edge.a == x_star { edge.b } else { edge.a };
            m_orig[i][k] = partner;
            pair_copulas[i][k] = Some(edge.copula);
        }
    }

    let last_var = used.iter().position(|&u| !u).ok_or_else(|| {
        SoError::NumericalInstability("vine matrix missing final variable".to_owned())
    })?;
    m_orig[d - 1][d - 1] = last_var;

    let mut perm = vec![0usize; d];
    let mut nat_label = vec![0usize; d];
    for (k, p_slot) in perm.iter_mut().enumerate() {
        let orig = m_orig[k][k];
        *p_slot = orig;
        nat_label[orig] = d - 1 - k;
    }

    let mut matrix = vec![vec![0usize; d]; d];
    for k in 0..d {
        for i in k..d {
            matrix[i][k] = nat_label[m_orig[i][k]];
        }
    }

    let mut max_matrix = vec![vec![0usize; d]; d];
    for k in 0..d {
        let mut running = 0usize;
        for i in (k..d).rev() {
            if matrix[i][k] > running {
                running = matrix[i][k];
            }
            max_matrix[i][k] = running;
        }
    }

    Ok(RvineMatrixRepr {
        perm,
        matrix,
        max_matrix,
        pair_copulas,
    })
}

impl VineCopula {
    /// Fit a C-Vine, D-Vine, or Dißmann R-Vine Copula on $n \times d$ pseudo-observations
    /// $U \in [0, 1]^{n \times d}$ ($d \ge 2$).
    ///
    /// When `families` is `None`, selects at each edge from
    /// `[Independence, Gaussian, Clayton, Gumbel, Frank, Joe]` using `criterion` (`Aic` or `Bic`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::InvalidInput`], or
    /// [`SoError::NonFiniteInput`] on invalid inputs.
    pub fn fit(
        u: MatRef<'_, f64>,
        structure: VineStructure,
        criterion: VineCriterion,
        families: Option<&[BivariateCopulaFamily]>,
    ) -> SoResult<Self> {
        validate_unit_mat("VineCopula::fit", u, 5, 2)?;
        let n = u.nrows();
        let d = u.ncols();
        let default_fams = [
            BivariateCopulaFamily::Independence,
            BivariateCopulaFamily::Gaussian,
            BivariateCopulaFamily::Clayton,
            BivariateCopulaFamily::Gumbel,
            BivariateCopulaFamily::Frank,
            BivariateCopulaFamily::Joe,
        ];
        let cand_fams = families.unwrap_or(&default_fams);
        if cand_fams.is_empty() {
            return Err(SoError::InvalidInput(
                "VineCopula::fit: candidate family list must be non-empty".to_owned(),
            ));
        }

        // Pseudo-observation lookup table keyed by (variable, conditioning_set)
        let mut pseudo_map: BTreeMap<(usize, BTreeSet<usize>), Vec<f64>> = BTreeMap::new();
        for j in 0..d {
            let col: Vec<f64> = (0..n)
                .map(|i| u[(i, j)].clamp(U_EPS, 1.0 - U_EPS))
                .collect();
            pseudo_map.insert((j, BTreeSet::new()), col);
        }

        let mut trees: Vec<Vec<VineTreeEdge>> = Vec::with_capacity(d - 1);

        // Tree 0 (unconditional edges)
        let mut tau_mat = vec![vec![0.0_f64; d]; d];
        for j in 0..d {
            for i in (j + 1)..d {
                let u_i = &pseudo_map[&(i, BTreeSet::new())];
                let u_j = &pseudo_map[&(j, BTreeSet::new())];
                let abs_tau = kendall_tau(u_i, u_j, KendallVariant::TauB, Alternative::TwoSided)
                    .map_or(0.0, |r| r.statistic.abs());
                tau_mat[i][j] = abs_tau;
                tau_mat[j][i] = abs_tau;
            }
        }

        let tree0_pairs: Vec<(usize, usize)> = match structure {
            VineStructure::CVine => {
                // Pick root maximizing sum of |tau|
                let mut root = 0usize;
                let mut best_sum = -1.0_f64;
                for (i, row) in tau_mat.iter().enumerate() {
                    let s: f64 = row.iter().sum();
                    if s > best_sum {
                        best_sum = s;
                        root = i;
                    }
                }
                (0..d).filter(|&j| j != root).map(|j| (root, j)).collect()
            }
            VineStructure::DVine => {
                let order = max_weight_hamiltonian_path(d, &tau_mat);
                order.windows(2).map(|w| (w[0], w[1])).collect()
            }
            VineStructure::RVine => {
                let mut cand_edges = Vec::with_capacity((d * (d - 1)) / 2);
                for j in 0..d {
                    for (i, row) in tau_mat.iter().enumerate().skip(j + 1) {
                        cand_edges.push((j, i, row[j]));
                    }
                }
                prim_max_spanning_tree(d, &cand_edges)
            }
        };

        let empty_set = BTreeSet::new();
        let tree0_fitted: Vec<SoResult<Tree0FitItem>> = tree0_pairs
            .par_iter()
            .map(|&(a, b)| {
                let ua = &pseudo_map[&(a, empty_set.clone())];
                let ub = &pseudo_map[&(b, empty_set.clone())];
                let cop = select_pair_copula(ua, ub, cand_fams, criterion)?;
                let mut h_ab = Vec::with_capacity(n);
                let mut h_ba = Vec::with_capacity(n);
                for (&x, &y) in ua.iter().zip(ub.iter()) {
                    h_ab.push(cop.h_func_unchecked(x, y)?.clamp(U_EPS, 1.0 - U_EPS));
                    h_ba.push(cop.h_func_unchecked(y, x)?.clamp(U_EPS, 1.0 - U_EPS));
                }
                let mut union = BTreeSet::new();
                union.insert(a);
                union.insert(b);
                Ok((
                    VineTreeEdge {
                        v1: a,
                        v2: b,
                        a,
                        b,
                        union,
                        copula: cop,
                    },
                    h_ab,
                    h_ba,
                ))
            })
            .collect();

        let mut t0_edges = Vec::with_capacity(d - 1);
        for item in tree0_fitted {
            let (edge, h_ab, h_ba) = item?;
            let mut cond_b = BTreeSet::new();
            cond_b.insert(edge.b);
            pseudo_map.insert((edge.a, cond_b), h_ab);
            let mut cond_a = BTreeSet::new();
            cond_a.insert(edge.a);
            pseudo_map.insert((edge.b, cond_a), h_ba);
            t0_edges.push(edge);
        }
        trees.push(t0_edges);

        // Higher trees t = 1 .. d - 2
        for t in 1..(d - 1) {
            let prev = &trees[t - 1];
            let m_nodes = prev.len();

            // Enumerate all candidate edges satisfying the proximity condition
            let mut prox_candidates: Vec<ProxCandidate> = Vec::new();
            for e1_idx in 0..m_nodes {
                for e2_idx in (e1_idx + 1)..m_nodes {
                    let e1 = &prev[e1_idx];
                    let e2 = &prev[e2_idx];
                    let shares_vertex =
                        e1.v1 == e2.v1 || e1.v1 == e2.v2 || e1.v2 == e2.v1 || e1.v2 == e2.v2;
                    if !shares_vertex {
                        continue;
                    }
                    let cond: BTreeSet<usize> = e1.union.intersection(&e2.union).copied().collect();
                    if cond.len() != t {
                        continue;
                    }
                    let Some(&a) = e1.union.difference(&cond).next() else {
                        continue;
                    };
                    let Some(&b) = e2.union.difference(&cond).next() else {
                        continue;
                    };
                    let (Some(va), Some(vb)) = (
                        pseudo_map.get(&(a, cond.clone())),
                        pseudo_map.get(&(b, cond.clone())),
                    ) else {
                        continue;
                    };
                    let abs_tau = kendall_tau(va, vb, KendallVariant::TauB, Alternative::TwoSided)
                        .map_or(0.0, |r| r.statistic.abs());
                    prox_candidates.push(ProxCandidate {
                        u_i: e1_idx,
                        v_i: e2_idx,
                        a,
                        b,
                        cond,
                        abs_tau,
                    });
                }
            }

            let selected_pairs: Vec<(usize, usize)> = match structure {
                VineStructure::CVine => {
                    // Pick vertex in `prev` with highest total |tau| among proximity-valid neighbors
                    let mut node_scores = vec![0.0_f64; m_nodes];
                    let mut deg = vec![0usize; m_nodes];
                    for cand in &prox_candidates {
                        node_scores[cand.u_i] += cand.abs_tau;
                        node_scores[cand.v_i] += cand.abs_tau;
                        deg[cand.u_i] += 1;
                        deg[cand.v_i] += 1;
                    }
                    let star_root = (0..m_nodes)
                        .filter(|&i| deg[i] == m_nodes - 1)
                        .max_by(|&a, &b| node_scores[a].total_cmp(&node_scores[b]))
                        .unwrap_or(0);
                    if deg[star_root] == m_nodes - 1 {
                        (0..m_nodes)
                            .filter(|&j| j != star_root)
                            .map(|j| (star_root.min(j), star_root.max(j)))
                            .collect()
                    } else {
                        let weighted: Vec<(usize, usize, f64)> = prox_candidates
                            .iter()
                            .map(|c| (c.u_i, c.v_i, c.abs_tau))
                            .collect();
                        prim_max_spanning_tree(m_nodes, &weighted)
                    }
                }
                VineStructure::DVine | VineStructure::RVine => {
                    // For a D-Vine path, proximity-valid graph is ALREADY a unique tree (path)!
                    // Prim's MST picks that exact unique tree for D-Vine and optimal MST for R-Vine!
                    let weighted: Vec<(usize, usize, f64)> = prox_candidates
                        .iter()
                        .map(|c| (c.u_i, c.v_i, c.abs_tau))
                        .collect();
                    prim_max_spanning_tree(m_nodes, &weighted)
                }
            };

            let mut lookup: BTreeMap<(usize, usize), (usize, usize, BTreeSet<usize>)> =
                BTreeMap::new();
            for cand in prox_candidates {
                lookup.insert(
                    (cand.u_i.min(cand.v_i), cand.u_i.max(cand.v_i)),
                    (cand.a, cand.b, cand.cond),
                );
            }

            let fitted_level: Vec<SoResult<TreeNextFitItem>> = selected_pairs
                .par_iter()
                .map(|&(u_i, v_i)| {
                    let key = (u_i.min(v_i), u_i.max(v_i));
                    let (a, b, cond) = lookup.get(&key).ok_or_else(|| {
                        SoError::NumericalInstability(
                            "selected vine edge missing from proximity candidate map".to_owned(),
                        )
                    })?;
                    let va = &pseudo_map[&(*a, cond.clone())];
                    let vb = &pseudo_map[&(*b, cond.clone())];
                    let cop = select_pair_copula(va, vb, cand_fams, criterion)?;
                    let mut h_ab = Vec::with_capacity(n);
                    let mut h_ba = Vec::with_capacity(n);
                    for (&x, &y) in va.iter().zip(vb.iter()) {
                        h_ab.push(cop.h_func_unchecked(x, y)?.clamp(U_EPS, 1.0 - U_EPS));
                        h_ba.push(cop.h_func_unchecked(y, x)?.clamp(U_EPS, 1.0 - U_EPS));
                    }
                    let mut union = cond.clone();
                    union.insert(*a);
                    union.insert(*b);
                    Ok((
                        VineTreeEdge {
                            v1: u_i,
                            v2: v_i,
                            a: *a,
                            b: *b,
                            union,
                            copula: cop,
                        },
                        cond.clone(),
                        h_ab,
                        h_ba,
                    ))
                })
                .collect();

            let mut level_edges = Vec::with_capacity(m_nodes - 1);
            for item in fitted_level {
                let (edge, cond, h_ab, h_ba) = item?;
                let mut cond_b = cond.clone();
                cond_b.insert(edge.b);
                pseudo_map.insert((edge.a, cond_b), h_ab);
                let mut cond_a = cond;
                cond_a.insert(edge.a);
                pseudo_map.insert((edge.b, cond_a), h_ba);
                level_edges.push(edge);
            }
            trees.push(level_edges);
        }

        let RvineMatrixRepr {
            perm,
            matrix,
            max_matrix,
            pair_copulas,
        } = trees_to_rvine_matrix(d, &trees)?;
        let mut n_params = 0usize;
        for (i, row) in pair_copulas.iter().enumerate() {
            for cop in row.iter().take(i).flatten() {
                n_params += cop.n_params();
            }
        }

        let mut vine = Self {
            dim: d,
            structure,
            criterion,
            perm,
            matrix,
            max_matrix,
            pair_copulas,
            log_likelihood: 0.0,
            n_params,
            aic: 0.0,
            bic: 0.0,
        };
        let ll = vine.total_log_likelihood(u)?;
        let (aic, bic) = aic_bic(ll, n_params, n);
        vine.log_likelihood = ll;
        vine.aic = aic;
        vine.bic = bic;
        Ok(vine)
    }

    /// Evaluate exact joint Vine Copula log-density $\ln c(u_1, \dots, u_d)$ via Dißmann
    /// Algorithm 2.1.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or validation errors.
    pub fn log_pdf(&self, u_row: &[f64]) -> SoResult<f64> {
        let d = self.dim;
        if u_row.len() != d {
            return Err(SoError::DimensionMismatch {
                context: "VineCopula::log_pdf".to_owned(),
                expected: d,
                actual: u_row.len(),
            });
        }
        validate_unit_slice("u_row", u_row)?;

        let mut v_direct = vec![vec![0.0_f64; d]; d];
        let mut v_indirect = vec![vec![0.0_f64; d]; d];
        for (k, &orig) in self.perm.iter().enumerate() {
            v_direct[d - 1][k] = u_row[orig].clamp(U_EPS, 1.0 - U_EPS);
        }

        let mut total_ll = 0.0_f64;
        for k in (0..(d - 1)).rev() {
            for i in ((k + 1)..d).rev() {
                let z1 = v_direct[i][k];
                let m = self.max_matrix[i][k];
                let col_m = d - 1 - m;
                let z2 = if self.matrix[i][k] == m {
                    v_direct[i][col_m]
                } else {
                    v_indirect[i][col_m]
                };
                let cop = self.pair_copulas[i][k].unwrap_or(BivariateCopula::Independence);
                total_ll += cop.log_pdf_unchecked(z1, z2)?;
                v_direct[i - 1][k] = cop.h_func_unchecked(z1, z2)?.clamp(U_EPS, 1.0 - U_EPS);
                v_indirect[i - 1][k] = cop.h_func_unchecked(z2, z1)?.clamp(U_EPS, 1.0 - U_EPS);
            }
        }
        Ok(total_ll)
    }

    /// Total joint log-likelihood across all rows of $U \in [0, 1]^{n \times d}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or validation errors.
    pub fn total_log_likelihood(&self, u: MatRef<'_, f64>) -> SoResult<f64> {
        validate_unit_mat("VineCopula::total_log_likelihood", u, 1, self.dim)?;
        if u.ncols() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "VineCopula::total_log_likelihood columns".to_owned(),
                expected: self.dim,
                actual: u.ncols(),
            });
        }
        let mut row = vec![0.0_f64; self.dim];
        let mut sum = 0.0_f64;
        for i in 0..u.nrows() {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = u[(i, j)];
            }
            sum += self.log_pdf(&row)?;
        }
        Ok(sum)
    }

    /// Draw `n` exact i.i.d. realizations ($n \times d$) from the Vine Copula via Dißmann
    /// Algorithm 2.2 (exact Rosenblatt inverse transform).
    ///
    /// # Errors
    ///
    /// Propagates conditional inversion errors if any pair copula is invalid.
    pub fn sample(&self, n: usize, rng: &mut SoRng) -> SoResult<Mat<f64>> {
        let d = self.dim;
        let mut out = Mat::<f64>::zeros(n, d);
        let mut w = vec![0.0_f64; d];
        let mut v_direct = vec![vec![0.0_f64; d]; d];
        let mut v_indirect = vec![vec![0.0_f64; d]; d];

        for row in 0..n {
            for slot in &mut w {
                *slot = rng.next_f64().clamp(U_EPS, 1.0 - U_EPS);
            }
            v_direct[d - 1][d - 1] = w[d - 1];
            out[(row, self.perm[d - 1])] = w[d - 1];

            for k in (0..(d - 1)).rev() {
                let mut val = w[k];
                // Top-down conditional inversion
                for i in (k + 1)..d {
                    let m = self.max_matrix[i][k];
                    let col_m = d - 1 - m;
                    let z2 = if self.matrix[i][k] == m {
                        v_direct[i][col_m]
                    } else {
                        v_indirect[i][col_m]
                    };
                    let cop = self.pair_copulas[i][k].unwrap_or(BivariateCopula::Independence);
                    val = cop.h_inv_unchecked(val, z2)?;
                }
                v_direct[d - 1][k] = val;
                out[(row, self.perm[k])] = val;

                // Bottom-up forward propagation for subsequent columns < k
                if k > 0 {
                    for i in ((k + 1)..d).rev() {
                        let z1 = v_direct[i][k];
                        let m = self.max_matrix[i][k];
                        let col_m = d - 1 - m;
                        let z2 = if self.matrix[i][k] == m {
                            v_direct[i][col_m]
                        } else {
                            v_indirect[i][col_m]
                        };
                        let cop = self.pair_copulas[i][k].unwrap_or(BivariateCopula::Independence);
                        v_direct[i - 1][k] =
                            cop.h_func_unchecked(z1, z2)?.clamp(U_EPS, 1.0 - U_EPS);
                        v_indirect[i - 1][k] =
                            cop.h_func_unchecked(z2, z1)?.clamp(U_EPS, 1.0 - U_EPS);
                    }
                }
            }
        }
        Ok(out)
    }
}
