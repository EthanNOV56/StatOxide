//! Financial volatility & GARCH family matching Kevin Sheppard's `arch` ecosystem:
//! mean models (`Zero`, `Constant`, `Arx`, `Harx`), conditional volatility processes
//! (`Arch`, `Garch`, `GjrGarch`, `Tarch`, `Egarch`, `Aparch`, `Figarch`, `Ewma`),
//! unit-variance innovations (`Normal`, `StudentT`, `HansenSkewT`, `Ged`),
//! Bollerslev–Wooldridge (1992) QML robust sandwich inference, analytic / simulation /
//! bootstrap multi-step volatility forecasting, Engle (2002) two-step DCC-GARCH,
//! and high-frequency realized volatility estimators & BNS jump tests.

use std::cell::RefCell;
use std::f64::consts::{LN_2, PI};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_finite_slice};
use so_dist::{ContinuousDist, GeneralizedError, HansenSkewT, StudentT};
use so_linalg::{
    CholeskySolver, Mat, MatRef, col_ref_from_slice, frobenius_norm, gram_xtx, inf_norm,
    mat_axpy_in_place, mat_scal_in_place, neumaier_sum, scal, syr_into, validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, FiniteDiffObjective, LbfgsConfig, NelderMeadConfig, OptimConfig,
    OptimStatus, ScalarObjective, TwiceDiffObjective, minimize_lbfgs, minimize_lbfgs_b,
    nelder_mead,
};
use so_reg::OlsModel;
use so_special::{NeumaierSum, digamma, lgamma, norm_sf};

use crate::utils::{
    EquilibratedCholesky, HALF_LN_2PI, SQRT_2_OVER_PI, exact_pow2_scale, info_criteria,
    invert_symmetric_safe, mean_slice, quad_aba_t, safe_compensated_dot, safe_norm_sq, serde_mat,
    serde_vec_mat, symmetrize, validate_series, variance_slice,
};

/// Conditional mean equation specification for [`GarchModel`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MeanSpec {
    /// Zero conditional mean $\mu_t = 0$.
    Zero,
    /// Constant conditional mean $\mu_t = c$ (default).
    #[default]
    Constant,
    /// Autoregressive conditional mean $\mu_t = c + \sum_{i=1}^{k} \phi_i y_{t-i}$ (plus optional `exog`).
    Arx {
        /// Number of autoregressive lags.
        lags: usize,
    },
    /// Heterogeneous Autoregressive (Corsi 2009 HAR-X) multi-horizon averages
    /// $\mu_t = c + \sum_k \phi_k \bar{y}_{t-1}^{(L_k)}$.
    Harx {
        /// Aggregation window lengths (e.g., `[1, 5, 22]` for daily/weekly/monthly).
        lags: Vec<usize>,
    },
}

impl MeanSpec {
    /// Standard daily/weekly/monthly Corsi (2009) HAR specification `[1, 5, 22]`.
    #[must_use]
    pub fn harx_daily() -> Self {
        Self::Harx {
            lags: vec![1, 5, 22],
        }
    }
}

/// Conditional volatility process specification for [`GarchModel`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum VolSpec {
    /// Engle (1982) ARCH($q$): $\sigma_t^2 = \omega + \sum_{i=1}^q \alpha_i \varepsilon_{t-i}^2$.
    Arch {
        /// Number of squared-innovation lags $q \ge 1$.
        q: usize,
    },
    /// Bollerslev (1986) GARCH($p, q$):
    /// $\sigma_t^2 = \omega + \sum_{i=1}^p \alpha_i \varepsilon_{t-i}^2 + \sum_{j=1}^q \beta_j \sigma_{t-j}^2$.
    Garch {
        /// Symmetric ARCH innovation lag order $p \ge 1$.
        p: usize,
        /// GARCH conditional variance lag order $q \ge 1$.
        q: usize,
    },
    /// Glosten–Jagannathan–Runkle (1993) asymmetric GJR-GARCH($p, o, q$).
    GjrGarch {
        /// Symmetric ARCH lag order $p \ge 1$.
        p: usize,
        /// Asymmetric negative-shock lag order $o \ge 1$.
        o: usize,
        /// GARCH conditional variance lag order $q \ge 0$.
        q: usize,
    },
    /// Zakoïan (1994) Threshold ARCH / TARCH($p, o, q$) in conditional standard deviation $\sigma_t$.
    Tarch {
        /// Symmetric absolute-innovation lag order $p \ge 1$.
        p: usize,
        /// Asymmetric negative-shock lag order $o \ge 0$.
        o: usize,
        /// Conditional standard deviation lag order $q \ge 0$.
        q: usize,
    },
    /// Nelson (1991) Exponential GARCH($p, o, q$) in log-variance $\ln \sigma_t^2$.
    Egarch {
        /// Magnitude shock lag order $p \ge 1$.
        p: usize,
        /// Signed leverage shock lag order $o \ge 0$.
        o: usize,
        /// Log-variance lag order $q \ge 0$.
        q: usize,
    },
    /// Ding–Granger–Engle (1993) Asymmetric Power ARCH / APARCH($p, o, q$) with estimated power $\delta > 0$.
    Aparch {
        /// Innovation lag order $p \ge 1$.
        p: usize,
        /// Asymmetric leverage order $o \in 0..=p$.
        o: usize,
        /// Conditional power-volatility lag order $q \ge 0$.
        q: usize,
    },
    /// Baillie–Bollerslev–Mikkelsen (1996) Fractionally Integrated GARCH ($p \in \{0,1\}, d, q \in \{0,1\}$).
    Figarch {
        /// AR-type lag order $p \in \{0, 1\}$.
        p: usize,
        /// ARCH($\infty$) truncation lag (default `500`, must be $\ge 10$).
        d_trunc: usize,
        /// MA-type lag order $q \in \{0, 1\}$.
        q: usize,
    },
    /// RiskMetrics Exponentially Weighted Moving Average $\sigma_t^2 = (1 - \lambda)\varepsilon_{t-1}^2 + \lambda \sigma_{t-1}^2$.
    Ewma {
        /// Fixed decay parameter $\lambda \in (0, 1)$ (RiskMetrics daily default `0.94`).
        lambda: f64,
    },
}

impl Default for VolSpec {
    fn default() -> Self {
        Self::Garch { p: 1, q: 1 }
    }
}

/// Zero-mean, unit-variance standardized innovation distribution $z_t = \varepsilon_t / \sigma_t$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InnovationDist {
    /// Standard Gaussian $N(0, 1)$.
    #[default]
    Normal,
    /// Unit-variance Student-$t$ ($\nu > 2$).
    StudentT,
    /// Hansen (1994) Skew-$t$ ($\nu > 2, \lambda \in (-1, 1)$), exact unit variance via `so_dist::HansenSkewT`.
    HansenSkewT,
    /// Generalized Error Distribution ($\beta > 0$), exact unit variance via `so_dist::GeneralizedError`.
    Ged,
}

impl InnovationDist {
    #[must_use]
    const fn n_shape_params(self) -> usize {
        match self {
            Self::Normal => 0,
            Self::StudentT | Self::Ged => 1,
            Self::HansenSkewT => 2,
        }
    }
}

/// Configuration for [`GarchModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarchConfig {
    /// Conditional mean specification.
    pub mean: MeanSpec,
    /// Conditional volatility process.
    pub vol: VolSpec,
    /// Standardized innovation distribution.
    pub dist: InnovationDist,
    /// Maximum optimizer iterations (default `300`).
    pub max_iter: usize,
}

impl Default for GarchConfig {
    fn default() -> Self {
        Self {
            mean: MeanSpec::Constant,
            vol: VolSpec::Garch { p: 1, q: 1 },
            dist: InnovationDist::Normal,
            max_iter: 300,
        }
    }
}

/// Multi-step volatility forecasting method for [`GarchFit::forecast`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VolForecastMethod {
    /// Analytic multi-step conditional variance expectation.
    Analytic,
    /// Parametric Monte Carlo simulation drawing innovations from the fitted [`InnovationDist`].
    Simulation {
        /// Number of simulated paths.
        n_sims: usize,
        /// Deterministic 64-bit RNG seed.
        seed: u64,
    },
    /// Filtered Historical Simulation (bootstrap resampling fitted standardized residuals $\hat{z}_t$).
    Bootstrap {
        /// Number of bootstrap paths.
        n_sims: usize,
        /// Deterministic 64-bit RNG seed.
        seed: u64,
    },
}

/// Multi-step volatility forecast output returned by [`GarchFit::forecast`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarchForecast {
    /// Forecasted conditional variances $\mathbb{E}[\sigma_{T+h}^2 \mid \mathcal{F}_T]$ ($h = 1, \dots, H$).
    pub variance: Vec<f64>,
    /// Forecasted conditional volatilities $\sqrt{\text{variance}_h}$.
    pub volatility: Vec<f64>,
    /// Forecasted conditional means $\hat{\mu}_{T+h|T}$ (for `Zero` and `Constant` means).
    pub mean: Vec<f64>,
}

/// Fitted GARCH-family model returned by [`GarchModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GarchFit {
    /// Configuration used for estimation.
    pub config: GarchConfig,
    /// Parameter names aligned with `params`, `robust_std_errors`, `classical_std_errors`.
    pub param_names: Vec<String>,
    /// Estimated natural parameter vector `[mean..., vol..., dist_shape...]`.
    pub params: Vec<f64>,
    /// Mean parameter estimates.
    pub mean_params: Vec<f64>,
    /// Volatility parameter estimates.
    pub vol_params: Vec<f64>,
    /// Innovation distribution shape parameters (`[nu]`, `[nu, lambda]`, `[beta]`, or empty).
    pub dist_params: Vec<f64>,
    /// Bollerslev–Wooldridge (1992) QML robust standard errors.
    pub robust_std_errors: Vec<f64>,
    /// Classical inverse-Hessian MLE standard errors.
    pub classical_std_errors: Vec<f64>,
    /// Robust $t$-statistics (`params / robust_std_errors`).
    pub t_values: Vec<f64>,
    /// Two-sided asymptotic p-values based on robust $t$-statistics.
    pub p_values: Vec<f64>,
    /// Bollerslev–Wooldridge QML sandwich covariance $H^{-1} (G^\top G) H^{-1}$.
    #[serde(with = "serde_mat")]
    pub vcov_robust: Mat<f64>,
    /// Classical inverse-Hessian covariance $H^{-1}$.
    #[serde(with = "serde_mat")]
    pub vcov_classical: Mat<f64>,
    /// Maximized log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Effective sample size.
    pub n_obs: usize,
    /// Mean-equation residuals $\hat{\varepsilon}_t = y_t - \hat{\mu}_t$.
    pub residuals: Vec<f64>,
    /// Conditional volatility series $\hat{\sigma}_t = \sqrt{\hat{\sigma}_t^2}$.
    pub conditional_volatility: Vec<f64>,
    /// Standardized residuals $\hat{z}_t = \hat{\varepsilon}_t / \hat{\sigma}_t$.
    pub standardized_residuals: Vec<f64>,
    /// Exponentially weighted backcast initial variance $\hat{\sigma}_0^2$.
    pub backcast_variance: f64,
    /// Whether optimization converged cleanly.
    pub converged: bool,
}

/// Exact `arch` exponentially weighted backcast initial variance $\hat{\sigma}_0^2$ ($\lambda = 0.94, \tau = \min(75, T)$).
fn ewma_backcast(resid: &[f64]) -> f64 {
    let n = resid.len();
    if n == 0 {
        return 1.0;
    }
    if n < 5 {
        return variance_slice(resid, 0).max(1e-10);
    }
    let tau = n.min(75);
    let decay = 0.94_f64;
    let mut w = 1.0_f64;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for &e in resid.iter().take(tau) {
        num += w * e * e;
        den += w;
        w *= decay;
    }
    (num / den.max(1e-12)).max(1e-10)
}

/// Zero-allocation EWMA backcast for constant-mean residuals `y[t] - mu`.
fn ewma_backcast_shifted(y: &[f64], mu: f64) -> f64 {
    let n = y.len();
    if n == 0 {
        return 1.0;
    }
    if n < 5 {
        let mut ss = 0.0_f64;
        for &v in y {
            let e = v - mu;
            ss += e * e;
        }
        return (ss / (n as f64)).max(1e-10);
    }
    let tau = n.min(75);
    let decay = 0.94_f64;
    let mut w = 1.0_f64;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for &v in y.iter().take(tau) {
        let e = v - mu;
        num += w * e * e;
        den += w;
        w *= decay;
    }
    (num / den.max(1e-12)).max(1e-10)
}

/// Build the conditional mean design matrix `X_mean` (`n_eff x k_mean`) and trimmed `y_eff`.
fn build_mean_design(
    y: &[f64],
    exog: Option<MatRef<'_, f64>>,
    mean_spec: &MeanSpec,
) -> SoResult<(Vec<f64>, Mat<f64>, Vec<String>)> {
    let n = y.len();
    let k_exog = if let Some(x) = exog {
        validate_finite_mat("GarchModel exog", x)?;
        if x.nrows() != n {
            return Err(SoError::DimensionMismatch {
                context: "GarchModel exog rows".to_owned(),
                expected: n,
                actual: x.nrows(),
            });
        }
        x.ncols()
    } else {
        0
    };

    let (burn, mut names) = match mean_spec {
        MeanSpec::Zero => (0usize, Vec::new()),
        MeanSpec::Constant => (0usize, vec!["mu".to_owned()]),
        MeanSpec::Arx { lags } => {
            let mut nm = vec!["mu".to_owned()];
            for l in 1..=*lags {
                nm.push(format!("ar.L{l}"));
            }
            (*lags, nm)
        }
        MeanSpec::Harx { lags } => {
            if lags.is_empty() || lags.contains(&0) {
                return Err(SoError::InvalidInput(
                    "MeanSpec::Harx requires non-empty positive lag windows".to_owned(),
                ));
            }
            let max_l = lags.iter().copied().max().unwrap_or(1);
            let mut nm = vec!["mu".to_owned()];
            for &l in lags {
                nm.push(format!("har.L{l}"));
            }
            (max_l, nm)
        }
    };
    for j in 0..k_exog {
        names.push(format!("exog.{}", j + 1));
    }

    if n <= burn + 10 {
        return Err(SoError::InsufficientObservations {
            context: "GarchModel::fit".to_owned(),
            required: burn + 11,
            actual: n,
        });
    }

    let n_eff = n - burn;
    let k_mean = names.len();
    let y_eff = y[burn..].to_vec();
    let x_mat = Mat::from_fn(n_eff, k_mean, |row, col| {
        let t = burn + row;
        match mean_spec {
            MeanSpec::Zero => exog.map_or(0.0, |xm| xm[(t, col)]),
            MeanSpec::Constant => {
                if col == 0 {
                    1.0
                } else {
                    exog.map_or(0.0, |xm| xm[(t, col - 1)])
                }
            }
            MeanSpec::Arx { lags } => {
                if col == 0 {
                    1.0
                } else if col <= *lags {
                    y[t - col]
                } else {
                    exog.map_or(0.0, |xm| xm[(t, col - 1 - *lags)])
                }
            }
            MeanSpec::Harx { lags } => {
                if col == 0 {
                    1.0
                } else if col <= lags.len() {
                    let win = lags[col - 1];
                    let sum: f64 = y[(t - win)..t].iter().sum();
                    sum / (win as f64)
                } else {
                    exog.map_or(0.0, |xm| xm[(t, col - 1 - lags.len())])
                }
            }
        }
    });

    Ok((y_eff, x_mat, names))
}

fn vol_param_names(vol: VolSpec) -> SoResult<Vec<String>> {
    let mut names = Vec::new();
    match vol {
        VolSpec::Arch { q } => {
            if q == 0 {
                return Err(SoError::InvalidInput(
                    "VolSpec::Arch requires q >= 1".to_owned(),
                ));
            }
            names.push("omega".to_owned());
            for i in 1..=q {
                names.push(format!("alpha[{i}]"));
            }
        }
        VolSpec::Garch { p, q } => {
            if p == 0 {
                return Err(SoError::InvalidInput(
                    "VolSpec::Garch requires p >= 1".to_owned(),
                ));
            }
            names.push("omega".to_owned());
            for i in 1..=p {
                names.push(format!("alpha[{i}]"));
            }
            for j in 1..=q {
                names.push(format!("beta[{j}]"));
            }
        }
        VolSpec::GjrGarch { p, o, q }
        | VolSpec::Tarch { p, o, q }
        | VolSpec::Egarch { p, o, q } => {
            if p == 0 {
                return Err(SoError::InvalidInput(
                    "volatility model requires p >= 1".to_owned(),
                ));
            }
            names.push("omega".to_owned());
            for i in 1..=p {
                names.push(format!("alpha[{i}]"));
            }
            for k in 1..=o {
                names.push(format!("gamma[{k}]"));
            }
            for j in 1..=q {
                names.push(format!("beta[{j}]"));
            }
        }
        VolSpec::Aparch { p, o, q } => {
            if p == 0 || o > p {
                return Err(SoError::InvalidInput(format!(
                    "VolSpec::Aparch requires p >= 1 and o <= p, got p={p}, o={o}"
                )));
            }
            names.push("omega".to_owned());
            for i in 1..=p {
                names.push(format!("alpha[{i}]"));
            }
            for k in 1..=o {
                names.push(format!("gamma[{k}]"));
            }
            for j in 1..=q {
                names.push(format!("beta[{j}]"));
            }
            names.push("delta".to_owned());
        }
        VolSpec::Figarch { p, d_trunc, q } => {
            if p > 1 || q > 1 || d_trunc < 10 {
                return Err(SoError::InvalidInput(format!(
                    "VolSpec::Figarch requires p in 0..=1, q in 0..=1, d_trunc >= 10, got ({p}, {d_trunc}, {q})"
                )));
            }
            names.push("omega".to_owned());
            if p == 1 {
                names.push("phi".to_owned());
            }
            names.push("d".to_owned());
            if q == 1 {
                names.push("beta".to_owned());
            }
        }
        VolSpec::Ewma { lambda } => {
            if !lambda.is_finite() || lambda <= 0.0 || lambda >= 1.0 {
                return Err(SoError::InvalidInput(format!(
                    "VolSpec::Ewma requires lambda in (0, 1), got {lambda}"
                )));
            }
        }
    }
    Ok(names)
}

/// Compute FIGARCH ARCH($\infty$) weights $\lambda_1, \dots, \lambda_K$ per Baillie–Bollerslev–Mikkelsen (1996).
fn figarch_weights(phi: f64, d: f64, beta: f64, trunc: usize) -> Option<Vec<f64>> {
    if !(0.001..=0.999).contains(&d)
        || !(0.0..=0.999).contains(&beta)
        || !(-0.99..=0.99).contains(&phi)
    {
        return None;
    }
    let mut lam = Vec::with_capacity(trunc);
    let mut delta_prev = d;
    let l1 = phi - beta + d;
    if l1 < -1e-12 {
        return None;
    }
    lam.push(l1.max(0.0));
    let mut prev_l = l1.max(0.0);
    for k in 2..=trunc {
        let kf = k as f64;
        let delta_k = delta_prev * ((kf - 1.0 - d) / kf);
        let lk = beta * prev_l + delta_k - phi * delta_prev;
        if lk < -1e-10 || !lk.is_finite() {
            return None;
        }
        let lk_pos = lk.max(0.0);
        lam.push(lk_pos);
        delta_prev = delta_k;
        prev_l = lk_pos;
    }
    Some(lam)
}

/// Per-coordinate box constraint bounds `(lower, upper)`.
type BoxBounds = Vec<(Option<f64>, Option<f64>)>;

/// Upper bound on total volatility persistence enforced by the simplex parameterization.
const GARCH_PERSISTENCE_CAP: f64 = 0.9999;

/// Precomputed per-evaluation innovation distribution constants and derivatives
/// (hoists all `lgamma`, `digamma`, `ln`, and `sqrt` parameter terms out of the $O(T)$ loop).
#[derive(Debug, Clone, Copy)]
enum PreparedDist {
    Normal {
        neg_half_ln_2pi: f64,
    },
    StudentT {
        nu_p1: f64,
        half_nu_p1: f64,
        inv_nu_m2: f64,
        c_const: f64,
        dc_dnu: f64,
        coef_nu_frac: f64,
    },
    HansenSkewT {
        nu_p1: f64,
        half_nu_p1: f64,
        inv_nu_m2: f64,
        lam: f64,
        a: f64,
        b: f64,
        c_const: f64,
        da_dnu: f64,
        db_dnu: f64,
        dlnbc_dnu: f64,
        da_dlam: f64,
        db_dlam: f64,
        dlnb_dlam: f64,
        coef_nu_frac: f64,
    },
    Ged {
        beta: f64,
        ln_s: f64,
        c_const: f64,
        dc_dbeta: f64,
        beta_dlns_dbeta: f64,
    },
}

/// Per-observation log-likelihood and exact partial derivatives w.r.t. `(e_t, ln h_t, shape...)`.
#[derive(Debug, Clone, Copy)]
struct ObsDistEval {
    ll: f64,
    g_e: f64,
    g_lnh: f64,
    g_d0: f64,
    g_d1: f64,
}

impl PreparedDist {
    fn new(dist: InnovationDist, dist_p: &[f64], need_deriv: bool) -> Option<Self> {
        match dist {
            InnovationDist::Normal => Some(Self::Normal {
                neg_half_ln_2pi: -HALF_LN_2PI,
            }),
            InnovationDist::StudentT => {
                let nu = dist_p[0];
                if !nu.is_finite() || !(2.05..=500.0).contains(&nu) {
                    return None;
                }
                let nu_m2 = nu - 2.0;
                let inv_nu_m2 = 1.0 / nu_m2;
                let nu_p1 = nu + 1.0;
                let half_nu_p1 = 0.5 * nu_p1;
                let c_const = lgamma(half_nu_p1) - lgamma(0.5 * nu) - 0.5 * (PI * nu_m2).ln();
                let dc_dnu = if need_deriv {
                    0.5 * (digamma(half_nu_p1) - digamma(0.5 * nu) - inv_nu_m2)
                } else {
                    0.0
                };
                if !c_const.is_finite() || !dc_dnu.is_finite() {
                    return None;
                }
                Some(Self::StudentT {
                    nu_p1,
                    half_nu_p1,
                    inv_nu_m2,
                    c_const,
                    dc_dnu,
                    coef_nu_frac: half_nu_p1 * inv_nu_m2,
                })
            }
            InnovationDist::HansenSkewT => {
                let nu = dist_p[0];
                let lam = dist_p[1];
                if !nu.is_finite()
                    || !lam.is_finite()
                    || !(2.05..=500.0).contains(&nu)
                    || !(-0.98..=0.98).contains(&lam)
                {
                    return None;
                }
                let nu_m2 = nu - 2.0;
                let inv_nu_m2 = 1.0 / nu_m2;
                let nu_p1 = nu + 1.0;
                let half_nu_p1 = 0.5 * nu_p1;
                let ln_c = lgamma(half_nu_p1) - lgamma(0.5 * nu) - 0.5 * (PI * nu_m2).ln();
                let c = ln_c.exp();
                let da_dlam = 4.0 * c * (nu_m2 / (nu - 1.0));
                let a = lam * da_dlam;
                let b2 = 1.0 + 3.0 * lam * lam - a * a;
                if !b2.is_finite() || b2 <= 1e-15 {
                    return None;
                }
                let b = b2.sqrt();
                let c_const = b.ln() + ln_c;
                let (da_dnu, db_dnu, dlnbc_dnu, db_dlam, dlnb_dlam) = if need_deriv {
                    let dlnc_dnu = 0.5 * (digamma(half_nu_p1) - digamma(0.5 * nu) - inv_nu_m2);
                    let da_nu = a * (dlnc_dnu + 1.0 / (nu_m2 * (nu - 1.0)));
                    let db_nu = -(a / b) * da_nu;
                    let dlnbc_nu = db_nu / b + dlnc_dnu;
                    let db_lam = (3.0 * lam - a * da_dlam) / b;
                    let dlnb_lam = db_lam / b;
                    (da_nu, db_nu, dlnbc_nu, db_lam, dlnb_lam)
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0)
                };
                if !c_const.is_finite() || !dlnbc_dnu.is_finite() || !dlnb_dlam.is_finite() {
                    return None;
                }
                Some(Self::HansenSkewT {
                    nu_p1,
                    half_nu_p1,
                    inv_nu_m2,
                    lam,
                    a,
                    b,
                    c_const,
                    da_dnu,
                    db_dnu,
                    dlnbc_dnu,
                    da_dlam,
                    db_dlam,
                    dlnb_dlam,
                    coef_nu_frac: half_nu_p1 * inv_nu_m2,
                })
            }
            InnovationDist::Ged => {
                let beta = dist_p[0];
                if !beta.is_finite() || !(0.3..=10.0).contains(&beta) {
                    return None;
                }
                let inv_b = 1.0 / beta;
                let lg1 = lgamma(inv_b);
                let lg3 = lgamma(3.0 * inv_b);
                let ln_s = 0.5 * (lg1 - lg3);
                let c_const = beta.ln() - LN_2 - 1.5 * lg1 + 0.5 * lg3;
                let (dc_dbeta, beta_dlns_dbeta) = if need_deriv {
                    let psi1 = digamma(inv_b);
                    let psi3 = digamma(3.0 * inv_b);
                    let inv_b2 = inv_b * inv_b;
                    (
                        inv_b + 1.5 * inv_b2 * (psi1 - psi3),
                        0.5 * inv_b * (3.0 * psi3 - psi1),
                    )
                } else {
                    (0.0, 0.0)
                };
                if !c_const.is_finite() || !dc_dbeta.is_finite() || !beta_dlns_dbeta.is_finite() {
                    return None;
                }
                Some(Self::Ged {
                    beta,
                    ln_s,
                    c_const,
                    dc_dbeta,
                    beta_dlns_dbeta,
                })
            }
        }
    }

    #[inline]
    fn eval_obs_value(&self, et: f64, ht: f64) -> Option<f64> {
        let lp = match *self {
            Self::Normal { neg_half_ln_2pi } => neg_half_ln_2pi - 0.5 * (ht.ln() + (et * et) / ht),
            Self::StudentT {
                half_nu_p1,
                inv_nu_m2,
                c_const,
                ..
            } => {
                let u = ((et * et) / ht) * inv_nu_m2;
                c_const - 0.5 * ht.ln() - half_nu_p1 * u.ln_1p()
            }
            Self::HansenSkewT {
                half_nu_p1,
                inv_nu_m2,
                lam,
                a,
                b,
                c_const,
                ..
            } => {
                let z = et / ht.sqrt();
                let u = b * z + a;
                let denom = if u < 0.0 { 1.0 - lam } else { 1.0 + lam };
                let r = u / denom;
                let w = (r * r) * inv_nu_m2;
                c_const - 0.5 * ht.ln() - half_nu_p1 * w.ln_1p()
            }
            Self::Ged {
                beta,
                ln_s,
                c_const,
                ..
            } => {
                let ln_h = ht.ln();
                let abs_e = et.abs();
                if abs_e <= 1e-150 {
                    c_const - 0.5 * ln_h
                } else {
                    let p_t = (beta * (abs_e.ln() - 0.5 * ln_h - ln_s)).exp();
                    c_const - 0.5 * ln_h - p_t
                }
            }
        };
        if lp.is_finite() { Some(lp) } else { None }
    }

    #[inline]
    fn eval_obs_full(&self, et: f64, ht: f64) -> Option<ObsDistEval> {
        let out = match *self {
            Self::Normal { neg_half_ln_2pi } => {
                let inv_h = 1.0 / ht;
                let q = et * inv_h;
                let z2 = et * q;
                ObsDistEval {
                    ll: neg_half_ln_2pi - 0.5 * (ht.ln() + z2),
                    g_e: -q,
                    g_lnh: 0.5 * (z2 - 1.0),
                    g_d0: 0.0,
                    g_d1: 0.0,
                }
            }
            Self::StudentT {
                nu_p1,
                half_nu_p1,
                inv_nu_m2,
                c_const,
                dc_dnu,
                coef_nu_frac,
            } => {
                let inv_h = 1.0 / ht;
                let q = et * inv_h;
                let u = (et * q) * inv_nu_m2;
                let ln_1pu = u.ln_1p();
                let inv_1pu = 1.0 / (1.0 + u);
                let frac = u * inv_1pu;
                ObsDistEval {
                    ll: c_const - 0.5 * ht.ln() - half_nu_p1 * ln_1pu,
                    g_e: -(nu_p1 * q) * inv_nu_m2 * inv_1pu,
                    g_lnh: 0.5 * (nu_p1 * frac - 1.0),
                    g_d0: dc_dnu - 0.5 * ln_1pu + coef_nu_frac * frac,
                    g_d1: 0.0,
                }
            }
            Self::HansenSkewT {
                nu_p1,
                half_nu_p1,
                inv_nu_m2,
                lam,
                a,
                b,
                c_const,
                da_dnu,
                db_dnu,
                dlnbc_dnu,
                da_dlam,
                db_dlam,
                dlnb_dlam,
                coef_nu_frac,
            } => {
                let inv_sd = 1.0 / ht.sqrt();
                let z = et * inv_sd;
                let u = b * z + a;
                let (sgn, denom) = if u < 0.0 {
                    (-1.0, 1.0 - lam)
                } else {
                    (1.0, 1.0 + lam)
                };
                let inv_denom = 1.0 / denom;
                let r = u * inv_denom;
                let w = (r * r) * inv_nu_m2;
                let ln_1pw = w.ln_1p();
                let inv_1pw = 1.0 / (1.0 + w);
                let q_r = -(nu_p1 * inv_nu_m2) * r * inv_1pw;
                let d_ll_dz = q_r * b * inv_denom;
                let dr_dnu = (z * db_dnu + da_dnu) * inv_denom;
                let dr_dlam = (z * db_dlam + da_dlam - r * sgn) * inv_denom;
                ObsDistEval {
                    ll: c_const - 0.5 * ht.ln() - half_nu_p1 * ln_1pw,
                    g_e: d_ll_dz * inv_sd,
                    g_lnh: -0.5 * (1.0 + z * d_ll_dz),
                    g_d0: dlnbc_dnu - 0.5 * ln_1pw + coef_nu_frac * (w * inv_1pw) + q_r * dr_dnu,
                    g_d1: dlnb_dlam + q_r * dr_dlam,
                }
            }
            Self::Ged {
                beta,
                ln_s,
                c_const,
                dc_dbeta,
                beta_dlns_dbeta,
            } => {
                let ln_h = ht.ln();
                let abs_e = et.abs();
                if abs_e <= 1e-150 {
                    ObsDistEval {
                        ll: c_const - 0.5 * ln_h,
                        g_e: 0.0,
                        g_lnh: -0.5,
                        g_d0: dc_dbeta,
                        g_d1: 0.0,
                    }
                } else {
                    let ln_a = abs_e.ln() - 0.5 * ln_h - ln_s;
                    let p_t = (beta * ln_a).exp();
                    ObsDistEval {
                        ll: c_const - 0.5 * ln_h - p_t,
                        g_e: -beta * (p_t / et),
                        g_lnh: 0.5 * (beta * p_t - 1.0),
                        g_d0: dc_dbeta - p_t * (ln_a - beta_dlns_dbeta),
                        g_d1: 0.0,
                    }
                }
            }
        };
        if out.ll.is_finite()
            && out.g_e.is_finite()
            && out.g_lnh.is_finite()
            && out.g_d0.is_finite()
            && out.g_d1.is_finite()
        {
            Some(out)
        } else {
            None
        }
    }
}

/// Overflow-safe batched accumulation of $\sum \ln(\text{val})$ for positive values.
#[inline]
fn accum_log_pos(val: f64, prod: &mut f64, sum: &mut f64) {
    if (1e-100..=1e100).contains(&val) {
        *prod *= val;
        if !(1e-100..=1e100).contains(prod) {
            *sum += prod.ln();
            *prod = 1.0;
        }
    } else {
        *sum += val.ln();
    }
}

/// Overflow-safe batched accumulation of $\sum \ln(1 + u)$ for $u \ge 0$, using an exact
/// 7-term Horner expansion for $u < 0.01$ (truncation error $< 1.3 \times 10^{-17}$) and
/// product batching for $u \ge 0.01$.
#[inline]
fn accum_log1p_nonneg(u: f64, prod: &mut f64, sum: &mut f64) {
    if u < 0.01 {
        *sum += u
            * (1.0
                + u * (-0.5
                    + u * ((1.0 / 3.0)
                        + u * (-0.25 + u * (0.2 + u * ((-1.0 / 6.0) + u * (1.0 / 7.0)))))));
    } else if u < 1e100 {
        *prod *= 1.0 + u;
        if *prod > 1e100 {
            *sum += prod.ln();
            *prod = 1.0;
        }
    } else {
        *sum += u.ln_1p();
    }
}

/// Register-only value evaluation for GARCH(1,1) + Student-$t$ with constant or zero mean.
fn garch11_simple_student_t_val<const HAS_MEAN: bool>(
    y: &[f64],
    params: &[f64],
    backcast: f64,
) -> Option<f64> {
    let n = y.len();
    if n == 0 {
        return None;
    }
    let mu = if HAS_MEAN { params[0] } else { 0.0 };
    let v_off = usize::from(HAS_MEAN);
    let omega = params[v_off];
    let alpha = params[v_off + 1];
    let beta = params[v_off + 2];
    let nu = params[v_off + 3];
    if !mu.is_finite()
        || !omega.is_finite()
        || !alpha.is_finite()
        || !beta.is_finite()
        || !nu.is_finite()
        || omega <= 0.0
        || alpha < 0.0
        || beta < 0.0
        || alpha + beta >= GARCH_PERSISTENCE_CAP
        || !(2.05..=500.0).contains(&nu)
    {
        return None;
    }

    let eps_floor = 1e-12 * backcast.max(1e-8);
    let nu_m2 = nu - 2.0;
    let inv_nu_m2 = 1.0 / nu_m2;
    let half_nu_p1 = 0.5 * (nu + 1.0);
    let c_const = lgamma(half_nu_p1) - lgamma(0.5 * nu) - 0.5 * (PI * nu_m2).ln();

    let mut h = omega + (alpha + beta) * backcast;
    if !h.is_finite() || h <= eps_floor {
        return None;
    }
    let mut sum_ln_h = 0.0_f64;
    let mut prod_h = 1.0_f64;
    let mut sum_ln_1pu = 0.0_f64;
    let mut prod_1pu = 1.0_f64;

    let mut e_prev = y[0] - mu;
    let u0 = ((e_prev * e_prev) / h) * inv_nu_m2;
    accum_log_pos(h, &mut prod_h, &mut sum_ln_h);
    accum_log1p_nonneg(u0, &mut prod_1pu, &mut sum_ln_1pu);

    for &yt in &y[1..] {
        h = omega + alpha * (e_prev * e_prev) + beta * h;
        if !h.is_finite() || h <= eps_floor {
            return None;
        }
        let et = yt - mu;
        let u = ((et * et) / h) * inv_nu_m2;
        accum_log_pos(h, &mut prod_h, &mut sum_ln_h);
        accum_log1p_nonneg(u, &mut prod_1pu, &mut sum_ln_1pu);
        e_prev = et;
    }

    if prod_h != 1.0 {
        sum_ln_h += prod_h.ln();
    }
    if prod_1pu != 1.0 {
        sum_ln_1pu += prod_1pu.ln();
    }
    let ll = (n as f64) * c_const - 0.5 * sum_ln_h - half_nu_p1 * sum_ln_1pu;
    if ll.is_finite() { Some(-ll) } else { None }
}

/// Register-only fused value + exact analytic gradient (or gradient-only when `NEED_VAL = false`,
/// skipping all `ln(h_t)` and `lgamma` work) for GARCH(1,1) + Student-$t$ with constant or zero mean.
fn garch11_simple_student_t_grad<const NEED_VAL: bool, const HAS_MEAN: bool>(
    y: &[f64],
    params: &[f64],
    backcast: f64,
    grad: &mut [f64],
) -> Option<f64> {
    let n = y.len();
    if n == 0 {
        return None;
    }
    let mu = if HAS_MEAN { params[0] } else { 0.0 };
    let v_off = usize::from(HAS_MEAN);
    let omega = params[v_off];
    let alpha = params[v_off + 1];
    let beta = params[v_off + 2];
    let nu = params[v_off + 3];
    if !mu.is_finite()
        || !omega.is_finite()
        || !alpha.is_finite()
        || !beta.is_finite()
        || !nu.is_finite()
        || omega <= 0.0
        || alpha < 0.0
        || beta < 0.0
        || alpha + beta >= GARCH_PERSISTENCE_CAP
        || !(2.05..=500.0).contains(&nu)
    {
        return None;
    }

    let eps_floor = 1e-12 * backcast.max(1e-8);
    let nu_m2 = nu - 2.0;
    let inv_nu_m2 = 1.0 / nu_m2;
    let nu_p1 = nu + 1.0;
    let half_nu_p1 = 0.5 * nu_p1;
    let c_const = if NEED_VAL {
        lgamma(half_nu_p1) - lgamma(0.5 * nu) - 0.5 * (PI * nu_m2).ln()
    } else {
        0.0
    };
    let dc_dnu = 0.5 * (digamma(half_nu_p1) - digamma(0.5 * nu) - inv_nu_m2);
    let coef_nu_frac = half_nu_p1 * inv_nu_m2;
    let two_alpha = 2.0 * alpha;

    let mut h = omega + (alpha + beta) * backcast;
    if !h.is_finite() || h <= eps_floor {
        return None;
    }
    let mut dh_mu = 0.0_f64;
    let mut dh_om = 1.0_f64;
    let mut dh_al = backcast;
    let mut dh_be = backcast;

    let mut sum_ln_h = 0.0_f64;
    let mut prod_h = 1.0_f64;
    let mut sum_ln_1pu = 0.0_f64;
    let mut prod_1pu = 1.0_f64;
    let mut sum_frac = 0.0_f64;

    let mut g_mu = 0.0_f64;
    let mut g_om = 0.0_f64;
    let mut g_al = 0.0_f64;
    let mut g_be = 0.0_f64;

    // t = 0
    let mut e_prev = y[0] - mu;
    {
        let inv_h = 1.0 / h;
        let q = e_prev * inv_h;
        let u = (e_prev * q) * inv_nu_m2;
        let inv_1pu = 1.0 / (1.0 + u);
        let frac = u * inv_1pu;
        if NEED_VAL {
            accum_log_pos(h, &mut prod_h, &mut sum_ln_h);
        }
        accum_log1p_nonneg(u, &mut prod_1pu, &mut sum_ln_1pu);
        sum_frac += frac;

        let gh = 0.5 * (nu_p1 * frac - 1.0) * inv_h;
        if HAS_MEAN {
            let neg_ge = (nu_p1 * q) * inv_nu_m2 * inv_1pu;
            g_mu += neg_ge;
        }
        g_om += gh;
        g_al += gh * backcast;
        g_be += gh * backcast;
    }

    // t = 1..n
    for &yt in &y[1..] {
        let e_prev2 = e_prev * e_prev;
        let h_prev = h;
        h = omega + alpha * e_prev2 + beta * h_prev;
        if !h.is_finite() || h <= eps_floor {
            return None;
        }
        if HAS_MEAN {
            dh_mu = beta * dh_mu - two_alpha * e_prev;
        }
        dh_om = 1.0 + beta * dh_om;
        dh_al = e_prev2 + beta * dh_al;
        dh_be = h_prev + beta * dh_be;

        let et = yt - mu;
        let inv_h = 1.0 / h;
        let q = et * inv_h;
        let u = (et * q) * inv_nu_m2;
        let inv_1pu = 1.0 / (1.0 + u);
        let frac = u * inv_1pu;

        if NEED_VAL {
            accum_log_pos(h, &mut prod_h, &mut sum_ln_h);
        }
        accum_log1p_nonneg(u, &mut prod_1pu, &mut sum_ln_1pu);
        sum_frac += frac;

        let gh = 0.5 * (nu_p1 * frac - 1.0) * inv_h;
        if HAS_MEAN {
            let neg_ge = (nu_p1 * q) * inv_nu_m2 * inv_1pu;
            g_mu += neg_ge + gh * dh_mu;
        }
        g_om += gh * dh_om;
        g_al += gh * dh_al;
        g_be += gh * dh_be;

        e_prev = et;
    }

    if NEED_VAL && prod_h != 1.0 {
        sum_ln_h += prod_h.ln();
    }
    if prod_1pu != 1.0 {
        sum_ln_1pu += prod_1pu.ln();
    }

    let nf = n as f64;
    let g_nu = nf * dc_dnu - 0.5 * sum_ln_1pu + coef_nu_frac * sum_frac;
    let nll = if NEED_VAL {
        -(nf * c_const - 0.5 * sum_ln_h - half_nu_p1 * sum_ln_1pu)
    } else {
        0.0
    };
    if !nll.is_finite()
        || !g_om.is_finite()
        || !g_al.is_finite()
        || !g_be.is_finite()
        || !g_nu.is_finite()
        || (HAS_MEAN && !g_mu.is_finite())
    {
        return None;
    }
    if HAS_MEAN {
        grad[0] = -g_mu;
    }
    grad[v_off] = -g_om;
    grad[v_off + 1] = -g_al;
    grad[v_off + 2] = -g_be;
    grad[v_off + 3] = -g_nu;
    Some(nll)
}

/// Register-only value evaluation for GARCH(1,1) + Normal with constant or zero mean.
fn garch11_simple_normal_val<const HAS_MEAN: bool>(
    y: &[f64],
    params: &[f64],
    backcast: f64,
) -> Option<f64> {
    let n = y.len();
    if n == 0 {
        return None;
    }
    let mu = if HAS_MEAN { params[0] } else { 0.0 };
    let v_off = usize::from(HAS_MEAN);
    let omega = params[v_off];
    let alpha = params[v_off + 1];
    let beta = params[v_off + 2];
    if !mu.is_finite()
        || !omega.is_finite()
        || !alpha.is_finite()
        || !beta.is_finite()
        || omega <= 0.0
        || alpha < 0.0
        || beta < 0.0
        || alpha + beta >= GARCH_PERSISTENCE_CAP
    {
        return None;
    }

    let eps_floor = 1e-12 * backcast.max(1e-8);
    let mut h = omega + (alpha + beta) * backcast;
    if !h.is_finite() || h <= eps_floor {
        return None;
    }
    let mut sum_ln_h = 0.0_f64;
    let mut prod_h = 1.0_f64;
    let mut e_prev = y[0] - mu;
    let mut sum_z2 = (e_prev * e_prev) / h;
    accum_log_pos(h, &mut prod_h, &mut sum_ln_h);

    for &yt in &y[1..] {
        h = omega + alpha * (e_prev * e_prev) + beta * h;
        if !h.is_finite() || h <= eps_floor {
            return None;
        }
        let et = yt - mu;
        sum_z2 += (et * et) / h;
        accum_log_pos(h, &mut prod_h, &mut sum_ln_h);
        e_prev = et;
    }
    if prod_h != 1.0 {
        sum_ln_h += prod_h.ln();
    }
    let ll = -(n as f64) * HALF_LN_2PI - 0.5 * (sum_ln_h + sum_z2);
    if ll.is_finite() { Some(-ll) } else { None }
}

/// Register-only fused value + exact analytic gradient (or zero-log gradient-only when
/// `NEED_VAL = false`) for GARCH(1,1) + Normal with constant or zero mean.
fn garch11_simple_normal_grad<const NEED_VAL: bool, const HAS_MEAN: bool>(
    y: &[f64],
    params: &[f64],
    backcast: f64,
    grad: &mut [f64],
) -> Option<f64> {
    let n = y.len();
    if n == 0 {
        return None;
    }
    let mu = if HAS_MEAN { params[0] } else { 0.0 };
    let v_off = usize::from(HAS_MEAN);
    let omega = params[v_off];
    let alpha = params[v_off + 1];
    let beta = params[v_off + 2];
    if !mu.is_finite()
        || !omega.is_finite()
        || !alpha.is_finite()
        || !beta.is_finite()
        || omega <= 0.0
        || alpha < 0.0
        || beta < 0.0
        || alpha + beta >= GARCH_PERSISTENCE_CAP
    {
        return None;
    }

    let eps_floor = 1e-12 * backcast.max(1e-8);
    let two_alpha = 2.0 * alpha;
    let mut h = omega + (alpha + beta) * backcast;
    if !h.is_finite() || h <= eps_floor {
        return None;
    }
    let mut dh_mu = 0.0_f64;
    let mut dh_om = 1.0_f64;
    let mut dh_al = backcast;
    let mut dh_be = backcast;

    let mut sum_ln_h = 0.0_f64;
    let mut prod_h = 1.0_f64;
    let mut sum_z2 = 0.0_f64;
    let mut g_mu = 0.0_f64;
    let mut g_om = 0.0_f64;
    let mut g_al = 0.0_f64;
    let mut g_be = 0.0_f64;

    let mut e_prev = y[0] - mu;
    {
        let inv_h = 1.0 / h;
        let q = e_prev * inv_h;
        let z2 = e_prev * q;
        if NEED_VAL {
            accum_log_pos(h, &mut prod_h, &mut sum_ln_h);
            sum_z2 += z2;
        }
        let gh = 0.5 * (z2 - 1.0) * inv_h;
        if HAS_MEAN {
            g_mu += q;
        }
        g_om += gh;
        g_al += gh * backcast;
        g_be += gh * backcast;
    }

    for &yt in &y[1..] {
        let e_prev2 = e_prev * e_prev;
        let h_prev = h;
        h = omega + alpha * e_prev2 + beta * h_prev;
        if !h.is_finite() || h <= eps_floor {
            return None;
        }
        if HAS_MEAN {
            dh_mu = beta * dh_mu - two_alpha * e_prev;
        }
        dh_om = 1.0 + beta * dh_om;
        dh_al = e_prev2 + beta * dh_al;
        dh_be = h_prev + beta * dh_be;

        let et = yt - mu;
        let inv_h = 1.0 / h;
        let q = et * inv_h;
        let z2 = et * q;
        if NEED_VAL {
            accum_log_pos(h, &mut prod_h, &mut sum_ln_h);
            sum_z2 += z2;
        }
        let gh = 0.5 * (z2 - 1.0) * inv_h;
        if HAS_MEAN {
            g_mu += q + gh * dh_mu;
        }
        g_om += gh * dh_om;
        g_al += gh * dh_al;
        g_be += gh * dh_be;
        e_prev = et;
    }

    if NEED_VAL && prod_h != 1.0 {
        sum_ln_h += prod_h.ln();
    }
    let nll = if NEED_VAL {
        (n as f64) * HALF_LN_2PI + 0.5 * (sum_ln_h + sum_z2)
    } else {
        0.0
    };
    if !nll.is_finite()
        || !g_om.is_finite()
        || !g_al.is_finite()
        || !g_be.is_finite()
        || (HAS_MEAN && !g_mu.is_finite())
    {
        return None;
    }
    if HAS_MEAN {
        grad[0] = -g_mu;
    }
    grad[v_off] = -g_om;
    grad[v_off + 1] = -g_al;
    grad[v_off + 2] = -g_be;
    Some(nll)
}

/// Immutable scaled GARCH problem context shared across optimization and QML inference.
struct GarchData<'a> {
    y: &'a [f64],
    x_rm: &'a [f64],
    k_mean: usize,
    is_pure_const: bool,
    config: &'a GarchConfig,
    n_vol: usize,
    n_params: usize,
    backcast: f64,
}

impl GarchData<'_> {
    #[inline]
    fn x_val(&self, t: usize, m: usize) -> f64 {
        if self.is_pure_const {
            1.0
        } else {
            self.x_rm[t * self.k_mean + m]
        }
    }

    #[inline]
    fn is_simple_garch11(&self) -> bool {
        matches!(self.config.vol, VolSpec::Garch { p: 1, q: 1 })
            && (self.k_mean == 0 || self.is_pure_const)
            && matches!(
                self.config.dist,
                InnovationDist::Normal | InnovationDist::StudentT
            )
    }
}

/// Reusable scratch buffers eliminating per-evaluation heap allocations.
struct GarchScratch {
    resid: Vec<f64>,
    h: Vec<f64>,
    aux: Vec<f64>,
    dh_ring: Vec<f64>,
    dh_cur: Vec<f64>,
    score_t: Vec<f64>,
    z_ring: Vec<f64>,
    inv_sd_ring: Vec<f64>,
}

impl GarchScratch {
    fn empty() -> Self {
        Self {
            resid: Vec::new(),
            h: Vec::new(),
            aux: Vec::new(),
            dh_ring: Vec::new(),
            dh_cur: Vec::new(),
            score_t: Vec::new(),
            z_ring: Vec::new(),
            inv_sd_ring: Vec::new(),
        }
    }

    fn new(data: &GarchData<'_>) -> Self {
        let n = data.y.len();
        let n_mv = data.k_mean + data.n_vol;
        let need_aux = matches!(
            data.config.vol,
            VolSpec::Tarch { .. }
                | VolSpec::Egarch { .. }
                | VolSpec::Aparch { .. }
                | VolSpec::Figarch { .. }
        );
        let max_dh_lag = match data.config.vol {
            VolSpec::Garch { q, .. }
            | VolSpec::GjrGarch { q, .. }
            | VolSpec::Tarch { q, .. }
            | VolSpec::Aparch { q, .. } => q,
            VolSpec::Egarch { p, o, q } => p.max(o).max(q).max(1),
            VolSpec::Arch { .. } | VolSpec::Ewma { .. } | VolSpec::Figarch { .. } => 0,
        };
        let egarch_lag = match data.config.vol {
            VolSpec::Egarch { p, o, q } => p.max(o).max(q).max(1),
            _ => 0,
        };
        Self {
            resid: vec![0.0_f64; n],
            h: vec![0.0_f64; n],
            aux: if need_aux {
                vec![0.0_f64; n]
            } else {
                Vec::new()
            },
            dh_ring: vec![0.0_f64; max_dh_lag * n_mv],
            dh_cur: vec![0.0_f64; n_mv],
            score_t: vec![0.0_f64; data.n_params],
            z_ring: vec![0.0_f64; egarch_lag],
            inv_sd_ring: vec![0.0_f64; egarch_lag],
        }
    }
}

/// Terminal per-observation outputs collected once at the converged optimum.
struct GarchFullOut {
    ll_vec: Vec<f64>,
    resid: Vec<f64>,
    h: Vec<f64>,
}

/// Fill `scratch.resid` from `data` and `mean_p` with zero heap allocations.
fn fill_residuals(data: &GarchData<'_>, mean_p: &[f64], resid: &mut [f64]) {
    if data.k_mean == 0 {
        resid.copy_from_slice(data.y);
    } else if data.is_pure_const {
        let mu = mean_p[0];
        for (slot, &yt) in resid.iter_mut().zip(data.y.iter()) {
            *slot = yt - mu;
        }
    } else {
        let k = data.k_mean;
        for (t, (slot, &yt)) in resid.iter_mut().zip(data.y.iter()).enumerate() {
            let row = &data.x_rm[t * k..(t + 1) * k];
            let mut mu_t = 0.0_f64;
            for (&x_tm, &pm) in row.iter().zip(mean_p.iter()) {
                mu_t += x_tm * pm;
            }
            *slot = yt - mu_t;
        }
    }
}

/// Accumulate one observation's score vector into `grad_out` (for NLL) and `meat_out` ($S^\top S$).
#[inline]
fn record_obs_score(
    score_t: &[f64],
    grad_out: &mut Option<&mut [f64]>,
    meat_out: &mut Option<&mut Mat<f64>>,
) {
    if let Some(g) = grad_out.as_deref_mut() {
        for (slot, &s) in g.iter_mut().zip(score_t.iter()) {
            *slot -= s;
        }
    }
    if let Some(m) = meat_out.as_deref_mut() {
        for (i, &si) in score_t.iter().enumerate() {
            for (j, &sj) in score_t.iter().enumerate().skip(i) {
                m[(i, j)] += si * sj;
            }
        }
    }
}

/// Write per-observation score into `score_t` from `dh_cur` scaled by `scale_h`,
/// direct mean residual partial `obs.g_e`, and distribution shape partials.
#[inline]
fn fill_score_t(
    data: &GarchData<'_>,
    t: usize,
    obs: &ObsDistEval,
    scale_h: f64,
    dh_cur: &[f64],
    score_t: &mut [f64],
) {
    let k_mean = data.k_mean;
    let n_mv = k_mean + data.n_vol;
    for (r, (slot, &dhr)) in score_t[..n_mv].iter_mut().zip(dh_cur.iter()).enumerate() {
        let mut s = scale_h * dhr;
        if r < k_mean {
            s -= obs.g_e * data.x_val(t, r);
        }
        *slot = s;
    }
    let n_dist = data.n_params - n_mv;
    if n_dist >= 1 {
        score_t[n_mv] = obs.g_d0;
    }
    if n_dist >= 2 {
        score_t[n_mv + 1] = obs.g_d1;
    }
}

/// Zero-allocation exact analytic value, gradient, per-obs score outer product, and full output
/// evaluator covering `Arch`, `Garch`, `GjrGarch`, `Tarch`, `Egarch`, `Aparch`, and `Ewma`
/// across all four innovation distributions and all mean specifications.
fn eval_garch_analytic(
    data: &GarchData<'_>,
    params: &[f64],
    scratch: &mut GarchScratch,
    mut grad_out: Option<&mut [f64]>,
    mut meat_out: Option<&mut Mat<f64>>,
    mut full_out: Option<&mut GarchFullOut>,
) -> Option<f64> {
    if !params.iter().all(|v| v.is_finite()) {
        return None;
    }
    let n = data.y.len();
    let k_mean = data.k_mean;
    let n_vol = data.n_vol;
    let n_mv = k_mean + n_vol;
    let n_params = data.n_params;
    let backcast = data.backcast;
    let eps_floor = 1e-12 * backcast.max(1e-8);
    let need_deriv = grad_out.is_some() || meat_out.is_some();

    let mean_p = &params[..k_mean];
    let vol_p = &params[k_mean..n_mv];
    let dist_p = &params[n_mv..];
    let dist = PreparedDist::new(data.config.dist, dist_p, need_deriv)?;

    if let Some(g) = grad_out.as_deref_mut() {
        g.fill(0.0);
    }
    if let Some(m) = meat_out.as_deref_mut() {
        for i in 0..n_params {
            for j in 0..n_params {
                m[(i, j)] = 0.0;
            }
        }
    }
    if let Some(fo) = full_out.as_deref_mut() {
        fo.ll_vec.clear();
        fo.ll_vec.reserve(n);
    }

    fill_residuals(data, mean_p, &mut scratch.resid);

    let resid = &scratch.resid;
    let h = &mut scratch.h;
    let aux = &mut scratch.aux;
    let dh_ring = &mut scratch.dh_ring;
    let dh_cur = &mut scratch.dh_cur;
    let score_t = &mut scratch.score_t;
    let mut ll_sum = 0.0_f64;

    match data.config.vol {
        VolSpec::Arch { .. } | VolSpec::Garch { .. } | VolSpec::GjrGarch { .. } => {
            let (p, o, q) = match data.config.vol {
                VolSpec::Arch { q } => (q, 0, 0),
                VolSpec::Garch { p, q } => (p, 0, q),
                VolSpec::GjrGarch { p, o, q } => (p, o, q),
                _ => return None,
            };
            let omega = vol_p[0];
            let alphas = &vol_p[1..=p];
            let gammas = &vol_p[(1 + p)..(1 + p + o)];
            let betas = &vol_p[(1 + p + o)..(1 + p + o + q)];
            if omega <= 0.0 || alphas.iter().any(|&a| a < 0.0) || betas.iter().any(|&b| b < 0.0) {
                return None;
            }
            for (k, &gk) in gammas.iter().enumerate() {
                let ak = alphas.get(k).copied().unwrap_or(0.0);
                if ak + gk < -1e-12 {
                    return None;
                }
            }
            let pers = alphas.iter().sum::<f64>()
                + 0.5 * gammas.iter().sum::<f64>()
                + betas.iter().sum::<f64>();
            if pers >= GARCH_PERSISTENCE_CAP {
                return None;
            }
            for t in 0..n {
                let mut ht = omega;
                if need_deriv {
                    dh_cur.fill(0.0);
                    dh_cur[k_mean] = 1.0;
                }
                for (i, &ai) in alphas.iter().enumerate() {
                    if t > i {
                        let s = t - 1 - i;
                        let e = resid[s];
                        let e2 = e * e;
                        ht += ai * e2;
                        if need_deriv {
                            dh_cur[k_mean + 1 + i] += e2;
                            let c = -2.0 * ai * e;
                            for (m, dh_m) in dh_cur[..k_mean].iter_mut().enumerate() {
                                *dh_m += c * data.x_val(s, m);
                            }
                        }
                    } else {
                        ht += ai * backcast;
                        if need_deriv {
                            dh_cur[k_mean + 1 + i] += backcast;
                        }
                    }
                }
                for (k, &gk) in gammas.iter().enumerate() {
                    if t > k {
                        let s = t - 1 - k;
                        let e = resid[s];
                        if e < 0.0 {
                            let e2 = e * e;
                            ht += gk * e2;
                            if need_deriv {
                                dh_cur[k_mean + 1 + p + k] += e2;
                                let c = -2.0 * gk * e;
                                for (m, dh_m) in dh_cur[..k_mean].iter_mut().enumerate() {
                                    *dh_m += c * data.x_val(s, m);
                                }
                            }
                        }
                    } else {
                        let half_bc = 0.5 * backcast;
                        ht += gk * half_bc;
                        if need_deriv {
                            dh_cur[k_mean + 1 + p + k] += half_bc;
                        }
                    }
                }
                for (j, &bj) in betas.iter().enumerate() {
                    if t > j {
                        let s = t - 1 - j;
                        let h_lag = h[s];
                        ht += bj * h_lag;
                        if need_deriv {
                            dh_cur[k_mean + 1 + p + o + j] += h_lag;
                            let ring_off = (s % q) * n_mv;
                            let lag_slice = &dh_ring[ring_off..(ring_off + n_mv)];
                            for (dst, &src) in dh_cur.iter_mut().zip(lag_slice.iter()) {
                                *dst += bj * src;
                            }
                        }
                    } else {
                        ht += bj * backcast;
                        if need_deriv {
                            dh_cur[k_mean + 1 + p + o + j] += backcast;
                        }
                    }
                }
                if !ht.is_finite() || ht <= eps_floor {
                    return None;
                }
                h[t] = ht;
                if need_deriv {
                    if q > 0 {
                        let ring_off = (t % q) * n_mv;
                        dh_ring[ring_off..(ring_off + n_mv)].copy_from_slice(dh_cur);
                    }
                    let obs = dist.eval_obs_full(resid[t], ht)?;
                    ll_sum += obs.ll;
                    if let Some(fo) = full_out.as_deref_mut() {
                        fo.ll_vec.push(obs.ll);
                    }
                    fill_score_t(data, t, &obs, obs.g_lnh / ht, dh_cur, score_t);
                    record_obs_score(score_t, &mut grad_out, &mut meat_out);
                } else {
                    let lp = dist.eval_obs_value(resid[t], ht)?;
                    ll_sum += lp;
                    if let Some(fo) = full_out.as_deref_mut() {
                        fo.ll_vec.push(lp);
                    }
                }
            }
        }
        VolSpec::Tarch { p, o, q } => {
            let omega = vol_p[0];
            let alphas = &vol_p[1..=p];
            let gammas = &vol_p[(1 + p)..(1 + p + o)];
            let betas = &vol_p[(1 + p + o)..(1 + p + o + q)];
            if omega <= 0.0 || alphas.iter().any(|&a| a < 0.0) || betas.iter().any(|&b| b < 0.0) {
                return None;
            }
            for (k, &gk) in gammas.iter().enumerate() {
                let ak = alphas.get(k).copied().unwrap_or(0.0);
                if ak + gk < -1e-12 {
                    return None;
                }
            }
            let pers = (alphas.iter().sum::<f64>() + 0.5 * gammas.iter().sum::<f64>())
                * SQRT_2_OVER_PI
                + betas.iter().sum::<f64>();
            if pers >= GARCH_PERSISTENCE_CAP {
                return None;
            }
            let sd0 = backcast.sqrt();
            let sd0_abs = sd0 * SQRT_2_OVER_PI;
            for t in 0..n {
                let mut st = omega;
                if need_deriv {
                    dh_cur.fill(0.0);
                    dh_cur[k_mean] = 1.0;
                }
                for (i, &ai) in alphas.iter().enumerate() {
                    if t > i {
                        let s = t - 1 - i;
                        let e = resid[s];
                        let ae = e.abs();
                        st += ai * ae;
                        if need_deriv {
                            dh_cur[k_mean + 1 + i] += ae;
                            let sgn = if e > 0.0 {
                                1.0
                            } else if e < 0.0 {
                                -1.0
                            } else {
                                0.0
                            };
                            let c = -ai * sgn;
                            for (m, dh_m) in dh_cur[..k_mean].iter_mut().enumerate() {
                                *dh_m += c * data.x_val(s, m);
                            }
                        }
                    } else {
                        st += ai * sd0_abs;
                        if need_deriv {
                            dh_cur[k_mean + 1 + i] += sd0_abs;
                        }
                    }
                }
                for (k, &gk) in gammas.iter().enumerate() {
                    if t > k {
                        let s = t - 1 - k;
                        let e = resid[s];
                        if e < 0.0 {
                            st += gk * (-e);
                            if need_deriv {
                                dh_cur[k_mean + 1 + p + k] += -e;
                                for (m, dh_m) in dh_cur[..k_mean].iter_mut().enumerate() {
                                    *dh_m += gk * data.x_val(s, m);
                                }
                            }
                        }
                    } else {
                        let half_abs = 0.5 * sd0_abs;
                        st += gk * half_abs;
                        if need_deriv {
                            dh_cur[k_mean + 1 + p + k] += half_abs;
                        }
                    }
                }
                for (j, &bj) in betas.iter().enumerate() {
                    if t > j {
                        let s = t - 1 - j;
                        let s_lag = aux[s];
                        st += bj * s_lag;
                        if need_deriv {
                            dh_cur[k_mean + 1 + p + o + j] += s_lag;
                            let ring_off = (s % q) * n_mv;
                            let lag_slice = &dh_ring[ring_off..(ring_off + n_mv)];
                            for (dst, &src) in dh_cur.iter_mut().zip(lag_slice.iter()) {
                                *dst += bj * src;
                            }
                        }
                    } else {
                        st += bj * sd0;
                        if need_deriv {
                            dh_cur[k_mean + 1 + p + o + j] += sd0;
                        }
                    }
                }
                if !st.is_finite() || st <= 1e-8 {
                    return None;
                }
                aux[t] = st;
                let ht = st * st;
                h[t] = ht;
                if need_deriv {
                    if q > 0 {
                        let ring_off = (t % q) * n_mv;
                        dh_ring[ring_off..(ring_off + n_mv)].copy_from_slice(dh_cur);
                    }
                    let obs = dist.eval_obs_full(resid[t], ht)?;
                    ll_sum += obs.ll;
                    if let Some(fo) = full_out.as_deref_mut() {
                        fo.ll_vec.push(obs.ll);
                    }
                    fill_score_t(data, t, &obs, obs.g_lnh * (2.0 / st), dh_cur, score_t);
                    record_obs_score(score_t, &mut grad_out, &mut meat_out);
                } else {
                    let lp = dist.eval_obs_value(resid[t], ht)?;
                    ll_sum += lp;
                    if let Some(fo) = full_out.as_deref_mut() {
                        fo.ll_vec.push(lp);
                    }
                }
            }
        }
        VolSpec::Egarch { p, o, q } => {
            let omega = vol_p[0];
            let alphas = &vol_p[1..=p];
            let gammas = &vol_p[(1 + p)..(1 + p + o)];
            let betas = &vol_p[(1 + p + o)..(1 + p + o + q)];
            if betas.iter().sum::<f64>().abs() >= 0.999 {
                return None;
            }
            let log_h0 = backcast.ln();
            let max_lag = p.max(o).max(q).max(1);
            let z_ring = &mut scratch.z_ring;
            let inv_sd_ring = &mut scratch.inv_sd_ring;

            for t in 0..n {
                let mut lht = omega;
                if need_deriv {
                    dh_cur.fill(0.0);
                    dh_cur[k_mean] = 1.0;
                }
                for l in 0..max_lag {
                    let ai = if l < p { alphas[l] } else { 0.0 };
                    let gk = if l < o { gammas[l] } else { 0.0 };
                    let bj = if l < q { betas[l] } else { 0.0 };
                    if t > l {
                        let s = t - 1 - l;
                        let slot = s % max_lag;
                        let zs = z_ring[slot];
                        let lhs = aux[s];
                        let abs_z_m = zs.abs() - SQRT_2_OVER_PI;
                        lht += ai * abs_z_m + gk * zs + bj * lhs;
                        if need_deriv {
                            if l < p {
                                dh_cur[k_mean + 1 + l] += abs_z_m;
                            }
                            if l < o {
                                dh_cur[k_mean + 1 + p + l] += zs;
                            }
                            if l < q {
                                dh_cur[k_mean + 1 + p + o + l] += lhs;
                            }
                            let sgn_z = if zs > 0.0 {
                                1.0
                            } else if zs < 0.0 {
                                -1.0
                            } else {
                                0.0
                            };
                            let c_l = ai * sgn_z + gk;
                            let mean_coef = -c_l * inv_sd_ring[slot];
                            for (m, dh_m) in dh_cur[..k_mean].iter_mut().enumerate() {
                                *dh_m += mean_coef * data.x_val(s, m);
                            }
                            let d_coef = bj - 0.5 * c_l * zs;
                            let ring_off = slot * n_mv;
                            let lag_slice = &dh_ring[ring_off..(ring_off + n_mv)];
                            for (dst, &src) in dh_cur.iter_mut().zip(lag_slice.iter()) {
                                *dst += d_coef * src;
                            }
                        }
                    } else if l < q {
                        lht += bj * log_h0;
                        if need_deriv {
                            dh_cur[k_mean + 1 + p + o + l] += log_h0;
                        }
                    }
                }
                if !lht.is_finite() || !(-30.0..=30.0).contains(&lht) {
                    return None;
                }
                aux[t] = lht;
                let ht = lht.exp();
                h[t] = ht;
                let inv_sd_t = 1.0 / ht.sqrt();
                let cur_slot = t % max_lag;
                z_ring[cur_slot] = resid[t] * inv_sd_t;
                inv_sd_ring[cur_slot] = inv_sd_t;
                if need_deriv {
                    let ring_off = cur_slot * n_mv;
                    dh_ring[ring_off..(ring_off + n_mv)].copy_from_slice(dh_cur);
                    let obs = dist.eval_obs_full(resid[t], ht)?;
                    ll_sum += obs.ll;
                    if let Some(fo) = full_out.as_deref_mut() {
                        fo.ll_vec.push(obs.ll);
                    }
                    fill_score_t(data, t, &obs, obs.g_lnh, dh_cur, score_t);
                    record_obs_score(score_t, &mut grad_out, &mut meat_out);
                } else {
                    let lp = dist.eval_obs_value(resid[t], ht)?;
                    ll_sum += lp;
                    if let Some(fo) = full_out.as_deref_mut() {
                        fo.ll_vec.push(lp);
                    }
                }
            }
        }
        VolSpec::Aparch { p, o, q } => {
            let omega = vol_p[0];
            let alphas = &vol_p[1..=p];
            let gammas = &vol_p[(1 + p)..(1 + p + o)];
            let betas = &vol_p[(1 + p + o)..(1 + p + o + q)];
            let delta = vol_p[1 + p + o + q];
            if omega <= 0.0
                || alphas.iter().any(|&a| a < 0.0)
                || betas.iter().any(|&b| b < 0.0)
                || gammas.iter().any(|&g| g.abs() >= 0.999)
                || !(0.2..=4.0).contains(&delta)
            {
                return None;
            }
            let delta_idx = k_mean + 1 + p + o + q;
            let ln_bc = backcast.ln();
            let sd_d0 = (0.5 * delta * ln_bc).exp();
            let dsd_d0_ddelta = 0.5 * ln_bc * sd_d0;
            let inv_delta = 1.0 / delta;
            let two_inv_delta = 2.0 * inv_delta;
            let neg_two_inv_delta2 = -2.0 * inv_delta * inv_delta;

            for t in 0..n {
                let mut val = omega;
                if need_deriv {
                    dh_cur.fill(0.0);
                    dh_cur[k_mean] = 1.0;
                }
                for (i, &ai) in alphas.iter().enumerate() {
                    let gi = gammas.get(i).copied().unwrap_or(0.0);
                    if t > i {
                        let s = t - 1 - i;
                        let e = resid[s];
                        let u = (e.abs() - gi * e).max(0.0);
                        if u > 1e-150 {
                            let ln_u = u.ln();
                            let shock = (delta * ln_u).exp();
                            val += ai * shock;
                            if need_deriv {
                                dh_cur[k_mean + 1 + i] += shock;
                                let dshock_du = delta * (shock / u);
                                if i < o {
                                    dh_cur[k_mean + 1 + p + i] += ai * dshock_du * (-e);
                                }
                                dh_cur[delta_idx] += ai * shock * ln_u;
                                let sgn_e = if e > 0.0 {
                                    1.0
                                } else if e < 0.0 {
                                    -1.0
                                } else {
                                    0.0
                                };
                                let c = -ai * dshock_du * (sgn_e - gi);
                                for (m, dh_m) in dh_cur[..k_mean].iter_mut().enumerate() {
                                    *dh_m += c * data.x_val(s, m);
                                }
                            }
                        }
                    } else {
                        val += ai * sd_d0;
                        if need_deriv {
                            dh_cur[k_mean + 1 + i] += sd_d0;
                            dh_cur[delta_idx] += ai * dsd_d0_ddelta;
                        }
                    }
                }
                for (j, &bj) in betas.iter().enumerate() {
                    if t > j {
                        let s = t - 1 - j;
                        let lag_v = aux[s];
                        val += bj * lag_v;
                        if need_deriv {
                            dh_cur[k_mean + 1 + p + o + j] += lag_v;
                            let ring_off = (s % q) * n_mv;
                            let lag_slice = &dh_ring[ring_off..(ring_off + n_mv)];
                            for (dst, &src) in dh_cur.iter_mut().zip(lag_slice.iter()) {
                                *dst += bj * src;
                            }
                        }
                    } else {
                        val += bj * sd_d0;
                        if need_deriv {
                            dh_cur[k_mean + 1 + p + o + j] += sd_d0;
                            dh_cur[delta_idx] += bj * dsd_d0_ddelta;
                        }
                    }
                }
                if !val.is_finite() || val <= 1e-14 {
                    return None;
                }
                aux[t] = val;
                let ln_v = val.ln();
                let ht = (two_inv_delta * ln_v).exp();
                if !ht.is_finite() || ht <= eps_floor {
                    return None;
                }
                h[t] = ht;
                if need_deriv {
                    if q > 0 {
                        let ring_off = (t % q) * n_mv;
                        dh_ring[ring_off..(ring_off + n_mv)].copy_from_slice(dh_cur);
                    }
                    let obs = dist.eval_obs_full(resid[t], ht)?;
                    ll_sum += obs.ll;
                    if let Some(fo) = full_out.as_deref_mut() {
                        fo.ll_vec.push(obs.ll);
                    }
                    let scale_v = obs.g_lnh * (two_inv_delta / val);
                    fill_score_t(data, t, &obs, scale_v, dh_cur, score_t);
                    score_t[delta_idx] += obs.g_lnh * (neg_two_inv_delta2 * ln_v);
                    record_obs_score(score_t, &mut grad_out, &mut meat_out);
                } else {
                    let lp = dist.eval_obs_value(resid[t], ht)?;
                    ll_sum += lp;
                    if let Some(fo) = full_out.as_deref_mut() {
                        fo.ll_vec.push(lp);
                    }
                }
            }
        }
        VolSpec::Ewma { lambda } => {
            let om = 1.0 - lambda;
            if need_deriv {
                dh_cur.fill(0.0);
            }
            for t in 0..n {
                let ht = if t == 0 {
                    backcast
                } else {
                    let e = resid[t - 1];
                    if need_deriv {
                        let c = -2.0 * om * e;
                        for (m, dh_m) in dh_cur[..k_mean].iter_mut().enumerate() {
                            *dh_m = lambda * (*dh_m) + c * data.x_val(t - 1, m);
                        }
                    }
                    om * e * e + lambda * h[t - 1]
                };
                if !ht.is_finite() || ht <= eps_floor {
                    return None;
                }
                h[t] = ht;
                if need_deriv {
                    let obs = dist.eval_obs_full(resid[t], ht)?;
                    ll_sum += obs.ll;
                    if let Some(fo) = full_out.as_deref_mut() {
                        fo.ll_vec.push(obs.ll);
                    }
                    fill_score_t(data, t, &obs, obs.g_lnh / ht, dh_cur, score_t);
                    record_obs_score(score_t, &mut grad_out, &mut meat_out);
                } else {
                    let lp = dist.eval_obs_value(resid[t], ht)?;
                    ll_sum += lp;
                    if let Some(fo) = full_out.as_deref_mut() {
                        fo.ll_vec.push(lp);
                    }
                }
            }
        }
        VolSpec::Figarch { .. } => return None,
    }

    if let Some(m) = meat_out {
        for i in 0..n_params {
            for j in (i + 1)..n_params {
                m[(j, i)] = m[(i, j)];
            }
        }
    }
    if let Some(g) = grad_out.as_deref()
        && !g.iter().all(|v| v.is_finite())
    {
        return None;
    }
    if !ll_sum.is_finite() {
        return None;
    }
    if let Some(fo) = full_out {
        fo.resid.clone_from(&scratch.resid);
        fo.h.clone_from(&scratch.h);
    }
    Some(-ll_sum)
}

/// Zero-allocation hoisted-distribution evaluator for `VolSpec::Figarch`.
fn eval_figarch_value(
    data: &GarchData<'_>,
    params: &[f64],
    scratch: &mut GarchScratch,
    mut full_out: Option<&mut GarchFullOut>,
) -> Option<f64> {
    let VolSpec::Figarch { p, d_trunc, q } = data.config.vol else {
        return None;
    };
    if !params.iter().all(|v| v.is_finite()) {
        return None;
    }
    let n = data.y.len();
    let k_mean = data.k_mean;
    let n_mv = k_mean + data.n_vol;
    let mean_p = &params[..k_mean];
    let vol_p = &params[k_mean..n_mv];
    let dist_p = &params[n_mv..];
    let dist = PreparedDist::new(data.config.dist, dist_p, false)?;

    let mut idx = 0usize;
    let omega = vol_p[idx];
    idx += 1;
    let phi = if p == 1 {
        let v = vol_p[idx];
        idx += 1;
        v
    } else {
        0.0
    };
    let d = vol_p[idx];
    idx += 1;
    let beta = if q == 1 { vol_p[idx] } else { 0.0 };
    if omega <= 0.0 || beta >= 0.999 {
        return None;
    }
    let lam = figarch_weights(phi, d, beta, d_trunc)?;
    let base = omega / (1.0 - beta);
    let backcast = data.backcast;
    let eps_floor = 1e-12 * backcast.max(1e-8);

    fill_residuals(data, mean_p, &mut scratch.resid);
    for (e2_slot, &e) in scratch.aux.iter_mut().zip(scratch.resid.iter()) {
        *e2_slot = e * e;
    }
    if let Some(fo) = full_out.as_deref_mut() {
        fo.ll_vec.clear();
        fo.ll_vec.reserve(n);
    }

    let mut ll_sum = 0.0_f64;
    for t in 0..n {
        let mut ht = base;
        for (k_idx, &lk) in lam.iter().enumerate() {
            let lag = k_idx + 1;
            let e2_lag = if t >= lag {
                scratch.aux[t - lag]
            } else {
                backcast
            };
            ht += lk * e2_lag;
        }
        if !ht.is_finite() || ht <= eps_floor {
            return None;
        }
        scratch.h[t] = ht;
        let lp = dist.eval_obs_value(scratch.resid[t], ht)?;
        ll_sum += lp;
        if let Some(fo) = full_out.as_deref_mut() {
            fo.ll_vec.push(lp);
        }
    }
    if !ll_sum.is_finite() {
        return None;
    }
    if let Some(fo) = full_out {
        fo.resid.clone_from(&scratch.resid);
        fo.h.clone_from(&scratch.h);
    }
    Some(-ll_sum)
}

/// Dispatch NLL value evaluation, routing GARCH(1,1) Normal/Student-t to register-only kernels.
fn eval_nll_value(data: &GarchData<'_>, params: &[f64], scratch: &mut GarchScratch) -> Option<f64> {
    if data.is_simple_garch11() {
        return match (data.config.dist, data.is_pure_const) {
            (InnovationDist::StudentT, true) => {
                garch11_simple_student_t_val::<true>(data.y, params, data.backcast)
            }
            (InnovationDist::StudentT, false) => {
                garch11_simple_student_t_val::<false>(data.y, params, data.backcast)
            }
            (InnovationDist::Normal, true) => {
                garch11_simple_normal_val::<true>(data.y, params, data.backcast)
            }
            (InnovationDist::Normal, false) => {
                garch11_simple_normal_val::<false>(data.y, params, data.backcast)
            }
            _ => None,
        };
    }
    eval_garch_analytic(data, params, scratch, None, None, None)
}

/// Dispatch fused NLL value + exact analytic gradient evaluation.
fn eval_nll_and_grad(
    data: &GarchData<'_>,
    params: &[f64],
    scratch: &mut GarchScratch,
    grad: &mut [f64],
) -> Option<f64> {
    if data.is_simple_garch11() {
        return match (data.config.dist, data.is_pure_const) {
            (InnovationDist::StudentT, true) => {
                garch11_simple_student_t_grad::<true, true>(data.y, params, data.backcast, grad)
            }
            (InnovationDist::StudentT, false) => {
                garch11_simple_student_t_grad::<true, false>(data.y, params, data.backcast, grad)
            }
            (InnovationDist::Normal, true) => {
                garch11_simple_normal_grad::<true, true>(data.y, params, data.backcast, grad)
            }
            (InnovationDist::Normal, false) => {
                garch11_simple_normal_grad::<true, false>(data.y, params, data.backcast, grad)
            }
            _ => None,
        };
    }
    eval_garch_analytic(data, params, scratch, Some(grad), None, None)
}

/// Dispatch exact analytic gradient-only evaluation (used for Hessian finite differences,
/// skipping `ln(h_t)` and `lgamma` on GARCH(1,1) hot kernels).
fn eval_nll_grad_only(
    data: &GarchData<'_>,
    params: &[f64],
    scratch: &mut GarchScratch,
    grad: &mut [f64],
) -> Option<()> {
    if data.is_simple_garch11() {
        return match (data.config.dist, data.is_pure_const) {
            (InnovationDist::StudentT, true) => {
                garch11_simple_student_t_grad::<false, true>(data.y, params, data.backcast, grad)
                    .map(|_| ())
            }
            (InnovationDist::StudentT, false) => {
                garch11_simple_student_t_grad::<false, false>(data.y, params, data.backcast, grad)
                    .map(|_| ())
            }
            (InnovationDist::Normal, true) => {
                garch11_simple_normal_grad::<false, true>(data.y, params, data.backcast, grad)
                    .map(|_| ())
            }
            (InnovationDist::Normal, false) => {
                garch11_simple_normal_grad::<false, false>(data.y, params, data.backcast, grad)
                    .map(|_| ())
            }
            _ => None,
        };
    }
    eval_garch_analytic(data, params, scratch, Some(grad), None, None).map(|_| ())
}

/// Map slot `r` of the GJR-GARCH persistence simplex to `(s_r, dL/ds_r)` without heap allocations.
#[inline]
fn gjr_simplex_pair(r: usize, p: usize, o: usize, v: &[f64], gv: &[f64]) -> (f64, f64) {
    let m = p.min(o);
    if r < m {
        (0.5 * v[r], 2.0 * gv[r] - 2.0 * gv[p + r])
    } else if r < p {
        (v[r], gv[r])
    } else if r < p + m {
        let k = r - p;
        (0.5 * (v[k] + v[p + k]), 2.0 * gv[p + k])
    } else if r < p + o {
        (0.5 * v[r], 2.0 * gv[r])
    } else {
        (v[r], gv[r])
    }
}

/// Smooth, well-conditioned reparameterization for analytic GARCH optimization:
/// - `omega = exp(u_omega)` for positive-intercept volatility processes
/// - Log-sum-exp softmax simplex mapping onto $\sum \alpha_i + \frac{1}{2}\sum \gamma_k + \sum \beta_j < 0.9999$
///   for `Arch`, `Garch`, and `GjrGarch`
/// - `nu = 2 + exp(u_nu)` for `StudentT` / `HansenSkewT` and `beta = exp(u_beta)` for `Ged`
#[derive(Debug, Clone, Copy)]
struct GarchParamMap {
    k_mean: usize,
    vol: VolSpec,
    n_vol: usize,
    dist: InnovationDist,
}

impl GarchParamMap {
    fn softmax_forward(u_slice: &[f64], out: &mut [f64]) {
        let max_u = u_slice.iter().copied().fold(0.0_f64, f64::max);
        let mut sum_exp = (-max_u).exp();
        for &ui in u_slice {
            sum_exp += (ui - max_u).exp();
        }
        let scale = GARCH_PERSISTENCE_CAP / sum_exp;
        for (dst, &ui) in out.iter_mut().zip(u_slice.iter()) {
            *dst = (ui - max_u).exp() * scale;
        }
    }

    fn softmax_inverse(s_slice: &[f64], out: &mut [f64]) {
        let sum_s: f64 = s_slice.iter().sum();
        let rem = (GARCH_PERSISTENCE_CAP - sum_s).max(1e-6);
        for (dst, &si) in out.iter_mut().zip(s_slice.iter()) {
            *dst = (si.max(1e-8) / rem).ln().clamp(-17.0, 17.0);
        }
    }

    fn to_nat(self, u: &[f64], nat: &mut [f64]) {
        let km = self.k_mean;
        let nv = self.n_vol;
        nat[..km].copy_from_slice(&u[..km]);

        match self.vol {
            VolSpec::Arch { q } => {
                nat[km] = u[km].exp();
                Self::softmax_forward(&u[(km + 1)..(km + 1 + q)], &mut nat[(km + 1)..(km + 1 + q)]);
            }
            VolSpec::Garch { p, q } => {
                nat[km] = u[km].exp();
                let k_sim = p + q;
                Self::softmax_forward(
                    &u[(km + 1)..(km + 1 + k_sim)],
                    &mut nat[(km + 1)..(km + 1 + k_sim)],
                );
            }
            VolSpec::GjrGarch { p, o, q } => {
                nat[km] = u[km].exp();
                let k_sim = p + o + q;
                let u_sim = &u[(km + 1)..(km + 1 + k_sim)];
                let v_out = &mut nat[(km + 1)..(km + 1 + k_sim)];
                Self::softmax_forward(u_sim, v_out);
                // Convert simplex slots in place to (alphas, gammas, betas):
                // k < m: alpha[k] = 2*s[k], gamma[k] = 2*(s[p+k] - s[k]); m <= k < o: gamma[k] = 2*s[p+k].
                let m = p.min(o);
                for k in 0..m {
                    let s_pos = v_out[k];
                    let s_neg = v_out[p + k];
                    v_out[k] = 2.0 * s_pos;
                    v_out[p + k] = 2.0 * (s_neg - s_pos);
                }
                for slot in v_out.iter_mut().take(p + o).skip(p + m) {
                    *slot *= 2.0;
                }
            }
            VolSpec::Tarch { .. } | VolSpec::Aparch { .. } => {
                nat[km] = u[km].exp();
                nat[(km + 1)..(km + nv)].copy_from_slice(&u[(km + 1)..(km + nv)]);
            }
            VolSpec::Egarch { .. } | VolSpec::Figarch { .. } => {
                nat[km..(km + nv)].copy_from_slice(&u[km..(km + nv)]);
            }
            VolSpec::Ewma { .. } => {}
        }

        let d_off = km + nv;
        match self.dist {
            InnovationDist::Normal => {}
            InnovationDist::StudentT => {
                nat[d_off] = 2.0 + u[d_off].exp();
            }
            InnovationDist::HansenSkewT => {
                nat[d_off] = 2.0 + u[d_off].exp();
                nat[d_off + 1] = u[d_off + 1];
            }
            InnovationDist::Ged => {
                nat[d_off] = u[d_off].exp();
            }
        }
    }

    fn to_opt(self, nat: &[f64]) -> Vec<f64> {
        let km = self.k_mean;
        let nv = self.n_vol;
        let mut u = nat.to_vec();

        match self.vol {
            VolSpec::Arch { q } => {
                u[km] = nat[km].max(1e-7).ln();
                Self::softmax_inverse(&nat[(km + 1)..(km + 1 + q)], &mut u[(km + 1)..(km + 1 + q)]);
            }
            VolSpec::Garch { p, q } => {
                u[km] = nat[km].max(1e-7).ln();
                let k_sim = p + q;
                Self::softmax_inverse(
                    &nat[(km + 1)..(km + 1 + k_sim)],
                    &mut u[(km + 1)..(km + 1 + k_sim)],
                );
            }
            VolSpec::GjrGarch { p, o, q } => {
                u[km] = nat[km].max(1e-7).ln();
                let k_sim = p + o + q;
                let v = &nat[(km + 1)..(km + 1 + k_sim)];
                let m = p.min(o);
                let mut s_vec = vec![0.0_f64; k_sim];
                for (r, slot) in s_vec.iter_mut().enumerate() {
                    *slot = if r < m {
                        0.5 * v[r]
                    } else if r < p {
                        v[r]
                    } else if r < p + m {
                        let k = r - p;
                        0.5 * (v[k] + v[p + k])
                    } else if r < p + o {
                        0.5 * v[r]
                    } else {
                        v[r]
                    };
                }
                Self::softmax_inverse(&s_vec, &mut u[(km + 1)..(km + 1 + k_sim)]);
            }
            VolSpec::Tarch { .. } | VolSpec::Aparch { .. } => {
                u[km] = nat[km].max(1e-7).ln();
            }
            VolSpec::Egarch { .. } | VolSpec::Figarch { .. } | VolSpec::Ewma { .. } => {}
        }

        let d_off = km + nv;
        match self.dist {
            InnovationDist::Normal => {}
            InnovationDist::StudentT => {
                u[d_off] = (nat[d_off] - 2.0).clamp(0.05, 498.0).ln();
            }
            InnovationDist::HansenSkewT => {
                u[d_off] = (nat[d_off] - 2.0).clamp(0.05, 298.0).ln();
                u[d_off + 1] = nat[d_off + 1].clamp(-0.98, 0.98);
            }
            InnovationDist::Ged => {
                u[d_off] = nat[d_off].clamp(0.30, 10.0).ln();
            }
        }
        u
    }

    fn opt_bounds(&self) -> BoxBounds {
        let mut bounds: BoxBounds = Vec::with_capacity(self.k_mean + self.n_vol + 2);
        for _ in 0..self.k_mean {
            bounds.push((None, None));
        }
        let ln_om_lo = 1e-7_f64.ln();
        let ln_om_hi = 100.0_f64.ln();
        match self.vol {
            VolSpec::Arch { q } => {
                bounds.push((Some(ln_om_lo), Some(ln_om_hi)));
                for _ in 0..q {
                    bounds.push((Some(-18.0), Some(18.0)));
                }
            }
            VolSpec::Garch { p, q } => {
                bounds.push((Some(ln_om_lo), Some(ln_om_hi)));
                for _ in 0..(p + q) {
                    bounds.push((Some(-18.0), Some(18.0)));
                }
            }
            VolSpec::GjrGarch { p, o, q } => {
                bounds.push((Some(ln_om_lo), Some(ln_om_hi)));
                for _ in 0..(p + o + q) {
                    bounds.push((Some(-18.0), Some(18.0)));
                }
            }
            VolSpec::Tarch { p, o, q } => {
                bounds.push((Some(ln_om_lo), Some(ln_om_hi)));
                for _ in 0..p {
                    bounds.push((Some(1e-6), Some(0.999)));
                }
                for _ in 0..o {
                    bounds.push((Some(-0.5), Some(0.999)));
                }
                for _ in 0..q {
                    bounds.push((Some(1e-6), Some(0.999)));
                }
            }
            VolSpec::Egarch { p, o, q } => {
                bounds.push((Some(-20.0), Some(20.0)));
                for _ in 0..p {
                    bounds.push((Some(-5.0), Some(5.0)));
                }
                for _ in 0..o {
                    bounds.push((Some(-5.0), Some(5.0)));
                }
                for _ in 0..q {
                    bounds.push((Some(-0.998), Some(0.998)));
                }
            }
            VolSpec::Aparch { p, o, q } => {
                bounds.push((Some(ln_om_lo), Some(ln_om_hi)));
                for _ in 0..p {
                    bounds.push((Some(1e-6), Some(0.999)));
                }
                for _ in 0..o {
                    bounds.push((Some(-0.99), Some(0.99)));
                }
                for _ in 0..q {
                    bounds.push((Some(1e-6), Some(0.999)));
                }
                bounds.push((Some(0.25), Some(3.9)));
            }
            VolSpec::Figarch { p, q, .. } => {
                bounds.push((Some(1e-6), Some(100.0)));
                if p == 1 {
                    bounds.push((Some(0.0), Some(0.95)));
                }
                bounds.push((Some(0.01), Some(0.99)));
                if q == 1 {
                    bounds.push((Some(0.0), Some(0.98)));
                }
            }
            VolSpec::Ewma { .. } => {}
        }

        match self.dist {
            InnovationDist::Normal => {}
            InnovationDist::StudentT => {
                bounds.push((Some(0.05_f64.ln()), Some(498.0_f64.ln())));
            }
            InnovationDist::HansenSkewT => {
                bounds.push((Some(0.05_f64.ln()), Some(298.0_f64.ln())));
                bounds.push((Some(-0.98), Some(0.98)));
            }
            InnovationDist::Ged => {
                bounds.push((Some(0.30_f64.ln()), Some(10.0_f64.ln())));
            }
        }
        bounds
    }

    fn chain_grad(&self, nat: &[f64], g_nat: &[f64], g_u: &mut [f64]) {
        let km = self.k_mean;
        let nv = self.n_vol;
        g_u[..km].copy_from_slice(&g_nat[..km]);
        let inv_cap = 1.0 / GARCH_PERSISTENCE_CAP;

        match self.vol {
            VolSpec::Arch { q } => {
                g_u[km] = nat[km] * g_nat[km];
                let th = &nat[(km + 1)..(km + 1 + q)];
                let gt = &g_nat[(km + 1)..(km + 1 + q)];
                let s_dot: f64 = th.iter().zip(gt.iter()).map(|(&a, &b)| a * b).sum();
                let shift = s_dot * inv_cap;
                for ((dst, &t_i), &g_i) in g_u[(km + 1)..(km + 1 + q)]
                    .iter_mut()
                    .zip(th.iter())
                    .zip(gt.iter())
                {
                    *dst = t_i * (g_i - shift);
                }
            }
            VolSpec::Garch { p, q } => {
                g_u[km] = nat[km] * g_nat[km];
                let k_sim = p + q;
                let th = &nat[(km + 1)..(km + 1 + k_sim)];
                let gt = &g_nat[(km + 1)..(km + 1 + k_sim)];
                let s_dot: f64 = th.iter().zip(gt.iter()).map(|(&a, &b)| a * b).sum();
                let shift = s_dot * inv_cap;
                for ((dst, &t_i), &g_i) in g_u[(km + 1)..(km + 1 + k_sim)]
                    .iter_mut()
                    .zip(th.iter())
                    .zip(gt.iter())
                {
                    *dst = t_i * (g_i - shift);
                }
            }
            VolSpec::GjrGarch { p, o, q } => {
                g_u[km] = nat[km] * g_nat[km];
                let k_sim = p + o + q;
                let v = &nat[(km + 1)..(km + 1 + k_sim)];
                let gv = &g_nat[(km + 1)..(km + 1 + k_sim)];
                let mut s_dot = 0.0_f64;
                for r in 0..k_sim {
                    let (sr, gsr) = gjr_simplex_pair(r, p, o, v, gv);
                    s_dot += sr * gsr;
                }
                let shift = s_dot * inv_cap;
                for (r, dst) in g_u[(km + 1)..(km + 1 + k_sim)].iter_mut().enumerate() {
                    let (sr, gsr) = gjr_simplex_pair(r, p, o, v, gv);
                    *dst = sr * (gsr - shift);
                }
            }
            VolSpec::Tarch { .. } | VolSpec::Aparch { .. } => {
                g_u[km] = nat[km] * g_nat[km];
                g_u[(km + 1)..(km + nv)].copy_from_slice(&g_nat[(km + 1)..(km + nv)]);
            }
            VolSpec::Egarch { .. } | VolSpec::Figarch { .. } => {
                g_u[km..(km + nv)].copy_from_slice(&g_nat[km..(km + nv)]);
            }
            VolSpec::Ewma { .. } => {}
        }

        let d_off = km + nv;
        match self.dist {
            InnovationDist::Normal => {}
            InnovationDist::StudentT => {
                g_u[d_off] = (nat[d_off] - 2.0) * g_nat[d_off];
            }
            InnovationDist::HansenSkewT => {
                g_u[d_off] = (nat[d_off] - 2.0) * g_nat[d_off];
                g_u[d_off + 1] = g_nat[d_off + 1];
            }
            InnovationDist::Ged => {
                g_u[d_off] = nat[d_off] * g_nat[d_off];
            }
        }
    }
}

/// Estimate excess-kurtosis-based Student-$t$ degrees-of-freedom starting value from initial
/// scaled residuals `e_t = y_t - mu_t` (or directly from `(y, mu)` when `is_pure_const`).
fn init_nu_from_moments(m2: f64, m4: f64) -> f64 {
    if m2 > 1e-12 && m4.is_finite() {
        let excess_kurt = m4 / (m2 * m2) - 3.0;
        if excess_kurt > 0.3 && excess_kurt.is_finite() {
            return (4.0 + 6.0 / excess_kurt).clamp(3.5, 25.0);
        }
    }
    8.0
}

/// Build natural scaled initial parameters and box bounds for unit-variance rescaled data.
fn init_scaled_garch_params(
    m_init: &[f64],
    var_ols: f64,
    nu_init: f64,
    config: &GarchConfig,
) -> (Vec<f64>, BoxBounds) {
    let mut x0 = Vec::new();
    let mut bounds: BoxBounds = Vec::new();
    let v_target = var_ols.clamp(0.05, 20.0);

    for &v in m_init {
        x0.push(v);
        bounds.push((None, None));
    }

    match config.vol {
        VolSpec::Arch { q } => {
            x0.push((0.8 * v_target).clamp(1e-5, 50.0));
            bounds.push((Some(1e-6), Some(100.0)));
            let a0 = 0.2 / (q as f64);
            for _ in 0..q {
                x0.push(a0);
                bounds.push((Some(1e-6), Some(0.999)));
            }
        }
        VolSpec::Garch { p, q } => {
            let a_tot = 0.08;
            let b_tot = if q > 0 { 0.87 } else { 0.0 };
            x0.push(((1.0 - a_tot - b_tot) * v_target).clamp(1e-5, 50.0));
            bounds.push((Some(1e-6), Some(100.0)));
            let a0 = a_tot / (p as f64);
            let b0 = if q > 0 { b_tot / (q as f64) } else { 0.0 };
            for _ in 0..p {
                x0.push(a0);
                bounds.push((Some(1e-6), Some(0.999)));
            }
            for _ in 0..q {
                x0.push(b0);
                bounds.push((Some(1e-6), Some(0.999)));
            }
        }
        VolSpec::GjrGarch { p, o, q } => {
            x0.push((0.08 * v_target).clamp(1e-5, 50.0));
            bounds.push((Some(1e-6), Some(100.0)));
            for _ in 0..p {
                x0.push(0.05 / (p as f64));
                bounds.push((Some(1e-6), Some(0.999)));
            }
            for _ in 0..o {
                x0.push(0.06 / (o as f64));
                bounds.push((Some(-0.5), Some(0.999)));
            }
            for _ in 0..q {
                x0.push(0.84 / (q as f64));
                bounds.push((Some(1e-6), Some(0.999)));
            }
        }
        VolSpec::Tarch { p, o, q } => {
            x0.push((0.05 * v_target.sqrt()).clamp(1e-5, 50.0));
            bounds.push((Some(1e-6), Some(100.0)));
            for _ in 0..p {
                x0.push(0.05 / (p as f64));
                bounds.push((Some(1e-6), Some(0.999)));
            }
            for _ in 0..o {
                x0.push(0.06 / (o as f64));
                bounds.push((Some(-0.5), Some(0.999)));
            }
            for _ in 0..q {
                x0.push(0.84 / (q as f64));
                bounds.push((Some(1e-6), Some(0.999)));
            }
        }
        VolSpec::Egarch { p, o, q } => {
            x0.push(0.1 * v_target.ln());
            bounds.push((Some(-20.0), Some(20.0)));
            for _ in 0..p {
                x0.push(0.15 / (p as f64));
                bounds.push((Some(-5.0), Some(5.0)));
            }
            for _ in 0..o {
                x0.push(-0.05 / (o as f64));
                bounds.push((Some(-5.0), Some(5.0)));
            }
            for _ in 0..q {
                x0.push(0.90 / (q as f64));
                bounds.push((Some(-0.998), Some(0.998)));
            }
        }
        VolSpec::Aparch { p, o, q } => {
            x0.push((0.05 * v_target).clamp(1e-5, 50.0));
            bounds.push((Some(1e-6), Some(100.0)));
            for _ in 0..p {
                x0.push(0.08 / (p as f64));
                bounds.push((Some(1e-6), Some(0.999)));
            }
            for _ in 0..o {
                x0.push(0.15);
                bounds.push((Some(-0.99), Some(0.99)));
            }
            for _ in 0..q {
                x0.push(0.85 / (q as f64));
                bounds.push((Some(1e-6), Some(0.999)));
            }
            x0.push(2.0); // delta
            bounds.push((Some(0.25), Some(3.9)));
        }
        VolSpec::Figarch { p, q, .. } => {
            x0.push((0.05 * v_target).clamp(1e-5, 50.0));
            bounds.push((Some(1e-6), Some(100.0)));
            if p == 1 {
                x0.push(0.2);
                bounds.push((Some(0.0), Some(0.95)));
            }
            x0.push(0.4); // d
            bounds.push((Some(0.01), Some(0.99)));
            if q == 1 {
                x0.push(if p == 1 { 0.45 } else { 0.25 });
                bounds.push((Some(0.0), Some(0.98)));
            }
        }
        VolSpec::Ewma { .. } => {}
    }

    match config.dist {
        InnovationDist::Normal => {}
        InnovationDist::StudentT => {
            x0.push(nu_init);
            bounds.push((Some(2.05), Some(500.0)));
        }
        InnovationDist::HansenSkewT => {
            x0.push(nu_init);
            bounds.push((Some(2.05), Some(300.0)));
            x0.push(0.0);
            bounds.push((Some(-0.98), Some(0.98)));
        }
        InnovationDist::Ged => {
            x0.push(1.5);
            bounds.push((Some(0.30), Some(10.0)));
        }
    }

    (x0, bounds)
}

/// Compute observed negative Hessian $A = \nabla^2 (-\mathcal{L})$ in scaled natural coordinates
/// via central differences of the exact analytic gradient (with automatic one-sided boundary
/// fallback), requiring only $2k$ gradient passes instead of $O(k^2)$ scalar evaluations.
fn analytic_hessian_from_grad(
    data: &GarchData<'_>,
    params: &[f64],
    g0: &[f64],
    scratch: &mut GarchScratch,
) -> Option<Mat<f64>> {
    let k = data.n_params;
    let mut h_mat = Mat::<f64>::zeros(k, k);
    let mut work = params.to_vec();
    let mut g_plus = vec![0.0_f64; k];
    let mut g_minus = vec![0.0_f64; k];
    let step_base = f64::EPSILON.cbrt();

    for (j, &pj) in params.iter().enumerate() {
        let mut h_step = step_base * pj.abs().max(1e-4);
        let mut ok_col = false;
        for _ in 0..2 {
            work[j] = pj + h_step;
            let has_p = eval_nll_grad_only(data, &work, scratch, &mut g_plus).is_some();
            work[j] = pj - h_step;
            let has_m = eval_nll_grad_only(data, &work, scratch, &mut g_minus).is_some();
            work[j] = pj;

            if has_p && has_m {
                let inv_2h = 0.5 / h_step;
                for (i, (&gp, &gm)) in g_plus.iter().zip(g_minus.iter()).enumerate() {
                    h_mat[(i, j)] = (gp - gm) * inv_2h;
                }
                ok_col = true;
                break;
            } else if has_p {
                let inv_h = 1.0 / h_step;
                for (i, (&gp, &g_ref)) in g_plus.iter().zip(g0.iter()).enumerate() {
                    h_mat[(i, j)] = (gp - g_ref) * inv_h;
                }
                ok_col = true;
                break;
            } else if has_m {
                let inv_h = 1.0 / h_step;
                for (i, (&g_ref, &gm)) in g0.iter().zip(g_minus.iter()).enumerate() {
                    h_mat[(i, j)] = (g_ref - gm) * inv_h;
                }
                ok_col = true;
                break;
            }
            h_step *= 0.1;
        }
        if !ok_col {
            return None;
        }
    }

    symmetrize(&mut h_mat).ok()?;
    for i in 0..k {
        for j in 0..k {
            if !h_mat[(i, j)].is_finite() {
                return None;
            }
        }
    }
    Some(h_mat)
}

/// Unscale parameters fitted on `y / scale` (and equilibrated exog) back to the original data scale,
/// returning `(params_nat, jacobian)` where `jacobian[i, j] = d(params_nat[i]) / d(scaled_params[j])`.
fn unscale_garch_params_and_jacobian(
    scaled_params: &[f64],
    k_mean: usize,
    mean_spec: &MeanSpec,
    vol_spec: VolSpec,
    scale: f64,
    exog_scales: &[f64],
) -> (Vec<f64>, Mat<f64>) {
    let n_params = scaled_params.len();
    let mut out = scaled_params.to_vec();
    let mut jac = Mat::<f64>::identity(n_params, n_params);

    let exog_start = match mean_spec {
        MeanSpec::Zero => 0,
        MeanSpec::Constant => 1,
        MeanSpec::Arx { lags } => 1 + *lags,
        MeanSpec::Harx { lags } => 1 + lags.len(),
    };
    if !matches!(mean_spec, MeanSpec::Zero) && k_mean > 0 {
        out[0] *= scale;
        jac[(0, 0)] = scale;
    }
    for (ej, &sx) in exog_scales.iter().enumerate() {
        let col = exog_start + ej;
        if col < k_mean {
            let ratio = scale / sx;
            out[col] *= ratio;
            jac[(col, col)] = ratio;
        }
    }

    // Volatility intercept `omega` rescales with `scale`; persistence coefficients are scale-invariant.
    match vol_spec {
        VolSpec::Arch { .. }
        | VolSpec::Garch { .. }
        | VolSpec::GjrGarch { .. }
        | VolSpec::Figarch { .. } => {
            let s2 = scale * scale;
            out[k_mean] *= s2;
            jac[(k_mean, k_mean)] = s2;
        }
        VolSpec::Tarch { .. } => {
            out[k_mean] *= scale;
            jac[(k_mean, k_mean)] = scale;
        }
        VolSpec::Egarch { p, o, q } => {
            let beta_start = k_mean + 1 + p + o;
            let beta_sum: f64 = out[beta_start..(beta_start + q)].iter().sum();
            let two_ln_s = 2.0 * scale.ln();
            out[k_mean] += (1.0 - beta_sum) * two_ln_s;
            for j in 0..q {
                jac[(k_mean, beta_start + j)] = -two_ln_s;
            }
        }
        VolSpec::Aparch { p, o, q } => {
            let delta_idx = k_mean + 1 + p + o + q;
            let delta = out[delta_idx];
            let s_pow = scale.powf(delta);
            out[k_mean] *= s_pow;
            jac[(k_mean, k_mean)] = s_pow;
            jac[(k_mean, delta_idx)] = out[k_mean] * scale.ln();
        }
        VolSpec::Ewma { .. } => {}
    }

    (out, jac)
}

/// Univariate GARCH-family volatility estimator with Bollerslev–Wooldridge QML inference.
#[derive(Debug, Clone, Copy, Default)]
pub struct GarchModel;

impl GarchModel {
    /// Fit a GARCH-family model on `y` according to `config`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `y` is too short, non-finite, constant, or `config` is invalid.
    pub fn fit(y: &[f64], config: &GarchConfig) -> SoResult<GarchFit> {
        Self::fit_with_exog(y, None, config)
    }

    /// Fit a GARCH-family model on `y` with optional exogenous mean covariates `exog` (`T x k`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, shape mismatches, or numerical failure.
    pub fn fit_with_exog(
        y: &[f64],
        exog: Option<MatRef<'_, f64>>,
        config: &GarchConfig,
    ) -> SoResult<GarchFit> {
        validate_series("GarchModel::fit y", y, 12)?;
        let vol_names = vol_param_names(config.vol)?;

        let is_pure_zero = exog.is_none() && matches!(config.mean, MeanSpec::Zero);
        let is_pure_const = exog.is_none() && matches!(config.mean, MeanSpec::Constant);

        let (y_eff_owned, x_mean_opt, mean_names) = if is_pure_zero {
            (None, None, Vec::new())
        } else if is_pure_const {
            (None, None, vec!["mu".to_owned()])
        } else {
            let (ye, xm, mn) = build_mean_design(y, exog, &config.mean)?;
            (Some(ye), Some(xm), mn)
        };
        let y_eff: &[f64] = y_eff_owned.as_deref().unwrap_or(y);
        let n_eff = y_eff.len();
        let k_mean = mean_names.len();
        let n_vol = vol_names.len();
        let n_dist = config.dist.n_shape_params();

        let mut dist_names = Vec::with_capacity(n_dist);
        match config.dist {
            InnovationDist::Normal => {}
            InnovationDist::StudentT => dist_names.push("nu".to_owned()),
            InnovationDist::HansenSkewT => {
                dist_names.push("nu".to_owned());
                dist_names.push("lambda".to_owned());
            }
            InnovationDist::Ged => dist_names.push("beta_ged".to_owned()),
        }

        let mut param_names = Vec::with_capacity(k_mean + n_vol + n_dist);
        param_names.extend(mean_names);
        param_names.extend(vol_names);
        param_names.extend(dist_names);
        let n_params = param_names.len();

        let raw_sd = variance_slice(y_eff, 1).sqrt();
        let raw_max_abs = inf_norm(y_eff);
        if !raw_sd.is_finite() || raw_sd <= 0.0 || raw_sd <= 64.0 * f64::EPSILON * raw_max_abs {
            return Err(SoError::InvalidInput(
                "GarchModel::fit requires non-constant series with positive variance".to_owned(),
            ));
        }

        // Exact power-of-two rescaling of y (and lagged y / exogenous columns of x_mean) for
        // scale-equivariant optimization, score evaluation, and Bollerslev-Wooldridge QML inference.
        let scale = exact_pow2_scale(raw_sd);
        let inv_scale = 1.0 / scale;
        let y_scaled: Vec<f64> = y_eff.iter().map(|&v| v * inv_scale).collect();
        let inv_n = 1.0 / (n_eff as f64);

        let (exog_scales, x_rm, m_init, backcast_s, var_ols, nu_init) = if is_pure_zero {
            let backcast_s = ewma_backcast_shifted(&y_scaled, 0.0);
            let mut m2 = 0.0_f64;
            let mut m4 = 0.0_f64;
            for &v in &y_scaled {
                let v2 = v * v;
                m2 += v2;
                m4 += v2 * v2;
            }
            m2 *= inv_n;
            m4 *= inv_n;
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                backcast_s,
                m2,
                init_nu_from_moments(m2, m4),
            )
        } else if is_pure_const {
            let mu_ols = mean_slice(&y_scaled);
            let backcast_s = ewma_backcast_shifted(&y_scaled, mu_ols);
            let mut m2 = 0.0_f64;
            let mut m4 = 0.0_f64;
            for &v in &y_scaled {
                let e = v - mu_ols;
                let e2 = e * e;
                m2 += e2;
                m4 += e2 * e2;
            }
            m2 *= inv_n;
            m4 *= inv_n;
            (
                Vec::new(),
                Vec::new(),
                vec![mu_ols],
                backcast_s,
                m2,
                init_nu_from_moments(m2, m4),
            )
        } else {
            let x_mean = x_mean_opt.unwrap_or_else(|| Mat::<f64>::zeros(n_eff, 0));
            let exog_start = match &config.mean {
                MeanSpec::Zero => 0,
                MeanSpec::Constant => 1,
                MeanSpec::Arx { lags } => 1 + *lags,
                MeanSpec::Harx { lags } => 1 + lags.len(),
            };
            let n_exog = k_mean.saturating_sub(exog_start);
            let mut exog_scales = Vec::with_capacity(n_exog);
            let inv_sqrt_n = 1.0 / (n_eff as f64).sqrt();
            for ej in 0..n_exog {
                let col = x_mean
                    .as_ref()
                    .col(exog_start + ej)
                    .map_err(so_linalg::map_error)?;
                exog_scales.push(exact_pow2_scale(frobenius_norm(col)? * inv_sqrt_n));
            }
            let x_scaled = Mat::from_fn(n_eff, k_mean, |r, c| {
                if c >= exog_start {
                    x_mean[(r, c)] / exog_scales[c - exog_start]
                } else if c >= 1 {
                    x_mean[(r, c)] * inv_scale
                } else {
                    x_mean[(r, c)]
                }
            });
            let mut x_rm = Vec::with_capacity(n_eff * k_mean);
            for r in 0..n_eff {
                for c in 0..k_mean {
                    x_rm.push(x_scaled[(r, c)]);
                }
            }
            let m_init = if k_mean > 0 {
                match OlsModel::fit(x_scaled.as_ref(), &y_scaled, None) {
                    Ok(fit) => fit.coefficients,
                    Err(_) => {
                        let mut v = vec![0.0; k_mean];
                        v[0] = mean_slice(&y_scaled);
                        v
                    }
                }
            } else {
                Vec::new()
            };
            let mut resid_ols = vec![0.0_f64; n_eff];
            let mut m2 = 0.0_f64;
            let mut m4 = 0.0_f64;
            for (t, (slot, &yt)) in resid_ols.iter_mut().zip(y_scaled.iter()).enumerate() {
                let mut mu_t = 0.0_f64;
                if k_mean > 0 {
                    let row = &x_rm[t * k_mean..(t + 1) * k_mean];
                    for (&x_tm, &pm) in row.iter().zip(m_init.iter()) {
                        mu_t += x_tm * pm;
                    }
                }
                let e = yt - mu_t;
                *slot = e;
                let e2 = e * e;
                m2 += e2;
                m4 += e2 * e2;
            }
            m2 *= inv_n;
            m4 *= inv_n;
            let backcast_s = ewma_backcast(&resid_ols);
            (
                exog_scales,
                x_rm,
                m_init,
                backcast_s,
                m2,
                init_nu_from_moments(m2, m4),
            )
        };

        let data = GarchData {
            y: &y_scaled,
            x_rm: &x_rm,
            k_mean,
            is_pure_const,
            config,
            n_vol,
            n_params,
            backcast: backcast_s,
        };

        let (mut x0_nat, nat_bounds_vec) =
            init_scaled_garch_params(&m_init, var_ols, nu_init, config);

        if matches!(config.vol, VolSpec::Garch { p: 1, q: 1 }) {
            let mut probe_sc = if data.is_simple_garch11() {
                GarchScratch::empty()
            } else {
                GarchScratch::new(&data)
            };
            let v_target = var_ols.clamp(0.05, 20.0);
            let candidates = [(0.08, 0.87), (0.05, 0.93), (0.04, 0.955), (0.15, 0.60)];
            let mut best_val = f64::INFINITY;
            let mut best_pair = (0.08, 0.87);
            let mut cand = x0_nat.clone();
            for &(a, b) in &candidates {
                cand[k_mean] = ((1.0 - a - b) * v_target).clamp(1e-5, 50.0);
                cand[k_mean + 1] = a;
                cand[k_mean + 2] = b;
                if let Some(val) = eval_nll_value(&data, &cand, &mut probe_sc)
                    && val < best_val
                {
                    best_val = val;
                    best_pair = (a, b);
                }
            }
            x0_nat[k_mean] = ((1.0 - best_pair.0 - best_pair.1) * v_target).clamp(1e-5, 50.0);
            x0_nat[k_mean + 1] = best_pair.0;
            x0_nat[k_mean + 2] = best_pair.1;
        }

        let is_figarch = matches!(config.vol, VolSpec::Figarch { .. });

        let (params_scaled, converged) = if n_params == 0 {
            (Vec::new(), true)
        } else if !is_figarch {
            struct OptState {
                eval: GarchScratch,
                nat: Vec<f64>,
                g_nat: Vec<f64>,
            }
            struct AnalyticGarchObj<'a> {
                data: &'a GarchData<'a>,
                map: GarchParamMap,
                inv_n: f64,
                state: RefCell<OptState>,
            }
            impl ScalarObjective for AnalyticGarchObj<'_> {
                fn value(&self, u: &[f64]) -> SoResult<f64> {
                    if u.len() != self.data.n_params {
                        return Err(SoError::DimensionMismatch {
                            context: "GARCH objective parameter length".to_owned(),
                            expected: self.data.n_params,
                            actual: u.len(),
                        });
                    }
                    if !u.iter().all(|v| v.is_finite()) {
                        return Err(SoError::NumericalInstability(
                            "GARCH trial parameters contain non-finite values".to_owned(),
                        ));
                    }
                    let mut st = self.state.borrow_mut();
                    let st = &mut *st;
                    self.map.to_nat(u, &mut st.nat);
                    let nll =
                        eval_nll_value(self.data, &st.nat, &mut st.eval).ok_or_else(|| {
                            SoError::NumericalInstability(
                                "GARCH trial parameters outside valid volatility domain".to_owned(),
                            )
                        })?;
                    Ok(nll * self.inv_n)
                }
            }
            impl DiffObjective for AnalyticGarchObj<'_> {
                fn value_and_grad(&self, u: &[f64], grad: &mut [f64]) -> SoResult<f64> {
                    if u.len() != self.data.n_params || grad.len() != self.data.n_params {
                        return Err(SoError::DimensionMismatch {
                            context: "GARCH objective gradient length".to_owned(),
                            expected: self.data.n_params,
                            actual: grad.len(),
                        });
                    }
                    if !u.iter().all(|v| v.is_finite()) {
                        return Err(SoError::NumericalInstability(
                            "GARCH trial parameters contain non-finite values".to_owned(),
                        ));
                    }
                    let mut st = self.state.borrow_mut();
                    let st = &mut *st;
                    self.map.to_nat(u, &mut st.nat);
                    let nll = eval_nll_and_grad(self.data, &st.nat, &mut st.eval, &mut st.g_nat)
                        .ok_or_else(|| {
                            SoError::NumericalInstability(
                                "GARCH trial parameters outside valid volatility domain".to_owned(),
                            )
                        })?;
                    self.map.chain_grad(&st.nat, &st.g_nat, grad);
                    for g in grad.iter_mut() {
                        *g *= self.inv_n;
                    }
                    if !grad.iter().all(|v| v.is_finite()) {
                        return Err(SoError::NumericalInstability(
                            "GARCH transformed gradient is non-finite".to_owned(),
                        ));
                    }
                    Ok(nll * self.inv_n)
                }
            }

            let map = GarchParamMap {
                k_mean,
                vol: config.vol,
                n_vol,
                dist: config.dist,
            };
            let u0 = map.to_opt(&x0_nat);
            let bounds = Bounds::new(map.opt_bounds())?;
            let eval_scratch = if data.is_simple_garch11() {
                GarchScratch::empty()
            } else {
                GarchScratch::new(&data)
            };
            let obj = AnalyticGarchObj {
                data: &data,
                map,
                inv_n,
                state: RefCell::new(OptState {
                    eval: eval_scratch,
                    nat: vec![0.0_f64; n_params],
                    g_nat: vec![0.0_f64; n_params],
                }),
            };
            let lbfgs_cfg = LbfgsConfig {
                optim: OptimConfig {
                    max_iter: config.max_iter.max(20),
                    grad_tol: 5e-8,
                    f_tol: 1e-13,
                    x_tol: 1e-12,
                },
                ..LbfgsConfig::default()
            };

            let is_good = |r: &so_optim::OptimResult| {
                r.converged || (r.status == OptimStatus::Stagnated && r.grad_norm <= 1e-4)
            };

            let (u_best, conv) = match minimize_lbfgs_b(&obj, &u0, &bounds, &lbfgs_cfg) {
                Ok(res) if is_good(&res) => (res.x, true),
                Ok(res) => {
                    let best = match minimize_lbfgs_b(&obj, &res.x, &bounds, &lbfgs_cfg) {
                        Ok(res2) if res2.value <= res.value => res2,
                        _ => res,
                    };
                    if is_good(&best) {
                        (best.x, true)
                    } else {
                        let nm_cfg = NelderMeadConfig {
                            max_iter: Some(250 * n_params.max(1)),
                            f_tol: 1e-12,
                            x_tol: 1e-10,
                            initial_step: 0.03,
                            adaptive: true,
                        };
                        if let Ok(nm) = nelder_mead(&obj, &best.x, &nm_cfg)
                            && nm.value < best.value
                        {
                            let mut x_proj = nm.x.clone();
                            bounds.project(&mut x_proj);
                            if obj.value(&x_proj).is_err() {
                                x_proj = nm.x;
                            }
                            if let Ok(pol) = minimize_lbfgs_b(&obj, &x_proj, &bounds, &lbfgs_cfg)
                                && pol.value <= nm.value
                            {
                                let pol_ok = is_good(&pol);
                                (pol.x, pol_ok)
                            } else {
                                (x_proj, nm.converged)
                            }
                        } else {
                            (best.x, best.converged)
                        }
                    }
                }
                Err(_) => {
                    let nm = nelder_mead(&obj, &u0, &NelderMeadConfig::default())?;
                    let mut x_proj = nm.x.clone();
                    bounds.project(&mut x_proj);
                    if obj.value(&x_proj).is_err() {
                        x_proj = nm.x;
                    }
                    (x_proj, nm.converged)
                }
            };
            let mut p_nat = vec![0.0_f64; n_params];
            map.to_nat(&u_best, &mut p_nat);
            (p_nat, conv)
        } else {
            struct FigarchObj<'a> {
                data: &'a GarchData<'a>,
                inv_n: f64,
                scratch: RefCell<GarchScratch>,
            }
            impl ScalarObjective for FigarchObj<'_> {
                fn value(&self, p: &[f64]) -> SoResult<f64> {
                    let mut sc = self.scratch.borrow_mut();
                    match eval_figarch_value(self.data, p, &mut sc, None) {
                        Some(nll) => Ok(nll * self.inv_n),
                        None => Ok(1e30),
                    }
                }
            }

            let obj = FigarchObj {
                data: &data,
                inv_n,
                scratch: RefCell::new(GarchScratch::new(&data)),
            };
            let fd = FiniteDiffObjective::new(&obj);
            let bounds = Bounds::new(nat_bounds_vec)?;
            let lbfgs_cfg = LbfgsConfig {
                optim: OptimConfig {
                    max_iter: config.max_iter.max(20),
                    grad_tol: 1e-6,
                    f_tol: 1e-12,
                    x_tol: 1e-11,
                },
                ..LbfgsConfig::default()
            };

            match minimize_lbfgs_b(&fd, &x0_nat, &bounds, &lbfgs_cfg) {
                Ok(res) if res.converged => (res.x, true),
                Ok(res) => {
                    let nm_cfg = NelderMeadConfig {
                        max_iter: Some(350 * n_params.max(1)),
                        f_tol: 1e-12,
                        x_tol: 1e-9,
                        initial_step: 0.03,
                        adaptive: true,
                    };
                    if let Ok(nm) = nelder_mead(&obj, &res.x, &nm_cfg)
                        && nm.value < res.value
                    {
                        (nm.x, nm.converged)
                    } else {
                        (res.x, res.converged)
                    }
                }
                Err(_) => {
                    let nm = nelder_mead(&obj, &x0_nat, &NelderMeadConfig::default())?;
                    (nm.x, nm.converged)
                }
            }
        };

        let (params_nat, jac) = unscale_garch_params_and_jacobian(
            &params_scaled,
            k_mean,
            &config.mean,
            config.vol,
            scale,
            &exog_scales,
        );

        let mut full_sc = GarchScratch::new(&data);
        let mut full_out = GarchFullOut {
            ll_vec: Vec::with_capacity(n_eff),
            resid: Vec::new(),
            h: Vec::new(),
        };

        // Terminal exact evaluation + Bollerslev–Wooldridge (1992) QML robust sandwich covariance
        // in equilibrated coordinates, transformed via the exact parameter Jacobian J.
        let (vcov_classical, vcov_robust) = if !is_figarch {
            if n_params == 0 {
                eval_garch_analytic(
                    &data,
                    &params_scaled,
                    &mut full_sc,
                    None,
                    None,
                    Some(&mut full_out),
                )
                .ok_or_else(|| {
                    SoError::NumericalInstability(
                        "GarchModel::fit produced invalid terminal parameters".to_owned(),
                    )
                })?;
                (Mat::<f64>::zeros(0, 0), Mat::<f64>::zeros(0, 0))
            } else {
                let mut g0_nat = vec![0.0_f64; n_params];
                let mut meat = Mat::<f64>::zeros(n_params, n_params);
                eval_garch_analytic(
                    &data,
                    &params_scaled,
                    &mut full_sc,
                    Some(&mut g0_nat),
                    Some(&mut meat),
                    Some(&mut full_out),
                )
                .ok_or_else(|| {
                    SoError::NumericalInstability(
                        "GarchModel::fit produced invalid terminal parameters".to_owned(),
                    )
                })?;

                let a_inv_s = match analytic_hessian_from_grad(
                    &data,
                    &params_scaled,
                    &g0_nat,
                    &mut full_sc,
                ) {
                    Some(h_mat) => invert_symmetric_safe(h_mat.as_ref())
                        .unwrap_or_else(|_| Mat::<f64>::zeros(n_params, n_params)),
                    None => invert_symmetric_safe(meat.as_ref())
                        .unwrap_or_else(|_| Mat::<f64>::zeros(n_params, n_params)),
                };
                let robust_s =
                    quad_aba_t(a_inv_s.as_ref(), meat.as_ref()).unwrap_or_else(|_| a_inv_s.clone());
                (
                    quad_aba_t(jac.as_ref(), a_inv_s.as_ref())?,
                    quad_aba_t(jac.as_ref(), robust_s.as_ref())?,
                )
            }
        } else {
            eval_figarch_value(&data, &params_scaled, &mut full_sc, Some(&mut full_out))
                .ok_or_else(|| {
                    SoError::NumericalInstability(
                        "GarchModel::fit produced invalid terminal parameters".to_owned(),
                    )
                })?;

            let mut scores = Mat::<f64>::zeros(n_eff, n_params);
            let step_base = f64::EPSILON.cbrt();
            let mut work = params_scaled.clone();
            let mut probe_plus = GarchFullOut {
                ll_vec: Vec::with_capacity(n_eff),
                resid: Vec::new(),
                h: Vec::new(),
            };
            let mut probe_minus = GarchFullOut {
                ll_vec: Vec::with_capacity(n_eff),
                resid: Vec::new(),
                h: Vec::new(),
            };
            for (j, &pj) in params_scaled.iter().enumerate() {
                let h_step = step_base * pj.abs().max(1e-4);
                work[j] = pj + h_step;
                let has_p =
                    eval_figarch_value(&data, &work, &mut full_sc, Some(&mut probe_plus)).is_some();
                work[j] = pj - h_step;
                let has_m = eval_figarch_value(&data, &work, &mut full_sc, Some(&mut probe_minus))
                    .is_some();
                work[j] = pj;

                if has_p && has_m {
                    let inv_2h = 0.5 / h_step;
                    for (t, (&lp, &lm)) in probe_plus
                        .ll_vec
                        .iter()
                        .zip(probe_minus.ll_vec.iter())
                        .enumerate()
                    {
                        scores[(t, j)] = (lp - lm) * inv_2h;
                    }
                } else if has_p {
                    let inv_h = 1.0 / h_step;
                    for (t, (&lp, &l0)) in probe_plus
                        .ll_vec
                        .iter()
                        .zip(full_out.ll_vec.iter())
                        .enumerate()
                    {
                        scores[(t, j)] = (lp - l0) * inv_h;
                    }
                } else if has_m {
                    let inv_h = 1.0 / h_step;
                    for (t, (&l0, &lm)) in full_out
                        .ll_vec
                        .iter()
                        .zip(probe_minus.ll_vec.iter())
                        .enumerate()
                    {
                        scores[(t, j)] = (l0 - lm) * inv_h;
                    }
                }
            }
            let meat = gram_xtx(scores.as_ref())?;

            struct FigarchNll<'a> {
                data: &'a GarchData<'a>,
                scratch: RefCell<GarchScratch>,
            }
            impl ScalarObjective for FigarchNll<'_> {
                fn value(&self, p: &[f64]) -> SoResult<f64> {
                    let mut sc = self.scratch.borrow_mut();
                    eval_figarch_value(self.data, p, &mut sc, None).ok_or_else(|| {
                        SoError::NumericalInstability(
                            "out-of-domain Hessian evaluation in FIGARCH".to_owned(),
                        )
                    })
                }
            }
            let scaled_obj = FigarchNll {
                data: &data,
                scratch: RefCell::new(full_sc),
            };
            let fd_h = FiniteDiffObjective::new(&scaled_obj);
            let a_inv_s = match fd_h.hessian(&params_scaled) {
                Ok(h_mat) => invert_symmetric_safe(h_mat.as_ref())
                    .unwrap_or_else(|_| Mat::<f64>::zeros(n_params, n_params)),
                Err(_) => invert_symmetric_safe(meat.as_ref())
                    .unwrap_or_else(|_| Mat::<f64>::zeros(n_params, n_params)),
            };
            let robust_s =
                quad_aba_t(a_inv_s.as_ref(), meat.as_ref()).unwrap_or_else(|_| a_inv_s.clone());
            (
                quad_aba_t(jac.as_ref(), a_inv_s.as_ref())?,
                quad_aba_t(jac.as_ref(), robust_s.as_ref())?,
            )
        };

        let log_likelihood = neumaier_sum(&full_out.ll_vec)? - (n_eff as f64) * scale.ln();
        let mut conditional_volatility = Vec::with_capacity(n_eff);
        let mut standardized_residuals = Vec::with_capacity(n_eff);
        for (&e, &v) in full_out.resid.iter().zip(full_out.h.iter()) {
            let sd_s = v.sqrt();
            conditional_volatility.push(sd_s * scale);
            standardized_residuals.push(e / sd_s);
        }
        let mut residuals = full_out.resid;
        scal(scale, &mut residuals);
        let backcast_variance = backcast_s * scale * scale;

        let mut robust_std_errors = Vec::with_capacity(n_params);
        let mut classical_std_errors = Vec::with_capacity(n_params);
        let mut t_values = Vec::with_capacity(n_params);
        let mut p_values = Vec::with_capacity(n_params);
        for (i, &val) in params_nat.iter().enumerate() {
            let se_rob = vcov_robust[(i, i)].max(0.0).sqrt();
            let se_cls = vcov_classical[(i, i)].max(0.0).sqrt();
            let tv = if se_rob > 0.0 && (val / se_rob).is_finite() {
                val / se_rob
            } else {
                0.0
            };
            let pv = if se_rob > 0.0 && (val / se_rob).is_finite() {
                2.0 * norm_sf(tv.abs())
            } else {
                1.0
            };
            robust_std_errors.push(se_rob);
            classical_std_errors.push(se_cls);
            t_values.push(tv);
            p_values.push(pv);
        }

        let mean_params = params_nat[..k_mean].to_vec();
        let vol_params = params_nat[k_mean..(k_mean + n_vol)].to_vec();
        let dist_params = params_nat[(k_mean + n_vol)..].to_vec();
        let (aic, _, bic) = info_criteria(log_likelihood, n_params, n_eff);

        Ok(GarchFit {
            config: config.clone(),
            param_names,
            params: params_nat,
            mean_params,
            vol_params,
            dist_params,
            robust_std_errors,
            classical_std_errors,
            t_values,
            p_values,
            vcov_robust,
            vcov_classical,
            log_likelihood,
            aic,
            bic,
            n_obs: n_eff,
            residuals,
            conditional_volatility,
            standardized_residuals,
            backcast_variance,
            converged,
        })
    }
}

/// Sample one unit-variance innovation from the fitted [`InnovationDist`].
fn sample_innovation(dist: InnovationDist, dist_params: &[f64], rng: &mut SoRng) -> SoResult<f64> {
    match dist {
        InnovationDist::Normal => Ok(rng.standard_normal()),
        InnovationDist::StudentT => {
            let nu = dist_params[0];
            let scale = ((nu - 2.0) / nu).sqrt();
            Ok(StudentT::with_loc_scale(nu, 0.0, scale)?.sample(rng))
        }
        InnovationDist::HansenSkewT => {
            Ok(HansenSkewT::new(dist_params[0], dist_params[1])?.sample(rng))
        }
        InnovationDist::Ged => Ok(GeneralizedError::unit_variance(dist_params[0])?.sample(rng)),
    }
}

/// Evaluate one-step-ahead next variance $\sigma_{t}^2$ from history buffers of residuals & variances.
fn step_variance_one(
    vol_spec: VolSpec,
    vol_params: &[f64],
    e_hist: &[f64],
    h_hist: &[f64],
    backcast: f64,
) -> f64 {
    let t = e_hist.len();
    match vol_spec {
        VolSpec::Arch { q } => {
            let mut ht = vol_params[0];
            for i in 0..q {
                let e2 = if t > i {
                    let e = e_hist[t - 1 - i];
                    e * e
                } else {
                    backcast
                };
                ht += vol_params[1 + i] * e2;
            }
            ht.max(1e-14)
        }
        VolSpec::Garch { p, q } => {
            let mut ht = vol_params[0];
            for i in 0..p {
                let e2 = if t > i {
                    let e = e_hist[t - 1 - i];
                    e * e
                } else {
                    backcast
                };
                ht += vol_params[1 + i] * e2;
            }
            for j in 0..q {
                let hj = if t > j { h_hist[t - 1 - j] } else { backcast };
                ht += vol_params[1 + p + j] * hj;
            }
            ht.max(1e-12 * backcast)
        }
        VolSpec::GjrGarch { p, o, q } => {
            let mut ht = vol_params[0];
            for i in 0..p {
                let e2 = if t > i {
                    let e = e_hist[t - 1 - i];
                    e * e
                } else {
                    backcast
                };
                ht += vol_params[1 + i] * e2;
            }
            for k in 0..o {
                let term = if t > k {
                    let e = e_hist[t - 1 - k];
                    if e < 0.0 { e * e } else { 0.0 }
                } else {
                    0.5 * backcast
                };
                ht += vol_params[1 + p + k] * term;
            }
            for j in 0..q {
                let hj = if t > j { h_hist[t - 1 - j] } else { backcast };
                ht += vol_params[1 + p + o + j] * hj;
            }
            ht.max(1e-12 * backcast)
        }
        VolSpec::Tarch { p, o, q } => {
            let sd0 = backcast.sqrt();
            let mut st = vol_params[0];
            for i in 0..p {
                let ae = if t > i {
                    e_hist[t - 1 - i].abs()
                } else {
                    sd0 * SQRT_2_OVER_PI
                };
                st += vol_params[1 + i] * ae;
            }
            for k in 0..o {
                let term = if t > k {
                    let e = e_hist[t - 1 - k];
                    if e < 0.0 { -e } else { 0.0 }
                } else {
                    0.5 * sd0 * SQRT_2_OVER_PI
                };
                st += vol_params[1 + p + k] * term;
            }
            for j in 0..q {
                let sj = if t > j { h_hist[t - 1 - j].sqrt() } else { sd0 };
                st += vol_params[1 + p + o + j] * sj;
            }
            let st_pos = st.max(1e-6 * sd0);
            st_pos * st_pos
        }
        VolSpec::Egarch { p, o, q } => {
            let mut lht = vol_params[0];
            for i in 0..p {
                if t > i {
                    let z = e_hist[t - 1 - i] / h_hist[t - 1 - i].sqrt();
                    lht += vol_params[1 + i] * (z.abs() - SQRT_2_OVER_PI);
                }
            }
            for k in 0..o {
                if t > k {
                    let z = e_hist[t - 1 - k] / h_hist[t - 1 - k].sqrt();
                    lht += vol_params[1 + p + k] * z;
                }
            }
            for j in 0..q {
                let lhj = if t > j {
                    h_hist[t - 1 - j].ln()
                } else {
                    backcast.ln()
                };
                lht += vol_params[1 + p + o + j] * lhj;
            }
            let lh_base = backcast.ln();
            lht.clamp(lh_base - 30.0, lh_base + 30.0).exp()
        }
        VolSpec::Aparch { p, o, q } => {
            let delta = vol_params[1 + p + o + q];
            let sd_d0 = backcast.powf(0.5 * delta);
            let mut val = vol_params[0];
            for i in 0..p {
                let gi = if i < o { vol_params[1 + p + i] } else { 0.0 };
                let shock = if t > i {
                    let e = e_hist[t - 1 - i];
                    (e.abs() - gi * e).max(0.0).powf(delta)
                } else {
                    sd_d0
                };
                val += vol_params[1 + i] * shock;
            }
            for j in 0..q {
                let lag_v = if t > j {
                    h_hist[t - 1 - j].powf(0.5 * delta)
                } else {
                    sd_d0
                };
                val += vol_params[1 + p + o + j] * lag_v;
            }
            val.max(1e-12 * sd_d0).powf(2.0 / delta)
        }
        VolSpec::Figarch { p, d_trunc, q } => {
            let mut idx = 0usize;
            let omega = vol_params[idx];
            idx += 1;
            let phi = if p == 1 {
                let v = vol_params[idx];
                idx += 1;
                v
            } else {
                0.0
            };
            let d = vol_params[idx];
            idx += 1;
            let beta = if q == 1 { vol_params[idx] } else { 0.0 };
            let lam = figarch_weights(phi, d, beta, d_trunc).unwrap_or_default();
            let mut ht = omega / (1.0 - beta);
            for (k_idx, &lk) in lam.iter().enumerate() {
                let lag = k_idx + 1;
                let e2 = if t >= lag {
                    let e = e_hist[t - lag];
                    e * e
                } else {
                    backcast
                };
                ht += lk * e2;
            }
            ht.max(1e-12 * backcast)
        }
        VolSpec::Ewma { lambda } => {
            if t == 0 {
                backcast
            } else {
                let e = e_hist[t - 1];
                ((1.0 - lambda) * e * e + lambda * h_hist[t - 1]).max(1e-12 * backcast)
            }
        }
    }
}

impl GarchFit {
    /// Generate multi-step conditional variance & volatility forecasts using analytic recursion,
    /// parametric simulation, or filtered historical bootstrap.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `steps == 0` or `n_sims == 0`.
    pub fn forecast(&self, steps: usize, method: VolForecastMethod) -> SoResult<GarchForecast> {
        if steps == 0 {
            return Err(SoError::InvalidInput(
                "GarchFit::forecast requires steps >= 1".to_owned(),
            ));
        }
        let h_hist_orig: Vec<f64> = self.conditional_volatility.iter().map(|&s| s * s).collect();
        let mean_const = match self.config.mean {
            MeanSpec::Zero => 0.0,
            _ => self.mean_params.first().copied().unwrap_or(0.0),
        };
        let mean = vec![mean_const; steps];

        let variance = match method {
            VolForecastMethod::Analytic => {
                if let VolSpec::GjrGarch { p, o, q } = self.config.vol {
                    let mut fc_gjr = Vec::with_capacity(steps);
                    let n_orig = self.residuals.len();
                    for h_step in 0..steps {
                        let mut ht = self.vol_params[0];
                        for i in 0..p {
                            let e2 = if h_step > i {
                                fc_gjr[h_step - 1 - i]
                            } else {
                                let lag_back = i - h_step;
                                if n_orig > lag_back {
                                    let e = self.residuals[n_orig - 1 - lag_back];
                                    e * e
                                } else {
                                    self.backcast_variance
                                }
                            };
                            ht += self.vol_params[1 + i] * e2;
                        }
                        for k in 0..o {
                            let term = if h_step > k {
                                0.5 * fc_gjr[h_step - 1 - k]
                            } else {
                                let lag_back = k - h_step;
                                if n_orig > lag_back {
                                    let e = self.residuals[n_orig - 1 - lag_back];
                                    if e < 0.0 { e * e } else { 0.0 }
                                } else {
                                    0.5 * self.backcast_variance
                                }
                            };
                            ht += self.vol_params[1 + p + k] * term;
                        }
                        for j in 0..q {
                            let hj = if h_step > j {
                                fc_gjr[h_step - 1 - j]
                            } else {
                                let lag_back = j - h_step;
                                if n_orig > lag_back {
                                    let s = self.conditional_volatility[n_orig - 1 - lag_back];
                                    s * s
                                } else {
                                    self.backcast_variance
                                }
                            };
                            ht += self.vol_params[1 + p + o + j] * hj;
                        }
                        let h_floor = (1e-12 * self.backcast_variance).max(f64::MIN_POSITIVE);
                        fc_gjr.push(ht.max(h_floor));
                    }
                    fc_gjr
                } else if let VolSpec::Egarch { p, o, q } = self.config.vol {
                    // Exact analytic log-variance recursion using E[|z| - sqrt(2/pi)] = 0, E[z] = 0 for h > 1.
                    let n_orig = self.residuals.len();
                    let lh_base = self.backcast_variance.max(f64::MIN_POSITIVE).ln();
                    let mut log_fc = Vec::with_capacity(steps);
                    for h_step in 0..steps {
                        let mut lht = self.vol_params[0];
                        for i in 0..p {
                            if h_step <= i {
                                let lag_back = i - h_step;
                                if n_orig > lag_back {
                                    let z = self.standardized_residuals[n_orig - 1 - lag_back];
                                    lht += self.vol_params[1 + i] * (z.abs() - SQRT_2_OVER_PI);
                                }
                            }
                        }
                        for k in 0..o {
                            if h_step <= k {
                                let lag_back = k - h_step;
                                if n_orig > lag_back {
                                    let z = self.standardized_residuals[n_orig - 1 - lag_back];
                                    lht += self.vol_params[1 + p + k] * z;
                                }
                            }
                        }
                        for j in 0..q {
                            let lh_lag = if h_step > j {
                                log_fc[h_step - 1 - j]
                            } else {
                                let lag_back = j - h_step;
                                if n_orig > lag_back {
                                    let s = self.conditional_volatility[n_orig - 1 - lag_back];
                                    (s * s).ln()
                                } else {
                                    self.backcast_variance.ln()
                                }
                            };
                            lht += self.vol_params[1 + p + o + j] * lh_lag;
                        }
                        log_fc.push(lht.clamp(lh_base - 30.0, lh_base + 30.0));
                    }
                    log_fc.into_iter().map(f64::exp).collect()
                } else {
                    let mut e_buf = self.residuals.clone();
                    let mut h_buf = h_hist_orig;
                    let mut fc = Vec::with_capacity(steps);
                    for _ in 0..steps {
                        let h_next = step_variance_one(
                            self.config.vol,
                            &self.vol_params,
                            &e_buf,
                            &h_buf,
                            self.backcast_variance,
                        );
                        fc.push(h_next);
                        h_buf.push(h_next);
                        e_buf.push(h_next.sqrt());
                    }
                    fc
                }
            }
            VolForecastMethod::Simulation { n_sims, seed }
            | VolForecastMethod::Bootstrap { n_sims, seed } => {
                if n_sims == 0 {
                    return Err(SoError::InvalidInput(
                        "GarchFit::forecast requires n_sims >= 1".to_owned(),
                    ));
                }
                let use_boot = matches!(method, VolForecastMethod::Bootstrap { .. });
                let streams = SoRng::seed(seed).split_streams(n_sims);
                let z_pool = &self.standardized_residuals;
                let n_pool = z_pool.len();

                let paths: SoResult<Vec<Vec<f64>>> = streams
                    .into_par_iter()
                    .map(|mut rng| {
                        let mut e_buf = self.residuals.clone();
                        let mut h_buf = h_hist_orig.clone();
                        let mut path = Vec::with_capacity(steps);
                        for _ in 0..steps {
                            let h_next = step_variance_one(
                                self.config.vol,
                                &self.vol_params,
                                &e_buf,
                                &h_buf,
                                self.backcast_variance,
                            );
                            path.push(h_next);
                            let z = if use_boot {
                                let idx = rng.sample_indices_with_replacement(n_pool, 1)?[0];
                                z_pool[idx]
                            } else {
                                sample_innovation(self.config.dist, &self.dist_params, &mut rng)?
                            };
                            e_buf.push(z * h_next.sqrt());
                            h_buf.push(h_next);
                        }
                        Ok(path)
                    })
                    .collect();
                let paths = paths?;
                let inv_s = 1.0 / (n_sims as f64);
                let mut avg = vec![0.0_f64; steps];
                for p in &paths {
                    for (slot, &v) in avg.iter_mut().zip(p.iter()) {
                        *slot += v * inv_s;
                    }
                }
                avg
            }
        };

        let volatility: Vec<f64> = variance.iter().map(|&v| v.sqrt()).collect();
        Ok(GarchForecast {
            variance,
            volatility,
            mean,
        })
    }
}

// ============================================================================
// Engle (2002) Dynamic Conditional Correlation (DCC-GARCH)
// ============================================================================

/// Configuration for [`DccGarch::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DccConfig {
    /// Univariate marginal GARCH configuration applied to each return series.
    pub marginal: GarchConfig,
    /// Maximum L-BFGS iterations for Stage-2 DCC $(a, b)$ MLE (default `200`).
    pub max_iter: usize,
}

impl Default for DccConfig {
    fn default() -> Self {
        Self {
            marginal: GarchConfig::default(),
            max_iter: 200,
        }
    }
}

/// Fitted Engle (2002) DCC-GARCH(1,1) multivariate volatility model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DccGarchFit {
    /// Fitted univariate marginal GARCH models (one per asset).
    pub marginals: Vec<GarchFit>,
    /// DCC news parameter $\hat{a} > 0$.
    pub a: f64,
    /// DCC persistence parameter $\hat{b} > 0$ (satisfying $\hat{a} + \hat{b} < 1$).
    pub b: f64,
    /// Unconditional standardized-residual correlation matrix $\bar{Q}$.
    #[serde(with = "serde_mat")]
    pub q_bar: Mat<f64>,
    /// Time-varying conditional correlation matrices $R_0, \dots, R_{T-1}$ ($N \times N$).
    #[serde(with = "serde_vec_mat")]
    pub correlations: Vec<Mat<f64>>,
    /// Time-varying conditional covariance matrices $H_t = D_t R_t D_t$ ($N \times N$).
    #[serde(with = "serde_vec_mat")]
    pub covariances: Vec<Mat<f64>>,
    /// Stage-2 DCC correlation quasi-log-likelihood.
    pub dcc_log_likelihood: f64,
    /// Combined two-step Gaussian log-likelihood.
    pub total_log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Effective number of time observations $T$.
    pub n_obs: usize,
    /// Number of assets $N$.
    pub n_assets: usize,
}

/// Engle (2002) two-step Dynamic Conditional Correlation GARCH estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct DccGarch;

impl DccGarch {
    fn dcc_recursion(
        z_mat: MatRef<'_, f64>,
        q_bar: MatRef<'_, f64>,
        a: f64,
        b: f64,
        store_mats: bool,
    ) -> Option<(f64, Vec<Mat<f64>>)> {
        let t_len = z_mat.nrows();
        let n = z_mat.ncols();
        let c0 = 1.0 - a - b;
        if a < 0.0 || b < 0.0 || c0 <= 1e-6 {
            return None;
        }

        let mut q_cur = q_bar.to_owned_mat();
        let mut r_list = if store_mats {
            Vec::with_capacity(t_len)
        } else {
            Vec::new()
        };
        let mut ll = 0.0_f64;
        let mut z_t = vec![0.0_f64; n];

        for t in 0..t_len {
            if t > 0 {
                // Q_t = (1 - a - b) Q_bar + a z_{t-1} z_{t-1}^T + b Q_{t-1}, where z_t holds z_{t-1}.
                syr_into(b, q_cur.as_mut(), a, &z_t).ok()?;
                mat_axpy_in_place(c0, q_bar, q_cur.as_mut()).ok()?;
            }

            let mut inv_sd = vec![0.0_f64; n];
            for (i, slot) in inv_sd.iter_mut().enumerate() {
                let d = q_cur[(i, i)];
                if !d.is_finite() || d <= 1e-14 {
                    return None;
                }
                *slot = 1.0 / d.sqrt();
            }

            let mut r_t = Mat::from_fn(n, n, |i, j| {
                if i == j {
                    1.0
                } else {
                    q_cur[(i, j)] * inv_sd[i] * inv_sd[j]
                }
            });
            symmetrize(&mut r_t).ok()?;

            let chol = CholeskySolver::factor(r_t.as_ref()).ok()?;
            for (i, slot) in z_t.iter_mut().enumerate() {
                *slot = z_mat[(t, i)];
            }
            let whitened = chol.solve_lower(col_ref_from_slice(&z_t)).ok()?;
            let quad_r = safe_norm_sq(whitened.as_slice()).ok()?;
            let quad_i = safe_norm_sq(&z_t).ok()?;
            ll -= 0.5 * (chol.log_det() + quad_r - quad_i);

            if store_mats {
                r_list.push(r_t);
            }
        }

        if ll.is_finite() {
            Some((ll, r_list))
        } else {
            None
        }
    }

    /// Fit a two-step Engle (2002) DCC-GARCH model on `returns_mat` (`T x N`, $N \ge 2$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `returns_mat` has fewer than 2 columns, non-finite values,
    /// or univariate marginal estimation fails.
    pub fn fit(returns_mat: MatRef<'_, f64>, config: &DccConfig) -> SoResult<DccGarchFit> {
        validate_finite_mat("DccGarch::fit returns_mat", returns_mat)?;
        let t_total = returns_mat.nrows();
        let n_assets = returns_mat.ncols();
        if n_assets < 2 {
            return Err(SoError::InvalidInput(format!(
                "DccGarch::fit requires at least 2 asset columns, got {n_assets}"
            )));
        }

        // Stage 1: Univariate GARCH marginals.
        let mut marginals = Vec::with_capacity(n_assets);
        for j in 0..n_assets {
            let col: Vec<f64> = (0..t_total).map(|t| returns_mat[(t, j)]).collect();
            marginals.push(GarchModel::fit(&col, &config.marginal)?);
        }

        let n_obs = marginals[0].n_obs;
        let z_mat = Mat::from_fn(n_obs, n_assets, |t, j| {
            marginals[j].standardized_residuals[t]
        });

        // Unconditional correlation matrix Q_bar = (1/T) Z^T Z.
        let mut q_bar = gram_xtx(z_mat.as_ref())?;
        mat_scal_in_place(1.0 / (n_obs as f64), q_bar.as_mut())?;
        EquilibratedCholesky::factor_strict(
            q_bar.as_ref(),
            "DccGarch::fit unconditional correlation",
        )?;

        // Stage 2: Smooth softmax parameterization a = e^{u1}/(1+e^{u1}+e^{u2}), b = e^{u2}/(1+e^{u1}+e^{u2}).
        let map_ab = |u: &[f64]| -> (f64, f64) {
            let e1 = u[0].clamp(-20.0, 20.0).exp();
            let e2 = u[1].clamp(-20.0, 20.0).exp();
            let denom = 1.0 + e1 + e2;
            (e1 / denom, e2 / denom)
        };

        struct DccObj<'a> {
            z_mat: MatRef<'a, f64>,
            q_bar: MatRef<'a, f64>,
        }
        impl ScalarObjective for DccObj<'_> {
            fn value(&self, u: &[f64]) -> SoResult<f64> {
                let e1 = u[0].clamp(-20.0, 20.0).exp();
                let e2 = u[1].clamp(-20.0, 20.0).exp();
                let denom = 1.0 + e1 + e2;
                let a = e1 / denom;
                let b = e2 / denom;
                match DccGarch::dcc_recursion(self.z_mat, self.q_bar, a, b, false) {
                    Some((ll, _)) => Ok(-ll),
                    None => Ok(1e30),
                }
            }
        }

        // Initial point (a = 0.05, b = 0.90) -> u1 = ln(0.05/0.05)=0, u2 = ln(0.90/0.05)=ln(18).
        let x0 = [0.0_f64, 18.0_f64.ln()];
        let obj = DccObj {
            z_mat: z_mat.as_ref(),
            q_bar: q_bar.as_ref(),
        };
        let fd = FiniteDiffObjective::new(&obj);
        let lbfgs_cfg = LbfgsConfig {
            optim: OptimConfig {
                max_iter: config.max_iter.max(20),
                grad_tol: 1e-6,
                f_tol: 1e-11,
                x_tol: 1e-11,
            },
            ..LbfgsConfig::default()
        };
        let opt = minimize_lbfgs(&fd, &x0, &lbfgs_cfg)?;
        let (a_hat, b_hat) = map_ab(&opt.x);
        let (dcc_ll, correlations) =
            Self::dcc_recursion(z_mat.as_ref(), q_bar.as_ref(), a_hat, b_hat, true).ok_or_else(
                || {
                    SoError::NumericalInstability(
                        "DccGarch::fit failed final correlation recursion".to_owned(),
                    )
                },
            )?;

        // Reconstruct H_t = D_t R_t D_t.
        let mut covariances = Vec::with_capacity(n_obs);
        for (t, r_t) in correlations.iter().enumerate() {
            let h_t = Mat::from_fn(n_assets, n_assets, |i, j| {
                marginals[i].conditional_volatility[t]
                    * r_t[(i, j)]
                    * marginals[j].conditional_volatility[t]
            });
            covariances.push(h_t);
        }

        let marg_ll: f64 = marginals.iter().map(|m| m.log_likelihood).sum();
        let total_ll = marg_ll + dcc_ll;
        let total_params: usize = marginals.iter().map(|m| m.params.len()).sum::<usize>() + 2;
        let (aic, _, bic) = info_criteria(total_ll, total_params, n_obs);

        Ok(DccGarchFit {
            marginals,
            a: a_hat,
            b: b_hat,
            q_bar,
            correlations,
            covariances,
            dcc_log_likelihood: dcc_ll,
            total_log_likelihood: total_ll,
            aic,
            bic,
            n_obs,
            n_assets,
        })
    }
}

// ============================================================================
// High-Frequency Realized Volatility & Barndorff-Nielsen–Shephard Jump Test
// ============================================================================

/// Result of [`bns_jump_test`] (Barndorff-Nielsen & Shephard 2006 ratio jump test).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BnsJumpTestResult {
    /// Realized variance $\text{RV} = \sum r_t^2$.
    pub realized_variance: f64,
    /// Bipower variation $\text{BV}$ (consistent estimator of integrated continuous variance).
    pub bipower_variation: f64,
    /// Realized tripower quarticity $\text{TQ}$ (robust estimator of integrated quarticity).
    pub tripower_quarticity: f64,
    /// Estimated jump variance contribution $\max(0, \text{RV} - \text{BV})$.
    pub jump_component: f64,
    /// Standardized BNS ratio test statistic $Z_{\text{BNS}} \sim N(0, 1)$ under no jumps.
    pub z_statistic: f64,
    /// One-sided upper-tail p-value for presence of jumps.
    pub p_value: f64,
    /// Number of intraday returns $n$.
    pub n_obs: usize,
}

/// Realized variance $\text{RV} = \sum_{t=0}^{n-1} r_t^2$ computed with Neumaier compensated summation.
///
/// # Errors
///
/// Returns [`SoError`] if `returns` is empty or contains non-finite values.
pub fn realized_variance(returns: &[f64]) -> SoResult<f64> {
    validate_series("realized_variance", returns, 1)?;
    safe_norm_sq(returns)
}

/// Barndorff-Nielsen & Shephard (2004) finite-sample-adjusted realized bipower variation:
/// $\text{BV} = \frac{\pi}{2} \frac{n}{n - 1} \sum_{t=1}^{n-1} |r_t|\,|r_{t-1}|$.
///
/// # Errors
///
/// Returns [`SoError`] if `returns` has fewer than 2 finite elements.
pub fn bipower_variation(returns: &[f64]) -> SoResult<f64> {
    validate_series("bipower_variation", returns, 2)?;
    let n = returns.len() as f64;
    let mut sum = NeumaierSum::new();
    for w in returns.windows(2) {
        sum.add(w[0].abs() * w[1].abs());
    }
    Ok((0.5 * PI) * (n / (n - 1.0)) * sum.sum())
}

/// Barndorff-Nielsen & Shephard (2006) ratio jump test using realized tripower quarticity.
///
/// Under the null hypothesis of a continuous semimartingale (no jumps),
/// $Z_{\text{BNS}} \xrightarrow{d} N(0, 1)$; large positive values reject continuity in favor of jumps.
///
/// # Errors
///
/// Returns [`SoError`] if `returns` has fewer than 3 finite elements or zero realized variance.
pub fn bns_jump_test(returns: &[f64]) -> SoResult<BnsJumpTestResult> {
    validate_series("bns_jump_test", returns, 3)?;
    let n = returns.len();
    let nf = n as f64;
    let rv = realized_variance(returns)?;
    let bv = bipower_variation(returns)?;
    if rv <= 1e-300 || bv <= 1e-300 {
        return Err(SoError::InvalidInput(
            "bns_jump_test requires positive realized variance and bipower variation".to_owned(),
        ));
    }

    // mu_{4/3} = 2^{2/3} * Gamma(7/6) / Gamma(1/2)
    let mu_43 = 2.0_f64.powf(2.0 / 3.0) * (lgamma(7.0 / 6.0) - lgamma(0.5)).exp();
    let inv_mu43_cube = 1.0 / (mu_43 * mu_43 * mu_43);
    let mut tq_sum = NeumaierSum::new();
    for w in returns.windows(3) {
        let p = (w[0].abs() * w[1].abs() * w[2].abs()).powf(4.0 / 3.0);
        tq_sum.add(p);
    }
    let tq = nf * inv_mu43_cube * (nf / (nf - 2.0)) * tq_sum.sum();

    let theta = (0.5 * PI).powi(2) + PI - 5.0;
    let ratio_tq = (tq / (bv * bv)).max(1.0);
    let denom = (theta * ratio_tq / nf).sqrt();
    let z_stat = ((rv - bv) / rv) / denom;
    let p_val = norm_sf(z_stat);

    Ok(BnsJumpTestResult {
        realized_variance: rv,
        bipower_variation: bv,
        tripower_quarticity: tq,
        jump_component: (rv - bv).max(0.0),
        z_statistic: z_stat,
        p_value: p_val,
        n_obs: n,
    })
}

/// Barndorff-Nielsen, Hansen, Lunde & Shephard (2008) guaranteed non-negative Parzen
/// realized kernel estimator robust to market microstructure noise.
///
/// # Errors
///
/// Returns [`SoError`] if `returns` is empty or contains non-finite values.
pub fn realized_kernel(returns: &[f64], bandwidth: usize) -> SoResult<f64> {
    validate_finite_slice("realized_kernel", returns)?;
    if returns.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "realized_kernel".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let n = returns.len();
    let h_max = bandwidth.min(n.saturating_sub(1));
    let mut rk = realized_variance(returns)?;
    if h_max == 0 {
        return Ok(rk);
    }

    let denom = (h_max + 1) as f64;
    for h in 1..=h_max {
        let x = (h as f64) / denom;
        let w = if x <= 0.5 {
            1.0 - 6.0 * x * x + 6.0 * x * x * x
        } else if x <= 1.0 {
            let om = 1.0 - x;
            2.0 * om * om * om
        } else {
            0.0
        };
        let gh = safe_compensated_dot(&returns[h..], &returns[..(n - h)])?;
        rk += 2.0 * w * gh;
    }
    Ok(rk.max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a deterministic synthetic return series staying clear of `e = 0` kinks
    /// so central finite differences match smooth analytic gradients to `< 1e-7`.
    fn synthetic_smooth_series(n: usize, seed: u64) -> Vec<f64> {
        let mut rng = SoRng::seed(seed);
        let mut h = 1.0_f64;
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let mut z = rng.standard_normal();
            if z.abs() < 0.15 {
                z = if z >= 0.0 { 0.25 } else { -0.25 };
            }
            let e = h.sqrt() * z;
            y.push(0.04 + e);
            h = 0.05 + 0.10 * e * e + 0.85 * h;
        }
        y
    }

    fn assert_grad_close(ana: &[f64], fd: &[f64], tol: f64, label: &str) {
        assert_eq!(ana.len(), fd.len(), "{label}: grad length mismatch");
        for (j, (&ga, &gf)) in ana.iter().zip(fd.iter()).enumerate() {
            assert!(
                ga.is_finite() && gf.is_finite(),
                "{label}[{j}]: non-finite grad ana={ga}, fd={gf}"
            );
            let scale = ga.abs().max(gf.abs()).max(1.0);
            let err = (ga - gf).abs() / scale;
            assert!(
                err < tol,
                "{label}[{j}]: ana={ga:.12e}, fd={gf:.12e}, rel_err={err:.3e} >= tol={tol:.1e}"
            );
        }
    }

    fn verify_analytic_grad_vs_fd(
        y: &[f64],
        x_rm: &[f64],
        k_mean: usize,
        is_pure_const: bool,
        config: &GarchConfig,
        params: &[f64],
        label: &str,
    ) {
        let tol = 1e-7;
        let n_vol = vol_param_names(config.vol).unwrap().len();
        let n_params = k_mean + n_vol + config.dist.n_shape_params();
        assert_eq!(params.len(), n_params, "{label}: params len mismatch");
        let backcast = ewma_backcast_shifted(y, mean_slice(y));
        let data = GarchData {
            y,
            x_rm,
            k_mean,
            is_pure_const,
            config,
            n_vol,
            n_params,
            backcast,
        };
        let mut sc = GarchScratch::new(&data);
        let mut g_ana = vec![0.0_f64; n_params];
        let val_ana = eval_nll_and_grad(&data, params, &mut sc, &mut g_ana).unwrap();
        let val_only = eval_nll_value(&data, params, &mut sc).unwrap();
        let val_diff = (val_ana - val_only).abs() / val_ana.abs().max(1.0);
        assert!(
            val_diff < 1e-12,
            "{label}: value_and_grad={val_ana} vs value={val_only}"
        );

        let mut g_only = vec![0.0_f64; n_params];
        eval_nll_grad_only(&data, params, &mut sc, &mut g_only).unwrap();
        assert_grad_close(&g_ana, &g_only, 1e-12, &format!("{label} grad_only"));

        let mut g_fd = vec![0.0_f64; n_params];
        let mut work = params.to_vec();
        for (j, slot) in g_fd.iter_mut().enumerate() {
            let pj = params[j];
            let h = 1e-6 * pj.abs().max(0.25);
            work[j] = pj + h;
            let fp = eval_nll_value(&data, &work, &mut sc).unwrap();
            work[j] = pj - h;
            let fm = eval_nll_value(&data, &work, &mut sc).unwrap();
            work[j] = pj;
            *slot = (fp - fm) / (2.0 * h);
        }
        assert_grad_close(&g_ana, &g_fd, tol, label);
    }

    #[test]
    fn analytic_gradients_match_central_finite_differences_all_models_and_dists() {
        let y = synthetic_smooth_series(120, 12345);
        let backcast = ewma_backcast_shifted(&y, mean_slice(&y));

        // 1. GARCH(1,1) across all 4 InnovationDists (Constant & Zero mean), plus exact parity
        //    between specialized register-only kernels and general analytic engine.
        let dist_cases: &[(InnovationDist, &[f64], &str)] = &[
            (InnovationDist::Normal, &[], "Normal"),
            (InnovationDist::StudentT, &[7.0], "StudentT"),
            (InnovationDist::HansenSkewT, &[7.0, -0.22], "HansenSkewT"),
            (InnovationDist::Ged, &[1.45], "Ged"),
        ];
        for &(dist, d_p, d_name) in dist_cases {
            let cfg_c = GarchConfig {
                mean: MeanSpec::Constant,
                vol: VolSpec::Garch { p: 1, q: 1 },
                dist,
                max_iter: 100,
            };
            let mut p_c = vec![0.07, 0.06, 0.11, 0.81];
            p_c.extend_from_slice(d_p);
            verify_analytic_grad_vs_fd(
                &y,
                &[],
                1,
                true,
                &cfg_c,
                &p_c,
                &format!("GARCH(1,1)-Const-{d_name}"),
            );

            let cfg_z = GarchConfig {
                mean: MeanSpec::Zero,
                vol: VolSpec::Garch { p: 1, q: 1 },
                dist,
                max_iter: 100,
            };
            let mut p_z = vec![0.06, 0.11, 0.81];
            p_z.extend_from_slice(d_p);
            verify_analytic_grad_vs_fd(
                &y,
                &[],
                0,
                false,
                &cfg_z,
                &p_z,
                &format!("GARCH(1,1)-Zero-{d_name}"),
            );

            if matches!(dist, InnovationDist::Normal | InnovationDist::StudentT) {
                for &(is_const, cfg, params) in &[
                    (true, &cfg_c, p_c.as_slice()),
                    (false, &cfg_z, p_z.as_slice()),
                ] {
                    let k_mean = usize::from(is_const);
                    let data = GarchData {
                        y: &y,
                        x_rm: &[],
                        k_mean,
                        is_pure_const: is_const,
                        config: cfg,
                        n_vol: 3,
                        n_params: params.len(),
                        backcast,
                    };
                    let mut sc = GarchScratch::new(&data);
                    let mut g_fast = vec![0.0_f64; params.len()];
                    let mut g_gen = vec![0.0_f64; params.len()];
                    let v_fast = eval_nll_and_grad(&data, params, &mut sc, &mut g_fast).unwrap();
                    let v_gen =
                        eval_garch_analytic(&data, params, &mut sc, Some(&mut g_gen), None, None)
                            .unwrap();
                    assert!(
                        (v_fast - v_gen).abs() / v_gen.abs().max(1.0) < 1e-11,
                        "fast vs general value mismatch ({d_name}, const={is_const}): {v_fast} vs {v_gen}"
                    );
                    assert_grad_close(
                        &g_fast,
                        &g_gen,
                        1e-11,
                        &format!("fast vs general grad ({d_name}, const={is_const})"),
                    );
                }
            }
        }

        // 2. Multi-lag GARCH(2,1) with ARX(2) mean + StudentT
        let (y_arx, x_arx, _) = build_mean_design(&y, None, &MeanSpec::Arx { lags: 2 }).unwrap();
        let mut x_rm_arx = Vec::with_capacity(y_arx.len() * 3);
        for r in 0..y_arx.len() {
            for c in 0..3 {
                x_rm_arx.push(x_arx[(r, c)]);
            }
        }
        let cfg_g21 = GarchConfig {
            mean: MeanSpec::Arx { lags: 2 },
            vol: VolSpec::Garch { p: 2, q: 1 },
            dist: InnovationDist::StudentT,
            max_iter: 100,
        };
        verify_analytic_grad_vs_fd(
            &y_arx,
            &x_rm_arx,
            3,
            false,
            &cfg_g21,
            &[0.05, 0.12, -0.04, 0.06, 0.07, 0.05, 0.78, 6.5],
            "AR(2)-GARCH(2,1)-StudentT",
        );

        // 3. ARCH(2)-GED
        let cfg_arch = GarchConfig {
            mean: MeanSpec::Constant,
            vol: VolSpec::Arch { q: 2 },
            dist: InnovationDist::Ged,
            max_iter: 100,
        };
        verify_analytic_grad_vs_fd(
            &y,
            &[],
            1,
            true,
            &cfg_arch,
            &[0.07, 0.45, 0.18, 0.12, 1.6],
            "ARCH(2)-GED",
        );

        // 4. GJR-GARCH(1,1,1) with Normal and HansenSkewT, plus o > p and o < p
        for &(dist, d_p, d_name) in &[
            (InnovationDist::Normal, &[][..], "Normal"),
            (InnovationDist::HansenSkewT, &[7.5, -0.18][..], "SkewT"),
        ] {
            let cfg_gjr = GarchConfig {
                mean: MeanSpec::Constant,
                vol: VolSpec::GjrGarch { p: 1, o: 1, q: 1 },
                dist,
                max_iter: 100,
            };
            let mut p = vec![0.07, 0.05, 0.06, 0.08, 0.80];
            p.extend_from_slice(d_p);
            verify_analytic_grad_vs_fd(
                &y,
                &[],
                1,
                true,
                &cfg_gjr,
                &p,
                &format!("GJR(1,1,1)-{d_name}"),
            );
        }
        verify_analytic_grad_vs_fd(
            &y,
            &[],
            1,
            true,
            &GarchConfig {
                mean: MeanSpec::Constant,
                vol: VolSpec::GjrGarch { p: 1, o: 2, q: 1 },
                dist: InnovationDist::StudentT,
                max_iter: 100,
            },
            &[0.07, 0.05, 0.06, 0.05, 0.04, 0.78, 7.0],
            "GJR(1,2,1)-StudentT",
        );
        verify_analytic_grad_vs_fd(
            &y,
            &[],
            1,
            true,
            &GarchConfig {
                mean: MeanSpec::Constant,
                vol: VolSpec::GjrGarch { p: 2, o: 1, q: 1 },
                dist: InnovationDist::StudentT,
                max_iter: 100,
            },
            &[0.07, 0.05, 0.06, 0.04, 0.05, 0.78, 7.0],
            "GJR(2,1,1)-StudentT",
        );

        // 5. TARCH(1,1,1)-StudentT
        let cfg_tarch = GarchConfig {
            mean: MeanSpec::Constant,
            vol: VolSpec::Tarch { p: 1, o: 1, q: 1 },
            dist: InnovationDist::StudentT,
            max_iter: 100,
        };
        verify_analytic_grad_vs_fd(
            &y,
            &[],
            1,
            true,
            &cfg_tarch,
            &[0.07, 0.06, 0.07, 0.06, 0.82, 8.0],
            "TARCH(1,1,1)-StudentT",
        );

        // 6. EGARCH(1,1,1) (Normal & StudentT) and multi-lag EGARCH(2,1,1)-AR(1)-SkewT
        for &(dist, d_p, d_name) in &[
            (InnovationDist::Normal, &[][..], "Normal"),
            (InnovationDist::StudentT, &[6.5][..], "StudentT"),
        ] {
            let cfg_eg = GarchConfig {
                mean: MeanSpec::Constant,
                vol: VolSpec::Egarch { p: 1, o: 1, q: 1 },
                dist,
                max_iter: 100,
            };
            let mut p = vec![0.07, -0.02, 0.16, -0.07, 0.91];
            p.extend_from_slice(d_p);
            verify_analytic_grad_vs_fd(
                &y,
                &[],
                1,
                true,
                &cfg_eg,
                &p,
                &format!("EGARCH(1,1,1)-{d_name}"),
            );
        }
        let (y_ar1, x_ar1, _) = build_mean_design(&y, None, &MeanSpec::Arx { lags: 1 }).unwrap();
        let mut x_rm_ar1 = Vec::with_capacity(y_ar1.len() * 2);
        for r in 0..y_ar1.len() {
            for c in 0..2 {
                x_rm_ar1.push(x_ar1[(r, c)]);
            }
        }
        let cfg_eg211 = GarchConfig {
            mean: MeanSpec::Arx { lags: 1 },
            vol: VolSpec::Egarch { p: 2, o: 1, q: 1 },
            dist: InnovationDist::HansenSkewT,
            max_iter: 100,
        };
        verify_analytic_grad_vs_fd(
            &y_ar1,
            &x_rm_ar1,
            2,
            false,
            &cfg_eg211,
            &[0.05, 0.08, -0.03, 0.12, 0.05, -0.06, 0.88, 7.0, -0.15],
            "AR(1)-EGARCH(2,1,1)-SkewT",
        );

        // 7. APARCH(1,1,1) (Normal & StudentT, verifying delta derivative)
        for &(dist, d_p, d_name) in &[
            (InnovationDist::Normal, &[][..], "Normal"),
            (InnovationDist::StudentT, &[8.0][..], "StudentT"),
        ] {
            let cfg_ap = GarchConfig {
                mean: MeanSpec::Constant,
                vol: VolSpec::Aparch { p: 1, o: 1, q: 1 },
                dist,
                max_iter: 100,
            };
            let mut p = vec![0.07, 0.06, 0.09, 0.20, 0.82, 1.65];
            p.extend_from_slice(d_p);
            verify_analytic_grad_vs_fd(
                &y,
                &[],
                1,
                true,
                &cfg_ap,
                &p,
                &format!("APARCH(1,1,1)-{d_name}"),
            );
        }

        // 8. EWMA(0.94)-StudentT
        let cfg_ew = GarchConfig {
            mean: MeanSpec::Constant,
            vol: VolSpec::Ewma { lambda: 0.94 },
            dist: InnovationDist::StudentT,
            max_iter: 100,
        };
        verify_analytic_grad_vs_fd(
            &y,
            &[],
            1,
            true,
            &cfg_ew,
            &[0.07, 7.0],
            "EWMA(0.94)-StudentT",
        );

        // 9. Verify GarchParamMap roundtrip and transformed chain_grad vs central FD
        let map_cases: &[(VolSpec, InnovationDist, &[f64], &str)] = &[
            (
                VolSpec::Garch { p: 1, q: 1 },
                InnovationDist::StudentT,
                &[0.07, 0.05, 0.09, 0.86, 7.0],
                "Map-GARCH11-t",
            ),
            (
                VolSpec::GjrGarch { p: 1, o: 1, q: 1 },
                InnovationDist::HansenSkewT,
                &[0.07, 0.05, 0.06, 0.08, 0.80, 7.5, -0.2],
                "Map-GJR111-skewt",
            ),
            (
                VolSpec::GjrGarch { p: 1, o: 2, q: 1 },
                InnovationDist::StudentT,
                &[0.07, 0.05, 0.06, 0.05, 0.04, 0.78, 7.0],
                "Map-GJR121-t",
            ),
            (
                VolSpec::GjrGarch { p: 2, o: 1, q: 1 },
                InnovationDist::StudentT,
                &[0.07, 0.05, 0.06, 0.04, 0.05, 0.78, 7.0],
                "Map-GJR211-t",
            ),
            (
                VolSpec::Arch { q: 2 },
                InnovationDist::Ged,
                &[0.07, 0.4, 0.15, 0.12, 1.5],
                "Map-ARCH2-ged",
            ),
            (
                VolSpec::Aparch { p: 1, o: 1, q: 1 },
                InnovationDist::StudentT,
                &[0.07, 0.06, 0.09, 0.2, 0.82, 1.7, 8.0],
                "Map-APARCH111-t",
            ),
        ];
        for &(vol, dist, nat0, label) in map_cases {
            let n_vol = vol_param_names(vol).unwrap().len();
            let cfg = GarchConfig {
                mean: MeanSpec::Constant,
                vol,
                dist,
                max_iter: 100,
            };
            let map = GarchParamMap {
                k_mean: 1,
                vol,
                n_vol,
                dist,
            };
            let u0 = map.to_opt(nat0);
            let mut nat_rt = vec![0.0_f64; nat0.len()];
            map.to_nat(&u0, &mut nat_rt);
            for (j, (&a, &b)) in nat0.iter().zip(nat_rt.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-12,
                    "{label}[{j}] roundtrip mismatch: {a} vs {b}"
                );
            }

            let data = GarchData {
                y: &y,
                x_rm: &[],
                k_mean: 1,
                is_pure_const: true,
                config: &cfg,
                n_vol,
                n_params: nat0.len(),
                backcast,
            };
            let mut sc = GarchScratch::new(&data);
            let mut g_nat = vec![0.0_f64; nat0.len()];
            let mut g_u_ana = vec![0.0_f64; nat0.len()];
            eval_nll_and_grad(&data, &nat_rt, &mut sc, &mut g_nat).unwrap();
            map.chain_grad(&nat_rt, &g_nat, &mut g_u_ana);

            let mut g_u_fd = vec![0.0_f64; nat0.len()];
            let mut u_work = u0.clone();
            let mut nat_tmp = vec![0.0_f64; nat0.len()];
            for (j, slot) in g_u_fd.iter_mut().enumerate() {
                let h = 1e-6 * u0[j].abs().max(1.0);
                u_work[j] = u0[j] + h;
                map.to_nat(&u_work, &mut nat_tmp);
                let fp = eval_nll_value(&data, &nat_tmp, &mut sc).unwrap();
                u_work[j] = u0[j] - h;
                map.to_nat(&u_work, &mut nat_tmp);
                let fm = eval_nll_value(&data, &nat_tmp, &mut sc).unwrap();
                u_work[j] = u0[j];
                *slot = (fp - fm) / (2.0 * h);
            }
            assert_grad_close(&g_u_ana, &g_u_fd, 1e-7, label);
        }
    }

    #[test]
    fn analytic_score_meat_and_hessian_match_finite_differences() {
        let y = synthetic_smooth_series(200, 777);
        let cfg = GarchConfig {
            mean: MeanSpec::Constant,
            vol: VolSpec::Garch { p: 1, q: 1 },
            dist: InnovationDist::StudentT,
            max_iter: 200,
        };
        let backcast = ewma_backcast_shifted(&y, mean_slice(&y));
        let params = [0.05, 0.05, 0.09, 0.85, 7.0];
        let data = GarchData {
            y: &y,
            x_rm: &[],
            k_mean: 1,
            is_pure_const: true,
            config: &cfg,
            n_vol: 3,
            n_params: 5,
            backcast,
        };
        let mut sc = GarchScratch::new(&data);
        let mut g0 = vec![0.0_f64; 5];
        let mut meat_ana = Mat::<f64>::zeros(5, 5);
        let mut full = GarchFullOut {
            ll_vec: Vec::new(),
            resid: Vec::new(),
            h: Vec::new(),
        };
        eval_garch_analytic(
            &data,
            &params,
            &mut sc,
            Some(&mut g0),
            Some(&mut meat_ana),
            Some(&mut full),
        )
        .unwrap();

        // Compare outer-product score matrix against central FD per-observation scores.
        let mut scores_fd = Mat::<f64>::zeros(y.len(), 5);
        let mut work = params;
        let mut fp = GarchFullOut {
            ll_vec: Vec::new(),
            resid: Vec::new(),
            h: Vec::new(),
        };
        let mut fm = GarchFullOut {
            ll_vec: Vec::new(),
            resid: Vec::new(),
            h: Vec::new(),
        };
        for (j, &pj) in params.iter().enumerate() {
            let h = 1e-6 * pj.abs().max(0.25);
            work[j] = pj + h;
            eval_garch_analytic(&data, &work, &mut sc, None, None, Some(&mut fp)).unwrap();
            work[j] = pj - h;
            eval_garch_analytic(&data, &work, &mut sc, None, None, Some(&mut fm)).unwrap();
            work[j] = pj;
            for (t, (&lp, &lm)) in fp.ll_vec.iter().zip(fm.ll_vec.iter()).enumerate() {
                scores_fd[(t, j)] = (lp - lm) / (2.0 * h);
            }
        }
        let meat_fd = gram_xtx(scores_fd.as_ref()).unwrap();
        for i in 0..5 {
            for j in 0..5 {
                let denom = meat_fd[(i, j)].abs().max(1.0);
                let rel = (meat_ana[(i, j)] - meat_fd[(i, j)]).abs() / denom;
                assert!(
                    rel < 1e-5,
                    "meat[{i},{j}] mismatch: ana={}, fd={}, rel={rel:.3e}",
                    meat_ana[(i, j)],
                    meat_fd[(i, j)]
                );
            }
        }

        // Compare central-diff-of-analytic-gradient Hessian against 2nd-order scalar FD Hessian.
        let h_ana = analytic_hessian_from_grad(&data, &params, &g0, &mut sc).unwrap();
        struct ScalarCheck<'a> {
            data: &'a GarchData<'a>,
        }
        impl ScalarObjective for ScalarCheck<'_> {
            fn value(&self, p: &[f64]) -> SoResult<f64> {
                let mut s = GarchScratch::empty();
                eval_nll_value(self.data, p, &mut s)
                    .ok_or_else(|| SoError::NumericalInstability("invalid".to_owned()))
            }
        }
        let scalar_check = ScalarCheck { data: &data };
        let fd_obj = FiniteDiffObjective::new(&scalar_check);
        let h_fd = fd_obj.hessian(&params).unwrap();
        for i in 0..5 {
            for j in 0..5 {
                let denom = h_fd[(i, j)].abs().max(1.0);
                let rel = (h_ana[(i, j)] - h_fd[(i, j)]).abs() / denom;
                assert!(
                    rel < 1e-3,
                    "hessian[{i},{j}] mismatch: ana={}, fd={}, rel={rel:.3e}",
                    h_ana[(i, j)],
                    h_fd[(i, j)]
                );
            }
        }
    }

    #[test]
    fn adversarial_high_persistence_and_extreme_nu_stability() {
        // 1. Gradient accuracy right at high persistence (alpha + beta = 0.999) and extreme nu.
        let y_grad = synthetic_smooth_series(150, 9001);
        let cfg_t = GarchConfig {
            mean: MeanSpec::Constant,
            vol: VolSpec::Garch { p: 1, q: 1 },
            dist: InnovationDist::StudentT,
            max_iter: 300,
        };
        verify_analytic_grad_vs_fd(
            &y_grad,
            &[],
            1,
            true,
            &cfg_t,
            &[0.03, 0.002, 0.050, 0.949, 6.0],
            "GARCH(1,1)-t high persistence 0.999",
        );
        verify_analytic_grad_vs_fd(
            &y_grad,
            &[],
            1,
            true,
            &cfg_t,
            &[0.03, 0.05, 0.09, 0.85, 2.08],
            "GARCH(1,1)-t extreme heavy tail nu=2.08",
        );
        verify_analytic_grad_vs_fd(
            &y_grad,
            &[],
            1,
            true,
            &cfg_t,
            &[0.03, 0.05, 0.09, 0.85, 400.0],
            "GARCH(1,1)-t extreme light tail nu=400",
        );

        // 2. End-to-end fit on near-IGARCH high-persistence Student-t series (alpha + beta = 0.996).
        let mut rng = SoRng::seed(4242);
        let t_dist6 = StudentT::with_loc_scale(6.0, 0.0, (4.0_f64 / 6.0).sqrt()).unwrap();
        let n_hp = 2000;
        let mut y_hp = Vec::with_capacity(n_hp);
        let mut h = 0.5_f64;
        for _ in 0..n_hp {
            let e = h.sqrt() * t_dist6.sample(&mut rng);
            y_hp.push(0.01 + e);
            h = 0.002 + 0.048 * e * e + 0.948 * h;
        }
        let fit_hp = GarchModel::fit(&y_hp, &cfg_t).unwrap();
        assert!(fit_hp.log_likelihood.is_finite());
        let pers_hp = fit_hp.vol_params[1] + fit_hp.vol_params[2];
        assert!(
            (0.95..0.9999).contains(&pers_hp),
            "high-persistence fit pers={pers_hp}"
        );
        assert!(
            fit_hp
                .robust_std_errors
                .iter()
                .all(|&s| s.is_finite() && s > 0.0)
        );

        // 3. End-to-end fit on ultra-heavy-tailed Student-t (nu = 2.4) and Gaussian (nu -> inf).
        let t_heavy = StudentT::with_loc_scale(2.4, 0.0, (0.4_f64 / 2.4).sqrt()).unwrap();
        let mut y_heavy = Vec::with_capacity(1500);
        let mut h_hv = 1.0_f64;
        for _ in 0..1500 {
            let e = h_hv.sqrt() * t_heavy.sample(&mut rng);
            y_heavy.push(0.02 + e);
            h_hv = 0.05 + 0.08 * e * e + 0.87 * h_hv;
        }
        let fit_hv = GarchModel::fit(&y_heavy, &cfg_t).unwrap();
        assert!(fit_hv.log_likelihood.is_finite());
        assert!(
            (2.05..5.0).contains(&fit_hv.dist_params[0]),
            "heavy-tail nu={}",
            fit_hv.dist_params[0]
        );
        assert!(
            fit_hv
                .robust_std_errors
                .iter()
                .all(|&s| s.is_finite() && s > 0.0)
        );

        let mut y_gauss = Vec::with_capacity(1200);
        let mut h_g = 1.0_f64;
        for _ in 0..1200 {
            let e = h_g.sqrt() * rng.standard_normal();
            y_gauss.push(0.02 + e);
            h_g = 0.05 + 0.09 * e * e + 0.86 * h_g;
        }
        let fit_g = GarchModel::fit(&y_gauss, &cfg_t).unwrap();
        assert!(fit_g.log_likelihood.is_finite());
        assert!(
            (15.0..=500.0).contains(&fit_g.dist_params[0]),
            "Gaussian data Student-t nu={}",
            fit_g.dist_params[0]
        );
        assert!(fit_g.robust_std_errors.iter().all(|&s| s.is_finite()));
    }

    #[test]
    fn benchmark_workload_garch11_student_t_5k_accuracy() {
        let mut rng = SoRng::seed(202_605);
        let t_dist = StudentT::with_loc_scale(7.0, 0.0, (5.0_f64 / 7.0).sqrt()).unwrap();
        let t_len = 5000;
        let mut y = Vec::with_capacity(t_len);
        let mut h = 1.0_f64;
        for _ in 0..t_len {
            let e = h.sqrt() * t_dist.sample(&mut rng);
            y.push(0.03 + e);
            h = 0.04 + 0.09 * e * e + 0.87 * h;
        }

        let cfg = GarchConfig {
            mean: MeanSpec::Constant,
            vol: VolSpec::Garch { p: 1, q: 1 },
            dist: InnovationDist::StudentT,
            max_iter: 300,
        };
        let fit = GarchModel::fit(&y, &cfg).unwrap();
        assert!(fit.converged, "GARCH(1,1)-t T=5000 failed to converge");
        assert!(fit.log_likelihood.is_finite());
        assert!((fit.params[0] - 0.03).abs() < 0.06, "mu={}", fit.params[0]);
        assert!(
            (fit.params[1] - 0.04).abs() < 0.03,
            "omega={}",
            fit.params[1]
        );
        assert!(
            (fit.params[2] - 0.09).abs() < 0.04,
            "alpha={}",
            fit.params[2]
        );
        assert!(
            (fit.params[3] - 0.87).abs() < 0.05,
            "beta={}",
            fit.params[3]
        );
        assert!((fit.params[4] - 7.0).abs() < 2.0, "nu={}", fit.params[4]);
        assert!(
            fit.robust_std_errors
                .iter()
                .all(|&s| s.is_finite() && s > 0.0)
        );
        assert!(
            fit.classical_std_errors
                .iter()
                .all(|&s| s.is_finite() && s > 0.0)
        );
        for i in 0..5 {
            for j in 0..5 {
                assert!(
                    (fit.vcov_robust[(i, j)] - fit.vcov_robust[(j, i)]).abs() < 1e-12,
                    "vcov_robust not symmetric"
                );
                assert!(
                    (fit.vcov_classical[(i, j)] - fit.vcov_classical[(j, i)]).abs() < 1e-12,
                    "vcov_classical not symmetric"
                );
            }
        }
    }
}
