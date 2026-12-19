//! Financial volatility & GARCH family matching Kevin Sheppard's `arch` ecosystem:
//! mean models (`Zero`, `Constant`, `Arx`, `Harx`), conditional volatility processes
//! (`Arch`, `Garch`, `GjrGarch`, `Tarch`, `Egarch`, `Aparch`, `Figarch`, `Ewma`),
//! unit-variance innovations (`Normal`, `StudentT`, `HansenSkewT`, `Ged`),
//! Bollerslev–Wooldridge (1992) QML robust sandwich inference, analytic / simulation /
//! bootstrap multi-step volatility forecasting, Engle (2002) two-step DCC-GARCH,
//! and high-frequency realized volatility estimators & BNS jump tests.

use std::f64::consts::PI;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, VcovKind, validate_finite_slice};
use so_dist::{ContinuousDist, GeneralizedError, HansenSkewT, Normal, StudentT};
use so_linalg::{CholeskySolver, Mat, MatRef, col_ref_from_slice, validate_finite_mat};
use so_optim::{
    Bounds, FiniteDiffObjective, LbfgsConfig, NelderMeadConfig, OptimConfig, ScalarObjective,
    TwiceDiffObjective, minimize_lbfgs, minimize_lbfgs_b, nelder_mead,
};
use so_reg::{OlsModel, VcovRequest, compute_sandwich_vcov};
use so_special::{NeumaierSum, lgamma, norm_sf};

use crate::utils::{
    EquilibratedCholesky, SQRT_2_OVER_PI, exact_pow2_scale, info_criteria, invert_symmetric_safe,
    mean_slice, quad_aba_t, serde_mat, serde_vec_mat, symmetrize, validate_series, variance_slice,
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

/// Evaluate conditional variance sequence $\sigma_0^2, \dots, \sigma_{T-1}^2$ for any [`VolSpec`].
/// Returns `None` if positivity or stationarity constraints are violated.
fn compute_variance_path(
    resid: &[f64],
    vol_spec: VolSpec,
    vol_params: &[f64],
    backcast: f64,
) -> Option<Vec<f64>> {
    let n = resid.len();
    let mut h = vec![backcast; n];
    let eps_floor = 1e-12 * backcast.max(1e-8);

    match vol_spec {
        VolSpec::Arch { q } => {
            let omega = vol_params[0];
            let alphas = &vol_params[1..=q];
            let sum_a: f64 = alphas.iter().sum();
            if omega <= 0.0 || alphas.iter().any(|&a| a < 0.0) || sum_a >= 0.9999 {
                return None;
            }
            for t in 0..n {
                let mut ht = omega;
                for (i, &ai) in alphas.iter().enumerate() {
                    let e2 = if t > i {
                        let e = resid[t - 1 - i];
                        e * e
                    } else {
                        backcast
                    };
                    ht += ai * e2;
                }
                if !ht.is_finite() || ht <= eps_floor {
                    return None;
                }
                h[t] = ht;
            }
        }
        VolSpec::Garch { p, q } => {
            let omega = vol_params[0];
            let alphas = &vol_params[1..=p];
            let betas = &vol_params[(1 + p)..(1 + p + q)];
            let pers: f64 = alphas.iter().sum::<f64>() + betas.iter().sum::<f64>();
            if omega <= 0.0
                || alphas.iter().any(|&a| a < 0.0)
                || betas.iter().any(|&b| b < 0.0)
                || pers >= 0.9999
            {
                return None;
            }
            for t in 0..n {
                let mut ht = omega;
                for (i, &ai) in alphas.iter().enumerate() {
                    let e2 = if t > i {
                        let e = resid[t - 1 - i];
                        e * e
                    } else {
                        backcast
                    };
                    ht += ai * e2;
                }
                for (j, &bj) in betas.iter().enumerate() {
                    let h_lag = if t > j { h[t - 1 - j] } else { backcast };
                    ht += bj * h_lag;
                }
                if !ht.is_finite() || ht <= eps_floor {
                    return None;
                }
                h[t] = ht;
            }
        }
        VolSpec::GjrGarch { p, o, q } => {
            let omega = vol_params[0];
            let alphas = &vol_params[1..=p];
            let gammas = &vol_params[(1 + p)..(1 + p + o)];
            let betas = &vol_params[(1 + p + o)..(1 + p + o + q)];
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
            if pers >= 0.9999 {
                return None;
            }
            for t in 0..n {
                let mut ht = omega;
                for (i, &ai) in alphas.iter().enumerate() {
                    let e2 = if t > i {
                        let e = resid[t - 1 - i];
                        e * e
                    } else {
                        backcast
                    };
                    ht += ai * e2;
                }
                for (k, &gk) in gammas.iter().enumerate() {
                    let term = if t > k {
                        let e = resid[t - 1 - k];
                        if e < 0.0 { e * e } else { 0.0 }
                    } else {
                        0.5 * backcast
                    };
                    ht += gk * term;
                }
                for (j, &bj) in betas.iter().enumerate() {
                    let h_lag = if t > j { h[t - 1 - j] } else { backcast };
                    ht += bj * h_lag;
                }
                if !ht.is_finite() || ht <= eps_floor {
                    return None;
                }
                h[t] = ht;
            }
        }
        VolSpec::Tarch { p, o, q } => {
            let omega = vol_params[0];
            let alphas = &vol_params[1..=p];
            let gammas = &vol_params[(1 + p)..(1 + p + o)];
            let betas = &vol_params[(1 + p + o)..(1 + p + o + q)];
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
            if pers >= 0.9999 {
                return None;
            }
            let sd0 = backcast.sqrt();
            let mut s = vec![sd0; n];
            for t in 0..n {
                let mut st = omega;
                for (i, &ai) in alphas.iter().enumerate() {
                    let abs_e = if t > i {
                        resid[t - 1 - i].abs()
                    } else {
                        sd0 * SQRT_2_OVER_PI
                    };
                    st += ai * abs_e;
                }
                for (k, &gk) in gammas.iter().enumerate() {
                    let term = if t > k {
                        let e = resid[t - 1 - k];
                        if e < 0.0 { -e } else { 0.0 }
                    } else {
                        0.5 * sd0 * SQRT_2_OVER_PI
                    };
                    st += gk * term;
                }
                for (j, &bj) in betas.iter().enumerate() {
                    let s_lag = if t > j { s[t - 1 - j] } else { sd0 };
                    st += bj * s_lag;
                }
                if !st.is_finite() || st <= 1e-8 {
                    return None;
                }
                s[t] = st;
                h[t] = st * st;
            }
        }
        VolSpec::Egarch { p, o, q } => {
            let omega = vol_params[0];
            let alphas = &vol_params[1..=p];
            let gammas = &vol_params[(1 + p)..(1 + p + o)];
            let betas = &vol_params[(1 + p + o)..(1 + p + o + q)];
            if betas.iter().sum::<f64>().abs() >= 0.999 {
                return None;
            }
            let log_h0 = backcast.ln();
            let mut log_h = vec![log_h0; n];
            let mut z_hist = vec![0.0_f64; n];
            for t in 0..n {
                let mut lht = omega;
                for (i, &ai) in alphas.iter().enumerate() {
                    if t > i {
                        lht += ai * (z_hist[t - 1 - i].abs() - SQRT_2_OVER_PI);
                    }
                }
                for (k, &gk) in gammas.iter().enumerate() {
                    if t > k {
                        lht += gk * z_hist[t - 1 - k];
                    }
                }
                for (j, &bj) in betas.iter().enumerate() {
                    let lh_lag = if t > j { log_h[t - 1 - j] } else { log_h0 };
                    lht += bj * lh_lag;
                }
                if !lht.is_finite() || !(-30.0..=30.0).contains(&lht) {
                    return None;
                }
                log_h[t] = lht;
                let ht = lht.exp();
                h[t] = ht;
                z_hist[t] = resid[t] / ht.sqrt();
            }
        }
        VolSpec::Aparch { p, o, q } => {
            let omega = vol_params[0];
            let alphas = &vol_params[1..=p];
            let gammas = &vol_params[(1 + p)..(1 + p + o)];
            let betas = &vol_params[(1 + p + o)..(1 + p + o + q)];
            let delta = vol_params[1 + p + o + q];
            if omega <= 0.0
                || alphas.iter().any(|&a| a < 0.0)
                || betas.iter().any(|&b| b < 0.0)
                || gammas.iter().any(|&g| g.abs() >= 0.999)
                || !(0.2..=4.0).contains(&delta)
            {
                return None;
            }
            let sd_d0 = backcast.powf(0.5 * delta);
            let mut sd_d = vec![sd_d0; n];
            for t in 0..n {
                let mut val = omega;
                for (i, &ai) in alphas.iter().enumerate() {
                    let gi = gammas.get(i).copied().unwrap_or(0.0);
                    let shock = if t > i {
                        let e = resid[t - 1 - i];
                        (e.abs() - gi * e).max(0.0).powf(delta)
                    } else {
                        sd_d0
                    };
                    val += ai * shock;
                }
                for (j, &bj) in betas.iter().enumerate() {
                    let lag_val = if t > j { sd_d[t - 1 - j] } else { sd_d0 };
                    val += bj * lag_val;
                }
                if !val.is_finite() || val <= 1e-14 {
                    return None;
                }
                sd_d[t] = val;
                h[t] = val.powf(2.0 / delta);
            }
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
            if omega <= 0.0 || beta >= 0.999 {
                return None;
            }
            let lam = figarch_weights(phi, d, beta, d_trunc)?;
            let base = omega / (1.0 - beta);
            let e2: Vec<f64> = resid.iter().map(|&e| e * e).collect();
            for t in 0..n {
                let mut ht = base;
                for (k_idx, &lk) in lam.iter().enumerate() {
                    let lag = k_idx + 1;
                    let e2_lag = if t >= lag { e2[t - lag] } else { backcast };
                    ht += lk * e2_lag;
                }
                if !ht.is_finite() || ht <= eps_floor {
                    return None;
                }
                h[t] = ht;
            }
        }
        VolSpec::Ewma { lambda } => {
            let om = 1.0 - lambda;
            h[0] = backcast;
            for t in 1..n {
                let e = resid[t - 1];
                let ht = om * e * e + lambda * h[t - 1];
                if !ht.is_finite() || ht <= eps_floor {
                    return None;
                }
                h[t] = ht;
            }
        }
    }

    Some(h)
}

/// Per-observation log-likelihoods, residuals, variances, and backcast variance.
type GarchLogLikEval = (Vec<f64>, Vec<f64>, Vec<f64>, f64);

/// Per-coordinate box constraint bounds `(lower, upper)`.
type BoxBounds = Vec<(Option<f64>, Option<f64>)>;

/// Evaluate per-observation log-likelihood vector `ell_0..ell_{T-1}` for `(y_eff, x_mean)` and `params`.
fn garch_loglik_contributions(
    y_eff: &[f64],
    x_mean: MatRef<'_, f64>,
    config: &GarchConfig,
    params: &[f64],
    n_vol: usize,
) -> Option<GarchLogLikEval> {
    let n = y_eff.len();
    let k_mean = x_mean.ncols();
    let mean_p = &params[..k_mean];
    let vol_p = &params[k_mean..(k_mean + n_vol)];
    let dist_p = &params[(k_mean + n_vol)..];

    let mut resid = Vec::with_capacity(n);
    for (t, &yt) in y_eff.iter().enumerate() {
        let mut mu = 0.0_f64;
        for (j, &mj) in mean_p.iter().enumerate() {
            mu += x_mean[(t, j)] * mj;
        }
        resid.push(yt - mu);
    }

    let backcast = ewma_backcast(&resid);
    let h = compute_variance_path(&resid, config.vol, vol_p, backcast)?;

    let mut ll_vec = Vec::with_capacity(n);
    match config.dist {
        InnovationDist::Normal => {
            let norm = Normal::new(0.0, 1.0).ok()?;
            for (&et, &ht) in resid.iter().zip(h.iter()) {
                let sd = ht.sqrt();
                let z = et / sd;
                let lp = norm.log_pdf(z) - 0.5 * ht.ln();
                if !lp.is_finite() {
                    return None;
                }
                ll_vec.push(lp);
            }
        }
        InnovationDist::StudentT => {
            let nu = dist_p[0];
            if !(2.05..=500.0).contains(&nu) {
                return None;
            }
            let scale = ((nu - 2.0) / nu).sqrt();
            let dist = StudentT::with_loc_scale(nu, 0.0, scale).ok()?;
            for (&et, &ht) in resid.iter().zip(h.iter()) {
                let z = et / ht.sqrt();
                let lp = dist.log_pdf(z) - 0.5 * ht.ln();
                if !lp.is_finite() {
                    return None;
                }
                ll_vec.push(lp);
            }
        }
        InnovationDist::HansenSkewT => {
            let nu = dist_p[0];
            let lam = dist_p[1];
            if !(2.05..=500.0).contains(&nu) || !(-0.98..=0.98).contains(&lam) {
                return None;
            }
            let dist = HansenSkewT::new(nu, lam).ok()?;
            for (&et, &ht) in resid.iter().zip(h.iter()) {
                let z = et / ht.sqrt();
                let lp = dist.log_pdf(z) - 0.5 * ht.ln();
                if !lp.is_finite() {
                    return None;
                }
                ll_vec.push(lp);
            }
        }
        InnovationDist::Ged => {
            let beta = dist_p[0];
            if !(0.3..=10.0).contains(&beta) {
                return None;
            }
            let dist = GeneralizedError::unit_variance(beta).ok()?;
            for (&et, &ht) in resid.iter().zip(h.iter()) {
                let z = et / ht.sqrt();
                let lp = dist.log_pdf(z) - 0.5 * ht.ln();
                if !lp.is_finite() {
                    return None;
                }
                ll_vec.push(lp);
            }
        }
    }

    Some((ll_vec, resid, h, backcast))
}

/// Build scaled initial parameters & box bounds for unit-variance rescaled `y_scaled`.
fn init_scaled_garch_params(
    y_scaled: &[f64],
    x_scaled: MatRef<'_, f64>,
    config: &GarchConfig,
) -> (Vec<f64>, BoxBounds) {
    let k_mean = x_scaled.ncols();
    let mut x0 = Vec::new();
    let mut bounds: BoxBounds = Vec::new();

    // Mean warm start via OLS.
    if k_mean > 0 {
        let m_init = match OlsModel::fit(x_scaled, y_scaled, None) {
            Ok(fit) => fit.coefficients,
            Err(_) => {
                let mut v = vec![0.0; k_mean];
                v[0] = mean_slice(y_scaled);
                v
            }
        };
        for &v in &m_init {
            x0.push(v);
            bounds.push((None, None));
        }
    }

    // Volatility warm start on unit-variance scale (var ~ 1.0).
    match config.vol {
        VolSpec::Arch { q } => {
            x0.push(0.5);
            bounds.push((Some(1e-6), Some(100.0)));
            let a0 = 0.2 / (q as f64);
            for _ in 0..q {
                x0.push(a0);
                bounds.push((Some(1e-6), Some(0.999)));
            }
        }
        VolSpec::Garch { p, q } => {
            x0.push(0.05);
            bounds.push((Some(1e-6), Some(100.0)));
            let a0 = 0.08 / (p as f64);
            let b0 = if q > 0 { 0.85 / (q as f64) } else { 0.0 };
            for _ in 0..p {
                x0.push(a0);
                bounds.push((Some(1e-6), Some(0.999)));
            }
            for _ in 0..q {
                x0.push(b0);
                bounds.push((Some(1e-6), Some(0.999)));
            }
        }
        VolSpec::GjrGarch { p, o, q } | VolSpec::Tarch { p, o, q } => {
            x0.push(0.05);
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
            x0.push(0.0);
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
            x0.push(0.05);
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
            x0.push(0.05);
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

    // Distribution shape warm starts.
    match config.dist {
        InnovationDist::Normal => {}
        InnovationDist::StudentT => {
            x0.push(8.0);
            bounds.push((Some(2.08), Some(300.0)));
        }
        InnovationDist::HansenSkewT => {
            x0.push(8.0);
            bounds.push((Some(2.08), Some(300.0)));
            x0.push(-0.05);
            bounds.push((Some(-0.95), Some(0.95)));
        }
        InnovationDist::Ged => {
            x0.push(1.5);
            bounds.push((Some(0.35), Some(8.0)));
        }
    }

    (x0, bounds)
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
        let (y_eff, x_mean, mean_names) = build_mean_design(y, exog, &config.mean)?;
        let n_eff = y_eff.len();
        let k_mean = x_mean.ncols();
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

        let raw_sd = variance_slice(&y_eff, 1).sqrt();
        let raw_max_abs = y_eff.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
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
        let exog_start = match &config.mean {
            MeanSpec::Zero => 0,
            MeanSpec::Constant => 1,
            MeanSpec::Arx { lags } => 1 + *lags,
            MeanSpec::Harx { lags } => 1 + lags.len(),
        };
        let n_exog = k_mean.saturating_sub(exog_start);
        let mut exog_scales = Vec::with_capacity(n_exog);
        for ej in 0..n_exog {
            let c = exog_start + ej;
            let mut ss = 0.0_f64;
            for r in 0..n_eff {
                let v = x_mean[(r, c)];
                ss += v * v;
            }
            exog_scales.push(exact_pow2_scale((ss / (n_eff as f64)).sqrt()));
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

        let (x0, bounds_vec) = init_scaled_garch_params(&y_scaled, x_scaled.as_ref(), config);

        let (params_scaled, converged) = if n_params == 0 {
            (Vec::new(), true)
        } else {
            struct GarchObj<'a> {
                y: &'a [f64],
                x: MatRef<'a, f64>,
                config: &'a GarchConfig,
                n_vol: usize,
            }
            impl ScalarObjective for GarchObj<'_> {
                fn value(&self, p: &[f64]) -> SoResult<f64> {
                    match garch_loglik_contributions(self.y, self.x, self.config, p, self.n_vol) {
                        Some((ll_vec, _, _, _)) => {
                            let s = NeumaierSum::from_slice(&ll_vec).sum();
                            if s.is_finite() { Ok(-s) } else { Ok(1e30) }
                        }
                        None => Ok(1e30),
                    }
                }
            }

            let obj = GarchObj {
                y: &y_scaled,
                x: x_scaled.as_ref(),
                config,
                n_vol,
            };
            let fd = FiniteDiffObjective::new(&obj);
            let bounds = Bounds::new(bounds_vec)?;
            let lbfgs_cfg = LbfgsConfig {
                optim: OptimConfig {
                    max_iter: config.max_iter.max(20),
                    grad_tol: 1e-6,
                    f_tol: 1e-11,
                    x_tol: 1e-11,
                },
                ..LbfgsConfig::default()
            };

            match minimize_lbfgs_b(&fd, &x0, &bounds, &lbfgs_cfg) {
                Ok(res) if res.converged => (res.x, true),
                Ok(res) => {
                    let nm_cfg = NelderMeadConfig {
                        max_iter: Some(350 * n_params.max(1)),
                        f_tol: 1e-10,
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
                    let nm = nelder_mead(&obj, &x0, &NelderMeadConfig::default())?;
                    (nm.x, nm.converged)
                }
            }
        };

        let (ll_vec_s, residuals_s, h_path_s, backcast_s) =
            garch_loglik_contributions(&y_scaled, x_scaled.as_ref(), config, &params_scaled, n_vol)
                .ok_or_else(|| {
                    SoError::NumericalInstability(
                        "GarchModel::fit produced invalid terminal parameters".to_owned(),
                    )
                })?;

        let (params_nat, jac) = unscale_garch_params_and_jacobian(
            &params_scaled,
            k_mean,
            &config.mean,
            config.vol,
            scale,
            &exog_scales,
        );
        let log_likelihood = NeumaierSum::from_slice(&ll_vec_s).sum() - (n_eff as f64) * scale.ln();
        let residuals: Vec<f64> = residuals_s.iter().map(|&e| e * scale).collect();
        let conditional_volatility: Vec<f64> = h_path_s.iter().map(|&v| v.sqrt() * scale).collect();
        let standardized_residuals: Vec<f64> = residuals_s
            .iter()
            .zip(h_path_s.iter())
            .map(|(&e, &v)| e / v.sqrt())
            .collect();
        let backcast_variance = backcast_s * scale * scale;

        // Bollerslev–Wooldridge (1992) QML robust sandwich covariance evaluated in well-conditioned
        // equilibrated coordinates and transformed via the exact parameter Jacobian J.
        let (vcov_classical, vcov_robust) = if n_params == 0 {
            (Mat::<f64>::zeros(0, 0), Mat::<f64>::zeros(0, 0))
        } else {
            let mut scores = Mat::<f64>::zeros(n_eff, n_params);
            let step_base = f64::EPSILON.cbrt();
            let mut work = params_scaled.clone();
            for j in 0..n_params {
                let pj = params_scaled[j];
                let h_step = step_base * pj.abs().max(1e-4);
                work[j] = pj + h_step;
                let plus =
                    garch_loglik_contributions(&y_scaled, x_scaled.as_ref(), config, &work, n_vol)
                        .map(|t| t.0);
                work[j] = pj - h_step;
                let minus =
                    garch_loglik_contributions(&y_scaled, x_scaled.as_ref(), config, &work, n_vol)
                        .map(|t| t.0);
                work[j] = pj;

                match (plus, minus) {
                    (Some(lp), Some(lm)) => {
                        let inv_2h = 0.5 / h_step;
                        for t in 0..n_eff {
                            scores[(t, j)] = (lp[t] - lm[t]) * inv_2h;
                        }
                    }
                    (Some(lp), None) => {
                        let inv_h = 1.0 / h_step;
                        for t in 0..n_eff {
                            scores[(t, j)] = (lp[t] - ll_vec_s[t]) * inv_h;
                        }
                    }
                    (None, Some(lm)) => {
                        let inv_h = 1.0 / h_step;
                        for t in 0..n_eff {
                            scores[(t, j)] = (ll_vec_s[t] - lm[t]) * inv_h;
                        }
                    }
                    (None, None) => {}
                }
            }

            // Observed negative Hessian A = d^2 (-ell) / d theta_tilde d theta_tilde^T.
            struct ScaledNll<'a> {
                y: &'a [f64],
                x: MatRef<'a, f64>,
                config: &'a GarchConfig,
                n_vol: usize,
            }
            impl ScalarObjective for ScaledNll<'_> {
                fn value(&self, p: &[f64]) -> SoResult<f64> {
                    match garch_loglik_contributions(self.y, self.x, self.config, p, self.n_vol) {
                        Some((lv, _, _, _)) => Ok(-NeumaierSum::from_slice(&lv).sum()),
                        None => Err(SoError::NumericalInstability(
                            "out-of-domain Hessian evaluation in GARCH".to_owned(),
                        )),
                    }
                }
            }
            let scaled_obj = ScaledNll {
                y: &y_scaled,
                x: x_scaled.as_ref(),
                config,
                n_vol,
            };
            let fd_h = FiniteDiffObjective::new(&scaled_obj);
            let a_inv_s = match fd_h.hessian(&params_scaled) {
                Ok(h_mat) => invert_symmetric_safe(h_mat.as_ref())
                    .unwrap_or_else(|_| Mat::<f64>::zeros(n_params, n_params)),
                Err(_) => {
                    let opg = so_linalg::gram_xtx(scores.as_ref())?;
                    invert_symmetric_safe(opg.as_ref())
                        .unwrap_or_else(|_| Mat::<f64>::zeros(n_params, n_params))
                }
            };

            let df_r = (n_eff.saturating_sub(n_params)).max(1) as f64;
            let req = VcovRequest::new(VcovKind::HC0, df_r);
            let robust_s = compute_sandwich_vcov(a_inv_s.as_ref(), scores.as_ref(), &req)
                .unwrap_or_else(|_| a_inv_s.clone());
            (
                quad_aba_t(jac.as_ref(), a_inv_s.as_ref())?,
                quad_aba_t(jac.as_ref(), robust_s.as_ref())?,
            )
        };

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
                for i in 0..n {
                    let zi_prev = z_mat[(t - 1, i)];
                    for j in i..n {
                        let val = c0 * q_bar[(i, j)]
                            + a * zi_prev * z_mat[(t - 1, j)]
                            + b * q_cur[(i, j)];
                        q_cur[(i, j)] = val;
                        q_cur[(j, i)] = val;
                    }
                }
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
            symmetrize(&mut r_t);

            let chol = CholeskySolver::factor(r_t.as_ref()).ok()?;
            for (i, slot) in z_t.iter_mut().enumerate() {
                *slot = z_mat[(t, i)];
            }
            let whitened = chol.solve_lower(col_ref_from_slice(&z_t)).ok()?;
            let mut quad_r = 0.0_f64;
            let mut quad_i = 0.0_f64;
            for i in 0..n {
                quad_r += whitened[i] * whitened[i];
                quad_i += z_t[i] * z_t[i];
            }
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
        let mut q_bar = Mat::<f64>::zeros(n_assets, n_assets);
        let inv_t = 1.0 / (n_obs as f64);
        for i in 0..n_assets {
            for j in i..n_assets {
                let mut acc = 0.0_f64;
                for t in 0..n_obs {
                    acc += z_mat[(t, i)] * z_mat[(t, j)];
                }
                let val = acc * inv_t;
                q_bar[(i, j)] = val;
                q_bar[(j, i)] = val;
            }
        }
        symmetrize(&mut q_bar);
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
    let mut sum = NeumaierSum::new();
    for &r in returns {
        sum.add(r * r);
    }
    Ok(sum.sum())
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
        let mut gh = NeumaierSum::new();
        for t in h..n {
            gh.add(returns[t] * returns[t - h]);
        }
        rk += 2.0 * w * gh.sum();
    }
    Ok(rk.max(0.0))
}
