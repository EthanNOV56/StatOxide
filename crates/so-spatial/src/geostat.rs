//! Geostatistics and 2D FEM SPDE Matérn Gaussian Markov Random Fields:
//!
//! - Empirical semivariograms ([`empirical_variogram`]: Matheron & Cressie–Hawkins)
//!   and Cressie (1985) WLS parametric variogram fitting ([`fit_variogram`]: `Spherical`,
//!   `Exponential`, `Gaussian`, and `Matern { nu }` with exact small-$z$ guards across
//!   all $\nu > 0$ including $\nu = 1$).
//! - [`OrdinaryKriging`] and [`UniversalKriging`] with exact Dubrule (1983) $O(N^3)$-once
//!   block-inverse leave-one-out cross-validation (`loo_cv`).
//! - 2D triangular-mesh FEM SPDE Matérn ($\alpha = 2, \nu = 1$, Lindgren–Rue–Lindström 2011)
//!   precision assembly, barycentric observation projection, and exact sparse GMRF posterior
//!   inference via [`so_linalg::SparseCholesky`] and [`so_linalg::SparseSelInv`].

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{LN_2, PI};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{Predictable, SoError, SoResult, validate_finite_slice, validate_positive};
use so_linalg::{
    CholeskySolver, ColRef, Mat, MatRef, SparseCholesky, SparseCsc, SparseSelInv,
    SymbolicSparseCholesky, Workspace, map_error, validate_finite_mat,
};
use so_optim::{Bounds, DiffObjective, LbfgsConfig, ScalarObjective, minimize_lbfgs_b};
use so_special::{bessel_kve, lgamma, tgamma};

use crate::serde_util::serde_mat;
use crate::weights::{extract_flat_coords, sq_dist_slice};

/// Empirical semivariogram estimator family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VariogramEstimator {
    /// Classical Matheron (1962) method-of-moments semivariogram.
    #[default]
    Matheron,
    /// Cressie & Hawkins (1980) robust fourth-power semivariogram.
    CressieHawkins,
}

/// Parametric isotropic semivariogram / covariance kernel family (matching R `gstat::vgm`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VariogramModelKind {
    /// Spherical correlation $\rho(h; a) = (1 - \frac{3}{2}\frac{h}{a} + \frac{1}{2}(\frac{h}{a})^3)\mathbf{1}\{h < a\}$.
    Spherical,
    /// Exponential correlation $\rho(h; a) = \exp(-h / a)$.
    Exponential,
    /// Gaussian correlation $\rho(h; a) = \exp(-(h / a)^2)$.
    Gaussian,
    /// Matérn correlation with smoothness $\nu > 0$ and scale parameter $a > 0$ ($z = h / a$).
    Matern {
        /// Smoothness parameter $\nu > 0$ (e.g., `0.5`, `1.0`, `1.5`, `2.5`).
        nu: f64,
    },
}

/// Binned empirical semivariogram output from [`empirical_variogram`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmpiricalVariogram {
    /// Mean pairwise lag distance $\bar{h}_k$ in each non-empty bin.
    pub lags: Vec<f64>,
    /// Empirical semivariance $\hat{\gamma}(\bar{h}_k)$ in each non-empty bin.
    pub semivariance: Vec<f64>,
    /// Number of unordered pairs $N_k$ in each non-empty bin.
    pub pair_counts: Vec<usize>,
    /// Bin edges of length `n_bins + 1` spanning `\[0, max_dist\]`.
    pub bin_edges: Vec<f64>,
    /// Estimator used (`Matheron` or `CressieHawkins`).
    pub estimator: VariogramEstimator,
}

/// Fitted parametric isotropic semivariogram model ($\gamma(0) = 0$; for $h > 0$,
/// $\gamma(h) = c_0 + c_1 (1 - \rho(h; a))$ and $C(h) = c_1 \rho(h; a)$ with $C(0) = c_0 + c_1$).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VariogramFit {
    /// Parametric kernel family.
    pub model: VariogramModelKind,
    /// Nugget effect $c_0 \ge 0$.
    pub nugget: f64,
    /// Partial sill $c_1 > 0$.
    pub partial_sill: f64,
    /// Range / scale parameter $a > 0$.
    pub range: f64,
    /// Total sill $c_0 + c_1$.
    pub sill: f64,
    /// Minimized Cressie (1985) WLS objective value.
    pub wls_objective: f64,
    /// Whether the optimizer converged cleanly.
    pub converged: bool,
}

impl VariogramFit {
    /// Construct a validated parametric variogram directly from known parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if parameters are
    /// outside their valid domains.
    pub fn new(
        model: VariogramModelKind,
        nugget: f64,
        partial_sill: f64,
        range: f64,
    ) -> SoResult<Self> {
        validate_model_kind(model)?;
        if !nugget.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "nugget".to_owned(),
                index: 0,
            });
        }
        if nugget < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "VariogramFit requires nugget >= 0, got {nugget}"
            )));
        }
        validate_positive("partial_sill", partial_sill)?;
        validate_positive("range", range)?;
        Ok(Self {
            model,
            nugget,
            partial_sill,
            range,
            sill: nugget + partial_sill,
            wls_objective: 0.0,
            converged: true,
        })
    }

    /// Evaluate isotropic correlation $\rho(h; a) \in \[0, 1\]$.
    #[inline]
    #[must_use]
    pub fn correlation(&self, h: f64) -> f64 {
        eval_correlation(self.model, h, self.range)
    }

    /// Evaluate semivariogram $\gamma(h)$ ($\gamma(0) = 0$; $c_0 + c_1(1 - \rho(h; a))$ for $h > 0$).
    #[inline]
    #[must_use]
    pub fn semivariance(&self, h: f64) -> f64 {
        if h <= 0.0 {
            0.0
        } else {
            self.nugget + self.partial_sill * (1.0 - self.correlation(h))
        }
    }

    /// Evaluate covariance function $C(h)$ ($c_0 + c_1$ at $h = 0$; $c_1 \rho(h; a)$ for $h > 0$).
    #[inline]
    #[must_use]
    pub fn covariance(&self, h: f64) -> f64 {
        if h <= 0.0 {
            self.sill
        } else {
            self.partial_sill * self.correlation(h)
        }
    }
}

/// Kriging or SPDE prediction output at query spatial locations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KrigingPrediction {
    /// Predicted mean $\hat{z}(u_0)$.
    pub mean: Vec<f64>,
    /// Prediction variance $\sigma^2(u_0) \ge 0$.
    pub variance: Vec<f64>,
    /// Prediction standard error $\sigma(u_0) = \sqrt{\sigma^2(u_0)}$.
    pub std_error: Vec<f64>,
}

/// Exact Dubrule (1983) leave-one-out cross-validation diagnostics for Kriging.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KrigingLooCv {
    /// Leave-one-out predictions $\hat{z}_{(-i)}(u_i)$.
    pub predicted: Vec<f64>,
    /// Leave-one-out prediction errors $z_i - \hat{z}_{(-i)}(u_i)$.
    pub residuals: Vec<f64>,
    /// Leave-one-out kriging variances $\sigma_{(-i)}^2(u_i) = 1 / B_{ii}$.
    pub variance: Vec<f64>,
    /// Standardized leave-one-out residuals $(z_i - \hat{z}_{(-i)}) / \sigma_{(-i)}$.
    pub z_scores: Vec<f64>,
    /// Root mean squared leave-one-out error.
    pub rmse: f64,
    /// Mean absolute leave-one-out error.
    pub mae: f64,
    /// Mean squared standardized error (ideally near `1.0`).
    pub mean_standardized_sq_error: f64,
}

// ---------------------------------------------------------------------------
// 1. Empirical semivariogram & Cressie WLS parametric fit
// ---------------------------------------------------------------------------

/// Compute an isotropic binned empirical semivariogram using either [`VariogramEstimator::Matheron`]
/// or [`VariogramEstimator::CressieHawkins`].
///
/// Defaults `max_dist` to $\frac{1}{3} \max_{i < j} d_{ij}$ when `None`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::NonFiniteInput`], or [`SoError::InvalidInput`] on invalid inputs.
pub fn empirical_variogram(
    coords: MatRef<'_, f64>,
    z: &[f64],
    n_bins: usize,
    max_dist: Option<f64>,
    estimator: VariogramEstimator,
) -> SoResult<EmpiricalVariogram> {
    validate_finite_mat("coords", coords)?;
    validate_finite_slice("z", z)?;
    let n = coords.nrows();
    let d = coords.ncols();
    if z.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "empirical_variogram z".to_owned(),
            expected: n,
            actual: z.len(),
        });
    }
    if n < 3 {
        return Err(SoError::InsufficientObservations {
            context: "empirical_variogram".to_owned(),
            required: 3,
            actual: n,
        });
    }
    if d == 0 {
        return Err(SoError::InvalidInput(
            "empirical_variogram requires at least 1 coordinate dimension".to_owned(),
        ));
    }
    if n_bins == 0 {
        return Err(SoError::InvalidInput(
            "empirical_variogram requires n_bins >= 1".to_owned(),
        ));
    }

    let flat = extract_flat_coords(coords);
    let h_max = match max_dist {
        Some(m) => {
            validate_positive("max_dist", m)?;
            m
        }
        None => {
            let max_d_sq = (0..n)
                .into_par_iter()
                .map(|i| {
                    let qi = &flat[i * d..(i + 1) * d];
                    let mut m = 0.0_f64;
                    for j in (i + 1)..n {
                        let qj = &flat[j * d..(j + 1) * d];
                        m = m.max(sq_dist_slice(qi, qj));
                    }
                    m
                })
                .reduce(|| 0.0_f64, f64::max);
            let max_d = max_d_sq.sqrt();
            if max_d <= 0.0 {
                return Err(SoError::InvalidInput(
                    "empirical_variogram requires non-identical spatial coordinates".to_owned(),
                ));
            }
            max_d / 3.0
        }
    };

    let width = h_max / (n_bins as f64);
    let inv_width = 1.0 / width;
    let bin_edges: Vec<f64> = (0..=n_bins).map(|k| (k as f64) * width).collect();

    struct BinAcc {
        counts: Vec<usize>,
        sum_h: Vec<f64>,
        sum_val: Vec<f64>,
    }

    let acc = (0..n)
        .into_par_iter()
        .fold(
            || BinAcc {
                counts: vec![0usize; n_bins],
                sum_h: vec![0.0_f64; n_bins],
                sum_val: vec![0.0_f64; n_bins],
            },
            |mut local, i| {
                let qi = &flat[i * d..(i + 1) * d];
                let zi = z[i];
                for j in (i + 1)..n {
                    let qj = &flat[j * d..(j + 1) * d];
                    let dist = sq_dist_slice(qi, qj).sqrt();
                    if dist <= 0.0 || dist > h_max {
                        continue;
                    }
                    let mut bin = (dist * inv_width).ceil() as usize;
                    bin = bin.saturating_sub(1).min(n_bins - 1);
                    let diff = (zi - z[j]).abs();
                    local.counts[bin] += 1;
                    local.sum_h[bin] += dist;
                    local.sum_val[bin] += match estimator {
                        VariogramEstimator::Matheron => diff * diff,
                        VariogramEstimator::CressieHawkins => diff.sqrt(),
                    };
                }
                local
            },
        )
        .reduce(
            || BinAcc {
                counts: vec![0usize; n_bins],
                sum_h: vec![0.0_f64; n_bins],
                sum_val: vec![0.0_f64; n_bins],
            },
            |mut a, b| {
                for k in 0..n_bins {
                    a.counts[k] += b.counts[k];
                    a.sum_h[k] += b.sum_h[k];
                    a.sum_val[k] += b.sum_val[k];
                }
                a
            },
        );

    let mut lags = Vec::with_capacity(n_bins);
    let mut semivariance = Vec::with_capacity(n_bins);
    let mut pair_counts = Vec::with_capacity(n_bins);

    for k in 0..n_bins {
        let cnt = acc.counts[k];
        if cnt == 0 {
            continue;
        }
        let n_k = cnt as f64;
        lags.push(acc.sum_h[k] / n_k);
        let gamma_k = match estimator {
            VariogramEstimator::Matheron => 0.5 * acc.sum_val[k] / n_k,
            VariogramEstimator::CressieHawkins => {
                let mean_sqrt = acc.sum_val[k] / n_k;
                let denom = 0.457 + 0.494 / n_k + 0.045 / (n_k * n_k);
                0.5 * mean_sqrt.powi(4) / denom
            }
        };
        semivariance.push(gamma_k);
        pair_counts.push(cnt);
    }

    if lags.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "empirical_variogram non-empty bins".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    Ok(EmpiricalVariogram {
        lags,
        semivariance,
        pair_counts,
        bin_edges,
        estimator,
    })
}

/// Fit a parametric isotropic variogram to an [`EmpiricalVariogram`] by Cressie (1985)
/// weighted least squares using multi-start box-constrained L-BFGS-B with exact analytical gradients.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::InsufficientObservations`] if the empirical
/// variogram has fewer than 2 bins or `model` parameters are invalid.
pub fn fit_variogram(
    emp: &EmpiricalVariogram,
    model: VariogramModelKind,
) -> SoResult<VariogramFit> {
    validate_model_kind(model)?;
    let k = emp.lags.len();
    if k < 2 || emp.semivariance.len() != k || emp.pair_counts.len() != k {
        return Err(SoError::InsufficientObservations {
            context: "fit_variogram empirical bins".to_owned(),
            required: 2,
            actual: k,
        });
    }
    validate_finite_slice("emp.lags", &emp.lags)?;
    validate_finite_slice("emp.semivariance", &emp.semivariance)?;

    let max_gamma = emp
        .semivariance
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let max_lag = emp.lags.iter().copied().fold(0.0_f64, f64::max);
    if max_lag <= 0.0 {
        return Err(SoError::InvalidInput(
            "fit_variogram requires strictly positive lag distances".to_owned(),
        ));
    }

    let c1_min = 1e-12 * max_gamma;
    let a_min = 1e-8 * max_lag;
    let bounds = Bounds::new(vec![
        (Some(0.0), Some(10.0 * max_gamma)),
        (Some(c1_min), Some(100.0 * max_gamma)),
        (Some(a_min), Some(10.0 * max_lag)),
    ])?;

    struct CressieWlsObj<'a> {
        lags: &'a [f64],
        gamma_hat: &'a [f64],
        counts: &'a [usize],
        model: VariogramModelKind,
    }

    impl ScalarObjective for CressieWlsObj<'_> {
        fn value(&self, x: &[f64]) -> SoResult<f64> {
            let (c0, c1, a) = (x[0], x[1], x[2]);
            let mut acc = 0.0_f64;
            for ((&h, &gh), &nk) in self
                .lags
                .iter()
                .zip(self.gamma_hat.iter())
                .zip(self.counts.iter())
            {
                let (rho, _) = eval_correlation_and_drho_da(self.model, h, a);
                let g = (c0 + c1 * (1.0 - rho)).max(1e-15);
                let diff = gh - g;
                acc += (nk as f64) * (diff * diff) / (g * g);
            }
            Ok(acc)
        }
    }

    impl DiffObjective for CressieWlsObj<'_> {
        fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
            let (c0, c1, a) = (x[0], x[1], x[2]);
            let mut val = 0.0_f64;
            let mut g_c0 = 0.0_f64;
            let mut g_c1 = 0.0_f64;
            let mut g_a = 0.0_f64;

            for ((&h, &gh), &nk) in self
                .lags
                .iter()
                .zip(self.gamma_hat.iter())
                .zip(self.counts.iter())
            {
                let (rho, drho_da) = eval_correlation_and_drho_da(self.model, h, a);
                let one_minus_rho = 1.0 - rho;
                let g = (c0 + c1 * one_minus_rho).max(1e-15);
                let diff = gh - g;
                let nk_f = nk as f64;
                val += nk_f * (diff * diff) / (g * g);

                // d/dg [ N_k * (gh - g)^2 / g^2 ] = -2 N_k * gh * (gh - g) / g^3
                let d_obj_dg = -2.0 * nk_f * gh * diff / (g * g * g);
                g_c0 += d_obj_dg;
                g_c1 += d_obj_dg * one_minus_rho;
                g_a += d_obj_dg * (-c1 * drho_da);
            }
            grad[0] = g_c0;
            grad[1] = g_c1;
            grad[2] = g_a;
            Ok(val)
        }
    }

    let obj = CressieWlsObj {
        lags: &emp.lags,
        gamma_hat: &emp.semivariance,
        counts: &emp.pair_counts,
        model,
    };

    let lbfgs_cfg = LbfgsConfig::default();
    let starts: [[f64; 3]; 6] = [
        [0.05 * max_gamma, 0.95 * max_gamma, 0.35 * max_lag],
        [0.20 * max_gamma, 0.80 * max_gamma, 0.60 * max_lag],
        [0.0, max_gamma, 0.20 * max_lag],
        [0.10 * max_gamma, 0.90 * max_gamma, 1.00 * max_lag],
        [0.40 * max_gamma, 0.60 * max_gamma, 0.45 * max_lag],
        [0.01 * max_gamma, 0.99 * max_gamma, 0.15 * max_lag],
    ];

    let mut best_x = starts[0].to_vec();
    let mut best_val = f64::INFINITY;
    let mut best_conv = false;

    for s in &starts {
        if let Ok(res) = minimize_lbfgs_b(&obj, s, &bounds, &lbfgs_cfg)
            && res.value.is_finite()
            && res.value < best_val
        {
            best_val = res.value;
            best_x = res.x;
            best_conv = res.converged;
        }
    }

    if !best_val.is_finite() {
        best_val = obj.value(&best_x)?;
    }

    Ok(VariogramFit {
        model,
        nugget: best_x[0],
        partial_sill: best_x[1],
        range: best_x[2],
        sill: best_x[0] + best_x[1],
        wls_objective: best_val,
        converged: best_conv,
    })
}

fn validate_model_kind(model: VariogramModelKind) -> SoResult<()> {
    if let VariogramModelKind::Matern { nu } = model {
        validate_positive("nu", nu)?;
    }
    Ok(())
}

/// Evaluate isotropic correlation $\rho(h; a)$ with exact small-$z$ guards across all $\nu > 0$
/// (avoiding division-by-zero at $\nu = 1.0$ and wrong-sign Taylor for $0 < \nu < 1$).
fn eval_correlation(model: VariogramModelKind, h: f64, range: f64) -> f64 {
    if h <= 0.0 {
        return 1.0;
    }
    let z = h / range;
    match model {
        VariogramModelKind::Spherical => {
            if z >= 1.0 {
                0.0
            } else {
                (1.0 - 1.5 * z + 0.5 * z * z * z).clamp(0.0, 1.0)
            }
        }
        VariogramModelKind::Exponential => (-z).exp().clamp(0.0, 1.0),
        VariogramModelKind::Gaussian => (-(z * z)).exp().clamp(0.0, 1.0),
        VariogramModelKind::Matern { nu } => matern_correlation(nu, z),
    }
}

fn matern_correlation(nu: f64, z: f64) -> f64 {
    if z <= 0.0 {
        return 1.0;
    }
    if (nu - 0.5).abs() < 1e-12 {
        return (-z).exp().clamp(0.0, 1.0);
    }
    if (nu - 1.5).abs() < 1e-12 {
        return ((1.0 + z) * (-z).exp()).clamp(0.0, 1.0);
    }
    if (nu - 2.5).abs() < 1e-12 {
        return ((1.0 + z + (z * z) / 3.0) * (-z).exp()).clamp(0.0, 1.0);
    }
    // Exact small-z guard per #202 #2:
    // - Use 1 - z^2 / (4*(nu - 1)) ONLY for nu > 1.01 && z < 1e-4.
    // - Use 1 - (Gamma(1 - nu) / Gamma(1 + nu)) * (z / 2)^(2*nu) for 0 < nu < 0.99 && z < 1e-6.
    // - For all other z > 0 (including |nu - 1| <= 0.01), evaluate log-space bessel_kve directly!
    if nu > 1.01 && z < 1e-4 {
        return (1.0 - (z * z) / (4.0 * (nu - 1.0))).clamp(0.0, 1.0);
    }
    if nu > 0.0 && nu < 0.99 && z < 1e-6 {
        let ratio = tgamma(1.0 - nu) / tgamma(1.0 + nu);
        return (1.0 - ratio * (0.5 * z).powf(2.0 * nu)).clamp(0.0, 1.0);
    }
    let kv_scaled = bessel_kve(nu, z);
    let log_pref = (1.0 - nu) * LN_2 - lgamma(nu) + nu * z.ln() - z;
    (log_pref.exp() * kv_scaled).clamp(0.0, 1.0)
}

/// Evaluate $(\rho(h; a),\; \frac{\partial \rho(h; a)}{\partial a})$.
fn eval_correlation_and_drho_da(model: VariogramModelKind, h: f64, range: f64) -> (f64, f64) {
    if h <= 0.0 {
        return (1.0, 0.0);
    }
    let z = h / range;
    match model {
        VariogramModelKind::Spherical => {
            if z >= 1.0 {
                (0.0, 0.0)
            } else {
                let rho = (1.0 - 1.5 * z + 0.5 * z * z * z).clamp(0.0, 1.0);
                // drho/dz = -1.5 + 1.5 z^2; drho/da = -(z/a) drho/dz = (1.5 z / a) * (1 - z^2)
                let drho_da = (1.5 * z / range) * (1.0 - z * z);
                (rho, drho_da)
            }
        }
        VariogramModelKind::Exponential => {
            let rho = (-z).exp().clamp(0.0, 1.0);
            let drho_da = (z / range) * rho;
            (rho, drho_da)
        }
        VariogramModelKind::Gaussian => {
            let rho = (-(z * z)).exp().clamp(0.0, 1.0);
            let drho_da = (2.0 * z * z / range) * rho;
            (rho, drho_da)
        }
        VariogramModelKind::Matern { nu } => {
            let rho = matern_correlation(nu, z);
            let drho_dz = matern_drho_dz(nu, z);
            let drho_da = -(z / range) * drho_dz;
            (rho, drho_da)
        }
    }
}

fn matern_drho_dz(nu: f64, z: f64) -> f64 {
    if z <= 0.0 {
        return 0.0;
    }
    if (nu - 0.5).abs() < 1e-12 {
        return -(-z).exp();
    }
    if (nu - 1.5).abs() < 1e-12 {
        return -z * (-z).exp();
    }
    if (nu - 2.5).abs() < 1e-12 {
        return -(z * (1.0 + z) / 3.0) * (-z).exp();
    }
    if nu > 1.01 && z < 1e-4 {
        return -z / (2.0 * (nu - 1.0));
    }
    if nu > 0.0 && nu < 0.99 && z < 1e-6 {
        let ratio = tgamma(1.0 - nu) / tgamma(1.0 + nu);
        return -ratio * nu * (0.5 * z).powf(2.0 * nu - 1.0);
    }
    // Exact Bessel identity: d/dz [2^(1-nu)/Gamma(nu) z^nu K_nu(z)] = -2^(1-nu)/Gamma(nu) z^nu K_{|nu-1|}(z)
    let kv_prev = bessel_kve((nu - 1.0).abs(), z);
    let log_pref = (1.0 - nu) * LN_2 - lgamma(nu) + nu * z.ln() - z;
    -(log_pref.exp() * kv_prev)
}

// ---------------------------------------------------------------------------
// 2. OrdinaryKriging & UniversalKriging + Exact Dubrule (1983) LOO-CV
// ---------------------------------------------------------------------------

/// Universal Kriging interpolator with arbitrary full-rank drift matrix $F \in \mathbb{R}^{n \times p}$
/// (or polynomial spatial trend) and exact Dubrule (1983) block-inverse LOO-CV.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UniversalKriging {
    #[serde(with = "serde_mat")]
    coords: Mat<f64>,
    z: Vec<f64>,
    #[serde(with = "serde_mat")]
    drift: Mat<f64>,
    poly_degree: Option<usize>,
    variogram: VariogramFit,
    gls_beta: Vec<f64>,
    alpha: Vec<f64>,
    #[serde(with = "serde_mat")]
    cov_mat: Mat<f64>,
    #[serde(with = "serde_mat")]
    u_mat: Mat<f64>,
    #[serde(with = "serde_mat")]
    sf_inv: Mat<f64>,
}

impl UniversalKriging {
    /// Fit Universal Kriging with an explicit caller-supplied drift matrix `drift` ($n \times p$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`] if $C$ or $F^\top C^{-1} F$
    /// is not positive definite.
    pub fn fit(
        coords: MatRef<'_, f64>,
        z: &[f64],
        drift: MatRef<'_, f64>,
        variogram: VariogramFit,
    ) -> SoResult<Self> {
        Self::fit_internal(coords, z, drift, None, variogram)
    }

    /// Fit Universal Kriging with a polynomial spatial drift of degree `degree`
    /// (`0` = constant / Ordinary Kriging, `1` = linear trend, `2` = quadratic trend).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `degree > 2`, or propagates [`Self::fit`] errors.
    pub fn fit_polynomial(
        coords: MatRef<'_, f64>,
        z: &[f64],
        degree: usize,
        variogram: VariogramFit,
    ) -> SoResult<Self> {
        validate_finite_mat("coords", coords)?;
        let drift = build_polynomial_drift(coords, degree)?;
        Self::fit_internal(coords, z, drift.as_ref(), Some(degree), variogram)
    }

    fn fit_internal(
        coords: MatRef<'_, f64>,
        z: &[f64],
        drift: MatRef<'_, f64>,
        poly_degree: Option<usize>,
        variogram: VariogramFit,
    ) -> SoResult<Self> {
        validate_finite_mat("coords", coords)?;
        validate_finite_slice("z", z)?;
        validate_finite_mat("drift", drift)?;
        validate_model_kind(variogram.model)?;

        let n = coords.nrows();
        let d = coords.ncols();
        let p = drift.ncols();
        if z.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "UniversalKriging z".to_owned(),
                expected: n,
                actual: z.len(),
            });
        }
        if drift.nrows() != n {
            return Err(SoError::DimensionMismatch {
                context: "UniversalKriging drift rows".to_owned(),
                expected: n,
                actual: drift.nrows(),
            });
        }
        if p == 0 || d == 0 {
            return Err(SoError::InvalidInput(
                "UniversalKriging requires non-empty coords and drift columns".to_owned(),
            ));
        }
        if n <= p {
            return Err(SoError::InsufficientObservations {
                context: "UniversalKriging".to_owned(),
                required: p + 1,
                actual: n,
            });
        }

        let flat = extract_flat_coords(coords);
        let mut cov_mat = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            cov_mat[(i, i)] = variogram.sill;
            let qi = &flat[i * d..(i + 1) * d];
            for j in (i + 1)..n {
                let qj = &flat[j * d..(j + 1) * d];
                let dist = sq_dist_slice(qi, qj).sqrt();
                let cij = variogram.partial_sill * variogram.correlation(dist);
                cov_mat[(i, j)] = cij;
                cov_mat[(j, i)] = cij;
            }
        }

        let chol_c = CholeskySolver::factor(cov_mat.as_ref())?;
        let u_mat = chol_c.solve_mat(drift)?; // U = C^{-1} F (n x p)

        // S_F = F^T U (p x p)
        let mut sf = Mat::<f64>::zeros(p, p);
        for a in 0..p {
            for b in a..p {
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += drift[(i, a)] * u_mat[(i, b)];
                }
                sf[(a, b)] = acc;
                sf[(b, a)] = acc;
            }
        }
        let chol_sf = CholeskySolver::factor(sf.as_ref())?;
        let sf_inv = chol_sf.inverse()?;

        // \hat{\beta}_GLS = S_F^{-1} U^T z
        let mut ut_z = vec![0.0_f64; p];
        for (a, slot) in ut_z.iter_mut().enumerate().take(p) {
            let mut acc = 0.0_f64;
            for i in 0..n {
                acc += u_mat[(i, a)] * z[i];
            }
            *slot = acc;
        }
        let gls_beta_col = chol_sf.solve(ColRef::from_slice(&ut_z))?;
        let gls_beta = gls_beta_col.as_slice().to_vec();

        // \alpha = C^{-1} (z - F \hat{\beta}_GLS)
        let mut resid = vec![0.0_f64; n];
        for i in 0..n {
            let mut pred = 0.0_f64;
            for a in 0..p {
                pred += drift[(i, a)] * gls_beta[a];
            }
            resid[i] = z[i] - pred;
        }
        let alpha_col = chol_c.solve(ColRef::from_slice(&resid))?;
        let alpha = alpha_col.as_slice().to_vec();

        Ok(Self {
            coords: coords.to_owned_mat(),
            z: z.to_vec(),
            drift: drift.to_owned_mat(),
            poly_degree,
            variogram,
            gls_beta,
            alpha,
            cov_mat,
            u_mat,
            sf_inv,
        })
    }

    /// Generalized least-squares drift coefficients $\hat{\beta}_{\text{GLS}}$.
    #[inline]
    #[must_use]
    pub fn gls_beta(&self) -> &[f64] {
        &self.gls_beta
    }

    /// Fitted variogram model backing this kriging system.
    #[inline]
    #[must_use]
    pub const fn variogram(&self) -> VariogramFit {
        self.variogram
    }

    /// Predict mean and kriging variance at `query_coords`.
    ///
    /// Pass `query_drift = None` when fitted via [`Self::fit_polynomial`] (drift is constructed
    /// automatically), or `Some(drift_mat)` when fitted with a custom drift matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InvalidInput`], or
    /// [`SoError::NonFiniteInput`] on incompatible query inputs.
    pub fn predict(
        &self,
        query_coords: MatRef<'_, f64>,
        query_drift: Option<MatRef<'_, f64>>,
    ) -> SoResult<KrigingPrediction> {
        validate_finite_mat("query_coords", query_coords)?;
        let n = self.coords.nrows();
        let d = self.coords.ncols();
        let p = self.drift.ncols();
        let m = query_coords.nrows();
        if query_coords.ncols() != d {
            return Err(SoError::DimensionMismatch {
                context: "UniversalKriging::predict query_coords cols".to_owned(),
                expected: d,
                actual: query_coords.ncols(),
            });
        }

        let owned_drift: Option<Mat<f64>> = match (query_drift, self.poly_degree) {
            (Some(qd), _) => {
                validate_finite_mat("query_drift", qd)?;
                if qd.nrows() != m || qd.ncols() != p {
                    return Err(SoError::DimensionMismatch {
                        context: "UniversalKriging::predict query_drift".to_owned(),
                        expected: p,
                        actual: qd.ncols(),
                    });
                }
                None
            }
            (None, Some(deg)) => Some(build_polynomial_drift(query_coords, deg)?),
            (None, None) => {
                return Err(SoError::InvalidInput(
                    "UniversalKriging::predict requires query_drift when fitted with a custom drift matrix".to_owned(),
                ));
            }
        };
        let f_query = match (&owned_drift, query_drift) {
            (Some(mat), _) => mat.as_ref(),
            (None, Some(qd)) => qd,
            (None, None) => {
                return Err(SoError::InvalidInput(
                    "missing query drift matrix".to_owned(),
                ));
            }
        };

        let chol_c = CholeskySolver::factor(self.cov_mat.as_ref())?;
        let train_flat = extract_flat_coords(self.coords.as_ref());
        let query_flat = extract_flat_coords(query_coords);

        // Build cross-covariance matrix C_0 (n x m) in parallel columns.
        let mut c0_mat = Mat::<f64>::zeros(n, m);
        for q_idx in 0..m {
            let q = &query_flat[q_idx * d..(q_idx + 1) * d];
            for i in 0..n {
                let ti = &train_flat[i * d..(i + 1) * d];
                let dist = sq_dist_slice(q, ti).sqrt();
                c0_mat[(i, q_idx)] = self.variogram.covariance(dist);
            }
        }

        // L_C^{-1} C_0 via single BLAS-3 triangular solve.
        let w_mat = chol_c.solve_lower_mat(c0_mat.as_ref())?;
        let sigma0_sq = self.variogram.sill;

        let mut mean = vec![0.0_f64; m];
        let mut variance = vec![0.0_f64; m];
        let mut std_error = vec![0.0_f64; m];
        let mut delta = vec![0.0_f64; p];

        for q_idx in 0..m {
            // Mean: f(u0)^T beta + c(u0)^T alpha
            let mut m_val = 0.0_f64;
            for a in 0..p {
                m_val += f_query[(q_idx, a)] * self.gls_beta[a];
            }
            for i in 0..n {
                m_val += c0_mat[(i, q_idx)] * self.alpha[i];
            }

            // ||L_C^{-1} c(u0)||_2^2
            let mut norm_sq = 0.0_f64;
            for i in 0..n {
                let w = w_mat[(i, q_idx)];
                norm_sq += w * w;
            }

            // delta = f(u0) - U^T c(u0)
            for (a, slot) in delta.iter_mut().enumerate().take(p) {
                let mut ut_c = 0.0_f64;
                for i in 0..n {
                    ut_c += self.u_mat[(i, a)] * c0_mat[(i, q_idx)];
                }
                *slot = f_query[(q_idx, a)] - ut_c;
            }
            let mut quad_delta = 0.0_f64;
            for a in 0..p {
                for b in 0..p {
                    quad_delta += delta[a] * self.sf_inv[(a, b)] * delta[b];
                }
            }

            let var_val = (sigma0_sq - norm_sq + quad_delta).max(0.0);
            mean[q_idx] = m_val;
            variance[q_idx] = var_val;
            std_error[q_idx] = var_val.sqrt();
        }

        Ok(KrigingPrediction {
            mean,
            variance,
            std_error,
        })
    }

    /// Compute exact leave-one-out cross-validation in $O(N^3)$ once via the Dubrule (1983)
    /// saddle-point block-inverse shortcut ($B = C^{-1} - U S_F^{-1} U^\top$, $B z = \alpha$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] or [`SoError::NumericalInstability`] if inversion fails
    /// or any diagonal $B_{ii} \le 0$.
    pub fn loo_cv(&self) -> SoResult<KrigingLooCv> {
        let n = self.coords.nrows();
        let p = self.drift.ncols();
        let chol_c = CholeskySolver::factor(self.cov_mat.as_ref())?;
        let c_inv = chol_c.inverse()?;

        let mut predicted = Vec::with_capacity(n);
        let mut residuals = Vec::with_capacity(n);
        let mut variance = Vec::with_capacity(n);
        let mut z_scores = Vec::with_capacity(n);
        let mut sq_err_sum = 0.0_f64;
        let mut abs_err_sum = 0.0_f64;
        let mut z_sq_sum = 0.0_f64;

        for i in 0..n {
            let mut u_quad = 0.0_f64;
            for a in 0..p {
                for b in 0..p {
                    u_quad += self.u_mat[(i, a)] * self.sf_inv[(a, b)] * self.u_mat[(i, b)];
                }
            }
            let b_ii = c_inv[(i, i)] - u_quad;
            if !b_ii.is_finite() || b_ii <= 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "UniversalKriging::loo_cv encountered non-positive B_ii={b_ii:.3e} at index {i}"
                )));
            }
            let err_i = self.alpha[i] / b_ii;
            let pred_i = self.z[i] - err_i;
            let var_i = 1.0 / b_ii;
            let z_i = self.alpha[i] / b_ii.sqrt();

            predicted.push(pred_i);
            residuals.push(err_i);
            variance.push(var_i);
            z_scores.push(z_i);
            sq_err_sum += err_i * err_i;
            abs_err_sum += err_i.abs();
            z_sq_sum += z_i * z_i;
        }

        let n_f = n as f64;
        Ok(KrigingLooCv {
            predicted,
            residuals,
            variance,
            z_scores,
            rmse: (sq_err_sum / n_f).sqrt(),
            mae: abs_err_sum / n_f,
            mean_standardized_sq_error: z_sq_sum / n_f,
        })
    }
}

/// Ordinary Kriging interpolator (constant unknown mean, special case of [`UniversalKriging`]
/// with $F = \mathbf{1}_n$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrdinaryKriging {
    inner: UniversalKriging,
}

impl OrdinaryKriging {
    /// Fit Ordinary Kriging on training locations `coords`, observations `z`, and `variogram`.
    ///
    /// # Errors
    ///
    /// Propagates validation and Cholesky errors from [`UniversalKriging::fit_polynomial`].
    pub fn fit(coords: MatRef<'_, f64>, z: &[f64], variogram: VariogramFit) -> SoResult<Self> {
        let inner = UniversalKriging::fit_polynomial(coords, z, 0, variogram)?;
        Ok(Self { inner })
    }

    /// Estimated generalized least-squares global mean $\hat{\mu}_{\text{GLS}}$.
    #[inline]
    #[must_use]
    pub fn gls_mean(&self) -> f64 {
        self.inner.gls_beta()[0]
    }

    /// Variogram model backing this Ordinary Kriging interpolator.
    #[inline]
    #[must_use]
    pub const fn variogram(&self) -> VariogramFit {
        self.inner.variogram()
    }

    /// Predict mean and kriging variance at `query_coords`.
    ///
    /// # Errors
    ///
    /// Propagates dimension and finiteness errors from [`UniversalKriging::predict`].
    pub fn predict(&self, query_coords: MatRef<'_, f64>) -> SoResult<KrigingPrediction> {
        self.inner.predict(query_coords, None)
    }

    /// Exact $O(N^3)$-once Dubrule (1983) leave-one-out cross-validation.
    ///
    /// # Errors
    ///
    /// Propagates numerical errors from [`UniversalKriging::loo_cv`].
    pub fn loo_cv(&self) -> SoResult<KrigingLooCv> {
        self.inner.loo_cv()
    }
}

impl<'a> Predictable<MatRef<'a, f64>> for OrdinaryKriging {
    type Output = KrigingPrediction;

    fn predict(&self, input: &MatRef<'a, f64>) -> SoResult<Self::Output> {
        OrdinaryKriging::predict(self, *input)
    }
}

fn build_polynomial_drift(coords: MatRef<'_, f64>, degree: usize) -> SoResult<Mat<f64>> {
    let n = coords.nrows();
    let d = coords.ncols();
    match degree {
        0 => Ok(Mat::from_fn(n, 1, |_, _| 1.0)),
        1 => Ok(Mat::from_fn(n, 1 + d, |i, j| {
            if j == 0 { 1.0 } else { coords[(i, j - 1)] }
        })),
        2 => {
            let n_quad = d * (d + 1) / 2;
            let p = 1 + d + n_quad;
            let mut out = Mat::<f64>::zeros(n, p);
            for i in 0..n {
                out[(i, 0)] = 1.0;
                for j in 0..d {
                    out[(i, 1 + j)] = coords[(i, j)];
                }
                let mut col = 1 + d;
                for a in 0..d {
                    for b in a..d {
                        out[(i, col)] = coords[(i, a)] * coords[(i, b)];
                        col += 1;
                    }
                }
            }
            Ok(out)
        }
        _ => Err(SoError::InvalidInput(format!(
            "UniversalKriging::fit_polynomial supports degree in 0..=2, got {degree}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 3. 2D Triangular-Mesh FEM SPDE Matérn (alpha = 2, nu = 1, Lindgren-Rue-Lindstrom 2011)
// ---------------------------------------------------------------------------

/// 2D triangular finite-element mesh $(V, \mathcal{T})$ with uniform grid acceleration for
/// fast barycentric point location.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriangularMesh2d {
    vertices: Vec<[f64; 2]>,
    triangles: Vec<[usize; 3]>,
    min_x: f64,
    min_y: f64,
    cell_w: f64,
    cell_h: f64,
    grid_nx: usize,
    grid_ny: usize,
    cell_tris: Vec<Vec<usize>>,
}

impl TriangularMesh2d {
    /// Validate and construct a 2D triangular mesh from vertex coordinates and triangle indices.
    ///
    /// Requires every triangle to have strictly positive area and every vertex to belong to
    /// at least one triangle (so lumped mass diagonal $C_{ii} > 0$ everywhere).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] for degenerate triangles,
    /// out-of-bounds indices, or unreferenced vertices.
    pub fn new(vertices: Vec<[f64; 2]>, triangles: Vec<[usize; 3]>) -> SoResult<Self> {
        let nv = vertices.len();
        if nv < 3 || triangles.is_empty() {
            return Err(SoError::InvalidInput(format!(
                "TriangularMesh2d requires >= 3 vertices and >= 1 triangle, got {nv} vertices and {} triangles",
                triangles.len()
            )));
        }
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for (idx, v) in vertices.iter().enumerate() {
            if !v[0].is_finite() || !v[1].is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "vertices".to_owned(),
                    index: idx,
                });
            }
            min_x = min_x.min(v[0]);
            max_x = max_x.max(v[0]);
            min_y = min_y.min(v[1]);
            max_y = max_y.max(v[1]);
        }

        let mut referenced = vec![false; nv];
        for (t_idx, &[i0, i1, i2]) in triangles.iter().enumerate() {
            if i0 >= nv || i1 >= nv || i2 >= nv {
                return Err(SoError::InvalidInput(format!(
                    "triangle {t_idx} has vertex index out of bounds for {nv} vertices"
                )));
            }
            let area = triangle_area(vertices[i0], vertices[i1], vertices[i2]);
            if !area.is_finite() || area <= 1e-15 {
                return Err(SoError::InvalidInput(format!(
                    "triangle {t_idx} is degenerate (area={area:.3e})"
                )));
            }
            referenced[i0] = true;
            referenced[i1] = true;
            referenced[i2] = true;
        }
        if let Some(unreferenced) = referenced.iter().position(|&r| !r) {
            return Err(SoError::InvalidInput(format!(
                "TriangularMesh2d vertex {unreferenced} does not belong to any triangle"
            )));
        }

        // Build uniform spatial grid index for O(1) average barycentric location.
        let side = (triangles.len() as f64).sqrt().ceil().clamp(1.0, 128.0) as usize;
        let grid_nx = side;
        let grid_ny = side;
        let span_x = (max_x - min_x).max(1e-12);
        let span_y = (max_y - min_y).max(1e-12);
        let cell_w = span_x / (grid_nx as f64);
        let cell_h = span_y / (grid_ny as f64);
        let mut cell_tris: Vec<Vec<usize>> = vec![Vec::new(); grid_nx * grid_ny];

        for (t_idx, &[i0, i1, i2]) in triangles.iter().enumerate() {
            let v0 = vertices[i0];
            let v1 = vertices[i1];
            let v2 = vertices[i2];
            let tmin_x = v0[0].min(v1[0]).min(v2[0]);
            let tmax_x = v0[0].max(v1[0]).max(v2[0]);
            let tmin_y = v0[1].min(v1[1]).min(v2[1]);
            let tmax_y = v0[1].max(v1[1]).max(v2[1]);
            let gx0 = (((tmin_x - min_x) / cell_w).floor() as isize)
                .clamp(0, (grid_nx - 1) as isize) as usize;
            let gx1 = (((tmax_x - min_x) / cell_w).floor() as isize)
                .clamp(0, (grid_nx - 1) as isize) as usize;
            let gy0 = (((tmin_y - min_y) / cell_h).floor() as isize)
                .clamp(0, (grid_ny - 1) as isize) as usize;
            let gy1 = (((tmax_y - min_y) / cell_h).floor() as isize)
                .clamp(0, (grid_ny - 1) as isize) as usize;
            for gy in gy0..=gy1 {
                for gx in gx0..=gx1 {
                    cell_tris[gy * grid_nx + gx].push(t_idx);
                }
            }
        }

        Ok(Self {
            vertices,
            triangles,
            min_x,
            min_y,
            cell_w,
            cell_h,
            grid_nx,
            grid_ny,
            cell_tris,
        })
    }

    /// Construct a regular triangulated rectangular grid of `nx x ny` vertices spanning
    /// `x_bounds` and `y_bounds` ($2 (n_x - 1)(n_y - 1)$ triangles).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `nx < 2`, `ny < 2`, or bounds are invalid.
    pub fn from_regular_grid(
        nx: usize,
        ny: usize,
        x_bounds: (f64, f64),
        y_bounds: (f64, f64),
    ) -> SoResult<Self> {
        if nx < 2 || ny < 2 {
            return Err(SoError::InvalidInput(format!(
                "TriangularMesh2d::from_regular_grid requires nx >= 2 and ny >= 2, got {nx}x{ny}"
            )));
        }
        if !x_bounds.0.is_finite()
            || !x_bounds.1.is_finite()
            || !y_bounds.0.is_finite()
            || !y_bounds.1.is_finite()
            || x_bounds.0 >= x_bounds.1
            || y_bounds.0 >= y_bounds.1
        {
            return Err(SoError::InvalidInput(
                "TriangularMesh2d::from_regular_grid requires finite bounds with min < max"
                    .to_owned(),
            ));
        }

        let mut vertices = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            let y = y_bounds.0 + (y_bounds.1 - y_bounds.0) * (iy as f64) / ((ny - 1) as f64);
            for ix in 0..nx {
                let x = x_bounds.0 + (x_bounds.1 - x_bounds.0) * (ix as f64) / ((nx - 1) as f64);
                vertices.push([x, y]);
            }
        }
        let mut triangles = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
        for iy in 0..(ny - 1) {
            for ix in 0..(nx - 1) {
                let v00 = iy * nx + ix;
                let v10 = v00 + 1;
                let v01 = (iy + 1) * nx + ix;
                let v11 = v01 + 1;
                triangles.push([v00, v10, v11]);
                triangles.push([v00, v11, v01]);
            }
        }
        Self::new(vertices, triangles)
    }

    /// Number of mesh vertices $V$.
    #[inline]
    #[must_use]
    pub fn n_vertices(&self) -> usize {
        self.vertices.len()
    }

    /// Number of triangles $|\mathcal{T}|$.
    #[inline]
    #[must_use]
    pub fn n_triangles(&self) -> usize {
        self.triangles.len()
    }

    /// Vertex coordinate slice.
    #[inline]
    #[must_use]
    pub fn vertices(&self) -> &[[f64; 2]] {
        &self.vertices
    }

    /// Triangle vertex-index slice.
    #[inline]
    #[must_use]
    pub fn triangles(&self) -> &[[usize; 3]] {
        &self.triangles
    }

    /// Locate `point` inside the mesh, returning `(triangle_idx, [lambda_0, lambda_1, lambda_2])`
    /// if the point lies inside or on the boundary of a triangle.
    #[must_use]
    pub fn barycentric_locate(&self, point: [f64; 2]) -> Option<(usize, [f64; 3])> {
        if !point[0].is_finite() || !point[1].is_finite() {
            return None;
        }
        let gx = (((point[0] - self.min_x) / self.cell_w).floor() as isize)
            .clamp(0, (self.grid_nx - 1) as isize) as usize;
        let gy = (((point[1] - self.min_y) / self.cell_h).floor() as isize)
            .clamp(0, (self.grid_ny - 1) as isize) as usize;

        for &t_idx in &self.cell_tris[gy * self.grid_nx + gx] {
            if let Some(bary) = self.eval_barycentric(t_idx, point) {
                return Some((t_idx, bary));
            }
        }
        // Boundary tolerance fallback scan over all triangles.
        for t_idx in 0..self.triangles.len() {
            if let Some(bary) = self.eval_barycentric(t_idx, point) {
                return Some((t_idx, bary));
            }
        }
        None
    }

    fn eval_barycentric(&self, t_idx: usize, p: [f64; 2]) -> Option<[f64; 3]> {
        let [i0, i1, i2] = self.triangles[t_idx];
        let v0 = self.vertices[i0];
        let v1 = self.vertices[i1];
        let v2 = self.vertices[i2];
        let det = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (v1[1] - v0[1]);
        if det.abs() <= 1e-18 {
            return None;
        }
        let l0 = ((v1[0] - p[0]) * (v2[1] - p[1]) - (v2[0] - p[0]) * (v1[1] - p[1])) / det;
        let l1 = ((v2[0] - p[0]) * (v0[1] - p[1]) - (v0[0] - p[0]) * (v2[1] - p[1])) / det;
        let l2 = 1.0 - l0 - l1;
        let tol = -1e-10;
        if l0 >= tol && l1 >= tol && l2 >= tol {
            let a0 = l0.max(0.0);
            let a1 = l1.max(0.0);
            let a2 = l2.max(0.0);
            let s = a0 + a1 + a2;
            if s > 0.0 {
                return Some([a0 / s, a1 / s, a2 / s]);
            }
        }
        None
    }

    /// Build the sparse barycentric observation projection matrix $A \in \mathbb{R}^{n_{\text{obs}} \times V}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `points` is empty or any point lies outside the mesh.
    pub fn observation_matrix(&self, points: &[[f64; 2]]) -> SoResult<SparseCsc> {
        if points.is_empty() {
            return Err(SoError::InvalidInput(
                "TriangularMesh2d::observation_matrix requires at least 1 observation point"
                    .to_owned(),
            ));
        }
        let mut triplets = Vec::with_capacity(points.len() * 3);
        for (row, &pt) in points.iter().enumerate() {
            let Some((t_idx, bary)) = self.barycentric_locate(pt) else {
                return Err(SoError::InvalidInput(format!(
                    "observation point {row} ([{:.6}, {:.6}]) lies outside the 2D mesh domain",
                    pt[0], pt[1]
                )));
            };
            let tri = self.triangles[t_idx];
            for k in 0..3 {
                if bary[k] > 0.0 {
                    triplets.push((row, tri[k], bary[k]));
                }
            }
        }
        SparseCsc::from_triplets(points.len(), self.n_vertices(), &triplets)
    }
}

/// 2D FEM SPDE Matérn ($\alpha = 2, \nu = 1$) Gaussian Markov Random Field model
/// (Lindgren, Rue & Lindström 2011) with 1-time AMD [`SymbolicSparseCholesky`] reuse.
#[derive(Debug, Clone)]
pub struct FemSpdeMatern {
    mesh: TriangularMesh2d,
    kappa: f64,
    tau: f64,
    symbolic: SymbolicSparseCholesky,
    c_lower_vals: Vec<f64>,
    g_lower_vals: Vec<f64>,
    gcg_lower_vals: Vec<f64>,
    q_lower_vals: Vec<f64>,
    chol: SparseCholesky,
    ws_bytes: usize,
}

/// Posterior GMRF state obtained by conditioning [`FemSpdeMatern`] on Gaussian observations
/// $y = A u + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, \sigma_\varepsilon^2 I)$.
#[derive(Debug, Clone)]
pub struct SpdePosterior {
    mesh: TriangularMesh2d,
    vertex_mean: Vec<f64>,
    chol_post: SparseCholesky,
    selinv: SparseSelInv,
    marginal_log_likelihood: f64,
}

impl FemSpdeMatern {
    /// Assemble and factor the 2D FEM SPDE Matérn ($\nu = 1$) precision matrix
    /// $Q(\kappa, \tau) = \tau^2 (\kappa^4 C + 2\kappa^2 G + G C^{-1} G)$ on `mesh`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if $\kappa \le 0$ or $\tau \le 0$, or propagates
    /// sparse factorization errors.
    pub fn new(mesh: TriangularMesh2d, kappa: f64, tau: f64) -> SoResult<Self> {
        validate_positive("kappa", kappa)?;
        validate_positive("tau", tau)?;

        let nv = mesh.n_vertices();
        let mut c_diag = vec![0.0_f64; nv];
        let mut g_rows: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nv];

        // Element-by-element assembly of lumped mass C and cotangent stiffness G.
        for &[i0, i1, i2] in mesh.triangles() {
            let v0 = mesh.vertices()[i0];
            let v1 = mesh.vertices()[i1];
            let v2 = mesh.vertices()[i2];
            let area = triangle_area(v0, v1, v2);
            let third_area = area / 3.0;
            c_diag[i0] += third_area;
            c_diag[i1] += third_area;
            c_diag[i2] += third_area;

            // Opposite edge vectors: e_a = v_{(a+2)%3} - v_{(a+1)%3}
            let e = [
                [v2[0] - v1[0], v2[1] - v1[1]],
                [v0[0] - v2[0], v0[1] - v2[1]],
                [v1[0] - v0[0], v1[1] - v0[1]],
            ];
            let idx = [i0, i1, i2];
            let inv_4area = 1.0 / (4.0 * area);
            for a in 0..3 {
                for b in 0..3 {
                    let dot_ab = e[a][0] * e[b][0] + e[a][1] * e[b][1];
                    *g_rows[idx[a]].entry(idx[b]).or_insert(0.0) += dot_ab * inv_4area;
                }
            }
        }

        // Assemble lower-triangle pattern of C + G + G C^{-1} G.
        let mut lower_cols: Vec<BTreeMap<usize, (f64, f64, f64)>> = vec![BTreeMap::new(); nv];
        for i in 0..nv {
            lower_cols[i].insert(i, (c_diag[i], 0.0, 0.0));
        }
        for (i, row) in g_rows.iter().enumerate() {
            for (&j, &g_ij) in row {
                if i >= j {
                    let entry = lower_cols[j].entry(i).or_insert((0.0, 0.0, 0.0));
                    entry.1 += g_ij;
                }
            }
        }
        // G C^{-1} G = sum_k c_k^{-1} G_{\cdot, k} G_{\cdot, k}^T
        for (k, row_k) in g_rows.iter().enumerate() {
            let inv_ck = 1.0 / c_diag[k];
            let entries_k: Vec<(usize, f64)> = row_k.iter().map(|(&r, &v)| (r, v)).collect();
            for a in 0..entries_k.len() {
                let (ra, va) = entries_k[a];
                for &(rb, vb) in &entries_k[a..] {
                    // Entries in BTreeMap are strictly increasing: rb >= ra.
                    let entry = lower_cols[ra].entry(rb).or_insert((0.0, 0.0, 0.0));
                    entry.2 += va * vb * inv_ck;
                }
            }
        }

        let mut lower_col_ptr = Vec::with_capacity(nv + 1);
        let mut lower_row_idx = Vec::new();
        let mut c_lower_vals = Vec::new();
        let mut g_lower_vals = Vec::new();
        let mut gcg_lower_vals = Vec::new();
        lower_col_ptr.push(0);

        for col_map in &lower_cols {
            for (&row, &(cv, gv, gcgv)) in col_map {
                lower_row_idx.push(row);
                c_lower_vals.push(cv);
                g_lower_vals.push(gv);
                gcg_lower_vals.push(gcgv);
            }
            lower_col_ptr.push(lower_row_idx.len());
        }

        let symbolic =
            SymbolicSparseCholesky::analyze_lower_pattern(nv, lower_col_ptr, lower_row_idx)?;
        let q_lower_vals =
            combine_spde_precision(&c_lower_vals, &g_lower_vals, &gcg_lower_vals, kappa, tau);
        let factor_bytes = symbolic.factor_workspace_bytes()?;
        let mut ws = Workspace::with_capacity_bytes(factor_bytes.max(1024)).map_err(map_error)?;
        let chol = SparseCholesky::factor_values_with_symbolic(&symbolic, &q_lower_vals, &mut ws)?;
        let ws_bytes = factor_bytes
            .max(chol.refactor_workspace_bytes()?)
            .max(chol.selinv_workspace_bytes()?)
            .max(1024);

        Ok(Self {
            mesh,
            kappa,
            tau,
            symbolic,
            c_lower_vals,
            g_lower_vals,
            gcg_lower_vals,
            q_lower_vals,
            chol,
            ws_bytes,
        })
    }

    /// Construct a 2D FEM SPDE Matérn ($\nu = 1$) model from physical correlation range
    /// $\rho_{\text{range}} = \sqrt{8}/\kappa$ and marginal standard deviation
    /// $\sigma = 1 / (\sqrt{4\pi}\kappa\tau)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `range <= 0` or `marginal_std <= 0`.
    pub fn from_range_and_sigma(
        mesh: TriangularMesh2d,
        range: f64,
        marginal_std: f64,
    ) -> SoResult<Self> {
        validate_positive("range", range)?;
        validate_positive("marginal_std", marginal_std)?;
        let kappa = 8.0_f64.sqrt() / range;
        let tau = 1.0 / ((4.0 * PI).sqrt() * kappa * marginal_std);
        Self::new(mesh, kappa, tau)
    }

    /// Update $(\kappa, \tau)$ in place reusing the existing AMD symbolic analysis.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::SingularMatrix`] on invalid parameters.
    pub fn update_params(&mut self, kappa: f64, tau: f64) -> SoResult<()> {
        validate_positive("kappa", kappa)?;
        validate_positive("tau", tau)?;
        self.q_lower_vals = combine_spde_precision(
            &self.c_lower_vals,
            &self.g_lower_vals,
            &self.gcg_lower_vals,
            kappa,
            tau,
        );
        let mut ws = Workspace::with_capacity_bytes(self.ws_bytes).map_err(map_error)?;
        self.chol
            .refactor_values_into(&self.q_lower_vals, &mut ws)?;
        self.kappa = kappa;
        self.tau = tau;
        Ok(())
    }

    /// Underlying 2D triangular mesh.
    #[inline]
    #[must_use]
    pub const fn mesh(&self) -> &TriangularMesh2d {
        &self.mesh
    }

    /// SPDE spatial scale parameter $\kappa$.
    #[inline]
    #[must_use]
    pub const fn kappa(&self) -> f64 {
        self.kappa
    }

    /// SPDE precision scale parameter $\tau$.
    #[inline]
    #[must_use]
    pub const fn tau(&self) -> f64 {
        self.tau
    }

    /// Theoretical continuous Matérn ($\nu = 1$) practical range $\sqrt{8} / \kappa$.
    #[inline]
    #[must_use]
    pub fn theoretical_range(&self) -> f64 {
        8.0_f64.sqrt() / self.kappa
    }

    /// Theoretical continuous Matérn ($\nu = 1$) marginal variance $1 / (4\pi \kappa^2 \tau^2)$.
    #[inline]
    #[must_use]
    pub fn theoretical_variance(&self) -> f64 {
        1.0 / (4.0 * PI * self.kappa * self.kappa * self.tau * self.tau)
    }

    /// Exact log-determinant $\ln \det Q(\kappa, \tau)$.
    ///
    /// # Errors
    ///
    /// Propagates [`SparseCholesky::log_det`] errors.
    pub fn precision_log_det(&self) -> SoResult<f64> {
        self.chol.log_det()
    }

    /// Exact prior marginal vertex variances $\operatorname{diag}(Q^{-1})$ via Takahashi selected inverse.
    ///
    /// # Errors
    ///
    /// Propagates [`SparseCholesky::inverse_diag`] errors.
    pub fn prior_vertex_variances(&self) -> SoResult<Vec<f64>> {
        self.chol.inverse_diag()
    }

    /// Materialize the lower-triangle (`row >= col`) sparse precision matrix $Q(\kappa, \tau)$.
    ///
    /// # Errors
    ///
    /// Propagates [`SparseCsc::from_csc`] errors.
    pub fn precision_lower_csc(&self) -> SoResult<SparseCsc> {
        let nv = self.mesh.n_vertices();
        SparseCsc::from_csc(
            nv,
            nv,
            self.symbolic.lower_col_ptr().to_vec(),
            self.symbolic.lower_row_idx().to_vec(),
            self.q_lower_vals.clone(),
        )
    }

    /// Condition the SPDE Matérn prior on Gaussian observations $y = A u + \varepsilon$,
    /// $\varepsilon \sim \mathcal{N}(0, \sigma_\varepsilon^2 I)$, reusing the exact same
    /// [`SymbolicSparseCholesky`] pattern.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InvalidInput`],
    /// [`SoError::NonFiniteInput`], or sparse factorization errors.
    pub fn condition(
        &self,
        obs_points: &[[f64; 2]],
        y: &[f64],
        noise_var: f64,
    ) -> SoResult<SpdePosterior> {
        let n_obs = obs_points.len();
        if n_obs == 0 {
            return Err(SoError::InsufficientObservations {
                context: "FemSpdeMatern::condition".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if y.len() != n_obs {
            return Err(SoError::DimensionMismatch {
                context: "FemSpdeMatern::condition y".to_owned(),
                expected: n_obs,
                actual: y.len(),
            });
        }
        validate_finite_slice("y", y)?;
        validate_positive("noise_var", noise_var)?;

        let nv = self.mesh.n_vertices();
        let inv_noise = 1.0 / noise_var;

        // Accumulate \sigma_eps^{-2} A^T A onto the exact existing lower pattern and compute \sigma_eps^{-2} A^T y.
        let mut ata_lower: HashMap<(usize, usize), f64> = HashMap::new();
        let mut rhs = vec![0.0_f64; nv];
        let mut obs_locs: Vec<([usize; 3], [f64; 3])> = Vec::with_capacity(n_obs);

        for (idx, &pt) in obs_points.iter().enumerate() {
            let Some((t_idx, bary)) = self.mesh.barycentric_locate(pt) else {
                return Err(SoError::InvalidInput(format!(
                    "observation point {idx} ([{:.6}, {:.6}]) lies outside the 2D mesh domain",
                    pt[0], pt[1]
                )));
            };
            let tri = self.mesh.triangles()[t_idx];
            obs_locs.push((tri, bary));
            let yi = y[idx];
            for a in 0..3 {
                rhs[tri[a]] += inv_noise * bary[a] * yi;
                for b in 0..3 {
                    let ra = tri[a];
                    let rb = tri[b];
                    if ra >= rb {
                        *ata_lower.entry((ra, rb)).or_insert(0.0) += inv_noise * bary[a] * bary[b];
                    }
                }
            }
        }

        let mut post_lower_vals = self.q_lower_vals.clone();
        let col_ptr = self.symbolic.lower_col_ptr();
        let row_idx = self.symbolic.lower_row_idx();
        for ((r, c), add_v) in ata_lower {
            let rows = &row_idx[col_ptr[c]..col_ptr[c + 1]];
            let pos = rows.binary_search(&r).map_err(|_| {
                SoError::NumericalInstability(format!(
                    "SPDE observation clique ({r}, {c}) missing from fixed 2-ring pattern"
                ))
            })?;
            post_lower_vals[col_ptr[c] + pos] += add_v;
        }

        let mut ws = Workspace::with_capacity_bytes(self.ws_bytes).map_err(map_error)?;
        let chol_post =
            SparseCholesky::factor_values_with_symbolic(&self.symbolic, &post_lower_vals, &mut ws)?;
        let vertex_mean = chol_post.solve(&rhs)?;
        let selinv = chol_post.selected_inverse()?;

        let log_det_q = self.chol.log_det()?;
        let log_det_q_post = chol_post.log_det()?;

        // y^T (y - A \hat{u})
        let mut y_resid_dot = 0.0_f64;
        for (idx, &(tri, bary)) in obs_locs.iter().enumerate() {
            let a_u = bary[0] * vertex_mean[tri[0]]
                + bary[1] * vertex_mean[tri[1]]
                + bary[2] * vertex_mean[tri[2]];
            y_resid_dot += y[idx] * (y[idx] - a_u);
        }
        let marginal_log_likelihood = 0.5 * log_det_q
            - 0.5 * log_det_q_post
            - 0.5 * (n_obs as f64) * (2.0 * PI * noise_var).ln()
            - 0.5 * inv_noise * y_resid_dot;

        Ok(SpdePosterior {
            mesh: self.mesh.clone(),
            vertex_mean,
            chol_post,
            selinv,
            marginal_log_likelihood,
        })
    }
}

impl SpdePosterior {
    /// Posterior mean vector $\hat{u} \in \mathbb{R}^V$ at mesh vertices.
    #[inline]
    #[must_use]
    pub fn vertex_mean(&self) -> &[f64] {
        &self.vertex_mean
    }

    /// Exact posterior marginal variances $\operatorname{diag}(Q_{\text{post}}^{-1})$ at mesh vertices.
    ///
    /// # Errors
    ///
    /// Propagates [`SparseCholesky::inverse_diag`] errors.
    pub fn vertex_variances(&self) -> SoResult<Vec<f64>> {
        self.chol_post.inverse_diag()
    }

    /// Exact Gaussian marginal log-likelihood $\ln p(y \mid \kappa, \tau, \sigma_\varepsilon^2)$.
    #[inline]
    #[must_use]
    pub const fn marginal_log_likelihood(&self) -> f64 {
        self.marginal_log_likelihood
    }

    /// Predict posterior mean and exact continuous pointwise variance at arbitrary query locations
    /// inside the 2D mesh via barycentric interpolation and [`SparseSelInv::get`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any query point lies outside the mesh domain, or
    /// [`SoError::NumericalInstability`] if a required triangle clique entry is absent.
    pub fn predict(&self, query_points: &[[f64; 2]]) -> SoResult<KrigingPrediction> {
        let m = query_points.len();
        let mut mean = Vec::with_capacity(m);
        let mut variance = Vec::with_capacity(m);
        let mut std_error = Vec::with_capacity(m);

        for (q_idx, &pt) in query_points.iter().enumerate() {
            let Some((t_idx, bary)) = self.mesh.barycentric_locate(pt) else {
                return Err(SoError::InvalidInput(format!(
                    "query point {q_idx} ([{:.6}, {:.6}]) lies outside the 2D mesh domain",
                    pt[0], pt[1]
                )));
            };
            let tri = self.mesh.triangles()[t_idx];
            let mu = bary[0] * self.vertex_mean[tri[0]]
                + bary[1] * self.vertex_mean[tri[1]]
                + bary[2] * self.vertex_mean[tri[2]];

            // Exact continuous variance: sum_{a,b=0}^2 lambda_a lambda_b (Q_post^{-1})_{i_a, i_b}
            // Using lower-triangle convention `(i_a.max(i_b), i_a.min(i_b))` per #202 #3!
            let mut var = 0.0_f64;
            for a in 0..3 {
                for b in 0..3 {
                    let row = tri[a].max(tri[b]);
                    let col = tri[a].min(tri[b]);
                    let cov_ab = self.selinv.get(row, col).ok_or_else(|| {
                        SoError::NumericalInstability(format!(
                            "SpdePosterior::predict missing selected inverse entry ({row}, {col})"
                        ))
                    })?;
                    var += bary[a] * bary[b] * cov_ab;
                }
            }
            let var_clamped = var.max(0.0);
            mean.push(mu);
            variance.push(var_clamped);
            std_error.push(var_clamped.sqrt());
        }

        Ok(KrigingPrediction {
            mean,
            variance,
            std_error,
        })
    }
}

#[inline]
fn triangle_area(v0: [f64; 2], v1: [f64; 2], v2: [f64; 2]) -> f64 {
    0.5 * ((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (v1[1] - v0[1])).abs()
}

fn combine_spde_precision(
    c_vals: &[f64],
    g_vals: &[f64],
    gcg_vals: &[f64],
    kappa: f64,
    tau: f64,
) -> Vec<f64> {
    let tau2 = tau * tau;
    let k2 = kappa * kappa;
    let k4 = k2 * k2;
    let mut out = Vec::with_capacity(c_vals.len());
    for i in 0..c_vals.len() {
        out.push(tau2 * (k4 * c_vals[i] + 2.0 * k2 * g_vals[i] + gcg_vals[i]));
    }
    out
}
