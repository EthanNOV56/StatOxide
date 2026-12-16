//! Synthetic Control Methods and Synthetic Difference-in-Differences:
//! - [`SyntheticControl`] (Abadie, Diamond & Hainmueller 2010, 2015): simplex donor weights
//!   via [`so_optim::solve_qp`], pre/post RMSPE diagnostics, and Rayon-parallel in-space
//!   placebo permutation inference.
//! - [`SyntheticDid`] (Arkhangelsky et al. 2021): noise-calibrated regularized simplex unit
//!   weights $\hat{\omega}$ and time weights $\hat{\lambda}$, weighted two-way FE double-difference
//!   estimator $\hat{\tau}^{\text{sdid}}$, and Placebo / Jackknife / Bootstrap standard errors.
//! - [`AugmentedSynth`] (Ben-Michael, Feller & Rothstein 2021): Ridge-Augmented Synthetic Control
//!   (ASCM) bias correction with automatic leave-one-period-out CV penalty selection.

use std::collections::BTreeSet;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SoRng, validate_non_negative, validate_positive};
use so_dist::{ContinuousDist, Normal};
use so_linalg::{CholeskySolver, Mat, MatRef, col_ref_from_slice, col_to_vec, validate_finite_mat};
use so_optim::{IpmConfig, solve_qp};

use crate::utils::{
    exact_pow2_scale, mat_t_vec_mul, mat_vec_mul, normal_two_sided_p, symmetrize, validate_alpha,
};

// ============================================================================
// Shared Simplex QP Helper
// ============================================================================

/// Solve $\min_{w \in \Delta^d} \frac{1}{2} w^\top H w + c^\top w$ via [`so_optim::solve_qp`].
fn solve_simplex_qp(h_mat: MatRef<'_, f64>, c_vec: &[f64], tol: f64) -> SoResult<Vec<f64>> {
    let d = h_mat.nrows();
    if d == 0 {
        return Err(SoError::InvalidInput(
            "solve_simplex_qp requires at least 1 weight variable".to_owned(),
        ));
    }
    if d == 1 {
        return Ok(vec![1.0]);
    }

    // Scale H and c jointly by an exact power of two so IPM KKT tolerances are scale-invariant.
    let mut scale_ref = 0.0_f64;
    for i in 0..d {
        scale_ref = scale_ref.max(h_mat[(i, i)].abs()).max(c_vec[i].abs());
    }
    if !scale_ref.is_finite() || scale_ref <= 0.0 {
        return Ok(vec![1.0 / (d as f64); d]);
    }
    let s_qp = exact_pow2_scale(scale_ref);
    let inv_sqp = 1.0 / s_qp;

    let mut h_sym = Mat::from_fn(d, d, |i, j| 0.5 * (h_mat[(i, j)] + h_mat[(j, i)]) * inv_sqp);
    let c_scaled: Vec<f64> = c_vec.iter().map(|&v| v * inv_sqp).collect();
    let eq_a = Mat::from_fn(1, d, |_, _| 1.0);
    let eq_b = [1.0_f64];
    let ineq_g = Mat::from_fn(d, d, |i, j| if i == j { -1.0 } else { 0.0 });
    let ineq_h = vec![0.0_f64; d];
    let ipm_cfg = IpmConfig {
        max_iter: 200,
        tol,
        ..IpmConfig::default()
    };

    let qp_res = match solve_qp(
        h_sym.as_ref(),
        &c_scaled,
        Some((eq_a.as_ref(), &eq_b)),
        Some((ineq_g.as_ref(), &ineq_h)),
        &ipm_cfg,
    ) {
        Ok(res) => res,
        Err(_) => {
            let mut tr = 0.0_f64;
            for i in 0..d {
                tr += h_sym[(i, i)].abs();
            }
            let eps = 1e-10 * (tr / (d as f64)).max(1e-12);
            for i in 0..d {
                h_sym[(i, i)] += eps;
            }
            solve_qp(
                h_sym.as_ref(),
                &c_scaled,
                Some((eq_a.as_ref(), &eq_b)),
                Some((ineq_g.as_ref(), &ineq_h)),
                &ipm_cfg,
            )?
        }
    };

    let mut w: Vec<f64> = qp_res.x.into_iter().map(|v| v.max(0.0)).collect();
    let sum: f64 = w.iter().sum();
    if sum > 1e-15 && sum.is_finite() {
        for wi in &mut w {
            *wi /= sum;
        }
    } else {
        w.fill(1.0 / (d as f64));
    }
    Ok(w)
}

// ============================================================================
// 1. Abadie–Diamond–Hainmueller Synthetic Control (`SyntheticControl`)
// ============================================================================

/// Configuration for [`SyntheticControl`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthConfig {
    /// Small quadratic ridge stabilization on donor weights for uniqueness when $N_0 > T_{\text{pre}}$ (default `1e-10`).
    pub ridge: f64,
    /// Run Rayon-parallel in-space placebo permutations across all $N$ units (default `true`).
    pub run_placebo: bool,
    /// Interior-point KKT tolerance for simplex QP solves (default `1e-10`).
    pub ipm_tol: f64,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            ridge: 1e-10,
            run_placebo: true,
            ipm_tol: 1e-10,
        }
    }
}

impl SynthConfig {
    fn validate(&self) -> SoResult<()> {
        validate_non_negative("SynthConfig::ridge", self.ridge)?;
        validate_positive("SynthConfig::ipm_tol", self.ipm_tol)?;
        Ok(())
    }
}

/// Fitted Abadie–Diamond–Hainmueller Synthetic Control result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthFit {
    /// Row index of the treated unit in `y_panel`.
    pub treated_unit: usize,
    /// First treated period column index (`0..treat_time` are pre-treatment).
    pub treat_time: usize,
    /// Donor unit row indices aligned with `weights`.
    pub donor_units: Vec<usize>,
    /// Optimal simplex donor weights $w \in \Delta^{N_0}$ ($w_j \ge 0, \sum w_j = 1$).
    pub weights: Vec<f64>,
    /// Observed treated unit trajectory $Y_{1, t}$ (length $T$).
    pub treated_outcome: Vec<f64>,
    /// Synthetic control counterfactual trajectory $\hat{Y}_{1, t}^{\text{SC}}$ (length $T$).
    pub synthetic_outcome: Vec<f64>,
    /// Period-by-period treatment gap $Y_{1, t} - \hat{Y}_{1, t}^{\text{SC}}$ (length $T$).
    pub att_by_period: Vec<f64>,
    /// Average post-treatment ATT across $t \ge \text{treat\_time}$.
    pub att: f64,
    /// Pre-treatment Root Mean Squared Prediction Error (RMSPE).
    pub pre_rmspe: f64,
    /// Post-treatment Root Mean Squared Prediction Error (RMSPE).
    pub post_rmspe: f64,
    /// Ratio `post_rmspe / pre_rmspe` (Abadie–Diamond–Hainmueller placebo test statistic).
    pub rmspe_ratio: f64,
    /// In-space placebo permutation p-value $\frac{1}{N}\sum_{u=0}^{N-1} \mathbb{1}(\text{ratio}_u \ge \text{ratio}_{\text{treated}})$.
    pub placebo_p_value: Option<f64>,
    /// RMSPE ratios across all $N$ units (populated when `config.run_placebo == true`).
    pub placebo_ratios: Option<Vec<f64>>,
}

/// Abadie, Diamond & Hainmueller (2010, 2015) Synthetic Control estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct SyntheticControl;

impl SyntheticControl {
    /// Fit a Synthetic Control model on panel outcome matrix `y_panel` ($N \times T$),
    /// matching pre-treatment outcomes $t \in 0..\text{treat\_time}$ for `treated_unit`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid unit/period indices, non-finite panel values,
    /// or QP solver failure.
    pub fn fit(
        y_panel: MatRef<'_, f64>,
        treated_unit: usize,
        treat_time: usize,
        config: &SynthConfig,
    ) -> SoResult<SynthFit> {
        Self::fit_with_covariates(y_panel, None, None, treated_unit, treat_time, config)
    }

    /// Fit a Synthetic Control model matching pre-treatment outcomes plus optional unit
    /// `covariates` ($N \times K$) with optional diagonal predictor `feature_weights`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, negative feature weights, or QP failure.
    pub fn fit_with_covariates(
        y_panel: MatRef<'_, f64>,
        covariates: Option<MatRef<'_, f64>>,
        feature_weights: Option<&[f64]>,
        treated_unit: usize,
        treat_time: usize,
        config: &SynthConfig,
    ) -> SoResult<SynthFit> {
        config.validate()?;
        let n_units = y_panel.nrows();
        let n_periods = y_panel.ncols();
        if n_units < 2 {
            return Err(SoError::InsufficientObservations {
                context: "SyntheticControl units".to_owned(),
                required: 2,
                actual: n_units,
            });
        }
        if treated_unit >= n_units {
            return Err(SoError::InvalidInput(format!(
                "SyntheticControl treated_unit {treated_unit} out of bounds (n_units={n_units})"
            )));
        }
        if treat_time == 0 || treat_time >= n_periods {
            return Err(SoError::InvalidInput(format!(
                "SyntheticControl requires 1 <= treat_time < n_periods ({n_periods}), got {treat_time}"
            )));
        }
        validate_finite_mat("y_panel", y_panel)?;

        let k_cov = if let Some(cov) = covariates {
            if cov.nrows() != n_units {
                return Err(SoError::DimensionMismatch {
                    context: "SyntheticControl covariates rows".to_owned(),
                    expected: n_units,
                    actual: cov.nrows(),
                });
            }
            validate_finite_mat("covariates", cov)?;
            cov.ncols()
        } else {
            0usize
        };
        let n_features = treat_time + k_cov;

        let v_diag: Vec<f64> = match feature_weights {
            Some(v) => {
                if v.len() != n_features {
                    return Err(SoError::DimensionMismatch {
                        context: "SyntheticControl feature_weights".to_owned(),
                        expected: n_features,
                        actual: v.len(),
                    });
                }
                for (i, &vi) in v.iter().enumerate() {
                    if !vi.is_finite() || vi < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "feature weight at index {i} must be finite and non-negative, got {vi}"
                        )));
                    }
                }
                v.to_vec()
            }
            None => vec![1.0_f64; n_features],
        };

        let mut fit = fit_scm_single_unit(
            y_panel,
            covariates,
            &v_diag,
            treated_unit,
            treat_time,
            config,
        )?;

        if config.run_placebo {
            let ratios: Vec<f64> = (0..n_units)
                .into_par_iter()
                .map(|u| {
                    if u == treated_unit {
                        fit.rmspe_ratio
                    } else {
                        fit_scm_single_unit(y_panel, covariates, &v_diag, u, treat_time, config)
                            .map_or(0.0, |f| f.rmspe_ratio)
                    }
                })
                .collect();
            let count_ge = ratios
                .iter()
                .filter(|&&r| r >= fit.rmspe_ratio - 1e-12)
                .count();
            fit.placebo_p_value = Some((count_ge as f64) / (n_units as f64));
            fit.placebo_ratios = Some(ratios);
        }

        Ok(fit)
    }
}

fn fit_scm_single_unit(
    y_panel: MatRef<'_, f64>,
    covariates: Option<MatRef<'_, f64>>,
    v_diag: &[f64],
    treated_unit: usize,
    treat_time: usize,
    config: &SynthConfig,
) -> SoResult<SynthFit> {
    let n_units = y_panel.nrows();
    let n_periods = y_panel.ncols();
    let n_donors = n_units - 1;
    let donor_units: Vec<usize> = (0..n_units).filter(|&u| u != treated_unit).collect();
    let n_features = v_diag.len();

    // Feature matrix X0 (n_features x n_donors) and target x1 (n_features).
    let mut x1 = vec![0.0_f64; n_features];
    let mut x0 = Mat::<f64>::zeros(n_features, n_donors);
    for t in 0..treat_time {
        x1[t] = y_panel[(treated_unit, t)];
        for (j, &du) in donor_units.iter().enumerate() {
            x0[(t, j)] = y_panel[(du, t)];
        }
    }
    if let Some(cov) = covariates {
        let k_cov = cov.ncols();
        for c in 0..k_cov {
            x1[treat_time + c] = cov[(treated_unit, c)];
            for (j, &du) in donor_units.iter().enumerate() {
                x0[(treat_time + c, j)] = cov[(du, c)];
            }
        }
    }

    // QP: min 0.5 w' (2 * (X0' V X0 + ridge I)) w + (-2 * X0' V x1)' w  s.t. 1'w = 1, w >= 0.
    let mut h_qp = Mat::<f64>::zeros(n_donors, n_donors);
    let mut c_qp = vec![0.0_f64; n_donors];
    for j in 0..n_donors {
        let mut cj = 0.0_f64;
        for f in 0..n_features {
            cj += v_diag[f] * x0[(f, j)] * x1[f];
        }
        c_qp[j] = -2.0 * cj;
        for i in j..n_donors {
            let mut hij = 0.0_f64;
            for f in 0..n_features {
                hij += v_diag[f] * x0[(f, i)] * x0[(f, j)];
            }
            let val = 2.0 * hij;
            h_qp[(i, j)] = val;
            h_qp[(j, i)] = val;
        }
        h_qp[(j, j)] += 2.0 * config.ridge;
    }

    let weights = solve_simplex_qp(h_qp.as_ref(), &c_qp, config.ipm_tol)?;

    let mut treated_outcome = Vec::with_capacity(n_periods);
    let mut synthetic_outcome = Vec::with_capacity(n_periods);
    let mut att_by_period = Vec::with_capacity(n_periods);
    for t in 0..n_periods {
        let yt = y_panel[(treated_unit, t)];
        let mut y_syn = 0.0_f64;
        for (&du, &w) in donor_units.iter().zip(weights.iter()) {
            y_syn += w * y_panel[(du, t)];
        }
        treated_outcome.push(yt);
        synthetic_outcome.push(y_syn);
        att_by_period.push(yt - y_syn);
    }

    let t_pre = treat_time as f64;
    let t_post = (n_periods - treat_time) as f64;
    let pre_mse: f64 = att_by_period[..treat_time]
        .iter()
        .map(|&g| g * g)
        .sum::<f64>()
        / t_pre;
    let post_mse: f64 = att_by_period[treat_time..]
        .iter()
        .map(|&g| g * g)
        .sum::<f64>()
        / t_post;
    let att: f64 = att_by_period[treat_time..].iter().sum::<f64>() / t_post;
    let pre_rmspe = pre_mse.max(0.0).sqrt();
    let post_rmspe = post_mse.max(0.0).sqrt();
    let mut y_max_abs = 0.0_f64;
    for t in 0..n_periods {
        for u in 0..n_units {
            y_max_abs = y_max_abs.max(y_panel[(u, t)].abs());
        }
    }
    let rmspe_tol = 64.0 * f64::EPSILON * y_max_abs;
    let rmspe_ratio = if pre_rmspe > rmspe_tol {
        post_rmspe / pre_rmspe
    } else if post_rmspe > rmspe_tol {
        f64::INFINITY
    } else {
        1.0
    };

    Ok(SynthFit {
        treated_unit,
        treat_time,
        donor_units,
        weights,
        treated_outcome,
        synthetic_outcome,
        att_by_period,
        att,
        pre_rmspe,
        post_rmspe,
        rmspe_ratio,
        placebo_p_value: None,
        placebo_ratios: None,
    })
}

// ============================================================================
// 2. Arkhangelsky et al. (2021) Synthetic Difference-in-Differences (`SyntheticDid`)
// ============================================================================

/// Standard-error estimation method for [`SyntheticDid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SdidSeMethod {
    /// Placebo variance estimator (Arkhangelsky et al. 2021 Algorithm 4; works for $N_{\text{tr}} \ge 1$).
    #[default]
    Placebo,
    /// Leave-one-unit-out jackknife variance estimator (Algorithm 3; requires $N_{\text{tr}} \ge 2$).
    Jackknife,
    /// Unit-level nonparametric bootstrap variance estimator (Algorithm 2; requires $N_{\text{tr}} \ge 2$).
    Bootstrap,
}

/// Configuration for [`SyntheticDid`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SdidConfig {
    /// Variance estimator (`Placebo`, `Jackknife`, or `Bootstrap`).
    pub se_method: SdidSeMethod,
    /// Number of replications for `Placebo` or `Bootstrap` SEs (default `200`).
    pub n_reps: usize,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
    /// Significance level for confidence interval (default `0.05`).
    pub alpha: f64,
    /// Optional explicit unit-weight regularization $\zeta_\omega$ (`None` uses noise-calibrated
    /// $(N_{\text{tr}} T_{\text{post}})^{1/4} \hat{\sigma}_\Delta$).
    pub zeta_unit: Option<f64>,
    /// Optional explicit time-weight regularization $\zeta_\lambda$ (`None` uses $10^{-6} \hat{\sigma}_\Delta$).
    pub zeta_time: Option<f64>,
    /// Interior-point KKT tolerance for simplex QP solves (default `1e-10`).
    pub ipm_tol: f64,
}

impl Default for SdidConfig {
    fn default() -> Self {
        Self {
            se_method: SdidSeMethod::Placebo,
            n_reps: 200,
            seed: 42,
            alpha: 0.05,
            zeta_unit: None,
            zeta_time: None,
            ipm_tol: 1e-10,
        }
    }
}

impl SdidConfig {
    fn validate(&self) -> SoResult<()> {
        validate_alpha(self.alpha)?;
        validate_positive("SdidConfig::ipm_tol", self.ipm_tol)?;
        if self.n_reps < 2 {
            return Err(SoError::InvalidInput(format!(
                "SdidConfig::n_reps must be at least 2, got {}",
                self.n_reps
            )));
        }
        if let Some(zu) = self.zeta_unit {
            validate_non_negative("SdidConfig::zeta_unit", zu)?;
        }
        if let Some(zt) = self.zeta_time {
            validate_non_negative("SdidConfig::zeta_time", zt)?;
        }
        Ok(())
    }
}

/// Fitted Synthetic Difference-in-Differences result returned by [`SyntheticDid::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SdidFit {
    /// Weighted two-way FE SDID point estimate $\hat{\tau}^{\text{sdid}}$.
    pub att: f64,
    /// Estimated standard error under `config.se_method`.
    pub std_error: f64,
    /// Asymptotic $z$-statistic.
    pub z_value: f64,
    /// Two-sided $p$-value.
    pub p_value: f64,
    /// $(1 - \alpha)$ confidence interval.
    pub conf_int: ConfInt,
    /// Optimal regularized simplex unit weights $\hat{\omega} \in \Delta^{N_{\text{co}}}$ aligned with `control_units`.
    pub unit_weights: Vec<f64>,
    /// Optimal simplex time weights $\hat{\lambda} \in \Delta^{T_{\text{pre}}}$ over pre-treatment periods.
    pub time_weights: Vec<f64>,
    /// Control unit row indices aligned with `unit_weights`.
    pub control_units: Vec<usize>,
    /// Treated unit row indices.
    pub treated_units: Vec<usize>,
    /// First treated period column index.
    pub treat_time: usize,
    /// Noise-calibrated unit regularization parameter $\zeta_\omega$.
    pub zeta_unit: f64,
    /// Time regularization parameter $\zeta_\lambda$.
    pub zeta_time: f64,
    /// Estimated control pre-treatment first-difference noise SD $\hat{\sigma}_\Delta$.
    pub sigma_delta: f64,
    /// SE method used.
    pub se_method: SdidSeMethod,
}

/// Arkhangelsky, Athey, Hirshberg, Imbens & Wager (2021) Synthetic Difference-in-Differences estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct SyntheticDid;

impl SyntheticDid {
    /// Fit Synthetic Difference-in-Differences on panel outcome matrix `y_panel` ($N \times T$)
    /// with block treatment adoption at `treat_time` for `treated_units`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid indices, fewer than 2 controls or 2 pre-periods,
    /// or incompatible SE method requirements (e.g. `Jackknife`/`Bootstrap` with $N_{\text{tr}} = 1$).
    pub fn fit(
        y_panel: MatRef<'_, f64>,
        treated_units: &[usize],
        treat_time: usize,
        config: &SdidConfig,
    ) -> SoResult<SdidFit> {
        config.validate()?;
        let n_units = y_panel.nrows();
        let n_periods = y_panel.ncols();
        validate_finite_mat("y_panel", y_panel)?;

        if treat_time < 2 || treat_time >= n_periods {
            return Err(SoError::InvalidInput(format!(
                "SyntheticDid requires 2 <= treat_time < n_periods ({n_periods}), got {treat_time}"
            )));
        }

        let tr_set: BTreeSet<usize> = treated_units.iter().copied().collect();
        if tr_set.is_empty() {
            return Err(SoError::InvalidInput(
                "SyntheticDid requires at least one treated unit".to_owned(),
            ));
        }
        for &u in &tr_set {
            if u >= n_units {
                return Err(SoError::InvalidInput(format!(
                    "SyntheticDid treated unit {u} out of bounds (n_units={n_units})"
                )));
            }
        }
        let tr_units: Vec<usize> = tr_set.iter().copied().collect();
        let co_units: Vec<usize> = (0..n_units).filter(|u| !tr_set.contains(u)).collect();
        if co_units.len() < 2 {
            return Err(SoError::InsufficientObservations {
                context: "SyntheticDid control units".to_owned(),
                required: 2,
                actual: co_units.len(),
            });
        }

        // Exact power-of-two panel equilibration for scale-equivariant SDID estimation & SEs.
        let n_cells = (n_units * n_periods) as f64;
        let mut y_sum = 0.0_f64;
        let mut y_max_abs = 0.0_f64;
        for t in 0..n_periods {
            for u in 0..n_units {
                let v = y_panel[(u, t)];
                y_sum += v;
                y_max_abs = y_max_abs.max(v.abs());
            }
        }
        let y_mean = y_sum / n_cells;
        let mut y_ss = 0.0_f64;
        for t in 0..n_periods {
            for u in 0..n_units {
                let d = y_panel[(u, t)] - y_mean;
                y_ss += d * d;
            }
        }
        let y_sd = (y_ss / (n_cells - 1.0).max(1.0)).sqrt();
        let scale_y = if y_sd.is_finite() && y_sd > 0.0 {
            exact_pow2_scale(y_sd)
        } else if y_max_abs.is_finite() && y_max_abs > 0.0 {
            exact_pow2_scale(y_max_abs)
        } else {
            1.0
        };
        let inv_sy = 1.0 / scale_y;
        let y_scaled = Mat::from_fn(n_units, n_periods, |u, t| y_panel[(u, t)] * inv_sy);
        let cfg_scaled = SdidConfig {
            zeta_unit: config.zeta_unit.map(|z| z * inv_sy),
            zeta_time: config.zeta_time.map(|z| z * inv_sy),
            ..config.clone()
        };

        let core = sdid_core(
            y_scaled.as_ref(),
            &co_units,
            &tr_units,
            treat_time,
            &cfg_scaled,
        )?;

        let std_error_s = match config.se_method {
            SdidSeMethod::Placebo => {
                if co_units.len() <= tr_units.len() {
                    return Err(SoError::InsufficientObservations {
                        context: "SyntheticDid Placebo SE requires n_control > n_treated"
                            .to_owned(),
                        required: tr_units.len() + 1,
                        actual: co_units.len(),
                    });
                }
                let n_co = co_units.len();
                let n_tr = tr_units.len();
                let streams = SoRng::seed(config.seed).split_streams(config.n_reps);
                let taus: Vec<f64> = streams
                    .into_par_iter()
                    .filter_map(|mut rng| {
                        let sample = rng.sample_indices_without_replacement(n_co, n_tr).ok()?;
                        let pseudo_tr_set: BTreeSet<usize> =
                            sample.iter().map(|&idx| co_units[idx]).collect();
                        let pseudo_tr: Vec<usize> = pseudo_tr_set.iter().copied().collect();
                        let pseudo_co: Vec<usize> = co_units
                            .iter()
                            .copied()
                            .filter(|u| !pseudo_tr_set.contains(u))
                            .collect();
                        if pseudo_co.len() < 2 {
                            return None;
                        }
                        sdid_core(
                            y_scaled.as_ref(),
                            &pseudo_co,
                            &pseudo_tr,
                            treat_time,
                            &cfg_scaled,
                        )
                        .ok()
                        .map(|c| c.att)
                    })
                    .collect();
                sample_sd(&taus)?
            }
            SdidSeMethod::Jackknife => {
                if tr_units.len() < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: "SyntheticDid Jackknife SE requires at least 2 treated units"
                            .to_owned(),
                        required: 2,
                        actual: tr_units.len(),
                    });
                }
                let all_units: Vec<usize> =
                    co_units.iter().chain(tr_units.iter()).copied().collect();
                let taus: Vec<f64> = all_units
                    .into_par_iter()
                    .filter_map(|drop_u| {
                        let co_sub: Vec<usize> =
                            co_units.iter().copied().filter(|&u| u != drop_u).collect();
                        let tr_sub: Vec<usize> =
                            tr_units.iter().copied().filter(|&u| u != drop_u).collect();
                        if co_sub.len() < 2 || tr_sub.is_empty() {
                            return None;
                        }
                        sdid_core(y_scaled.as_ref(), &co_sub, &tr_sub, treat_time, &cfg_scaled)
                            .ok()
                            .map(|c| c.att)
                    })
                    .collect();
                let m = taus.len();
                if m < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: "SyntheticDid Jackknife replicates".to_owned(),
                        required: 2,
                        actual: m,
                    });
                }
                let mean = taus.iter().sum::<f64>() / (m as f64);
                let ss: f64 = taus.iter().map(|&v| (v - mean).powi(2)).sum();
                (((m - 1) as f64) / (m as f64) * ss).max(0.0).sqrt()
            }
            SdidSeMethod::Bootstrap => {
                if tr_units.len() < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: "SyntheticDid Bootstrap SE requires at least 2 treated units"
                            .to_owned(),
                        required: 2,
                        actual: tr_units.len(),
                    });
                }
                let streams = SoRng::seed(config.seed).split_streams(config.n_reps);
                let taus: Vec<f64> = streams
                    .into_par_iter()
                    .filter_map(|mut rng| {
                        for _attempt in 0..20 {
                            let idx = rng.sample_indices_with_replacement(n_units, n_units).ok()?;
                            let mut b_co = Vec::new();
                            let mut b_tr = Vec::new();
                            for &u in &idx {
                                if tr_set.contains(&u) {
                                    b_tr.push(u);
                                } else {
                                    b_co.push(u);
                                }
                            }
                            if b_co.len() >= 2 && !b_tr.is_empty() {
                                return sdid_core(
                                    y_scaled.as_ref(),
                                    &b_co,
                                    &b_tr,
                                    treat_time,
                                    &cfg_scaled,
                                )
                                .ok()
                                .map(|c| c.att);
                            }
                        }
                        None
                    })
                    .collect();
                sample_sd(&taus)?
            }
        };

        let att = core.att * scale_y;
        let std_error = std_error_s * scale_y;
        let z_value = if std_error_s > 0.0 {
            core.att / std_error_s
        } else {
            0.0
        };
        let p_value = normal_two_sided_p(z_value);
        let z_crit = Normal::standard().ppf(1.0 - 0.5 * config.alpha);
        let conf_int = ConfInt::new(
            att - z_crit * std_error,
            att + z_crit * std_error,
            1.0 - config.alpha,
        )?;

        Ok(SdidFit {
            att,
            std_error,
            z_value,
            p_value,
            conf_int,
            unit_weights: core.omega,
            time_weights: core.lambda,
            control_units: co_units,
            treated_units: tr_units,
            treat_time,
            zeta_unit: core.zeta_unit * scale_y,
            zeta_time: core.zeta_time * scale_y,
            sigma_delta: core.sigma_delta * scale_y,
            se_method: config.se_method,
        })
    }
}

struct SdidCoreOutput {
    att: f64,
    omega: Vec<f64>,
    lambda: Vec<f64>,
    zeta_unit: f64,
    zeta_time: f64,
    sigma_delta: f64,
}

fn sdid_core(
    y_panel: MatRef<'_, f64>,
    co_units: &[usize],
    tr_units: &[usize],
    treat_time: usize,
    config: &SdidConfig,
) -> SoResult<SdidCoreOutput> {
    let n_co = co_units.len();
    let n_tr = tr_units.len();
    let t_pre = treat_time;
    let t_post = y_panel.ncols() - treat_time;

    // 1. Noise level sigma_delta from control pre-treatment first differences.
    let mut diffs = Vec::with_capacity(n_co * (t_pre - 1));
    for &u in co_units {
        for t in 0..(t_pre - 1) {
            diffs.push(y_panel[(u, t + 1)] - y_panel[(u, t)]);
        }
    }
    let sigma_delta = sample_sd(&diffs).unwrap_or(0.0);
    let sigma_eff = sigma_delta.max(1e-8);
    let zeta_unit = config
        .zeta_unit
        .unwrap_or_else(|| ((n_tr * t_post) as f64).powf(0.25) * sigma_eff);
    let zeta_time = config.zeta_time.unwrap_or(1e-6 * sigma_eff);

    // 2. Unit weights omega in Delta^{n_co} (eliminating intercept omega_0 via time-demeaning).
    let mut y_tr_pre = vec![0.0_f64; t_pre];
    for (t, slot) in y_tr_pre.iter_mut().enumerate() {
        let s: f64 = tr_units.iter().map(|&u| y_panel[(u, t)]).sum();
        *slot = s / (n_tr as f64);
    }
    let tr_pre_mean = y_tr_pre.iter().sum::<f64>() / (t_pre as f64);
    let y_tr_c: Vec<f64> = y_tr_pre.iter().map(|&v| v - tr_pre_mean).collect();

    let mut y_co_c = Mat::<f64>::zeros(t_pre, n_co);
    for (j, &u) in co_units.iter().enumerate() {
        let mean_u = (0..t_pre).map(|t| y_panel[(u, t)]).sum::<f64>() / (t_pre as f64);
        for t in 0..t_pre {
            y_co_c[(t, j)] = y_panel[(u, t)] - mean_u;
        }
    }

    let reg_u = zeta_unit * zeta_unit * (t_pre as f64);
    let mut h_u = Mat::<f64>::zeros(n_co, n_co);
    let mut c_u = vec![0.0_f64; n_co];
    for j in 0..n_co {
        let mut cj = 0.0_f64;
        for (t, &ytc) in y_tr_c.iter().enumerate() {
            cj += y_co_c[(t, j)] * ytc;
        }
        c_u[j] = -2.0 * cj;
        for i in j..n_co {
            let mut hij = 0.0_f64;
            for t in 0..t_pre {
                hij += y_co_c[(t, i)] * y_co_c[(t, j)];
            }
            let val = 2.0 * hij;
            h_u[(i, j)] = val;
            h_u[(j, i)] = val;
        }
        h_u[(j, j)] += 2.0 * reg_u;
    }
    let omega = solve_simplex_qp(h_u.as_ref(), &c_u, config.ipm_tol)?;

    // 3. Time weights lambda in Delta^{t_pre} (eliminating intercept lambda_0 via unit-demeaning).
    let mut y_co_post = vec![0.0_f64; n_co];
    for (i, &u) in co_units.iter().enumerate() {
        let s: f64 = (t_pre..(t_pre + t_post)).map(|t| y_panel[(u, t)]).sum();
        y_co_post[i] = s / (t_post as f64);
    }
    let post_mean = y_co_post.iter().sum::<f64>() / (n_co as f64);
    let y_post_c: Vec<f64> = y_co_post.iter().map(|&v| v - post_mean).collect();

    let mut y_time_c = Mat::<f64>::zeros(n_co, t_pre);
    for t in 0..t_pre {
        let mean_t = co_units.iter().map(|&u| y_panel[(u, t)]).sum::<f64>() / (n_co as f64);
        for (i, &u) in co_units.iter().enumerate() {
            y_time_c[(i, t)] = y_panel[(u, t)] - mean_t;
        }
    }

    let reg_t = zeta_time * zeta_time * (n_co as f64);
    let mut h_t = Mat::<f64>::zeros(t_pre, t_pre);
    let mut c_t = vec![0.0_f64; t_pre];
    for j in 0..t_pre {
        let mut cj = 0.0_f64;
        for (i, &ypc) in y_post_c.iter().enumerate() {
            cj += y_time_c[(i, j)] * ypc;
        }
        c_t[j] = -2.0 * cj;
        for i in j..t_pre {
            let mut hij = 0.0_f64;
            for r in 0..n_co {
                hij += y_time_c[(r, i)] * y_time_c[(r, j)];
            }
            let val = 2.0 * hij;
            h_t[(i, j)] = val;
            h_t[(j, i)] = val;
        }
        h_t[(j, j)] += 2.0 * reg_t;
    }
    let lambda = solve_simplex_qp(h_t.as_ref(), &c_t, config.ipm_tol)?;

    // 4. Weighted two-way FE SDID contrast.
    let mut y_tr_post_mean = 0.0_f64;
    for &u in tr_units {
        for t in t_pre..(t_pre + t_post) {
            y_tr_post_mean += y_panel[(u, t)];
        }
    }
    y_tr_post_mean /= (n_tr * t_post) as f64;

    let y_tr_pre_lam: f64 = y_tr_pre
        .iter()
        .zip(lambda.iter())
        .map(|(&yt, &lt)| yt * lt)
        .sum();

    let y_co_post_om: f64 = y_co_post
        .iter()
        .zip(omega.iter())
        .map(|(&yp, &wi)| yp * wi)
        .sum();

    let mut y_co_pre_om_lam = 0.0_f64;
    for (&u, &wi) in co_units.iter().zip(omega.iter()) {
        let mut row_lam = 0.0_f64;
        for (t, &lt) in lambda.iter().enumerate() {
            row_lam += lt * y_panel[(u, t)];
        }
        y_co_pre_om_lam += wi * row_lam;
    }

    let att = (y_tr_post_mean - y_tr_pre_lam) - (y_co_post_om - y_co_pre_om_lam);
    Ok(SdidCoreOutput {
        att,
        omega,
        lambda,
        zeta_unit,
        zeta_time,
        sigma_delta,
    })
}

fn sample_sd(vals: &[f64]) -> SoResult<f64> {
    let n = vals.len();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "SDID variance replicates".to_owned(),
            required: 2,
            actual: n,
        });
    }
    let mean = vals.iter().sum::<f64>() / (n as f64);
    let ss: f64 = vals.iter().map(|&v| (v - mean).powi(2)).sum();
    Ok((ss / ((n - 1) as f64)).max(0.0).sqrt())
}

// ============================================================================
// 3. Ben-Michael, Feller & Rothstein (2021) Ridge-Augmented SCM (`AugmentedSynth`)
// ============================================================================

/// Configuration for [`AugmentedSynth`] (Ridge-ASCM).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AugSynthConfig {
    /// Optional explicit Ridge penalty $\lambda > 0$ (`None` selects automatically via leave-one-period-out CV).
    pub lambda: Option<f64>,
    /// Small stabilization ridge for the underlying base SCM QP (default `1e-10`).
    pub scm_ridge: f64,
    /// Interior-point KKT tolerance (default `1e-10`).
    pub ipm_tol: f64,
}

impl Default for AugSynthConfig {
    fn default() -> Self {
        Self {
            lambda: None,
            scm_ridge: 1e-10,
            ipm_tol: 1e-10,
        }
    }
}

/// Fitted Ben-Michael–Feller–Rothstein (2021) Ridge-Augmented Synthetic Control result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AugSynthFit {
    /// Treated unit row index.
    pub treated_unit: usize,
    /// First treated period column index.
    pub treat_time: usize,
    /// Donor unit row indices aligned with `scm_weights` and `ascm_weights`.
    pub donor_units: Vec<usize>,
    /// Underlying simplex SCM weights $\hat{\omega}^{\text{scm}} \in \Delta^{N_0}$.
    pub scm_weights: Vec<f64>,
    /// Bias-corrected Ridge-ASCM weights $\hat{\omega}^{\text{ascm}}$ ($\sum_j \hat{\omega}_j^{\text{ascm}} = 1$).
    pub ascm_weights: Vec<f64>,
    /// Selected or user-specified Ridge regularization parameter $\lambda$.
    pub lambda: f64,
    /// Base SCM synthetic outcome trajectory (length $T$).
    pub synthetic_scm: Vec<f64>,
    /// Bias-corrected ASCM synthetic outcome trajectory (length $T$).
    pub synthetic_ascm: Vec<f64>,
    /// Period-by-period ASCM treatment gap $Y_{1, t} - \hat{Y}_{1, t}^{\text{ASCM}}$ (length $T$).
    pub att_by_period: Vec<f64>,
    /// Average post-treatment ASCM ATT across $t \ge \text{treat\_time}$.
    pub att: f64,
    /// Pre-treatment RMSPE of base SCM.
    pub pre_rmspe_scm: f64,
    /// Pre-treatment RMSPE of Ridge-ASCM.
    pub pre_rmspe_ascm: f64,
    /// Pre-treatment $\ell_2$ imbalance $\|Y_{1,\text{pre}} - Y_{0,\text{pre}}^\top \hat{\omega}^{\text{scm}}\|_2$.
    pub l2_imbalance_scm: f64,
    /// Pre-treatment $\ell_2$ imbalance $\|Y_{1,\text{pre}} - Y_{0,\text{pre}}^\top \hat{\omega}^{\text{ascm}}\|_2$.
    pub l2_imbalance_ascm: f64,
}

/// Ben-Michael, Feller & Rothstein (2021) Ridge-Augmented Synthetic Control estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct AugmentedSynth;

impl AugmentedSynth {
    /// Fit Ridge-Augmented Synthetic Control on `y_panel` ($N \times T$) for `treated_unit`
    /// adopting treatment at `treat_time`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid indices, non-positive `lambda`, or solver failure.
    pub fn fit(
        y_panel: MatRef<'_, f64>,
        treated_unit: usize,
        treat_time: usize,
        config: &AugSynthConfig,
    ) -> SoResult<AugSynthFit> {
        validate_non_negative("AugSynthConfig::scm_ridge", config.scm_ridge)?;
        validate_positive("AugSynthConfig::ipm_tol", config.ipm_tol)?;
        if let Some(lam) = config.lambda {
            validate_positive("AugSynthConfig::lambda", lam)?;
        }

        let n_units = y_panel.nrows();
        let n_periods = y_panel.ncols();
        if n_units < 2 || n_periods < 2 {
            return Err(SoError::InsufficientObservations {
                context: "AugmentedSynth panel".to_owned(),
                required: 2,
                actual: n_units.min(n_periods),
            });
        }
        validate_finite_mat("y_panel", y_panel)?;
        let n_cells = (n_units * n_periods) as f64;
        let mut y_sum = 0.0_f64;
        let mut y_max_abs = 0.0_f64;
        for t in 0..n_periods {
            for u in 0..n_units {
                let v = y_panel[(u, t)];
                y_sum += v;
                y_max_abs = y_max_abs.max(v.abs());
            }
        }
        let y_mean = y_sum / n_cells;
        let mut y_ss = 0.0_f64;
        for t in 0..n_periods {
            for u in 0..n_units {
                let d = y_panel[(u, t)] - y_mean;
                y_ss += d * d;
            }
        }
        let y_sd = (y_ss / (n_cells - 1.0).max(1.0)).sqrt();
        let scale_y = if y_sd.is_finite() && y_sd > 0.0 {
            exact_pow2_scale(y_sd)
        } else if y_max_abs.is_finite() && y_max_abs > 0.0 {
            exact_pow2_scale(y_max_abs)
        } else {
            1.0
        };
        let inv_sy = 1.0 / scale_y;
        let y_scaled = Mat::from_fn(n_units, n_periods, |u, t| y_panel[(u, t)] * inv_sy);

        let scm_cfg = SynthConfig {
            ridge: config.scm_ridge,
            run_placebo: false,
            ipm_tol: config.ipm_tol,
        };
        let scm = SyntheticControl::fit(y_scaled.as_ref(), treated_unit, treat_time, &scm_cfg)?;

        let n_donors = scm.donor_units.len();
        let t_pre = treat_time;

        // Centered donor pre-treatment matrix X0_tilde (n_donors x t_pre) so 1' X0_tilde = 0.
        let mut x0_tilde = Mat::<f64>::zeros(n_donors, t_pre);
        for t in 0..t_pre {
            let mean_t: f64 = scm
                .donor_units
                .iter()
                .map(|&du| y_scaled[(du, t)])
                .sum::<f64>()
                / (n_donors as f64);
            for (j, &du) in scm.donor_units.iter().enumerate() {
                x0_tilde[(j, t)] = y_scaled[(du, t)] - mean_t;
            }
        }

        // Pre-treatment SCM residual r_pre = Y_{1,pre} - Y_{0,pre}' w_scm (in scaled units).
        let r_pre: Vec<f64> = scm.att_by_period[..t_pre].to_vec();
        let l2_imbalance_scm = r_pre.iter().map(|&v| v * v).sum::<f64>().sqrt() * scale_y;

        // Select Ridge penalty lambda via leave-one-period-out CV if not provided (in scaled units).
        let lambda_s = match config.lambda {
            Some(lam) => lam * (inv_sy * inv_sy),
            None => select_ascm_lambda(
                y_scaled.as_ref(),
                treated_unit,
                &scm.donor_units,
                &scm.weights,
                t_pre,
            )?,
        };
        let lambda = lambda_s * (scale_y * scale_y);

        // Augmented weights: w_ascm = w_scm + X0_tilde (X0_tilde' X0_tilde + lambda_s I)^{-1} r_pre.
        let mut gram = Mat::<f64>::zeros(t_pre, t_pre);
        for c in 0..t_pre {
            for r in c..t_pre {
                let mut s = 0.0_f64;
                for j in 0..n_donors {
                    s += x0_tilde[(j, r)] * x0_tilde[(j, c)];
                }
                gram[(r, c)] = s;
                gram[(c, r)] = s;
            }
            gram[(c, c)] += lambda_s;
        }
        symmetrize(&mut gram);
        let chol = CholeskySolver::factor(gram.as_ref())?;
        let alpha_ridge = col_to_vec(chol.solve(col_ref_from_slice(&r_pre))?.as_ref());
        let delta_w = mat_vec_mul(x0_tilde.as_ref(), &alpha_ridge);
        let ascm_weights: Vec<f64> = scm
            .weights
            .iter()
            .zip(delta_w.iter())
            .map(|(&w, &dw)| w + dw)
            .collect();

        let synthetic_scm: Vec<f64> = scm.synthetic_outcome.iter().map(|&v| v * scale_y).collect();
        let mut synthetic_ascm = Vec::with_capacity(n_periods);
        let mut att_by_period = Vec::with_capacity(n_periods);
        for t in 0..n_periods {
            let mut y_hat = 0.0_f64;
            for (&du, &w) in scm.donor_units.iter().zip(ascm_weights.iter()) {
                y_hat += w * y_panel[(du, t)];
            }
            synthetic_ascm.push(y_hat);
            att_by_period.push(y_panel[(treated_unit, t)] - y_hat);
        }

        let pre_ss_ascm: f64 = att_by_period[..t_pre].iter().map(|&g| g * g).sum();
        let l2_imbalance_ascm = pre_ss_ascm.max(0.0).sqrt();
        let pre_rmspe_ascm = (pre_ss_ascm / (t_pre as f64)).max(0.0).sqrt();
        let att: f64 = att_by_period[t_pre..].iter().sum::<f64>() / ((n_periods - t_pre) as f64);

        Ok(AugSynthFit {
            treated_unit,
            treat_time,
            donor_units: scm.donor_units,
            scm_weights: scm.weights,
            ascm_weights,
            lambda,
            synthetic_scm,
            synthetic_ascm,
            att_by_period,
            att,
            pre_rmspe_scm: scm.pre_rmspe * scale_y,
            pre_rmspe_ascm,
            l2_imbalance_scm,
            l2_imbalance_ascm,
        })
    }
}

/// Leave-one-period-out CV selector for Ridge-ASCM penalty $\lambda$.
fn select_ascm_lambda(
    y_panel: MatRef<'_, f64>,
    treated_unit: usize,
    donor_units: &[usize],
    scm_weights: &[f64],
    t_pre: usize,
) -> SoResult<f64> {
    let n_donors = donor_units.len();
    let mut scale_sq = 0.0_f64;
    for t in 0..t_pre {
        let mean_t: f64 =
            donor_units.iter().map(|&du| y_panel[(du, t)]).sum::<f64>() / (n_donors as f64);
        for &du in donor_units {
            let d = y_panel[(du, t)] - mean_t;
            scale_sq += d * d;
        }
    }
    let base = scale_sq / (t_pre as f64);
    if !base.is_finite() || base <= 0.0 {
        return Err(SoError::SingularMatrix(
            "AugmentedSynth: centered donor pre-treatment matrix is identically zero".to_owned(),
        ));
    }
    if t_pre < 3 {
        return Ok(base);
    }
    let grid: Vec<f64> = (-4..=4).map(|exp| base * 10.0_f64.powi(exp)).collect();

    let mut best_lam = base;
    let mut best_cv = f64::INFINITY;

    for &lam in &grid {
        let mut cv_err = 0.0_f64;
        for hold_t in 0..t_pre {
            let k_t = t_pre - 1;
            let mut x_sub = Mat::<f64>::zeros(n_donors, k_t);
            let mut r_sub = Vec::with_capacity(k_t);
            let mut col = 0usize;
            for t in 0..t_pre {
                if t == hold_t {
                    continue;
                }
                let mean_t: f64 =
                    donor_units.iter().map(|&du| y_panel[(du, t)]).sum::<f64>() / (n_donors as f64);
                let mut y_scm_t = 0.0_f64;
                for (j, (&du, &w)) in donor_units.iter().zip(scm_weights.iter()).enumerate() {
                    let yv = y_panel[(du, t)];
                    x_sub[(j, col)] = yv - mean_t;
                    y_scm_t += w * yv;
                }
                r_sub.push(y_panel[(treated_unit, t)] - y_scm_t);
                col += 1;
            }
            let y_hold_donors: Vec<f64> = donor_units
                .iter()
                .map(|&du| y_panel[(du, hold_t)])
                .collect();
            let mean_hold = y_hold_donors.iter().sum::<f64>() / (n_donors as f64);
            let y_hold_c: Vec<f64> = y_hold_donors.iter().map(|&v| v - mean_hold).collect();

            let mut gram = Mat::<f64>::zeros(k_t, k_t);
            for c in 0..k_t {
                for r in c..k_t {
                    let mut s = 0.0_f64;
                    for j in 0..n_donors {
                        s += x_sub[(j, r)] * x_sub[(j, c)];
                    }
                    gram[(r, c)] = s;
                    gram[(c, r)] = s;
                }
                gram[(c, c)] += lam;
            }
            let Ok(chol) = CholeskySolver::factor(gram.as_ref()) else {
                continue;
            };
            let rhs = mat_t_vec_mul(x_sub.as_ref(), &y_hold_c);
            let Ok(eta) = chol.solve(col_ref_from_slice(&rhs)) else {
                continue;
            };
            let eta_v = col_to_vec(eta.as_ref());
            let mut y_scm_hold = 0.0_f64;
            for (&du, &w) in donor_units.iter().zip(scm_weights.iter()) {
                y_scm_hold += w * y_panel[(du, hold_t)];
            }
            let corr: f64 = r_sub.iter().zip(eta_v.iter()).map(|(&a, &b)| a * b).sum();
            let pred = y_scm_hold + corr;
            let err = y_panel[(treated_unit, hold_t)] - pred;
            cv_err += err * err;
        }
        if cv_err.is_finite() && cv_err < best_cv {
            best_cv = cv_err;
            best_lam = lam;
        }
    }
    Ok(best_lam)
}
