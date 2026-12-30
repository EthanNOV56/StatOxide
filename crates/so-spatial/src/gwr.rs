//! Geographically Weighted Regression ([`GwrModel`]) and Multiscale GWR ([`MgwrModel`])
//! following Fotheringham, Yang & Kang (2017) and Yu et al. (2020).
//!
//! - Supports `Gaussian`, `Exponential`, `Bisquare`, and `Tricube` spatial kernels with
//!   `Fixed` or `Adaptive` bandwidths selected by golden-section `AICc` or `CV`.
//! - Row-wise Rayon-parallel local WLS for [`GwrModel`] avoids allocating an $n \times n$
//!   hat matrix $S$.
//! - Multiscale [`MgwrModel`] executes vectorized 1D local WLS golden-section searches per
//!   covariate, applies one Yu et al. (2020) operator update $R_j^{\text{new}} = A_j(b_j^*) M_{-j}$
//!   per outer covariate sweep, guards zero $x_{ij}$ entries against `0/0` in local SEs, and
//!   reports da Silva–Fotheringham adjusted significance thresholds $\alpha_j = \alpha / \max(1, \mathrm{ENP}_j)$.

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    ConfigBuilder, MissingPolicy, Predictable, SoError, SoResult, TableView, validate_finite_slice,
    validate_positive,
};
use so_formula::Formula;
use so_linalg::{ColPivQrSolver, ColRef, Mat, MatRef, mat_mul, validate_finite_mat};
use so_optim::golden_section_min_try;

use crate::serde_util::{
    compute_r_squared, crit_value, resolve_names, serde_mat, two_sided_p_value, validate_alpha,
};
use crate::weights::{extract_flat_coords, sq_dist_slice};

/// Spatial weighting kernel for [`GwrModel`] and [`MgwrModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GwrKernel {
    /// Gaussian kernel $\exp(-\frac{1}{2} (d / b)^2)$.
    Gaussian,
    /// Exponential kernel $\exp(-d / b)$.
    Exponential,
    /// Compact bisquare kernel $(1 - (d / b)^2)^2 \mathbf{1}\{d < b\}$.
    #[default]
    Bisquare,
    /// Compact tricube kernel $(1 - (d / b)^3)^3 \mathbf{1}\{d < b\}$.
    Tricube,
}

impl GwrKernel {
    #[inline]
    fn is_compact(self) -> bool {
        matches!(self, Self::Bisquare | Self::Tricube)
    }

    #[inline]
    fn eval(self, dist: f64, bw: f64) -> f64 {
        if bw <= 0.0 {
            return if dist == 0.0 { 1.0 } else { 0.0 };
        }
        let u = dist / bw;
        match self {
            Self::Gaussian => (-0.5 * u * u).exp(),
            Self::Exponential => (-u).exp(),
            Self::Bisquare => {
                if u < 1.0 {
                    let t = 1.0 - u * u;
                    t * t
                } else {
                    0.0
                }
            }
            Self::Tricube => {
                if u < 1.0 {
                    let t = 1.0 - u * u * u;
                    t * t * t
                } else {
                    0.0
                }
            }
        }
    }
}

/// Bandwidth selection criterion for [`GwrModel`] and [`MgwrModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GwrCriterion {
    /// Corrected Akaike Information Criterion ($\mathrm{AICc}$).
    #[default]
    Aicc,
    /// Leave-one-out cross-validation sum of squared prediction errors ($\mathrm{CV}$).
    Cv,
}

/// Residual variance denominator convention for GWR / MGWR local standard errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GwrSigmaMode {
    /// $\hat{\sigma}^2 = \mathrm{RSS} / (n - 2 \nu_1 + \nu_2)$ (`GWmodel` default).
    #[default]
    NormalizedTrace,
    /// $\hat{\sigma}^2 = \mathrm{RSS} / (n - \nu_1)$ (`mgwr` default).
    SimpleTrace,
}

/// Backfitting convergence criterion for [`MgwrModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MgwrConvergence {
    /// Relative change in additive smooths $\mathrm{SOC}_f$.
    #[default]
    SocF,
    /// Relative change in residual sum of squares $\mathrm{SOC}_{\mathrm{RSS}}$.
    SocRss,
}

/// Input bundle for out-of-sample prediction with [`GwrFit`] via [`Predictable`].
#[derive(Debug, Clone, Copy)]
pub struct GwrPredictInput<'a> {
    /// New covariate matrix $X_{\text{new}} \in \mathbb{R}^{m \times p}$.
    pub x: MatRef<'a, f64>,
    /// New spatial coordinate matrix $U_{\text{new}} \in \mathbb{R}^{m \times d}$.
    pub coords: MatRef<'a, f64>,
}

/// Configuration for [`GwrModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GwrConfig {
    /// Spatial weighting kernel.
    pub kernel: GwrKernel,
    /// `true` for $k$-nearest-neighbor adaptive bandwidths; `false` for fixed Euclidean distance.
    pub adaptive: bool,
    /// Explicit bandwidth (`Some(b)` skips search; `None` optimizes via golden-section search).
    pub bandwidth: Option<f64>,
    /// Bandwidth optimization criterion (`Aicc` or `Cv`).
    pub criterion: GwrCriterion,
    /// Residual variance denominator convention.
    pub sigma_mode: GwrSigmaMode,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Golden-section convergence tolerance.
    pub tol: f64,
    /// Maximum golden-section iterations.
    pub max_iter: usize,
    /// Optional explicit parameter names.
    pub col_names: Option<Vec<String>>,
}

impl Default for GwrConfig {
    fn default() -> Self {
        Self {
            kernel: GwrKernel::Bisquare,
            adaptive: true,
            bandwidth: None,
            criterion: GwrCriterion::Aicc,
            sigma_mode: GwrSigmaMode::NormalizedTrace,
            alpha: 0.05,
            tol: 1e-4,
            max_iter: 120,
            col_names: None,
        }
    }
}

impl GwrConfig {
    /// Create a fluent [`GwrConfigBuilder`].
    #[must_use]
    pub fn builder() -> GwrConfigBuilder {
        GwrConfigBuilder {
            config: Self::default(),
        }
    }

    /// Validate all configuration hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if any option is invalid.
    pub fn validate(&self) -> SoResult<()> {
        validate_alpha(self.alpha)?;
        validate_positive("tol", self.tol)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "GwrConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        if let Some(bw) = self.bandwidth {
            validate_positive("bandwidth", bw)?;
        }
        Ok(())
    }
}

/// Fluent builder for [`GwrConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GwrConfigBuilder {
    config: GwrConfig,
}

impl GwrConfigBuilder {
    /// Set spatial weighting kernel.
    #[must_use]
    pub const fn with_kernel(mut self, kernel: GwrKernel) -> Self {
        self.config.kernel = kernel;
        self
    }

    /// Set adaptive (`true`) vs fixed (`false`) bandwidth mode.
    #[must_use]
    pub const fn with_adaptive(mut self, adaptive: bool) -> Self {
        self.config.adaptive = adaptive;
        self
    }

    /// Supply an explicit fixed or adaptive bandwidth (`None` triggers automatic selection).
    #[must_use]
    pub const fn with_bandwidth(mut self, bandwidth: Option<f64>) -> Self {
        self.config.bandwidth = bandwidth;
        self
    }

    /// Set bandwidth selection criterion (`Aicc` or `Cv`).
    #[must_use]
    pub const fn with_criterion(mut self, criterion: GwrCriterion) -> Self {
        self.config.criterion = criterion;
        self
    }

    /// Set residual variance denominator convention.
    #[must_use]
    pub const fn with_sigma_mode(mut self, sigma_mode: GwrSigmaMode) -> Self {
        self.config.sigma_mode = sigma_mode;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set golden-section convergence tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.config.tol = tol;
        self
    }

    /// Set maximum golden-section iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.config.max_iter = max_iter;
        self
    }

    /// Set explicit column names.
    #[must_use]
    pub fn with_col_names(mut self, names: Vec<String>) -> Self {
        self.config.col_names = Some(names);
        self
    }
}

impl ConfigBuilder for GwrConfigBuilder {
    type Config = GwrConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Fitted Geographically Weighted Regression model ([`GwrModel`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GwrFit {
    /// Local parameter estimates $\hat{\beta}(u_i)$ ($n \times p$).
    #[serde(with = "serde_mat")]
    pub params: Mat<f64>,
    /// Local standard errors $\operatorname{SE}(\hat{\beta}(u_i))$ ($n \times p$).
    #[serde(with = "serde_mat")]
    pub std_errors: Mat<f64>,
    /// Local $t$-statistics ($n \times p$).
    #[serde(with = "serde_mat")]
    pub t_values: Mat<f64>,
    /// Local two-sided Student-$t$ p-values ($n \times p$).
    #[serde(with = "serde_mat")]
    pub p_values: Mat<f64>,
    /// Fitted values $\hat{y}_i$.
    pub fitted_values: Vec<f64>,
    /// Residuals $y_i - \hat{y}_i$.
    pub residuals: Vec<f64>,
    /// Hat matrix diagonal $s_{ii}$.
    pub hat_diag: Vec<f64>,
    /// Selected or supplied bandwidth.
    pub bandwidth: f64,
    /// Whether bandwidth is adaptive ($k$-NN) or fixed distance.
    pub adaptive: bool,
    /// Spatial kernel used.
    pub kernel: GwrKernel,
    /// Criterion used for bandwidth selection.
    pub criterion: GwrCriterion,
    /// Effective number of parameters $\nu_1 = \operatorname{tr}(S)$.
    pub enp: f64,
    /// $\nu_2 = \operatorname{tr}(S^\top S)$.
    pub tr_sts: f64,
    /// Effective residual degrees of freedom.
    pub df_resid: f64,
    /// Estimated residual variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Residual sum of squares.
    pub rss: f64,
    /// Unadjusted $R^2$.
    pub r_squared: f64,
    /// Adjusted $R^2$.
    pub adj_r_squared: f64,
    /// Corrected Akaike Information Criterion ($\mathrm{AICc}$).
    pub aicc: f64,
    /// Leave-one-out cross-validation score ($\mathrm{CV}$).
    pub cv_score: f64,
    /// Covariate names.
    pub names: Vec<String>,
    /// Number of training observations.
    pub n_obs: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
    #[serde(with = "serde_mat")]
    x_train: Mat<f64>,
    y_train: Vec<f64>,
    #[serde(with = "serde_mat")]
    coords_train: Mat<f64>,
}

/// Geographically Weighted Regression (GWR) estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct GwrModel;

impl GwrModel {
    /// Fit a single-bandwidth GWR model on response `y`, design `x`, and coordinates `coords`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], [`SoError::InvalidInput`], or [`SoError::SingularMatrix`].
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        coords: MatRef<'_, f64>,
        config: &GwrConfig,
    ) -> SoResult<GwrFit> {
        config.validate()?;
        let (n, p, d) = validate_gwr_inputs("GwrModel::fit", y, x, coords)?;
        let names = resolve_names(config.col_names.clone(), p, "x")?;
        let flat_coords = extract_flat_coords(coords);

        let bw = match config.bandwidth {
            Some(b) => {
                if config.adaptive {
                    b.round().clamp((p + 1) as f64, n as f64)
                } else {
                    b
                }
            }
            None => optimize_gwr_bandwidth(y, x, &flat_coords, n, p, d, config)?,
        };

        let eval = evaluate_gwr_full(y, x, &flat_coords, n, p, d, bw, config)?;
        let n_f = n as f64;
        let df_resid = match config.sigma_mode {
            GwrSigmaMode::NormalizedTrace => (n_f - 2.0 * eval.nu1 + eval.nu2).max(1.0),
            GwrSigmaMode::SimpleTrace => (n_f - eval.nu1).max(1.0),
        };
        let sigma2 = eval.rss / df_resid;
        let sigma = sigma2.sqrt();

        let mut std_errors = Mat::<f64>::zeros(n, p);
        let mut t_values = Mat::<f64>::zeros(n, p);
        let mut p_values = Mat::<f64>::zeros(n, p);
        for i in 0..n {
            for j in 0..p {
                let se = sigma * eval.se_factors[(i, j)].max(0.0).sqrt();
                let beta_ij = eval.params[(i, j)];
                let t_val = if se > 0.0 {
                    beta_ij / se
                } else if beta_ij == 0.0 {
                    0.0
                } else {
                    f64::INFINITY.copysign(beta_ij)
                };
                let p_val = if t_val.is_finite() {
                    two_sided_p_value(t_val, Some(df_resid))?
                } else {
                    0.0
                };
                std_errors[(i, j)] = se;
                t_values[(i, j)] = t_val;
                p_values[(i, j)] = p_val;
            }
        }

        let r_squared = compute_r_squared(y, &eval.residuals);
        let adj_r_squared = if n_f > eval.nu1 + 1.0 {
            1.0 - (1.0 - r_squared) * (n_f - 1.0) / (n_f - eval.nu1 - 1.0)
        } else {
            r_squared
        };

        Ok(GwrFit {
            params: eval.params,
            std_errors,
            t_values,
            p_values,
            fitted_values: eval.fitted,
            residuals: eval.residuals,
            hat_diag: eval.hat_diag,
            bandwidth: bw,
            adaptive: config.adaptive,
            kernel: config.kernel,
            criterion: config.criterion,
            enp: eval.nu1,
            tr_sts: eval.nu2,
            df_resid,
            sigma2,
            rss: eval.rss,
            r_squared,
            adj_r_squared,
            aicc: eval.aicc,
            cv_score: eval.cv_score,
            names,
            n_obs: n,
            alpha: config.alpha,
            x_train: x.to_owned_mat(),
            y_train: y.to_vec(),
            coords_train: coords.to_owned_mat(),
        })
    }

    /// Fit a GWR model from a Wilkinson–Rogers formula and [`TableView`].
    ///
    /// # Errors
    ///
    /// Propagates formula materialization and [`Self::fit`] errors.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        coords: MatRef<'_, f64>,
        missing: MissingPolicy,
        config: &GwrConfig,
    ) -> SoResult<GwrFit> {
        let dm = Formula::parse(formula)?.materialize(table, missing)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError("GwrModel::fit_formula requires a response variable".to_owned())
        })?;
        let mut cfg = config.clone();
        if cfg.col_names.is_none() {
            cfg.col_names = Some(dm.col_names);
        }
        Self::fit(y_col.as_slice(), dm.x.as_ref(), coords, &cfg)
    }
}

impl GwrFit {
    /// Predict responses at new spatial locations `coords_new` with covariates `x_new` by
    /// fitting local weighted regressions against the stored training sample.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
    /// [`SoError::SingularMatrix`] if any local regression is singular.
    pub fn predict(
        &self,
        x_new: MatRef<'_, f64>,
        coords_new: MatRef<'_, f64>,
    ) -> SoResult<Vec<f64>> {
        validate_finite_mat("x_new", x_new)?;
        validate_finite_mat("coords_new", coords_new)?;
        let m = x_new.nrows();
        let p = self.x_train.ncols();
        let d = self.coords_train.ncols();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "GwrFit::predict x_new cols".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        if coords_new.nrows() != m || coords_new.ncols() != d {
            return Err(SoError::DimensionMismatch {
                context: "GwrFit::predict coords_new".to_owned(),
                expected: m,
                actual: coords_new.nrows(),
            });
        }

        let n = self.n_obs;
        let train_flat = extract_flat_coords(self.coords_train.as_ref());
        let query_flat = extract_flat_coords(coords_new);
        let k_adapt = self.bandwidth.round().clamp((p + 1) as f64, n as f64) as usize;

        let preds: SoResult<Vec<f64>> = (0..m)
            .into_par_iter()
            .map(|q_idx| {
                let q = &query_flat[q_idx * d..(q_idx + 1) * d];
                let mut dists: Vec<(f64, usize)> = (0..n)
                    .map(|j| {
                        let tj = &train_flat[j * d..(j + 1) * d];
                        (sq_dist_slice(q, tj).sqrt(), j)
                    })
                    .collect();
                let local_bw = if self.adaptive {
                    dists.select_nth_unstable_by(k_adapt - 1, |a, b| a.0.total_cmp(&b.0));
                    let dk = dists[k_adapt - 1].0;
                    if self.kernel.is_compact() {
                        dk * 1.000_000_1 + 1e-15
                    } else {
                        dk.max(1e-12)
                    }
                } else {
                    self.bandwidth
                };

                let mut active: Vec<(usize, f64)> = Vec::new();
                for &(dist, j) in &dists {
                    let w = self.kernel.eval(dist, local_bw);
                    if w > 0.0 {
                        active.push((j, w));
                    }
                }
                if active.len() < p {
                    return Err(SoError::SingularMatrix(format!(
                        "GwrFit::predict: fewer than p={p} active neighbors at query {q_idx}"
                    )));
                }
                let m_i = active.len();
                let mut wx = Mat::<f64>::zeros(m_i, p);
                let mut wy = vec![0.0_f64; m_i];
                for (row, &(j, w)) in active.iter().enumerate() {
                    let sw = w.sqrt();
                    wy[row] = sw * self.y_train[j];
                    for c in 0..p {
                        wx[(row, c)] = sw * self.x_train[(j, c)];
                    }
                }
                let qr = ColPivQrSolver::factor(wx.as_ref(), None)?;
                let beta = qr.solve_ls(ColRef::from_slice(&wy))?;
                let mut yhat = 0.0_f64;
                for c in 0..p {
                    yhat += x_new[(q_idx, c)] * beta[c];
                }
                Ok(yhat)
            })
            .collect();
        preds
    }
}

impl<'a> Predictable<GwrPredictInput<'a>> for GwrFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &GwrPredictInput<'a>) -> SoResult<Self::Output> {
        GwrFit::predict(self, input.x, input.coords)
    }
}

// ---------------------------------------------------------------------------
// Multiscale GWR (MgwrModel — Fotheringham et al. 2017; Yu et al. 2020)
// ---------------------------------------------------------------------------

/// Configuration for Multiscale GWR ([`MgwrModel`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MgwrConfig {
    /// Spatial weighting kernel.
    pub kernel: GwrKernel,
    /// `true` for adaptive $k$-NN bandwidths; `false` for fixed Euclidean bandwidths.
    pub adaptive: bool,
    /// Criterion for per-covariate bandwidth search (`Aicc` or `Cv`).
    pub criterion: GwrCriterion,
    /// Residual variance denominator convention (`SimpleTrace` matches `mgwr` default).
    pub sigma_mode: GwrSigmaMode,
    /// Backfitting convergence criterion (`SocF` or `SocRss`).
    pub convergence: MgwrConvergence,
    /// Backfitting convergence tolerance (default `1e-5`).
    pub tol: f64,
    /// Maximum outer backfitting sweeps (default `200`).
    pub max_iter: usize,
    /// Inner golden-section tolerance per covariate bandwidth (default `1e-3`).
    pub bw_tol: f64,
    /// Nominal family-wise significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Optional explicit column names.
    pub col_names: Option<Vec<String>>,
}

impl Default for MgwrConfig {
    fn default() -> Self {
        Self {
            kernel: GwrKernel::Bisquare,
            adaptive: true,
            criterion: GwrCriterion::Aicc,
            sigma_mode: GwrSigmaMode::SimpleTrace,
            convergence: MgwrConvergence::SocF,
            tol: 1e-5,
            max_iter: 200,
            bw_tol: 1e-3,
            alpha: 0.05,
            col_names: None,
        }
    }
}

impl MgwrConfig {
    /// Create a fluent [`MgwrConfigBuilder`].
    #[must_use]
    pub fn builder() -> MgwrConfigBuilder {
        MgwrConfigBuilder {
            config: Self::default(),
        }
    }

    /// Validate all configuration hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if any option is invalid.
    pub fn validate(&self) -> SoResult<()> {
        validate_alpha(self.alpha)?;
        validate_positive("tol", self.tol)?;
        validate_positive("bw_tol", self.bw_tol)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "MgwrConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Fluent builder for [`MgwrConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MgwrConfigBuilder {
    config: MgwrConfig,
}

impl MgwrConfigBuilder {
    /// Set spatial kernel.
    #[must_use]
    pub const fn with_kernel(mut self, kernel: GwrKernel) -> Self {
        self.config.kernel = kernel;
        self
    }

    /// Set adaptive (`true`) vs fixed (`false`) bandwidths.
    #[must_use]
    pub const fn with_adaptive(mut self, adaptive: bool) -> Self {
        self.config.adaptive = adaptive;
        self
    }

    /// Set bandwidth selection criterion.
    #[must_use]
    pub const fn with_criterion(mut self, criterion: GwrCriterion) -> Self {
        self.config.criterion = criterion;
        self
    }

    /// Set residual variance denominator convention.
    #[must_use]
    pub const fn with_sigma_mode(mut self, sigma_mode: GwrSigmaMode) -> Self {
        self.config.sigma_mode = sigma_mode;
        self
    }

    /// Set backfitting convergence criterion.
    #[must_use]
    pub const fn with_convergence(mut self, convergence: MgwrConvergence) -> Self {
        self.config.convergence = convergence;
        self
    }

    /// Set backfitting convergence tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.config.tol = tol;
        self
    }

    /// Set maximum backfitting iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.config.max_iter = max_iter;
        self
    }

    /// Set inner golden-section bandwidth tolerance.
    #[must_use]
    pub const fn with_bw_tol(mut self, bw_tol: f64) -> Self {
        self.config.bw_tol = bw_tol;
        self
    }

    /// Set nominal significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set explicit column names.
    #[must_use]
    pub fn with_col_names(mut self, names: Vec<String>) -> Self {
        self.config.col_names = Some(names);
        self
    }
}

impl ConfigBuilder for MgwrConfigBuilder {
    type Config = MgwrConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Fitted Multiscale Geographically Weighted Regression model ([`MgwrModel`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MgwrFit {
    /// Local parameter estimates $\hat{\beta}_j(u_i)$ ($n \times p$).
    #[serde(with = "serde_mat")]
    pub params: Mat<f64>,
    /// Local standard errors $\operatorname{SE}(\hat{\beta}_j(u_i))$ ($n \times p$), guarded
    /// against zero $x_{ij}$.
    #[serde(with = "serde_mat")]
    pub std_errors: Mat<f64>,
    /// Local $t$-statistics ($n \times p$).
    #[serde(with = "serde_mat")]
    pub t_values: Mat<f64>,
    /// Local two-sided Student-$t$ p-values ($n \times p$).
    #[serde(with = "serde_mat")]
    pub p_values: Mat<f64>,
    /// Per-covariate selected bandwidths $b_j^*$ (length $p$).
    pub bandwidths: Vec<f64>,
    /// Per-covariate effective number of parameters $\mathrm{ENP}_j = \operatorname{tr}(R_j)$.
    pub enp_j: Vec<f64>,
    /// Total effective number of parameters $\mathrm{ENP} = \operatorname{tr}(S) = \sum_j \mathrm{ENP}_j$.
    pub enp: f64,
    /// $\nu_2 = \operatorname{tr}(S^\top S)$.
    pub tr_sts: f64,
    /// da Silva–Fotheringham covariate-adjusted significance levels $\alpha_j = \alpha / \max(1, \mathrm{ENP}_j)$.
    pub adj_alphas: Vec<f64>,
    /// Per-covariate adjusted two-sided critical $t$-values $t_{1 - \alpha_j / 2, \mathrm{df}_{\text{resid}}}$.
    pub crit_t_values: Vec<f64>,
    /// Fitted values $\hat{y}_i$.
    pub fitted_values: Vec<f64>,
    /// Residuals $y_i - \hat{y}_i$.
    pub residuals: Vec<f64>,
    /// Effective residual degrees of freedom.
    pub df_resid: f64,
    /// Residual variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Residual sum of squares.
    pub rss: f64,
    /// Unadjusted $R^2$.
    pub r_squared: f64,
    /// Adjusted $R^2$.
    pub adj_r_squared: f64,
    /// Final model $\mathrm{AICc}$.
    pub aicc: f64,
    /// Whether backfitting converged within `tol`.
    pub converged: bool,
    /// Number of backfitting sweeps executed.
    pub iterations: usize,
    /// Covariate names.
    pub names: Vec<String>,
    /// Number of observations.
    pub n_obs: usize,
    /// Nominal significance level $\alpha$.
    pub alpha: f64,
}

/// Multiscale Geographically Weighted Regression (MGWR) estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct MgwrModel;

impl MgwrModel {
    /// Fit a Multiscale GWR model via Fotheringham et al. (2017) backfitting and Yu et al. (2020)
    /// exact smoother-operator recursion.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], [`SoError::InvalidInput`], or [`SoError::SingularMatrix`].
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        coords: MatRef<'_, f64>,
        config: &MgwrConfig,
    ) -> SoResult<MgwrFit> {
        config.validate()?;
        let (n, p, d) = validate_gwr_inputs("MgwrModel::fit", y, x, coords)?;
        let names = resolve_names(config.col_names.clone(), p, "x")?;
        let flat_coords = extract_flat_coords(coords);

        // Precompute per-site sorted neighbor lists (dist, idx) once in Rayon for O(n * k) scans.
        let sorted_nbrs: Vec<Vec<(f64, u32)>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let qi = &flat_coords[i * d..(i + 1) * d];
                let mut list: Vec<(f64, u32)> = (0..n)
                    .map(|j| {
                        let qj = &flat_coords[j * d..(j + 1) * d];
                        (sq_dist_slice(qi, qj).sqrt(), j as u32)
                    })
                    .collect();
                list.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                list
            })
            .collect();

        // Step 0: Initialize with single-bandwidth GWR.
        let gwr_cfg = GwrConfig {
            kernel: config.kernel,
            adaptive: config.adaptive,
            bandwidth: None,
            criterion: config.criterion,
            sigma_mode: config.sigma_mode,
            alpha: config.alpha,
            tol: config.bw_tol,
            max_iter: 80,
            col_names: Some(names.clone()),
        };
        let b0 = optimize_gwr_bandwidth(y, x, &flat_coords, n, p, d, &gwr_cfg)?;
        let MgwrInitOps {
            mut params,
            mut r_ops,
            mut s_op,
        } = init_mgwr_operators(y, x, &sorted_nbrs, n, p, b0, config.kernel, config.adaptive)?;

        let mut f_cols: Vec<Vec<f64>> = (0..p)
            .map(|j| (0..n).map(|i| x[(i, j)] * params[(i, j)]).collect())
            .collect();
        let mut resid: Vec<f64> = (0..n)
            .map(|i| {
                let mut pred = 0.0_f64;
                for f_col in &f_cols {
                    pred += f_col[i];
                }
                y[i] - pred
            })
            .collect();
        let mut prev_rss: f64 = resid.iter().map(|&r| r * r).sum();
        let mut bandwidths = vec![b0; p];

        // Fixed-mode global distance bounds.
        let max_pair_dist = sorted_nbrs
            .iter()
            .map(|nbrs| nbrs.last().map_or(1.0, |&(dist, _)| dist))
            .fold(0.0_f64, f64::max)
            .max(1e-6);
        let min_fixed_bw = sorted_nbrs
            .iter()
            .map(|nbrs| {
                let idx = 3.min(n - 1);
                nbrs[idx].0
            })
            .fold(0.0_f64, f64::max)
            .max(1e-6)
            * 1.05;

        let x_cols: Vec<Vec<f64>> = (0..p)
            .map(|j| (0..n).map(|i| x[(i, j)]).collect())
            .collect();

        let mut converged = false;
        let mut iterations = 0usize;

        for iter in 0..config.max_iter {
            iterations = iter + 1;
            let mut diff_f_sq = 0.0_f64;

            for j in 0..p {
                // Partial residual r_j = eps + f_j
                let r_j: Vec<f64> = resid
                    .iter()
                    .zip(f_cols[j].iter())
                    .map(|(&e, &fj)| e + fj)
                    .collect();

                let b_j = optimize_mgwr_1d_bandwidth(
                    &r_j,
                    &x_cols[j],
                    &sorted_nbrs,
                    n,
                    config.kernel,
                    config.adaptive,
                    config.criterion,
                    min_fixed_bw,
                    max_pair_dist,
                    config.bw_tol,
                )?;
                bandwidths[j] = b_j;

                let (beta_j, f_j_new, _) = eval_mgwr_1d_smooth(
                    &r_j,
                    &x_cols[j],
                    &sorted_nbrs,
                    n,
                    b_j,
                    config.kernel,
                    config.adaptive,
                );

                for i in 0..n {
                    let df = f_j_new[i] - f_cols[j][i];
                    diff_f_sq += df * df;
                    params[(i, j)] = beta_j[i];
                    resid[i] = r_j[i] - f_j_new[i];
                }
                f_cols[j] = f_j_new;

                // One Yu et al. (2020) operator update per outer covariate step:
                // M_{-j} = I - S + R_j,  R_j^{new} = A_j(b_j^*) M_{-j},  S^{new} = S - R_j + R_j^{new}
                let mut m_minus_j = Mat::<f64>::zeros(n, n);
                for row in 0..n {
                    for col in 0..n {
                        let eye = if row == col { 1.0 } else { 0.0 };
                        m_minus_j[(row, col)] = eye - s_op[(row, col)] + r_ops[j][(row, col)];
                    }
                }
                let r_j_new = apply_univariate_smoother(
                    &x_cols[j],
                    &sorted_nbrs,
                    m_minus_j.as_ref(),
                    b_j,
                    config.kernel,
                    config.adaptive,
                )?;
                for row in 0..n {
                    for col in 0..n {
                        s_op[(row, col)] += r_j_new[(row, col)] - r_ops[j][(row, col)];
                    }
                }
                r_ops[j] = r_j_new;
            }

            let cur_rss: f64 = resid.iter().map(|&r| r * r).sum();
            let soc = match config.convergence {
                MgwrConvergence::SocF => {
                    let mut sum_f_sq = 0.0_f64;
                    for i in 0..n {
                        let mut yhat_i = 0.0_f64;
                        for f_col in &f_cols {
                            yhat_i += f_col[i];
                        }
                        sum_f_sq += yhat_i * yhat_i;
                    }
                    (diff_f_sq / sum_f_sq.max(1e-30)).sqrt()
                }
                MgwrConvergence::SocRss => (cur_rss - prev_rss).abs() / cur_rss.max(1e-30),
            };
            prev_rss = cur_rss;
            if soc < config.tol {
                converged = true;
                break;
            }
        }

        // Compute ENP_j = tr(R_j), ENP = tr(S), tr(S^T S), and division-by-zero-free local SEs!
        let mut enp_j = Vec::with_capacity(p);
        for r_op in &r_ops {
            let mut tr = 0.0_f64;
            for i in 0..n {
                tr += r_op[(i, i)];
            }
            enp_j.push(tr);
        }
        let enp: f64 = enp_j.iter().sum();
        let mut tr_sts = 0.0_f64;
        for i in 0..n {
            for k in 0..n {
                let v = s_op[(i, k)];
                tr_sts += v * v;
            }
        }

        let n_f = n as f64;
        let rss: f64 = resid.iter().map(|&r| r * r).sum();
        let df_resid = match config.sigma_mode {
            GwrSigmaMode::NormalizedTrace => (n_f - 2.0 * enp + tr_sts).max(1.0),
            GwrSigmaMode::SimpleTrace => (n_f - enp).max(1.0),
        };
        let sigma2 = rss / df_resid;
        let sigma = sigma2.sqrt();
        let aicc = compute_aicc(n_f, rss, enp);

        // Division-by-zero-free local coefficient SEs per #195 §5.2 #3:
        // c_{i,j}^T = D_{ij}^{-1} sum_{k in A_i} w_{ik} x_{kj} (M_{-j}^{final})_{k, .}
        let mut std_errors = Mat::<f64>::zeros(n, p);
        let mut t_values = Mat::<f64>::zeros(n, p);
        let mut p_values = Mat::<f64>::zeros(n, p);

        for j in 0..p {
            let mut m_minus_j = Mat::<f64>::zeros(n, n);
            for row in 0..n {
                for col in 0..n {
                    let eye = if row == col { 1.0 } else { 0.0 };
                    m_minus_j[(row, col)] = eye - s_op[(row, col)] + r_ops[j][(row, col)];
                }
            }
            let se_col = compute_mgwr_coef_se_col(
                &x_cols[j],
                &sorted_nbrs,
                m_minus_j.as_ref(),
                bandwidths[j],
                config.kernel,
                config.adaptive,
                sigma,
            );
            for i in 0..n {
                let se = se_col[i];
                let beta_ij = params[(i, j)];
                let t_val = if se > 0.0 {
                    beta_ij / se
                } else if beta_ij == 0.0 {
                    0.0
                } else {
                    f64::INFINITY.copysign(beta_ij)
                };
                let p_val = if t_val.is_finite() {
                    two_sided_p_value(t_val, Some(df_resid))?
                } else {
                    0.0
                };
                std_errors[(i, j)] = se;
                t_values[(i, j)] = t_val;
                p_values[(i, j)] = p_val;
            }
        }

        // da Silva-Fotheringham covariate-adjusted alpha_j and critical t-values.
        let mut adj_alphas = Vec::with_capacity(p);
        let mut crit_t_values = Vec::with_capacity(p);
        for &ej in &enp_j {
            let aj = (config.alpha / ej.max(1.0)).clamp(1e-15, 0.999_999);
            let crit_t = crit_value(aj, Some(df_resid))?;
            adj_alphas.push(aj);
            crit_t_values.push(crit_t);
        }

        let fitted_values: Vec<f64> = (0..n).map(|i| y[i] - resid[i]).collect();
        let r_squared = compute_r_squared(y, &resid);
        let adj_r_squared = if n_f > enp + 1.0 {
            1.0 - (1.0 - r_squared) * (n_f - 1.0) / (n_f - enp - 1.0)
        } else {
            r_squared
        };

        Ok(MgwrFit {
            params,
            std_errors,
            t_values,
            p_values,
            bandwidths,
            enp_j,
            enp,
            tr_sts,
            adj_alphas,
            crit_t_values,
            fitted_values,
            residuals: resid,
            df_resid,
            sigma2,
            rss,
            r_squared,
            adj_r_squared,
            aicc,
            converged,
            iterations,
            names,
            n_obs: n,
            alpha: config.alpha,
        })
    }

    /// Fit an MGWR model from a Wilkinson–Rogers formula and [`TableView`].
    ///
    /// # Errors
    ///
    /// Propagates formula materialization and [`Self::fit`] errors.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        coords: MatRef<'_, f64>,
        missing: MissingPolicy,
        config: &MgwrConfig,
    ) -> SoResult<MgwrFit> {
        let dm = Formula::parse(formula)?.materialize(table, missing)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError("MgwrModel::fit_formula requires a response variable".to_owned())
        })?;
        let mut cfg = config.clone();
        if cfg.col_names.is_none() {
            cfg.col_names = Some(dm.col_names);
        }
        Self::fit(y_col.as_slice(), dm.x.as_ref(), coords, &cfg)
    }
}

// ---------------------------------------------------------------------------
// Internal GWR & MGWR numerical kernels
// ---------------------------------------------------------------------------

fn validate_gwr_inputs(
    ctx: &str,
    y: &[f64],
    x: MatRef<'_, f64>,
    coords: MatRef<'_, f64>,
) -> SoResult<(usize, usize, usize)> {
    validate_finite_slice("y", y)?;
    validate_finite_mat("x", x)?;
    validate_finite_mat("coords", coords)?;
    let n = y.len();
    let p = x.ncols();
    let d = coords.ncols();
    if x.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{ctx} x rows"),
            expected: n,
            actual: x.nrows(),
        });
    }
    if coords.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{ctx} coords rows"),
            expected: n,
            actual: coords.nrows(),
        });
    }
    if p == 0 || d == 0 {
        return Err(SoError::InvalidInput(format!(
            "{ctx} requires non-empty covariates and coordinates"
        )));
    }
    let min_n = (p + 4).max(6);
    if n < min_n {
        return Err(SoError::InsufficientObservations {
            context: ctx.to_owned(),
            required: min_n,
            actual: n,
        });
    }
    Ok((n, p, d))
}

#[inline]
fn compute_aicc(n: f64, rss: f64, nu1: f64) -> f64 {
    let denom = n - 2.0 - nu1;
    if denom <= 1e-6 || rss <= 0.0 || !rss.is_finite() {
        return 1e300;
    }
    let sigma_ml = (rss / n).sqrt();
    2.0 * n * sigma_ml.ln() + n * (2.0 * PI).ln() + n * (n + nu1) / denom
}

struct GwrEvalFull {
    params: Mat<f64>,
    se_factors: Mat<f64>,
    fitted: Vec<f64>,
    residuals: Vec<f64>,
    hat_diag: Vec<f64>,
    nu1: f64,
    nu2: f64,
    rss: f64,
    aicc: f64,
    cv_score: f64,
}

struct GwrRowEval {
    beta: Vec<f64>,
    se_fac: Vec<f64>,
    yhat: f64,
    s_ii: f64,
    s_row_sq: f64,
}

struct MgwrInitRow {
    beta: Vec<f64>,
    r_entries: Vec<Vec<(usize, f64)>>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal GWR local WLS kernel taking unpacked dimensions and flat coordinates"
)]
fn evaluate_gwr_full(
    y: &[f64],
    x: MatRef<'_, f64>,
    flat_coords: &[f64],
    n: usize,
    p: usize,
    d: usize,
    bw: f64,
    config: &GwrConfig,
) -> SoResult<GwrEvalFull> {
    let k_adapt = bw.round().clamp((p + 1) as f64, n as f64) as usize;
    let row_results: SoResult<Vec<GwrRowEval>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let qi = &flat_coords[i * d..(i + 1) * d];
            let mut dists: Vec<(f64, usize)> = (0..n)
                .map(|j| {
                    let qj = &flat_coords[j * d..(j + 1) * d];
                    (sq_dist_slice(qi, qj).sqrt(), j)
                })
                .collect();

            let local_bw = if config.adaptive {
                dists.select_nth_unstable_by(k_adapt - 1, |a, b| a.0.total_cmp(&b.0));
                let dk = dists[k_adapt - 1].0;
                if config.kernel.is_compact() {
                    dk * 1.000_000_1 + 1e-15
                } else {
                    dk.max(1e-12)
                }
            } else {
                bw
            };

            let mut active: Vec<(usize, f64)> = Vec::new();
            for &(dist, j) in &dists {
                let w = config.kernel.eval(dist, local_bw);
                if w > 0.0 {
                    active.push((j, w));
                }
            }
            if active.len() < p {
                return Err(SoError::SingularMatrix(format!(
                    "GWR local WLS at site {i} has only {} active neighbors for p={p}",
                    active.len()
                )));
            }

            let m_i = active.len();
            let mut wx = Mat::<f64>::zeros(m_i, p);
            let mut wy = vec![0.0_f64; m_i];
            for (row, &(j, w)) in active.iter().enumerate() {
                let sw = w.sqrt();
                wy[row] = sw * y[j];
                for c in 0..p {
                    wx[(row, c)] = sw * x[(j, c)];
                }
            }
            let qr = ColPivQrSolver::factor(wx.as_ref(), None)?;
            if qr.rank() < p {
                return Err(SoError::SingularMatrix(format!(
                    "GWR local design rank-deficient at site {i} (rank {} < p={p})",
                    qr.rank()
                )));
            }
            let beta_col = qr.solve_ls(ColRef::from_slice(&wy))?;
            let beta = beta_col.as_slice().to_vec();
            let xtwx_inv = qr.xtx_pinv()?;

            // x_i^T (X^T W_i X)^{-1}
            let mut xi_p = vec![0.0_f64; p];
            for c in 0..p {
                let mut acc = 0.0_f64;
                for r in 0..p {
                    acc += x[(i, r)] * xtwx_inv[(r, c)];
                }
                xi_p[c] = acc;
            }

            // Accumulate s_ii, ||s_i||_2^2, and M_w2 = sum_j w_ij^2 x_j x_j^T without n x n S.
            let mut s_ii = 0.0_f64;
            let mut s_row_sq = 0.0_f64;
            let mut m_w2 = Mat::<f64>::zeros(p, p);

            for &(j, w) in &active {
                let mut xip_xj = 0.0_f64;
                for c in 0..p {
                    xip_xj += xi_p[c] * x[(j, c)];
                }
                let s_ij = w * xip_xj;
                if j == i {
                    s_ii = s_ij;
                }
                s_row_sq += s_ij * s_ij;

                let w2 = w * w;
                for a in 0..p {
                    let xa = x[(j, a)];
                    for b in a..p {
                        m_w2[(a, b)] += w2 * xa * x[(j, b)];
                    }
                }
            }
            for a in 0..p {
                for b in 0..a {
                    m_w2[(a, b)] = m_w2[(b, a)];
                }
            }

            // Local SE variance factors: diag(P_i M_w2 P_i)
            let mut se_fac = vec![0.0_f64; p];
            for r in 0..p {
                let mut acc = 0.0_f64;
                for a in 0..p {
                    let p_ra = xtwx_inv[(r, a)];
                    let mut inner = 0.0_f64;
                    for b in 0..p {
                        inner += m_w2[(a, b)] * xtwx_inv[(b, r)];
                    }
                    acc += p_ra * inner;
                }
                se_fac[r] = acc.max(0.0);
            }

            let mut yhat_i = 0.0_f64;
            for c in 0..p {
                yhat_i += x[(i, c)] * beta[c];
            }
            Ok(GwrRowEval {
                beta,
                se_fac,
                yhat: yhat_i,
                s_ii,
                s_row_sq,
            })
        })
        .collect();

    let rows = row_results?;
    let mut params = Mat::<f64>::zeros(n, p);
    let mut se_factors = Mat::<f64>::zeros(n, p);
    let mut fitted = Vec::with_capacity(n);
    let mut residuals = Vec::with_capacity(n);
    let mut hat_diag = Vec::with_capacity(n);
    let mut nu1 = 0.0_f64;
    let mut nu2 = 0.0_f64;
    let mut rss = 0.0_f64;
    let mut cv_score = 0.0_f64;

    for (i, row) in rows.into_iter().enumerate() {
        for c in 0..p {
            params[(i, c)] = row.beta[c];
            se_factors[(i, c)] = row.se_fac[c];
        }
        let r_i = y[i] - row.yhat;
        fitted.push(row.yhat);
        residuals.push(r_i);
        hat_diag.push(row.s_ii);
        nu1 += row.s_ii;
        nu2 += row.s_row_sq;
        rss += r_i * r_i;
        let denom = 1.0 - row.s_ii;
        if denom.abs() > 1e-12 {
            let loo = r_i / denom;
            cv_score += loo * loo;
        } else {
            cv_score = 1e300;
        }
    }

    let aicc = compute_aicc(n as f64, rss, nu1);
    Ok(GwrEvalFull {
        params,
        se_factors,
        fitted,
        residuals,
        hat_diag,
        nu1,
        nu2,
        rss,
        aicc,
        cv_score,
    })
}

fn optimize_gwr_bandwidth(
    y: &[f64],
    x: MatRef<'_, f64>,
    flat_coords: &[f64],
    n: usize,
    p: usize,
    d: usize,
    config: &GwrConfig,
) -> SoResult<f64> {
    if config.adaptive {
        let k_min = (p + 2).max(4).min(n);
        let k_max = n;
        if k_min >= k_max {
            return Ok(k_max as f64);
        }
        let cache: RefCell<HashMap<usize, f64>> = RefCell::new(HashMap::new());
        let eval_k = |b: f64| -> SoResult<f64> {
            let k = b.round().clamp(k_min as f64, k_max as f64) as usize;
            if let Some(&cached) = cache.borrow().get(&k) {
                return Ok(cached);
            }
            let score = match evaluate_gwr_full(y, x, flat_coords, n, p, d, k as f64, config) {
                Ok(ev) => match config.criterion {
                    GwrCriterion::Aicc => ev.aicc,
                    GwrCriterion::Cv => ev.cv_score,
                },
                Err(_) => 1e300,
            };
            let finite_score = if score.is_finite() { score } else { 1e300 };
            cache.borrow_mut().insert(k, finite_score);
            Ok(finite_score)
        };
        let (b_opt, _) = golden_section_min_try(
            eval_k,
            k_min as f64,
            k_max as f64,
            config.tol.max(0.5 / (k_max as f64)),
            config.max_iter,
        )?;
        Ok(b_opt.round().clamp(k_min as f64, k_max as f64))
    } else {
        // Compute distance bounds for fixed bandwidth.
        let mut max_d = 0.0_f64;
        let mut min_safe = 0.0_f64;
        let k_req = (p + 2).min(n - 1);
        for i in 0..n {
            let qi = &flat_coords[i * d..(i + 1) * d];
            let mut ds: Vec<f64> = (0..n)
                .map(|j| sq_dist_slice(qi, &flat_coords[j * d..(j + 1) * d]).sqrt())
                .collect();
            ds.select_nth_unstable_by(k_req, f64::total_cmp);
            min_safe = min_safe.max(ds[k_req]);
            for &dv in &ds {
                max_d = max_d.max(dv);
            }
        }
        let lo = (min_safe * 1.05).max(1e-6);
        let hi = (max_d * 1.5).max(lo * 2.0);
        let eval_b = |b: f64| -> SoResult<f64> {
            let score = match evaluate_gwr_full(y, x, flat_coords, n, p, d, b, config) {
                Ok(ev) => match config.criterion {
                    GwrCriterion::Aicc => ev.aicc,
                    GwrCriterion::Cv => ev.cv_score,
                },
                Err(_) => 1e300,
            };
            Ok(if score.is_finite() { score } else { 1e300 })
        };
        let (b_opt, _) = golden_section_min_try(eval_b, lo, hi, config.tol, config.max_iter)?;
        Ok(b_opt)
    }
}

struct MgwrInitOps {
    params: Mat<f64>,
    r_ops: Vec<Mat<f64>>,
    s_op: Mat<f64>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal MGWR initializer assembling per-covariate smoother operators"
)]
fn init_mgwr_operators(
    y: &[f64],
    x: MatRef<'_, f64>,
    sorted_nbrs: &[Vec<(f64, u32)>],
    n: usize,
    p: usize,
    b0: f64,
    kernel: GwrKernel,
    adaptive: bool,
) -> SoResult<MgwrInitOps> {
    let k_adapt = b0.round().clamp((p + 1) as f64, n as f64) as usize;
    let rows_res: SoResult<Vec<MgwrInitRow>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let nbrs = &sorted_nbrs[i];
            let local_bw = if adaptive {
                let dk = nbrs[k_adapt - 1].0;
                if kernel.is_compact() {
                    dk * 1.000_000_1 + 1e-15
                } else {
                    dk.max(1e-12)
                }
            } else {
                b0
            };

            let mut active: Vec<(usize, f64)> = Vec::new();
            for &(dist, idx_u32) in nbrs {
                let w = kernel.eval(dist, local_bw);
                if w > 0.0 {
                    active.push((idx_u32 as usize, w));
                } else if kernel.is_compact() {
                    break;
                }
            }
            if active.len() < p {
                return Err(SoError::SingularMatrix(format!(
                    "MGWR init: fewer than p={p} active neighbors at site {i}"
                )));
            }
            let m_i = active.len();
            let mut wx = Mat::<f64>::zeros(m_i, p);
            let mut wy = vec![0.0_f64; m_i];
            for (r, &(k, w)) in active.iter().enumerate() {
                let sw = w.sqrt();
                wy[r] = sw * y[k];
                for c in 0..p {
                    wx[(r, c)] = sw * x[(k, c)];
                }
            }
            let qr = ColPivQrSolver::factor(wx.as_ref(), None)?;
            let beta = qr.solve_ls(ColRef::from_slice(&wy))?.as_slice().to_vec();
            let xtwx_inv = qr.xtx_pinv()?;

            let mut r_row_entries: Vec<Vec<(usize, f64)>> = vec![Vec::with_capacity(m_i); p];
            for &(k, w) in &active {
                for j in 0..p {
                    let mut c_jk = 0.0_f64;
                    for c in 0..p {
                        c_jk += xtwx_inv[(j, c)] * x[(k, c)];
                    }
                    let val = x[(i, j)] * c_jk * w;
                    if val != 0.0 {
                        r_row_entries[j].push((k, val));
                    }
                }
            }
            Ok(MgwrInitRow {
                beta,
                r_entries: r_row_entries,
            })
        })
        .collect();

    let rows = rows_res?;
    let mut params = Mat::<f64>::zeros(n, p);
    let mut r_ops: Vec<Mat<f64>> = (0..p).map(|_| Mat::<f64>::zeros(n, n)).collect();
    let mut s_op = Mat::<f64>::zeros(n, n);

    for (i, row) in rows.into_iter().enumerate() {
        for j in 0..p {
            params[(i, j)] = row.beta[j];
            for &(k, val) in &row.r_entries[j] {
                r_ops[j][(i, k)] = val;
                s_op[(i, k)] += val;
            }
        }
    }

    Ok(MgwrInitOps {
        params,
        r_ops,
        s_op,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal vectorized 1D MGWR bandwidth optimizer"
)]
fn optimize_mgwr_1d_bandwidth(
    r_j: &[f64],
    x_j: &[f64],
    sorted_nbrs: &[Vec<(f64, u32)>],
    n: usize,
    kernel: GwrKernel,
    adaptive: bool,
    criterion: GwrCriterion,
    min_fixed_bw: f64,
    max_fixed_bw: f64,
    bw_tol: f64,
) -> SoResult<f64> {
    if adaptive {
        let k_min = 4usize.min(n);
        let k_max = n;
        if k_min >= k_max {
            return Ok(k_max as f64);
        }
        let cache: RefCell<HashMap<usize, f64>> = RefCell::new(HashMap::new());
        let eval_k = |b: f64| -> SoResult<f64> {
            let k = b.round().clamp(k_min as f64, k_max as f64) as usize;
            if let Some(&v) = cache.borrow().get(&k) {
                return Ok(v);
            }
            let (_, f_hat, tr_a) =
                eval_mgwr_1d_smooth(r_j, x_j, sorted_nbrs, n, k as f64, kernel, true);
            let score = match criterion {
                GwrCriterion::Aicc => {
                    let rss: f64 = r_j
                        .iter()
                        .zip(f_hat.iter())
                        .map(|(&ri, &fi)| (ri - fi) * (ri - fi))
                        .sum();
                    compute_aicc(n as f64, rss, tr_a)
                }
                GwrCriterion::Cv => {
                    eval_mgwr_1d_cv(r_j, x_j, sorted_nbrs, n, k as f64, kernel, true)
                }
            };
            let s = if score.is_finite() { score } else { 1e300 };
            cache.borrow_mut().insert(k, s);
            Ok(s)
        };
        let (b_opt, _) = golden_section_min_try(
            eval_k,
            k_min as f64,
            k_max as f64,
            bw_tol.max(0.5 / (k_max as f64)),
            80,
        )?;
        Ok(b_opt.round().clamp(k_min as f64, k_max as f64))
    } else {
        let lo = min_fixed_bw.max(1e-6);
        let hi = (max_fixed_bw * 1.5).max(lo * 2.0);
        let eval_b = |b: f64| -> SoResult<f64> {
            let (_, f_hat, tr_a) = eval_mgwr_1d_smooth(r_j, x_j, sorted_nbrs, n, b, kernel, false);
            let score = match criterion {
                GwrCriterion::Aicc => {
                    let rss: f64 = r_j
                        .iter()
                        .zip(f_hat.iter())
                        .map(|(&ri, &fi)| (ri - fi) * (ri - fi))
                        .sum();
                    compute_aicc(n as f64, rss, tr_a)
                }
                GwrCriterion::Cv => eval_mgwr_1d_cv(r_j, x_j, sorted_nbrs, n, b, kernel, false),
            };
            Ok(if score.is_finite() { score } else { 1e300 })
        };
        let (b_opt, _) = golden_section_min_try(eval_b, lo, hi, bw_tol, 80)?;
        Ok(b_opt)
    }
}

/// Vectorized 1D local WLS evaluation returning `(beta_j, f_j, tr(A_j))` with zero matrix ops.
fn eval_mgwr_1d_smooth(
    r_j: &[f64],
    x_j: &[f64],
    sorted_nbrs: &[Vec<(f64, u32)>],
    n: usize,
    bw: f64,
    kernel: GwrKernel,
    adaptive: bool,
) -> (Vec<f64>, Vec<f64>, f64) {
    let k_adapt = bw.round().clamp(2.0, n as f64) as usize;
    let res: Vec<(f64, f64, f64)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let nbrs = &sorted_nbrs[i];
            let (local_bw, slice) = if adaptive {
                let dk = nbrs[k_adapt - 1].0;
                if kernel.is_compact() {
                    (dk * 1.000_000_1 + 1e-15, &nbrs[..k_adapt])
                } else {
                    (dk.max(1e-12), nbrs.as_slice())
                }
            } else {
                (bw, nbrs.as_slice())
            };

            let mut denom = 0.0_f64;
            let mut numer = 0.0_f64;
            let mut w_ii = 0.0_f64;
            for &(dist, k_u32) in slice {
                let w = kernel.eval(dist, local_bw);
                if w <= 0.0 {
                    if kernel.is_compact() {
                        break;
                    }
                    continue;
                }
                let k = k_u32 as usize;
                let xk = x_j[k];
                denom += w * xk * xk;
                numer += w * xk * r_j[k];
                if k == i {
                    w_ii = w;
                }
            }
            if denom > 1e-30 {
                let beta_i = numer / denom;
                let xi = x_j[i];
                let f_i = xi * beta_i;
                let diag_a = (w_ii * xi * xi) / denom;
                (beta_i, f_i, diag_a)
            } else {
                (0.0, 0.0, 0.0)
            }
        })
        .collect();

    let mut beta = Vec::with_capacity(n);
    let mut f_hat = Vec::with_capacity(n);
    let mut tr_a = 0.0_f64;
    for (b, f, a_ii) in res {
        beta.push(b);
        f_hat.push(f);
        tr_a += a_ii;
    }
    (beta, f_hat, tr_a)
}

fn eval_mgwr_1d_cv(
    r_j: &[f64],
    x_j: &[f64],
    sorted_nbrs: &[Vec<(f64, u32)>],
    n: usize,
    bw: f64,
    kernel: GwrKernel,
    adaptive: bool,
) -> f64 {
    let k_adapt = bw.round().clamp(2.0, n as f64) as usize;
    (0..n)
        .into_par_iter()
        .map(|i| {
            let nbrs = &sorted_nbrs[i];
            let (local_bw, slice) = if adaptive {
                let dk = nbrs[k_adapt - 1].0;
                if kernel.is_compact() {
                    (dk * 1.000_000_1 + 1e-15, &nbrs[..k_adapt])
                } else {
                    (dk.max(1e-12), nbrs.as_slice())
                }
            } else {
                (bw, nbrs.as_slice())
            };
            let mut denom = 0.0_f64;
            let mut numer = 0.0_f64;
            let mut w_ii = 0.0_f64;
            for &(dist, k_u32) in slice {
                let w = kernel.eval(dist, local_bw);
                if w <= 0.0 {
                    if kernel.is_compact() {
                        break;
                    }
                    continue;
                }
                let k = k_u32 as usize;
                let xk = x_j[k];
                denom += w * xk * xk;
                numer += w * xk * r_j[k];
                if k == i {
                    w_ii = w;
                }
            }
            if denom <= 1e-30 {
                return 1e100;
            }
            let xi = x_j[i];
            let f_i = xi * (numer / denom);
            let a_ii = (w_ii * xi * xi) / denom;
            let d_loo = 1.0 - a_ii;
            if d_loo.abs() <= 1e-12 {
                1e100
            } else {
                let e = (r_j[i] - f_i) / d_loo;
                e * e
            }
        })
        .sum()
}

/// Apply $R_j^{\text{new}} = A_j(b_j^*) M_{-j}$ using sparse $O(n^2 k)$ row sums for compact kernels
/// and BLAS-3 `mat_mul` for dense kernels.
fn apply_univariate_smoother(
    x_j: &[f64],
    sorted_nbrs: &[Vec<(f64, u32)>],
    m_minus_j: MatRef<'_, f64>,
    bw: f64,
    kernel: GwrKernel,
    adaptive: bool,
) -> SoResult<Mat<f64>> {
    let n = x_j.len();
    let k_adapt = bw.round().clamp(2.0, n as f64) as usize;

    if kernel.is_compact() {
        // Store M_{-j} row-major for cache-friendly row-linear combinations in Rayon!
        let mut m_rm = vec![0.0_f64; n * n];
        for r in 0..n {
            for c in 0..n {
                m_rm[r * n + c] = m_minus_j[(r, c)];
            }
        }
        let rows: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let nbrs = &sorted_nbrs[i];
                let (local_bw, slice) = if adaptive {
                    let dk = nbrs[k_adapt - 1].0;
                    (dk * 1.000_000_1 + 1e-15, &nbrs[..k_adapt])
                } else {
                    (bw, nbrs.as_slice())
                };
                let mut active: Vec<(usize, f64)> = Vec::with_capacity(slice.len());
                let mut denom = 0.0_f64;
                for &(dist, k_u32) in slice {
                    let w = kernel.eval(dist, local_bw);
                    if w <= 0.0 {
                        break;
                    }
                    let k = k_u32 as usize;
                    let xk = x_j[k];
                    denom += w * xk * xk;
                    active.push((k, w * xk));
                }
                let mut out_row = vec![0.0_f64; n];
                let xi = x_j[i];
                if denom > 1e-30 && xi != 0.0 {
                    let scale = xi / denom;
                    for (k, wxk) in active {
                        let coef = scale * wxk;
                        let src = &m_rm[k * n..(k + 1) * n];
                        for (dst_c, &src_c) in out_row.iter_mut().zip(src.iter()) {
                            *dst_c += coef * src_c;
                        }
                    }
                }
                out_row
            })
            .collect();

        let mut out = Mat::<f64>::zeros(n, n);
        for (i, row) in rows.into_iter().enumerate() {
            for (c, v) in row.into_iter().enumerate() {
                out[(i, c)] = v;
            }
        }
        Ok(out)
    } else {
        // Dense kernel: assemble A_j and call BLAS-3 mat_mul.
        let mut a_j = Mat::<f64>::zeros(n, n);
        for (i, nbrs) in sorted_nbrs.iter().enumerate().take(n) {
            let local_bw = if adaptive {
                nbrs[k_adapt - 1].0.max(1e-12)
            } else {
                bw
            };
            let mut denom = 0.0_f64;
            let mut w_row = vec![0.0_f64; n];
            for &(dist, k_u32) in nbrs {
                let k = k_u32 as usize;
                let w = kernel.eval(dist, local_bw);
                let xk = x_j[k];
                denom += w * xk * xk;
                w_row[k] = w * xk;
            }
            if denom > 1e-30 {
                let scale = x_j[i] / denom;
                for (k, &wxk) in w_row.iter().enumerate() {
                    a_j[(i, k)] = scale * wxk;
                }
            }
        }
        mat_mul(a_j.as_ref(), m_minus_j)
    }
}

/// Division-by-zero-free MGWR local SE column:
/// $c_{i,j}^\top = D_{ij}^{-1} \sum_{k \in \mathcal{A}_i} w_{ik} x_{kj} (M_{-j})_{k,\cdot}$,
/// $\operatorname{SE}(\hat{\beta}_j(u_i)) = \hat{\sigma} \|c_{i,j}\|_2$.
fn compute_mgwr_coef_se_col(
    x_j: &[f64],
    sorted_nbrs: &[Vec<(f64, u32)>],
    m_minus_j: MatRef<'_, f64>,
    bw: f64,
    kernel: GwrKernel,
    adaptive: bool,
    sigma: f64,
) -> Vec<f64> {
    let n = x_j.len();
    let k_adapt = bw.round().clamp(2.0, n as f64) as usize;
    let mut m_rm = vec![0.0_f64; n * n];
    for r in 0..n {
        for c in 0..n {
            m_rm[r * n + c] = m_minus_j[(r, c)];
        }
    }

    (0..n)
        .into_par_iter()
        .map(|i| {
            let nbrs = &sorted_nbrs[i];
            let (local_bw, slice) = if adaptive {
                let dk = nbrs[k_adapt - 1].0;
                if kernel.is_compact() {
                    (dk * 1.000_000_1 + 1e-15, &nbrs[..k_adapt])
                } else {
                    (dk.max(1e-12), nbrs.as_slice())
                }
            } else {
                (bw, nbrs.as_slice())
            };
            let mut active: Vec<(usize, f64)> = Vec::with_capacity(slice.len());
            let mut denom = 0.0_f64;
            for &(dist, k_u32) in slice {
                let w = kernel.eval(dist, local_bw);
                if w <= 0.0 {
                    if kernel.is_compact() {
                        break;
                    }
                    continue;
                }
                let k = k_u32 as usize;
                let xk = x_j[k];
                denom += w * xk * xk;
                active.push((k, w * xk));
            }
            if denom <= 1e-30 {
                return 0.0;
            }
            let inv_d = 1.0 / denom;
            let mut c_row = vec![0.0_f64; n];
            for (k, wxk) in active {
                let coef = inv_d * wxk;
                let src = &m_rm[k * n..(k + 1) * n];
                for (dst_c, &src_c) in c_row.iter_mut().zip(src.iter()) {
                    *dst_c += coef * src_c;
                }
            }
            let norm_sq: f64 = c_row.iter().map(|&v| v * v).sum();
            sigma * norm_sq.sqrt()
        })
        .collect()
}
