//! Nonlinear Generalized Method of Moments (`NonlinearGmmModel`) supporting
//! `OneStep`, `TwoStep`, `Iterated`, and exact analytical-gradient Continuously Updated
//! (`Cue`) estimation under `Hc0`, `Cluster`, and `NeweyWest` HAC moment covariances,
//! Hansen $J$ overidentification tests, Difference-in-Sargan $C$-tests, and AutoInfer 2.0
//! unit contributions (Hansen 1982; R `gmm::gmm` parity).

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_autodiff::Dual;
use so_core::{
    CoefficientRow, ConfInt, ConfigBuilder, FitDiagnostics, HypothesisTest, PostEstimable, SoError,
    SoResult, SummaryTable, TabularFit, VcovKind, WeightKind, validate_finite_slice,
    validate_positive,
};
use so_infer::{Estimate, EstimateVec, HypothesisTarget, Rows, Sample};
use so_linalg::{
    EquilibratedCholesky, Mat, MatRef, SymEigSolver, col_ref_from_slice, col_to_vec, dot, inf_norm,
    mat_mul, mat_mul_t, mat_to_row_major, mat_vec_mul, pow2_exponent, scale_by_pow2_exp,
    validate_finite_mat,
};
use so_optim::{
    DiffObjective, LbfgsConfig, LeastSquaresObjective, LevenbergMarquardtConfig, OptimConfig,
    ScalarObjective, minimize_bfgs, minimize_lbfgs, minimize_levenberg_marquardt,
};

use crate::utils::{
    chi2_sf, invert_symmetric, normal_inference, psd_pinv_with_rank, quad_form, resolve_col_names,
    safe_gram_xtx, serde_mat, std_errors_from_vcov, symmetrize, validate_alpha,
};

// ============================================================================
// 1. GmmMomentFunction Trait & Dual AD Adapter
// ============================================================================

/// Vector-valued moment condition $g(w_i; \theta) \in \mathbb{R}^q$ for [`NonlinearGmmModel`].
pub trait GmmMomentFunction: Sync {
    /// Number of moment conditions $q$.
    fn n_moments(&self) -> usize;

    /// Evaluate the $n \times q$ matrix of moment vectors $g_{i, m}(\theta)$ into `g_out`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on evaluation failure or non-finite values.
    fn eval_moments(
        &self,
        data: MatRef<'_, f64>,
        theta: &[f64],
        g_out: &mut Mat<f64>,
    ) -> SoResult<()>;

    /// Evaluate both the $n \times q$ moments `g_out` and per-parameter $n \times q$
    /// Jacobian matrices `g_jac_out[k][(i, m)] = dg_{i, m} / dtheta_k` ($k = 0, \dots, p - 1$).
    ///
    /// The default implementation computes scale-adaptive central finite differences.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, evaluation failure, or non-finite entries.
    fn eval_moment_jacobians(
        &self,
        data: MatRef<'_, f64>,
        theta: &[f64],
        g_out: &mut Mat<f64>,
        g_jac_out: &mut [Mat<f64>],
    ) -> SoResult<()> {
        let n = data.nrows();
        let q = self.n_moments();
        let p = theta.len();
        if g_jac_out.len() != p {
            return Err(SoError::DimensionMismatch {
                context: "GmmMomentFunction::eval_moment_jacobians g_jac_out".to_owned(),
                expected: p,
                actual: g_jac_out.len(),
            });
        }
        self.eval_moments(data, theta, g_out)?;
        let scale = f64::EPSILON.cbrt();
        let mut work = theta.to_vec();
        let mut g_plus = Mat::<f64>::zeros(n, q);
        let mut g_minus = Mat::<f64>::zeros(n, q);
        for (k, jac_k) in g_jac_out.iter_mut().enumerate() {
            let tk = theta[k];
            let hk = scale * tk.abs().max(1.0);
            let tp = tk + hk;
            let tm = tk - hk;
            let span = tp - tm;
            work[k] = tp;
            self.eval_moments(data, &work, &mut g_plus)?;
            work[k] = tm;
            self.eval_moments(data, &work, &mut g_minus)?;
            work[k] = tk;
            for m in 0..q {
                for i in 0..n {
                    let d = (g_plus[(i, m)] - g_minus[(i, m)]) / span;
                    if !d.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "GmmMomentFunction finite-difference Jacobian non-finite at ({i}, {m}, {k})"
                        )));
                    }
                    jac_k[(i, m)] = d;
                }
            }
        }
        Ok(())
    }
}

/// Forward-mode [`Dual`] automatic-differentiation adapter implementing [`GmmMomentFunction`]
/// for any row-wise closure `G: Fn(&[f64], &[Dual], &mut [Dual]) + Sync`.
#[derive(Debug, Clone, Copy)]
pub struct AdGmmMoments<G> {
    n_moments: usize,
    func: G,
}

impl<G> AdGmmMoments<G>
where
    G: Fn(&[f64], &[Dual], &mut [Dual]) + Sync,
{
    /// Wrap a row-wise `(data_row, theta_dual, moments_out)` closure as a [`GmmMomentFunction`].
    #[must_use]
    pub const fn new(n_moments: usize, func: G) -> Self {
        Self { n_moments, func }
    }
}

impl<G> GmmMomentFunction for AdGmmMoments<G>
where
    G: Fn(&[f64], &[Dual], &mut [Dual]) + Sync,
{
    fn n_moments(&self) -> usize {
        self.n_moments
    }

    fn eval_moments(
        &self,
        data: MatRef<'_, f64>,
        theta: &[f64],
        g_out: &mut Mat<f64>,
    ) -> SoResult<()> {
        let n = data.nrows();
        let d = data.ncols();
        let q = self.n_moments;
        if g_out.nrows() != n || g_out.ncols() != q {
            return Err(SoError::DimensionMismatch {
                context: "AdGmmMoments::eval_moments g_out".to_owned(),
                expected: n * q,
                actual: g_out.nrows() * g_out.ncols(),
            });
        }
        let theta_d: Vec<Dual> = theta.iter().map(|&t| Dual::constant(t)).collect();
        if n.saturating_mul(q) >= 8192 {
            let data_rm = mat_to_row_major(data);
            let rows_res: SoResult<Vec<Vec<f64>>> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let row = &data_rm[i * d..(i + 1) * d];
                    let mut out_d = vec![Dual::constant(0.0); q];
                    (self.func)(row, &theta_d, &mut out_d);
                    let mut vals = Vec::with_capacity(q);
                    for (m, od) in out_d.iter().enumerate() {
                        if !od.val.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "AdGmmMoments::eval_moments non-finite at ({i}, {m})"
                            )));
                        }
                        vals.push(od.val);
                    }
                    Ok(vals)
                })
                .collect();
            let rows_res = rows_res?;
            for (i, rvals) in rows_res.into_iter().enumerate() {
                for (m, &v) in rvals.iter().enumerate() {
                    g_out[(i, m)] = v;
                }
            }
        } else {
            let mut row = vec![0.0_f64; d];
            let mut out_d = vec![Dual::constant(0.0); q];
            for i in 0..n {
                for (c, slot) in row.iter_mut().enumerate() {
                    *slot = data[(i, c)];
                }
                (self.func)(&row, &theta_d, &mut out_d);
                for (m, od) in out_d.iter().enumerate() {
                    if !od.val.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "AdGmmMoments::eval_moments non-finite at ({i}, {m})"
                        )));
                    }
                    g_out[(i, m)] = od.val;
                }
            }
        }
        Ok(())
    }

    fn eval_moment_jacobians(
        &self,
        data: MatRef<'_, f64>,
        theta: &[f64],
        g_out: &mut Mat<f64>,
        g_jac_out: &mut [Mat<f64>],
    ) -> SoResult<()> {
        let n = data.nrows();
        let d = data.ncols();
        let q = self.n_moments;
        let p = theta.len();
        if g_out.nrows() != n || g_out.ncols() != q || g_jac_out.len() != p {
            return Err(SoError::DimensionMismatch {
                context: "AdGmmMoments::eval_moment_jacobians".to_owned(),
                expected: p,
                actual: g_jac_out.len(),
            });
        }
        if n.saturating_mul(p).saturating_mul(q) >= 8192 {
            type RowMomentJac = (Vec<f64>, Vec<Vec<f64>>);
            let data_rm = mat_to_row_major(data);
            let rows_res: SoResult<Vec<RowMomentJac>> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let row = &data_rm[i * d..(i + 1) * d];
                    let mut td: Vec<Dual> = theta.iter().map(|&t| Dual::constant(t)).collect();
                    let mut out_d = vec![Dual::constant(0.0); q];
                    let mut vals = vec![0.0_f64; q];
                    let mut jacs = vec![vec![0.0_f64; q]; p];
                    for k in 0..p {
                        td[k] = Dual::variable(theta[k]);
                        (self.func)(row, &td, &mut out_d);
                        td[k] = Dual::constant(theta[k]);
                        for (m, od) in out_d.iter().enumerate() {
                            if !od.val.is_finite() || !od.deriv.is_finite() {
                                return Err(SoError::NumericalInstability(format!(
                                    "AdGmmMoments non-finite value/deriv at ({i}, {m}, {k})"
                                )));
                            }
                            if k == 0 {
                                vals[m] = od.val;
                            }
                            jacs[k][m] = od.deriv;
                        }
                    }
                    Ok((vals, jacs))
                })
                .collect();
            let rows_res = rows_res?;
            for (i, (vals, jacs)) in rows_res.into_iter().enumerate() {
                for (m, &v) in vals.iter().enumerate() {
                    g_out[(i, m)] = v;
                }
                for (k, jk) in jacs.into_iter().enumerate() {
                    for (m, &dv) in jk.iter().enumerate() {
                        g_jac_out[k][(i, m)] = dv;
                    }
                }
            }
        } else {
            let mut row = vec![0.0_f64; d];
            let mut td: Vec<Dual> = theta.iter().map(|&t| Dual::constant(t)).collect();
            let mut out_d = vec![Dual::constant(0.0); q];
            for i in 0..n {
                for (c, slot) in row.iter_mut().enumerate() {
                    *slot = data[(i, c)];
                }
                for k in 0..p {
                    td[k] = Dual::variable(theta[k]);
                    (self.func)(&row, &td, &mut out_d);
                    td[k] = Dual::constant(theta[k]);
                    for (m, od) in out_d.iter().enumerate() {
                        if !od.val.is_finite() || !od.deriv.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "AdGmmMoments non-finite value/deriv at ({i}, {m}, {k})"
                            )));
                        }
                        if k == 0 {
                            g_out[(i, m)] = od.val;
                        }
                        g_jac_out[k][(i, m)] = od.deriv;
                    }
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// 2. Weighting, Moment Covariance, Config & Fit Structs
// ============================================================================

/// Weighting scheme for [`NonlinearGmmModel`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "weighting", rename_all = "snake_case")]
pub enum GmmWeighting {
    /// One-step GMM using `init_weight` (or $I_q$).
    OneStep,
    /// Hansen (1982) two-step optimal GMM (default).
    #[default]
    TwoStep,
    /// Iterated GMM updating $W^{(k)} = S(\hat{\theta}^{(k)})^{-1}$ until convergence.
    Iterated {
        /// Maximum outer weight-update iterations (default `25`).
        max_iter: usize,
        /// Relative parameter change tolerance (default `1e-7`).
        tol: f64,
    },
    /// Hansen–Heaton–Yaron (1996) Continuously Updated Estimator (`CUE`) with exact
    /// tensor-free analytical gradient.
    Cue,
}

/// Long-run moment covariance estimator $S(\theta)$ for [`NonlinearGmmModel`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "cov", rename_all = "snake_case")]
pub enum GmmMomentCov {
    /// Heteroskedasticity-consistent (White) moment covariance $\frac{1}{n}\sum_i \tilde{g}_i \tilde{g}_i^\top$.
    #[default]
    Hc0,
    /// One-way cluster-robust moment covariance $\frac{1}{n}\sum_c s_c s_c^\top$.
    Cluster {
        /// Cluster identifiers of length $n$.
        clusters: Vec<usize>,
    },
    /// Newey–West Bartlett HAC moment covariance with optional explicit lag truncation $L$.
    /// `None` selects the Andrews (1991) AR(1) automatic bandwidth.
    NeweyWest {
        /// Explicit lag truncation $L \ge 0$, or `None` for automatic Andrews AR(1) lag.
        bandwidth: Option<usize>,
    },
}

/// Configuration for [`NonlinearGmmModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NonlinearGmmConfig {
    /// GMM weighting scheme (default [`GmmWeighting::TwoStep`]).
    pub weighting: GmmWeighting,
    /// Moment covariance estimator (default [`GmmMomentCov::Hc0`]).
    pub moment_cov: GmmMomentCov,
    /// Center moments $\tilde{g}_i = g_i - \bar{g}$ when computing $S(\theta)$
    /// (`false` default, matching R `gmm(..., centeredVcov = FALSE)`).
    pub centered_moment_cov: bool,
    /// Use efficient asymptotic VCOV $\frac{1}{n}(\hat{G}^\top \hat{S}(\hat{\theta})^{-1}\hat{G})^{-1}$
    /// for `TwoStep`/`Iterated`/`Cue` (`true` default, matching R `gmm`). When `false`, always
    /// compute the general sandwich form using the estimation weight matrix $W$.
    pub efficient_vcov: bool,
    /// Optional $q \times q$ SPD initial weight matrix $W_0$ (default $I_q$).
    #[serde(default, with = "serde_opt_mat_local")]
    pub init_weight: Option<Mat<f64>>,
    /// Optimizer configuration for inner/outer nonlinear optimization.
    pub optim: OptimConfig,
    /// Significance level $\alpha \in (0, 1)$ for confidence intervals (default `0.05`).
    pub alpha: f64,
}

mod serde_opt_mat_local {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use so_linalg::{Mat, mat_from_row_major, mat_to_row_major};

    pub(super) fn serialize<S>(mat: &Option<Mat<f64>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let payload = mat
            .as_ref()
            .map(|m| (m.nrows(), m.ncols(), mat_to_row_major(m.as_ref())));
        payload.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<Option<Mat<f64>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let payload = Option::<(usize, usize, Vec<f64>)>::deserialize(deserializer)?;
        payload
            .map(|(nrows, ncols, data)| {
                mat_from_row_major(&data, nrows, ncols).map_err(serde::de::Error::custom)
            })
            .transpose()
    }
}

impl Default for NonlinearGmmConfig {
    fn default() -> Self {
        Self {
            weighting: GmmWeighting::TwoStep,
            moment_cov: GmmMomentCov::Hc0,
            centered_moment_cov: false,
            efficient_vcov: true,
            init_weight: None,
            optim: OptimConfig {
                max_iter: 400,
                grad_tol: 1e-9,
                f_tol: 1e-13,
                x_tol: 1e-13,
            },
            alpha: 0.05,
        }
    }
}

impl NonlinearGmmConfig {
    /// Create a fluent [`NonlinearGmmConfigBuilder`].
    #[must_use]
    pub fn builder() -> NonlinearGmmConfigBuilder {
        NonlinearGmmConfigBuilder::default()
    }

    /// Validate all configuration fields against sample size `n` and moment count `q`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid tolerances, weight shape, cluster lengths, or `alpha`.
    pub fn validate(&self, n: usize, q: usize) -> SoResult<()> {
        self.optim.validate()?;
        validate_alpha(self.alpha)?;
        if let GmmWeighting::Iterated { max_iter, tol } = self.weighting {
            if max_iter == 0 {
                return Err(SoError::InvalidInput(
                    "GmmWeighting::Iterated max_iter must be at least 1".to_owned(),
                ));
            }
            validate_positive("GmmWeighting::Iterated::tol", tol)?;
        }
        if let GmmMomentCov::Cluster { ref clusters } = self.moment_cov
            && clusters.len() != n
        {
            return Err(SoError::DimensionMismatch {
                context: "GmmMomentCov::Cluster clusters".to_owned(),
                expected: n,
                actual: clusters.len(),
            });
        }
        if let Some(ref w0) = self.init_weight {
            if w0.nrows() != q || w0.ncols() != q {
                return Err(SoError::DimensionMismatch {
                    context: "NonlinearGmmConfig::init_weight".to_owned(),
                    expected: q,
                    actual: if w0.nrows() != q {
                        w0.nrows()
                    } else {
                        w0.ncols()
                    },
                });
            }
            validate_finite_mat("init_weight", w0.as_ref())?;
        }
        Ok(())
    }
}

/// Fluent builder for [`NonlinearGmmConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, Default)]
pub struct NonlinearGmmConfigBuilder {
    config: NonlinearGmmConfig,
}

impl NonlinearGmmConfigBuilder {
    /// Set GMM weighting scheme (`OneStep`, `TwoStep`, `Iterated`, `Cue`).
    #[must_use]
    pub const fn with_weighting(mut self, weighting: GmmWeighting) -> Self {
        self.config.weighting = weighting;
        self
    }

    /// Set moment covariance estimator (`Hc0`, `Cluster`, `NeweyWest`).
    #[must_use]
    pub fn with_moment_cov(mut self, moment_cov: GmmMomentCov) -> Self {
        self.config.moment_cov = moment_cov;
        self
    }

    /// Enable or disable centering of moments in $S(\theta)$.
    #[must_use]
    pub const fn with_centered_moment_cov(mut self, centered: bool) -> Self {
        self.config.centered_moment_cov = centered;
        self
    }

    /// Enable or disable efficient VCOV formula for multi-step / CUE estimators.
    #[must_use]
    pub const fn with_efficient_vcov(mut self, efficient: bool) -> Self {
        self.config.efficient_vcov = efficient;
        self
    }

    /// Set custom $q \times q$ SPD initial weight matrix $W_0$.
    #[must_use]
    pub fn with_init_weight(mut self, init_weight: Mat<f64>) -> Self {
        self.config.init_weight = Some(init_weight);
        self
    }

    /// Set inner/outer optimization settings.
    #[must_use]
    pub const fn with_optim(mut self, optim: OptimConfig) -> Self {
        self.config.optim = optim;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }
}

impl ConfigBuilder for NonlinearGmmConfigBuilder {
    type Config = NonlinearGmmConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.optim.validate()?;
        validate_alpha(self.config.alpha)?;
        if let GmmWeighting::Iterated { max_iter, tol } = self.config.weighting {
            if max_iter == 0 {
                return Err(SoError::InvalidInput(
                    "GmmWeighting::Iterated max_iter must be at least 1".to_owned(),
                ));
            }
            validate_positive("GmmWeighting::Iterated::tol", tol)?;
        }
        Ok(self.config)
    }
}

/// Fitted Nonlinear GMM model returned by [`NonlinearGmmModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NonlinearGmmFit {
    /// Estimated parameters $\hat{\theta} \in \mathbb{R}^p$.
    pub params: Vec<f64>,
    /// Asymptotic parameter covariance matrix $\hat{V} \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Asymptotic standard errors $\sqrt{\operatorname{diag}(\hat{V})}$.
    pub std_errors: Vec<f64>,
    /// Wald $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided asymptotic $p$-values.
    pub p_values: Vec<f64>,
    /// Asymptotic confidence intervals at level $1 - \alpha$.
    pub conf_int: Vec<ConfInt>,
    /// Minimized GMM criterion $Q(\hat{\theta}) = \bar{g}(\hat{\theta})^\top W \bar{g}(\hat{\theta})$.
    pub objective_value: f64,
    /// Hansen $J$ overidentification test ($J \sim \chi^2_{q - p}$; `None` when just-identified $q = p$).
    pub j_test: Option<HypothesisTest>,
    /// Sample mean moment vector $\bar{g}(\hat{\theta}) \in \mathbb{R}^q$.
    pub mean_moments: Vec<f64>,
    /// Sample moment Jacobian $\hat{G} = \frac{1}{n}\sum_i G_i(\hat{\theta}) \in \mathbb{R}^{q \times p}$.
    #[serde(with = "serde_mat")]
    pub jacobian: Mat<f64>,
    /// Estimated moment covariance matrix $\hat{S}(\hat{\theta}) \in \mathbb{R}^{q \times q}$.
    #[serde(with = "serde_mat")]
    pub moment_cov: Mat<f64>,
    /// Final weight matrix $W \in \mathbb{R}^{q \times q}$ used at estimation.
    #[serde(with = "serde_mat")]
    pub weight_matrix: Mat<f64>,
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Number of moment conditions $q$.
    pub n_moments: usize,
    /// Weighting scheme used.
    pub weighting: GmmWeighting,
    /// Total optimization iterations executed.
    pub iterations: usize,
    /// Whether convergence criteria were satisfied.
    pub converged: bool,
    /// Parameter names.
    pub param_names: Vec<String>,
    /// Effective Newey–West lag truncation if `NeweyWest` was used.
    pub newey_west_lags: Option<usize>,
    /// Stored optimizer config for Difference-in-Sargan `c_test`.
    optim: OptimConfig,
    /// $n \times p$ exact $1/n$-scaled unit contributions for [`Self::to_estimate_vec`].
    #[serde(with = "serde_mat")]
    unit_contributions: Mat<f64>,
}

impl NonlinearGmmFit {
    /// Compute the Difference-in-Sargan / Eichenbaum–Hansen–Singleton $C$-test for the
    /// validity of `suspect_moment_indices` (holding the full-model moment covariance
    /// $\hat{S}_{\text{full}}$ fixed so $C = J_{\text{full}} - J_{\text{kept}} \ge 0$ is
    /// algebraically guaranteed).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `suspect_moment_indices` is empty, contains duplicates or
    /// out-of-range indices, leaves fewer than $p$ moments, or if $\hat{S}_{\text{full}}$
    /// is singular.
    pub fn c_test<F: GmmMomentFunction + ?Sized>(
        &self,
        data: MatRef<'_, f64>,
        func: &F,
        suspect_moment_indices: &[usize],
    ) -> SoResult<HypothesisTest> {
        let n = data.nrows();
        let q = self.n_moments;
        let p = self.params.len();
        if n != self.n_obs {
            return Err(SoError::DimensionMismatch {
                context: "NonlinearGmmFit::c_test data rows".to_owned(),
                expected: self.n_obs,
                actual: n,
            });
        }
        validate_finite_mat("data", data)?;
        if func.n_moments() != q {
            return Err(SoError::DimensionMismatch {
                context: "NonlinearGmmFit::c_test func.n_moments()".to_owned(),
                expected: q,
                actual: func.n_moments(),
            });
        }
        if suspect_moment_indices.is_empty() {
            return Err(SoError::InvalidInput(
                "NonlinearGmmFit::c_test requires at least 1 suspect moment index".to_owned(),
            ));
        }

        let mut is_suspect = vec![false; q];
        for &idx in suspect_moment_indices {
            if idx >= q {
                return Err(SoError::InvalidInput(format!(
                    "suspect moment index {idx} out of range 0..{q}"
                )));
            }
            if is_suspect[idx] {
                return Err(SoError::InvalidInput(format!(
                    "duplicate suspect moment index {idx}"
                )));
            }
            is_suspect[idx] = true;
        }
        let kept_indices: Vec<usize> = (0..q).filter(|&m| !is_suspect[m]).collect();
        let q_sub = kept_indices.len();
        if q_sub < p {
            return Err(SoError::InvalidInput(format!(
                "c_test requires at least p={p} kept moments, got {q_sub}"
            )));
        }

        // J_full evaluated with fixed S_full^{-1}
        let s_full_inv = invert_symmetric(self.moment_cov.as_ref())?;
        let j_full = (n as f64) * quad_form(&self.mean_moments, s_full_inv.as_ref())?.max(0.0);

        // Extract principal submatrix S_kept from fixed S_full
        let s_kept = Mat::from_fn(q_sub, q_sub, |r, c| {
            self.moment_cov[(kept_indices[r], kept_indices[c])]
        });
        let (w_kept, l_w_t_kept) = weight_and_factor_from_cov(s_kept.as_ref())?;

        // Wrap func to select kept_indices only
        struct SubsetMomentFn<'a, G: GmmMomentFunction + ?Sized> {
            inner: &'a G,
            kept: &'a [usize],
        }
        impl<G: GmmMomentFunction + ?Sized> GmmMomentFunction for SubsetMomentFn<'_, G> {
            fn n_moments(&self) -> usize {
                self.kept.len()
            }
            fn eval_moments(
                &self,
                data_m: MatRef<'_, f64>,
                theta: &[f64],
                g_out: &mut Mat<f64>,
            ) -> SoResult<()> {
                let n_m = data_m.nrows();
                let mut full = Mat::<f64>::zeros(n_m, self.inner.n_moments());
                self.inner.eval_moments(data_m, theta, &mut full)?;
                for (dst, &src) in self.kept.iter().enumerate() {
                    for i in 0..n_m {
                        g_out[(i, dst)] = full[(i, src)];
                    }
                }
                Ok(())
            }
            fn eval_moment_jacobians(
                &self,
                data_m: MatRef<'_, f64>,
                theta: &[f64],
                g_out: &mut Mat<f64>,
                g_jac_out: &mut [Mat<f64>],
            ) -> SoResult<()> {
                let n_m = data_m.nrows();
                let q_full = self.inner.n_moments();
                let p_m = theta.len();
                let mut full = Mat::<f64>::zeros(n_m, q_full);
                let mut full_jac: Vec<Mat<f64>> =
                    (0..p_m).map(|_| Mat::<f64>::zeros(n_m, q_full)).collect();
                self.inner
                    .eval_moment_jacobians(data_m, theta, &mut full, &mut full_jac)?;
                for (dst, &src) in self.kept.iter().enumerate() {
                    for i in 0..n_m {
                        g_out[(i, dst)] = full[(i, src)];
                    }
                    for k in 0..p_m {
                        for i in 0..n_m {
                            g_jac_out[k][(i, dst)] = full_jac[k][(i, src)];
                        }
                    }
                }
                Ok(())
            }
        }

        let sub_fn = SubsetMomentFn {
            inner: func,
            kept: &kept_indices,
        };
        let (_, q_kept, _, _) = solve_fixed_weight_gmm(
            data,
            &sub_fn,
            &self.params,
            w_kept.as_ref(),
            l_w_t_kept.as_ref(),
            &self.optim,
        )?;
        let j_kept = (n as f64) * q_kept.max(0.0);
        let c_stat = (j_full - j_kept).max(0.0);
        let df = suspect_moment_indices.len() as f64;
        let p_value = chi2_sf(c_stat, df)?;

        Ok(HypothesisTest {
            test_name: "Difference-in-Sargan C-test".to_owned(),
            statistic: c_stat,
            p_value,
            df: Some(df),
            alternative: so_core::Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        })
    }

    /// Convert parameter estimates into a composable [`EstimateVec`] aligned to `sample`.
    ///
    /// Uses exact $1/n$-scaled unit contributions
    /// $c_i = -\frac{1}{n}(\hat{G}^\top W \hat{G})^{-1}\hat{G}^\top W g_i(\hat{\theta})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `sample.len() != self.n_obs`.
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        self.to_estimate_vec_rows(&sample.rows())
    }

    /// Convert parameter estimates into a composable [`EstimateVec`] aligned to explicit [`Rows`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `rows.len() != self.n_obs`.
    pub fn to_estimate_vec_rows(&self, rows: &Rows) -> SoResult<EstimateVec> {
        let n = self.unit_contributions.nrows();
        let p = self.params.len();
        if rows.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "NonlinearGmmFit::to_estimate_vec rows".to_owned(),
                expected: n,
                actual: rows.len(),
            });
        }
        let mut ests = Vec::with_capacity(p);
        let mut col = vec![0.0_f64; n];
        for j in 0..p {
            for (i, slot) in col.iter_mut().enumerate() {
                *slot = self.unit_contributions[(i, j)];
            }
            ests.push(Estimate::from_contributions(
                rows,
                self.params[j],
                &col,
                self.param_names[j].clone(),
            )?);
        }
        EstimateVec::new(ests)?.with_names(self.param_names.clone())
    }

    /// Format estimation results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut tbl = SummaryTable::new("Nonlinear GMM Results");
        tbl.metadata = vec![
            ("Weighting".to_owned(), format!("{:?}", self.weighting)),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Moments".to_owned(), format!("{}", self.n_moments)),
            ("Parameters".to_owned(), format!("{}", self.params.len())),
            (
                "Objective Q".to_owned(),
                format!("{:.6e}", self.objective_value),
            ),
            ("Converged".to_owned(), format!("{}", self.converged)),
        ];
        if let Some(ref jt) = self.j_test {
            tbl.metadata
                .push(("Hansen J".to_owned(), format!("{:.4}", jt.statistic)));
            tbl.metadata
                .push(("Hansen J p-value".to_owned(), format!("{:.4e}", jt.p_value)));
        }
        for i in 0..self.params.len() {
            tbl.rows.push(CoefficientRow {
                name: self.param_names[i].clone(),
                estimate: self.params[i],
                std_error: self.std_errors[i],
                statistic: self.z_values[i],
                p_value: self.p_values[i],
                conf_int: self.conf_int[i],
            });
        }
        tbl
    }
}

impl TabularFit for NonlinearGmmFit {
    fn model_label(&self) -> String {
        match self.weighting {
            GmmWeighting::OneStep => "NL-GMM (1-Step)".to_owned(),
            GmmWeighting::TwoStep => "NL-GMM (2-Step)".to_owned(),
            GmmWeighting::Iterated { .. } => "NL-GMM (Iterated)".to_owned(),
            GmmWeighting::Cue => "NL-GMM (CUE)".to_owned(),
        }
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        let p = self.params.len();
        (0..p)
            .map(|i| CoefficientRow {
                name: self.param_names[i].clone(),
                estimate: self.params[i],
                std_error: self.std_errors[i],
                statistic: self.z_values[i],
                p_value: self.p_values[i],
                conf_int: self.conf_int[i],
            })
            .collect()
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::HC0
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        let p = self.params.len();
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: p as f64,
            df_resid: (self.n_obs.saturating_sub(p)) as f64,
            log_likelihood: None,
            aic: None,
            bic: None,
            r_squared: None,
            adj_r_squared: None,
            converged: self.converged,
            iterations: self.iterations,
            weight_kind: WeightKind::Uniform,
            n_raw: Some(self.n_obs),
            n_active: Some(self.n_obs),
            n_eff: Some(self.n_obs as f64),
        }
    }

    fn extra_gof_metrics(&self) -> Vec<(String, f64)> {
        let mut m = vec![("GMM Q".to_owned(), self.objective_value)];
        if let Some(ref jt) = self.j_test {
            m.push(("Hansen J".to_owned(), jt.statistic));
            m.push(("Hansen J p".to_owned(), jt.p_value));
        }
        m
    }
}

impl PostEstimable for NonlinearGmmFit {
    fn param_names(&self) -> &[String] {
        &self.param_names
    }

    fn param_values(&self) -> &[f64] {
        &self.params
    }

    fn param_std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.vcov.as_ref()))
    }
}

impl HypothesisTarget for NonlinearGmmFit {
    fn param_names(&self) -> &[String] {
        &self.param_names
    }

    fn params(&self) -> &[f64] {
        &self.params
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        Ok(self.vcov.as_ref())
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::HC0
    }

    fn weight_kind(&self) -> WeightKind {
        WeightKind::Uniform
    }
}

// ============================================================================
// 3. Moment Covariance, Andrews Lag Selection & Fixed-W / CUE Solvers
// ============================================================================

/// Compute column means $\bar{g} \in \mathbb{R}^q$ of an $n \times q$ moment matrix.
fn moment_means(g: MatRef<'_, f64>) -> Vec<f64> {
    let n = g.nrows();
    let q = g.ncols();
    let inv_n = 1.0 / (n as f64);
    let mut out = vec![0.0_f64; q];
    for (m, slot) in out.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for i in 0..n {
            s += g[(i, m)];
        }
        *slot = s * inv_n;
    }
    out
}

/// Compute average Jacobian $G \in \mathbb{R}^{q \times p}$ from `g_jac[k]` ($n \times q$).
fn mean_jacobian(g_jac: &[Mat<f64>], q: usize) -> Mat<f64> {
    let p = g_jac.len();
    let n = g_jac.first().map_or(1, Mat::nrows);
    let inv_n = 1.0 / (n as f64);
    Mat::from_fn(q, p, |m, k| {
        let mut s = 0.0_f64;
        for i in 0..n {
            s += g_jac[k][(i, m)];
        }
        s * inv_n
    })
}

/// Build centered (if requested) copy of $g$ ($n \times q$).
fn centered_moments(g: MatRef<'_, f64>, g_bar: &[f64], centered: bool) -> Mat<f64> {
    let n = g.nrows();
    let q = g.ncols();
    if centered {
        Mat::from_fn(n, q, |i, m| g[(i, m)] - g_bar[m])
    } else {
        g.to_owned_mat()
    }
}

/// Andrews (1991) AR(1) automatic Bartlett lag truncation $L = \lfloor 1.1447 (\hat{\alpha}_1 n)^{1/3} \rfloor$.
fn andrews_bartlett_lag(g_tilde: MatRef<'_, f64>) -> usize {
    let n = g_tilde.nrows();
    let q = g_tilde.ncols();
    if n <= 2 || q == 0 {
        return 0;
    }
    let mut col_stats: Vec<(f64, f64, i32)> = Vec::with_capacity(q);
    let mut max_exp = i32::MIN;
    for m in 0..q {
        let mut max_abs = 0.0_f64;
        for t in 0..n {
            max_abs = max_abs.max(g_tilde[(t, m)].abs());
        }
        if max_abs == 0.0 || !max_abs.is_finite() {
            continue;
        }
        let col_exp = pow2_exponent(max_abs);
        let mut s_xy = 0.0_f64;
        let mut s_xx = 0.0_f64;
        for t in 1..n {
            let prev = scale_by_pow2_exp(g_tilde[(t - 1, m)], -col_exp);
            let curr = scale_by_pow2_exp(g_tilde[(t, m)], -col_exp);
            s_xy += prev * curr;
            s_xx += prev * prev;
        }
        if s_xx <= 0.0 || !s_xx.is_finite() || !s_xy.is_finite() {
            continue;
        }
        let rho = (s_xy / s_xx).clamp(-0.97, 0.97);
        let mut rss = 0.0_f64;
        for t in 1..n {
            let prev = scale_by_pow2_exp(g_tilde[(t - 1, m)], -col_exp);
            let curr = scale_by_pow2_exp(g_tilde[(t, m)], -col_exp);
            let e = curr - rho * prev;
            rss += e * e;
        }
        let s2 = rss / ((n - 1) as f64);
        if s2 <= 0.0 || !s2.is_finite() {
            continue;
        }
        let sig = s2.sqrt();
        let se = pow2_exponent(sig);
        let sm = scale_by_pow2_exp(sig, -se);
        let tot = col_exp + se;
        if tot > max_exp {
            max_exp = tot;
        }
        col_stats.push((rho, sm, tot));
    }
    if col_stats.is_empty() {
        return 0;
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for &(rho, sm, tot) in &col_stats {
        let delta = tot - max_exp;
        if delta < -270 {
            continue;
        }
        let s_rel = scale_by_pow2_exp(sm, delta);
        let s4 = (s_rel * s_rel) * (s_rel * s_rel);
        let om = 1.0 - rho;
        let op = 1.0 + rho;
        den += s4 / om.powi(4);
        num += 4.0 * rho * rho * s4 / (om.powi(6) * op * op);
    }
    if den <= 0.0 || num <= 0.0 || !num.is_finite() || !den.is_finite() {
        return 0;
    }
    let alpha1 = num / den;
    let bw = 1.1447 * (alpha1 * (n as f64)).cbrt();
    if bw.is_finite() && bw > 0.0 {
        (bw.floor() as usize).min(n - 1)
    } else {
        0
    }
}

/// Build compact cluster mapping `cluster_rows[c]` once so repeated CUE evaluations are fast.
fn build_cluster_groups(clusters: &[usize]) -> Vec<Vec<usize>> {
    let mut map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &c) in clusters.iter().enumerate() {
        map.entry(c).or_default().push(i);
    }
    map.into_values().collect()
}

/// Compute moment covariance $S(\theta) \in \mathbb{R}^{q \times q}$ and effective NW lag if applicable.
fn compute_moment_cov(
    g_tilde: MatRef<'_, f64>,
    moment_cov: &GmmMomentCov,
    cluster_groups: Option<&[Vec<usize>]>,
    fixed_nw_lag: Option<usize>,
) -> SoResult<(Mat<f64>, Option<usize>)> {
    let n = g_tilde.nrows();
    let q = g_tilde.ncols();
    let inv_n = 1.0 / (n as f64);

    match moment_cov {
        GmmMomentCov::Hc0 => {
            let mut s = safe_gram_xtx(g_tilde)?;
            for c in 0..q {
                for r in 0..q {
                    s[(r, c)] *= inv_n;
                }
            }
            symmetrize(&mut s)?;
            Ok((s, None))
        }
        GmmMomentCov::Cluster { clusters } => {
            let owned_groups;
            let groups = match cluster_groups {
                Some(g) => g,
                None => {
                    owned_groups = build_cluster_groups(clusters);
                    &owned_groups
                }
            };
            let n_c = groups.len();
            let mut c_sums = Mat::<f64>::zeros(n_c, q);
            for (c_idx, rows) in groups.iter().enumerate() {
                for &i in rows {
                    for m in 0..q {
                        c_sums[(c_idx, m)] += g_tilde[(i, m)];
                    }
                }
            }
            let mut s = safe_gram_xtx(c_sums.as_ref())?;
            for c in 0..q {
                for r in 0..q {
                    s[(r, c)] *= inv_n;
                }
            }
            symmetrize(&mut s)?;
            Ok((s, None))
        }
        GmmMomentCov::NeweyWest { bandwidth } => {
            let lag = fixed_nw_lag
                .or(*bandwidth)
                .unwrap_or_else(|| andrews_bartlett_lag(g_tilde))
                .min(n.saturating_sub(1));
            let mut s = safe_gram_xtx(g_tilde)?;
            for c in 0..q {
                for r in 0..q {
                    s[(r, c)] *= inv_n;
                }
            }
            let denom = (lag + 1) as f64;
            for l in 1..=lag {
                let w_l = 1.0 - (l as f64) / denom;
                if w_l <= 0.0 {
                    continue;
                }
                let scale = w_l * inv_n;
                for a in 0..q {
                    for b in 0..q {
                        let mut acc = 0.0_f64;
                        for t in l..n {
                            acc += g_tilde[(t, a)] * g_tilde[(t - l, b)];
                        }
                        s[(a, b)] += scale * acc;
                        s[(b, a)] += scale * acc;
                    }
                }
            }
            symmetrize(&mut s)?;
            Ok((s, Some(lag)))
        }
    }
}

/// Factor $W = S^{-1}$ (with `psd_pinv_with_rank` fallback when $S$ is near-singular)
/// returning `(W, L_W^T)` where $W = (L_W^\top)^\top (L_W^\top)$.
fn weight_and_factor_from_cov(s: MatRef<'_, f64>) -> SoResult<(Mat<f64>, Mat<f64>)> {
    let q = s.nrows();
    if let Ok(chol) = EquilibratedCholesky::factor_strict(s, "GMM moment covariance") {
        let l_s_inv = chol.solve_lower_mat(Mat::identity(q, q).as_ref())?;
        let mut w = mat_mul(l_s_inv.as_ref().transpose(), l_s_inv.as_ref())?;
        symmetrize(&mut w)?;
        return Ok((w, l_s_inv));
    }
    let (w_pinv, _) = psd_pinv_with_rank(s, 1e-12)?;
    let l_wt = factor_psd_weight(w_pinv.as_ref())?;
    Ok((w_pinv, l_wt))
}

/// Factor a symmetric PSD weight matrix $W$ into $L_W^\top$ ($q \times q$) such that
/// $(L_W^\top)^\top (L_W^\top) = W$.
fn factor_psd_weight(w: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let q = w.nrows();
    if let Ok(chol) = EquilibratedCholesky::factor_strict(w, "GMM weight matrix") {
        let l = chol.lower_factor()?;
        return Ok(l.as_ref().transpose().to_owned_mat());
    }
    let eig = SymEigSolver::factor(w)?;
    let vals = eig.eigenvalues();
    let vecs = eig.eigenvectors();
    let mut out = Mat::<f64>::zeros(q, q);
    for k in 0..q {
        let s = vals[k].max(0.0).sqrt();
        for j in 0..q {
            out[(k, j)] = s * vecs[(j, k)];
        }
    }
    Ok(out)
}

struct FixedWeightLsObj<'a, F: GmmMomentFunction + ?Sized> {
    data: MatRef<'a, f64>,
    func: &'a F,
    l_w_t: MatRef<'a, f64>,
}

impl<F: GmmMomentFunction + ?Sized> LeastSquaresObjective for FixedWeightLsObj<'_, F> {
    fn residual_len(&self) -> usize {
        self.func.n_moments()
    }

    fn residuals(&self, theta: &[f64], out: &mut [f64]) -> SoResult<()> {
        let n = self.data.nrows();
        let q = self.func.n_moments();
        let mut g_mat = Mat::<f64>::zeros(n, q);
        self.func.eval_moments(self.data, theta, &mut g_mat)?;
        let g_bar = moment_means(g_mat.as_ref());
        let r = mat_vec_mul(self.l_w_t, &g_bar)?;
        out.copy_from_slice(&r);
        Ok(())
    }

    fn jacobian(&self, theta: &[f64]) -> SoResult<Mat<f64>> {
        let n = self.data.nrows();
        let q = self.func.n_moments();
        let p = theta.len();
        let mut g_mat = Mat::<f64>::zeros(n, q);
        let mut g_jac: Vec<Mat<f64>> = (0..p).map(|_| Mat::<f64>::zeros(n, q)).collect();
        self.func
            .eval_moment_jacobians(self.data, theta, &mut g_mat, &mut g_jac)?;
        let g_bar_jac = mean_jacobian(&g_jac, q);
        mat_mul(self.l_w_t, g_bar_jac.as_ref())
    }
}

struct FixedWeightDiffObj<'a, F: GmmMomentFunction + ?Sized> {
    data: MatRef<'a, f64>,
    func: &'a F,
    w: MatRef<'a, f64>,
}

impl<F: GmmMomentFunction + ?Sized> ScalarObjective for FixedWeightDiffObj<'_, F> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        let n = self.data.nrows();
        let q = self.func.n_moments();
        let mut g_mat = Mat::<f64>::zeros(n, q);
        self.func.eval_moments(self.data, theta, &mut g_mat)?;
        let g_bar = moment_means(g_mat.as_ref());
        Ok(quad_form(&g_bar, self.w)?.max(0.0))
    }
}

impl<F: GmmMomentFunction + ?Sized> DiffObjective for FixedWeightDiffObj<'_, F> {
    fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let n = self.data.nrows();
        let q = self.func.n_moments();
        let p = theta.len();
        let mut g_mat = Mat::<f64>::zeros(n, q);
        let mut g_jac: Vec<Mat<f64>> = (0..p).map(|_| Mat::<f64>::zeros(n, q)).collect();
        self.func
            .eval_moment_jacobians(self.data, theta, &mut g_mat, &mut g_jac)?;
        let g_bar = moment_means(g_mat.as_ref());
        let g_bar_jac = mean_jacobian(&g_jac, q);
        let wg = mat_vec_mul(self.w, &g_bar)?;
        let q_val = dot(&g_bar, &wg)?.max(0.0);
        let gt_wg = mat_vec_mul(g_bar_jac.as_ref().transpose(), &wg)?;
        for (slot, &v) in grad.iter_mut().zip(gt_wg.iter()) {
            *slot = 2.0 * v;
        }
        Ok(q_val)
    }
}

/// Minimize $Q_W(\theta) = \bar{g}(\theta)^\top W \bar{g}(\theta)$ via Levenberg–Marquardt
/// followed by L-BFGS polish, returning `(theta_hat, q_val, iterations, converged)`.
fn solve_fixed_weight_gmm<F: GmmMomentFunction + ?Sized>(
    data: MatRef<'_, f64>,
    func: &F,
    theta_init: &[f64],
    w: MatRef<'_, f64>,
    l_w_t: MatRef<'_, f64>,
    optim: &OptimConfig,
) -> SoResult<(Vec<f64>, f64, usize, bool)> {
    let ls_obj = FixedWeightLsObj { data, func, l_w_t };
    let lm_cfg = LevenbergMarquardtConfig {
        optim: optim.clone(),
        ..LevenbergMarquardtConfig::default()
    };
    let diff_obj = FixedWeightDiffObj { data, func, w };
    let lbfgs_cfg = LbfgsConfig {
        optim: optim.clone(),
        ..LbfgsConfig::default()
    };

    let mut best_theta = theta_init.to_vec();
    let mut best_q = diff_obj.value(&best_theta).unwrap_or(f64::INFINITY);
    let mut iters = 0usize;
    let mut converged = false;

    if let Ok(lm_res) = minimize_levenberg_marquardt(&ls_obj, theta_init, &lm_cfg) {
        iters += lm_res.iterations;
        let q_lm = 2.0 * lm_res.value;
        if q_lm.is_finite() && q_lm <= best_q {
            best_theta = lm_res.x;
            best_q = q_lm;
            converged = lm_res.converged;
        }
    }

    if let Ok(lb_res) = minimize_lbfgs(&diff_obj, &best_theta, &lbfgs_cfg) {
        iters += lb_res.iterations;
        if lb_res.value.is_finite() && lb_res.value <= best_q + 1e-14 {
            best_theta = lb_res.x;
            best_q = lb_res.value;
            converged = converged || lb_res.converged;
        }
    }

    Ok((best_theta, best_q, iters, converged))
}

/// Exact analytical-gradient CUE objective $Q_{\text{CUE}}(\theta) = \bar{g}(\theta)^\top S(\theta)^{-1} \bar{g}(\theta)$.
///
/// Per `#295 #2`, if a line-search trial step yields a non-SPD $S(\theta)$, returns
/// `+f64::INFINITY` (and zero gradient) so `minimize_bfgs`/`minimize_lbfgs` backtracks cleanly
/// without corrupting the analytical gradient via `psd_pinv`.
struct CueObj<'a, F: GmmMomentFunction + ?Sized> {
    data: MatRef<'a, f64>,
    func: &'a F,
    moment_cov: &'a GmmMomentCov,
    cluster_groups: Option<&'a [Vec<usize>]>,
    fixed_nw_lag: Option<usize>,
    centered: bool,
}

impl<F: GmmMomentFunction + ?Sized> ScalarObjective for CueObj<'_, F> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        let n = self.data.nrows();
        let q = self.func.n_moments();
        let mut g_mat = Mat::<f64>::zeros(n, q);
        if self
            .func
            .eval_moments(self.data, theta, &mut g_mat)
            .is_err()
        {
            return Ok(f64::INFINITY);
        }
        let g_bar = moment_means(g_mat.as_ref());
        let g_tilde = centered_moments(g_mat.as_ref(), &g_bar, self.centered);
        let Ok((s_mat, _)) = compute_moment_cov(
            g_tilde.as_ref(),
            self.moment_cov,
            self.cluster_groups,
            self.fixed_nw_lag,
        ) else {
            return Ok(f64::INFINITY);
        };
        let Ok(chol) = EquilibratedCholesky::factor_strict(s_mat.as_ref(), "CUE S(theta)") else {
            return Ok(f64::INFINITY);
        };
        let Ok(u_col) = chol.solve(col_ref_from_slice(&g_bar)) else {
            return Ok(f64::INFINITY);
        };
        let u = col_to_vec(u_col.as_ref());
        let q_val = dot(&g_bar, &u)?;
        if !q_val.is_finite() || q_val < 0.0 {
            return Ok(f64::INFINITY);
        }
        Ok(q_val)
    }
}

impl<F: GmmMomentFunction + ?Sized> DiffObjective for CueObj<'_, F> {
    fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let n = self.data.nrows();
        let q = self.func.n_moments();
        let p = theta.len();
        let mut g_mat = Mat::<f64>::zeros(n, q);
        let mut g_jac: Vec<Mat<f64>> = (0..p).map(|_| Mat::<f64>::zeros(n, q)).collect();
        if self
            .func
            .eval_moment_jacobians(self.data, theta, &mut g_mat, &mut g_jac)
            .is_err()
        {
            grad.fill(0.0);
            return Ok(f64::INFINITY);
        }
        let g_bar = moment_means(g_mat.as_ref());
        let g_bar_jac = mean_jacobian(&g_jac, q);
        let g_tilde = centered_moments(g_mat.as_ref(), &g_bar, self.centered);
        let Ok((s_mat, nw_lag)) = compute_moment_cov(
            g_tilde.as_ref(),
            self.moment_cov,
            self.cluster_groups,
            self.fixed_nw_lag,
        ) else {
            grad.fill(0.0);
            return Ok(f64::INFINITY);
        };
        let Ok(chol) = EquilibratedCholesky::factor_strict(s_mat.as_ref(), "CUE S(theta)") else {
            grad.fill(0.0);
            return Ok(f64::INFINITY);
        };
        let Ok(u_col) = chol.solve(col_ref_from_slice(&g_bar)) else {
            grad.fill(0.0);
            return Ok(f64::INFINITY);
        };
        let u = col_to_vec(u_col.as_ref());
        let q_val = dot(&g_bar, &u)?;
        if !q_val.is_finite() {
            grad.fill(0.0);
            return Ok(f64::INFINITY);
        }

        // First term: 2 * G(theta)^T u
        let gt_u = mat_vec_mul(g_bar_jac.as_ref().transpose(), &u)?;

        // xi_i = g_tilde_i^T u
        let mut xi = vec![0.0_f64; n];
        for (i, slot) in xi.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for m in 0..q {
                acc += g_tilde[(i, m)] * u[m];
            }
            *slot = acc;
        }

        // v_{i, k} = G_tilde_{i, :, k}^T u
        // (note: if centered, G_tilde_{i, :, k}^T u = G_{i, :, k}^T u - G_{:, k}^T u)
        let mut v_mat = Mat::<f64>::zeros(n, p);
        for k in 0..p {
            let shift = if self.centered { gt_u[k] } else { 0.0 };
            let jk = &g_jac[k];
            for i in 0..n {
                let mut acc = 0.0_f64;
                for m in 0..q {
                    acc += jk[(i, m)] * u[m];
                }
                v_mat[(i, k)] = acc - shift;
            }
        }

        let inv_n = 1.0 / (n as f64);
        match self.moment_cov {
            GmmMomentCov::Hc0 => {
                for (k, gslot) in grad.iter_mut().enumerate() {
                    let mut sum_xv = 0.0_f64;
                    for i in 0..n {
                        sum_xv += xi[i] * v_mat[(i, k)];
                    }
                    *gslot = 2.0 * gt_u[k] - 2.0 * inv_n * sum_xv;
                }
            }
            GmmMomentCov::Cluster { clusters } => {
                let owned_groups;
                let groups = match self.cluster_groups {
                    Some(g) => g,
                    None => {
                        owned_groups = build_cluster_groups(clusters);
                        &owned_groups
                    }
                };
                let mut sum_xv = vec![0.0_f64; p];
                let mut v_c = vec![0.0_f64; p];
                for rows in groups {
                    let mut xi_c = 0.0_f64;
                    v_c.fill(0.0);
                    for &i in rows {
                        xi_c += xi[i];
                        for (k, vc_k) in v_c.iter_mut().enumerate() {
                            *vc_k += v_mat[(i, k)];
                        }
                    }
                    for (k, &vc_k) in v_c.iter().enumerate() {
                        sum_xv[k] += xi_c * vc_k;
                    }
                }
                for (k, gslot) in grad.iter_mut().enumerate() {
                    *gslot = 2.0 * gt_u[k] - 2.0 * inv_n * sum_xv[k];
                }
            }
            GmmMomentCov::NeweyWest { .. } => {
                let lag = nw_lag.unwrap_or(0);
                let denom = (lag + 1) as f64;
                let mut xi_filt = vec![0.0_f64; n];
                for t in 0..n {
                    let mut acc = xi[t];
                    let l_back = lag.min(t);
                    for l in 1..=l_back {
                        let w_l = 1.0 - (l as f64) / denom;
                        acc += w_l * xi[t - l];
                    }
                    let l_fwd = lag.min(n - 1 - t);
                    for l in 1..=l_fwd {
                        let w_l = 1.0 - (l as f64) / denom;
                        acc += w_l * xi[t + l];
                    }
                    xi_filt[t] = acc;
                }
                for (k, gslot) in grad.iter_mut().enumerate() {
                    let mut sum_xv = 0.0_f64;
                    for t in 0..n {
                        sum_xv += xi_filt[t] * v_mat[(t, k)];
                    }
                    *gslot = 2.0 * gt_u[k] - 2.0 * inv_n * sum_xv;
                }
            }
        }

        if !grad.iter().all(|g| g.is_finite()) {
            grad.fill(0.0);
            return Ok(f64::INFINITY);
        }
        Ok(q_val.max(0.0))
    }
}

// ============================================================================
// 4. NonlinearGmmModel Entry Point
// ============================================================================

/// Nonlinear Generalized Method of Moments estimator (`OneStep`, `TwoStep`, `Iterated`, `Cue`).
#[derive(Debug, Clone, Copy, Default)]
pub struct NonlinearGmmModel;

impl NonlinearGmmModel {
    /// Fit a Nonlinear GMM model using moment function `func` on data matrix `data` ($n \times d$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if $q < p$, $n \le q$, inputs are non-finite, or the asymptotic
    /// information matrix $\hat{G}^\top W \hat{G}$ is singular.
    pub fn fit<F: GmmMomentFunction + ?Sized>(
        data: MatRef<'_, f64>,
        func: &F,
        theta_init: &[f64],
        config: &NonlinearGmmConfig,
        param_names: Option<&[String]>,
    ) -> SoResult<NonlinearGmmFit> {
        let n = data.nrows();
        let q = func.n_moments();
        let p = theta_init.len();
        if n == 0 || data.ncols() == 0 {
            return Err(SoError::InvalidInput(
                "NonlinearGmmModel::fit requires non-empty data matrix".to_owned(),
            ));
        }
        validate_finite_mat("data", data)?;
        if p == 0 {
            return Err(SoError::InvalidInput(
                "NonlinearGmmModel::fit requires at least 1 parameter".to_owned(),
            ));
        }
        validate_finite_slice("theta_init", theta_init)?;
        if q < p {
            return Err(SoError::InvalidInput(format!(
                "NonlinearGmmModel::fit requires n_moments ({q}) >= n_params ({p})"
            )));
        }
        if n <= q {
            return Err(SoError::InsufficientObservations {
                context: "NonlinearGmmModel::fit".to_owned(),
                required: q + 1,
                actual: n,
            });
        }
        config.validate(n, q)?;
        let names = match param_names {
            Some(nm) => resolve_col_names(p, Some(nm))?,
            None => (0..p).map(|j| format!("theta{j}")).collect(),
        };

        let cluster_groups = match config.moment_cov {
            GmmMomentCov::Cluster { ref clusters } => Some(build_cluster_groups(clusters)),
            _ => None,
        };

        let w0 = config
            .init_weight
            .clone()
            .unwrap_or_else(|| Mat::<f64>::identity(q, q));
        let l_w0_t = factor_psd_weight(w0.as_ref())?;

        // Step 1: initial estimate with W0 (used directly by OneStep and as warm-start for all others)
        let (mut theta_cur, mut q_val, mut total_iters, mut converged) = solve_fixed_weight_gmm(
            data,
            func,
            theta_init,
            w0.as_ref(),
            l_w0_t.as_ref(),
            &config.optim,
        )?;
        let mut w_final = w0;
        let mut nw_lag_used: Option<usize> = None;

        let eval_s_at =
            |theta: &[f64], fixed_lag: Option<usize>| -> SoResult<(Mat<f64>, Option<usize>)> {
                let mut g_m = Mat::<f64>::zeros(n, q);
                func.eval_moments(data, theta, &mut g_m)?;
                let g_b = moment_means(g_m.as_ref());
                let g_t = centered_moments(g_m.as_ref(), &g_b, config.centered_moment_cov);
                compute_moment_cov(
                    g_t.as_ref(),
                    &config.moment_cov,
                    cluster_groups.as_deref(),
                    fixed_lag,
                )
            };

        match config.weighting {
            GmmWeighting::OneStep => {}
            GmmWeighting::TwoStep => {
                let (s1, lag1) = eval_s_at(&theta_cur, None)?;
                nw_lag_used = lag1;
                let (w2, l_w2_t) = weight_and_factor_from_cov(s1.as_ref())?;
                let (t2, q2, it2, conv2) = solve_fixed_weight_gmm(
                    data,
                    func,
                    &theta_cur,
                    w2.as_ref(),
                    l_w2_t.as_ref(),
                    &config.optim,
                )?;
                theta_cur = t2;
                q_val = q2;
                total_iters += it2;
                converged = conv2;
                w_final = w2;
            }
            GmmWeighting::Iterated { max_iter, tol } => {
                let mut iter_conv = false;
                for _ in 0..max_iter {
                    let (s_k, lag_k) = eval_s_at(&theta_cur, None)?;
                    nw_lag_used = lag_k;
                    let (w_k, l_wk_t) = weight_and_factor_from_cov(s_k.as_ref())?;
                    let (t_next, q_next, it_k, conv_k) = solve_fixed_weight_gmm(
                        data,
                        func,
                        &theta_cur,
                        w_k.as_ref(),
                        l_wk_t.as_ref(),
                        &config.optim,
                    )?;
                    let diff = t_next
                        .iter()
                        .zip(theta_cur.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    let denom = inf_norm(&t_next).max(1.0);
                    theta_cur = t_next;
                    q_val = q_next;
                    total_iters += it_k;
                    w_final = w_k;
                    if diff / denom <= tol {
                        iter_conv = conv_k || diff / denom <= tol;
                        break;
                    }
                }
                converged = iter_conv;
            }
            GmmWeighting::Cue => {
                // Warm-start from TwoStep and freeze automatic Newey-West lag for C^1 smoothness
                let (s1, _lag1) = eval_s_at(&theta_cur, None)?;
                let (w2, l_w2_t) = weight_and_factor_from_cov(s1.as_ref())?;
                if let Ok((t2, _, it2, _)) = solve_fixed_weight_gmm(
                    data,
                    func,
                    &theta_cur,
                    w2.as_ref(),
                    l_w2_t.as_ref(),
                    &config.optim,
                ) {
                    theta_cur = t2;
                    total_iters += it2;
                }
                let (_, lag_frozen) = eval_s_at(&theta_cur, None)?;
                nw_lag_used = lag_frozen;

                let cue_obj = CueObj {
                    data,
                    func,
                    moment_cov: &config.moment_cov,
                    cluster_groups: cluster_groups.as_deref(),
                    fixed_nw_lag: lag_frozen,
                    centered: config.centered_moment_cov,
                };
                let cue_res = if p <= 20 {
                    minimize_bfgs(&cue_obj, &theta_cur, &config.optim)?
                } else {
                    let lb_cfg = LbfgsConfig {
                        optim: config.optim.clone(),
                        ..LbfgsConfig::default()
                    };
                    minimize_lbfgs(&cue_obj, &theta_cur, &lb_cfg)?
                };
                theta_cur = cue_res.x;
                q_val = cue_res.value;
                total_iters += cue_res.iterations;
                converged = cue_res.converged;

                let (s_cue, _) = eval_s_at(&theta_cur, lag_frozen)?;
                let (w_cue, _) = weight_and_factor_from_cov(s_cue.as_ref())?;
                w_final = w_cue;
            }
        }

        // Final moment, Jacobian, and moment covariance evaluation at hat(theta)
        let mut g_final = Mat::<f64>::zeros(n, q);
        let mut g_jac_final: Vec<Mat<f64>> = (0..p).map(|_| Mat::<f64>::zeros(n, q)).collect();
        func.eval_moment_jacobians(data, &theta_cur, &mut g_final, &mut g_jac_final)?;
        let mean_moments = moment_means(g_final.as_ref());
        let jacobian = mean_jacobian(&g_jac_final, q);
        let g_tilde_final =
            centered_moments(g_final.as_ref(), &mean_moments, config.centered_moment_cov);
        let (moment_cov, final_lag) = compute_moment_cov(
            g_tilde_final.as_ref(),
            &config.moment_cov,
            cluster_groups.as_deref(),
            nw_lag_used,
        )?;

        // Asymptotic VCOV and exact 1/n-scaled AutoInfer 2.0 unit contributions
        let use_efficient =
            config.efficient_vcov && !matches!(config.weighting, GmmWeighting::OneStep);
        let w_vcov = if use_efficient {
            let (w_eff, _) = weight_and_factor_from_cov(moment_cov.as_ref())?;
            w_eff
        } else {
            w_final.clone()
        };

        let w_g = mat_mul(w_vcov.as_ref(), jacobian.as_ref())?;
        let mut gt_w_g = mat_mul(jacobian.as_ref().transpose(), w_g.as_ref())?;
        symmetrize(&mut gt_w_g)?;
        let a_inv = invert_symmetric(gt_w_g.as_ref())?;

        let inv_n = 1.0 / (n as f64);
        let vcov = if use_efficient {
            let mut v = a_inv.clone();
            for j in 0..p {
                for i in 0..p {
                    v[(i, j)] *= inv_n;
                }
            }
            symmetrize(&mut v)?;
            v
        } else {
            let s_wg = mat_mul(moment_cov.as_ref(), w_g.as_ref())?;
            let meat = mat_mul(w_g.as_ref().transpose(), s_wg.as_ref())?;
            let tmp = mat_mul(a_inv.as_ref(), meat.as_ref())?;
            let mut v = mat_mul_t(tmp.as_ref(), a_inv.as_ref())?;
            for j in 0..p {
                for i in 0..p {
                    v[(i, j)] *= inv_n;
                }
            }
            symmetrize(&mut v)?;
            v
        };

        // Unit contributions: c_i = -(1/n) * (G^T W G)^{-1} G^T W g_i(hat(theta))
        // Compute M = -(1/n) * A^{-1} G^T W (p x q), then C = g_final * M^T (n x p)
        let mut m_mat = mat_mul(a_inv.as_ref(), w_g.as_ref().transpose())?;
        for c in 0..q {
            for r in 0..p {
                m_mat[(r, c)] *= -inv_n;
            }
        }
        let unit_contributions = mat_mul_t(g_final.as_ref(), m_mat.as_ref())?;

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, conf_int) =
            normal_inference(&theta_cur, &std_errors, config.alpha)?;

        // Hansen J-test when overidentified (q > p)
        let j_test = if q > p {
            let j_stat = match config.weighting {
                GmmWeighting::OneStep => {
                    let (w_opt, _) = weight_and_factor_from_cov(moment_cov.as_ref())?;
                    (n as f64) * quad_form(&mean_moments, w_opt.as_ref())?.max(0.0)
                }
                _ => (n as f64) * quad_form(&mean_moments, w_final.as_ref())?.max(0.0),
            };
            let df = (q - p) as f64;
            let p_val = chi2_sf(j_stat, df)?;
            Some(HypothesisTest {
                test_name: "Hansen J overidentification test".to_owned(),
                statistic: j_stat,
                p_value: p_val,
                df: Some(df),
                alternative: so_core::Alternative::Greater,
                estimate: None,
                null_value: Some(0.0),
                conf_int: None,
            })
        } else {
            None
        };

        Ok(NonlinearGmmFit {
            params: theta_cur,
            vcov,
            std_errors,
            z_values,
            p_values,
            conf_int,
            objective_value: q_val.max(0.0),
            j_test,
            mean_moments,
            jacobian,
            moment_cov,
            weight_matrix: w_final,
            n_obs: n,
            n_moments: q,
            weighting: config.weighting,
            iterations: total_iters,
            converged,
            param_names: names,
            newey_west_lags: final_lag,
            optim: config.optim.clone(),
            unit_contributions,
        })
    }
}
