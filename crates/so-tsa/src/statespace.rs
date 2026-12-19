//! Durbin–Koopman general linear Gaussian state-space engine: Kalman filter with native
//! missing-observation (`NaN`) handling, backward disturbance & state smoother with exact
//! lag-one cross-covariances, Durbin–Koopman (2002) simulation smoother, Unobserved
//! Components (structural time-series) MLE, and EM-estimated Dynamic Factor Models.
//!
//! Model equations (Durbin & Koopman 2012):
//! $$y_t = Z_t \alpha_t + d_t + \varepsilon_t, \qquad \varepsilon_t \sim N(0, H_t)$$
//! $$\alpha_{t+1} = T_t \alpha_t + c_t + R_t \eta_t, \qquad \eta_t \sim N(0, Q_t)$$

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_positive};
use so_linalg::{
    CholeskySolver, LuSolver, Mat, MatRef, SvdSolver, col_ref_from_slice, mat_mul, mat_mul_t,
    mat_vec_mul, mat_vec_mul_into, solve_discrete_lyapunov, validate_finite_mat,
};
use so_optim::{
    Bounds, FiniteDiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_lbfgs_b,
};

use crate::utils::{
    HALF_LN_2PI, cholesky_with_jitter, exact_pow2_scale, info_criteria, invert_symmetric_safe,
    mat_add, mat_sub, psd_sampling_factor, quad_aba_t, serde_mat, serde_vec_mat, symmetrize,
    variance_slice,
};

// Filtering requires all frames. Forecasting starts after the observed series
// and repeats the last available frame, which only needs validation once.
fn time_frames<'a, T>(
    frames: &'a [T],
    name: &str,
    len: usize,
    forecast_start: Option<usize>,
) -> SoResult<&'a [T]> {
    if let Some(start) = forecast_start {
        if frames.is_empty() {
            return Err(SoError::InvalidInput(format!(
                "StateSpaceSpec::{name} has no frames"
            )));
        }
        return Ok(
            &frames[start.min(frames.len() - 1)..start.saturating_add(len).min(frames.len())]
        );
    }
    frames.get(..len).ok_or_else(|| SoError::DimensionMismatch {
        context: format!("StateSpaceSpec::{name} time length"),
        expected: len,
        actual: frames.len(),
    })
}

/// Time-invariant or time-varying matrix parameter in a [`StateSpaceSpec`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TimeMatrix {
    /// Constant matrix shared across all time steps $t = 0, \dots, T-1$.
    Constant {
        /// Matrix value.
        #[serde(with = "serde_mat")]
        mat: Mat<f64>,
    },
    /// Time-varying sequence of matrices indexed by $t$.
    Varying {
        /// One matrix per time step.
        #[serde(with = "serde_vec_mat")]
        mats: Vec<Mat<f64>>,
    },
}

impl TimeMatrix {
    /// Construct a time-invariant matrix parameter.
    #[must_use]
    pub fn constant(mat: Mat<f64>) -> Self {
        Self::Constant { mat }
    }

    /// Construct a time-varying matrix parameter sequence.
    #[must_use]
    pub fn varying(mats: Vec<Mat<f64>>) -> Self {
        Self::Varying { mats }
    }

    /// Borrow the matrix at time index `t` (for `Varying`, clamps to last matrix for forecasting).
    #[must_use]
    pub fn at(&self, t: usize) -> MatRef<'_, f64> {
        match self {
            Self::Constant { mat } => mat.as_ref(),
            Self::Varying { mats } => {
                let idx = t.min(mats.len().saturating_sub(1));
                mats[idx].as_ref()
            }
        }
    }

    fn shape_at(&self, t: usize) -> SoResult<(usize, usize)> {
        match self {
            Self::Constant { mat } => Ok((mat.nrows(), mat.ncols())),
            Self::Varying { mats } => {
                let frame = mats.get(t).or_else(|| mats.last()).ok_or_else(|| {
                    SoError::InvalidInput("TimeMatrix::Varying must be non-empty".to_owned())
                })?;
                Ok((frame.nrows(), frame.ncols()))
            }
        }
    }

    fn validate(
        &self,
        name: &str,
        nrows: usize,
        ncols: usize,
        t_len: usize,
        forecast_start: Option<usize>,
    ) -> SoResult<()> {
        match self {
            Self::Constant { mat } => {
                if mat.nrows() != nrows || mat.ncols() != ncols {
                    return Err(SoError::DimensionMismatch {
                        context: format!("StateSpaceSpec::{name}"),
                        expected: nrows * ncols,
                        actual: mat.nrows() * mat.ncols(),
                    });
                }
                validate_finite_mat(name, mat.as_ref())
            }
            Self::Varying { mats } => {
                for m in time_frames(mats, name, t_len, forecast_start)? {
                    if m.nrows() != nrows || m.ncols() != ncols {
                        return Err(SoError::DimensionMismatch {
                            context: format!("StateSpaceSpec::{name}"),
                            expected: nrows * ncols,
                            actual: m.nrows() * m.ncols(),
                        });
                    }
                    validate_finite_mat(name, m.as_ref())?;
                }
                Ok(())
            }
        }
    }
}

/// Time-invariant or time-varying intercept vector ($d_t$ or $c_t$) in a [`StateSpaceSpec`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TimeVector {
    /// Constant vector across all time steps.
    Constant {
        /// Vector value.
        vec: Vec<f64>,
    },
    /// Time-varying sequence of vectors indexed by $t$.
    Varying {
        /// One vector per time step.
        vecs: Vec<Vec<f64>>,
    },
}

impl TimeVector {
    /// Construct a constant vector parameter.
    #[must_use]
    pub fn constant(vec: Vec<f64>) -> Self {
        Self::Constant { vec }
    }

    /// Construct a time-varying vector parameter sequence.
    #[must_use]
    pub fn varying(vecs: Vec<Vec<f64>>) -> Self {
        Self::Varying { vecs }
    }

    /// Borrow the vector at time step `t`.
    #[must_use]
    pub fn at(&self, t: usize) -> &[f64] {
        match self {
            Self::Constant { vec } => vec,
            Self::Varying { vecs } => &vecs[t.min(vecs.len().saturating_sub(1))],
        }
    }

    fn validate(
        &self,
        name: &str,
        dim: usize,
        t_len: usize,
        forecast_start: Option<usize>,
    ) -> SoResult<()> {
        match self {
            Self::Constant { vec } => {
                if vec.len() != dim {
                    return Err(SoError::DimensionMismatch {
                        context: format!("StateSpaceSpec::{name}"),
                        expected: dim,
                        actual: vec.len(),
                    });
                }
                so_core::validate_finite_slice(name, vec)
            }
            Self::Varying { vecs } => {
                for v in time_frames(vecs, name, t_len, forecast_start)? {
                    if v.len() != dim {
                        return Err(SoError::DimensionMismatch {
                            context: format!("StateSpaceSpec::{name}"),
                            expected: dim,
                            actual: v.len(),
                        });
                    }
                    so_core::validate_finite_slice(name, v)?;
                }
                Ok(())
            }
        }
    }
}

/// Initial state distribution $\alpha_0 \sim N(a_0, P_0)$ for the Kalman filter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum StateInit {
    /// Exact stationary initialization solving $P_0 = T_0 P_0 T_0^\top + R_0 Q_0 R_0^\top$
    /// via `so_linalg::solve_discrete_lyapunov` and $a_0 = (I - T_0)^{-1} c_0$.
    Stationary,
    /// User-specified Gaussian prior $\alpha_0 \sim N(\text{mean}, \text{cov})$.
    Known {
        /// Prior mean vector $a_0 \in \mathbb{R}^m$.
        mean: Vec<f64>,
        /// Prior covariance matrix $P_0 \in \mathbb{R}^{m \times m}$.
        #[serde(with = "serde_mat")]
        cov: Mat<f64>,
    },
    /// Approximate diffuse prior $\alpha_0 \sim N(0, \kappa I_m)$ (typical $\kappa = 10^6$).
    Diffuse {
        /// Diffuse prior variance scale $\kappa > 0$.
        kappa: f64,
    },
}

/// Complete linear Gaussian state-space model specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateSpaceSpec {
    /// Observation design matrix $Z_t \in \mathbb{R}^{p \times m}$.
    pub z: TimeMatrix,
    /// State transition matrix $T_t \in \mathbb{R}^{m \times m}$.
    pub t: TimeMatrix,
    /// State shock selection matrix $R_t \in \mathbb{R}^{m \times r}$.
    pub r: TimeMatrix,
    /// State disturbance covariance $Q_t \in \mathbb{R}^{r \times r}$.
    pub q: TimeMatrix,
    /// Observation disturbance covariance $H_t \in \mathbb{R}^{p \times p}$.
    pub h: TimeMatrix,
    /// Observation intercept $d_t \in \mathbb{R}^p$.
    pub d: TimeVector,
    /// State intercept $c_t \in \mathbb{R}^m$.
    pub c: TimeVector,
    /// Initial state distribution specification.
    pub init: StateInit,
}

impl StateSpaceSpec {
    /// Construct a time-invariant state-space model with zero intercepts $d = 0, c = 0$.
    #[must_use]
    pub fn time_invariant(
        z: Mat<f64>,
        t: Mat<f64>,
        r: Mat<f64>,
        q: Mat<f64>,
        h: Mat<f64>,
        init: StateInit,
    ) -> Self {
        let p = z.nrows();
        let m = z.ncols();
        Self {
            z: TimeMatrix::constant(z),
            t: TimeMatrix::constant(t),
            r: TimeMatrix::constant(r),
            q: TimeMatrix::constant(q),
            h: TimeMatrix::constant(h),
            d: TimeVector::constant(vec![0.0; p]),
            c: TimeVector::constant(vec![0.0; m]),
            init,
        }
    }

    // P_next = T P Tᵀ + R Q Rᵀ. Cache process noise for this pass only.
    fn predict_cov(
        &self,
        t: usize,
        filtered: MatRef<'_, f64>,
        noise: &mut Option<Mat<f64>>,
    ) -> SoResult<Mat<f64>> {
        let process = match (&self.r, &self.q, noise.as_ref()) {
            (TimeMatrix::Constant { .. }, TimeMatrix::Constant { .. }, Some(cached)) => cached,
            _ => noise.insert(quad_aba_t(self.r.at(t), self.q.at(t))?),
        };
        let mut next = quad_aba_t(self.t.at(t), filtered)?;
        if next.shape() != process.shape() {
            return Err(SoError::DimensionMismatch {
                context: "state prediction process covariance".to_owned(),
                expected: next.nrows(),
                actual: process.nrows(),
            });
        }
        for j in 0..next.ncols() {
            for i in 0..next.nrows() {
                next[(i, j)] += process[(i, j)];
            }
        }
        symmetrize(&mut next);
        Ok(next)
    }

    /// Attach an observation intercept $d_t$.
    #[must_use]
    pub fn with_obs_intercept(mut self, d: TimeVector) -> Self {
        self.d = d;
        self
    }

    /// Attach a state intercept $c_t$.
    #[must_use]
    pub fn with_state_intercept(mut self, c: TimeVector) -> Self {
        self.c = c;
        self
    }

    /// Validate all matrix/vector dimensions and finite entries against an observation length `t_len`.
    fn validate(&self, p: usize, t_len: usize) -> SoResult<(usize, usize)> {
        let (zp, m) = self.z.shape_at(0)?;
        if zp != p || m == 0 {
            return Err(SoError::DimensionMismatch {
                context: "StateSpaceSpec::z observation rows".to_owned(),
                expected: p,
                actual: zp,
            });
        }
        let (rm, r_dim) = self.r.shape_at(0)?;
        if rm != m || r_dim == 0 {
            return Err(SoError::DimensionMismatch {
                context: "StateSpaceSpec::r state rows".to_owned(),
                expected: m,
                actual: rm,
            });
        }
        self.z.validate("z", p, m, t_len, None)?;
        self.t.validate("t", m, m, t_len, None)?;
        self.r.validate("r", m, r_dim, t_len, None)?;
        self.q.validate("q", r_dim, r_dim, t_len, None)?;
        self.h.validate("h", p, p, t_len, None)?;
        self.d.validate("d", p, t_len, None)?;
        self.c.validate("c", m, t_len, None)?;
        Ok((m, r_dim))
    }

    /// Resolve initial state `(a_0, P_0)` according to `self.init`.
    fn initial_state(&self, m: usize) -> SoResult<(Vec<f64>, Mat<f64>)> {
        match &self.init {
            StateInit::Stationary => {
                let t0 = self.t.at(0);
                let r0 = self.r.at(0);
                let q0 = self.q.at(0);
                let c0 = self.c.at(0);
                let rqr = quad_aba_t(r0, q0)?;
                let p0 = solve_discrete_lyapunov(t0, rqr.as_ref())?;

                let c_nonzero = c0.iter().any(|&v| v != 0.0);
                let a0 = if c_nonzero {
                    let i_minus_t = Mat::from_fn(m, m, |i, j| {
                        let eye = if i == j { 1.0 } else { 0.0 };
                        eye - t0[(i, j)]
                    });
                    let lu = LuSolver::factor(i_minus_t.as_ref())?;
                    let sol = lu.solve(col_ref_from_slice(c0))?;
                    (0..m).map(|i| sol[i]).collect()
                } else {
                    vec![0.0; m]
                };
                Ok((a0, p0))
            }
            StateInit::Known { mean, cov } => {
                if mean.len() != m {
                    return Err(SoError::DimensionMismatch {
                        context: "StateInit::Known mean".to_owned(),
                        expected: m,
                        actual: mean.len(),
                    });
                }
                if cov.nrows() != m || cov.ncols() != m {
                    return Err(SoError::DimensionMismatch {
                        context: "StateInit::Known cov".to_owned(),
                        expected: m,
                        actual: cov.nrows(),
                    });
                }
                so_core::validate_finite_slice("StateInit::Known mean", mean)?;
                validate_finite_mat("StateInit::Known cov", cov.as_ref())?;
                let mut p0 = cov.clone();
                symmetrize(&mut p0);
                Ok((mean.clone(), p0))
            }
            StateInit::Diffuse { kappa } => {
                validate_positive("StateInit::Diffuse kappa", *kappa)?;
                let mut p0 = Mat::<f64>::zeros(m, m);
                for i in 0..m {
                    p0[(i, i)] = *kappa;
                }
                Ok((vec![0.0; m], p0))
            }
        }
    }
}

/// Multi-step forecast produced by [`KalmanFilterResult::forecast`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateSpaceForecast {
    /// Forecasted observation means $\hat{y}_{T+h|T}$ as a `steps x p` matrix.
    #[serde(with = "serde_mat")]
    pub mean: Mat<f64>,
    /// Forecast error covariance matrices $\operatorname{Cov}(y_{T+h} - \hat{y}_{T+h|T})$ (`steps` matrices of `p x p`).
    #[serde(with = "serde_vec_mat")]
    pub covs: Vec<Mat<f64>>,
    /// Forecasted state means $a_{T+h|T}$.
    pub state_means: Vec<Vec<f64>>,
    /// Forecasted state covariances $P_{T+h|T}$.
    #[serde(with = "serde_vec_mat")]
    pub state_covs: Vec<Mat<f64>>,
}

/// Internal per-step cache enabling exact Durbin–Koopman backward smoothing with missing data.
#[derive(Debug, Clone)]
struct FilterStepAux {
    obs_idx: Vec<usize>,
    f_inv_v: Vec<f64>,
    f_inv_z: Mat<f64>,
    k_pred: Mat<f64>,
    l_dk: Mat<f64>,
}

/// Output of [`kalman_filter`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KalmanFilterResult {
    /// Exact prediction-error decomposition Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Total count of non-missing scalar observations across all $t$ and $p$.
    pub n_obs_valid: usize,
    /// One-step-ahead predicted states $a_{t|t-1}$ ($t = 0, \dots, T-1$).
    pub predicted_states: Vec<Vec<f64>>,
    /// One-step-ahead predicted state covariances $P_{t|t-1}$.
    #[serde(with = "serde_vec_mat")]
    pub predicted_covs: Vec<Mat<f64>>,
    /// Updated (filtered) states $a_{t|t}$.
    pub filtered_states: Vec<Vec<f64>>,
    /// Updated (filtered) state covariances $P_{t|t}$.
    #[serde(with = "serde_vec_mat")]
    pub filtered_covs: Vec<Mat<f64>>,
    /// One-step-ahead predicted state at $t = T$ ($a_{T|T-1}$) for forecasting.
    pub next_state: Vec<f64>,
    /// One-step-ahead predicted state covariance at $t = T$ ($P_{T|T-1}$).
    #[serde(with = "serde_mat")]
    pub next_cov: Mat<f64>,
    /// Prediction innovations $v_t = y_t - Z_t a_t - d_t$ (`NaN` at missing observation entries).
    pub innovations: Vec<Vec<f64>>,
    /// Full observation innovation covariances $F_t = Z_t P_t Z_t^\top + H_t$.
    #[serde(with = "serde_vec_mat")]
    pub innovation_covs: Vec<Mat<f64>>,
    /// Cholesky-standardized innovations $L_t^{-1} v_t$ (`NaN` at missing entries).
    pub standardized_innovations: Vec<Vec<f64>>,
}

impl KalmanFilterResult {
    /// Generate exact multi-step-ahead observation and state forecasts for `steps` horizons.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `steps == 0` or required frames have invalid dimensions
    /// or non-finite entries. Forecasts repeat each parameter's last available frame.
    pub fn forecast(&self, spec: &StateSpaceSpec, steps: usize) -> SoResult<StateSpaceForecast> {
        if steps == 0 {
            return Err(SoError::InvalidInput(
                "KalmanFilterResult::forecast requires steps >= 1".to_owned(),
            ));
        }
        let t_base = self.predicted_states.len();
        let (p, m) = spec.z.shape_at(t_base)?;
        if p == 0 || m == 0 {
            return Err(SoError::InvalidInput(
                "forecast observation and state dimensions must be positive".to_owned(),
            ));
        }
        if self.next_state.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "KalmanFilterResult::forecast state dimension".to_owned(),
                expected: m,
                actual: self.next_state.len(),
            });
        }
        let start = Some(t_base);
        spec.z.validate("z", p, m, steps, start)?;
        spec.h.validate("h", p, p, steps, start)?;
        spec.d.validate("d", p, steps, start)?;
        let transitions = steps - 1;
        if transitions > 0 {
            let (_, r) = spec.r.shape_at(t_base)?;
            if r == 0 {
                return Err(SoError::InvalidInput(
                    "forecast shock dimension must be positive".to_owned(),
                ));
            }
            spec.t.validate("t", m, m, transitions, start)?;
            spec.r.validate("r", m, r, transitions, start)?;
            spec.q.validate("q", r, r, transitions, start)?;
            spec.c.validate("c", m, transitions, start)?;
        }
        let mut a = self.next_state.clone();
        let mut p_mat = self.next_cov.clone();

        let mut mean = Mat::<f64>::zeros(steps, p);
        let mut covs = Vec::with_capacity(steps);
        let mut state_means = Vec::with_capacity(steps);
        let mut state_covs = Vec::with_capacity(steps);

        let mut noise = None;
        let mut za = vec![0.; p];
        let mut a_next = vec![0.; m];
        for h in 0..steps {
            let t_idx = t_base + h;
            let z_t = spec.z.at(t_idx);
            let d_t = spec.d.at(t_idx);
            let h_t = spec.h.at(t_idx);
            mat_vec_mul_into(z_t, &a, &mut za)?;
            for i in 0..p {
                mean[(h, i)] = za[i] + d_t[i];
            }
            let f_h = mat_add(quad_aba_t(z_t, p_mat.as_ref())?.as_ref(), h_t);
            covs.push(f_h);
            state_means.push(a.clone());
            state_covs.push(p_mat.clone());
            if h == transitions {
                break;
            }

            let t_mat = spec.t.at(t_idx);
            let c_t = spec.c.at(t_idx);
            mat_vec_mul_into(t_mat, &a, &mut a_next)?;
            for (slot, &ci) in a_next.iter_mut().zip(c_t.iter()) {
                *slot += ci;
            }
            p_mat = spec.predict_cov(t_idx, p_mat.as_ref(), &mut noise)?;
            std::mem::swap(&mut a, &mut a_next);
        }

        Ok(StateSpaceForecast {
            mean,
            covs,
            state_means,
            state_covs,
        })
    }
}

/// Output of [`kalman_smoother`] (exact Durbin–Koopman backward disturbance & state smoother).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KalmanSmootherResult {
    /// Forward Kalman filter pass output.
    pub filter: KalmanFilterResult,
    /// Full-sample smoothed state means $\hat{\alpha}_{t|T}$.
    pub smoothed_states: Vec<Vec<f64>>,
    /// Full-sample smoothed state covariances $V_{t|T} = \operatorname{Cov}(\alpha_t \mid Y)$.
    #[serde(with = "serde_vec_mat")]
    pub smoothed_covs: Vec<Mat<f64>>,
    /// Smoothed state disturbances $\hat{\eta}_{t|T} = Q_t R_t^\top r_t$.
    pub smoothed_state_disturbances: Vec<Vec<f64>>,
    /// Smoothed observation disturbances $\hat{\varepsilon}_{t|T}$ (`NaN` at missing entries).
    pub smoothed_obs_disturbances: Vec<Vec<f64>>,
    /// Exact lag-one smoothed cross-covariances $\operatorname{Cov}(\alpha_t, \alpha_{t-1} \mid Y)$
    /// for $t = 1, \dots, T-1$ (length `T - 1`).
    #[serde(with = "serde_vec_mat")]
    pub lag_one_covs: Vec<Mat<f64>>,
}

/// Validate `y_mat`: reject empty matrices and `±Inf`, while explicitly permitting `NaN` as missing.
fn validate_obs_matrix_allow_nan(y_mat: MatRef<'_, f64>) -> SoResult<()> {
    if y_mat.nrows() == 0 || y_mat.ncols() == 0 {
        return Err(SoError::InsufficientObservations {
            context: "state-space observations".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let t_len = y_mat.nrows();
    let p = y_mat.ncols();
    for j in 0..p {
        for i in 0..t_len {
            if y_mat[(i, j)].is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: "y_mat".to_owned(),
                    index: j * t_len + i,
                });
            }
        }
    }
    Ok(())
}

/// Only the smoother needs the auxiliary backward-recursion matrices.
fn kalman_filter_internal(
    y_mat: MatRef<'_, f64>,
    spec: &StateSpaceSpec,
    mut aux_steps: Option<&mut Vec<FilterStepAux>>,
) -> SoResult<KalmanFilterResult> {
    validate_obs_matrix_allow_nan(y_mat)?;
    let t_len = y_mat.nrows();
    let p = y_mat.ncols();
    let (m, _r_dim) = spec.validate(p, t_len)?;
    let (mut a, mut p_mat) = spec.initial_state(m)?;

    if let Some(steps) = &mut aux_steps {
        steps.reserve(t_len);
    }
    let mut log_lik = 0.0_f64;
    let mut n_obs_valid = 0usize;
    let mut predicted_states = Vec::with_capacity(t_len);
    let mut predicted_covs = Vec::with_capacity(t_len);
    let mut filtered_states = Vec::with_capacity(t_len);
    let mut filtered_covs = Vec::<Mat<f64>>::with_capacity(t_len);
    let mut innovations = Vec::with_capacity(t_len);
    let mut innovation_covs = Vec::<Mat<f64>>::with_capacity(t_len);
    let mut standardized_innovations = Vec::with_capacity(t_len);

    let eye_m = Mat::<f64>::identity(m, m);
    let mut noise = None;
    let mut v_obs = vec![0.; p];

    // For a constant system, a bitwise fixed point of the complete-data
    // covariance recursion also fixes the innovation factor and gains.
    let constant = [&spec.z, &spec.t, &spec.r, &spec.q, &spec.h]
        .into_iter()
        .all(|matrix| matches!(matrix, TimeMatrix::Constant { .. }))
        && matches!(spec.c, TimeVector::Constant { .. })
        && matches!(spec.d, TimeVector::Constant { .. });
    let mut fixed_gain = None;

    for t in 0..t_len {
        let z_t = spec.z.at(t);
        let t_mat = spec.t.at(t);
        let h_t = spec.h.at(t);
        let d_t = spec.d.at(t);
        let c_t = spec.c.at(t);

        predicted_states.push(a.clone());
        predicted_covs.push(p_mat.clone());

        let mut obs_idx = Vec::with_capacity(p);
        for i in 0..p {
            if !y_mat[(t, i)].is_nan() {
                obs_idx.push(i);
            }
        }
        let p_obs = obs_idx.len();
        if p_obs != p {
            fixed_gain = None;
        }
        let reuse = fixed_gain.is_some();
        let f_full = if reuse {
            innovation_covs[t - 1].clone()
        } else {
            let mut f = mat_add(quad_aba_t(z_t, p_mat.as_ref())?.as_ref(), h_t);
            symmetrize(&mut f);
            f
        };

        let mut v_full = vec![f64::NAN; p];
        let mut std_full = vec![f64::NAN; p];
        let (a_filt, p_filt) = if p_obs == 0 {
            if let Some(steps) = &mut aux_steps {
                steps.push(FilterStepAux {
                    obs_idx,
                    f_inv_v: Vec::new(),
                    f_inv_z: Mat::<f64>::zeros(0, m),
                    k_pred: Mat::<f64>::zeros(m, 0),
                    l_dk: t_mat.to_owned_mat(),
                });
            }
            (a.clone(), p_mat.clone())
        } else {
            // The complete observation block is already symmetric and in row order.
            let (z_sub, h_sub, f_sub);
            let (z_obs, h_obs, f_obs) = if p_obs == p {
                (z_t, h_t, f_full.as_ref())
            } else {
                z_sub = Mat::from_fn(p_obs, m, |r, c| z_t[(obs_idx[r], c)]);
                h_sub = Mat::from_fn(p_obs, p_obs, |r, c| h_t[(obs_idx[r], obs_idx[c])]);
                f_sub = Mat::from_fn(p_obs, p_obs, |r, c| f_full[(obs_idx[r], obs_idx[c])]);
                (z_sub.as_ref(), h_sub.as_ref(), f_sub.as_ref())
            };

            let v_obs = &mut v_obs[..p_obs];
            mat_vec_mul_into(z_obs, &a, v_obs)?;
            for (r, &row_i) in obs_idx.iter().enumerate() {
                v_obs[r] = y_mat[(t, row_i)] - v_obs[r] - d_t[row_i];
            }

            let (chol, cached_gain) = match fixed_gain.take() {
                Some((chol, gain)) => (chol, Some(gain)),
                None => (cholesky_with_jitter(f_obs)?, None),
            };
            let log_det = chol.log_det();
            let std_col = chol.solve_lower(col_ref_from_slice(v_obs))?;
            let quad: f64 = (0..p_obs).map(|i| std_col[i] * std_col[i]).sum();
            log_lik -= (p_obs as f64) * HALF_LN_2PI + 0.5 * (log_det + quad);
            n_obs_valid += p_obs;

            // K_filt = P_t (F_obs^{-1} Z_obs)^T
            let (k_filt, f_inv_z) = if let Some(gain) = cached_gain {
                (gain, None)
            } else {
                let f_inv_z = chol.solve_mat(z_obs)?;
                (mat_mul_t(p_mat.as_ref(), f_inv_z.as_ref())?, Some(f_inv_z))
            };
            let mut a_filt = mat_vec_mul(k_filt.as_ref(), v_obs)?;
            for (delta, &ai) in a_filt.iter_mut().zip(&a) {
                *delta += ai;
            }

            // Joseph-stabilized filtered covariance:
            // P_{t|t} = (I - K_filt Z_obs) P_t (I - K_filt Z_obs)^T + K_filt H_obs K_filt^T
            let p_filt = if reuse {
                filtered_covs[t - 1].clone()
            } else {
                let ikz = mat_sub(eye_m.as_ref(), mat_mul(k_filt.as_ref(), z_obs)?.as_ref());
                let mut p_filt = mat_add(
                    quad_aba_t(ikz.as_ref(), p_mat.as_ref())?.as_ref(),
                    quad_aba_t(k_filt.as_ref(), h_obs)?.as_ref(),
                );
                symmetrize(&mut p_filt);
                p_filt
            };

            for (r, &row_i) in obs_idx.iter().enumerate() {
                v_full[row_i] = v_obs[r];
                std_full[row_i] = std_col[r];
            }

            if let Some(steps) = &mut aux_steps {
                let f_inv_v = chol.solve(col_ref_from_slice(v_obs))?.into_vec();
                let (f_inv_z, k_pred, l_dk) = if let Some(f_inv_z) = f_inv_z {
                    let k_pred = mat_mul(t_mat, k_filt.as_ref())?;
                    let l_dk = mat_sub(t_mat, mat_mul(k_pred.as_ref(), z_obs)?.as_ref());
                    (f_inv_z, k_pred, l_dk)
                } else {
                    let prev = &steps[t - 1];
                    (prev.f_inv_z.clone(), prev.k_pred.clone(), prev.l_dk.clone())
                };
                steps.push(FilterStepAux {
                    obs_idx,
                    f_inv_v,
                    f_inv_z,
                    k_pred,
                    l_dk,
                });
            }
            if constant && p_obs == p {
                fixed_gain = Some((chol, k_filt));
            }
            (a_filt, p_filt)
        };

        innovation_covs.push(f_full);
        innovations.push(v_full);
        standardized_innovations.push(std_full);

        // Predict next state: a_{t+1} = T_t a_{t|t} + c_t, P_{t+1} = T_t P_{t|t} T_t^T + R_t Q_t R_t^T
        mat_vec_mul_into(t_mat, &a_filt, &mut a)?;
        for (slot, &ci) in a.iter_mut().zip(c_t.iter()) {
            *slot += ci;
        }
        if !reuse {
            let next = spec.predict_cov(t, p_filt.as_ref(), &mut noise)?;
            if fixed_gain.is_some()
                && !(0..m)
                    .all(|j| (0..m).all(|i| next[(i, j)].to_bits() == p_mat[(i, j)].to_bits()))
            {
                fixed_gain = None;
            }
            p_mat = next;
        }
        filtered_states.push(a_filt);
        filtered_covs.push(p_filt);
    }

    Ok(KalmanFilterResult {
        log_likelihood: log_lik,
        n_obs_valid,
        predicted_states,
        predicted_covs,
        filtered_states,
        filtered_covs,
        next_state: a,
        next_cov: p_mat,
        innovations,
        innovation_covs,
        standardized_innovations,
    })
}

/// Run the exact linear Gaussian Kalman filter with prediction-error log-likelihood and
/// native missing-observation (`NaN`) handling.
///
/// `y_mat` has shape `T x p` (time steps in rows, observation variables in columns).
///
/// # Errors
///
/// Returns [`SoError`] if `y_mat` is empty or contains `±Inf`, if `spec` dimensions mismatch,
/// or if an innovation covariance is singular/indefinite.
pub fn kalman_filter(
    y_mat: MatRef<'_, f64>,
    spec: &StateSpaceSpec,
) -> SoResult<KalmanFilterResult> {
    kalman_filter_internal(y_mat, spec, None)
}

/// Run the exact Durbin–Koopman backward disturbance & state smoother, returning smoothed
/// states $\hat{\alpha}_{t|T}$, covariances $V_{t|T}$, disturbances, and exact lag-one
/// cross-covariances $\operatorname{Cov}(\alpha_t, \alpha_{t-1} \mid Y)$.
///
/// # Errors
///
/// Propagates validation and factorization errors from [`kalman_filter`].
pub fn kalman_smoother(
    y_mat: MatRef<'_, f64>,
    spec: &StateSpaceSpec,
) -> SoResult<KalmanSmootherResult> {
    let t_len = y_mat.nrows();
    let mut aux_steps = Vec::new();
    let filter = kalman_filter_internal(y_mat, spec, Some(&mut aux_steps))?;
    let p = y_mat.ncols();
    let (_, m) = spec.z.shape_at(0)?;
    let (_, r_dim) = spec.r.shape_at(0)?;

    let mut smoothed_states = vec![vec![0.0_f64; m]; t_len];
    let mut smoothed_covs = Vec::with_capacity(t_len);
    let mut smoothed_state_dist = vec![vec![0.0_f64; r_dim]; t_len];
    let mut smoothed_obs_dist = vec![vec![f64::NAN; p]; t_len];
    let mut lag_one_covs = Vec::with_capacity(t_len.saturating_sub(1));
    let eye_m = Mat::<f64>::identity(m, m);

    let mut r_vec = vec![0.0_f64; m];
    let mut r_prev = vec![0.; m];
    let mut rt_r = vec![0.; r_dim];
    let mut u_obs = vec![0.; p];
    let mut e_obs = vec![0.; p];
    let mut zt_fv = vec![0.; m];
    let mut n_mat = Mat::<f64>::zeros(m, m);

    for t in (0..t_len).rev() {
        let z_t = spec.z.at(t);
        let r_t = spec.r.at(t);
        let q_t = spec.q.at(t);
        let h_t = spec.h.at(t);
        let aux = &aux_steps[t];

        // Smoothed state disturbance eta_{t|T} = Q_t R_t^T r_t
        mat_vec_mul_into(r_t.transpose(), &r_vec, &mut rt_r)?;
        mat_vec_mul_into(q_t, &rt_r, &mut smoothed_state_dist[t])?;

        // Prediction terms are also the complete update for missing observations.
        let lt = aux.l_dk.as_ref().transpose();
        mat_vec_mul_into(lt, &r_vec, &mut r_prev)?;
        let mut n_prev = mat_mul(mat_mul(lt, n_mat.as_ref())?.as_ref(), aux.l_dk.as_ref())?;
        if !aux.obs_idx.is_empty() {
            let p_obs = aux.obs_idx.len();
            let (z_sub, h_sub);
            let (z_obs, h_obs) = if p_obs == p {
                (z_t, h_t)
            } else {
                z_sub = Mat::from_fn(p_obs, m, |r, c| z_t[(aux.obs_idx[r], c)]);
                h_sub = Mat::from_fn(p_obs, p_obs, |r, c| h_t[(aux.obs_idx[r], aux.obs_idx[c])]);
                (z_sub.as_ref(), h_sub.as_ref())
            };

            // Smoothed observation disturbance: e_obs = H_obs (F_obs^{-1} v_obs - K_pred^T r_t)
            let u_obs = &mut u_obs[..p_obs];
            let e_obs = &mut e_obs[..p_obs];
            mat_vec_mul_into(aux.k_pred.as_ref().transpose(), &r_vec, u_obs)?;
            for (kr, &fv) in u_obs.iter_mut().zip(&aux.f_inv_v) {
                *kr = fv - *kr;
            }
            mat_vec_mul_into(h_obs, u_obs, e_obs)?;
            for (r, &row_i) in aux.obs_idx.iter().enumerate() {
                smoothed_obs_dist[t][row_i] = e_obs[r];
            }

            // r_{t-1} = Z_obs^T F_obs^{-1} v_obs + L_t^T r_t
            mat_vec_mul_into(z_obs.transpose(), &aux.f_inv_v, &mut zt_fv)?;
            for (ri, &zi) in r_prev.iter_mut().zip(&zt_fv) {
                *ri += zi;
            }

            // N_{t-1} = Z_obs^T F_obs^{-1} Z_obs + L_t^T N_t L_t
            let zt_finv_z = mat_mul(z_obs.transpose(), aux.f_inv_z.as_ref())?;
            for j in 0..m {
                for i in 0..m {
                    n_prev[(i, j)] += zt_finv_z[(i, j)];
                }
            }
        }
        symmetrize(&mut n_prev);

        // Smoothed state alpha_{t|T} = a_t + P_t r_{t-1}
        let p_t = &filter.predicted_covs[t];
        mat_vec_mul_into(p_t.as_ref(), &r_prev, &mut smoothed_states[t])?;
        for (pi, &ai) in smoothed_states[t]
            .iter_mut()
            .zip(&filter.predicted_states[t])
        {
            *pi += ai;
        }

        // Reuse P_t N_{t-1} for both covariance outputs during the backward pass.
        let pn = mat_mul(p_t.as_ref(), n_prev.as_ref())?;
        let mut pnp = mat_mul_t(pn.as_ref(), p_t.as_ref())?;
        symmetrize(&mut pnp);
        let mut v_t = mat_sub(p_t.as_ref(), pnp.as_ref());
        symmetrize(&mut v_t);
        smoothed_covs.push(v_t);

        // Cov(alpha_t, alpha_{t-1} | Y) = (I - P_t N_{t-1}) L_{t-1} P_{t-1}
        if t > 0 {
            let p_prev = filter.predicted_covs[t - 1].as_ref();
            let i_minus_pn = mat_sub(eye_m.as_ref(), pn.as_ref());
            let lp = mat_mul(aux_steps[t - 1].l_dk.as_ref(), p_prev)?;
            lag_one_covs.push(mat_mul(i_minus_pn.as_ref(), lp.as_ref())?);
        }

        std::mem::swap(&mut r_vec, &mut r_prev);
        n_mat = n_prev;
    }
    smoothed_covs.reverse();
    lag_one_covs.reverse();

    Ok(KalmanSmootherResult {
        filter,
        smoothed_states,
        smoothed_covs,
        smoothed_state_disturbances: smoothed_state_dist,
        smoothed_obs_disturbances: smoothed_obs_dist,
        lag_one_covs,
    })
}

/// Durbin & Koopman (2002) exact simulation smoother drawing a joint posterior state
/// trajectory $\tilde{\alpha}_{0:T-1} \sim p(\alpha_{0:T-1} \mid Y_{0:T-1})$.
///
/// Works deterministically via [`SoRng`] and preserves exact missing-value (`NaN`) masks.
///
/// # Errors
///
/// Propagates validation and Kalman smoother errors.
pub fn simulation_smoother(
    y_mat: MatRef<'_, f64>,
    spec: &StateSpaceSpec,
    rng: &mut SoRng,
) -> SoResult<Vec<Vec<f64>>> {
    validate_obs_matrix_allow_nan(y_mat)?;
    let t_len = y_mat.nrows();
    let p = y_mat.ncols();
    let (m, r_dim) = spec.validate(p, t_len)?;
    let (a0, p0) = spec.initial_state(m)?;

    // Step 1: Simulate unconditional synthetic trajectory (alpha^+, y^+) from the model.
    let l_p0 = psd_sampling_factor(p0.as_ref())?;
    let z0: Vec<f64> = (0..m).map(|_| rng.standard_normal()).collect();
    let l0_z0 = mat_vec_mul(l_p0.as_ref(), &z0)?;
    let mut alpha_cur: Vec<f64> = a0
        .iter()
        .zip(l0_z0.iter())
        .map(|(&ai, &li)| ai + li)
        .collect();

    let mut alpha_plus = Vec::with_capacity(t_len);
    let mut y_star = Mat::<f64>::zeros(t_len, p);

    for t in 0..t_len {
        let z_t = spec.z.at(t);
        let t_mat = spec.t.at(t);
        let r_t = spec.r.at(t);
        let q_t = spec.q.at(t);
        let h_t = spec.h.at(t);
        let d_t = spec.d.at(t);
        let c_t = spec.c.at(t);

        let l_h = psd_sampling_factor(h_t)?;
        let eps_std: Vec<f64> = (0..p).map(|_| rng.standard_normal()).collect();
        let eps = mat_vec_mul(l_h.as_ref(), &eps_std)?;
        let za = mat_vec_mul(z_t, &alpha_cur)?;

        for i in 0..p {
            let y_obs = y_mat[(t, i)];
            if y_obs.is_nan() {
                y_star[(t, i)] = f64::NAN;
            } else {
                let y_plus = za[i] + d_t[i] + eps[i];
                y_star[(t, i)] = y_obs - y_plus;
            }
        }
        alpha_plus.push(alpha_cur.clone());

        let l_q = psd_sampling_factor(q_t)?;
        let eta_std: Vec<f64> = (0..r_dim).map(|_| rng.standard_normal()).collect();
        let eta = mat_vec_mul(l_q.as_ref(), &eta_std)?;
        let t_alpha = mat_vec_mul(t_mat, &alpha_cur)?;
        let r_eta = mat_vec_mul(r_t, &eta)?;
        alpha_cur = (0..m).map(|i| t_alpha[i] + c_t[i] + r_eta[i]).collect();
    }

    // Step 2: Smooth y* = y - y^+ under zero intercepts & zero prior mean (same covariance P_0).
    let zero_spec = StateSpaceSpec {
        z: spec.z.clone(),
        t: spec.t.clone(),
        r: spec.r.clone(),
        q: spec.q.clone(),
        h: spec.h.clone(),
        d: TimeVector::constant(vec![0.0; p]),
        c: TimeVector::constant(vec![0.0; m]),
        init: StateInit::Known {
            mean: vec![0.0; m],
            cov: p0,
        },
    };
    let smooth_star = kalman_smoother(y_star.as_ref(), &zero_spec)?;

    // Step 3: Exact posterior sample alpha_tilde = alpha^+ + E[alpha | y - y^+].
    let mut draw = Vec::with_capacity(t_len);
    for (ap_row, as_row) in alpha_plus.iter().zip(smooth_star.smoothed_states.iter()) {
        let row: Vec<f64> = ap_row
            .iter()
            .zip(as_row.iter())
            .map(|(&ap, &as_hat)| ap + as_hat)
            .collect();
        draw.push(row);
    }
    Ok(draw)
}

// ============================================================================
// Unobserved Components (Structural Time-Series) Model
// ============================================================================

/// Trend/level component structure for [`UnobservedComponentsModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UcLevel {
    /// Local level (random walk plus noise): $\mu_{t+1} = \mu_t + \eta_t$.
    LocalLevel,
    /// Local linear trend (stochastic level + stochastic slope).
    #[default]
    LocalLinearTrend,
    /// Random walk with deterministic constant drift (fixed slope, zero slope innovation).
    RandomWalkWithDrift,
}

/// Configuration for [`UnobservedComponentsModel::fit`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UcConfig {
    /// Level/trend structure.
    pub level: UcLevel,
    /// Optional dummy seasonal period $s \ge 2$.
    pub seasonal: Option<usize>,
    /// Include a Harvey damped stochastic AR(2) trigonometric cycle.
    pub cycle: bool,
    /// Maximum L-BFGS-B iterations (default `200`).
    pub max_iter: usize,
}

impl Default for UcConfig {
    fn default() -> Self {
        Self {
            level: UcLevel::LocalLinearTrend,
            seasonal: None,
            cycle: false,
            max_iter: 200,
        }
    }
}

/// Fitted structural time-series model returned by [`UnobservedComponentsModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UcFit {
    /// Smoothed level component $\hat{\mu}_{t|T}$.
    pub level: Vec<f64>,
    /// Smoothed trend slope $\hat{\beta}_{t|T}$ (if present).
    pub trend: Option<Vec<f64>>,
    /// Smoothed seasonal component $\hat{\gamma}_{t|T}$ (if configured).
    pub seasonal: Option<Vec<f64>>,
    /// Smoothed cyclical component $\hat{\psi}_{t|T}$ (if configured).
    pub cycle: Option<Vec<f64>>,
    /// Smoothed irregular disturbance $\hat{\varepsilon}_{t|T}$.
    pub irregular: Vec<f64>,
    /// Fitted observation variance $\hat{\sigma}_\varepsilon^2$.
    pub sigma2_irregular: f64,
    /// Fitted level innovation variance $\hat{\sigma}_\eta^2$.
    pub sigma2_level: f64,
    /// Fitted trend-slope innovation variance $\hat{\sigma}_\zeta^2$ (for `LocalLinearTrend`).
    pub sigma2_trend: Option<f64>,
    /// Fitted seasonal innovation variance $\hat{\sigma}_\omega^2$.
    pub sigma2_seasonal: Option<f64>,
    /// Fitted cycle innovation variance $\hat{\sigma}_\kappa^2$.
    pub sigma2_cycle: Option<f64>,
    /// Fitted cycle damping factor $\hat{\rho} \in (0, 1)$ and frequency $\hat{\lambda} \in (0, \pi)$.
    pub cycle_params: Option<(f64, f64)>,
    /// Exact Kalman log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Underlying fitted state-space specification.
    pub spec: StateSpaceSpec,
    /// Forward Kalman filter pass for forecasting.
    pub filter: KalmanFilterResult,
}

impl UcFit {
    /// Forecast future observations and forecast variances for `steps` horizons.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`KalmanFilterResult::forecast`].
    pub fn forecast(&self, steps: usize) -> SoResult<StateSpaceForecast> {
        self.filter.forecast(&self.spec, steps)
    }
}

/// Unobserved Components (Harvey structural time-series) model fitted by exact Kalman MLE.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnobservedComponentsModel;

impl UnobservedComponentsModel {
    /// Build state-space specification for `UcConfig` given unconstrained optimization vector `theta`
    /// and scale-relative approximate diffuse prior variance `diffuse_kappa`.
    fn build_spec(config: &UcConfig, theta: &[f64], diffuse_kappa: f64) -> StateSpaceSpec {
        let has_slope = matches!(
            config.level,
            UcLevel::LocalLinearTrend | UcLevel::RandomWalkWithDrift
        );
        let has_trend_shock = config.level == UcLevel::LocalLinearTrend;
        let seas_dim = config.seasonal.map_or(0, |s| s - 1);
        let cycle_dim = if config.cycle { 2 } else { 0 };
        let m = 1 + usize::from(has_slope) + seas_dim + cycle_dim;

        let mut idx = 0usize;
        let s2_irr = theta[idx].exp();
        idx += 1;
        let s2_lvl = theta[idx].exp();
        idx += 1;
        let s2_trd = if has_trend_shock {
            let v = theta[idx].exp();
            idx += 1;
            v
        } else {
            0.0
        };
        let s2_seas = if seas_dim > 0 {
            let v = theta[idx].exp();
            idx += 1;
            v
        } else {
            0.0
        };
        let (s2_cyc, rho, freq) = if config.cycle {
            let v = theta[idx].exp();
            let r = 0.05 + 0.93 * so_special::expit(theta[idx + 1]);
            let f = 0.05 + (PI - 0.1) * so_special::expit(theta[idx + 2]);
            (v, r, f)
        } else {
            (0.0, 0.0, 0.0)
        };

        let mut z = Mat::<f64>::zeros(1, m);
        let mut t_mat = Mat::<f64>::zeros(m, m);
        let mut q_diag = Vec::new();
        let mut r_cols = Vec::new();

        // Level state at index 0
        z[(0, 0)] = 1.0;
        t_mat[(0, 0)] = 1.0;
        r_cols.push(0usize);
        q_diag.push(s2_lvl);

        let mut offset = 1usize;
        if has_slope {
            t_mat[(0, 1)] = 1.0;
            t_mat[(1, 1)] = 1.0;
            if has_trend_shock {
                r_cols.push(1usize);
                q_diag.push(s2_trd);
            }
            offset += 1;
        }

        if seas_dim > 0 {
            z[(0, offset)] = 1.0;
            for j in 0..seas_dim {
                t_mat[(offset, offset + j)] = -1.0;
            }
            for j in 1..seas_dim {
                t_mat[(offset + j, offset + j - 1)] = 1.0;
            }
            r_cols.push(offset);
            q_diag.push(s2_seas);
            offset += seas_dim;
        }

        if config.cycle {
            z[(0, offset)] = 1.0;
            let (s_f, c_f) = freq.sin_cos();
            t_mat[(offset, offset)] = rho * c_f;
            t_mat[(offset, offset + 1)] = rho * s_f;
            t_mat[(offset + 1, offset)] = -rho * s_f;
            t_mat[(offset + 1, offset + 1)] = rho * c_f;
            r_cols.push(offset);
            q_diag.push(s2_cyc);
            r_cols.push(offset + 1);
            q_diag.push(s2_cyc);
        }

        let r_dim = r_cols.len();
        let mut r_mat = Mat::<f64>::zeros(m, r_dim);
        let mut q_mat = Mat::<f64>::zeros(r_dim, r_dim);
        for (col, (&state_i, &qv)) in r_cols.iter().zip(q_diag.iter()).enumerate() {
            r_mat[(state_i, col)] = 1.0;
            q_mat[(col, col)] = qv;
        }
        let mut h_mat = Mat::<f64>::zeros(1, 1);
        h_mat[(0, 0)] = s2_irr;

        let init = if config.cycle {
            // Mixed initialization: approximate diffuse prior for non-stationary level /
            // trend / seasonal blocks, and exact stationary variance sigma_kappa^2 / (1 - rho^2)
            // for the stationary Harvey trigonometric cycle block (psi_0, psi_0*).
            let mut p0 = Mat::<f64>::zeros(m, m);
            let non_cyc = m - 2;
            for i in 0..non_cyc {
                p0[(i, i)] = diffuse_kappa;
            }
            let cyc_var = s2_cyc / (1.0 - rho * rho).max(1e-6);
            p0[(non_cyc, non_cyc)] = cyc_var;
            p0[(non_cyc + 1, non_cyc + 1)] = cyc_var;
            StateInit::Known {
                mean: vec![0.0; m],
                cov: p0,
            }
        } else {
            StateInit::Diffuse {
                kappa: diffuse_kappa,
            }
        };

        StateSpaceSpec::time_invariant(z, t_mat, r_mat, q_mat, h_mat, init)
    }

    /// Fit an Unobserved Components structural model via exact Kalman MLE (`minimize_lbfgs_b`).
    ///
    /// Missing observations in `y` may be encoded as `f64::NAN` and are handled natively.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `y` has fewer than 6 valid observations, contains `±Inf`,
    /// or `seasonal` is `Some(s)` with `s < 2`.
    pub fn fit(y: &[f64], config: &UcConfig) -> SoResult<UcFit> {
        if let Some(s) = config.seasonal
            && s < 2
        {
            return Err(SoError::InvalidInput(format!(
                "UcConfig::seasonal period must be >= 2, got {s}"
            )));
        }
        let valid: Vec<f64> = y.iter().copied().filter(|v| !v.is_nan()).collect();
        if valid.iter().any(|v| v.is_infinite()) {
            return Err(SoError::NonFiniteInput {
                name: "y".to_owned(),
                index: 0,
            });
        }
        if valid.len() < 6 {
            return Err(SoError::InsufficientObservations {
                context: "UnobservedComponentsModel::fit".to_owned(),
                required: 6,
                actual: valid.len(),
            });
        }

        let raw_sd = variance_slice(&valid, 1).sqrt();
        let raw_max_abs = valid.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let scale_y = if raw_sd.is_finite() && raw_sd > 0.0 {
            exact_pow2_scale(raw_sd)
        } else if raw_max_abs.is_finite() && raw_max_abs > 0.0 {
            exact_pow2_scale(raw_max_abs)
        } else {
            1.0
        };
        let scale_y2 = scale_y * scale_y;
        let inv_scale_y = 1.0 / scale_y;

        let valid_scaled: Vec<f64> = valid.iter().map(|&v| v * inv_scale_y).collect();
        let var_y = variance_slice(&valid_scaled, 1).max(1e-6);
        let log_var_y = var_y.ln();
        let diffuse_kappa = 1e6 * var_y;
        let var_bound = (Some(log_var_y - 25.0), Some(log_var_y + 20.0));
        let log_v = (0.3 * var_y).ln();
        let mut x0 = vec![log_v, log_v];
        let mut bounds_vec = vec![var_bound; 2];

        if config.level == UcLevel::LocalLinearTrend {
            x0.push((0.05 * var_y).ln());
            bounds_vec.push(var_bound);
        }
        if config.seasonal.is_some() {
            x0.push((0.05 * var_y).ln());
            bounds_vec.push(var_bound);
        }
        if config.cycle {
            x0.push((0.1 * var_y).ln());
            x0.push(1.0); // rho ~ 0.73
            x0.push(-1.0); // freq ~ 0.85
            bounds_vec.push(var_bound);
            bounds_vec.push((Some(-6.0), Some(6.0)));
            bounds_vec.push((Some(-6.0), Some(6.0)));
        }

        let y_mat = Mat::from_fn(y.len(), 1, |i, _| {
            if y[i].is_nan() {
                f64::NAN
            } else {
                y[i] * inv_scale_y
            }
        });

        struct UcObj<'a> {
            y_mat: MatRef<'a, f64>,
            config: &'a UcConfig,
            diffuse_kappa: f64,
        }
        impl ScalarObjective for UcObj<'_> {
            fn value(&self, x: &[f64]) -> SoResult<f64> {
                let spec =
                    UnobservedComponentsModel::build_spec(self.config, x, self.diffuse_kappa);
                match kalman_filter(self.y_mat, &spec) {
                    Ok(res) if res.log_likelihood.is_finite() => Ok(-res.log_likelihood),
                    _ => Ok(1e30),
                }
            }
        }

        let obj = UcObj {
            y_mat: y_mat.as_ref(),
            config,
            diffuse_kappa,
        };
        let fd = FiniteDiffObjective::new(&obj);
        let bounds = Bounds::new(bounds_vec)?;
        let opt_cfg = LbfgsConfig {
            optim: OptimConfig {
                max_iter: config.max_iter.max(10),
                grad_tol: 1e-6,
                f_tol: 1e-10,
                x_tol: 1e-10,
            },
            ..LbfgsConfig::default()
        };
        let opt = minimize_lbfgs_b(&fd, &x0, &bounds, &opt_cfg)?;
        let mut theta = opt.x;

        if config.cycle {
            let mut x0_alt = x0.clone();
            let last_idx = x0_alt.len() - 1;
            x0_alt[last_idx] = -2.0; // lower frequency start (~0.41 rad)
            if let Ok(opt_alt) = minimize_lbfgs_b(&fd, &x0_alt, &bounds, &opt_cfg)
                && opt_alt.value.is_finite()
                && opt_alt.value < opt.value
            {
                theta = opt_alt.x;
            }
        }

        let mut spec = Self::build_spec(config, &theta, diffuse_kappa);
        let smooth = kalman_smoother(y_mat.as_ref(), &spec)?;
        let t_len = y.len();

        let has_slope = matches!(
            config.level,
            UcLevel::LocalLinearTrend | UcLevel::RandomWalkWithDrift
        );
        let seas_dim = config.seasonal.map_or(0, |s| s - 1);

        let level: Vec<f64> = (0..t_len)
            .map(|t| smooth.smoothed_states[t][0] * scale_y)
            .collect();
        let mut offset = 1usize;
        let trend = if has_slope {
            let v: Vec<f64> = (0..t_len)
                .map(|t| smooth.smoothed_states[t][1] * scale_y)
                .collect();
            offset += 1;
            Some(v)
        } else {
            None
        };
        let seasonal = if seas_dim > 0 {
            let s_idx = offset;
            offset += seas_dim;
            Some(
                (0..t_len)
                    .map(|t| smooth.smoothed_states[t][s_idx] * scale_y)
                    .collect(),
            )
        } else {
            None
        };
        let cycle = if config.cycle {
            let c_idx = offset;
            Some(
                (0..t_len)
                    .map(|t| smooth.smoothed_states[t][c_idx] * scale_y)
                    .collect(),
            )
        } else {
            None
        };
        let irregular: Vec<f64> = (0..t_len)
            .map(|t| smooth.smoothed_obs_disturbances[t][0] * scale_y)
            .collect();

        let mut p_idx = 0usize;
        let sigma2_irregular = theta[p_idx].exp() * scale_y2;
        p_idx += 1;
        let sigma2_level = theta[p_idx].exp() * scale_y2;
        p_idx += 1;
        let sigma2_trend = if config.level == UcLevel::LocalLinearTrend {
            let v = theta[p_idx].exp() * scale_y2;
            p_idx += 1;
            Some(v)
        } else {
            None
        };
        let sigma2_seasonal = if seas_dim > 0 {
            let v = theta[p_idx].exp() * scale_y2;
            p_idx += 1;
            Some(v)
        } else {
            None
        };
        let (sigma2_cycle, cycle_params) = if config.cycle {
            let v = theta[p_idx].exp() * scale_y2;
            let rho = 0.05 + 0.93 * so_special::expit(theta[p_idx + 1]);
            let freq = 0.05 + (PI - 0.1) * so_special::expit(theta[p_idx + 2]);
            (Some(v), Some((rho, freq)))
        } else {
            (None, None)
        };

        // Unscale state-space spec and forward Kalman filter back to original y units.
        let scale_mat = |m: &mut Mat<f64>, factor: f64| {
            for j in 0..m.ncols() {
                for i in 0..m.nrows() {
                    m[(i, j)] *= factor;
                }
            }
        };
        if let TimeMatrix::Constant { ref mut mat } = spec.q {
            scale_mat(mat, scale_y2);
        }
        if let TimeMatrix::Constant { ref mut mat } = spec.h {
            scale_mat(mat, scale_y2);
        }
        match &mut spec.init {
            StateInit::Diffuse { kappa } => *kappa *= scale_y2,
            StateInit::Known { mean, cov } => {
                for v in mean.iter_mut() {
                    *v *= scale_y;
                }
                scale_mat(cov, scale_y2);
            }
            StateInit::Stationary => {}
        }

        let ll = smooth.filter.log_likelihood - (smooth.filter.n_obs_valid as f64) * scale_y.ln();
        let mut filter = smooth.filter;
        filter.log_likelihood = ll;
        for st in &mut filter.predicted_states {
            for v in st.iter_mut() {
                *v *= scale_y;
            }
        }
        for st in &mut filter.filtered_states {
            for v in st.iter_mut() {
                *v *= scale_y;
            }
        }
        for v in &mut filter.next_state {
            *v *= scale_y;
        }
        for inn in &mut filter.innovations {
            for v in inn.iter_mut() {
                if !v.is_nan() {
                    *v *= scale_y;
                }
            }
        }
        for cov in &mut filter.predicted_covs {
            scale_mat(cov, scale_y2);
        }
        for cov in &mut filter.filtered_covs {
            scale_mat(cov, scale_y2);
        }
        scale_mat(&mut filter.next_cov, scale_y2);
        for cov in &mut filter.innovation_covs {
            scale_mat(cov, scale_y2);
        }

        let (aic, _, bic) = info_criteria(ll, theta.len(), filter.n_obs_valid);

        Ok(UcFit {
            level,
            trend,
            seasonal,
            cycle,
            irregular,
            sigma2_irregular,
            sigma2_level,
            sigma2_trend,
            sigma2_seasonal,
            sigma2_cycle,
            cycle_params,
            log_likelihood: ll,
            aic,
            bic,
            spec,
            filter,
        })
    }
}

// ============================================================================
// Dynamic Factor Model (EM + Exact Kalman Smoother)
// ============================================================================

/// Configuration for [`DynamicFactorModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DfmConfig {
    /// Number of latent dynamic factors $k \ge 1$.
    pub n_factors: usize,
    /// Autoregressive order $p \ge 1$ of the latent factor vector VAR($p$).
    pub factor_order: usize,
    /// Maximum EM iterations (default `100`).
    pub max_iter: usize,
    /// Relative log-likelihood convergence tolerance (default `1e-6`).
    pub tol: f64,
}

impl Default for DfmConfig {
    fn default() -> Self {
        Self {
            n_factors: 1,
            factor_order: 1,
            max_iter: 100,
            tol: 1e-6,
        }
    }
}

/// Fitted Dynamic Factor Model returned by [`DynamicFactorModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DfmFit {
    /// Factor loading matrix $\Lambda \in \mathbb{R}^{N \times k}$.
    #[serde(with = "serde_mat")]
    pub loadings: Mat<f64>,
    /// Factor VAR($p$) transition matrices $\Phi_1, \dots, \Phi_p \in \mathbb{R}^{k \times k}$.
    #[serde(with = "serde_vec_mat")]
    pub factor_ar: Vec<Mat<f64>>,
    /// Factor innovation covariance $Q \in \mathbb{R}^{k \times k}$.
    #[serde(with = "serde_mat")]
    pub factor_cov: Mat<f64>,
    /// Idiosyncratic diagonal observation variances $\psi_1, \dots, \psi_N$.
    pub obs_noise_var: Vec<f64>,
    /// Column means subtracted prior to factor extraction.
    pub means: Vec<f64>,
    /// Smoothed latent factor trajectories $\hat{f}_{t|T}$ ($T \times k$).
    #[serde(with = "serde_mat")]
    pub smoothed_factors: Mat<f64>,
    /// Final exact Kalman log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Number of EM iterations executed.
    pub iterations: usize,
    /// Whether the EM log-likelihood converged within `tol`.
    pub converged: bool,
    /// Fitted companion state-space specification.
    pub spec: StateSpaceSpec,
    /// Final forward Kalman filter output.
    pub filter: KalmanFilterResult,
}

/// Dynamic Factor Model ($y_t = \mu + \Lambda f_t + e_t$, $f_t = \sum_{j=1}^p \Phi_j f_{t-j} + u_t$)
/// estimated via PCA initialization followed by exact EM with the Durbin–Koopman Kalman smoother.
#[derive(Debug, Clone, Copy, Default)]
pub struct DynamicFactorModel;

impl DynamicFactorModel {
    fn assemble_spec(
        loadings: MatRef<'_, f64>,
        factor_ar: &[Mat<f64>],
        factor_cov: MatRef<'_, f64>,
        obs_noise_var: &[f64],
    ) -> SoResult<StateSpaceSpec> {
        let n_obs = loadings.nrows();
        let k = loadings.ncols();
        let p = factor_ar.len();
        let m = k * p;

        let mut z = Mat::<f64>::zeros(n_obs, m);
        for i in 0..n_obs {
            for j in 0..k {
                z[(i, j)] = loadings[(i, j)];
            }
        }

        let mut t_mat = Mat::<f64>::zeros(m, m);
        for (lag, phi) in factor_ar.iter().enumerate() {
            for r in 0..k {
                for c in 0..k {
                    t_mat[(r, lag * k + c)] = phi[(r, c)];
                }
            }
        }
        for lag in 1..p {
            for r in 0..k {
                t_mat[(lag * k + r, (lag - 1) * k + r)] = 1.0;
            }
        }

        let mut r_mat = Mat::<f64>::zeros(m, k);
        for r in 0..k {
            r_mat[(r, r)] = 1.0;
        }

        let mut h_mat = Mat::<f64>::zeros(n_obs, n_obs);
        for (i, &v) in obs_noise_var.iter().enumerate() {
            h_mat[(i, i)] = v.max(1e-6);
        }

        let init = {
            let rqr = quad_aba_t(r_mat.as_ref(), factor_cov)?;
            match solve_discrete_lyapunov(t_mat.as_ref(), rqr.as_ref()) {
                Ok(p0) => StateInit::Known {
                    mean: vec![0.0; m],
                    cov: p0,
                },
                Err(_) => StateInit::Diffuse { kappa: 10.0 },
            }
        };

        Ok(StateSpaceSpec::time_invariant(
            z,
            t_mat,
            r_mat,
            factor_cov.to_owned_mat(),
            h_mat,
            init,
        ))
    }

    /// Fit a Dynamic Factor Model to panel/multivariate matrix `y_mat` (`T x N`, allowing `NaN` missingness).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, non-finite (`±Inf`) values, or too few observations.
    pub fn fit(y_mat: MatRef<'_, f64>, config: &DfmConfig) -> SoResult<DfmFit> {
        validate_obs_matrix_allow_nan(y_mat)?;
        let t_len = y_mat.nrows();
        let n_series = y_mat.ncols();
        let k = config.n_factors;
        let p = config.factor_order;
        if k == 0 || k > n_series {
            return Err(SoError::InvalidInput(format!(
                "DfmConfig::n_factors must lie in 1..={n_series}, got {k}"
            )));
        }
        if p == 0 {
            return Err(SoError::InvalidInput(
                "DfmConfig::factor_order must be >= 1".to_owned(),
            ));
        }
        validate_positive("DfmConfig::tol", config.tol)?;
        if t_len <= k * p + 4 {
            return Err(SoError::InsufficientObservations {
                context: "DynamicFactorModel::fit".to_owned(),
                required: k * p + 5,
                actual: t_len,
            });
        }

        // Compute per-column means and exact power-of-two column scales on non-missing entries.
        let mut means = vec![0.0_f64; n_series];
        let mut col_scales = vec![1.0_f64; n_series];
        let mut col_valid_counts = vec![0usize; n_series];
        for j in 0..n_series {
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for i in 0..t_len {
                let v = y_mat[(i, j)];
                if !v.is_nan() {
                    sum += v;
                    cnt += 1;
                }
            }
            if cnt < 2 {
                return Err(SoError::InsufficientObservations {
                    context: format!("DynamicFactorModel column {j}"),
                    required: 2,
                    actual: cnt,
                });
            }
            let mj = sum / (cnt as f64);
            means[j] = mj;
            col_valid_counts[j] = cnt;

            let mut ss = 0.0_f64;
            let mut max_abs = 0.0_f64;
            for i in 0..t_len {
                let v = y_mat[(i, j)];
                if !v.is_nan() {
                    let d = v - mj;
                    ss += d * d;
                    max_abs = max_abs.max(d.abs());
                }
            }
            let sd_j = (ss / ((cnt - 1) as f64)).sqrt();
            col_scales[j] = if sd_j.is_finite() && sd_j > 0.0 {
                exact_pow2_scale(sd_j)
            } else if max_abs.is_finite() && max_abs > 0.0 {
                exact_pow2_scale(max_abs)
            } else {
                1.0
            };
        }

        let y_centered = Mat::from_fn(t_len, n_series, |i, j| {
            let v = y_mat[(i, j)];
            if v.is_nan() {
                f64::NAN
            } else {
                (v - means[j]) / col_scales[j]
            }
        });
        let y_imputed = Mat::from_fn(t_len, n_series, |i, j| {
            let v = y_centered[(i, j)];
            if v.is_nan() { 0.0 } else { v }
        });

        // PCA initialization via thin SVD of centered Y_imputed.
        let svd = SvdSolver::factor_thin(y_imputed.as_ref())?;
        let scale_f = (t_len as f64).sqrt();
        let f_init = Mat::from_fn(t_len, k, |t, c| svd.u()[(t, c)] * scale_f);
        let mut loadings = Mat::from_fn(n_series, k, |i, c| {
            svd.v()[(i, c)] * svd.singular_values()[c] / scale_f
        });
        let mut obs_noise_var = vec![0.0_f64; n_series];
        for (i, slot) in obs_noise_var.iter_mut().enumerate() {
            let mut rss = 0.0_f64;
            for t in 0..t_len {
                let mut pred = 0.0_f64;
                for c in 0..k {
                    pred += loadings[(i, c)] * f_init[(t, c)];
                }
                let e = y_imputed[(t, i)] - pred;
                rss += e * e;
            }
            *slot = (rss / (t_len as f64)).max(1e-4);
        }

        // Initialize VAR(p) on PCA factors via stabilized OLS.
        let mut factor_ar: Vec<Mat<f64>> = (0..p)
            .map(|lag| {
                let mut m = Mat::<f64>::zeros(k, k);
                if lag == 0 {
                    for c in 0..k {
                        m[(c, c)] = 0.5;
                    }
                }
                m
            })
            .collect();
        let mut factor_cov = Mat::<f64>::identity(k, k);
        let m_state = k * p;

        let mut prev_ll = f64::NEG_INFINITY;
        let mut converged = false;
        let mut iters = 0usize;

        for iter in 0..config.max_iter.max(1) {
            iters = iter + 1;
            let spec = Self::assemble_spec(
                loadings.as_ref(),
                &factor_ar,
                factor_cov.as_ref(),
                &obs_noise_var,
            )?;
            let smooth = kalman_smoother(y_centered.as_ref(), &spec)?;
            let ll = smooth.filter.log_likelihood;

            if iter > 0 && (ll - prev_ll).abs() <= config.tol * (1.0 + ll.abs()) {
                converged = true;
                break;
            }
            prev_ll = ll;

            // M-step 1: Update loadings row-by-row handling missing observations exactly.
            for i in 0..n_series {
                let mut s_ff = Mat::<f64>::zeros(k, k);
                let mut s_yf = vec![0.0_f64; k];
                let mut n_i = 0usize;
                for t in 0..t_len {
                    let yi = y_centered[(t, i)];
                    if yi.is_nan() {
                        continue;
                    }
                    n_i += 1;
                    let a_t = &smooth.smoothed_states[t];
                    let v_t = &smooth.smoothed_covs[t];
                    for r in 0..k {
                        s_yf[r] += yi * a_t[r];
                        for c in 0..k {
                            s_ff[(r, c)] += a_t[r] * a_t[c] + v_t[(r, c)];
                        }
                    }
                }
                if n_i == 0 {
                    continue;
                }
                let s_ff_inv = invert_symmetric_safe(s_ff.as_ref())?;
                let lam_i = mat_vec_mul(s_ff_inv.as_ref(), &s_yf)?;
                for c in 0..k {
                    loadings[(i, c)] = lam_i[c];
                }

                // Update idiosyncratic noise variance psi_i
                let mut rss_i = 0.0_f64;
                for t in 0..t_len {
                    let yi = y_centered[(t, i)];
                    if yi.is_nan() {
                        continue;
                    }
                    let a_t = &smooth.smoothed_states[t];
                    let v_t = &smooth.smoothed_covs[t];
                    let fit_i: f64 = lam_i.iter().zip(a_t.iter()).map(|(&l, &a)| l * a).sum();
                    let err = yi - fit_i;
                    let mut var_term = 0.0_f64;
                    for r in 0..k {
                        for c in 0..k {
                            var_term += lam_i[r] * v_t[(r, c)] * lam_i[c];
                        }
                    }
                    rss_i += err * err + var_term;
                }
                obs_noise_var[i] = (rss_i / (n_i as f64)).max(1e-5);
            }

            // M-step 2: Update factor VAR(p) transition Phi = S_{10} S_{00}^{-1} and Q.
            // State alpha_t = [f_t; f_{t-1}; ...; f_{t-p+1}], so f_t = alpha_t[0..k] and
            // lag vector x_{t-1} = alpha_{t-1}[0..m_state].
            let mut s10 = Mat::<f64>::zeros(k, m_state);
            let mut s00 = Mat::<f64>::zeros(m_state, m_state);
            let mut s11 = Mat::<f64>::zeros(k, k);
            let t_pairs = (t_len - 1) as f64;

            for t in 1..t_len {
                let a_cur = &smooth.smoothed_states[t];
                let a_prev = &smooth.smoothed_states[t - 1];
                let v_cur = &smooth.smoothed_covs[t];
                let v_prev = &smooth.smoothed_covs[t - 1];
                let v_lag = &smooth.lag_one_covs[t - 1];

                for r in 0..k {
                    for c in 0..k {
                        s11[(r, c)] += a_cur[r] * a_cur[c] + v_cur[(r, c)];
                    }
                    for c in 0..m_state {
                        s10[(r, c)] += a_cur[r] * a_prev[c] + v_lag[(r, c)];
                    }
                }
                for r in 0..m_state {
                    for c in 0..m_state {
                        s00[(r, c)] += a_prev[r] * a_prev[c] + v_prev[(r, c)];
                    }
                }
            }

            let s00_inv = invert_symmetric_safe(s00.as_ref())?;
            let phi_all = mat_mul(s10.as_ref(), s00_inv.as_ref())?;
            for (lag, phi_mat) in factor_ar.iter_mut().enumerate() {
                for r in 0..k {
                    for c in 0..k {
                        phi_mat[(r, c)] = phi_all[(r, lag * k + c)];
                    }
                }
            }

            let phi_s01 = mat_mul_t(phi_all.as_ref(), s10.as_ref())?;
            let mut q_new = Mat::from_fn(k, k, |r, c| (s11[(r, c)] - phi_s01[(r, c)]) / t_pairs);
            symmetrize(&mut q_new);
            // Project Q to strictly positive definite for numerical stability.
            if CholeskySolver::factor(q_new.as_ref()).is_err() {
                let eig = so_linalg::SymEigSolver::factor(q_new.as_ref())?;
                q_new = eig.nearest_psd(1e-5)?;
            }
            factor_cov = q_new;
        }

        let mut spec = Self::assemble_spec(
            loadings.as_ref(),
            &factor_ar,
            factor_cov.as_ref(),
            &obs_noise_var,
        )?;
        let smooth = kalman_smoother(y_centered.as_ref(), &spec)?;
        let smoothed_factors = Mat::from_fn(t_len, k, |t, c| smooth.smoothed_states[t][c]);

        // Unscale loadings, idiosyncratic noise variances, state-space spec, and filter back to original units.
        for (i, &si) in col_scales.iter().enumerate() {
            for c in 0..k {
                loadings[(i, c)] *= si;
            }
            obs_noise_var[i] *= si * si;
        }
        if let TimeMatrix::Constant { ref mut mat } = spec.z {
            for (i, &si) in col_scales.iter().enumerate() {
                for c in 0..mat.ncols() {
                    mat[(i, c)] *= si;
                }
            }
        }
        if let TimeMatrix::Constant { ref mut mat } = spec.h {
            for (i, &si) in col_scales.iter().enumerate() {
                mat[(i, i)] *= si * si;
            }
        }

        let log_jac: f64 = col_valid_counts
            .iter()
            .zip(col_scales.iter())
            .map(|(&cnt, &si)| (cnt as f64) * si.ln())
            .sum();
        let ll = smooth.filter.log_likelihood - log_jac;
        let mut filter = smooth.filter;
        filter.log_likelihood = ll;
        for inn in &mut filter.innovations {
            for (i, &si) in col_scales.iter().enumerate() {
                if !inn[i].is_nan() {
                    inn[i] *= si;
                }
            }
        }
        for cov in &mut filter.innovation_covs {
            for i in 0..n_series {
                for j in 0..n_series {
                    cov[(i, j)] *= col_scales[i] * col_scales[j];
                }
            }
        }

        let n_params = n_series * k + n_series + k * k * p + k * (k + 1) / 2;
        let (aic, _, bic) = info_criteria(ll, n_params, filter.n_obs_valid);

        Ok(DfmFit {
            loadings,
            factor_ar,
            factor_cov,
            obs_noise_var,
            means,
            smoothed_factors,
            log_likelihood: ll,
            aic,
            bic,
            iterations: iters,
            converged,
            spec,
            filter,
        })
    }
}
