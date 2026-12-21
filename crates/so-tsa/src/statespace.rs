//! Durbin–Koopman general linear Gaussian state-space engine: Kalman filter with native
//! missing-observation (`NaN`) handling, backward disturbance & state smoother with exact
//! lag-one cross-covariances, Durbin–Koopman (2002) simulation smoother, Unobserved
//! Components (structural time-series) MLE, and EM-estimated Dynamic Factor Models.
//!
//! Model equations (Durbin & Koopman 2012):
//! $$y_t = Z_t \alpha_t + d_t + \varepsilon_t, \qquad \varepsilon_t \sim N(0, H_t)$$
//! $$\alpha_{t+1} = T_t \alpha_t + c_t + R_t \eta_t, \qquad \eta_t \sim N(0, Q_t)$$

use std::cell::RefCell;
use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_positive};
use so_linalg::{
    CholeskySolver, LuSolver, Mat, MatRef, SvdSolver, axpy, col_ref_from_slice, dot,
    frobenius_norm, ger_into, inf_norm, mat_axpy_in_place, mat_mul, mat_mul_t, mat_scal_in_place,
    mat_vec_mul, mat_vec_mul_into, scal, solve_discrete_lyapunov, syr_into, validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_lbfgs_b,
};
use so_special::NeumaierSum;

use crate::utils::{
    HALF_LN_2PI, cholesky_with_jitter, exact_pow2_scale, info_criteria, invert_symmetric_safe,
    mat_add, mat_sub, psd_sampling_factor, quad_aba_t, safe_norm_sq, safe_quad_form, serde_mat,
    serde_vec_mat, symmetrize, variance_slice,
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
        mat_axpy_in_place(1.0, process.as_ref(), next.as_mut())?;
        symmetrize(&mut next)?;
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
                symmetrize(&mut p0)?;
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
            let f_h = mat_add(quad_aba_t(z_t, p_mat.as_ref())?.as_ref(), h_t)?;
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
            let mut f = mat_add(quad_aba_t(z_t, p_mat.as_ref())?.as_ref(), h_t)?;
            symmetrize(&mut f)?;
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
            let quad = safe_norm_sq(std_col.as_slice())?;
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
            axpy(1.0, &a, &mut a_filt)?;

            // Joseph-stabilized filtered covariance:
            // P_{t|t} = (I - K_filt Z_obs) P_t (I - K_filt Z_obs)^T + K_filt H_obs K_filt^T
            let p_filt = if reuse {
                filtered_covs[t - 1].clone()
            } else {
                let ikz = mat_sub(eye_m.as_ref(), mat_mul(k_filt.as_ref(), z_obs)?.as_ref())?;
                let mut p_filt = mat_add(
                    quad_aba_t(ikz.as_ref(), p_mat.as_ref())?.as_ref(),
                    quad_aba_t(k_filt.as_ref(), h_obs)?.as_ref(),
                )?;
                symmetrize(&mut p_filt)?;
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
                    let l_dk = mat_sub(t_mat, mat_mul(k_pred.as_ref(), z_obs)?.as_ref())?;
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
            axpy(1.0, &zt_fv, &mut r_prev)?;

            // N_{t-1} = Z_obs^T F_obs^{-1} Z_obs + L_t^T N_t L_t
            let zt_finv_z = mat_mul(z_obs.transpose(), aux.f_inv_z.as_ref())?;
            mat_axpy_in_place(1.0, zt_finv_z.as_ref(), n_prev.as_mut())?;
        }
        symmetrize(&mut n_prev)?;

        // Smoothed state alpha_{t|T} = a_t + P_t r_{t-1}
        let p_t = &filter.predicted_covs[t];
        mat_vec_mul_into(p_t.as_ref(), &r_prev, &mut smoothed_states[t])?;
        axpy(1.0, &filter.predicted_states[t], &mut smoothed_states[t])?;

        // Reuse P_t N_{t-1} for both covariance outputs during the backward pass.
        let pn = mat_mul(p_t.as_ref(), n_prev.as_ref())?;
        let mut pnp = mat_mul_t(pn.as_ref(), p_t.as_ref())?;
        symmetrize(&mut pnp)?;
        let mut v_t = mat_sub(p_t.as_ref(), pnp.as_ref())?;
        symmetrize(&mut v_t)?;
        smoothed_covs.push(v_t);

        // Cov(alpha_t, alpha_{t-1} | Y) = (I - P_t N_{t-1}) L_{t-1} P_{t-1}
        if t > 0 {
            let p_prev = filter.predicted_covs[t - 1].as_ref();
            let i_minus_pn = mat_sub(eye_m.as_ref(), pn.as_ref())?;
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

#[derive(Debug, Clone, Copy)]
struct UcLayout {
    m: usize,
    k: usize,
    has_slope: bool,
    has_trend_shock: bool,
    seas_offset: usize,
    seas_dim: usize,
    seas_param: Option<usize>,
    cyc_offset: usize,
    has_cycle: bool,
    cyc_var_param: Option<usize>,
    cyc_rho_param: Option<usize>,
    cyc_freq_param: Option<usize>,
    z_idx: [usize; 3],
    z_len: usize,
}

impl UcLayout {
    fn from_config(config: &UcConfig) -> Self {
        let has_slope = matches!(
            config.level,
            UcLevel::LocalLinearTrend | UcLevel::RandomWalkWithDrift
        );
        let has_trend_shock = config.level == UcLevel::LocalLinearTrend;
        let seas_dim = config.seasonal.map_or(0, |s| s.saturating_sub(1));
        let has_cycle = config.cycle;
        let seas_offset = 1 + usize::from(has_slope);
        let cyc_offset = seas_offset + seas_dim;
        let m = cyc_offset + if has_cycle { 2 } else { 0 };

        let mut z_idx = [0usize; 3];
        let mut z_len = 1usize;
        if seas_dim > 0 {
            z_idx[z_len] = seas_offset;
            z_len += 1;
        }
        if has_cycle {
            z_idx[z_len] = cyc_offset;
            z_len += 1;
        }

        let mut idx = 2usize; // 0: irregular, 1: level
        if has_trend_shock {
            idx += 1; // 2: trend
        }
        let seas_param = if seas_dim > 0 {
            let p = idx;
            idx += 1;
            Some(p)
        } else {
            None
        };
        let (cyc_var_param, cyc_rho_param, cyc_freq_param) = if has_cycle {
            let p = idx;
            idx += 3;
            (Some(p), Some(p + 1), Some(p + 2))
        } else {
            (None, None, None)
        };

        Self {
            m,
            k: idx,
            has_slope,
            has_trend_shock,
            seas_offset,
            seas_dim,
            seas_param,
            cyc_offset,
            has_cycle,
            cyc_var_param,
            cyc_rho_param,
            cyc_freq_param,
            z_idx,
            z_len,
        }
    }
}

struct UcFilterWorkspace {
    a: Vec<f64>,
    a_filt: Vec<f64>,
    p: Vec<f64>,
    p_filt: Vec<f64>,
    q: Vec<f64>,
    kg: Vec<f64>,
    b_tmp: Vec<f64>,
    zm_row: Vec<f64>,
    tp_primal: Vec<f64>,
    da: Vec<f64>,
    da_filt: Vec<f64>,
    dp: Vec<f64>,
    dp_filt: Vec<f64>,
    dq: Vec<f64>,
    dkg: Vec<f64>,
    grad_acc: Vec<NeumaierSum>,
}

impl UcFilterWorkspace {
    fn empty() -> Self {
        Self {
            a: Vec::new(),
            a_filt: Vec::new(),
            p: Vec::new(),
            p_filt: Vec::new(),
            q: Vec::new(),
            kg: Vec::new(),
            b_tmp: Vec::new(),
            zm_row: Vec::new(),
            tp_primal: Vec::new(),
            da: Vec::new(),
            da_filt: Vec::new(),
            dp: Vec::new(),
            dp_filt: Vec::new(),
            dq: Vec::new(),
            dkg: Vec::new(),
            grad_acc: Vec::new(),
        }
    }

    fn new(m: usize, k: usize) -> Self {
        let m2 = m * m;
        Self {
            a: vec![0.0; m],
            a_filt: vec![0.0; m],
            p: vec![0.0; m2],
            p_filt: vec![0.0; m2],
            q: vec![0.0; m],
            kg: vec![0.0; m],
            b_tmp: vec![0.0; m2],
            zm_row: vec![0.0; m],
            tp_primal: vec![0.0; m2],
            da: vec![0.0; k * m],
            da_filt: vec![0.0; k * m],
            dp: vec![0.0; k * m2],
            dp_filt: vec![0.0; k * m2],
            dq: vec![0.0; m],
            dkg: vec![0.0; m],
            grad_acc: vec![NeumaierSum::new(); k],
        }
    }
}

struct JosephContext<'a> {
    m: usize,
    z_idx: &'a [usize],
    kg: &'a [f64],
    a_diag: &'a [f64],
}

#[derive(Default)]
struct CycleTerms {
    w_cyc: f64,
    t_cc: f64,
    t_cs: f64,
    dt_rho_0: f64,
    dt_rho_1: f64,
    dt_freq_0: f64,
    dt_freq_1: f64,
    p0_cyc: f64,
    dp0_cyc_rho: f64,
}

/// Compute $\operatorname{sym}(A M A^\top + \text{scale} \cdot k_g k_g^\top)$ in $O(m^2)$
/// exploiting sparse $Z \in \{0, 1\}^{1 \times m}$ and cancellation-free $A_{u,u}$ entries.
fn joseph_update_sym(
    ctx: &JosephContext<'_>,
    scale: f64,
    p_in: &[f64],
    zm_row: &mut [f64],
    b_tmp: &mut [f64],
    p_out: &mut [f64],
) {
    let m = ctx.m;
    let z0 = ctx.z_idx[0];
    zm_row.copy_from_slice(&p_in[z0 * m..(z0 + 1) * m]);
    for &zu in &ctx.z_idx[1..] {
        let row = &p_in[zu * m..(zu + 1) * m];
        for (dst, &src) in zm_row.iter_mut().zip(row.iter()) {
            *dst += src;
        }
    }

    // B = A * M = (I - kg * Z) * M
    for i in 0..m {
        let ki = ctx.kg[i];
        let in_row = &p_in[i * m..(i + 1) * m];
        let out_row = &mut b_tmp[i * m..(i + 1) * m];
        for ((dst, &src), &zm) in out_row.iter_mut().zip(in_row.iter()).zip(zm_row.iter()) {
            *dst = src - ki * zm;
        }
    }
    // Cancellation-free override for rows in Z using exact A_{u,u}.
    for (pos, &zu) in ctx.z_idx.iter().enumerate() {
        let auu = ctx.a_diag[pos];
        let ku = ctx.kg[zu];
        let in_u = &p_in[zu * m..(zu + 1) * m];
        let out_u = &mut b_tmp[zu * m..(zu + 1) * m];
        for ((j, out_j), &in_j) in out_u.iter_mut().enumerate().zip(in_u.iter()) {
            let mut other = 0.0;
            for (pos_w, &zw) in ctx.z_idx.iter().enumerate() {
                if pos_w != pos {
                    other += p_in[zw * m + j];
                }
            }
            *out_j = auu * in_j - ku * other;
        }
    }

    // C = B * A^T + scale * kg * kg^T
    for i in 0..m {
        let b_row = &b_tmp[i * m..(i + 1) * m];
        let c_row = &mut p_out[i * m..(i + 1) * m];
        let mut bz = 0.0;
        for &zu in ctx.z_idx {
            bz += b_row[zu];
        }
        let scale_ki = scale * ctx.kg[i];
        for ((dst, &b_j), &k_j) in c_row.iter_mut().zip(b_row.iter()).zip(ctx.kg.iter()) {
            *dst = (b_j - k_j * bz) + scale_ki * k_j;
        }
        for (pos, &zu) in ctx.z_idx.iter().enumerate() {
            let mut other = 0.0;
            for (pos_w, &zw) in ctx.z_idx.iter().enumerate() {
                if pos_w != pos {
                    other += b_row[zw];
                }
            }
            c_row[zu] = (ctx.a_diag[pos] * b_row[zu] - ctx.kg[zu] * other) + scale_ki * ctx.kg[zu];
        }
    }

    for i in 0..m {
        for j in (i + 1)..m {
            let avg = 0.5 * (p_out[i * m + j] + p_out[j * m + i]);
            p_out[i * m + j] = avg;
            p_out[j * m + i] = avg;
        }
    }
}

/// Apply block-structured UCM transition matrix $T$ to vector `x` in $O(m)$.
fn apply_t_vec(layout: &UcLayout, t_cc: f64, t_cs: f64, x: &[f64], out: &mut [f64]) {
    if layout.has_slope {
        out[0] = x[0] + x[1];
        out[1] = x[1];
    } else {
        out[0] = x[0];
    }
    if layout.seas_dim > 0 {
        let s0 = layout.seas_offset;
        let d_s = layout.seas_dim;
        let sum: f64 = x[s0..s0 + d_s].iter().sum();
        out[s0] = -sum;
        out[s0 + 1..s0 + d_s].copy_from_slice(&x[s0..s0 + d_s - 1]);
    }
    if layout.has_cycle {
        let c0 = layout.cyc_offset;
        let x0 = x[c0];
        let x1 = x[c0 + 1];
        out[c0] = t_cc * x0 + t_cs * x1;
        out[c0 + 1] = -t_cs * x0 + t_cc * x1;
    }
}

/// Compute `out = T * mat` for row-major $m \times m$ matrix `mat` in $O(m^2)$.
fn apply_t_left_mat(layout: &UcLayout, t_cc: f64, t_cs: f64, mat: &[f64], out: &mut [f64]) {
    let m = layout.m;
    if layout.has_slope {
        for ((dst, &r0), &r1) in out[..m]
            .iter_mut()
            .zip(mat[..m].iter())
            .zip(mat[m..2 * m].iter())
        {
            *dst = r0 + r1;
        }
        out[m..2 * m].copy_from_slice(&mat[m..2 * m]);
    } else {
        out[..m].copy_from_slice(&mat[..m]);
    }
    if layout.seas_dim > 0 {
        let s0 = layout.seas_offset;
        let d_s = layout.seas_dim;
        let dst0 = &mut out[s0 * m..(s0 + 1) * m];
        let src0 = &mat[s0 * m..(s0 + 1) * m];
        for (dst, &src) in dst0.iter_mut().zip(src0.iter()) {
            *dst = -src;
        }
        for l in 1..d_s {
            let src_l = &mat[(s0 + l) * m..(s0 + l + 1) * m];
            for (dst, &src) in dst0.iter_mut().zip(src_l.iter()) {
                *dst -= src;
            }
        }
        out[(s0 + 1) * m..(s0 + d_s) * m].copy_from_slice(&mat[s0 * m..(s0 + d_s - 1) * m]);
    }
    if layout.has_cycle {
        let c0 = layout.cyc_offset;
        let src0 = &mat[c0 * m..(c0 + 1) * m];
        let src1 = &mat[(c0 + 1) * m..(c0 + 2) * m];
        let (head, tail) = out.split_at_mut((c0 + 1) * m);
        let dst0 = &mut head[c0 * m..(c0 + 1) * m];
        let dst1 = &mut tail[..m];
        for (((d0, d1), &x0), &x1) in dst0
            .iter_mut()
            .zip(dst1.iter_mut())
            .zip(src0.iter())
            .zip(src1.iter())
        {
            *d0 = t_cc * x0 + t_cs * x1;
            *d1 = -t_cs * x0 + t_cc * x1;
        }
    }
}

/// Compute `out = sym(b_mat * T^T)` in $O(m^2)$ by applying $T$ to each row of `b_mat`.
fn apply_t_right_trans_sym(
    layout: &UcLayout,
    t_cc: f64,
    t_cs: f64,
    b_mat: &[f64],
    out: &mut [f64],
) {
    let m = layout.m;
    for i in 0..m {
        apply_t_vec(
            layout,
            t_cc,
            t_cs,
            &b_mat[i * m..(i + 1) * m],
            &mut out[i * m..(i + 1) * m],
        );
    }
    for i in 0..m {
        for j in (i + 1)..m {
            let avg = 0.5 * (out[i * m + j] + out[j * m + i]);
            out[i * m + j] = avg;
            out[j * m + i] = avg;
        }
    }
}

/// Add $\dot{T}^{(r)} P_{\text{filt}} T^\top + T P_{\text{filt}} (\dot{T}^{(r)})^\top$
/// using $B_{\text{primal}} = T P_{\text{filt}}$ in $O(m)$ flops.
fn add_cycle_dt_sym(m: usize, c0: usize, b_primal: &[f64], d0: f64, d1: f64, dp_out: &mut [f64]) {
    for i in 0..m {
        let b0 = b_primal[i * m + c0];
        let b1 = b_primal[i * m + c0 + 1];
        let g0 = b0 * d0 + b1 * d1;
        let g1 = -b0 * d1 + b1 * d0;
        dp_out[i * m + c0] += g0;
        dp_out[c0 * m + i] += g0;
        dp_out[i * m + c0 + 1] += g1;
        dp_out[(c0 + 1) * m + i] += g1;
    }
}

/// Zero-allocation exact forward-sensitivity analytic objective for Unobserved Components MLE.
///
/// Minimizes the $1 / n_{\text{valid}}$-scaled negative log-likelihood without bitwise Riccati
/// covariance freezing so objective and gradient remain $C^\infty$-smooth for L-BFGS-B.
pub(crate) struct UcMleObjective<'a> {
    y_scaled: &'a [f64],
    inv_n_valid: f64,
    diffuse_kappa: f64,
    layout: UcLayout,
    ws: RefCell<UcFilterWorkspace>,
}

impl<'a> UcMleObjective<'a> {
    pub(crate) fn new(
        y_scaled: &'a [f64],
        n_valid: usize,
        config: &UcConfig,
        diffuse_kappa: f64,
    ) -> Self {
        let layout = UcLayout::from_config(config);
        let ws = if !layout.has_cycle && layout.seas_dim == 0 {
            UcFilterWorkspace::empty()
        } else {
            UcFilterWorkspace::new(layout.m, layout.k)
        };
        Self {
            y_scaled,
            inv_n_valid: 1.0 / (n_valid.max(1) as f64),
            diffuse_kappa,
            layout,
            ws: RefCell::new(ws),
        }
    }

    fn eval<const WITH_GRAD: bool>(&self, x: &[f64], grad: Option<&mut [f64]>) -> SoResult<f64> {
        if x.len() != self.layout.k {
            return Err(SoError::DimensionMismatch {
                context: "UcMleObjective parameter vector".to_owned(),
                expected: self.layout.k,
                actual: x.len(),
            });
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(SoError::NumericalInstability(
                "UcMleObjective received non-finite parameter".to_owned(),
            ));
        }
        if self.layout.has_cycle || self.layout.seas_dim > 0 {
            self.eval_general::<WITH_GRAD>(x, grad)
        } else if self.layout.has_slope {
            self.eval_m2::<WITH_GRAD>(x, grad)
        } else {
            self.eval_m1::<WITH_GRAD>(x, grad)
        }
    }

    fn eval_m1<const WITH_GRAD: bool>(&self, x: &[f64], grad: Option<&mut [f64]>) -> SoResult<f64> {
        let h = x[0].exp();
        let w0 = x[1].exp();
        if !h.is_finite() || !w0.is_finite() {
            return Err(SoError::NumericalInstability(
                "UCM local-level variance overflowed finite precision".to_owned(),
            ));
        }

        let mut a = 0.0_f64;
        let mut p = self.diffuse_kappa;
        let mut da0 = 0.0_f64;
        let mut da1 = 0.0_f64;
        let mut dp0 = 0.0_f64;
        let mut dp1 = 0.0_f64;
        let mut nll = NeumaierSum::new();
        let mut g0 = NeumaierSum::new();
        let mut g1 = NeumaierSum::new();

        for &y_t in self.y_scaled {
            if y_t.is_nan() {
                p += w0;
                if WITH_GRAD {
                    dp1 += w0;
                }
                continue;
            }

            let v = y_t - a;
            let f = p + h;
            if !f.is_finite() || f <= 0.0 {
                return Err(SoError::NumericalInstability(
                    "UCM local-level innovation variance became non-positive or non-finite"
                        .to_owned(),
                ));
            }
            let inv_f = 1.0 / f;
            let u = v * inv_f;
            let k0 = p * inv_f;
            let a00 = h * inv_f;

            nll.add(HALF_LN_2PI + 0.5 * (f.ln() + v * u));

            if WITH_GRAD {
                let c_f = 0.5 * (inv_f - u * u);
                let a00_sq = a00 * a00;
                let k0_sq = k0 * k0;

                let df0 = dp0 + h;
                g0.add(c_f * df0 - u * da0);
                let dk0 = inv_f * (a00 * dp0 - k0 * h);
                da0 = a00 * da0 + dk0 * v;
                dp0 = a00_sq * dp0 + h * k0_sq;

                g1.add(c_f * dp1 - u * da1);
                let dk1 = inv_f * (a00 * dp1);
                da1 = a00 * da1 + dk1 * v;
                dp1 = a00_sq * dp1 + w0;
            }

            a += k0 * v;
            p = (a00 * a00 * p + h * k0 * k0) + w0;
        }

        let scaled_nll = nll.sum() * self.inv_n_valid;
        if !scaled_nll.is_finite() {
            return Err(SoError::NumericalInstability(
                "UCM local-level objective produced non-finite value".to_owned(),
            ));
        }
        if WITH_GRAD && let Some(grad_out) = grad {
            let v0 = g0.sum() * self.inv_n_valid;
            let v1 = g1.sum() * self.inv_n_valid;
            if !v0.is_finite() || !v1.is_finite() {
                return Err(SoError::NumericalInstability(
                    "UCM local-level analytic gradient produced non-finite value".to_owned(),
                ));
            }
            grad_out[0] = v0;
            grad_out[1] = v1;
        }
        Ok(scaled_nll)
    }

    fn eval_m2<const WITH_GRAD: bool>(&self, x: &[f64], grad: Option<&mut [f64]>) -> SoResult<f64> {
        let has_trend_shock = self.layout.has_trend_shock;
        let k = self.layout.k;
        let h = x[0].exp();
        let w0 = x[1].exp();
        let w1 = if has_trend_shock { x[2].exp() } else { 0.0 };
        if !h.is_finite() || !w0.is_finite() || !w1.is_finite() {
            return Err(SoError::NumericalInstability(
                "UCM trend variance overflowed finite precision".to_owned(),
            ));
        }

        let mut a0 = 0.0_f64;
        let mut a1 = 0.0_f64;
        let mut p00 = self.diffuse_kappa;
        let mut p01 = 0.0_f64;
        let mut p11 = self.diffuse_kappa;

        let mut da0 = [0.0_f64; 3];
        let mut da1 = [0.0_f64; 3];
        let mut dp00 = [0.0_f64; 3];
        let mut dp01 = [0.0_f64; 3];
        let mut dp11 = [0.0_f64; 3];

        let mut nll = NeumaierSum::new();
        let mut grad_acc = [NeumaierSum::new(); 3];

        for &y_t in self.y_scaled {
            if y_t.is_nan() {
                a0 += a1;
                p00 = (p00 + p01) + (p01 + p11) + w0;
                p01 += p11;
                p11 += w1;
                if WITH_GRAD {
                    for r in 0..k {
                        da0[r] += da1[r];
                        let dw0 = if r == 1 { w0 } else { 0.0 };
                        let dw1 = if has_trend_shock && r == 2 { w1 } else { 0.0 };
                        dp00[r] = (dp00[r] + dp01[r]) + (dp01[r] + dp11[r]) + dw0;
                        dp01[r] += dp11[r];
                        dp11[r] += dw1;
                    }
                }
                continue;
            }

            let v = y_t - a0;
            let f = p00 + h;
            if !f.is_finite() || f <= 0.0 {
                return Err(SoError::NumericalInstability(
                    "UCM trend innovation variance became non-positive or non-finite".to_owned(),
                ));
            }
            let inv_f = 1.0 / f;
            let u = v * inv_f;
            let k0 = p00 * inv_f;
            let k1 = p01 * inv_f;
            let a00 = h * inv_f;

            nll.add(HALF_LN_2PI + 0.5 * (f.ln() + v * u));

            if WITH_GRAD {
                let c_f = 0.5 * (inv_f - u * u);
                let a00_sq = a00 * a00;
                let k0_sq = k0 * k0;
                let k0_k1 = k0 * k1;
                let k1_sq = k1 * k1;

                for r in 0..k {
                    let dh = if r == 0 { h } else { 0.0 };
                    let dw0 = if r == 1 { w0 } else { 0.0 };
                    let dw1 = if has_trend_shock && r == 2 { w1 } else { 0.0 };

                    let dq0 = dp00[r];
                    let dq1 = dp01[r];
                    let df = dq0 + dh;
                    grad_acc[r].add(c_f * df - u * da0[r]);

                    let dk0 = inv_f * (a00 * dq0 - k0 * dh);
                    let dk1 = inv_f * (dq1 - k1 * df);

                    let daf0 = a00 * da0[r] + dk0 * v;
                    let daf1 = (da1[r] - k1 * da0[r]) + dk1 * v;
                    da0[r] = daf0 + daf1;
                    da1[r] = daf1;

                    let b10 = dq1 - k1 * dq0;
                    let b11 = dp11[r] - k1 * dq1;
                    let dpf00 = a00_sq * dq0 + dh * k0_sq;
                    let dpf01 = b10 * a00 + dh * k0_k1;
                    let dpf11 = (b11 - b10 * k1) + dh * k1_sq;

                    dp00[r] = (dpf00 + dpf01) + (dpf01 + dpf11) + dw0;
                    dp01[r] = dpf01 + dpf11;
                    dp11[r] = dpf11 + dw1;
                }
            }

            let af0 = a0 + k0 * v;
            let af1 = a1 + k1 * v;
            a0 = af0 + af1;
            a1 = af1;

            let b10 = p01 - k1 * p00;
            let b11 = p11 - k1 * p01;
            let pf00 = a00 * a00 * p00 + h * k0 * k0;
            let pf01 = b10 * a00 + h * k0 * k1;
            let pf11 = (b11 - b10 * k1) + h * k1 * k1;

            p00 = (pf00 + pf01) + (pf01 + pf11) + w0;
            p01 = pf01 + pf11;
            p11 = pf11 + w1;
        }

        let scaled_nll = nll.sum() * self.inv_n_valid;
        if !scaled_nll.is_finite() {
            return Err(SoError::NumericalInstability(
                "UCM trend objective produced non-finite value".to_owned(),
            ));
        }
        if WITH_GRAD && let Some(grad_out) = grad {
            for (dst, acc) in grad_out.iter_mut().zip(grad_acc.iter().take(k)) {
                let g = acc.sum() * self.inv_n_valid;
                if !g.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "UCM trend analytic gradient produced non-finite value".to_owned(),
                    ));
                }
                *dst = g;
            }
        }
        Ok(scaled_nll)
    }

    fn eval_general<const WITH_GRAD: bool>(
        &self,
        x: &[f64],
        grad: Option<&mut [f64]>,
    ) -> SoResult<f64> {
        let layout = &self.layout;
        let m = layout.m;
        let m2 = m * m;
        let k = layout.k;
        let z_len = layout.z_len;
        let z_slice = &layout.z_idx[..z_len];

        let h = x[0].exp();
        let w_lvl = x[1].exp();
        let w_trd = if layout.has_trend_shock {
            x[2].exp()
        } else {
            0.0
        };
        let w_seas = layout.seas_param.map_or(0.0, |p| x[p].exp());

        let cyc = if let (Some(vp), Some(rp), Some(fp)) = (
            layout.cyc_var_param,
            layout.cyc_rho_param,
            layout.cyc_freq_param,
        ) {
            let w_cyc = x[vp].exp();
            let u_rho = so_special::expit(x[rp]);
            let om_u_rho = so_special::expit(-x[rp]);
            let rho = 0.05 + 0.93 * u_rho;
            let d_rho = 0.93 * u_rho * om_u_rho;

            let u_freq = so_special::expit(x[fp]);
            let om_u_freq = so_special::expit(-x[fp]);
            let freq = 0.05 + (PI - 0.1) * u_freq;
            let d_freq = (PI - 0.1) * u_freq * om_u_freq;

            let (sin_f, cos_f) = freq.sin_cos();
            let one_m_rho2 = 1.0 - rho * rho;
            let p0_cyc = w_cyc / one_m_rho2;
            let dp0_cyc_rho = w_cyc * (2.0 * rho * d_rho) / (one_m_rho2 * one_m_rho2);
            CycleTerms {
                w_cyc,
                t_cc: rho * cos_f,
                t_cs: rho * sin_f,
                dt_rho_0: d_rho * cos_f,
                dt_rho_1: d_rho * sin_f,
                dt_freq_0: -rho * d_freq * sin_f,
                dt_freq_1: rho * d_freq * cos_f,
                p0_cyc,
                dp0_cyc_rho,
            }
        } else {
            CycleTerms::default()
        };

        if !h.is_finite()
            || !w_lvl.is_finite()
            || !w_trd.is_finite()
            || !w_seas.is_finite()
            || !cyc.w_cyc.is_finite()
            || !cyc.p0_cyc.is_finite()
            || !cyc.dp0_cyc_rho.is_finite()
        {
            return Err(SoError::NumericalInstability(
                "UCM parameter transform overflowed finite precision".to_owned(),
            ));
        }

        let mut ws_guard = self.ws.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("UcMleObjective workspace borrow conflict".to_owned())
        })?;
        let ws = &mut *ws_guard;

        ws.a.fill(0.0);
        ws.p.fill(0.0);
        let non_cyc = if layout.has_cycle {
            layout.cyc_offset
        } else {
            m
        };
        for i in 0..non_cyc {
            ws.p[i * m + i] = self.diffuse_kappa;
        }
        if layout.has_cycle {
            let c0 = layout.cyc_offset;
            ws.p[c0 * m + c0] = cyc.p0_cyc;
            ws.p[(c0 + 1) * m + (c0 + 1)] = cyc.p0_cyc;
        }
        if WITH_GRAD {
            ws.da.fill(0.0);
            ws.dp.fill(0.0);
            ws.grad_acc.fill(NeumaierSum::new());
            if let (Some(vp), Some(rp)) = (layout.cyc_var_param, layout.cyc_rho_param) {
                let c0 = layout.cyc_offset;
                ws.dp[vp * m2 + c0 * m + c0] = cyc.p0_cyc;
                ws.dp[vp * m2 + (c0 + 1) * m + (c0 + 1)] = cyc.p0_cyc;
                ws.dp[rp * m2 + c0 * m + c0] = cyc.dp0_cyc_rho;
                ws.dp[rp * m2 + (c0 + 1) * m + (c0 + 1)] = cyc.dp0_cyc_rho;
            }
        }

        let mut nll = NeumaierSum::new();

        for &y_t in self.y_scaled {
            if y_t.is_nan() {
                ws.a_filt.copy_from_slice(&ws.a);
                ws.p_filt.copy_from_slice(&ws.p);
                if WITH_GRAD {
                    ws.da_filt.copy_from_slice(&ws.da);
                    ws.dp_filt.copy_from_slice(&ws.dp);
                }
            } else {
                let mut za = 0.0;
                for &zu in z_slice {
                    za += ws.a[zu];
                }
                let v = y_t - za;

                for (i, q_i) in ws.q.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for &zu in z_slice {
                        sum += ws.p[i * m + zu];
                    }
                    *q_i = sum;
                }

                let mut zq = 0.0;
                for &zu in z_slice {
                    zq += ws.q[zu];
                }
                let f = zq + h;
                if !f.is_finite() || f <= 0.0 {
                    return Err(SoError::NumericalInstability(
                        "UCM innovation variance became non-positive or non-finite".to_owned(),
                    ));
                }
                let inv_f = 1.0 / f;
                let u = v * inv_f;
                for (k_i, &q_i) in ws.kg.iter_mut().zip(ws.q.iter()) {
                    *k_i = inv_f * q_i;
                }

                let mut a_diag = [0.0_f64; 3];
                for (pos, a_slot) in a_diag.iter_mut().enumerate().take(z_len) {
                    let mut rest = h;
                    for (pos_w, &zw) in z_slice.iter().enumerate() {
                        if pos_w != pos {
                            rest += ws.q[zw];
                        }
                    }
                    *a_slot = rest * inv_f;
                }

                nll.add(HALF_LN_2PI + 0.5 * (f.ln() + v * u));

                for ((af, &a_i), &k_i) in ws.a_filt.iter_mut().zip(ws.a.iter()).zip(ws.kg.iter()) {
                    *af = a_i + k_i * v;
                }

                let j_ctx = JosephContext {
                    m,
                    z_idx: z_slice,
                    kg: &ws.kg,
                    a_diag: &a_diag[..z_len],
                };
                joseph_update_sym(
                    &j_ctx,
                    h,
                    &ws.p,
                    &mut ws.zm_row,
                    &mut ws.b_tmp,
                    &mut ws.p_filt,
                );

                if WITH_GRAD {
                    let c_f = 0.5 * (inv_f - u * u);
                    for r in 0..k {
                        let dh = if r == 0 { h } else { 0.0 };
                        let da_r = &ws.da[r * m..(r + 1) * m];
                        let daf_r = &mut ws.da_filt[r * m..(r + 1) * m];
                        let dp_r = &ws.dp[r * m2..(r + 1) * m2];
                        let dpf_r = &mut ws.dp_filt[r * m2..(r + 1) * m2];

                        let mut za_dot = 0.0;
                        for &zu in z_slice {
                            za_dot += da_r[zu];
                        }
                        let dv = -za_dot;

                        for (i, dq_i) in ws.dq.iter_mut().enumerate() {
                            let mut sum = 0.0;
                            for &zu in z_slice {
                                sum += dp_r[i * m + zu];
                            }
                            *dq_i = sum;
                        }

                        let mut z_dq = 0.0;
                        for &zu in z_slice {
                            z_dq += ws.dq[zu];
                        }
                        let df = z_dq + dh;
                        ws.grad_acc[r].add(c_f * df + u * dv);

                        for ((dk_i, &dq_i), &k_i) in
                            ws.dkg.iter_mut().zip(ws.dq.iter()).zip(ws.kg.iter())
                        {
                            *dk_i = inv_f * (dq_i - k_i * df);
                        }
                        for (pos, &zu) in z_slice.iter().enumerate() {
                            let mut rest = dh;
                            for (pos_w, &zw) in z_slice.iter().enumerate() {
                                if pos_w != pos {
                                    rest += ws.dq[zw];
                                }
                            }
                            ws.dkg[zu] = inv_f * (a_diag[pos] * ws.dq[zu] - ws.kg[zu] * rest);
                        }

                        for (((daf_i, &da_i), &k_i), &dk_i) in daf_r
                            .iter_mut()
                            .zip(da_r.iter())
                            .zip(ws.kg.iter())
                            .zip(ws.dkg.iter())
                        {
                            *daf_i = (da_i - k_i * za_dot) + dk_i * v;
                        }
                        for (pos, &zu) in z_slice.iter().enumerate() {
                            let mut other = 0.0;
                            for (pos_w, &zw) in z_slice.iter().enumerate() {
                                if pos_w != pos {
                                    other += da_r[zw];
                                }
                            }
                            daf_r[zu] =
                                (a_diag[pos] * da_r[zu] - ws.kg[zu] * other) + ws.dkg[zu] * v;
                        }

                        joseph_update_sym(&j_ctx, dh, dp_r, &mut ws.zm_row, &mut ws.b_tmp, dpf_r);
                    }
                }
            }

            // Time transition: a <- T * a_filt, P <- sym(T * P_filt * T^T + W)
            apply_t_vec(layout, cyc.t_cc, cyc.t_cs, &ws.a_filt, &mut ws.a);
            apply_t_left_mat(layout, cyc.t_cc, cyc.t_cs, &ws.p_filt, &mut ws.tp_primal);
            apply_t_right_trans_sym(layout, cyc.t_cc, cyc.t_cs, &ws.tp_primal, &mut ws.p);

            ws.p[0] += w_lvl;
            if layout.has_trend_shock {
                ws.p[m + 1] += w_trd;
            }
            if layout.seas_dim > 0 {
                let s0 = layout.seas_offset;
                ws.p[s0 * m + s0] += w_seas;
            }
            if layout.has_cycle {
                let c0 = layout.cyc_offset;
                ws.p[c0 * m + c0] += cyc.w_cyc;
                ws.p[(c0 + 1) * m + (c0 + 1)] += cyc.w_cyc;
            }

            if WITH_GRAD {
                for r in 0..k {
                    let daf_r = &ws.da_filt[r * m..(r + 1) * m];
                    let da_r = &mut ws.da[r * m..(r + 1) * m];
                    apply_t_vec(layout, cyc.t_cc, cyc.t_cs, daf_r, da_r);

                    let dpf_r = &ws.dp_filt[r * m2..(r + 1) * m2];
                    let dp_r = &mut ws.dp[r * m2..(r + 1) * m2];
                    apply_t_left_mat(layout, cyc.t_cc, cyc.t_cs, dpf_r, &mut ws.b_tmp);
                    apply_t_right_trans_sym(layout, cyc.t_cc, cyc.t_cs, &ws.b_tmp, dp_r);

                    if r == 1 {
                        dp_r[0] += w_lvl;
                    } else if layout.has_trend_shock && r == 2 {
                        dp_r[m + 1] += w_trd;
                    } else if layout.seas_param == Some(r) {
                        let s0 = layout.seas_offset;
                        dp_r[s0 * m + s0] += w_seas;
                    } else if layout.cyc_var_param == Some(r) {
                        let c0 = layout.cyc_offset;
                        dp_r[c0 * m + c0] += cyc.w_cyc;
                        dp_r[(c0 + 1) * m + (c0 + 1)] += cyc.w_cyc;
                    } else if layout.cyc_rho_param == Some(r) {
                        let c0 = layout.cyc_offset;
                        let af0 = ws.a_filt[c0];
                        let af1 = ws.a_filt[c0 + 1];
                        da_r[c0] += cyc.dt_rho_0 * af0 + cyc.dt_rho_1 * af1;
                        da_r[c0 + 1] += -cyc.dt_rho_1 * af0 + cyc.dt_rho_0 * af1;
                        add_cycle_dt_sym(m, c0, &ws.tp_primal, cyc.dt_rho_0, cyc.dt_rho_1, dp_r);
                    } else if layout.cyc_freq_param == Some(r) {
                        let c0 = layout.cyc_offset;
                        let af0 = ws.a_filt[c0];
                        let af1 = ws.a_filt[c0 + 1];
                        da_r[c0] += cyc.dt_freq_0 * af0 + cyc.dt_freq_1 * af1;
                        da_r[c0 + 1] += -cyc.dt_freq_1 * af0 + cyc.dt_freq_0 * af1;
                        add_cycle_dt_sym(m, c0, &ws.tp_primal, cyc.dt_freq_0, cyc.dt_freq_1, dp_r);
                    }
                }
            }
        }

        let scaled_nll = nll.sum() * self.inv_n_valid;
        if !scaled_nll.is_finite() {
            return Err(SoError::NumericalInstability(
                "UCM objective produced non-finite negative log-likelihood".to_owned(),
            ));
        }
        if WITH_GRAD && let Some(grad_out) = grad {
            for (dst, acc) in grad_out.iter_mut().zip(ws.grad_acc.iter()) {
                let g = acc.sum() * self.inv_n_valid;
                if !g.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "UCM analytic gradient produced non-finite component".to_owned(),
                    ));
                }
                *dst = g;
            }
        }
        Ok(scaled_nll)
    }
}

impl ScalarObjective for UcMleObjective<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        self.eval::<false>(x, None)
    }
}

impl DiffObjective for UcMleObjective<'_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        if grad.len() != self.layout.k {
            return Err(SoError::DimensionMismatch {
                context: "UcMleObjective::value_and_grad grad".to_owned(),
                expected: self.layout.k,
                actual: grad.len(),
            });
        }
        self.eval::<true>(x, Some(grad))
    }
}

/// Unobserved Components (Harvey structural time-series) model fitted by exact Kalman MLE.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnobservedComponentsModel;

impl UnobservedComponentsModel {
    /// Build state-space specification for `UcConfig` given unconstrained optimization vector `theta`
    /// and scale-relative approximate diffuse prior variance `diffuse_kappa`.
    pub(crate) fn build_spec(
        config: &UcConfig,
        theta: &[f64],
        diffuse_kappa: f64,
    ) -> StateSpaceSpec {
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
        let raw_max_abs = inf_norm(&valid);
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

        let y_scaled: Vec<f64> = y
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    f64::NAN
                } else {
                    v * inv_scale_y
                }
            })
            .collect();

        let obj = UcMleObjective::new(&y_scaled, valid.len(), config, diffuse_kappa);
        let bounds = Bounds::new(bounds_vec)?;
        let opt_cfg = LbfgsConfig {
            optim: OptimConfig {
                max_iter: config.max_iter.max(10),
                grad_tol: 1e-7,
                f_tol: 1e-12,
                x_tol: 1e-10,
            },
            ..LbfgsConfig::default()
        };
        let opt = minimize_lbfgs_b(&obj, &x0, &bounds, &opt_cfg)?;
        let mut theta = opt.x;

        if config.cycle {
            let mut x0_alt = x0.clone();
            let last_idx = x0_alt.len() - 1;
            x0_alt[last_idx] = -2.0; // lower frequency start (~0.41 rad)
            if let Ok(opt_alt) = minimize_lbfgs_b(&obj, &x0_alt, &bounds, &opt_cfg)
                && opt_alt.value.is_finite()
                && opt_alt.value < opt.value
            {
                theta = opt_alt.x;
            }
        }

        let y_mat = Mat::from_fn(y_scaled.len(), 1, |i, _| y_scaled[i]);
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
        if let TimeMatrix::Constant { ref mut mat } = spec.q {
            mat_scal_in_place(scale_y2, mat.as_mut())?;
        }
        if let TimeMatrix::Constant { ref mut mat } = spec.h {
            mat_scal_in_place(scale_y2, mat.as_mut())?;
        }
        match &mut spec.init {
            StateInit::Diffuse { kappa } => *kappa *= scale_y2,
            StateInit::Known { mean, cov } => {
                scal(scale_y, mean);
                mat_scal_in_place(scale_y2, cov.as_mut())?;
            }
            StateInit::Stationary => {}
        }

        let ll = smooth.filter.log_likelihood - (smooth.filter.n_obs_valid as f64) * scale_y.ln();
        let mut filter = smooth.filter;
        filter.log_likelihood = ll;
        for st in &mut filter.predicted_states {
            scal(scale_y, st);
        }
        for st in &mut filter.filtered_states {
            scal(scale_y, st);
        }
        scal(scale_y, &mut filter.next_state);
        for inn in &mut filter.innovations {
            for v in inn.iter_mut() {
                if !v.is_nan() {
                    *v *= scale_y;
                }
            }
        }
        for cov in &mut filter.predicted_covs {
            mat_scal_in_place(scale_y2, cov.as_mut())?;
        }
        for cov in &mut filter.filtered_covs {
            mat_scal_in_place(scale_y2, cov.as_mut())?;
        }
        mat_scal_in_place(scale_y2, filter.next_cov.as_mut())?;
        for cov in &mut filter.innovation_covs {
            mat_scal_in_place(scale_y2, cov.as_mut())?;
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
        let mut y_imputed = Mat::from_fn(t_len, n_series, |i, j| {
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
        // Overwrite the imputed observations with fitted minus observed values.
        so_linalg::mat_mul_into(
            -1.,
            &mut y_imputed,
            f_init.as_ref(),
            loadings.as_ref().transpose(),
        )?;
        let mut obs_noise_var = vec![0.0_f64; n_series];
        for (i, slot) in obs_noise_var.iter_mut().enumerate() {
            let col_norm =
                frobenius_norm(y_imputed.as_ref().col(i).map_err(so_linalg::map_error)?)?;
            *slot = ((col_norm * col_norm) / (t_len as f64)).max(1e-4);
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
                    let a_k = &smooth.smoothed_states[t][..k];
                    let v_kk = smooth.smoothed_covs[t]
                        .as_ref()
                        .submatrix(0, 0, k, k)
                        .map_err(so_linalg::map_error)?;
                    axpy(yi, a_k, &mut s_yf)?;
                    syr_into(1.0, s_ff.as_mut(), 1.0, a_k)?;
                    mat_axpy_in_place(1.0, v_kk, s_ff.as_mut())?;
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
                    let a_k = &smooth.smoothed_states[t][..k];
                    let v_kk = smooth.smoothed_covs[t]
                        .as_ref()
                        .submatrix(0, 0, k, k)
                        .map_err(so_linalg::map_error)?;
                    let fit_i = dot(&lam_i, a_k)?;
                    let err = yi - fit_i;
                    let var_term = safe_quad_form(&lam_i, v_kk)?;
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
                let a_cur_k = &smooth.smoothed_states[t][..k];
                let a_prev = &smooth.smoothed_states[t - 1];
                let v_cur_kk = smooth.smoothed_covs[t]
                    .as_ref()
                    .submatrix(0, 0, k, k)
                    .map_err(so_linalg::map_error)?;
                let v_prev = smooth.smoothed_covs[t - 1].as_ref();
                let v_lag_k = smooth.lag_one_covs[t - 1]
                    .as_ref()
                    .subrows(0, k)
                    .map_err(so_linalg::map_error)?;

                syr_into(1.0, s11.as_mut(), 1.0, a_cur_k)?;
                mat_axpy_in_place(1.0, v_cur_kk, s11.as_mut())?;
                ger_into(1.0, a_cur_k, a_prev, s10.as_mut())?;
                mat_axpy_in_place(1.0, v_lag_k, s10.as_mut())?;
                syr_into(1.0, s00.as_mut(), 1.0, a_prev)?;
                mat_axpy_in_place(1.0, v_prev, s00.as_mut())?;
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
            let mut q_new = mat_sub(s11.as_ref(), phi_s01.as_ref())?;
            mat_scal_in_place(1.0 / t_pairs, q_new.as_mut())?;
            symmetrize(&mut q_new)?;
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
