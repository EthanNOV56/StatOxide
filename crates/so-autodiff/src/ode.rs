//! Differentiable explicit 7-stage FSAL Dormand–Prince RK45 (`DOPRI5`) ODE solver
//! with 4th-order Shampine `CONTD5` dense Hermite interpolation, forward sensitivity
//! equations, checkpointed reverse continuous adjoints, and static [`crate::GraphBuilder`]
//! reverse-mode tape embedding.
//!
//! The checkpointed reverse continuous adjoint ([`ode_rk45_adjoint`]) replays stored
//! forward Hermite checkpoints backward along merged forward-knot and observation-time
//! panels — **never** re-integrating the forward state $y(t)$ backward — guaranteeing
//! high-accuracy gradients even on stiff or strongly dissipative exponential systems.

use std::fmt;
use std::sync::Arc;

use so_core::{ConfigBuilder, SoError, SoResult, validate_finite_slice, validate_positive};
use so_linalg::Mat;

use crate::dual::Dual;
use crate::quad::QuadScalar;

// =============================================================================
// Exact 7-Stage FSAL Dormand-Prince 5(4) Butcher Tableau & Shampine CONTD5
// =============================================================================

const C2: f64 = 1.0 / 5.0;
const C3: f64 = 3.0 / 10.0;
const C4: f64 = 4.0 / 5.0;
const C5: f64 = 8.0 / 9.0;

const A21: f64 = 1.0 / 5.0;
const A31: f64 = 3.0 / 40.0;
const A32: f64 = 9.0 / 40.0;
const A41: f64 = 44.0 / 45.0;
const A42: f64 = -56.0 / 15.0;
const A43: f64 = 32.0 / 9.0;
const A51: f64 = 19372.0 / 6561.0;
const A52: f64 = -25360.0 / 2187.0;
const A53: f64 = 64448.0 / 6561.0;
const A54: f64 = -212.0 / 729.0;
const A61: f64 = 9017.0 / 3168.0;
const A62: f64 = -355.0 / 33.0;
const A63: f64 = 46732.0 / 5247.0;
const A64: f64 = 49.0 / 176.0;
const A65: f64 = -5103.0 / 18656.0;

const A71: f64 = 35.0 / 384.0;
const A73: f64 = 500.0 / 1113.0;
const A74: f64 = 125.0 / 192.0;
const A75: f64 = -2187.0 / 6784.0;
const A76: f64 = 11.0 / 84.0;

// Direct cancellation-free error weights e_i = b_i^(5) - b_i^(4)
const E1: f64 = 71.0 / 57600.0;
const E3: f64 = -71.0 / 16695.0;
const E4: f64 = 71.0 / 1920.0;
const E5: f64 = -17253.0 / 339200.0;
const E6: f64 = 22.0 / 525.0;
const E7: f64 = -1.0 / 40.0;

// Exact Shampine / Hairer-Norsett-Wanner CONTD5 quartic dense output constants
const D1: f64 = -12_715_105_075.0 / 11_282_082_432.0;
const D3: f64 = 87_487_479_700.0 / 32_700_410_799.0;
const D4: f64 = -10_690_763_975.0 / 1_880_347_072.0;
const D5: f64 = 701_980_252_875.0 / 199_316_789_632.0;
const D6: f64 = -1_453_857_185.0 / 822_651_844.0;
const D7: f64 = 69_997_945.0 / 29_380_423.0;

// PI step-size controller exponents (Hairer-Norsett-Wanner dopri5)
const PI_BETA: f64 = 0.04;
const PI_ALPHA: f64 = 0.2 - 0.75 * PI_BETA; // 0.17

// =============================================================================
// Configuration & Builder
// =============================================================================

/// Configuration for the Dormand–Prince RK45 solver, forward sensitivity integrator,
/// and checkpointed reverse continuous adjoint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OdeConfig {
    /// Absolute local error tolerance (default `1e-8`).
    pub abs_tol: f64,
    /// Relative local error tolerance (default `1e-8`).
    pub rel_tol: f64,
    /// Maximum accepted + rejected steps allowed per integration pass (default `100_000`).
    pub max_steps: usize,
    /// Optional explicit initial step size; `None` runs the HNW `hinit` heuristic.
    pub init_step: Option<f64>,
    /// Minimum permissible step size before aborting with instability (default `1e-15`).
    pub min_step: f64,
    /// Maximum permissible step size (default `f64::INFINITY`).
    pub max_step: f64,
    /// Step-size controller safety factor in `(0, 1)` (default `0.9`).
    pub safety: f64,
    /// Minimum step shrink factor per step in `(0, 1)` (default `0.2`).
    pub fac_min: f64,
    /// Maximum step growth factor per step `> 1.0` (default `10.0`).
    pub fac_max: f64,
    /// Include forward sensitivity states in step-size error control (default `true`).
    pub sens_in_error_control: bool,
}

impl Default for OdeConfig {
    fn default() -> Self {
        Self {
            abs_tol: 1e-8,
            rel_tol: 1e-8,
            max_steps: 100_000,
            init_step: None,
            min_step: 1e-15,
            max_step: f64::INFINITY,
            safety: 0.9,
            fac_min: 0.2,
            fac_max: 10.0,
            sens_in_error_control: true,
        }
    }
}

impl OdeConfig {
    /// Create a fluent [`OdeConfigBuilder`] starting from [`OdeConfig::default`].
    #[must_use]
    pub fn builder() -> OdeConfigBuilder {
        OdeConfigBuilder {
            config: Self::default(),
        }
    }

    /// Validate all ODE integration hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid settings.
    pub fn validate(&self) -> SoResult<()> {
        validate_positive("OdeConfig::abs_tol", self.abs_tol)?;
        validate_positive("OdeConfig::rel_tol", self.rel_tol)?;
        if self.max_steps == 0 {
            return Err(SoError::InvalidInput(
                "OdeConfig::max_steps must be at least 1".to_owned(),
            ));
        }
        if let Some(h0) = self.init_step {
            validate_positive("OdeConfig::init_step", h0)?;
        }
        if !self.min_step.is_finite() || self.min_step < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "OdeConfig::min_step must be finite and non-negative, got {}",
                self.min_step
            )));
        }
        if self.max_step.is_nan() || self.max_step <= 0.0 || self.max_step < self.min_step {
            return Err(SoError::InvalidInput(format!(
                "OdeConfig::max_step must be positive and >= min_step, got {}",
                self.max_step
            )));
        }
        if !self.safety.is_finite() || !(0.1..1.0).contains(&self.safety) {
            return Err(SoError::InvalidInput(format!(
                "OdeConfig::safety must lie in [0.1, 1.0), got {}",
                self.safety
            )));
        }
        if !self.fac_min.is_finite() || !(0.01..1.0).contains(&self.fac_min) {
            return Err(SoError::InvalidInput(format!(
                "OdeConfig::fac_min must lie in [0.01, 1.0), got {}",
                self.fac_min
            )));
        }
        if !self.fac_max.is_finite() || self.fac_max <= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "OdeConfig::fac_max must be finite and > 1.0, got {}",
                self.fac_max
            )));
        }
        Ok(())
    }
}

/// Fluent builder for [`OdeConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, Copy)]
pub struct OdeConfigBuilder {
    config: OdeConfig,
}

impl OdeConfigBuilder {
    /// Set absolute local error tolerance.
    #[must_use]
    pub const fn with_abs_tol(mut self, abs_tol: f64) -> Self {
        self.config.abs_tol = abs_tol;
        self
    }

    /// Set relative local error tolerance.
    #[must_use]
    pub const fn with_rel_tol(mut self, rel_tol: f64) -> Self {
        self.config.rel_tol = rel_tol;
        self
    }

    /// Set maximum step budget.
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.config.max_steps = max_steps;
        self
    }

    /// Set an explicit initial step size.
    #[must_use]
    pub const fn with_init_step(mut self, init_step: f64) -> Self {
        self.config.init_step = Some(init_step);
        self
    }

    /// Set minimum step size floor.
    #[must_use]
    pub const fn with_min_step(mut self, min_step: f64) -> Self {
        self.config.min_step = min_step;
        self
    }

    /// Set maximum step size cap.
    #[must_use]
    pub const fn with_max_step(mut self, max_step: f64) -> Self {
        self.config.max_step = max_step;
        self
    }

    /// Set step-size controller safety factor.
    #[must_use]
    pub const fn with_safety(mut self, safety: f64) -> Self {
        self.config.safety = safety;
        self
    }

    /// Set minimum step shrink factor.
    #[must_use]
    pub const fn with_fac_min(mut self, fac_min: f64) -> Self {
        self.config.fac_min = fac_min;
        self
    }

    /// Set maximum step growth factor.
    #[must_use]
    pub const fn with_fac_max(mut self, fac_max: f64) -> Self {
        self.config.fac_max = fac_max;
        self
    }

    /// Control whether forward sensitivity states participate in step-size error control.
    #[must_use]
    pub const fn with_sens_in_error_control(mut self, enabled: bool) -> Self {
        self.config.sens_in_error_control = enabled;
        self
    }
}

impl ConfigBuilder for OdeConfigBuilder {
    type Config = OdeConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

// =============================================================================
// Two-Layer Differentiable ODE Traits (OdeRhs + Object-Safe OdeSystem)
// =============================================================================

/// Generic differentiable ODE right-hand side $\dot{y} = f(t, y, \theta)$.
///
/// Implementing `OdeRhs` over `S: QuadScalar` automatically implements [`OdeSystem`]
/// with exact [`Dual`]-based forward JVPs and reverse VJPs.
pub trait OdeRhs: Send + Sync {
    /// State vector dimension $d \ge 1$.
    fn state_dim(&self) -> usize;

    /// Parameter vector dimension $p \ge 0$.
    fn param_dim(&self) -> usize;

    /// Evaluate $dy/dt = f(t, y, \theta)$ into `dy`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on invalid shapes or domain violations.
    fn eval<S: QuadScalar>(&self, t: f64, y: &[S], theta: &[S], dy: &mut [S]) -> SoResult<()>;
}

/// Object-safe differentiable ODE system storing primal RHS, forward JVP, and reverse VJP.
///
/// Implemented automatically for every type implementing [`OdeRhs`]. Large-state systems
/// may also implement `OdeSystem` directly to supply an $O(1)$-pass analytic reverse VJP.
pub trait OdeSystem: Send + Sync {
    /// State vector dimension $d \ge 1$.
    fn state_dim(&self) -> usize;

    /// Parameter vector dimension $p \ge 0$.
    fn param_dim(&self) -> usize;

    /// Evaluate primal $\dot{y} = f(t, y, \theta)$ into `dy`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on domain or numerical failures.
    fn rhs_f64(&self, t: f64, y: &[f64], theta: &[f64], dy: &mut [f64]) -> SoResult<()>;

    /// Evaluate both primal $f(t, y, \theta)$ into `dy` and directional derivative
    /// $(\partial_y f)\,\dot{y} + (\partial_\theta f)\,\dot{\theta}$ into `jvp`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on domain or numerical failures.
    #[allow(
        clippy::too_many_arguments,
        reason = "object-safe JVP interface borrows state, parameter, tangents, and outputs without heap allocation"
    )]
    fn rhs_jvp(
        &self,
        t: f64,
        y: &[f64],
        y_dot: &[f64],
        theta: &[f64],
        theta_dot: &[f64],
        dy: &mut [f64],
        jvp: &mut [f64],
    ) -> SoResult<()>;

    /// Evaluate vector-Jacobian products
    /// `vjp_y = (df/dy)^T * adj_y` and `vjp_theta = (df/dtheta)^T * adj_y`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on domain or numerical failures.
    fn rhs_vjp(
        &self,
        t: f64,
        y: &[f64],
        theta: &[f64],
        adj_y: &[f64],
        vjp_y: &mut [f64],
        vjp_theta: &mut [f64],
    ) -> SoResult<()>;
}

impl<R: OdeRhs> OdeSystem for R {
    fn state_dim(&self) -> usize {
        OdeRhs::state_dim(self)
    }

    fn param_dim(&self) -> usize {
        OdeRhs::param_dim(self)
    }

    fn rhs_f64(&self, t: f64, y: &[f64], theta: &[f64], dy: &mut [f64]) -> SoResult<()> {
        self.eval::<f64>(t, y, theta, dy)
    }

    fn rhs_jvp(
        &self,
        t: f64,
        y: &[f64],
        y_dot: &[f64],
        theta: &[f64],
        theta_dot: &[f64],
        dy: &mut [f64],
        jvp: &mut [f64],
    ) -> SoResult<()> {
        let d = self.state_dim();
        let p = self.param_dim();
        let mut y_dual = Vec::with_capacity(d);
        for i in 0..d {
            y_dual.push(Dual::new(y[i], y_dot[i]));
        }
        let mut theta_dual = Vec::with_capacity(p);
        for k in 0..p {
            theta_dual.push(Dual::new(theta[k], theta_dot[k]));
        }
        let mut dy_dual = vec![Dual::constant(0.0); d];
        self.eval::<Dual>(t, &y_dual, &theta_dual, &mut dy_dual)?;
        for i in 0..d {
            dy[i] = dy_dual[i].val;
            jvp[i] = dy_dual[i].deriv;
        }
        Ok(())
    }

    fn rhs_vjp(
        &self,
        t: f64,
        y: &[f64],
        theta: &[f64],
        adj_y: &[f64],
        vjp_y: &mut [f64],
        vjp_theta: &mut [f64],
    ) -> SoResult<()> {
        let d = self.state_dim();
        let p = self.param_dim();
        let mut y_dual: Vec<Dual> = y.iter().map(|&v| Dual::constant(v)).collect();
        let mut theta_dual: Vec<Dual> = theta.iter().map(|&v| Dual::constant(v)).collect();
        let mut dy_dual = vec![Dual::constant(0.0); d];

        for j in 0..d {
            y_dual[j].deriv = 1.0;
            self.eval::<Dual>(t, &y_dual, &theta_dual, &mut dy_dual)?;
            let mut acc = 0.0_f64;
            for i in 0..d {
                acc += adj_y[i] * dy_dual[i].deriv;
            }
            vjp_y[j] = acc;
            y_dual[j].deriv = 0.0;
        }

        for k in 0..p {
            theta_dual[k].deriv = 1.0;
            self.eval::<Dual>(t, &y_dual, &theta_dual, &mut dy_dual)?;
            let mut acc = 0.0_f64;
            for i in 0..d {
                acc += adj_y[i] * dy_dual[i].deriv;
            }
            vjp_theta[k] = acc;
            theta_dual[k].deriv = 0.0;
        }
        Ok(())
    }
}

// =============================================================================
// Dense Trajectory & Solution Output Types
// =============================================================================

/// Dense 4th-order Shampine `CONTD5` Hermite-interpolated ODE trajectory storing
/// $5 d$ contiguous floats per accepted forward step.
#[derive(Debug, Clone)]
pub struct OdeTrajectory {
    state_dim: usize,
    t0: f64,
    t_end: f64,
    t_knots: Vec<f64>,
    dense_coeffs: Vec<f64>,
    y_end: Vec<f64>,
    n_steps: usize,
    n_rejected: usize,
    n_rhs_evals: usize,
}

impl OdeTrajectory {
    pub(crate) fn empty(state_dim: usize) -> Self {
        Self {
            state_dim,
            t0: 0.0,
            t_end: 0.0,
            t_knots: Vec::new(),
            dense_coeffs: Vec::new(),
            y_end: vec![0.0_f64; state_dim],
            n_steps: 0,
            n_rejected: 0,
            n_rhs_evals: 0,
        }
    }

    fn reset(&mut self, state_dim: usize, t0: f64, t_end: f64) {
        self.state_dim = state_dim;
        self.t0 = t0;
        self.t_end = t_end;
        self.t_knots.clear();
        self.t_knots.push(t0);
        self.dense_coeffs.clear();
        self.y_end.resize(state_dim, 0.0);
        self.n_steps = 0;
        self.n_rejected = 0;
        self.n_rhs_evals = 0;
    }

    /// State vector dimension $d$.
    #[inline]
    #[must_use]
    pub const fn state_dim(&self) -> usize {
        self.state_dim
    }

    /// Initial time $t_0$.
    #[inline]
    #[must_use]
    pub const fn t0(&self) -> f64 {
        self.t0
    }

    /// Final integrated time $t_{\text{end}}$.
    #[inline]
    #[must_use]
    pub const fn t_end(&self) -> f64 {
        self.t_end
    }

    /// Accepted step time knots $t_0 < t_1 < \dots < t_N = t_{\text{end}}$.
    #[inline]
    #[must_use]
    pub fn t_knots(&self) -> &[f64] {
        &self.t_knots
    }

    /// State vector $y(t_{\text{end}})$.
    #[inline]
    #[must_use]
    pub fn y_end(&self) -> &[f64] {
        &self.y_end
    }

    /// Number of accepted DOPRI5 steps.
    #[inline]
    #[must_use]
    pub const fn n_steps(&self) -> usize {
        self.n_steps
    }

    /// Number of rejected DOPRI5 steps.
    #[inline]
    #[must_use]
    pub const fn n_rejected(&self) -> usize {
        self.n_rejected
    }

    /// Total number of forward RHS evaluations.
    #[inline]
    #[must_use]
    pub const fn n_rhs_evals(&self) -> usize {
        self.n_rhs_evals
    }

    /// Evaluate the 4th-order `CONTD5` interpolant on a known panel index in $O(d)$.
    #[inline]
    pub(crate) fn eval_panel_into(&self, panel: usize, t: f64, out: &mut [f64]) {
        let d = self.state_dim;
        let t_lo = self.t_knots[panel];
        let t_hi = self.t_knots[panel + 1];
        let h = t_hi - t_lo;
        let s = ((t - t_lo) / h).clamp(0.0, 1.0);
        let s1 = 1.0 - s;
        let base = panel * 5 * d;
        let r1 = &self.dense_coeffs[base..base + d];
        let r2 = &self.dense_coeffs[base + d..base + 2 * d];
        let r3 = &self.dense_coeffs[base + 2 * d..base + 3 * d];
        let r4 = &self.dense_coeffs[base + 3 * d..base + 4 * d];
        let r5 = &self.dense_coeffs[base + 4 * d..base + 5 * d];
        for i in 0..d {
            out[i] = r1[i] + s * (r2[i] + s1 * (r3[i] + s * (r4[i] + s1 * r5[i])));
        }
    }

    /// Evaluate $y(t)$ at any $t \in \[t_0, t_{\text{end}}\]$ into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `out.len() != self.state_dim()`, or
    /// [`SoError::InvalidInput`] / [`SoError::NonFiniteInput`] if `t` is non-finite or
    /// outside `\[t0, t_end\]`.
    pub fn eval_into(&self, t: f64, out: &mut [f64]) -> SoResult<()> {
        if out.len() != self.state_dim {
            return Err(SoError::DimensionMismatch {
                context: "OdeTrajectory::eval_into output".to_owned(),
                expected: self.state_dim,
                actual: out.len(),
            });
        }
        if !t.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "t".to_owned(),
                index: 0,
            });
        }
        let tol = 1e-12 * (self.t_end - self.t0).abs().max(1.0);
        if t < self.t0 - tol || t > self.t_end + tol {
            return Err(SoError::InvalidInput(format!(
                "OdeTrajectory::eval time {t} outside [{}, {}]",
                self.t0, self.t_end
            )));
        }
        if self.n_steps == 0 || t >= self.t_end {
            out.copy_from_slice(&self.y_end);
            return Ok(());
        }
        if t <= self.t0 {
            out.copy_from_slice(&self.dense_coeffs[..self.state_dim]);
            return Ok(());
        }
        let idx = self.t_knots.partition_point(|&tk| tk <= t);
        let panel = idx.saturating_sub(1).min(self.n_steps - 1);
        self.eval_panel_into(panel, t, out);
        Ok(())
    }

    /// Evaluate $y(t)$ at any $t \in \[t_0, t_{\text{end}}\]$, allocating a new vector.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::eval_into`].
    pub fn eval(&self, t: f64) -> SoResult<Vec<f64>> {
        let mut out = vec![0.0_f64; self.state_dim];
        self.eval_into(t, &mut out)?;
        Ok(out)
    }
}

/// Primal ODE solution at observation times `t_obs` together with its dense [`OdeTrajectory`].
#[derive(Debug, Clone)]
pub struct OdeSolution {
    /// Observation times $t_0 \le t_{\text{obs}, 0} < \dots < t_{\text{obs}, M-1}$.
    pub t_obs: Vec<f64>,
    /// State values indexed as `y_obs[obs_idx][state_idx]`.
    pub y_obs: Vec<Vec<f64>>,
    /// Continuous 4th-order Hermite trajectory over `\[t0, t_end\]`.
    pub trajectory: OdeTrajectory,
}

/// Forward sensitivity ODE solution returning states and exact Jacobians
/// $\partial y(t_m) / \partial y_0$ and $\partial y(t_m) / \partial \theta$.
#[derive(Debug, Clone)]
pub struct OdeForwardSensResult {
    /// Observation times.
    pub t_obs: Vec<f64>,
    /// State values `y_obs[obs_idx][state_idx]`.
    pub y_obs: Vec<Vec<f64>>,
    /// State-to-initial-state Jacobian matrices (`d x d`) at each observation time.
    pub dy_dy0: Vec<Mat<f64>>,
    /// State-to-parameter Jacobian matrices (`d x p`) at each observation time.
    pub dy_dtheta: Vec<Mat<f64>>,
    /// Number of accepted augmented DOPRI5 steps.
    pub n_steps: usize,
    /// Number of rejected augmented DOPRI5 steps.
    pub n_rejected: usize,
}

/// Checkpointed reverse continuous adjoint result returning observation states and
/// exact reverse gradients $\nabla_{y_0} \mathcal{L}$ and $\nabla_\theta \mathcal{L}$.
#[derive(Debug, Clone)]
pub struct OdeAdjointResult {
    /// Primal states at observation times `y_obs[obs_idx][state_idx]`.
    pub y_obs: Vec<Vec<f64>>,
    /// Gradient of scalar loss with respect to initial state $y_0$ (length $d$).
    pub grad_y0: Vec<f64>,
    /// Gradient of scalar loss with respect to ODE parameters $\theta$ (length $p$).
    pub grad_theta: Vec<f64>,
    /// Number of accepted forward DOPRI5 steps.
    pub n_forward_steps: usize,
    /// Number of accepted backward adjoint DOPRI5 steps.
    pub n_backward_steps: usize,
}

// =============================================================================
// Validation & HNW Initial Step Heuristic
// =============================================================================

pub(crate) fn validate_ode_inputs(
    state_dim: usize,
    param_dim: usize,
    t0: f64,
    y0: &[f64],
    theta: &[f64],
    t_obs: &[f64],
    config: &OdeConfig,
) -> SoResult<()> {
    config.validate()?;
    if state_dim == 0 {
        return Err(SoError::InvalidInput(
            "ODE system must have state_dim >= 1".to_owned(),
        ));
    }
    if y0.len() != state_dim {
        return Err(SoError::DimensionMismatch {
            context: "ODE initial state y0".to_owned(),
            expected: state_dim,
            actual: y0.len(),
        });
    }
    if theta.len() != param_dim {
        return Err(SoError::DimensionMismatch {
            context: "ODE parameter vector theta".to_owned(),
            expected: param_dim,
            actual: theta.len(),
        });
    }
    if !t0.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "t0".to_owned(),
            index: 0,
        });
    }
    validate_finite_slice("y0", y0)?;
    validate_finite_slice("theta", theta)?;
    validate_t_obs(t0, t_obs)
}

pub(crate) fn validate_t_obs(t0: f64, t_obs: &[f64]) -> SoResult<()> {
    if t_obs.is_empty() {
        return Err(SoError::InvalidInput(
            "ODE t_obs must contain at least one observation time".to_owned(),
        ));
    }
    validate_finite_slice("t_obs", t_obs)?;
    if t_obs[0] < t0 {
        return Err(SoError::InvalidInput(format!(
            "ODE t_obs[0] ({}) must be >= t0 ({t0})",
            t_obs[0]
        )));
    }
    for w in t_obs.windows(2) {
        if w[1] <= w[0] {
            return Err(SoError::InvalidInput(format!(
                "ODE t_obs must be strictly increasing, found {} followed by {}",
                w[0], w[1]
            )));
        }
    }
    Ok(())
}

/// RMS norm $\sqrt{\frac{1}{n}\sum_i (v_i / \text{sc}_i)^2}$.
#[inline]
fn rms_scaled(v: &[f64], sc: &[f64]) -> f64 {
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    let mut sum_sq = 0.0_f64;
    for i in 0..n {
        let r = v[i] / sc[i];
        sum_sq += r * r;
    }
    (sum_sq / (n as f64)).sqrt()
}

/// Hairer–Nørsett–Wanner `hinit` initial step heuristic over `[t0, t0 + span]`.
#[allow(
    clippy::too_many_arguments,
    reason = "HNW initial step heuristic accepts scalar tolerances, bounds, initial state/derivative, and RHS closure"
)]
fn hnw_initial_step<F>(
    t0: f64,
    span: f64,
    y0: &[f64],
    k1: &[f64],
    abs_tol: f64,
    rel_tol: f64,
    max_step: f64,
    mut eval_rhs: F,
) -> SoResult<(f64, usize)>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> SoResult<()>,
{
    let n = y0.len();
    let mut sc = vec![0.0_f64; n];
    for i in 0..n {
        sc[i] = abs_tol + rel_tol * y0[i].abs();
    }
    let d0 = rms_scaled(y0, &sc);
    let d1 = rms_scaled(k1, &sc);
    let h0_raw = if d0 < 1e-5 || d1 < 1e-5 {
        1e-6
    } else {
        0.01 * d0 / d1
    };
    let h0 = h0_raw.min(span).min(max_step);

    let mut y1 = vec![0.0_f64; n];
    for i in 0..n {
        y1[i] = y0[i] + h0 * k1[i];
    }
    let mut k2 = vec![0.0_f64; n];
    eval_rhs(t0 + h0, &y1, &mut k2)?;
    if !k2.iter().all(|v| v.is_finite()) {
        return Ok((h0.min(span).min(max_step).max(1e-12), 1));
    }

    let mut diff = vec![0.0_f64; n];
    for i in 0..n {
        diff[i] = k2[i] - k1[i];
    }
    let d2 = rms_scaled(&diff, &sc) / h0.max(f64::MIN_POSITIVE);
    let d_max = d1.max(d2);
    let h1 = if d_max <= 1e-15 {
        (1e-6_f64).max(1e-3 * h0)
    } else {
        (0.01 / d_max).powf(0.2)
    };
    let h_init = (100.0 * h0).min(h1).min(span).min(max_step);
    Ok((h_init.max(f64::MIN_POSITIVE), 1))
}

// =============================================================================
// Core Forward DOPRI5 Integrator (Recording Dense CONTD5 Checkpoints)
// =============================================================================

fn integrate_forward_into_trajectory<S: OdeSystem + ?Sized>(
    system: &S,
    t0: f64,
    y0: &[f64],
    theta: &[f64],
    t_end: f64,
    config: &OdeConfig,
    traj: &mut OdeTrajectory,
) -> SoResult<()> {
    let d = system.state_dim();
    traj.reset(d, t0, t_end);

    // 0-step fast path when t_end == t0.
    if t_end == t0 {
        traj.y_end.copy_from_slice(y0);
        return Ok(());
    }

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut y_next = vec![0.0_f64; d];
    let mut y_tmp = vec![0.0_f64; d];
    let mut k1 = vec![0.0_f64; d];
    let mut k2 = vec![0.0_f64; d];
    let mut k3 = vec![0.0_f64; d];
    let mut k4 = vec![0.0_f64; d];
    let mut k5 = vec![0.0_f64; d];
    let mut k6 = vec![0.0_f64; d];
    let mut k7 = vec![0.0_f64; d];

    system.rhs_f64(t, &y, theta, &mut k1)?;
    traj.n_rhs_evals += 1;
    if !k1.iter().all(|v| v.is_finite()) {
        return Err(SoError::NumericalInstability(
            "ode_rk45: non-finite initial RHS derivative".to_owned(),
        ));
    }

    let span = t_end - t0;
    let mut h = match config.init_step {
        Some(h0) => h0.min(span).min(config.max_step),
        None => {
            let (h_est, extra_evals) = hnw_initial_step(
                t0,
                span,
                &y,
                &k1,
                config.abs_tol,
                config.rel_tol,
                config.max_step,
                |ti, yi, out| system.rhs_f64(ti, yi, theta, out),
            )?;
            traj.n_rhs_evals += extra_evals;
            h_est
        }
    };

    let mut err_prev = 1e-4_f64;
    let mut last_rejected = false;
    let mut total_iters = 0usize;

    while t < t_end {
        total_iters += 1;
        if total_iters > config.max_steps {
            return Err(SoError::ConvergenceFailure {
                algorithm: "ode_rk45".to_owned(),
                iterations: total_iters,
                detail: format!(
                    "exceeded max_steps ({}) at t={t:.6e} before reaching t_end={t_end:.6e}",
                    config.max_steps
                ),
            });
        }

        let rem = t_end - t;
        let hit_end = h >= rem || (rem - h) <= 1e-14 * rem.abs().max(t_end.abs()).max(1.0);
        let h_cur = if hit_end { rem } else { h };
        if !h_cur.is_finite() || (!hit_end && h_cur < config.min_step) {
            return Err(SoError::NumericalInstability(format!(
                "ode_rk45: step size collapsed to {h_cur:.3e} at t={t:.6e}"
            )));
        }

        // Stage 2
        for i in 0..d {
            y_tmp[i] = y[i] + h_cur * A21 * k1[i];
        }
        system.rhs_f64(t + C2 * h_cur, &y_tmp, theta, &mut k2)?;

        // Stage 3
        for i in 0..d {
            y_tmp[i] = y[i] + h_cur * (A31 * k1[i] + A32 * k2[i]);
        }
        system.rhs_f64(t + C3 * h_cur, &y_tmp, theta, &mut k3)?;

        // Stage 4
        for i in 0..d {
            y_tmp[i] = y[i] + h_cur * (A41 * k1[i] + A42 * k2[i] + A43 * k3[i]);
        }
        system.rhs_f64(t + C4 * h_cur, &y_tmp, theta, &mut k4)?;

        // Stage 5
        for i in 0..d {
            y_tmp[i] = y[i] + h_cur * (A51 * k1[i] + A52 * k2[i] + A53 * k3[i] + A54 * k4[i]);
        }
        system.rhs_f64(t + C5 * h_cur, &y_tmp, theta, &mut k5)?;

        // Stage 6
        for i in 0..d {
            y_tmp[i] = y[i]
                + h_cur * (A61 * k1[i] + A62 * k2[i] + A63 * k3[i] + A64 * k4[i] + A65 * k5[i]);
        }
        system.rhs_f64(t + h_cur, &y_tmp, theta, &mut k6)?;

        // Stage 7 (5th-order candidate y_next + FSAL k7)
        for i in 0..d {
            y_next[i] = y[i]
                + h_cur * (A71 * k1[i] + A73 * k3[i] + A74 * k4[i] + A75 * k5[i] + A76 * k6[i]);
        }
        let t_next = if hit_end { t_end } else { t + h_cur };
        system.rhs_f64(t_next, &y_next, theta, &mut k7)?;
        traj.n_rhs_evals += 6;

        // Check finiteness & compute weighted RMS error norm
        let mut all_finite = true;
        let mut err_sq = 0.0_f64;
        for i in 0..d {
            let yi_n = y_next[i];
            let k7i = k7[i];
            if !yi_n.is_finite() || !k7i.is_finite() {
                all_finite = false;
                break;
            }
            let err_i =
                h_cur * (E1 * k1[i] + E3 * k3[i] + E4 * k4[i] + E5 * k5[i] + E6 * k6[i] + E7 * k7i);
            if !err_i.is_finite() {
                all_finite = false;
                break;
            }
            let sc = config.abs_tol + config.rel_tol * y[i].abs().max(yi_n.abs());
            let r = err_i / sc;
            err_sq += r * r;
        }
        let err_norm = if all_finite {
            (err_sq / (d as f64)).sqrt()
        } else {
            f64::INFINITY
        };

        if all_finite && err_norm <= 1.0 {
            // Accept step and store 5*d CONTD5 dense interpolation coefficients.
            let base = traj.dense_coeffs.len();
            traj.dense_coeffs.resize(base + 5 * d, 0.0);
            for i in 0..d {
                let r1 = y[i];
                let r2 = y_next[i] - r1;
                let r3 = h_cur * k1[i] - r2;
                let r4 = r2 - r3 - h_cur * k7[i];
                let r5 = h_cur
                    * (D1 * k1[i] + D3 * k3[i] + D4 * k4[i] + D5 * k5[i] + D6 * k6[i] + D7 * k7[i]);
                traj.dense_coeffs[base + i] = r1;
                traj.dense_coeffs[base + d + i] = r2;
                traj.dense_coeffs[base + 2 * d + i] = r3;
                traj.dense_coeffs[base + 3 * d + i] = r4;
                traj.dense_coeffs[base + 4 * d + i] = r5;
            }
            traj.t_knots.push(t_next);
            traj.n_steps += 1;

            t = t_next;
            std::mem::swap(&mut y, &mut y_next);
            std::mem::swap(&mut k1, &mut k7);

            // PI controller update
            let e_n = err_norm.max(1e-10);
            let fac_max_eff = if last_rejected { 1.0 } else { config.fac_max };
            let fac = (config.safety * e_n.powf(-PI_ALPHA) * err_prev.powf(PI_BETA))
                .clamp(config.fac_min, fac_max_eff);
            h = (h_cur * fac).min(config.max_step);
            err_prev = e_n;
            last_rejected = false;
        } else {
            traj.n_rejected += 1;
            let fac = if err_norm.is_finite() && err_norm > 0.0 {
                (config.safety * err_norm.powf(-0.2)).max(config.fac_min)
            } else {
                config.fac_min
            };
            h = h_cur * fac;
            last_rejected = true;
        }
    }

    traj.y_end.copy_from_slice(&y);
    Ok(())
}

/// Integrate the ODE $\dot{y} = f(t, y, \theta)$ from `(t0, y0)` across observation times
/// `t_obs` using explicit 7-stage FSAL Dormand–Prince RK45 with 4th-order `CONTD5` dense
/// interpolation.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`],
/// [`SoError::NonFiniteInput`], [`SoError::NumericalInstability`], or
/// [`SoError::ConvergenceFailure`] on invalid inputs or integration failure.
pub fn ode_rk45<S: OdeSystem + ?Sized>(
    system: &S,
    t0: f64,
    y0: &[f64],
    theta: &[f64],
    t_obs: &[f64],
    config: &OdeConfig,
) -> SoResult<OdeSolution> {
    let d = system.state_dim();
    let p = system.param_dim();
    validate_ode_inputs(d, p, t0, y0, theta, t_obs, config)?;

    let t_end = t_obs[t_obs.len() - 1];
    let mut traj = OdeTrajectory::empty(d);
    integrate_forward_into_trajectory(system, t0, y0, theta, t_end, config, &mut traj)?;

    let mut y_obs = Vec::with_capacity(t_obs.len());
    for &tm in t_obs {
        y_obs.push(traj.eval(tm)?);
    }

    Ok(OdeSolution {
        t_obs: t_obs.to_vec(),
        y_obs,
        trajectory: traj,
    })
}

// =============================================================================
// Forward Sensitivity Integration (y, dy/dy0, dy/dtheta)
// =============================================================================

/// Evaluate the coupled augmented forward-sensitivity RHS of dimension $d(1 + d + p)$.
#[allow(
    clippy::too_many_arguments,
    reason = "reuses pre-allocated sensitivity tangent and scratch slices across DOPRI5 stages"
)]
fn eval_forward_sens_rhs<S: OdeSystem + ?Sized>(
    system: &S,
    t: f64,
    z: &[f64],
    theta: &[f64],
    dz: &mut [f64],
    zero_theta_dot: &[f64],
    unit_theta_dot: &mut [f64],
    dy_scratch: &mut [f64],
) -> SoResult<()> {
    let d = system.state_dim();
    let p = system.param_dim();
    let y = &z[..d];

    system.rhs_f64(t, y, theta, &mut dz[..d])?;

    // Columns j = 0..d: S_{y0, j} solves dS/dt = (df/dy) * S_{y0, j}
    for j in 0..d {
        let off = d * (1 + j);
        let y_dot = &z[off..off + d];
        let jvp_out = &mut dz[off..off + d];
        system.rhs_jvp(t, y, y_dot, theta, zero_theta_dot, dy_scratch, jvp_out)?;
    }

    // Columns k = 0..p: S_{theta, k} solves dS/dt = (df/dy) * S_{theta, k} + df/dtheta_k
    for k in 0..p {
        let off = d * (1 + d + k);
        let y_dot = &z[off..off + d];
        let jvp_out = &mut dz[off..off + d];
        unit_theta_dot[k] = 1.0;
        let res = system.rhs_jvp(t, y, y_dot, theta, unit_theta_dot, dy_scratch, jvp_out);
        unit_theta_dot[k] = 0.0;
        res?;
    }
    Ok(())
}

/// Integrate the ODE together with exact forward sensitivity equations for both
/// $\partial y(t) / \partial y_0$ and $\partial y(t) / \partial \theta$ using DOPRI5
/// and 4th-order `CONTD5` dense interpolation.
///
/// # Errors
///
/// Returns validation, numerical instability, or convergence errors on invalid inputs
/// or failed integration.
pub fn ode_rk45_forward_sens<S: OdeSystem + ?Sized>(
    system: &S,
    t0: f64,
    y0: &[f64],
    theta: &[f64],
    t_obs: &[f64],
    config: &OdeConfig,
) -> SoResult<OdeForwardSensResult> {
    let d = system.state_dim();
    let p = system.param_dim();
    validate_ode_inputs(d, p, t0, y0, theta, t_obs, config)?;

    let m = t_obs.len();
    let t_end = t_obs[m - 1];

    // 0-step fast path when t_obs == [t0].
    if t_end == t0 {
        let dy_dy0 = vec![Mat::<f64>::identity(d, d)];
        let dy_dtheta = vec![Mat::<f64>::zeros(d, p)];
        return Ok(OdeForwardSensResult {
            t_obs: t_obs.to_vec(),
            y_obs: vec![y0.to_vec()],
            dy_dy0,
            dy_dtheta,
            n_steps: 0,
            n_rejected: 0,
        });
    }

    let n_aug = d * (1 + d + p);
    let err_dim = if config.sens_in_error_control {
        n_aug
    } else {
        d
    };

    let mut z = vec![0.0_f64; n_aug];
    z[..d].copy_from_slice(y0);
    for j in 0..d {
        z[d * (1 + j) + j] = 1.0;
    }

    let zero_theta_dot = vec![0.0_f64; p];
    let mut unit_theta_dot = vec![0.0_f64; p];
    let mut dy_scratch = vec![0.0_f64; d];

    let mut z_next = vec![0.0_f64; n_aug];
    let mut z_tmp = vec![0.0_f64; n_aug];
    let mut k1 = vec![0.0_f64; n_aug];
    let mut k2 = vec![0.0_f64; n_aug];
    let mut k3 = vec![0.0_f64; n_aug];
    let mut k4 = vec![0.0_f64; n_aug];
    let mut k5 = vec![0.0_f64; n_aug];
    let mut k6 = vec![0.0_f64; n_aug];
    let mut k7 = vec![0.0_f64; n_aug];

    eval_forward_sens_rhs(
        system,
        t0,
        &z,
        theta,
        &mut k1,
        &zero_theta_dot,
        &mut unit_theta_dot,
        &mut dy_scratch,
    )?;
    if !k1.iter().all(|v| v.is_finite()) {
        return Err(SoError::NumericalInstability(
            "ode_rk45_forward_sens: non-finite initial augmented derivative".to_owned(),
        ));
    }

    let span = t_end - t0;
    let mut h = match config.init_step {
        Some(h0) => h0.min(span).min(config.max_step),
        None => {
            let (h_est, _) = hnw_initial_step(
                t0,
                span,
                &z[..err_dim],
                &k1[..err_dim],
                config.abs_tol,
                config.rel_tol,
                config.max_step,
                |ti, yi_sub, out_sub| {
                    let mut z_probe = z.clone();
                    z_probe[..err_dim].copy_from_slice(yi_sub);
                    let mut dz_probe = vec![0.0_f64; n_aug];
                    eval_forward_sens_rhs(
                        system,
                        ti,
                        &z_probe,
                        theta,
                        &mut dz_probe,
                        &zero_theta_dot,
                        &mut unit_theta_dot,
                        &mut dy_scratch,
                    )?;
                    out_sub.copy_from_slice(&dz_probe[..err_dim]);
                    Ok(())
                },
            )?;
            h_est
        }
    };

    let mut y_obs = Vec::with_capacity(m);
    let mut dy_dy0 = Vec::with_capacity(m);
    let mut dy_dtheta = Vec::with_capacity(m);
    let mut obs_idx = 0usize;

    // Helper closure to unpack an augmented vector z_at into observation outputs.
    let unpack_obs = |z_at: &[f64],
                      y_obs: &mut Vec<Vec<f64>>,
                      dy_dy0: &mut Vec<Mat<f64>>,
                      dy_dtheta: &mut Vec<Mat<f64>>| {
        y_obs.push(z_at[..d].to_vec());
        let mut j_y0 = Mat::<f64>::zeros(d, d);
        for j in 0..d {
            let off = d * (1 + j);
            for i in 0..d {
                j_y0[(i, j)] = z_at[off + i];
            }
        }
        dy_dy0.push(j_y0);
        let mut j_th = Mat::<f64>::zeros(d, p);
        for k in 0..p {
            let off = d * (1 + d + k);
            for i in 0..d {
                j_th[(i, k)] = z_at[off + i];
            }
        }
        dy_dtheta.push(j_th);
    };

    if t_obs[0] == t0 {
        unpack_obs(&z, &mut y_obs, &mut dy_dy0, &mut dy_dtheta);
        obs_idx += 1;
    }

    let mut t = t0;
    let mut err_prev = 1e-4_f64;
    let mut last_rejected = false;
    let mut n_steps = 0usize;
    let mut n_rejected = 0usize;
    let mut total_iters = 0usize;
    let mut z_interp = vec![0.0_f64; n_aug];

    while t < t_end {
        total_iters += 1;
        if total_iters > config.max_steps {
            return Err(SoError::ConvergenceFailure {
                algorithm: "ode_rk45_forward_sens".to_owned(),
                iterations: total_iters,
                detail: format!(
                    "exceeded max_steps ({}) at t={t:.6e} before reaching t_end={t_end:.6e}",
                    config.max_steps
                ),
            });
        }

        let rem = t_end - t;
        let hit_end = h >= rem || (rem - h) <= 1e-14 * rem.abs().max(t_end.abs()).max(1.0);
        let h_cur = if hit_end { rem } else { h };
        if !h_cur.is_finite() || (!hit_end && h_cur < config.min_step) {
            return Err(SoError::NumericalInstability(format!(
                "ode_rk45_forward_sens: step size collapsed to {h_cur:.3e} at t={t:.6e}"
            )));
        }

        for i in 0..n_aug {
            z_tmp[i] = z[i] + h_cur * A21 * k1[i];
        }
        eval_forward_sens_rhs(
            system,
            t + C2 * h_cur,
            &z_tmp,
            theta,
            &mut k2,
            &zero_theta_dot,
            &mut unit_theta_dot,
            &mut dy_scratch,
        )?;

        for i in 0..n_aug {
            z_tmp[i] = z[i] + h_cur * (A31 * k1[i] + A32 * k2[i]);
        }
        eval_forward_sens_rhs(
            system,
            t + C3 * h_cur,
            &z_tmp,
            theta,
            &mut k3,
            &zero_theta_dot,
            &mut unit_theta_dot,
            &mut dy_scratch,
        )?;

        for i in 0..n_aug {
            z_tmp[i] = z[i] + h_cur * (A41 * k1[i] + A42 * k2[i] + A43 * k3[i]);
        }
        eval_forward_sens_rhs(
            system,
            t + C4 * h_cur,
            &z_tmp,
            theta,
            &mut k4,
            &zero_theta_dot,
            &mut unit_theta_dot,
            &mut dy_scratch,
        )?;

        for i in 0..n_aug {
            z_tmp[i] = z[i] + h_cur * (A51 * k1[i] + A52 * k2[i] + A53 * k3[i] + A54 * k4[i]);
        }
        eval_forward_sens_rhs(
            system,
            t + C5 * h_cur,
            &z_tmp,
            theta,
            &mut k5,
            &zero_theta_dot,
            &mut unit_theta_dot,
            &mut dy_scratch,
        )?;

        for i in 0..n_aug {
            z_tmp[i] = z[i]
                + h_cur * (A61 * k1[i] + A62 * k2[i] + A63 * k3[i] + A64 * k4[i] + A65 * k5[i]);
        }
        eval_forward_sens_rhs(
            system,
            t + h_cur,
            &z_tmp,
            theta,
            &mut k6,
            &zero_theta_dot,
            &mut unit_theta_dot,
            &mut dy_scratch,
        )?;

        for i in 0..n_aug {
            z_next[i] = z[i]
                + h_cur * (A71 * k1[i] + A73 * k3[i] + A74 * k4[i] + A75 * k5[i] + A76 * k6[i]);
        }
        let t_next = if hit_end { t_end } else { t + h_cur };
        eval_forward_sens_rhs(
            system,
            t_next,
            &z_next,
            theta,
            &mut k7,
            &zero_theta_dot,
            &mut unit_theta_dot,
            &mut dy_scratch,
        )?;

        let mut all_finite = true;
        let mut err_sq = 0.0_f64;
        for i in 0..n_aug {
            let zn = z_next[i];
            let k7i = k7[i];
            if !zn.is_finite() || !k7i.is_finite() {
                all_finite = false;
                break;
            }
            if i < err_dim {
                let err_i = h_cur
                    * (E1 * k1[i] + E3 * k3[i] + E4 * k4[i] + E5 * k5[i] + E6 * k6[i] + E7 * k7i);
                if !err_i.is_finite() {
                    all_finite = false;
                    break;
                }
                let sc = config.abs_tol + config.rel_tol * z[i].abs().max(zn.abs());
                let r = err_i / sc;
                err_sq += r * r;
            }
        }
        let err_norm = if all_finite {
            (err_sq / (err_dim as f64)).sqrt()
        } else {
            f64::INFINITY
        };

        if all_finite && err_norm <= 1.0 {
            // Interpolate any observation times falling in (t, t_next] using CONTD5.
            while obs_idx < m && t_obs[obs_idx] <= t_next {
                let tm = t_obs[obs_idx];
                if tm == t_next {
                    unpack_obs(&z_next, &mut y_obs, &mut dy_dy0, &mut dy_dtheta);
                } else {
                    let s = ((tm - t) / h_cur).clamp(0.0, 1.0);
                    let s1 = 1.0 - s;
                    for i in 0..n_aug {
                        let r1 = z[i];
                        let r2 = z_next[i] - r1;
                        let r3 = h_cur * k1[i] - r2;
                        let r4 = r2 - r3 - h_cur * k7[i];
                        let r5 = h_cur
                            * (D1 * k1[i]
                                + D3 * k3[i]
                                + D4 * k4[i]
                                + D5 * k5[i]
                                + D6 * k6[i]
                                + D7 * k7[i]);
                        z_interp[i] = r1 + s * (r2 + s1 * (r3 + s * (r4 + s1 * r5)));
                    }
                    unpack_obs(&z_interp, &mut y_obs, &mut dy_dy0, &mut dy_dtheta);
                }
                obs_idx += 1;
            }

            n_steps += 1;
            t = t_next;
            std::mem::swap(&mut z, &mut z_next);
            std::mem::swap(&mut k1, &mut k7);

            let e_n = err_norm.max(1e-10);
            let fac_max_eff = if last_rejected { 1.0 } else { config.fac_max };
            let fac = (config.safety * e_n.powf(-PI_ALPHA) * err_prev.powf(PI_BETA))
                .clamp(config.fac_min, fac_max_eff);
            h = (h_cur * fac).min(config.max_step);
            err_prev = e_n;
            last_rejected = false;
        } else {
            n_rejected += 1;
            let fac = if err_norm.is_finite() && err_norm > 0.0 {
                (config.safety * err_norm.powf(-0.2)).max(config.fac_min)
            } else {
                config.fac_min
            };
            h = h_cur * fac;
            last_rejected = true;
        }
    }

    Ok(OdeForwardSensResult {
        t_obs: t_obs.to_vec(),
        y_obs,
        dy_dy0,
        dy_dtheta,
        n_steps,
        n_rejected,
    })
}

// =============================================================================
// Checkpointed Reverse Continuous Adjoint (Replays Forward CONTD5 Panels!)
// =============================================================================

/// Scratch buffers for backward adjoint DOPRI5 integration across merged panels.
struct AdjointScratch {
    y_state: Vec<f64>,
    aug: Vec<f64>,
    aug_next: Vec<f64>,
    aug_tmp: Vec<f64>,
    k1: Vec<f64>,
    k2: Vec<f64>,
    k3: Vec<f64>,
    k4: Vec<f64>,
    k5: Vec<f64>,
    k6: Vec<f64>,
    k7: Vec<f64>,
}

impl AdjointScratch {
    fn new(d: usize, p: usize) -> Self {
        let n_aug = d + p;
        Self {
            y_state: vec![0.0_f64; d],
            aug: vec![0.0_f64; n_aug],
            aug_next: vec![0.0_f64; n_aug],
            aug_tmp: vec![0.0_f64; n_aug],
            k1: vec![0.0_f64; n_aug],
            k2: vec![0.0_f64; n_aug],
            k3: vec![0.0_f64; n_aug],
            k4: vec![0.0_f64; n_aug],
            k5: vec![0.0_f64; n_aug],
            k6: vec![0.0_f64; n_aug],
            k7: vec![0.0_f64; n_aug],
        }
    }
}

/// Evaluate backward-displacement adjoint RHS at $u \in \[0, \tau_{\text{hi}} - \tau_{\text{lo}}\]$
/// inside a single forward Hermite panel:
/// $da/du = +(\partial_y f(\tau_{\text{hi}} - u, y_{\text{dense}}, \theta))^\top a$,
/// $dg_\theta/du = +(\partial_\theta f(\tau_{\text{hi}} - u, y_{\text{dense}}, \theta))^\top a$.
#[allow(
    clippy::too_many_arguments,
    reason = "zero-allocation backward adjoint RHS evaluator"
)]
fn eval_adjoint_rhs<S: OdeSystem + ?Sized>(
    system: &S,
    traj: &OdeTrajectory,
    panel: usize,
    tau_hi: f64,
    u: f64,
    aug: &[f64],
    theta: &[f64],
    y_state: &mut [f64],
    d_aug: &mut [f64],
) -> SoResult<()> {
    let d = system.state_dim();
    let tau = tau_hi - u;
    traj.eval_panel_into(panel, tau, y_state);
    let adj_y = &aug[..d];
    let (vjp_y, vjp_theta) = d_aug.split_at_mut(d);
    system.rhs_vjp(tau, y_state, theta, adj_y, vjp_y, vjp_theta)
}

/// Integrate `(a, g_theta)` across one smooth sub-interval `[tau_lo, tau_hi]` lying
/// wholly inside forward checkpoint `panel`.
#[allow(
    clippy::too_many_arguments,
    reason = "reuses adjoint scratch across merged checkpoint sub-intervals"
)]
fn integrate_adjoint_subinterval<S: OdeSystem + ?Sized>(
    system: &S,
    traj: &OdeTrajectory,
    panel: usize,
    tau_lo: f64,
    tau_hi: f64,
    theta: &[f64],
    config: &OdeConfig,
    sc: &mut AdjointScratch,
    total_bwd_steps: &mut usize,
) -> SoResult<()> {
    let span = tau_hi - tau_lo;
    if span <= 0.0 {
        return Ok(());
    }
    let n_aug = sc.aug.len();
    let mut u = 0.0_f64;

    eval_adjoint_rhs(
        system,
        traj,
        panel,
        tau_hi,
        0.0,
        &sc.aug,
        theta,
        &mut sc.y_state,
        &mut sc.k1,
    )?;
    if !sc.k1.iter().all(|v| v.is_finite()) {
        return Err(SoError::NumericalInstability(
            "ode_rk45_adjoint: non-finite backward adjoint RHS".to_owned(),
        ));
    }

    // Start with the sub-interval width (capped by max_step) because forward panels are
    // already adapted to the solution timescale.
    let mut h = span.min(config.max_step);
    let mut err_prev = 1e-4_f64;
    let mut last_rejected = false;

    while u < span {
        *total_bwd_steps += 1;
        if *total_bwd_steps > config.max_steps {
            return Err(SoError::ConvergenceFailure {
                algorithm: "ode_rk45_adjoint".to_owned(),
                iterations: *total_bwd_steps,
                detail: format!(
                    "backward adjoint exceeded max_steps ({}) at tau={:.6e}",
                    config.max_steps,
                    tau_hi - u
                ),
            });
        }

        let rem = span - u;
        let hit_end = h >= rem || (rem - h) <= 1e-14 * rem.abs().max(span).max(1.0);
        let h_cur = if hit_end { rem } else { h };
        if !h_cur.is_finite() || (!hit_end && h_cur < config.min_step) {
            return Err(SoError::NumericalInstability(format!(
                "ode_rk45_adjoint: backward step size collapsed to {h_cur:.3e} at tau={:.6e}",
                tau_hi - u
            )));
        }

        for i in 0..n_aug {
            sc.aug_tmp[i] = sc.aug[i] + h_cur * A21 * sc.k1[i];
        }
        eval_adjoint_rhs(
            system,
            traj,
            panel,
            tau_hi,
            u + C2 * h_cur,
            &sc.aug_tmp,
            theta,
            &mut sc.y_state,
            &mut sc.k2,
        )?;

        for i in 0..n_aug {
            sc.aug_tmp[i] = sc.aug[i] + h_cur * (A31 * sc.k1[i] + A32 * sc.k2[i]);
        }
        eval_adjoint_rhs(
            system,
            traj,
            panel,
            tau_hi,
            u + C3 * h_cur,
            &sc.aug_tmp,
            theta,
            &mut sc.y_state,
            &mut sc.k3,
        )?;

        for i in 0..n_aug {
            sc.aug_tmp[i] = sc.aug[i] + h_cur * (A41 * sc.k1[i] + A42 * sc.k2[i] + A43 * sc.k3[i]);
        }
        eval_adjoint_rhs(
            system,
            traj,
            panel,
            tau_hi,
            u + C4 * h_cur,
            &sc.aug_tmp,
            theta,
            &mut sc.y_state,
            &mut sc.k4,
        )?;

        for i in 0..n_aug {
            sc.aug_tmp[i] = sc.aug[i]
                + h_cur * (A51 * sc.k1[i] + A52 * sc.k2[i] + A53 * sc.k3[i] + A54 * sc.k4[i]);
        }
        eval_adjoint_rhs(
            system,
            traj,
            panel,
            tau_hi,
            u + C5 * h_cur,
            &sc.aug_tmp,
            theta,
            &mut sc.y_state,
            &mut sc.k5,
        )?;

        for i in 0..n_aug {
            sc.aug_tmp[i] = sc.aug[i]
                + h_cur
                    * (A61 * sc.k1[i]
                        + A62 * sc.k2[i]
                        + A63 * sc.k3[i]
                        + A64 * sc.k4[i]
                        + A65 * sc.k5[i]);
        }
        eval_adjoint_rhs(
            system,
            traj,
            panel,
            tau_hi,
            u + h_cur,
            &sc.aug_tmp,
            theta,
            &mut sc.y_state,
            &mut sc.k6,
        )?;

        for i in 0..n_aug {
            sc.aug_next[i] = sc.aug[i]
                + h_cur
                    * (A71 * sc.k1[i]
                        + A73 * sc.k3[i]
                        + A74 * sc.k4[i]
                        + A75 * sc.k5[i]
                        + A76 * sc.k6[i]);
        }
        let u_next = if hit_end { span } else { u + h_cur };
        eval_adjoint_rhs(
            system,
            traj,
            panel,
            tau_hi,
            u_next,
            &sc.aug_next,
            theta,
            &mut sc.y_state,
            &mut sc.k7,
        )?;

        let mut all_finite = true;
        let mut err_sq = 0.0_f64;
        for i in 0..n_aug {
            let an = sc.aug_next[i];
            let k7i = sc.k7[i];
            if !an.is_finite() || !k7i.is_finite() {
                all_finite = false;
                break;
            }
            let err_i = h_cur
                * (E1 * sc.k1[i]
                    + E3 * sc.k3[i]
                    + E4 * sc.k4[i]
                    + E5 * sc.k5[i]
                    + E6 * sc.k6[i]
                    + E7 * k7i);
            if !err_i.is_finite() {
                all_finite = false;
                break;
            }
            let scale = config.abs_tol + config.rel_tol * sc.aug[i].abs().max(an.abs());
            let r = err_i / scale;
            err_sq += r * r;
        }
        let err_norm = if all_finite {
            (err_sq / (n_aug as f64)).sqrt()
        } else {
            f64::INFINITY
        };

        if all_finite && err_norm <= 1.0 {
            u = u_next;
            std::mem::swap(&mut sc.aug, &mut sc.aug_next);
            std::mem::swap(&mut sc.k1, &mut sc.k7);

            let e_n = err_norm.max(1e-10);
            let fac_max_eff = if last_rejected { 1.0 } else { config.fac_max };
            let fac = (config.safety * e_n.powf(-PI_ALPHA) * err_prev.powf(PI_BETA))
                .clamp(config.fac_min, fac_max_eff);
            h = (h_cur * fac).min(config.max_step);
            err_prev = e_n;
            last_rejected = false;
        } else {
            let fac = if err_norm.is_finite() && err_norm > 0.0 {
                (config.safety * err_norm.powf(-0.2)).max(config.fac_min)
            } else {
                config.fac_min
            };
            h = h_cur * fac;
            last_rejected = true;
        }
    }

    Ok(())
}

/// Internal checkpointed backward adjoint sweep from a pre-computed forward [`OdeTrajectory`]
/// and flattened observation adjoints `adj_y_obs_flat` (`M * d`).
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-copy adjoint sweep shared by ode_rk45_adjoint and CompiledGraph"
)]
pub(crate) fn run_adjoint_from_trajectory<S: OdeSystem + ?Sized>(
    system: &S,
    traj: &OdeTrajectory,
    theta: &[f64],
    t_obs: &[f64],
    adj_y_obs_flat: &[f64],
    config: &OdeConfig,
    grad_y0_out: &mut [f64],
    grad_theta_out: &mut [f64],
) -> SoResult<usize> {
    let d = system.state_dim();
    let p = system.param_dim();
    let m = t_obs.len();

    // 0-step fast path when t_obs == [t0].
    if traj.n_steps == 0 {
        grad_y0_out.copy_from_slice(&adj_y_obs_flat[..d]);
        grad_theta_out.fill(0.0);
        return Ok(0);
    }

    let mut sc = AdjointScratch::new(d, p);
    let last_off = (m - 1) * d;
    sc.aug[..d].copy_from_slice(&adj_y_obs_flat[last_off..last_off + d]);
    sc.aug[d..].fill(0.0);

    let mut obs_ptr = m - 1;
    let mut bwd_steps = 0usize;

    // Walk forward panels in reverse order, splitting at any observation times inside each panel.
    for panel in (0..traj.n_steps).rev() {
        let p_lo = traj.t_knots[panel];
        let p_hi = traj.t_knots[panel + 1];
        let mut cur_hi = p_hi;

        while obs_ptr > 0 && t_obs[obs_ptr - 1] >= p_lo {
            obs_ptr -= 1;
            let t_m = t_obs[obs_ptr];
            if t_m < cur_hi {
                integrate_adjoint_subinterval(
                    system,
                    traj,
                    panel,
                    t_m,
                    cur_hi,
                    theta,
                    config,
                    &mut sc,
                    &mut bwd_steps,
                )?;
                cur_hi = t_m;
            }
            // Exact adjoint jump a(t_m^-) = a(t_m^+) + y_bar_m.
            let off = obs_ptr * d;
            for i in 0..d {
                sc.aug[i] += adj_y_obs_flat[off + i];
            }
        }

        if cur_hi > p_lo {
            integrate_adjoint_subinterval(
                system,
                traj,
                panel,
                p_lo,
                cur_hi,
                theta,
                config,
                &mut sc,
                &mut bwd_steps,
            )?;
        }
    }

    grad_y0_out.copy_from_slice(&sc.aug[..d]);
    grad_theta_out.copy_from_slice(&sc.aug[d..]);
    Ok(bwd_steps)
}

/// Compute exact reverse-mode gradients $\nabla_{y_0} \mathcal{L}$ and
/// $\nabla_\theta \mathcal{L}$ via checkpointed continuous adjoint integration over
/// stored forward 4th-order `CONTD5` Hermite checkpoints.
///
/// Replays $y_{\text{dense}}(\tau)$ from forward checkpoints (never re-integrating $y$
/// backward), guaranteeing accurate gradients even for stiff or rapidly decaying systems.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`],
/// [`SoError::NonFiniteInput`], [`SoError::NumericalInstability`], or
/// [`SoError::ConvergenceFailure`] on invalid inputs or solver failures.
pub fn ode_rk45_adjoint<S: OdeSystem + ?Sized>(
    system: &S,
    t0: f64,
    y0: &[f64],
    theta: &[f64],
    t_obs: &[f64],
    adj_y_obs: &[Vec<f64>],
    config: &OdeConfig,
) -> SoResult<OdeAdjointResult> {
    let d = system.state_dim();
    let p = system.param_dim();
    validate_ode_inputs(d, p, t0, y0, theta, t_obs, config)?;

    let m = t_obs.len();
    if adj_y_obs.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "ode_rk45_adjoint adj_y_obs length".to_owned(),
            expected: m,
            actual: adj_y_obs.len(),
        });
    }
    let mut adj_flat = Vec::with_capacity(m * d);
    for (idx, row) in adj_y_obs.iter().enumerate() {
        if row.len() != d {
            return Err(SoError::DimensionMismatch {
                context: format!("ode_rk45_adjoint adj_y_obs[{idx}]"),
                expected: d,
                actual: row.len(),
            });
        }
        validate_finite_slice(&format!("adj_y_obs[{idx}]"), row)?;
        adj_flat.extend_from_slice(row);
    }

    let t_end = t_obs[m - 1];
    let mut traj = OdeTrajectory::empty(d);
    integrate_forward_into_trajectory(system, t0, y0, theta, t_end, config, &mut traj)?;

    let mut y_obs = Vec::with_capacity(m);
    for &tm in t_obs {
        y_obs.push(traj.eval(tm)?);
    }

    let mut grad_y0 = vec![0.0_f64; d];
    let mut grad_theta = vec![0.0_f64; p];
    let n_backward_steps = run_adjoint_from_trajectory(
        system,
        &traj,
        theta,
        t_obs,
        &adj_flat,
        config,
        &mut grad_y0,
        &mut grad_theta,
    )?;

    Ok(OdeAdjointResult {
        y_obs,
        grad_y0,
        grad_theta,
        n_forward_steps: traj.n_steps,
        n_backward_steps,
    })
}

// =============================================================================
// GraphBuilder / CompiledGraph Arena Specification & Reusable Eval Cache
// =============================================================================

/// Arena-stored ODE specification owned by [`crate::GraphBuilder`] and [`crate::CompiledGraph`]
/// so [`crate::graph::CompiledOp`] remains strictly `Copy` and `GraphBuilder: Debug + Clone`.
#[derive(Clone)]
pub(crate) struct OdeSpec {
    pub(crate) system: Arc<dyn OdeSystem>,
    pub(crate) t0: f64,
    pub(crate) t_obs: Vec<f64>,
    pub(crate) config: OdeConfig,
}

impl fmt::Debug for OdeSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OdeSpec")
            .field("state_dim", &self.system.state_dim())
            .field("param_dim", &self.system.param_dim())
            .field("t0", &self.t0)
            .field("n_obs", &self.t_obs.len())
            .field("config", &self.config)
            .finish()
    }
}

/// Reusable per-node ODE workspace cached inside [`crate::EvalWorkspace`] for
/// zero-reallocation leapfrog sweeps.
#[derive(Debug, Clone)]
pub(crate) struct OdeEvalCache {
    pub(crate) y0_buf: Vec<f64>,
    pub(crate) theta_buf: Vec<f64>,
    pub(crate) y_obs_flat: Vec<f64>,
    pub(crate) y_obs_adj_flat: Vec<f64>,
    pub(crate) grad_y0_buf: Vec<f64>,
    pub(crate) grad_theta_buf: Vec<f64>,
    pub(crate) trajectory: OdeTrajectory,
}

impl OdeEvalCache {
    pub(crate) fn from_spec(spec: &OdeSpec) -> Self {
        let d = spec.system.state_dim();
        let p = spec.system.param_dim();
        let m = spec.t_obs.len();
        Self {
            y0_buf: vec![0.0_f64; d],
            theta_buf: vec![0.0_f64; p],
            y_obs_flat: vec![0.0_f64; m * d],
            y_obs_adj_flat: vec![0.0_f64; m * d],
            grad_y0_buf: vec![0.0_f64; d],
            grad_theta_buf: vec![0.0_f64; p],
            trajectory: OdeTrajectory::empty(d),
        }
    }
}

pub(crate) fn ode_rk45_into_cache(spec: &OdeSpec, cache: &mut OdeEvalCache) -> SoResult<()> {
    let d = spec.system.state_dim();
    let t_end = spec.t_obs[spec.t_obs.len() - 1];
    integrate_forward_into_trajectory(
        spec.system.as_ref(),
        spec.t0,
        &cache.y0_buf,
        &cache.theta_buf,
        t_end,
        &spec.config,
        &mut cache.trajectory,
    )?;
    for (idx, &tm) in spec.t_obs.iter().enumerate() {
        let start = idx * d;
        cache
            .trajectory
            .eval_into(tm, &mut cache.y_obs_flat[start..start + d])?;
    }
    Ok(())
}

pub(crate) fn ode_rk45_adjoint_from_cache(
    spec: &OdeSpec,
    cache: &mut OdeEvalCache,
) -> SoResult<()> {
    let _ = run_adjoint_from_trajectory(
        spec.system.as_ref(),
        &cache.trajectory,
        &cache.theta_buf,
        &spec.t_obs,
        &cache.y_obs_adj_flat,
        &spec.config,
        &mut cache.grad_y0_buf,
        &mut cache.grad_theta_buf,
    )?;
    Ok(())
}
