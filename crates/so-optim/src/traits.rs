//! Unified objective traits, box constraints, solver configuration/results,
//! and central-difference / Richardson finite-difference wrappers.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{SoError, SoResult, validate_finite_slice, validate_non_negative};
use so_linalg::{Mat, mat_from_row_major, mat_to_row_major};

/// Scalar-valued objective function $f: \mathbb{R}^n \to \mathbb{R}$ for
/// derivative-free optimization and finite-difference differentiation.
pub trait ScalarObjective {
    /// Evaluate $f(x)$ at `x`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if `x` has an incompatible dimension, lies outside
    /// the function's domain, or yields a non-finite value.
    fn value(&self, x: &[f64]) -> SoResult<f64>;
}

/// Continuously differentiable objective function providing $f(x)$ and $\nabla f(x)$.
pub trait DiffObjective: ScalarObjective {
    /// Evaluate $f(x)$ and write $\nabla f(x)$ into `grad`.
    ///
    /// Callers must pass `grad.len() == x.len()`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on dimension mismatch, domain error, or non-finite output.
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64>;
}

/// Twice continuously differentiable objective function providing $\nabla^2 f(x)$
/// and Hessian-vector products $\nabla^2 f(x) v$.
pub trait TwiceDiffObjective: DiffObjective {
    /// Evaluate the symmetric Hessian matrix $\nabla^2 f(x) \in \mathbb{R}^{n \times n}$.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on dimension mismatch, domain error, or non-finite output.
    fn hessian(&self, x: &[f64]) -> SoResult<Mat<f64>>;

    /// Returns `true` when [`TwiceDiffObjective::hvp`] has a matrix-free override
    /// faster than forming the full dense Hessian once per outer Newton iteration.
    fn has_custom_hvp(&self) -> bool {
        false
    }

    /// Compute the Hessian-vector product $\text{out} = \nabla^2 f(x) v$.
    ///
    /// The default implementation forms `self.hessian(x)` and multiplies by `v`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `v.len() != x.len()` or `out.len() != x.len()`,
    /// or propagates errors from [`TwiceDiffObjective::hessian`].
    fn hvp(&self, x: &[f64], v: &[f64], out: &mut [f64]) -> SoResult<()> {
        let n = x.len();
        if v.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "TwiceDiffObjective::hvp vector".to_owned(),
                expected: n,
                actual: v.len(),
            });
        }
        if out.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "TwiceDiffObjective::hvp output".to_owned(),
                expected: n,
                actual: out.len(),
            });
        }
        let h = self.hessian(x)?;
        if h.nrows() != n || h.ncols() != n {
            return Err(SoError::DimensionMismatch {
                context: "TwiceDiffObjective::hvp hessian".to_owned(),
                expected: n,
                actual: if h.nrows() != n { h.nrows() } else { h.ncols() },
            });
        }
        so_linalg::mat_vec_mul_into(h.as_ref(), v, out)?;
        Ok(())
    }
}

/// Per-coordinate box bounds $[l_i, u_i]$ with optional lower and upper endpoints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bounds {
    bounds: Vec<(Option<f64>, Option<f64>)>,
}

impl Bounds {
    /// Construct validated per-coordinate box bounds.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if any finite bound is `NaN` or infinite,
    /// or [`SoError::InvalidInput`] if any lower bound exceeds its upper bound.
    pub fn new(bounds: Vec<(Option<f64>, Option<f64>)>) -> SoResult<Self> {
        let b = Self { bounds };
        b.validate_entries()?;
        Ok(b)
    }

    /// Construct completely unconstrained bounds of length `dim`.
    #[must_use]
    pub fn unbounded(dim: usize) -> Self {
        Self {
            bounds: vec![(None, None); dim],
        }
    }

    /// Construct non-negativity bounds $[0, +\infty)^d$.
    #[must_use]
    pub fn non_negative(dim: usize) -> Self {
        Self {
            bounds: vec![(Some(0.0), None); dim],
        }
    }

    /// Construct identical bounds `[lower, upper]` across all `dim` coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `lower` or `upper` is non-finite, or
    /// [`SoError::InvalidInput`] if `lower > upper`.
    pub fn uniform(dim: usize, lower: Option<f64>, upper: Option<f64>) -> SoResult<Self> {
        Self::new(vec![(lower, upper); dim])
    }

    /// Dimension of the box constraint set.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.bounds.len()
    }

    /// Borrow raw `(lower, upper)` bound pairs.
    #[must_use]
    pub fn as_slice(&self) -> &[(Option<f64>, Option<f64>)] {
        &self.bounds
    }

    /// Lower bound for coordinate `i`, if any.
    #[must_use]
    pub fn lower(&self, i: usize) -> Option<f64> {
        self.bounds.get(i).and_then(|&(lo, _)| lo)
    }

    /// Upper bound for coordinate `i`, if any.
    #[must_use]
    pub fn upper(&self, i: usize) -> Option<f64> {
        self.bounds.get(i).and_then(|&(_, hi)| hi)
    }

    /// Returns `true` if every coordinate is unbounded above and below.
    #[must_use]
    pub fn is_unbounded(&self) -> bool {
        self.bounds
            .iter()
            .all(|&(lo, hi)| lo.is_none() && hi.is_none())
    }

    fn validate_entries(&self) -> SoResult<()> {
        for (index, &(lo, hi)) in self.bounds.iter().enumerate() {
            if let Some(l) = lo
                && !l.is_finite()
            {
                return Err(SoError::NonFiniteInput {
                    name: "bounds.lower".to_owned(),
                    index,
                });
            }
            if let Some(u) = hi
                && !u.is_finite()
            {
                return Err(SoError::NonFiniteInput {
                    name: "bounds.upper".to_owned(),
                    index,
                });
            }
            if let (Some(l), Some(u)) = (lo, hi)
                && l > u
            {
                return Err(SoError::InvalidInput(format!(
                    "lower bound {l} exceeds upper bound {u} at coordinate {index}"
                )));
            }
        }
        Ok(())
    }

    /// Validate that these bounds match `dim`, are finite, and satisfy `lower <= upper`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
    /// [`SoError::InvalidInput`].
    pub fn validate(&self, dim: usize) -> SoResult<()> {
        if self.bounds.len() != dim {
            return Err(SoError::DimensionMismatch {
                context: "box bounds dimension".to_owned(),
                expected: dim,
                actual: self.bounds.len(),
            });
        }
        self.validate_entries()
    }

    /// Project `x` in place onto the feasible box $[l, u]$.
    pub fn project(&self, x: &mut [f64]) {
        for (xi, &(lo, hi)) in x.iter_mut().zip(self.bounds.iter()) {
            if let Some(l) = lo
                && *xi < l
            {
                *xi = l;
            }
            if let Some(u) = hi
                && *xi > u
            {
                *xi = u;
            }
        }
    }

    /// Compute the exact Byrd–Lu–Nocedal–Zhu projected gradient infinity norm
    /// $\|P_{[l, u]}(x - g) - x\|_\infty$.
    ///
    /// Vanishes if and only if $x \in [l, u]$ satisfies first-order KKT optimality.
    #[must_use]
    pub fn projected_grad_norm(&self, x: &[f64], g: &[f64]) -> f64 {
        let mut max_val = 0.0_f64;
        for ((&xi, &gi), &(lo, hi)) in x.iter().zip(g.iter()).zip(self.bounds.iter()) {
            let mut stepped = xi - gi;
            if let Some(l) = lo
                && stepped < l
            {
                stepped = l;
            }
            if let Some(u) = hi
                && stepped > u
            {
                stepped = u;
            }
            max_val = max_val.max((stepped - xi).abs());
        }
        max_val
    }
}

/// Terminal outcome status for iterative optimizers and conic solvers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptimStatus {
    /// Requested optimality / KKT tolerance was satisfied.
    Converged,
    /// Iteration budget was exhausted before reaching tolerance.
    MaxIterations,
    /// Line search or step-halving failed to find an acceptable decrease.
    LineSearchFailed,
    /// Iterate or objective stagnated at floating-point precision before reaching gradient tolerance.
    Stagnated,
}

/// Standard stopping and budget configuration shared across continuous optimizers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimConfig {
    /// Maximum number of outer iterations.
    pub max_iter: usize,
    /// Infinity-norm gradient (or projected gradient) convergence tolerance.
    pub grad_tol: f64,
    /// Relative objective change tolerance for stagnation detection.
    pub f_tol: f64,
    /// Infinity-norm step tolerance for stagnation detection.
    pub x_tol: f64,
}

impl Default for OptimConfig {
    fn default() -> Self {
        Self {
            max_iter: 500,
            grad_tol: 1e-8,
            f_tol: 1e-12,
            x_tol: 1e-12,
        }
    }
}

impl OptimConfig {
    /// Validate that all configuration fields are finite and within valid ranges.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn validate(&self) -> SoResult<()> {
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "OptimConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_non_negative("grad_tol", self.grad_tol)?;
        validate_non_negative("f_tol", self.f_tol)?;
        validate_non_negative("x_tol", self.x_tol)?;
        Ok(())
    }
}

pub(crate) mod serde_opt_mat {
    use super::*;

    pub(crate) fn serialize<S>(mat: &Option<Mat<f64>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match mat {
            Some(m) => {
                let payload = (m.nrows(), m.ncols(), mat_to_row_major(m.as_ref()));
                Some(payload).serialize(serializer)
            }
            None => Option::<(usize, usize, Vec<f64>)>::None.serialize(serializer),
        }
    }

    pub(crate) fn deserialize<'de, D>(deserializer: D) -> Result<Option<Mat<f64>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let opt = Option::<(usize, usize, Vec<f64>)>::deserialize(deserializer)?;
        match opt {
            Some((nrows, ncols, data)) => mat_from_row_major(&data, nrows, ncols)
                .map(Some)
                .map_err(serde::de::Error::custom),
            None => Ok(None),
        }
    }
}

/// Unified optimization solution returned by continuous and proximal solvers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimResult {
    /// Terminal parameter vector $\hat{x}$.
    pub x: Vec<f64>,
    /// Objective value $f(\hat{x})$.
    pub value: f64,
    /// Gradient $\nabla f(\hat{x})$ when available (none for derivative-free methods).
    pub grad: Option<Vec<f64>>,
    /// Optimality norm ($\|\nabla f(\hat{x})\|_\infty$, projected gradient norm, or simplex spread).
    pub grad_norm: f64,
    /// Number of outer iterations completed.
    pub iterations: usize,
    /// Total number of objective (or objective+gradient) evaluations.
    pub n_evals: usize,
    /// Convenience flag equal to `status == OptimStatus::Converged`.
    pub converged: bool,
    /// Detailed termination status.
    pub status: OptimStatus,
    /// Inverse Hessian approximation $H_k \approx (\nabla^2 f(\hat{x}))^{-1}$ when maintained
    /// (e.g., dense BFGS or Gauss–Newton $(J^\top J)^+$ in Levenberg–Marquardt).
    #[serde(default, with = "serde_opt_mat")]
    pub inv_hessian: Option<Mat<f64>>,
}

/// Finite-difference wrapper turning any [`ScalarObjective`] into a [`DiffObjective`]
/// and [`TwiceDiffObjective`].
///
/// Uses central differences with scale-adaptive steps:
/// - Gradient: $h_i = \varepsilon_{\text{mach}}^{1/3} \max(1, |x_i|)$, giving $O(\varepsilon^{2/3})$ accuracy.
/// - Hessian: $h_i = \varepsilon_{\text{mach}}^{1/4} \max(1, |x_i|)$, or optional 2-level
///   Richardson extrapolation $(4 H(h) - H(2 h)) / 3$ with $h_i = \varepsilon_{\text{mach}}^{1/5} \max(1, |x_i|)$
///   for $O(h^4)$ truncation error cancellation.
#[derive(Debug, Clone, Copy)]
pub struct FiniteDiffObjective<'a, F: ScalarObjective + ?Sized> {
    inner: &'a F,
    grad_step_scale: f64,
    hess_step_scale: f64,
    richardson_hessian: bool,
}

impl<'a, F: ScalarObjective + ?Sized> FiniteDiffObjective<'a, F> {
    /// Wrap `inner` with optimal IEEE-754 central-difference step scales.
    #[must_use]
    pub fn new(inner: &'a F) -> Self {
        Self {
            inner,
            grad_step_scale: f64::EPSILON.cbrt(),
            hess_step_scale: f64::EPSILON.sqrt().sqrt(),
            richardson_hessian: false,
        }
    }

    /// Enable or disable Richardson extrapolation for Hessian approximation.
    ///
    /// When enabled, combines second-order central Hessians at step sizes $h$ and $2 h$
    /// via $(4 H(h) - H(2 h)) / 3$ with $h_i = \varepsilon_{\text{mach}}^{1/5} \max(1, |x_i|)$.
    #[must_use]
    pub fn with_richardson_hessian(mut self, enabled: bool) -> Self {
        self.richardson_hessian = enabled;
        if enabled {
            self.hess_step_scale = f64::EPSILON.powf(0.2);
        } else {
            self.hess_step_scale = f64::EPSILON.sqrt().sqrt();
        }
        self
    }

    /// Override the relative step scale used for central-difference gradients.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if `scale <= 0` or non-finite.
    pub fn with_grad_step_scale(mut self, scale: f64) -> SoResult<Self> {
        so_core::validate_positive("grad_step_scale", scale)?;
        self.grad_step_scale = scale;
        Ok(self)
    }

    /// Override the relative step scale used for finite-difference Hessians.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if `scale <= 0` or non-finite.
    pub fn with_hess_step_scale(mut self, scale: f64) -> SoResult<Self> {
        so_core::validate_positive("hess_step_scale", scale)?;
        self.hess_step_scale = scale;
        Ok(self)
    }

    fn central_hessian(&self, x: &[f64], f0: f64, scale: f64) -> SoResult<Mat<f64>> {
        let n = x.len();
        let mut h = Mat::<f64>::zeros(n, n);
        let mut work = x.to_vec();
        let steps: Vec<f64> = x.iter().map(|&xi| scale * xi.abs().max(1.0)).collect();

        // Diagonal entries: (f(x + h_i e_i) - 2 f(x) + f(x - h_i e_i)) / h_i^2
        for i in 0..n {
            let hi = steps[i];
            let xi = x[i];
            work[i] = xi + hi;
            let f_plus = self.inner.value(&work)?;
            work[i] = xi - hi;
            let f_minus = self.inner.value(&work)?;
            work[i] = xi;

            let diag = (f_plus - 2.0 * f0 + f_minus) / (hi * hi);
            if !diag.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "finite-difference Hessian produced non-finite diagonal at index {i}"
                )));
            }
            h[(i, i)] = diag;
        }

        // Off-diagonal entries: 4-point central mixed partial
        for i in 0..n {
            let hi = steps[i];
            let xi = x[i];
            for j in (i + 1)..n {
                let hj = steps[j];
                let xj = x[j];

                work[i] = xi + hi;
                work[j] = xj + hj;
                let f_pp = self.inner.value(&work)?;

                work[j] = xj - hj;
                let f_pm = self.inner.value(&work)?;

                work[i] = xi - hi;
                work[j] = xj + hj;
                let f_mp = self.inner.value(&work)?;

                work[j] = xj - hj;
                let f_mm = self.inner.value(&work)?;

                work[i] = xi;
                work[j] = xj;

                let off = (f_pp - f_pm - f_mp + f_mm) / (4.0 * hi * hj);
                if !off.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "finite-difference Hessian produced non-finite entry at ({i}, {j})"
                    )));
                }
                h[(i, j)] = off;
                h[(j, i)] = off;
            }
        }
        Ok(h)
    }
}

impl<F: ScalarObjective + ?Sized> ScalarObjective for FiniteDiffObjective<'_, F> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        self.inner.value(x)
    }
}

impl<F: ScalarObjective + ?Sized> DiffObjective for FiniteDiffObjective<'_, F> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let n = x.len();
        if grad.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "FiniteDiffObjective::value_and_grad grad".to_owned(),
                expected: n,
                actual: grad.len(),
            });
        }
        validate_finite_slice("x", x)?;
        let f0 = self.inner.value(x)?;
        if !f0.is_finite() {
            return Err(SoError::NumericalInstability(
                "objective returned non-finite value".to_owned(),
            ));
        }

        let mut work = x.to_vec();
        for (i, g_slot) in grad.iter_mut().enumerate() {
            let xi = x[i];
            let hi = self.grad_step_scale * xi.abs().max(1.0);
            let x_plus = xi + hi;
            let x_minus = xi - hi;
            let span = x_plus - x_minus;

            work[i] = x_plus;
            let f_plus = self.inner.value(&work)?;
            work[i] = x_minus;
            let f_minus = self.inner.value(&work)?;
            work[i] = xi;

            let gi = (f_plus - f_minus) / span;
            if !gi.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "finite-difference gradient produced non-finite value at index {i}"
                )));
            }
            *g_slot = gi;
        }
        Ok(f0)
    }
}

impl<F: ScalarObjective + ?Sized> TwiceDiffObjective for FiniteDiffObjective<'_, F> {
    fn hessian(&self, x: &[f64]) -> SoResult<Mat<f64>> {
        validate_x0(x)?;
        let f0 = self.inner.value(x)?;
        if !f0.is_finite() {
            return Err(SoError::NumericalInstability(
                "objective returned non-finite value".to_owned(),
            ));
        }
        let h1 = self.central_hessian(x, f0, self.hess_step_scale)?;
        if !self.richardson_hessian {
            return Ok(h1);
        }
        let h2 = self.central_hessian(x, f0, 2.0 * self.hess_step_scale)?;
        let n = x.len();
        let mut out = Mat::<f64>::zeros(n, n);
        for j in 0..n {
            for i in 0..n {
                out[(i, j)] = (4.0 * h1[(i, j)] - h2[(i, j)]) / 3.0;
            }
        }
        Ok(out)
    }
}

// ============================================================================
// Internal linear-algebra helpers shared across optimizer modules
// ============================================================================

/// Validate that an initial parameter vector is non-empty and all-finite.
pub(crate) fn validate_x0(x0: &[f64]) -> SoResult<()> {
    if x0.is_empty() {
        return Err(SoError::InvalidInput(
            "initial parameter vector `x0` must be non-empty".to_owned(),
        ));
    }
    validate_finite_slice("x0", x0)
}

/// Fast Euclidean inner product over slices of equal length.
#[inline]
pub(crate) fn vec_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Infinity norm $\max_i |v_i|$ (returns `0.0` for empty slices).
#[inline]
pub(crate) fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rosenbrock2D;

    impl ScalarObjective for Rosenbrock2D {
        fn value(&self, x: &[f64]) -> SoResult<f64> {
            let a = 1.0 - x[0];
            let b = x[1] - x[0] * x[0];
            Ok(a * a + 100.0 * b * b)
        }
    }

    #[test]
    fn finite_diff_gradient_and_richardson_hessian_match_analytic() {
        let obj = Rosenbrock2D;
        let x = [-0.7, 1.3];
        let analytic_g = [
            -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]),
            200.0 * (x[1] - x[0] * x[0]),
        ];
        let analytic_h = [
            [2.0 - 400.0 * x[1] + 1200.0 * x[0] * x[0], -400.0 * x[0]],
            [-400.0 * x[0], 200.0],
        ];

        let fd = FiniteDiffObjective::new(&obj);
        let mut grad = [0.0; 2];
        let f = fd.value_and_grad(&x, &mut grad).unwrap();
        assert!((f - obj.value(&x).unwrap()).abs() < 1e-14);
        assert!((grad[0] - analytic_g[0]).abs() < 1e-8);
        assert!((grad[1] - analytic_g[1]).abs() < 1e-8);

        let h_std = fd.hessian(&x).unwrap();
        let h_rich = fd.with_richardson_hessian(true).hessian(&x).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (h_std[(i, j)] - analytic_h[i][j]).abs() < 1e-5,
                    "std H[{i},{j}] mismatch"
                );
                assert!(
                    (h_rich[(i, j)] - analytic_h[i][j]).abs() < 1e-7,
                    "richardson H[{i},{j}] mismatch"
                );
            }
        }
    }

    #[test]
    fn bounds_projection_and_projected_grad_kkt_check() {
        let bounds = Bounds::new(vec![(Some(0.0), Some(2.0)), (None, Some(1.0))]).unwrap();
        let mut x = [-0.5, 2.5];
        bounds.project(&mut x);
        assert_eq!(x, [0.0, 1.0]);

        // At lower bound x[0]=0 with g[0]>0 and upper bound x[1]=1 with g[1]<0 => KKT optimal!
        assert_eq!(bounds.projected_grad_norm(&x, &[3.0, -2.0]), 0.0);
        // Descent into feasible interior => positive projected gradient norm.
        assert!((bounds.projected_grad_norm(&x, &[-0.25, 0.5]) - 0.5).abs() < 1e-15);

        assert!(matches!(
            Bounds::new(vec![(Some(2.0), Some(1.0))]),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn optim_result_serde_roundtrip_preserves_inv_hessian() {
        let inv_h = mat_from_row_major(&[2.0, 0.5, 0.5, 1.25], 2, 2).unwrap();
        let res = OptimResult {
            x: vec![1.0, 2.0],
            value: 0.0,
            grad: Some(vec![1e-12, -2e-12]),
            grad_norm: 2e-12,
            iterations: 12,
            n_evals: 20,
            converged: true,
            status: OptimStatus::Converged,
            inv_hessian: Some(inv_h.clone()),
        };
        let json = serde_json::to_string(&res).unwrap();
        let back: OptimResult = serde_json::from_str(&json).unwrap();
        assert_eq!(back.x, res.x);
        assert_eq!(back.status, OptimStatus::Converged);
        let h_back = back.inv_hessian.unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!((h_back[(i, j)] - inv_h[(i, j)]).abs() < 1e-15);
            }
        }
    }
}
