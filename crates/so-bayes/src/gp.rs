//! Composable Gaussian Process (GP) engine for StatOxide.
//!
//! This module provides a unified, pure-Rust (`#![forbid(unsafe_code)]`) GP suite
//! built on StatOxide's kernel crates (`so-core`, `so-linalg`, `so-optim`,
//! `so-special`, `so-autodiff`) with zero panics and exact analytic gradients:
//!
//! - **Composable Kernel Algebra** ([`GpKernel`], [`ArdBaseKernel`]): all 13
//!   covariance primitives and combinators (`Rbf`, `Matern12`, `Matern32`,
//!   `Matern52`, `RationalQuadratic`, `Periodic`, `Linear`, `WhiteNoise`,
//!   `Constant`, `Ard`, `Scale`, `Sum`, `Product`) with unconstrained
//!   log-parameterization, exact closed-form hyperparameter derivatives, and
//!   exact spatial input gradients.
//! - **Exact Gaussian Process** ([`ExactGp`], [`ExactGpFit`]): $O(N^3)$
//!   equilibrated Cholesky marginal log-likelihood with exact lower-triangle
//!   Hadamard analytic gradients optimized via box-constrained L-BFGS-B.
//! - **Hilbert-Space GP** ([`HsgpModel`], [`HsgpFit`], [`HsgpBasis`],
//!   [`HsgpPriorSpec`], [`HsgpHandle`]): Solin–Särkkä (2020) Dirichlet Laplacian
//!   basis approximation in $d \in \{1, 2, 3\}$ dimensions with exact spectral
//!   densities for `Rbf`, `Matern12/32/52`, and `RationalQuadratic`, supporting
//!   both standalone $O(M^3)$ marginal-likelihood optimization and non-centered
//!   [`crate::ModelBuilder::add_hsgp`] lowering for NUTS/WALNUTS/ADVI/Pathfinder.
//! - **1D Quasiseparable Markov SDE GP** ([`QuasiseparableGp1d`],
//!   [`QuasiseparableGp1dFit`], [`MarkovKernel1d`]): exact $O(N)$ Kalman-filter
//!   marginal log-likelihood, exact forward-sensitivity analytic gradients, and
//!   exact $O(N + N_*)$ Rauch–Tung–Striebel (RTS) posterior smoothing on
//!   arbitrary irregular 1D inputs for `Matern12`, `Matern32`, `Matern52`, and
//!   their block-diagonal sums.
//! - **Inducing-Point Sparse GP** ([`SparseGp`], [`SparseGpFit`],
//!   [`SparseGpMethod`]): $O(N M^2)$ whitened Woodbury Cholesky inference for
//!   Titsias `Vfe`, Seeger `Dtc`, and Snelson–Ghahramani `Fitc` with exact
//!   analytic adjoint gradients with respect to kernel hyperparameters, noise
//!   variance, and inducing locations $Z$.

use std::cell::RefCell;
use std::f64::consts::{LN_2, PI};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_autodiff::{GraphBuilder, Var};
use so_core::{
    CoefficientRow, ConfInt, ConfigBuilder, Predictable, SoError, SoResult, SoRng, SummaryTable,
    validate_finite_slice, validate_non_empty, validate_non_negative, validate_positive,
};
use so_linalg::{
    CholeskyJitterPolicy, CholeskySolver, Col, ColRef, EquilibratedCholesky, LuSolver, Mat, MatRef,
    Par, col_ref_from_slice, dot, get_global_parallelism, gram_xtx, mat_mul_t, mat_to_row_major,
    mat_vec_mul, mirror_lower_to_upper_in_place, symmetrize, validate_finite_mat,
    vml::{vml_exp_into, vml_sqrt_into},
};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, OptimConfig, OptimStatus, ScalarObjective, minimize_lbfgs_b,
};
use so_special::{bessel_kve, digamma, gauss_legendre_nodes_weights, lgamma, logsumexp};

use crate::model::{Param, RvVecHandle};

// =============================================================================
// Shared Validation & Numerical Helpers
// =============================================================================

#[inline]
fn validate_log_bounds(bounds: (f64, f64)) -> SoResult<()> {
    let (lo, hi) = bounds;
    if !lo.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "log_param_bounds.0".to_owned(),
            index: 0,
        });
    }
    if !hi.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "log_param_bounds.1".to_owned(),
            index: 0,
        });
    }
    if lo >= hi {
        return Err(SoError::InvalidInput(format!(
            "log_param_bounds requires lower < upper, got ({lo}, {hi})"
        )));
    }
    Ok(())
}

#[inline]
fn validate_xy_matrix(x: MatRef<'_, f64>, y: &[f64], context: &str) -> SoResult<(usize, usize)> {
    validate_non_empty("y", y)?;
    validate_finite_slice("y", y)?;
    validate_finite_mat("x", x)?;
    let n = x.nrows();
    let d = x.ncols();
    if n == 0 || d == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: design matrix must have non-zero rows and columns, got ({n}, {d})"
        )));
    }
    if n != y.len() {
        return Err(SoError::DimensionMismatch {
            context: format!("{context}: x rows vs y length"),
            expected: n,
            actual: y.len(),
        });
    }
    Ok((n, d))
}

#[inline]
fn compute_mean_and_centered(y: &[f64], fit_mean: bool) -> (f64, Vec<f64>) {
    if !fit_mean {
        return (0.0, y.to_vec());
    }
    let n = y.len() as f64;
    let mean = y.iter().sum::<f64>() / n;
    let centered = y.iter().map(|&yi| yi - mean).collect();
    (mean, centered)
}

#[inline]
fn make_param_summary_row(name: String, estimate: f64) -> CoefficientRow {
    CoefficientRow {
        name,
        estimate,
        std_error: f64::NAN,
        statistic: f64::NAN,
        p_value: f64::NAN,
        conf_int: ConfInt {
            lower: f64::NAN,
            upper: f64::NAN,
            level: 0.95,
        },
    }
}

#[inline]
fn should_parallelize(work_items: usize, threshold: usize) -> bool {
    work_items >= threshold && get_global_parallelism() != Par::Seq
}

/// Wrapper scaling objective and gradient by `scale = 1 / N` so L-BFGS-B's
/// initial unscaled Cauchy step stays strictly inside box bounds and activates
/// Strong Wolfe line search on iteration 0.
struct ScaledDiffObjective<'a, F: DiffObjective + ?Sized> {
    inner: &'a F,
    scale: f64,
}

impl<F: DiffObjective + ?Sized> ScalarObjective for ScaledDiffObjective<'_, F> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        Ok(self.inner.value(x)? * self.scale)
    }
}

impl<F: DiffObjective + ?Sized> DiffObjective for ScaledDiffObjective<'_, F> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let v = self.inner.value_and_grad(x, grad)?;
        for g in grad.iter_mut() {
            *g *= self.scale;
        }
        Ok(v * self.scale)
    }
}

/// Run box-constrained L-BFGS-B on the mean-scaled ($1 / N$) objective with a
/// single fresh-Hessian polish restart if early curvature history causes
/// stagnation or line-search termination before `max_iter`, returning
/// `(best_x, total_iterations, converged)`.
fn run_lbfgs_b_with_polish<F: DiffObjective + ?Sized>(
    obj: &F,
    x0: &[f64],
    bounds: &Bounds,
    max_iter: usize,
    grad_tol: f64,
    scale_n: usize,
) -> SoResult<(Vec<f64>, usize, bool)> {
    let scale = 1.0 / (scale_n.max(1) as f64);
    let scaled_grad_tol = if scale_n > 1 {
        (grad_tol * scale).max(1e-10)
    } else {
        grad_tol
    };
    let scaled_obj = ScaledDiffObjective { inner: obj, scale };
    let lbfgs_cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter,
            grad_tol: scaled_grad_tol,
            ..OptimConfig::default()
        },
        ..LbfgsConfig::default()
    };
    let first = minimize_lbfgs_b(&scaled_obj, x0, bounds, &lbfgs_cfg)?;
    let mut best_x = first.x;
    let best_val = first.value;
    let mut best_status = first.status;
    let mut best_grad_norm = first.grad_norm;
    let mut total_iters = first.iterations;
    let mut converged = first.converged;

    if !converged && total_iters < max_iter {
        let rem = (max_iter - total_iters).max(1);
        let polish_cfg = LbfgsConfig {
            optim: OptimConfig {
                max_iter: rem,
                grad_tol: scaled_grad_tol,
                ..OptimConfig::default()
            },
            ..LbfgsConfig::default()
        };
        if let Ok(second) = minimize_lbfgs_b(&scaled_obj, &best_x, bounds, &polish_cfg) {
            total_iters += second.iterations;
            if second.value <= best_val {
                best_x = second.x;
                best_status = second.status;
                best_grad_norm = second.grad_norm;
                converged = second.converged;
            }
        }
    }
    if !converged
        && best_status == OptimStatus::Stagnated
        && best_grad_norm <= scaled_grad_tol.max(1e-5)
    {
        converged = true;
    }
    Ok((best_x, total_iters, converged))
}

/// Fast direct Cholesky factorization with automatic equilibrated fallback for
/// poorly scaled matrices.
enum FastChol {
    Direct(CholeskySolver),
    Equilibrated(EquilibratedCholesky),
}

impl FastChol {
    /// Factor a symmetric positive-definite matrix whose lower triangle has been
    /// populated in `a`. Mirrors the lower triangle only on equilibrated fallback.
    fn factor_lower(a: &mut Mat<f64>) -> SoResult<Self> {
        if let Ok(chol) = CholeskySolver::factor(a.as_ref()) {
            return Ok(Self::Direct(chol));
        }
        mirror_lower_to_upper_in_place(a.as_mut())?;
        Ok(Self::Equilibrated(
            EquilibratedCholesky::factor_with_policy(a.as_ref(), CholeskyJitterPolicy::Strict)?,
        ))
    }

    fn solve(&self, b: ColRef<'_, f64>) -> SoResult<Col<f64>> {
        match self {
            Self::Direct(c) => c.solve(b),
            Self::Equilibrated(c) => c.solve(b),
        }
    }

    fn log_det(&self) -> f64 {
        match self {
            Self::Direct(c) => c.log_det(),
            Self::Equilibrated(c) => c.log_det(),
        }
    }

    fn inverse(&self) -> SoResult<Mat<f64>> {
        match self {
            Self::Direct(c) => c.inverse(),
            Self::Equilibrated(c) => c.inverse(),
        }
    }

    fn solve_lower_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        match self {
            Self::Direct(c) => c.solve_lower_mat(b),
            Self::Equilibrated(c) => c.solve_lower_mat(b),
        }
    }
}

// =============================================================================
// 1. Composable Kernel Algebra (`GpKernel` — All 13 Variants)
// =============================================================================

/// Stationary base kernel family wrapped by [`GpKernel::Ard`] for Automatic
/// Relevance Determination with per-dimension length scales $\ell_0, \dots, \ell_{d-1}$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ArdBaseKernel {
    /// Squared-exponential (RBF) ARD base.
    Rbf,
    /// Matérn $\nu = 1/2$ (exponential) ARD base.
    Matern12,
    /// Matérn $\nu = 3/2$ ARD base.
    Matern32,
    /// Matérn $\nu = 5/2$ ARD base.
    Matern52,
    /// Rational Quadratic ARD base with scale-mixture shape $\alpha > 0$.
    RationalQuadratic {
        /// Scale-mixture shape parameter $\alpha > 0$.
        alpha: f64,
    },
}

/// Composable positive-definite covariance kernel algebra (13 variants).
///
/// Positive hyperparameters $\xi > 0$ are parameterized in unconstrained
/// log-space $\theta = \ln \xi$ so that $\partial_{\theta} k = \xi \, \partial_\xi k$.
/// All kernel evaluations and derivatives are $0/0$-free at zero distance $r = 0$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GpKernel {
    /// Isotropic Squared-Exponential (RBF): $\exp(-r^2 / (2 \ell^2))$.
    Rbf {
        /// Positive length scale $\ell > 0$.
        length_scale: f64,
    },
    /// Isotropic Matérn $\nu = 1/2$: $\exp(-r / \ell)$.
    Matern12 {
        /// Positive length scale $\ell > 0$.
        length_scale: f64,
    },
    /// Isotropic Matérn $\nu = 3/2$: $(1 + \sqrt{3} r / \ell) \exp(-\sqrt{3} r / \ell)$.
    Matern32 {
        /// Positive length scale $\ell > 0$.
        length_scale: f64,
    },
    /// Isotropic Matérn $\nu = 5/2$: $(1 + \sqrt{5} r / \ell + 5 r^2 / (3 \ell^2)) \exp(-\sqrt{5} r / \ell)$.
    Matern52 {
        /// Positive length scale $\ell > 0$.
        length_scale: f64,
    },
    /// Isotropic Rational Quadratic: $(1 + r^2 / (2 \alpha \ell^2))^{-\alpha}$.
    RationalQuadratic {
        /// Positive length scale $\ell > 0$.
        length_scale: f64,
        /// Positive scale-mixture shape $\alpha > 0$.
        alpha: f64,
    },
    /// Isotropic Exp-Sine-Squared (Periodic): $\exp(-2 \sin^2(\pi r / p) / \ell^2)$.
    Periodic {
        /// Positive length scale $\ell > 0$.
        length_scale: f64,
        /// Positive period $p > 0$.
        period: f64,
    },
    /// Linear (Dot-Product): $\sigma_0^2 + x^\top x'$.
    Linear {
        /// Positive inhomogeneity scale $\sigma_0 > 0$.
        sigma_0: f64,
    },
    /// Independent White-Noise kernel: $v_w \mathbf{1}\{i = j\}$ on self-Gram matrices, $0$ on cross-Gram.
    WhiteNoise {
        /// Positive noise variance $v_w > 0$.
        variance: f64,
    },
    /// Constant covariance kernel: $k(x, x') = c$.
    Constant {
        /// Positive constant variance $c > 0$.
        c: f64,
    },
    /// Automatic Relevance Determination (ARD) stationary kernel with per-dimension length scales.
    Ard {
        /// Stationary base family.
        base: ArdBaseKernel,
        /// Per-dimension positive length scales $[\ell_0, \dots, \ell_{d-1}]$.
        length_scales: Vec<f64>,
    },
    /// Amplitude-scaled kernel: $s^2 k_{\text{in}}(x, x')$.
    Scale {
        /// Positive signal variance $s^2 > 0$.
        variance: f64,
        /// Wrapped inner kernel.
        kernel: Box<GpKernel>,
    },
    /// Additive kernel composition: $k_1(x, x') + k_2(x, x')$.
    Sum(Box<GpKernel>, Box<GpKernel>),
    /// Multiplicative kernel composition: $k_1(x, x') \cdot k_2(x, x')$.
    Product(Box<GpKernel>, Box<GpKernel>),
}

impl GpKernel {
    /// Construct an isotropic RBF kernel with length scale `length_scale`.
    #[must_use]
    pub const fn rbf(length_scale: f64) -> Self {
        Self::Rbf { length_scale }
    }

    /// Construct an isotropic Matérn $\nu = 1/2$ kernel.
    #[must_use]
    pub const fn matern12(length_scale: f64) -> Self {
        Self::Matern12 { length_scale }
    }

    /// Construct an isotropic Matérn $\nu = 3/2$ kernel.
    #[must_use]
    pub const fn matern32(length_scale: f64) -> Self {
        Self::Matern32 { length_scale }
    }

    /// Construct an isotropic Matérn $\nu = 5/2$ kernel.
    #[must_use]
    pub const fn matern52(length_scale: f64) -> Self {
        Self::Matern52 { length_scale }
    }

    /// Construct an isotropic Rational Quadratic kernel.
    #[must_use]
    pub const fn rational_quadratic(length_scale: f64, alpha: f64) -> Self {
        Self::RationalQuadratic {
            length_scale,
            alpha,
        }
    }

    /// Construct an isotropic Periodic (Exp-Sine-Squared) kernel.
    #[must_use]
    pub const fn periodic(length_scale: f64, period: f64) -> Self {
        Self::Periodic {
            length_scale,
            period,
        }
    }

    /// Construct a Linear (Dot-Product) kernel $\sigma_0^2 + x^\top x'$.
    #[must_use]
    pub const fn linear(sigma_0: f64) -> Self {
        Self::Linear { sigma_0 }
    }

    /// Construct a White-Noise kernel with variance `variance`.
    #[must_use]
    pub const fn white_noise(variance: f64) -> Self {
        Self::WhiteNoise { variance }
    }

    /// Construct a Constant kernel with value `c`.
    #[must_use]
    pub const fn constant(c: f64) -> Self {
        Self::Constant { c }
    }

    /// Construct an ARD stationary kernel with per-dimension `length_scales`.
    #[must_use]
    pub fn ard(base: ArdBaseKernel, length_scales: Vec<f64>) -> Self {
        Self::Ard {
            base,
            length_scales,
        }
    }

    /// Wrap this kernel with an amplitude scale factor `variance`.
    #[must_use]
    pub fn scale(self, variance: f64) -> Self {
        Self::Scale {
            variance,
            kernel: Box::new(self),
        }
    }

    /// Combine two kernels additively: `self + rhs`.
    #[allow(
        clippy::should_implement_trait,
        reason = "ergonomic fluent builder combinator provided alongside std::ops::Add"
    )]
    #[must_use]
    pub fn add(self, rhs: Self) -> Self {
        Self::Sum(Box::new(self), Box::new(rhs))
    }

    /// Combine two kernels multiplicatively: `self * rhs`.
    #[allow(
        clippy::should_implement_trait,
        reason = "ergonomic fluent builder combinator provided alongside std::ops::Mul"
    )]
    #[must_use]
    pub fn mul(self, rhs: Self) -> Self {
        Self::Product(Box::new(self), Box::new(rhs))
    }

    /// Validate all kernel hyperparameters and optional ARD input dimension.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::NonFiniteInput`], or
    /// [`SoError::DimensionMismatch`] if any parameter is non-positive, non-finite,
    /// or incompatible with `input_dim`.
    pub fn validate(&self, input_dim: Option<usize>) -> SoResult<()> {
        match self {
            Self::Rbf { length_scale }
            | Self::Matern12 { length_scale }
            | Self::Matern32 { length_scale }
            | Self::Matern52 { length_scale } => validate_positive("length_scale", *length_scale),
            Self::RationalQuadratic {
                length_scale,
                alpha,
            } => {
                validate_positive("length_scale", *length_scale)?;
                validate_positive("alpha", *alpha)
            }
            Self::Periodic {
                length_scale,
                period,
            } => {
                validate_positive("length_scale", *length_scale)?;
                validate_positive("period", *period)
            }
            Self::Linear { sigma_0 } => validate_positive("sigma_0", *sigma_0),
            Self::WhiteNoise { variance } => validate_positive("white_noise.variance", *variance),
            Self::Constant { c } => validate_positive("constant.c", *c),
            Self::Ard {
                base,
                length_scales,
            } => {
                if length_scales.is_empty() {
                    return Err(SoError::InvalidInput(
                        "Ard kernel requires at least one length scale".to_owned(),
                    ));
                }
                if let Some(d) = input_dim
                    && length_scales.len() != d
                {
                    return Err(SoError::DimensionMismatch {
                        context: "Ard length_scales vs input dimension".to_owned(),
                        expected: d,
                        actual: length_scales.len(),
                    });
                }
                for (j, &l) in length_scales.iter().enumerate() {
                    validate_positive(&format!("ard.length_scales[{j}]"), l)?;
                }
                if let ArdBaseKernel::RationalQuadratic { alpha } = base {
                    validate_positive("ard.alpha", *alpha)?;
                }
                Ok(())
            }
            Self::Scale { variance, kernel } => {
                validate_positive("scale.variance", *variance)?;
                kernel.validate(input_dim)
            }
            Self::Sum(k1, k2) | Self::Product(k1, k2) => {
                k1.validate(input_dim)?;
                k2.validate(input_dim)
            }
        }
    }

    /// Number of free unconstrained log-parameters in this kernel tree.
    #[must_use]
    pub fn n_params(&self) -> usize {
        match self {
            Self::Rbf { .. }
            | Self::Matern12 { .. }
            | Self::Matern32 { .. }
            | Self::Matern52 { .. }
            | Self::Linear { .. }
            | Self::WhiteNoise { .. }
            | Self::Constant { .. } => 1,
            Self::RationalQuadratic { .. } | Self::Periodic { .. } => 2,
            Self::Ard {
                base,
                length_scales,
            } => {
                let extra = usize::from(matches!(base, ArdBaseKernel::RationalQuadratic { .. }));
                length_scales.len() + extra
            }
            Self::Scale { kernel, .. } => 1 + kernel.n_params(),
            Self::Sum(k1, k2) | Self::Product(k1, k2) => k1.n_params() + k2.n_params(),
        }
    }

    /// Human-readable names of the kernel's positive parameters in packing order.
    #[must_use]
    pub fn param_names(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.n_params());
        self.push_param_names("", &mut out);
        out
    }

    fn push_param_names(&self, prefix: &str, out: &mut Vec<String>) {
        let join = |leaf: &str| {
            if prefix.is_empty() {
                leaf.to_owned()
            } else {
                format!("{prefix}.{leaf}")
            }
        };
        match self {
            Self::Rbf { .. } => out.push(join("rbf.length_scale")),
            Self::Matern12 { .. } => out.push(join("matern12.length_scale")),
            Self::Matern32 { .. } => out.push(join("matern32.length_scale")),
            Self::Matern52 { .. } => out.push(join("matern52.length_scale")),
            Self::RationalQuadratic { .. } => {
                out.push(join("rq.length_scale"));
                out.push(join("rq.alpha"));
            }
            Self::Periodic { .. } => {
                out.push(join("periodic.length_scale"));
                out.push(join("periodic.period"));
            }
            Self::Linear { .. } => out.push(join("linear.sigma_0")),
            Self::WhiteNoise { .. } => out.push(join("white_noise.variance")),
            Self::Constant { .. } => out.push(join("constant.c")),
            Self::Ard {
                base,
                length_scales,
            } => {
                for j in 0..length_scales.len() {
                    out.push(join(&format!("ard.length_scale[{j}]")));
                }
                if matches!(base, ArdBaseKernel::RationalQuadratic { .. }) {
                    out.push(join("ard.alpha"));
                }
            }
            Self::Scale { kernel, .. } => {
                out.push(join("scale.variance"));
                kernel.push_param_names(&join("scale"), out);
            }
            Self::Sum(k1, k2) => {
                k1.push_param_names(&join("sum_lhs"), out);
                k2.push_param_names(&join("sum_rhs"), out);
            }
            Self::Product(k1, k2) => {
                k1.push_param_names(&join("prod_lhs"), out);
                k2.push_param_names(&join("prod_rhs"), out);
            }
        }
    }

    /// Pack all positive hyperparameters into an unconstrained vector $\theta = \ln \xi$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if any
    /// hyperparameter is non-positive or non-finite.
    pub fn pack_log_params(&self) -> SoResult<Vec<f64>> {
        self.validate(None)?;
        let mut out = Vec::with_capacity(self.n_params());
        self.pack_log_params_into(&mut out);
        Ok(out)
    }

    fn pack_log_params_into(&self, out: &mut Vec<f64>) {
        match self {
            Self::Rbf { length_scale }
            | Self::Matern12 { length_scale }
            | Self::Matern32 { length_scale }
            | Self::Matern52 { length_scale } => out.push(length_scale.ln()),
            Self::RationalQuadratic {
                length_scale,
                alpha,
            } => {
                out.push(length_scale.ln());
                out.push(alpha.ln());
            }
            Self::Periodic {
                length_scale,
                period,
            } => {
                out.push(length_scale.ln());
                out.push(period.ln());
            }
            Self::Linear { sigma_0 } => out.push(sigma_0.ln()),
            Self::WhiteNoise { variance } => out.push(variance.ln()),
            Self::Constant { c } => out.push(c.ln()),
            Self::Ard {
                base,
                length_scales,
            } => {
                for &l in length_scales {
                    out.push(l.ln());
                }
                if let ArdBaseKernel::RationalQuadratic { alpha } = base {
                    out.push(alpha.ln());
                }
            }
            Self::Scale { variance, kernel } => {
                out.push(variance.ln());
                kernel.pack_log_params_into(out);
            }
            Self::Sum(k1, k2) | Self::Product(k1, k2) => {
                k1.pack_log_params_into(out);
                k2.pack_log_params_into(out);
            }
        }
    }

    /// Reconstruct a kernel with identical topology from unconstrained log-parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
    /// [`SoError::NumericalInstability`] if `log_params` has wrong length or
    /// exponentiation underflows/overflows outside positive finite `f64`.
    pub fn with_log_params(&self, log_params: &[f64]) -> SoResult<Self> {
        let expected = self.n_params();
        if log_params.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "GpKernel::with_log_params".to_owned(),
                expected,
                actual: log_params.len(),
            });
        }
        validate_finite_slice("log_params", log_params)?;
        let mut idx = 0usize;
        let out = self.unpack_log_params_from(log_params, &mut idx)?;
        out.validate(None)?;
        Ok(out)
    }

    fn exp_checked(v: f64, name: &str) -> SoResult<f64> {
        let e = v.exp();
        if !e.is_finite() || e <= 0.0 {
            return Err(SoError::NumericalInstability(format!(
                "kernel parameter `{name}` overflowed or underflowed from log value {v}"
            )));
        }
        Ok(e)
    }

    fn unpack_log_params_from(&self, p: &[f64], idx: &mut usize) -> SoResult<Self> {
        let mut next = |name: &str| -> SoResult<f64> {
            let v = p[*idx];
            *idx += 1;
            Self::exp_checked(v, name)
        };
        Ok(match self {
            Self::Rbf { .. } => Self::Rbf {
                length_scale: next("rbf.length_scale")?,
            },
            Self::Matern12 { .. } => Self::Matern12 {
                length_scale: next("matern12.length_scale")?,
            },
            Self::Matern32 { .. } => Self::Matern32 {
                length_scale: next("matern32.length_scale")?,
            },
            Self::Matern52 { .. } => Self::Matern52 {
                length_scale: next("matern52.length_scale")?,
            },
            Self::RationalQuadratic { .. } => {
                let length_scale = next("rq.length_scale")?;
                let alpha = next("rq.alpha")?;
                Self::RationalQuadratic {
                    length_scale,
                    alpha,
                }
            }
            Self::Periodic { .. } => {
                let length_scale = next("periodic.length_scale")?;
                let period = next("periodic.period")?;
                Self::Periodic {
                    length_scale,
                    period,
                }
            }
            Self::Linear { .. } => Self::Linear {
                sigma_0: next("linear.sigma_0")?,
            },
            Self::WhiteNoise { .. } => Self::WhiteNoise {
                variance: next("white_noise.variance")?,
            },
            Self::Constant { .. } => Self::Constant {
                c: next("constant.c")?,
            },
            Self::Ard {
                base,
                length_scales,
            } => {
                let mut ls = Vec::with_capacity(length_scales.len());
                for j in 0..length_scales.len() {
                    ls.push(next(&format!("ard.length_scales[{j}]"))?);
                }
                let new_base = match base {
                    ArdBaseKernel::RationalQuadratic { .. } => ArdBaseKernel::RationalQuadratic {
                        alpha: next("ard.alpha")?,
                    },
                    other => *other,
                };
                Self::Ard {
                    base: new_base,
                    length_scales: ls,
                }
            }
            Self::Scale { kernel, .. } => {
                let variance = next("scale.variance")?;
                let inner = kernel.unpack_log_params_from(p, idx)?;
                Self::Scale {
                    variance,
                    kernel: Box::new(inner),
                }
            }
            Self::Sum(k1, k2) => {
                let a = k1.unpack_log_params_from(p, idx)?;
                let b = k2.unpack_log_params_from(p, idx)?;
                Self::Sum(Box::new(a), Box::new(b))
            }
            Self::Product(k1, k2) => {
                let a = k1.unpack_log_params_from(p, idx)?;
                let b = k2.unpack_log_params_from(p, idx)?;
                Self::Product(Box::new(a), Box::new(b))
            }
        })
    }

    /// Evaluate the cross-covariance $k(x_1, x_2)$ between two input vectors.
    ///
    /// Note that [`GpKernel::WhiteNoise`] evaluates to `0.0` for cross-pairs;
    /// use [`Self::eval_diag_with_grads`] or [`Self::gram`] for self-diagonal
    /// evaluation.
    ///
    /// # Errors
    ///
    /// Returns validation errors if inputs have mismatched dimensions, are empty,
    /// contain non-finite values, or kernel parameters are invalid.
    pub fn eval(&self, x1: &[f64], x2: &[f64]) -> SoResult<f64> {
        if x1.is_empty() || x1.len() != x2.len() {
            return Err(SoError::DimensionMismatch {
                context: "GpKernel::eval x1 vs x2".to_owned(),
                expected: x1.len().max(1),
                actual: x2.len(),
            });
        }
        validate_finite_slice("x1", x1)?;
        validate_finite_slice("x2", x2)?;
        self.validate(Some(x1.len()))?;
        Ok(self.eval_pair_unchecked(x1, x2, false))
    }

    /// Evaluate $k(x_1, x_2)$ and its exact gradient $\nabla_\theta k(x_1, x_2)$
    /// with respect to unconstrained log-parameters $\theta = \ln \xi$ (cross-pair).
    ///
    /// # Errors
    ///
    /// Returns validation errors on dimension mismatch, non-finite inputs, or
    /// invalid kernel parameters.
    pub fn eval_with_grads(&self, x1: &[f64], x2: &[f64]) -> SoResult<(f64, Vec<f64>)> {
        if x1.is_empty() || x1.len() != x2.len() {
            return Err(SoError::DimensionMismatch {
                context: "GpKernel::eval_with_grads x1 vs x2".to_owned(),
                expected: x1.len().max(1),
                actual: x2.len(),
            });
        }
        validate_finite_slice("x1", x1)?;
        validate_finite_slice("x2", x2)?;
        self.validate(Some(x1.len()))?;
        let mut grad = vec![0.0_f64; self.n_params()];
        let val = self.eval_pair_and_grad_unchecked(x1, x2, false, &mut grad);
        Ok((val, grad))
    }

    /// Evaluate self-diagonal covariance $k(x, x)$ (including [`GpKernel::WhiteNoise`])
    /// and its exact log-parameter gradient $\nabla_\theta k(x, x)$.
    ///
    /// # Errors
    ///
    /// Returns validation errors on empty/non-finite `x` or invalid kernel parameters.
    pub fn eval_diag_with_grads(&self, x: &[f64]) -> SoResult<(f64, Vec<f64>)> {
        validate_non_empty("x", x)?;
        validate_finite_slice("x", x)?;
        self.validate(Some(x.len()))?;
        let mut grad = vec![0.0_f64; self.n_params()];
        let val = self.eval_pair_and_grad_unchecked(x, x, true, &mut grad);
        Ok((val, grad))
    }

    /// Evaluate the exact spatial gradient $\nabla_{x_1} k(x_1, x_2)$ with respect
    /// to the first argument `x1`.
    ///
    /// # Errors
    ///
    /// Returns validation errors on dimension mismatch, non-finite inputs, or
    /// invalid kernel parameters.
    pub fn eval_spatial_grad(&self, x1: &[f64], x2: &[f64]) -> SoResult<(f64, Vec<f64>)> {
        if x1.is_empty() || x1.len() != x2.len() {
            return Err(SoError::DimensionMismatch {
                context: "GpKernel::eval_spatial_grad x1 vs x2".to_owned(),
                expected: x1.len().max(1),
                actual: x2.len(),
            });
        }
        validate_finite_slice("x1", x1)?;
        validate_finite_slice("x2", x2)?;
        self.validate(Some(x1.len()))?;
        let mut grad = vec![0.0_f64; x1.len()];
        let val = self.eval_spatial_grad_first_unchecked(x1, x2, false, &mut grad);
        Ok((val, grad))
    }

    /// Evaluate the symmetric Gram matrix $K(X, X) \in \mathbb{R}^{N \times N}$.
    ///
    /// # Errors
    ///
    /// Returns validation errors on empty/non-finite `x` or invalid kernel parameters.
    pub fn gram(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        validate_finite_mat("x", x)?;
        let n = x.nrows();
        let d = x.ncols();
        if n == 0 || d == 0 {
            return Err(SoError::InvalidInput(
                "GpKernel::gram requires non-empty matrix".to_owned(),
            ));
        }
        self.validate(Some(d))?;
        let x_rm = mat_to_row_major(x);
        Ok(self.gram_from_row_major(&x_rm, n, d))
    }

    /// Evaluate the cross-covariance matrix $K(X_1, X_2) \in \mathbb{R}^{N_1 \times N_2}$.
    ///
    /// # Errors
    ///
    /// Returns validation errors on dimension mismatch, non-finite inputs, or
    /// invalid kernel parameters.
    pub fn cross_gram(&self, x1: MatRef<'_, f64>, x2: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        validate_finite_mat("x1", x1)?;
        validate_finite_mat("x2", x2)?;
        let n1 = x1.nrows();
        let n2 = x2.nrows();
        let d = x1.ncols();
        if n1 == 0 || n2 == 0 || d == 0 {
            return Err(SoError::InvalidInput(
                "GpKernel::cross_gram requires non-empty matrices".to_owned(),
            ));
        }
        if x2.ncols() != d {
            return Err(SoError::DimensionMismatch {
                context: "GpKernel::cross_gram x1 cols vs x2 cols".to_owned(),
                expected: d,
                actual: x2.ncols(),
            });
        }
        self.validate(Some(d))?;
        let x1_rm = mat_to_row_major(x1);
        let x2_rm = mat_to_row_major(x2);
        Ok(self.cross_gram_from_row_major(&x1_rm, n1, &x2_rm, n2, d))
    }

    /// Evaluate the self-covariance diagonal $k(x_i, x_i)$ for $i = 0, \dots, N-1$.
    ///
    /// # Errors
    ///
    /// Returns validation errors on empty/non-finite `x` or invalid kernel parameters.
    pub fn diag(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_finite_mat("x", x)?;
        let n = x.nrows();
        let d = x.ncols();
        if n == 0 || d == 0 {
            return Err(SoError::InvalidInput(
                "GpKernel::diag requires non-empty matrix".to_owned(),
            ));
        }
        self.validate(Some(d))?;
        let x_rm = mat_to_row_major(x);
        Ok(self.diag_from_row_major(&x_rm, n, d))
    }

    fn gram_from_row_major(&self, x_rm: &[f64], n: usize, d: usize) -> Mat<f64> {
        let mut k = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            let xi = &x_rm[i * d..(i + 1) * d];
            k[(i, i)] = self.eval_pair_unchecked(xi, xi, true);
            for j in 0..i {
                let xj = &x_rm[j * d..(j + 1) * d];
                let v = self.eval_pair_unchecked(xi, xj, false);
                k[(i, j)] = v;
                k[(j, i)] = v;
            }
        }
        k
    }

    fn cross_gram_from_row_major(
        &self,
        x1_rm: &[f64],
        n1: usize,
        x2_rm: &[f64],
        n2: usize,
        d: usize,
    ) -> Mat<f64> {
        let mut k = Mat::<f64>::zeros(n1, n2);
        for i in 0..n1 {
            let x1i = &x1_rm[i * d..(i + 1) * d];
            for j in 0..n2 {
                let x2j = &x2_rm[j * d..(j + 1) * d];
                k[(i, j)] = self.eval_pair_unchecked(x1i, x2j, false);
            }
        }
        k
    }

    fn diag_from_row_major(&self, x_rm: &[f64], n: usize, d: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let xi = &x_rm[i * d..(i + 1) * d];
            out.push(self.eval_pair_unchecked(xi, xi, true));
        }
        out
    }

    #[inline]
    fn sq_dist(x1: &[f64], x2: &[f64]) -> f64 {
        let mut r2 = 0.0_f64;
        for (&a, &b) in x1.iter().zip(x2.iter()) {
            let diff = a - b;
            r2 += diff * diff;
        }
        r2
    }

    #[inline]
    fn rq_alpha_bracket(t: f64) -> f64 {
        if t < 1e-7 {
            -t * t * (0.5 - (2.0 / 3.0) * t + 0.75 * t * t)
        } else {
            t / (1.0 + t) - t.ln_1p()
        }
    }

    fn eval_pair_unchecked(&self, x1: &[f64], x2: &[f64], is_self_diag: bool) -> f64 {
        match self {
            Self::Rbf { length_scale } => {
                let u = Self::sq_dist(x1, x2) / (length_scale * length_scale);
                (-0.5 * u).exp()
            }
            Self::Matern12 { length_scale } => {
                let s = Self::sq_dist(x1, x2).sqrt() / length_scale;
                (-s).exp()
            }
            Self::Matern32 { length_scale } => {
                let a = 3.0_f64.sqrt() * Self::sq_dist(x1, x2).sqrt() / length_scale;
                (1.0 + a) * (-a).exp()
            }
            Self::Matern52 { length_scale } => {
                let a = 5.0_f64.sqrt() * Self::sq_dist(x1, x2).sqrt() / length_scale;
                (1.0 + a + (a * a) / 3.0) * (-a).exp()
            }
            Self::RationalQuadratic {
                length_scale,
                alpha,
            } => {
                let u = Self::sq_dist(x1, x2) / (length_scale * length_scale);
                let t = u / (2.0 * alpha);
                (-alpha * t.ln_1p()).exp()
            }
            Self::Periodic {
                length_scale,
                period,
            } => {
                let r0 = Self::sq_dist(x1, x2).sqrt();
                let s = (PI * r0 / period).sin();
                (-2.0 * s * s / (length_scale * length_scale)).exp()
            }
            Self::Linear { sigma_0 } => {
                let mut ip = 0.0_f64;
                for (&a, &b) in x1.iter().zip(x2.iter()) {
                    ip += a * b;
                }
                sigma_0 * sigma_0 + ip
            }
            Self::WhiteNoise { variance } => {
                if is_self_diag {
                    *variance
                } else {
                    0.0
                }
            }
            Self::Constant { c } => *c,
            Self::Ard {
                base,
                length_scales,
            } => {
                let mut u = 0.0_f64;
                for ((&a, &b), &l) in x1.iter().zip(x2.iter()).zip(length_scales.iter()) {
                    let q = (a - b) / l;
                    u += q * q;
                }
                match base {
                    ArdBaseKernel::Rbf => (-0.5 * u).exp(),
                    ArdBaseKernel::Matern12 => (-u.sqrt()).exp(),
                    ArdBaseKernel::Matern32 => {
                        let a = (3.0 * u).sqrt();
                        (1.0 + a) * (-a).exp()
                    }
                    ArdBaseKernel::Matern52 => {
                        let a = (5.0 * u).sqrt();
                        (1.0 + a + (a * a) / 3.0) * (-a).exp()
                    }
                    ArdBaseKernel::RationalQuadratic { alpha } => {
                        let t = u / (2.0 * alpha);
                        (-alpha * t.ln_1p()).exp()
                    }
                }
            }
            Self::Scale { variance, kernel } => {
                variance * kernel.eval_pair_unchecked(x1, x2, is_self_diag)
            }
            Self::Sum(k1, k2) => {
                k1.eval_pair_unchecked(x1, x2, is_self_diag)
                    + k2.eval_pair_unchecked(x1, x2, is_self_diag)
            }
            Self::Product(k1, k2) => {
                k1.eval_pair_unchecked(x1, x2, is_self_diag)
                    * k2.eval_pair_unchecked(x1, x2, is_self_diag)
            }
        }
    }

    /// Zero-allocation recursive evaluation of $k(x_1, x_2)$ and its log-parameter gradient.
    fn eval_pair_and_grad_unchecked(
        &self,
        x1: &[f64],
        x2: &[f64],
        is_self_diag: bool,
        grad_out: &mut [f64],
    ) -> f64 {
        match self {
            Self::Rbf { length_scale } => {
                let u = Self::sq_dist(x1, x2) / (length_scale * length_scale);
                let k = (-0.5 * u).exp();
                grad_out[0] = u * k;
                k
            }
            Self::Matern12 { length_scale } => {
                let s = Self::sq_dist(x1, x2).sqrt() / length_scale;
                let k = (-s).exp();
                grad_out[0] = s * k;
                k
            }
            Self::Matern32 { length_scale } => {
                let r2 = Self::sq_dist(x1, x2);
                let inv_l2 = 1.0 / (length_scale * length_scale);
                let a = (3.0 * r2 * inv_l2).sqrt();
                let ea = (-a).exp();
                grad_out[0] = 3.0 * r2 * inv_l2 * ea;
                (1.0 + a) * ea
            }
            Self::Matern52 { length_scale } => {
                let r2 = Self::sq_dist(x1, x2);
                let inv_l2 = 1.0 / (length_scale * length_scale);
                let a = (5.0 * r2 * inv_l2).sqrt();
                let ea = (-a).exp();
                grad_out[0] = (5.0 / 3.0) * r2 * inv_l2 * (1.0 + a) * ea;
                (1.0 + a + (a * a) / 3.0) * ea
            }
            Self::RationalQuadratic {
                length_scale,
                alpha,
            } => {
                let u = Self::sq_dist(x1, x2) / (length_scale * length_scale);
                let t = u / (2.0 * alpha);
                let b = 1.0 + t;
                let k = (-alpha * t.ln_1p()).exp();
                grad_out[0] = (u / b) * k;
                grad_out[1] = alpha * k * Self::rq_alpha_bracket(t);
                k
            }
            Self::Periodic {
                length_scale,
                period,
            } => {
                let r0 = Self::sq_dist(x1, x2).sqrt();
                let gamma = PI * r0 / period;
                let s = gamma.sin();
                let c = gamma.cos();
                let inv_l2 = 1.0 / (length_scale * length_scale);
                let k = (-2.0 * s * s * inv_l2).exp();
                grad_out[0] = 4.0 * s * s * inv_l2 * k;
                grad_out[1] = 4.0 * gamma * s * c * inv_l2 * k;
                k
            }
            Self::Linear { sigma_0 } => {
                let mut ip = 0.0_f64;
                for (&a, &b) in x1.iter().zip(x2.iter()) {
                    ip += a * b;
                }
                let s0_sq = sigma_0 * sigma_0;
                grad_out[0] = 2.0 * s0_sq;
                s0_sq + ip
            }
            Self::WhiteNoise { variance } => {
                let v = if is_self_diag { *variance } else { 0.0 };
                grad_out[0] = v;
                v
            }
            Self::Constant { c } => {
                grad_out[0] = *c;
                *c
            }
            Self::Ard {
                base,
                length_scales,
            } => {
                let d = length_scales.len();
                let mut u = 0.0_f64;
                for j in 0..d {
                    let q = (x1[j] - x2[j]) / length_scales[j];
                    let uj = q * q;
                    grad_out[j] = uj;
                    u += uj;
                }
                match base {
                    ArdBaseKernel::Rbf => {
                        let k = (-0.5 * u).exp();
                        for g in &mut grad_out[..d] {
                            *g *= k;
                        }
                        k
                    }
                    ArdBaseKernel::Matern12 => {
                        let r = u.sqrt();
                        let k = (-r).exp();
                        let factor = if r > 0.0 { k / r } else { 0.0 };
                        for g in &mut grad_out[..d] {
                            *g *= factor;
                        }
                        k
                    }
                    ArdBaseKernel::Matern32 => {
                        let a = (3.0 * u).sqrt();
                        let ea = (-a).exp();
                        let factor = 3.0 * ea;
                        for g in &mut grad_out[..d] {
                            *g *= factor;
                        }
                        (1.0 + a) * ea
                    }
                    ArdBaseKernel::Matern52 => {
                        let a = (5.0 * u).sqrt();
                        let ea = (-a).exp();
                        let factor = (5.0 / 3.0) * (1.0 + a) * ea;
                        for g in &mut grad_out[..d] {
                            *g *= factor;
                        }
                        (1.0 + a + (a * a) / 3.0) * ea
                    }
                    ArdBaseKernel::RationalQuadratic { alpha } => {
                        let t = u / (2.0 * alpha);
                        let b = 1.0 + t;
                        let k = (-alpha * t.ln_1p()).exp();
                        let factor = k / b;
                        for g in &mut grad_out[..d] {
                            *g *= factor;
                        }
                        grad_out[d] = alpha * k * Self::rq_alpha_bracket(t);
                        k
                    }
                }
            }
            Self::Scale { variance, kernel } => {
                let (g_var, g_inner) = grad_out.split_at_mut(1);
                let inner_val = kernel.eval_pair_and_grad_unchecked(x1, x2, is_self_diag, g_inner);
                let k = variance * inner_val;
                g_var[0] = k;
                for g in g_inner.iter_mut() {
                    *g *= variance;
                }
                k
            }
            Self::Sum(k1, k2) => {
                let n1 = k1.n_params();
                let (g1, g2) = grad_out.split_at_mut(n1);
                let v1 = k1.eval_pair_and_grad_unchecked(x1, x2, is_self_diag, g1);
                let v2 = k2.eval_pair_and_grad_unchecked(x1, x2, is_self_diag, g2);
                v1 + v2
            }
            Self::Product(k1, k2) => {
                let n1 = k1.n_params();
                let (g1, g2) = grad_out.split_at_mut(n1);
                let v1 = k1.eval_pair_and_grad_unchecked(x1, x2, is_self_diag, g1);
                let v2 = k2.eval_pair_and_grad_unchecked(x1, x2, is_self_diag, g2);
                for g in g1.iter_mut() {
                    *g *= v2;
                }
                for g in g2.iter_mut() {
                    *g *= v1;
                }
                v1 * v2
            }
        }
    }

    /// Evaluate $k(x_1, x_2)$ and write $\partial^{(1)}_{x_1} k(x_1, x_2)$ into `grad_x1`.
    fn eval_spatial_grad_first_unchecked(
        &self,
        x1: &[f64],
        x2: &[f64],
        is_self_diag: bool,
        grad_x1: &mut [f64],
    ) -> f64 {
        let d = x1.len();
        match self {
            Self::Rbf { length_scale } => {
                let inv_l2 = 1.0 / (length_scale * length_scale);
                let u = Self::sq_dist(x1, x2) * inv_l2;
                let k = (-0.5 * u).exp();
                let coeff = -inv_l2 * k;
                for j in 0..d {
                    grad_x1[j] = coeff * (x1[j] - x2[j]);
                }
                k
            }
            Self::Matern12 { length_scale } => {
                let r0 = Self::sq_dist(x1, x2).sqrt();
                let k = (-r0 / length_scale).exp();
                if r0 > 0.0 {
                    let coeff = -k / (length_scale * r0);
                    for j in 0..d {
                        grad_x1[j] = coeff * (x1[j] - x2[j]);
                    }
                } else {
                    grad_x1.fill(0.0);
                }
                k
            }
            Self::Matern32 { length_scale } => {
                let inv_l2 = 1.0 / (length_scale * length_scale);
                let a = (3.0 * Self::sq_dist(x1, x2) * inv_l2).sqrt();
                let ea = (-a).exp();
                let coeff = -3.0 * inv_l2 * ea;
                for j in 0..d {
                    grad_x1[j] = coeff * (x1[j] - x2[j]);
                }
                (1.0 + a) * ea
            }
            Self::Matern52 { length_scale } => {
                let inv_l2 = 1.0 / (length_scale * length_scale);
                let a = (5.0 * Self::sq_dist(x1, x2) * inv_l2).sqrt();
                let ea = (-a).exp();
                let coeff = -(5.0 / 3.0) * inv_l2 * (1.0 + a) * ea;
                for j in 0..d {
                    grad_x1[j] = coeff * (x1[j] - x2[j]);
                }
                (1.0 + a + (a * a) / 3.0) * ea
            }
            Self::RationalQuadratic {
                length_scale,
                alpha,
            } => {
                let inv_l2 = 1.0 / (length_scale * length_scale);
                let u = Self::sq_dist(x1, x2) * inv_l2;
                let t = u / (2.0 * alpha);
                let b = 1.0 + t;
                let k = (-alpha * t.ln_1p()).exp();
                let coeff = -(inv_l2 / b) * k;
                for j in 0..d {
                    grad_x1[j] = coeff * (x1[j] - x2[j]);
                }
                k
            }
            Self::Periodic {
                length_scale,
                period,
            } => {
                let r0 = Self::sq_dist(x1, x2).sqrt();
                let gamma = PI * r0 / period;
                let s = gamma.sin();
                let c = gamma.cos();
                let inv_l2 = 1.0 / (length_scale * length_scale);
                let k = (-2.0 * s * s * inv_l2).exp();
                if r0 > 0.0 {
                    let coeff = -(4.0 * PI * s * c * inv_l2 * k) / (period * r0);
                    for j in 0..d {
                        grad_x1[j] = coeff * (x1[j] - x2[j]);
                    }
                } else {
                    grad_x1.fill(0.0);
                }
                k
            }
            Self::Linear { sigma_0 } => {
                let mut ip = 0.0_f64;
                for j in 0..d {
                    ip += x1[j] * x2[j];
                    grad_x1[j] = x2[j];
                }
                sigma_0 * sigma_0 + ip
            }
            Self::WhiteNoise { variance } => {
                grad_x1.fill(0.0);
                if is_self_diag { *variance } else { 0.0 }
            }
            Self::Constant { c } => {
                grad_x1.fill(0.0);
                *c
            }
            Self::Ard {
                base,
                length_scales,
            } => {
                let mut u = 0.0_f64;
                for j in 0..d {
                    let q = (x1[j] - x2[j]) / length_scales[j];
                    u += q * q;
                }
                match base {
                    ArdBaseKernel::Rbf => {
                        let k = (-0.5 * u).exp();
                        for j in 0..d {
                            let inv_lj2 = 1.0 / (length_scales[j] * length_scales[j]);
                            grad_x1[j] = -(x1[j] - x2[j]) * inv_lj2 * k;
                        }
                        k
                    }
                    ArdBaseKernel::Matern12 => {
                        let r = u.sqrt();
                        let k = (-r).exp();
                        if r > 0.0 {
                            let factor = -k / r;
                            for j in 0..d {
                                let inv_lj2 = 1.0 / (length_scales[j] * length_scales[j]);
                                grad_x1[j] = factor * (x1[j] - x2[j]) * inv_lj2;
                            }
                        } else {
                            grad_x1.fill(0.0);
                        }
                        k
                    }
                    ArdBaseKernel::Matern32 => {
                        let a = (3.0 * u).sqrt();
                        let ea = (-a).exp();
                        let factor = -3.0 * ea;
                        for j in 0..d {
                            let inv_lj2 = 1.0 / (length_scales[j] * length_scales[j]);
                            grad_x1[j] = factor * (x1[j] - x2[j]) * inv_lj2;
                        }
                        (1.0 + a) * ea
                    }
                    ArdBaseKernel::Matern52 => {
                        let a = (5.0 * u).sqrt();
                        let ea = (-a).exp();
                        let factor = -(5.0 / 3.0) * (1.0 + a) * ea;
                        for j in 0..d {
                            let inv_lj2 = 1.0 / (length_scales[j] * length_scales[j]);
                            grad_x1[j] = factor * (x1[j] - x2[j]) * inv_lj2;
                        }
                        (1.0 + a + (a * a) / 3.0) * ea
                    }
                    ArdBaseKernel::RationalQuadratic { alpha } => {
                        let t = u / (2.0 * alpha);
                        let b = 1.0 + t;
                        let k = (-alpha * t.ln_1p()).exp();
                        let factor = -k / b;
                        for j in 0..d {
                            let inv_lj2 = 1.0 / (length_scales[j] * length_scales[j]);
                            grad_x1[j] = factor * (x1[j] - x2[j]) * inv_lj2;
                        }
                        k
                    }
                }
            }
            Self::Scale { variance, kernel } => {
                let inner_val =
                    kernel.eval_spatial_grad_first_unchecked(x1, x2, is_self_diag, grad_x1);
                for g in grad_x1.iter_mut() {
                    *g *= variance;
                }
                variance * inner_val
            }
            Self::Sum(k1, k2) => {
                let mut g2 = vec![0.0_f64; d];
                let v1 = k1.eval_spatial_grad_first_unchecked(x1, x2, is_self_diag, grad_x1);
                let v2 = k2.eval_spatial_grad_first_unchecked(x1, x2, is_self_diag, &mut g2);
                for j in 0..d {
                    grad_x1[j] += g2[j];
                }
                v1 + v2
            }
            Self::Product(k1, k2) => {
                let mut g2 = vec![0.0_f64; d];
                let v1 = k1.eval_spatial_grad_first_unchecked(x1, x2, is_self_diag, grad_x1);
                let v2 = k2.eval_spatial_grad_first_unchecked(x1, x2, is_self_diag, &mut g2);
                for j in 0..d {
                    grad_x1[j] = grad_x1[j] * v2 + v1 * g2[j];
                }
                v1 * v2
            }
        }
    }

    /// Evaluate $k(z, z)$ (self-diagonal) and write $\nabla_z k(z, z)$ into `grad_z`.
    fn eval_diag_spatial_grad_unchecked(&self, z: &[f64], grad_z: &mut [f64]) -> f64 {
        let d = z.len();
        match self {
            Self::Rbf { .. }
            | Self::Matern12 { .. }
            | Self::Matern32 { .. }
            | Self::Matern52 { .. }
            | Self::RationalQuadratic { .. }
            | Self::Periodic { .. }
            | Self::Ard { .. } => {
                grad_z.fill(0.0);
                1.0
            }
            Self::Linear { sigma_0 } => {
                let mut z2 = 0.0_f64;
                for j in 0..d {
                    z2 += z[j] * z[j];
                    grad_z[j] = 2.0 * z[j];
                }
                sigma_0 * sigma_0 + z2
            }
            Self::WhiteNoise { variance } => {
                grad_z.fill(0.0);
                *variance
            }
            Self::Constant { c } => {
                grad_z.fill(0.0);
                *c
            }
            Self::Scale { variance, kernel } => {
                let inner_val = kernel.eval_diag_spatial_grad_unchecked(z, grad_z);
                for g in grad_z.iter_mut() {
                    *g *= variance;
                }
                variance * inner_val
            }
            Self::Sum(k1, k2) => {
                let mut g2 = vec![0.0_f64; d];
                let v1 = k1.eval_diag_spatial_grad_unchecked(z, grad_z);
                let v2 = k2.eval_diag_spatial_grad_unchecked(z, &mut g2);
                for j in 0..d {
                    grad_z[j] += g2[j];
                }
                v1 + v2
            }
            Self::Product(k1, k2) => {
                let mut g2 = vec![0.0_f64; d];
                let v1 = k1.eval_diag_spatial_grad_unchecked(z, grad_z);
                let v2 = k2.eval_diag_spatial_grad_unchecked(z, &mut g2);
                for j in 0..d {
                    grad_z[j] = grad_z[j] * v2 + v1 * g2[j];
                }
                v1 * v2
            }
        }
    }
}

// =============================================================================
// Shared Predictive Distribution Output
// =============================================================================

/// Gaussian Process posterior predictive distribution at query locations $X_*$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpPrediction {
    /// Posterior predictive mean $\mu_* \in \mathbb{R}^{N_*}$.
    pub mean: Vec<f64>,
    /// Posterior latent function variance $\operatorname{Var}(f_*) \in \mathbb{R}_{\ge 0}^{N_*}$.
    pub variance: Vec<f64>,
    /// Posterior observation standard deviation $\sqrt{\operatorname{Var}(f_*) + \sigma_n^2}$.
    pub std_dev: Vec<f64>,
}

// =============================================================================
// 2. Exact Gaussian Process (`ExactGp`)
// =============================================================================

/// Configuration for [`ExactGp`] marginal-likelihood inference and L-BFGS-B
/// hyperparameter optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExactGpConfig {
    /// Composable covariance kernel.
    pub kernel: GpKernel,
    /// Initial (or fixed) Gaussian observation noise variance $\sigma_n^2 > 0$.
    pub noise_variance: f64,
    /// Whether to optimize kernel hyperparameters via exact-gradient L-BFGS-B.
    pub optimize_hyperparams: bool,
    /// Whether to optimize observation noise variance $\sigma_n^2$ jointly.
    pub optimize_noise: bool,
    /// Whether to subtract the empirical sample mean $\bar{y}$ before fitting.
    pub fit_mean: bool,
    /// Diagonal numerical stabilization jitter added to $K(X, X) + \sigma_n^2 I$.
    pub jitter: f64,
    /// Box bounds `(min, max)` applied to unconstrained log-parameters during L-BFGS-B.
    pub log_param_bounds: (f64, f64),
    /// Maximum L-BFGS-B iterations.
    pub max_iter: usize,
    /// Infinity-norm projected gradient convergence tolerance.
    pub grad_tol: f64,
}

impl Default for ExactGpConfig {
    fn default() -> Self {
        Self {
            kernel: GpKernel::matern52(1.0).scale(1.0),
            noise_variance: 1e-2,
            optimize_hyperparams: true,
            optimize_noise: true,
            fit_mean: false,
            jitter: 1e-8,
            log_param_bounds: (-12.0, 12.0),
            max_iter: 250,
            grad_tol: 1e-5,
        }
    }
}

impl ExactGpConfig {
    /// Start a fluent [`ExactGpConfigBuilder`] for `kernel`.
    #[must_use]
    pub fn builder(kernel: GpKernel) -> ExactGpConfigBuilder {
        ExactGpConfigBuilder {
            config: Self {
                kernel,
                ..Self::default()
            },
        }
    }

    /// Validate all configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if any
    /// field is out of domain.
    pub fn validate(&self, input_dim: Option<usize>) -> SoResult<()> {
        self.kernel.validate(input_dim)?;
        validate_positive("noise_variance", self.noise_variance)?;
        validate_non_negative("jitter", self.jitter)?;
        validate_log_bounds(self.log_param_bounds)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "ExactGpConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_non_negative("grad_tol", self.grad_tol)?;
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`ExactGpConfig`].
#[derive(Debug, Clone)]
pub struct ExactGpConfigBuilder {
    config: ExactGpConfig,
}

impl ExactGpConfigBuilder {
    /// Set initial or fixed noise variance $\sigma_n^2 > 0$.
    #[must_use]
    pub const fn with_noise_variance(mut self, noise_variance: f64) -> Self {
        self.config.noise_variance = noise_variance;
        self
    }

    /// Enable or disable kernel hyperparameter optimization.
    #[must_use]
    pub const fn with_optimize_hyperparams(mut self, optimize: bool) -> Self {
        self.config.optimize_hyperparams = optimize;
        self
    }

    /// Enable or disable noise variance optimization.
    #[must_use]
    pub const fn with_optimize_noise(mut self, optimize: bool) -> Self {
        self.config.optimize_noise = optimize;
        self
    }

    /// Enable or disable empirical response centering.
    #[must_use]
    pub const fn with_fit_mean(mut self, fit_mean: bool) -> Self {
        self.config.fit_mean = fit_mean;
        self
    }

    /// Set diagonal stabilization jitter ($\ge 0$).
    #[must_use]
    pub const fn with_jitter(mut self, jitter: f64) -> Self {
        self.config.jitter = jitter;
        self
    }

    /// Set log-parameter box bounds `(low, high)` for L-BFGS-B.
    #[must_use]
    pub const fn with_log_param_bounds(mut self, low: f64, high: f64) -> Self {
        self.config.log_param_bounds = (low, high);
        self
    }

    /// Set maximum L-BFGS-B iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.config.max_iter = max_iter;
        self
    }

    /// Set L-BFGS-B projected gradient tolerance.
    #[must_use]
    pub const fn with_grad_tol(mut self, grad_tol: f64) -> Self {
        self.config.grad_tol = grad_tol;
        self
    }
}

impl ConfigBuilder for ExactGpConfigBuilder {
    type Config = ExactGpConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate(None)?;
        Ok(self.config)
    }
}

/// Exact $O(N^3)$ Gaussian Process regression estimator.
#[derive(Debug, Clone, Copy)]
pub struct ExactGp;

impl ExactGp {
    /// Start a fluent [`ExactGpConfigBuilder`] for `kernel`.
    #[must_use]
    pub fn builder(kernel: GpKernel) -> ExactGpConfigBuilder {
        ExactGpConfig::builder(kernel)
    }

    /// Evaluate the exact log-marginal likelihood $\ell(\theta, \sigma_n^2)$ and
    /// its exact analytic gradient with respect to unconstrained log kernel
    /// parameters and $\ln \sigma_n^2$.
    ///
    /// Returns `(log_marginal_likelihood, grad_log_kernel_params, grad_log_noise_var)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, dimension mismatch, or non-SPD Gram matrix.
    pub fn log_marginal_likelihood_and_grad(
        x: MatRef<'_, f64>,
        y: &[f64],
        kernel: &GpKernel,
        noise_variance: f64,
        jitter: f64,
    ) -> SoResult<(f64, Vec<f64>, f64)> {
        let (n, d) = validate_xy_matrix(x, y, "ExactGp::log_marginal_likelihood_and_grad")?;
        kernel.validate(Some(d))?;
        validate_positive("noise_variance", noise_variance)?;
        validate_non_negative("jitter", jitter)?;
        let x_rm = mat_to_row_major(x);
        Self::eval_lml_and_grad_rm(&x_rm, n, d, y, kernel, noise_variance, jitter)
    }

    fn eval_lml_and_grad_rm(
        x_rm: &[f64],
        n: usize,
        d: usize,
        y0: &[f64],
        kernel: &GpKernel,
        noise_variance: f64,
        jitter: f64,
    ) -> SoResult<(f64, Vec<f64>, f64)> {
        if let Some(fast) = FastExactKernelSpec::from_kernel(kernel) {
            let dists = PrecomputedLowerDists::new(x_rm, n, d, fast.needs_sqrt())?;
            let mut scratch = FastExactScratch::new(n);
            let (lml, g_s2, g_l, g_n) = fast.eval_lml_and_grad(
                &dists,
                y0,
                fast.variance,
                fast.length_scale,
                noise_variance,
                jitter,
                &mut scratch,
            )?;
            let grad_k = if fast.has_scale {
                vec![g_s2, g_l]
            } else {
                vec![g_l]
            };
            return Ok((lml, grad_k, g_n));
        }

        let mut k_y = kernel.gram_from_row_major(x_rm, n, d);
        let diag_add = noise_variance + jitter;
        for i in 0..n {
            k_y[(i, i)] += diag_add;
        }
        let chol = FastChol::factor_lower(&mut k_y)?;
        let alpha_col = chol.solve(col_ref_from_slice(y0))?;
        let alpha = alpha_col.as_slice();
        let quad = dot(y0, alpha)?;
        let log_det = chol.log_det();
        let lml = -0.5 * (quad + log_det + (n as f64) * (2.0 * PI).ln());
        if !lml.is_finite() {
            return Err(SoError::NumericalInstability(
                "ExactGp: non-finite log-marginal likelihood".to_owned(),
            ));
        }

        let k_inv = chol.inverse()?;
        let n_k = kernel.n_params();

        // Column-major lower-triangle traversal (j outer, i inner) for stride-1 cache hits.
        let (grad_k, grad_log_noise) = if should_parallelize(n, 128) {
            let col_contribs: Vec<(Vec<f64>, f64)> = (0..n)
                .into_par_iter()
                .map(|j| {
                    let mut local_g = vec![0.0_f64; n_k];
                    let mut dk = vec![0.0_f64; n_k];
                    let xj = &x_rm[j * d..(j + 1) * d];
                    let aj = alpha[j];
                    let w_jj = aj * aj - k_inv[(j, j)];
                    let _ = kernel.eval_pair_and_grad_unchecked(xj, xj, true, &mut dk);
                    for p in 0..n_k {
                        local_g[p] += 0.5 * w_jj * dk[p];
                    }
                    let local_gn = 0.5 * noise_variance * w_jj;
                    for i in (j + 1)..n {
                        let xi = &x_rm[i * d..(i + 1) * d];
                        let w_ij = alpha[i] * aj - k_inv[(i, j)];
                        let _ = kernel.eval_pair_and_grad_unchecked(xi, xj, false, &mut dk);
                        for p in 0..n_k {
                            local_g[p] += w_ij * dk[p];
                        }
                    }
                    (local_g, local_gn)
                })
                .collect();
            let mut g_k = vec![0.0_f64; n_k];
            let mut g_n = 0.0_f64;
            for (lg, lgn) in col_contribs {
                for p in 0..n_k {
                    g_k[p] += lg[p];
                }
                g_n += lgn;
            }
            (g_k, g_n)
        } else {
            let mut g_k = vec![0.0_f64; n_k];
            let mut dk = vec![0.0_f64; n_k];
            let mut g_n = 0.0_f64;
            for j in 0..n {
                let xj = &x_rm[j * d..(j + 1) * d];
                let aj = alpha[j];
                let w_jj = aj * aj - k_inv[(j, j)];
                let _ = kernel.eval_pair_and_grad_unchecked(xj, xj, true, &mut dk);
                for p in 0..n_k {
                    g_k[p] += 0.5 * w_jj * dk[p];
                }
                g_n += 0.5 * noise_variance * w_jj;
                for i in (j + 1)..n {
                    let xi = &x_rm[i * d..(i + 1) * d];
                    let w_ij = alpha[i] * aj - k_inv[(i, j)];
                    let _ = kernel.eval_pair_and_grad_unchecked(xi, xj, false, &mut dk);
                    for p in 0..n_k {
                        g_k[p] += w_ij * dk[p];
                    }
                }
            }
            (g_k, g_n)
        };

        Ok((lml, grad_k, grad_log_noise))
    }

    /// Fit an exact Gaussian Process model on design matrix `x` ($N \times d$)
    /// and response vector `y` ($N$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, dimension mismatch, or factorization failure.
    pub fn fit(x: MatRef<'_, f64>, y: &[f64], config: &ExactGpConfig) -> SoResult<ExactGpFit> {
        let (n, d) = validate_xy_matrix(x, y, "ExactGp::fit")?;
        config.validate(Some(d))?;
        let x_rm = mat_to_row_major(x);
        let (mean_y, y0) = compute_mean_and_centered(y, config.fit_mean);

        let mut opt_kernel = config.kernel.clone();
        let mut opt_noise = config.noise_variance;
        let mut n_iter = 0usize;
        let mut converged = true;

        let n_k = opt_kernel.n_params();
        let do_k = config.optimize_hyperparams && n_k > 0;
        let do_n = config.optimize_noise;
        let fast_spec = FastExactKernelSpec::from_kernel(&opt_kernel);
        let fast_dists = if let Some(fast) = fast_spec {
            Some(PrecomputedLowerDists::new(&x_rm, n, d, fast.needs_sqrt())?)
        } else {
            None
        };

        if do_k || do_n {
            let mut x0 = Vec::with_capacity(usize::from(do_k) * n_k + usize::from(do_n));
            if do_k {
                x0.extend_from_slice(&opt_kernel.pack_log_params()?);
            }
            if do_n {
                x0.push(opt_noise.ln());
            }
            let (lo, hi) = config.log_param_bounds;
            for v in &mut x0 {
                *v = v.clamp(lo, hi);
            }
            let bounds = Bounds::uniform(x0.len(), Some(lo), Some(hi))?;
            let (best_x, iters, conv) = if let (Some(fast), Some(dists)) = (fast_spec, &fast_dists)
            {
                let obj = FastExactGpObjective {
                    dists,
                    y0: &y0,
                    spec: fast,
                    fixed_noise: opt_noise,
                    jitter: config.jitter,
                    opt_k: do_k,
                    opt_n: do_n,
                    scratch: RefCell::new(FastExactScratch::new(n)),
                };
                run_lbfgs_b_with_polish(&obj, &x0, &bounds, config.max_iter, config.grad_tol, n)?
            } else {
                let obj = ExactGpObjective {
                    x_rm: &x_rm,
                    n,
                    d,
                    y0: &y0,
                    template: &opt_kernel,
                    fixed_noise: opt_noise,
                    jitter: config.jitter,
                    opt_k: do_k,
                    opt_n: do_n,
                    n_k,
                };
                run_lbfgs_b_with_polish(&obj, &x0, &bounds, config.max_iter, config.grad_tol, n)?
            };
            n_iter = iters;
            converged = conv;
            let mut offset = 0usize;
            if do_k {
                opt_kernel = opt_kernel.with_log_params(&best_x[..n_k])?;
                offset = n_k;
            }
            if do_n {
                opt_noise = best_x[offset].exp();
            }
        }

        // Final Cholesky factorization at optimal hyperparameters.
        let mut k_y = if let (Some(opt_fast), Some(dists)) =
            (FastExactKernelSpec::from_kernel(&opt_kernel), &fast_dists)
        {
            let mut scratch = FastExactScratch::new(n);
            opt_fast.fill_lower_gram(
                dists,
                opt_fast.variance,
                opt_fast.length_scale,
                opt_noise + config.jitter,
                &mut scratch,
            )?;
            scratch.k_y
        } else {
            let mut k = opt_kernel.gram_from_row_major(&x_rm, n, d);
            for i in 0..n {
                k[(i, i)] += opt_noise + config.jitter;
            }
            k
        };
        let chol = FastChol::factor_lower(&mut k_y)?;
        let alpha_col = chol.solve(col_ref_from_slice(&y0))?;
        let alpha = alpha_col.as_slice().to_vec();
        let quad = dot(&y0, &alpha)?;
        let lml = -0.5 * (quad + chol.log_det() + (n as f64) * (2.0 * PI).ln());

        Ok(ExactGpFit {
            kernel: opt_kernel,
            noise_variance: opt_noise,
            jitter: config.jitter,
            mean_y,
            log_marginal_likelihood: lml,
            n_train: n,
            n_features: d,
            n_iter,
            converged,
            x_train_rm: x_rm,
            alpha,
            chol,
        })
    }
}

#[derive(Debug, Clone, Copy)]
enum FastStationaryKind {
    Rbf,
    Matern12,
    Matern32,
    Matern52,
}

#[derive(Debug, Clone, Copy)]
struct FastExactKernelSpec {
    kind: FastStationaryKind,
    has_scale: bool,
    variance: f64,
    length_scale: f64,
}

struct PrecomputedLowerDists {
    n: usize,
    /// Squared pairwise distances $\|x_i - x_j\|_2^2$ in column-major lower-triangle order (`j < i`).
    r2_lower: Vec<f64>,
    /// Pairwise Euclidean distances $\|x_i - x_j\|_2$ (populated when needed by Matérn).
    r_lower: Vec<f64>,
}

impl PrecomputedLowerDists {
    fn new(x_rm: &[f64], n: usize, d: usize, need_sqrt: bool) -> SoResult<Self> {
        let m_tri = n * n.saturating_sub(1) / 2;
        let mut r2_lower = Vec::with_capacity(m_tri);
        for j in 0..n {
            let xj = &x_rm[j * d..(j + 1) * d];
            for i in (j + 1)..n {
                let xi = &x_rm[i * d..(i + 1) * d];
                r2_lower.push(GpKernel::sq_dist(xi, xj));
            }
        }
        let r_lower = if need_sqrt && !r2_lower.is_empty() {
            let mut r = vec![0.0_f64; m_tri];
            vml_sqrt_into(&r2_lower, &mut r)?;
            r
        } else {
            Vec::new()
        };
        Ok(Self {
            n,
            r2_lower,
            r_lower,
        })
    }
}

struct FastExactScratch {
    k_y: Mat<f64>,
    arg_buf: Vec<f64>,
    exp_buf: Vec<f64>,
}

impl FastExactScratch {
    fn new(n: usize) -> Self {
        let m_tri = n * n.saturating_sub(1) / 2;
        Self {
            k_y: Mat::<f64>::zeros(n, n),
            arg_buf: vec![0.0_f64; m_tri],
            exp_buf: vec![0.0_f64; m_tri],
        }
    }
}

impl FastExactKernelSpec {
    fn from_kernel(kernel: &GpKernel) -> Option<Self> {
        match kernel {
            GpKernel::Rbf { length_scale } => Some(Self {
                kind: FastStationaryKind::Rbf,
                has_scale: false,
                variance: 1.0,
                length_scale: *length_scale,
            }),
            GpKernel::Matern12 { length_scale } => Some(Self {
                kind: FastStationaryKind::Matern12,
                has_scale: false,
                variance: 1.0,
                length_scale: *length_scale,
            }),
            GpKernel::Matern32 { length_scale } => Some(Self {
                kind: FastStationaryKind::Matern32,
                has_scale: false,
                variance: 1.0,
                length_scale: *length_scale,
            }),
            GpKernel::Matern52 { length_scale } => Some(Self {
                kind: FastStationaryKind::Matern52,
                has_scale: false,
                variance: 1.0,
                length_scale: *length_scale,
            }),
            GpKernel::Scale { variance, kernel } => match kernel.as_ref() {
                GpKernel::Rbf { length_scale } => Some(Self {
                    kind: FastStationaryKind::Rbf,
                    has_scale: true,
                    variance: *variance,
                    length_scale: *length_scale,
                }),
                GpKernel::Matern12 { length_scale } => Some(Self {
                    kind: FastStationaryKind::Matern12,
                    has_scale: true,
                    variance: *variance,
                    length_scale: *length_scale,
                }),
                GpKernel::Matern32 { length_scale } => Some(Self {
                    kind: FastStationaryKind::Matern32,
                    has_scale: true,
                    variance: *variance,
                    length_scale: *length_scale,
                }),
                GpKernel::Matern52 { length_scale } => Some(Self {
                    kind: FastStationaryKind::Matern52,
                    has_scale: true,
                    variance: *variance,
                    length_scale: *length_scale,
                }),
                _ => None,
            },
            _ => None,
        }
    }

    #[inline]
    const fn needs_sqrt(self) -> bool {
        !matches!(self.kind, FastStationaryKind::Rbf)
    }

    fn fill_lower_gram(
        self,
        dists: &PrecomputedLowerDists,
        s2: f64,
        l: f64,
        diag_add: f64,
        scratch: &mut FastExactScratch,
    ) -> SoResult<()> {
        let n = dists.n;
        let m_tri = dists.r2_lower.len();
        match self.kind {
            FastStationaryKind::Rbf => {
                let neg_half_inv_l2 = -0.5 / (l * l);
                for (dst, &r2) in scratch.arg_buf.iter_mut().zip(dists.r2_lower.iter()) {
                    *dst = neg_half_inv_l2 * r2;
                }
            }
            FastStationaryKind::Matern12 => {
                let neg_inv_l = -1.0 / l;
                for (dst, &r) in scratch.arg_buf.iter_mut().zip(dists.r_lower.iter()) {
                    *dst = neg_inv_l * r;
                }
            }
            FastStationaryKind::Matern32 => {
                let neg_c = -(3.0_f64.sqrt()) / l;
                for (dst, &r) in scratch.arg_buf.iter_mut().zip(dists.r_lower.iter()) {
                    *dst = neg_c * r;
                }
            }
            FastStationaryKind::Matern52 => {
                let neg_c = -(5.0_f64.sqrt()) / l;
                for (dst, &r) in scratch.arg_buf.iter_mut().zip(dists.r_lower.iter()) {
                    *dst = neg_c * r;
                }
            }
        }
        if m_tri > 0 {
            vml_exp_into(&scratch.arg_buf, &mut scratch.exp_buf)?;
        }

        let diag_val = s2 + diag_add;
        let mut idx = 0usize;
        match self.kind {
            FastStationaryKind::Rbf | FastStationaryKind::Matern12 => {
                for j in 0..n {
                    scratch.k_y[(j, j)] = diag_val;
                    for i in (j + 1)..n {
                        scratch.k_y[(i, j)] = s2 * scratch.exp_buf[idx];
                        idx += 1;
                    }
                }
            }
            FastStationaryKind::Matern32 => {
                for j in 0..n {
                    scratch.k_y[(j, j)] = diag_val;
                    for i in (j + 1)..n {
                        let a = -scratch.arg_buf[idx];
                        scratch.k_y[(i, j)] = s2 * (1.0 + a) * scratch.exp_buf[idx];
                        idx += 1;
                    }
                }
            }
            FastStationaryKind::Matern52 => {
                for j in 0..n {
                    scratch.k_y[(j, j)] = diag_val;
                    for i in (j + 1)..n {
                        let a = -scratch.arg_buf[idx];
                        scratch.k_y[(i, j)] = s2 * (1.0 + a + (a * a) / 3.0) * scratch.exp_buf[idx];
                        idx += 1;
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "fast stationary ExactGp evaluator reuses precomputed distances and scratch buffers"
    )]
    fn eval_lml_only(
        self,
        dists: &PrecomputedLowerDists,
        y0: &[f64],
        s2: f64,
        l: f64,
        noise_variance: f64,
        jitter: f64,
        scratch: &mut FastExactScratch,
    ) -> SoResult<f64> {
        let n = dists.n;
        self.fill_lower_gram(dists, s2, l, noise_variance + jitter, scratch)?;
        let chol = FastChol::factor_lower(&mut scratch.k_y)?;
        let alpha_col = chol.solve(col_ref_from_slice(y0))?;
        let quad = dot(y0, alpha_col.as_slice())?;
        let lml = -0.5 * (quad + chol.log_det() + (n as f64) * (2.0 * PI).ln());
        if !lml.is_finite() {
            return Err(SoError::NumericalInstability(
                "ExactGp: non-finite log-marginal likelihood".to_owned(),
            ));
        }
        Ok(lml)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "fast stationary ExactGp evaluator reuses precomputed distances and scratch buffers"
    )]
    fn eval_lml_and_grad(
        self,
        dists: &PrecomputedLowerDists,
        y0: &[f64],
        s2: f64,
        l: f64,
        noise_variance: f64,
        jitter: f64,
        scratch: &mut FastExactScratch,
    ) -> SoResult<(f64, f64, f64, f64)> {
        let n = dists.n;
        self.fill_lower_gram(dists, s2, l, noise_variance + jitter, scratch)?;
        let chol = FastChol::factor_lower(&mut scratch.k_y)?;
        let alpha_col = chol.solve(col_ref_from_slice(y0))?;
        let alpha = alpha_col.as_slice();
        let quad = dot(y0, alpha)?;
        let lml = -0.5 * (quad + chol.log_det() + (n as f64) * (2.0 * PI).ln());
        if !lml.is_finite() {
            return Err(SoError::NumericalInstability(
                "ExactGp: non-finite log-marginal likelihood".to_owned(),
            ));
        }
        let k_inv = chol.inverse()?;

        let mut g_s2 = 0.0_f64;
        let mut g_l = 0.0_f64;
        let mut g_noise = 0.0_f64;

        for (j, &aj) in alpha.iter().enumerate() {
            let w_jj = aj * aj - k_inv[(j, j)];
            g_s2 += 0.5 * w_jj * s2;
            g_noise += 0.5 * noise_variance * w_jj;
        }

        let mut idx = 0usize;
        match self.kind {
            FastStationaryKind::Rbf => {
                for j in 0..n {
                    let aj = alpha[j];
                    for i in (j + 1)..n {
                        let w_ij = alpha[i] * aj - k_inv[(i, j)];
                        let k_ij = s2 * scratch.exp_buf[idx];
                        let u = -2.0 * scratch.arg_buf[idx];
                        g_s2 += w_ij * k_ij;
                        g_l += w_ij * u * k_ij;
                        idx += 1;
                    }
                }
            }
            FastStationaryKind::Matern12 => {
                for j in 0..n {
                    let aj = alpha[j];
                    for i in (j + 1)..n {
                        let w_ij = alpha[i] * aj - k_inv[(i, j)];
                        let k_ij = s2 * scratch.exp_buf[idx];
                        let s = -scratch.arg_buf[idx];
                        g_s2 += w_ij * k_ij;
                        g_l += w_ij * s * k_ij;
                        idx += 1;
                    }
                }
            }
            FastStationaryKind::Matern32 => {
                for j in 0..n {
                    let aj = alpha[j];
                    for i in (j + 1)..n {
                        let w_ij = alpha[i] * aj - k_inv[(i, j)];
                        let a = -scratch.arg_buf[idx];
                        let se = s2 * scratch.exp_buf[idx];
                        g_s2 += w_ij * (1.0 + a) * se;
                        g_l += w_ij * (a * a) * se;
                        idx += 1;
                    }
                }
            }
            FastStationaryKind::Matern52 => {
                for j in 0..n {
                    let aj = alpha[j];
                    for i in (j + 1)..n {
                        let w_ij = alpha[i] * aj - k_inv[(i, j)];
                        let a = -scratch.arg_buf[idx];
                        let se = s2 * scratch.exp_buf[idx];
                        let a2_over_3 = (a * a) / 3.0;
                        g_s2 += w_ij * (1.0 + a + a2_over_3) * se;
                        g_l += w_ij * a2_over_3 * (1.0 + a) * se;
                        idx += 1;
                    }
                }
            }
        }
        Ok((lml, g_s2, g_l, g_noise))
    }
}

struct FastExactGpObjective<'a> {
    dists: &'a PrecomputedLowerDists,
    y0: &'a [f64],
    spec: FastExactKernelSpec,
    fixed_noise: f64,
    jitter: f64,
    opt_k: bool,
    opt_n: bool,
    scratch: RefCell<FastExactScratch>,
}

impl FastExactGpObjective<'_> {
    fn decode(&self, theta: &[f64]) -> SoResult<(f64, f64, f64)> {
        let mut offset = 0usize;
        let (s2, l) = if self.opt_k {
            if self.spec.has_scale {
                let v = GpKernel::exp_checked(theta[offset], "scale.variance")?;
                let ls = GpKernel::exp_checked(theta[offset + 1], "length_scale")?;
                offset += 2;
                (v, ls)
            } else {
                let ls = GpKernel::exp_checked(theta[offset], "length_scale")?;
                offset += 1;
                (self.spec.variance, ls)
            }
        } else {
            (self.spec.variance, self.spec.length_scale)
        };
        let noise = if self.opt_n {
            let nv = theta[offset].exp();
            validate_positive("noise_variance", nv)?;
            nv
        } else {
            self.fixed_noise
        };
        Ok((s2, l, noise))
    }
}

impl ScalarObjective for FastExactGpObjective<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        let (s2, l, noise) = self.decode(x)?;
        let mut scratch = self.scratch.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("ExactGp scratch reentrant borrow".to_owned())
        })?;
        let lml = self.spec.eval_lml_only(
            self.dists,
            self.y0,
            s2,
            l,
            noise,
            self.jitter,
            &mut scratch,
        )?;
        Ok(-lml)
    }
}

impl DiffObjective for FastExactGpObjective<'_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let (s2, l, noise) = self.decode(x)?;
        let mut scratch = self.scratch.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("ExactGp scratch reentrant borrow".to_owned())
        })?;
        let (lml, g_s2, g_l, g_n) = self.spec.eval_lml_and_grad(
            self.dists,
            self.y0,
            s2,
            l,
            noise,
            self.jitter,
            &mut scratch,
        )?;
        let mut offset = 0usize;
        if self.opt_k {
            if self.spec.has_scale {
                grad[offset] = -g_s2;
                grad[offset + 1] = -g_l;
                offset += 2;
            } else {
                grad[offset] = -g_l;
                offset += 1;
            }
        }
        if self.opt_n {
            grad[offset] = -g_n;
        }
        Ok(-lml)
    }
}

struct ExactGpObjective<'a> {
    x_rm: &'a [f64],
    n: usize,
    d: usize,
    y0: &'a [f64],
    template: &'a GpKernel,
    fixed_noise: f64,
    jitter: f64,
    opt_k: bool,
    opt_n: bool,
    n_k: usize,
}

impl ExactGpObjective<'_> {
    fn decode(&self, theta: &[f64]) -> SoResult<(GpKernel, f64)> {
        let mut offset = 0usize;
        let kernel = if self.opt_k {
            offset = self.n_k;
            self.template.with_log_params(&theta[..self.n_k])?
        } else {
            self.template.clone()
        };
        let noise = if self.opt_n {
            let v = theta[offset].exp();
            validate_positive("noise_variance", v)?;
            v
        } else {
            self.fixed_noise
        };
        Ok((kernel, noise))
    }
}

impl ScalarObjective for ExactGpObjective<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        let (kernel, noise) = self.decode(x)?;
        let mut k_y = kernel.gram_from_row_major(self.x_rm, self.n, self.d);
        let diag_add = noise + self.jitter;
        for i in 0..self.n {
            k_y[(i, i)] += diag_add;
        }
        let chol = FastChol::factor_lower(&mut k_y)?;
        let alpha_col = chol.solve(col_ref_from_slice(self.y0))?;
        let quad = dot(self.y0, alpha_col.as_slice())?;
        let lml = -0.5 * (quad + chol.log_det() + (self.n as f64) * (2.0 * PI).ln());
        Ok(-lml)
    }
}

impl DiffObjective for ExactGpObjective<'_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let (kernel, noise) = self.decode(x)?;
        let (lml, g_k, g_n) = ExactGp::eval_lml_and_grad_rm(
            self.x_rm,
            self.n,
            self.d,
            self.y0,
            &kernel,
            noise,
            self.jitter,
        )?;
        let mut offset = 0usize;
        if self.opt_k {
            for p in 0..self.n_k {
                grad[p] = -g_k[p];
            }
            offset = self.n_k;
        }
        if self.opt_n {
            grad[offset] = -g_n;
        }
        Ok(-lml)
    }
}

/// Fitted exact Gaussian Process model returned by [`ExactGp::fit`].
pub struct ExactGpFit {
    /// Fitted (or fixed) covariance kernel.
    pub kernel: GpKernel,
    /// Fitted (or fixed) Gaussian noise variance $\sigma_n^2$.
    pub noise_variance: f64,
    /// Diagonal stabilization jitter used during factorization.
    pub jitter: f64,
    /// Mean offset subtracted from training responses (`0.0` when `fit_mean == false`).
    pub mean_y: f64,
    /// Exact log-marginal likelihood $\ln p(y \mid X, \hat{\theta})$.
    pub log_marginal_likelihood: f64,
    /// Number of training observations $N$.
    pub n_train: usize,
    /// Number of input features $d$.
    pub n_features: usize,
    /// Number of L-BFGS-B iterations completed (`0` if optimization was disabled).
    pub n_iter: usize,
    /// Whether L-BFGS-B met its stopping tolerance (`true` if optimization was disabled).
    pub converged: bool,
    x_train_rm: Vec<f64>,
    alpha: Vec<f64>,
    chol: FastChol,
}

impl ExactGpFit {
    /// Predict posterior mean, latent variance, and observation standard deviation
    /// at query inputs `x_star` ($N_* \times d$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty/non-finite inputs or feature dimension mismatch.
    pub fn predict(&self, x_star: MatRef<'_, f64>) -> SoResult<GpPrediction> {
        validate_finite_mat("x_star", x_star)?;
        let n_star = x_star.nrows();
        if n_star == 0 {
            return Err(SoError::InvalidInput(
                "ExactGpFit::predict requires at least one query row".to_owned(),
            ));
        }
        if x_star.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "ExactGpFit::predict feature dimension".to_owned(),
                expected: self.n_features,
                actual: x_star.ncols(),
            });
        }
        let xs_rm = mat_to_row_major(x_star);
        let k_fs = self.kernel.cross_gram_from_row_major(
            &self.x_train_rm,
            self.n_train,
            &xs_rm,
            n_star,
            self.n_features,
        );
        let mut mean = mat_vec_mul(k_fs.as_ref().transpose(), &self.alpha)?;
        for m in &mut mean {
            *m += self.mean_y;
        }
        let v = self.chol.solve_lower_mat(k_fs.as_ref())?;
        let k_ss_diag = self
            .kernel
            .diag_from_row_major(&xs_rm, n_star, self.n_features);
        let mut variance = Vec::with_capacity(n_star);
        let mut std_dev = Vec::with_capacity(n_star);
        for q in 0..n_star {
            let mut v_sq = 0.0_f64;
            for i in 0..self.n_train {
                let viq = v[(i, q)];
                v_sq += viq * viq;
            }
            let var_q = (k_ss_diag[q] - v_sq).max(0.0);
            variance.push(var_q);
            std_dev.push((var_q + self.noise_variance).sqrt());
        }
        Ok(GpPrediction {
            mean,
            variance,
            std_dev,
        })
    }

    /// Predict the posterior mean vector $\mu_* \in \mathbb{R}^{N_*}$ and full
    /// symmetric posterior latent covariance matrix $\Sigma_* \in \mathbb{R}^{N_* \times N_*}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty/non-finite inputs or feature dimension mismatch.
    pub fn predict_cov(&self, x_star: MatRef<'_, f64>) -> SoResult<(Vec<f64>, Mat<f64>)> {
        validate_finite_mat("x_star", x_star)?;
        let n_star = x_star.nrows();
        if n_star == 0 {
            return Err(SoError::InvalidInput(
                "ExactGpFit::predict_cov requires at least one query row".to_owned(),
            ));
        }
        if x_star.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "ExactGpFit::predict_cov feature dimension".to_owned(),
                expected: self.n_features,
                actual: x_star.ncols(),
            });
        }
        let xs_rm = mat_to_row_major(x_star);
        let k_fs = self.kernel.cross_gram_from_row_major(
            &self.x_train_rm,
            self.n_train,
            &xs_rm,
            n_star,
            self.n_features,
        );
        let mut mean = mat_vec_mul(k_fs.as_ref().transpose(), &self.alpha)?;
        for m in &mut mean {
            *m += self.mean_y;
        }
        let v = self.chol.solve_lower_mat(k_fs.as_ref())?;
        let vtv = gram_xtx(v.as_ref())?;
        let mut cov = self
            .kernel
            .gram_from_row_major(&xs_rm, n_star, self.n_features);
        for i in 0..n_star {
            for j in 0..n_star {
                cov[(i, j)] -= vtv[(i, j)];
            }
            if cov[(i, i)] < 0.0 {
                cov[(i, i)] = 0.0;
            }
        }
        symmetrize(&mut cov)?;
        Ok((mean, cov))
    }

    /// Build a formatted [`SummaryTable`] describing the fitted hyperparameters
    /// and marginal likelihood.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut tbl = SummaryTable::new("Exact Gaussian Process Results");
        tbl.metadata
            .push(("Observations".to_owned(), self.n_train.to_string()));
        tbl.metadata
            .push(("Features".to_owned(), self.n_features.to_string()));
        tbl.metadata.push((
            "Log Marginal Likelihood".to_owned(),
            format!("{:.6}", self.log_marginal_likelihood),
        ));
        tbl.metadata.push((
            "Noise Variance".to_owned(),
            format!("{:.6e}", self.noise_variance),
        ));
        tbl.metadata
            .push(("Converged".to_owned(), self.converged.to_string()));
        tbl.metadata
            .push(("Iterations".to_owned(), self.n_iter.to_string()));

        let names = self.kernel.param_names();
        if let Ok(log_p) = self.kernel.pack_log_params() {
            for (name, lp) in names.into_iter().zip(log_p) {
                tbl.rows.push(make_param_summary_row(name, lp.exp()));
            }
        }
        tbl.rows.push(make_param_summary_row(
            "noise_variance".to_owned(),
            self.noise_variance,
        ));
        tbl
    }
}

impl Predictable<MatRef<'_, f64>> for ExactGpFit {
    type Output = GpPrediction;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        Self::predict(self, *input)
    }
}

// =============================================================================
// 3. Hilbert-Space Gaussian Process (`Hsgp` — Solin & Särkkä 2020)
// =============================================================================

/// Supported stationary isotropic/ARD kernel families for Hilbert-Space GP
/// spectral expansion ([`HsgpModel`] and [`crate::ModelBuilder::add_hsgp`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HsgpKernel {
    /// Squared-Exponential (RBF) spectral density.
    Rbf,
    /// Matérn $\nu = 1/2$ spectral density.
    Matern12,
    /// Matérn $\nu = 3/2$ spectral density.
    Matern32,
    /// Matérn $\nu = 5/2$ spectral density.
    Matern52,
    /// Rational Quadratic spectral density (Bessel / log-Gamma mixture).
    RationalQuadratic,
}

/// Precomputed Solin–Särkkä (2020) Dirichlet Laplacian tensor-product basis
/// on centered domain $[-L_0, L_0] \times \dots \times [-L_{d-1}, L_{d-1}]$ for
/// $d \in \{1, 2, 3\}$.
#[derive(Debug, Clone)]
pub struct HsgpBasis {
    input_dim: usize,
    n_basis: Vec<usize>,
    boundary_factors: Vec<f64>,
    centers: Vec<f64>,
    boundaries: Vec<f64>,
    /// Multi-index frequency vectors $\boldsymbol{\omega}_j \in \mathbb{R}^d$, flattened row-major ($M \times d$).
    omegas_flat: Vec<f64>,
    n_basis_total: usize,
    /// Precomputed basis design matrix $\Phi \in \mathbb{R}^{N \times M}$ on training inputs.
    phi: Mat<f64>,
}

impl HsgpBasis {
    /// Construct a centered Dirichlet Laplacian basis from training inputs `x`
    /// ($N \times d$, $d \in \{1, 2, 3\}$), per-dimension basis counts `n_basis`,
    /// and boundary inflation factors `boundary_factors` ($c_r \ge 1.2$).
    ///
    /// If `n_basis` or `boundary_factors` has length `1` while `d > 1`, its
    /// scalar value is broadcast across all `d` dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `d` is outside `1..=3`, inputs are empty/non-finite,
    /// any basis count is `0`, or any boundary factor is `< 1.2`.
    pub fn new(x: MatRef<'_, f64>, n_basis: &[usize], boundary_factors: &[f64]) -> SoResult<Self> {
        validate_finite_mat("x", x)?;
        let n = x.nrows();
        let d = x.ncols();
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "HsgpBasis::new".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if !(1..=3).contains(&d) {
            return Err(SoError::InvalidInput(format!(
                "HSGP supports input dimensions d in 1..=3, got {d}"
            )));
        }

        let m_per_dim = if n_basis.len() == 1 {
            vec![n_basis[0]; d]
        } else if n_basis.len() == d {
            n_basis.to_vec()
        } else {
            return Err(SoError::DimensionMismatch {
                context: "HsgpBasis::new n_basis vs input_dim".to_owned(),
                expected: d,
                actual: n_basis.len(),
            });
        };
        let mut n_basis_total = 1usize;
        for (r, &mr) in m_per_dim.iter().enumerate() {
            if mr == 0 {
                return Err(SoError::InvalidInput(format!(
                    "HsgpBasis::new: n_basis[{r}] must be >= 1"
                )));
            }
            n_basis_total = n_basis_total.checked_mul(mr).ok_or_else(|| {
                SoError::InvalidInput("HsgpBasis::new: total basis size overflow".to_owned())
            })?;
        }

        let c_per_dim = if boundary_factors.is_empty() {
            vec![1.5; d]
        } else if boundary_factors.len() == 1 {
            vec![boundary_factors[0]; d]
        } else if boundary_factors.len() == d {
            boundary_factors.to_vec()
        } else {
            return Err(SoError::DimensionMismatch {
                context: "HsgpBasis::new boundary_factors vs input_dim".to_owned(),
                expected: d,
                actual: boundary_factors.len(),
            });
        };
        for (r, &cr) in c_per_dim.iter().enumerate() {
            if !cr.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: format!("boundary_factors[{r}]"),
                    index: r,
                });
            }
            if cr < 1.2 {
                return Err(SoError::InvalidInput(format!(
                    "HsgpBasis::new: boundary_factors[{r}] must be >= 1.2, got {cr}"
                )));
            }
        }

        // Center each coordinate at midpoint of [min, max] and set L_r = c_r * max(S_r, 1e-6).
        let x_rm = mat_to_row_major(x);
        let mut centers = Vec::with_capacity(d);
        let mut boundaries = Vec::with_capacity(d);
        for r in 0..d {
            let mut xmin = f64::INFINITY;
            let mut xmax = f64::NEG_INFINITY;
            for i in 0..n {
                let v = x_rm[i * d + r];
                if v < xmin {
                    xmin = v;
                }
                if v > xmax {
                    xmax = v;
                }
            }
            let center = 0.5 * (xmax + xmin);
            let mut half_span = 0.0_f64;
            for i in 0..n {
                half_span = half_span.max((x_rm[i * d + r] - center).abs());
            }
            let s_r = half_span.max(1e-6);
            centers.push(center);
            boundaries.push(c_per_dim[r] * s_r);
        }

        // Build per-dimension frequencies omega_{r, j_r} = pi * j_r / (2 * L_r), j_r = 1..=m_r.
        let mut omega_1d: Vec<Vec<f64>> = Vec::with_capacity(d);
        for r in 0..d {
            let l_r = boundaries[r];
            let mr = m_per_dim[r];
            let w: Vec<f64> = (1..=mr).map(|j| PI * (j as f64) / (2.0 * l_r)).collect();
            omega_1d.push(w);
        }

        // Enumerate tensor-product multi-indices in lexicographic order.
        let mut omegas_flat = Vec::with_capacity(n_basis_total * d);
        let mut multi_idx = vec![0usize; d];
        for _ in 0..n_basis_total {
            for r in 0..d {
                omegas_flat.push(omega_1d[r][multi_idx[r]]);
            }
            for r in (0..d).rev() {
                multi_idx[r] += 1;
                if multi_idx[r] < m_per_dim[r] {
                    break;
                }
                multi_idx[r] = 0;
            }
        }

        let phi = Self::eval_basis_from_row_major(
            &x_rm,
            n,
            d,
            &m_per_dim,
            &centers,
            &boundaries,
            &omega_1d,
            n_basis_total,
        );

        Ok(Self {
            input_dim: d,
            n_basis: m_per_dim,
            boundary_factors: c_per_dim,
            centers,
            boundaries,
            omegas_flat,
            n_basis_total,
            phi,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal helper avoids re-validating precomputed basis metadata"
    )]
    fn eval_basis_from_row_major(
        x_rm: &[f64],
        n: usize,
        d: usize,
        m_per_dim: &[usize],
        centers: &[f64],
        boundaries: &[f64],
        omega_1d: &[Vec<f64>],
        n_basis_total: usize,
    ) -> Mat<f64> {
        let mut inv_sqrt_l = Vec::with_capacity(d);
        for &l_r in boundaries {
            inv_sqrt_l.push(1.0 / l_r.sqrt());
        }
        let mut phi = Mat::<f64>::zeros(n, n_basis_total);
        // Evaluate 1D eigenfunctions per row, then form tensor product.
        let mut vals_1d: Vec<Vec<f64>> = m_per_dim.iter().map(|&mr| vec![0.0; mr]).collect();
        for i in 0..n {
            for r in 0..d {
                let shifted = (x_rm[i * d + r] - centers[r]) + boundaries[r];
                let scale = inv_sqrt_l[r];
                let om = &omega_1d[r];
                let out_r = &mut vals_1d[r];
                for j in 0..m_per_dim[r] {
                    out_r[j] = scale * (om[j] * shifted).sin();
                }
            }
            match d {
                1 => {
                    for (j0, &v0) in vals_1d[0].iter().enumerate() {
                        phi[(i, j0)] = v0;
                    }
                }
                2 => {
                    let mut col = 0usize;
                    for &v0 in &vals_1d[0] {
                        for &v1 in &vals_1d[1] {
                            phi[(i, col)] = v0 * v1;
                            col += 1;
                        }
                    }
                }
                _ => {
                    let mut col = 0usize;
                    for &v0 in &vals_1d[0] {
                        for &v1 in &vals_1d[1] {
                            let v01 = v0 * v1;
                            for &v2 in &vals_1d[2] {
                                phi[(i, col)] = v01 * v2;
                                col += 1;
                            }
                        }
                    }
                }
            }
        }
        phi
    }

    /// Input dimension $d \in \{1, 2, 3\}$.
    #[must_use]
    pub const fn input_dim(&self) -> usize {
        self.input_dim
    }

    /// Per-dimension basis counts $[m_0, \dots, m_{d-1}]$.
    #[must_use]
    pub fn n_basis_per_dim(&self) -> &[usize] {
        &self.n_basis
    }

    /// Per-dimension boundary inflation factors $[c_0, \dots, c_{d-1}]$.
    #[must_use]
    pub fn boundary_factors(&self) -> &[f64] {
        &self.boundary_factors
    }

    /// Total number of tensor-product basis functions $M = \prod_r m_r$.
    #[must_use]
    pub const fn n_basis_total(&self) -> usize {
        self.n_basis_total
    }

    /// Midpoint centers $\mu_{x,r}$ subtracted from inputs.
    #[must_use]
    pub fn centers(&self) -> &[f64] {
        &self.centers
    }

    /// Domain half-widths $L_r = c_r S_r$.
    #[must_use]
    pub fn boundaries(&self) -> &[f64] {
        &self.boundaries
    }

    /// Frequency vector $\boldsymbol{\omega}_j \in \mathbb{R}^d$ for basis index `j`.
    #[must_use]
    pub fn omega(&self, j: usize) -> &[f64] {
        let d = self.input_dim;
        &self.omegas_flat[j * d..(j + 1) * d]
    }

    /// Borrow the training basis design matrix $\Phi \in \mathbb{R}^{N \times M}$.
    #[must_use]
    pub fn phi(&self) -> &Mat<f64> {
        &self.phi
    }

    /// Evaluate the Dirichlet Laplacian basis matrix $\Phi_* \in \mathbb{R}^{N_* \times M}$
    /// at new query inputs `x_star` ($N_* \times d$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x_star` is empty, non-finite, or has mismatched columns.
    pub fn design_matrix(&self, x_star: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        validate_finite_mat("x_star", x_star)?;
        let n_star = x_star.nrows();
        if n_star == 0 {
            return Err(SoError::InvalidInput(
                "HsgpBasis::design_matrix requires at least one row".to_owned(),
            ));
        }
        if x_star.ncols() != self.input_dim {
            return Err(SoError::DimensionMismatch {
                context: "HsgpBasis::design_matrix feature dimension".to_owned(),
                expected: self.input_dim,
                actual: x_star.ncols(),
            });
        }
        let x_rm = mat_to_row_major(x_star);
        let mut omega_1d: Vec<Vec<f64>> = Vec::with_capacity(self.input_dim);
        for r in 0..self.input_dim {
            let l_r = self.boundaries[r];
            let mr = self.n_basis[r];
            omega_1d.push((1..=mr).map(|j| PI * (j as f64) / (2.0 * l_r)).collect());
        }
        Ok(Self::eval_basis_from_row_major(
            &x_rm,
            n_star,
            self.input_dim,
            &self.n_basis,
            &self.centers,
            &self.boundaries,
            &omega_1d,
            self.n_basis_total,
        ))
    }
}

/// Evaluate the exact Rational Quadratic spectral density integral
/// $I(\nu, b) = \int_{-\infty}^{\infty} \exp(\nu s - e^s - b e^{-s}) \, ds$
/// via 64-point saddle-centered adaptive-width Gauss–Legendre quadrature.
///
/// Returns `(ln_integral, e_s, e_b_exp_neg_s)` where:
/// - `ln_integral = ln I(nu, b)`,
/// - `e_s = E_p[s] = d(ln I) / d(nu)`,
/// - `e_b_exp_neg_s = E_p[b e^{-s}] = -b * d(ln I) / d(b)`.
fn rq_saddle_quad_log_and_moments(
    nu: f64,
    b: f64,
    gl_u: &[f64],
    gl_ln_w: &[f64],
) -> (f64, f64, f64) {
    let b_safe = b.max(1e-300);
    let ln_b = b_safe.ln();
    let q = (nu * nu + 4.0 * b_safe).sqrt();
    // Exact cancellation-free saddle center for both nu >= 0 and nu < 0.
    let s_c = if nu >= 0.0 {
        (0.5 * (nu + q)).max(1e-300).ln()
    } else {
        (2.0 * b_safe).max(1e-300).ln() - (q - nu).ln()
    };
    // Exact asymmetric bounds [s_lo, s_hi] where g(s_c) - g(s) >= 40 on BOTH sides
    // across all (nu, b), eliminating both symmetric-window truncation and wasted nodes.
    let ln_40 = 40.0_f64.ln();
    let g_q = 9.5 / q.sqrt().max(1e-150);
    let ln_gq = g_q.ln();

    let ln_40_over_rp = ln_40 - s_c;
    let ln_40_over_rm = ln_40 + s_c - ln_b;
    let cliff_plus = logsumexp(&[0.0, ln_40_over_rp, ln_gq]);
    let cliff_minus = logsumexp(&[0.0, ln_40_over_rm, ln_gq]);
    let lin_plus = 1.0 + ln_40_over_rm.min(50.0).exp() + g_q;
    let lin_minus = 1.0 + ln_40_over_rp.min(50.0).exp() + g_q;
    let delta_plus = cliff_plus.min(lin_plus);
    let delta_minus = cliff_minus.min(lin_minus);

    let s_lo = s_c - delta_minus;
    let s_hi = s_c + delta_plus;
    let s_mid = 0.5 * (s_lo + s_hi);
    let w_half = 0.5 * (s_hi - s_lo);
    let ln_w_half = w_half.ln();

    let n_pts = gl_u.len();
    let mut s_vals = [0.0_f64; 64];
    let mut b_exp_neg_s = [0.0_f64; 64];
    let mut log_terms = [0.0_f64; 64];
    for k in 0..n_pts {
        let s_k = s_mid + w_half * gl_u[k];
        let exp_s = s_k.exp();
        let b_ens = (ln_b - s_k).exp();
        s_vals[k] = s_k;
        b_exp_neg_s[k] = b_ens;
        log_terms[k] = ln_w_half + gl_ln_w[k] + nu * s_k - exp_s - b_ens;
    }
    let ln_i = logsumexp(&log_terms[..n_pts]);
    let mut e_s = 0.0_f64;
    let mut e_b_ens = 0.0_f64;
    for k in 0..n_pts {
        let pk = (log_terms[k] - ln_i).exp();
        e_s += pk * s_vals[k];
        e_b_ens += pk * b_exp_neg_s[k];
    }
    (ln_i, e_s, e_b_ens)
}

/// Evaluate the exact $d$-dimensional Rational Quadratic spectral density
/// $S(\boldsymbol{\omega})$ via the 48-point saddle-centered adaptive-width
/// Gauss–Legendre quadrature (matching the differentiable [`crate::ModelBuilder::add_hsgp`]
/// representation to `< 1e-14` relative error across all $\alpha, d, \Omega$).
///
/// # Errors
///
/// Returns [`SoError`] on invalid dimensions or non-positive parameters.
pub fn hsgp_rq_spectral_density_quad(
    omega: &[f64],
    variance: f64,
    length_scales: &[f64],
    alpha: f64,
) -> SoResult<f64> {
    let d = omega.len();
    if d == 0 || length_scales.len() != d {
        return Err(SoError::DimensionMismatch {
            context: "hsgp_rq_spectral_density_quad omega vs length_scales".to_owned(),
            expected: d.max(1),
            actual: length_scales.len(),
        });
    }
    validate_finite_slice("omega", omega)?;
    validate_positive("variance", variance)?;
    validate_positive("alpha", alpha)?;
    let mut omega2 = 0.0_f64;
    let mut ln_vl = 0.0_f64;
    for r in 0..d {
        validate_positive("length_scale", length_scales[r])?;
        let lw = length_scales[r] * omega[r];
        omega2 += lw * lw;
        ln_vl += length_scales[r].ln();
    }
    let (gl_u, gl_w) = gauss_legendre_nodes_weights(64);
    let gl_ln_w: Vec<f64> = gl_w.iter().map(|w| w.ln()).collect();
    let df = d as f64;
    let nu = alpha - 0.5 * df;
    let b = 0.5 * alpha * omega2;
    let (ln_i, _, _) = rq_saddle_quad_log_and_moments(nu, b, &gl_u, &gl_ln_w);
    let ln_s = variance.ln() + 0.5 * df * (2.0 * PI * alpha).ln() + ln_vl - lgamma(alpha) + ln_i;
    Ok(ln_s.exp())
}

/// Evaluate the exact $d$-dimensional spectral density $S(\boldsymbol{\omega})$
/// for any supported [`HsgpKernel`] family.
///
/// For `RationalQuadratic`, evaluates the Bessel representation via
/// `so_special::bessel_kve` in log-space (with automatic fallback to the exact
/// 48-point saddle quadrature in extreme regimes).
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs, dimension mismatch, or missing `alpha`
/// for `RationalQuadratic`.
pub fn hsgp_spectral_density(
    kernel: HsgpKernel,
    omega: &[f64],
    variance: f64,
    length_scales: &[f64],
    alpha: Option<f64>,
) -> SoResult<f64> {
    let d = omega.len();
    if d == 0 || length_scales.len() != d {
        return Err(SoError::DimensionMismatch {
            context: "hsgp_spectral_density omega vs length_scales".to_owned(),
            expected: d.max(1),
            actual: length_scales.len(),
        });
    }
    validate_finite_slice("omega", omega)?;
    validate_positive("variance", variance)?;
    let mut omega2 = 0.0_f64;
    let mut ln_vl = 0.0_f64;
    for r in 0..d {
        validate_positive("length_scale", length_scales[r])?;
        let lw = length_scales[r] * omega[r];
        omega2 += lw * lw;
        ln_vl += length_scales[r].ln();
    }
    let df = d as f64;
    let ln_s = match kernel {
        HsgpKernel::Rbf => variance.ln() + 0.5 * df * (2.0 * PI).ln() + ln_vl - 0.5 * omega2,
        HsgpKernel::Matern12 => {
            let nu = 0.5;
            ln_matern_spectral_density(variance, ln_vl, omega2, df, nu)
        }
        HsgpKernel::Matern32 => {
            let nu = 1.5;
            ln_matern_spectral_density(variance, ln_vl, omega2, df, nu)
        }
        HsgpKernel::Matern52 => {
            let nu = 2.5;
            ln_matern_spectral_density(variance, ln_vl, omega2, df, nu)
        }
        HsgpKernel::RationalQuadratic => {
            let a = alpha.ok_or_else(|| {
                SoError::InvalidInput("HsgpKernel::RationalQuadratic requires alpha > 0".to_owned())
            })?;
            validate_positive("alpha", a)?;
            let z = (2.0 * a * omega2).sqrt();
            let nu = a - 0.5 * df;
            let kve = if z > 1e-12 && z < 1e8 && nu.abs() < 1e4 {
                bessel_kve(nu.abs(), z)
            } else {
                f64::NAN
            };
            if kve.is_finite() && kve > 0.0 {
                variance.ln() + LN_2 + 0.5 * df * (2.0 * PI * a).ln() + ln_vl - lgamma(a)
                    + nu * (0.5 * z).ln()
                    + kve.ln()
                    - z
            } else {
                let (gl_u, gl_w) = gauss_legendre_nodes_weights(64);
                let gl_ln_w: Vec<f64> = gl_w.iter().map(|w| w.ln()).collect();
                let b = 0.5 * a * omega2;
                let (ln_i, _, _) = rq_saddle_quad_log_and_moments(nu, b, &gl_u, &gl_ln_w);
                variance.ln() + 0.5 * df * (2.0 * PI * a).ln() + ln_vl - lgamma(a) + ln_i
            }
        }
    };
    Ok(ln_s.exp())
}

#[inline]
fn ln_matern_spectral_density(variance: f64, ln_vl: f64, omega2: f64, df: f64, nu: f64) -> f64 {
    let two_nu = 2.0 * nu;
    let ln_c =
        df * LN_2 + 0.5 * df * PI.ln() + lgamma(nu + 0.5 * df) + nu * two_nu.ln() - lgamma(nu);
    variance.ln() + ln_c + ln_vl - (nu + 0.5 * df) * (two_nu + omega2).ln()
}

/// Evaluate `S(omega_m)` and its log-derivatives `d(ln S)/d(theta)` across all
/// `M` basis modes for standalone [`HsgpModel`].
fn eval_hsgp_spectrum_and_log_grads(
    kernel: HsgpKernel,
    basis: &HsgpBasis,
    variance: f64,
    length_scales: &[f64],
    alpha: Option<f64>,
) -> SoResult<(Vec<f64>, Vec<Vec<f64>>)> {
    let d = basis.input_dim();
    let m = basis.n_basis_total();
    let df = d as f64;
    let n_params = 1 + d + usize::from(kernel == HsgpKernel::RationalQuadratic);

    let mut ln_vl = 0.0_f64;
    for &l in length_scales {
        ln_vl += l.ln();
    }
    let ln_var = variance.ln();

    let (gl_u, gl_ln_w) = if kernel == HsgpKernel::RationalQuadratic {
        let (u, w) = gauss_legendre_nodes_weights(64);
        let ln_w: Vec<f64> = w.iter().map(|v| v.ln()).collect();
        (u, ln_w)
    } else {
        (Vec::new(), Vec::new())
    };

    let mut s_vals = Vec::with_capacity(m);
    let mut dln_s = vec![vec![0.0_f64; n_params]; m];

    for (j, dln_row) in dln_s.iter_mut().enumerate() {
        let omega = basis.omega(j);
        let mut omega2 = 0.0_f64;
        let mut lw2 = [0.0_f64; 3];
        for r in 0..d {
            let lw = length_scales[r] * omega[r];
            lw2[r] = lw * lw;
            omega2 += lw2[r];
        }
        dln_row[0] = 1.0; // d(ln S)/d(ln variance) = 1
        let ln_s = match kernel {
            HsgpKernel::Rbf => {
                for r in 0..d {
                    dln_row[1 + r] = 1.0 - lw2[r];
                }
                ln_var + 0.5 * df * (2.0 * PI).ln() + ln_vl - 0.5 * omega2
            }
            HsgpKernel::Matern12 | HsgpKernel::Matern32 | HsgpKernel::Matern52 => {
                let nu = match kernel {
                    HsgpKernel::Matern12 => 0.5,
                    HsgpKernel::Matern32 => 1.5,
                    _ => 2.5,
                };
                let two_nu = 2.0 * nu;
                let denom = two_nu + omega2;
                let coeff = (two_nu + df) / denom;
                for r in 0..d {
                    dln_row[1 + r] = 1.0 - coeff * lw2[r];
                }
                ln_matern_spectral_density(variance, ln_vl, omega2, df, nu)
            }
            HsgpKernel::RationalQuadratic => {
                let a = alpha.ok_or_else(|| {
                    SoError::InvalidInput(
                        "HsgpKernel::RationalQuadratic requires alpha > 0".to_owned(),
                    )
                })?;
                let nu = a - 0.5 * df;
                let b = 0.5 * a * omega2;
                let (ln_i, e_s, e_b_ens) = rq_saddle_quad_log_and_moments(nu, b, &gl_u, &gl_ln_w);
                for r in 0..d {
                    let frac = if omega2 > 0.0 {
                        (2.0 * lw2[r]) / omega2
                    } else {
                        0.0
                    };
                    dln_row[1 + r] = 1.0 - frac * e_b_ens;
                }
                dln_row[1 + d] = 0.5 * df - a * digamma(a) + a * e_s - e_b_ens;
                ln_var + 0.5 * df * (2.0 * PI * a).ln() + ln_vl - lgamma(a) + ln_i
            }
        };
        let s_val = ln_s.exp();
        if !s_val.is_finite() {
            return Err(SoError::NumericalInstability(
                "HSGP spectral density overflowed finite f64".to_owned(),
            ));
        }
        s_vals.push(s_val);
    }
    Ok((s_vals, dln_s))
}

/// Specification for lowering a non-centered Hilbert-Space Gaussian Process prior
/// into [`crate::ModelBuilder`] via [`crate::ModelBuilder::add_hsgp`].
#[derive(Debug, Clone)]
pub struct HsgpPriorSpec {
    /// Spectral kernel family (`Rbf`, `Matern12`, `Matern32`, `Matern52`, `RationalQuadratic`).
    pub kernel: HsgpKernel,
    /// Number of Dirichlet Laplacian eigenfunctions per dimension (length `1` broadcasts to `d`).
    pub n_basis: Vec<usize>,
    /// Boundary inflation factor $c_r \ge 1.2$ per dimension (length `1` broadcasts to `d`; empty defaults to `1.5`).
    pub boundary_factors: Vec<f64>,
    /// Signal amplitude variance $\sigma^2 > 0$ (fixed constant or differentiable [`Var`]).
    pub variance: Param,
    /// Positive length scales $\ell_r > 0$ (length `1` broadcasts isotropically; length `d` gives ARD).
    pub length_scales: Vec<Param>,
    /// Scale-mixture shape $\alpha > 0$ (required iff `kernel == HsgpKernel::RationalQuadratic`).
    pub alpha: Option<Param>,
}

impl HsgpPriorSpec {
    /// Create a 1D or isotropic $d$-D HSGP prior specification with default
    /// boundary factor `1.5`.
    #[must_use]
    pub fn isotropic(
        kernel: HsgpKernel,
        n_basis: usize,
        variance: impl Into<Param>,
        length_scale: impl Into<Param>,
    ) -> Self {
        Self {
            kernel,
            n_basis: vec![n_basis],
            boundary_factors: vec![1.5],
            variance: variance.into(),
            length_scales: vec![length_scale.into()],
            alpha: None,
        }
    }

    /// Set per-dimension basis counts.
    #[must_use]
    pub fn with_n_basis(mut self, n_basis: Vec<usize>) -> Self {
        self.n_basis = n_basis;
        self
    }

    /// Set per-dimension boundary inflation factors ($c_r \ge 1.2$).
    #[must_use]
    pub fn with_boundary_factors(mut self, boundary_factors: Vec<f64>) -> Self {
        self.boundary_factors = boundary_factors;
        self
    }

    /// Set per-dimension ARD length scales.
    #[must_use]
    pub fn with_length_scales(mut self, length_scales: Vec<Param>) -> Self {
        self.length_scales = length_scales;
        self
    }

    /// Set the Rational Quadratic shape parameter $\alpha > 0$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: impl Into<Param>) -> Self {
        self.alpha = Some(alpha.into());
        self
    }
}

/// Handle returned by [`crate::ModelBuilder::add_hsgp`], exposing the non-centered
/// standard-Normal weights `z`, spectral coefficients `beta`, latent function
/// values `f = Phi * beta`, and precomputed [`HsgpBasis`].
#[derive(Debug, Clone)]
pub struct HsgpHandle {
    /// Non-centered standard-Normal basis weights $z \sim \mathcal{N}(0, I_M)$.
    pub z: RvVecHandle,
    /// Scaled spectral coefficients $\beta_j = \sqrt{S(\boldsymbol{\omega}_j)} z_j$ (length $M$).
    pub beta: Vec<Var>,
    /// Latent GP function values $f_i = \sum_j \Phi_{i,j} \beta_j$ at training inputs (length $N$).
    pub f: Vec<Var>,
    /// Precomputed Dirichlet Laplacian basis for out-of-sample prediction.
    pub basis: HsgpBasis,
}

/// Build differentiable `Var` nodes for $\sqrt{S(\boldsymbol{\omega}_j)}$ ($j = 0 \dots M-1$)
/// inside `gb` for [`crate::ModelBuilder::add_hsgp`].
pub(crate) fn build_hsgp_sqrt_spectral_density_vars(
    gb: &mut GraphBuilder,
    kernel: HsgpKernel,
    basis: &HsgpBasis,
    variance: Var,
    length_scales: &[Var],
    alpha: Option<Var>,
) -> SoResult<Vec<Var>> {
    let d = basis.input_dim();
    let m = basis.n_basis_total();
    let df = d as f64;
    if length_scales.len() != d {
        return Err(SoError::DimensionMismatch {
            context: "build_hsgp_sqrt_spectral_density_vars length_scales vs input_dim".to_owned(),
            expected: d,
            actual: length_scales.len(),
        });
    }

    let mut l_sq = Vec::with_capacity(d);
    for &lv in length_scales {
        l_sq.push(gb.square(lv));
    }

    let mut out = Vec::with_capacity(m);
    match kernel {
        HsgpKernel::Rbf => {
            let c_rbf = gb.constant((2.0 * PI).powf(0.25 * df));
            let sqrt_var = gb.sqrt(variance);
            let mut scale = gb.mul(c_rbf, sqrt_var);
            for &lv in length_scales {
                let s_l = gb.sqrt(lv);
                scale = gb.mul(scale, s_l);
            }
            let neg_quarter = gb.constant(-0.25);
            let mut w_sq = vec![0.0_f64; d];
            for j in 0..m {
                let om = basis.omega(j);
                for r in 0..d {
                    w_sq[r] = om[r] * om[r];
                }
                let omega_sq_j = gb.linear_combination(&w_sq, &l_sq)?;
                let arg = gb.mul(neg_quarter, omega_sq_j);
                let e = gb.exp(arg);
                out.push(gb.mul(scale, e));
            }
        }
        HsgpKernel::Matern12 | HsgpKernel::Matern32 | HsgpKernel::Matern52 => {
            let nu = match kernel {
                HsgpKernel::Matern12 => 0.5,
                HsgpKernel::Matern32 => 1.5,
                _ => 2.5,
            };
            let two_nu = 2.0 * nu;
            let ln_c = df * LN_2 + 0.5 * df * PI.ln() + lgamma(nu + 0.5 * df) + nu * two_nu.ln()
                - lgamma(nu);
            let sqrt_c = gb.constant((0.5 * ln_c).exp());
            let sqrt_var = gb.sqrt(variance);
            let mut scale = gb.mul(sqrt_c, sqrt_var);
            for &lv in length_scales {
                let s_l = gb.sqrt(lv);
                scale = gb.mul(scale, s_l);
            }
            let c_2nu = gb.constant(two_nu);
            let power = -0.5 * (nu + 0.5 * df);
            let mut w_sq = vec![0.0_f64; d];
            for j in 0..m {
                let om = basis.omega(j);
                for r in 0..d {
                    w_sq[r] = om[r] * om[r];
                }
                let omega_sq_j = gb.linear_combination(&w_sq, &l_sq)?;
                let base = gb.add(c_2nu, omega_sq_j);
                let pow_term = gb.pow_const(base, power);
                out.push(gb.mul(scale, pow_term));
            }
        }
        HsgpKernel::RationalQuadratic => {
            let alpha_v = alpha.ok_or_else(|| {
                SoError::InvalidInput(
                    "ModelBuilder::add_hsgp with RationalQuadratic requires alpha".to_owned(),
                )
            })?;
            let (gl_u, gl_w) = gauss_legendre_nodes_weights(64);
            let c_0 = gb.constant(0.0);
            let c_05 = gb.constant(0.5);
            let c_1 = gb.constant(1.0);
            let c_2 = gb.constant(2.0);
            let c_4 = gb.constant(4.0);
            let c_9_5 = gb.constant(9.5);
            let c_50 = gb.constant(50.0);
            let c_ln_40 = gb.constant(40.0_f64.ln());
            let c_200 = gb.constant(200.0);
            let c_half_d = gb.constant(0.5 * df);
            let c_quarter_d = gb.constant(0.25 * df);
            let c_ln_2pi = gb.constant((2.0 * PI).ln());

            let ln_var = gb.ln(variance);
            let half_ln_var = gb.mul(c_05, ln_var);
            let mut ln_vl_terms = Vec::with_capacity(d);
            for &lv in length_scales {
                ln_vl_terms.push(gb.ln(lv));
            }
            let ln_vl = gb.sum(&ln_vl_terms);
            let half_ln_vl = gb.mul(c_05, ln_vl);
            let ln_alpha = gb.ln(alpha_v);
            let ln_2pi_alpha = gb.add(c_ln_2pi, ln_alpha);
            let qd_ln = gb.mul(c_quarter_d, ln_2pi_alpha);
            let lg_alpha = gb.lgamma(alpha_v);
            let half_lg = gb.mul(c_05, lg_alpha);
            let neg_half_lg = gb.neg(half_lg);
            let half_prefactor = gb.sum(&[half_ln_var, half_ln_vl, qd_ln, neg_half_lg]);

            let nu_v = gb.sub(alpha_v, c_half_d);
            let nu_sq = gb.square(nu_v);
            let half_alpha = gb.mul(c_05, alpha_v);

            let gl_u_vars: Vec<Var> = gl_u.iter().map(|&u| gb.constant(u)).collect();
            let gl_ln_w_vars: Vec<Var> = gl_w.iter().map(|&w| gb.constant(w.ln())).collect();

            let mut w_sq = vec![0.0_f64; d];
            let mut log_terms = Vec::with_capacity(64);
            for j in 0..m {
                let om = basis.omega(j);
                for r in 0..d {
                    w_sq[r] = om[r] * om[r];
                }
                let omega_sq_j = gb.linear_combination(&w_sq, &l_sq)?;
                let b = gb.mul(half_alpha, omega_sq_j);
                let ln_b = gb.ln(b);
                let four_b = gb.mul(c_4, b);
                let q_sq = gb.add(nu_sq, four_b);
                let q = gb.sqrt(q_sq);
                let sqrt_b = gb.sqrt(b);
                let two_sqrt_b = gb.mul(c_2, sqrt_b);
                let x_ratio = gb.div(nu_v, two_sqrt_b);
                let abs_x = gb.abs(x_ratio);
                let x_ratio_sq = gb.square(x_ratio);
                let one_plus_x2 = gb.add(c_1, x_ratio_sq);
                let sqrt_1px2 = gb.sqrt(one_plus_x2);
                let mag_arg = gb.add(abs_x, sqrt_1px2);
                let s_mag = gb.ln(mag_arg);
                let scaled_x = gb.mul(c_200, x_ratio);
                let sgn_smooth = gb.tanh(scaled_x);
                let half_ln_b = gb.mul(c_05, ln_b);
                let shift = gb.mul(sgn_smooth, s_mag);
                let s_c = gb.add(half_ln_b, shift);

                // Exact asymmetric bounds [s_lo, s_hi] covering both exponential tails
                // and double-exponential cliffs across all (alpha, d, Omega).
                let sqrt_q = gb.sqrt(q);
                let g_q = gb.div(c_9_5, sqrt_q);
                let ln_gq = gb.ln(g_q);
                let ln_40_over_rp = gb.sub(c_ln_40, s_c);
                let s_minus_lnb = gb.sub(s_c, ln_b);
                let ln_40_over_rm = gb.add(c_ln_40, s_minus_lnb);

                let cliff_plus = gb.logsumexp(&[c_0, ln_40_over_rp, ln_gq]);
                let cliff_minus = gb.logsumexp(&[c_0, ln_40_over_rm, ln_gq]);

                // Clamp exponent at 50 via min(x, 50) = 0.5*(x + 50 - |x - 50|) to prevent exp overflow.
                let diff_rm_50 = gb.sub(ln_40_over_rm, c_50);
                let abs_rm_50 = gb.abs(diff_rm_50);
                let sum_rm_50 = gb.add(ln_40_over_rm, c_50);
                let two_clamped_rm = gb.sub(sum_rm_50, abs_rm_50);
                let clamped_rm = gb.mul(c_05, two_clamped_rm);
                let exp_rm = gb.exp(clamped_rm);
                let lin_plus = gb.sum(&[c_1, exp_rm, g_q]);

                let diff_rp_50 = gb.sub(ln_40_over_rp, c_50);
                let abs_rp_50 = gb.abs(diff_rp_50);
                let sum_rp_50 = gb.add(ln_40_over_rp, c_50);
                let two_clamped_rp = gb.sub(sum_rp_50, abs_rp_50);
                let clamped_rp = gb.mul(c_05, two_clamped_rp);
                let exp_rp = gb.exp(clamped_rp);
                let lin_minus = gb.sum(&[c_1, exp_rp, g_q]);

                let diff_p = gb.sub(cliff_plus, lin_plus);
                let abs_p = gb.abs(diff_p);
                let sum_p = gb.add(cliff_plus, lin_plus);
                let two_delta_p = gb.sub(sum_p, abs_p);
                let delta_plus = gb.mul(c_05, two_delta_p);

                let diff_m = gb.sub(cliff_minus, lin_minus);
                let abs_m = gb.abs(diff_m);
                let sum_m = gb.add(cliff_minus, lin_minus);
                let two_delta_m = gb.sub(sum_m, abs_m);
                let delta_minus = gb.mul(c_05, two_delta_m);

                let s_lo = gb.sub(s_c, delta_minus);
                let s_hi = gb.add(s_c, delta_plus);
                let s_sum = gb.add(s_lo, s_hi);
                let s_mid = gb.mul(c_05, s_sum);
                let s_span = gb.sub(s_hi, s_lo);
                let w_half = gb.mul(c_05, s_span);
                let ln_w_half = gb.ln(w_half);

                log_terms.clear();
                for k in 0..64 {
                    let w_uk = gb.mul(w_half, gl_u_vars[k]);
                    let s_k = gb.add(s_mid, w_uk);
                    let t1 = gb.mul(nu_v, s_k);
                    let exp_s = gb.exp(s_k);
                    let t2 = gb.neg(exp_s);
                    let ln_b_minus_s = gb.sub(ln_b, s_k);
                    let exp_ln_b_minus_s = gb.exp(ln_b_minus_s);
                    let t3 = gb.neg(exp_ln_b_minus_s);
                    let term = gb.sum(&[ln_w_half, gl_ln_w_vars[k], t1, t2, t3]);
                    log_terms.push(term);
                }
                let ln_i = gb.logsumexp(&log_terms);
                let half_ln_i = gb.mul(c_05, ln_i);
                let half_ln_s = gb.add(half_prefactor, half_ln_i);
                out.push(gb.exp(half_ln_s));
            }
        }
    }
    Ok(out)
}

/// Configuration for standalone $O(M^3)$ [`HsgpModel`] marginal-likelihood inference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HsgpConfig {
    /// Spectral kernel family.
    pub kernel: HsgpKernel,
    /// Per-dimension Dirichlet Laplacian basis counts (length `1` broadcasts to `d`).
    pub n_basis: Vec<usize>,
    /// Per-dimension boundary inflation factors $c_r \ge 1.2$ (length `1` broadcasts; empty defaults to `1.5`).
    pub boundary_factors: Vec<f64>,
    /// Initial (or fixed) signal variance $\sigma^2 > 0$.
    pub variance: f64,
    /// Initial (or fixed) length scales $\ell_r > 0$ (length `1` for isotropic, or length `d` for ARD).
    pub length_scales: Vec<f64>,
    /// Whether all input dimensions share a single isotropic length scale during optimization.
    pub isotropic: bool,
    /// Initial (or fixed) Rational Quadratic shape $\alpha > 0$ (used iff `kernel == RationalQuadratic`).
    pub alpha: f64,
    /// Initial (or fixed) Gaussian observation noise variance $\sigma_n^2 > 0$.
    pub noise_variance: f64,
    /// Whether to optimize kernel hyperparameters via exact-gradient L-BFGS-B.
    pub optimize_hyperparams: bool,
    /// Whether to optimize noise variance $\sigma_n^2$ jointly.
    pub optimize_noise: bool,
    /// Whether to subtract the empirical sample mean $\bar{y}$ before fitting.
    pub fit_mean: bool,
    /// Box bounds `(low, high)` applied to unconstrained log-parameters.
    pub log_param_bounds: (f64, f64),
    /// Maximum L-BFGS-B iterations.
    pub max_iter: usize,
    /// Infinity-norm projected gradient convergence tolerance.
    pub grad_tol: f64,
}

impl Default for HsgpConfig {
    fn default() -> Self {
        Self {
            kernel: HsgpKernel::Matern52,
            n_basis: vec![24],
            boundary_factors: vec![1.5],
            variance: 1.0,
            length_scales: vec![1.0],
            isotropic: true,
            alpha: 1.0,
            noise_variance: 1e-2,
            optimize_hyperparams: true,
            optimize_noise: true,
            fit_mean: false,
            log_param_bounds: (-12.0, 12.0),
            max_iter: 250,
            grad_tol: 1e-5,
        }
    }
}

impl HsgpConfig {
    /// Start a fluent [`HsgpConfigBuilder`] for `kernel`.
    #[must_use]
    pub fn builder(kernel: HsgpKernel) -> HsgpConfigBuilder {
        HsgpConfigBuilder {
            config: Self {
                kernel,
                ..Self::default()
            },
        }
    }

    /// Validate all configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if any field is out of domain or incompatible with `input_dim`.
    pub fn validate(&self, input_dim: Option<usize>) -> SoResult<()> {
        validate_positive("variance", self.variance)?;
        validate_positive("noise_variance", self.noise_variance)?;
        if self.kernel == HsgpKernel::RationalQuadratic {
            validate_positive("alpha", self.alpha)?;
        }
        if self.length_scales.is_empty() {
            return Err(SoError::InvalidInput(
                "HsgpConfig::length_scales must not be empty".to_owned(),
            ));
        }
        for (r, &l) in self.length_scales.iter().enumerate() {
            validate_positive(&format!("length_scales[{r}]"), l)?;
        }
        if let Some(d) = input_dim {
            if !(1..=3).contains(&d) {
                return Err(SoError::InvalidInput(format!(
                    "HsgpConfig supports input dimensions 1..=3, got {d}"
                )));
            }
            if self.length_scales.len() != 1 && self.length_scales.len() != d {
                return Err(SoError::DimensionMismatch {
                    context: "HsgpConfig::length_scales vs input_dim".to_owned(),
                    expected: d,
                    actual: self.length_scales.len(),
                });
            }
        }
        validate_log_bounds(self.log_param_bounds)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "HsgpConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_non_negative("grad_tol", self.grad_tol)?;
        Ok(())
    }

    fn resolve_length_scales(&self, d: usize) -> Vec<f64> {
        if self.length_scales.len() == 1 {
            vec![self.length_scales[0]; d]
        } else {
            self.length_scales.clone()
        }
    }
}

/// Fluent [`ConfigBuilder`] for [`HsgpConfig`].
#[derive(Debug, Clone)]
pub struct HsgpConfigBuilder {
    config: HsgpConfig,
}

impl HsgpConfigBuilder {
    /// Set per-dimension basis counts (length `1` broadcasts to `d`).
    #[must_use]
    pub fn with_n_basis(mut self, n_basis: Vec<usize>) -> Self {
        self.config.n_basis = n_basis;
        self
    }

    /// Set per-dimension boundary inflation factors $c_r \ge 1.2$.
    #[must_use]
    pub fn with_boundary_factors(mut self, boundary_factors: Vec<f64>) -> Self {
        self.config.boundary_factors = boundary_factors;
        self
    }

    /// Set initial or fixed signal variance $\sigma^2 > 0$.
    #[must_use]
    pub const fn with_variance(mut self, variance: f64) -> Self {
        self.config.variance = variance;
        self
    }

    /// Set isotropic length scale $\ell > 0$.
    #[must_use]
    pub fn with_length_scale(mut self, length_scale: f64) -> Self {
        self.config.length_scales = vec![length_scale];
        self.config.isotropic = true;
        self
    }

    /// Set per-dimension ARD length scales $[\ell_0, \dots, \ell_{d-1}]$.
    #[must_use]
    pub fn with_ard_length_scales(mut self, length_scales: Vec<f64>) -> Self {
        self.config.length_scales = length_scales;
        self.config.isotropic = false;
        self
    }

    /// Set Rational Quadratic shape parameter $\alpha > 0$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set initial or fixed noise variance $\sigma_n^2 > 0$.
    #[must_use]
    pub const fn with_noise_variance(mut self, noise_variance: f64) -> Self {
        self.config.noise_variance = noise_variance;
        self
    }

    /// Enable or disable kernel hyperparameter optimization.
    #[must_use]
    pub const fn with_optimize_hyperparams(mut self, optimize: bool) -> Self {
        self.config.optimize_hyperparams = optimize;
        self
    }

    /// Enable or disable noise variance optimization.
    #[must_use]
    pub const fn with_optimize_noise(mut self, optimize: bool) -> Self {
        self.config.optimize_noise = optimize;
        self
    }

    /// Enable or disable empirical response centering.
    #[must_use]
    pub const fn with_fit_mean(mut self, fit_mean: bool) -> Self {
        self.config.fit_mean = fit_mean;
        self
    }

    /// Set log-parameter box bounds `(low, high)` for L-BFGS-B.
    #[must_use]
    pub const fn with_log_param_bounds(mut self, low: f64, high: f64) -> Self {
        self.config.log_param_bounds = (low, high);
        self
    }

    /// Set maximum L-BFGS-B iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.config.max_iter = max_iter;
        self
    }

    /// Set L-BFGS-B projected gradient tolerance.
    #[must_use]
    pub const fn with_grad_tol(mut self, grad_tol: f64) -> Self {
        self.config.grad_tol = grad_tol;
        self
    }
}

impl ConfigBuilder for HsgpConfigBuilder {
    type Config = HsgpConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate(None)?;
        Ok(self.config)
    }
}

/// Standalone $O(M^3)$ Hilbert-Space Gaussian Process regression model.
#[derive(Debug, Clone, Copy)]
pub struct HsgpModel;

impl HsgpModel {
    /// Start a fluent [`HsgpConfigBuilder`] for `kernel`.
    #[must_use]
    pub fn builder(kernel: HsgpKernel) -> HsgpConfigBuilder {
        HsgpConfig::builder(kernel)
    }

    /// Evaluate the exact $O(M^3)$ HSGP marginal log-likelihood and its analytic
    /// gradient with respect to `[ln(variance), ln(l_0..), [ln(alpha)], ln(noise_variance)]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or Cholesky failure.
    pub fn log_marginal_likelihood_and_grad(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &HsgpConfig,
    ) -> SoResult<(f64, Vec<f64>)> {
        let (n, d) = validate_xy_matrix(x, y, "HsgpModel::log_marginal_likelihood_and_grad")?;
        config.validate(Some(d))?;
        let basis = HsgpBasis::new(x, &config.n_basis, &config.boundary_factors)?;
        let g_mat = gram_xtx(basis.phi().as_ref())?;
        let b_vec = mat_vec_mul(basis.phi().as_ref().transpose(), y)?;
        let y_sq = dot(y, y)?;
        let ls = config.resolve_length_scales(d);
        let alpha_opt = (config.kernel == HsgpKernel::RationalQuadratic).then_some(config.alpha);
        let (lml, g_full, g_noise) = Self::eval_lml_and_grad_suff(
            n,
            &basis,
            &g_mat,
            &b_vec,
            y_sq,
            config.kernel,
            config.variance,
            &ls,
            alpha_opt,
            config.noise_variance,
        )?;
        let grad = if config.isotropic && d > 1 {
            let mut v = Vec::with_capacity(
                2 + usize::from(config.kernel == HsgpKernel::RationalQuadratic) + 1,
            );
            v.push(g_full[0]);
            let sum_l: f64 = g_full[1..=d].iter().sum();
            v.push(sum_l);
            if config.kernel == HsgpKernel::RationalQuadratic {
                v.push(g_full[1 + d]);
            }
            v.push(g_noise);
            v
        } else {
            let mut v = g_full;
            v.push(g_noise);
            v
        };
        if !grad.iter().all(|g| g.is_finite()) {
            return Err(SoError::NumericalInstability(
                "HsgpModel: non-finite gradient".to_owned(),
            ));
        }
        Ok((lml, grad))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal sufficient-statistics evaluator avoids recomputing Phi^T Phi per iteration"
    )]
    fn eval_lml_and_grad_suff(
        n: usize,
        basis: &HsgpBasis,
        g_mat: &Mat<f64>,
        b_vec: &[f64],
        y_sq: f64,
        kernel: HsgpKernel,
        variance: f64,
        length_scales: &[f64],
        alpha: Option<f64>,
        noise_variance: f64,
    ) -> SoResult<(f64, Vec<f64>, f64)> {
        let m = basis.n_basis_total();
        let (s_vals, dln_s) =
            eval_hsgp_spectrum_and_log_grads(kernel, basis, variance, length_scales, alpha)?;
        let inv_vn = 1.0 / noise_variance;
        let sqrt_s: Vec<f64> = s_vals.iter().map(|&s| s.sqrt()).collect();

        // B = I_M + sigma_n^{-2} diag(sqrt(s)) G diag(sqrt(s))
        let mut b_mat = Mat::<f64>::zeros(m, m);
        for i in 0..m {
            let ri = sqrt_s[i];
            for j in 0..=i {
                let val = inv_vn * ri * g_mat[(i, j)] * sqrt_s[j];
                b_mat[(i, j)] = val;
                b_mat[(j, i)] = val;
            }
            b_mat[(i, i)] += 1.0;
        }
        let chol_b =
            EquilibratedCholesky::factor_with_policy(b_mat.as_ref(), CholeskyJitterPolicy::Strict)?;
        let mut c_vec: Vec<f64> = (0..m).map(|i| sqrt_s[i] * b_vec[i]).collect();
        chol_b.solve_lower_in_place(&mut c_vec)?;
        let c_sq = dot(&c_vec, &c_vec)?;
        let mut u_vec = c_vec;
        chol_b.solve_upper_t_in_place(&mut u_vec)?;
        let u_sq = dot(&u_vec, &u_vec)?;

        let nf = n as f64;
        let quad = inv_vn * y_sq - (inv_vn * inv_vn) * c_sq;
        let lml =
            -0.5 * (nf * (2.0 * PI).ln() + nf * noise_variance.ln() + chol_b.log_det() + quad);
        if !lml.is_finite() {
            return Err(SoError::NumericalInstability(
                "HsgpModel: non-finite log-marginal likelihood".to_owned(),
            ));
        }

        let b_inv = chol_b.inverse()?;
        let n_p = dln_s[0].len();
        let mut grad_k = vec![0.0_f64; n_p];
        let mut tr_binv = 0.0_f64;
        for j in 0..m {
            let binv_jj = b_inv[(j, j)];
            tr_binv += binv_jj;
            let dl_dln_sj = 0.5 * (inv_vn * inv_vn * u_vec[j] * u_vec[j] - (1.0 - binv_jj));
            for p in 0..n_p {
                grad_k[p] += dl_dln_sj * dln_s[j][p];
            }
        }
        // d(lml)/d(ln sigma_n^2) = 0.5 * sigma_n^2 * (||alpha||^2 - tr(K^{-1}))
        let alpha_sq = inv_vn * inv_vn * (y_sq - inv_vn * (c_sq + u_sq));
        let tr_kinv = inv_vn * (nf - (m as f64) + tr_binv);
        let grad_log_noise = 0.5 * noise_variance * (alpha_sq - tr_kinv);

        Ok((lml, grad_k, grad_log_noise))
    }

    /// Fit a standalone $O(M^3)$ Hilbert-Space Gaussian Process model on design
    /// matrix `x` ($N \times d$, $d \in \{1, 2, 3\}$) and response vector `y` ($N$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, dimension mismatch, or factorization failure.
    pub fn fit(x: MatRef<'_, f64>, y: &[f64], config: &HsgpConfig) -> SoResult<HsgpFit> {
        let (n, d) = validate_xy_matrix(x, y, "HsgpModel::fit")?;
        config.validate(Some(d))?;
        let basis = HsgpBasis::new(x, &config.n_basis, &config.boundary_factors)?;
        let (mean_y, y0) = compute_mean_and_centered(y, config.fit_mean);
        let g_mat = gram_xtx(basis.phi().as_ref())?;
        let b_vec = mat_vec_mul(basis.phi().as_ref().transpose(), &y0)?;
        let y_sq = dot(&y0, &y0)?;

        let mut opt_var = config.variance;
        let mut opt_ls = config.resolve_length_scales(d);
        let mut opt_alpha = config.alpha;
        let mut opt_noise = config.noise_variance;
        let mut n_iter = 0usize;
        let mut converged = true;

        let is_rq = config.kernel == HsgpKernel::RationalQuadratic;
        let n_ls_opt = if config.isotropic { 1 } else { d };
        let do_k = config.optimize_hyperparams;
        let do_n = config.optimize_noise;
        if do_k || do_n {
            let mut x0 = Vec::new();
            if do_k {
                x0.push(opt_var.ln());
                for &ls_r in opt_ls.iter().take(n_ls_opt) {
                    x0.push(ls_r.ln());
                }
                if is_rq {
                    x0.push(opt_alpha.ln());
                }
            }
            if do_n {
                x0.push(opt_noise.ln());
            }
            let (lo, hi) = config.log_param_bounds;
            for v in &mut x0 {
                *v = v.clamp(lo, hi);
            }
            let bounds = Bounds::uniform(x0.len(), Some(lo), Some(hi))?;
            let obj = HsgpObjective {
                n,
                d,
                basis: &basis,
                g_mat: &g_mat,
                b_vec: &b_vec,
                y_sq,
                kernel: config.kernel,
                isotropic: config.isotropic,
                fixed_var: opt_var,
                fixed_ls: &opt_ls,
                fixed_alpha: opt_alpha,
                fixed_noise: opt_noise,
                opt_k: do_k,
                opt_n: do_n,
            };
            let (best_x, iters, conv) =
                run_lbfgs_b_with_polish(&obj, &x0, &bounds, config.max_iter, config.grad_tol, n)?;
            n_iter = iters;
            converged = conv;
            let (v, ls, a, nv) = obj.decode(&best_x)?;
            opt_var = v;
            opt_ls = ls;
            opt_alpha = a;
            opt_noise = nv;
        }

        // Final factorization for O(N_* M^2) posterior prediction.
        let m = basis.n_basis_total();
        let alpha_opt = is_rq.then_some(opt_alpha);
        let (s_vals, _) =
            eval_hsgp_spectrum_and_log_grads(config.kernel, &basis, opt_var, &opt_ls, alpha_opt)?;
        let sqrt_s: Vec<f64> = s_vals.iter().map(|&s| s.sqrt()).collect();
        let inv_vn = 1.0 / opt_noise;
        let mut b_mat = Mat::<f64>::zeros(m, m);
        for i in 0..m {
            let ri = sqrt_s[i];
            for j in 0..=i {
                let val = inv_vn * ri * g_mat[(i, j)] * sqrt_s[j];
                b_mat[(i, j)] = val;
                b_mat[(j, i)] = val;
            }
            b_mat[(i, i)] += 1.0;
        }
        let chol_b =
            EquilibratedCholesky::factor_with_policy(b_mat.as_ref(), CholeskyJitterPolicy::Strict)?;
        let mut c_vec: Vec<f64> = (0..m).map(|i| sqrt_s[i] * b_vec[i]).collect();
        chol_b.solve_lower_in_place(&mut c_vec)?;
        let c_sq = dot(&c_vec, &c_vec)?;
        let mut u_vec = c_vec;
        chol_b.solve_upper_t_in_place(&mut u_vec)?;
        let beta_mean: Vec<f64> = (0..m).map(|j| inv_vn * sqrt_s[j] * u_vec[j]).collect();
        let nf = n as f64;
        let quad = inv_vn * y_sq - (inv_vn * inv_vn) * c_sq;
        let lml = -0.5 * (nf * (2.0 * PI).ln() + nf * opt_noise.ln() + chol_b.log_det() + quad);

        Ok(HsgpFit {
            kernel: config.kernel,
            variance: opt_var,
            length_scales: opt_ls,
            alpha: alpha_opt,
            noise_variance: opt_noise,
            mean_y,
            log_marginal_likelihood: lml,
            n_train: n,
            n_iter,
            converged,
            basis,
            sqrt_s,
            beta_mean,
            chol_b,
        })
    }
}

struct HsgpObjective<'a> {
    n: usize,
    d: usize,
    basis: &'a HsgpBasis,
    g_mat: &'a Mat<f64>,
    b_vec: &'a [f64],
    y_sq: f64,
    kernel: HsgpKernel,
    isotropic: bool,
    fixed_var: f64,
    fixed_ls: &'a [f64],
    fixed_alpha: f64,
    fixed_noise: f64,
    opt_k: bool,
    opt_n: bool,
}

impl HsgpObjective<'_> {
    fn decode(&self, theta: &[f64]) -> SoResult<(f64, Vec<f64>, f64, f64)> {
        let mut idx = 0usize;
        let (var, ls, alpha) = if self.opt_k {
            let var = theta[idx].exp();
            idx += 1;
            validate_positive("variance", var)?;
            let ls = if self.isotropic {
                let l = theta[idx].exp();
                idx += 1;
                validate_positive("length_scale", l)?;
                vec![l; self.d]
            } else {
                let mut v = Vec::with_capacity(self.d);
                for _ in 0..self.d {
                    let l = theta[idx].exp();
                    idx += 1;
                    validate_positive("length_scale", l)?;
                    v.push(l);
                }
                v
            };
            let alpha = if self.kernel == HsgpKernel::RationalQuadratic {
                let a = theta[idx].exp();
                idx += 1;
                validate_positive("alpha", a)?;
                a
            } else {
                self.fixed_alpha
            };
            (var, ls, alpha)
        } else {
            (self.fixed_var, self.fixed_ls.to_vec(), self.fixed_alpha)
        };
        let noise = if self.opt_n {
            let nv = theta[idx].exp();
            validate_positive("noise_variance", nv)?;
            nv
        } else {
            self.fixed_noise
        };
        Ok((var, ls, alpha, noise))
    }
}

impl ScalarObjective for HsgpObjective<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        let (var, ls, alpha, noise) = self.decode(x)?;
        let alpha_opt = (self.kernel == HsgpKernel::RationalQuadratic).then_some(alpha);
        let (lml, _, _) = HsgpModel::eval_lml_and_grad_suff(
            self.n,
            self.basis,
            self.g_mat,
            self.b_vec,
            self.y_sq,
            self.kernel,
            var,
            &ls,
            alpha_opt,
            noise,
        )?;
        Ok(-lml)
    }
}

impl DiffObjective for HsgpObjective<'_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let (var, ls, alpha, noise) = self.decode(x)?;
        let alpha_opt = (self.kernel == HsgpKernel::RationalQuadratic).then_some(alpha);
        let (lml, g_full, g_noise) = HsgpModel::eval_lml_and_grad_suff(
            self.n,
            self.basis,
            self.g_mat,
            self.b_vec,
            self.y_sq,
            self.kernel,
            var,
            &ls,
            alpha_opt,
            noise,
        )?;
        let mut idx = 0usize;
        if self.opt_k {
            grad[idx] = -g_full[0];
            idx += 1;
            if self.isotropic {
                grad[idx] = -g_full[1..=self.d].iter().sum::<f64>();
                idx += 1;
            } else {
                for r in 0..self.d {
                    grad[idx] = -g_full[1 + r];
                    idx += 1;
                }
            }
            if self.kernel == HsgpKernel::RationalQuadratic {
                grad[idx] = -g_full[1 + self.d];
                idx += 1;
            }
        }
        if self.opt_n {
            grad[idx] = -g_noise;
        }
        Ok(-lml)
    }
}

/// Fitted standalone Hilbert-Space Gaussian Process returned by [`HsgpModel::fit`].
pub struct HsgpFit {
    /// Spectral kernel family.
    pub kernel: HsgpKernel,
    /// Fitted (or fixed) signal variance $\sigma^2$.
    pub variance: f64,
    /// Fitted (or fixed) per-dimension length scales $\ell_0, \dots, \ell_{d-1}$.
    pub length_scales: Vec<f64>,
    /// Fitted (or fixed) Rational Quadratic shape $\alpha$, if applicable.
    pub alpha: Option<f64>,
    /// Fitted (or fixed) observation noise variance $\sigma_n^2$.
    pub noise_variance: f64,
    /// Response centering offset (`0.0` when `fit_mean == false`).
    pub mean_y: f64,
    /// Approximate log-marginal likelihood under the Solin–Särkkä basis.
    pub log_marginal_likelihood: f64,
    /// Number of training observations $N$.
    pub n_train: usize,
    /// Number of L-BFGS-B iterations completed.
    pub n_iter: usize,
    /// Whether L-BFGS-B converged.
    pub converged: bool,
    /// Precomputed Dirichlet Laplacian basis metadata.
    pub basis: HsgpBasis,
    sqrt_s: Vec<f64>,
    beta_mean: Vec<f64>,
    chol_b: EquilibratedCholesky,
}

impl HsgpFit {
    /// Predict posterior mean, latent variance, and observation standard deviation
    /// at query points `x_star` ($N_* \times d$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty/non-finite inputs or feature dimension mismatch.
    pub fn predict(&self, x_star: MatRef<'_, f64>) -> SoResult<GpPrediction> {
        let phi_s = self.basis.design_matrix(x_star)?;
        let n_star = phi_s.nrows();
        let m = self.basis.n_basis_total();
        let mut mean = mat_vec_mul(phi_s.as_ref(), &self.beta_mean)?;
        for mu in &mut mean {
            *mu += self.mean_y;
        }
        // Scaled transposed basis: D_r Phi_*^T (M x N_*)
        let mut scaled_t = Mat::<f64>::zeros(m, n_star);
        for j in 0..m {
            let rj = self.sqrt_s[j];
            for q in 0..n_star {
                scaled_t[(j, q)] = rj * phi_s[(q, j)];
            }
        }
        let w = self.chol_b.solve_lower_mat(scaled_t.as_ref())?;
        let mut variance = Vec::with_capacity(n_star);
        let mut std_dev = Vec::with_capacity(n_star);
        for q in 0..n_star {
            let mut v = 0.0_f64;
            for j in 0..m {
                let wjq = w[(j, q)];
                v += wjq * wjq;
            }
            let var_q = v.max(0.0);
            variance.push(var_q);
            std_dev.push((var_q + self.noise_variance).sqrt());
        }
        Ok(GpPrediction {
            mean,
            variance,
            std_dev,
        })
    }

    /// Predict posterior mean and full symmetric latent covariance $\Sigma_* \in \mathbb{R}^{N_* \times N_*}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty/non-finite inputs or feature dimension mismatch.
    pub fn predict_cov(&self, x_star: MatRef<'_, f64>) -> SoResult<(Vec<f64>, Mat<f64>)> {
        let phi_s = self.basis.design_matrix(x_star)?;
        let n_star = phi_s.nrows();
        let m = self.basis.n_basis_total();
        let mut mean = mat_vec_mul(phi_s.as_ref(), &self.beta_mean)?;
        for mu in &mut mean {
            *mu += self.mean_y;
        }
        let mut scaled_t = Mat::<f64>::zeros(m, n_star);
        for j in 0..m {
            let rj = self.sqrt_s[j];
            for q in 0..n_star {
                scaled_t[(j, q)] = rj * phi_s[(q, j)];
            }
        }
        let w = self.chol_b.solve_lower_mat(scaled_t.as_ref())?;
        let mut cov = gram_xtx(w.as_ref())?;
        symmetrize(&mut cov)?;
        Ok((mean, cov))
    }

    /// Build a formatted [`SummaryTable`] describing the fitted HSGP model.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut tbl = SummaryTable::new("Hilbert-Space Gaussian Process (HSGP) Results");
        tbl.metadata
            .push(("Observations".to_owned(), self.n_train.to_string()));
        tbl.metadata
            .push(("Dimensions".to_owned(), self.basis.input_dim().to_string()));
        tbl.metadata.push((
            "Total Basis Functions".to_owned(),
            self.basis.n_basis_total().to_string(),
        ));
        tbl.metadata.push((
            "Log Marginal Likelihood".to_owned(),
            format!("{:.6}", self.log_marginal_likelihood),
        ));
        tbl.metadata
            .push(("Converged".to_owned(), self.converged.to_string()));
        tbl.metadata
            .push(("Iterations".to_owned(), self.n_iter.to_string()));

        tbl.rows
            .push(make_param_summary_row("variance".to_owned(), self.variance));
        for (r, &l) in self.length_scales.iter().enumerate() {
            tbl.rows
                .push(make_param_summary_row(format!("length_scale[{r}]"), l));
        }
        if let Some(a) = self.alpha {
            tbl.rows.push(make_param_summary_row("alpha".to_owned(), a));
        }
        tbl.rows.push(make_param_summary_row(
            "noise_variance".to_owned(),
            self.noise_variance,
        ));
        tbl
    }
}

impl Predictable<MatRef<'_, f64>> for HsgpFit {
    type Output = GpPrediction;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        Self::predict(self, *input)
    }
}

// =============================================================================
// 4. 1D Quasiseparable Markov SDE GP (`QuasiseparableGp1d` — Exact O(N))
// =============================================================================

/// Exact 1D Markovian state-space GP kernel supported by [`QuasiseparableGp1d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MarkovKernel1d {
    /// Scaled Matérn $\nu = 1/2$ ($m = 1$): $\sigma^2 \exp(-|t - t'| / \ell)$.
    Matern12 {
        /// Positive signal variance $\sigma^2 > 0$.
        variance: f64,
        /// Positive length scale $\ell > 0$.
        length_scale: f64,
    },
    /// Scaled Matérn $\nu = 3/2$ ($m = 2$).
    Matern32 {
        /// Positive signal variance $\sigma^2 > 0$.
        variance: f64,
        /// Positive length scale $\ell > 0$.
        length_scale: f64,
    },
    /// Scaled Matérn $\nu = 5/2$ ($m = 3$).
    Matern52 {
        /// Positive signal variance $\sigma^2 > 0$.
        variance: f64,
        /// Positive length scale $\ell > 0$.
        length_scale: f64,
    },
    /// Block-diagonal additive sum of independent 1D Markovian GP kernels.
    Sum(Vec<MarkovKernel1d>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MarkovLeafKind {
    Matern12,
    Matern32,
    Matern52,
}

#[derive(Debug, Clone, Copy)]
struct MarkovLeaf {
    kind: MarkovLeafKind,
    variance: f64,
    length_scale: f64,
    state_offset: usize,
    state_dim: usize,
    param_offset: usize,
}

impl MarkovKernel1d {
    /// Construct a scaled Matérn $\nu = 1/2$ 1D Markov kernel.
    #[must_use]
    pub const fn matern12(variance: f64, length_scale: f64) -> Self {
        Self::Matern12 {
            variance,
            length_scale,
        }
    }

    /// Construct a scaled Matérn $\nu = 3/2$ 1D Markov kernel.
    #[must_use]
    pub const fn matern32(variance: f64, length_scale: f64) -> Self {
        Self::Matern32 {
            variance,
            length_scale,
        }
    }

    /// Construct a scaled Matérn $\nu = 5/2$ 1D Markov kernel.
    #[must_use]
    pub const fn matern52(variance: f64, length_scale: f64) -> Self {
        Self::Matern52 {
            variance,
            length_scale,
        }
    }

    /// Combine two 1D Markov kernels additively into a block-diagonal state-space sum.
    #[allow(
        clippy::should_implement_trait,
        reason = "ergonomic fluent builder combinator provided alongside std::ops::Add"
    )]
    #[must_use]
    pub fn add(self, rhs: Self) -> Self {
        let mut parts = Vec::new();
        match self {
            Self::Sum(v) => parts.extend(v),
            other => parts.push(other),
        }
        match rhs {
            Self::Sum(v) => parts.extend(v),
            other => parts.push(other),
        }
        Self::Sum(parts)
    }

    /// Convert a compatible 1D [`GpKernel`] (`Matern12/32/52`, `Scale`, `Sum`)
    /// into an exact [`MarkovKernel1d`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] if `kernel` contains non-Markovian
    /// components (such as `Rbf` or `Periodic`).
    pub fn from_gp_kernel(kernel: &GpKernel) -> SoResult<Self> {
        Self::from_gp_kernel_scaled(kernel, 1.0)
    }

    fn from_gp_kernel_scaled(kernel: &GpKernel, scale: f64) -> SoResult<Self> {
        validate_positive("scale", scale)?;
        match kernel {
            GpKernel::Matern12 { length_scale } => Ok(Self::Matern12 {
                variance: scale,
                length_scale: *length_scale,
            }),
            GpKernel::Matern32 { length_scale } => Ok(Self::Matern32 {
                variance: scale,
                length_scale: *length_scale,
            }),
            GpKernel::Matern52 { length_scale } => Ok(Self::Matern52 {
                variance: scale,
                length_scale: *length_scale,
            }),
            GpKernel::Scale { variance, kernel } => {
                validate_positive("scale.variance", *variance)?;
                Self::from_gp_kernel_scaled(kernel, scale * variance)
            }
            GpKernel::Sum(k1, k2) => {
                let m1 = Self::from_gp_kernel_scaled(k1, scale)?;
                let m2 = Self::from_gp_kernel_scaled(k2, scale)?;
                Ok(m1.add(m2))
            }
            _ => Err(SoError::UnsupportedOperation(
                "MarkovKernel1d only supports Matern12, Matern32, Matern52, Scale, and Sum"
                    .to_owned(),
            )),
        }
    }

    /// Convert this [`MarkovKernel1d`] into an equivalent [`GpKernel`].
    #[must_use]
    pub fn to_gp_kernel(&self) -> GpKernel {
        let leaves = self.flatten_leaves();
        let mut iter = leaves.into_iter().map(|leaf| match leaf.kind {
            MarkovLeafKind::Matern12 => GpKernel::matern12(leaf.length_scale).scale(leaf.variance),
            MarkovLeafKind::Matern32 => GpKernel::matern32(leaf.length_scale).scale(leaf.variance),
            MarkovLeafKind::Matern52 => GpKernel::matern52(leaf.length_scale).scale(leaf.variance),
        });
        match iter.next() {
            Some(first) => iter.fold(first, GpKernel::add),
            None => GpKernel::constant(1.0),
        }
    }

    /// Validate all component variances and length scales.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if empty
    /// or any parameter is non-positive / non-finite.
    pub fn validate(&self) -> SoResult<()> {
        let leaves = self.flatten_leaves();
        if leaves.is_empty() {
            return Err(SoError::InvalidInput(
                "MarkovKernel1d::Sum must contain at least one kernel component".to_owned(),
            ));
        }
        for (idx, leaf) in leaves.iter().enumerate() {
            validate_positive(&format!("markov[{idx}].variance"), leaf.variance)?;
            validate_positive(&format!("markov[{idx}].length_scale"), leaf.length_scale)?;
        }
        Ok(())
    }

    /// Total Markov state dimension $m = \sum_b m_b$.
    #[must_use]
    pub fn state_dim(&self) -> usize {
        self.flatten_leaves().iter().map(|l| l.state_dim).sum()
    }

    /// Total number of unconstrained log-parameters ($2 B$ for $B$ leaf blocks).
    #[must_use]
    pub fn n_params(&self) -> usize {
        self.flatten_leaves().len() * 2
    }

    /// Parameter names in log-packing order (`[variance, length_scale]` per component).
    #[must_use]
    pub fn param_names(&self) -> Vec<String> {
        let leaves = self.flatten_leaves();
        let single = leaves.len() == 1;
        let mut out = Vec::with_capacity(leaves.len() * 2);
        for (i, leaf) in leaves.iter().enumerate() {
            let kind_str = match leaf.kind {
                MarkovLeafKind::Matern12 => "matern12",
                MarkovLeafKind::Matern32 => "matern32",
                MarkovLeafKind::Matern52 => "matern52",
            };
            if single {
                out.push(format!("{kind_str}.variance"));
                out.push(format!("{kind_str}.length_scale"));
            } else {
                out.push(format!("{kind_str}[{i}].variance"));
                out.push(format!("{kind_str}[{i}].length_scale"));
            }
        }
        out
    }

    /// Pack all component `(ln variance, ln length_scale)` parameters into a vector.
    ///
    /// # Errors
    ///
    /// Returns validation errors if any parameter is non-positive or non-finite.
    pub fn pack_log_params(&self) -> SoResult<Vec<f64>> {
        self.validate()?;
        let leaves = self.flatten_leaves();
        let mut out = Vec::with_capacity(leaves.len() * 2);
        for leaf in leaves {
            out.push(leaf.variance.ln());
            out.push(leaf.length_scale.ln());
        }
        Ok(out)
    }

    /// Rebuild this kernel topology from unconstrained log-parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on length mismatch or non-finite values.
    pub fn with_log_params(&self, log_params: &[f64]) -> SoResult<Self> {
        let leaves = self.flatten_leaves();
        let expected = leaves.len() * 2;
        if log_params.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "MarkovKernel1d::with_log_params".to_owned(),
                expected,
                actual: log_params.len(),
            });
        }
        validate_finite_slice("log_params", log_params)?;
        let mut rebuilt = Vec::with_capacity(leaves.len());
        for (i, leaf) in leaves.iter().enumerate() {
            let variance = GpKernel::exp_checked(log_params[2 * i], "variance")?;
            let length_scale = GpKernel::exp_checked(log_params[2 * i + 1], "length_scale")?;
            rebuilt.push(match leaf.kind {
                MarkovLeafKind::Matern12 => Self::Matern12 {
                    variance,
                    length_scale,
                },
                MarkovLeafKind::Matern32 => Self::Matern32 {
                    variance,
                    length_scale,
                },
                MarkovLeafKind::Matern52 => Self::Matern52 {
                    variance,
                    length_scale,
                },
            });
        }
        if rebuilt.len() == 1 {
            Ok(rebuilt.remove(0))
        } else {
            Ok(Self::Sum(rebuilt))
        }
    }

    fn flatten_leaves(&self) -> Vec<MarkovLeaf> {
        let mut out = Vec::new();
        let mut state_off = 0usize;
        let mut param_off = 0usize;
        self.collect_leaves(&mut out, &mut state_off, &mut param_off);
        out
    }

    fn collect_leaves(
        &self,
        out: &mut Vec<MarkovLeaf>,
        state_off: &mut usize,
        param_off: &mut usize,
    ) {
        match self {
            Self::Matern12 {
                variance,
                length_scale,
            } => {
                out.push(MarkovLeaf {
                    kind: MarkovLeafKind::Matern12,
                    variance: *variance,
                    length_scale: *length_scale,
                    state_offset: *state_off,
                    state_dim: 1,
                    param_offset: *param_off,
                });
                *state_off += 1;
                *param_off += 2;
            }
            Self::Matern32 {
                variance,
                length_scale,
            } => {
                out.push(MarkovLeaf {
                    kind: MarkovLeafKind::Matern32,
                    variance: *variance,
                    length_scale: *length_scale,
                    state_offset: *state_off,
                    state_dim: 2,
                    param_offset: *param_off,
                });
                *state_off += 2;
                *param_off += 2;
            }
            Self::Matern52 {
                variance,
                length_scale,
            } => {
                out.push(MarkovLeaf {
                    kind: MarkovLeafKind::Matern52,
                    variance: *variance,
                    length_scale: *length_scale,
                    state_offset: *state_off,
                    state_dim: 3,
                    param_offset: *param_off,
                });
                *state_off += 3;
                *param_off += 2;
            }
            Self::Sum(parts) => {
                for part in parts {
                    part.collect_leaves(out, state_off, param_off);
                }
            }
        }
    }
}

/// Fill stationary covariance $P_\infty$ and its derivative $\partial_{\ln\ell} P_\infty$
/// for a single Markov leaf block into flat row-major $m \times m$ buffers.
fn fill_leaf_p_inf(leaf: MarkovLeaf, m: usize, p_inf: &mut [f64], dp_inf_dl: Option<&mut [f64]>) {
    let off = leaf.state_offset;
    let s2 = leaf.variance;
    let l = leaf.length_scale;
    match leaf.kind {
        MarkovLeafKind::Matern12 => {
            p_inf[off * m + off] = s2;
            // dP_inf/d(ln l) = 0
        }
        MarkovLeafKind::Matern32 => {
            let lam2 = 3.0 / (l * l);
            p_inf[off * m + off] = s2;
            p_inf[(off + 1) * m + (off + 1)] = s2 * lam2;
            if let Some(dp) = dp_inf_dl {
                dp[(off + 1) * m + (off + 1)] = -2.0 * s2 * lam2;
            }
        }
        MarkovLeafKind::Matern52 => {
            let lam2 = 5.0 / (l * l);
            let lam4 = lam2 * lam2;
            let c_off = -(1.0 / 3.0) * s2 * lam2;
            p_inf[off * m + off] = s2;
            p_inf[off * m + (off + 2)] = c_off;
            p_inf[(off + 1) * m + (off + 1)] = (1.0 / 3.0) * s2 * lam2;
            p_inf[(off + 2) * m + off] = c_off;
            p_inf[(off + 2) * m + (off + 2)] = s2 * lam4;
            if let Some(dp) = dp_inf_dl {
                let dc = (2.0 / 3.0) * s2 * lam2;
                dp[off * m + (off + 2)] = dc;
                dp[(off + 1) * m + (off + 1)] = -dc;
                dp[(off + 2) * m + off] = dc;
                dp[(off + 2) * m + (off + 2)] = -4.0 * s2 * lam4;
            }
        }
    }
}

/// Exact small block transition matrix $A_b(\Delta t)$, process noise $Q_b(\Delta t)$,
/// and their length-scale derivatives $\partial_{\ln\ell} A_b$, $\partial_{\ln\ell} Q_b$.
struct LeafStep {
    dim: usize,
    a: [f64; 9],
    da_dl: [f64; 9],
    q: [f64; 9],
    dq_dl: [f64; 9],
}

fn compute_leaf_step(leaf: MarkovLeaf, dt: f64, need_grad: bool) -> LeafStep {
    let mut step = LeafStep {
        dim: leaf.state_dim,
        a: [0.0; 9],
        da_dl: [0.0; 9],
        q: [0.0; 9],
        dq_dl: [0.0; 9],
    };
    let s2 = leaf.variance;
    let l = leaf.length_scale;

    if dt <= 0.0 {
        for i in 0..leaf.state_dim {
            step.a[i * leaf.state_dim + i] = 1.0;
        }
        return step;
    }

    match leaf.kind {
        MarkovLeafKind::Matern12 => {
            let lam = 1.0 / l;
            let delta = lam * dt;
            let e = (-delta).exp();
            step.a[0] = e;
            step.q[0] = s2 * (-((-2.0 * delta).exp_m1()));
            if need_grad {
                step.da_dl[0] = delta * e;
                step.dq_dl[0] = -2.0 * s2 * delta * (-2.0 * delta).exp();
            }
        }
        MarkovLeafKind::Matern32 => {
            let lam = 3.0_f64.sqrt() / l;
            let lam2 = 3.0 / (l * l);
            let delta = lam * dt;
            let e = (-delta).exp();
            // A = e^{-delta} * [[1+delta, dt], [-lam*delta, 1-delta]]
            step.a[0] = e * (1.0 + delta);
            step.a[1] = e * dt;
            step.a[2] = e * (-lam * delta);
            step.a[3] = e * (1.0 - delta);

            let p_inf = [s2, 0.0, 0.0, s2 * lam2];
            // Q = sym(P_inf - A P_inf A^T)
            let mut ap = [0.0_f64; 4];
            small_mat_mul(&step.a, &p_inf, &mut ap, 2);
            let mut apa = [0.0_f64; 4];
            small_mat_mul_t(&ap, &step.a, &mut apa, 2);
            for i in 0..4 {
                step.q[i] = p_inf[i] - apa[i];
            }
            symmetrize_flat(&mut step.q, 2);

            if need_grad {
                // dA/d(ln l) = e^{-delta} * [[delta^2, dt*delta], [lam*delta*(2-delta), delta*(2-delta)]]
                step.da_dl[0] = e * (delta * delta);
                step.da_dl[1] = e * (dt * delta);
                step.da_dl[2] = e * (lam * delta * (2.0 - delta));
                step.da_dl[3] = e * (delta * (2.0 - delta));

                let dp_inf = [0.0, 0.0, 0.0, -2.0 * s2 * lam2];
                // dQ/d(ln l) = sym(dP_inf - dA P_inf A^T - A dP_inf A^T - A P_inf dA^T)
                let mut dap = [0.0_f64; 4];
                small_mat_mul(&step.da_dl, &p_inf, &mut dap, 2);
                let mut dapa = [0.0_f64; 4];
                small_mat_mul_t(&dap, &step.a, &mut dapa, 2);

                let mut adp = [0.0_f64; 4];
                small_mat_mul(&step.a, &dp_inf, &mut adp, 2);
                let mut adpa = [0.0_f64; 4];
                small_mat_mul_t(&adp, &step.a, &mut adpa, 2);

                let mut apda = [0.0_f64; 4];
                small_mat_mul_t(&ap, &step.da_dl, &mut apda, 2);

                for i in 0..4 {
                    step.dq_dl[i] = dp_inf[i] - dapa[i] - adpa[i] - apda[i];
                }
                symmetrize_flat(&mut step.dq_dl, 2);
            }
        }
        MarkovLeafKind::Matern52 => {
            let lam = 5.0_f64.sqrt() / l;
            let lam2 = 5.0 / (l * l);
            let lam4 = lam2 * lam2;
            let delta = lam * dt;
            let delta2 = delta * delta;
            let e = (-delta).exp();

            // Row 0
            step.a[0] = e * (1.0 + delta + 0.5 * delta2);
            step.a[1] = e * (dt * (1.0 + delta));
            step.a[2] = e * (0.5 * dt * dt);
            // Row 1
            step.a[3] = e * (-0.5 * lam * delta2);
            step.a[4] = e * (1.0 + delta - delta2);
            step.a[5] = e * (dt * (1.0 - 0.5 * delta));
            // Row 2
            step.a[6] = e * (0.5 * lam2 * delta * (delta - 2.0));
            step.a[7] = e * (lam * delta * (delta - 3.0));
            step.a[8] = e * (1.0 - 2.0 * delta + 0.5 * delta2);

            let c_off = -(1.0 / 3.0) * s2 * lam2;
            let p_inf = [
                s2,
                0.0,
                c_off,
                0.0,
                (1.0 / 3.0) * s2 * lam2,
                0.0,
                c_off,
                0.0,
                s2 * lam4,
            ];
            let mut ap = [0.0_f64; 9];
            small_mat_mul(&step.a, &p_inf, &mut ap, 3);
            let mut apa = [0.0_f64; 9];
            small_mat_mul_t(&ap, &step.a, &mut apa, 3);
            for i in 0..9 {
                step.q[i] = p_inf[i] - apa[i];
            }
            symmetrize_flat(&mut step.q, 3);

            if need_grad {
                // Exact dA/d(ln l) including verified (2, 0) entry:
                // 0.5 * lam^2 * delta * (delta^2 - 6*delta + 6) * e^{-delta}.
                let poly_6 = delta2 - 6.0 * delta + 6.0;
                step.da_dl[0] = e * (0.5 * delta2 * delta);
                step.da_dl[1] = e * (dt * delta2);
                step.da_dl[2] = e * (0.5 * dt * dt * delta);
                step.da_dl[3] = e * (0.5 * lam * delta2 * (3.0 - delta));
                step.da_dl[4] = e * (delta2 * (3.0 - delta));
                step.da_dl[5] = e * (0.5 * dt * delta * (3.0 - delta));
                step.da_dl[6] = e * (0.5 * lam2 * delta * poly_6);
                step.da_dl[7] = e * (lam * delta * poly_6);
                step.da_dl[8] = e * (delta * (0.5 * delta2 - 3.0 * delta + 3.0));

                let dc = (2.0 / 3.0) * s2 * lam2;
                let dp_inf = [0.0, 0.0, dc, 0.0, -dc, 0.0, dc, 0.0, -4.0 * s2 * lam4];

                let mut dap = [0.0_f64; 9];
                small_mat_mul(&step.da_dl, &p_inf, &mut dap, 3);
                let mut dapa = [0.0_f64; 9];
                small_mat_mul_t(&dap, &step.a, &mut dapa, 3);

                let mut adp = [0.0_f64; 9];
                small_mat_mul(&step.a, &dp_inf, &mut adp, 3);
                let mut adpa = [0.0_f64; 9];
                small_mat_mul_t(&adp, &step.a, &mut adpa, 3);

                let mut apda = [0.0_f64; 9];
                small_mat_mul_t(&ap, &step.da_dl, &mut apda, 3);

                for i in 0..9 {
                    step.dq_dl[i] = dp_inf[i] - dapa[i] - adpa[i] - apda[i];
                }
                symmetrize_flat(&mut step.dq_dl, 3);
            }
        }
    }
    step
}

#[inline]
fn small_mat_mul(a: &[f64], b: &[f64], out: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0_f64;
            for k in 0..n {
                s += a[i * n + k] * b[k * n + j];
            }
            out[i * n + j] = s;
        }
    }
}

#[inline]
fn small_mat_mul_t(a: &[f64], b: &[f64], out: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0_f64;
            for k in 0..n {
                s += a[i * n + k] * b[j * n + k];
            }
            out[i * n + j] = s;
        }
    }
}

#[inline]
fn symmetrize_flat(a: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = avg;
            a[j * n + i] = avg;
        }
    }
}

#[inline]
fn flat_mat_vec(a: &[f64], x: &[f64], out: &mut [f64], m: usize) {
    for i in 0..m {
        let row = &a[i * m..(i + 1) * m];
        let mut s = 0.0_f64;
        for j in 0..m {
            s += row[j] * x[j];
        }
        out[i] = s;
    }
}

/// Apply `out = A * P * A^T` in place using `tmp` scratch, where `A` is block-diagonal
/// across `leaves` / `steps` (`P` is general dense `m x m`).
fn apply_block_congruence(
    leaves: &[MarkovLeaf],
    steps: &[LeafStep],
    p_in: &[f64],
    tmp: &mut [f64],
    p_out: &mut [f64],
    m: usize,
) {
    // tmp = A * P (block-row multiplication)
    for (leaf, step) in leaves.iter().zip(steps.iter()) {
        let off = leaf.state_offset;
        let d = step.dim;
        for r in 0..d {
            let dst_row = (off + r) * m;
            for c in 0..m {
                let mut s = 0.0_f64;
                for k in 0..d {
                    s += step.a[r * d + k] * p_in[(off + k) * m + c];
                }
                tmp[dst_row + c] = s;
            }
        }
    }
    // p_out = tmp * A^T (block-col multiplication)
    for (leaf, step) in leaves.iter().zip(steps.iter()) {
        let off = leaf.state_offset;
        let d = step.dim;
        for i in 0..m {
            let src_row = i * m;
            let dst_row = i * m + off;
            for c in 0..d {
                let mut s = 0.0_f64;
                for k in 0..d {
                    s += tmp[src_row + off + k] * step.a[c * d + k];
                }
                p_out[dst_row + c] = s;
            }
        }
    }
}

/// Add `(dA_b) P A^T + A P (dA_b)^T` into `out` for a single leaf block `b`
/// whose derivative `dA_b` lives in rows/cols `[off..off+d)`.
fn add_block_da_congruence(
    leaves: &[MarkovLeaf],
    steps: &[LeafStep],
    target_idx: usize,
    p_in: &[f64],
    tmp_rows: &mut [f64],
    out: &mut [f64],
    m: usize,
) {
    let target_leaf = leaves[target_idx];
    let target_step = &steps[target_idx];
    let off_t = target_leaf.state_offset;
    let dt_dim = target_step.dim;

    // tmp_rows[r, c] = (dA_t * P)[r, c] for r in 0..dt_dim, c in 0..m
    for r in 0..dt_dim {
        for c in 0..m {
            let mut s = 0.0_f64;
            for k in 0..dt_dim {
                s += target_step.da_dl[r * dt_dim + k] * p_in[(off_t + k) * m + c];
            }
            tmp_rows[r * m + c] = s;
        }
    }
    // term = (dA_t * P) * A^T has nonzeros only in rows [off_t..off_t+dt_dim);
    // add term + term^T to out.
    for (leaf_j, step_j) in leaves.iter().zip(steps.iter()) {
        let off_j = leaf_j.state_offset;
        let dj = step_j.dim;
        for r in 0..dt_dim {
            let row_global = off_t + r;
            for c in 0..dj {
                let col_global = off_j + c;
                let mut val = 0.0_f64;
                for k in 0..dj {
                    val += tmp_rows[r * m + off_j + k] * step_j.a[c * dj + k];
                }
                out[row_global * m + col_global] += val;
                out[col_global * m + row_global] += val;
            }
        }
    }
}

/// Apply `out = J * P * J^T` where `J = I_m - K * H` and `H` sums indices `h_idx`.
fn apply_joseph_congruence(
    p_in: &[f64],
    k_gain: &[f64],
    h_idx: &[usize],
    p_out: &mut [f64],
    ph_buf: &mut [f64],
    m: usize,
) {
    // First compute ph_buf[i] = (P H^T)_i and hph = H P H^T.
    let mut hph = 0.0_f64;
    for (i, slot) in ph_buf.iter_mut().enumerate().take(m) {
        let row = i * m;
        let mut s = 0.0_f64;
        for &hi in h_idx {
            s += p_in[row + hi];
        }
        *slot = s;
    }
    for &hi in h_idx {
        hph += ph_buf[hi];
    }
    // (I - K H) P (I - K H)^T = P - K (P H^T)^T - (P H^T) K^T + (H P H^T) K K^T
    for i in 0..m {
        let ki = k_gain[i];
        let phi = ph_buf[i];
        for j in 0..=i {
            let kj = k_gain[j];
            let phj = ph_buf[j];
            let val = p_in[i * m + j] - ki * phj - phi * kj + hph * ki * kj;
            p_out[i * m + j] = val;
            p_out[j * m + i] = val;
        }
    }
}

/// Solve small $m \times m$ SPD/nonsingular system $A X = B$ (flat row-major) for
/// RTS smoother gain $G_s = (A^{-1} B)^\top$, avoiding heap allocation for $m \le 6$.
fn solve_small_rts_gain(
    p_pred: &[f64],
    ap_filt: &[f64],
    g_out: &mut [f64],
    m: usize,
) -> SoResult<()> {
    if m == 1 {
        let piv = p_pred[0];
        if !piv.is_finite() || piv.abs() <= 1e-30 {
            g_out[0] = 0.0;
        } else {
            g_out[0] = ap_filt[0] / piv;
        }
        return Ok(());
    }
    if m <= 6 {
        // Attempt in-place Cholesky on stack buffer; fallback to partial-pivoting LU if needed.
        let mut l = [0.0_f64; 36];
        let mut spd_ok = true;
        for i in 0..m {
            for j in 0..=i {
                let mut sum = p_pred[i * m + j];
                for k in 0..j {
                    sum -= l[i * m + k] * l[j * m + k];
                }
                if i == j {
                    if !sum.is_finite() || sum <= 1e-30 {
                        spd_ok = false;
                        break;
                    }
                    l[i * m + j] = sum.sqrt();
                } else {
                    l[i * m + j] = sum / l[j * m + j];
                }
            }
            if !spd_ok {
                break;
            }
        }
        if spd_ok {
            // Solve L L^T X = ap_filt column by column, writing G = X^T into g_out.
            let mut col = [0.0_f64; 6];
            for c in 0..m {
                for r in 0..m {
                    let mut s = ap_filt[r * m + c];
                    for k in 0..r {
                        s -= l[r * m + k] * col[k];
                    }
                    col[r] = s / l[r * m + r];
                }
                for r in (0..m).rev() {
                    let mut s = col[r];
                    for k in (r + 1)..m {
                        s -= l[k * m + r] * col[k];
                    }
                    col[r] = s / l[r * m + r];
                }
                // G[c, r] = X[r, c]
                for r in 0..m {
                    g_out[c * m + r] = col[r];
                }
            }
            return Ok(());
        }
    }

    // General fallback via equilibrated Cholesky / LU for larger m or nearly singular P_{s+1|s}.
    let a_mat = Mat::from_fn(m, m, |i, j| p_pred[i * m + j]);
    let b_mat = Mat::from_fn(m, m, |i, j| ap_filt[i * m + j]);
    let x_mat = match CholeskySolver::factor(a_mat.as_ref()) {
        Ok(chol) => chol.solve_mat(b_mat.as_ref())?,
        Err(_) => {
            let lu = LuSolver::factor(a_mat.as_ref())?;
            lu.solve_mat(b_mat.as_ref())?
        }
    };
    for i in 0..m {
        for j in 0..m {
            g_out[i * m + j] = x_mat[(j, i)];
        }
    }
    Ok(())
}

/// Configuration for $O(N)$ exact 1D Markov SDE Gaussian Process ([`QuasiseparableGp1d`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuasiseparableGp1dConfig {
    /// 1D Markovian Matérn kernel (or additive sum of Matérn components).
    pub kernel: MarkovKernel1d,
    /// Initial (or fixed) Gaussian observation noise variance $\sigma_n^2 > 0$.
    pub noise_variance: f64,
    /// Whether to optimize kernel hyperparameters via exact forward-sensitivity L-BFGS-B.
    pub optimize_hyperparams: bool,
    /// Whether to optimize observation noise variance $\sigma_n^2$ jointly.
    pub optimize_noise: bool,
    /// Whether to subtract the empirical sample mean $\bar{y}$ before fitting.
    pub fit_mean: bool,
    /// Box bounds `(low, high)` applied to unconstrained log-parameters.
    pub log_param_bounds: (f64, f64),
    /// Maximum L-BFGS-B iterations.
    pub max_iter: usize,
    /// Infinity-norm projected gradient convergence tolerance.
    pub grad_tol: f64,
}

impl Default for QuasiseparableGp1dConfig {
    fn default() -> Self {
        Self {
            kernel: MarkovKernel1d::matern52(1.0, 1.0),
            noise_variance: 1e-2,
            optimize_hyperparams: true,
            optimize_noise: true,
            fit_mean: false,
            log_param_bounds: (-12.0, 12.0),
            max_iter: 250,
            grad_tol: 1e-5,
        }
    }
}

impl QuasiseparableGp1dConfig {
    /// Start a fluent [`QuasiseparableGp1dConfigBuilder`] for `kernel`.
    #[must_use]
    pub fn builder(kernel: MarkovKernel1d) -> QuasiseparableGp1dConfigBuilder {
        QuasiseparableGp1dConfigBuilder {
            config: Self {
                kernel,
                ..Self::default()
            },
        }
    }

    /// Validate all configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if any parameter is out of domain.
    pub fn validate(&self) -> SoResult<()> {
        self.kernel.validate()?;
        validate_positive("noise_variance", self.noise_variance)?;
        validate_log_bounds(self.log_param_bounds)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "QuasiseparableGp1dConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_non_negative("grad_tol", self.grad_tol)?;
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`QuasiseparableGp1dConfig`].
#[derive(Debug, Clone)]
pub struct QuasiseparableGp1dConfigBuilder {
    config: QuasiseparableGp1dConfig,
}

impl QuasiseparableGp1dConfigBuilder {
    /// Set initial or fixed observation noise variance $\sigma_n^2 > 0$.
    #[must_use]
    pub const fn with_noise_variance(mut self, noise_variance: f64) -> Self {
        self.config.noise_variance = noise_variance;
        self
    }

    /// Enable or disable kernel hyperparameter optimization.
    #[must_use]
    pub const fn with_optimize_hyperparams(mut self, optimize: bool) -> Self {
        self.config.optimize_hyperparams = optimize;
        self
    }

    /// Enable or disable noise variance optimization.
    #[must_use]
    pub const fn with_optimize_noise(mut self, optimize: bool) -> Self {
        self.config.optimize_noise = optimize;
        self
    }

    /// Enable or disable empirical response centering.
    #[must_use]
    pub const fn with_fit_mean(mut self, fit_mean: bool) -> Self {
        self.config.fit_mean = fit_mean;
        self
    }

    /// Set log-parameter box bounds `(low, high)` for L-BFGS-B.
    #[must_use]
    pub const fn with_log_param_bounds(mut self, low: f64, high: f64) -> Self {
        self.config.log_param_bounds = (low, high);
        self
    }

    /// Set maximum L-BFGS-B iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.config.max_iter = max_iter;
        self
    }

    /// Set L-BFGS-B projected gradient tolerance.
    #[must_use]
    pub const fn with_grad_tol(mut self, grad_tol: f64) -> Self {
        self.config.grad_tol = grad_tol;
        self
    }
}

impl ConfigBuilder for QuasiseparableGp1dConfigBuilder {
    type Config = QuasiseparableGp1dConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Exact $O(N)$ 1D Markov SDE Gaussian Process estimator (Kalman filter +
/// forward-sensitivity analytic gradient + irregular RTS smoother).
#[derive(Debug, Clone, Copy)]
pub struct QuasiseparableGp1d;

impl QuasiseparableGp1d {
    /// Start a fluent [`QuasiseparableGp1dConfigBuilder`] for `kernel`.
    #[must_use]
    pub fn builder(kernel: MarkovKernel1d) -> QuasiseparableGp1dConfigBuilder {
        QuasiseparableGp1dConfig::builder(kernel)
    }

    /// Sort irregular 1D `(t, y)` pairs in ascending time order.
    fn sort_1d_inputs(t: &[f64], y: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)> {
        validate_non_empty("t", t)?;
        validate_finite_slice("t", t)?;
        validate_finite_slice("y", y)?;
        if t.len() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "QuasiseparableGp1d t vs y".to_owned(),
                expected: t.len(),
                actual: y.len(),
            });
        }
        let n = t.len();
        let already_sorted = t.windows(2).all(|w| w[0] <= w[1]);
        if already_sorted {
            return Ok((t.to_vec(), y.to_vec()));
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| t[a].total_cmp(&t[b]));
        let t_sorted = order.iter().map(|&i| t[i]).collect();
        let y_sorted = order.iter().map(|&i| y[i]).collect();
        Ok((t_sorted, y_sorted))
    }

    /// Evaluate the exact $O(N)$ log-marginal likelihood and its exact analytic
    /// forward-sensitivity gradient with respect to unconstrained kernel
    /// log-parameters and $\ln \sigma_n^2$.
    ///
    /// Returns `(log_marginal_likelihood, grad_log_kernel_params, grad_log_noise_var)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or numerical instability.
    pub fn log_marginal_likelihood_and_grad(
        t: &[f64],
        y: &[f64],
        kernel: &MarkovKernel1d,
        noise_variance: f64,
    ) -> SoResult<(f64, Vec<f64>, f64)> {
        kernel.validate()?;
        validate_positive("noise_variance", noise_variance)?;
        let (t_sorted, y_sorted) = Self::sort_1d_inputs(t, y)?;
        Self::kalman_lml_and_grad_sorted(&t_sorted, &y_sorted, kernel, noise_variance, true)
    }

    fn kalman_lml_and_grad_sorted(
        t_sorted: &[f64],
        y_sorted: &[f64],
        kernel: &MarkovKernel1d,
        noise_variance: f64,
        compute_grad: bool,
    ) -> SoResult<(f64, Vec<f64>, f64)> {
        let n = t_sorted.len();
        let leaves = kernel.flatten_leaves();
        let m = leaves.iter().map(|l| l.state_dim).sum::<usize>();
        let m2 = m * m;
        let n_k = leaves.len() * 2;
        let n_all = n_k + 1;
        let h_idx: Vec<usize> = leaves.iter().map(|l| l.state_offset).collect();

        let mut m_pred = vec![0.0_f64; m];
        let mut p_pred = vec![0.0_f64; m2];
        let mut m_filt = vec![0.0_f64; m];
        let mut p_filt = vec![0.0_f64; m2];
        let mut k_gain = vec![0.0_f64; m];
        let mut ph_buf = vec![0.0_f64; m];
        let mut tmp_m2 = vec![0.0_f64; m2];

        // Initialize P_{0|-1} = P_inf.
        let mut dm_pred = if compute_grad {
            vec![0.0_f64; n_all * m]
        } else {
            Vec::new()
        };
        let mut dp_pred = if compute_grad {
            vec![0.0_f64; n_all * m2]
        } else {
            Vec::new()
        };
        let mut dm_filt = if compute_grad {
            vec![0.0_f64; n_all * m]
        } else {
            Vec::new()
        };
        let mut dp_filt = if compute_grad {
            vec![0.0_f64; n_all * m2]
        } else {
            Vec::new()
        };
        let mut dk_gain = if compute_grad {
            vec![0.0_f64; m]
        } else {
            Vec::new()
        };
        let mut dph_buf = if compute_grad {
            vec![0.0_f64; m]
        } else {
            Vec::new()
        };
        let mut tmp_da_rows = if compute_grad {
            vec![0.0_f64; 3 * m]
        } else {
            Vec::new()
        };

        for leaf in &leaves {
            if compute_grad {
                let p_var = leaf.param_offset;
                let p_len = leaf.param_offset + 1;
                fill_leaf_p_inf(
                    *leaf,
                    m,
                    &mut p_pred,
                    Some(&mut dp_pred[p_len * m2..(p_len + 1) * m2]),
                );
                // dP_inf/d(ln s^2) = P_inf on this leaf's diagonal block.
                let off = leaf.state_offset;
                let d = leaf.state_dim;
                for r in 0..d {
                    for c in 0..d {
                        dp_pred[p_var * m2 + (off + r) * m + (off + c)] =
                            p_pred[(off + r) * m + (off + c)];
                    }
                }
            } else {
                fill_leaf_p_inf(*leaf, m, &mut p_pred, None);
            }
        }
        symmetrize_flat(&mut p_pred, m);

        let mut steps = Vec::with_capacity(leaves.len());
        let mut lml = 0.0_f64;
        let mut grad_all = vec![0.0_f64; n_all];
        let ln_2pi = (2.0 * PI).ln();

        for k in 0..n {
            if k > 0 {
                let dt = t_sorted[k] - t_sorted[k - 1];
                steps.clear();
                for leaf in &leaves {
                    steps.push(compute_leaf_step(*leaf, dt, compute_grad));
                }
                // m_{k|k-1} = A_k m_{k-1|k-1}
                for (leaf, step) in leaves.iter().zip(steps.iter()) {
                    let off = leaf.state_offset;
                    let d = step.dim;
                    flat_mat_vec(
                        &step.a[..d * d],
                        &m_filt[off..off + d],
                        &mut m_pred[off..off + d],
                        d,
                    );
                }
                // P_{k|k-1} = sym(A_k P_{k-1|k-1} A_k^T + Q_k)
                apply_block_congruence(&leaves, &steps, &p_filt, &mut tmp_m2, &mut p_pred, m);
                for (leaf, step) in leaves.iter().zip(steps.iter()) {
                    let off = leaf.state_offset;
                    let d = step.dim;
                    for r in 0..d {
                        for c in 0..d {
                            p_pred[(off + r) * m + (off + c)] += step.q[r * d + c];
                        }
                    }
                }
                symmetrize_flat(&mut p_pred, m);

                if compute_grad {
                    for p in 0..n_all {
                        let dm_in = &dm_filt[p * m..(p + 1) * m];
                        let dm_out = &mut dm_pred[p * m..(p + 1) * m];
                        for (leaf, step) in leaves.iter().zip(steps.iter()) {
                            let off = leaf.state_offset;
                            let d = step.dim;
                            flat_mat_vec(
                                &step.a[..d * d],
                                &dm_in[off..off + d],
                                &mut dm_out[off..off + d],
                                d,
                            );
                        }
                        let dp_in = &dp_filt[p * m2..(p + 1) * m2];
                        let dp_out = &mut dp_pred[p * m2..(p + 1) * m2];
                        apply_block_congruence(&leaves, &steps, dp_in, &mut tmp_m2, dp_out, m);

                        if p < n_k {
                            let leaf_idx = p / 2;
                            let is_len = (p % 2) == 1;
                            let leaf = leaves[leaf_idx];
                            let step = &steps[leaf_idx];
                            let off = leaf.state_offset;
                            let d = step.dim;
                            if is_len {
                                // dm_pred += dA_b * m_filt
                                for r in 0..d {
                                    let mut s = 0.0_f64;
                                    for c in 0..d {
                                        s += step.da_dl[r * d + c] * m_filt[off + c];
                                    }
                                    dm_out[off + r] += s;
                                }
                                // dp_pred += dA_b P A^T + A P dA_b^T + dQ_b/d(ln l)
                                add_block_da_congruence(
                                    &leaves,
                                    &steps,
                                    leaf_idx,
                                    &p_filt,
                                    &mut tmp_da_rows,
                                    dp_out,
                                    m,
                                );
                                for r in 0..d {
                                    for c in 0..d {
                                        dp_out[(off + r) * m + (off + c)] += step.dq_dl[r * d + c];
                                    }
                                }
                            } else {
                                // dQ_b / d(ln s^2) = Q_b
                                for r in 0..d {
                                    for c in 0..d {
                                        dp_out[(off + r) * m + (off + c)] += step.q[r * d + c];
                                    }
                                }
                            }
                        }
                        symmetrize_flat(dp_out, m);
                    }
                }
            }

            // Innovation v_k = y_k - H m_{k|k-1}, S_k = H P_{k|k-1} H^T + sigma_n^2.
            let mut hm = 0.0_f64;
            for &hi in &h_idx {
                hm += m_pred[hi];
            }
            let v_k = y_sorted[k] - hm;

            for (i, slot) in ph_buf.iter_mut().enumerate().take(m) {
                let mut s = 0.0_f64;
                let row = i * m;
                for &hi in &h_idx {
                    s += p_pred[row + hi];
                }
                *slot = s;
            }
            let mut s_k = noise_variance;
            for &hi in &h_idx {
                s_k += ph_buf[hi];
            }
            if !s_k.is_finite() || s_k <= 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "QuasiseparableGp1d: non-positive innovation variance S_k={s_k} at step {k}"
                )));
            }
            let inv_s = 1.0 / s_k;
            lml += -0.5 * (ln_2pi + s_k.ln() + v_k * v_k * inv_s);

            for i in 0..m {
                k_gain[i] = ph_buf[i] * inv_s;
                m_filt[i] = m_pred[i] + k_gain[i] * v_k;
            }
            // Joseph-form update + symmetrization.
            apply_joseph_congruence(&p_pred, &k_gain, &h_idx, &mut p_filt, &mut ph_buf, m);
            for i in 0..m {
                let rki = noise_variance * k_gain[i];
                for j in 0..=i {
                    let add = rki * k_gain[j];
                    p_filt[i * m + j] += add;
                    if i != j {
                        p_filt[j * m + i] += add;
                    }
                }
            }
            symmetrize_flat(&mut p_filt, m);

            if compute_grad {
                for p in 0..n_all {
                    let dr = if p == n_k { noise_variance } else { 0.0 };
                    let dm_p = &dm_pred[p * m..(p + 1) * m];
                    let dp_p = &dp_pred[p * m2..(p + 1) * m2];

                    let mut dv = 0.0_f64;
                    for &hi in &h_idx {
                        dv -= dm_p[hi];
                    }
                    for (i, slot) in dph_buf.iter_mut().enumerate().take(m) {
                        let mut s = 0.0_f64;
                        let row = i * m;
                        for &hi in &h_idx {
                            s += dp_p[row + hi];
                        }
                        *slot = s;
                    }
                    let mut ds = dr;
                    for &hi in &h_idx {
                        ds += dph_buf[hi];
                    }
                    grad_all[p] += -0.5
                        * (ds * inv_s + (2.0 * v_k * dv * s_k - v_k * v_k * ds) * inv_s * inv_s);

                    let dm_f = &mut dm_filt[p * m..(p + 1) * m];
                    for i in 0..m {
                        dk_gain[i] = (dph_buf[i] - k_gain[i] * ds) * inv_s;
                        dm_f[i] = dm_p[i] + dk_gain[i] * v_k + k_gain[i] * dv;
                    }

                    let dp_f = &mut dp_filt[p * m2..(p + 1) * m2];
                    apply_joseph_congruence(dp_p, &k_gain, &h_idx, dp_f, &mut dph_buf, m);
                    if dr != 0.0 {
                        for i in 0..m {
                            let drki = dr * k_gain[i];
                            for j in 0..=i {
                                let add = drki * k_gain[j];
                                dp_f[i * m + j] += add;
                                if i != j {
                                    dp_f[j * m + i] += add;
                                }
                            }
                        }
                    }
                    symmetrize_flat(dp_f, m);
                }
            }
        }

        if !lml.is_finite() {
            return Err(SoError::NumericalInstability(
                "QuasiseparableGp1d: non-finite log-marginal likelihood".to_owned(),
            ));
        }
        let grad_noise = grad_all[n_k];
        grad_all.truncate(n_k);
        Ok((lml, grad_all, grad_noise))
    }

    /// Fit an exact $O(N)$ 1D Markov SDE Gaussian Process on arbitrary (possibly
    /// unsorted or duplicate) 1D inputs `t` and observations `y`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or numerical failure.
    pub fn fit(
        t: &[f64],
        y: &[f64],
        config: &QuasiseparableGp1dConfig,
    ) -> SoResult<QuasiseparableGp1dFit> {
        config.validate()?;
        let (t_sorted, y_sorted_raw) = Self::sort_1d_inputs(t, y)?;
        let (mean_y, y0_sorted) = compute_mean_and_centered(&y_sorted_raw, config.fit_mean);

        let mut opt_kernel = config.kernel.clone();
        let mut opt_noise = config.noise_variance;
        let mut n_iter = 0usize;
        let mut converged = true;

        let n_k = opt_kernel.n_params();
        let do_k = config.optimize_hyperparams && n_k > 0;
        let do_n = config.optimize_noise;
        if do_k || do_n {
            let mut x0 = Vec::with_capacity(usize::from(do_k) * n_k + usize::from(do_n));
            if do_k {
                x0.extend_from_slice(&opt_kernel.pack_log_params()?);
            }
            if do_n {
                x0.push(opt_noise.ln());
            }
            let (lo, hi) = config.log_param_bounds;
            for v in &mut x0 {
                *v = v.clamp(lo, hi);
            }
            let bounds = Bounds::uniform(x0.len(), Some(lo), Some(hi))?;
            let obj = QuasiseparableObjective {
                t_sorted: &t_sorted,
                y0_sorted: &y0_sorted,
                template: &opt_kernel,
                fixed_noise: opt_noise,
                opt_k: do_k,
                opt_n: do_n,
                n_k,
            };
            let (best_x, iters, conv) =
                run_lbfgs_b_with_polish(&obj, &x0, &bounds, config.max_iter, config.grad_tol, 1)?;
            n_iter = iters;
            converged = conv;
            let mut offset = 0usize;
            if do_k {
                opt_kernel = opt_kernel.with_log_params(&best_x[..n_k])?;
                offset = n_k;
            }
            if do_n {
                opt_noise = best_x[offset].exp();
            }
        }

        let (lml, _, _) =
            Self::kalman_lml_and_grad_sorted(&t_sorted, &y0_sorted, &opt_kernel, opt_noise, false)?;

        Ok(QuasiseparableGp1dFit {
            kernel: opt_kernel,
            noise_variance: opt_noise,
            mean_y,
            log_marginal_likelihood: lml,
            n_train: t_sorted.len(),
            n_iter,
            converged,
            t_sorted,
            y0_sorted,
        })
    }

    /// Convenience wrapper accepting a 1-column matrix `x` ($N \times 1$) for
    /// unified matrix-based callers and dual-layout benchmarks.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.ncols() != 1`, or propagates
    /// errors from [`Self::fit`].
    pub fn fit_mat(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &QuasiseparableGp1dConfig,
    ) -> SoResult<QuasiseparableGp1dFit> {
        validate_finite_mat("x", x)?;
        if x.ncols() != 1 {
            return Err(SoError::DimensionMismatch {
                context: "QuasiseparableGp1d::fit_mat requires 1 column".to_owned(),
                expected: 1,
                actual: x.ncols(),
            });
        }
        let t: Vec<f64> = (0..x.nrows()).map(|i| x[(i, 0)]).collect();
        Self::fit(&t, y, config)
    }
}

struct QuasiseparableObjective<'a> {
    t_sorted: &'a [f64],
    y0_sorted: &'a [f64],
    template: &'a MarkovKernel1d,
    fixed_noise: f64,
    opt_k: bool,
    opt_n: bool,
    n_k: usize,
}

impl QuasiseparableObjective<'_> {
    fn decode(&self, theta: &[f64]) -> SoResult<(MarkovKernel1d, f64)> {
        let mut offset = 0usize;
        let kernel = if self.opt_k {
            offset = self.n_k;
            self.template.with_log_params(&theta[..self.n_k])?
        } else {
            self.template.clone()
        };
        let noise = if self.opt_n {
            let v = theta[offset].exp();
            validate_positive("noise_variance", v)?;
            v
        } else {
            self.fixed_noise
        };
        Ok((kernel, noise))
    }
}

impl ScalarObjective for QuasiseparableObjective<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        let (kernel, noise) = self.decode(x)?;
        let (lml, _, _) = QuasiseparableGp1d::kalman_lml_and_grad_sorted(
            self.t_sorted,
            self.y0_sorted,
            &kernel,
            noise,
            false,
        )?;
        Ok(-lml)
    }
}

impl DiffObjective for QuasiseparableObjective<'_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let (kernel, noise) = self.decode(x)?;
        let (lml, g_k, g_n) = QuasiseparableGp1d::kalman_lml_and_grad_sorted(
            self.t_sorted,
            self.y0_sorted,
            &kernel,
            noise,
            true,
        )?;
        let mut offset = 0usize;
        if self.opt_k {
            for p in 0..self.n_k {
                grad[p] = -g_k[p];
            }
            offset = self.n_k;
        }
        if self.opt_n {
            grad[offset] = -g_n;
        }
        Ok(-lml)
    }
}

/// Fitted exact $O(N)$ 1D Markov SDE GP returned by [`QuasiseparableGp1d::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuasiseparableGp1dFit {
    /// Fitted (or fixed) 1D Markov kernel.
    pub kernel: MarkovKernel1d,
    /// Fitted (or fixed) observation noise variance $\sigma_n^2$.
    pub noise_variance: f64,
    /// Response centering offset (`0.0` when `fit_mean == false`).
    pub mean_y: f64,
    /// Exact log-marginal likelihood $\ln p(y \mid t, \hat{\theta})$.
    pub log_marginal_likelihood: f64,
    /// Number of training observations $N$.
    pub n_train: usize,
    /// Number of L-BFGS-B iterations completed.
    pub n_iter: usize,
    /// Whether L-BFGS-B converged.
    pub converged: bool,
    t_sorted: Vec<f64>,
    y0_sorted: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
enum TimelineSlot {
    Obs { t: f64, y0: f64 },
    Query { t: f64, orig_idx: usize },
}

impl TimelineSlot {
    #[inline]
    const fn time(self) -> f64 {
        match self {
            Self::Obs { t, .. } | Self::Query { t, .. } => t,
        }
    }
}

impl QuasiseparableGp1dFit {
    /// Predict exact posterior mean, latent variance, and observation standard
    /// deviation at arbitrary (possibly unsorted or out-of-range) 1D query
    /// locations `t_star` in $O((N + N_*) m^3)$ time via the irregular RTS smoother.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `t_star` is empty or contains non-finite values.
    pub fn predict(&self, t_star: &[f64]) -> SoResult<GpPrediction> {
        validate_non_empty("t_star", t_star)?;
        validate_finite_slice("t_star", t_star)?;

        let n_star = t_star.len();
        let mut q_order: Vec<usize> = (0..n_star).collect();
        q_order.sort_by(|&a, &b| t_star[a].total_cmp(&t_star[b]));

        // Merge sorted training observations and sorted query points.
        let n_tot = self.n_train + n_star;
        let mut timeline = Vec::with_capacity(n_tot);
        let mut i_obs = 0usize;
        let mut i_q = 0usize;
        while i_obs < self.n_train && i_q < n_star {
            let t_o = self.t_sorted[i_obs];
            let q_idx = q_order[i_q];
            let t_q = t_star[q_idx];
            if t_o <= t_q {
                timeline.push(TimelineSlot::Obs {
                    t: t_o,
                    y0: self.y0_sorted[i_obs],
                });
                i_obs += 1;
            } else {
                timeline.push(TimelineSlot::Query {
                    t: t_q,
                    orig_idx: q_idx,
                });
                i_q += 1;
            }
        }
        while i_obs < self.n_train {
            timeline.push(TimelineSlot::Obs {
                t: self.t_sorted[i_obs],
                y0: self.y0_sorted[i_obs],
            });
            i_obs += 1;
        }
        while i_q < n_star {
            let q_idx = q_order[i_q];
            timeline.push(TimelineSlot::Query {
                t: t_star[q_idx],
                orig_idx: q_idx,
            });
            i_q += 1;
        }

        let leaves = self.kernel.flatten_leaves();
        let m = leaves.iter().map(|l| l.state_dim).sum::<usize>();
        let m2 = m * m;
        let h_idx: Vec<usize> = leaves.iter().map(|l| l.state_offset).collect();

        let mut m_pred_all = vec![0.0_f64; n_tot * m];
        let mut p_pred_all = vec![0.0_f64; n_tot * m2];
        let mut m_filt_all = vec![0.0_f64; n_tot * m];
        let mut p_filt_all = vec![0.0_f64; n_tot * m2];
        let mut dt_all = vec![0.0_f64; n_tot];

        let mut k_gain = vec![0.0_f64; m];
        let mut ph_buf = vec![0.0_f64; m];
        let mut tmp_m2 = vec![0.0_f64; m2];
        let mut steps = Vec::with_capacity(leaves.len());

        // Forward Kalman pass over merged timeline.
        for s in 0..n_tot {
            let mp_off = s * m;
            let pp_off = s * m2;
            if s == 0 {
                for leaf in &leaves {
                    fill_leaf_p_inf(*leaf, m, &mut p_pred_all[pp_off..pp_off + m2], None);
                }
                symmetrize_flat(&mut p_pred_all[pp_off..pp_off + m2], m);
            } else {
                let dt = timeline[s].time() - timeline[s - 1].time();
                dt_all[s] = dt;
                steps.clear();
                for leaf in &leaves {
                    steps.push(compute_leaf_step(*leaf, dt, false));
                }
                let prev_mf = &m_filt_all[(s - 1) * m..s * m];
                let prev_pf = &p_filt_all[(s - 1) * m2..s * m2];
                for (leaf, step) in leaves.iter().zip(steps.iter()) {
                    let off = leaf.state_offset;
                    let d = step.dim;
                    flat_mat_vec(
                        &step.a[..d * d],
                        &prev_mf[off..off + d],
                        &mut m_pred_all[mp_off + off..mp_off + off + d],
                        d,
                    );
                }
                apply_block_congruence(
                    &leaves,
                    &steps,
                    prev_pf,
                    &mut tmp_m2,
                    &mut p_pred_all[pp_off..pp_off + m2],
                    m,
                );
                for (leaf, step) in leaves.iter().zip(steps.iter()) {
                    let off = leaf.state_offset;
                    let d = step.dim;
                    for r in 0..d {
                        for c in 0..d {
                            p_pred_all[pp_off + (off + r) * m + (off + c)] += step.q[r * d + c];
                        }
                    }
                }
                symmetrize_flat(&mut p_pred_all[pp_off..pp_off + m2], m);
            }

            let mp = &m_pred_all[mp_off..mp_off + m];
            let pp = &p_pred_all[pp_off..pp_off + m2];
            let mf = &mut m_filt_all[mp_off..mp_off + m];
            let pf = &mut p_filt_all[pp_off..pp_off + m2];

            match timeline[s] {
                TimelineSlot::Obs { y0, .. } => {
                    let mut hm = 0.0_f64;
                    for &hi in &h_idx {
                        hm += mp[hi];
                    }
                    let v_k = y0 - hm;
                    for (i, slot) in ph_buf.iter_mut().enumerate().take(m) {
                        let mut sum = 0.0_f64;
                        let row = i * m;
                        for &hi in &h_idx {
                            sum += pp[row + hi];
                        }
                        *slot = sum;
                    }
                    let mut s_k = self.noise_variance;
                    for &hi in &h_idx {
                        s_k += ph_buf[hi];
                    }
                    if !s_k.is_finite() || s_k <= 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "QuasiseparableGp1dFit::predict: non-positive S_k={s_k}"
                        )));
                    }
                    let inv_s = 1.0 / s_k;
                    for i in 0..m {
                        k_gain[i] = ph_buf[i] * inv_s;
                        mf[i] = mp[i] + k_gain[i] * v_k;
                    }
                    apply_joseph_congruence(pp, &k_gain, &h_idx, pf, &mut ph_buf, m);
                    for i in 0..m {
                        let rki = self.noise_variance * k_gain[i];
                        for j in 0..=i {
                            let add = rki * k_gain[j];
                            pf[i * m + j] += add;
                            if i != j {
                                pf[j * m + i] += add;
                            }
                        }
                    }
                    symmetrize_flat(pf, m);
                }
                TimelineSlot::Query { .. } => {
                    mf.copy_from_slice(mp);
                    pf.copy_from_slice(pp);
                }
            }
        }

        // Backward RTS smoother pass.
        let mut mean = vec![0.0_f64; n_star];
        let mut variance = vec![0.0_f64; n_star];
        let mut std_dev = vec![0.0_f64; n_star];

        let mut m_smooth = m_filt_all[(n_tot - 1) * m..n_tot * m].to_vec();
        let mut p_smooth = p_filt_all[(n_tot - 1) * m2..n_tot * m2].to_vec();

        if let TimelineSlot::Query { orig_idx, .. } = timeline[n_tot - 1] {
            let (mu, var) = self.readout_state(&m_smooth, &p_smooth, &h_idx, m);
            mean[orig_idx] = mu;
            variance[orig_idx] = var;
            std_dev[orig_idx] = (var + self.noise_variance).sqrt();
        }

        let mut ap_filt = vec![0.0_f64; m2];
        let mut g_mat = vec![0.0_f64; m2];
        let mut dm_diff = vec![0.0_f64; m];
        let mut dp_diff = vec![0.0_f64; m2];
        let mut g_dp = vec![0.0_f64; m2];
        let mut m_next = vec![0.0_f64; m];
        let mut p_next = vec![0.0_f64; m2];

        for s in (0..(n_tot - 1)).rev() {
            let dt_next = dt_all[s + 1];
            if dt_next < 1e-12 {
                // Tiny/zero step: state at s equals state at s+1 identically,
                // avoiding singular P_{s+1|s}.
            } else {
                steps.clear();
                for leaf in &leaves {
                    steps.push(compute_leaf_step(*leaf, dt_next, false));
                }
                let mf_s = &m_filt_all[s * m..(s + 1) * m];
                let pf_s = &p_filt_all[s * m2..(s + 1) * m2];
                let mp_next = &m_pred_all[(s + 1) * m..(s + 2) * m];
                let pp_next = &p_pred_all[(s + 1) * m2..(s + 2) * m2];

                // ap_filt = A_{s+1} P_{s|s}
                for (leaf, step) in leaves.iter().zip(steps.iter()) {
                    let off = leaf.state_offset;
                    let d = step.dim;
                    for r in 0..d {
                        for c in 0..m {
                            let mut sum = 0.0_f64;
                            for k in 0..d {
                                sum += step.a[r * d + k] * pf_s[(off + k) * m + c];
                            }
                            ap_filt[(off + r) * m + c] = sum;
                        }
                    }
                }
                // Solve P_{s+1|s} X = A_{s+1} P_{s|s} -> G_s = X^T.
                solve_small_rts_gain(pp_next, &ap_filt, &mut g_mat, m)?;

                for i in 0..m {
                    dm_diff[i] = m_smooth[i] - mp_next[i];
                }
                for i in 0..m {
                    let mut corr = 0.0_f64;
                    let row = i * m;
                    for j in 0..m {
                        corr += g_mat[row + j] * dm_diff[j];
                    }
                    m_next[i] = mf_s[i] + corr;
                }
                for i in 0..m2 {
                    dp_diff[i] = p_smooth[i] - pp_next[i];
                }
                // g_dp = G_s * (P_{s+1|M} - P_{s+1|s})
                for i in 0..m {
                    for j in 0..m {
                        let mut sum = 0.0_f64;
                        for k in 0..m {
                            sum += g_mat[i * m + k] * dp_diff[k * m + j];
                        }
                        g_dp[i * m + j] = sum;
                    }
                }
                // P_{s|M} = sym(P_{s|s} + g_dp * G_s^T)
                for i in 0..m {
                    for j in 0..=i {
                        let mut corr = 0.0_f64;
                        for k in 0..m {
                            corr += g_dp[i * m + k] * g_mat[j * m + k];
                        }
                        let val = pf_s[i * m + j] + corr;
                        p_next[i * m + j] = val;
                        p_next[j * m + i] = val;
                    }
                }
                symmetrize_flat(&mut p_next, m);
                m_smooth.copy_from_slice(&m_next);
                p_smooth.copy_from_slice(&p_next);
            }

            if let TimelineSlot::Query { orig_idx, .. } = timeline[s] {
                let (mu, var) = self.readout_state(&m_smooth, &p_smooth, &h_idx, m);
                mean[orig_idx] = mu;
                variance[orig_idx] = var;
                std_dev[orig_idx] = (var + self.noise_variance).sqrt();
            }
        }

        Ok(GpPrediction {
            mean,
            variance,
            std_dev,
        })
    }

    #[inline]
    fn readout_state(&self, m_vec: &[f64], p_mat: &[f64], h_idx: &[usize], m: usize) -> (f64, f64) {
        let mut hm = 0.0_f64;
        for &hi in h_idx {
            hm += m_vec[hi];
        }
        let mut hph = 0.0_f64;
        for &hi in h_idx {
            for &hj in h_idx {
                hph += p_mat[hi * m + hj];
            }
        }
        (self.mean_y + hm, hph.max(0.0))
    }

    /// Convenience prediction wrapper accepting a 1-column matrix `x_star` ($N_* \times 1$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x_star.ncols() != 1`.
    pub fn predict_mat(&self, x_star: MatRef<'_, f64>) -> SoResult<GpPrediction> {
        validate_finite_mat("x_star", x_star)?;
        if x_star.ncols() != 1 {
            return Err(SoError::DimensionMismatch {
                context: "QuasiseparableGp1dFit::predict_mat requires 1 column".to_owned(),
                expected: 1,
                actual: x_star.ncols(),
            });
        }
        let t_star: Vec<f64> = (0..x_star.nrows()).map(|i| x_star[(i, 0)]).collect();
        self.predict(&t_star)
    }

    /// Build a formatted [`SummaryTable`] describing the fitted 1D Markov GP.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut tbl = SummaryTable::new("Quasiseparable 1D Markov GP Results");
        tbl.metadata
            .push(("Observations".to_owned(), self.n_train.to_string()));
        tbl.metadata.push((
            "State Dimension".to_owned(),
            self.kernel.state_dim().to_string(),
        ));
        tbl.metadata.push((
            "Log Marginal Likelihood".to_owned(),
            format!("{:.6}", self.log_marginal_likelihood),
        ));
        tbl.metadata
            .push(("Converged".to_owned(), self.converged.to_string()));
        tbl.metadata
            .push(("Iterations".to_owned(), self.n_iter.to_string()));

        let names = self.kernel.param_names();
        if let Ok(log_p) = self.kernel.pack_log_params() {
            for (name, lp) in names.into_iter().zip(log_p) {
                tbl.rows.push(make_param_summary_row(name, lp.exp()));
            }
        }
        tbl.rows.push(make_param_summary_row(
            "noise_variance".to_owned(),
            self.noise_variance,
        ));
        tbl
    }
}

impl Predictable<[f64]> for QuasiseparableGp1dFit {
    type Output = GpPrediction;

    fn predict(&self, input: &[f64]) -> SoResult<Self::Output> {
        Self::predict(self, input)
    }
}

impl Predictable<MatRef<'_, f64>> for QuasiseparableGp1dFit {
    type Output = GpPrediction;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        Self::predict_mat(self, *input)
    }
}

// =============================================================================
// 5. Inducing-Point Sparse GP (`SparseGp` — VFE / DTC / FITC, O(N M^2))
// =============================================================================

/// Sparse inducing-point GP approximation method for [`SparseGp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SparseGpMethod {
    /// Titsias (2009) Variational Free Energy (ELBO lower bound on exact LML).
    Vfe,
    /// Seeger–Williams–Lawrence (2003) Deterministic Training Conditional.
    Dtc,
    /// Snelson–Ghahramani (2006) Fully Independent Training Conditional.
    Fitc,
}

/// Configuration for $O(N M^2)$ inducing-point [`SparseGp`].
#[derive(Debug, Clone)]
pub struct SparseGpConfig {
    /// Composable covariance kernel.
    pub kernel: GpKernel,
    /// Approximation objective (`Vfe`, `Dtc`, or `Fitc`).
    pub method: SparseGpMethod,
    /// Number of inducing points $M$ to subsample when `inducing_points` is `None`.
    pub n_inducing: usize,
    /// Optional explicit initial (or fixed) inducing locations $Z \in \mathbb{R}^{M \times d}$.
    pub inducing_points: Option<Mat<f64>>,
    /// Initial (or fixed) Gaussian observation noise variance $\sigma_n^2 > 0$.
    pub noise_variance: f64,
    /// Whether to optimize kernel hyperparameters via exact-gradient L-BFGS-B.
    pub optimize_hyperparams: bool,
    /// Whether to optimize observation noise variance $\sigma_n^2$ jointly.
    pub optimize_noise: bool,
    /// Whether to optimize inducing locations $Z \in \mathbb{R}^{M \times d}$ jointly.
    pub optimize_inducing: bool,
    /// Whether to subtract the empirical sample mean $\bar{y}$ before fitting.
    pub fit_mean: bool,
    /// Relative jitter factor added to $K_{uu}$ as $\epsilon_u = \text{jitter} \cdot \max(\text{mean\_diag}(K_{uu}), 1.0)$.
    pub jitter: f64,
    /// Box bounds `(low, high)` applied to unconstrained log-hyperparameters and $\ln \sigma_n^2$.
    pub log_param_bounds: (f64, f64),
    /// Maximum L-BFGS-B iterations.
    pub max_iter: usize,
    /// Infinity-norm projected gradient convergence tolerance.
    pub grad_tol: f64,
    /// Deterministic RNG seed for subsampling initial inducing points when `inducing_points` is `None`.
    pub seed: u64,
}

impl Default for SparseGpConfig {
    fn default() -> Self {
        Self {
            kernel: GpKernel::matern52(1.0).scale(1.0),
            method: SparseGpMethod::Vfe,
            n_inducing: 64,
            inducing_points: None,
            noise_variance: 1e-2,
            optimize_hyperparams: true,
            optimize_noise: true,
            optimize_inducing: false,
            fit_mean: false,
            jitter: 1e-6,
            log_param_bounds: (-12.0, 12.0),
            max_iter: 200,
            grad_tol: 1e-6,
            seed: 42,
        }
    }
}

impl SparseGpConfig {
    /// Start a fluent [`SparseGpConfigBuilder`] for `kernel` and `method`.
    #[must_use]
    pub fn builder(kernel: GpKernel, method: SparseGpMethod) -> SparseGpConfigBuilder {
        SparseGpConfigBuilder {
            config: Self {
                kernel,
                method,
                ..Self::default()
            },
        }
    }

    /// Validate all configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if any field is out of domain or incompatible with `input_dim`.
    pub fn validate(&self, input_dim: Option<usize>) -> SoResult<()> {
        self.kernel.validate(input_dim)?;
        validate_positive("noise_variance", self.noise_variance)?;
        validate_positive("jitter", self.jitter)?;
        validate_log_bounds(self.log_param_bounds)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SparseGpConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_non_negative("grad_tol", self.grad_tol)?;
        if let Some(ref z) = self.inducing_points {
            validate_finite_mat("inducing_points", z.as_ref())?;
            if z.nrows() == 0 || z.ncols() == 0 {
                return Err(SoError::InvalidInput(
                    "SparseGpConfig::inducing_points must be non-empty".to_owned(),
                ));
            }
            if let Some(d) = input_dim
                && z.ncols() != d
            {
                return Err(SoError::DimensionMismatch {
                    context: "SparseGpConfig::inducing_points cols vs input_dim".to_owned(),
                    expected: d,
                    actual: z.ncols(),
                });
            }
        } else if self.n_inducing == 0 {
            return Err(SoError::InvalidInput(
                "SparseGpConfig::n_inducing must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`SparseGpConfig`].
#[derive(Debug, Clone)]
pub struct SparseGpConfigBuilder {
    config: SparseGpConfig,
}

impl SparseGpConfigBuilder {
    /// Set number of subsampled inducing points $M$.
    #[must_use]
    pub const fn with_n_inducing(mut self, n_inducing: usize) -> Self {
        self.config.n_inducing = n_inducing;
        self
    }

    /// Supply explicit initial or fixed inducing locations $Z \in \mathbb{R}^{M \times d}$.
    #[must_use]
    pub fn with_inducing_points(mut self, inducing_points: Mat<f64>) -> Self {
        self.config.inducing_points = Some(inducing_points);
        self
    }

    /// Set initial or fixed observation noise variance $\sigma_n^2 > 0$.
    #[must_use]
    pub const fn with_noise_variance(mut self, noise_variance: f64) -> Self {
        self.config.noise_variance = noise_variance;
        self
    }

    /// Enable or disable kernel hyperparameter optimization.
    #[must_use]
    pub const fn with_optimize_hyperparams(mut self, optimize: bool) -> Self {
        self.config.optimize_hyperparams = optimize;
        self
    }

    /// Enable or disable noise variance optimization.
    #[must_use]
    pub const fn with_optimize_noise(mut self, optimize: bool) -> Self {
        self.config.optimize_noise = optimize;
        self
    }

    /// Enable or disable joint optimization of inducing locations $Z$.
    #[must_use]
    pub const fn with_optimize_inducing(mut self, optimize: bool) -> Self {
        self.config.optimize_inducing = optimize;
        self
    }

    /// Enable or disable empirical response centering.
    #[must_use]
    pub const fn with_fit_mean(mut self, fit_mean: bool) -> Self {
        self.config.fit_mean = fit_mean;
        self
    }

    /// Set relative jitter factor for $K_{uu}$.
    #[must_use]
    pub const fn with_jitter(mut self, jitter: f64) -> Self {
        self.config.jitter = jitter;
        self
    }

    /// Set log-parameter box bounds `(low, high)` for L-BFGS-B.
    #[must_use]
    pub const fn with_log_param_bounds(mut self, low: f64, high: f64) -> Self {
        self.config.log_param_bounds = (low, high);
        self
    }

    /// Set maximum L-BFGS-B iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.config.max_iter = max_iter;
        self
    }

    /// Set L-BFGS-B projected gradient tolerance.
    #[must_use]
    pub const fn with_grad_tol(mut self, grad_tol: f64) -> Self {
        self.config.grad_tol = grad_tol;
        self
    }

    /// Set deterministic RNG seed for inducing-point subsampling.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for SparseGpConfigBuilder {
    type Config = SparseGpConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate(None)?;
        Ok(self.config)
    }
}

/// Exact analytic gradient bundle returned by [`SparseGp::objective_and_grad`].
#[derive(Debug, Clone)]
pub struct SparseGpObjectiveGrad {
    /// Objective value (ELBO for `Vfe`, approximate LML for `Dtc`/`Fitc`).
    pub objective: f64,
    /// Analytic gradient with respect to unconstrained kernel log-parameters.
    pub grad_log_kernel: Vec<f64>,
    /// Analytic gradient with respect to $\ln \sigma_n^2$.
    pub grad_log_noise: f64,
    /// Analytic gradient $\partial \mathcal{L} / \partial Z \in \mathbb{R}^{M \times d}$.
    pub grad_inducing: Mat<f64>,
}

/// Inducing-point $O(N M^2)$ Sparse Gaussian Process estimator supporting
/// `Vfe`, `Dtc`, and `Fitc`.
#[derive(Debug, Clone, Copy)]
pub struct SparseGp;

impl SparseGp {
    /// Start a fluent [`SparseGpConfigBuilder`] for `kernel` and `method`.
    #[must_use]
    pub fn builder(kernel: GpKernel, method: SparseGpMethod) -> SparseGpConfigBuilder {
        SparseGpConfig::builder(kernel, method)
    }

    /// Evaluate the sparse GP objective (`Vfe` ELBO or `Dtc`/`Fitc` marginal
    /// log-likelihood) together with exact analytic gradients with respect to
    /// kernel log-parameters, $\ln \sigma_n^2$, and inducing locations $Z$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, dimension mismatch, or Cholesky failure.
    pub fn objective_and_grad(
        x: MatRef<'_, f64>,
        z: MatRef<'_, f64>,
        y: &[f64],
        kernel: &GpKernel,
        noise_variance: f64,
        method: SparseGpMethod,
        jitter: f64,
    ) -> SoResult<SparseGpObjectiveGrad> {
        let (n, d) = validate_xy_matrix(x, y, "SparseGp::objective_and_grad")?;
        validate_finite_mat("z", z)?;
        let m = z.nrows();
        if m == 0 {
            return Err(SoError::InvalidInput(
                "SparseGp::objective_and_grad requires at least one inducing point".to_owned(),
            ));
        }
        if z.ncols() != d {
            return Err(SoError::DimensionMismatch {
                context: "SparseGp::objective_and_grad z cols vs x cols".to_owned(),
                expected: d,
                actual: z.ncols(),
            });
        }
        kernel.validate(Some(d))?;
        validate_positive("noise_variance", noise_variance)?;
        validate_positive("jitter", jitter)?;

        let x_rm = mat_to_row_major(x);
        let z_rm = mat_to_row_major(z);
        let (obj, g_k, g_n, g_z_rm) = Self::eval_obj_and_grad_rm(
            &x_rm,
            n,
            &z_rm,
            m,
            d,
            y,
            kernel,
            noise_variance,
            method,
            jitter,
            true,
            true,
            true,
        )?;
        let grad_inducing = Mat::from_fn(m, d, |a, r| g_z_rm[a * d + r]);
        Ok(SparseGpObjectiveGrad {
            objective: obj,
            grad_log_kernel: g_k,
            grad_log_noise: g_n,
            grad_inducing,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal row-major sparse GP adjoint evaluator shares preconverted buffers"
    )]
    fn eval_obj_and_grad_rm(
        x_rm: &[f64],
        n: usize,
        z_rm: &[f64],
        m: usize,
        d: usize,
        y0: &[f64],
        kernel: &GpKernel,
        noise_variance: f64,
        method: SparseGpMethod,
        jitter: f64,
        need_k_grad: bool,
        need_n_grad: bool,
        need_z_grad: bool,
    ) -> SoResult<(f64, Vec<f64>, f64, Vec<f64>)> {
        // 1. Factor K_uu + eps_u * I_M = L_u L_u^T.
        let mut k_uu = kernel.gram_from_row_major(z_rm, m, d);
        let mut sum_diag = 0.0_f64;
        for a in 0..m {
            sum_diag += k_uu[(a, a)];
        }
        let mean_diag = sum_diag / (m as f64);
        let scale_active = mean_diag > 1.0;
        let eps_u = jitter * mean_diag.max(1.0);
        for a in 0..m {
            k_uu[(a, a)] += eps_u;
        }
        let chol_u =
            EquilibratedCholesky::factor_with_policy(k_uu.as_ref(), CholeskyJitterPolicy::Strict)?;

        // 2. Compute K_uf (M x N), k_ff (N), and V = L_u^{-1} K_uf (M x N).
        let k_uf = if should_parallelize(m * n, 32_768) {
            let rows: Vec<Vec<f64>> = (0..m)
                .into_par_iter()
                .map(|a| {
                    let za = &z_rm[a * d..(a + 1) * d];
                    let mut row = Vec::with_capacity(n);
                    for i in 0..n {
                        let xi = &x_rm[i * d..(i + 1) * d];
                        row.push(kernel.eval_pair_unchecked(za, xi, false));
                    }
                    row
                })
                .collect();
            Mat::from_fn(m, n, |a, i| rows[a][i])
        } else {
            kernel.cross_gram_from_row_major(z_rm, m, x_rm, n, d)
        };
        let k_ff = kernel.diag_from_row_major(x_rm, n, d);
        let v = chol_u.solve_lower_mat(k_uf.as_ref())?;

        // 3. Diagonal correction g_i = max(0, k_ff[i] - ||V_{:,i}||^2) and d_i floor >= 1e-12.
        let mut raw_g = Vec::with_capacity(n);
        let mut raw_d = Vec::with_capacity(n);
        let mut inv_d = Vec::with_capacity(n);
        let mut inv_sqrt_d = Vec::with_capacity(n);
        let mut sum_ln_d = 0.0_f64;
        let mut sum_g = 0.0_f64;
        for i in 0..n {
            let mut q_i = 0.0_f64;
            for a in 0..m {
                let vai = v[(a, i)];
                q_i += vai * vai;
            }
            let rg = k_ff[i] - q_i;
            let g_i = rg.max(0.0);
            let rd = match method {
                SparseGpMethod::Vfe | SparseGpMethod::Dtc => noise_variance,
                SparseGpMethod::Fitc => g_i + noise_variance,
            };
            let d_i = rd.max(1e-12);
            let id = 1.0 / d_i;
            raw_g.push(rg);
            raw_d.push(rd);
            inv_d.push(id);
            inv_sqrt_d.push(id.sqrt());
            sum_ln_d += d_i.ln();
            sum_g += g_i;
        }

        // 4. Form A = V D^{-1/2} (M x N) and B = I_M + A A^T = L_B L_B^T.
        let a_mat = Mat::from_fn(m, n, |a, i| v[(a, i)] * inv_sqrt_d[i]);
        let mut b_mat = gram_xtx(a_mat.as_ref().transpose())?;
        for a in 0..m {
            b_mat[(a, a)] += 1.0;
        }
        let chol_b =
            EquilibratedCholesky::factor_with_policy(b_mat.as_ref(), CholeskyJitterPolicy::Strict)?;

        // 5. Solve c = L_B^{-1} (A y_tilde) and evaluate objective.
        let y_tilde: Vec<f64> = (0..n).map(|i| y0[i] * inv_sqrt_d[i]).collect();
        let mut c_vec = mat_vec_mul(a_mat.as_ref(), &y_tilde)?;
        chol_b.solve_lower_in_place(&mut c_vec)?;
        let y_tilde_sq = dot(&y_tilde, &y_tilde)?;
        let c_sq = dot(&c_vec, &c_vec)?;
        let l_base = -0.5
            * ((n as f64) * (2.0 * PI).ln() + sum_ln_d + chol_b.log_det() + (y_tilde_sq - c_sq));
        let obj = match method {
            SparseGpMethod::Vfe => l_base - (0.5 / noise_variance) * sum_g,
            SparseGpMethod::Dtc | SparseGpMethod::Fitc => l_base,
        };
        if !obj.is_finite() {
            return Err(SoError::NumericalInstability(
                "SparseGp: non-finite objective value".to_owned(),
            ));
        }

        if !need_k_grad && !need_n_grad && !need_z_grad {
            return Ok((obj, Vec::new(), 0.0, Vec::new()));
        }

        // 6. Adjoint scalars: u = L_B^{-T} c, e = D^{-1}(y0 - V^T u), U = L_B^{-1} V.
        let mut u_vec = c_vec;
        chol_b.solve_upper_t_in_place(&mut u_vec)?;
        let vt_u = mat_vec_mul(v.as_ref().transpose(), &u_vec)?;
        let e_vec: Vec<f64> = (0..n).map(|i| inv_d[i] * (y0[i] - vt_u[i])).collect();
        let u_mat = chol_b.solve_lower_mat(v.as_ref())?;

        let mut gamma = vec![0.0_f64; n];
        let mut grad_log_noise = 0.0_f64;
        for i in 0..n {
            let mut u_sq = 0.0_f64;
            for a in 0..m {
                let uai = u_mat[(a, i)];
                u_sq += uai * uai;
            }
            let id = inv_d[i];
            let s_i = id - id * id * u_sq;
            let dl_dd = 0.5 * (e_vec[i] * e_vec[i] - s_i);
            if raw_d[i] > 1e-12 {
                grad_log_noise += noise_variance * dl_dd;
            }
            gamma[i] = match method {
                SparseGpMethod::Dtc => 0.0,
                SparseGpMethod::Vfe => {
                    if raw_g[i] > 0.0 {
                        -0.5 / noise_variance
                    } else {
                        0.0
                    }
                }
                SparseGpMethod::Fitc => {
                    if raw_g[i] > 0.0 && raw_d[i] > 1e-12 {
                        dl_dd
                    } else {
                        0.0
                    }
                }
            };
        }
        if method == SparseGpMethod::Vfe {
            grad_log_noise += (0.5 / noise_variance) * sum_g;
        }

        if !need_k_grad && !need_z_grad {
            return Ok((obj, Vec::new(), grad_log_noise, Vec::new()));
        }

        // 7. Adjoint matrices: bar_V, bar_K_uf, bar_K_uu.
        let v_e = mat_vec_mul(v.as_ref(), &e_vec)?;
        let u_inv_d = Mat::from_fn(m, n, |a, i| u_mat[(a, i)] * inv_d[i]);
        let binv_v_invd = chol_b.solve_upper_t_mat(u_inv_d.as_ref())?;
        let bar_v = Mat::from_fn(m, n, |a, i| {
            v_e[a] * e_vec[i] - binv_v_invd[(a, i)] - 2.0 * v[(a, i)] * gamma[i]
        });
        let bar_k_uf = chol_u.solve_upper_t_mat(bar_v.as_ref())?;
        let w_u = chol_u.solve_upper_t_mat(v.as_ref())?;
        let prod = mat_mul_t(bar_k_uf.as_ref(), w_u.as_ref())?;
        let mut bar_k_uu = Mat::from_fn(m, m, |a, b| -0.25 * (prod[(a, b)] + prod[(b, a)]));

        // Exact chain rule for adaptive jitter eps_u = jitter * mean_diag(K_uu) when mean_diag > 1.
        if scale_active {
            let mut tr_bar_kuu = 0.0_f64;
            for a in 0..m {
                tr_bar_kuu += bar_k_uu[(a, a)];
            }
            let jit_corr = (jitter / (m as f64)) * tr_bar_kuu;
            for a in 0..m {
                bar_k_uu[(a, a)] += jit_corr;
            }
        }

        // 8. Accumulate kernel log-parameter gradients.
        let n_k = kernel.n_params();
        let grad_k = if need_k_grad {
            let mut g_k = vec![0.0_f64; n_k];
            let mut dk = vec![0.0_f64; n_k];
            // tr(bar_K_uu^T dK_uu)
            for a in 0..m {
                let za = &z_rm[a * d..(a + 1) * d];
                let w_aa = bar_k_uu[(a, a)];
                let _ = kernel.eval_pair_and_grad_unchecked(za, za, true, &mut dk);
                for p in 0..n_k {
                    g_k[p] += w_aa * dk[p];
                }
                for b in 0..a {
                    let zb = &z_rm[b * d..(b + 1) * d];
                    let w_ab = 2.0 * bar_k_uu[(a, b)];
                    let _ = kernel.eval_pair_and_grad_unchecked(za, zb, false, &mut dk);
                    for p in 0..n_k {
                        g_k[p] += w_ab * dk[p];
                    }
                }
            }
            // tr(bar_K_uf^T dK_uf)
            if should_parallelize(m * n, 32_768) {
                let row_grads: Vec<Vec<f64>> = (0..m)
                    .into_par_iter()
                    .map(|a| {
                        let za = &z_rm[a * d..(a + 1) * d];
                        let mut loc_g = vec![0.0_f64; n_k];
                        let mut loc_dk = vec![0.0_f64; n_k];
                        for i in 0..n {
                            let xi = &x_rm[i * d..(i + 1) * d];
                            let w_ai = bar_k_uf[(a, i)];
                            let _ = kernel.eval_pair_and_grad_unchecked(za, xi, false, &mut loc_dk);
                            for p in 0..n_k {
                                loc_g[p] += w_ai * loc_dk[p];
                            }
                        }
                        loc_g
                    })
                    .collect();
                for rg in row_grads {
                    for p in 0..n_k {
                        g_k[p] += rg[p];
                    }
                }
            } else {
                for a in 0..m {
                    let za = &z_rm[a * d..(a + 1) * d];
                    for i in 0..n {
                        let xi = &x_rm[i * d..(i + 1) * d];
                        let w_ai = bar_k_uf[(a, i)];
                        let _ = kernel.eval_pair_and_grad_unchecked(za, xi, false, &mut dk);
                        for p in 0..n_k {
                            g_k[p] += w_ai * dk[p];
                        }
                    }
                }
            }
            // bar_k_ff^T dk_ff (nonzero for Vfe and Fitc)
            if method != SparseGpMethod::Dtc {
                for i in 0..n {
                    let gi = gamma[i];
                    if gi != 0.0 {
                        let xi = &x_rm[i * d..(i + 1) * d];
                        let _ = kernel.eval_pair_and_grad_unchecked(xi, xi, true, &mut dk);
                        for p in 0..n_k {
                            g_k[p] += gi * dk[p];
                        }
                    }
                }
            }
            g_k
        } else {
            Vec::new()
        };

        // 9. Accumulate inducing-point spatial gradients dL/dZ_{a,r}.
        let grad_z_rm = if need_z_grad {
            let compute_row = |a: usize| -> Vec<f64> {
                let za = &z_rm[a * d..(a + 1) * d];
                let mut gz = vec![0.0_f64; d];
                let mut dk_z = vec![0.0_f64; d];
                // Diagonal term: bar_K_uu[a, a] * d_{z_a} k(z_a, z_a)
                let w_aa = bar_k_uu[(a, a)];
                let _ = kernel.eval_diag_spatial_grad_unchecked(za, &mut dk_z);
                for r in 0..d {
                    gz[r] += w_aa * dk_z[r];
                }
                // Off-diagonal inducing pairs: 2 * sum_{l != a} bar_K_uu[a, l] * d^{(1)}_{z_a} k(z_a, z_l)
                for l in 0..m {
                    if l == a {
                        continue;
                    }
                    let zl = &z_rm[l * d..(l + 1) * d];
                    let w_al = 2.0 * bar_k_uu[(a, l)];
                    let _ = kernel.eval_spatial_grad_first_unchecked(za, zl, false, &mut dk_z);
                    for r in 0..d {
                        gz[r] += w_al * dk_z[r];
                    }
                }
                // Cross pairs: sum_{i=0..n} bar_K_uf[a, i] * d^{(1)}_{z_a} k(z_a, x_i)
                for i in 0..n {
                    let xi = &x_rm[i * d..(i + 1) * d];
                    let w_ai = bar_k_uf[(a, i)];
                    let _ = kernel.eval_spatial_grad_first_unchecked(za, xi, false, &mut dk_z);
                    for r in 0..d {
                        gz[r] += w_ai * dk_z[r];
                    }
                }
                gz
            };

            let mut out = vec![0.0_f64; m * d];
            if should_parallelize(m * n, 32_768) {
                let rows: Vec<Vec<f64>> = (0..m).into_par_iter().map(compute_row).collect();
                for (a, row) in rows.into_iter().enumerate() {
                    out[a * d..(a + 1) * d].copy_from_slice(&row);
                }
            } else {
                for a in 0..m {
                    let row = compute_row(a);
                    out[a * d..(a + 1) * d].copy_from_slice(&row);
                }
            }
            out
        } else {
            Vec::new()
        };

        Ok((obj, grad_k, grad_log_noise, grad_z_rm))
    }

    /// Fit an $O(N M^2)$ inducing-point Sparse GP (`Vfe`, `Dtc`, or `Fitc`) on
    /// design matrix `x` ($N \times d$) and response vector `y` ($N$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, dimension mismatch, or factorization failure.
    pub fn fit(x: MatRef<'_, f64>, y: &[f64], config: &SparseGpConfig) -> SoResult<SparseGpFit> {
        let (n, d) = validate_xy_matrix(x, y, "SparseGp::fit")?;
        config.validate(Some(d))?;
        let x_rm = mat_to_row_major(x);
        let (mean_y, y0) = compute_mean_and_centered(y, config.fit_mean);

        // Initialize inducing locations Z (M x d).
        let (mut z_rm, m) = if let Some(ref z_init) = config.inducing_points {
            (mat_to_row_major(z_init.as_ref()), z_init.nrows())
        } else {
            let m_eff = config.n_inducing.min(n);
            let mut rng = SoRng::seed(config.seed);
            let mut indices = rng.sample_indices_without_replacement(n, m_eff)?;
            indices.sort_unstable();
            let mut buf = Vec::with_capacity(m_eff * d);
            for &idx in &indices {
                buf.extend_from_slice(&x_rm[idx * d..(idx + 1) * d]);
            }
            (buf, m_eff)
        };

        let mut opt_kernel = config.kernel.clone();
        let mut opt_noise = config.noise_variance;
        let mut n_iter = 0usize;
        let mut converged = true;

        let n_k = opt_kernel.n_params();
        let do_k = config.optimize_hyperparams && n_k > 0;
        let do_n = config.optimize_noise;
        let do_z = config.optimize_inducing;

        if do_k || do_n || do_z {
            let (lo, hi) = config.log_param_bounds;
            let mut x0 = Vec::new();
            let mut bound_pairs = Vec::new();
            if do_k {
                for v in opt_kernel.pack_log_params()? {
                    x0.push(v.clamp(lo, hi));
                    bound_pairs.push((Some(lo), Some(hi)));
                }
            }
            if do_n {
                x0.push(opt_noise.ln().clamp(lo, hi));
                bound_pairs.push((Some(lo), Some(hi)));
            }
            if do_z {
                for &zv in &z_rm {
                    x0.push(zv);
                    bound_pairs.push((None, None));
                }
            }
            let bounds = Bounds::new(bound_pairs)?;
            let obj = SparseGpObjective {
                x_rm: &x_rm,
                n,
                d,
                m,
                y0: &y0,
                template: &opt_kernel,
                fixed_noise: opt_noise,
                fixed_z_rm: &z_rm,
                method: config.method,
                jitter: config.jitter,
                opt_k: do_k,
                opt_n: do_n,
                opt_z: do_z,
                n_k,
            };
            let (best_x, iters, conv) =
                run_lbfgs_b_with_polish(&obj, &x0, &bounds, config.max_iter, config.grad_tol, 1)?;
            n_iter = iters;
            converged = conv;
            let mut offset = 0usize;
            if do_k {
                opt_kernel = opt_kernel.with_log_params(&best_x[..n_k])?;
                offset += n_k;
            }
            if do_n {
                opt_noise = best_x[offset].exp();
                offset += 1;
            }
            if do_z {
                z_rm.copy_from_slice(&best_x[offset..offset + m * d]);
            }
        }

        // Final factorization at optimal parameters for O(N_* M^2) posterior prediction.
        let mut k_uu = opt_kernel.gram_from_row_major(&z_rm, m, d);
        let mut sum_diag = 0.0_f64;
        for a in 0..m {
            sum_diag += k_uu[(a, a)];
        }
        let eps_u = config.jitter * (sum_diag / (m as f64)).max(1.0);
        for a in 0..m {
            k_uu[(a, a)] += eps_u;
        }
        let chol_u =
            EquilibratedCholesky::factor_with_policy(k_uu.as_ref(), CholeskyJitterPolicy::Strict)?;
        let k_uf = opt_kernel.cross_gram_from_row_major(&z_rm, m, &x_rm, n, d);
        let k_ff = opt_kernel.diag_from_row_major(&x_rm, n, d);
        let v = chol_u.solve_lower_mat(k_uf.as_ref())?;

        let mut inv_sqrt_d = Vec::with_capacity(n);
        let mut sum_ln_d = 0.0_f64;
        let mut sum_g = 0.0_f64;
        for i in 0..n {
            let mut q_i = 0.0_f64;
            for a in 0..m {
                let vai = v[(a, i)];
                q_i += vai * vai;
            }
            let g_i = (k_ff[i] - q_i).max(0.0);
            let d_i = match config.method {
                SparseGpMethod::Vfe | SparseGpMethod::Dtc => opt_noise,
                SparseGpMethod::Fitc => g_i + opt_noise,
            }
            .max(1e-12);
            inv_sqrt_d.push(1.0 / d_i.sqrt());
            sum_ln_d += d_i.ln();
            sum_g += g_i;
        }
        let a_mat = Mat::from_fn(m, n, |a, i| v[(a, i)] * inv_sqrt_d[i]);
        let mut b_mat = gram_xtx(a_mat.as_ref().transpose())?;
        for a in 0..m {
            b_mat[(a, a)] += 1.0;
        }
        let chol_b =
            EquilibratedCholesky::factor_with_policy(b_mat.as_ref(), CholeskyJitterPolicy::Strict)?;
        let y_tilde: Vec<f64> = (0..n).map(|i| y0[i] * inv_sqrt_d[i]).collect();
        let mut c_vec = mat_vec_mul(a_mat.as_ref(), &y_tilde)?;
        chol_b.solve_lower_in_place(&mut c_vec)?;
        let y_tilde_sq = dot(&y_tilde, &y_tilde)?;
        let c_sq = dot(&c_vec, &c_vec)?;
        let l_base = -0.5
            * ((n as f64) * (2.0 * PI).ln() + sum_ln_d + chol_b.log_det() + (y_tilde_sq - c_sq));
        let objective = match config.method {
            SparseGpMethod::Vfe => l_base - (0.5 / opt_noise) * sum_g,
            SparseGpMethod::Dtc | SparseGpMethod::Fitc => l_base,
        };
        let mut u_vec = c_vec;
        chol_b.solve_upper_t_in_place(&mut u_vec)?;

        let inducing_points = Mat::from_fn(m, d, |a, r| z_rm[a * d + r]);

        Ok(SparseGpFit {
            method: config.method,
            kernel: opt_kernel,
            noise_variance: opt_noise,
            jitter: config.jitter,
            mean_y,
            objective,
            n_train: n,
            n_inducing: m,
            n_features: d,
            n_iter,
            converged,
            inducing_points,
            z_rm,
            chol_u,
            chol_b,
            u_vec,
        })
    }
}

struct SparseGpObjective<'a> {
    x_rm: &'a [f64],
    n: usize,
    d: usize,
    m: usize,
    y0: &'a [f64],
    template: &'a GpKernel,
    fixed_noise: f64,
    fixed_z_rm: &'a [f64],
    method: SparseGpMethod,
    jitter: f64,
    opt_k: bool,
    opt_n: bool,
    opt_z: bool,
    n_k: usize,
}

impl SparseGpObjective<'_> {
    fn decode<'b>(&'b self, theta: &'b [f64]) -> SoResult<(GpKernel, f64, &'b [f64])> {
        let mut offset = 0usize;
        let kernel = if self.opt_k {
            offset += self.n_k;
            self.template.with_log_params(&theta[..self.n_k])?
        } else {
            self.template.clone()
        };
        let noise = if self.opt_n {
            let nv = theta[offset].exp();
            offset += 1;
            validate_positive("noise_variance", nv)?;
            nv
        } else {
            self.fixed_noise
        };
        let z_slice = if self.opt_z {
            &theta[offset..offset + self.m * self.d]
        } else {
            self.fixed_z_rm
        };
        Ok((kernel, noise, z_slice))
    }
}

impl ScalarObjective for SparseGpObjective<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        let (kernel, noise, z_rm) = self.decode(x)?;
        let (obj, _, _, _) = SparseGp::eval_obj_and_grad_rm(
            self.x_rm,
            self.n,
            z_rm,
            self.m,
            self.d,
            self.y0,
            &kernel,
            noise,
            self.method,
            self.jitter,
            false,
            false,
            false,
        )?;
        Ok(-obj)
    }
}

impl DiffObjective for SparseGpObjective<'_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let (kernel, noise, z_rm) = self.decode(x)?;
        let (obj, g_k, g_n, g_z) = SparseGp::eval_obj_and_grad_rm(
            self.x_rm,
            self.n,
            z_rm,
            self.m,
            self.d,
            self.y0,
            &kernel,
            noise,
            self.method,
            self.jitter,
            self.opt_k,
            self.opt_n,
            self.opt_z,
        )?;
        let mut offset = 0usize;
        if self.opt_k {
            for p in 0..self.n_k {
                grad[p] = -g_k[p];
            }
            offset += self.n_k;
        }
        if self.opt_n {
            grad[offset] = -g_n;
            offset += 1;
        }
        if self.opt_z {
            for i in 0..(self.m * self.d) {
                grad[offset + i] = -g_z[i];
            }
        }
        Ok(-obj)
    }
}

/// Fitted inducing-point Sparse GP returned by [`SparseGp::fit`].
pub struct SparseGpFit {
    /// Sparse GP approximation method (`Vfe`, `Dtc`, or `Fitc`).
    pub method: SparseGpMethod,
    /// Fitted (or fixed) covariance kernel.
    pub kernel: GpKernel,
    /// Fitted (or fixed) Gaussian observation noise variance $\sigma_n^2$.
    pub noise_variance: f64,
    /// Relative jitter factor used on $K_{uu}$.
    pub jitter: f64,
    /// Response centering offset (`0.0` when `fit_mean == false`).
    pub mean_y: f64,
    /// Terminal sparse GP objective (ELBO for `Vfe`, approximate LML for `Dtc`/`Fitc`).
    pub objective: f64,
    /// Number of training observations $N$.
    pub n_train: usize,
    /// Number of inducing points $M$.
    pub n_inducing: usize,
    /// Number of input features $d$.
    pub n_features: usize,
    /// Number of L-BFGS-B iterations completed.
    pub n_iter: usize,
    /// Whether L-BFGS-B converged.
    pub converged: bool,
    /// Fitted (or fixed) inducing locations $Z \in \mathbb{R}^{M \times d}$.
    pub inducing_points: Mat<f64>,
    z_rm: Vec<f64>,
    chol_u: EquilibratedCholesky,
    chol_b: EquilibratedCholesky,
    u_vec: Vec<f64>,
}

impl SparseGpFit {
    /// Predict posterior mean, latent variance, and observation standard deviation
    /// at query locations `x_star` ($N_* \times d$) in $O(N_* M^2)$ time.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty/non-finite inputs or feature dimension mismatch.
    pub fn predict(&self, x_star: MatRef<'_, f64>) -> SoResult<GpPrediction> {
        validate_finite_mat("x_star", x_star)?;
        let n_star = x_star.nrows();
        if n_star == 0 {
            return Err(SoError::InvalidInput(
                "SparseGpFit::predict requires at least one query row".to_owned(),
            ));
        }
        if x_star.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "SparseGpFit::predict feature dimension".to_owned(),
                expected: self.n_features,
                actual: x_star.ncols(),
            });
        }
        let xs_rm = mat_to_row_major(x_star);
        let k_us = self.kernel.cross_gram_from_row_major(
            &self.z_rm,
            self.n_inducing,
            &xs_rm,
            n_star,
            self.n_features,
        );
        let v_s = self.chol_u.solve_lower_mat(k_us.as_ref())?;
        let w_s = self.chol_b.solve_lower_mat(v_s.as_ref())?;

        let mut mean = mat_vec_mul(v_s.as_ref().transpose(), &self.u_vec)?;
        for mu in &mut mean {
            *mu += self.mean_y;
        }
        let k_ss_diag = self
            .kernel
            .diag_from_row_major(&xs_rm, n_star, self.n_features);
        let mut variance = Vec::with_capacity(n_star);
        let mut std_dev = Vec::with_capacity(n_star);
        for q in 0..n_star {
            let mut vs_sq = 0.0_f64;
            let mut ws_sq = 0.0_f64;
            for a in 0..self.n_inducing {
                let vaq = v_s[(a, q)];
                let waq = w_s[(a, q)];
                vs_sq += vaq * vaq;
                ws_sq += waq * waq;
            }
            let var_q = (k_ss_diag[q] - vs_sq + ws_sq).max(0.0);
            variance.push(var_q);
            std_dev.push((var_q + self.noise_variance).sqrt());
        }
        Ok(GpPrediction {
            mean,
            variance,
            std_dev,
        })
    }

    /// Predict posterior mean and full symmetric latent covariance $\Sigma_* \in \mathbb{R}^{N_* \times N_*}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty/non-finite inputs or feature dimension mismatch.
    pub fn predict_cov(&self, x_star: MatRef<'_, f64>) -> SoResult<(Vec<f64>, Mat<f64>)> {
        validate_finite_mat("x_star", x_star)?;
        let n_star = x_star.nrows();
        if n_star == 0 {
            return Err(SoError::InvalidInput(
                "SparseGpFit::predict_cov requires at least one query row".to_owned(),
            ));
        }
        if x_star.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "SparseGpFit::predict_cov feature dimension".to_owned(),
                expected: self.n_features,
                actual: x_star.ncols(),
            });
        }
        let xs_rm = mat_to_row_major(x_star);
        let k_us = self.kernel.cross_gram_from_row_major(
            &self.z_rm,
            self.n_inducing,
            &xs_rm,
            n_star,
            self.n_features,
        );
        let v_s = self.chol_u.solve_lower_mat(k_us.as_ref())?;
        let w_s = self.chol_b.solve_lower_mat(v_s.as_ref())?;
        let mut mean = mat_vec_mul(v_s.as_ref().transpose(), &self.u_vec)?;
        for mu in &mut mean {
            *mu += self.mean_y;
        }
        let vtv = gram_xtx(v_s.as_ref())?;
        let wtw = gram_xtx(w_s.as_ref())?;
        let mut cov = self
            .kernel
            .gram_from_row_major(&xs_rm, n_star, self.n_features);
        for i in 0..n_star {
            for j in 0..n_star {
                cov[(i, j)] = cov[(i, j)] - vtv[(i, j)] + wtw[(i, j)];
            }
            if cov[(i, i)] < 0.0 {
                cov[(i, i)] = 0.0;
            }
        }
        symmetrize(&mut cov)?;
        Ok((mean, cov))
    }

    /// Build a formatted [`SummaryTable`] describing the fitted Sparse GP.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let method_name = match self.method {
            SparseGpMethod::Vfe => "VFE (Titsias ELBO)",
            SparseGpMethod::Dtc => "DTC",
            SparseGpMethod::Fitc => "FITC",
        };
        let mut tbl = SummaryTable::new(format!("Sparse Gaussian Process ({method_name}) Results"));
        tbl.metadata
            .push(("Observations".to_owned(), self.n_train.to_string()));
        tbl.metadata
            .push(("Inducing Points".to_owned(), self.n_inducing.to_string()));
        tbl.metadata
            .push(("Features".to_owned(), self.n_features.to_string()));
        tbl.metadata
            .push(("Objective".to_owned(), format!("{:.6}", self.objective)));
        tbl.metadata
            .push(("Converged".to_owned(), self.converged.to_string()));
        tbl.metadata
            .push(("Iterations".to_owned(), self.n_iter.to_string()));

        let names = self.kernel.param_names();
        if let Ok(log_p) = self.kernel.pack_log_params() {
            for (name, lp) in names.into_iter().zip(log_p) {
                tbl.rows.push(make_param_summary_row(name, lp.exp()));
            }
        }
        tbl.rows.push(make_param_summary_row(
            "noise_variance".to_owned(),
            self.noise_variance,
        ));
        tbl
    }
}

impl Predictable<MatRef<'_, f64>> for SparseGpFit {
    type Output = GpPrediction;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        Self::predict(self, *input)
    }
}

impl std::ops::Add for GpKernel {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::Sum(Box::new(self), Box::new(rhs))
    }
}

impl std::ops::Mul for GpKernel {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::Product(Box::new(self), Box::new(rhs))
    }
}

impl std::ops::Add for MarkovKernel1d {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        MarkovKernel1d::add(self, rhs)
    }
}
