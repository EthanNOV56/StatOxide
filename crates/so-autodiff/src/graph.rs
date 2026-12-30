//! Compiled static reverse-mode automatic differentiation graph with dead-code
//! elimination, constant folding, zero-allocation hot evaluation workspace, fused
//! statistical/linear-algebra primitives, and exact Forward-over-Reverse HVP.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use so_core::{SoError, SoResult, validate_finite_slice};
use so_linalg::{
    Mat, MatRef, PrevalidatedMat, cholesky_packed_lower_in_place, dot_gradual, l2_norm,
    mat_to_row_major, packed_lower_len, symmetrize, trsv_packed_lower_in_place,
    trsv_packed_lower_t_in_place, validate_finite_mat,
};
use so_special::NeumaierSum;

use crate::dual::{Dual, log_ndtr_deriv, log_ndtr_deriv2, sech_sq};
use crate::ode::{
    OdeConfig, OdeEvalCache, OdeSpec, OdeSystem, ode_rk45_adjoint_from_cache, ode_rk45_into_cache,
    validate_t_obs,
};

/// Exact $\frac{1}{2} \ln(2\pi)$.
const HALF_LN_2PI: f64 = 0.9189385332046727;

/// Monotonic unique graph identifier generator for workspace compatibility checks.
static NEXT_GRAPH_ID: AtomicU64 = AtomicU64::new(1);

/// Lightweight `Copy` handle referencing a scalar node in a [`GraphBuilder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Var(pub(crate) usize);

impl Var {
    /// Return the underlying builder node index.
    #[inline]
    #[must_use]
    pub const fn id(self) -> usize {
        self.0
    }
}

/// Number of packed entries in the lower triangle (including diagonal) of a
/// `dim x dim` symmetric matrix: $d (d + 1) / 2$.
#[inline]
#[must_use]
pub const fn lower_tri_len(dim: usize) -> usize {
    dim * (dim + 1) / 2
}

/// Row-major packed lower-triangular index for entry `(row, col)` with `col <= row`:
/// $\text{row} (\text{row} + 1) / 2 + \text{col}$.
#[inline]
#[must_use]
pub const fn lower_tri_index(row: usize, col: usize) -> usize {
    row * (row + 1) / 2 + col
}

/// Welford's one-pass cancellation-free sample mean and sum of squared deviations
/// $S_{yy} = \sum_{i=1}^n (y_i - \bar{y})^2$.
fn welford_mean_and_sse(data: &[f64]) -> (f64, f64) {
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    for (idx, &y) in data.iter().enumerate() {
        let count = (idx + 1) as f64;
        let delta = y - mean;
        mean += delta / count;
        let delta2 = y - mean;
        m2 += delta * delta2;
    }
    (mean, m2)
}

/// Builder-stage DAG operation (uncompiled, may contain dead or constant-foldable nodes).
#[derive(Debug, Clone)]
enum BuilderOp {
    Param(usize),
    Const(f64),
    DataSlot(usize),
    // Unary scalar ops
    Neg(usize),
    Square(usize),
    Sqrt(usize),
    Exp(usize),
    Ln(usize),
    Ln1p(usize),
    PowConst(usize, f64),
    Sin(usize),
    Cos(usize),
    Tanh(usize),
    Abs(usize),
    Softplus(usize),
    Expit(usize),
    Logit(usize),
    Lgamma(usize),
    LogNdtr(usize),
    LogNormSf(usize),
    // Binary scalar ops
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Pow(usize, usize),
    // Fused vector, linear-algebra, and statistical primitives
    Sum(Vec<usize>),
    LogSumExp(Vec<usize>),
    Dot {
        lhs: Vec<usize>,
        rhs: Vec<usize>,
    },
    LinearCombination {
        vars: Vec<usize>,
        weights: Vec<f64>,
    },
    QuadFormInvChol {
        diff: Vec<usize>,
        chol_lower: Vec<f64>,
        dim: usize,
    },
    SymCholeskyLogDet {
        lower_entries: Vec<usize>,
        dim: usize,
    },
    SymCholeskyQuadForm {
        lower_entries: Vec<usize>,
        diff: Vec<usize>,
        dim: usize,
    },
    NormalLogpdfSum {
        mu: usize,
        sigma: usize,
        n: usize,
        y_mean: f64,
        s_yy: f64,
    },
    LinearNormalLogpdfSum {
        beta: Vec<usize>,
        sigma: usize,
        x_row_major: Vec<f64>,
        y: Vec<f64>,
        n_obs: usize,
        n_feat: usize,
    },
    LinearBernoulliLogitLogpmfSum {
        beta: Vec<usize>,
        x_row_major: Vec<f64>,
        y: Vec<f64>,
        n_obs: usize,
        n_feat: usize,
    },
    OdeRk45Solve {
        ode_idx: usize,
        y0: Vec<usize>,
        theta: Vec<usize>,
    },
    OdeRk45Extract {
        solve_node: usize,
        obs_idx: usize,
        state_idx: usize,
    },
}

impl BuilderOp {
    fn for_each_input(&self, mut f: impl FnMut(usize)) {
        match self {
            Self::Param(_) | Self::Const(_) | Self::DataSlot(_) => {}
            Self::Neg(a)
            | Self::Square(a)
            | Self::Sqrt(a)
            | Self::Exp(a)
            | Self::Ln(a)
            | Self::Ln1p(a)
            | Self::PowConst(a, _)
            | Self::Sin(a)
            | Self::Cos(a)
            | Self::Tanh(a)
            | Self::Abs(a)
            | Self::Softplus(a)
            | Self::Expit(a)
            | Self::Logit(a)
            | Self::Lgamma(a)
            | Self::LogNdtr(a)
            | Self::LogNormSf(a) => f(*a),
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Pow(a, b)
            | Self::NormalLogpdfSum {
                mu: a, sigma: b, ..
            } => {
                f(*a);
                f(*b);
            }
            Self::Sum(xs) | Self::LogSumExp(xs) => {
                for &x in xs {
                    f(x);
                }
            }
            Self::Dot { lhs, rhs } => {
                for &x in lhs {
                    f(x);
                }
                for &x in rhs {
                    f(x);
                }
            }
            Self::LinearCombination { vars, .. } => {
                for &x in vars {
                    f(x);
                }
            }
            Self::QuadFormInvChol { diff, .. } => {
                for &x in diff {
                    f(x);
                }
            }
            Self::SymCholeskyLogDet { lower_entries, .. } => {
                for &x in lower_entries {
                    f(x);
                }
            }
            Self::SymCholeskyQuadForm {
                lower_entries,
                diff,
                ..
            } => {
                for &x in lower_entries {
                    f(x);
                }
                for &x in diff {
                    f(x);
                }
            }
            Self::LinearNormalLogpdfSum { beta, sigma, .. } => {
                for &x in beta {
                    f(x);
                }
                f(*sigma);
            }
            Self::LinearBernoulliLogitLogpmfSum { beta, .. } => {
                for &x in beta {
                    f(x);
                }
            }
            Self::OdeRk45Solve { y0, theta, .. } => {
                for &x in y0 {
                    f(x);
                }
                for &x in theta {
                    f(x);
                }
            }
            Self::OdeRk45Extract { solve_node, .. } => {
                f(*solve_node);
            }
        }
    }
}

/// Compact `Copy` compiled tape node referencing contiguous `var_pool` and `f64_pool` arenas.
#[derive(Debug, Clone, Copy)]
pub(crate) enum CompiledOp {
    Param(usize),
    Const(f64),
    DataSlot(usize),
    Neg(usize),
    Square(usize),
    Sqrt(usize),
    Exp(usize),
    Ln(usize),
    Ln1p(usize),
    PowConst(usize, f64),
    Sin(usize),
    Cos(usize),
    Tanh(usize),
    Abs(usize),
    Softplus(usize),
    Expit(usize),
    Logit(usize),
    Lgamma(usize),
    LogNdtr(usize),
    LogNormSf(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Pow(usize, usize),
    Sum {
        var_start: usize,
        len: usize,
    },
    LogSumExp {
        var_start: usize,
        len: usize,
    },
    Dot {
        lhs_start: usize,
        rhs_start: usize,
        len: usize,
    },
    LinearCombination {
        var_start: usize,
        weight_start: usize,
        len: usize,
    },
    QuadFormInvChol {
        diff_start: usize,
        chol_start: usize,
        dim: usize,
    },
    SymCholeskyLogDet {
        lower_start: usize,
        dim: usize,
    },
    SymCholeskyQuadForm {
        lower_start: usize,
        diff_start: usize,
        dim: usize,
    },
    NormalLogpdfSum {
        mu: usize,
        sigma: usize,
        n: usize,
        y_mean: f64,
        s_yy: f64,
    },
    LinearNormalLogpdfSum {
        beta_start: usize,
        sigma: usize,
        x_mat_idx: usize,
        y_start: usize,
        cache_start: usize,
        n_obs: usize,
        n_feat: usize,
    },
    LinearBernoulliLogitLogpmfSum {
        beta_start: usize,
        x_mat_idx: usize,
        y_start: usize,
        cache_start: usize,
        n_obs: usize,
        n_feat: usize,
    },
    OdeRk45Solve {
        ode_idx: usize,
        cache_idx: usize,
        y0_start: usize,
        theta_start: usize,
        state_dim: usize,
        param_dim: usize,
    },
    OdeRk45Extract {
        solve_node: usize,
        cache_idx: usize,
        obs_idx: usize,
        state_idx: usize,
        state_dim: usize,
    },
}

/// Static computational graph builder for reverse-mode AD and HVP compilation.
#[derive(Debug, Clone, Default)]
pub struct GraphBuilder {
    param_names: Vec<String>,
    data_names: Vec<String>,
    data_values: Vec<f64>,
    nodes: Vec<BuilderOp>,
    ode_specs: Vec<OdeSpec>,
}

impl GraphBuilder {
    /// Create an empty computational graph builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn push_node(&mut self, op: BuilderOp) -> Var {
        let id = self.nodes.len();
        self.nodes.push(op);
        Var(id)
    }

    /// Register a single differentiable model parameter and return its [`Var`] handle.
    pub fn param(&mut self, name: impl Into<String>) -> Var {
        let idx = self.param_names.len();
        self.param_names.push(name.into());
        self.push_node(BuilderOp::Param(idx))
    }

    /// Register `count` differentiable parameters named `"{prefix}[0]"`, ..., `"{prefix}[count-1]"`.
    pub fn params(&mut self, prefix: &str, count: usize) -> Vec<Var> {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(self.param(format!("{prefix}[{i}]")));
        }
        out
    }

    /// Embed a compile-time constant scalar eligible for constant folding.
    pub fn constant(&mut self, value: f64) -> Var {
        self.push_node(BuilderOp::Const(value))
    }

    /// Register a mutable observed data slot that can be updated on the compiled
    /// graph without recompiling.
    pub fn data_slot(&mut self, name: impl Into<String>, value: f64) -> Var {
        let idx = self.data_names.len();
        self.data_names.push(name.into());
        self.data_values.push(value);
        self.push_node(BuilderOp::DataSlot(idx))
    }

    /// Return the total number of uncompiled builder nodes recorded so far.
    #[must_use]
    pub fn n_builder_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Return the number of registered parameters.
    #[must_use]
    pub fn n_params(&self) -> usize {
        self.param_names.len()
    }

    // -------------------------------------------------------------------------
    // Scalar operations
    // -------------------------------------------------------------------------

    /// Addition $a + b$.
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        self.push_node(BuilderOp::Add(a.0, b.0))
    }

    /// Subtraction $a - b$.
    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        self.push_node(BuilderOp::Sub(a.0, b.0))
    }

    /// Multiplication $a \cdot b$.
    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        self.push_node(BuilderOp::Mul(a.0, b.0))
    }

    /// Division $a / b$.
    pub fn div(&mut self, a: Var, b: Var) -> Var {
        self.push_node(BuilderOp::Div(a.0, b.0))
    }

    /// Negation $-v$.
    pub fn neg(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Neg(v.0))
    }

    /// Square $v^2$.
    pub fn square(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Square(v.0))
    }

    /// Square root $\sqrt{v}$.
    pub fn sqrt(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Sqrt(v.0))
    }

    /// Exponential $e^v$.
    pub fn exp(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Exp(v.0))
    }

    /// Natural logarithm $\ln(v)$.
    pub fn ln(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Ln(v.0))
    }

    /// Cancellation-free $\ln(1 + v)$.
    pub fn ln_1p(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Ln1p(v.0))
    }

    /// Constant-exponent power $v^p$.
    pub fn pow_const(&mut self, v: Var, p: f64) -> Var {
        self.push_node(BuilderOp::PowConst(v.0, p))
    }

    /// General differentiable power $a^b$.
    pub fn pow(&mut self, a: Var, b: Var) -> Var {
        self.push_node(BuilderOp::Pow(a.0, b.0))
    }

    /// Sine $\sin(v)$.
    pub fn sin(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Sin(v.0))
    }

    /// Cosine $\cos(v)$.
    pub fn cos(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Cos(v.0))
    }

    /// Hyperbolic tangent $\tanh(v)$.
    pub fn tanh(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Tanh(v.0))
    }

    /// Absolute value $|v|$ (symmetric subgradient `0.0` at $v = 0$).
    pub fn abs(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Abs(v.0))
    }

    /// Overflow-safe softplus $\ln(1 + e^v)$.
    pub fn softplus(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Softplus(v.0))
    }

    /// Logistic sigmoid $\operatorname{expit}(v) = (1 + e^{-v})^{-1}$.
    pub fn expit(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Expit(v.0))
    }

    /// Log-odds $\operatorname{logit}(v) = \ln\bigl(\frac{v}{1 - v}\bigr)$ for $v \in (0, 1)$.
    pub fn logit(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Logit(v.0))
    }

    /// Log-gamma $\ln \Gamma(v)$.
    pub fn lgamma(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::Lgamma(v.0))
    }

    /// Log standard normal CDF $\ln \Phi(v)$ with tail-stable `erfcx` derivative.
    pub fn log_ndtr(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::LogNdtr(v.0))
    }

    /// Log standard normal survival function $\ln \bar{\Phi}(v) = \ln \Phi(-v)$.
    pub fn log_norm_sf(&mut self, v: Var) -> Var {
        self.push_node(BuilderOp::LogNormSf(v.0))
    }

    // -------------------------------------------------------------------------
    // Fused vector, linear-algebra, and statistical primitives
    // -------------------------------------------------------------------------

    /// Fused compensated sum $\sum_i v_i$.
    pub fn sum(&mut self, vars: &[Var]) -> Var {
        match vars {
            [] => self.constant(0.0),
            [single] => *single,
            _ => self.push_node(BuilderOp::Sum(vars.iter().map(|v| v.0).collect())),
        }
    }

    /// Fused overflow-free log-sum-exp $\ln \sum_i e^{v_i}$ with exact softmax adjoint.
    pub fn logsumexp(&mut self, vars: &[Var]) -> Var {
        match vars {
            [] => self.constant(f64::NEG_INFINITY),
            [single] => *single,
            _ => self.push_node(BuilderOp::LogSumExp(vars.iter().map(|v| v.0).collect())),
        }
    }

    /// Fused inner product $\sum_i a_i b_i$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `lhs.len() != rhs.len()`.
    pub fn dot(&mut self, lhs: &[Var], rhs: &[Var]) -> SoResult<Var> {
        if lhs.len() != rhs.len() {
            return Err(SoError::DimensionMismatch {
                context: "GraphBuilder::dot".to_owned(),
                expected: lhs.len(),
                actual: rhs.len(),
            });
        }
        if lhs.is_empty() {
            return Ok(self.constant(0.0));
        }
        Ok(self.push_node(BuilderOp::Dot {
            lhs: lhs.iter().map(|v| v.0).collect(),
            rhs: rhs.iter().map(|v| v.0).collect(),
        }))
    }

    /// Fused constant-weighted linear combination $\sum_i w_i v_i$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `weights.len() != vars.len()`, or
    /// [`SoError::NonFiniteInput`] if `weights` contains non-finite values.
    pub fn linear_combination(&mut self, weights: &[f64], vars: &[Var]) -> SoResult<Var> {
        if weights.len() != vars.len() {
            return Err(SoError::DimensionMismatch {
                context: "GraphBuilder::linear_combination".to_owned(),
                expected: weights.len(),
                actual: vars.len(),
            });
        }
        validate_finite_slice("weights", weights)?;
        if vars.is_empty() {
            return Ok(self.constant(0.0));
        }
        Ok(self.push_node(BuilderOp::LinearCombination {
            vars: vars.iter().map(|v| v.0).collect(),
            weights: weights.to_vec(),
        }))
    }

    /// Fused Mahalanobis quadratic form $(x - \mu)^\top \Sigma^{-1} (x - \mu) = \|L^{-1} d\|_2^2$
    /// for a fixed lower-triangular Cholesky factor $L$ ($\Sigma = L L^\top$) with exact
    /// analytic adjoint $2 \Sigma^{-1} d$ via forward and backward triangular solves.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `chol_lower` is empty,
    /// [`SoError::DimensionMismatch`] if `chol_lower` is not square or `diff.len() != dim`,
    /// [`SoError::NonFiniteInput`] if `chol_lower` has non-finite entries, or
    /// [`SoError::SingularMatrix`] if any diagonal entry $L_{ii} \le 0$.
    pub fn quad_form_inv_chol(
        &mut self,
        diff: &[Var],
        chol_lower: MatRef<'_, f64>,
    ) -> SoResult<Var> {
        let dim = chol_lower.nrows();
        if dim == 0 || chol_lower.ncols() == 0 {
            return Err(SoError::InvalidInput(
                "quad_form_inv_chol: Cholesky factor must be non-empty".to_owned(),
            ));
        }
        if chol_lower.ncols() != dim {
            return Err(SoError::DimensionMismatch {
                context: "quad_form_inv_chol Cholesky factor (must be square)".to_owned(),
                expected: dim,
                actual: chol_lower.ncols(),
            });
        }
        if diff.len() != dim {
            return Err(SoError::DimensionMismatch {
                context: "quad_form_inv_chol diff length".to_owned(),
                expected: dim,
                actual: diff.len(),
            });
        }
        validate_finite_mat("chol_lower", chol_lower)?;

        let packed_len = packed_lower_len(dim)?;
        let mut packed = Vec::with_capacity(packed_len);
        for i in 0..dim {
            if chol_lower[(i, i)] <= 0.0 {
                return Err(SoError::SingularMatrix(format!(
                    "quad_form_inv_chol: non-positive Cholesky diagonal at index {i}"
                )));
            }
            for j in 0..=i {
                packed.push(chol_lower[(i, j)]);
            }
        }

        Ok(self.push_node(BuilderOp::QuadFormInvChol {
            diff: diff.iter().map(|v| v.0).collect(),
            chol_lower: packed,
            dim,
        }))
    }

    /// Differentiable log-determinant $\ln |A| = 2 \sum_{i=0}^{d-1} \ln L_{ii}$ of a
    /// `dim x dim` symmetric positive definite matrix $A = L L^\top$ parameterized by
    /// its packed row-major lower-triangular entries `(0, 0), (1, 0), (1, 1), ...`
    /// (length $d(d+1)/2$; see [`lower_tri_index`]).
    ///
    /// Uses the exact unblocked reverse-mode Cholesky pullback (Murray 2016) so
    /// diagonal entries receive $(A^{-1})_{ii}$ and strictly lower-triangular entries
    /// receive $2 (A^{-1})_{ij}$, preserving symmetry in both gradients and HVPs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0` or `dim` overflows, or
    /// [`SoError::DimensionMismatch`] if `lower_entries.len() != lower_tri_len(dim)`.
    pub fn sym_cholesky_logdet(&mut self, dim: usize, lower_entries: &[Var]) -> SoResult<Var> {
        if dim == 0 {
            return Err(SoError::InvalidInput(
                "sym_cholesky_logdet: matrix dimension must be positive".to_owned(),
            ));
        }
        let expected = packed_lower_len(dim)?;
        if lower_entries.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "sym_cholesky_logdet lower_entries".to_owned(),
                expected,
                actual: lower_entries.len(),
            });
        }
        Ok(self.push_node(BuilderOp::SymCholeskyLogDet {
            lower_entries: lower_entries.iter().map(|v| v.0).collect(),
            dim,
        }))
    }

    /// Differentiable Mahalanobis quadratic form $d^\top A^{-1} d = \|L^{-1} d\|_2^2$
    /// where both the symmetric positive definite covariance $A = L L^\top$ (packed
    /// row-major lower triangle of length $d(d+1)/2$) and vector $d \in \mathbb{R}^d$
    /// are differentiable graph variables.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0`, or [`SoError::DimensionMismatch`]
    /// if `lower_entries.len() != lower_tri_len(dim)` or `diff.len() != dim`.
    pub fn sym_cholesky_quad_form(
        &mut self,
        dim: usize,
        lower_entries: &[Var],
        diff: &[Var],
    ) -> SoResult<Var> {
        if dim == 0 {
            return Err(SoError::InvalidInput(
                "sym_cholesky_quad_form: matrix dimension must be positive".to_owned(),
            ));
        }
        let expected = packed_lower_len(dim)?;
        if lower_entries.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "sym_cholesky_quad_form lower_entries".to_owned(),
                expected,
                actual: lower_entries.len(),
            });
        }
        if diff.len() != dim {
            return Err(SoError::DimensionMismatch {
                context: "sym_cholesky_quad_form diff".to_owned(),
                expected: dim,
                actual: diff.len(),
            });
        }
        Ok(self.push_node(BuilderOp::SymCholeskyQuadForm {
            lower_entries: lower_entries.iter().map(|v| v.0).collect(),
            diff: diff.iter().map(|v| v.0).collect(),
            dim,
        }))
    }

    /// Convenience helper returning both $(\ln |A|, d^\top A^{-1} d)$ for a
    /// differentiable symmetric positive definite covariance $A$ (packed lower triangle)
    /// and residual vector $d$ (multivariate normal & Gaussian process log-likelihoods).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::DimensionMismatch`] on invalid shapes.
    pub fn cholesky_logdet_and_quad(
        &mut self,
        dim: usize,
        cov_lower_vars: &[Var],
        diff: &[Var],
    ) -> SoResult<(Var, Var)> {
        let logdet = self.sym_cholesky_logdet(dim, cov_lower_vars)?;
        let quad = self.sym_cholesky_quad_form(dim, cov_lower_vars, diff)?;
        Ok((logdet, quad))
    }

    /// Fused $N$-observation Normal log-likelihood
    /// $\sum_{i=1}^N \ln \mathcal{N}(y_i \mid \mu, \sigma^2)$ collapsed into a single
    /// $O(1)$ tape node via Welford sufficient statistics $(\bar{y}, S_{yy})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `data` contains non-finite values.
    pub fn normal_logpdf_sum(&mut self, mu: Var, sigma: Var, data: &[f64]) -> SoResult<Var> {
        validate_finite_slice("data", data)?;
        if data.is_empty() {
            return Ok(self.constant(0.0));
        }
        let (y_mean, s_yy) = welford_mean_and_sse(data);
        Ok(self.push_node(BuilderOp::NormalLogpdfSum {
            mu: mu.0,
            sigma: sigma.0,
            n: data.len(),
            y_mean,
            s_yy,
        }))
    }

    /// Fused $N$-observation linear-Gaussian log-likelihood
    /// $\sum_{i=1}^N \ln \mathcal{N}(y_i \mid x_i^\top \beta, \sigma^2)$ collapsed into
    /// a single tape node evaluating residuals directly over row-major $(X, y)$ without
    /// forming normal equations $X^\top X$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.nrows() != y.len()` or
    /// `x.ncols() != beta.len()`, or [`SoError::NonFiniteInput`] if `x` or `y` contains
    /// non-finite values.
    pub fn linear_normal_logpdf_sum(
        &mut self,
        beta: &[Var],
        sigma: Var,
        x: MatRef<'_, f64>,
        y: &[f64],
    ) -> SoResult<Var> {
        if x.nrows() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "linear_normal_logpdf_sum rows vs y length".to_owned(),
                expected: x.nrows(),
                actual: y.len(),
            });
        }
        if x.ncols() != beta.len() {
            return Err(SoError::DimensionMismatch {
                context: "linear_normal_logpdf_sum cols vs beta length".to_owned(),
                expected: x.ncols(),
                actual: beta.len(),
            });
        }
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;
        if y.is_empty() {
            return Ok(self.constant(0.0));
        }

        let x_row_major = mat_to_row_major(x);
        Ok(self.push_node(BuilderOp::LinearNormalLogpdfSum {
            beta: beta.iter().map(|v| v.0).collect(),
            sigma: sigma.0,
            x_row_major,
            y: y.to_vec(),
            n_obs: x.nrows(),
            n_feat: x.ncols(),
        }))
    }

    /// Fused $N$-observation Bernoulli-logit (logistic regression) log-likelihood
    /// $\sum_{i=1}^N \bigl(y_i (x_i^\top \beta) - \operatorname{softplus}(x_i^\top \beta)\bigr)$
    /// collapsed into a single tape node.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.nrows() != y.len()` or
    /// `x.ncols() != beta.len()`, [`SoError::NonFiniteInput`] if `x` or `y` contains
    /// non-finite values, or [`SoError::InvalidInput`] if any `y[i]` lies outside `[0, 1]`.
    pub fn linear_bernoulli_logit_logpmf_sum(
        &mut self,
        beta: &[Var],
        x: MatRef<'_, f64>,
        y: &[f64],
    ) -> SoResult<Var> {
        if x.nrows() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "linear_bernoulli_logit_logpmf_sum rows vs y length".to_owned(),
                expected: x.nrows(),
                actual: y.len(),
            });
        }
        if x.ncols() != beta.len() {
            return Err(SoError::DimensionMismatch {
                context: "linear_bernoulli_logit_logpmf_sum cols vs beta length".to_owned(),
                expected: x.ncols(),
                actual: beta.len(),
            });
        }
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;
        for (idx, &yi) in y.iter().enumerate() {
            if !(0.0..=1.0).contains(&yi) {
                return Err(SoError::InvalidInput(format!(
                    "linear_bernoulli_logit_logpmf_sum: y[{idx}] must lie in [0, 1], got {yi}"
                )));
            }
        }
        if y.is_empty() {
            return Ok(self.constant(0.0));
        }

        let x_row_major = mat_to_row_major(x);
        Ok(self.push_node(BuilderOp::LinearBernoulliLogitLogpmfSum {
            beta: beta.iter().map(|v| v.0).collect(),
            x_row_major,
            y: y.to_vec(),
            n_obs: x.nrows(),
            n_feat: x.ncols(),
        }))
    }

    /// Embed a differentiable Dormand–Prince RK45 ODE solve into the static reverse-mode
    /// computational graph using a checkpointed continuous adjoint pullback.
    ///
    /// Returns a `t_obs.len() x state_dim` matrix of [`Var`] handles (`out[obs_idx][state_idx]`)
    /// directly composable with likelihood nodes for gradient-based optimization or NUTS/HMC.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
    /// [`SoError::NonFiniteInput`] if `config`, `t0`, `t_obs`, `y0`, or `theta` is invalid.
    pub fn ode_rk45(
        &mut self,
        system: Arc<dyn OdeSystem>,
        t0: f64,
        y0: &[Var],
        theta: &[Var],
        t_obs: &[f64],
        config: OdeConfig,
    ) -> SoResult<Vec<Vec<Var>>> {
        config.validate()?;
        let state_dim = system.state_dim();
        let param_dim = system.param_dim();
        if state_dim == 0 {
            return Err(SoError::InvalidInput(
                "GraphBuilder::ode_rk45 requires state_dim >= 1".to_owned(),
            ));
        }
        if y0.len() != state_dim {
            return Err(SoError::DimensionMismatch {
                context: "GraphBuilder::ode_rk45 y0".to_owned(),
                expected: state_dim,
                actual: y0.len(),
            });
        }
        if theta.len() != param_dim {
            return Err(SoError::DimensionMismatch {
                context: "GraphBuilder::ode_rk45 theta".to_owned(),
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
        validate_t_obs(t0, t_obs)?;

        let ode_idx = self.ode_specs.len();
        self.ode_specs.push(OdeSpec {
            system,
            t0,
            t_obs: t_obs.to_vec(),
            config,
        });

        let solve_var = self.push_node(BuilderOp::OdeRk45Solve {
            ode_idx,
            y0: y0.iter().map(|v| v.0).collect(),
            theta: theta.iter().map(|v| v.0).collect(),
        });

        let mut out = Vec::with_capacity(t_obs.len());
        for obs_idx in 0..t_obs.len() {
            let mut row = Vec::with_capacity(state_dim);
            for state_idx in 0..state_dim {
                row.push(self.push_node(BuilderOp::OdeRk45Extract {
                    solve_node: solve_var.0,
                    obs_idx,
                    state_idx,
                }));
            }
            out.push(row);
        }
        Ok(out)
    }

    // -------------------------------------------------------------------------
    // Compilation: constant folding + dead-code elimination + flat arenas
    // -------------------------------------------------------------------------

    /// Compile the computational graph rooted at `output` into an immutable,
    /// cache-friendly [`CompiledGraph`].
    ///
    /// Performs:
    /// 1. Strict DAG validation (all referenced [`Var`] handles exist and precede consumers).
    /// 2. Constant folding & power strength reduction (`Pow(a, Const(p)) -> PowConst(a, p)`).
    /// 3. Dead-code elimination retaining only ancestors still required by `output`.
    /// 4. Packing of variable-arity inputs and constant data into flat arena buffers.
    ///
    /// Registered parameter indices (`0..n_params`) and data slot indices (`0..n_data_slots`)
    /// are preserved stably even when individual parameters or slots are pruned as dead.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `output` or any referenced [`Var`] is out of
    /// bounds or violates topological ordering.
    pub fn compile(&self, output: Var) -> SoResult<CompiledGraph> {
        let total = self.nodes.len();
        if output.0 >= total {
            return Err(SoError::InvalidInput(format!(
                "output Var({}) is out of bounds for graph with {total} node(s)",
                output.0
            )));
        }

        // Pass 0: Iterative reachability & topological integrity check from `output`.
        let mut reachable0 = vec![false; total];
        let mut stack = vec![output.0];
        reachable0[output.0] = true;
        while let Some(id) = stack.pop() {
            let mut bad_edge: Option<(usize, usize)> = None;
            self.nodes[id].for_each_input(|in_id| {
                if in_id >= id {
                    bad_edge = Some((id, in_id));
                } else if !reachable0[in_id] {
                    reachable0[in_id] = true;
                    stack.push(in_id);
                }
            });
            if let Some((node_id, in_id)) = bad_edge {
                return Err(SoError::InvalidInput(format!(
                    "node {node_id} references invalid or cyclic input Var({in_id})"
                )));
            }
        }

        // Pass 1: Constant folding & strength reduction in topological order.
        let mut const_val: Vec<Option<f64>> = vec![None; total];
        let mut folded_ops: Vec<Option<BuilderOp>> = vec![None; total];
        for id in 0..total {
            if !reachable0[id] {
                continue;
            }
            let op = &self.nodes[id];
            if let Some(folded) = try_fold_builder_op(op, &const_val) {
                const_val[id] = Some(folded);
                folded_ops[id] = Some(BuilderOp::Const(folded));
            } else if let BuilderOp::Pow(a, b) = *op
                && let Some(p) = const_val[b]
            {
                folded_ops[id] = Some(BuilderOp::PowConst(a, p));
            } else {
                folded_ops[id] = Some(op.clone());
            }
        }

        // Pass 2: Second reachability DCE after constant folding eliminates folded subtrees.
        let mut reachable = vec![false; total];
        stack.clear();
        stack.push(output.0);
        reachable[output.0] = true;
        while let Some(id) = stack.pop() {
            let Some(op) = &folded_ops[id] else {
                return Err(SoError::InvalidInput(format!(
                    "internal compile error: missing folded node {id}"
                )));
            };
            op.for_each_input(|in_id| {
                if !reachable[in_id] {
                    reachable[in_id] = true;
                    stack.push(in_id);
                }
            });
        }

        // Pass 3: Remap live nodes densely and pack variable-arity slices into flat arenas.
        let mut remap: Vec<Option<usize>> = vec![None; total];
        let mut solve_to_cache: Vec<Option<usize>> = vec![None; total];
        let mut compiled_nodes = Vec::new();
        let mut var_pool = Vec::new();
        let mut f64_pool = Vec::new();
        let mut prevalidated_mats = Vec::new();
        let mut compiled_ode_specs = Vec::new();
        let mut max_vec_dim = 0usize;
        let mut max_chol_packed = 0usize;
        let mut max_linear_feat = 0usize;
        let mut linear_cache_len = 0usize;

        for id in 0..total {
            if !reachable[id] {
                continue;
            }
            let Some(op) = &folded_ops[id] else {
                return Err(SoError::InvalidInput(format!(
                    "internal compile error: missing live node {id}"
                )));
            };
            let map_var = |old: usize, table: &[Option<usize>]| -> SoResult<usize> {
                table.get(old).copied().flatten().ok_or_else(|| {
                    SoError::InvalidInput(format!(
                        "internal compile error: unmapped dependency Var({old})"
                    ))
                })
            };

            let compiled = match op {
                BuilderOp::Param(p) => CompiledOp::Param(*p),
                BuilderOp::Const(c) => CompiledOp::Const(*c),
                BuilderOp::DataSlot(d) => CompiledOp::DataSlot(*d),
                BuilderOp::Neg(a) => CompiledOp::Neg(map_var(*a, &remap)?),
                BuilderOp::Square(a) => CompiledOp::Square(map_var(*a, &remap)?),
                BuilderOp::Sqrt(a) => CompiledOp::Sqrt(map_var(*a, &remap)?),
                BuilderOp::Exp(a) => CompiledOp::Exp(map_var(*a, &remap)?),
                BuilderOp::Ln(a) => CompiledOp::Ln(map_var(*a, &remap)?),
                BuilderOp::Ln1p(a) => CompiledOp::Ln1p(map_var(*a, &remap)?),
                BuilderOp::PowConst(a, p) => CompiledOp::PowConst(map_var(*a, &remap)?, *p),
                BuilderOp::Sin(a) => CompiledOp::Sin(map_var(*a, &remap)?),
                BuilderOp::Cos(a) => CompiledOp::Cos(map_var(*a, &remap)?),
                BuilderOp::Tanh(a) => CompiledOp::Tanh(map_var(*a, &remap)?),
                BuilderOp::Abs(a) => CompiledOp::Abs(map_var(*a, &remap)?),
                BuilderOp::Softplus(a) => CompiledOp::Softplus(map_var(*a, &remap)?),
                BuilderOp::Expit(a) => CompiledOp::Expit(map_var(*a, &remap)?),
                BuilderOp::Logit(a) => CompiledOp::Logit(map_var(*a, &remap)?),
                BuilderOp::Lgamma(a) => CompiledOp::Lgamma(map_var(*a, &remap)?),
                BuilderOp::LogNdtr(a) => CompiledOp::LogNdtr(map_var(*a, &remap)?),
                BuilderOp::LogNormSf(a) => CompiledOp::LogNormSf(map_var(*a, &remap)?),
                BuilderOp::Add(a, b) => CompiledOp::Add(map_var(*a, &remap)?, map_var(*b, &remap)?),
                BuilderOp::Sub(a, b) => CompiledOp::Sub(map_var(*a, &remap)?, map_var(*b, &remap)?),
                BuilderOp::Mul(a, b) => CompiledOp::Mul(map_var(*a, &remap)?, map_var(*b, &remap)?),
                BuilderOp::Div(a, b) => CompiledOp::Div(map_var(*a, &remap)?, map_var(*b, &remap)?),
                BuilderOp::Pow(a, b) => CompiledOp::Pow(map_var(*a, &remap)?, map_var(*b, &remap)?),
                BuilderOp::Sum(xs) => {
                    let var_start = var_pool.len();
                    for &old in xs {
                        var_pool.push(map_var(old, &remap)?);
                    }
                    CompiledOp::Sum {
                        var_start,
                        len: xs.len(),
                    }
                }
                BuilderOp::LogSumExp(xs) => {
                    let var_start = var_pool.len();
                    for &old in xs {
                        var_pool.push(map_var(old, &remap)?);
                    }
                    CompiledOp::LogSumExp {
                        var_start,
                        len: xs.len(),
                    }
                }
                BuilderOp::Dot { lhs, rhs } => {
                    let lhs_start = var_pool.len();
                    for &old in lhs {
                        var_pool.push(map_var(old, &remap)?);
                    }
                    let rhs_start = var_pool.len();
                    for &old in rhs {
                        var_pool.push(map_var(old, &remap)?);
                    }
                    CompiledOp::Dot {
                        lhs_start,
                        rhs_start,
                        len: lhs.len(),
                    }
                }
                BuilderOp::LinearCombination { vars, weights } => {
                    let var_start = var_pool.len();
                    for &old in vars {
                        var_pool.push(map_var(old, &remap)?);
                    }
                    let weight_start = f64_pool.len();
                    f64_pool.extend_from_slice(weights);
                    CompiledOp::LinearCombination {
                        var_start,
                        weight_start,
                        len: vars.len(),
                    }
                }
                BuilderOp::QuadFormInvChol {
                    diff,
                    chol_lower,
                    dim,
                } => {
                    let diff_start = var_pool.len();
                    for &old in diff {
                        var_pool.push(map_var(old, &remap)?);
                    }
                    let chol_start = f64_pool.len();
                    f64_pool.extend_from_slice(chol_lower);
                    max_vec_dim = max_vec_dim.max(*dim);
                    CompiledOp::QuadFormInvChol {
                        diff_start,
                        chol_start,
                        dim: *dim,
                    }
                }
                BuilderOp::SymCholeskyLogDet { lower_entries, dim } => {
                    let lower_start = var_pool.len();
                    for &old in lower_entries {
                        var_pool.push(map_var(old, &remap)?);
                    }
                    max_chol_packed = max_chol_packed.max(lower_entries.len());
                    CompiledOp::SymCholeskyLogDet {
                        lower_start,
                        dim: *dim,
                    }
                }
                BuilderOp::SymCholeskyQuadForm {
                    lower_entries,
                    diff,
                    dim,
                } => {
                    let lower_start = var_pool.len();
                    for &old in lower_entries {
                        var_pool.push(map_var(old, &remap)?);
                    }
                    let diff_start = var_pool.len();
                    for &old in diff {
                        var_pool.push(map_var(old, &remap)?);
                    }
                    max_vec_dim = max_vec_dim.max(*dim);
                    max_chol_packed = max_chol_packed.max(lower_entries.len());
                    CompiledOp::SymCholeskyQuadForm {
                        lower_start,
                        diff_start,
                        dim: *dim,
                    }
                }
                BuilderOp::NormalLogpdfSum {
                    mu,
                    sigma,
                    n,
                    y_mean,
                    s_yy,
                } => CompiledOp::NormalLogpdfSum {
                    mu: map_var(*mu, &remap)?,
                    sigma: map_var(*sigma, &remap)?,
                    n: *n,
                    y_mean: *y_mean,
                    s_yy: *s_yy,
                },
                BuilderOp::LinearNormalLogpdfSum {
                    beta,
                    sigma,
                    x_row_major,
                    y,
                    n_obs,
                    n_feat,
                } => {
                    let beta_start = var_pool.len();
                    for &old in beta {
                        var_pool.push(map_var(old, &remap)?);
                    }
                    let x_mat_idx = prevalidated_mats.len();
                    prevalidated_mats.push(PrevalidatedMat::from_row_major(
                        x_row_major.clone(),
                        *n_obs,
                        *n_feat,
                    )?);
                    let y_start = f64_pool.len();
                    f64_pool.extend_from_slice(y);
                    let cache_start = linear_cache_len;
                    linear_cache_len += *n_obs + 1;
                    max_linear_feat = max_linear_feat.max(*n_feat);
                    CompiledOp::LinearNormalLogpdfSum {
                        beta_start,
                        sigma: map_var(*sigma, &remap)?,
                        x_mat_idx,
                        y_start,
                        cache_start,
                        n_obs: *n_obs,
                        n_feat: *n_feat,
                    }
                }
                BuilderOp::LinearBernoulliLogitLogpmfSum {
                    beta,
                    x_row_major,
                    y,
                    n_obs,
                    n_feat,
                } => {
                    let beta_start = var_pool.len();
                    for &old in beta {
                        var_pool.push(map_var(old, &remap)?);
                    }
                    let x_mat_idx = prevalidated_mats.len();
                    prevalidated_mats.push(PrevalidatedMat::from_row_major(
                        x_row_major.clone(),
                        *n_obs,
                        *n_feat,
                    )?);
                    let y_start = f64_pool.len();
                    f64_pool.extend_from_slice(y);
                    let cache_start = linear_cache_len;
                    linear_cache_len += *n_obs;
                    max_linear_feat = max_linear_feat.max(*n_feat);
                    CompiledOp::LinearBernoulliLogitLogpmfSum {
                        beta_start,
                        x_mat_idx,
                        y_start,
                        cache_start,
                        n_obs: *n_obs,
                        n_feat: *n_feat,
                    }
                }
                BuilderOp::OdeRk45Solve { ode_idx, y0, theta } => {
                    let y0_start = var_pool.len();
                    for &old in y0 {
                        var_pool.push(map_var(old, &remap)?);
                    }
                    let theta_start = var_pool.len();
                    for &old in theta {
                        var_pool.push(map_var(old, &remap)?);
                    }
                    let new_ode_idx = compiled_ode_specs.len();
                    let spec = self.ode_specs[*ode_idx].clone();
                    let state_dim = spec.system.state_dim();
                    let param_dim = spec.system.param_dim();
                    compiled_ode_specs.push(spec);
                    solve_to_cache[id] = Some(new_ode_idx);
                    CompiledOp::OdeRk45Solve {
                        ode_idx: new_ode_idx,
                        cache_idx: new_ode_idx,
                        y0_start,
                        theta_start,
                        state_dim,
                        param_dim,
                    }
                }
                BuilderOp::OdeRk45Extract {
                    solve_node,
                    obs_idx,
                    state_idx,
                } => {
                    let mapped_solve = map_var(*solve_node, &remap)?;
                    let cache_idx = solve_to_cache
                        .get(*solve_node)
                        .copied()
                        .flatten()
                        .ok_or_else(|| {
                            SoError::InvalidInput(format!(
                                "internal compile error: unmapped ODE solve node Var({solve_node})"
                            ))
                        })?;
                    let state_dim = compiled_ode_specs[cache_idx].system.state_dim();
                    CompiledOp::OdeRk45Extract {
                        solve_node: mapped_solve,
                        cache_idx,
                        obs_idx: *obs_idx,
                        state_idx: *state_idx,
                        state_dim,
                    }
                }
            };

            let new_idx = compiled_nodes.len();
            compiled_nodes.push(compiled);
            remap[id] = Some(new_idx);
        }

        let output_node = remap[output.0].ok_or_else(|| {
            SoError::InvalidInput("internal compile error: output node missing".to_owned())
        })?;
        let graph_id = NEXT_GRAPH_ID.fetch_add(1, Ordering::Relaxed);

        Ok(CompiledGraph {
            graph_id,
            param_names: self.param_names.clone(),
            data_names: self.data_names.clone(),
            data_values: self.data_values.clone(),
            nodes: compiled_nodes,
            var_pool,
            f64_pool,
            prevalidated_mats,
            ode_specs: compiled_ode_specs,
            output_node,
            max_vec_dim,
            max_chol_packed,
            max_linear_feat,
            linear_cache_len,
        })
    }
}

/// Attempt to constant-fold a pure builder operation when all inputs are compile-time constants.
/// Returns `Some(val)` only if `val.is_finite()`, leaving domain errors to runtime checks.
fn try_fold_builder_op(op: &BuilderOp, consts: &[Option<f64>]) -> Option<f64> {
    let val = match op {
        BuilderOp::Const(c) => return c.is_finite().then_some(*c),
        BuilderOp::Param(_) | BuilderOp::DataSlot(_) => return None,
        BuilderOp::Neg(a) => -consts[*a]?,
        BuilderOp::Square(a) => {
            let v = consts[*a]?;
            v * v
        }
        BuilderOp::Sqrt(a) => {
            let v = consts[*a]?;
            if v < 0.0 {
                return None;
            }
            v.sqrt()
        }
        BuilderOp::Exp(a) => consts[*a]?.exp(),
        BuilderOp::Ln(a) => {
            let v = consts[*a]?;
            if v <= 0.0 {
                return None;
            }
            v.ln()
        }
        BuilderOp::Ln1p(a) => {
            let v = consts[*a]?;
            if v <= -1.0 {
                return None;
            }
            v.ln_1p()
        }
        BuilderOp::PowConst(a, p) => consts[*a]?.powf(*p),
        BuilderOp::Sin(a) => consts[*a]?.sin(),
        BuilderOp::Cos(a) => consts[*a]?.cos(),
        BuilderOp::Tanh(a) => consts[*a]?.tanh(),
        BuilderOp::Abs(a) => consts[*a]?.abs(),
        BuilderOp::Softplus(a) => so_special::softplus(consts[*a]?),
        BuilderOp::Expit(a) => so_special::expit(consts[*a]?),
        BuilderOp::Logit(a) => {
            let v = consts[*a]?;
            if v <= 0.0 || v >= 1.0 {
                return None;
            }
            so_special::logit(v)
        }
        BuilderOp::Lgamma(a) => so_special::lgamma(consts[*a]?),
        BuilderOp::LogNdtr(a) => so_special::log_ndtr(consts[*a]?),
        BuilderOp::LogNormSf(a) => so_special::log_norm_sf(consts[*a]?),
        BuilderOp::Add(a, b) => consts[*a]? + consts[*b]?,
        BuilderOp::Sub(a, b) => consts[*a]? - consts[*b]?,
        BuilderOp::Mul(a, b) => consts[*a]? * consts[*b]?,
        BuilderOp::Div(a, b) => {
            let vb = consts[*b]?;
            if vb == 0.0 {
                return None;
            }
            consts[*a]? / vb
        }
        BuilderOp::Pow(a, b) => consts[*a]?.powf(consts[*b]?),
        BuilderOp::Sum(xs) => {
            let mut acc = NeumaierSum::new();
            for &x in xs {
                acc.add(consts[x]?);
            }
            acc.sum()
        }
        BuilderOp::LogSumExp(xs) => {
            let mut vals = Vec::with_capacity(xs.len());
            for &x in xs {
                vals.push(consts[x]?);
            }
            so_special::logsumexp(&vals)
        }
        BuilderOp::Dot { lhs, rhs } => {
            let mut acc = NeumaierSum::new();
            for (&a, &b) in lhs.iter().zip(rhs.iter()) {
                acc.add(consts[a]? * consts[b]?);
            }
            acc.sum()
        }
        BuilderOp::LinearCombination { vars, weights } => {
            let mut acc = NeumaierSum::new();
            for (&v, &w) in vars.iter().zip(weights.iter()) {
                acc.add(w * consts[v]?);
            }
            acc.sum()
        }
        BuilderOp::QuadFormInvChol { .. }
        | BuilderOp::SymCholeskyLogDet { .. }
        | BuilderOp::SymCholeskyQuadForm { .. }
        | BuilderOp::NormalLogpdfSum { .. }
        | BuilderOp::LinearNormalLogpdfSum { .. }
        | BuilderOp::LinearBernoulliLogitLogpmfSum { .. }
        | BuilderOp::OdeRk45Solve { .. }
        | BuilderOp::OdeRk45Extract { .. } => return None,
    };
    val.is_finite().then_some(val)
}

/// Pre-allocated evaluation workspace owned per thread/chain for zero-allocation
/// forward, reverse-gradient, and Forward-over-Reverse HVP passes.
#[derive(Debug, Clone)]
pub struct EvalWorkspace {
    graph_id: u64,
    values: Vec<f64>,
    adjoints: Vec<f64>,
    grad: Vec<f64>,
    dual_vals: Vec<Dual>,
    dual_adjs: Vec<Dual>,
    hvp_out: Vec<f64>,
    vec_a: Vec<f64>,
    vec_b: Vec<f64>,
    chol_l: Vec<f64>,
    chol_l_bar: Vec<f64>,
    dual_vec_a: Vec<Dual>,
    dual_vec_b: Vec<Dual>,
    dual_chol_l: Vec<Dual>,
    dual_chol_l_bar: Vec<Dual>,
    linear_beta: Vec<f64>,
    linear_grad: Vec<f64>,
    linear_cache: Vec<f64>,
    dual_lin_val: Vec<f64>,
    dual_lin_deriv: Vec<f64>,
    ode_caches: Vec<OdeEvalCache>,
}

impl EvalWorkspace {
    /// Number of compiled tape nodes allocated in this workspace.
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        self.values.len()
    }

    /// Number of parameter gradient slots allocated in this workspace.
    #[must_use]
    pub fn n_params(&self) -> usize {
        self.grad.len()
    }

    /// Current buffer capacities `(values, adjoints, grad, dual_vals, dual_adjs, hvp_out)`
    /// for verifying zero-reallocation invariants across repeated evaluations.
    #[must_use]
    pub fn buffer_capacities(&self) -> (usize, usize, usize, usize, usize, usize) {
        (
            self.values.capacity(),
            self.adjoints.capacity(),
            self.grad.capacity(),
            self.dual_vals.capacity(),
            self.dual_adjs.capacity(),
            self.hvp_out.capacity(),
        )
    }

    /// Capacities of pre-allocated fused linear-op scratch buffers for zero-reallocation tests.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn linear_buffer_capacities(&self) -> (usize, usize, usize, usize, usize) {
        (
            self.linear_beta.capacity(),
            self.linear_grad.capacity(),
            self.linear_cache.capacity(),
            self.dual_lin_val.capacity(),
            self.dual_lin_deriv.capacity(),
        )
    }
}

/// Compiled static reverse-mode autodiff graph.
///
/// Immutable during evaluation (and therefore safely shareable across Rayon chains),
/// while each caller owns a reusable [`EvalWorkspace`] for zero-allocation hot sweeps.
#[derive(Debug, Clone)]
pub struct CompiledGraph {
    pub(crate) graph_id: u64,
    pub(crate) param_names: Vec<String>,
    pub(crate) data_names: Vec<String>,
    pub(crate) data_values: Vec<f64>,
    pub(crate) nodes: Vec<CompiledOp>,
    pub(crate) var_pool: Vec<usize>,
    pub(crate) f64_pool: Vec<f64>,
    pub(crate) prevalidated_mats: Vec<PrevalidatedMat>,
    pub(crate) ode_specs: Vec<OdeSpec>,
    pub(crate) output_node: usize,
    pub(crate) max_vec_dim: usize,
    pub(crate) max_chol_packed: usize,
    pub(crate) max_linear_feat: usize,
    pub(crate) linear_cache_len: usize,
}

impl CompiledGraph {
    /// Number of registered differentiable parameters.
    #[must_use]
    pub fn n_params(&self) -> usize {
        self.param_names.len()
    }

    /// Number of live compiled nodes after constant folding and dead-code elimination.
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Names of all registered parameters in index order.
    #[must_use]
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// Number of registered mutable data slots.
    #[must_use]
    pub fn n_data_slots(&self) -> usize {
        self.data_names.len()
    }

    /// Names of all registered data slots in index order.
    #[must_use]
    pub fn data_slot_names(&self) -> &[String] {
        &self.data_names
    }

    /// Current values of all registered data slots.
    #[must_use]
    pub fn data_slot_values(&self) -> &[f64] {
        &self.data_values
    }

    /// Update a mutable data slot by zero-based index without recompiling the graph.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `index >= self.n_data_slots()`, or
    /// [`SoError::NonFiniteInput`] if `value` is not finite.
    pub fn set_data_slot(&mut self, index: usize, value: f64) -> SoResult<()> {
        if !value.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: self
                    .data_names
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| format!("data_slot[{index}]")),
                index: 0,
            });
        }
        let len = self.data_values.len();
        let slot = self.data_values.get_mut(index).ok_or_else(|| {
            SoError::InvalidInput(format!(
                "data slot index {index} out of range (n_data_slots = {len})"
            ))
        })?;
        *slot = value;
        Ok(())
    }

    /// Update a mutable data slot by name without recompiling the graph.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if no data slot matches `name`, or
    /// [`SoError::NonFiniteInput`] if `value` is not finite.
    pub fn set_data_slot_by_name(&mut self, name: &str, value: f64) -> SoResult<()> {
        let index = self
            .data_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| SoError::InvalidInput(format!("unknown data slot `{name}`")))?;
        self.set_data_slot(index, value)
    }

    /// Pre-allocate an [`EvalWorkspace`] sized once for this compiled graph.
    #[must_use]
    pub fn new_workspace(&self) -> EvalWorkspace {
        let n_nodes = self.nodes.len();
        let n_params = self.param_names.len();
        EvalWorkspace {
            graph_id: self.graph_id,
            values: vec![0.0_f64; n_nodes],
            adjoints: vec![0.0_f64; n_nodes],
            grad: vec![0.0_f64; n_params],
            dual_vals: vec![Dual::constant(0.0); n_nodes],
            dual_adjs: vec![Dual::constant(0.0); n_nodes],
            hvp_out: vec![0.0_f64; n_params],
            vec_a: vec![0.0_f64; self.max_vec_dim],
            vec_b: vec![0.0_f64; self.max_vec_dim],
            chol_l: vec![0.0_f64; self.max_chol_packed],
            chol_l_bar: vec![0.0_f64; self.max_chol_packed],
            dual_vec_a: vec![Dual::constant(0.0); self.max_vec_dim],
            dual_vec_b: vec![Dual::constant(0.0); self.max_vec_dim],
            dual_chol_l: vec![Dual::constant(0.0); self.max_chol_packed],
            dual_chol_l_bar: vec![Dual::constant(0.0); self.max_chol_packed],
            linear_beta: vec![0.0_f64; self.max_linear_feat],
            linear_grad: vec![0.0_f64; self.max_linear_feat],
            linear_cache: vec![0.0_f64; self.linear_cache_len],
            dual_lin_val: vec![0.0_f64; self.linear_cache_len],
            dual_lin_deriv: vec![0.0_f64; self.linear_cache_len],
            ode_caches: self.ode_specs.iter().map(OdeEvalCache::from_spec).collect(),
        }
    }

    fn validate_call(&self, params: &[f64], ws: &EvalWorkspace) -> SoResult<()> {
        if ws.graph_id != self.graph_id {
            return Err(SoError::InvalidInput(
                "EvalWorkspace was created for a different CompiledGraph".to_owned(),
            ));
        }
        if params.len() != self.param_names.len() {
            return Err(SoError::DimensionMismatch {
                context: "CompiledGraph parameter vector".to_owned(),
                expected: self.param_names.len(),
                actual: params.len(),
            });
        }
        validate_finite_slice("params", params)
    }

    /// Evaluate the scalar objective value only (zero heap allocations).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `ws` belongs to another graph,
    /// [`SoError::DimensionMismatch`] if `params.len() != self.n_params()`,
    /// [`SoError::NonFiniteInput`] if any parameter is non-finite,
    /// [`SoError::SingularMatrix`] if a Cholesky node encounters a non-SPD matrix, or
    /// [`SoError::NumericalInstability`] on domain violations or non-finite intermediates.
    pub fn eval_value(&self, params: &[f64], ws: &mut EvalWorkspace) -> SoResult<f64> {
        self.validate_call(params, ws)?;
        self.forward_f64(params, ws)?;
        Ok(ws.values[self.output_node])
    }

    /// Evaluate the scalar objective value and exact reverse-mode gradient in one
    /// forward + backward sweep with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], [`SoError::SingularMatrix`], or
    /// [`SoError::NumericalInstability`] if inputs are invalid or any intermediate
    /// or gradient entry becomes non-finite.
    pub fn eval_value_and_grad<'a>(
        &self,
        params: &[f64],
        ws: &'a mut EvalWorkspace,
    ) -> SoResult<(f64, &'a [f64])> {
        self.validate_call(params, ws)?;
        self.forward_f64(params, ws)?;
        self.reverse_f64(ws)?;
        let val = ws.values[self.output_node];
        Ok((val, &ws.grad))
    }

    /// Evaluate objective value, exact gradient, and exact Hessian-Vector Product
    /// $\bigl(f(x), \nabla f(x), \nabla^2 f(x)\, v\bigr)$ in a single $O(|G|)$
    /// Forward-over-Reverse pass using [`Dual`] arithmetic with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], [`SoError::SingularMatrix`], or
    /// [`SoError::NumericalInstability`] on invalid inputs or non-finite outputs.
    pub fn eval_hvp<'a>(
        &self,
        params: &[f64],
        tangent: &[f64],
        ws: &'a mut EvalWorkspace,
    ) -> SoResult<(f64, &'a [f64], &'a [f64])> {
        self.validate_call(params, ws)?;
        if tangent.len() != self.param_names.len() {
            return Err(SoError::DimensionMismatch {
                context: "CompiledGraph HVP tangent vector".to_owned(),
                expected: self.param_names.len(),
                actual: tangent.len(),
            });
        }
        validate_finite_slice("tangent", tangent)?;

        self.forward_dual(params, tangent, ws)?;
        self.reverse_dual(ws)?;
        let val = ws.dual_vals[self.output_node].val;
        Ok((val, &ws.grad, &ws.hvp_out))
    }

    /// Evaluate objective value, exact gradient, and exact symmetrized $p \times p$
    /// Hessian matrix $\nabla^2 f(x)$ via $p$ Forward-over-Reverse HVP sweeps.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`CompiledGraph::eval_value`] or [`CompiledGraph::eval_hvp`].
    pub fn eval_hessian(
        &self,
        params: &[f64],
        ws: &mut EvalWorkspace,
    ) -> SoResult<(f64, Vec<f64>, Mat<f64>)> {
        self.validate_call(params, ws)?;
        let p = self.param_names.len();
        if p == 0 {
            let val = self.eval_value(params, ws)?;
            return Ok((val, Vec::new(), Mat::<f64>::zeros(0, 0)));
        }

        let mut tangent = vec![0.0_f64; p];
        let mut grad = vec![0.0_f64; p];
        let mut hess = Mat::<f64>::zeros(p, p);
        let mut val = 0.0_f64;

        for j in 0..p {
            tangent[j] = 1.0;
            let (v, g, hv) = self.eval_hvp(params, &tangent, ws)?;
            if j == 0 {
                val = v;
                grad.copy_from_slice(g);
            }
            for (i, &h_ij) in hv.iter().enumerate() {
                hess[(i, j)] = h_ij;
            }
            tangent[j] = 0.0;
        }

        symmetrize(&mut hess)?;

        Ok((val, grad, hess))
    }

    // -------------------------------------------------------------------------
    // Forward & reverse scalar f64 sweeps (zero heap allocation)
    // -------------------------------------------------------------------------

    fn forward_f64(&self, params: &[f64], ws: &mut EvalWorkspace) -> SoResult<()> {
        let values = &mut ws.values;
        let vec_a = &mut ws.vec_a;
        let chol_l = &mut ws.chol_l;
        let linear_beta = &mut ws.linear_beta;
        let linear_cache = &mut ws.linear_cache;
        let ode_caches = &mut ws.ode_caches;

        for (node_idx, &op) in self.nodes.iter().enumerate() {
            let val = match op {
                CompiledOp::Param(p) => params[p],
                CompiledOp::Const(c) => c,
                CompiledOp::DataSlot(d) => {
                    let v = self.data_values[d];
                    if !v.is_finite() {
                        return Err(SoError::NonFiniteInput {
                            name: self.data_names[d].clone(),
                            index: 0,
                        });
                    }
                    v
                }
                CompiledOp::Neg(a) => -values[a],
                CompiledOp::Square(a) => {
                    let v = values[a];
                    v * v
                }
                CompiledOp::Sqrt(a) => {
                    let v = values[a];
                    if v < 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "sqrt of negative value {v} at node {node_idx}"
                        )));
                    }
                    v.sqrt()
                }
                CompiledOp::Exp(a) => values[a].exp(),
                CompiledOp::Ln(a) => {
                    let v = values[a];
                    if v <= 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "ln of non-positive value {v} at node {node_idx}"
                        )));
                    }
                    v.ln()
                }
                CompiledOp::Ln1p(a) => {
                    let v = values[a];
                    if v <= -1.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "ln_1p of value {v} <= -1 at node {node_idx}"
                        )));
                    }
                    v.ln_1p()
                }
                CompiledOp::PowConst(a, p) => {
                    let v = values[a];
                    if p == 0.0 {
                        1.0
                    } else if p == 1.0 {
                        v
                    } else if p == 2.0 {
                        v * v
                    } else {
                        v.powf(p)
                    }
                }
                CompiledOp::Sin(a) => values[a].sin(),
                CompiledOp::Cos(a) => values[a].cos(),
                CompiledOp::Tanh(a) => values[a].tanh(),
                CompiledOp::Abs(a) => values[a].abs(),
                CompiledOp::Softplus(a) => so_special::softplus(values[a]),
                CompiledOp::Expit(a) => so_special::expit(values[a]),
                CompiledOp::Logit(a) => {
                    let v = values[a];
                    if v <= 0.0 || v >= 1.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "logit argument {v} outside (0, 1) at node {node_idx}"
                        )));
                    }
                    so_special::logit(v)
                }
                CompiledOp::Lgamma(a) => so_special::lgamma(values[a]),
                CompiledOp::LogNdtr(a) => so_special::log_ndtr(values[a]),
                CompiledOp::LogNormSf(a) => so_special::log_norm_sf(values[a]),
                CompiledOp::Add(a, b) => values[a] + values[b],
                CompiledOp::Sub(a, b) => values[a] - values[b],
                CompiledOp::Mul(a, b) => values[a] * values[b],
                CompiledOp::Div(a, b) => {
                    let denom = values[b];
                    if denom == 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "division by zero at node {node_idx}"
                        )));
                    }
                    values[a] / denom
                }
                CompiledOp::Pow(a, b) => values[a].powf(values[b]),
                CompiledOp::Sum { var_start, len } => {
                    let vars = &self.var_pool[var_start..var_start + len];
                    let mut acc = NeumaierSum::new();
                    for &idx in vars {
                        acc.add(values[idx]);
                    }
                    acc.sum()
                }
                CompiledOp::LogSumExp { var_start, len } => {
                    let vars = &self.var_pool[var_start..var_start + len];
                    let mut max_idx = 0usize;
                    let mut max_val = f64::NEG_INFINITY;
                    for (pos, &idx) in vars.iter().enumerate() {
                        let v = values[idx];
                        if v > max_val {
                            max_val = v;
                            max_idx = pos;
                        }
                    }
                    let mut rest = NeumaierSum::new();
                    for (pos, &idx) in vars.iter().enumerate() {
                        if pos != max_idx {
                            rest.add((values[idx] - max_val).exp());
                        }
                    }
                    max_val + rest.sum().ln_1p()
                }
                CompiledOp::Dot {
                    lhs_start,
                    rhs_start,
                    len,
                } => {
                    let lhs = &self.var_pool[lhs_start..lhs_start + len];
                    let rhs = &self.var_pool[rhs_start..rhs_start + len];
                    let mut acc = NeumaierSum::new();
                    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
                        acc.add(values[a] * values[b]);
                    }
                    acc.sum()
                }
                CompiledOp::LinearCombination {
                    var_start,
                    weight_start,
                    len,
                } => {
                    let vars = &self.var_pool[var_start..var_start + len];
                    let weights = &self.f64_pool[weight_start..weight_start + len];
                    let mut acc = NeumaierSum::new();
                    for (&v, &w) in vars.iter().zip(weights.iter()) {
                        acc.add(w * values[v]);
                    }
                    acc.sum()
                }
                CompiledOp::QuadFormInvChol {
                    diff_start,
                    chol_start,
                    dim,
                } => {
                    let diff_vars = &self.var_pool[diff_start..diff_start + dim];
                    let packed = lower_tri_len(dim);
                    let chol = &self.f64_pool[chol_start..chol_start + packed];
                    solve_lower_packed_f64(dim, chol, diff_vars, values, &mut vec_a[..dim])?;
                    let nrm = l2_norm(&vec_a[..dim]);
                    nrm * nrm
                }
                CompiledOp::SymCholeskyLogDet { lower_start, dim } => {
                    let packed = lower_tri_len(dim);
                    let lower_vars = &self.var_pool[lower_start..lower_start + packed];
                    cholesky_factor_packed_f64(dim, lower_vars, values, &mut chol_l[..packed])?;
                    let mut sum_ln = 0.0_f64;
                    for i in 0..dim {
                        sum_ln += chol_l[lower_tri_index(i, i)].ln();
                    }
                    2.0 * sum_ln
                }
                CompiledOp::SymCholeskyQuadForm {
                    lower_start,
                    diff_start,
                    dim,
                } => {
                    let packed = lower_tri_len(dim);
                    let lower_vars = &self.var_pool[lower_start..lower_start + packed];
                    let diff_vars = &self.var_pool[diff_start..diff_start + dim];
                    cholesky_factor_packed_f64(dim, lower_vars, values, &mut chol_l[..packed])?;
                    solve_lower_packed_f64(
                        dim,
                        &chol_l[..packed],
                        diff_vars,
                        values,
                        &mut vec_a[..dim],
                    )?;
                    let nrm = l2_norm(&vec_a[..dim]);
                    nrm * nrm
                }
                CompiledOp::NormalLogpdfSum {
                    mu,
                    sigma,
                    n,
                    y_mean,
                    s_yy,
                } => {
                    let s = values[sigma];
                    if s <= 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "normal_logpdf_sum requires sigma > 0, got {s}"
                        )));
                    }
                    let nf = n as f64;
                    let d = values[mu] - y_mean;
                    let q = s_yy + nf * d * d;
                    let inv_s = 1.0 / s;
                    -nf * (HALF_LN_2PI + s.ln()) - 0.5 * q * inv_s * inv_s
                }
                CompiledOp::LinearNormalLogpdfSum {
                    beta_start,
                    sigma,
                    x_mat_idx,
                    y_start,
                    cache_start,
                    n_obs,
                    n_feat,
                } => {
                    let s = values[sigma];
                    if s <= 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "linear_normal_logpdf_sum requires sigma > 0, got {s}"
                        )));
                    }
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_mat = &self.prevalidated_mats[x_mat_idx];
                    let y_data = &self.f64_pool[y_start..y_start + n_obs];
                    let beta_buf = &mut linear_beta[..n_feat];
                    for (slot, &b_idx) in beta_buf.iter_mut().zip(beta_vars.iter()) {
                        *slot = values[b_idx];
                    }
                    let cache_slice = &mut linear_cache[cache_start..cache_start + n_obs + 1];
                    let (z_cache, q_slot) = cache_slice.split_at_mut(n_obs);
                    gemv_row_major_into(x_mat, beta_buf, z_cache)?;
                    let inv_s = 1.0 / s;
                    let use_mul = inv_s.is_finite() && inv_s >= f64::MIN_POSITIVE;
                    let mut q_acc = NeumaierSum::new();
                    for (slot, &yi) in z_cache.iter_mut().zip(y_data.iter()) {
                        let r = *slot - yi;
                        let z = if use_mul { r * inv_s } else { r / s };
                        *slot = z;
                        q_acc.add(z * z);
                    }
                    let q_z = q_acc.sum();
                    q_slot[0] = q_z;
                    let nf = n_obs as f64;
                    -nf * (HALF_LN_2PI + s.ln()) - 0.5 * q_z
                }
                CompiledOp::LinearBernoulliLogitLogpmfSum {
                    beta_start,
                    x_mat_idx,
                    y_start,
                    cache_start,
                    n_obs,
                    n_feat,
                } => {
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_mat = &self.prevalidated_mats[x_mat_idx];
                    let y_data = &self.f64_pool[y_start..y_start + n_obs];
                    let beta_buf = &mut linear_beta[..n_feat];
                    for (slot, &b_idx) in beta_buf.iter_mut().zip(beta_vars.iter()) {
                        *slot = values[b_idx];
                    }
                    let cache = &mut linear_cache[cache_start..cache_start + n_obs];
                    gemv_row_major_into(x_mat, beta_buf, cache)?;
                    let mut acc = NeumaierSum::new();
                    for (slot, &yi) in cache.iter_mut().zip(y_data.iter()) {
                        let (ll_i, resid_i) = bernoulli_logit_logpmf_and_resid(*slot, yi);
                        acc.add(ll_i);
                        *slot = resid_i;
                    }
                    acc.sum()
                }
                CompiledOp::OdeRk45Solve {
                    ode_idx,
                    cache_idx,
                    y0_start,
                    theta_start,
                    state_dim,
                    param_dim,
                } => {
                    let y0_vars = &self.var_pool[y0_start..y0_start + state_dim];
                    let theta_vars = &self.var_pool[theta_start..theta_start + param_dim];
                    let cache = &mut ode_caches[cache_idx];
                    for (dst, &v_idx) in cache.y0_buf.iter_mut().zip(y0_vars.iter()) {
                        *dst = values[v_idx];
                    }
                    for (dst, &v_idx) in cache.theta_buf.iter_mut().zip(theta_vars.iter()) {
                        *dst = values[v_idx];
                    }
                    ode_rk45_into_cache(&self.ode_specs[ode_idx], cache)?;
                    0.0
                }
                CompiledOp::OdeRk45Extract {
                    solve_node: _,
                    cache_idx,
                    obs_idx,
                    state_idx,
                    state_dim,
                } => ode_caches[cache_idx].y_obs_flat[obs_idx * state_dim + state_idx],
            };

            if !val.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite forward value at compiled node {node_idx}"
                )));
            }
            values[node_idx] = val;
        }
        Ok(())
    }

    fn reverse_f64(&self, ws: &mut EvalWorkspace) -> SoResult<()> {
        ws.adjoints.fill(0.0);
        ws.grad.fill(0.0);
        ws.adjoints[self.output_node] = 1.0;
        for cache in &mut ws.ode_caches {
            cache.y_obs_adj_flat.fill(0.0);
        }

        let values = &ws.values;
        let adjoints = &mut ws.adjoints;
        let grad = &mut ws.grad;
        let vec_a = &mut ws.vec_a;
        let vec_b = &mut ws.vec_b;
        let chol_l = &mut ws.chol_l;
        let chol_l_bar = &mut ws.chol_l_bar;
        let linear_grad = &mut ws.linear_grad;
        let linear_cache = &ws.linear_cache;
        let ode_caches = &mut ws.ode_caches;

        for node_idx in (0..self.nodes.len()).rev() {
            let adj = adjoints[node_idx];
            if adj == 0.0 {
                continue;
            }
            let y = values[node_idx];
            match self.nodes[node_idx] {
                CompiledOp::Param(p) => {
                    grad[p] += adj;
                }
                CompiledOp::Const(_) | CompiledOp::DataSlot(_) => {}
                CompiledOp::Neg(a) => {
                    adjoints[a] -= adj;
                }
                CompiledOp::Square(a) => {
                    adjoints[a] += adj * 2.0 * values[a];
                }
                CompiledOp::Sqrt(a) => {
                    if y == 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "non-finite derivative of sqrt(0) at node {node_idx}"
                        )));
                    }
                    adjoints[a] += adj / (2.0 * y);
                }
                CompiledOp::Exp(a) => {
                    adjoints[a] += adj * y;
                }
                CompiledOp::Ln(a) => {
                    adjoints[a] += adj / values[a];
                }
                CompiledOp::Ln1p(a) => {
                    adjoints[a] += adj / (1.0 + values[a]);
                }
                CompiledOp::PowConst(a, p) => {
                    if p == 1.0 {
                        adjoints[a] += adj;
                    } else if p == 2.0 {
                        adjoints[a] += adj * 2.0 * values[a];
                    } else if p != 0.0 {
                        adjoints[a] += adj * p * values[a].powf(p - 1.0);
                    }
                }
                CompiledOp::Sin(a) => {
                    adjoints[a] += adj * values[a].cos();
                }
                CompiledOp::Cos(a) => {
                    adjoints[a] -= adj * values[a].sin();
                }
                CompiledOp::Tanh(a) => {
                    adjoints[a] += adj * sech_sq(values[a]);
                }
                CompiledOp::Abs(a) => {
                    let va = values[a];
                    if va > 0.0 {
                        adjoints[a] += adj;
                    } else if va < 0.0 {
                        adjoints[a] -= adj;
                    }
                }
                CompiledOp::Softplus(a) => {
                    adjoints[a] += adj * so_special::expit(values[a]);
                }
                CompiledOp::Expit(a) => {
                    adjoints[a] += adj * (y * so_special::expit(-values[a]));
                }
                CompiledOp::Logit(a) => {
                    let va = values[a];
                    adjoints[a] += adj / (va * (1.0 - va));
                }
                CompiledOp::Lgamma(a) => {
                    adjoints[a] += adj * so_special::digamma(values[a]);
                }
                CompiledOp::LogNdtr(a) => {
                    adjoints[a] += adj * log_ndtr_deriv(values[a]);
                }
                CompiledOp::LogNormSf(a) => {
                    adjoints[a] -= adj * log_ndtr_deriv(-values[a]);
                }
                CompiledOp::Add(a, b) => {
                    adjoints[a] += adj;
                    adjoints[b] += adj;
                }
                CompiledOp::Sub(a, b) => {
                    adjoints[a] += adj;
                    adjoints[b] -= adj;
                }
                CompiledOp::Mul(a, b) => {
                    adjoints[a] += adj * values[b];
                    adjoints[b] += adj * values[a];
                }
                CompiledOp::Div(a, b) => {
                    let vb = values[b];
                    adjoints[a] += adj / vb;
                    adjoints[b] -= adj * (y / vb);
                }
                CompiledOp::Pow(a, b) => {
                    let va = values[a];
                    let vb = values[b];
                    if vb != 0.0 {
                        adjoints[a] += adj * vb * va.powf(vb - 1.0);
                    }
                    if !(y == 0.0 && va == 0.0) {
                        adjoints[b] += adj * y * va.ln();
                    }
                }
                CompiledOp::Sum { var_start, len } => {
                    for &idx in &self.var_pool[var_start..var_start + len] {
                        adjoints[idx] += adj;
                    }
                }
                CompiledOp::LogSumExp { var_start, len } => {
                    for &idx in &self.var_pool[var_start..var_start + len] {
                        adjoints[idx] += adj * (values[idx] - y).exp();
                    }
                }
                CompiledOp::Dot {
                    lhs_start,
                    rhs_start,
                    len,
                } => {
                    let lhs = &self.var_pool[lhs_start..lhs_start + len];
                    let rhs = &self.var_pool[rhs_start..rhs_start + len];
                    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
                        adjoints[a] += adj * values[b];
                        adjoints[b] += adj * values[a];
                    }
                }
                CompiledOp::LinearCombination {
                    var_start,
                    weight_start,
                    len,
                } => {
                    let vars = &self.var_pool[var_start..var_start + len];
                    let weights = &self.f64_pool[weight_start..weight_start + len];
                    for (&v, &w) in vars.iter().zip(weights.iter()) {
                        adjoints[v] += adj * w;
                    }
                }
                CompiledOp::QuadFormInvChol {
                    diff_start,
                    chol_start,
                    dim,
                } => {
                    let diff_vars = &self.var_pool[diff_start..diff_start + dim];
                    let packed = lower_tri_len(dim);
                    let chol = &self.f64_pool[chol_start..chol_start + packed];
                    solve_lower_packed_f64(dim, chol, diff_vars, values, &mut vec_a[..dim])?;
                    vec_b[..dim].copy_from_slice(&vec_a[..dim]);
                    trsv_packed_lower_t_in_place(dim, chol, &mut vec_b[..dim])?;
                    let two_adj = 2.0 * adj;
                    for (&v_idx, &wi) in diff_vars.iter().zip(vec_b[..dim].iter()) {
                        adjoints[v_idx] += two_adj * wi;
                    }
                }
                CompiledOp::SymCholeskyLogDet { lower_start, dim } => {
                    let packed = lower_tri_len(dim);
                    let lower_vars = &self.var_pool[lower_start..lower_start + packed];
                    cholesky_factor_packed_f64(dim, lower_vars, values, &mut chol_l[..packed])?;
                    chol_l_bar[..packed].fill(0.0);
                    let two_adj = 2.0 * adj;
                    for i in 0..dim {
                        let diag_idx = lower_tri_index(i, i);
                        chol_l_bar[diag_idx] = two_adj / chol_l[diag_idx];
                    }
                    cholesky_pullback_packed_f64(
                        dim,
                        &chol_l[..packed],
                        &mut chol_l_bar[..packed],
                        lower_vars,
                        adjoints,
                    );
                }
                CompiledOp::SymCholeskyQuadForm {
                    lower_start,
                    diff_start,
                    dim,
                } => {
                    let packed = lower_tri_len(dim);
                    let lower_vars = &self.var_pool[lower_start..lower_start + packed];
                    let diff_vars = &self.var_pool[diff_start..diff_start + dim];
                    cholesky_factor_packed_f64(dim, lower_vars, values, &mut chol_l[..packed])?;
                    solve_lower_packed_f64(
                        dim,
                        &chol_l[..packed],
                        diff_vars,
                        values,
                        &mut vec_a[..dim],
                    )?;
                    let two_adj = 2.0 * adj;
                    for (slot, &zi) in vec_b[..dim].iter_mut().zip(vec_a[..dim].iter()) {
                        *slot = two_adj * zi;
                    }
                    trsv_packed_lower_t_in_place(dim, &chol_l[..packed], &mut vec_b[..dim])?;
                    for (&v_idx, &ui) in diff_vars.iter().zip(vec_b[..dim].iter()) {
                        adjoints[v_idx] += ui;
                    }
                    for (i, &ui) in vec_b.iter().enumerate().take(dim) {
                        let row_i = i * (i + 1) / 2;
                        for (j, &zj) in vec_a.iter().enumerate().take(i + 1) {
                            chol_l_bar[row_i + j] = -(ui * zj);
                        }
                    }
                    cholesky_pullback_packed_f64(
                        dim,
                        &chol_l[..packed],
                        &mut chol_l_bar[..packed],
                        lower_vars,
                        adjoints,
                    );
                }
                CompiledOp::NormalLogpdfSum {
                    mu,
                    sigma,
                    n,
                    y_mean,
                    s_yy,
                } => {
                    let nf = n as f64;
                    let d = values[mu] - y_mean;
                    let q = s_yy + nf * d * d;
                    let inv_s = 1.0 / values[sigma];
                    let inv_s2 = inv_s * inv_s;
                    adjoints[mu] -= adj * nf * d * inv_s2;
                    adjoints[sigma] += adj * (-nf + q * inv_s2) * inv_s;
                }
                CompiledOp::LinearNormalLogpdfSum {
                    beta_start,
                    sigma,
                    x_mat_idx,
                    y_start: _,
                    cache_start,
                    n_obs,
                    n_feat,
                } => {
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_mat = &self.prevalidated_mats[x_mat_idx];
                    let z_cache = &linear_cache[cache_start..cache_start + n_obs];
                    let q_z = linear_cache[cache_start + n_obs];
                    let nf = n_obs as f64;
                    let s = values[sigma];
                    let inv_s_adj = adj / s;
                    let grad_buf = &mut linear_grad[..n_feat];
                    if inv_s_adj.is_finite() && (inv_s_adj != 0.0 || adj == 0.0) {
                        gemv_row_major_t_into(x_mat, -inv_s_adj, z_cache, grad_buf)?;
                        for (&b_idx, &g) in beta_vars.iter().zip(grad_buf.iter()) {
                            adjoints[b_idx] += g;
                        }
                        adjoints[sigma] += inv_s_adj * (-nf + q_z);
                    } else {
                        gemv_row_major_t_into(x_mat, -adj, z_cache, grad_buf)?;
                        for (&b_idx, &g) in beta_vars.iter().zip(grad_buf.iter()) {
                            adjoints[b_idx] += g / s;
                        }
                        adjoints[sigma] += (adj * (-nf + q_z)) / s;
                    }
                }
                CompiledOp::LinearBernoulliLogitLogpmfSum {
                    beta_start,
                    x_mat_idx,
                    y_start: _,
                    cache_start,
                    n_obs,
                    n_feat,
                } => {
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_mat = &self.prevalidated_mats[x_mat_idx];
                    let resid_cache = &linear_cache[cache_start..cache_start + n_obs];
                    let grad_buf = &mut linear_grad[..n_feat];
                    gemv_row_major_t_into(x_mat, adj, resid_cache, grad_buf)?;
                    for (&b_idx, &g) in beta_vars.iter().zip(grad_buf.iter()) {
                        adjoints[b_idx] += g;
                    }
                }
                CompiledOp::OdeRk45Extract {
                    solve_node,
                    cache_idx,
                    obs_idx,
                    state_idx,
                    state_dim,
                } => {
                    ode_caches[cache_idx].y_obs_adj_flat[obs_idx * state_dim + state_idx] += adj;
                    adjoints[solve_node] = 1.0;
                }
                CompiledOp::OdeRk45Solve {
                    ode_idx,
                    cache_idx,
                    y0_start,
                    theta_start,
                    state_dim,
                    param_dim,
                } => {
                    let cache = &mut ode_caches[cache_idx];
                    ode_rk45_adjoint_from_cache(&self.ode_specs[ode_idx], cache)?;
                    let y0_vars = &self.var_pool[y0_start..y0_start + state_dim];
                    let theta_vars = &self.var_pool[theta_start..theta_start + param_dim];
                    for (&v_idx, &g) in y0_vars.iter().zip(cache.grad_y0_buf.iter()) {
                        adjoints[v_idx] += g;
                    }
                    for (&v_idx, &g) in theta_vars.iter().zip(cache.grad_theta_buf.iter()) {
                        adjoints[v_idx] += g;
                    }
                }
            }
        }

        for (idx, &g) in grad.iter().enumerate() {
            if !g.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite gradient entry at parameter index {idx}"
                )));
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Forward-over-Reverse Dual sweeps for exact HVP (zero heap allocation)
    // -------------------------------------------------------------------------

    fn forward_dual(
        &self,
        params: &[f64],
        tangent: &[f64],
        ws: &mut EvalWorkspace,
    ) -> SoResult<()> {
        let dvals = &mut ws.dual_vals;
        let dvec_a = &mut ws.dual_vec_a;
        let dchol_l = &mut ws.dual_chol_l;
        let lin_beta_val = &mut ws.linear_beta;
        let lin_beta_deriv = &mut ws.linear_grad;
        let dual_lin_val = &mut ws.dual_lin_val;
        let dual_lin_deriv = &mut ws.dual_lin_deriv;

        for (node_idx, &op) in self.nodes.iter().enumerate() {
            let val = match op {
                CompiledOp::Param(p) => Dual::new(params[p], tangent[p]),
                CompiledOp::Const(c) => Dual::constant(c),
                CompiledOp::DataSlot(d) => {
                    let v = self.data_values[d];
                    if !v.is_finite() {
                        return Err(SoError::NonFiniteInput {
                            name: self.data_names[d].clone(),
                            index: 0,
                        });
                    }
                    Dual::constant(v)
                }
                CompiledOp::Neg(a) => -dvals[a],
                CompiledOp::Square(a) => dvals[a].square(),
                CompiledOp::Sqrt(a) => {
                    let da = dvals[a];
                    if da.val < 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "sqrt of negative value {} at node {node_idx}",
                            da.val
                        )));
                    }
                    da.sqrt()
                }
                CompiledOp::Exp(a) => dvals[a].exp(),
                CompiledOp::Ln(a) => {
                    let da = dvals[a];
                    if da.val <= 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "ln of non-positive value {} at node {node_idx}",
                            da.val
                        )));
                    }
                    da.ln()
                }
                CompiledOp::Ln1p(a) => {
                    let da = dvals[a];
                    if da.val <= -1.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "ln_1p of value {} <= -1 at node {node_idx}",
                            da.val
                        )));
                    }
                    da.ln_1p()
                }
                CompiledOp::PowConst(a, p) => dvals[a].powf(p),
                CompiledOp::Sin(a) => dvals[a].sin(),
                CompiledOp::Cos(a) => dvals[a].cos(),
                CompiledOp::Tanh(a) => dvals[a].tanh(),
                CompiledOp::Abs(a) => dvals[a].abs(),
                CompiledOp::Softplus(a) => dvals[a].softplus(),
                CompiledOp::Expit(a) => dvals[a].expit(),
                CompiledOp::Logit(a) => {
                    let da = dvals[a];
                    if da.val <= 0.0 || da.val >= 1.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "logit argument {} outside (0, 1) at node {node_idx}",
                            da.val
                        )));
                    }
                    da.logit()
                }
                CompiledOp::Lgamma(a) => dvals[a].lgamma(),
                CompiledOp::LogNdtr(a) => dvals[a].log_ndtr(),
                CompiledOp::LogNormSf(a) => dvals[a].log_norm_sf(),
                CompiledOp::Add(a, b) => dvals[a] + dvals[b],
                CompiledOp::Sub(a, b) => dvals[a] - dvals[b],
                CompiledOp::Mul(a, b) => dvals[a] * dvals[b],
                CompiledOp::Div(a, b) => {
                    let db = dvals[b];
                    if db.val == 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "division by zero at node {node_idx}"
                        )));
                    }
                    dvals[a] / db
                }
                CompiledOp::Pow(a, b) => dvals[a].pow(dvals[b]),
                CompiledOp::Sum { var_start, len } => {
                    let mut acc = Dual::constant(0.0);
                    for &idx in &self.var_pool[var_start..var_start + len] {
                        acc += dvals[idx];
                    }
                    acc
                }
                CompiledOp::LogSumExp { var_start, len } => {
                    let vars = &self.var_pool[var_start..var_start + len];
                    let mut max_val = f64::NEG_INFINITY;
                    for &idx in vars {
                        if dvals[idx].val > max_val {
                            max_val = dvals[idx].val;
                        }
                    }
                    let mut sum_exp = Dual::constant(0.0);
                    for &idx in vars {
                        sum_exp += (dvals[idx] - max_val).exp();
                    }
                    Dual::constant(max_val) + sum_exp.ln()
                }
                CompiledOp::Dot {
                    lhs_start,
                    rhs_start,
                    len,
                } => {
                    let lhs = &self.var_pool[lhs_start..lhs_start + len];
                    let rhs = &self.var_pool[rhs_start..rhs_start + len];
                    let mut acc = Dual::constant(0.0);
                    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
                        acc += dvals[a] * dvals[b];
                    }
                    acc
                }
                CompiledOp::LinearCombination {
                    var_start,
                    weight_start,
                    len,
                } => {
                    let vars = &self.var_pool[var_start..var_start + len];
                    let weights = &self.f64_pool[weight_start..weight_start + len];
                    let mut acc = Dual::constant(0.0);
                    for (&v, &w) in vars.iter().zip(weights.iter()) {
                        acc += dvals[v] * w;
                    }
                    acc
                }
                CompiledOp::QuadFormInvChol {
                    diff_start,
                    chol_start,
                    dim,
                } => {
                    let diff_vars = &self.var_pool[diff_start..diff_start + dim];
                    let packed = lower_tri_len(dim);
                    let chol = &self.f64_pool[chol_start..chol_start + packed];
                    solve_lower_const_chol_dual(dim, chol, diff_vars, dvals, &mut dvec_a[..dim]);
                    let mut acc = Dual::constant(0.0);
                    for &zi in &dvec_a[..dim] {
                        acc += zi.square();
                    }
                    acc
                }
                CompiledOp::SymCholeskyLogDet { lower_start, dim } => {
                    let packed = lower_tri_len(dim);
                    let lower_vars = &self.var_pool[lower_start..lower_start + packed];
                    cholesky_factor_packed_dual(dim, lower_vars, dvals, &mut dchol_l[..packed])?;
                    let mut sum_ln = Dual::constant(0.0);
                    for i in 0..dim {
                        sum_ln += dchol_l[lower_tri_index(i, i)].ln();
                    }
                    sum_ln * 2.0
                }
                CompiledOp::SymCholeskyQuadForm {
                    lower_start,
                    diff_start,
                    dim,
                } => {
                    let packed = lower_tri_len(dim);
                    let lower_vars = &self.var_pool[lower_start..lower_start + packed];
                    let diff_vars = &self.var_pool[diff_start..diff_start + dim];
                    cholesky_factor_packed_dual(dim, lower_vars, dvals, &mut dchol_l[..packed])?;
                    solve_lower_dual_chol_dual(
                        dim,
                        &dchol_l[..packed],
                        diff_vars,
                        dvals,
                        &mut dvec_a[..dim],
                    );
                    let mut acc = Dual::constant(0.0);
                    for &zi in &dvec_a[..dim] {
                        acc += zi.square();
                    }
                    acc
                }
                CompiledOp::NormalLogpdfSum {
                    mu,
                    sigma,
                    n,
                    y_mean,
                    s_yy,
                } => {
                    let s = dvals[sigma];
                    if s.val <= 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "normal_logpdf_sum requires sigma > 0, got {}",
                            s.val
                        )));
                    }
                    let nf = n as f64;
                    let d = dvals[mu] - y_mean;
                    let q = d.square() * nf + s_yy;
                    let inv_s = s.recip();
                    let inv_s2 = inv_s.square();
                    -(s.ln() + HALF_LN_2PI) * nf - q * inv_s2 * 0.5
                }
                CompiledOp::LinearNormalLogpdfSum {
                    beta_start,
                    sigma,
                    x_mat_idx,
                    y_start,
                    cache_start,
                    n_obs,
                    n_feat,
                } => {
                    let s = dvals[sigma];
                    if s.val <= 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "linear_normal_logpdf_sum requires sigma > 0, got {}",
                            s.val
                        )));
                    }
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_mat = &self.prevalidated_mats[x_mat_idx];
                    let y_data = &self.f64_pool[y_start..y_start + n_obs];
                    let bv = &mut lin_beta_val[..n_feat];
                    let bd = &mut lin_beta_deriv[..n_feat];
                    for ((sv, sd), &b_idx) in bv.iter_mut().zip(bd.iter_mut()).zip(beta_vars.iter())
                    {
                        let db = dvals[b_idx];
                        *sv = db.val;
                        *sd = db.deriv;
                    }
                    let (zv_cache, qv_slot) =
                        dual_lin_val[cache_start..cache_start + n_obs + 1].split_at_mut(n_obs);
                    let (zd_cache, qd_slot) =
                        dual_lin_deriv[cache_start..cache_start + n_obs + 1].split_at_mut(n_obs);
                    gemv_row_major_into(x_mat, bv, zv_cache)?;
                    if bd.iter().all(|&v| v == 0.0) {
                        zd_cache.fill(0.0);
                    } else {
                        gemv_row_major_into(x_mat, bd, zd_cache)?;
                    }
                    let inv_sv = 1.0 / s.val;
                    let use_mul = inv_sv.is_finite() && inv_sv >= f64::MIN_POSITIVE;
                    let mut q_val = NeumaierSum::new();
                    let mut q_deriv = NeumaierSum::new();
                    for ((pv, pd), &yi) in zv_cache
                        .iter_mut()
                        .zip(zd_cache.iter_mut())
                        .zip(y_data.iter())
                    {
                        let rv = *pv - yi;
                        let rd = *pd;
                        let (zv, zd) = if use_mul {
                            let zv = rv * inv_sv;
                            let zd = (rd - zv * s.deriv) * inv_sv;
                            (zv, zd)
                        } else {
                            let zv = rv / s.val;
                            let zd = (rd - zv * s.deriv) / s.val;
                            (zv, zd)
                        };
                        *pv = zv;
                        *pd = zd;
                        q_val.add(zv * zv);
                        q_deriv.add(2.0 * zv * zd);
                    }
                    let q_z = Dual::new(q_val.sum(), q_deriv.sum());
                    qv_slot[0] = q_z.val;
                    qd_slot[0] = q_z.deriv;
                    let nf = n_obs as f64;
                    -(s.ln() + HALF_LN_2PI) * nf - q_z * 0.5
                }
                CompiledOp::LinearBernoulliLogitLogpmfSum {
                    beta_start,
                    x_mat_idx,
                    y_start,
                    cache_start,
                    n_obs,
                    n_feat,
                } => {
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_mat = &self.prevalidated_mats[x_mat_idx];
                    let y_data = &self.f64_pool[y_start..y_start + n_obs];
                    let bv = &mut lin_beta_val[..n_feat];
                    let bd = &mut lin_beta_deriv[..n_feat];
                    for ((sv, sd), &b_idx) in bv.iter_mut().zip(bd.iter_mut()).zip(beta_vars.iter())
                    {
                        let db = dvals[b_idx];
                        *sv = db.val;
                        *sd = db.deriv;
                    }
                    let eta_v = &mut dual_lin_val[cache_start..cache_start + n_obs];
                    let eta_d = &mut dual_lin_deriv[cache_start..cache_start + n_obs];
                    gemv_row_major_into(x_mat, bv, eta_v)?;
                    if bd.iter().all(|&v| v == 0.0) {
                        eta_d.fill(0.0);
                    } else {
                        gemv_row_major_into(x_mat, bd, eta_d)?;
                    }
                    let mut ll_val = NeumaierSum::new();
                    let mut ll_deriv = NeumaierSum::new();
                    for ((sv, sd), &yi) in eta_v.iter_mut().zip(eta_d.iter_mut()).zip(y_data.iter())
                    {
                        let (ll_i, resid_i) =
                            bernoulli_logit_logpmf_and_resid_dual(Dual::new(*sv, *sd), yi);
                        ll_val.add(ll_i.val);
                        ll_deriv.add(ll_i.deriv);
                        *sv = resid_i.val;
                        *sd = resid_i.deriv;
                    }
                    Dual::new(ll_val.sum(), ll_deriv.sum())
                }
                CompiledOp::OdeRk45Solve { .. } | CompiledOp::OdeRk45Extract { .. } => {
                    return Err(SoError::UnsupportedOperation(
                        "second-order HVP/Hessian through GraphBuilder::ode_rk45 is not supported; use eval_value_and_grad or ode_rk45_forward_sens"
                            .to_owned(),
                    ));
                }
            };

            if !val.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite dual forward value at compiled node {node_idx}"
                )));
            }
            dvals[node_idx] = val;
        }
        Ok(())
    }

    fn reverse_dual(&self, ws: &mut EvalWorkspace) -> SoResult<()> {
        ws.dual_adjs.fill(Dual::constant(0.0));
        ws.grad.fill(0.0);
        ws.hvp_out.fill(0.0);
        ws.dual_adjs[self.output_node] = Dual::constant(1.0);

        let dvals = &ws.dual_vals;
        let dadjs = &mut ws.dual_adjs;
        let grad = &mut ws.grad;
        let hvp_out = &mut ws.hvp_out;
        let dvec_a = &mut ws.dual_vec_a;
        let dvec_b = &mut ws.dual_vec_b;
        let dchol_l = &mut ws.dual_chol_l;
        let dchol_l_bar = &mut ws.dual_chol_l_bar;
        let lin_grad_val = &mut ws.linear_beta;
        let lin_grad_deriv = &mut ws.linear_grad;
        let dual_lin_val = &ws.dual_lin_val;
        let dual_lin_deriv = &ws.dual_lin_deriv;

        for node_idx in (0..self.nodes.len()).rev() {
            let adj = dadjs[node_idx];
            if adj.val == 0.0 && adj.deriv == 0.0 {
                continue;
            }
            let dy = dvals[node_idx];
            match self.nodes[node_idx] {
                CompiledOp::Param(p) => {
                    grad[p] += adj.val;
                    hvp_out[p] += adj.deriv;
                }
                CompiledOp::Const(_) | CompiledOp::DataSlot(_) => {}
                CompiledOp::Neg(a) => {
                    dadjs[a] -= adj;
                }
                CompiledOp::Square(a) => {
                    dadjs[a] += adj * (dvals[a] * 2.0);
                }
                CompiledOp::Sqrt(a) => {
                    if dy.val == 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "non-finite derivative of sqrt(0) at node {node_idx}"
                        )));
                    }
                    dadjs[a] += adj / (dy * 2.0);
                }
                CompiledOp::Exp(a) => {
                    dadjs[a] += adj * dy;
                }
                CompiledOp::Ln(a) => {
                    dadjs[a] += adj / dvals[a];
                }
                CompiledOp::Ln1p(a) => {
                    dadjs[a] += adj / (dvals[a] + 1.0);
                }
                CompiledOp::PowConst(a, p) => {
                    if p == 1.0 {
                        dadjs[a] += adj;
                    } else if p == 2.0 {
                        dadjs[a] += adj * (dvals[a] * 2.0);
                    } else if p != 0.0 {
                        dadjs[a] += adj * (dvals[a].powf(p - 1.0) * p);
                    }
                }
                CompiledOp::Sin(a) => {
                    dadjs[a] += adj * dvals[a].cos();
                }
                CompiledOp::Cos(a) => {
                    dadjs[a] -= adj * dvals[a].sin();
                }
                CompiledOp::Tanh(a) => {
                    let da = dvals[a];
                    let s2 = sech_sq(da.val);
                    let d_sech2 = Dual::new(s2, -2.0 * dy.val * s2 * da.deriv);
                    dadjs[a] += adj * d_sech2;
                }
                CompiledOp::Abs(a) => {
                    let va = dvals[a].val;
                    if va > 0.0 {
                        dadjs[a] += adj;
                    } else if va < 0.0 {
                        dadjs[a] -= adj;
                    }
                }
                CompiledOp::Softplus(a) => {
                    dadjs[a] += adj * dvals[a].expit();
                }
                CompiledOp::Expit(a) => {
                    dadjs[a] += adj * (dy * (-dvals[a]).expit());
                }
                CompiledOp::Logit(a) => {
                    let da = dvals[a];
                    dadjs[a] += adj / (da * (1.0 - da));
                }
                CompiledOp::Lgamma(a) => {
                    dadjs[a] += adj * dvals[a].digamma();
                }
                CompiledOp::LogNdtr(a) => {
                    let da = dvals[a];
                    let r = Dual::new(log_ndtr_deriv(da.val), log_ndtr_deriv2(da.val) * da.deriv);
                    dadjs[a] += adj * r;
                }
                CompiledOp::LogNormSf(a) => {
                    let da = dvals[a];
                    let r = Dual::new(
                        -log_ndtr_deriv(-da.val),
                        log_ndtr_deriv2(-da.val) * da.deriv,
                    );
                    dadjs[a] += adj * r;
                }
                CompiledOp::Add(a, b) => {
                    dadjs[a] += adj;
                    dadjs[b] += adj;
                }
                CompiledOp::Sub(a, b) => {
                    dadjs[a] += adj;
                    dadjs[b] -= adj;
                }
                CompiledOp::Mul(a, b) => {
                    dadjs[a] += adj * dvals[b];
                    dadjs[b] += adj * dvals[a];
                }
                CompiledOp::Div(a, b) => {
                    let inv_b = dvals[b].recip();
                    dadjs[a] += adj * inv_b;
                    dadjs[b] -= adj * (dy * inv_b);
                }
                CompiledOp::Pow(a, b) => {
                    let da = dvals[a];
                    let db = dvals[b];
                    if db.val != 0.0 || db.deriv != 0.0 {
                        dadjs[a] += adj * (db * da.pow(db - 1.0));
                    }
                    if !(dy.val == 0.0 && dy.deriv == 0.0 && da.val == 0.0) {
                        dadjs[b] += adj * (dy * da.ln());
                    }
                }
                CompiledOp::Sum { var_start, len } => {
                    for &idx in &self.var_pool[var_start..var_start + len] {
                        dadjs[idx] += adj;
                    }
                }
                CompiledOp::LogSumExp { var_start, len } => {
                    for &idx in &self.var_pool[var_start..var_start + len] {
                        dadjs[idx] += adj * (dvals[idx] - dy).exp();
                    }
                }
                CompiledOp::Dot {
                    lhs_start,
                    rhs_start,
                    len,
                } => {
                    let lhs = &self.var_pool[lhs_start..lhs_start + len];
                    let rhs = &self.var_pool[rhs_start..rhs_start + len];
                    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
                        dadjs[a] += adj * dvals[b];
                        dadjs[b] += adj * dvals[a];
                    }
                }
                CompiledOp::LinearCombination {
                    var_start,
                    weight_start,
                    len,
                } => {
                    let vars = &self.var_pool[var_start..var_start + len];
                    let weights = &self.f64_pool[weight_start..weight_start + len];
                    for (&v, &w) in vars.iter().zip(weights.iter()) {
                        dadjs[v] += adj * w;
                    }
                }
                CompiledOp::QuadFormInvChol {
                    diff_start,
                    chol_start,
                    dim,
                } => {
                    let diff_vars = &self.var_pool[diff_start..diff_start + dim];
                    let packed = lower_tri_len(dim);
                    let chol = &self.f64_pool[chol_start..chol_start + packed];
                    solve_lower_const_chol_dual(dim, chol, diff_vars, dvals, &mut dvec_a[..dim]);
                    dvec_b[..dim].copy_from_slice(&dvec_a[..dim]);
                    solve_lower_transpose_const_chol_dual(dim, chol, &mut dvec_b[..dim]);
                    let two_adj = adj * 2.0;
                    for (&v_idx, &wi) in diff_vars.iter().zip(dvec_b[..dim].iter()) {
                        dadjs[v_idx] += two_adj * wi;
                    }
                }
                CompiledOp::SymCholeskyLogDet { lower_start, dim } => {
                    let packed = lower_tri_len(dim);
                    let lower_vars = &self.var_pool[lower_start..lower_start + packed];
                    cholesky_factor_packed_dual(dim, lower_vars, dvals, &mut dchol_l[..packed])?;
                    dchol_l_bar[..packed].fill(Dual::constant(0.0));
                    let two_adj = adj * 2.0;
                    for i in 0..dim {
                        let diag_idx = lower_tri_index(i, i);
                        dchol_l_bar[diag_idx] = two_adj / dchol_l[diag_idx];
                    }
                    cholesky_pullback_packed_dual(
                        dim,
                        &dchol_l[..packed],
                        &mut dchol_l_bar[..packed],
                        lower_vars,
                        dadjs,
                    );
                }
                CompiledOp::SymCholeskyQuadForm {
                    lower_start,
                    diff_start,
                    dim,
                } => {
                    let packed = lower_tri_len(dim);
                    let lower_vars = &self.var_pool[lower_start..lower_start + packed];
                    let diff_vars = &self.var_pool[diff_start..diff_start + dim];
                    cholesky_factor_packed_dual(dim, lower_vars, dvals, &mut dchol_l[..packed])?;
                    solve_lower_dual_chol_dual(
                        dim,
                        &dchol_l[..packed],
                        diff_vars,
                        dvals,
                        &mut dvec_a[..dim],
                    );
                    let two_adj = adj * 2.0;
                    for (slot, &zi) in dvec_b[..dim].iter_mut().zip(dvec_a[..dim].iter()) {
                        *slot = two_adj * zi;
                    }
                    solve_lower_transpose_dual_chol_dual(
                        dim,
                        &dchol_l[..packed],
                        &mut dvec_b[..dim],
                    );
                    for (&v_idx, &ui) in diff_vars.iter().zip(dvec_b[..dim].iter()) {
                        dadjs[v_idx] += ui;
                    }
                    for (i, &ui) in dvec_b.iter().enumerate().take(dim) {
                        let row_i = i * (i + 1) / 2;
                        for (j, &zj) in dvec_a.iter().enumerate().take(i + 1) {
                            dchol_l_bar[row_i + j] = -(ui * zj);
                        }
                    }
                    cholesky_pullback_packed_dual(
                        dim,
                        &dchol_l[..packed],
                        &mut dchol_l_bar[..packed],
                        lower_vars,
                        dadjs,
                    );
                }
                CompiledOp::NormalLogpdfSum {
                    mu,
                    sigma,
                    n,
                    y_mean,
                    s_yy,
                } => {
                    let nf = n as f64;
                    let d = dvals[mu] - y_mean;
                    let q = d.square() * nf + s_yy;
                    let inv_s = dvals[sigma].recip();
                    let inv_s2 = inv_s.square();
                    dadjs[mu] -= adj * d * inv_s2 * nf;
                    dadjs[sigma] += adj * (q * inv_s2 - nf) * inv_s;
                }
                CompiledOp::LinearNormalLogpdfSum {
                    beta_start,
                    sigma,
                    x_mat_idx,
                    y_start: _,
                    cache_start,
                    n_obs,
                    n_feat,
                } => {
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_mat = &self.prevalidated_mats[x_mat_idx];
                    let zv = &dual_lin_val[cache_start..cache_start + n_obs];
                    let zd = &dual_lin_deriv[cache_start..cache_start + n_obs];
                    let q_z = Dual::new(
                        dual_lin_val[cache_start + n_obs],
                        dual_lin_deriv[cache_start + n_obs],
                    );
                    let nf = n_obs as f64;
                    let s = dvals[sigma];
                    let inv_sv = 1.0 / s.val;
                    let gv = &mut lin_grad_val[..n_feat];
                    let gd = &mut lin_grad_deriv[..n_feat];
                    let need_gd = adj.val != 0.0 && !zd.iter().all(|&v| v == 0.0);
                    if inv_sv.is_finite() && inv_sv >= f64::MIN_POSITIVE {
                        gemv_row_major_t_into(x_mat, inv_sv, zv, gv)?;
                        if need_gd {
                            gemv_row_major_t_into(x_mat, inv_sv, zd, gd)?;
                        } else {
                            gd.fill(0.0);
                        }
                        let s_ratio = s.deriv * inv_sv;
                        for ((&b_idx, &g_v), &g_d) in beta_vars.iter().zip(gv.iter()).zip(gd.iter())
                        {
                            let q_j = Dual::new(g_v, g_d - g_v * s_ratio);
                            dadjs[b_idx] -= adj * q_j;
                        }
                    } else {
                        gemv_row_major_t_into(x_mat, 1.0, zv, gv)?;
                        if need_gd {
                            gemv_row_major_t_into(x_mat, 1.0, zd, gd)?;
                        } else {
                            gd.fill(0.0);
                        }
                        for ((&b_idx, &g_v), &g_d) in beta_vars.iter().zip(gv.iter()).zip(gd.iter())
                        {
                            let g_dual = Dual::new(g_v, g_d);
                            let q_j = g_dual / s;
                            let contrib = if q_j.is_finite() {
                                adj * q_j
                            } else {
                                (adj * g_dual) / s
                            };
                            dadjs[b_idx] -= contrib;
                        }
                    }
                    dadjs[sigma] += (adj * (q_z - nf)) / s;
                }
                CompiledOp::LinearBernoulliLogitLogpmfSum {
                    beta_start,
                    x_mat_idx,
                    y_start: _,
                    cache_start,
                    n_obs,
                    n_feat,
                } => {
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_mat = &self.prevalidated_mats[x_mat_idx];
                    let rv = &dual_lin_val[cache_start..cache_start + n_obs];
                    let rd = &dual_lin_deriv[cache_start..cache_start + n_obs];
                    let gv = &mut lin_grad_val[..n_feat];
                    let gd = &mut lin_grad_deriv[..n_feat];
                    gemv_row_major_t_into(x_mat, 1.0, rv, gv)?;
                    if adj.val != 0.0 && !rd.iter().all(|&v| v == 0.0) {
                        gemv_row_major_t_into(x_mat, 1.0, rd, gd)?;
                    } else {
                        gd.fill(0.0);
                    }
                    for ((&b_idx, &g_v), &g_d) in beta_vars.iter().zip(gv.iter()).zip(gd.iter()) {
                        dadjs[b_idx] += Dual::new(adj.val * g_v, adj.deriv * g_v + adj.val * g_d);
                    }
                }
                CompiledOp::OdeRk45Solve { .. } | CompiledOp::OdeRk45Extract { .. } => {
                    return Err(SoError::UnsupportedOperation(
                        "second-order HVP/Hessian through GraphBuilder::ode_rk45 is not supported; use eval_value_and_grad or ode_rk45_forward_sens"
                            .to_owned(),
                    ));
                }
            }
        }

        for (idx, (&g, &h)) in grad.iter().zip(hvp_out.iter()).enumerate() {
            if !g.is_finite() || !h.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite gradient or HVP entry at parameter index {idx}"
                )));
            }
        }
        Ok(())
    }
}

// =============================================================================
// Fused linear-GLM zero-allocation GEMV & link kernels (f64 & Dual)
// =============================================================================

/// Single-`exp`, branch-minimized, cancellation-free evaluation of both
/// `ll_i = y_i * eta - softplus(eta)` and `resid_i = y_i - expit(eta)`.
#[inline]
fn bernoulli_logit_logpmf_and_resid(eta: f64, y: f64) -> (f64, f64) {
    let a = eta.abs();
    let (sp_tail, q) = if a > 37.0 {
        if a > 746.0 {
            (0.0, 0.0)
        } else {
            let e = (-a).exp();
            // For |eta| > 37, exp(-|eta|) < f64::EPSILON / 2, so ln_1p(e) == e
            // and e / (1 + e) == e to 0 ULP.
            (e, e)
        }
    } else {
        let e = (-a).exp();
        (e.ln_1p(), e / (1.0 + e))
    };
    let non_neg = eta >= 0.0;
    let coeff = if non_neg { y - 1.0 } else { y };
    let ll_i = coeff * eta - sp_tail;
    let resid_i = if non_neg { coeff + q } else { coeff - q };
    (ll_i, resid_i)
}

/// Dual-number counterpart of [`bernoulli_logit_logpmf_and_resid`] computing both
/// `y * eta - softplus(eta)` and `y - expit(eta)` from a single `exp(-|eta.val|)`.
#[inline]
fn bernoulli_logit_logpmf_and_resid_dual(eta: Dual, y: f64) -> (Dual, Dual) {
    let a = eta.val.abs();
    let (sp_tail, q, pq) = if a > 37.0 {
        if a > 746.0 {
            (0.0, 0.0, 0.0)
        } else {
            let e = (-a).exp();
            // For |eta| > 37, 1 + e == 1 to 0 ULP, so e / (1 + e)^2 == e.
            (e, e, e)
        }
    } else {
        let e = (-a).exp();
        let inv = 1.0 / (1.0 + e);
        let q = e * inv;
        (e.ln_1p(), q, q * inv)
    };
    let non_neg = eta.val >= 0.0;
    let coeff = if non_neg { y - 1.0 } else { y };
    let ll_val = coeff * eta.val - sp_tail;
    let resid_val = if non_neg { coeff + q } else { coeff - q };
    let ll = Dual::new(ll_val, resid_val * eta.deriv);
    let resid = Dual::new(resid_val, -pq * eta.deriv);
    (ll, resid)
}

/// Zero-allocation contiguous row-major matrix-vector product `out = X * v`
/// for pre-validated row-major `x_mat` (`n_obs x n_feat`) and finite `v` (`n_feat`),
/// using IEEE-754 gradual underflow and fail-closed overflow detection.
pub(crate) fn gemv_row_major_into(
    x_mat: &PrevalidatedMat,
    v: &[f64],
    out: &mut [f64],
) -> SoResult<()> {
    let n_obs = x_mat.nrows();
    let n_feat = x_mat.ncols();
    if n_feat == 0 || n_obs == 0 || v.len() != n_feat || out.len() != n_obs || !x_mat.is_ordinary()
    {
        return x_mat.mat_vec_gradual_into(v, out);
    }
    let x_data = x_mat.as_slice();
    match n_feat {
        1 => {
            let b0 = v[0];
            let mut all_finite = true;
            for (dst, &x0) in out.iter_mut().zip(x_data.iter()) {
                let val = x0 * b0;
                *dst = val;
                all_finite &= val.is_finite();
            }
            if !all_finite {
                return x_mat.mat_vec_gradual_into(v, out);
            }
            Ok(())
        }
        2 => {
            let (b0, b1) = (v[0], v[1]);
            let mut all_finite = true;
            for (dst, row) in out.iter_mut().zip(x_data.as_chunks::<2>().0) {
                let val = row[0] * b0 + row[1] * b1;
                *dst = val;
                all_finite &= val.is_finite();
            }
            if !all_finite {
                return x_mat.mat_vec_gradual_into(v, out);
            }
            Ok(())
        }
        3 => {
            let (b0, b1, b2) = (v[0], v[1], v[2]);
            let mut all_finite = true;
            for (dst, row) in out.iter_mut().zip(x_data.as_chunks::<3>().0) {
                let val = (row[0] * b0 + row[1] * b1) + row[2] * b2;
                *dst = val;
                all_finite &= val.is_finite();
            }
            if !all_finite {
                return x_mat.mat_vec_gradual_into(v, out);
            }
            Ok(())
        }
        _ => x_mat.mat_vec_gradual_into(v, out),
    }
}

/// Zero-allocation contiguous row-major transposed matrix-vector product
/// `out = alpha * X^T * w` for pre-validated row-major `x_mat` (`n_obs x n_feat`) and
/// finite `w` (`n_obs`), using IEEE-754 gradual underflow and fail-closed overflow detection.
pub(crate) fn gemv_row_major_t_into(
    x_mat: &PrevalidatedMat,
    alpha: f64,
    w: &[f64],
    out: &mut [f64],
) -> SoResult<()> {
    let n_obs = x_mat.nrows();
    let n_feat = x_mat.ncols();
    if !alpha.is_finite()
        || alpha == 0.0
        || n_obs == 0
        || n_feat == 0
        || w.len() != n_obs
        || out.len() != n_feat
        || !x_mat.is_ordinary()
        || !(1e-80..=1e80).contains(&alpha.abs())
    {
        return x_mat.mat_vec_t_gradual_update(0.0, out, alpha, w);
    }
    let x_data = x_mat.as_slice();
    match n_feat {
        1 => match dot_gradual(x_data, w) {
            Ok(s) => {
                let prod = alpha * s;
                if prod.is_finite() {
                    out[0] = prod;
                    Ok(())
                } else {
                    x_mat.mat_vec_t_gradual_update(0.0, out, alpha, w)
                }
            }
            Err(SoError::NumericalInstability(_)) => {
                x_mat.mat_vec_t_gradual_update(0.0, out, alpha, w)
            }
            Err(err) => Err(err),
        },
        2 => {
            let mut g0 = 0.0_f64;
            let mut g1 = 0.0_f64;
            for (row, &wi) in x_data.as_chunks::<2>().0.iter().zip(w.iter()) {
                g0 += wi * row[0];
                g1 += wi * row[1];
            }
            let r0 = alpha * g0;
            let r1 = alpha * g1;
            if !r0.is_finite() || !r1.is_finite() {
                return x_mat.mat_vec_t_gradual_update(0.0, out, alpha, w);
            }
            out[0] = r0;
            out[1] = r1;
            Ok(())
        }
        3 => {
            let mut g0 = 0.0_f64;
            let mut g1 = 0.0_f64;
            let mut g2 = 0.0_f64;
            for (row, &wi) in x_data.as_chunks::<3>().0.iter().zip(w.iter()) {
                g0 += wi * row[0];
                g1 += wi * row[1];
                g2 += wi * row[2];
            }
            let r0 = alpha * g0;
            let r1 = alpha * g1;
            let r2 = alpha * g2;
            if !r0.is_finite() || !r1.is_finite() || !r2.is_finite() {
                return x_mat.mat_vec_t_gradual_update(0.0, out, alpha, w);
            }
            out[0] = r0;
            out[1] = r1;
            out[2] = r2;
            Ok(())
        }
        _ => x_mat.mat_vec_t_gradual_update(0.0, out, alpha, w),
    }
}

// =============================================================================
// Packed triangular solve & Cholesky reverse-mode pullback kernels (f64 & Dual)
// =============================================================================

fn solve_lower_packed_f64(
    dim: usize,
    chol: &[f64],
    diff_vars: &[usize],
    values: &[f64],
    z_out: &mut [f64],
) -> SoResult<()> {
    for (slot, &v_idx) in z_out.iter_mut().take(dim).zip(diff_vars.iter()) {
        *slot = values[v_idx];
    }
    trsv_packed_lower_in_place(dim, chol, &mut z_out[..dim])
}

fn cholesky_factor_packed_f64(
    dim: usize,
    lower_vars: &[usize],
    values: &[f64],
    l_out: &mut [f64],
) -> SoResult<()> {
    for (slot, &v_idx) in l_out.iter_mut().zip(lower_vars.iter()) {
        *slot = values[v_idx];
    }
    cholesky_packed_lower_in_place(dim, l_out)
}

/// Exact unblocked reverse-mode Cholesky pullback (Murray 2016) mapping $\bar{L}$
/// directly into packed lower-triangular symmetric matrix adjoints $\bar{a}_{ij}$ ($i \ge j$).
fn cholesky_pullback_packed_f64(
    dim: usize,
    l: &[f64],
    l_bar: &mut [f64],
    lower_vars: &[usize],
    adjoints: &mut [f64],
) {
    for i in (0..dim).rev() {
        let row_i = i * (i + 1) / 2;
        let l_ii = l[row_i + i];
        let s = l_bar[row_i + i] / (2.0 * l_ii);
        adjoints[lower_vars[row_i + i]] += s;
        let neg_two_s = -2.0 * s;
        for k in 0..i {
            l_bar[row_i + k] += neg_two_s * l[row_i + k];
        }
        for j in (0..i).rev() {
            let row_j = j * (j + 1) / 2;
            let t = l_bar[row_i + j] / l[row_j + j];
            adjoints[lower_vars[row_i + j]] += t;
            l_bar[row_j + j] -= t * l[row_i + j];
            for k in 0..j {
                l_bar[row_i + k] -= t * l[row_j + k];
                l_bar[row_j + k] -= t * l[row_i + k];
            }
        }
    }
}

fn solve_lower_const_chol_dual(
    dim: usize,
    chol: &[f64],
    diff_vars: &[usize],
    dvals: &[Dual],
    z_out: &mut [Dual],
) {
    for i in 0..dim {
        let row_i = i * (i + 1) / 2;
        let mut acc = dvals[diff_vars[i]];
        for j in 0..i {
            acc -= z_out[j] * chol[row_i + j];
        }
        z_out[i] = acc / chol[row_i + i];
    }
}

fn solve_lower_transpose_const_chol_dual(dim: usize, chol: &[f64], w_in_out: &mut [Dual]) {
    for i in (0..dim).rev() {
        let row_i = i * (i + 1) / 2;
        w_in_out[i] /= chol[row_i + i];
        let wi = w_in_out[i];
        for j in 0..i {
            w_in_out[j] -= wi * chol[row_i + j];
        }
    }
}

fn solve_lower_dual_chol_dual(
    dim: usize,
    chol: &[Dual],
    diff_vars: &[usize],
    dvals: &[Dual],
    z_out: &mut [Dual],
) {
    for i in 0..dim {
        let row_i = i * (i + 1) / 2;
        let mut acc = dvals[diff_vars[i]];
        for j in 0..i {
            acc -= chol[row_i + j] * z_out[j];
        }
        z_out[i] = acc / chol[row_i + i];
    }
}

fn solve_lower_transpose_dual_chol_dual(dim: usize, chol: &[Dual], w_in_out: &mut [Dual]) {
    for i in (0..dim).rev() {
        let row_i = i * (i + 1) / 2;
        w_in_out[i] /= chol[row_i + i];
        let wi = w_in_out[i];
        for j in 0..i {
            w_in_out[j] -= chol[row_i + j] * wi;
        }
    }
}

fn cholesky_factor_packed_dual(
    dim: usize,
    lower_vars: &[usize],
    dvals: &[Dual],
    l_out: &mut [Dual],
) -> SoResult<()> {
    for i in 0..dim {
        let row_i = i * (i + 1) / 2;
        for j in 0..i {
            let row_j = j * (j + 1) / 2;
            let mut sum = dvals[lower_vars[row_i + j]];
            for k in 0..j {
                sum -= l_out[row_i + k] * l_out[row_j + k];
            }
            l_out[row_i + j] = sum / l_out[row_j + j];
        }
        let mut diag = dvals[lower_vars[row_i + i]];
        for k in 0..i {
            let lik = l_out[row_i + k];
            diag -= lik * lik;
        }
        if !diag.val.is_finite() || diag.val <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "matrix is not symmetric positive definite at Cholesky pivot {i}"
            )));
        }
        l_out[row_i + i] = diag.sqrt();
    }
    Ok(())
}

fn cholesky_pullback_packed_dual(
    dim: usize,
    l: &[Dual],
    l_bar: &mut [Dual],
    lower_vars: &[usize],
    dadjs: &mut [Dual],
) {
    for i in (0..dim).rev() {
        let row_i = i * (i + 1) / 2;
        let l_ii = l[row_i + i];
        let s = l_bar[row_i + i] / (l_ii * 2.0);
        dadjs[lower_vars[row_i + i]] += s;
        let neg_two_s = s * -2.0;
        for k in 0..i {
            l_bar[row_i + k] += neg_two_s * l[row_i + k];
        }
        for j in (0..i).rev() {
            let row_j = j * (j + 1) / 2;
            let t = l_bar[row_i + j] / l[row_j + j];
            dadjs[lower_vars[row_i + j]] += t;
            l_bar[row_j + j] -= t * l[row_i + j];
            for k in 0..j {
                l_bar[row_i + k] -= t * l[row_j + k];
                l_bar[row_j + k] -= t * l[row_i + k];
            }
        }
    }
}

#[cfg(test)]
mod gemv_tests {
    use super::*;

    #[test]
    fn gemv_row_major_small_p_matches_gradual_on_cancelled_overflow_and_guards() {
        // S2 Counterexample A: cancelled intermediate overflow for n_feat = 2 and 3 matches n_feat = 4.
        let pm2 = PrevalidatedMat::from_row_major(vec![1e200, -1e200], 1, 2).unwrap();
        let mut out2 = [f64::NAN];
        gemv_row_major_into(&pm2, &[1e200, 1e200], &mut out2).unwrap();
        assert_eq!(out2, [0.0]);

        let pm3 = PrevalidatedMat::from_row_major(vec![1e200, -1e200, 1.5], 1, 3).unwrap();
        let mut out3 = [f64::NAN];
        gemv_row_major_into(&pm3, &[1e200, 1e200, 2.0], &mut out3).unwrap();
        assert!((out3[0] - 3.0).abs() <= 1e-14);

        // S2 Counterexample B: genuine overflow, non-finite inputs, and short-slice dimensions.
        let pm1 = PrevalidatedMat::from_row_major(vec![1e200], 1, 1).unwrap();
        let mut out1 = [0.0];
        assert!(matches!(
            gemv_row_major_into(&pm1, &[1e200], &mut out1),
            Err(SoError::NumericalInstability(_))
        ));
        assert!(matches!(
            gemv_row_major_into(&pm1, &[], &mut out1),
            Err(SoError::DimensionMismatch { .. })
        ));
        let pm1_ord = PrevalidatedMat::from_row_major(vec![0.0], 1, 1).unwrap();
        assert!(matches!(
            gemv_row_major_into(&pm1_ord, &[f64::NAN], &mut out1),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));
        assert!(matches!(
            gemv_row_major_into(&pm1_ord, &[f64::INFINITY], &mut out1),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));

        // 0-row forward GEMV rejects non-finite v.
        let pm_empty = PrevalidatedMat::from_row_major(vec![], 0, 2).unwrap();
        assert!(matches!(
            gemv_row_major_into(&pm_empty, &[1.0, f64::NAN], &mut []),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));

        // Transposed GEMV: non-finite alpha -> NonFiniteInput; alpha == 0.0 / 0-col / 0-row
        // still validate w finiteness and slice lengths.
        let pm_t2 = PrevalidatedMat::from_row_major(vec![1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let mut g2 = [0.0; 2];
        assert!(matches!(
            gemv_row_major_t_into(&pm_t2, f64::NAN, &[1.0, 1.0], &mut g2),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            gemv_row_major_t_into(&pm_t2, 0.0, &[1.0, f64::NAN], &mut g2),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            gemv_row_major_t_into(&pm_t2, 0.0, &[1.0], &mut g2),
            Err(SoError::DimensionMismatch { .. })
        ));
        let pm_zero_col = PrevalidatedMat::from_row_major(vec![], 2, 0).unwrap();
        assert!(matches!(
            gemv_row_major_t_into(&pm_zero_col, 1.0, &[f64::INFINITY, 1.0], &mut []),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));

        // Extreme alpha * tiny X^T * tiny w avoids premature underflow via exact replay.
        let pm_tiny = PrevalidatedMat::from_row_major(vec![1e-200, 1e-200], 1, 2).unwrap();
        let mut g_tiny = [0.0; 2];
        gemv_row_major_t_into(&pm_tiny, 1e200, &[1e-200], &mut g_tiny).unwrap();
        assert!((g_tiny[0] - 1e-200).abs() <= 1e-214);
        assert!((g_tiny[1] - 1e-200).abs() <= 1e-214);
    }
}
