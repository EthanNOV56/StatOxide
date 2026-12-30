//! Pure-Rust probabilistic programming (PPL) model builder, compiled autodiff
//! posterior target, unconstrained bijector management, exact pointwise
//! log-likelihood evaluation, and prior/posterior predictive sampling.
//!
//! [`ModelBuilder`] wraps [`so_autodiff::GraphBuilder`] and [`so_dist::Bijector`]
//! to automatically lower constrained random variables into unconstrained
//! Euclidean coordinates with exact log-determinant Jacobians. Calling
//! [`ModelBuilder::compile`] produces an immutable, `Sync` [`CompiledBayesModel`]
//! that compiles:
//! - the joint unconstrained log-posterior (`prior + log_det_jac + lik + potentials`),
//! - the prior-only unconstrained log-density (`prior + log_det_jac`) for SMC tempering,
//! - the likelihood-only log-density (`lik + potentials`) for SMC incremental weights,
//! - named deterministic transforms for constrained posterior output, and
//! - structured observation evaluators for exact pointwise log-likelihoods
//!   (PSIS-LOO / WAIC) and prior/posterior predictive simulation.

use std::f64::consts::LN_2;
use std::ops::Range;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_autodiff::{
    CompiledGraph, EvalWorkspace, GraphBuilder, Var, lower_tri_index, lower_tri_len,
};
use so_core::{
    SoError, SoResult, SoRng, validate_finite_slice, validate_non_empty, validate_positive,
};
use so_dist::{
    Bernoulli, Beta, Bijector, Binomial, Cauchy, ContinuousDist, Dirichlet, DiscreteDist,
    Exponential, Gamma, HalfNormal, InverseGamma, Laplace, LkjCorr, LogNormal, Multinomial,
    MultivariateDist, Normal, Poisson, StudentT, Uniform, ad_logprob,
};
use so_linalg::{Mat, MatRef, mat_to_row_major, validate_finite_mat};
use so_special::{expit, lgamma, ln_binomial, ln_factorial, softplus};

// =============================================================================
// Generic Log-Density Target Traits (PPL + Custom Rust Closures)
// =============================================================================

/// Thread-local stateful evaluator for zero-allocation hot sweeps in NUTS/HMC,
/// ADVI, Pathfinder, Slice, and Metropolis samplers.
pub trait LogDensityEval {
    /// Evaluate unconstrained log-density $\ln p(z)$ and write $\nabla_z \ln p(z)$ into `grad`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if `z` or `grad` has wrong length or evaluation
    /// encounters non-finite values or domain violations.
    fn eval_logp_and_grad(&mut self, z: &[f64], grad: &mut [f64]) -> SoResult<f64>;

    /// Evaluate unconstrained log-density $\ln p(z)$ only.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on dimension mismatch or non-finite output.
    fn eval_logp(&mut self, z: &[f64]) -> SoResult<f64>;

    /// Optionally map unconstrained `z` into pre-allocated constrained output `out`
    /// while reusing thread-local deterministic-expression workspaces.
    ///
    /// Returns `Ok(true)` if `out` was populated, or `Ok(false)` to fall back to
    /// [`LogDensity::constrain_into`].
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on dimension mismatch or transformation failure.
    fn try_constrain_into(&mut self, _z: &[f64], _out: &mut [f64]) -> SoResult<bool> {
        Ok(false)
    }
}

struct BorrowingLogDensityEval<'a, D: LogDensity + ?Sized> {
    target: &'a D,
}

impl<D: LogDensity + ?Sized> LogDensityEval for BorrowingLogDensityEval<'_, D> {
    fn eval_logp_and_grad(&mut self, z: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        self.target.logp_and_grad(z, grad)
    }

    fn eval_logp(&mut self, z: &[f64]) -> SoResult<f64> {
        self.target.logp(z)
    }
}

/// Differentiable unconstrained log-density target $\ln p(z)$ for MCMC, VI,
/// Pathfinder, and Laplace inference.
///
/// Implemented automatically by [`CompiledBayesModel`] and also open to any
/// custom pure-Rust struct or [`ClosureLogDensity`].
pub trait LogDensity: Sync {
    /// Dimension of the unconstrained parameter vector $z \in \mathbb{R}^d$.
    fn dim(&self) -> usize;

    /// Evaluate $\ln p(z)$ and write $\nabla_z \ln p(z)$ into `grad`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on dimension mismatch, non-finite inputs, or
    /// domain violations.
    fn logp_and_grad(&self, z: &[f64], grad: &mut [f64]) -> SoResult<f64>;

    /// Evaluate $\ln p(z)$ without returning the gradient.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::logp_and_grad`].
    fn logp(&self, z: &[f64]) -> SoResult<f64> {
        let mut grad = vec![0.0_f64; self.dim()];
        self.logp_and_grad(z, &mut grad)
    }

    /// Evaluate the symmetric Hessian $\nabla_z^2 \ln p(z) \in \mathbb{R}^{d \times d}$.
    ///
    /// The default implementation computes an accurate symmetrized central
    /// finite-difference Hessian from [`Self::logp_and_grad`]. [`CompiledBayesModel`]
    /// overrides this with exact Forward-over-Reverse HVP from `so-autodiff`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on invalid inputs or non-finite gradient evaluations.
    fn hessian(&self, z: &[f64]) -> SoResult<Mat<f64>> {
        let d = self.dim();
        if z.len() != d {
            return Err(SoError::DimensionMismatch {
                context: "LogDensity::hessian input".to_owned(),
                expected: d,
                actual: z.len(),
            });
        }
        validate_finite_slice("z", z)?;
        let mut pt = z.to_vec();
        let mut gp = vec![0.0_f64; d];
        let mut gm = vec![0.0_f64; d];
        let mut h = Mat::<f64>::zeros(d, d);
        for j in 0..d {
            let step = 1e-5_f64 * z[j].abs().max(1.0);
            pt[j] = z[j] + step;
            let _ = self.logp_and_grad(&pt, &mut gp)?;
            pt[j] = z[j] - step;
            let _ = self.logp_and_grad(&pt, &mut gm)?;
            pt[j] = z[j];
            let inv_2h = 0.5 / step;
            for i in 0..d {
                h[(i, j)] = (gp[i] - gm[i]) * inv_2h;
            }
        }
        so_linalg::symmetrize(&mut h)?;
        Ok(h)
    }

    /// Human-readable names of the constrained output parameters (plus deterministics).
    fn param_names(&self) -> Vec<String> {
        (0..self.dim()).map(|i| format!("z[{i}]")).collect()
    }

    /// Number of constrained output parameters (plus named deterministics).
    fn output_dim(&self) -> usize {
        self.param_names().len()
    }

    /// Map an unconstrained draw $z \in \mathbb{R}^d$ to constrained parameter space
    /// (plus any named deterministic expressions).
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if `z` has wrong dimension or fails transformation.
    fn constrain(&self, z: &[f64]) -> SoResult<Vec<f64>> {
        if z.len() != self.dim() {
            return Err(SoError::DimensionMismatch {
                context: "LogDensity::constrain".to_owned(),
                expected: self.dim(),
                actual: z.len(),
            });
        }
        Ok(z.to_vec())
    }

    /// Map an unconstrained draw $z \in \mathbb{R}^d$ into caller-provided `out`
    /// (`out.len() == self.output_dim()`) without per-draw heap allocation when supported.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if `z` or `out` has wrong dimension or fails transformation.
    fn constrain_into(&self, z: &[f64], out: &mut [f64]) -> SoResult<()> {
        let constrained = self.constrain(z)?;
        if out.len() != constrained.len() {
            return Err(SoError::DimensionMismatch {
                context: "LogDensity::constrain_into".to_owned(),
                expected: constrained.len(),
                actual: out.len(),
            });
        }
        out.copy_from_slice(&constrained);
        Ok(())
    }

    /// Map a batch of unconstrained draws $z^{(s)} \in \mathbb{R}^d$ to constrained
    /// parameter space (plus any named deterministic expressions).
    ///
    /// The default implementation maps each draw via [`Self::constrain`].
    /// [`CompiledBayesModel`] overrides this to reuse deterministic-expression
    /// workspaces and avoid per-block intermediate allocations.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if any draw has wrong dimension or fails transformation.
    fn constrain_batch(&self, unconstrained: &[Vec<f64>]) -> SoResult<Vec<Vec<f64>>> {
        let mut constrained = Vec::with_capacity(unconstrained.len());
        for z in unconstrained {
            constrained.push(self.constrain(z)?);
        }
        Ok(constrained)
    }

    /// Create a per-chain reusable evaluator (zero-allocation hot path for compiled graphs).
    fn make_evaluator(&self) -> Box<dyn LogDensityEval + '_> {
        Box::new(BorrowingLogDensityEval { target: self })
    }

    /// Optional pointwise observation log-likelihood evaluation `[chain][draw][obs]`
    /// for automatic PSIS-LOO / WAIC support after sampling.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if evaluation fails.
    fn pointwise_log_lik(
        &self,
        _unconstrained_draws: &[Vec<Vec<f64>>],
    ) -> SoResult<Option<Vec<Vec<Vec<f64>>>>> {
        Ok(None)
    }
}

/// Wrapper turning any `Fn(&[f64], &mut [f64]) -> SoResult<f64> + Sync` closure
/// into a [`LogDensity`] target for NUTS/HMC/ADVI/Pathfinder/Laplace.
pub struct ClosureLogDensity<F> {
    dim: usize,
    names: Vec<String>,
    func: F,
}

impl<F> ClosureLogDensity<F>
where
    F: Fn(&[f64], &mut [f64]) -> SoResult<f64> + Sync,
{
    /// Create a closure-backed [`LogDensity`] target of dimension `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0`.
    pub fn new(dim: usize, func: F) -> SoResult<Self> {
        if dim == 0 {
            return Err(SoError::InvalidInput(
                "ClosureLogDensity requires dim >= 1".to_owned(),
            ));
        }
        let names = (0..dim).map(|i| format!("z[{i}]")).collect();
        Ok(Self { dim, names, func })
    }

    /// Override output parameter names.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `names.len() != self.dim`.
    pub fn with_names(mut self, names: Vec<String>) -> SoResult<Self> {
        if names.len() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "ClosureLogDensity::with_names".to_owned(),
                expected: self.dim,
                actual: names.len(),
            });
        }
        self.names = names;
        Ok(self)
    }
}

impl<F> LogDensity for ClosureLogDensity<F>
where
    F: Fn(&[f64], &mut [f64]) -> SoResult<f64> + Sync,
{
    fn dim(&self) -> usize {
        self.dim
    }

    fn logp_and_grad(&self, z: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        if z.len() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "ClosureLogDensity z".to_owned(),
                expected: self.dim,
                actual: z.len(),
            });
        }
        if grad.len() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "ClosureLogDensity grad".to_owned(),
                expected: self.dim,
                actual: grad.len(),
            });
        }
        validate_finite_slice("z", z)?;
        (self.func)(z, grad)
    }

    fn param_names(&self) -> Vec<String> {
        self.names.clone()
    }

    fn output_dim(&self) -> usize {
        self.dim
    }

    fn constrain_into(&self, z: &[f64], out: &mut [f64]) -> SoResult<()> {
        if z.len() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "ClosureLogDensity::constrain_into z".to_owned(),
                expected: self.dim,
                actual: z.len(),
            });
        }
        if out.len() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "ClosureLogDensity::constrain_into out".to_owned(),
                expected: self.dim,
                actual: out.len(),
            });
        }
        out.copy_from_slice(z);
        Ok(())
    }
}

// =============================================================================
// PPL Handles & Hyperparameter Specification
// =============================================================================

/// Hyperparameter argument accepting either a fixed `f64` constant or a
/// differentiable graph variable ([`Var`] / [`RvHandle`]) for hierarchical models.
#[derive(Debug, Clone, Copy)]
pub enum Param {
    /// Fixed scalar constant hyperparameter.
    Const(f64),
    /// Differentiable graph node (random variable or deterministic expression).
    Var(Var),
}

impl From<f64> for Param {
    #[inline]
    fn from(v: f64) -> Self {
        Self::Const(v)
    }
}

impl From<Var> for Param {
    #[inline]
    fn from(v: Var) -> Self {
        Self::Var(v)
    }
}

impl From<RvHandle> for Param {
    #[inline]
    fn from(h: RvHandle) -> Self {
        Self::Var(h.var)
    }
}

/// Handle to a scalar free random variable registered in a [`ModelBuilder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RvHandle {
    /// Constrained graph [`Var`] (automatically transformed by the RV's bijector).
    pub var: Var,
    /// Underlying unconstrained Euclidean parameter [`Var`].
    pub unconstrained_var: Var,
    /// Zero-based index in the unconstrained parameter vector $z$.
    pub unconstrained_index: usize,
    /// Zero-based index in the constrained output vector.
    pub constrained_index: usize,
}

impl RvHandle {
    /// Return the constrained [`Var`] handle for algebraic composition and likelihoods.
    #[inline]
    #[must_use]
    pub const fn var(self) -> Var {
        self.var
    }
}

/// Handle to a vector or packed-matrix free random variable registered in a [`ModelBuilder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RvVecHandle {
    /// Constrained graph [`Var`] elements.
    pub vars: Vec<Var>,
    /// Underlying unconstrained Euclidean [`Var`] elements.
    pub unconstrained_vars: Vec<Var>,
    /// Starting index in the unconstrained parameter vector $z$.
    pub unconstrained_start: usize,
    /// Starting index in the constrained output vector.
    pub constrained_start: usize,
}

impl RvVecHandle {
    /// Borrow the slice of constrained [`Var`] elements.
    #[inline]
    #[must_use]
    pub fn vars(&self) -> &[Var] {
        &self.vars
    }

    /// Number of constrained scalar elements.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.vars.len()
    }

    /// Returns `true` if the vector contains zero elements.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vars.is_empty()
    }

    /// Safe element access returning `Option<Var>`.
    #[inline]
    #[must_use]
    pub fn get(&self, index: usize) -> Option<Var> {
        self.vars.get(index).copied()
    }
}

// =============================================================================
// Internal Builder IR for Priors & Observations
// =============================================================================

#[derive(Debug, Clone)]
enum ScalarExprSpec {
    Const(f64),
    Var(Var),
}

#[derive(Debug, Clone)]
enum CompiledScalarExpr {
    Const(f64),
    Graph(Box<CompiledGraph>),
}

impl CompiledScalarExpr {
    fn compile(gb: &GraphBuilder, spec: &ScalarExprSpec) -> SoResult<Self> {
        match *spec {
            ScalarExprSpec::Const(c) => Ok(Self::Const(c)),
            ScalarExprSpec::Var(v) => Ok(Self::Graph(Box::new(gb.compile(v)?))),
        }
    }

    fn eval(&self, z: &[f64]) -> SoResult<f64> {
        match self {
            Self::Const(c) => Ok(*c),
            Self::Graph(g) => {
                let mut ws = g.new_workspace();
                g.eval_value(z, &mut ws)
            }
        }
    }

    fn eval_with_ws(&self, z: &[f64], ws: &mut Option<EvalWorkspace>) -> SoResult<f64> {
        match self {
            Self::Const(c) => Ok(*c),
            Self::Graph(g) => {
                let w = ws.get_or_insert_with(|| g.new_workspace());
                g.eval_value(z, w)
            }
        }
    }
}

#[derive(Debug, Clone)]
enum PriorDistSpec {
    Normal {
        mu: ScalarExprSpec,
        sigma: ScalarExprSpec,
        dim: usize,
    },
    OrderedNormal {
        mu: ScalarExprSpec,
        sigma: ScalarExprSpec,
        dim: usize,
    },
    HalfNormal {
        sigma: ScalarExprSpec,
        dim: usize,
    },
    StudentT {
        df: ScalarExprSpec,
        loc: ScalarExprSpec,
        scale: ScalarExprSpec,
        dim: usize,
    },
    Cauchy {
        loc: ScalarExprSpec,
        scale: ScalarExprSpec,
    },
    HalfCauchy {
        scale: ScalarExprSpec,
    },
    Exponential {
        rate: ScalarExprSpec,
        dim: usize,
    },
    Gamma {
        shape: ScalarExprSpec,
        rate: ScalarExprSpec,
        dim: usize,
    },
    InverseGamma {
        shape: ScalarExprSpec,
        scale: ScalarExprSpec,
    },
    Beta {
        alpha: ScalarExprSpec,
        beta: ScalarExprSpec,
        dim: usize,
    },
    LogNormal {
        mu: ScalarExprSpec,
        sigma: ScalarExprSpec,
    },
    Uniform {
        low: f64,
        high: f64,
    },
    Laplace {
        loc: ScalarExprSpec,
        scale: ScalarExprSpec,
    },
    Dirichlet {
        alpha: Vec<ScalarExprSpec>,
    },
    LkjCholesky {
        dim: usize,
        eta: ScalarExprSpec,
    },
}

#[derive(Debug, Clone)]
enum CompiledPriorDist {
    Normal {
        mu: CompiledScalarExpr,
        sigma: CompiledScalarExpr,
        dim: usize,
    },
    OrderedNormal {
        mu: CompiledScalarExpr,
        sigma: CompiledScalarExpr,
        dim: usize,
    },
    HalfNormal {
        sigma: CompiledScalarExpr,
        dim: usize,
    },
    StudentT {
        df: CompiledScalarExpr,
        loc: CompiledScalarExpr,
        scale: CompiledScalarExpr,
        dim: usize,
    },
    Cauchy {
        loc: CompiledScalarExpr,
        scale: CompiledScalarExpr,
    },
    HalfCauchy {
        scale: CompiledScalarExpr,
    },
    Exponential {
        rate: CompiledScalarExpr,
        dim: usize,
    },
    Gamma {
        shape: CompiledScalarExpr,
        rate: CompiledScalarExpr,
        dim: usize,
    },
    InverseGamma {
        shape: CompiledScalarExpr,
        scale: CompiledScalarExpr,
    },
    Beta {
        alpha: CompiledScalarExpr,
        beta: CompiledScalarExpr,
        dim: usize,
    },
    LogNormal {
        mu: CompiledScalarExpr,
        sigma: CompiledScalarExpr,
    },
    Uniform {
        low: f64,
        high: f64,
    },
    Laplace {
        loc: CompiledScalarExpr,
        scale: CompiledScalarExpr,
    },
    Dirichlet {
        alpha: Vec<CompiledScalarExpr>,
    },
    LkjCholesky {
        dim: usize,
        eta: CompiledScalarExpr,
    },
}

#[derive(Debug, Clone)]
struct PriorBlockSpec {
    unconstrained_range: Range<usize>,
    constrained_range: Range<usize>,
    bijector: Bijector,
    dist: PriorDistSpec,
}

#[derive(Debug, Clone)]
struct CompiledPriorBlock {
    unconstrained_range: Range<usize>,
    constrained_range: Range<usize>,
    bijector: Bijector,
    dist: CompiledPriorDist,
}

#[derive(Debug, Clone)]
enum ObsSpec {
    NormalScalar {
        name: String,
        mu: ScalarExprSpec,
        sigma: ScalarExprSpec,
        y: Vec<f64>,
    },
    NormalVec {
        name: String,
        mu: Vec<Var>,
        sigma: ScalarExprSpec,
        y: Vec<f64>,
    },
    NormalKnownSd {
        name: String,
        mu: Vec<Var>,
        sigma: Vec<f64>,
        y: Vec<f64>,
    },
    NormalVecSd {
        name: String,
        mu: Vec<Var>,
        sigma: Vec<Var>,
        y: Vec<f64>,
    },
    LinearNormal {
        name: String,
        x_row_major: Vec<f64>,
        n_obs: usize,
        n_feat: usize,
        beta: Vec<Var>,
        intercept: Option<Var>,
        sigma: ScalarExprSpec,
        y: Vec<f64>,
    },
    BernoulliProb {
        name: String,
        p: Var,
        y: Vec<f64>,
    },
    BinomialProb {
        name: String,
        n_trials: u64,
        p: Var,
        k: u64,
    },
    BernoulliLogit {
        name: String,
        logit_p: Vec<Var>,
        y: Vec<f64>,
    },
    LinearBernoulliLogit {
        name: String,
        x_row_major: Vec<f64>,
        n_obs: usize,
        n_feat: usize,
        beta: Vec<Var>,
        intercept: Option<Var>,
        y: Vec<f64>,
    },
    PoissonLog {
        name: String,
        log_rate: Vec<Var>,
        y: Vec<f64>,
    },
    LinearPoissonLog {
        name: String,
        x_row_major: Vec<f64>,
        n_obs: usize,
        n_feat: usize,
        beta: Vec<Var>,
        intercept: Option<Var>,
        y: Vec<f64>,
    },
    StudentT {
        name: String,
        df: ScalarExprSpec,
        loc: Vec<Var>,
        scale: ScalarExprSpec,
        y: Vec<f64>,
    },
    Exponential {
        name: String,
        rate: Vec<Var>,
        y: Vec<f64>,
    },
    Gamma {
        name: String,
        shape: ScalarExprSpec,
        rate: Vec<Var>,
        y: Vec<f64>,
    },
    Beta {
        name: String,
        alpha: Vec<Var>,
        beta: Vec<Var>,
        y: Vec<f64>,
    },
    Multinomial {
        name: String,
        probs: Vec<Var>,
        counts: Vec<u64>,
    },
}

#[derive(Debug, Clone)]
enum CompiledObsTerm {
    NormalScalar {
        name: String,
        mu: CompiledScalarExpr,
        sigma: CompiledScalarExpr,
        y: Vec<f64>,
    },
    NormalVec {
        name: String,
        mu: Vec<CompiledGraph>,
        sigma: CompiledScalarExpr,
        y: Vec<f64>,
    },
    NormalKnownSd {
        name: String,
        mu: Vec<CompiledGraph>,
        sigma: Vec<f64>,
        y: Vec<f64>,
    },
    NormalVecSd {
        name: String,
        mu: Vec<CompiledGraph>,
        sigma: Vec<CompiledGraph>,
        y: Vec<f64>,
    },
    LinearNormal {
        name: String,
        x_row_major: Vec<f64>,
        n_obs: usize,
        n_feat: usize,
        beta: Vec<CompiledGraph>,
        intercept: Option<CompiledGraph>,
        sigma: CompiledScalarExpr,
        y: Vec<f64>,
    },
    BernoulliProb {
        name: String,
        p: CompiledGraph,
        y: Vec<f64>,
    },
    BinomialProb {
        name: String,
        n_trials: u64,
        p: CompiledGraph,
        k: u64,
    },
    BernoulliLogit {
        name: String,
        logit_p: Vec<CompiledGraph>,
        y: Vec<f64>,
    },
    LinearBernoulliLogit {
        name: String,
        x_row_major: Vec<f64>,
        n_obs: usize,
        n_feat: usize,
        beta: Vec<CompiledGraph>,
        intercept: Option<CompiledGraph>,
        y: Vec<f64>,
    },
    PoissonLog {
        name: String,
        log_rate: Vec<CompiledGraph>,
        y: Vec<f64>,
    },
    LinearPoissonLog {
        name: String,
        x_row_major: Vec<f64>,
        n_obs: usize,
        n_feat: usize,
        beta: Vec<CompiledGraph>,
        intercept: Option<CompiledGraph>,
        y: Vec<f64>,
    },
    StudentT {
        name: String,
        df: CompiledScalarExpr,
        loc: Vec<CompiledGraph>,
        scale: CompiledScalarExpr,
        y: Vec<f64>,
    },
    Exponential {
        name: String,
        rate: Vec<CompiledGraph>,
        y: Vec<f64>,
    },
    Gamma {
        name: String,
        shape: CompiledScalarExpr,
        rate: Vec<CompiledGraph>,
        y: Vec<f64>,
    },
    Beta {
        name: String,
        alpha: Vec<CompiledGraph>,
        beta: Vec<CompiledGraph>,
        y: Vec<f64>,
    },
    Multinomial {
        name: String,
        probs: Vec<CompiledGraph>,
        counts: Vec<u64>,
    },
}

impl CompiledObsTerm {
    fn n_pointwise(&self) -> usize {
        match self {
            Self::NormalScalar { y, .. }
            | Self::NormalVec { y, .. }
            | Self::NormalKnownSd { y, .. }
            | Self::NormalVecSd { y, .. }
            | Self::LinearNormal { y, .. }
            | Self::BernoulliProb { y, .. }
            | Self::BernoulliLogit { y, .. }
            | Self::LinearBernoulliLogit { y, .. }
            | Self::PoissonLog { y, .. }
            | Self::LinearPoissonLog { y, .. }
            | Self::StudentT { y, .. }
            | Self::Exponential { y, .. }
            | Self::Gamma { y, .. }
            | Self::Beta { y, .. } => y.len(),
            Self::BinomialProb { .. } | Self::Multinomial { .. } => 1,
        }
    }

    fn name(&self) -> &str {
        match self {
            Self::NormalScalar { name, .. }
            | Self::NormalVec { name, .. }
            | Self::NormalKnownSd { name, .. }
            | Self::NormalVecSd { name, .. }
            | Self::LinearNormal { name, .. }
            | Self::BernoulliProb { name, .. }
            | Self::BinomialProb { name, .. }
            | Self::BernoulliLogit { name, .. }
            | Self::LinearBernoulliLogit { name, .. }
            | Self::PoissonLog { name, .. }
            | Self::LinearPoissonLog { name, .. }
            | Self::StudentT { name, .. }
            | Self::Exponential { name, .. }
            | Self::Gamma { name, .. }
            | Self::Beta { name, .. }
            | Self::Multinomial { name, .. } => name,
        }
    }

    fn eval_linear_eta(
        z: &[f64],
        x_row_major: &[f64],
        n_obs: usize,
        n_feat: usize,
        beta: &[CompiledGraph],
        intercept: Option<&CompiledGraph>,
    ) -> SoResult<Vec<f64>> {
        let alpha = match intercept {
            Some(g) => {
                let mut ws = g.new_workspace();
                g.eval_value(z, &mut ws)?
            }
            None => 0.0,
        };
        let mut b_vals = Vec::with_capacity(n_feat);
        for bg in beta {
            let mut ws = bg.new_workspace();
            b_vals.push(bg.eval_value(z, &mut ws)?);
        }
        let mut eta = vec![alpha; n_obs];
        if n_obs > 0 && n_feat > 0 {
            let x = so_linalg::mat_ref_row_major(x_row_major, n_obs, n_feat)?;
            if alpha == 0.0 {
                so_linalg::mat_vec_mul_into(x, &b_vals, &mut eta)?;
            } else {
                so_linalg::mat_vec_update(1.0, &mut eta, 1.0, x, &b_vals)?;
            }
        }
        Ok(eta)
    }

    fn eval_pointwise_into(&self, z: &[f64], out: &mut Vec<f64>) -> SoResult<()> {
        match self {
            Self::NormalScalar { mu, sigma, y, .. } => {
                let m = mu.eval(z)?;
                let s = sigma.eval(z)?;
                let dist = Normal::new(m, s)?;
                for &yi in y {
                    out.push(dist.log_pdf(yi));
                }
            }
            Self::NormalVec { mu, sigma, y, .. } => {
                let s = sigma.eval(z)?;
                for (mg, &yi) in mu.iter().zip(y.iter()) {
                    let mut ws = mg.new_workspace();
                    let m = mg.eval_value(z, &mut ws)?;
                    out.push(Normal::new(m, s)?.log_pdf(yi));
                }
            }
            Self::NormalKnownSd { mu, sigma, y, .. } => {
                for ((mg, &si), &yi) in mu.iter().zip(sigma.iter()).zip(y.iter()) {
                    let mut ws = mg.new_workspace();
                    let m = mg.eval_value(z, &mut ws)?;
                    out.push(Normal::new(m, si)?.log_pdf(yi));
                }
            }
            Self::NormalVecSd { mu, sigma, y, .. } => {
                for ((mg, sg), &yi) in mu.iter().zip(sigma.iter()).zip(y.iter()) {
                    let mut wsm = mg.new_workspace();
                    let mut wss = sg.new_workspace();
                    let m = mg.eval_value(z, &mut wsm)?;
                    let s = sg.eval_value(z, &mut wss)?;
                    out.push(Normal::new(m, s)?.log_pdf(yi));
                }
            }
            Self::LinearNormal {
                x_row_major,
                n_obs,
                n_feat,
                beta,
                intercept,
                sigma,
                y,
                ..
            } => {
                let s = sigma.eval(z)?;
                let etas = Self::eval_linear_eta(
                    z,
                    x_row_major,
                    *n_obs,
                    *n_feat,
                    beta,
                    intercept.as_ref(),
                )?;
                for (&eta, &yi) in etas.iter().zip(y.iter()) {
                    out.push(Normal::new(eta, s)?.log_pdf(yi));
                }
            }
            Self::BernoulliProb { p, y, .. } => {
                let mut ws = p.new_workspace();
                let pv = p.eval_value(z, &mut ws)?;
                if !(0.0 < pv && pv < 1.0) {
                    return Err(SoError::NumericalInstability(format!(
                        "Bernoulli probability {pv} outside (0, 1)"
                    )));
                }
                let ln_p = pv.ln();
                let ln_1mp = (-pv).ln_1p();
                for &yi in y {
                    out.push(yi * ln_p + (1.0 - yi) * ln_1mp);
                }
            }
            Self::BinomialProb { n_trials, p, k, .. } => {
                let mut ws = p.new_workspace();
                let pv = p.eval_value(z, &mut ws)?;
                if !(0.0 < pv && pv < 1.0) {
                    return Err(SoError::NumericalInstability(format!(
                        "Binomial probability {pv} outside (0, 1)"
                    )));
                }
                let kf = *k as f64;
                let nf = *n_trials as f64;
                out.push(ln_binomial(*n_trials, *k) + kf * pv.ln() + (nf - kf) * (-pv).ln_1p());
            }
            Self::BernoulliLogit { logit_p, y, .. } => {
                for (lg, &yi) in logit_p.iter().zip(y.iter()) {
                    let mut ws = lg.new_workspace();
                    let eta = lg.eval_value(z, &mut ws)?;
                    out.push(yi * eta - softplus(eta));
                }
            }
            Self::LinearBernoulliLogit {
                x_row_major,
                n_obs,
                n_feat,
                beta,
                intercept,
                y,
                ..
            } => {
                let etas = Self::eval_linear_eta(
                    z,
                    x_row_major,
                    *n_obs,
                    *n_feat,
                    beta,
                    intercept.as_ref(),
                )?;
                for (&eta, &yi) in etas.iter().zip(y.iter()) {
                    out.push(yi * eta - softplus(eta));
                }
            }
            Self::PoissonLog { log_rate, y, .. } => {
                for (lg, &yi) in log_rate.iter().zip(y.iter()) {
                    let mut ws = lg.new_workspace();
                    let lr = lg.eval_value(z, &mut ws)?;
                    out.push(yi * lr - lr.exp() - lgamma(yi + 1.0));
                }
            }
            Self::LinearPoissonLog {
                x_row_major,
                n_obs,
                n_feat,
                beta,
                intercept,
                y,
                ..
            } => {
                let lrs = Self::eval_linear_eta(
                    z,
                    x_row_major,
                    *n_obs,
                    *n_feat,
                    beta,
                    intercept.as_ref(),
                )?;
                for (&lr, &yi) in lrs.iter().zip(y.iter()) {
                    out.push(yi * lr - lr.exp() - lgamma(yi + 1.0));
                }
            }
            Self::StudentT {
                df, loc, scale, y, ..
            } => {
                let nu = df.eval(z)?;
                let sc = scale.eval(z)?;
                let std_t = StudentT::new(nu)?;
                let ln_sc = sc.ln();
                for (lg, &yi) in loc.iter().zip(y.iter()) {
                    let mut ws = lg.new_workspace();
                    let lv = lg.eval_value(z, &mut ws)?;
                    out.push(std_t.log_pdf((yi - lv) / sc) - ln_sc);
                }
            }
            Self::Exponential { rate, y, .. } => {
                for (rg, &yi) in rate.iter().zip(y.iter()) {
                    let mut ws = rg.new_workspace();
                    let rv = rg.eval_value(z, &mut ws)?;
                    out.push(Exponential::new(rv)?.log_pdf(yi));
                }
            }
            Self::Gamma { shape, rate, y, .. } => {
                let sh = shape.eval(z)?;
                for (rg, &yi) in rate.iter().zip(y.iter()) {
                    let mut ws = rg.new_workspace();
                    let rv = rg.eval_value(z, &mut ws)?;
                    out.push(Gamma::new(sh, rv)?.log_pdf(yi));
                }
            }
            Self::Beta { alpha, beta, y, .. } => {
                for ((ag, bg), &yi) in alpha.iter().zip(beta.iter()).zip(y.iter()) {
                    let mut wsa = ag.new_workspace();
                    let mut wsb = bg.new_workspace();
                    let av = ag.eval_value(z, &mut wsa)?;
                    let bv = bg.eval_value(z, &mut wsb)?;
                    out.push(Beta::new(av, bv)?.log_pdf(yi));
                }
            }
            Self::Multinomial { probs, counts, .. } => {
                let n_tot: u64 = counts.iter().copied().sum();
                let mut lp = ln_factorial(n_tot);
                for (pg, &c) in probs.iter().zip(counts.iter()) {
                    let mut ws = pg.new_workspace();
                    let pv = pg.eval_value(z, &mut ws)?;
                    if pv <= 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "Multinomial probability {pv} <= 0"
                        )));
                    }
                    lp -= ln_factorial(c);
                    if c > 0 {
                        lp += (c as f64) * pv.ln();
                    }
                }
                out.push(lp);
            }
        }
        Ok(())
    }

    fn sample_predictive_into(
        &self,
        z: &[f64],
        rng: &mut SoRng,
        out: &mut Vec<f64>,
    ) -> SoResult<()> {
        match self {
            Self::NormalScalar { mu, sigma, y, .. } => {
                let dist = Normal::new(mu.eval(z)?, sigma.eval(z)?)?;
                for _ in 0..y.len() {
                    out.push(dist.sample(rng));
                }
            }
            Self::NormalVec { mu, sigma, .. } => {
                let s = sigma.eval(z)?;
                for mg in mu {
                    let mut ws = mg.new_workspace();
                    let m = mg.eval_value(z, &mut ws)?;
                    out.push(Normal::new(m, s)?.sample(rng));
                }
            }
            Self::NormalKnownSd { mu, sigma, .. } => {
                for (mg, &si) in mu.iter().zip(sigma.iter()) {
                    let mut ws = mg.new_workspace();
                    let m = mg.eval_value(z, &mut ws)?;
                    out.push(Normal::new(m, si)?.sample(rng));
                }
            }
            Self::NormalVecSd { mu, sigma, .. } => {
                for (mg, sg) in mu.iter().zip(sigma.iter()) {
                    let mut wsm = mg.new_workspace();
                    let mut wss = sg.new_workspace();
                    let m = mg.eval_value(z, &mut wsm)?;
                    let s = sg.eval_value(z, &mut wss)?;
                    out.push(Normal::new(m, s)?.sample(rng));
                }
            }
            Self::LinearNormal {
                x_row_major,
                n_obs,
                n_feat,
                beta,
                intercept,
                sigma,
                ..
            } => {
                let s = sigma.eval(z)?;
                let etas = Self::eval_linear_eta(
                    z,
                    x_row_major,
                    *n_obs,
                    *n_feat,
                    beta,
                    intercept.as_ref(),
                )?;
                for eta in etas {
                    out.push(Normal::new(eta, s)?.sample(rng));
                }
            }
            Self::BernoulliProb { p, y, .. } => {
                let mut ws = p.new_workspace();
                let pv = p.eval_value(z, &mut ws)?.clamp(1e-12, 1.0 - 1e-12);
                let dist = Bernoulli::new(pv)?;
                for _ in 0..y.len() {
                    out.push(dist.sample(rng) as f64);
                }
            }
            Self::BinomialProb { n_trials, p, .. } => {
                let mut ws = p.new_workspace();
                let pv = p.eval_value(z, &mut ws)?.clamp(1e-12, 1.0 - 1e-12);
                let dist = Binomial::new(*n_trials, pv)?;
                out.push(dist.sample(rng) as f64);
            }
            Self::BernoulliLogit { logit_p, .. } => {
                for lg in logit_p {
                    let mut ws = lg.new_workspace();
                    let eta = lg.eval_value(z, &mut ws)?;
                    let pv = expit(eta).clamp(1e-12, 1.0 - 1e-12);
                    out.push(Bernoulli::new(pv)?.sample(rng) as f64);
                }
            }
            Self::LinearBernoulliLogit {
                x_row_major,
                n_obs,
                n_feat,
                beta,
                intercept,
                ..
            } => {
                let etas = Self::eval_linear_eta(
                    z,
                    x_row_major,
                    *n_obs,
                    *n_feat,
                    beta,
                    intercept.as_ref(),
                )?;
                for eta in etas {
                    let pv = expit(eta).clamp(1e-12, 1.0 - 1e-12);
                    out.push(Bernoulli::new(pv)?.sample(rng) as f64);
                }
            }
            Self::PoissonLog { log_rate, .. } => {
                for lg in log_rate {
                    let mut ws = lg.new_workspace();
                    let lam = lg.eval_value(z, &mut ws)?.clamp(-30.0, 20.0).exp();
                    out.push(Poisson::new(lam)?.sample(rng) as f64);
                }
            }
            Self::LinearPoissonLog {
                x_row_major,
                n_obs,
                n_feat,
                beta,
                intercept,
                ..
            } => {
                let lrs = Self::eval_linear_eta(
                    z,
                    x_row_major,
                    *n_obs,
                    *n_feat,
                    beta,
                    intercept.as_ref(),
                )?;
                for lr in lrs {
                    let lam = lr.clamp(-30.0, 20.0).exp();
                    out.push(Poisson::new(lam)?.sample(rng) as f64);
                }
            }
            Self::StudentT { df, loc, scale, .. } => {
                let nu = df.eval(z)?;
                let sc = scale.eval(z)?;
                let std_t = StudentT::new(nu)?;
                for lg in loc {
                    let mut ws = lg.new_workspace();
                    let lv = lg.eval_value(z, &mut ws)?;
                    out.push(lv + sc * std_t.sample(rng));
                }
            }
            Self::Exponential { rate, .. } => {
                for rg in rate {
                    let mut ws = rg.new_workspace();
                    let rv = rg.eval_value(z, &mut ws)?;
                    out.push(Exponential::new(rv)?.sample(rng));
                }
            }
            Self::Gamma { shape, rate, .. } => {
                let sh = shape.eval(z)?;
                for rg in rate {
                    let mut ws = rg.new_workspace();
                    let rv = rg.eval_value(z, &mut ws)?;
                    out.push(Gamma::new(sh, rv)?.sample(rng));
                }
            }
            Self::Beta { alpha, beta, .. } => {
                for (ag, bg) in alpha.iter().zip(beta.iter()) {
                    let mut wsa = ag.new_workspace();
                    let mut wsb = bg.new_workspace();
                    let av = ag.eval_value(z, &mut wsa)?;
                    let bv = bg.eval_value(z, &mut wsb)?;
                    out.push(Beta::new(av, bv)?.sample(rng));
                }
            }
            Self::Multinomial { probs, counts, .. } => {
                let n_tot: u64 = counts.iter().copied().sum();
                let mut ps = Vec::with_capacity(probs.len());
                for pg in probs {
                    let mut ws = pg.new_workspace();
                    ps.push(pg.eval_value(z, &mut ws)?.max(1e-12));
                }
                let sum_p: f64 = ps.iter().sum();
                for p in &mut ps {
                    *p /= sum_p;
                }
                let sample = Multinomial::new(n_tot, ps)?.sample(rng)?;
                out.extend(sample);
            }
        }
        Ok(())
    }
}

// =============================================================================
// ModelBuilder (First-Class Pure-Rust PPL DSL)
// =============================================================================

/// Pure-Rust probabilistic programming model builder wrapping [`GraphBuilder`].
///
/// Registers named prior random variables with automatic unconstrained
/// bijectors and exact log-determinant Jacobians, deterministic transforms,
/// fused and elementwise observed likelihoods, and arbitrary user potentials.
#[derive(Debug, Clone, Default)]
pub struct ModelBuilder {
    gb: GraphBuilder,
    prior_blocks: Vec<PriorBlockSpec>,
    constrained_rv_names: Vec<String>,
    prior_terms: Vec<Var>,
    jac_terms: Vec<Var>,
    lik_terms: Vec<Var>,
    potential_terms: Vec<Var>,
    deterministics: Vec<(String, Var)>,
    observations: Vec<ObsSpec>,
}

impl ModelBuilder {
    /// Create an empty probabilistic model builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Escape hatch for direct low-level [`GraphBuilder`] operations.
    pub fn graph_mut(&mut self) -> &mut GraphBuilder {
        &mut self.gb
    }

    fn resolve_finite_param(&mut self, name: &str, p: Param) -> SoResult<(Var, ScalarExprSpec)> {
        match p {
            Param::Const(c) => {
                if !c.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: name.to_owned(),
                        index: 0,
                    });
                }
                Ok((self.gb.constant(c), ScalarExprSpec::Const(c)))
            }
            Param::Var(v) => Ok((v, ScalarExprSpec::Var(v))),
        }
    }

    fn resolve_positive_param(&mut self, name: &str, p: Param) -> SoResult<(Var, ScalarExprSpec)> {
        match p {
            Param::Const(c) => {
                validate_positive(name, c)?;
                Ok((self.gb.constant(c), ScalarExprSpec::Const(c)))
            }
            Param::Var(v) => Ok((v, ScalarExprSpec::Var(v))),
        }
    }

    fn register_scalar_rv(
        &mut self,
        name: &str,
        bijector: Bijector,
        dist: PriorDistSpec,
    ) -> SoResult<(RvHandle, Var)> {
        let u_idx = self.gb.n_params();
        let c_idx = self.constrained_rv_names.len();
        let z_var = self.gb.param(name);
        let (x_var, ldj) = bijector.forward_and_log_det_var(&mut self.gb, z_var)?;
        self.jac_terms.push(ldj);
        self.constrained_rv_names.push(name.to_owned());
        self.prior_blocks.push(PriorBlockSpec {
            unconstrained_range: u_idx..(u_idx + 1),
            constrained_range: c_idx..(c_idx + 1),
            bijector,
            dist,
        });
        Ok((
            RvHandle {
                var: x_var,
                unconstrained_var: z_var,
                unconstrained_index: u_idx,
                constrained_index: c_idx,
            },
            x_var,
        ))
    }

    fn register_vec_rv(
        &mut self,
        name: &str,
        unconstrained_len: usize,
        constrained_names: Vec<String>,
        bijector: Bijector,
        dist: PriorDistSpec,
    ) -> SoResult<RvVecHandle> {
        let u_start = self.gb.n_params();
        let c_start = self.constrained_rv_names.len();
        let z_vars = self.gb.params(name, unconstrained_len);
        let (x_vars, ldj) = bijector.forward_and_log_det_vars(&mut self.gb, &z_vars)?;
        if x_vars.len() != constrained_names.len() {
            return Err(SoError::DimensionMismatch {
                context: format!("register_vec_rv({name}) constrained names"),
                expected: x_vars.len(),
                actual: constrained_names.len(),
            });
        }
        self.jac_terms.push(ldj);
        self.constrained_rv_names.extend(constrained_names);
        let c_end = self.constrained_rv_names.len();
        self.prior_blocks.push(PriorBlockSpec {
            unconstrained_range: u_start..(u_start + unconstrained_len),
            constrained_range: c_start..c_end,
            bijector,
            dist,
        });
        Ok(RvVecHandle {
            vars: x_vars,
            unconstrained_vars: z_vars,
            unconstrained_start: u_start,
            constrained_start: c_start,
        })
    }

    // -------------------------------------------------------------------------
    // Scalar Priors
    // -------------------------------------------------------------------------

    /// Register scalar Normal prior $x \sim \mathcal{N}(\mu, \sigma^2)$ (unconstrained).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid constants.
    pub fn normal(
        &mut self,
        name: &str,
        mu: impl Into<Param>,
        sigma: impl Into<Param>,
    ) -> SoResult<RvHandle> {
        let (mu_v, mu_s) = self.resolve_finite_param("mu", mu.into())?;
        let (sig_v, sig_s) = self.resolve_positive_param("sigma", sigma.into())?;
        let (h, x) = self.register_scalar_rv(
            name,
            Bijector::Identity,
            PriorDistSpec::Normal {
                mu: mu_s,
                sigma: sig_s,
                dim: 1,
            },
        )?;
        let lp = ad_logprob::normal_logpdf_var(&mut self.gb, x, mu_v, sig_v);
        self.prior_terms.push(lp);
        Ok(h)
    }

    /// Register scalar Half-Normal prior $x \sim \operatorname{HalfNormal}(\sigma)$ on $(0, \infty)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `sigma <= 0`.
    pub fn half_normal(&mut self, name: &str, sigma: impl Into<Param>) -> SoResult<RvHandle> {
        let (sig_v, sig_s) = self.resolve_positive_param("sigma", sigma.into())?;
        let (h, x) = self.register_scalar_rv(
            name,
            Bijector::Exp,
            PriorDistSpec::HalfNormal {
                sigma: sig_s,
                dim: 1,
            },
        )?;
        let lp = ad_logprob::half_normal_logpdf_var(&mut self.gb, x, sig_v);
        self.prior_terms.push(lp);
        Ok(h)
    }

    /// Register scalar location-scale Student-$t$ prior $x \sim t_\nu(\mu, s)$ (unconstrained).
    ///
    /// # Errors
    ///
    /// Returns validation errors if constant `df <= 0`, `scale <= 0`, or non-finite.
    pub fn student_t(
        &mut self,
        name: &str,
        df: impl Into<Param>,
        loc: impl Into<Param>,
        scale: impl Into<Param>,
    ) -> SoResult<RvHandle> {
        let (df_v, df_s) = self.resolve_positive_param("df", df.into())?;
        let (loc_v, loc_s) = self.resolve_finite_param("loc", loc.into())?;
        let (sc_v, sc_s) = self.resolve_positive_param("scale", scale.into())?;
        let (h, x) = self.register_scalar_rv(
            name,
            Bijector::Identity,
            PriorDistSpec::StudentT {
                df: df_s,
                loc: loc_s,
                scale: sc_s,
                dim: 1,
            },
        )?;
        let lp = ad_logprob::student_t_logpdf_var(&mut self.gb, x, df_v, loc_v, sc_v);
        self.prior_terms.push(lp);
        Ok(h)
    }

    /// Register scalar Cauchy prior $x \sim \operatorname{Cauchy}(\text{loc}, \text{scale})$.
    ///
    /// # Errors
    ///
    /// Returns validation errors on invalid constants.
    pub fn cauchy(
        &mut self,
        name: &str,
        loc: impl Into<Param>,
        scale: impl Into<Param>,
    ) -> SoResult<RvHandle> {
        let (loc_v, loc_s) = self.resolve_finite_param("loc", loc.into())?;
        let (sc_v, sc_s) = self.resolve_positive_param("scale", scale.into())?;
        let (h, x) = self.register_scalar_rv(
            name,
            Bijector::Identity,
            PriorDistSpec::Cauchy {
                loc: loc_s,
                scale: sc_s,
            },
        )?;
        let lp = ad_logprob::cauchy_logpdf_var(&mut self.gb, x, loc_v, sc_v);
        self.prior_terms.push(lp);
        Ok(h)
    }

    /// Register scalar Half-Cauchy prior $x \sim \operatorname{HalfCauchy}(\text{scale})$ on $(0, \infty)$.
    ///
    /// # Errors
    ///
    /// Returns validation errors if constant `scale <= 0`.
    pub fn half_cauchy(&mut self, name: &str, scale: impl Into<Param>) -> SoResult<RvHandle> {
        let (sc_v, sc_s) = self.resolve_positive_param("scale", scale.into())?;
        let (h, x) = self.register_scalar_rv(
            name,
            Bijector::Exp,
            PriorDistSpec::HalfCauchy { scale: sc_s },
        )?;
        let zero = self.gb.constant(0.0);
        let c_lp = ad_logprob::cauchy_logpdf_var(&mut self.gb, x, zero, sc_v);
        let ln2 = self.gb.constant(LN_2);
        let lp = self.gb.add(c_lp, ln2);
        self.prior_terms.push(lp);
        Ok(h)
    }

    /// Register scalar Exponential prior $x \sim \operatorname{Exp}(\lambda)$ on $(0, \infty)$.
    ///
    /// # Errors
    ///
    /// Returns validation errors if constant `rate <= 0`.
    pub fn exponential(&mut self, name: &str, rate: impl Into<Param>) -> SoResult<RvHandle> {
        let (rate_v, rate_s) = self.resolve_positive_param("rate", rate.into())?;
        let (h, x) = self.register_scalar_rv(
            name,
            Bijector::Exp,
            PriorDistSpec::Exponential {
                rate: rate_s,
                dim: 1,
            },
        )?;
        let lp = ad_logprob::exponential_logpdf_var(&mut self.gb, x, rate_v);
        self.prior_terms.push(lp);
        Ok(h)
    }

    /// Register scalar Gamma prior $x \sim \operatorname{Gamma}(\alpha, \beta)$ (shape-rate) on $(0, \infty)$.
    ///
    /// # Errors
    ///
    /// Returns validation errors if constant `shape <= 0` or `rate <= 0`.
    pub fn gamma(
        &mut self,
        name: &str,
        shape: impl Into<Param>,
        rate: impl Into<Param>,
    ) -> SoResult<RvHandle> {
        let (sh_v, sh_s) = self.resolve_positive_param("shape", shape.into())?;
        let (rt_v, rt_s) = self.resolve_positive_param("rate", rate.into())?;
        let (h, x) = self.register_scalar_rv(
            name,
            Bijector::Exp,
            PriorDistSpec::Gamma {
                shape: sh_s,
                rate: rt_s,
                dim: 1,
            },
        )?;
        let lp = ad_logprob::gamma_logpdf_var(&mut self.gb, x, sh_v, rt_v);
        self.prior_terms.push(lp);
        Ok(h)
    }

    /// Register scalar Inverse-Gamma prior $x \sim \operatorname{InvGamma}(\alpha, \beta)$ on $(0, \infty)$.
    ///
    /// # Errors
    ///
    /// Returns validation errors if constant `shape <= 0` or `scale <= 0`.
    pub fn inverse_gamma(
        &mut self,
        name: &str,
        shape: impl Into<Param>,
        scale: impl Into<Param>,
    ) -> SoResult<RvHandle> {
        let (sh_v, sh_s) = self.resolve_positive_param("shape", shape.into())?;
        let (sc_v, sc_s) = self.resolve_positive_param("scale", scale.into())?;
        let (h, x) = self.register_scalar_rv(
            name,
            Bijector::Exp,
            PriorDistSpec::InverseGamma {
                shape: sh_s,
                scale: sc_s,
            },
        )?;
        let lp = ad_logprob::inverse_gamma_logpdf_var(&mut self.gb, x, sh_v, sc_v);
        self.prior_terms.push(lp);
        Ok(h)
    }

    /// Register scalar Beta prior $x \sim \operatorname{Beta}(\alpha, \beta)$ on $(0, 1)$.
    ///
    /// # Errors
    ///
    /// Returns validation errors if constant `alpha <= 0` or `beta <= 0`.
    pub fn beta(
        &mut self,
        name: &str,
        alpha: impl Into<Param>,
        beta: impl Into<Param>,
    ) -> SoResult<RvHandle> {
        let (a_v, a_s) = self.resolve_positive_param("alpha", alpha.into())?;
        let (b_v, b_s) = self.resolve_positive_param("beta", beta.into())?;
        let (h, x) = self.register_scalar_rv(
            name,
            Bijector::interval(0.0, 1.0)?,
            PriorDistSpec::Beta {
                alpha: a_s,
                beta: b_s,
                dim: 1,
            },
        )?;
        let lp = ad_logprob::beta_logpdf_var(&mut self.gb, x, a_v, b_v);
        self.prior_terms.push(lp);
        Ok(h)
    }

    /// Register scalar Log-Normal prior $x \sim \operatorname{LogNormal}(\mu, \sigma)$ on $(0, \infty)$.
    ///
    /// # Errors
    ///
    /// Returns validation errors on non-finite `mu` or `sigma <= 0`.
    pub fn log_normal(
        &mut self,
        name: &str,
        mu: impl Into<Param>,
        sigma: impl Into<Param>,
    ) -> SoResult<RvHandle> {
        let (mu_v, mu_s) = self.resolve_finite_param("mu", mu.into())?;
        let (sig_v, sig_s) = self.resolve_positive_param("sigma", sigma.into())?;
        let (h, x) = self.register_scalar_rv(
            name,
            Bijector::Exp,
            PriorDistSpec::LogNormal {
                mu: mu_s,
                sigma: sig_s,
            },
        )?;
        let lp = ad_logprob::lognormal_logpdf_var(&mut self.gb, x, mu_v, sig_v);
        self.prior_terms.push(lp);
        Ok(h)
    }

    /// Register scalar Uniform prior $x \sim \operatorname{Uniform}(\text{low}, \text{high})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `low >= high`.
    pub fn uniform(&mut self, name: &str, low: f64, high: f64) -> SoResult<RvHandle> {
        let bij = Bijector::interval(low, high)?;
        let (h, _) = self.register_scalar_rv(name, bij, PriorDistSpec::Uniform { low, high })?;
        let lp = self.gb.constant(-(high - low).ln());
        self.prior_terms.push(lp);
        Ok(h)
    }

    /// Register scalar Laplace prior $x \sim \operatorname{Laplace}(\text{loc}, \text{scale})$.
    ///
    /// # Errors
    ///
    /// Returns validation errors on non-finite `loc` or `scale <= 0`.
    pub fn laplace(
        &mut self,
        name: &str,
        loc: impl Into<Param>,
        scale: impl Into<Param>,
    ) -> SoResult<RvHandle> {
        let (loc_v, loc_s) = self.resolve_finite_param("loc", loc.into())?;
        let (sc_v, sc_s) = self.resolve_positive_param("scale", scale.into())?;
        let (h, x) = self.register_scalar_rv(
            name,
            Bijector::Identity,
            PriorDistSpec::Laplace {
                loc: loc_s,
                scale: sc_s,
            },
        )?;
        let lp = ad_logprob::laplace_logpdf_var(&mut self.gb, x, loc_v, sc_v);
        self.prior_terms.push(lp);
        Ok(h)
    }

    // -------------------------------------------------------------------------
    // Vector & Structured Priors
    // -------------------------------------------------------------------------

    /// Register an i.i.d. vector of Normal priors $x_j \sim \mathcal{N}(\mu, \sigma^2)$ ($j = 0 \dots d-1$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0` or constants are invalid.
    pub fn normal_vec(
        &mut self,
        name: &str,
        dim: usize,
        mu: impl Into<Param>,
        sigma: impl Into<Param>,
    ) -> SoResult<RvVecHandle> {
        if dim == 0 {
            return Err(SoError::InvalidInput(format!(
                "normal_vec({name}) requires dim >= 1"
            )));
        }
        let (mu_v, mu_s) = self.resolve_finite_param("mu", mu.into())?;
        let (sig_v, sig_s) = self.resolve_positive_param("sigma", sigma.into())?;
        let c_names: Vec<String> = (0..dim).map(|i| format!("{name}[{i}]")).collect();
        let h = self.register_vec_rv(
            name,
            dim,
            c_names,
            Bijector::Identity,
            PriorDistSpec::Normal {
                mu: mu_s,
                sigma: sig_s,
                dim,
            },
        )?;
        for &xv in &h.vars {
            let lp = ad_logprob::normal_logpdf_var(&mut self.gb, xv, mu_v, sig_v);
            self.prior_terms.push(lp);
        }
        Ok(h)
    }

    /// Register a strictly increasing ordered vector with Normal prior components
    /// ($x_0 < x_1 < \dots < x_{d-1}$, using [`Bijector::Ordered`]).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0` or constants are invalid.
    pub fn ordered_normal(
        &mut self,
        name: &str,
        dim: usize,
        mu: impl Into<Param>,
        sigma: impl Into<Param>,
    ) -> SoResult<RvVecHandle> {
        if dim == 0 {
            return Err(SoError::InvalidInput(format!(
                "ordered_normal({name}) requires dim >= 1"
            )));
        }
        let (mu_v, mu_s) = self.resolve_finite_param("mu", mu.into())?;
        let (sig_v, sig_s) = self.resolve_positive_param("sigma", sigma.into())?;
        let c_names: Vec<String> = (0..dim).map(|i| format!("{name}[{i}]")).collect();
        let h = self.register_vec_rv(
            name,
            dim,
            c_names,
            Bijector::Ordered,
            PriorDistSpec::OrderedNormal {
                mu: mu_s,
                sigma: sig_s,
                dim,
            },
        )?;
        for &xv in &h.vars {
            let lp = ad_logprob::normal_logpdf_var(&mut self.gb, xv, mu_v, sig_v);
            self.prior_terms.push(lp);
        }
        Ok(h)
    }

    /// Register a vector of positive Half-Normal priors $x_j \sim \operatorname{HalfNormal}(\sigma)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0` or `sigma <= 0`.
    pub fn half_normal_vec(
        &mut self,
        name: &str,
        dim: usize,
        sigma: impl Into<Param>,
    ) -> SoResult<RvVecHandle> {
        if dim == 0 {
            return Err(SoError::InvalidInput(format!(
                "half_normal_vec({name}) requires dim >= 1"
            )));
        }
        let (sig_v, sig_s) = self.resolve_positive_param("sigma", sigma.into())?;
        let c_names: Vec<String> = (0..dim).map(|i| format!("{name}[{i}]")).collect();
        let h = self.register_vec_rv(
            name,
            dim,
            c_names,
            Bijector::Exp,
            PriorDistSpec::HalfNormal { sigma: sig_s, dim },
        )?;
        for &xv in &h.vars {
            let lp = ad_logprob::half_normal_logpdf_var(&mut self.gb, xv, sig_v);
            self.prior_terms.push(lp);
        }
        Ok(h)
    }

    /// Register a vector of i.i.d. Student-$t$ priors.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0` or constants are invalid.
    pub fn student_t_vec(
        &mut self,
        name: &str,
        dim: usize,
        df: impl Into<Param>,
        loc: impl Into<Param>,
        scale: impl Into<Param>,
    ) -> SoResult<RvVecHandle> {
        if dim == 0 {
            return Err(SoError::InvalidInput(format!(
                "student_t_vec({name}) requires dim >= 1"
            )));
        }
        let (df_v, df_s) = self.resolve_positive_param("df", df.into())?;
        let (loc_v, loc_s) = self.resolve_finite_param("loc", loc.into())?;
        let (sc_v, sc_s) = self.resolve_positive_param("scale", scale.into())?;
        let c_names: Vec<String> = (0..dim).map(|i| format!("{name}[{i}]")).collect();
        let h = self.register_vec_rv(
            name,
            dim,
            c_names,
            Bijector::Identity,
            PriorDistSpec::StudentT {
                df: df_s,
                loc: loc_s,
                scale: sc_s,
                dim,
            },
        )?;
        for &xv in &h.vars {
            let lp = ad_logprob::student_t_logpdf_var(&mut self.gb, xv, df_v, loc_v, sc_v);
            self.prior_terms.push(lp);
        }
        Ok(h)
    }

    /// Register a vector of i.i.d. Exponential priors.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0` or `rate <= 0`.
    pub fn exponential_vec(
        &mut self,
        name: &str,
        dim: usize,
        rate: impl Into<Param>,
    ) -> SoResult<RvVecHandle> {
        if dim == 0 {
            return Err(SoError::InvalidInput(format!(
                "exponential_vec({name}) requires dim >= 1"
            )));
        }
        let (rt_v, rt_s) = self.resolve_positive_param("rate", rate.into())?;
        let c_names: Vec<String> = (0..dim).map(|i| format!("{name}[{i}]")).collect();
        let h = self.register_vec_rv(
            name,
            dim,
            c_names,
            Bijector::Exp,
            PriorDistSpec::Exponential { rate: rt_s, dim },
        )?;
        for &xv in &h.vars {
            let lp = ad_logprob::exponential_logpdf_var(&mut self.gb, xv, rt_v);
            self.prior_terms.push(lp);
        }
        Ok(h)
    }

    /// Register a vector of i.i.d. Gamma priors.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0` or constants are invalid.
    pub fn gamma_vec(
        &mut self,
        name: &str,
        dim: usize,
        shape: impl Into<Param>,
        rate: impl Into<Param>,
    ) -> SoResult<RvVecHandle> {
        if dim == 0 {
            return Err(SoError::InvalidInput(format!(
                "gamma_vec({name}) requires dim >= 1"
            )));
        }
        let (sh_v, sh_s) = self.resolve_positive_param("shape", shape.into())?;
        let (rt_v, rt_s) = self.resolve_positive_param("rate", rate.into())?;
        let c_names: Vec<String> = (0..dim).map(|i| format!("{name}[{i}]")).collect();
        let h = self.register_vec_rv(
            name,
            dim,
            c_names,
            Bijector::Exp,
            PriorDistSpec::Gamma {
                shape: sh_s,
                rate: rt_s,
                dim,
            },
        )?;
        for &xv in &h.vars {
            let lp = ad_logprob::gamma_logpdf_var(&mut self.gb, xv, sh_v, rt_v);
            self.prior_terms.push(lp);
        }
        Ok(h)
    }

    /// Register a vector of i.i.d. Beta priors on $(0, 1)^d$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0` or constants are invalid.
    pub fn beta_vec(
        &mut self,
        name: &str,
        dim: usize,
        alpha: impl Into<Param>,
        beta: impl Into<Param>,
    ) -> SoResult<RvVecHandle> {
        if dim == 0 {
            return Err(SoError::InvalidInput(format!(
                "beta_vec({name}) requires dim >= 1"
            )));
        }
        let (a_v, a_s) = self.resolve_positive_param("alpha", alpha.into())?;
        let (b_v, b_s) = self.resolve_positive_param("beta", beta.into())?;
        let c_names: Vec<String> = (0..dim).map(|i| format!("{name}[{i}]")).collect();
        let h = self.register_vec_rv(
            name,
            dim,
            c_names,
            Bijector::interval(0.0, 1.0)?,
            PriorDistSpec::Beta {
                alpha: a_s,
                beta: b_s,
                dim,
            },
        )?;
        for &xv in &h.vars {
            let lp = ad_logprob::beta_logpdf_var(&mut self.gb, xv, a_v, b_v);
            self.prior_terms.push(lp);
        }
        Ok(h)
    }

    /// Register a Dirichlet simplex prior $w \sim \operatorname{Dirichlet}(\alpha)$
    /// with fixed concentration vector `alpha` ($K \ge 2$), mapped via [`Bijector::Simplex`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `alpha.len() < 2` or any entry is non-positive.
    pub fn dirichlet(&mut self, name: &str, alpha: &[f64]) -> SoResult<RvVecHandle> {
        if alpha.len() < 2 {
            return Err(SoError::InvalidInput(format!(
                "dirichlet({name}) requires at least 2 categories, got {}",
                alpha.len()
            )));
        }
        let mut alpha_vars = Vec::with_capacity(alpha.len());
        let mut alpha_specs = Vec::with_capacity(alpha.len());
        for (i, &ai) in alpha.iter().enumerate() {
            validate_positive(&format!("alpha[{i}]"), ai)?;
            alpha_vars.push(self.gb.constant(ai));
            alpha_specs.push(ScalarExprSpec::Const(ai));
        }
        let k = alpha.len();
        let c_names: Vec<String> = (0..k).map(|i| format!("{name}[{i}]")).collect();
        let h = self.register_vec_rv(
            name,
            k - 1,
            c_names,
            Bijector::Simplex,
            PriorDistSpec::Dirichlet { alpha: alpha_specs },
        )?;
        let lp = ad_logprob::dirichlet_logpdf_var(&mut self.gb, &h.vars, &alpha_vars)?;
        self.prior_terms.push(lp);
        Ok(h)
    }

    /// Register a hierarchical Dirichlet simplex prior with differentiable `Var` concentrations.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `alpha.len() < 2`.
    pub fn dirichlet_vars(&mut self, name: &str, alpha: &[Var]) -> SoResult<RvVecHandle> {
        if alpha.len() < 2 {
            return Err(SoError::InvalidInput(format!(
                "dirichlet_vars({name}) requires at least 2 categories, got {}",
                alpha.len()
            )));
        }
        let k = alpha.len();
        let alpha_specs = alpha.iter().map(|&v| ScalarExprSpec::Var(v)).collect();
        let c_names: Vec<String> = (0..k).map(|i| format!("{name}[{i}]")).collect();
        let h = self.register_vec_rv(
            name,
            k - 1,
            c_names,
            Bijector::Simplex,
            PriorDistSpec::Dirichlet { alpha: alpha_specs },
        )?;
        let lp = ad_logprob::dirichlet_logpdf_var(&mut self.gb, &h.vars, alpha)?;
        self.prior_terms.push(lp);
        Ok(h)
    }

    /// Register an LKJ Cholesky correlation-factor prior $L \sim \operatorname{LKJCholesky}(d, \eta)$
    /// mapped via [`Bijector::CholeskyCorr`].
    ///
    /// The returned [`RvVecHandle`] contains the `d(d+1)/2` packed row-major
    /// lower-triangular entries `L[i, j]` ($0 \le j \le i < d$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim < 2` or constant `eta <= 0`.
    pub fn lkj_cholesky(
        &mut self,
        name: &str,
        dim: usize,
        eta: impl Into<Param>,
    ) -> SoResult<RvVecHandle> {
        if dim < 2 {
            return Err(SoError::InvalidInput(format!(
                "lkj_cholesky({name}) requires dim >= 2, got {dim}"
            )));
        }
        let (eta_v, eta_s) = self.resolve_positive_param("eta", eta.into())?;
        let bij = Bijector::cholesky_corr(dim)?;
        let u_len = dim * (dim - 1) / 2;
        let mut c_names = Vec::with_capacity(lower_tri_len(dim));
        for i in 0..dim {
            for j in 0..=i {
                c_names.push(format!("{name}[{i},{j}]"));
            }
        }
        let h = self.register_vec_rv(
            name,
            u_len,
            c_names,
            bij,
            PriorDistSpec::LkjCholesky { dim, eta: eta_s },
        )?;
        let lp = ad_logprob::lkj_cholesky_logpdf_var(&mut self.gb, dim, &h.vars, eta_v)?;
        self.prior_terms.push(lp);
        Ok(h)
    }

    // -------------------------------------------------------------------------
    // Deterministic Algebra & Named Deterministics
    // -------------------------------------------------------------------------

    /// Embed a constant scalar in the model graph.
    pub fn constant(&mut self, value: f64) -> Var {
        self.gb.constant(value)
    }

    /// Addition $a + b$.
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        self.gb.add(a, b)
    }

    /// Subtraction $a - b$.
    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        self.gb.sub(a, b)
    }

    /// Multiplication $a \cdot b$.
    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        self.gb.mul(a, b)
    }

    /// Division $a / b$.
    pub fn div(&mut self, a: Var, b: Var) -> Var {
        self.gb.div(a, b)
    }

    /// Negation $-v$.
    pub fn neg(&mut self, v: Var) -> Var {
        self.gb.neg(v)
    }

    /// Exponential $e^v$.
    pub fn exp(&mut self, v: Var) -> Var {
        self.gb.exp(v)
    }

    /// Natural logarithm $\ln(v)$.
    pub fn ln(&mut self, v: Var) -> Var {
        self.gb.ln(v)
    }

    /// Cancellation-free $\ln(1 + v)$.
    pub fn ln_1p(&mut self, v: Var) -> Var {
        self.gb.ln_1p(v)
    }

    /// Square root $\sqrt{v}$.
    pub fn sqrt(&mut self, v: Var) -> Var {
        self.gb.sqrt(v)
    }

    /// Square $v^2$.
    pub fn square(&mut self, v: Var) -> Var {
        self.gb.square(v)
    }

    /// Absolute value $|v|$.
    pub fn abs(&mut self, v: Var) -> Var {
        self.gb.abs(v)
    }

    /// Hyperbolic tangent $\tanh(v)$.
    pub fn tanh(&mut self, v: Var) -> Var {
        self.gb.tanh(v)
    }

    /// Logistic sigmoid $\operatorname{expit}(v) = (1 + e^{-v})^{-1}$.
    pub fn expit(&mut self, v: Var) -> Var {
        self.gb.expit(v)
    }

    /// Overflow-safe softplus $\ln(1 + e^v)$.
    pub fn softplus(&mut self, v: Var) -> Var {
        self.gb.softplus(v)
    }

    /// Log-odds $\operatorname{logit}(v)$.
    pub fn logit(&mut self, v: Var) -> Var {
        self.gb.logit(v)
    }

    /// Log-gamma $\ln \Gamma(v)$.
    pub fn lgamma(&mut self, v: Var) -> Var {
        self.gb.lgamma(v)
    }

    /// Fused dot product $\sum_i a_i b_i$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `lhs.len() != rhs.len()`.
    pub fn dot(&mut self, lhs: &[Var], rhs: &[Var]) -> SoResult<Var> {
        self.gb.dot(lhs, rhs)
    }

    /// Fused constant-weighted linear combination $\sum_i w_i v_i$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn linear_combination(&mut self, weights: &[f64], vars: &[Var]) -> SoResult<Var> {
        self.gb.linear_combination(weights, vars)
    }

    /// Fused sum $\sum_i v_i$.
    pub fn sum(&mut self, vars: &[Var]) -> Var {
        self.gb.sum(vars)
    }

    /// Fused log-sum-exp $\ln \sum_i e^{v_i}$.
    pub fn logsumexp(&mut self, vars: &[Var]) -> Var {
        self.gb.logsumexp(vars)
    }

    /// Record a named deterministic expression to be included in posterior draws.
    pub fn deterministic(&mut self, name: impl Into<String>, var: Var) -> Var {
        self.deterministics.push((name.into(), var));
        var
    }

    // -------------------------------------------------------------------------
    // Observed Likelihoods & Potentials
    // -------------------------------------------------------------------------

    /// Observe i.i.d. Normal data $y_i \sim \mathcal{N}(\mu, \sigma^2)$ using the
    /// fused $O(1)$ Welford sufficient-statistics node `normal_logpdf_sum`.
    ///
    /// # Errors
    ///
    /// Returns validation errors if `y` is empty or non-finite, or constant `sigma <= 0`.
    pub fn observe_normal(
        &mut self,
        name: impl Into<String>,
        mu: impl Into<Param>,
        sigma: impl Into<Param>,
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_slice("y", y)?;
        let (mu_v, mu_s) = self.resolve_finite_param("mu", mu.into())?;
        let (sig_v, sig_s) = self.resolve_positive_param("sigma", sigma.into())?;
        let ll = self.gb.normal_logpdf_sum(mu_v, sig_v, y)?;
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::NormalScalar {
            name: name.into(),
            mu: mu_s,
            sigma: sig_s,
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe heteroscedastic-mean Normal data $y_i \sim \mathcal{N}(\mu_i, \sigma^2)$
    /// with per-observation mean `mu[i]` and shared scale `sigma`.
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch, non-finite, or invalid parameter errors.
    pub fn observe_normal_vec(
        &mut self,
        name: impl Into<String>,
        mu: &[Var],
        sigma: impl Into<Param>,
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_slice("y", y)?;
        if mu.len() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_normal_vec mu vs y".to_owned(),
                expected: y.len(),
                actual: mu.len(),
            });
        }
        let (sig_v, sig_s) = self.resolve_positive_param("sigma", sigma.into())?;
        let mut terms = Vec::with_capacity(y.len());
        for (&mi, &yi) in mu.iter().zip(y.iter()) {
            let yv = self.gb.constant(yi);
            terms.push(ad_logprob::normal_logpdf_var(&mut self.gb, yv, mi, sig_v));
        }
        let ll = self.gb.sum(&terms);
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::NormalVec {
            name: name.into(),
            mu: mu.to_vec(),
            sigma: sig_s,
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe Normal data $y_i \sim \mathcal{N}(\mu_i, \sigma_i^2)$ with known
    /// per-observation standard deviations `sigma[i]` (e.g. meta-analysis / Eight Schools).
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch, non-finite, or non-positive `sigma[i]` errors.
    pub fn observe_normal_known_sd(
        &mut self,
        name: impl Into<String>,
        mu: &[Var],
        sigma: &[f64],
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_slice("y", y)?;
        validate_finite_slice("sigma", sigma)?;
        if mu.len() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_normal_known_sd mu vs y".to_owned(),
                expected: y.len(),
                actual: mu.len(),
            });
        }
        if sigma.len() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_normal_known_sd sigma vs y".to_owned(),
                expected: y.len(),
                actual: sigma.len(),
            });
        }
        let mut terms = Vec::with_capacity(y.len());
        for (i, ((&mi, &si), &yi)) in mu.iter().zip(sigma.iter()).zip(y.iter()).enumerate() {
            validate_positive(&format!("sigma[{i}]"), si)?;
            let yv = self.gb.constant(yi);
            let sv = self.gb.constant(si);
            terms.push(ad_logprob::normal_logpdf_var(&mut self.gb, yv, mi, sv));
        }
        let ll = self.gb.sum(&terms);
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::NormalKnownSd {
            name: name.into(),
            mu: mu.to_vec(),
            sigma: sigma.to_vec(),
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe Normal data $y_i \sim \mathcal{N}(\mu_i, \sigma_i^2)$ with differentiable
    /// per-observation mean `mu[i]` and scale `sigma[i]`.
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch or non-finite errors.
    pub fn observe_normal_vec_sd(
        &mut self,
        name: impl Into<String>,
        mu: &[Var],
        sigma: &[Var],
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_slice("y", y)?;
        if mu.len() != y.len() || sigma.len() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_normal_vec_sd mu/sigma vs y".to_owned(),
                expected: y.len(),
                actual: if mu.len() != y.len() {
                    mu.len()
                } else {
                    sigma.len()
                },
            });
        }
        let mut terms = Vec::with_capacity(y.len());
        for ((&mi, &si), &yi) in mu.iter().zip(sigma.iter()).zip(y.iter()) {
            let yv = self.gb.constant(yi);
            terms.push(ad_logprob::normal_logpdf_var(&mut self.gb, yv, mi, si));
        }
        let ll = self.gb.sum(&terms);
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::NormalVecSd {
            name: name.into(),
            mu: mu.to_vec(),
            sigma: sigma.to_vec(),
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe linear-Gaussian regression $y_i \sim \mathcal{N}(\alpha + x_i^\top \beta, \sigma^2)$
    /// using the fused [`GraphBuilder::linear_normal_logpdf_sum`] primitive.
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch, non-finite, or invalid `sigma` errors.
    pub fn observe_linear_normal(
        &mut self,
        name: impl Into<String>,
        x: MatRef<'_, f64>,
        beta: &[Var],
        intercept: Option<Var>,
        sigma: impl Into<Param>,
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;
        if x.nrows() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_linear_normal x rows vs y".to_owned(),
                expected: x.nrows(),
                actual: y.len(),
            });
        }
        if x.ncols() != beta.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_linear_normal x cols vs beta".to_owned(),
                expected: x.ncols(),
                actual: beta.len(),
            });
        }
        let (sig_v, sig_s) = self.resolve_positive_param("sigma", sigma.into())?;

        let ll = match intercept {
            Some(alpha) => {
                let n = x.nrows();
                let p = x.ncols();
                let mut aug_x = Mat::<f64>::zeros(n, p + 1);
                for i in 0..n {
                    aug_x[(i, 0)] = 1.0;
                    for j in 0..p {
                        aug_x[(i, j + 1)] = x[(i, j)];
                    }
                }
                let mut aug_beta = Vec::with_capacity(p + 1);
                aug_beta.push(alpha);
                aug_beta.extend_from_slice(beta);
                self.gb
                    .linear_normal_logpdf_sum(&aug_beta, sig_v, aug_x.as_ref(), y)?
            }
            None => self.gb.linear_normal_logpdf_sum(beta, sig_v, x, y)?,
        };
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::LinearNormal {
            name: name.into(),
            x_row_major: mat_to_row_major(x),
            n_obs: x.nrows(),
            n_feat: x.ncols(),
            beta: beta.to_vec(),
            intercept,
            sigma: sig_s,
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe i.i.d. Bernoulli data $y_i \in \{0, 1\}$ with probability `p` in $(0, 1)$.
    ///
    /// # Errors
    ///
    /// Returns errors if `y` is empty, non-finite, or outside `[0, 1]`.
    pub fn observe_bernoulli(
        &mut self,
        name: impl Into<String>,
        p: Var,
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_slice("y", y)?;
        let mut sum_y = 0.0_f64;
        for (i, &yi) in y.iter().enumerate() {
            if !(0.0..=1.0).contains(&yi) {
                return Err(SoError::InvalidInput(format!(
                    "observe_bernoulli: y[{i}] must lie in [0, 1], got {yi}"
                )));
            }
            sum_y += yi;
        }
        let n_f = y.len() as f64;
        let ln_p = self.gb.ln(p);
        let neg_p = self.gb.neg(p);
        let ln_1mp = self.gb.ln_1p(neg_p);
        let c_sy = self.gb.constant(sum_y);
        let c_ny = self.gb.constant(n_f - sum_y);
        let t1 = self.gb.mul(c_sy, ln_p);
        let t2 = self.gb.mul(c_ny, ln_1mp);
        let ll = self.gb.add(t1, t2);
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::BernoulliProb {
            name: name.into(),
            p,
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe Binomial count $k \sim \operatorname{Binomial}(n, p)$ with probability `p` in $(0, 1)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `k > n_trials`.
    pub fn observe_binomial(
        &mut self,
        name: impl Into<String>,
        n_trials: u64,
        p: Var,
        k: u64,
    ) -> SoResult<()> {
        if k > n_trials {
            return Err(SoError::InvalidInput(format!(
                "observe_binomial: k ({k}) exceeds n_trials ({n_trials})"
            )));
        }
        let c_comb = self.gb.constant(ln_binomial(n_trials, k));
        let ln_p = self.gb.ln(p);
        let neg_p = self.gb.neg(p);
        let ln_1mp = self.gb.ln_1p(neg_p);
        let c_k = self.gb.constant(k as f64);
        let c_nk = self.gb.constant((n_trials - k) as f64);
        let t1 = self.gb.mul(c_k, ln_p);
        let t2 = self.gb.mul(c_nk, ln_1mp);
        let ll = self.gb.sum(&[c_comb, t1, t2]);
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::BinomialProb {
            name: name.into(),
            n_trials,
            p,
            k,
        });
        Ok(())
    }

    /// Observe Bernoulli-logit data $y_i \sim \operatorname{Bernoulli}(\operatorname{expit}(\eta_i))$.
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch, non-finite, or out-of-range `y` errors.
    pub fn observe_bernoulli_logit(
        &mut self,
        name: impl Into<String>,
        logit_p: &[Var],
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_slice("y", y)?;
        if logit_p.len() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_bernoulli_logit logit_p vs y".to_owned(),
                expected: y.len(),
                actual: logit_p.len(),
            });
        }
        let mut terms = Vec::with_capacity(y.len());
        for (i, (&eta, &yi)) in logit_p.iter().zip(y.iter()).enumerate() {
            if !(0.0..=1.0).contains(&yi) {
                return Err(SoError::InvalidInput(format!(
                    "observe_bernoulli_logit: y[{i}] must lie in [0, 1], got {yi}"
                )));
            }
            let yv = self.gb.constant(yi);
            terms.push(ad_logprob::bernoulli_logit_logpmf_var(
                &mut self.gb,
                yv,
                eta,
            ));
        }
        let ll = self.gb.sum(&terms);
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::BernoulliLogit {
            name: name.into(),
            logit_p: logit_p.to_vec(),
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe logistic regression $y_i \sim \operatorname{Bernoulli}(\operatorname{expit}(\alpha + x_i^\top \beta))$
    /// using the fused [`GraphBuilder::linear_bernoulli_logit_logpmf_sum`] primitive.
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch, non-finite, or out-of-range `y` errors.
    pub fn observe_linear_bernoulli_logit(
        &mut self,
        name: impl Into<String>,
        x: MatRef<'_, f64>,
        beta: &[Var],
        intercept: Option<Var>,
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;
        if x.nrows() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_linear_bernoulli_logit x rows vs y".to_owned(),
                expected: x.nrows(),
                actual: y.len(),
            });
        }
        if x.ncols() != beta.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_linear_bernoulli_logit x cols vs beta".to_owned(),
                expected: x.ncols(),
                actual: beta.len(),
            });
        }
        let ll = match intercept {
            Some(alpha) => {
                let n = x.nrows();
                let p = x.ncols();
                let mut aug_x = Mat::<f64>::zeros(n, p + 1);
                for i in 0..n {
                    aug_x[(i, 0)] = 1.0;
                    for j in 0..p {
                        aug_x[(i, j + 1)] = x[(i, j)];
                    }
                }
                let mut aug_beta = Vec::with_capacity(p + 1);
                aug_beta.push(alpha);
                aug_beta.extend_from_slice(beta);
                self.gb
                    .linear_bernoulli_logit_logpmf_sum(&aug_beta, aug_x.as_ref(), y)?
            }
            None => self.gb.linear_bernoulli_logit_logpmf_sum(beta, x, y)?,
        };
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::LinearBernoulliLogit {
            name: name.into(),
            x_row_major: mat_to_row_major(x),
            n_obs: x.nrows(),
            n_feat: x.ncols(),
            beta: beta.to_vec(),
            intercept,
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe Poisson log-rate counts $y_i \sim \operatorname{Poisson}(e^{\eta_i})$.
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch, non-finite, or negative count errors.
    pub fn observe_poisson_log(
        &mut self,
        name: impl Into<String>,
        log_rate: &[Var],
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_slice("y", y)?;
        if log_rate.len() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_poisson_log log_rate vs y".to_owned(),
                expected: y.len(),
                actual: log_rate.len(),
            });
        }
        let mut terms = Vec::with_capacity(y.len());
        for (i, (&lr, &yi)) in log_rate.iter().zip(y.iter()).enumerate() {
            if yi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "observe_poisson_log: y[{i}] must be non-negative, got {yi}"
                )));
            }
            let yv = self.gb.constant(yi);
            terms.push(ad_logprob::poisson_log_logpmf_var(&mut self.gb, yv, lr));
        }
        let ll = self.gb.sum(&terms);
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::PoissonLog {
            name: name.into(),
            log_rate: log_rate.to_vec(),
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe Poisson log-linear regression $y_i \sim \operatorname{Poisson}(\exp(\alpha + x_i^\top \beta))$.
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch, non-finite, or negative count errors.
    pub fn observe_linear_poisson_log(
        &mut self,
        name: impl Into<String>,
        x: MatRef<'_, f64>,
        beta: &[Var],
        intercept: Option<Var>,
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;
        if x.nrows() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_linear_poisson_log x rows vs y".to_owned(),
                expected: x.nrows(),
                actual: y.len(),
            });
        }
        if x.ncols() != beta.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_linear_poisson_log x cols vs beta".to_owned(),
                expected: x.ncols(),
                actual: beta.len(),
            });
        }
        let x_rm = mat_to_row_major(x);
        let n_obs = x.nrows();
        let n_feat = x.ncols();
        let mut terms = Vec::with_capacity(n_obs);
        for (i, &yi) in y.iter().enumerate() {
            if yi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "observe_linear_poisson_log: y[{i}] must be non-negative, got {yi}"
                )));
            }
            let row = &x_rm[(i * n_feat)..((i + 1) * n_feat)];
            let lin = self.gb.linear_combination(row, beta)?;
            let lr = match intercept {
                Some(a) => self.gb.add(a, lin),
                None => lin,
            };
            let yv = self.gb.constant(yi);
            terms.push(ad_logprob::poisson_log_logpmf_var(&mut self.gb, yv, lr));
        }
        let ll = self.gb.sum(&terms);
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::LinearPoissonLog {
            name: name.into(),
            x_row_major: x_rm,
            n_obs,
            n_feat,
            beta: beta.to_vec(),
            intercept,
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe Student-$t$ data $y_i \sim t_\nu(\text{loc}_i, \text{scale})$.
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch or invalid parameter errors.
    pub fn observe_student_t(
        &mut self,
        name: impl Into<String>,
        df: impl Into<Param>,
        loc: &[Var],
        scale: impl Into<Param>,
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_slice("y", y)?;
        if loc.len() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_student_t loc vs y".to_owned(),
                expected: y.len(),
                actual: loc.len(),
            });
        }
        let (df_v, df_s) = self.resolve_positive_param("df", df.into())?;
        let (sc_v, sc_s) = self.resolve_positive_param("scale", scale.into())?;
        let mut terms = Vec::with_capacity(y.len());
        for (&lv, &yi) in loc.iter().zip(y.iter()) {
            let yv = self.gb.constant(yi);
            terms.push(ad_logprob::student_t_logpdf_var(
                &mut self.gb,
                yv,
                df_v,
                lv,
                sc_v,
            ));
        }
        let ll = self.gb.sum(&terms);
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::StudentT {
            name: name.into(),
            df: df_s,
            loc: loc.to_vec(),
            scale: sc_s,
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe Exponential data $y_i \sim \operatorname{Exp}(\lambda_i)$ ($y_i \ge 0$).
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch, non-finite, or negative `y` errors.
    pub fn observe_exponential(
        &mut self,
        name: impl Into<String>,
        rate: &[Var],
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_slice("y", y)?;
        if rate.len() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_exponential rate vs y".to_owned(),
                expected: y.len(),
                actual: rate.len(),
            });
        }
        let mut terms = Vec::with_capacity(y.len());
        for (i, (&rv, &yi)) in rate.iter().zip(y.iter()).enumerate() {
            if yi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "observe_exponential: y[{i}] must be non-negative, got {yi}"
                )));
            }
            let yv = self.gb.constant(yi);
            terms.push(ad_logprob::exponential_logpdf_var(&mut self.gb, yv, rv));
        }
        let ll = self.gb.sum(&terms);
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::Exponential {
            name: name.into(),
            rate: rate.to_vec(),
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe Gamma data $y_i \sim \operatorname{Gamma}(\text{shape}, \text{rate}_i)$ ($y_i > 0$).
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch, non-finite, or non-positive `y` errors.
    pub fn observe_gamma(
        &mut self,
        name: impl Into<String>,
        shape: impl Into<Param>,
        rate: &[Var],
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_slice("y", y)?;
        if rate.len() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_gamma rate vs y".to_owned(),
                expected: y.len(),
                actual: rate.len(),
            });
        }
        let (sh_v, sh_s) = self.resolve_positive_param("shape", shape.into())?;
        let mut terms = Vec::with_capacity(y.len());
        for (i, (&rv, &yi)) in rate.iter().zip(y.iter()).enumerate() {
            validate_positive(&format!("y[{i}]"), yi)?;
            let yv = self.gb.constant(yi);
            terms.push(ad_logprob::gamma_logpdf_var(&mut self.gb, yv, sh_v, rv));
        }
        let ll = self.gb.sum(&terms);
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::Gamma {
            name: name.into(),
            shape: sh_s,
            rate: rate.to_vec(),
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe Beta data $y_i \sim \operatorname{Beta}(\alpha_i, \beta_i)$ ($y_i \in (0, 1)$).
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch, non-finite, or out-of-range `y` errors.
    pub fn observe_beta(
        &mut self,
        name: impl Into<String>,
        alpha: &[Var],
        beta: &[Var],
        y: &[f64],
    ) -> SoResult<()> {
        validate_non_empty("y", y)?;
        validate_finite_slice("y", y)?;
        if alpha.len() != y.len() || beta.len() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_beta alpha/beta vs y".to_owned(),
                expected: y.len(),
                actual: if alpha.len() != y.len() {
                    alpha.len()
                } else {
                    beta.len()
                },
            });
        }
        let mut terms = Vec::with_capacity(y.len());
        for (i, ((&av, &bv), &yi)) in alpha.iter().zip(beta.iter()).zip(y.iter()).enumerate() {
            if !(0.0 < yi && yi < 1.0) {
                return Err(SoError::InvalidInput(format!(
                    "observe_beta: y[{i}] must lie strictly in (0, 1), got {yi}"
                )));
            }
            let yv = self.gb.constant(yi);
            terms.push(ad_logprob::beta_logpdf_var(&mut self.gb, yv, av, bv));
        }
        let ll = self.gb.sum(&terms);
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::Beta {
            name: name.into(),
            alpha: alpha.to_vec(),
            beta: beta.to_vec(),
            y: y.to_vec(),
        });
        Ok(())
    }

    /// Observe Multinomial count vector $\mathbf{k} \sim \operatorname{Multinomial}(N, \mathbf{p})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `counts.len() < 2`, or
    /// [`SoError::DimensionMismatch`] if `probs.len() != counts.len()`.
    pub fn observe_multinomial(
        &mut self,
        name: impl Into<String>,
        probs: &[Var],
        counts: &[u64],
    ) -> SoResult<()> {
        if counts.len() < 2 {
            return Err(SoError::InvalidInput(format!(
                "observe_multinomial requires at least 2 categories, got {}",
                counts.len()
            )));
        }
        if probs.len() != counts.len() {
            return Err(SoError::DimensionMismatch {
                context: "observe_multinomial probs vs counts".to_owned(),
                expected: counts.len(),
                actual: probs.len(),
            });
        }
        let n_tot: u64 = counts.iter().copied().sum();
        let mut const_term = ln_factorial(n_tot);
        let mut weights = Vec::with_capacity(counts.len());
        let mut ln_probs = Vec::with_capacity(counts.len());
        for (&pv, &c) in probs.iter().zip(counts.iter()) {
            const_term -= ln_factorial(c);
            weights.push(c as f64);
            ln_probs.push(self.gb.ln(pv));
        }
        let c_var = self.gb.constant(const_term);
        let lin = self.gb.linear_combination(&weights, &ln_probs)?;
        let ll = self.gb.add(c_var, lin);
        self.lik_terms.push(ll);
        self.observations.push(ObsSpec::Multinomial {
            name: name.into(),
            probs: probs.to_vec(),
            counts: counts.to_vec(),
        });
        Ok(())
    }

    /// Add an arbitrary user-defined log-potential term to the log-posterior.
    pub fn add_potential(&mut self, _name: impl Into<String>, logp_var: Var) {
        self.potential_terms.push(logp_var);
    }

    // -------------------------------------------------------------------------
    // Hilbert-Space Gaussian Process (HSGP) Non-Centered Prior Lowering
    // -------------------------------------------------------------------------

    /// Lower a Solin–Särkkä (2020) Hilbert-Space Gaussian Process (HSGP) prior
    /// into the probabilistic graph via the non-centered parameterization
    /// $z \sim \mathcal{N}(0, I_M)$, $\beta_j = \sqrt{S(\boldsymbol{\omega}_j)} z_j$,
    /// and $f = \Phi \beta$ so NUTS, WALNUTS, ADVI, and Pathfinder sample HSGP
    /// posteriors natively without funnel geometry.
    ///
    /// For Gaussian likelihoods, pair the returned [`crate::gp::HsgpHandle`] with
    /// [`Self::observe_hsgp_normal`] to evaluate the fused $O(M^2)$ sufficient-statistics
    /// likelihood; for non-Gaussian likelihoods (e.g. Bernoulli-logit or Poisson-log),
    /// pass `hsgp.f` to [`Self::observe_bernoulli_logit`] or [`Self::observe_poisson_log`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x` has dimension outside `1..=3`, hyperparameters are
    /// invalid, or `spec.length_scales` does not match `x.ncols()`.
    pub fn add_hsgp(
        &mut self,
        name: &str,
        x: MatRef<'_, f64>,
        spec: &crate::gp::HsgpPriorSpec,
    ) -> SoResult<crate::gp::HsgpHandle> {
        let basis = crate::gp::HsgpBasis::new(x, &spec.n_basis, &spec.boundary_factors)?;
        let d = basis.input_dim();
        let m = basis.n_basis_total();
        let n = basis.phi().nrows();

        let ls_params: Vec<Param> = if spec.length_scales.len() == 1 {
            vec![spec.length_scales[0]; d]
        } else if spec.length_scales.len() == d {
            spec.length_scales.clone()
        } else {
            return Err(SoError::DimensionMismatch {
                context: format!("add_hsgp({name}) length_scales vs input_dim"),
                expected: d,
                actual: spec.length_scales.len(),
            });
        };

        if spec.kernel == crate::gp::HsgpKernel::RationalQuadratic && spec.alpha.is_none() {
            return Err(SoError::InvalidInput(format!(
                "add_hsgp({name}): RationalQuadratic kernel requires alpha"
            )));
        }

        let sqrt_s_vars = if let Param::Const(var_c) = spec.variance
            && ls_params.iter().all(|p| matches!(p, Param::Const(_)))
            && spec
                .alpha
                .as_ref()
                .is_none_or(|p| matches!(p, Param::Const(_)))
        {
            validate_positive("variance", var_c)?;
            let mut ls_c = Vec::with_capacity(d);
            for (r, p) in ls_params.iter().enumerate() {
                if let Param::Const(c) = *p {
                    validate_positive(&format!("length_scales[{r}]"), c)?;
                    ls_c.push(c);
                }
            }
            let alpha_c = match spec.alpha {
                Some(Param::Const(c)) => {
                    validate_positive("alpha", c)?;
                    Some(c)
                }
                _ => None,
            };
            let mut vars = Vec::with_capacity(m);
            for j in 0..m {
                let s_j = crate::gp::hsgp_spectral_density(
                    spec.kernel,
                    basis.omega(j),
                    var_c,
                    &ls_c,
                    alpha_c,
                )?;
                vars.push(self.gb.constant(s_j.sqrt()));
            }
            vars
        } else {
            let (var_v, _) = self.resolve_positive_param("variance", spec.variance)?;
            let mut ls_vars = Vec::with_capacity(d);
            for (r, &p) in ls_params.iter().enumerate() {
                let (lv, _) = self.resolve_positive_param(&format!("length_scales[{r}]"), p)?;
                ls_vars.push(lv);
            }
            let alpha_v = match spec.alpha {
                Some(a) => Some(self.resolve_positive_param("alpha", a)?.0),
                None => None,
            };
            crate::gp::build_hsgp_sqrt_spectral_density_vars(
                &mut self.gb,
                spec.kernel,
                &basis,
                var_v,
                &ls_vars,
                alpha_v,
            )?
        };

        let z = self.normal_vec(&format!("{name}_z"), m, 0.0, 1.0)?;
        let mut beta = Vec::with_capacity(m);
        for j in 0..m {
            beta.push(self.gb.mul(sqrt_s_vars[j], z.vars[j]));
        }

        let phi_rm = mat_to_row_major(basis.phi().as_ref());
        let mut f = Vec::with_capacity(n);
        for i in 0..n {
            let row = &phi_rm[i * m..(i + 1) * m];
            f.push(self.linear_combination(row, &beta)?);
        }

        Ok(crate::gp::HsgpHandle { z, beta, f, basis })
    }

    /// Observe Gaussian data $y_i \sim \mathcal{N}(\alpha + f(x_i), \sigma^2)$ for an
    /// HSGP prior registered via [`Self::add_hsgp`], using the fused $O(M^2)$
    /// [`GraphBuilder::linear_normal_logpdf_sum`] primitive over the precomputed basis
    /// matrix $\Phi$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, non-finite inputs, or invalid `sigma`.
    pub fn observe_hsgp_normal(
        &mut self,
        name: impl Into<String>,
        hsgp: &crate::gp::HsgpHandle,
        intercept: Option<Var>,
        sigma: impl Into<Param>,
        y: &[f64],
    ) -> SoResult<()> {
        self.observe_linear_normal(
            name,
            hsgp.basis.phi().as_ref(),
            &hsgp.beta,
            intercept,
            sigma,
            y,
        )
    }

    // -------------------------------------------------------------------------
    // Compilation
    // -------------------------------------------------------------------------

    /// Compile the model into an immutable, zero-allocation-evaluable [`CompiledBayesModel`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if no free parameters were registered or
    /// graph compilation fails.
    pub fn compile(&self) -> SoResult<CompiledBayesModel> {
        if self.gb.n_params() == 0 {
            return Err(SoError::InvalidInput(
                "ModelBuilder::compile requires at least one free random variable".to_owned(),
            ));
        }

        // Work on a lightweight clone so `compile(&self)` stays pure and repeatable.
        let mut gb = self.gb.clone();

        let mut prior_plus_jac = Vec::with_capacity(self.prior_terms.len() + self.jac_terms.len());
        prior_plus_jac.extend_from_slice(&self.prior_terms);
        prior_plus_jac.extend_from_slice(&self.jac_terms);
        let prior_root = gb.sum(&prior_plus_jac);

        let mut lik_plus_pot =
            Vec::with_capacity(self.lik_terms.len() + self.potential_terms.len());
        lik_plus_pot.extend_from_slice(&self.lik_terms);
        lik_plus_pot.extend_from_slice(&self.potential_terms);
        let lik_root = gb.sum(&lik_plus_pot);

        let joint_root = gb.add(prior_root, lik_root);

        let joint_graph = gb.compile(joint_root)?;
        let prior_graph = gb.compile(prior_root)?;
        let lik_graph = gb.compile(lik_root)?;

        // Compile prior blocks for exact ancestral prior sampling (SMC & prior predictive).
        let mut compiled_priors = Vec::with_capacity(self.prior_blocks.len());
        for pb in &self.prior_blocks {
            let dist = compile_prior_dist(&gb, &pb.dist)?;
            compiled_priors.push(CompiledPriorBlock {
                unconstrained_range: pb.unconstrained_range.clone(),
                constrained_range: pb.constrained_range.clone(),
                bijector: pb.bijector.clone(),
                dist,
            });
        }

        // Compile deterministic output graphs.
        let mut det_names = Vec::with_capacity(self.deterministics.len());
        let mut det_graphs = Vec::with_capacity(self.deterministics.len());
        for (name, var) in &self.deterministics {
            det_names.push(name.clone());
            det_graphs.push(gb.compile(*var)?);
        }

        // Compile observation evaluators for exact pointwise log-likelihood & predictive draws.
        let mut compiled_obs = Vec::with_capacity(self.observations.len());
        for obs in &self.observations {
            compiled_obs.push(compile_obs_spec(&gb, obs)?);
        }

        let mut param_names = self.constrained_rv_names.clone();
        param_names.extend(det_names);

        let total_obs: usize = compiled_obs.iter().map(CompiledObsTerm::n_pointwise).sum();

        Ok(CompiledBayesModel {
            joint_graph,
            prior_graph,
            lik_graph,
            prior_blocks: compiled_priors,
            constrained_rv_dim: self.constrained_rv_names.len(),
            param_names,
            det_graphs,
            observations: compiled_obs,
            total_obs,
        })
    }
}

fn compile_prior_dist(gb: &GraphBuilder, spec: &PriorDistSpec) -> SoResult<CompiledPriorDist> {
    Ok(match spec {
        PriorDistSpec::Normal { mu, sigma, dim } => CompiledPriorDist::Normal {
            mu: CompiledScalarExpr::compile(gb, mu)?,
            sigma: CompiledScalarExpr::compile(gb, sigma)?,
            dim: *dim,
        },
        PriorDistSpec::OrderedNormal { mu, sigma, dim } => CompiledPriorDist::OrderedNormal {
            mu: CompiledScalarExpr::compile(gb, mu)?,
            sigma: CompiledScalarExpr::compile(gb, sigma)?,
            dim: *dim,
        },
        PriorDistSpec::HalfNormal { sigma, dim } => CompiledPriorDist::HalfNormal {
            sigma: CompiledScalarExpr::compile(gb, sigma)?,
            dim: *dim,
        },
        PriorDistSpec::StudentT {
            df,
            loc,
            scale,
            dim,
        } => CompiledPriorDist::StudentT {
            df: CompiledScalarExpr::compile(gb, df)?,
            loc: CompiledScalarExpr::compile(gb, loc)?,
            scale: CompiledScalarExpr::compile(gb, scale)?,
            dim: *dim,
        },
        PriorDistSpec::Cauchy { loc, scale } => CompiledPriorDist::Cauchy {
            loc: CompiledScalarExpr::compile(gb, loc)?,
            scale: CompiledScalarExpr::compile(gb, scale)?,
        },
        PriorDistSpec::HalfCauchy { scale } => CompiledPriorDist::HalfCauchy {
            scale: CompiledScalarExpr::compile(gb, scale)?,
        },
        PriorDistSpec::Exponential { rate, dim } => CompiledPriorDist::Exponential {
            rate: CompiledScalarExpr::compile(gb, rate)?,
            dim: *dim,
        },
        PriorDistSpec::Gamma { shape, rate, dim } => CompiledPriorDist::Gamma {
            shape: CompiledScalarExpr::compile(gb, shape)?,
            rate: CompiledScalarExpr::compile(gb, rate)?,
            dim: *dim,
        },
        PriorDistSpec::InverseGamma { shape, scale } => CompiledPriorDist::InverseGamma {
            shape: CompiledScalarExpr::compile(gb, shape)?,
            scale: CompiledScalarExpr::compile(gb, scale)?,
        },
        PriorDistSpec::Beta { alpha, beta, dim } => CompiledPriorDist::Beta {
            alpha: CompiledScalarExpr::compile(gb, alpha)?,
            beta: CompiledScalarExpr::compile(gb, beta)?,
            dim: *dim,
        },
        PriorDistSpec::LogNormal { mu, sigma } => CompiledPriorDist::LogNormal {
            mu: CompiledScalarExpr::compile(gb, mu)?,
            sigma: CompiledScalarExpr::compile(gb, sigma)?,
        },
        PriorDistSpec::Uniform { low, high } => CompiledPriorDist::Uniform {
            low: *low,
            high: *high,
        },
        PriorDistSpec::Laplace { loc, scale } => CompiledPriorDist::Laplace {
            loc: CompiledScalarExpr::compile(gb, loc)?,
            scale: CompiledScalarExpr::compile(gb, scale)?,
        },
        PriorDistSpec::Dirichlet { alpha } => {
            let mut out = Vec::with_capacity(alpha.len());
            for a in alpha {
                out.push(CompiledScalarExpr::compile(gb, a)?);
            }
            CompiledPriorDist::Dirichlet { alpha: out }
        }
        PriorDistSpec::LkjCholesky { dim, eta } => CompiledPriorDist::LkjCholesky {
            dim: *dim,
            eta: CompiledScalarExpr::compile(gb, eta)?,
        },
    })
}

fn compile_var_slice(gb: &GraphBuilder, vars: &[Var]) -> SoResult<Vec<CompiledGraph>> {
    let mut out = Vec::with_capacity(vars.len());
    for &v in vars {
        out.push(gb.compile(v)?);
    }
    Ok(out)
}

fn compile_obs_spec(gb: &GraphBuilder, spec: &ObsSpec) -> SoResult<CompiledObsTerm> {
    Ok(match spec {
        ObsSpec::NormalScalar { name, mu, sigma, y } => CompiledObsTerm::NormalScalar {
            name: name.clone(),
            mu: CompiledScalarExpr::compile(gb, mu)?,
            sigma: CompiledScalarExpr::compile(gb, sigma)?,
            y: y.clone(),
        },
        ObsSpec::NormalVec { name, mu, sigma, y } => CompiledObsTerm::NormalVec {
            name: name.clone(),
            mu: compile_var_slice(gb, mu)?,
            sigma: CompiledScalarExpr::compile(gb, sigma)?,
            y: y.clone(),
        },
        ObsSpec::NormalKnownSd { name, mu, sigma, y } => CompiledObsTerm::NormalKnownSd {
            name: name.clone(),
            mu: compile_var_slice(gb, mu)?,
            sigma: sigma.clone(),
            y: y.clone(),
        },
        ObsSpec::NormalVecSd { name, mu, sigma, y } => CompiledObsTerm::NormalVecSd {
            name: name.clone(),
            mu: compile_var_slice(gb, mu)?,
            sigma: compile_var_slice(gb, sigma)?,
            y: y.clone(),
        },
        ObsSpec::LinearNormal {
            name,
            x_row_major,
            n_obs,
            n_feat,
            beta,
            intercept,
            sigma,
            y,
        } => CompiledObsTerm::LinearNormal {
            name: name.clone(),
            x_row_major: x_row_major.clone(),
            n_obs: *n_obs,
            n_feat: *n_feat,
            beta: compile_var_slice(gb, beta)?,
            intercept: match intercept {
                Some(v) => Some(gb.compile(*v)?),
                None => None,
            },
            sigma: CompiledScalarExpr::compile(gb, sigma)?,
            y: y.clone(),
        },
        ObsSpec::BernoulliProb { name, p, y } => CompiledObsTerm::BernoulliProb {
            name: name.clone(),
            p: gb.compile(*p)?,
            y: y.clone(),
        },
        ObsSpec::BinomialProb {
            name,
            n_trials,
            p,
            k,
        } => CompiledObsTerm::BinomialProb {
            name: name.clone(),
            n_trials: *n_trials,
            p: gb.compile(*p)?,
            k: *k,
        },
        ObsSpec::BernoulliLogit { name, logit_p, y } => CompiledObsTerm::BernoulliLogit {
            name: name.clone(),
            logit_p: compile_var_slice(gb, logit_p)?,
            y: y.clone(),
        },
        ObsSpec::LinearBernoulliLogit {
            name,
            x_row_major,
            n_obs,
            n_feat,
            beta,
            intercept,
            y,
        } => CompiledObsTerm::LinearBernoulliLogit {
            name: name.clone(),
            x_row_major: x_row_major.clone(),
            n_obs: *n_obs,
            n_feat: *n_feat,
            beta: compile_var_slice(gb, beta)?,
            intercept: match intercept {
                Some(v) => Some(gb.compile(*v)?),
                None => None,
            },
            y: y.clone(),
        },
        ObsSpec::PoissonLog { name, log_rate, y } => CompiledObsTerm::PoissonLog {
            name: name.clone(),
            log_rate: compile_var_slice(gb, log_rate)?,
            y: y.clone(),
        },
        ObsSpec::LinearPoissonLog {
            name,
            x_row_major,
            n_obs,
            n_feat,
            beta,
            intercept,
            y,
        } => CompiledObsTerm::LinearPoissonLog {
            name: name.clone(),
            x_row_major: x_row_major.clone(),
            n_obs: *n_obs,
            n_feat: *n_feat,
            beta: compile_var_slice(gb, beta)?,
            intercept: match intercept {
                Some(v) => Some(gb.compile(*v)?),
                None => None,
            },
            y: y.clone(),
        },
        ObsSpec::StudentT {
            name,
            df,
            loc,
            scale,
            y,
        } => CompiledObsTerm::StudentT {
            name: name.clone(),
            df: CompiledScalarExpr::compile(gb, df)?,
            loc: compile_var_slice(gb, loc)?,
            scale: CompiledScalarExpr::compile(gb, scale)?,
            y: y.clone(),
        },
        ObsSpec::Exponential { name, rate, y } => CompiledObsTerm::Exponential {
            name: name.clone(),
            rate: compile_var_slice(gb, rate)?,
            y: y.clone(),
        },
        ObsSpec::Gamma {
            name,
            shape,
            rate,
            y,
        } => CompiledObsTerm::Gamma {
            name: name.clone(),
            shape: CompiledScalarExpr::compile(gb, shape)?,
            rate: compile_var_slice(gb, rate)?,
            y: y.clone(),
        },
        ObsSpec::Beta {
            name,
            alpha,
            beta,
            y,
        } => CompiledObsTerm::Beta {
            name: name.clone(),
            alpha: compile_var_slice(gb, alpha)?,
            beta: compile_var_slice(gb, beta)?,
            y: y.clone(),
        },
        ObsSpec::Multinomial {
            name,
            probs,
            counts,
        } => CompiledObsTerm::Multinomial {
            name: name.clone(),
            probs: compile_var_slice(gb, probs)?,
            counts: counts.clone(),
        },
    })
}

// =============================================================================
// CompiledBayesModel & Predictive Output
// =============================================================================

/// Prior or posterior predictive simulation draws returned by
/// [`CompiledBayesModel::sample_prior_predictive`] and
/// [`CompiledBayesModel::sample_posterior_predictive`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictiveSamples {
    /// Constrained parameter (and deterministic) names.
    pub param_names: Vec<String>,
    /// Simulated constrained parameter draws `[draw][param]`.
    pub param_draws: Vec<Vec<f64>>,
    /// Observation group names in declaration order.
    pub obs_names: Vec<String>,
    /// Simulated observation draws `[draw][obs_flat_index]`.
    pub obs_draws: Vec<Vec<f64>>,
}

/// Zero-allocation thread-local evaluator backed by a single [`EvalWorkspace`]
/// plus reusable deterministic-expression workspaces for [`LogDensityEval::try_constrain_into`].
struct CompiledModelEval<'a> {
    model: &'a CompiledBayesModel,
    ws: EvalWorkspace,
    det_ws: Vec<EvalWorkspace>,
}

impl LogDensityEval for CompiledModelEval<'_> {
    fn eval_logp_and_grad(&mut self, z: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let (val, g) = self
            .model
            .joint_graph
            .eval_value_and_grad(z, &mut self.ws)?;
        if grad.len() != g.len() {
            return Err(SoError::DimensionMismatch {
                context: "CompiledModelEval grad".to_owned(),
                expected: g.len(),
                actual: grad.len(),
            });
        }
        grad.copy_from_slice(g);
        Ok(val)
    }

    fn eval_logp(&mut self, z: &[f64]) -> SoResult<f64> {
        self.model.joint_graph.eval_value(z, &mut self.ws)
    }

    fn try_constrain_into(&mut self, z: &[f64], out: &mut [f64]) -> SoResult<bool> {
        self.model
            .constrain_draw_into_with_ws(z, out, &mut self.det_ws)?;
        Ok(true)
    }
}

/// Immutable, `Sync` compiled Bayesian model produced by [`ModelBuilder::compile`].
///
/// Safely shared across Rayon MCMC chains, SMC particles, and multi-path Pathfinder
/// workers while each thread holds its own zero-allocation [`EvalWorkspace`].
#[derive(Debug, Clone)]
pub struct CompiledBayesModel {
    joint_graph: CompiledGraph,
    prior_graph: CompiledGraph,
    lik_graph: CompiledGraph,
    prior_blocks: Vec<CompiledPriorBlock>,
    constrained_rv_dim: usize,
    param_names: Vec<String>,
    det_graphs: Vec<CompiledGraph>,
    observations: Vec<CompiledObsTerm>,
    total_obs: usize,
}

impl CompiledBayesModel {
    /// Number of unconstrained Euclidean parameters $d$.
    #[inline]
    #[must_use]
    pub fn unconstrained_dim(&self) -> usize {
        self.joint_graph.n_params()
    }

    /// Number of constrained random-variable scalars (excluding named deterministics).
    #[inline]
    #[must_use]
    pub const fn constrained_rv_dim(&self) -> usize {
        self.constrained_rv_dim
    }

    /// Total constrained output dimension (constrained RVs + named deterministics).
    #[inline]
    #[must_use]
    pub fn total_output_dim(&self) -> usize {
        self.param_names.len()
    }

    /// Total number of scalar pointwise observation entries across all observed terms.
    #[inline]
    #[must_use]
    pub const fn n_obs(&self) -> usize {
        self.total_obs
    }

    /// Constrained parameter and deterministic names in output order.
    #[must_use]
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// Names of underlying unconstrained Euclidean coordinates.
    #[must_use]
    pub fn unconstrained_names(&self) -> &[String] {
        self.joint_graph.param_names()
    }

    /// Names of observed likelihood groups in declaration order.
    #[must_use]
    pub fn obs_names(&self) -> Vec<String> {
        self.observations
            .iter()
            .map(|o| o.name().to_owned())
            .collect()
    }

    /// Borrow the compiled joint unconstrained log-posterior graph.
    #[must_use]
    pub const fn joint_graph(&self) -> &CompiledGraph {
        &self.joint_graph
    }

    /// Borrow the compiled prior-only (prior + log-det Jacobian) graph.
    #[must_use]
    pub const fn prior_graph(&self) -> &CompiledGraph {
        &self.prior_graph
    }

    /// Borrow the compiled likelihood-only (+ potentials) graph.
    #[must_use]
    pub const fn lik_graph(&self) -> &CompiledGraph {
        &self.lik_graph
    }

    /// Allocate a fresh [`EvalWorkspace`] sized for the joint log-posterior graph.
    #[must_use]
    pub fn new_joint_workspace(&self) -> EvalWorkspace {
        self.joint_graph.new_workspace()
    }

    /// Evaluate unconstrained joint log-posterior and gradient using a pre-allocated workspace.
    ///
    /// # Errors
    ///
    /// Propagates evaluation errors from [`CompiledGraph::eval_value_and_grad`].
    pub fn eval_unconstrained_logp_and_grad(
        &self,
        z: &[f64],
        grad: &mut [f64],
        ws: &mut EvalWorkspace,
    ) -> SoResult<f64> {
        let (val, g) = self.joint_graph.eval_value_and_grad(z, ws)?;
        if grad.len() != g.len() {
            return Err(SoError::DimensionMismatch {
                context: "eval_unconstrained_logp_and_grad grad".to_owned(),
                expected: g.len(),
                actual: grad.len(),
            });
        }
        grad.copy_from_slice(g);
        Ok(val)
    }

    /// Evaluate `(log_prior_unconstrained, log_lik)` at `z` (for SMC tempering).
    ///
    /// # Errors
    ///
    /// Propagates errors from the compiled prior and likelihood graphs.
    pub fn eval_prior_and_lik(&self, z: &[f64]) -> SoResult<(f64, f64)> {
        let mut ws_p = self.prior_graph.new_workspace();
        let mut ws_l = self.lik_graph.new_workspace();
        let lp = self.prior_graph.eval_value(z, &mut ws_p)?;
        let ll = self.lik_graph.eval_value(z, &mut ws_l)?;
        Ok((lp, ll))
    }

    /// Evaluate `(log_prior_unconstrained, log_lik)` and both gradients at `z`
    /// using pre-allocated workspaces (zero heap allocation).
    ///
    /// # Errors
    ///
    /// Propagates errors from compiled graph evaluation.
    pub fn eval_prior_and_lik_grad_with_ws(
        &self,
        z: &[f64],
        prior_grad: &mut [f64],
        lik_grad: &mut [f64],
        ws_p: &mut EvalWorkspace,
        ws_l: &mut EvalWorkspace,
    ) -> SoResult<(f64, f64)> {
        let (lp, gp) = self.prior_graph.eval_value_and_grad(z, ws_p)?;
        let (ll, gl) = self.lik_graph.eval_value_and_grad(z, ws_l)?;
        if prior_grad.len() != gp.len() || lik_grad.len() != gl.len() {
            return Err(SoError::DimensionMismatch {
                context: "eval_prior_and_lik_grad_with_ws".to_owned(),
                expected: gp.len(),
                actual: if prior_grad.len() != gp.len() {
                    prior_grad.len()
                } else {
                    lik_grad.len()
                },
            });
        }
        prior_grad.copy_from_slice(gp);
        lik_grad.copy_from_slice(gl);
        Ok((lp, ll))
    }

    /// Map an unconstrained coordinate vector $z$ to all constrained RVs plus
    /// named deterministic expressions.
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch, bijector overflow, or deterministic evaluation errors.
    pub fn constrain_draw(&self, z: &[f64]) -> SoResult<Vec<f64>> {
        let mut out = vec![0.0_f64; self.param_names.len()];
        self.constrain_draw_into(z, &mut out)?;
        Ok(out)
    }

    /// Map an unconstrained coordinate vector $z$ into pre-allocated `out`
    /// (`out.len() == self.total_output_dim()`) without per-draw output allocation.
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch, bijector overflow, or deterministic evaluation errors.
    pub fn constrain_draw_into(&self, z: &[f64], out: &mut [f64]) -> SoResult<()> {
        let mut det_ws: Vec<EvalWorkspace> = self
            .det_graphs
            .iter()
            .map(CompiledGraph::new_workspace)
            .collect();
        self.constrain_draw_into_with_ws(z, out, &mut det_ws)
    }

    fn constrain_draw_into_with_ws(
        &self,
        z: &[f64],
        out: &mut [f64],
        det_ws: &mut [EvalWorkspace],
    ) -> SoResult<()> {
        let d = self.unconstrained_dim();
        if z.len() != d {
            return Err(SoError::DimensionMismatch {
                context: "CompiledBayesModel::constrain_draw_into z".to_owned(),
                expected: d,
                actual: z.len(),
            });
        }
        let out_dim = self.param_names.len();
        if out.len() != out_dim {
            return Err(SoError::DimensionMismatch {
                context: "CompiledBayesModel::constrain_draw_into out".to_owned(),
                expected: out_dim,
                actual: out.len(),
            });
        }
        validate_finite_slice("z", z)?;
        if self.is_contiguous_identity_passthrough() {
            out.copy_from_slice(z);
            return Ok(());
        }
        let mut cursor = 0usize;
        for pb in &self.prior_blocks {
            let z_slice = &z[pb.unconstrained_range.clone()];
            match &pb.bijector {
                Bijector::Identity => {
                    let len = z_slice.len();
                    out[cursor..cursor + len].copy_from_slice(z_slice);
                    cursor += len;
                }
                Bijector::Exp => {
                    for &zi in z_slice {
                        let x = zi.exp();
                        if !x.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "Exp bijector overflowed at z = {zi}"
                            )));
                        }
                        out[cursor] = x;
                        cursor += 1;
                    }
                }
                Bijector::LowerBound(a) => {
                    let a = *a;
                    for &zi in z_slice {
                        let x = a + zi.exp();
                        if !x.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "LowerBound bijector overflowed at z = {zi}"
                            )));
                        }
                        out[cursor] = x;
                        cursor += 1;
                    }
                }
                Bijector::UpperBound(b) => {
                    let b = *b;
                    for &zi in z_slice {
                        let x = b - zi.exp();
                        if !x.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "UpperBound bijector overflowed at z = {zi}"
                            )));
                        }
                        out[cursor] = x;
                        cursor += 1;
                    }
                }
                Bijector::Interval { low, high } => {
                    let low = *low;
                    let span = *high - low;
                    for &zi in z_slice {
                        out[cursor] = low + span * expit(zi);
                        cursor += 1;
                    }
                }
                Bijector::Ordered => {
                    let Some((&first, rest)) = z_slice.split_first() else {
                        return Err(SoError::InvalidInput(
                            "Ordered bijector requires non-empty input".to_owned(),
                        ));
                    };
                    let mut cur = first;
                    out[cursor] = cur;
                    cursor += 1;
                    for &zi in rest {
                        cur += zi.exp();
                        if !cur.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "Ordered bijector overflowed at increment z = {zi}"
                            )));
                        }
                        out[cursor] = cur;
                        cursor += 1;
                    }
                }
                Bijector::Simplex
                | Bijector::CholeskyCorr { .. }
                | Bijector::LowerCholeskyPosDiag { .. } => {
                    let x_vals = pb.bijector.forward(z_slice)?;
                    let len = x_vals.len();
                    out[cursor..cursor + len].copy_from_slice(&x_vals);
                    cursor += len;
                }
            }
        }
        for (dg, ws) in self.det_graphs.iter().zip(det_ws.iter_mut()) {
            out[cursor] = dg.eval_value(z, ws)?;
            cursor += 1;
        }
        Ok(())
    }

    fn is_contiguous_identity_passthrough(&self) -> bool {
        let d = self.unconstrained_dim();
        if !self.det_graphs.is_empty()
            || self.constrained_rv_dim != d
            || self.param_names.len() != d
        {
            return false;
        }
        let mut cursor = 0usize;
        for pb in &self.prior_blocks {
            if !matches!(pb.bijector, Bijector::Identity)
                || pb.unconstrained_range.start != cursor
                || pb.unconstrained_range.end < pb.unconstrained_range.start
                || pb.constrained_range != pb.unconstrained_range
            {
                return false;
            }
            cursor = pb.unconstrained_range.end;
        }
        cursor == d
    }

    /// Map a constrained RV vector (excluding named deterministics) back to
    /// unconstrained coordinates $z \in \mathbb{R}^d$.
    ///
    /// # Errors
    ///
    /// Returns dimension mismatch or bijector domain violation errors.
    pub fn unconstrain_point(&self, constrained_rvs: &[f64]) -> SoResult<Vec<f64>> {
        if constrained_rvs.len() != self.constrained_rv_dim {
            return Err(SoError::DimensionMismatch {
                context: "CompiledBayesModel::unconstrain_point".to_owned(),
                expected: self.constrained_rv_dim,
                actual: constrained_rvs.len(),
            });
        }
        validate_finite_slice("constrained_rvs", constrained_rvs)?;
        let mut z = vec![0.0_f64; self.unconstrained_dim()];
        for pb in &self.prior_blocks {
            let x_slice = &constrained_rvs[pb.constrained_range.clone()];
            let z_vals = pb.bijector.inverse(x_slice)?;
            z[pb.unconstrained_range.clone()].copy_from_slice(&z_vals);
        }
        Ok(z)
    }

    /// Draw a single ancestral prior sample in unconstrained coordinates $z \sim p_{\text{prior}}(z)$.
    ///
    /// Evaluates hierarchical `Var` hyperparameters in topological declaration order.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if hyperparameter evaluation or bijector inversion fails.
    pub fn sample_prior_unconstrained(&self, rng: &mut SoRng) -> SoResult<Vec<f64>> {
        let d = self.unconstrained_dim();
        let mut z = vec![0.0_f64; d];
        for pb in &self.prior_blocks {
            let x = sample_prior_block_constrained(&pb.dist, &z, rng)?;
            let z_block = pb.bijector.inverse(&x)?;
            z[pb.unconstrained_range.clone()].copy_from_slice(&z_block);
        }
        Ok(z)
    }

    /// Draw `n_draws` independent prior predictive samples `(parameters, y_rep)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `n_draws == 0` or simulation fails.
    pub fn sample_prior_predictive(
        &self,
        n_draws: usize,
        seed: u64,
    ) -> SoResult<PredictiveSamples> {
        if n_draws == 0 {
            return Err(SoError::InvalidInput(
                "sample_prior_predictive requires n_draws >= 1".to_owned(),
            ));
        }
        let mut rng = SoRng::seed(seed);
        let mut param_draws = Vec::with_capacity(n_draws);
        let mut obs_draws = Vec::with_capacity(n_draws);
        for _ in 0..n_draws {
            let z = self.sample_prior_unconstrained(&mut rng)?;
            param_draws.push(self.constrain_draw(&z)?);
            let mut obs_row = Vec::with_capacity(self.total_obs);
            for obs in &self.observations {
                obs.sample_predictive_into(&z, &mut rng, &mut obs_row)?;
            }
            obs_draws.push(obs_row);
        }
        Ok(PredictiveSamples {
            param_names: self.param_names.clone(),
            param_draws,
            obs_names: self.obs_names(),
            obs_draws,
        })
    }

    /// Draw posterior predictive observations `y_rep` given unconstrained MCMC/VI/SMC draws
    /// organized as `[chain][draw][unconstrained_dim]`.
    ///
    /// # Errors
    ///
    /// Returns errors if `unconstrained_draws` is empty or observation simulation fails.
    pub fn sample_posterior_predictive(
        &self,
        unconstrained_draws: &[Vec<Vec<f64>>],
        seed: u64,
    ) -> SoResult<PredictiveSamples> {
        let total: usize = unconstrained_draws.iter().map(Vec::len).sum();
        if total == 0 {
            return Err(SoError::InsufficientObservations {
                context: "sample_posterior_predictive".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        let mut rng = SoRng::seed(seed);
        let mut param_draws = Vec::with_capacity(total);
        let mut obs_draws = Vec::with_capacity(total);
        for chain in unconstrained_draws {
            for z in chain {
                param_draws.push(self.constrain_draw(z)?);
                let mut obs_row = Vec::with_capacity(self.total_obs);
                for obs in &self.observations {
                    obs.sample_predictive_into(z, &mut rng, &mut obs_row)?;
                }
                obs_draws.push(obs_row);
            }
        }
        Ok(PredictiveSamples {
            param_names: self.param_names.clone(),
            param_draws,
            obs_names: self.obs_names(),
            obs_draws,
        })
    }

    /// Evaluate exact pointwise observation log-likelihoods `[chain][draw][obs]`
    /// across all chains in parallel (for PSIS-LOO and WAIC).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if the model has no observed terms, or
    /// propagates evaluation errors.
    pub fn eval_pointwise_log_lik(
        &self,
        unconstrained_draws: &[Vec<Vec<f64>>],
    ) -> SoResult<Vec<Vec<Vec<f64>>>> {
        if self.total_obs == 0 {
            return Err(SoError::InvalidInput(
                "eval_pointwise_log_lik: model has no observed likelihood terms".to_owned(),
            ));
        }
        unconstrained_draws
            .par_iter()
            .map(|chain| {
                let mut chain_ll = Vec::with_capacity(chain.len());
                for z in chain {
                    let mut row = Vec::with_capacity(self.total_obs);
                    for obs in &self.observations {
                        obs.eval_pointwise_into(z, &mut row)?;
                    }
                    chain_ll.push(row);
                }
                Ok(chain_ll)
            })
            .collect()
    }
}

impl LogDensity for CompiledBayesModel {
    fn dim(&self) -> usize {
        self.unconstrained_dim()
    }

    fn logp_and_grad(&self, z: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let mut ws = self.joint_graph.new_workspace();
        self.eval_unconstrained_logp_and_grad(z, grad, &mut ws)
    }

    fn logp(&self, z: &[f64]) -> SoResult<f64> {
        let mut ws = self.joint_graph.new_workspace();
        self.joint_graph.eval_value(z, &mut ws)
    }

    fn hessian(&self, z: &[f64]) -> SoResult<Mat<f64>> {
        let mut ws = self.joint_graph.new_workspace();
        let (_, _, h) = self.joint_graph.eval_hessian(z, &mut ws)?;
        Ok(h)
    }

    fn param_names(&self) -> Vec<String> {
        self.param_names.clone()
    }

    fn output_dim(&self) -> usize {
        self.param_names.len()
    }

    fn constrain(&self, z: &[f64]) -> SoResult<Vec<f64>> {
        self.constrain_draw(z)
    }

    fn constrain_into(&self, z: &[f64], out: &mut [f64]) -> SoResult<()> {
        self.constrain_draw_into(z, out)
    }

    fn constrain_batch(&self, unconstrained: &[Vec<f64>]) -> SoResult<Vec<Vec<f64>>> {
        if unconstrained.is_empty() {
            return Ok(Vec::new());
        }
        let d = self.unconstrained_dim();
        if self.is_contiguous_identity_passthrough() {
            for z in unconstrained {
                if z.len() != d {
                    return Err(SoError::DimensionMismatch {
                        context: "CompiledBayesModel::constrain_batch".to_owned(),
                        expected: d,
                        actual: z.len(),
                    });
                }
                validate_finite_slice("z", z)?;
            }
            return Ok(unconstrained.to_vec());
        }

        let out_dim = self.param_names.len();
        let mut det_workspaces: Vec<EvalWorkspace> = self
            .det_graphs
            .iter()
            .map(CompiledGraph::new_workspace)
            .collect();
        let mut constrained = Vec::with_capacity(unconstrained.len());
        for z in unconstrained {
            if z.len() != d {
                return Err(SoError::DimensionMismatch {
                    context: "CompiledBayesModel::constrain_batch".to_owned(),
                    expected: d,
                    actual: z.len(),
                });
            }
            validate_finite_slice("z", z)?;
            let mut out = Vec::with_capacity(out_dim);
            for pb in &self.prior_blocks {
                let z_slice = &z[pb.unconstrained_range.clone()];
                if matches!(pb.bijector, Bijector::Identity) {
                    out.extend_from_slice(z_slice);
                } else {
                    let x_vals = pb.bijector.forward(z_slice)?;
                    out.extend_from_slice(&x_vals);
                }
            }
            for (dg, ws) in self.det_graphs.iter().zip(det_workspaces.iter_mut()) {
                out.push(dg.eval_value(z, ws)?);
            }
            constrained.push(out);
        }
        Ok(constrained)
    }

    fn make_evaluator(&self) -> Box<dyn LogDensityEval + '_> {
        Box::new(CompiledModelEval {
            model: self,
            ws: self.joint_graph.new_workspace(),
            det_ws: self
                .det_graphs
                .iter()
                .map(CompiledGraph::new_workspace)
                .collect(),
        })
    }

    fn pointwise_log_lik(
        &self,
        unconstrained_draws: &[Vec<Vec<f64>>],
    ) -> SoResult<Option<Vec<Vec<Vec<f64>>>>> {
        if self.total_obs == 0 {
            return Ok(None);
        }
        Ok(Some(self.eval_pointwise_log_lik(unconstrained_draws)?))
    }
}

fn clamp_positive(x: f64) -> f64 {
    x.clamp(1e-10, 1e12)
}

fn clamp_open_interval(x: f64, low: f64, high: f64) -> f64 {
    let eps = 1e-10_f64 * (high - low).max(1.0);
    x.clamp(low + eps, high - eps)
}

fn sample_prior_block_constrained(
    dist: &CompiledPriorDist,
    z_prefix: &[f64],
    rng: &mut SoRng,
) -> SoResult<Vec<f64>> {
    let mut ws_a: Option<EvalWorkspace> = None;
    let mut ws_b: Option<EvalWorkspace> = None;
    let mut ws_c: Option<EvalWorkspace> = None;
    match dist {
        CompiledPriorDist::Normal { mu, sigma, dim } => {
            let m = mu.eval_with_ws(z_prefix, &mut ws_a)?;
            let s = clamp_positive(sigma.eval_with_ws(z_prefix, &mut ws_b)?);
            let d = Normal::new(m, s)?;
            Ok(d.sample_vec(rng, *dim))
        }
        CompiledPriorDist::OrderedNormal { mu, sigma, dim } => {
            let m = mu.eval_with_ws(z_prefix, &mut ws_a)?;
            let s = clamp_positive(sigma.eval_with_ws(z_prefix, &mut ws_b)?);
            let d = Normal::new(m, s)?;
            let mut xs = d.sample_vec(rng, *dim);
            xs.sort_by(f64::total_cmp);
            for i in 1..xs.len() {
                if xs[i] <= xs[i - 1] {
                    xs[i] = xs[i - 1] + 1e-6;
                }
            }
            Ok(xs)
        }
        CompiledPriorDist::HalfNormal { sigma, dim } => {
            let s = clamp_positive(sigma.eval_with_ws(z_prefix, &mut ws_a)?);
            let d = HalfNormal::new(s)?;
            Ok((0..*dim).map(|_| clamp_positive(d.sample(rng))).collect())
        }
        CompiledPriorDist::StudentT {
            df,
            loc,
            scale,
            dim,
        } => {
            let nu = clamp_positive(df.eval_with_ws(z_prefix, &mut ws_a)?);
            let lv = loc.eval_with_ws(z_prefix, &mut ws_b)?;
            let sc = clamp_positive(scale.eval_with_ws(z_prefix, &mut ws_c)?);
            let d = StudentT::new(nu)?;
            Ok((0..*dim).map(|_| lv + sc * d.sample(rng)).collect())
        }
        CompiledPriorDist::Cauchy { loc, scale } => {
            let lv = loc.eval_with_ws(z_prefix, &mut ws_a)?;
            let sc = clamp_positive(scale.eval_with_ws(z_prefix, &mut ws_b)?);
            let d = Cauchy::new(lv, sc)?;
            Ok(vec![d.sample(rng).clamp(-1e6, 1e6)])
        }
        CompiledPriorDist::HalfCauchy { scale } => {
            let sc = clamp_positive(scale.eval_with_ws(z_prefix, &mut ws_a)?);
            let d = Cauchy::new(0.0, sc)?;
            Ok(vec![d.sample(rng).abs().clamp(1e-8, 1e5)])
        }
        CompiledPriorDist::Exponential { rate, dim } => {
            let r = clamp_positive(rate.eval_with_ws(z_prefix, &mut ws_a)?);
            let d = Exponential::new(r)?;
            Ok((0..*dim).map(|_| clamp_positive(d.sample(rng))).collect())
        }
        CompiledPriorDist::Gamma { shape, rate, dim } => {
            let sh = clamp_positive(shape.eval_with_ws(z_prefix, &mut ws_a)?);
            let rt = clamp_positive(rate.eval_with_ws(z_prefix, &mut ws_b)?);
            let d = Gamma::new(sh, rt)?;
            Ok((0..*dim).map(|_| clamp_positive(d.sample(rng))).collect())
        }
        CompiledPriorDist::InverseGamma { shape, scale } => {
            let sh = clamp_positive(shape.eval_with_ws(z_prefix, &mut ws_a)?);
            let sc = clamp_positive(scale.eval_with_ws(z_prefix, &mut ws_b)?);
            let d = InverseGamma::new(sh, sc)?;
            Ok(vec![clamp_positive(d.sample(rng))])
        }
        CompiledPriorDist::Beta { alpha, beta, dim } => {
            let a = clamp_positive(alpha.eval_with_ws(z_prefix, &mut ws_a)?);
            let b = clamp_positive(beta.eval_with_ws(z_prefix, &mut ws_b)?);
            let d = Beta::new(a, b)?;
            Ok((0..*dim)
                .map(|_| clamp_open_interval(d.sample(rng), 0.0, 1.0))
                .collect())
        }
        CompiledPriorDist::LogNormal { mu, sigma } => {
            let m = mu.eval_with_ws(z_prefix, &mut ws_a)?;
            let s = clamp_positive(sigma.eval_with_ws(z_prefix, &mut ws_b)?);
            let d = LogNormal::new(m, s)?;
            Ok(vec![clamp_positive(d.sample(rng))])
        }
        CompiledPriorDist::Uniform { low, high } => {
            let d = Uniform::new(*low, *high)?;
            Ok(vec![clamp_open_interval(d.sample(rng), *low, *high)])
        }
        CompiledPriorDist::Laplace { loc, scale } => {
            let lv = loc.eval_with_ws(z_prefix, &mut ws_a)?;
            let sc = clamp_positive(scale.eval_with_ws(z_prefix, &mut ws_b)?);
            let d = Laplace::new(lv, sc)?;
            Ok(vec![d.sample(rng)])
        }
        CompiledPriorDist::Dirichlet { alpha } => {
            let mut a_vals = Vec::with_capacity(alpha.len());
            for a in alpha {
                a_vals.push(clamp_positive(a.eval(z_prefix)?));
            }
            let d = Dirichlet::new(a_vals)?;
            let mut xs = d.sample(rng)?;
            for xi in &mut xs {
                *xi = xi.max(1e-10);
            }
            let s: f64 = xs.iter().sum();
            for xi in &mut xs {
                *xi /= s;
            }
            Ok(xs)
        }
        CompiledPriorDist::LkjCholesky { dim, eta } => {
            let ev = clamp_positive(eta.eval_with_ws(z_prefix, &mut ws_a)?);
            let lkj = LkjCorr::new(*dim, ev)?;
            let l_mat = lkj.sample_cholesky(rng);
            let mut packed = vec![0.0_f64; lower_tri_len(*dim)];
            packed[0] = 1.0;
            for i in 1..*dim {
                // Guard against numerical boundary diagonal == 0 before inverse bijector
                let mut row_norm_sq = 0.0_f64;
                for j in 0..=i {
                    let v = if j == i {
                        l_mat[(i, j)].max(1e-6)
                    } else {
                        l_mat[(i, j)]
                    };
                    packed[lower_tri_index(i, j)] = v;
                    row_norm_sq += v * v;
                }
                let inv_norm = 1.0 / row_norm_sq.sqrt();
                for j in 0..=i {
                    packed[lower_tri_index(i, j)] *= inv_norm;
                }
            }
            Ok(packed)
        }
    }
}
