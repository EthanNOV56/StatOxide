//! Stage 3: Hybrid Runtime-Trace + Static-AST Type Resolver and Typed Statistical IR.
//!
//! Combines runtime observations from [`TraceArtifact`], explicit [`TypeOverrides`],
//! and static AST dataflow to resolve R's dynamic types (including scalar vs. length-1
//! vector disambiguation and named `list(...)` struct synthesis), lower R statistical
//! operations onto StatOxide kernel primitives, convert 1-based indexing to
//! bounds-checked 0-based indexing, and emit span-located diagnostics (`E001`–`E005`,
//! `W002`) for unsupported dynamic R features.

use std::collections::{HashMap, HashSet};

use indexmap::IndexMap;

use crate::error::{DiagnosticCode, SoR2Diagnostic, SoR2Error, Span};
use crate::parser::{RArg, RBinOp, RExpr, RIndexArg, RModule, RParam, RUnaryOp};
use crate::tracer::{TraceArtifact, TracedValue};

/// Static IR type resolved from runtime traces, overrides, and AST inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrType {
    /// 64-bit floating-point scalar (`f64`).
    ScalarF64,
    /// 64-bit signed integer scalar (`i64`).
    ScalarI64,
    /// Boolean scalar (`bool`).
    ScalarBool,
    /// Owned/borrowed UTF-8 string (`String`).
    ScalarStr,
    /// Contiguous floating-point vector (`Vec<f64>` / `&[f64]`).
    VecF64,
    /// Contiguous integer vector (`Vec<i64>` / `&[i64]`).
    VecI64,
    /// Contiguous boolean vector (`Vec<bool>` / `&[bool]`).
    VecBool,
    /// Dense column-major floating-point matrix (`Mat<f64>` / `MatRef<'_, f64>`).
    MatF64,
    /// Synthesized public result struct derived from a named R `list(...)`.
    Struct(String),
    /// Return value of R's `optim(...)` call (`$par`, `$value`, `$convergence`, `$hessian`).
    OptimResult,
    /// Return value of R's `uniroot(...)` call (`$root`, `$f.root`).
    UnirootResult,
    /// Return value of R's `optimize(...)` call (`$minimum` / `$maximum`, `$objective`).
    Optimize1dResult,
    /// Return value of R's `svd(X)` call (`$u`, `$d`, `$v`).
    SvdResult,
    /// Return value of R's `eigen(X, symmetric = TRUE)` call (`$values`, `$vectors`).
    EigenResult,
    /// Return value of R's `qr(X)` call.
    QrResult,
    /// Return value of R's `lm.fit(x, y)` call (`$coefficients`, `$residuals`, `$fitted.values`, `$rank`, `$df.residual`).
    LmFitResult,
    /// Return value of R's `glm.fit(x, y, family = ...)` call (`$coefficients`, `$residuals`, `$fitted.values`, `$deviance`, `$aic`, `$converged`).
    GlmFitResult,
    /// Return value of R's `integrate(f, lower, upper)` call (`$value`, `$abs.error`).
    IntegrateResult,
    /// Tabular data frame / `so_core::TableView<'_>` input (used by `model.matrix(formula, data)`).
    Table,
    /// Deparsed R formula string.
    Formula,
    /// Optional value widened from `NULL` + `T`.
    Option(Box<IrType>),
    /// Unit / void return.
    Unit,
    /// Unresolved placeholder during inference (rejected with `E003` if still unknown).
    Unknown,
}

impl IrType {
    /// Parse a user CLI `--override` type specification.
    ///
    /// # Errors
    ///
    /// Returns [`SoR2Error::InvalidArgument`] if the type name is unrecognized.
    pub fn parse_override(raw: &str) -> Result<Self, SoR2Error> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "f64" | "double" | "numeric" | "scalar_f64" => Ok(Self::ScalarF64),
            "i64" | "int" | "integer" | "scalar_i64" => Ok(Self::ScalarI64),
            "bool" | "logical" | "scalar_bool" => Ok(Self::ScalarBool),
            "str" | "string" | "character" | "scalar_str" => Ok(Self::ScalarStr),
            "vec_f64" | "vec<f64>" | "&[f64]" | "vector" => Ok(Self::VecF64),
            "vec_i64" | "vec<i64>" | "&[i64]" => Ok(Self::VecI64),
            "vec_bool" | "vec<bool>" | "&[bool]" => Ok(Self::VecBool),
            "mat_f64" | "mat" | "matrix" | "matref" => Ok(Self::MatF64),
            "table" | "data.frame" | "dataframe" | "table_view" => Ok(Self::Table),
            "formula" => Ok(Self::Formula),
            other => Err(SoR2Error::InvalidArgument(format!(
                "unknown override type `{other}` (expected f64, i64, bool, str, vec_f64, vec_i64, vec_bool, mat_f64, table, or formula)"
            ))),
        }
    }

    /// Return `true` if this type is numeric scalar (`ScalarF64` or `ScalarI64`).
    #[must_use]
    pub const fn is_numeric_scalar(&self) -> bool {
        matches!(self, Self::ScalarF64 | Self::ScalarI64)
    }

    /// Return `true` if this type is a floating-point or integer vector.
    #[must_use]
    pub const fn is_numeric_vec(&self) -> bool {
        matches!(self, Self::VecF64 | Self::VecI64)
    }

    /// Unify two types observed across multiple runtime calls or branches.
    #[must_use]
    pub fn unify(&self, other: &Self) -> Self {
        if self == other {
            return self.clone();
        }
        match (self, other) {
            (Self::Unknown, t) | (t, Self::Unknown) => t.clone(),
            (Self::ScalarI64, Self::ScalarF64) | (Self::ScalarF64, Self::ScalarI64) => {
                Self::ScalarF64
            }
            (Self::VecI64, Self::VecF64) | (Self::VecF64, Self::VecI64) => Self::VecF64,
            (Self::ScalarF64 | Self::ScalarI64, Self::VecF64)
            | (Self::VecF64, Self::ScalarF64 | Self::ScalarI64) => Self::VecF64,
            (Self::ScalarI64, Self::VecI64) | (Self::VecI64, Self::ScalarI64) => Self::VecI64,
            (Self::ScalarBool, Self::VecBool) | (Self::VecBool, Self::ScalarBool) => Self::VecBool,
            (Self::Option(inner), Self::Unit) | (Self::Unit, Self::Option(inner)) => {
                Self::Option(inner.clone())
            }
            (Self::Option(a), Self::Option(b)) => Self::Option(Box::new(a.unify(b))),
            (Self::Option(a), b) | (b, Self::Option(a)) => Self::Option(Box::new(a.unify(b))),
            (Self::Unit, t) | (t, Self::Unit) => Self::Option(Box::new(t.clone())),
            _ => self.clone(),
        }
    }
}

/// Explicit parameter/return type overrides supplied via `--override name=type`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TypeOverrides {
    /// Map from `param_name` or `fn_name.param_name` to forced [`IrType`].
    pub entries: IndexMap<String, IrType>,
}

impl TypeOverrides {
    /// Parse a single `"name=type"` override specification and insert it.
    ///
    /// # Errors
    ///
    /// Returns [`SoR2Error::InvalidArgument`] if the specification lacks `=` or uses an unknown type.
    pub fn insert_spec(&mut self, spec: &str) -> Result<(), SoR2Error> {
        let Some((key, val)) = spec.split_once('=') else {
            return Err(SoR2Error::InvalidArgument(format!(
                "invalid override `{spec}` (expected `name=type`, e.g. `x=vec_f64`)"
            )));
        };
        let key = key.trim();
        if key.is_empty() {
            return Err(SoR2Error::InvalidArgument(
                "override parameter name cannot be empty".to_owned(),
            ));
        }
        let ty = IrType::parse_override(val)?;
        self.entries.insert(key.to_owned(), ty);
        Ok(())
    }

    /// Look up an override for `fn_name.param_name` first, falling back to `param_name`.
    #[must_use]
    pub fn lookup(&self, fn_name: &str, param_name: &str) -> Option<&IrType> {
        let scoped = format!("{fn_name}.{param_name}");
        self.entries
            .get(&scoped)
            .or_else(|| self.entries.get(param_name))
    }
}

/// Synthesized Rust struct definition representing a named R `list(...)` return value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrStruct {
    /// PascalCase Rust struct name (e.g. `RidgeFitResult`).
    pub name: String,
    /// Ordered struct fields: `(rust_field_name, original_r_name, field_type)`.
    pub fields: Vec<(String, String, IrType)>,
    /// Optional S3 class tag discovered from `structure(..., class = "...")` or `class(x) <- "..."`.
    pub s3_class: Option<String>,
}

/// Metadata attaching an S3 method function (e.g. `predict.<cls>`) to an inherent
/// `impl <TargetStruct>` block in generated Rust.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrS3Method {
    /// Generic name (e.g. `"predict"`, `"vcov"`, `"summary"`, `"confint"`).
    pub generic: String,
    /// Original R S3 class name (e.g. `"ridge_fit"`).
    pub class_name: String,
    /// Target synthesized [`IrStruct`] name (e.g. `"RidgeFitResult"`).
    pub target_struct: String,
    /// Sanitized Rust inherent method name (e.g. `"predict"`).
    pub method_name: String,
}

/// Typed formal parameter of an IR function.
#[derive(Debug, Clone, PartialEq)]
pub struct IrParam {
    /// Original R parameter name.
    pub r_name: String,
    /// Sanitized Rust parameter name.
    pub rust_name: String,
    /// Resolved static type.
    pub ty: IrType,
    /// Source span.
    pub span: Span,
}

/// Complete lowered IR module ready for Stage 4 AD lowering and Stage 5 Rust codegen.
#[derive(Debug, Clone, PartialEq)]
pub struct IrModule {
    /// Source filename.
    pub filename: String,
    /// Synthesized public return structs.
    pub structs: Vec<IrStruct>,
    /// Lowered top-level functions (and S3 methods attached to synthesized structs).
    pub functions: Vec<IrFunction>,
    /// Non-fatal compiler warnings accumulated during lowering (e.g. `W002`).
    pub warnings: Vec<SoR2Diagnostic>,
}

/// Lowered top-level R function.
#[derive(Debug, Clone, PartialEq)]
pub struct IrFunction {
    /// Original R function name.
    pub r_name: String,
    /// Sanitized Rust `snake_case` function name.
    pub rust_name: String,
    /// Leading doc comments preserved from R source.
    pub doc_comments: Vec<String>,
    /// Typed formal parameters.
    pub params: Vec<IrParam>,
    /// Resolved return type (wrapped in `SoResult<return_ty>` by codegen).
    pub return_ty: IrType,
    /// Lowered function body statements.
    pub body: Vec<IrStmt>,
    /// Final return expression (if the block terminates with an expression).
    pub return_expr: Option<IrExpr>,
    /// Optional S3 method attachment lowering this function into `impl <TargetStruct>`.
    pub s3_method: Option<IrS3Method>,
    /// `true` if this function (or any transitive callee) invokes `rnorm`/`runif` and
    /// therefore accepts `rng: &mut so_core::SoRng`.
    pub uses_rng: bool,
    /// Source span.
    pub span: Span,
}

/// Lowered IR statement.
#[derive(Debug, Clone, PartialEq)]
pub enum IrStmt {
    /// Local variable binding (`let [mut] name = value;`).
    Let {
        /// Rust identifier name.
        name: String,
        /// Whether this local is reassigned or mutated via indexing.
        mutable: bool,
        /// Inferred type of the binding.
        ty: IrType,
        /// Initializer expression.
        value: IrExpr,
    },
    /// Reassignment to an already-bound local (`name = value;`).
    Assign {
        /// Target variable name.
        name: String,
        /// New value expression.
        value: IrExpr,
    },
    /// Checked 1-based vector element assignment (`x[i] <- val`).
    AssignVecElem1To0 {
        /// Vector local variable name.
        target: String,
        /// 1-based index expression.
        index: IrExpr,
        /// Element value expression.
        value: IrExpr,
    },
    /// Checked 1-based matrix element assignment (`X[i, j] <- val`).
    AssignMatElem1To0 {
        /// Matrix local variable name.
        target: String,
        /// 1-based row index expression.
        row: IrExpr,
        /// 1-based column index expression.
        col: IrExpr,
        /// Element value expression.
        value: IrExpr,
    },
    /// Checked 1-based matrix column slice assignment (`X[, j] <- vec`).
    AssignMatCol1To0 {
        /// Matrix local variable name.
        target: String,
        /// 1-based column index expression.
        col: IrExpr,
        /// Column vector expression.
        value: IrExpr,
    },
    /// Checked 1-based matrix row slice assignment (`X[i, ] <- vec`).
    AssignMatRow1To0 {
        /// Matrix local variable name.
        target: String,
        /// 1-based row index expression.
        row: IrExpr,
        /// Row vector expression.
        value: IrExpr,
    },
    /// Conditional statement.
    If {
        /// Boolean scalar condition.
        cond: IrExpr,
        /// Then body.
        then_body: Vec<IrStmt>,
        /// Optional else body.
        else_body: Vec<IrStmt>,
    },
    /// Integer range loop (`for (var in start..=end)` using 1-based R index semantics).
    ForRange {
        /// Loop variable Rust name.
        var: String,
        /// Inclusive 1-based lower bound expression.
        start: IrExpr,
        /// Inclusive 1-based upper bound expression.
        end: IrExpr,
        /// Iterate in reverse (`(start..=end).rev()`) when `true`.
        descending: bool,
        /// Loop body statements.
        body: Vec<IrStmt>,
    },
    /// While loop.
    While {
        /// Boolean condition.
        cond: IrExpr,
        /// Loop body statements.
        body: Vec<IrStmt>,
    },
    /// Early return statement.
    Return(Option<IrExpr>),
    /// Loop `break`.
    Break,
    /// Loop `continue` (`next` in R).
    Continue,
    /// Standalone side-effect expression statement.
    Expr(IrExpr),
}

/// Linear algebra primitive mapped to `so-linalg`.
#[derive(Debug, Clone, PartialEq)]
pub enum LinAlgOp {
    /// `A %*% B` (matrix-matrix product).
    MatMul(Box<IrExpr>, Box<IrExpr>),
    /// `A %*% v` (matrix-vector product returning `VecF64`).
    MatVecMul(Box<IrExpr>, Box<IrExpr>),
    /// `sum(x * y)` or `crossprod(x, y)` on vectors.
    Dot(Box<IrExpr>, Box<IrExpr>),
    /// `t(X)` returning owned transposed `Mat<f64>`.
    Transpose(Box<IrExpr>),
    /// `crossprod(X)` or `t(X) %*% X` -> `so_linalg::gram_xtx`.
    CrossprodSelf(Box<IrExpr>),
    /// `crossprod(X, y)` or `t(X) %*% y` -> `Vec<f64>`.
    CrossprodMatVec(Box<IrExpr>, Box<IrExpr>),
    /// `crossprod(X, Y)` or `t(X) %*% Y` -> `Mat<f64>`.
    CrossprodMatMat(Box<IrExpr>, Box<IrExpr>),
    /// `tcrossprod(X)` -> $X X^\top$.
    TcrossprodSelf(Box<IrExpr>),
    /// `tcrossprod(X, Y)` -> $X Y^\top$.
    TcrossprodMatMat(Box<IrExpr>, Box<IrExpr>),
    /// `solve(A, b)` -> `LuSolver::factor(A)?.solve(b)?`.
    SolveVec(Box<IrExpr>, Box<IrExpr>),
    /// `solve(A, B)` -> `LuSolver::factor(A)?.solve_mat(B)?`.
    SolveMat(Box<IrExpr>, Box<IrExpr>),
    /// `solve(A)` -> `LuSolver::factor(A)?.inverse()?`.
    Inverse(Box<IrExpr>),
    /// `chol(A)` -> upper-triangular Cholesky factor $U = L^\top$.
    CholUpper(Box<IrExpr>),
    /// `qr.solve(X, y)` -> `ColPivQrSolver::factor(X, None)?.solve_ls(y)?`.
    QrSolve(Box<IrExpr>, Box<IrExpr>),
    /// `qr(X)` -> `ColPivQrSolver::factor(X, None)?`.
    QrFactor(Box<IrExpr>),
    /// `qr.solve(qr_obj, y)`.
    QrObjSolve(Box<IrExpr>, Box<IrExpr>),
    /// `svd(X)` -> `SvdSolver::factor(X)?`.
    Svd(Box<IrExpr>),
    /// `eigen(X, symmetric = TRUE, only.values = ...)` -> `SymEigSolver::factor(X)?`.
    SymEigen {
        /// Symmetric matrix expression.
        mat: Box<IrExpr>,
        /// When `true`, skip eigenvector extraction.
        only_values: bool,
    },
    /// `diag(n)` -> $I_n$.
    DiagIdentity(Box<IrExpr>),
    /// `diag(val, n)` -> $\text{val} \cdot I_n$.
    DiagScaledIdentity(Box<IrExpr>, Box<IrExpr>),
    /// `diag(v)` -> diagonal matrix from vector.
    DiagFromVec(Box<IrExpr>),
    /// `diag(A)` -> diagonal vector extracted from matrix.
    DiagExtract(Box<IrExpr>),
    /// `nrow(X)`.
    Nrow(Box<IrExpr>),
    /// `ncol(X)`.
    Ncol(Box<IrExpr>),
    /// `length(x)`.
    Length(Box<IrExpr>),
    /// `rowSums(X)`.
    RowSums(Box<IrExpr>),
    /// `colSums(X)`.
    ColSums(Box<IrExpr>),
    /// `rowMeans(X)`.
    RowMeans(Box<IrExpr>),
    /// `colMeans(X)`.
    ColMeans(Box<IrExpr>),
    /// `matrix(data, nrow, ncol, byrow = ...)`.
    MatrixCtor {
        /// Fill value (scalar or vector).
        data: Box<IrExpr>,
        /// Row count expression.
        nrow: Box<IrExpr>,
        /// Column count expression.
        ncol: Box<IrExpr>,
        /// Fill row-major when `true`, column-major (R default) when `false`.
        byrow: bool,
    },
    /// `outer(x, y)`.
    Outer(Box<IrExpr>, Box<IrExpr>),
    /// `det(A)`.
    Det(Box<IrExpr>),
    /// `determinant(A, logarithm = TRUE)`.
    LogAbsDet(Box<IrExpr>),
    /// `sum(diag(A))` -> `so_linalg::trace`.
    Trace(Box<IrExpr>),
    /// `sqrt(sum(x^2))` -> `so_linalg::l2_norm`.
    L2Norm(Box<IrExpr>),
}

/// Elementwise unary math / special functions (applied to scalars or mapped over vectors).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryMathOp {
    /// `abs`
    Abs,
    /// `sqrt`
    Sqrt,
    /// `exp`
    Exp,
    /// `log` (natural logarithm)
    Ln,
    /// `log1p`
    Ln1p,
    /// `expm1`
    Expm1,
    /// `sin`
    Sin,
    /// `cos`
    Cos,
    /// `tan`
    Tan,
    /// `tanh`
    Tanh,
    /// `plogis` -> `so_special::expit`
    Expit,
    /// `qlogis` -> `so_special::logit`
    Logit,
    /// `log(1 + exp(x))` / `log1p(exp(x))` -> `so_special::softplus`
    Softplus,
    /// `log(1 - exp(x))` -> `so_special::log1mexp`
    Log1mexp,
    /// `lgamma` -> `so_special::lgamma`
    Lgamma,
    /// `gamma` -> `so_special::tgamma`
    Tgamma,
    /// `digamma` -> `so_special::digamma`
    Digamma,
    /// `trigamma` -> `so_special::trigamma`
    Trigamma,
    /// `floor` (non-differentiable)
    Floor,
    /// `ceiling` (non-differentiable)
    Ceil,
    /// `round` (non-differentiable)
    Round,
    /// `sign` (non-differentiable)
    Sign,
}

/// Binary special/math functions (scalar or elementwise vector).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryMathOp {
    /// `beta(a, b)` -> `so_special::beta`
    Beta,
    /// `lbeta(a, b)` -> `so_special::lbeta`
    Lbeta,
    /// `pmax(a, b)`
    Pmax,
    /// `pmin(a, b)`
    Pmin,
    /// `psigamma(x, deriv)` -> `so_special::polygamma`
    Polygamma,
}

/// Vector/matrix scalar reduction operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    /// `sum(x)` (Neumaier compensated sum).
    Sum,
    /// `mean(x)` (compensated mean).
    Mean,
    /// `var(x)` (Welford sample variance, `n - 1`).
    Var,
    /// `sd(x)` (Welford sample standard deviation).
    Sd,
    /// `min(x)`.
    Min,
    /// `max(x)`.
    Max,
    /// `prod(x)`.
    Prod,
    /// `log(sum(exp(x)))` -> `so_special::logsumexp`.
    LogSumExp,
    /// `median(x)`.
    Median,
    /// `any(x)` on boolean vector.
    Any,
    /// `all(x)` on boolean vector.
    All,
}

/// Distribution evaluation kind normalized from R's `d`/`p`/`q` prefix and named flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistEvalKind {
    /// `d*` with `log = FALSE`.
    Pdf,
    /// `d*` with `log = TRUE`.
    LogPdf,
    /// `p*` with `lower.tail = TRUE, log.p = FALSE`.
    Cdf,
    /// `p*` with `lower.tail = FALSE, log.p = FALSE`.
    Sf,
    /// `p*` with `lower.tail = TRUE, log.p = TRUE`.
    LogCdf,
    /// `p*` with `lower.tail = FALSE, log.p = TRUE`.
    LogSf,
    /// `q*` with `lower.tail = TRUE`.
    Ppf,
    /// `q*` with `lower.tail = FALSE`.
    Isf,
}

/// Supported probability distribution families mapped to `so-dist`.
#[derive(Debug, Clone, PartialEq)]
pub enum DistFamily {
    /// `Normal::new(mean, sd)`
    Normal {
        /// Location parameter.
        mean: Box<IrExpr>,
        /// Scale parameter.
        sd: Box<IrExpr>,
    },
    /// `StudentT::new(df)`
    StudentT {
        /// Degrees of freedom.
        df: Box<IrExpr>,
    },
    /// `ChiSquared::new(df)`
    ChiSquared {
        /// Degrees of freedom.
        df: Box<IrExpr>,
    },
    /// `FisherF::new(df1, df2)`
    FisherF {
        /// Numerator degrees of freedom.
        df1: Box<IrExpr>,
        /// Denominator degrees of freedom.
        df2: Box<IrExpr>,
    },
    /// `Gamma::new(shape, rate)` or `Gamma::from_shape_scale(shape, scale)`
    Gamma {
        /// Shape parameter.
        shape: Box<IrExpr>,
        /// Rate or scale parameter depending on `is_scale`.
        rate_or_scale: Box<IrExpr>,
        /// `true` when constructed via `scale = ...`.
        is_scale: bool,
    },
    /// `Beta::new(shape1, shape2)`
    Beta {
        /// First shape parameter.
        shape1: Box<IrExpr>,
        /// Second shape parameter.
        shape2: Box<IrExpr>,
    },
    /// `Exponential::new(rate)`
    Exponential {
        /// Rate parameter.
        rate: Box<IrExpr>,
    },
    /// `LogNormal::new(meanlog, sdlog)`
    LogNormal {
        /// Log-scale mean.
        meanlog: Box<IrExpr>,
        /// Log-scale standard deviation.
        sdlog: Box<IrExpr>,
    },
    /// `Weibull::new(shape, scale)`
    Weibull {
        /// Shape parameter.
        shape: Box<IrExpr>,
        /// Scale parameter.
        scale: Box<IrExpr>,
    },
    /// `Uniform::new(min, max)`
    Uniform {
        /// Lower bound.
        min: Box<IrExpr>,
        /// Upper bound.
        max: Box<IrExpr>,
    },
    /// `Cauchy::new(location, scale)`
    Cauchy {
        /// Location parameter.
        location: Box<IrExpr>,
        /// Scale parameter.
        scale: Box<IrExpr>,
    },
    /// `Poisson::new(lambda)`
    Poisson {
        /// Rate parameter.
        lambda: Box<IrExpr>,
    },
    /// `Binomial::new(size, prob)`
    Binomial {
        /// Number of trials.
        size: Box<IrExpr>,
        /// Success probability.
        prob: Box<IrExpr>,
    },
}

/// GLM exponential-dispersion family mapped to `so_reg::GlmFamily`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlmFamilyIr {
    /// `gaussian()` -> `so_reg::GlmFamily::Gaussian`
    Gaussian,
    /// `binomial()` -> `so_reg::GlmFamily::Binomial`
    Binomial,
    /// `poisson()` -> `so_reg::GlmFamily::Poisson`
    Poisson,
    /// `Gamma()` -> `so_reg::GlmFamily::Gamma`
    Gamma,
    /// `inverse.gaussian()` -> `so_reg::GlmFamily::InverseGaussian`
    InverseGaussian,
}

/// Optimization method lowered to `so-optim`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimMethod {
    /// `method = "BFGS"` -> `so_optim::minimize_bfgs` (or `minimize_lbfgs_b`).
    Bfgs,
    /// Unconstrained L-BFGS (`nlm(f, p)`) -> `so_optim::minimize_lbfgs`.
    Lbfgs,
    /// `method = "L-BFGS-B"` / `nlminb` -> `so_optim::minimize_lbfgs_b` with `Bounds`.
    LbfgsB,
    /// Second-order trust-region Newton-CG (`nlminb` with Hessian / `HyperDualNewton`) -> `so_optim::minimize_trust_region_ncg`.
    TrustRegionNcg,
    /// Linearly constrained barrier optimization (`constrOptim`) -> adaptive log-barrier + L-BFGS.
    ConstrOptimBarrier,
    /// `method = "Nelder-Mead"` -> `so_optim::nelder_mead`.
    NelderMead,
}

/// Strategy decided by Stage 4 (`autodiff_pass`) for an `optim()` objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdLoweringPlan {
    /// Not yet analyzed by Stage 4.
    Pending,
    /// User supplied an explicit analytical gradient `gr`.
    UserGradient,
    /// Derivative-free Nelder-Mead simplex (no gradient needed).
    DerivativeFree,
    /// Lower objective to `so_autodiff::GraphBuilder` -> `CompiledGraph` zero-alloc reverse AD.
    ReverseGraph,
    /// Lower objective to `so_autodiff::Dual` + `so_autodiff::forward_grad`.
    ForwardDual,
    /// Lower objective to exact 2nd-order `so_autodiff::HyperDual` implementing
    /// `so_optim::TwiceDiffObjective` (`minimize_trust_region_ncg` + exact observed Fisher Hessian).
    HyperDualNewton,
    /// Fall back to `so_optim::FiniteDiffObjective` (with `W001`).
    FiniteDiffFallback,
}

/// Captured closure representation used for `optim()`, `uniroot()`, and `optimize()`.
#[derive(Debug, Clone, PartialEq)]
pub struct IrClosure {
    /// Parameter name inside the closure (e.g. `par` or `beta`).
    pub param_name: String,
    /// Parameter type (`VecF64` for `optim`, `ScalarF64` for `uniroot`/`optimize`).
    pub param_ty: IrType,
    /// Lowered closure body statements.
    pub body: Vec<IrStmt>,
    /// Final return expression (scalar objective value or gradient vector).
    pub return_expr: Box<IrExpr>,
    /// Variables captured from enclosing scope (`(rust_name, ty)`).
    pub captures: Vec<(String, IrType)>,
    /// Source span of the closure definition or reference.
    pub span: Span,
}

/// Typed `optim(...)` / `nlminb(...)` / `nlm(...)` / `constrOptim(...)` invocation node.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimOp {
    /// Initial parameter vector (`VecF64`).
    pub par_init: Box<IrExpr>,
    /// Scalar objective closure `fn(par) -> f64`.
    pub objective: IrClosure,
    /// Optional user-provided analytical gradient closure `gr(par) -> Vec<f64>`.
    pub grad_fn: Option<IrClosure>,
    /// Optional user-provided Hessian closure `hessian(par) -> Mat<f64>` (for `nlminb`).
    pub hessian_fn: Option<IrClosure>,
    /// Selected optimization algorithm.
    pub method: OptimMethod,
    /// Optional lower box bound (`ScalarF64` or `VecF64`).
    pub lower: Option<Box<IrExpr>>,
    /// Optional upper box bound (`ScalarF64` or `VecF64`).
    pub upper: Option<Box<IrExpr>>,
    /// Optional linear inequality matrix `ui` (`ui %*% theta >= ci`, for `constrOptim`).
    pub linear_ui: Option<Box<IrExpr>>,
    /// Optional linear inequality RHS vector `ci` (`ui %*% theta >= ci`, for `constrOptim`).
    pub linear_ci: Option<Box<IrExpr>>,
    /// `true` when `control = list(fnscale = -1)` requests maximization.
    pub maximize: bool,
    /// Optional maximum iteration count from `control = list(maxit = ...)`.
    pub max_iter: Option<Box<IrExpr>>,
    /// `true` when `hessian = TRUE` is requested.
    pub compute_hessian: bool,
    /// Differentiation strategy filled by Stage 4 (`autodiff_pass`).
    pub ad_plan: AdLoweringPlan,
    /// Source span of the optimization call.
    pub span: Span,
}

/// Binary arithmetic/comparison operator in typed IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrBinOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `^`
    Pow,
    /// `%%`
    Mod,
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `&&` / `&`
    And,
    /// `||` / `|`
    Or,
}

/// Typed IR expression node with its resolved [`IrType`].
#[derive(Debug, Clone, PartialEq)]
pub struct IrExpr {
    /// Expression kind.
    pub kind: IrExprKind,
    /// Resolved static type.
    pub ty: IrType,
    /// Source span.
    pub span: Span,
}

/// Typed IR expression payloads.
#[derive(Debug, Clone, PartialEq)]
pub enum IrExprKind {
    /// Floating-point literal.
    Float(f64),
    /// Integer literal.
    Int(i64),
    /// Boolean literal.
    Bool(bool),
    /// String literal.
    Str(String),
    /// Variable reference (sanitized Rust identifier).
    Var(String),
    /// Unary negation (`-x` on scalar, vector, or matrix).
    Neg(Box<IrExpr>),
    /// Logical negation (`!x`).
    Not(Box<IrExpr>),
    /// Cast scalar/int/bool to `f64`.
    CastF64(Box<IrExpr>),
    /// Flatten matrix or pass through vector as `Vec<f64>`.
    AsVecF64(Box<IrExpr>),
    /// Binary arithmetic, power, comparison, or logical operation (with scalar/vec/mat broadcasting).
    Binary {
        /// Operator.
        op: IrBinOp,
        /// Left operand.
        lhs: Box<IrExpr>,
        /// Right operand.
        rhs: Box<IrExpr>,
    },
    /// Linear algebra operation lowered to `so-linalg`.
    LinAlg(LinAlgOp),
    /// Elementwise unary math or `so-special` operation.
    UnaryMath {
        /// Math operation.
        op: UnaryMathOp,
        /// Operand (`ScalarF64` or `VecF64`).
        arg: Box<IrExpr>,
    },
    /// Binary math or `so-special` operation.
    BinaryMath {
        /// Operation.
        op: BinaryMathOp,
        /// First operand.
        lhs: Box<IrExpr>,
        /// Second operand.
        rhs: Box<IrExpr>,
    },
    /// Vector/matrix scalar reduction (`sum`, `mean`, `var`, `sd`, `min`, `max`, `prod`, `logsumexp`).
    Reduce {
        /// Reduction kind.
        op: ReduceOp,
        /// Input vector or matrix.
        arg: Box<IrExpr>,
    },
    /// Probability distribution evaluation lowered to `so-dist`.
    Dist {
        /// Distribution family & parameters.
        family: DistFamily,
        /// Evaluation mode (`pdf`, `log_pdf`, `cdf`, `sf`, `log_cdf`, `log_sf`, `ppf`, `isf`).
        eval: DistEvalKind,
        /// Evaluation point (`ScalarF64`, `ScalarI64`, or `VecF64`).
        x: Box<IrExpr>,
        /// Whether `p` in `q*` is supplied on the log scale (`log.p = TRUE`).
        log_p: bool,
    },
    /// Vector concatenation `c(a, b, ...)`.
    VecConcat(Vec<IrExpr>),
    /// Repeated value `rep(val, times)`.
    Rep {
        /// Element value.
        value: Box<IrExpr>,
        /// Repeat count.
        times: Box<IrExpr>,
    },
    /// Zero-initialized vector `numeric(n)` / `double(n)`.
    ZerosVec(Box<IrExpr>),
    /// Elementwise conditional `ifelse(cond, yes, no)`.
    IfElse {
        /// Condition (`ScalarBool` or `VecBool`).
        cond: Box<IrExpr>,
        /// Value when true.
        yes: Box<IrExpr>,
        /// Value when false.
        no: Box<IrExpr>,
    },
    /// Conditional expression `if (cond) a else b`.
    IfExpr {
        /// Scalar boolean condition.
        cond: Box<IrExpr>,
        /// Then expression.
        then_expr: Box<IrExpr>,
        /// Else expression.
        else_expr: Box<IrExpr>,
    },
    /// Checked 1-based vector indexing `x[i]`.
    IndexVec1To0 {
        /// Target vector.
        target: Box<IrExpr>,
        /// 1-based index expression.
        index: Box<IrExpr>,
    },
    /// Checked 1-based matrix element indexing `X[i, j]`.
    IndexMatElem1To0 {
        /// Target matrix.
        target: Box<IrExpr>,
        /// 1-based row index.
        row: Box<IrExpr>,
        /// 1-based column index.
        col: Box<IrExpr>,
    },
    /// Checked 1-based matrix column slice `X[, j]`.
    IndexMatCol1To0 {
        /// Target matrix.
        target: Box<IrExpr>,
        /// 1-based column index.
        col: Box<IrExpr>,
    },
    /// Checked 1-based matrix row slice `X[i, ]`.
    IndexMatRow1To0 {
        /// Target matrix.
        target: Box<IrExpr>,
        /// 1-based row index.
        row: Box<IrExpr>,
    },
    /// Checked 1-based integer-vector gather `x[idx_vec]`.
    IndexVecByIdx1To0 {
        /// Target vector.
        target: Box<IrExpr>,
        /// 1-based `VecI64` index vector.
        indices: Box<IrExpr>,
    },
    /// Boolean-mask vector filter `x[mask]`.
    IndexVecByMask {
        /// Target vector.
        target: Box<IrExpr>,
        /// Boolean mask vector.
        mask: Box<IrExpr>,
    },
    /// Checked 1-based row subset `X[row_idx, ]`.
    IndexMatRows1To0 {
        /// Target matrix.
        target: Box<IrExpr>,
        /// 1-based `VecI64` row indices.
        rows: Box<IrExpr>,
    },
    /// Boolean-mask row subset `X[mask, ]`.
    IndexMatRowsByMask {
        /// Target matrix.
        target: Box<IrExpr>,
        /// Boolean row mask.
        mask: Box<IrExpr>,
    },
    /// Checked 1-based column subset `X[, col_idx]`.
    IndexMatCols1To0 {
        /// Target matrix.
        target: Box<IrExpr>,
        /// 1-based `VecI64` column indices.
        cols: Box<IrExpr>,
    },
    /// Integer sequence `start:end` in value position (ascending or descending).
    SeqRange {
        /// Starting 1-based bound.
        start: Box<IrExpr>,
        /// Ending 1-based bound.
        end: Box<IrExpr>,
    },
    /// Cumulative sum `cumsum(x)`.
    CumSum(Box<IrExpr>),
    /// Reversed vector `rev(x)`.
    Rev(Box<IrExpr>),
    /// Median absolute deviation `mad(x, center = ..., constant = ...)`.
    Mad {
        /// Input vector.
        arg: Box<IrExpr>,
        /// Optional explicit center (defaults to `median(arg)`).
        center: Option<Box<IrExpr>>,
        /// Consistency scaling constant (R default `1.4826`).
        constant: Box<IrExpr>,
    },
    /// 1-based sorting permutation `order(x, decreasing = ...)`.
    Order {
        /// Input vector.
        arg: Box<IrExpr>,
        /// Sort descending when `true`.
        decreasing: bool,
    },
    /// Sorted vector `sort(x, decreasing = ...)`.
    Sort {
        /// Input vector.
        arg: Box<IrExpr>,
        /// Sort descending when `true`.
        decreasing: bool,
    },
    /// 1-based indices where boolean vector is `true` (`which(cond)`).
    Which(Box<IrExpr>),
    /// Matrix margin sweep `sweep(X, margin, stats, FUN)`.
    Sweep {
        /// Target matrix.
        mat: Box<IrExpr>,
        /// `1` for row-wise sweep, `2` for column-wise sweep.
        margin: i64,
        /// Vector of summary statistics.
        stats: Box<IrExpr>,
        /// Elementwise binary operator (`Add`, `Sub`, `Mul`, `Div`).
        op: IrBinOp,
    },
    /// Column centering and/or standardization `scale(X, center = ..., scale = ...)`.
    Scale {
        /// Target matrix.
        mat: Box<IrExpr>,
        /// Subtract column means when `true`.
        center: bool,
        /// Divide by column sample SD when `true`.
        scale: bool,
    },
    /// Struct construction for a named R `list(...)` return.
    StructInit {
        /// Synthesized struct name.
        struct_name: String,
        /// Ordered `(rust_field_name, field_expr)` pairs.
        fields: Vec<(String, IrExpr)>,
    },
    /// Field extraction `obj$field` (on `OptimResult`, `SvdResult`, `UnirootResult`, `Optimize1dResult`, or struct).
    FieldAccess {
        /// Base object.
        target: Box<IrExpr>,
        /// Normalized field name.
        field: String,
    },
    /// Optimization call `optim(...)`.
    Optim(Box<OptimOp>),
    /// 1D bracketed root finding `uniroot(f, interval)`.
    Uniroot {
        /// Scalar closure `f(x) -> f64`.
        func: Box<IrClosure>,
        /// Lower bracket endpoint.
        lower: Box<IrExpr>,
        /// Upper bracket endpoint.
        upper: Box<IrExpr>,
        /// Optional tolerance.
        tol: Option<Box<IrExpr>>,
    },
    /// 1D bracketed minimization/maximization `optimize(f, interval, maximum = ...)`.
    Optimize1d {
        /// Scalar closure `f(x) -> f64`.
        func: Box<IrClosure>,
        /// Lower bracket endpoint.
        lower: Box<IrExpr>,
        /// Upper bracket endpoint.
        upper: Box<IrExpr>,
        /// Maximize when `true`, minimize when `false`.
        maximum: bool,
        /// Optional tolerance.
        tol: Option<Box<IrExpr>>,
    },
    /// Call to another function defined within the same R module.
    UserCall {
        /// Rust function name.
        func_name: String,
        /// Lowered positional arguments matching callee's formal order.
        args: Vec<IrExpr>,
    },
    /// Missing-value check `is.na(x)` (scalar `f64` -> `bool`, vector -> `Vec<bool>`).
    IsNa(Box<IrExpr>),
    /// Missing-value filter `na.omit(x)` (drops `NaN` elements or rows containing `NaN`).
    NaOmit(Box<IrExpr>),
    /// Matrix margin functional `apply(X, MARGIN, FUN)` (`MARGIN = 1` rows, `2` cols).
    Apply {
        /// Target matrix.
        mat: Box<IrExpr>,
        /// Margin (`1` for rows, `2` for columns).
        margin: i64,
        /// Slice mapping closure `FUN(v) -> f64 | Vec<f64>`.
        func: Box<IrClosure>,
    },
    /// Elementwise functional `sapply(X, FUN)` / `lapply(X, FUN)` / `vapply(X, FUN, ...)`.
    Sapply {
        /// Input sequence/vector to iterate over.
        iter: Box<IrExpr>,
        /// Element mapping closure `FUN(x) -> f64 | bool | Vec<f64>`.
        func: Box<IrClosure>,
    },
    /// Design matrix compilation `model.matrix(formula, data)` -> `so_formula::Formula::parse(...).materialize(...)`.
    ModelMatrix {
        /// Formula string expression (`IrType::Formula` or `IrType::ScalarStr`).
        formula: Box<IrExpr>,
        /// Table view expression (`IrType::Table`).
        data: Box<IrExpr>,
    },
    /// OLS fit `lm.fit(x, y)` -> `so_reg::OlsModel::fit(x, y, None)?`.
    LmFit {
        /// Design matrix.
        x: Box<IrExpr>,
        /// Response vector.
        y: Box<IrExpr>,
    },
    /// GLM fit `glm.fit(x, y, family = ...)` -> `so_reg::GlmModel::fit(...)`.
    GlmFit {
        /// Design matrix.
        x: Box<IrExpr>,
        /// Response vector.
        y: Box<IrExpr>,
        /// Exponential-dispersion family.
        family: GlmFamilyIr,
    },
    /// Adaptive 1D Gauss-Kronrod quadrature `integrate(f, lower, upper, ...)` -> `so_special::quad_adaptive`.
    Integrate {
        /// Integrand closure `f(x) -> f64`.
        func: Box<IrClosure>,
        /// Lower integration bound.
        lower: Box<IrExpr>,
        /// Upper integration bound.
        upper: Box<IrExpr>,
        /// Optional absolute tolerance (`abs.tol`).
        abs_tol: Option<Box<IrExpr>>,
        /// Optional relative tolerance (`rel.tol`).
        rel_tol: Option<Box<IrExpr>>,
        /// Optional max subdivisions (`subdivisions`).
        subdivisions: Option<Box<IrExpr>>,
    },
    /// Deterministic Gaussian draw `rnorm(n, mean, sd)` via `&mut so_core::SoRng`.
    Rnorm {
        /// Sample count `n`.
        n: Box<IrExpr>,
        /// Mean parameter.
        mean: Box<IrExpr>,
        /// Standard deviation parameter.
        sd: Box<IrExpr>,
    },
    /// Deterministic uniform draw `runif(n, min, max)` via `&mut so_core::SoRng`.
    Runif {
        /// Sample count `n`.
        n: Box<IrExpr>,
        /// Lower bound.
        min: Box<IrExpr>,
        /// Upper bound.
        max: Box<IrExpr>,
    },
}

/// Convert an R identifier (potentially dotted or camelCase) into a valid Rust `snake_case` identifier.
#[must_use]
pub fn to_rust_ident(r_name: &str) -> String {
    let mut out = String::with_capacity(r_name.len());
    let chars: Vec<char> = r_name.chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        if ch == '.' || ch == '-' || ch == ' ' {
            if !out.ends_with('_') && !out.is_empty() {
                out.push('_');
            }
        } else if ch.is_ascii_uppercase() {
            let prev_lower = idx > 0 && chars[idx - 1].is_ascii_lowercase();
            let next_lower = idx + 1 < chars.len() && chars[idx + 1].is_ascii_lowercase();
            if (prev_lower || (idx > 0 && next_lower && chars[idx - 1].is_ascii_uppercase()))
                && !out.ends_with('_')
                && !out.is_empty()
            {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        }
    }
    let trimmed = out.trim_matches('_').to_owned();
    let base = if trimmed.is_empty() {
        "val".to_owned()
    } else if trimmed.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        format!("v_{trimmed}")
    } else {
        trimmed
    };
    match base.as_str() {
        "as" | "break" | "const" | "continue" | "crate" | "else" | "enum" | "extern" | "false"
        | "fn" | "for" | "if" | "impl" | "in" | "let" | "loop" | "match" | "mod" | "move"
        | "mut" | "pub" | "ref" | "return" | "self" | "Self" | "static" | "struct" | "super"
        | "trait" | "true" | "type" | "unsafe" | "use" | "where" | "while" | "async" | "await"
        | "dyn" | "box" | "try" | "yield" => format!("{base}_val"),
        _ => base,
    }
}

/// Convert a snake_case or dotted identifier into PascalCase for synthesized Rust structs.
#[must_use]
pub fn to_pascal_case(name: &str) -> String {
    let mut out = String::new();
    for part in name.split(['_', '.', '-']) {
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            out.push(first.to_ascii_uppercase());
            for rest in chars {
                out.push(rest.to_ascii_lowercase());
            }
        }
    }
    if out.is_empty() {
        "ResultStruct".to_owned()
    } else {
        out
    }
}

/// Map a [`TracedValue`] into its initial [`IrType`].
fn ir_type_from_traced(val: &TracedValue, struct_hint: &str) -> IrType {
    match val {
        TracedValue::ScalarF64 { .. } => IrType::ScalarF64,
        TracedValue::ScalarI64 { .. } => IrType::ScalarI64,
        TracedValue::ScalarBool { .. } => IrType::ScalarBool,
        TracedValue::ScalarStr { .. } => IrType::ScalarStr,
        TracedValue::VecF64 { .. } => IrType::VecF64,
        TracedValue::VecI64 { .. } => IrType::VecI64,
        TracedValue::VecBool { .. } => IrType::VecBool,
        TracedValue::MatF64 { .. } => IrType::MatF64,
        TracedValue::ListStruct { .. } => IrType::Struct(struct_hint.to_owned()),
        TracedValue::Formula { .. } => IrType::Formula,
        TracedValue::Null => IrType::Unit,
    }
}

/// Check statically whether identifier `name` is used as a vector in `expr`.
fn expr_uses_ident_as_vector(expr: &RExpr, name: &str) -> bool {
    match expr {
        RExpr::Index {
            target, indices, ..
        } => {
            if matches!(target.as_ref(), RExpr::Ident(id, _) if id == name) {
                return true;
            }
            expr_uses_ident_as_vector(target, name)
                || indices.iter().any(|idx| match idx {
                    RIndexArg::Expr(e) => expr_uses_ident_as_vector(e, name),
                    RIndexArg::Empty(_) => false,
                })
        }
        RExpr::Binary { op, lhs, rhs, .. } => {
            if matches!(op, RBinOp::MatMul)
                && (matches!(lhs.as_ref(), RExpr::Ident(id, _) if id == name)
                    || matches!(rhs.as_ref(), RExpr::Ident(id, _) if id == name))
            {
                return true;
            }
            expr_uses_ident_as_vector(lhs, name) || expr_uses_ident_as_vector(rhs, name)
        }
        RExpr::Call { callee, args, .. } => {
            let fn_name = match callee.as_ref() {
                RExpr::Ident(s, _) => Some(s.as_str()),
                RExpr::Namespace {
                    package, name: sym, ..
                } if package == "base" || package == "stats" => Some(sym.as_str()),
                _ => None,
            };
            if let Some(
                "sum" | "mean" | "var" | "sd" | "median" | "mad" | "length" | "crossprod"
                | "tcrossprod" | "outer" | "seq_along" | "cumsum" | "rev" | "sort" | "order"
                | "which" | "any" | "all" | "is.na" | "na.omit",
            ) = fn_name
            {
                for arg in args {
                    let v = match arg {
                        RArg::Positional(e) | RArg::Named { value: e, .. } => e,
                    };
                    if matches!(v, RExpr::Ident(id, _) if id == name) {
                        return true;
                    }
                }
            }
            args.iter().any(|a| match a {
                RArg::Positional(e) | RArg::Named { value: e, .. } => {
                    expr_uses_ident_as_vector(e, name)
                }
            })
        }
        RExpr::Group(inner, _) | RExpr::Unary { expr: inner, .. } => {
            expr_uses_ident_as_vector(inner, name)
        }
        RExpr::Block(stmts, _) => stmts
            .iter()
            .any(|s| expr_uses_ident_as_vector(&s.expr, name)),
        RExpr::Assign { target, value, .. } => {
            expr_uses_ident_as_vector(target, name) || expr_uses_ident_as_vector(value, name)
        }
        RExpr::Function { body, params, .. } => {
            if params.iter().any(|p| p.name == name) {
                false
            } else {
                expr_uses_ident_as_vector(body, name)
            }
        }
        RExpr::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            expr_uses_ident_as_vector(cond, name)
                || expr_uses_ident_as_vector(then_branch, name)
                || else_branch
                    .as_deref()
                    .is_some_and(|e| expr_uses_ident_as_vector(e, name))
        }
        RExpr::For {
            var, iter, body, ..
        } => {
            expr_uses_ident_as_vector(iter, name)
                || (var != name && expr_uses_ident_as_vector(body, name))
        }
        RExpr::While { cond, body, .. } => {
            expr_uses_ident_as_vector(cond, name) || expr_uses_ident_as_vector(body, name)
        }
        RExpr::Return { value, .. } => value
            .as_deref()
            .is_some_and(|e| expr_uses_ident_as_vector(e, name)),
        RExpr::Field { target, .. } => expr_uses_ident_as_vector(target, name),
        RExpr::Float(..)
        | RExpr::Int(..)
        | RExpr::Bool(..)
        | RExpr::Str(..)
        | RExpr::Null(_)
        | RExpr::Na(_)
        | RExpr::Ident(..)
        | RExpr::Namespace { .. }
        | RExpr::Break(_)
        | RExpr::Next(_) => false,
    }
}

/// Top-level R function definition collected during Pass 1 of lowering.
#[derive(Debug, Clone)]
struct TopLevelFnAst {
    r_name: String,
    rust_name: String,
    doc_comments: Vec<String>,
    params: Vec<RParam>,
    body: RExpr,
    span: Span,
}

/// Local closure AST stored when a user binds `nll <- function(par) { ... }`.
#[derive(Debug, Clone)]
struct LocalFnAst {
    params: Vec<RParam>,
    body: RExpr,
    span: Span,
}

struct Lowerer<'a> {
    source: &'a str,
    filename: &'a str,
    trace: &'a TraceArtifact,
    overrides: &'a TypeOverrides,
    top_fns: IndexMap<String, TopLevelFnAst>,
    fn_sigs: HashMap<String, (Vec<IrParam>, IrType)>,
    structs: IndexMap<String, IrStruct>,
    s3_generics: HashSet<String>,
    class_to_struct: IndexMap<String, String>,
    diagnostics: Vec<SoR2Diagnostic>,
    warnings: Vec<SoR2Diagnostic>,
}

/// Per-function lowering scope.
struct FnScope {
    fn_r_name: String,
    result_struct_name: String,
    vars: IndexMap<String, (String, IrType)>,
    mutated: HashSet<String>,
    local_fns: HashMap<String, LocalFnAst>,
    in_closure_captures: Option<IndexMap<String, IrType>>,
    outer_vars: Option<IndexMap<String, (String, IrType)>>,
}

impl FnScope {
    fn new(fn_r_name: String) -> Self {
        let result_struct_name = format!("{}Result", to_pascal_case(&fn_r_name));
        Self {
            fn_r_name,
            result_struct_name,
            vars: IndexMap::new(),
            mutated: HashSet::new(),
            local_fns: HashMap::new(),
            in_closure_captures: None,
            outer_vars: None,
        }
    }

    fn lookup_var(&mut self, r_name: &str) -> Option<(String, IrType)> {
        if let Some(found) = self.vars.get(r_name) {
            return Some(found.clone());
        }
        if let Some(outer) = &self.outer_vars
            && let Some((rust_name, ty)) = outer.get(r_name)
        {
            if let Some(captures) = &mut self.in_closure_captures {
                captures
                    .entry(rust_name.clone())
                    .or_insert_with(|| ty.clone());
            }
            return Some((rust_name.clone(), ty.clone()));
        }
        None
    }
}

const DYNAMIC_FORBIDDEN_FNS: &[&str] = &[
    "eval",
    "parse",
    "assign",
    "get",
    "mget",
    "exists",
    "substitute",
    "deparse",
    "bquote",
    "quote",
    "call",
    "do.call",
    "source",
    "sys.call",
    "match.call",
    "environment",
    "new.env",
    "rm",
    "attach",
    "detach",
    "library",
    "require",
];

const FFI_FORBIDDEN_FNS: &[&str] = &[
    ".Call",
    ".C",
    ".Fortran",
    ".External",
    ".Internal",
    ".Primitive",
];

const KNOWN_S3_GENERICS: &[&str] = &[
    "predict",
    "vcov",
    "summary",
    "confint",
    "coef",
    "fitted",
    "residuals",
    "logLik",
    "AIC",
    "BIC",
    "print",
];

impl<'a> Lowerer<'a> {
    fn new(
        source: &'a str,
        filename: &'a str,
        trace: &'a TraceArtifact,
        overrides: &'a TypeOverrides,
    ) -> Self {
        let mut s3_generics = HashSet::new();
        for &g in KNOWN_S3_GENERICS {
            s3_generics.insert(g.to_owned());
        }
        Self {
            source,
            filename,
            trace,
            overrides,
            top_fns: IndexMap::new(),
            fn_sigs: HashMap::new(),
            structs: IndexMap::new(),
            s3_generics,
            class_to_struct: IndexMap::new(),
            diagnostics: Vec::new(),
            warnings: Vec::new(),
        }
    }

    fn emit_err(
        &mut self,
        code: DiagnosticCode,
        span: Span,
        msg: impl Into<String>,
        suggestion: Option<String>,
    ) {
        self.diagnostics.push(SoR2Diagnostic::new(
            code,
            msg,
            self.filename,
            span,
            self.source,
            suggestion,
        ));
    }

    fn emit_warn(
        &mut self,
        code: DiagnosticCode,
        span: Span,
        msg: impl Into<String>,
        suggestion: Option<String>,
    ) {
        self.warnings.push(SoR2Diagnostic::new(
            code,
            msg,
            self.filename,
            span,
            self.source,
            suggestion,
        ));
    }

    fn lower_module(mut self, ast: &RModule) -> Result<IrModule, Vec<SoR2Diagnostic>> {
        // Pass 1: Discover top-level function definitions and check top-level forbidden ops.
        for stmt in &ast.stmts {
            match &stmt.expr {
                RExpr::Assign {
                    target,
                    value,
                    is_super,
                    span,
                } => {
                    if *is_super {
                        self.emit_err(
                            DiagnosticCode::E001,
                            *span,
                            "super-assignment `<<-` is not supported",
                            Some("use local assignment `<-` and return updated state".to_owned()),
                        );
                        continue;
                    }
                    if let (
                        RExpr::Ident(fn_name, _),
                        RExpr::Function {
                            params,
                            body,
                            span: fn_span,
                        },
                    ) = (target.as_ref(), value.as_ref())
                    {
                        if let Some(generic_name) = extract_use_method_generic(body) {
                            self.s3_generics.insert(generic_name);
                            self.s3_generics.insert(fn_name.clone());
                            continue;
                        }
                        self.top_fns.insert(
                            fn_name.clone(),
                            TopLevelFnAst {
                                r_name: fn_name.clone(),
                                rust_name: to_rust_ident(fn_name),
                                doc_comments: stmt.doc_comments.clone(),
                                params: params.clone(),
                                body: body.as_ref().clone(),
                                span: *fn_span,
                            },
                        );
                    } else {
                        // Validate non-function top-level expressions for diagnostics (e.g., eval/pkg::fn).
                        let mut dummy_scope = FnScope::new("__top_level__".to_owned());
                        let _ = self.lower_expr(&stmt.expr, &mut dummy_scope);
                    }
                }
                other => {
                    let mut dummy_scope = FnScope::new("__top_level__".to_owned());
                    let _ = self.lower_expr(other, &mut dummy_scope);
                }
            }
        }

        // Partition regular functions (Pass 2a) vs S3 method functions (Pass 2b) so
        // constructor structs and `s3_class` tags are populated before S3 methods resolve `object`.
        let fn_list: Vec<TopLevelFnAst> = self.top_fns.values().cloned().collect();
        let mut regular_fns = Vec::new();
        let mut s3_method_fns = Vec::new();
        for f in fn_list {
            if split_s3_method_name(&f.r_name, &self.s3_generics).is_some() {
                s3_method_fns.push(f);
            } else {
                regular_fns.push(f);
            }
        }

        // Pre-resolve formal parameter types for regular functions.
        for f in &regular_fns {
            let params = self.resolve_fn_params(f, None);
            let ret_hint = self.resolve_traced_return_type(&f.r_name);
            self.fn_sigs.insert(f.r_name.clone(), (params, ret_hint));
        }

        // Pass 2a: Lower regular top-level functions (populates `self.structs` and `class_to_struct`).
        let mut ir_functions = Vec::with_capacity(regular_fns.len() + s3_method_fns.len());
        for f in &regular_fns {
            if let Some(ir_fn) = self.lower_top_fn(f, None) {
                if let IrType::Struct(ref sname) = ir_fn.return_ty {
                    self.class_to_struct
                        .entry(ir_fn.r_name.clone())
                        .or_insert_with(|| sname.clone());
                }
                ir_functions.push(ir_fn);
            }
        }

        // Pass 2b: Resolve and lower S3 methods (`predict.<cls>`, `vcov.<cls>`, `summary.<cls>`, `confint.<cls>`, ...).
        for f in &s3_method_fns {
            let s3_attach =
                split_s3_method_name(&f.r_name, &self.s3_generics).and_then(|(generic, cls)| {
                    let target_struct = self.class_to_struct.get(&cls).cloned().or_else(|| {
                        let cand = format!("{}Result", to_pascal_case(&cls));
                        if self.structs.contains_key(&cand) {
                            Some(cand)
                        } else {
                            let plain = to_pascal_case(&cls);
                            self.structs.contains_key(&plain).then_some(plain)
                        }
                    })?;
                    Some(IrS3Method {
                        method_name: to_rust_ident(&generic),
                        generic,
                        class_name: cls,
                        target_struct,
                    })
                });
            let first_param_struct = s3_attach.as_ref().map(|m| m.target_struct.as_str());
            let params = self.resolve_fn_params(f, first_param_struct);
            let ret_hint = self.resolve_traced_return_type(&f.r_name);
            self.fn_sigs.insert(f.r_name.clone(), (params, ret_hint));
            if let Some(ir_fn) = self.lower_top_fn(f, s3_attach) {
                ir_functions.push(ir_fn);
            }
        }

        // Propagate `uses_rng` transitively across intra-module user calls.
        propagate_uses_rng(&mut ir_functions);

        if self.diagnostics.is_empty() {
            Ok(IrModule {
                filename: self.filename.to_owned(),
                structs: self.structs.into_values().collect(),
                functions: ir_functions,
                warnings: self.warnings,
            })
        } else {
            Err(self.diagnostics)
        }
    }

    fn resolve_traced_return_type(&self, fn_name: &str) -> IrType {
        let calls = self.trace.calls_for(fn_name);
        let struct_hint = format!("{}Result", to_pascal_case(fn_name));
        let mut acc = IrType::Unknown;
        for call in calls {
            let ty = ir_type_from_traced(&call.result, &struct_hint);
            acc = acc.unify(&ty);
        }
        acc
    }

    fn resolve_fn_params(
        &mut self,
        f: &TopLevelFnAst,
        s3_self_struct: Option<&str>,
    ) -> Vec<IrParam> {
        let calls = self.trace.calls_for(&f.r_name);
        let mut resolved = Vec::with_capacity(f.params.len());

        for (param_idx, p) in f.params.iter().enumerate() {
            if p.name == "..." {
                // Skip trailing `...` on S3 methods (standard R signature like `predict.cls(object, newdata, ...)`).
                if s3_self_struct.is_some() {
                    continue;
                }
                self.emit_err(
                    DiagnosticCode::E005,
                    p.span,
                    "variadic `...` parameters are not supported in compiled estimators",
                    Some("declare explicit named parameters instead of `...`".to_owned()),
                );
                continue;
            }

            if param_idx == 0
                && let Some(target_struct) = s3_self_struct
            {
                resolved.push(IrParam {
                    r_name: p.name.clone(),
                    rust_name: to_rust_ident(&p.name),
                    ty: IrType::Struct(target_struct.to_owned()),
                    span: p.span,
                });
                continue;
            }

            let mut ty = if let Some(ov) = self.overrides.lookup(&f.r_name, &p.name) {
                ov.clone()
            } else {
                let mut acc = IrType::Unknown;
                for call in &calls {
                    if let Some(val) = call.args.get(&p.name) {
                        let t =
                            ir_type_from_traced(val, &format!("{}Arg", to_pascal_case(&p.name)));
                        acc = acc.unify(&t);
                    }
                }
                if acc == IrType::Unknown
                    && let Some(def_expr) = &p.default
                {
                    acc = infer_literal_type(def_expr);
                }
                acc
            };

            // Disambiguate length-1 scalar vs vector using static AST dataflow (unless explicitly overridden).
            if self.overrides.lookup(&f.r_name, &p.name).is_none() {
                match ty {
                    IrType::ScalarF64 if expr_uses_ident_as_vector(&f.body, &p.name) => {
                        ty = IrType::VecF64;
                    }
                    IrType::ScalarI64 if expr_uses_ident_as_vector(&f.body, &p.name) => {
                        ty = IrType::VecI64;
                    }
                    _ => {}
                }
            }

            if ty == IrType::Unknown {
                self.emit_err(
                    DiagnosticCode::E003,
                    p.span,
                    format!(
                        "unresolved type for parameter `{}` of function `{}`",
                        p.name, f.r_name
                    ),
                    Some(format!(
                        "run `so-r2 trace` with an example script calling `{}` or pass `--override {}=<type>`",
                        f.r_name, p.name
                    )),
                );
                ty = IrType::ScalarF64;
            }

            resolved.push(IrParam {
                r_name: p.name.clone(),
                rust_name: to_rust_ident(&p.name),
                ty,
                span: p.span,
            });
        }

        resolved
    }

    fn lower_top_fn(
        &mut self,
        f: &TopLevelFnAst,
        s3_method: Option<IrS3Method>,
    ) -> Option<IrFunction> {
        let params = self
            .fn_sigs
            .get(&f.r_name)
            .map(|(p, _)| p.clone())
            .unwrap_or_default();
        let mut scope = FnScope::new(f.r_name.clone());
        for p in &params {
            scope
                .vars
                .insert(p.r_name.clone(), (p.rust_name.clone(), p.ty.clone()));
        }

        let (mut stmts, ret_expr) = self.lower_body(&f.body, &mut scope)?;
        mark_mutated_lets(&mut stmts, &scope.mutated);

        let return_ty = if let Some(re) = &ret_expr {
            re.ty.clone()
        } else if let Some(early_ty) = find_return_stmt_type(&stmts) {
            early_ty
        } else {
            IrType::Unit
        };

        if let Some((_, sig_ret)) = self.fn_sigs.get_mut(&f.r_name) {
            *sig_ret = return_ty.clone();
        }

        let uses_rng = stmts_use_rng(&stmts) || ret_expr.as_ref().is_some_and(expr_uses_rng);

        Some(IrFunction {
            r_name: f.r_name.clone(),
            rust_name: f.rust_name.clone(),
            doc_comments: f.doc_comments.clone(),
            params,
            return_ty,
            body: stmts,
            return_expr: ret_expr,
            s3_method,
            uses_rng,
            span: f.span,
        })
    }

    fn lower_body(
        &mut self,
        body: &RExpr,
        scope: &mut FnScope,
    ) -> Option<(Vec<IrStmt>, Option<IrExpr>)> {
        match body {
            RExpr::Block(raw_stmts, _) => {
                let mut ir_stmts = Vec::new();
                let mut final_expr = None;
                let n = raw_stmts.len();
                for (idx, stmt) in raw_stmts.iter().enumerate() {
                    let is_last = idx + 1 == n;
                    if is_last && is_implicit_return_candidate(&stmt.expr) {
                        if let Some(e) = self.lower_expr(&stmt.expr, scope) {
                            final_expr = Some(e);
                        }
                    } else {
                        self.lower_stmt(&stmt.expr, scope, &mut ir_stmts);
                    }
                }
                Some((ir_stmts, final_expr))
            }
            other => {
                if is_implicit_return_candidate(other) {
                    let e = self.lower_expr(other, scope)?;
                    Some((Vec::new(), Some(e)))
                } else {
                    let mut stmts = Vec::new();
                    self.lower_stmt(other, scope, &mut stmts);
                    Some((stmts, None))
                }
            }
        }
    }

    fn lower_stmt(&mut self, expr: &RExpr, scope: &mut FnScope, out: &mut Vec<IrStmt>) {
        match expr {
            RExpr::Assign {
                target,
                value,
                is_super,
                span,
            } => {
                if *is_super {
                    self.emit_err(
                        DiagnosticCode::E001,
                        *span,
                        "super-assignment `<<-` mutates enclosing environments and is not supported",
                        Some("use local assignment `<-` and return updated values explicitly".to_owned()),
                    );
                    return;
                }
                match target.as_ref() {
                    RExpr::Ident(name, _) => {
                        // Local closure definition: `nll <- function(par) { ... }`
                        if let RExpr::Function {
                            params,
                            body,
                            span: fspan,
                        } = value.as_ref()
                        {
                            scope.local_fns.insert(
                                name.clone(),
                                LocalFnAst {
                                    params: params.clone(),
                                    body: body.as_ref().clone(),
                                    span: *fspan,
                                },
                            );
                            return;
                        }
                        let Some(val_ir) = self.lower_expr(value, scope) else {
                            return;
                        };
                        let rust_name = to_rust_ident(name);
                        if let Some((existing_rust, existing_ty)) = scope.vars.get(name).cloned() {
                            if existing_ty == val_ir.ty {
                                scope.mutated.insert(existing_rust.clone());
                                out.push(IrStmt::Assign {
                                    name: existing_rust,
                                    value: val_ir,
                                });
                            } else {
                                // Shadow with new type cleanly in Rust.
                                scope
                                    .vars
                                    .insert(name.clone(), (rust_name.clone(), val_ir.ty.clone()));
                                out.push(IrStmt::Let {
                                    name: rust_name,
                                    mutable: false,
                                    ty: val_ir.ty.clone(),
                                    value: val_ir,
                                });
                            }
                        } else {
                            scope
                                .vars
                                .insert(name.clone(), (rust_name.clone(), val_ir.ty.clone()));
                            out.push(IrStmt::Let {
                                name: rust_name,
                                mutable: false,
                                ty: val_ir.ty.clone(),
                                value: val_ir,
                            });
                        }
                    }
                    RExpr::Index {
                        target: arr_expr,
                        indices,
                        ..
                    } => {
                        let RExpr::Ident(arr_name, _) = arr_expr.as_ref() else {
                            self.emit_err(
                                DiagnosticCode::E005,
                                *span,
                                "indexed assignment target must be a local vector or matrix variable",
                                None,
                            );
                            return;
                        };
                        let Some((rust_arr, arr_ty)) = scope.lookup_var(arr_name) else {
                            self.emit_err(
                                DiagnosticCode::E003,
                                arr_expr.span(),
                                format!("indexed assignment to undeclared variable `{arr_name}`"),
                                None,
                            );
                            return;
                        };
                        let Some(val_ir) = self.lower_expr(value, scope) else {
                            return;
                        };
                        scope.mutated.insert(rust_arr.clone());
                        match (arr_ty, indices.as_slice()) {
                            (
                                IrType::VecF64 | IrType::VecI64 | IrType::VecBool,
                                [RIndexArg::Expr(idx_e)],
                            ) => {
                                if let Some(idx_ir) = self.lower_expr(idx_e, scope) {
                                    out.push(IrStmt::AssignVecElem1To0 {
                                        target: rust_arr,
                                        index: idx_ir,
                                        value: val_ir,
                                    });
                                }
                            }
                            (IrType::MatF64, [RIndexArg::Expr(r_e), RIndexArg::Expr(c_e)]) => {
                                if let (Some(r_ir), Some(c_ir)) =
                                    (self.lower_expr(r_e, scope), self.lower_expr(c_e, scope))
                                {
                                    out.push(IrStmt::AssignMatElem1To0 {
                                        target: rust_arr,
                                        row: r_ir,
                                        col: c_ir,
                                        value: val_ir,
                                    });
                                }
                            }
                            (IrType::MatF64, [RIndexArg::Empty(_), RIndexArg::Expr(c_e)]) => {
                                if let Some(c_ir) = self.lower_expr(c_e, scope) {
                                    out.push(IrStmt::AssignMatCol1To0 {
                                        target: rust_arr,
                                        col: c_ir,
                                        value: val_ir,
                                    });
                                }
                            }
                            (IrType::MatF64, [RIndexArg::Expr(r_e), RIndexArg::Empty(_)]) => {
                                if let Some(r_ir) = self.lower_expr(r_e, scope) {
                                    out.push(IrStmt::AssignMatRow1To0 {
                                        target: rust_arr,
                                        row: r_ir,
                                        value: val_ir,
                                    });
                                }
                            }
                            _ => {
                                self.emit_err(
                                    DiagnosticCode::E005,
                                    *span,
                                    "unsupported indexed assignment shape",
                                    Some(
                                        "assign to scalar elements `x[i] <- v` or `X[i, j] <- v`"
                                            .to_owned(),
                                    ),
                                );
                            }
                        }
                    }
                    RExpr::Call {
                        callee: call_callee,
                        args: call_args,
                        ..
                    } if extract_builtin_name(call_callee).as_deref() == Some("class") => {
                        if let (Some(RExpr::Ident(var_name, _)), RExpr::Str(cls_name, _)) = (
                            positional_arg(call_args, 0).map(unwrap_group),
                            unwrap_group(value),
                        ) && let Some((_, IrType::Struct(sname))) = scope.vars.get(var_name)
                        {
                            if let Some(st) = self.structs.get_mut(sname) {
                                st.s3_class = Some(cls_name.clone());
                            }
                            self.class_to_struct.insert(cls_name.clone(), sname.clone());
                        }
                    }
                    _ => {
                        self.emit_err(
                            DiagnosticCode::E005,
                            *span,
                            "unsupported assignment target",
                            None,
                        );
                    }
                }
            }
            RExpr::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let Some(cond_ir) = self.lower_expr(cond, scope) else {
                    return;
                };
                let saved_then = scope.vars.clone();
                let mut then_stmts = Vec::new();
                self.lower_stmt_or_block(then_branch, scope, &mut then_stmts);
                scope.vars = saved_then;
                let mut else_stmts = Vec::new();
                if let Some(eb) = else_branch {
                    let saved_else = scope.vars.clone();
                    self.lower_stmt_or_block(eb, scope, &mut else_stmts);
                    scope.vars = saved_else;
                }
                out.push(IrStmt::If {
                    cond: cond_ir,
                    then_body: then_stmts,
                    else_body: else_stmts,
                });
            }
            RExpr::For {
                var,
                iter,
                body,
                span,
            } => {
                let Some((start_ir, end_ir, descending)) = self.lower_for_range(iter, scope, *span)
                else {
                    return;
                };
                let rust_var = to_rust_ident(var);
                let saved_vars = scope.vars.clone();
                scope
                    .vars
                    .insert(var.clone(), (rust_var.clone(), IrType::ScalarI64));
                let mut body_stmts = Vec::new();
                self.lower_stmt_or_block(body, scope, &mut body_stmts);
                scope.vars = saved_vars;
                out.push(IrStmt::ForRange {
                    var: rust_var,
                    start: start_ir,
                    end: end_ir,
                    descending,
                    body: body_stmts,
                });
            }
            RExpr::While { cond, body, .. } => {
                let Some(cond_ir) = self.lower_expr(cond, scope) else {
                    return;
                };
                let saved_vars = scope.vars.clone();
                let mut body_stmts = Vec::new();
                self.lower_stmt_or_block(body, scope, &mut body_stmts);
                scope.vars = saved_vars;
                out.push(IrStmt::While {
                    cond: cond_ir,
                    body: body_stmts,
                });
            }
            RExpr::Return { value, .. } => {
                let val_ir = value.as_deref().and_then(|e| self.lower_expr(e, scope));
                out.push(IrStmt::Return(val_ir));
            }
            RExpr::Break(_) => out.push(IrStmt::Break),
            RExpr::Next(_) => out.push(IrStmt::Continue),
            RExpr::Block(stmts, _) => {
                for s in stmts {
                    self.lower_stmt(&s.expr, scope, out);
                }
            }
            other => {
                if let Some(e) = self.lower_expr(other, scope) {
                    out.push(IrStmt::Expr(e));
                }
            }
        }
    }

    fn lower_stmt_or_block(&mut self, expr: &RExpr, scope: &mut FnScope, out: &mut Vec<IrStmt>) {
        match expr {
            RExpr::Block(stmts, _) => {
                for s in stmts {
                    self.lower_stmt(&s.expr, scope, out);
                }
            }
            other => self.lower_stmt(other, scope, out),
        }
    }

    fn lower_for_range(
        &mut self,
        iter: &RExpr,
        scope: &mut FnScope,
        span: Span,
    ) -> Option<(IrExpr, IrExpr, bool)> {
        match unwrap_group(iter) {
            RExpr::Binary {
                op: RBinOp::Seq,
                lhs,
                rhs,
                span: seq_span,
            } => {
                let start = self.lower_expr(lhs, scope)?;
                let end = self.lower_expr(rhs, scope)?;
                let start_is_one = matches!(start.kind, IrExprKind::Int(1))
                    || matches!(start.kind, IrExprKind::Float(v) if (v - 1.0).abs() == 0.0);
                let end_is_one = matches!(end.kind, IrExprKind::Int(1))
                    || matches!(end.kind, IrExprKind::Float(v) if (v - 1.0).abs() == 0.0);
                let start_const = eval_const_f64(lhs);
                let end_const = eval_const_f64(rhs);

                // Descending constant range `5:1` or dynamic countdown `n:1`
                if let (Some(sv), Some(ev)) = (start_const, end_const)
                    && sv > ev
                {
                    return Some((end, start, true));
                }
                if !start_is_one && start_const.is_none() && end_is_one {
                    return Some((end, start, true));
                }

                // Emit W002 when `1:n` has a dynamic upper bound (in R, `1:0` produces `c(1, 0)`!).
                let end_is_dynamic = !matches!(end.kind, IrExprKind::Int(_) | IrExprKind::Float(_));
                if start_is_one && end_is_dynamic {
                    self.emit_warn(
                        DiagnosticCode::W002,
                        *seq_span,
                        "range `1:n` iterates backwards (1, 0) in R if `n == 0`; lowered as empty-safe `1..=n`",
                        Some("prefer `seq_len(n)` in R for explicit empty-safe iteration".to_owned()),
                    );
                }
                Some((start, end, false))
            }
            RExpr::Call { callee, args, .. } => {
                let name = extract_builtin_name(callee);
                match name.as_deref() {
                    Some("seq_len") => {
                        let n_ast = positional_arg(args, 0)?;
                        let end = self.lower_expr(n_ast, scope)?;
                        let start = IrExpr {
                            kind: IrExprKind::Int(1),
                            ty: IrType::ScalarI64,
                            span,
                        };
                        Some((start, end, false))
                    }
                    Some("seq_along") => {
                        let target_ast = positional_arg(args, 0)?;
                        let target = self.lower_expr(target_ast, scope)?;
                        let end = IrExpr {
                            kind: IrExprKind::LinAlg(LinAlgOp::Length(Box::new(target))),
                            ty: IrType::ScalarI64,
                            span,
                        };
                        let start = IrExpr {
                            kind: IrExprKind::Int(1),
                            ty: IrType::ScalarI64,
                            span,
                        };
                        Some((start, end, false))
                    }
                    Some("rev") => {
                        let inner = positional_arg(args, 0)?;
                        let (s, e, desc) = self.lower_for_range(inner, scope, span)?;
                        Some((s, e, !desc))
                    }
                    _ => {
                        self.emit_err(
                            DiagnosticCode::E005,
                            iter.span(),
                            "unsupported `for` loop iterable",
                            Some(
                                "use `seq_len(n)`, `seq_along(x)`, `rev(...)`, or `a:b`".to_owned(),
                            ),
                        );
                        None
                    }
                }
            }
            _ => {
                self.emit_err(
                    DiagnosticCode::E005,
                    iter.span(),
                    "unsupported `for` loop iterable",
                    Some("use `seq_len(n)`, `seq_along(x)`, `rev(...)`, or `a:b`".to_owned()),
                );
                None
            }
        }
    }

    fn lower_expr(&mut self, expr: &RExpr, scope: &mut FnScope) -> Option<IrExpr> {
        match expr {
            RExpr::Float(v, span) => Some(IrExpr {
                kind: IrExprKind::Float(*v),
                ty: IrType::ScalarF64,
                span: *span,
            }),
            RExpr::Int(v, span) => Some(IrExpr {
                kind: IrExprKind::Int(*v),
                ty: IrType::ScalarI64,
                span: *span,
            }),
            RExpr::Bool(b, span) => Some(IrExpr {
                kind: IrExprKind::Bool(*b),
                ty: IrType::ScalarBool,
                span: *span,
            }),
            RExpr::Str(s, span) => Some(IrExpr {
                kind: IrExprKind::Str(s.clone()),
                ty: IrType::ScalarStr,
                span: *span,
            }),
            RExpr::Null(span) => Some(IrExpr {
                kind: IrExprKind::Float(f64::NAN),
                ty: IrType::Unit,
                span: *span,
            }),
            RExpr::Na(span) => Some(IrExpr {
                kind: IrExprKind::Float(f64::NAN),
                ty: IrType::ScalarF64,
                span: *span,
            }),
            RExpr::Group(inner, _) => self.lower_expr(inner, scope),
            RExpr::Ident(name, span) => {
                if let Some((rust_name, ty)) = scope.lookup_var(name) {
                    return Some(IrExpr {
                        kind: IrExprKind::Var(rust_name),
                        ty,
                        span: *span,
                    });
                }
                match name.as_str() {
                    "pi" => Some(IrExpr {
                        kind: IrExprKind::Float(std::f64::consts::PI),
                        ty: IrType::ScalarF64,
                        span: *span,
                    }),
                    "T" => Some(IrExpr {
                        kind: IrExprKind::Bool(true),
                        ty: IrType::ScalarBool,
                        span: *span,
                    }),
                    "F" => Some(IrExpr {
                        kind: IrExprKind::Bool(false),
                        ty: IrType::ScalarBool,
                        span: *span,
                    }),
                    other => {
                        self.emit_err(
                            DiagnosticCode::E003,
                            *span,
                            format!("undeclared identifier `{other}`"),
                            Some(format!(
                                "define `{other}` locally or pass it as a function parameter"
                            )),
                        );
                        None
                    }
                }
            }
            RExpr::Namespace {
                package,
                name,
                span,
                ..
            } => {
                if package != "base" && package != "stats" {
                    self.emit_err(
                        DiagnosticCode::E002,
                        *span,
                        format!(
                            "external CRAN package symbol `{package}::{name}` cannot be compiled automatically"
                        ),
                        Some(
                            "replace external package calls with pure base-R math or native StatOxide crates (`so-linalg`, `so-dist`, `so-optim`, `so-reg`)"
                                .to_owned(),
                        ),
                    );
                } else {
                    self.emit_err(
                        DiagnosticCode::E005,
                        *span,
                        format!("namespace symbol `{package}::{name}` used as a standalone value"),
                        None,
                    );
                }
                None
            }
            RExpr::Unary {
                op,
                expr: inner,
                span,
            } => self.lower_unary(*op, inner, *span, scope),
            RExpr::Binary { op, lhs, rhs, span } => self.lower_binary(op, lhs, rhs, *span, scope),
            RExpr::Call { callee, args, span } => self.lower_call(callee, args, *span, scope),
            RExpr::Index {
                target,
                indices,
                span,
                ..
            } => self.lower_index(target, indices, *span, scope),
            RExpr::Field {
                target,
                field,
                span,
            } => self.lower_field(target, field, *span, scope),
            RExpr::If {
                cond,
                then_branch,
                else_branch,
                span,
            } => {
                let cond_ir = self.lower_expr(cond, scope)?;
                let then_ir = self.lower_expr(then_branch, scope)?;
                let Some(eb) = else_branch else {
                    self.emit_err(
                        DiagnosticCode::E005,
                        *span,
                        "`if` used as a value expression requires an `else` branch",
                        Some("provide an explicit `else` branch".to_owned()),
                    );
                    return None;
                };
                let else_ir = self.lower_expr(eb, scope)?;
                let ty = then_ir.ty.unify(&else_ir.ty);
                Some(IrExpr {
                    kind: IrExprKind::IfExpr {
                        cond: Box::new(cond_ir),
                        then_expr: Box::new(then_ir),
                        else_expr: Box::new(else_ir),
                    },
                    ty,
                    span: *span,
                })
            }
            RExpr::Block(stmts, span) => {
                if let [only] = stmts.as_slice() {
                    self.lower_expr(&only.expr, scope)
                } else {
                    self.emit_err(
                        DiagnosticCode::E005,
                        *span,
                        "multi-statement block cannot be embedded inside a scalar expression",
                        Some(
                            "bind intermediate statements to local variables before the expression"
                                .to_owned(),
                        ),
                    );
                    None
                }
            }
            RExpr::Assign { is_super, span, .. } => {
                if *is_super {
                    self.emit_err(
                        DiagnosticCode::E001,
                        *span,
                        "super-assignment `<<-` is not supported",
                        Some("use local `<-` assignment and return values explicitly".to_owned()),
                    );
                } else {
                    self.emit_err(
                        DiagnosticCode::E005,
                        *span,
                        "nested assignment inside expression is not supported",
                        Some("hoist assignment to its own statement".to_owned()),
                    );
                }
                None
            }
            other => {
                self.emit_err(
                    DiagnosticCode::E005,
                    other.span(),
                    "unsupported R expression in value position",
                    None,
                );
                None
            }
        }
    }

    fn lower_unary(
        &mut self,
        op: RUnaryOp,
        inner: &RExpr,
        span: Span,
        scope: &mut FnScope,
    ) -> Option<IrExpr> {
        let arg = self.lower_expr(inner, scope)?;
        match op {
            RUnaryOp::Pos => Some(arg),
            RUnaryOp::Neg => {
                let ty = arg.ty.clone();
                Some(IrExpr {
                    kind: IrExprKind::Neg(Box::new(arg)),
                    ty,
                    span,
                })
            }
            RUnaryOp::Not => {
                let ty = match arg.ty {
                    IrType::VecBool => IrType::VecBool,
                    _ => IrType::ScalarBool,
                };
                Some(IrExpr {
                    kind: IrExprKind::Not(Box::new(arg)),
                    ty,
                    span,
                })
            }
            RUnaryOp::Formula => {
                self.emit_err(
                    DiagnosticCode::E005,
                    span,
                    "inline formula literals inside expressions are not supported in scalar IR",
                    Some(
                        "compile design matrices via `so-formula` at the estimator boundary"
                            .to_owned(),
                    ),
                );
                None
            }
        }
    }

    fn lower_binary(
        &mut self,
        op: &RBinOp,
        lhs: &RExpr,
        rhs: &RExpr,
        span: Span,
        scope: &mut FnScope,
    ) -> Option<IrExpr> {
        // Pattern match `t(X) %*% X`, `t(X) %*% y`, `t(X) %*% Y` directly to `crossprod`!
        if matches!(op, RBinOp::MatMul) {
            if let RExpr::Call { callee, args, .. } = unwrap_group(lhs)
                && extract_builtin_name(callee).as_deref() == Some("t")
                && args.len() == 1
                && let Some(inner_lhs) = positional_arg(args, 0)
            {
                let x_ir = self.lower_expr(inner_lhs, scope)?;
                let r_ir = self.lower_expr(rhs, scope)?;
                if x_ir.ty == IrType::MatF64 {
                    if let (IrExprKind::Var(a), IrExprKind::Var(b)) = (&x_ir.kind, &r_ir.kind)
                        && a == b
                    {
                        return Some(IrExpr {
                            kind: IrExprKind::LinAlg(LinAlgOp::CrossprodSelf(Box::new(x_ir))),
                            ty: IrType::MatF64,
                            span,
                        });
                    }
                    if r_ir.ty == IrType::VecF64 {
                        return Some(IrExpr {
                            kind: IrExprKind::LinAlg(LinAlgOp::CrossprodMatVec(
                                Box::new(x_ir),
                                Box::new(r_ir),
                            )),
                            ty: IrType::VecF64,
                            span,
                        });
                    }
                    if r_ir.ty == IrType::MatF64 {
                        return Some(IrExpr {
                            kind: IrExprKind::LinAlg(LinAlgOp::CrossprodMatMat(
                                Box::new(x_ir),
                                Box::new(r_ir),
                            )),
                            ty: IrType::MatF64,
                            span,
                        });
                    }
                }
            }

            let l_ir = self.lower_expr(lhs, scope)?;
            let r_ir = self.lower_expr(rhs, scope)?;
            return match (&l_ir.ty, &r_ir.ty) {
                (IrType::MatF64, IrType::MatF64) => Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::MatMul(Box::new(l_ir), Box::new(r_ir))),
                    ty: IrType::MatF64,
                    span,
                }),
                (IrType::MatF64, IrType::VecF64) => Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::MatVecMul(Box::new(l_ir), Box::new(r_ir))),
                    ty: IrType::VecF64,
                    span,
                }),
                (IrType::VecF64, IrType::VecF64) => Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::Dot(Box::new(l_ir), Box::new(r_ir))),
                    ty: IrType::ScalarF64,
                    span,
                }),
                _ => {
                    self.emit_err(
                        DiagnosticCode::E003,
                        span,
                        format!(
                            "incompatible operand types `{:?}` and `{:?}` for `%*%`",
                            l_ir.ty, r_ir.ty
                        ),
                        None,
                    );
                    None
                }
            };
        }

        if let RBinOp::CustomInfix(sym) = op {
            self.emit_err(
                DiagnosticCode::E005,
                span,
                format!("unsupported custom infix operator `{sym}`"),
                None,
            );
            return None;
        }
        if matches!(op, RBinOp::Formula) {
            self.emit_err(
                DiagnosticCode::E005,
                span,
                "formula operator `~` is not supported inside scalar numerical kernels",
                Some(
                    "expand model matrices with `so-formula` before passing `X` and `y`".to_owned(),
                ),
            );
            return None;
        }
        if matches!(op, RBinOp::Seq) {
            let s_ir = self.lower_expr(lhs, scope)?;
            let e_ir = self.lower_expr(rhs, scope)?;
            return Some(IrExpr {
                kind: IrExprKind::SeqRange {
                    start: Box::new(s_ir),
                    end: Box::new(e_ir),
                },
                ty: IrType::VecI64,
                span,
            });
        }

        let l_ir = self.lower_expr(lhs, scope)?;
        let r_ir = self.lower_expr(rhs, scope)?;

        let ir_op = match op {
            RBinOp::Add => IrBinOp::Add,
            RBinOp::Sub => IrBinOp::Sub,
            RBinOp::Mul => IrBinOp::Mul,
            RBinOp::Div => IrBinOp::Div,
            RBinOp::Pow => IrBinOp::Pow,
            RBinOp::Mod | RBinOp::IntDiv => IrBinOp::Mod,
            RBinOp::Eq => IrBinOp::Eq,
            RBinOp::Ne => IrBinOp::Ne,
            RBinOp::Lt => IrBinOp::Lt,
            RBinOp::Le => IrBinOp::Le,
            RBinOp::Gt => IrBinOp::Gt,
            RBinOp::Ge => IrBinOp::Ge,
            RBinOp::BitAnd | RBinOp::LogAnd => IrBinOp::And,
            RBinOp::BitOr | RBinOp::LogOr => IrBinOp::Or,
            RBinOp::MatMul | RBinOp::Seq | RBinOp::Formula | RBinOp::CustomInfix(_) => {
                return None;
            }
        };

        let is_cmp = matches!(
            ir_op,
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
        );
        let is_logic = matches!(ir_op, IrBinOp::And | IrBinOp::Or);

        let result_ty = if is_cmp || is_logic {
            if matches!(l_ir.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool)
                || matches!(r_ir.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool)
            {
                IrType::VecBool
            } else {
                IrType::ScalarBool
            }
        } else {
            match (&l_ir.ty, &r_ir.ty) {
                (IrType::MatF64, IrType::MatF64)
                | (
                    IrType::MatF64,
                    IrType::ScalarF64 | IrType::ScalarI64 | IrType::VecF64 | IrType::VecI64,
                )
                | (
                    IrType::ScalarF64 | IrType::ScalarI64 | IrType::VecF64 | IrType::VecI64,
                    IrType::MatF64,
                ) => IrType::MatF64,
                (
                    IrType::VecF64 | IrType::VecI64 | IrType::VecBool,
                    IrType::VecF64
                    | IrType::VecI64
                    | IrType::VecBool
                    | IrType::ScalarF64
                    | IrType::ScalarI64
                    | IrType::ScalarBool,
                )
                | (
                    IrType::ScalarF64 | IrType::ScalarI64 | IrType::ScalarBool,
                    IrType::VecF64 | IrType::VecI64 | IrType::VecBool,
                ) => IrType::VecF64,
                (IrType::ScalarI64, IrType::ScalarI64)
                    if matches!(ir_op, IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul) =>
                {
                    IrType::ScalarI64
                }
                (
                    IrType::ScalarF64 | IrType::ScalarI64 | IrType::ScalarBool,
                    IrType::ScalarF64 | IrType::ScalarI64 | IrType::ScalarBool,
                ) => IrType::ScalarF64,
                _ => {
                    self.emit_err(
                        DiagnosticCode::E003,
                        span,
                        format!(
                            "incompatible operand types `{:?}` and `{:?}` for binary operator `{ir_op:?}`",
                            l_ir.ty, r_ir.ty
                        ),
                        None,
                    );
                    return None;
                }
            }
        };

        Some(IrExpr {
            kind: IrExprKind::Binary {
                op: ir_op,
                lhs: Box::new(l_ir),
                rhs: Box::new(r_ir),
            },
            ty: result_ty,
            span,
        })
    }

    fn lower_index(
        &mut self,
        target: &RExpr,
        indices: &[RIndexArg],
        span: Span,
        scope: &mut FnScope,
    ) -> Option<IrExpr> {
        let t_ir = self.lower_expr(target, scope)?;
        // Strip optional trailing `drop = FALSE` / `drop = TRUE` named argument in R indexing.
        let eff_indices: &[RIndexArg] = if let Some(RIndexArg::Expr(RExpr::Assign {
            target: drop_lhs,
            ..
        })) = indices.last()
            && matches!(drop_lhs.as_ref(), RExpr::Ident(n, _) if n == "drop")
        {
            &indices[..indices.len() - 1]
        } else {
            indices
        };

        match (&t_ir.ty, eff_indices) {
            (IrType::VecF64 | IrType::VecI64 | IrType::VecBool, [RIndexArg::Expr(idx)]) => {
                let idx_ir = self.lower_expr(idx, scope)?;
                let target_ty = t_ir.ty.clone();
                if idx_ir.ty == IrType::VecI64 {
                    return Some(IrExpr {
                        kind: IrExprKind::IndexVecByIdx1To0 {
                            target: Box::new(t_ir),
                            indices: Box::new(idx_ir),
                        },
                        ty: target_ty,
                        span,
                    });
                }
                if idx_ir.ty == IrType::VecBool {
                    return Some(IrExpr {
                        kind: IrExprKind::IndexVecByMask {
                            target: Box::new(t_ir),
                            mask: Box::new(idx_ir),
                        },
                        ty: target_ty,
                        span,
                    });
                }
                let elem_ty = match target_ty {
                    IrType::VecF64 => IrType::ScalarF64,
                    IrType::VecI64 => IrType::ScalarI64,
                    _ => IrType::ScalarBool,
                };
                Some(IrExpr {
                    kind: IrExprKind::IndexVec1To0 {
                        target: Box::new(t_ir),
                        index: Box::new(idx_ir),
                    },
                    ty: elem_ty,
                    span,
                })
            }
            (IrType::MatF64, [RIndexArg::Expr(r), RIndexArg::Expr(c)]) => {
                let r_ir = self.lower_expr(r, scope)?;
                let c_ir = self.lower_expr(c, scope)?;
                Some(IrExpr {
                    kind: IrExprKind::IndexMatElem1To0 {
                        target: Box::new(t_ir),
                        row: Box::new(r_ir),
                        col: Box::new(c_ir),
                    },
                    ty: IrType::ScalarF64,
                    span,
                })
            }
            (IrType::MatF64, [RIndexArg::Empty(_), RIndexArg::Expr(c)]) => {
                let c_ir = self.lower_expr(c, scope)?;
                if c_ir.ty == IrType::VecI64 {
                    return Some(IrExpr {
                        kind: IrExprKind::IndexMatCols1To0 {
                            target: Box::new(t_ir),
                            cols: Box::new(c_ir),
                        },
                        ty: IrType::MatF64,
                        span,
                    });
                }
                Some(IrExpr {
                    kind: IrExprKind::IndexMatCol1To0 {
                        target: Box::new(t_ir),
                        col: Box::new(c_ir),
                    },
                    ty: IrType::VecF64,
                    span,
                })
            }
            (IrType::MatF64, [RIndexArg::Expr(r), RIndexArg::Empty(_)]) => {
                let r_ir = self.lower_expr(r, scope)?;
                if r_ir.ty == IrType::VecI64 {
                    return Some(IrExpr {
                        kind: IrExprKind::IndexMatRows1To0 {
                            target: Box::new(t_ir),
                            rows: Box::new(r_ir),
                        },
                        ty: IrType::MatF64,
                        span,
                    });
                }
                if r_ir.ty == IrType::VecBool {
                    return Some(IrExpr {
                        kind: IrExprKind::IndexMatRowsByMask {
                            target: Box::new(t_ir),
                            mask: Box::new(r_ir),
                        },
                        ty: IrType::MatF64,
                        span,
                    });
                }
                Some(IrExpr {
                    kind: IrExprKind::IndexMatRow1To0 {
                        target: Box::new(t_ir),
                        row: Box::new(r_ir),
                    },
                    ty: IrType::VecF64,
                    span,
                })
            }
            _ => {
                self.emit_err(
                    DiagnosticCode::E005,
                    span,
                    format!("unsupported indexing pattern on type `{:?}`", t_ir.ty),
                    Some(
                        "use `x[i]`, `x[a:b]`, `x[mask]`, `X[i, j]`, `X[, j]`, or `X[i, ]`"
                            .to_owned(),
                    ),
                );
                None
            }
        }
    }

    fn lower_field(
        &mut self,
        target: &RExpr,
        field: &str,
        span: Span,
        scope: &mut FnScope,
    ) -> Option<IrExpr> {
        let t_ir = self.lower_expr(target, scope)?;
        let field_ty = match (&t_ir.ty, field) {
            (IrType::OptimResult, "par" | "estimate") => IrType::VecF64,
            (IrType::OptimResult, "value" | "objective" | "minimum" | "barrier.value") => {
                IrType::ScalarF64
            }
            (IrType::OptimResult, "convergence" | "code") => IrType::ScalarI64,
            (IrType::OptimResult, "hessian") => IrType::MatF64,
            (IrType::UnirootResult, "root" | "f.root") => IrType::ScalarF64,
            (IrType::Optimize1dResult, "minimum" | "maximum" | "objective") => IrType::ScalarF64,
            (IrType::SvdResult, "u" | "v") => IrType::MatF64,
            (IrType::SvdResult, "d") => IrType::VecF64,
            (IrType::EigenResult, "values") => IrType::VecF64,
            (IrType::EigenResult, "vectors") => IrType::MatF64,
            (IrType::LmFitResult, "coefficients" | "residuals" | "fitted.values") => IrType::VecF64,
            (IrType::LmFitResult, "rank") => IrType::ScalarI64,
            (IrType::LmFitResult, "df.residual") => IrType::ScalarF64,
            (
                IrType::GlmFitResult,
                "coefficients" | "residuals" | "fitted.values" | "linear.predictors",
            ) => IrType::VecF64,
            (IrType::GlmFitResult, "deviance" | "aic" | "df.residual") => IrType::ScalarF64,
            (IrType::GlmFitResult, "converged") => IrType::ScalarBool,
            (IrType::IntegrateResult, "value" | "abs.error") => IrType::ScalarF64,
            (IrType::Struct(sname), _) => {
                let norm = to_rust_ident(field);
                self.structs
                    .get(sname)
                    .and_then(|st| {
                        st.fields
                            .iter()
                            .find(|(rf, orig, _)| rf == &norm || orig == field)
                            .map(|(_, _, ty)| ty.clone())
                    })
                    .unwrap_or(IrType::Unknown)
            }
            _ => IrType::Unknown,
        };
        if field_ty == IrType::Unknown {
            self.emit_err(
                DiagnosticCode::E005,
                span,
                format!("unknown field `${field}` on type `{:?}`", t_ir.ty),
                None,
            );
            return None;
        }
        Some(IrExpr {
            kind: IrExprKind::FieldAccess {
                target: Box::new(t_ir),
                field: field.to_owned(),
            },
            ty: field_ty,
            span,
        })
    }

    fn lower_call(
        &mut self,
        callee: &RExpr,
        args: &[RArg],
        span: Span,
        scope: &mut FnScope,
    ) -> Option<IrExpr> {
        // Handle `pkg::fn(...)` calls cleanly.
        let fn_name = match callee {
            RExpr::Namespace {
                package,
                name,
                span: ns_span,
                ..
            } => {
                if package != "base" && package != "stats" {
                    self.emit_err(
                        DiagnosticCode::E002,
                        *ns_span,
                        format!(
                            "external CRAN package call `{package}::{name}(...)` is not supported"
                        ),
                        Some(
                            "replace external package calls with pure base-R math or StatOxide kernel/domain APIs"
                                .to_owned(),
                        ),
                    );
                    return None;
                }
                name.clone()
            }
            RExpr::Ident(name, _) => name.clone(),
            _ => {
                self.emit_err(
                    DiagnosticCode::E005,
                    callee.span(),
                    "dynamic higher-order function call target is not supported",
                    None,
                );
                return None;
            }
        };

        // Check forbidden dynamic metaprogramming (`E001`) and C/Fortran FFI (`E002`).
        if DYNAMIC_FORBIDDEN_FNS.contains(&fn_name.as_str()) {
            self.emit_err(
                DiagnosticCode::E001,
                span,
                format!("dynamic R construct `{fn_name}(...)` cannot be statically compiled"),
                Some("rewrite using explicit numerical expressions without runtime code evaluation or environment mutation".to_owned()),
            );
            return None;
        }
        if FFI_FORBIDDEN_FNS.contains(&fn_name.as_str()) {
            self.emit_err(
                DiagnosticCode::E002,
                span,
                format!("native C/Fortran FFI call `{fn_name}(...)` is not supported"),
                Some("implement the kernel directly in pure R math or target StatOxide `so-linalg`/`so-special`".to_owned()),
            );
            return None;
        }

        // Handle `list(...)` struct synthesis and `structure(list(...), class = "...")` S3 tagging.
        if fn_name == "list" {
            return self.lower_list_struct(args, span, scope);
        }
        if fn_name == "structure" {
            return self.lower_structure(args, span, scope);
        }

        // Handle optimizers (`optim`, `nlminb`, `nlm`, `constrOptim`), 1D solvers, and quadrature.
        if fn_name == "optim" {
            return self.lower_optim(args, span, scope);
        }
        if fn_name == "nlminb" {
            return self.lower_nlminb(args, span, scope);
        }
        if fn_name == "nlm" {
            return self.lower_nlm(args, span, scope);
        }
        if fn_name == "constrOptim" {
            return self.lower_constr_optim(args, span, scope);
        }
        if fn_name == "uniroot" {
            return self.lower_uniroot(args, span, scope);
        }
        if fn_name == "optimize" || fn_name == "optimise" {
            return self.lower_optimize_1d(args, span, scope);
        }
        if fn_name == "integrate" {
            return self.lower_integrate(args, span, scope);
        }

        // Handle functionals (`apply`, `sapply`, `lapply`, `vapply`).
        if fn_name == "apply" {
            return self.lower_apply(args, span, scope);
        }
        if matches!(fn_name.as_str(), "sapply" | "lapply" | "vapply") {
            return self.lower_sapply(args, span, scope);
        }

        // Handle statistical/design/RNG primitives (`model.matrix`, `lm.fit`, `glm.fit`, `rnorm`, `runif`).
        if fn_name == "model.matrix" {
            return self.lower_model_matrix(args, span, scope);
        }
        if fn_name == "lm.fit" {
            return self.lower_lm_fit(args, span, scope);
        }
        if fn_name == "glm.fit" {
            return self.lower_glm_fit(args, span, scope);
        }
        if fn_name == "rnorm" {
            return self.lower_rnorm(args, span, scope);
        }
        if fn_name == "runif" {
            return self.lower_runif(args, span, scope);
        }

        // Handle probability distributions (`d`/`p`/`q` * norm/t/chisq/f/gamma/beta/exp/lnorm/weibull/unif/cauchy/pois/binom).
        if let Some(dist_ir) = self.try_lower_dist(&fn_name, args, span, scope) {
            return dist_ir;
        }

        // Handle linear algebra & shape builtins.
        if let Some(la_ir) = self.try_lower_linalg(&fn_name, args, span, scope) {
            return la_ir;
        }

        // Handle math, special functions, reductions, constructors, and casts.
        if let Some(math_ir) = self.try_lower_math_and_util(&fn_name, args, span, scope) {
            return math_ir;
        }

        // Handle user-defined top-level functions in the same module.
        if let Some((callee_params, callee_ret)) = self.fn_sigs.get(&fn_name).cloned() {
            let mut lowered_args = Vec::with_capacity(callee_params.len());
            for (idx, param) in callee_params.iter().enumerate() {
                if let Some(arg_expr) = find_arg(args, &param.r_name, idx) {
                    lowered_args.push(self.lower_expr(arg_expr, scope)?);
                } else {
                    self.emit_err(
                        DiagnosticCode::E003,
                        span,
                        format!("missing argument `{}` in call to `{fn_name}`", param.r_name),
                        None,
                    );
                    return None;
                }
            }
            return Some(IrExpr {
                kind: IrExprKind::UserCall {
                    func_name: to_rust_ident(&fn_name),
                    args: lowered_args,
                },
                ty: callee_ret,
                span,
            });
        }

        self.emit_err(
            DiagnosticCode::E005,
            span,
            format!("unsupported or unknown R function `{fn_name}(...)`"),
            Some(
                "define the helper in the same R file or use supported base-R / stats primitives"
                    .to_owned(),
            ),
        );
        None
    }

    fn lower_list_struct(
        &mut self,
        args: &[RArg],
        span: Span,
        scope: &mut FnScope,
    ) -> Option<IrExpr> {
        let mut fields_ir = Vec::with_capacity(args.len());
        let mut struct_fields = Vec::with_capacity(args.len());
        for (idx, arg) in args.iter().enumerate() {
            let (r_field, val_ast) = match arg {
                RArg::Named { name, value, .. } => (name.clone(), value),
                RArg::Positional(value) => (format!("item_{}", idx + 1), value),
            };
            let val_ir = self.lower_expr(val_ast, scope)?;
            let rust_field = to_rust_ident(&r_field);
            struct_fields.push((rust_field.clone(), r_field, val_ir.ty.clone()));
            fields_ir.push((rust_field, val_ir));
        }

        let struct_name = scope.result_struct_name.clone();
        let existing_s3 = self
            .structs
            .get(&struct_name)
            .and_then(|s| s.s3_class.clone());
        self.structs.insert(
            struct_name.clone(),
            IrStruct {
                name: struct_name.clone(),
                fields: struct_fields,
                s3_class: existing_s3,
            },
        );
        Some(IrExpr {
            kind: IrExprKind::StructInit {
                struct_name: struct_name.clone(),
                fields: fields_ir,
            },
            ty: IrType::Struct(struct_name),
            span,
        })
    }

    fn lower_structure(
        &mut self,
        args: &[RArg],
        _span: Span,
        scope: &mut FnScope,
    ) -> Option<IrExpr> {
        let inner_ast = find_arg(args, ".Data", 0)?;
        let inner_ir = self.lower_expr(inner_ast, scope)?;
        if let Some(cls_ast) = find_named_arg(args, "class")
            && let RExpr::Str(cls_name, _) = unwrap_group(cls_ast)
            && let IrType::Struct(ref sname) = inner_ir.ty
        {
            if let Some(st) = self.structs.get_mut(sname) {
                st.s3_class = Some(cls_name.clone());
            }
            self.class_to_struct.insert(cls_name.clone(), sname.clone());
        }
        Some(inner_ir)
    }

    fn resolve_closure_ast(
        &mut self,
        expr: &RExpr,
        scope: &FnScope,
    ) -> Option<(Vec<RParam>, RExpr, Span)> {
        match unwrap_group(expr) {
            RExpr::Function { params, body, span } => {
                Some((params.clone(), body.as_ref().clone(), *span))
            }
            RExpr::Ident(name, span) => {
                if let Some(local) = scope.local_fns.get(name) {
                    return Some((local.params.clone(), local.body.clone(), local.span));
                }
                if let Some(top) = self.top_fns.get(name) {
                    return Some((top.params.clone(), top.body.clone(), top.span));
                }
                self.emit_err(
                    DiagnosticCode::E005,
                    *span,
                    format!("cannot resolve closure function `{name}`"),
                    Some("define the objective function inline or as a local/top-level `function(...)`".to_owned()),
                );
                None
            }
            other => {
                self.emit_err(
                    DiagnosticCode::E005,
                    other.span(),
                    "expected a function definition or function name",
                    None,
                );
                None
            }
        }
    }

    fn lower_closure(
        &mut self,
        expr: &RExpr,
        param_ty: IrType,
        outer_scope: &FnScope,
    ) -> Option<IrClosure> {
        let (params, body_ast, span) = self.resolve_closure_ast(expr, outer_scope)?;
        let Some(first_param) = params.first() else {
            self.emit_err(
                DiagnosticCode::E005,
                span,
                "optimization objective closure must take at least one parameter",
                None,
            );
            return None;
        };

        let mut child_scope = FnScope::new(format!("{}_obj", outer_scope.fn_r_name));
        let mut merged_outer = outer_scope.outer_vars.clone().unwrap_or_default();
        for (k, v) in &outer_scope.vars {
            merged_outer.insert(k.clone(), v.clone());
        }
        child_scope.outer_vars = Some(merged_outer);
        child_scope.in_closure_captures = Some(IndexMap::new());
        let param_rust = to_rust_ident(&first_param.name);
        child_scope.vars.insert(
            first_param.name.clone(),
            (param_rust.clone(), param_ty.clone()),
        );

        let (mut stmts, ret_expr) = self.lower_body(&body_ast, &mut child_scope)?;
        mark_mutated_lets(&mut stmts, &child_scope.mutated);

        // Extract trailing `return(...)` if body ended with explicit `return(...)`.
        let final_expr = if let Some(re) = ret_expr {
            re
        } else if let Some(IrStmt::Return(Some(re))) = stmts.pop() {
            re
        } else {
            self.emit_err(
                DiagnosticCode::E005,
                span,
                "objective function must return a scalar numeric expression",
                None,
            );
            return None;
        };

        let captures: Vec<(String, IrType)> = child_scope
            .in_closure_captures
            .unwrap_or_default()
            .into_iter()
            .collect();

        Some(IrClosure {
            param_name: param_rust,
            param_ty,
            body: stmts,
            return_expr: Box::new(final_expr),
            captures,
            span,
        })
    }

    fn lower_optim(&mut self, args: &[RArg], span: Span, scope: &mut FnScope) -> Option<IrExpr> {
        let par_ast = find_arg(args, "par", 0)?;
        let fn_ast = find_arg(args, "fn", 1)?;

        let par_init = self.lower_expr(par_ast, scope)?;
        let objective = self.lower_closure(fn_ast, IrType::VecF64, scope)?;

        let gr_ast = find_arg(args, "gr", 2).filter(|e| !matches!(unwrap_group(e), RExpr::Null(_)));
        let grad_fn = match gr_ast {
            Some(g) => Some(self.lower_closure(g, IrType::VecF64, scope)?),
            None => None,
        };

        let method = match find_named_arg(args, "method").or_else(|| positional_arg(args, 3)) {
            Some(m) => match unwrap_group(m) {
                RExpr::Str(s, _) => match s.as_str() {
                    "BFGS" => OptimMethod::Bfgs,
                    "L-BFGS-B" => OptimMethod::LbfgsB,
                    "Nelder-Mead" => OptimMethod::NelderMead,
                    _ => OptimMethod::Bfgs,
                },
                _ => OptimMethod::Bfgs,
            },
            None => OptimMethod::NelderMead,
        };

        let lower = find_named_arg(args, "lower").and_then(|e| self.lower_expr(e, scope));
        let upper = find_named_arg(args, "upper").and_then(|e| self.lower_expr(e, scope));

        let compute_hessian = find_named_arg(args, "hessian")
            .is_some_and(|e| matches!(unwrap_group(e), RExpr::Bool(true, _)));

        let mut maximize = false;
        let mut max_iter = None;
        if let Some(ctrl) = find_named_arg(args, "control")
            && let RExpr::Call {
                callee,
                args: ctrl_args,
                ..
            } = unwrap_group(ctrl)
            && extract_builtin_name(callee).as_deref() == Some("list")
        {
            if let Some(fnscale) = find_named_arg(ctrl_args, "fnscale")
                && let Some(v) = eval_const_f64(fnscale)
                && v < 0.0
            {
                maximize = true;
            }
            if let Some(maxit) = find_named_arg(ctrl_args, "maxit") {
                max_iter = self.lower_expr(maxit, scope).map(Box::new);
            }
        }

        let initial_plan = if grad_fn.is_some() {
            AdLoweringPlan::UserGradient
        } else if method == OptimMethod::NelderMead {
            AdLoweringPlan::DerivativeFree
        } else {
            AdLoweringPlan::Pending
        };

        Some(IrExpr {
            kind: IrExprKind::Optim(Box::new(OptimOp {
                par_init: Box::new(par_init),
                objective,
                grad_fn,
                hessian_fn: None,
                method,
                lower: lower.map(Box::new),
                upper: upper.map(Box::new),
                linear_ui: None,
                linear_ci: None,
                maximize,
                max_iter,
                compute_hessian,
                ad_plan: initial_plan,
                span,
            })),
            ty: IrType::OptimResult,
            span,
        })
    }

    fn lower_nlminb(&mut self, args: &[RArg], span: Span, scope: &mut FnScope) -> Option<IrExpr> {
        let par_ast = find_arg(args, "start", 0)?;
        let fn_ast = find_arg(args, "objective", 1)?;

        let par_init = self.lower_expr(par_ast, scope)?;
        let objective = self.lower_closure(fn_ast, IrType::VecF64, scope)?;

        let gr_ast =
            find_arg(args, "gradient", 2).filter(|e| !matches!(unwrap_group(e), RExpr::Null(_)));
        let grad_fn = match gr_ast {
            Some(g) => Some(self.lower_closure(g, IrType::VecF64, scope)?),
            None => None,
        };

        let hess_ast =
            find_arg(args, "hessian", 3).filter(|e| !matches!(unwrap_group(e), RExpr::Null(_)));
        let hessian_fn = match hess_ast {
            Some(h) => Some(self.lower_closure(h, IrType::VecF64, scope)?),
            None => None,
        };

        let lower = find_named_arg(args, "lower").and_then(|e| self.lower_expr(e, scope));
        let upper = find_named_arg(args, "upper").and_then(|e| self.lower_expr(e, scope));
        let has_bounds = lower.is_some() || upper.is_some();

        let mut max_iter = None;
        if let Some(ctrl) = find_named_arg(args, "control")
            && let RExpr::Call {
                callee,
                args: ctrl_args,
                ..
            } = unwrap_group(ctrl)
            && extract_builtin_name(callee).as_deref() == Some("list")
            && let Some(itmax) =
                find_named_arg(ctrl_args, "iter.max").or_else(|| find_named_arg(ctrl_args, "maxit"))
        {
            max_iter = self.lower_expr(itmax, scope).map(Box::new);
        }

        let method = if has_bounds {
            OptimMethod::LbfgsB
        } else if hessian_fn.is_some() {
            OptimMethod::TrustRegionNcg
        } else {
            OptimMethod::LbfgsB
        };

        let initial_plan = if grad_fn.is_some() {
            AdLoweringPlan::UserGradient
        } else {
            AdLoweringPlan::Pending
        };

        Some(IrExpr {
            kind: IrExprKind::Optim(Box::new(OptimOp {
                par_init: Box::new(par_init),
                objective,
                grad_fn,
                hessian_fn,
                method,
                lower: lower.map(Box::new),
                upper: upper.map(Box::new),
                linear_ui: None,
                linear_ci: None,
                maximize: false,
                max_iter,
                compute_hessian: true,
                ad_plan: initial_plan,
                span,
            })),
            ty: IrType::OptimResult,
            span,
        })
    }

    fn lower_nlm(&mut self, args: &[RArg], span: Span, scope: &mut FnScope) -> Option<IrExpr> {
        // R signature: nlm(f, p, ..., hessian = FALSE, iterlim = 100)
        let fn_ast = find_arg(args, "f", 0)?;
        let par_ast = find_arg(args, "p", 1)?;

        let objective = self.lower_closure(fn_ast, IrType::VecF64, scope)?;
        let par_init = self.lower_expr(par_ast, scope)?;
        let compute_hessian = find_named_arg(args, "hessian")
            .is_some_and(|e| matches!(unwrap_group(e), RExpr::Bool(true, _)));
        let max_iter = find_named_arg(args, "iterlim")
            .and_then(|e| self.lower_expr(e, scope))
            .map(Box::new);

        Some(IrExpr {
            kind: IrExprKind::Optim(Box::new(OptimOp {
                par_init: Box::new(par_init),
                objective,
                grad_fn: None,
                hessian_fn: None,
                method: OptimMethod::Lbfgs,
                lower: None,
                upper: None,
                linear_ui: None,
                linear_ci: None,
                maximize: false,
                max_iter,
                compute_hessian,
                ad_plan: AdLoweringPlan::Pending,
                span,
            })),
            ty: IrType::OptimResult,
            span,
        })
    }

    fn lower_constr_optim(
        &mut self,
        args: &[RArg],
        span: Span,
        scope: &mut FnScope,
    ) -> Option<IrExpr> {
        // R signature: constrOptim(theta, f, grad, ui, ci, ...)
        let theta_ast = find_arg(args, "theta", 0)?;
        let f_ast = find_arg(args, "f", 1)?;
        let grad_ast =
            find_arg(args, "grad", 2).filter(|e| !matches!(unwrap_group(e), RExpr::Null(_)));
        let ui_ast = find_arg(args, "ui", 3)?;
        let ci_ast = find_arg(args, "ci", 4)?;

        let par_init = self.lower_expr(theta_ast, scope)?;
        let objective = self.lower_closure(f_ast, IrType::VecF64, scope)?;
        let grad_fn = match grad_ast {
            Some(g) => Some(self.lower_closure(g, IrType::VecF64, scope)?),
            None => None,
        };
        let ui_ir = self.lower_expr(ui_ast, scope)?;
        let ci_ir = self.lower_expr(ci_ast, scope)?;

        let initial_plan = if grad_fn.is_some() {
            AdLoweringPlan::UserGradient
        } else {
            AdLoweringPlan::Pending
        };

        Some(IrExpr {
            kind: IrExprKind::Optim(Box::new(OptimOp {
                par_init: Box::new(par_init),
                objective,
                grad_fn,
                hessian_fn: None,
                method: OptimMethod::ConstrOptimBarrier,
                lower: None,
                upper: None,
                linear_ui: Some(Box::new(ui_ir)),
                linear_ci: Some(Box::new(ci_ir)),
                maximize: false,
                max_iter: None,
                compute_hessian: false,
                ad_plan: initial_plan,
                span,
            })),
            ty: IrType::OptimResult,
            span,
        })
    }

    fn lower_integrate(
        &mut self,
        args: &[RArg],
        span: Span,
        scope: &mut FnScope,
    ) -> Option<IrExpr> {
        let f_ast = find_arg(args, "f", 0)?;
        let lo_ast = find_arg(args, "lower", 1)?;
        let hi_ast = find_arg(args, "upper", 2)?;

        let func = self.lower_closure(f_ast, IrType::ScalarF64, scope)?;
        let lower = self.lower_expr(lo_ast, scope)?;
        let upper = self.lower_expr(hi_ast, scope)?;
        let rel_tol = find_named_arg(args, "rel.tol")
            .and_then(|e| self.lower_expr(e, scope))
            .map(Box::new);
        let abs_tol = find_named_arg(args, "abs.tol")
            .and_then(|e| self.lower_expr(e, scope))
            .map(Box::new);
        let subdivisions = find_named_arg(args, "subdivisions")
            .and_then(|e| self.lower_expr(e, scope))
            .map(Box::new);

        Some(IrExpr {
            kind: IrExprKind::Integrate {
                func: Box::new(func),
                lower: Box::new(lower),
                upper: Box::new(upper),
                abs_tol,
                rel_tol,
                subdivisions,
            },
            ty: IrType::IntegrateResult,
            span,
        })
    }

    fn lower_functional_closure(
        &mut self,
        fun_ast: &RExpr,
        elem_ty: IrType,
        scope: &FnScope,
    ) -> Option<IrClosure> {
        // Support inline closures, local/top-level functions, AND base-R builtin names (`mean`, `sum`, `sd`, `var`, `min`, `max`, `median`, `prod`).
        if let RExpr::Ident(builtin, bspan) = unwrap_group(fun_ast)
            && !scope.local_fns.contains_key(builtin)
            && !self.top_fns.contains_key(builtin)
        {
            let synthetic_param = "__v".to_owned();
            let synthetic_body = RExpr::Call {
                callee: Box::new(RExpr::Ident(builtin.clone(), *bspan)),
                args: vec![RArg::Positional(RExpr::Ident(
                    synthetic_param.clone(),
                    *bspan,
                ))],
                span: *bspan,
            };
            let synthetic_fn = RExpr::Function {
                params: vec![RParam {
                    name: synthetic_param,
                    default: None,
                    span: *bspan,
                }],
                body: Box::new(synthetic_body),
                span: *bspan,
            };
            return self.lower_closure(&synthetic_fn, elem_ty, scope);
        }
        self.lower_closure(fun_ast, elem_ty, scope)
    }

    fn lower_apply(&mut self, args: &[RArg], span: Span, scope: &mut FnScope) -> Option<IrExpr> {
        let mat_ast = find_arg(args, "X", 0)?;
        let margin_ast = find_arg(args, "MARGIN", 1)?;
        let fun_ast = find_arg(args, "FUN", 2)?;

        let mat = self.lower_expr(mat_ast, scope)?;
        let margin = eval_const_f64(margin_ast)
            .map(|v| v.round() as i64)
            .unwrap_or(2);
        let func = self.lower_functional_closure(fun_ast, IrType::VecF64, scope)?;
        let out_ty = match func.return_expr.ty {
            IrType::VecF64 => IrType::MatF64,
            IrType::ScalarBool => IrType::VecBool,
            _ => IrType::VecF64,
        };
        Some(IrExpr {
            kind: IrExprKind::Apply {
                mat: Box::new(mat),
                margin,
                func: Box::new(func),
            },
            ty: out_ty,
            span,
        })
    }

    fn lower_sapply(&mut self, args: &[RArg], span: Span, scope: &mut FnScope) -> Option<IrExpr> {
        let iter_ast = find_arg(args, "X", 0)?;
        let fun_ast = find_arg(args, "FUN", 1)?;

        let iter_ir = self.lower_expr(iter_ast, scope)?;
        let elem_ty = match iter_ir.ty {
            IrType::VecI64 => IrType::ScalarI64,
            IrType::VecBool => IrType::ScalarBool,
            _ => IrType::ScalarF64,
        };
        let func = self.lower_functional_closure(fun_ast, elem_ty, scope)?;
        let out_ty = match func.return_expr.ty {
            IrType::VecF64 => IrType::MatF64,
            IrType::ScalarBool => IrType::VecBool,
            _ => IrType::VecF64,
        };
        Some(IrExpr {
            kind: IrExprKind::Sapply {
                iter: Box::new(iter_ir),
                func: Box::new(func),
            },
            ty: out_ty,
            span,
        })
    }

    fn lower_model_matrix(
        &mut self,
        args: &[RArg],
        span: Span,
        scope: &mut FnScope,
    ) -> Option<IrExpr> {
        let fml_ast = find_arg(args, "object", 0)?;
        let data_ast = find_arg(args, "data", 1)?;
        let formula_ir = match unwrap_group(fml_ast) {
            RExpr::Binary {
                op: RBinOp::Formula,
                ..
            }
            | RExpr::Unary {
                op: RUnaryOp::Formula,
                ..
            } => IrExpr {
                kind: IrExprKind::Str(render_formula_ast(fml_ast)),
                ty: IrType::Formula,
                span: fml_ast.span(),
            },
            _ => self.lower_expr(fml_ast, scope)?,
        };
        let data_ir = self.lower_expr(data_ast, scope)?;
        Some(IrExpr {
            kind: IrExprKind::ModelMatrix {
                formula: Box::new(formula_ir),
                data: Box::new(data_ir),
            },
            ty: IrType::MatF64,
            span,
        })
    }

    fn lower_lm_fit(&mut self, args: &[RArg], span: Span, scope: &mut FnScope) -> Option<IrExpr> {
        let x_ir = self.lower_expr(find_arg(args, "x", 0)?, scope)?;
        let y_ir = self.lower_expr(find_arg(args, "y", 1)?, scope)?;
        Some(IrExpr {
            kind: IrExprKind::LmFit {
                x: Box::new(x_ir),
                y: Box::new(y_ir),
            },
            ty: IrType::LmFitResult,
            span,
        })
    }

    fn lower_glm_fit(&mut self, args: &[RArg], span: Span, scope: &mut FnScope) -> Option<IrExpr> {
        let x_ir = self.lower_expr(find_arg(args, "x", 0)?, scope)?;
        let y_ir = self.lower_expr(find_arg(args, "y", 1)?, scope)?;
        let family = find_named_arg(args, "family")
            .or_else(|| positional_arg(args, 2))
            .map(parse_glm_family_arg)
            .unwrap_or(GlmFamilyIr::Gaussian);
        Some(IrExpr {
            kind: IrExprKind::GlmFit {
                x: Box::new(x_ir),
                y: Box::new(y_ir),
                family,
            },
            ty: IrType::GlmFitResult,
            span,
        })
    }

    fn lower_rnorm(&mut self, args: &[RArg], span: Span, scope: &mut FnScope) -> Option<IrExpr> {
        let n_ir = self.lower_expr(find_arg(args, "n", 0)?, scope)?;
        let mean_ir = match find_arg(args, "mean", 1) {
            Some(e) => self.lower_expr(e, scope)?,
            None => IrExpr {
                kind: IrExprKind::Float(0.0),
                ty: IrType::ScalarF64,
                span,
            },
        };
        let sd_ir = match find_arg(args, "sd", 2) {
            Some(e) => self.lower_expr(e, scope)?,
            None => IrExpr {
                kind: IrExprKind::Float(1.0),
                ty: IrType::ScalarF64,
                span,
            },
        };
        Some(IrExpr {
            kind: IrExprKind::Rnorm {
                n: Box::new(n_ir),
                mean: Box::new(mean_ir),
                sd: Box::new(sd_ir),
            },
            ty: IrType::VecF64,
            span,
        })
    }

    fn lower_runif(&mut self, args: &[RArg], span: Span, scope: &mut FnScope) -> Option<IrExpr> {
        let n_ir = self.lower_expr(find_arg(args, "n", 0)?, scope)?;
        let min_ir = match find_arg(args, "min", 1) {
            Some(e) => self.lower_expr(e, scope)?,
            None => IrExpr {
                kind: IrExprKind::Float(0.0),
                ty: IrType::ScalarF64,
                span,
            },
        };
        let max_ir = match find_arg(args, "max", 2) {
            Some(e) => self.lower_expr(e, scope)?,
            None => IrExpr {
                kind: IrExprKind::Float(1.0),
                ty: IrType::ScalarF64,
                span,
            },
        };
        Some(IrExpr {
            kind: IrExprKind::Runif {
                n: Box::new(n_ir),
                min: Box::new(min_ir),
                max: Box::new(max_ir),
            },
            ty: IrType::VecF64,
            span,
        })
    }

    fn lower_uniroot(&mut self, args: &[RArg], span: Span, scope: &mut FnScope) -> Option<IrExpr> {
        let f_ast = find_arg(args, "f", 0)?;
        let func = self.lower_closure(f_ast, IrType::ScalarF64, scope)?;
        let (lower, upper) = self.extract_interval_bounds(args, 1, span, scope)?;
        let tol = find_named_arg(args, "tol").and_then(|e| self.lower_expr(e, scope));
        Some(IrExpr {
            kind: IrExprKind::Uniroot {
                func: Box::new(func),
                lower: Box::new(lower),
                upper: Box::new(upper),
                tol: tol.map(Box::new),
            },
            ty: IrType::UnirootResult,
            span,
        })
    }

    fn lower_optimize_1d(
        &mut self,
        args: &[RArg],
        span: Span,
        scope: &mut FnScope,
    ) -> Option<IrExpr> {
        let f_ast = find_arg(args, "f", 0)?;
        let func = self.lower_closure(f_ast, IrType::ScalarF64, scope)?;
        let (lower, upper) = self.extract_interval_bounds(args, 1, span, scope)?;
        let maximum = find_named_arg(args, "maximum")
            .is_some_and(|e| matches!(unwrap_group(e), RExpr::Bool(true, _)));
        let tol = find_named_arg(args, "tol").and_then(|e| self.lower_expr(e, scope));
        Some(IrExpr {
            kind: IrExprKind::Optimize1d {
                func: Box::new(func),
                lower: Box::new(lower),
                upper: Box::new(upper),
                maximum,
                tol: tol.map(Box::new),
            },
            ty: IrType::Optimize1dResult,
            span,
        })
    }

    fn extract_interval_bounds(
        &mut self,
        args: &[RArg],
        pos_idx: usize,
        span: Span,
        scope: &mut FnScope,
    ) -> Option<(IrExpr, IrExpr)> {
        if let (Some(lo_ast), Some(hi_ast)) =
            (find_named_arg(args, "lower"), find_named_arg(args, "upper"))
        {
            return Some((
                self.lower_expr(lo_ast, scope)?,
                self.lower_expr(hi_ast, scope)?,
            ));
        }
        if let Some(iv) = find_arg(args, "interval", pos_idx)
            && let RExpr::Call {
                callee,
                args: iv_args,
                ..
            } = unwrap_group(iv)
            && extract_builtin_name(callee).as_deref() == Some("c")
            && iv_args.len() == 2
            && let (Some(a), Some(b)) = (positional_arg(iv_args, 0), positional_arg(iv_args, 1))
        {
            return Some((self.lower_expr(a, scope)?, self.lower_expr(b, scope)?));
        }
        self.emit_err(
            DiagnosticCode::E005,
            span,
            "expected `interval = c(lower, upper)` or `lower = ..., upper = ...`",
            None,
        );
        None
    }

    fn try_lower_dist(
        &mut self,
        fn_name: &str,
        args: &[RArg],
        span: Span,
        scope: &mut FnScope,
    ) -> Option<Option<IrExpr>> {
        let mut chars = fn_name.chars();
        let prefix = chars.next()?;
        if !matches!(prefix, 'd' | 'p' | 'q') {
            return None;
        }
        let stem = chars.as_str();
        if !matches!(
            stem,
            "norm"
                | "t"
                | "chisq"
                | "f"
                | "gamma"
                | "beta"
                | "exp"
                | "lnorm"
                | "weibull"
                | "unif"
                | "cauchy"
                | "pois"
                | "binom"
        ) {
            return None;
        }

        let x_ast = match prefix {
            'd' => find_arg(args, "x", 0),
            'p' => find_arg(args, "q", 0),
            'q' => find_arg(args, "p", 0),
            _ => None,
        };
        let Some(x_ast) = x_ast else {
            self.emit_err(
                DiagnosticCode::E005,
                span,
                format!("distribution call `{fn_name}` missing evaluation argument"),
                None,
            );
            return Some(None);
        };
        let Some(x_ir) = self.lower_expr(x_ast, scope) else {
            return Some(None);
        };

        let log_flag = find_named_arg(args, "log")
            .is_some_and(|e| matches!(unwrap_group(e), RExpr::Bool(true, _)));
        let lower_tail = find_named_arg(args, "lower.tail")
            .is_none_or(|e| !matches!(unwrap_group(e), RExpr::Bool(false, _)));
        let log_p = find_named_arg(args, "log.p")
            .is_some_and(|e| matches!(unwrap_group(e), RExpr::Bool(true, _)));

        let eval = match prefix {
            'd' => {
                if log_flag {
                    DistEvalKind::LogPdf
                } else {
                    DistEvalKind::Pdf
                }
            }
            'p' => match (lower_tail, log_p) {
                (true, false) => DistEvalKind::Cdf,
                (false, false) => DistEvalKind::Sf,
                (true, true) => DistEvalKind::LogCdf,
                (false, true) => DistEvalKind::LogSf,
            },
            'q' => {
                if lower_tail {
                    DistEvalKind::Ppf
                } else {
                    DistEvalKind::Isf
                }
            }
            _ => DistEvalKind::Pdf,
        };

        let f64_lit = |v: f64| IrExpr {
            kind: IrExprKind::Float(v),
            ty: IrType::ScalarF64,
            span,
        };

        let family = match stem {
            "norm" => {
                let mean = match find_arg(args, "mean", 1) {
                    Some(e) => self.lower_expr(e, scope)?,
                    None => f64_lit(0.0),
                };
                let sd = match find_arg(args, "sd", 2) {
                    Some(e) => self.lower_expr(e, scope)?,
                    None => f64_lit(1.0),
                };
                DistFamily::Normal {
                    mean: Box::new(mean),
                    sd: Box::new(sd),
                }
            }
            "t" => {
                let df = self.lower_expr(find_arg(args, "df", 1)?, scope)?;
                DistFamily::StudentT { df: Box::new(df) }
            }
            "chisq" => {
                let df = self.lower_expr(find_arg(args, "df", 1)?, scope)?;
                DistFamily::ChiSquared { df: Box::new(df) }
            }
            "f" => {
                let df1 = self.lower_expr(find_arg(args, "df1", 1)?, scope)?;
                let df2 = self.lower_expr(find_arg(args, "df2", 2)?, scope)?;
                DistFamily::FisherF {
                    df1: Box::new(df1),
                    df2: Box::new(df2),
                }
            }
            "gamma" => {
                let shape = self.lower_expr(find_arg(args, "shape", 1)?, scope)?;
                if let Some(scale_e) = find_named_arg(args, "scale") {
                    let scale = self.lower_expr(scale_e, scope)?;
                    DistFamily::Gamma {
                        shape: Box::new(shape),
                        rate_or_scale: Box::new(scale),
                        is_scale: true,
                    }
                } else {
                    let rate = match find_arg(args, "rate", 2) {
                        Some(e) => self.lower_expr(e, scope)?,
                        None => f64_lit(1.0),
                    };
                    DistFamily::Gamma {
                        shape: Box::new(shape),
                        rate_or_scale: Box::new(rate),
                        is_scale: false,
                    }
                }
            }
            "beta" => {
                let s1 = self.lower_expr(find_arg(args, "shape1", 1)?, scope)?;
                let s2 = self.lower_expr(find_arg(args, "shape2", 2)?, scope)?;
                DistFamily::Beta {
                    shape1: Box::new(s1),
                    shape2: Box::new(s2),
                }
            }
            "exp" => {
                let rate = match find_arg(args, "rate", 1) {
                    Some(e) => self.lower_expr(e, scope)?,
                    None => f64_lit(1.0),
                };
                DistFamily::Exponential {
                    rate: Box::new(rate),
                }
            }
            "lnorm" => {
                let meanlog = match find_arg(args, "meanlog", 1) {
                    Some(e) => self.lower_expr(e, scope)?,
                    None => f64_lit(0.0),
                };
                let sdlog = match find_arg(args, "sdlog", 2) {
                    Some(e) => self.lower_expr(e, scope)?,
                    None => f64_lit(1.0),
                };
                DistFamily::LogNormal {
                    meanlog: Box::new(meanlog),
                    sdlog: Box::new(sdlog),
                }
            }
            "weibull" => {
                let shape = self.lower_expr(find_arg(args, "shape", 1)?, scope)?;
                let scale = match find_arg(args, "scale", 2) {
                    Some(e) => self.lower_expr(e, scope)?,
                    None => f64_lit(1.0),
                };
                DistFamily::Weibull {
                    shape: Box::new(shape),
                    scale: Box::new(scale),
                }
            }
            "unif" => {
                let min = match find_arg(args, "min", 1) {
                    Some(e) => self.lower_expr(e, scope)?,
                    None => f64_lit(0.0),
                };
                let max = match find_arg(args, "max", 2) {
                    Some(e) => self.lower_expr(e, scope)?,
                    None => f64_lit(1.0),
                };
                DistFamily::Uniform {
                    min: Box::new(min),
                    max: Box::new(max),
                }
            }
            "cauchy" => {
                let loc = match find_arg(args, "location", 1) {
                    Some(e) => self.lower_expr(e, scope)?,
                    None => f64_lit(0.0),
                };
                let scale = match find_arg(args, "scale", 2) {
                    Some(e) => self.lower_expr(e, scope)?,
                    None => f64_lit(1.0),
                };
                DistFamily::Cauchy {
                    location: Box::new(loc),
                    scale: Box::new(scale),
                }
            }
            "pois" => {
                let lam = self.lower_expr(find_arg(args, "lambda", 1)?, scope)?;
                DistFamily::Poisson {
                    lambda: Box::new(lam),
                }
            }
            "binom" => {
                let size = self.lower_expr(find_arg(args, "size", 1)?, scope)?;
                let prob = self.lower_expr(find_arg(args, "prob", 2)?, scope)?;
                DistFamily::Binomial {
                    size: Box::new(size),
                    prob: Box::new(prob),
                }
            }
            _ => return None,
        };

        let has_vec_param = match &family {
            DistFamily::Normal { mean, sd } => mean.ty.is_numeric_vec() || sd.ty.is_numeric_vec(),
            _ => false,
        };
        let res_ty = if x_ir.ty.is_numeric_vec() || has_vec_param {
            IrType::VecF64
        } else {
            IrType::ScalarF64
        };

        Some(Some(IrExpr {
            kind: IrExprKind::Dist {
                family,
                eval,
                x: Box::new(x_ir),
                log_p,
            },
            ty: res_ty,
            span,
        }))
    }

    fn try_lower_linalg(
        &mut self,
        fn_name: &str,
        args: &[RArg],
        span: Span,
        scope: &mut FnScope,
    ) -> Option<Option<IrExpr>> {
        match fn_name {
            "t" => {
                let x = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::Transpose(Box::new(x))),
                    ty: IrType::MatF64,
                    span,
                }))
            }
            "crossprod" => {
                let x = self.lower_expr(find_arg(args, "x", 0)?, scope)?;
                if let Some(y_ast) = find_arg(args, "y", 1) {
                    let y = self.lower_expr(y_ast, scope)?;
                    match (&x.ty, &y.ty) {
                        (IrType::MatF64, IrType::VecF64) => Some(Some(IrExpr {
                            kind: IrExprKind::LinAlg(LinAlgOp::CrossprodMatVec(
                                Box::new(x),
                                Box::new(y),
                            )),
                            ty: IrType::VecF64,
                            span,
                        })),
                        (IrType::MatF64, IrType::MatF64) => Some(Some(IrExpr {
                            kind: IrExprKind::LinAlg(LinAlgOp::CrossprodMatMat(
                                Box::new(x),
                                Box::new(y),
                            )),
                            ty: IrType::MatF64,
                            span,
                        })),
                        (IrType::VecF64, IrType::VecF64) => Some(Some(IrExpr {
                            kind: IrExprKind::LinAlg(LinAlgOp::Dot(Box::new(x), Box::new(y))),
                            ty: IrType::ScalarF64,
                            span,
                        })),
                        _ => {
                            self.emit_err(
                                DiagnosticCode::E003,
                                span,
                                "unsupported operand types for `crossprod(x, y)`",
                                None,
                            );
                            Some(None)
                        }
                    }
                } else if x.ty == IrType::VecF64 {
                    Some(Some(IrExpr {
                        kind: IrExprKind::LinAlg(LinAlgOp::Dot(Box::new(x.clone()), Box::new(x))),
                        ty: IrType::ScalarF64,
                        span,
                    }))
                } else {
                    Some(Some(IrExpr {
                        kind: IrExprKind::LinAlg(LinAlgOp::CrossprodSelf(Box::new(x))),
                        ty: IrType::MatF64,
                        span,
                    }))
                }
            }
            "tcrossprod" => {
                let x = self.lower_expr(find_arg(args, "x", 0)?, scope)?;
                if let Some(y_ast) = find_arg(args, "y", 1) {
                    let y = self.lower_expr(y_ast, scope)?;
                    Some(Some(IrExpr {
                        kind: IrExprKind::LinAlg(LinAlgOp::TcrossprodMatMat(
                            Box::new(x),
                            Box::new(y),
                        )),
                        ty: IrType::MatF64,
                        span,
                    }))
                } else {
                    Some(Some(IrExpr {
                        kind: IrExprKind::LinAlg(LinAlgOp::TcrossprodSelf(Box::new(x))),
                        ty: IrType::MatF64,
                        span,
                    }))
                }
            }
            "solve" => {
                let a = self.lower_expr(find_arg(args, "a", 0)?, scope)?;
                if let Some(b_ast) = find_arg(args, "b", 1) {
                    let b = self.lower_expr(b_ast, scope)?;
                    match b.ty {
                        IrType::MatF64 => Some(Some(IrExpr {
                            kind: IrExprKind::LinAlg(LinAlgOp::SolveMat(Box::new(a), Box::new(b))),
                            ty: IrType::MatF64,
                            span,
                        })),
                        _ => Some(Some(IrExpr {
                            kind: IrExprKind::LinAlg(LinAlgOp::SolveVec(Box::new(a), Box::new(b))),
                            ty: IrType::VecF64,
                            span,
                        })),
                    }
                } else {
                    Some(Some(IrExpr {
                        kind: IrExprKind::LinAlg(LinAlgOp::Inverse(Box::new(a))),
                        ty: IrType::MatF64,
                        span,
                    }))
                }
            }
            "chol" => {
                let a = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::CholUpper(Box::new(a))),
                    ty: IrType::MatF64,
                    span,
                }))
            }
            "qr" => {
                let x = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::QrFactor(Box::new(x))),
                    ty: IrType::QrResult,
                    span,
                }))
            }
            "qr.solve" => {
                let a = self.lower_expr(find_arg(args, "a", 0)?, scope)?;
                let b = self.lower_expr(find_arg(args, "b", 1)?, scope)?;
                let op = if a.ty == IrType::QrResult {
                    LinAlgOp::QrObjSolve(Box::new(a), Box::new(b))
                } else {
                    LinAlgOp::QrSolve(Box::new(a), Box::new(b))
                };
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(op),
                    ty: IrType::VecF64,
                    span,
                }))
            }
            "svd" => {
                let x = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::Svd(Box::new(x))),
                    ty: IrType::SvdResult,
                    span,
                }))
            }
            "eigen" => {
                let x = self.lower_expr(find_arg(args, "x", 0)?, scope)?;
                let only_values = find_named_arg(args, "only.values")
                    .is_some_and(|e| matches!(unwrap_group(e), RExpr::Bool(true, _)));
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::SymEigen {
                        mat: Box::new(x),
                        only_values,
                    }),
                    ty: IrType::EigenResult,
                    span,
                }))
            }
            "diag" => {
                let x = self.lower_expr(find_arg(args, "x", 0)?, scope)?;
                if let Some(nrow_ast) = find_arg(args, "nrow", 1) {
                    let n = self.lower_expr(nrow_ast, scope)?;
                    return Some(Some(IrExpr {
                        kind: IrExprKind::LinAlg(LinAlgOp::DiagScaledIdentity(
                            Box::new(x),
                            Box::new(n),
                        )),
                        ty: IrType::MatF64,
                        span,
                    }));
                }
                match x.ty {
                    IrType::MatF64 => Some(Some(IrExpr {
                        kind: IrExprKind::LinAlg(LinAlgOp::DiagExtract(Box::new(x))),
                        ty: IrType::VecF64,
                        span,
                    })),
                    IrType::VecF64 => Some(Some(IrExpr {
                        kind: IrExprKind::LinAlg(LinAlgOp::DiagFromVec(Box::new(x))),
                        ty: IrType::MatF64,
                        span,
                    })),
                    IrType::ScalarI64 | IrType::ScalarF64 => Some(Some(IrExpr {
                        kind: IrExprKind::LinAlg(LinAlgOp::DiagIdentity(Box::new(x))),
                        ty: IrType::MatF64,
                        span,
                    })),
                    _ => {
                        self.emit_err(
                            DiagnosticCode::E003,
                            span,
                            "unsupported argument type for `diag(...)`",
                            None,
                        );
                        Some(None)
                    }
                }
            }
            "nrow" => {
                let x = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::Nrow(Box::new(x))),
                    ty: IrType::ScalarI64,
                    span,
                }))
            }
            "ncol" => {
                let x = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::Ncol(Box::new(x))),
                    ty: IrType::ScalarI64,
                    span,
                }))
            }
            "length" => {
                let x = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::Length(Box::new(x))),
                    ty: IrType::ScalarI64,
                    span,
                }))
            }
            "rowSums" => {
                let x = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::RowSums(Box::new(x))),
                    ty: IrType::VecF64,
                    span,
                }))
            }
            "colSums" => {
                let x = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::ColSums(Box::new(x))),
                    ty: IrType::VecF64,
                    span,
                }))
            }
            "rowMeans" => {
                let x = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::RowMeans(Box::new(x))),
                    ty: IrType::VecF64,
                    span,
                }))
            }
            "colMeans" => {
                let x = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::ColMeans(Box::new(x))),
                    ty: IrType::VecF64,
                    span,
                }))
            }
            "matrix" => {
                let data = match find_arg(args, "data", 0) {
                    Some(e) => self.lower_expr(e, scope)?,
                    None => IrExpr {
                        kind: IrExprKind::Float(0.0),
                        ty: IrType::ScalarF64,
                        span,
                    },
                };
                let nrow = self.lower_expr(find_arg(args, "nrow", 1)?, scope)?;
                let ncol = self.lower_expr(find_arg(args, "ncol", 2)?, scope)?;
                let byrow = find_named_arg(args, "byrow")
                    .is_some_and(|e| matches!(unwrap_group(e), RExpr::Bool(true, _)));
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::MatrixCtor {
                        data: Box::new(data),
                        nrow: Box::new(nrow),
                        ncol: Box::new(ncol),
                        byrow,
                    }),
                    ty: IrType::MatF64,
                    span,
                }))
            }
            "outer" => {
                let x = self.lower_expr(find_arg(args, "X", 0)?, scope)?;
                let y = self.lower_expr(find_arg(args, "Y", 1)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::Outer(Box::new(x), Box::new(y))),
                    ty: IrType::MatF64,
                    span,
                }))
            }
            "det" => {
                let a = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::Det(Box::new(a))),
                    ty: IrType::ScalarF64,
                    span,
                }))
            }
            "determinant" => {
                let a = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::LogAbsDet(Box::new(a))),
                    ty: IrType::ScalarF64,
                    span,
                }))
            }
            _ => None,
        }
    }

    fn try_lower_math_and_util(
        &mut self,
        fn_name: &str,
        args: &[RArg],
        span: Span,
        scope: &mut FnScope,
    ) -> Option<Option<IrExpr>> {
        // Pattern-match overflow-safe `log(1 + exp(x))` -> `Softplus(x)` and `log(sum(exp(x)))` -> `LogSumExp(x)`!
        if fn_name == "log"
            && args.len() == 1
            && let Some(arg0) = positional_arg(args, 0)
        {
            if let Some(inner_x) = match_one_plus_exp(arg0) {
                let x_ir = self.lower_expr(inner_x, scope)?;
                let ty = x_ir.ty.clone();
                return Some(Some(IrExpr {
                    kind: IrExprKind::UnaryMath {
                        op: UnaryMathOp::Softplus,
                        arg: Box::new(x_ir),
                    },
                    ty,
                    span,
                }));
            }
            if let Some(inner_v) = match_sum_exp(arg0) {
                let v_ir = self.lower_expr(inner_v, scope)?;
                return Some(Some(IrExpr {
                    kind: IrExprKind::Reduce {
                        op: ReduceOp::LogSumExp,
                        arg: Box::new(v_ir),
                    },
                    ty: IrType::ScalarF64,
                    span,
                }));
            }
        }
        // Pattern-match `log1p(exp(x))` -> `Softplus(x)`!
        if fn_name == "log1p"
            && args.len() == 1
            && let Some(arg0) = positional_arg(args, 0)
            && let RExpr::Call {
                callee,
                args: e_args,
                ..
            } = unwrap_group(arg0)
            && extract_builtin_name(callee).as_deref() == Some("exp")
            && e_args.len() == 1
            && let Some(inner_x) = positional_arg(e_args, 0)
        {
            let x_ir = self.lower_expr(inner_x, scope)?;
            let ty = x_ir.ty.clone();
            return Some(Some(IrExpr {
                kind: IrExprKind::UnaryMath {
                    op: UnaryMathOp::Softplus,
                    arg: Box::new(x_ir),
                },
                ty,
                span,
            }));
        }

        // Pattern-match `sum(diag(A))` -> `Trace(A)`!
        if fn_name == "sum"
            && args.len() == 1
            && let Some(arg0) = positional_arg(args, 0)
            && let RExpr::Call {
                callee,
                args: d_args,
                ..
            } = unwrap_group(arg0)
            && extract_builtin_name(callee).as_deref() == Some("diag")
            && d_args.len() == 1
            && let Some(mat_ast) = positional_arg(d_args, 0)
        {
            let m_ir = self.lower_expr(mat_ast, scope)?;
            if m_ir.ty == IrType::MatF64 {
                return Some(Some(IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::Trace(Box::new(m_ir))),
                    ty: IrType::ScalarF64,
                    span,
                }));
            }
        }

        let unary_op = match fn_name {
            "abs" => Some(UnaryMathOp::Abs),
            "sqrt" => Some(UnaryMathOp::Sqrt),
            "exp" => Some(UnaryMathOp::Exp),
            "log" => Some(UnaryMathOp::Ln),
            "log1p" => Some(UnaryMathOp::Ln1p),
            "expm1" => Some(UnaryMathOp::Expm1),
            "sin" => Some(UnaryMathOp::Sin),
            "cos" => Some(UnaryMathOp::Cos),
            "tan" => Some(UnaryMathOp::Tan),
            "tanh" => Some(UnaryMathOp::Tanh),
            "plogis" => Some(UnaryMathOp::Expit),
            "qlogis" => Some(UnaryMathOp::Logit),
            "lgamma" => Some(UnaryMathOp::Lgamma),
            "gamma" => Some(UnaryMathOp::Tgamma),
            "digamma" => Some(UnaryMathOp::Digamma),
            "trigamma" => Some(UnaryMathOp::Trigamma),
            "floor" => Some(UnaryMathOp::Floor),
            "ceiling" => Some(UnaryMathOp::Ceil),
            "round" => Some(UnaryMathOp::Round),
            "sign" => Some(UnaryMathOp::Sign),
            _ => None,
        };
        if let Some(op) = unary_op {
            let arg = self.lower_expr(positional_arg(args, 0)?, scope)?;
            let ty = match arg.ty {
                IrType::MatF64 => IrType::MatF64,
                IrType::VecF64 | IrType::VecI64 => IrType::VecF64,
                _ => IrType::ScalarF64,
            };
            return Some(Some(IrExpr {
                kind: IrExprKind::UnaryMath {
                    op,
                    arg: Box::new(arg),
                },
                ty,
                span,
            }));
        }

        let bin_op = match fn_name {
            "beta" => Some(BinaryMathOp::Beta),
            "lbeta" => Some(BinaryMathOp::Lbeta),
            "pmax" => Some(BinaryMathOp::Pmax),
            "pmin" => Some(BinaryMathOp::Pmin),
            "psigamma" => Some(BinaryMathOp::Polygamma),
            _ => None,
        };
        if let Some(op) = bin_op {
            let lhs = self.lower_expr(positional_arg(args, 0)?, scope)?;
            let rhs = self.lower_expr(positional_arg(args, 1)?, scope)?;
            let ty = if lhs.ty == IrType::VecF64 || rhs.ty == IrType::VecF64 {
                IrType::VecF64
            } else {
                IrType::ScalarF64
            };
            return Some(Some(IrExpr {
                kind: IrExprKind::BinaryMath {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                ty,
                span,
            }));
        }

        let reduce_op = match fn_name {
            "sum" => Some(ReduceOp::Sum),
            "mean" => Some(ReduceOp::Mean),
            "var" => Some(ReduceOp::Var),
            "sd" => Some(ReduceOp::Sd),
            "min" => Some(ReduceOp::Min),
            "max" => Some(ReduceOp::Max),
            "prod" => Some(ReduceOp::Prod),
            "median" => Some(ReduceOp::Median),
            "any" => Some(ReduceOp::Any),
            "all" => Some(ReduceOp::All),
            _ => None,
        };
        if let Some(op) = reduce_op {
            // Support multi-arg `min(a, b)` / `max(a, b)` as binary `pmin`/`pmax` on scalars.
            if args.len() == 2 && matches!(op, ReduceOp::Min | ReduceOp::Max) {
                let a = self.lower_expr(positional_arg(args, 0)?, scope)?;
                let b = self.lower_expr(positional_arg(args, 1)?, scope)?;
                let bop = if op == ReduceOp::Min {
                    BinaryMathOp::Pmin
                } else {
                    BinaryMathOp::Pmax
                };
                return Some(Some(IrExpr {
                    kind: IrExprKind::BinaryMath {
                        op: bop,
                        lhs: Box::new(a),
                        rhs: Box::new(b),
                    },
                    ty: IrType::ScalarF64,
                    span,
                }));
            }
            let arg = self.lower_expr(positional_arg(args, 0)?, scope)?;
            let ty = if matches!(op, ReduceOp::Any | ReduceOp::All) {
                IrType::ScalarBool
            } else {
                IrType::ScalarF64
            };
            return Some(Some(IrExpr {
                kind: IrExprKind::Reduce {
                    op,
                    arg: Box::new(arg),
                },
                ty,
                span,
            }));
        }

        match fn_name {
            "mad" => {
                let arg = self.lower_expr(find_arg(args, "x", 0)?, scope)?;
                let center = match find_arg(args, "center", 1) {
                    Some(c_ast) => Some(Box::new(self.lower_expr(c_ast, scope)?)),
                    None => None,
                };
                let constant = match find_arg(args, "constant", 2) {
                    Some(k_ast) => self.lower_expr(k_ast, scope)?,
                    None => IrExpr {
                        kind: IrExprKind::Float(1.4826),
                        ty: IrType::ScalarF64,
                        span,
                    },
                };
                Some(Some(IrExpr {
                    kind: IrExprKind::Mad {
                        arg: Box::new(arg),
                        center,
                        constant: Box::new(constant),
                    },
                    ty: IrType::ScalarF64,
                    span,
                }))
            }
            "cumsum" => {
                let arg = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::CumSum(Box::new(arg)),
                    ty: IrType::VecF64,
                    span,
                }))
            }
            "rev" => {
                let arg = self.lower_expr(positional_arg(args, 0)?, scope)?;
                let ty = arg.ty.clone();
                Some(Some(IrExpr {
                    kind: IrExprKind::Rev(Box::new(arg)),
                    ty,
                    span,
                }))
            }
            "order" => {
                let arg = self.lower_expr(positional_arg(args, 0)?, scope)?;
                let decreasing = find_named_arg(args, "decreasing")
                    .is_some_and(|e| matches!(unwrap_group(e), RExpr::Bool(true, _)));
                Some(Some(IrExpr {
                    kind: IrExprKind::Order {
                        arg: Box::new(arg),
                        decreasing,
                    },
                    ty: IrType::VecI64,
                    span,
                }))
            }
            "sort" => {
                let arg = self.lower_expr(find_arg(args, "x", 0)?, scope)?;
                let decreasing = find_named_arg(args, "decreasing")
                    .is_some_and(|e| matches!(unwrap_group(e), RExpr::Bool(true, _)));
                Some(Some(IrExpr {
                    kind: IrExprKind::Sort {
                        arg: Box::new(arg),
                        decreasing,
                    },
                    ty: IrType::VecF64,
                    span,
                }))
            }
            "which" => {
                let arg = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::Which(Box::new(arg)),
                    ty: IrType::VecI64,
                    span,
                }))
            }
            "is.na" => {
                let arg = self.lower_expr(positional_arg(args, 0)?, scope)?;
                let ty = match arg.ty {
                    IrType::VecF64 | IrType::VecI64 | IrType::VecBool => IrType::VecBool,
                    _ => IrType::ScalarBool,
                };
                Some(Some(IrExpr {
                    kind: IrExprKind::IsNa(Box::new(arg)),
                    ty,
                    span,
                }))
            }
            "na.omit" => {
                let arg = self.lower_expr(positional_arg(args, 0)?, scope)?;
                let ty = match arg.ty {
                    IrType::MatF64 => IrType::MatF64,
                    _ => IrType::VecF64,
                };
                Some(Some(IrExpr {
                    kind: IrExprKind::NaOmit(Box::new(arg)),
                    ty,
                    span,
                }))
            }
            "seq_len" => {
                let end = self.lower_expr(positional_arg(args, 0)?, scope)?;
                let start = IrExpr {
                    kind: IrExprKind::Int(1),
                    ty: IrType::ScalarI64,
                    span,
                };
                Some(Some(IrExpr {
                    kind: IrExprKind::SeqRange {
                        start: Box::new(start),
                        end: Box::new(end),
                    },
                    ty: IrType::VecI64,
                    span,
                }))
            }
            "seq_along" => {
                let target = self.lower_expr(positional_arg(args, 0)?, scope)?;
                let end = IrExpr {
                    kind: IrExprKind::LinAlg(LinAlgOp::Length(Box::new(target))),
                    ty: IrType::ScalarI64,
                    span,
                };
                let start = IrExpr {
                    kind: IrExprKind::Int(1),
                    ty: IrType::ScalarI64,
                    span,
                };
                Some(Some(IrExpr {
                    kind: IrExprKind::SeqRange {
                        start: Box::new(start),
                        end: Box::new(end),
                    },
                    ty: IrType::VecI64,
                    span,
                }))
            }
            "sweep" => {
                let mat = self.lower_expr(find_arg(args, "x", 0)?, scope)?;
                let margin_ast = find_arg(args, "MARGIN", 1)?;
                let margin = eval_const_f64(margin_ast)
                    .map(|v| v.round() as i64)
                    .unwrap_or(2);
                let stats = self.lower_expr(find_arg(args, "STATS", 2)?, scope)?;
                let op = match find_arg(args, "FUN", 3).map(unwrap_group) {
                    Some(RExpr::Str(s, _)) => match s.as_str() {
                        "+" => IrBinOp::Add,
                        "*" => IrBinOp::Mul,
                        "/" => IrBinOp::Div,
                        _ => IrBinOp::Sub,
                    },
                    _ => IrBinOp::Sub,
                };
                Some(Some(IrExpr {
                    kind: IrExprKind::Sweep {
                        mat: Box::new(mat),
                        margin,
                        stats: Box::new(stats),
                        op,
                    },
                    ty: IrType::MatF64,
                    span,
                }))
            }
            "scale" => {
                let mat = self.lower_expr(find_arg(args, "x", 0)?, scope)?;
                let center = find_arg(args, "center", 1)
                    .is_none_or(|e| !matches!(unwrap_group(e), RExpr::Bool(false, _)));
                let scale = find_arg(args, "scale", 2)
                    .is_none_or(|e| !matches!(unwrap_group(e), RExpr::Bool(false, _)));
                Some(Some(IrExpr {
                    kind: IrExprKind::Scale {
                        mat: Box::new(mat),
                        center,
                        scale,
                    },
                    ty: IrType::MatF64,
                    span,
                }))
            }
            "c" => {
                let mut items = Vec::with_capacity(args.len());
                for arg in args {
                    let e = match arg {
                        RArg::Positional(v) | RArg::Named { value: v, .. } => v,
                    };
                    items.push(self.lower_expr(e, scope)?);
                }
                let ty = if items
                    .iter()
                    .all(|it| it.ty == IrType::ScalarBool || it.ty == IrType::VecBool)
                    && !items.is_empty()
                {
                    IrType::VecBool
                } else {
                    IrType::VecF64
                };
                Some(Some(IrExpr {
                    kind: IrExprKind::VecConcat(items),
                    ty,
                    span,
                }))
            }
            "rep" => {
                let val = self.lower_expr(find_arg(args, "x", 0)?, scope)?;
                let times = self.lower_expr(find_arg(args, "times", 1)?, scope)?;
                let ty = match val.ty {
                    IrType::ScalarBool => IrType::VecBool,
                    _ => IrType::VecF64,
                };
                Some(Some(IrExpr {
                    kind: IrExprKind::Rep {
                        value: Box::new(val),
                        times: Box::new(times),
                    },
                    ty,
                    span,
                }))
            }
            "numeric" | "double" => {
                let n = self.lower_expr(positional_arg(args, 0)?, scope)?;
                Some(Some(IrExpr {
                    kind: IrExprKind::ZerosVec(Box::new(n)),
                    ty: IrType::VecF64,
                    span,
                }))
            }
            "as.vector" | "drop" => {
                let x = self.lower_expr(positional_arg(args, 0)?, scope)?;
                if x.ty == IrType::VecF64 {
                    Some(Some(x))
                } else {
                    Some(Some(IrExpr {
                        kind: IrExprKind::AsVecF64(Box::new(x)),
                        ty: IrType::VecF64,
                        span,
                    }))
                }
            }
            "as.numeric" | "as.double" => {
                let x = self.lower_expr(positional_arg(args, 0)?, scope)?;
                match x.ty {
                    IrType::VecF64 => Some(Some(x)),
                    IrType::MatF64 | IrType::VecI64 | IrType::VecBool => Some(Some(IrExpr {
                        kind: IrExprKind::AsVecF64(Box::new(x)),
                        ty: IrType::VecF64,
                        span,
                    })),
                    _ => Some(Some(IrExpr {
                        kind: IrExprKind::CastF64(Box::new(x)),
                        ty: IrType::ScalarF64,
                        span,
                    })),
                }
            }
            "ifelse" => {
                let cond = self.lower_expr(find_arg(args, "test", 0)?, scope)?;
                let yes = self.lower_expr(find_arg(args, "yes", 1)?, scope)?;
                let no = self.lower_expr(find_arg(args, "no", 2)?, scope)?;
                let ty = if cond.ty == IrType::VecBool
                    || yes.ty == IrType::VecF64
                    || no.ty == IrType::VecF64
                {
                    IrType::VecF64
                } else {
                    yes.ty.unify(&no.ty)
                };
                Some(Some(IrExpr {
                    kind: IrExprKind::IfElse {
                        cond: Box::new(cond),
                        yes: Box::new(yes),
                        no: Box::new(no),
                    },
                    ty,
                    span,
                }))
            }
            _ => None,
        }
    }
}

fn unwrap_group(mut expr: &RExpr) -> &RExpr {
    while let RExpr::Group(inner, _) = expr {
        expr = inner;
    }
    expr
}

fn extract_builtin_name(callee: &RExpr) -> Option<String> {
    match callee {
        RExpr::Ident(name, _) => Some(name.clone()),
        RExpr::Namespace { package, name, .. } if package == "base" || package == "stats" => {
            Some(name.clone())
        }
        _ => None,
    }
}

fn positional_arg(args: &[RArg], idx: usize) -> Option<&RExpr> {
    let mut pos = 0usize;
    for arg in args {
        if let RArg::Positional(e) = arg {
            if pos == idx {
                return Some(e);
            }
            pos += 1;
        }
    }
    None
}

fn find_named_arg<'a>(args: &'a [RArg], name: &str) -> Option<&'a RExpr> {
    for arg in args {
        if let RArg::Named { name: n, value, .. } = arg
            && n == name
        {
            return Some(value);
        }
    }
    None
}

fn find_arg<'a>(args: &'a [RArg], name: &str, positional_index: usize) -> Option<&'a RExpr> {
    find_named_arg(args, name).or_else(|| positional_arg(args, positional_index))
}

fn eval_const_f64(expr: &RExpr) -> Option<f64> {
    match unwrap_group(expr) {
        RExpr::Float(v, _) => Some(*v),
        RExpr::Int(v, _) => Some(*v as f64),
        RExpr::Unary {
            op: RUnaryOp::Neg,
            expr,
            ..
        } => eval_const_f64(expr).map(|v| -v),
        RExpr::Unary {
            op: RUnaryOp::Pos,
            expr,
            ..
        } => eval_const_f64(expr),
        _ => None,
    }
}

fn infer_literal_type(expr: &RExpr) -> IrType {
    match unwrap_group(expr) {
        RExpr::Float(_, _) => IrType::ScalarF64,
        RExpr::Int(_, _) => IrType::ScalarI64,
        RExpr::Bool(_, _) => IrType::ScalarBool,
        RExpr::Str(_, _) => IrType::ScalarStr,
        RExpr::Unary {
            op: RUnaryOp::Neg | RUnaryOp::Pos,
            expr,
            ..
        } => infer_literal_type(expr),
        _ => IrType::Unknown,
    }
}

fn is_implicit_return_candidate(expr: &RExpr) -> bool {
    !matches!(
        expr,
        RExpr::Assign { .. }
            | RExpr::If {
                else_branch: None,
                ..
            }
            | RExpr::For { .. }
            | RExpr::While { .. }
            | RExpr::Return { .. }
            | RExpr::Break(_)
            | RExpr::Next(_)
    )
}

fn mark_mutated_lets(stmts: &mut [IrStmt], mutated: &HashSet<String>) {
    for stmt in stmts {
        match stmt {
            IrStmt::Let { name, mutable, .. } => {
                if mutated.contains(name) {
                    *mutable = true;
                }
            }
            IrStmt::If {
                then_body,
                else_body,
                ..
            } => {
                mark_mutated_lets(then_body, mutated);
                mark_mutated_lets(else_body, mutated);
            }
            IrStmt::ForRange { body, .. } | IrStmt::While { body, .. } => {
                mark_mutated_lets(body, mutated);
            }
            _ => {}
        }
    }
}

fn find_return_stmt_type(stmts: &[IrStmt]) -> Option<IrType> {
    for stmt in stmts {
        match stmt {
            IrStmt::Return(Some(e)) => return Some(e.ty.clone()),
            IrStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if let Some(t) = find_return_stmt_type(then_body) {
                    return Some(t);
                }
                if let Some(t) = find_return_stmt_type(else_body) {
                    return Some(t);
                }
            }
            IrStmt::ForRange { body, .. } | IrStmt::While { body, .. } => {
                if let Some(t) = find_return_stmt_type(body) {
                    return Some(t);
                }
            }
            _ => {}
        }
    }
    None
}

fn is_literal_one(expr: &RExpr) -> bool {
    match unwrap_group(expr) {
        RExpr::Float(v, _) => (*v - 1.0).abs() == 0.0,
        RExpr::Int(1, _) => true,
        _ => false,
    }
}

fn match_exp_call(expr: &RExpr) -> Option<&RExpr> {
    if let RExpr::Call { callee, args, .. } = unwrap_group(expr)
        && extract_builtin_name(callee).as_deref() == Some("exp")
        && args.len() == 1
    {
        return positional_arg(args, 0);
    }
    None
}

fn match_one_plus_exp(expr: &RExpr) -> Option<&RExpr> {
    if let RExpr::Binary {
        op: RBinOp::Add,
        lhs,
        rhs,
        ..
    } = unwrap_group(expr)
    {
        if is_literal_one(lhs) {
            return match_exp_call(rhs);
        }
        if is_literal_one(rhs) {
            return match_exp_call(lhs);
        }
    }
    None
}

fn match_sum_exp(expr: &RExpr) -> Option<&RExpr> {
    if let RExpr::Call { callee, args, .. } = unwrap_group(expr)
        && extract_builtin_name(callee).as_deref() == Some("sum")
        && args.len() == 1
        && let Some(arg0) = positional_arg(args, 0)
    {
        return match_exp_call(arg0);
    }
    None
}

fn extract_use_method_generic(body: &RExpr) -> Option<String> {
    let target = match body {
        RExpr::Block(stmts, _) => match stmts.as_slice() {
            [only] => unwrap_group(&only.expr),
            _ => return None,
        },
        other => unwrap_group(other),
    };
    if let RExpr::Call { callee, args, .. } = target
        && extract_builtin_name(callee).as_deref() == Some("UseMethod")
        && let Some(RExpr::Str(gen_name, _)) = positional_arg(args, 0).map(unwrap_group)
    {
        return Some(gen_name.clone());
    }
    None
}

fn split_s3_method_name(r_name: &str, generics: &HashSet<String>) -> Option<(String, String)> {
    let (generic, class_name) = r_name.split_once('.')?;
    if !class_name.is_empty() && generics.contains(generic) {
        Some((generic.to_owned(), class_name.to_owned()))
    } else {
        None
    }
}

fn parse_glm_family_arg(expr: &RExpr) -> GlmFamilyIr {
    let name = match unwrap_group(expr) {
        RExpr::Call { callee, .. } => extract_builtin_name(callee).unwrap_or_default(),
        RExpr::Ident(id, _) | RExpr::Str(id, _) => id.clone(),
        _ => String::new(),
    };
    match name.to_ascii_lowercase().as_str() {
        "binomial" | "quasibinomial" => GlmFamilyIr::Binomial,
        "poisson" | "quasipoisson" => GlmFamilyIr::Poisson,
        "gamma" => GlmFamilyIr::Gamma,
        "inverse.gaussian" | "inverse_gaussian" => GlmFamilyIr::InverseGaussian,
        _ => GlmFamilyIr::Gaussian,
    }
}

fn render_formula_ast(expr: &RExpr) -> String {
    match expr {
        RExpr::Ident(id, _) => id.clone(),
        RExpr::Int(i, _) => i.to_string(),
        RExpr::Float(f, _) => format!("{f}"),
        RExpr::Str(s, _) => s.clone(),
        RExpr::Group(inner, _) => format!("({})", render_formula_ast(inner)),
        RExpr::Unary { op, expr, .. } => match op {
            RUnaryOp::Formula => format!("~ {}", render_formula_ast(expr)),
            RUnaryOp::Neg => format!("-{}", render_formula_ast(expr)),
            RUnaryOp::Pos => format!("+{}", render_formula_ast(expr)),
            RUnaryOp::Not => format!("!{}", render_formula_ast(expr)),
        },
        RExpr::Binary { op, lhs, rhs, .. } => {
            let sym = match op {
                RBinOp::Formula => "~",
                RBinOp::Add => "+",
                RBinOp::Sub => "-",
                RBinOp::Mul => "*",
                RBinOp::Div => "/",
                RBinOp::Pow => "^",
                RBinOp::Seq => ":",
                RBinOp::BitOr => "|",
                _ => "+",
            };
            format!(
                "{} {sym} {}",
                render_formula_ast(lhs),
                render_formula_ast(rhs)
            )
        }
        RExpr::Call { callee, args, .. } => {
            let cname = extract_builtin_name(callee).unwrap_or_else(|| "f".to_owned());
            let parts: Vec<String> = args
                .iter()
                .map(|a| match a {
                    RArg::Positional(e) => render_formula_ast(e),
                    RArg::Named { name, value, .. } => {
                        format!("{name} = {}", render_formula_ast(value))
                    }
                })
                .collect();
            format!("{cname}({})", parts.join(", "))
        }
        _ => "1".to_owned(),
    }
}

pub(crate) fn stmts_use_rng(stmts: &[IrStmt]) -> bool {
    stmts.iter().any(|s| match s {
        IrStmt::Let { value, .. } | IrStmt::Assign { value, .. } | IrStmt::Expr(value) => {
            expr_uses_rng(value)
        }
        IrStmt::AssignVecElem1To0 { index, value, .. } => {
            expr_uses_rng(index) || expr_uses_rng(value)
        }
        IrStmt::AssignMatElem1To0 {
            row, col, value, ..
        } => expr_uses_rng(row) || expr_uses_rng(col) || expr_uses_rng(value),
        IrStmt::AssignMatCol1To0 { col, value, .. } => expr_uses_rng(col) || expr_uses_rng(value),
        IrStmt::AssignMatRow1To0 { row, value, .. } => expr_uses_rng(row) || expr_uses_rng(value),
        IrStmt::If {
            cond,
            then_body,
            else_body,
        } => expr_uses_rng(cond) || stmts_use_rng(then_body) || stmts_use_rng(else_body),
        IrStmt::ForRange {
            start, end, body, ..
        } => expr_uses_rng(start) || expr_uses_rng(end) || stmts_use_rng(body),
        IrStmt::While { cond, body } => expr_uses_rng(cond) || stmts_use_rng(body),
        IrStmt::Return(Some(e)) => expr_uses_rng(e),
        IrStmt::Return(None) | IrStmt::Break | IrStmt::Continue => false,
    })
}

pub(crate) fn expr_uses_rng(expr: &IrExpr) -> bool {
    match &expr.kind {
        IrExprKind::Rnorm { .. } | IrExprKind::Runif { .. } => true,
        IrExprKind::Neg(a)
        | IrExprKind::Not(a)
        | IrExprKind::CastF64(a)
        | IrExprKind::AsVecF64(a)
        | IrExprKind::UnaryMath { arg: a, .. }
        | IrExprKind::Reduce { arg: a, .. }
        | IrExprKind::ZerosVec(a)
        | IrExprKind::CumSum(a)
        | IrExprKind::Rev(a)
        | IrExprKind::Order { arg: a, .. }
        | IrExprKind::Sort { arg: a, .. }
        | IrExprKind::Which(a)
        | IrExprKind::IsNa(a)
        | IrExprKind::NaOmit(a)
        | IrExprKind::Scale { mat: a, .. }
        | IrExprKind::FieldAccess { target: a, .. }
        | IrExprKind::Dist { x: a, .. } => expr_uses_rng(a),
        IrExprKind::Mad {
            arg,
            center,
            constant,
        } => {
            expr_uses_rng(arg)
                || center.as_deref().is_some_and(expr_uses_rng)
                || expr_uses_rng(constant)
        }
        IrExprKind::Binary { lhs, rhs, .. }
        | IrExprKind::BinaryMath { lhs, rhs, .. }
        | IrExprKind::Rep {
            value: lhs,
            times: rhs,
        }
        | IrExprKind::SeqRange {
            start: lhs,
            end: rhs,
        }
        | IrExprKind::IndexVec1To0 {
            target: lhs,
            index: rhs,
        }
        | IrExprKind::IndexVecByIdx1To0 {
            target: lhs,
            indices: rhs,
        }
        | IrExprKind::IndexVecByMask {
            target: lhs,
            mask: rhs,
        }
        | IrExprKind::IndexMatCol1To0 {
            target: lhs,
            col: rhs,
        }
        | IrExprKind::IndexMatRow1To0 {
            target: lhs,
            row: rhs,
        }
        | IrExprKind::IndexMatRows1To0 {
            target: lhs,
            rows: rhs,
        }
        | IrExprKind::IndexMatRowsByMask {
            target: lhs,
            mask: rhs,
        }
        | IrExprKind::IndexMatCols1To0 {
            target: lhs,
            cols: rhs,
        }
        | IrExprKind::Sweep {
            mat: lhs,
            stats: rhs,
            ..
        }
        | IrExprKind::ModelMatrix {
            formula: lhs,
            data: rhs,
        }
        | IrExprKind::LmFit { x: lhs, y: rhs }
        | IrExprKind::GlmFit { x: lhs, y: rhs, .. } => expr_uses_rng(lhs) || expr_uses_rng(rhs),
        IrExprKind::IndexMatElem1To0 { target, row, col } => {
            expr_uses_rng(target) || expr_uses_rng(row) || expr_uses_rng(col)
        }
        IrExprKind::IfElse { cond, yes, no } => {
            expr_uses_rng(cond) || expr_uses_rng(yes) || expr_uses_rng(no)
        }
        IrExprKind::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => expr_uses_rng(cond) || expr_uses_rng(then_expr) || expr_uses_rng(else_expr),
        IrExprKind::VecConcat(items) | IrExprKind::UserCall { args: items, .. } => {
            items.iter().any(expr_uses_rng)
        }
        IrExprKind::StructInit { fields, .. } => fields.iter().any(|(_, e)| expr_uses_rng(e)),
        IrExprKind::Apply { mat, func, .. } => {
            expr_uses_rng(mat) || stmts_use_rng(&func.body) || expr_uses_rng(&func.return_expr)
        }
        IrExprKind::Sapply { iter, func } => {
            expr_uses_rng(iter) || stmts_use_rng(&func.body) || expr_uses_rng(&func.return_expr)
        }
        IrExprKind::Integrate {
            func, lower, upper, ..
        } => {
            expr_uses_rng(lower)
                || expr_uses_rng(upper)
                || stmts_use_rng(&func.body)
                || expr_uses_rng(&func.return_expr)
        }
        IrExprKind::Optim(opt) => {
            expr_uses_rng(&opt.par_init)
                || stmts_use_rng(&opt.objective.body)
                || expr_uses_rng(&opt.objective.return_expr)
        }
        IrExprKind::Uniroot {
            func, lower, upper, ..
        }
        | IrExprKind::Optimize1d {
            func, lower, upper, ..
        } => {
            expr_uses_rng(lower)
                || expr_uses_rng(upper)
                || stmts_use_rng(&func.body)
                || expr_uses_rng(&func.return_expr)
        }
        IrExprKind::LinAlg(_)
        | IrExprKind::Float(_)
        | IrExprKind::Int(_)
        | IrExprKind::Bool(_)
        | IrExprKind::Str(_)
        | IrExprKind::Var(_) => false,
    }
}

fn collect_called_user_fns_stmts(stmts: &[IrStmt], out: &mut HashSet<String>) {
    for stmt in stmts {
        match stmt {
            IrStmt::Let { value, .. } | IrStmt::Assign { value, .. } | IrStmt::Expr(value) => {
                collect_called_user_fns_expr(value, out);
            }
            IrStmt::AssignVecElem1To0 { index, value, .. } => {
                collect_called_user_fns_expr(index, out);
                collect_called_user_fns_expr(value, out);
            }
            IrStmt::AssignMatElem1To0 {
                row, col, value, ..
            } => {
                collect_called_user_fns_expr(row, out);
                collect_called_user_fns_expr(col, out);
                collect_called_user_fns_expr(value, out);
            }
            IrStmt::AssignMatCol1To0 { col, value, .. } => {
                collect_called_user_fns_expr(col, out);
                collect_called_user_fns_expr(value, out);
            }
            IrStmt::AssignMatRow1To0 { row, value, .. } => {
                collect_called_user_fns_expr(row, out);
                collect_called_user_fns_expr(value, out);
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_called_user_fns_expr(cond, out);
                collect_called_user_fns_stmts(then_body, out);
                collect_called_user_fns_stmts(else_body, out);
            }
            IrStmt::ForRange {
                start, end, body, ..
            } => {
                collect_called_user_fns_expr(start, out);
                collect_called_user_fns_expr(end, out);
                collect_called_user_fns_stmts(body, out);
            }
            IrStmt::While { cond, body } => {
                collect_called_user_fns_expr(cond, out);
                collect_called_user_fns_stmts(body, out);
            }
            IrStmt::Return(Some(e)) => collect_called_user_fns_expr(e, out),
            IrStmt::Return(None) | IrStmt::Break | IrStmt::Continue => {}
        }
    }
}

fn collect_called_user_fns_expr(expr: &IrExpr, out: &mut HashSet<String>) {
    match &expr.kind {
        IrExprKind::UserCall { func_name, args } => {
            out.insert(func_name.clone());
            for a in args {
                collect_called_user_fns_expr(a, out);
            }
        }
        IrExprKind::Neg(a)
        | IrExprKind::Not(a)
        | IrExprKind::CastF64(a)
        | IrExprKind::AsVecF64(a)
        | IrExprKind::UnaryMath { arg: a, .. }
        | IrExprKind::Reduce { arg: a, .. }
        | IrExprKind::ZerosVec(a)
        | IrExprKind::CumSum(a)
        | IrExprKind::Rev(a)
        | IrExprKind::Order { arg: a, .. }
        | IrExprKind::Sort { arg: a, .. }
        | IrExprKind::Which(a)
        | IrExprKind::IsNa(a)
        | IrExprKind::NaOmit(a)
        | IrExprKind::Scale { mat: a, .. }
        | IrExprKind::FieldAccess { target: a, .. }
        | IrExprKind::Dist { x: a, .. } => collect_called_user_fns_expr(a, out),
        IrExprKind::Binary { lhs, rhs, .. }
        | IrExprKind::BinaryMath { lhs, rhs, .. }
        | IrExprKind::Rep {
            value: lhs,
            times: rhs,
        }
        | IrExprKind::SeqRange {
            start: lhs,
            end: rhs,
        }
        | IrExprKind::IndexVec1To0 {
            target: lhs,
            index: rhs,
        }
        | IrExprKind::IndexVecByIdx1To0 {
            target: lhs,
            indices: rhs,
        }
        | IrExprKind::IndexVecByMask {
            target: lhs,
            mask: rhs,
        }
        | IrExprKind::IndexMatCol1To0 {
            target: lhs,
            col: rhs,
        }
        | IrExprKind::IndexMatRow1To0 {
            target: lhs,
            row: rhs,
        }
        | IrExprKind::IndexMatRows1To0 {
            target: lhs,
            rows: rhs,
        }
        | IrExprKind::IndexMatRowsByMask {
            target: lhs,
            mask: rhs,
        }
        | IrExprKind::IndexMatCols1To0 {
            target: lhs,
            cols: rhs,
        }
        | IrExprKind::Sweep {
            mat: lhs,
            stats: rhs,
            ..
        }
        | IrExprKind::LmFit { x: lhs, y: rhs }
        | IrExprKind::GlmFit { x: lhs, y: rhs, .. } => {
            collect_called_user_fns_expr(lhs, out);
            collect_called_user_fns_expr(rhs, out);
        }
        IrExprKind::Apply { mat, func, .. } => {
            collect_called_user_fns_expr(mat, out);
            collect_called_user_fns_stmts(&func.body, out);
            collect_called_user_fns_expr(&func.return_expr, out);
        }
        IrExprKind::Sapply { iter, func } => {
            collect_called_user_fns_expr(iter, out);
            collect_called_user_fns_stmts(&func.body, out);
            collect_called_user_fns_expr(&func.return_expr, out);
        }
        IrExprKind::StructInit { fields, .. } => {
            for (_, e) in fields {
                collect_called_user_fns_expr(e, out);
            }
        }
        IrExprKind::VecConcat(items) => {
            for it in items {
                collect_called_user_fns_expr(it, out);
            }
        }
        _ => {}
    }
}

fn propagate_uses_rng(functions: &mut [IrFunction]) {
    let mut rng_fns: HashSet<String> = functions
        .iter()
        .filter(|f| f.uses_rng)
        .map(|f| f.rust_name.clone())
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for f in functions.iter_mut() {
            if f.uses_rng {
                continue;
            }
            let mut called = HashSet::new();
            collect_called_user_fns_stmts(&f.body, &mut called);
            if let Some(re) = &f.return_expr {
                collect_called_user_fns_expr(re, &mut called);
            }
            if called.iter().any(|c| rng_fns.contains(c)) {
                f.uses_rng = true;
                rng_fns.insert(f.rust_name.clone());
                changed = true;
            }
        }
    }
}

/// Lower a parsed [`RModule`] into a typed [`IrModule`] using `trace` and `overrides`.
///
/// # Errors
///
/// Returns `Vec<SoR2Diagnostic>` if any hard error (`E001`–`E005`) occurs.
pub fn lower_to_ir(
    ast: &RModule,
    source: &str,
    trace: &TraceArtifact,
    overrides: &TypeOverrides,
) -> Result<IrModule, Vec<SoR2Diagnostic>> {
    Lowerer::new(source, &ast.filename, trace, overrides).lower_module(ast)
}
