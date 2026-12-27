//! Abstract Syntax Tree (AST) and expanded term structures for StatOxide formulas.
//!
//! Covers classical Wilkinson–Rogers algebra (`+`, `-`, `*`, `/`, `:`, `^`, `.`, `0`/`1`),
//! inline arithmetic `I(...)`, statistical transforms (`log`, `exp`, `sqrt`, `abs`, `center`,
//! `scale`, `poly`, `C`, `bs`, `ns`, `offset`, `L`, `D`), econometric multi-part extensions
//! (`| fe1 + fe2 | (endog ~ z1 + z2)`), and `lme4`-style mixed-effects terms
//! (`(1 + x | g)`, `(1 + x || g)`, `(1 | g1/g2)`).

use std::str::FromStr;

use indexmap::IndexSet;
use serde::{Deserialize, Serialize};
use so_core::{MissingPolicy, SoError, SoResult, TableView};

use crate::matrix::{DesignMatrix, materialize_formula, validate_formula_lossless_numeric_i64};
use crate::parser::{parse_formula, parse_multi_formula};

const fn default_true() -> bool {
    true
}

/// Binary arithmetic operator inside `I(...)` or transform arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArithOp {
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Division (`/`).
    Div,
    /// Exponentiation (`^`).
    Pow,
}

impl ArithOp {
    /// Human-readable operator symbol.
    #[must_use]
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Pow => "^",
        }
    }
}

/// Unary arithmetic operator inside `I(...)` or transform arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnaryArithOp {
    /// Numeric negation (`-x`).
    Neg,
    /// Natural logarithm (`log(x)`).
    Log,
    /// Exponential (`exp(x)`).
    Exp,
    /// Square root (`sqrt(x)`).
    Sqrt,
    /// Absolute value (`abs(x)`).
    Abs,
}

/// Scalar arithmetic expression tree evaluated elementwise on table rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
pub enum ArithExpr {
    /// Column reference by name.
    Var(String),
    /// Numeric floating-point literal.
    Literal(f64),
    /// Unary arithmetic/math operation.
    Unary {
        /// Unary operator.
        op: UnaryArithOp,
        /// Operand expression.
        expr: Box<ArithExpr>,
    },
    /// Binary arithmetic operation.
    Binary {
        /// Binary operator.
        op: ArithOp,
        /// Left operand.
        lhs: Box<ArithExpr>,
        /// Right operand.
        rhs: Box<ArithExpr>,
    },
}

impl ArithExpr {
    /// Collect all referenced column names in deterministic first-seen order.
    pub fn referenced_vars(&self, out: &mut IndexSet<String>) {
        match self {
            Self::Var(name) => {
                out.insert(name.clone());
            }
            Self::Literal(_) => {}
            Self::Unary { expr, .. } => expr.referenced_vars(out),
            Self::Binary { lhs, rhs, .. } => {
                lhs.referenced_vars(out);
                rhs.referenced_vars(out);
            }
        }
    }

    /// Deterministic human-readable representation used for column naming and transform keys.
    #[must_use]
    pub fn canonical_name(&self) -> String {
        match self {
            Self::Var(name) => name.clone(),
            Self::Literal(val) => {
                if val.fract() == 0.0 && val.abs() < 1e15 {
                    format!("{}", *val as i64)
                } else {
                    format!("{val}")
                }
            }
            Self::Unary { op, expr } => match op {
                UnaryArithOp::Neg => match expr.as_ref() {
                    Self::Binary { .. } => format!("-({})", expr.canonical_name()),
                    _ => format!("-{}", expr.canonical_name()),
                },
                UnaryArithOp::Log => format!("log({})", expr.canonical_name()),
                UnaryArithOp::Exp => format!("exp({})", expr.canonical_name()),
                UnaryArithOp::Sqrt => format!("sqrt({})", expr.canonical_name()),
                UnaryArithOp::Abs => format!("abs({})", expr.canonical_name()),
            },
            Self::Binary { op, lhs, rhs } => {
                let l = match lhs.as_ref() {
                    Self::Binary { op: lop, .. } if arith_prec(*lop) < arith_prec(*op) => {
                        format!("({})", lhs.canonical_name())
                    }
                    _ => lhs.canonical_name(),
                };
                let r = match rhs.as_ref() {
                    Self::Binary { op: rop, .. }
                        if arith_prec(*rop) < arith_prec(*op)
                            || (arith_prec(*rop) == arith_prec(*op)
                                && matches!(op, ArithOp::Sub | ArithOp::Div)) =>
                    {
                        format!("({})", rhs.canonical_name())
                    }
                    _ => rhs.canonical_name(),
                };
                if *op == ArithOp::Pow {
                    format!("{l}^{r}")
                } else {
                    format!("{l} {} {r}", op.symbol())
                }
            }
        }
    }
}

fn arith_prec(op: ArithOp) -> u8 {
    match op {
        ArithOp::Add | ArithOp::Sub => 1,
        ArithOp::Mul | ArithOp::Div => 2,
        ArithOp::Pow => 3,
    }
}

/// Reference level specification inside `C(var, Treatment, ref=...)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum ContrastRef {
    /// Zero-based index into the ordered factor levels.
    Index(usize),
    /// Explicit category level name.
    Level(String),
}

/// Parsed contrast specification inside `C(var, ...)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ContrastSpec {
    /// Treatment / dummy coding with an optional reference index or level label.
    Treatment {
        /// Reference level specification (defaults to `Index(0)`).
        reference: ContrastRef,
    },
    /// Zero-sum deviation coding (`Sum`).
    Sum,
    /// Reverse Helmert coding (`Helmert`).
    Helmert,
    /// Orthogonal polynomial contrast coding (`Poly`).
    Poly,
}

impl Default for ContrastSpec {
    fn default() -> Self {
        Self::Treatment {
            reference: ContrastRef::Index(0),
        }
    }
}

impl ContrastSpec {
    /// Canonical string representation for keys and diagnostics.
    #[must_use]
    pub fn canonical_name(&self) -> String {
        match self {
            Self::Treatment {
                reference: ContrastRef::Index(0),
            } => "Treatment".to_owned(),
            Self::Treatment {
                reference: ContrastRef::Index(idx),
            } => format!("Treatment, ref={idx}"),
            Self::Treatment {
                reference: ContrastRef::Level(lv),
            } => format!("Treatment, ref=\"{lv}\""),
            Self::Sum => "Sum".to_owned(),
            Self::Helmert => "Helmert".to_owned(),
            Self::Poly => "Poly".to_owned(),
        }
    }
}

/// Specification for `fixest`-style indicator/interaction factor
/// `i(factor_var, [var], [ref=...], [keep=...], [drop=...])`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IndicatorSpec {
    /// Categorical/discrete grouping variable name (`factor_var`).
    pub factor_var: String,
    /// Optional continuous interacting variable name (`var`).
    pub interact_var: Option<String>,
    /// Optional omitted reference level(s) (`ref=...`).
    #[serde(default)]
    pub ref_levels: Vec<String>,
    /// Optional allowlist of levels to keep (`keep=...`).
    #[serde(default)]
    pub keep_levels: Vec<String>,
    /// Optional denylist of levels to drop (`drop=...`).
    #[serde(default)]
    pub drop_levels: Vec<String>,
}

impl IndicatorSpec {
    /// Deterministic canonical representation used for transform keys and diagnostics.
    #[must_use]
    pub fn canonical_name(&self) -> String {
        let mut parts = vec![self.factor_var.clone()];
        if let Some(var) = &self.interact_var {
            parts.push(var.clone());
        }
        if !self.ref_levels.is_empty() {
            parts.push(format!("ref={}", format_level_arg(&self.ref_levels)));
        }
        if !self.keep_levels.is_empty() {
            parts.push(format!("keep={}", format_level_arg(&self.keep_levels)));
        }
        if !self.drop_levels.is_empty() {
            parts.push(format!("drop={}", format_level_arg(&self.drop_levels)));
        }
        format!("i({})", parts.join(", "))
    }

    /// Collect all table column names referenced by this indicator specification.
    pub fn referenced_vars(&self, out: &mut IndexSet<String>) {
        out.insert(self.factor_var.clone());
        if let Some(var) = &self.interact_var {
            out.insert(var.clone());
        }
    }
}

fn format_single_level(lv: &str) -> String {
    if lv.parse::<i64>().is_ok() {
        lv.to_owned()
    } else {
        format!("{lv:?}")
    }
}

fn format_level_arg(levels: &[String]) -> String {
    if levels.len() == 1 {
        format_single_level(&levels[0])
    } else {
        let items: Vec<String> = levels.iter().map(|lv| format_single_level(lv)).collect();
        format!("c({})", items.join(", "))
    }
}

/// Parsed specification for `sunab(cohort, period, [ref_p = -1], [ref_c = ...], [att = false])`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SunAbSpec {
    /// Treatment adoption cohort column name.
    pub cohort_var: String,
    /// Calendar period column name.
    pub period_var: String,
    /// Omitted reference relative period(s) `e = period - cohort` (defaults to `[-1]`).
    pub ref_p: Vec<i64>,
    /// Optional explicit never-treated cohort value(s) (empty means auto-detect).
    #[serde(default)]
    pub ref_c: Vec<i64>,
    /// Whether to aggregate all post-treatment (`e >= 0`) effects into a single ATT.
    #[serde(default)]
    pub att: bool,
}

impl SunAbSpec {
    /// Deterministic canonical representation used for transform keys and diagnostics.
    #[must_use]
    pub fn canonical_name(&self) -> String {
        let mut parts = vec![self.cohort_var.clone(), self.period_var.clone()];
        if self.ref_p.as_slice() != [-1] {
            parts.push(format!("ref_p={}", format_i64_arg(&self.ref_p)));
        }
        if !self.ref_c.is_empty() {
            parts.push(format!("ref_c={}", format_i64_arg(&self.ref_c)));
        }
        if self.att {
            parts.push("att=true".to_owned());
        }
        format!("sunab({})", parts.join(", "))
    }

    /// Collect all table column names referenced by this `sunab` specification.
    pub fn referenced_vars(&self, out: &mut IndexSet<String>) {
        out.insert(self.cohort_var.clone());
        out.insert(self.period_var.clone());
    }
}

fn format_i64_arg(vals: &[i64]) -> String {
    if vals.len() == 1 {
        vals[0].to_string()
    } else {
        let items: Vec<String> = vals.iter().map(i64::to_string).collect();
        format!("c({})", items.join(", "))
    }
}

/// Atomic predictor or response factor inside a formula term.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
pub enum Factor {
    /// Direct column reference (`x`).
    Var(String),
    /// Dot wildcard (`.`) expanding to all remaining table columns.
    Dot,
    /// Protected arithmetic expression (`I(expr)`).
    Identity(ArithExpr),
    /// Natural logarithm (`log(expr)`).
    Log(ArithExpr),
    /// Exponential (`exp(expr)`).
    Exp(ArithExpr),
    /// Square root (`sqrt(expr)`).
    Sqrt(ArithExpr),
    /// Absolute value (`abs(expr)`).
    Abs(ArithExpr),
    /// Stateful mean-centering (`center(expr)`).
    Center(ArithExpr),
    /// Stateful z-score standardization (`scale(expr)`).
    Scale(ArithExpr),
    /// Stateful orthogonal (or raw) polynomial basis (`poly(expr, degree, raw=false)`).
    Poly {
        /// Underlying numeric expression.
        expr: ArithExpr,
        /// Polynomial degree ($\ge 1$).
        degree: usize,
        /// If `true`, emit raw powers `[x, x^2, ..., x^degree]`; if `false`, orthonormal polynomials.
        raw: bool,
    },
    /// Explicit categorical encoding (`C(var, ...)`).
    Categorical {
        /// Variable name.
        var: String,
        /// Contrast specification.
        contrast: ContrastSpec,
    },
    /// Stateful B-spline basis (`bs(expr, df, degree, intercept)`).
    BSpline {
        /// Underlying numeric expression.
        expr: ArithExpr,
        /// Output degrees of freedom.
        df: usize,
        /// Spline polynomial degree (default `3`).
        degree: usize,
        /// Whether to retain the intercept-spanning first basis column (default `false`).
        include_intercept: bool,
    },
    /// Stateful Natural Cubic Spline basis (`ns(expr, df, intercept)`).
    NaturalSpline {
        /// Underlying numeric expression.
        expr: ArithExpr,
        /// Output degrees of freedom.
        df: usize,
        /// Whether the constant intercept is included in the spline span (default `false`).
        include_intercept: bool,
    },
    /// Time-series lag operator (`L(var, k)`).
    Lag {
        /// Variable name.
        var: String,
        /// Lag order ($\ge 1$).
        k: usize,
    },
    /// Time-series iterated difference operator (`D(var, k)`).
    Diff {
        /// Variable name.
        var: String,
        /// Difference order ($\ge 1$).
        k: usize,
    },
    /// `fixest`-style treatment/indicator interaction
    /// (`i(factor_var, [var], [ref=...], [keep=...], [drop=...])`).
    Indicator(IndicatorSpec),
    /// Sun–Abraham (2021) interaction-weighted event-study specification
    /// (`sunab(cohort, period, [ref_p = -1], [ref_c = ...], [att = false])`).
    SunAb(SunAbSpec),
}

impl Factor {
    /// Deterministic canonical label used for column prefixes, keys, and Wilkinson deduplication.
    #[must_use]
    pub fn canonical_name(&self) -> String {
        match self {
            Self::Var(name) => name.clone(),
            Self::Dot => ".".to_owned(),
            Self::Identity(e) => format!("I({})", e.canonical_name()),
            Self::Log(e) => format!("log({})", e.canonical_name()),
            Self::Exp(e) => format!("exp({})", e.canonical_name()),
            Self::Sqrt(e) => format!("sqrt({})", e.canonical_name()),
            Self::Abs(e) => format!("abs({})", e.canonical_name()),
            Self::Center(e) => format!("center({})", e.canonical_name()),
            Self::Scale(e) => format!("scale({})", e.canonical_name()),
            Self::Poly { expr, degree, raw } => {
                if *raw {
                    format!("poly({}, {degree}, raw=true)", expr.canonical_name())
                } else {
                    format!("poly({}, {degree})", expr.canonical_name())
                }
            }
            Self::Categorical { var, contrast } => match contrast {
                ContrastSpec::Treatment {
                    reference: ContrastRef::Index(0),
                } => format!("C({var})"),
                _ => format!("C({var}, {})", contrast.canonical_name()),
            },
            Self::BSpline {
                expr,
                df,
                degree,
                include_intercept,
            } => {
                if *degree == 3 && !*include_intercept {
                    format!("bs({}, {df})", expr.canonical_name())
                } else if !*include_intercept {
                    format!("bs({}, {df}, degree={degree})", expr.canonical_name())
                } else {
                    format!(
                        "bs({}, {df}, degree={degree}, intercept=true)",
                        expr.canonical_name()
                    )
                }
            }
            Self::NaturalSpline {
                expr,
                df,
                include_intercept,
            } => {
                if *include_intercept {
                    format!("ns({}, {df}, intercept=true)", expr.canonical_name())
                } else {
                    format!("ns({}, {df})", expr.canonical_name())
                }
            }
            Self::Lag { var, k } => format!("L({var}, {k})"),
            Self::Diff { var, k } => format!("D({var}, {k})"),
            Self::Indicator(spec) => spec.canonical_name(),
            Self::SunAb(spec) => spec.canonical_name(),
        }
    }

    /// Collect all table column names referenced by this factor.
    pub fn referenced_vars(&self, out: &mut IndexSet<String>) {
        match self {
            Self::Var(v)
            | Self::Categorical { var: v, .. }
            | Self::Lag { var: v, .. }
            | Self::Diff { var: v, .. } => {
                out.insert(v.clone());
            }
            Self::Dot => {}
            Self::Indicator(spec) => spec.referenced_vars(out),
            Self::SunAb(spec) => spec.referenced_vars(out),
            Self::Identity(e)
            | Self::Log(e)
            | Self::Exp(e)
            | Self::Sqrt(e)
            | Self::Abs(e)
            | Self::Center(e)
            | Self::Scale(e)
            | Self::Poly { expr: e, .. }
            | Self::BSpline { expr: e, .. }
            | Self::NaturalSpline { expr: e, .. } => e.referenced_vars(out),
        }
    }
}

/// An expanded main-effect (`factors.len() == 1`) or interaction (`factors.len() >= 2`) term.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Term {
    /// Ordered unique factors participating in this term.
    pub factors: Vec<Factor>,
}

impl Term {
    /// Construct a single-factor main-effect term.
    #[must_use]
    pub fn single(factor: Factor) -> Self {
        Self {
            factors: vec![factor],
        }
    }

    /// Interaction order (1 for main effects, 2 for two-way interactions, etc.).
    #[must_use]
    pub fn order(&self) -> usize {
        self.factors.len()
    }

    /// Canonical display name formed by joining factor labels with `:`.
    #[must_use]
    pub fn name(&self) -> String {
        self.factors
            .iter()
            .map(Factor::canonical_name)
            .collect::<Vec<_>>()
            .join(":")
    }

    /// Order-independent canonical key for Wilkinson–Rogers set equality (`a:b == b:a`).
    #[must_use]
    pub fn canonical_set_key(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.factors.iter().map(Factor::canonical_name).collect();
        keys.sort();
        keys.dedup();
        keys
    }

    /// Form the Wilkinson–Rogers interaction `self : other` with idempotence (`a:a == a`).
    #[must_use]
    pub fn interact(&self, other: &Self) -> Self {
        let mut seen: IndexSet<String> = IndexSet::new();
        let mut factors = Vec::with_capacity(self.factors.len() + other.factors.len());
        for f in self.factors.iter().chain(other.factors.iter()) {
            let key = f.canonical_name();
            if seen.insert(key) {
                factors.push(f.clone());
            }
        }
        Self { factors }
    }

    /// Collect all table column names referenced by this term.
    pub fn referenced_vars(&self, out: &mut IndexSet<String>) {
        for f in &self.factors {
            f.referenced_vars(out);
        }
    }
}

/// Unexpanded formula expression AST retained internally for deferred `.` wildcard expansion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
pub(crate) enum FormulaExpr {
    Empty,
    Intercept(bool),
    Atom(Factor),
    Offset(ArithExpr),
    RandomEffect {
        lhs: Box<FormulaExpr>,
        group: Box<FormulaExpr>,
        correlated: bool,
    },
    UnaryMinus(Box<FormulaExpr>),
    Add(Box<FormulaExpr>, Box<FormulaExpr>),
    Sub(Box<FormulaExpr>, Box<FormulaExpr>),
    Cross(Box<FormulaExpr>, Box<FormulaExpr>),
    Nest(Box<FormulaExpr>, Box<FormulaExpr>),
    Interact(Box<FormulaExpr>, Box<FormulaExpr>),
    Power(Box<FormulaExpr>, usize),
}

impl FormulaExpr {
    pub(crate) fn contains_dot(&self) -> bool {
        match self {
            Self::Atom(Factor::Dot) => true,
            Self::Empty | Self::Intercept(_) | Self::Atom(_) | Self::Offset(_) => false,
            Self::RandomEffect { lhs, group, .. } => lhs.contains_dot() || group.contains_dot(),
            Self::UnaryMinus(e) | Self::Power(e, _) => e.contains_dot(),
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Cross(a, b)
            | Self::Nest(a, b)
            | Self::Interact(a, b) => a.contains_dot() || b.contains_dot(),
        }
    }

    pub(crate) fn substitute_dot(&self, dot_replacement: &FormulaExpr) -> Self {
        match self {
            Self::Atom(Factor::Dot) => dot_replacement.clone(),
            Self::Empty | Self::Intercept(_) | Self::Atom(_) | Self::Offset(_) => self.clone(),
            Self::RandomEffect {
                lhs,
                group,
                correlated,
            } => Self::RandomEffect {
                lhs: Box::new(lhs.substitute_dot(dot_replacement)),
                group: Box::new(group.substitute_dot(dot_replacement)),
                correlated: *correlated,
            },
            Self::UnaryMinus(e) => Self::UnaryMinus(Box::new(e.substitute_dot(dot_replacement))),
            Self::Power(e, deg) => Self::Power(Box::new(e.substitute_dot(dot_replacement)), *deg),
            Self::Add(a, b) => Self::Add(
                Box::new(a.substitute_dot(dot_replacement)),
                Box::new(b.substitute_dot(dot_replacement)),
            ),
            Self::Sub(a, b) => Self::Sub(
                Box::new(a.substitute_dot(dot_replacement)),
                Box::new(b.substitute_dot(dot_replacement)),
            ),
            Self::Cross(a, b) => Self::Cross(
                Box::new(a.substitute_dot(dot_replacement)),
                Box::new(b.substitute_dot(dot_replacement)),
            ),
            Self::Nest(a, b) => Self::Nest(
                Box::new(a.substitute_dot(dot_replacement)),
                Box::new(b.substitute_dot(dot_replacement)),
            ),
            Self::Interact(a, b) => Self::Interact(
                Box::new(a.substitute_dot(dot_replacement)),
                Box::new(b.substitute_dot(dot_replacement)),
            ),
        }
    }
}

/// High-dimensional fixed-effect dimension parsed from the `| fe1 + fe2` part.
///
/// Supports plain and interacted dimensions (`firm`, `firm:year`, `firm^year`),
/// varying slopes with group intercept (`firm[z1, z2]`, `include_intercept = true`),
/// and slope-only fixed effects (`firm[[z1, z2]]`, `include_intercept = false`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FixedEffectTerm {
    /// One column name (`["firm"]`) or interacted columns (`["firm", "year"]`).
    pub vars: Vec<String>,
    /// Whether this dimension absorbs a group-level intercept (`true` for `firm` and `firm[z]`,
    /// `false` for slope-only `firm[[z]]`).
    #[serde(default = "default_true")]
    pub include_intercept: bool,
    /// Continuous varying-slope variable names attached to this dimension (empty for intercept-only FE).
    #[serde(default)]
    pub slope_vars: Vec<String>,
}

impl FixedEffectTerm {
    /// Construct a plain intercept-only fixed-effect dimension.
    #[must_use]
    pub fn intercept_only(vars: Vec<String>) -> Self {
        Self {
            vars,
            include_intercept: true,
            slope_vars: Vec::new(),
        }
    }

    /// Construct a fixed-effect dimension with continuous varying slopes.
    #[must_use]
    pub fn with_slopes(
        vars: Vec<String>,
        include_intercept: bool,
        slope_vars: Vec<String>,
    ) -> Self {
        Self {
            vars,
            include_intercept,
            slope_vars,
        }
    }

    /// Grouping dimension name joined with `:` (excluding any slope brackets).
    #[must_use]
    pub fn group_name(&self) -> String {
        self.vars.join(":")
    }

    /// Return `true` if this fixed-effect dimension carries continuous varying slopes.
    #[must_use]
    pub fn has_slopes(&self) -> bool {
        !self.slope_vars.is_empty()
    }

    /// Display name preserving `:` for interactions and `[...]` / `[[...]]` for slopes.
    #[must_use]
    pub fn name(&self) -> String {
        let base = self.group_name();
        if self.slope_vars.is_empty() {
            base
        } else if self.include_intercept {
            format!("{base}[{}]", self.slope_vars.join(", "))
        } else {
            format!("{base}[[{}]]", self.slope_vars.join(", "))
        }
    }

    /// Collect all grouping and slope column names referenced by this fixed-effect dimension.
    pub fn referenced_vars(&self, out: &mut IndexSet<String>) {
        for v in &self.vars {
            out.insert(v.clone());
        }
        for s in &self.slope_vars {
            out.insert(s.clone());
        }
    }
}

/// Instrumental variables block parsed from `| (endog ~ z1 + z2)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IvSpec {
    /// Endogenous regressor terms (no intercept).
    pub endog: Vec<Term>,
    /// Excluded instrument terms (no intercept).
    pub instruments: Vec<Term>,
}

/// Mixed-effects random-effect term parsed from `lme4` syntax `(lhs | group)` or `(lhs || group)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RandomEffectTerm {
    /// Whether this random-effects block includes a random intercept.
    pub has_intercept: bool,
    /// Random-slope terms in this block.
    pub terms: Vec<Term>,
    /// Grouping variable(s) (length 1 for `group`, length $\ge 2$ for nested/interacted `g1:g2`).
    pub group_vars: Vec<String>,
    /// Whether the random-effects covariance block is correlated (`|` = `true`, `||` split = `false`).
    pub correlated: bool,
}

impl RandomEffectTerm {
    /// Display name of the grouping factor joined with `:`.
    #[must_use]
    pub fn group_name(&self) -> String {
        self.group_vars.join(":")
    }
}

/// Parsed and algebraically expanded statistical model formula.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Formula {
    /// Original formula source string.
    pub raw: String,
    /// Optional left-hand side response factor (`None` for one-sided `~ ...` formulas).
    pub lhs: Option<Factor>,
    /// Whether the main design matrix includes an `(Intercept)` column.
    ///
    /// Defaults to `true` for standard/IV/mixed formulas unless suppressed (`0 + ...` or `- 1`),
    /// and defaults to `false` when absorbed fixed effects (`fe_terms`) are present.
    pub has_intercept: bool,
    /// Algebraically expanded main-part predictor terms, stably ordered by interaction order.
    pub terms: Vec<Term>,
    /// High-dimensional fixed-effects dimensions from the `| fe1 + fe2` part.
    pub fe_terms: Vec<FixedEffectTerm>,
    /// Optional instrumental-variables specification from `| (endog ~ z1 + z2)`.
    pub iv: Option<IvSpec>,
    /// Expanded `lme4`-style mixed-effects random-effect blocks.
    pub random_effects: Vec<RandomEffectTerm>,
    /// Offset arithmetic expressions (summed if multiple `offset(...)` terms appear).
    pub offsets: Vec<ArithExpr>,
    /// Retained main-part AST enabling exact `.` wildcard expansion (`y ~ . - x1`, `y ~ .^2`).
    pub(crate) main_rhs_ast: FormulaExpr,
}

impl Formula {
    /// Lex, parse, and algebraically expand a formula string.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::FormulaError`] with a column position on syntax or semantic errors.
    pub fn parse(input: &str) -> SoResult<Self> {
        parse_formula(input)
    }

    /// Lex, parse, and expand a multi-estimation `fixest`-style formula string supporting
    /// multi-LHS (`y1 + y2 ~ ...`, `c(y1, y2) ~ ...`, `sw(y1, y2) ~ ...`) and stepwise
    /// RHS / FE macros (`sw`, `sw0`, `csw`, `csw0`).
    ///
    /// Expands deterministically in `(fe_branch) × (lhs) × (rhs_branch)` Cartesian order.
    /// Preserves `I(y1 + y2) ~ ...` as a single scalar arithmetic sum response.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::FormulaError`] on syntax errors, nested or duplicated stepwise macros,
    /// or invalid multi-LHS expressions.
    pub fn parse_multi(input: &str) -> SoResult<MultiFormula> {
        parse_multi_formula(input)
    }

    /// Return `true` if the formula contains a `.` wildcard requiring table-time expansion.
    #[must_use]
    pub fn contains_dot(&self) -> bool {
        self.main_rhs_ast.contains_dot()
    }

    /// Return the canonical names of all expanded main-part terms.
    #[must_use]
    pub fn term_names(&self) -> Vec<String> {
        self.terms.iter().map(Term::name).collect()
    }

    /// Materialize this formula against a zero-copy [`TableView`] into a [`DesignMatrix`]
    /// and stateful [`crate::matrix::FormulaEncoding`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if referenced columns are missing, types are incompatible,
    /// missing values violate `missing`, or basis transforms are degenerate.
    pub fn materialize(
        &self,
        table: &TableView<'_>,
        missing: MissingPolicy,
    ) -> SoResult<DesignMatrix> {
        materialize_formula(self, table, missing)
    }

    /// Verify that every [`so_core::ColumnView::I64`] column referenced numerically by `lhs`
    /// or non-categorical main-part `terms` (including `.` wildcard expansion) lies within
    /// the lossless IEEE-754 `f64` integer range `|v| <= 2^53`.
    ///
    /// Columns referenced solely via absorbed fixed effects (`| fe`) or explicit categorical
    /// terms (`C(...)`) use exact integer labels and remain unrestricted across the full
    /// 64-bit `i64` range.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any numerically evaluated `i64` column contains a
    /// value with `|v| > 2^53`, or propagates wildcard expansion errors.
    pub fn validate_lossless_numeric_i64(
        &self,
        context: &str,
        table: &TableView<'_>,
    ) -> SoResult<()> {
        validate_formula_lossless_numeric_i64(self, context, table)
    }
}

impl FromStr for Formula {
    type Err = SoError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// One expanded single-model specification inside a [`MultiFormula`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiFormulaSpec {
    /// Expanded single-model [`Formula`] ready for materialization and estimation.
    pub formula: Formula,
    /// Human-readable LHS label (e.g., `"y1"`, `"I(y1 + y2)"`, or `""` for one-sided formulas).
    pub lhs_label: String,
    /// Human-readable RHS stepwise branch label (e.g., `"∅"`, `"x2"`, `"x2 + x3"`, or `""`
    /// when no RHS stepwise macro is present).
    pub rhs_step_label: String,
    /// Human-readable FE stepwise branch label (e.g., `"∅"`, `"f1"`, `"f1 + f2"`, or `""`
    /// when no FE stepwise macro is present).
    pub fe_step_label: String,
    /// Zero-based index of the FE branch (`0..fe_step_labels.len()`).
    pub fe_branch_idx: usize,
    /// Zero-based index of the LHS response (`0..lhs_labels.len()`).
    pub lhs_idx: usize,
    /// Zero-based index of the RHS branch (`0..rhs_step_labels.len()`).
    pub rhs_branch_idx: usize,
}

/// Parsed and expanded multi-estimation formula returned by [`Formula::parse_multi`].
///
/// Expands multi-LHS (`y1 + y2`, `c(y1, y2)`, `sw(y1, y2)`) and stepwise RHS/FE macros
/// (`sw`, `sw0`, `csw`, `csw0`) in deterministic `(fe_branch) × (lhs) × (rhs_branch)`
/// Cartesian order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiFormula {
    /// Original unexpanded multi-formula source string.
    pub raw: String,
    /// Expanded LHS labels in order.
    pub lhs_labels: Vec<String>,
    /// Expanded RHS stepwise branch labels in order (`[""]` when no RHS stepwise macro).
    pub rhs_step_labels: Vec<String>,
    /// Expanded FE stepwise branch labels in order (`[""]` when no FE stepwise macro).
    pub fe_step_labels: Vec<String>,
    /// Expanded single-model specifications in `(fe_branch) × (lhs) × (rhs_branch)` order.
    pub specs: Vec<MultiFormulaSpec>,
}

impl MultiFormula {
    /// Number of expanded single-model specifications.
    #[must_use]
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    /// Return `true` if this multi-formula contains zero specifications.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    /// Borrow an iterator over the expanded [`MultiFormulaSpec`] entries.
    pub fn iter(&self) -> std::slice::Iter<'_, MultiFormulaSpec> {
        self.specs.iter()
    }

    /// Borrow all expanded [`Formula`] specifications in canonical Cartesian order.
    #[must_use]
    pub fn formulas(&self) -> Vec<&Formula> {
        self.specs.iter().map(|s| &s.formula).collect()
    }
}
