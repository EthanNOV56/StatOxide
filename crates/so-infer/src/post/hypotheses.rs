//! Nonlinear parameter hypothesis testing (`hypotheses`) and Schuirmann TOST equivalence
//! testing using a safe recursive-descent AST and exact forward-mode [`so_autodiff::Dual`]
//! Jacobians.
//!
//! Implements ADR-006 §1.5:
//! - Zero `eval` or regex: bounded recursive-descent parser (`MAX_DEPTH = 64`, `MAX_TOKENS = 4096`).
//! - Supports `+`, `-`, `*`, `/`, right-associative `^`, unary `+`/`-`, named parameters
//!   (including `(Intercept)`, interaction names `treat:x`, and backticked `` `C(reg)[T.w]` ``),
//!   1-based positional aliases `b1..=b{p}` (rejecting `b0` and unknown names), and smooth
//!   elementary/statistical unary functions (`exp`, `expm1`, `log`/`ln`, `log1p`, `sqrt`,
//!   `expit`/`plogis`, `logit`/`qlogis`, `softplus`, `norm_cdf`/`pnorm`, `sin`, `cos`, `tan`,
//!   `tanh`, `atan`, `abs`).
//! - Refuses discontinuous functions (`sign`, `floor`, `ceil`, `round`, `trunc`, `ifelse`) at
//!   parse time and non-differentiable kinks (`abs(0)`, `sqrt(0)`, `u^p` with `p < 1` at `0`)
//!   at evaluation time with [`SoError::InvalidInput`].
//! - Refuses singular Jacobians ($\nabla r_k(\hat{\theta}) = 0$) and linearly redundant joint
//!   constraints ($\operatorname{rank}(J_r \hat{V}_\theta J_r^\top) < q$) with
//!   [`SoError::SingularMatrix`].

use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use so_autodiff::Dual;
use so_core::{ConfInt, SoError, SoResult, VcovKind, WeightKind};
use so_dist::{ChiSquared, ContinuousDist, FisherF};
use so_linalg::{Mat, invert_symmetric_spd, mat_mul, mat_mul_t, quad_form, symmetrize};

use crate::posterior::{PosteriorDrawPlan, PosteriorEstimate};

use super::{
    HypothesisTarget, InferenceDist, TostResult, compute_wald_inference, validate_hypothesis_target,
};

const MAX_TOKENS: usize = 4096;
const MAX_DEPTH: usize = 64;

/// Configuration options for [`hypotheses`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HypothesisOptions {
    /// Confidence interval coverage level in `(0, 1)` (default `0.95`).
    pub conf_level: f64,
    /// Reference distribution (`None` defaults to [`InferenceDist::Normal`]).
    pub dist: Option<InferenceDist>,
    /// Optional Schuirmann TOST equivalence bounds `(low, high)` (`low < high`).
    pub equivalence: Option<(f64, f64)>,
}

impl Default for HypothesisOptions {
    fn default() -> Self {
        Self {
            conf_level: 0.95,
            dist: None,
            equivalence: None,
        }
    }
}

impl HypothesisOptions {
    /// Create default [`HypothesisOptions`] (`conf_level = 0.95`, `Normal`, no TOST).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set confidence level in `(0, 1)`.
    #[must_use]
    pub fn with_conf_level(mut self, conf_level: f64) -> Self {
        self.conf_level = conf_level;
        self
    }

    /// Set reference distribution (`Normal` or `StudentT(df)`).
    #[must_use]
    pub fn with_dist(mut self, dist: InferenceDist) -> Self {
        self.dist = Some(dist);
        self
    }

    /// Set Schuirmann TOST equivalence bounds `(low, high)`.
    #[must_use]
    pub fn with_equivalence(mut self, low: f64, high: f64) -> Self {
        self.equivalence = Some((low, high));
        self
    }
}

/// Univariate result row for a single hypothesis constraint $r_k(\theta) = \text{lhs} - \text{rhs}$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HypothesisRow {
    /// Original constraint expression string.
    pub expression: String,
    /// Point estimate $r_k(\hat{\theta}) = \text{lhs}(\hat{\theta}) - \text{rhs}(\hat{\theta})$.
    pub estimate: f64,
    /// Delta-method standard error $\sqrt{(J_r \hat{V}_\theta J_r^\top)_{kk}}$.
    pub std_error: f64,
    /// Test statistic (`z` or `t`).
    pub statistic: f64,
    /// Two-sided p-value against $r_k(\theta) = 0$.
    pub p_value: f64,
    /// Confidence interval for $r_k(\theta)$.
    pub conf_int: ConfInt,
    /// Optional Schuirmann TOST equivalence test result.
    pub equivalence: Option<TostResult>,
}

/// Multivariate joint Wald $\chi^2_q$ or $F_{q, \nu}$ test across all $q$ constraints.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JointWaldTest {
    /// Joint Wald statistic ($W = r^\top V_r^{-1} r$ for $\chi^2_q$, or $W / q$ for $F_{q, \nu}$).
    pub statistic: f64,
    /// Upper-tail p-value.
    pub p_value: f64,
    /// Numerator degrees of freedom ($q$).
    pub df_num: f64,
    /// Denominator degrees of freedom (`Some(nu)` for $F_{q, \nu}$, `None` for $\chi^2_q$).
    pub df_denom: Option<f64>,
    /// `true` for $F$-test (`InferenceDist::StudentT`), `false` for $\chi^2$-test (`Normal`).
    pub is_f_test: bool,
}

/// Complete output of [`hypotheses`]: individual rows, joint Wald test, and exact Jacobian/VCOV.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HypothesisResult {
    /// Univariate hypothesis test rows aligned with the input expressions.
    pub rows: Vec<HypothesisRow>,
    /// Joint multivariate Wald $\chi^2_q$ or $F_{q, \nu}$ test across all $q$ constraints.
    pub joint: JointWaldTest,
    /// Exact constraint Jacobian $J_r \in \mathbb{R}^{q \times p}$.
    pub jacobian: Mat<f64>,
    /// Symmetrized constraint covariance $V_r = J_r \hat{V}_\theta J_r^\top \in \mathbb{R}^{q \times q}$.
    pub vcov: Mat<f64>,
    /// Reference distribution used.
    pub dist: InferenceDist,
    /// Active model VCOV kind.
    pub vcov_kind: VcovKind,
    /// Active model weight kind.
    pub weight_kind: WeightKind,
}

impl fmt::Display for HypothesisResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "HypothesisResult (q={}, joint_stat={:.4}, joint_p={:.4e})",
            self.rows.len(),
            self.joint.statistic,
            self.joint.p_value
        )?;
        for row in &self.rows {
            writeln!(
                f,
                "  {}: est={:.6}, se={:.6}, stat={:.4}, p={:.4e}, CI=[{:.6}, {:.6}]",
                row.expression,
                row.estimate,
                row.std_error,
                row.statistic,
                row.p_value,
                row.conf_int.lower,
                row.conf_int.upper
            )?;
        }
        Ok(())
    }
}

/// Test one or more linear or nonlinear parameter hypotheses $g_k(\theta) = c_k$ using exact
/// forward-mode [`Dual`] Jacobians, multivariate Wald $\chi^2 / F$ inference, and optional
/// Schuirmann TOST equivalence testing.
///
/// # Errors
///
/// - [`SoError::InvalidInput`] if `expressions` is empty, references an unknown parameter or
///   `b0` / out-of-range `b{k}`, uses a discontinuous function (`sign`/`floor`/etc.), hits a
///   domain boundary (`log(<=0)`, division by zero, `abs(0)` kink), has invalid TOST bounds
///   (`low >= high`), or uses `Weights::Sampling + VcovKind::Homoskedastic`.
/// - [`SoError::FormulaError`] on malformed syntax or depth/token limits.
/// - [`SoError::SingularMatrix`] if the model is rank-deficient, any constraint has zero
///   gradient ($\nabla r_k(\hat{\theta}) = 0$), or constraints are linearly redundant
///   ($\operatorname{rank}(J_r \hat{V}_\theta J_r^\top) < q$).
pub fn hypotheses<T: HypothesisTarget + ?Sized>(
    target: &T,
    expressions: &[&str],
    options: &HypothesisOptions,
) -> SoResult<HypothesisResult> {
    let vcov = validate_hypothesis_target(target, "hypotheses")?;
    if expressions.is_empty() {
        return Err(SoError::InvalidInput(
            "hypotheses requires at least one constraint expression".to_owned(),
        ));
    }
    let dist = options.dist.unwrap_or(InferenceDist::Normal);
    dist.validate()?;

    let params = target.params();
    let names = target.param_names();
    let p = params.len();
    let q = expressions.len();

    let name_map: HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(idx, s)| (s.as_str(), idx))
        .collect();

    let mut asts = Vec::with_capacity(q);
    for &expr_str in expressions {
        asts.push(parse_constraint(expr_str, &name_map, names)?);
    }

    // Evaluate discrepancy vector r(theta_hat) and exact Jacobian J_r (q x p) via p forward Dual passes.
    let mut r_vec = vec![0.0_f64; q];
    let mut jac = Mat::<f64>::zeros(q, p);
    let mut dual_params = vec![Dual::constant(0.0); p];

    for j in 0..p {
        for k in 0..p {
            dual_params[k] = if k == j {
                Dual::variable(params[k])
            } else {
                Dual::constant(params[k])
            };
        }
        for (row_k, ast) in asts.iter().enumerate() {
            let d = eval_expr_dual(ast, &dual_params)?;
            if j == 0 {
                r_vec[row_k] = d.val;
            }
            jac[(row_k, j)] = d.deriv;
        }
    }

    // Verify every constraint has a non-zero gradient (refuse ∇r_k = 0 with SingularMatrix).
    for row_k in 0..q {
        let mut row_max = 0.0_f64;
        for j in 0..p {
            row_max = row_max.max(jac[(row_k, j)].abs());
        }
        if row_max == 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "hypothesis `{}` has identically zero gradient at the parameter estimate",
                expressions[row_k]
            )));
        }
    }

    // Form V_r = J_r V_theta J_r^T and invert via strict equilibrated SPD Cholesky.
    let jv = mat_mul(jac.as_ref(), vcov)?;
    let mut v_r = mat_mul_t(jv.as_ref(), jac.as_ref())?;
    symmetrize(&mut v_r)?;

    let v_r_inv = invert_symmetric_spd(v_r.as_ref(), "hypotheses Wald covariance")?;

    let mut rows = Vec::with_capacity(q);
    for (row_k, &expr_str) in expressions.iter().enumerate() {
        let var_k = v_r[(row_k, row_k)];
        if !var_k.is_finite() || var_k <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "hypothesis `{expr_str}` has non-positive variance ({var_k})"
            )));
        }
        let se = var_k.sqrt();
        let est = r_vec[row_k];
        let (stat, p_val, conf_int, equivalence) =
            compute_wald_inference(est, se, 0.0, options.conf_level, dist, options.equivalence)?;
        rows.push(HypothesisRow {
            expression: expr_str.to_owned(),
            estimate: est,
            std_error: se,
            statistic: stat,
            p_value: p_val,
            conf_int,
            equivalence,
        });
    }

    // Joint Wald statistic W = r^T V_r^{-1} r with scale-relative roundoff tolerance.
    let raw_w = quad_form(&r_vec, v_r_inv.as_ref())?;
    let scale_w: f64 = (0..q)
        .map(|k| r_vec[k] * r_vec[k] * v_r_inv[(k, k)].abs())
        .sum();
    let tol_w = 1e-9 * scale_w;
    if !raw_w.is_finite() || raw_w < -tol_w || (scale_w == 0.0 && raw_w < 0.0) {
        return Err(SoError::NumericalInstability(format!(
            "hypotheses joint Wald statistic is invalid ({raw_w})"
        )));
    }
    let w = raw_w.max(0.0);
    let q_f64 = q as f64;
    let joint = match dist {
        InferenceDist::Normal => {
            let p_val = ChiSquared::new(q_f64)?.sf(w).clamp(0.0, 1.0);
            JointWaldTest {
                statistic: w,
                p_value: p_val,
                df_num: q_f64,
                df_denom: None,
                is_f_test: false,
            }
        }
        InferenceDist::StudentT(df) => {
            let f_stat = w / q_f64;
            let p_val = FisherF::new(q_f64, df)?.sf(f_stat).clamp(0.0, 1.0);
            JointWaldTest {
                statistic: f_stat,
                p_value: p_val,
                df_num: q_f64,
                df_denom: Some(df),
                is_f_test: true,
            }
        }
    };

    Ok(HypothesisResult {
        rows,
        joint,
        jacobian: jac,
        vcov: v_r,
        dist,
        vcov_kind: target.vcov_kind(),
        weight_kind: target.weight_kind(),
    })
}

/// Evaluate one or more nonlinear hypothesis expressions over posterior parameter draws
/// aligned to `plan`, returning one [`PosteriorEstimate`] per expression.
///
/// `param_draws_row_major` must have length `plan.total_draws() * param_names.len()`, storing
/// parameter draw `(c, d)` at slice `((c * D + d) * p)..((c * D + d + 1) * p)`.
///
/// # Errors
///
/// Propagates parser, parameter-resolution, dimension, domain, and [`PosteriorEstimate`] errors.
pub fn hypotheses_posterior(
    param_names: &[String],
    plan: &PosteriorDrawPlan,
    param_draws_row_major: &[f64],
    expressions: &[&str],
) -> SoResult<Vec<(String, PosteriorEstimate)>> {
    let p = param_names.len();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "hypotheses_posterior: param_names must be non-empty".to_owned(),
        ));
    }
    if expressions.is_empty() {
        return Err(SoError::InvalidInput(
            "hypotheses_posterior requires at least one expression".to_owned(),
        ));
    }
    let total = plan.total_draws();
    let expected = total.checked_mul(p).ok_or_else(|| {
        SoError::InvalidInput("hypotheses_posterior: draw buffer length overflowed".to_owned())
    })?;
    if param_draws_row_major.len() != expected {
        return Err(SoError::DimensionMismatch {
            context: "hypotheses_posterior param_draws_row_major".to_owned(),
            expected,
            actual: param_draws_row_major.len(),
        });
    }

    let name_map: HashMap<&str, usize> = param_names
        .iter()
        .enumerate()
        .map(|(idx, s)| (s.as_str(), idx))
        .collect();
    let mut asts = Vec::with_capacity(expressions.len());
    for &expr_str in expressions {
        asts.push(parse_constraint(expr_str, &name_map, param_names)?);
    }

    let mut buffers: Vec<Vec<f64>> = (0..expressions.len())
        .map(|_| Vec::with_capacity(total))
        .collect();
    let mut dual_params = vec![Dual::constant(0.0); p];

    for draw_idx in 0..total {
        let base = draw_idx * p;
        for j in 0..p {
            let v = param_draws_row_major[base + j];
            if !v.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "param_draws_row_major".to_owned(),
                    index: base + j,
                });
            }
            dual_params[j] = Dual::constant(v);
        }
        for (k, ast) in asts.iter().enumerate() {
            let d = eval_expr_dual(ast, &dual_params)?;
            buffers[k].push(d.val);
        }
    }

    let mut out = Vec::with_capacity(expressions.len());
    for (&expr_str, draws) in expressions.iter().zip(buffers) {
        let est = PosteriorEstimate::from_draws(plan.clone(), draws, expr_str)?;
        out.push((expr_str.to_owned(), est));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Safe recursive-descent lexer, AST, and Dual evaluator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum TokenKind {
    Number(f64),
    Ident(String),
    BacktickIdent(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Eq,
    LParen,
    RParen,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokenKind,
    col: usize, // 1-based byte column
}

fn tokenize(input: &str) -> SoResult<Vec<Token>> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tokens = Vec::new();

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if tokens.len() >= MAX_TOKENS {
            return Err(SoError::FormulaError(format!(
                "hypothesis expression exceeds maximum token limit ({MAX_TOKENS})"
            )));
        }
        let col = i + 1;
        match b {
            b'+' => {
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    col,
                });
                i += 1;
            }
            b'-' => {
                tokens.push(Token {
                    kind: TokenKind::Minus,
                    col,
                });
                i += 1;
            }
            b'*' => {
                tokens.push(Token {
                    kind: TokenKind::Star,
                    col,
                });
                i += 1;
            }
            b'/' => {
                tokens.push(Token {
                    kind: TokenKind::Slash,
                    col,
                });
                i += 1;
            }
            b'^' => {
                tokens.push(Token {
                    kind: TokenKind::Caret,
                    col,
                });
                i += 1;
            }
            b'=' => {
                tokens.push(Token {
                    kind: TokenKind::Eq,
                    col,
                });
                i += 1;
            }
            b'(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    col,
                });
                i += 1;
            }
            b')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    col,
                });
                i += 1;
            }
            b'`' => {
                i += 1;
                let start = i;
                while i < len && bytes[i] != b'`' {
                    i += 1;
                }
                if i >= len {
                    return Err(SoError::FormulaError(format!(
                        "unclosed backtick identifier starting at column {col}"
                    )));
                }
                let name = &input[start..i];
                if name.is_empty() {
                    return Err(SoError::FormulaError(format!(
                        "empty backtick identifier at column {col}"
                    )));
                }
                tokens.push(Token {
                    kind: TokenKind::BacktickIdent(name.to_owned()),
                    col,
                });
                i += 1;
            }
            c if c.is_ascii_digit()
                || (c == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit()) =>
            {
                let start = i;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < len && bytes[i] == b'.' {
                    i += 1;
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
                    let exp_pos = i;
                    i += 1;
                    if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let digit_start = i;
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == digit_start {
                        return Err(SoError::FormulaError(format!(
                            "malformed exponent in numeric literal at column {}",
                            exp_pos + 1
                        )));
                    }
                }
                let raw = &input[start..i];
                let val: f64 = raw.parse().map_err(|_| {
                    SoError::FormulaError(format!(
                        "invalid numeric literal `{raw}` at column {col}"
                    ))
                })?;
                if !val.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: format!("numeric literal `{raw}`"),
                        index: col - 1,
                    });
                }
                tokens.push(Token {
                    kind: TokenKind::Number(val),
                    col,
                });
            }
            c if c.is_ascii_alphabetic() || c == b'_' || c == b'.' => {
                let start = i;
                i += 1;
                while i < len
                    && (bytes[i].is_ascii_alphanumeric()
                        || bytes[i] == b'_'
                        || bytes[i] == b'.'
                        || bytes[i] == b':')
                {
                    i += 1;
                }
                let ident = &input[start..i];
                tokens.push(Token {
                    kind: TokenKind::Ident(ident.to_owned()),
                    col,
                });
            }
            other => {
                return Err(SoError::FormulaError(format!(
                    "unexpected character `{}` at column {col} in hypothesis expression",
                    other as char
                )));
            }
        }
    }

    if tokens.is_empty() {
        return Err(SoError::FormulaError(
            "hypothesis expression must not be empty".to_owned(),
        ));
    }
    Ok(tokens)
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Debug, Clone, Copy)]
enum UnaryFn {
    Neg,
    Exp,
    Expm1,
    Ln,
    Log1p,
    Sqrt,
    Expit,
    Logit,
    Softplus,
    NormCdf,
    Sin,
    Cos,
    Tan,
    Tanh,
    Atan,
    Abs,
}

#[derive(Debug, Clone)]
enum Expr {
    Const(f64),
    Param(usize),
    Unary {
        op: UnaryFn,
        arg: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
}

struct Parser<'a> {
    tokens: Vec<Token>,
    pos: usize,
    name_map: &'a HashMap<&'a str, usize>,
    param_names: &'a [String],
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn peek_offset(&self, offset: usize) -> Option<&Token> {
        self.tokens.get(self.pos + offset)
    }

    fn advance(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let tok = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(tok)
        } else {
            None
        }
    }

    fn parse_constraint(&mut self) -> SoResult<Expr> {
        let lhs = self.parse_expr(0)?;
        let out = if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Eq)) {
            self.advance();
            let rhs = self.parse_expr(0)?;
            Expr::Binary {
                op: BinOp::Sub,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            }
        } else {
            lhs
        };
        if let Some(tok) = self.peek() {
            return Err(SoError::FormulaError(format!(
                "unexpected token at column {} in hypothesis expression",
                tok.col
            )));
        }
        Ok(out)
    }

    fn parse_expr(&mut self, depth: usize) -> SoResult<Expr> {
        check_depth(depth)?;
        let mut node = self.parse_term(depth + 1)?;
        while let Some(tok) = self.peek() {
            let op = match tok.kind {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_term(depth + 1)?;
            node = Expr::Binary {
                op,
                lhs: Box::new(node),
                rhs: Box::new(rhs),
            };
        }
        Ok(node)
    }

    fn parse_term(&mut self, depth: usize) -> SoResult<Expr> {
        check_depth(depth)?;
        let mut node = self.parse_unary(depth + 1)?;
        while let Some(tok) = self.peek() {
            let op = match tok.kind {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_unary(depth + 1)?;
            node = Expr::Binary {
                op,
                lhs: Box::new(node),
                rhs: Box::new(rhs),
            };
        }
        Ok(node)
    }

    fn parse_unary(&mut self, depth: usize) -> SoResult<Expr> {
        check_depth(depth)?;
        if let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Plus => {
                    self.advance();
                    return self.parse_unary(depth + 1);
                }
                TokenKind::Minus => {
                    self.advance();
                    let arg = self.parse_unary(depth + 1)?;
                    return Ok(Expr::Unary {
                        op: UnaryFn::Neg,
                        arg: Box::new(arg),
                    });
                }
                _ => {}
            }
        }
        self.parse_power(depth + 1)
    }

    fn parse_power(&mut self, depth: usize) -> SoResult<Expr> {
        check_depth(depth)?;
        let base = self.parse_primary(depth + 1)?;
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Caret)) {
            self.advance();
            // Right-associative power allowing unary sign on exponent (e.g. `b1^-2`, `2^3^2`).
            let exp = self.parse_unary(depth + 1)?;
            Ok(Expr::Binary {
                op: BinOp::Pow,
                lhs: Box::new(base),
                rhs: Box::new(exp),
            })
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self, depth: usize) -> SoResult<Expr> {
        check_depth(depth)?;
        let tok = self.peek().cloned().ok_or_else(|| {
            SoError::FormulaError("unexpected end of hypothesis expression".to_owned())
        })?;
        match tok.kind {
            TokenKind::Number(v) => {
                self.advance();
                Ok(Expr::Const(v))
            }
            TokenKind::BacktickIdent(name) => {
                self.advance();
                let idx = resolve_param(&name, self.name_map, self.param_names)?;
                Ok(Expr::Param(idx))
            }
            TokenKind::LParen => {
                // Support parenthesized parameter names such as `(Intercept)` directly when
                // matching an exact parameter name in `param_names`.
                if let (Some(mid), Some(close)) = (self.peek_offset(1), self.peek_offset(2))
                    && let TokenKind::Ident(inner_name) = &mid.kind
                    && matches!(close.kind, TokenKind::RParen)
                {
                    let wrapped = format!("({inner_name})");
                    if let Some(&idx) = self.name_map.get(wrapped.as_str()) {
                        self.advance();
                        self.advance();
                        self.advance();
                        return Ok(Expr::Param(idx));
                    }
                }
                self.advance();
                let inner = self.parse_expr(depth + 1)?;
                match self.advance() {
                    Some(Token {
                        kind: TokenKind::RParen,
                        ..
                    }) => Ok(inner),
                    Some(other) => Err(SoError::FormulaError(format!(
                        "expected `)` at column {} in hypothesis expression",
                        other.col
                    ))),
                    None => Err(SoError::FormulaError(format!(
                        "unclosed `(` starting at column {} in hypothesis expression",
                        tok.col
                    ))),
                }
            }
            TokenKind::Ident(name) => {
                self.advance();
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
                    self.advance();
                    let func = resolve_unary_fn(&name)?;
                    let arg = self.parse_expr(depth + 1)?;
                    match self.advance() {
                        Some(Token {
                            kind: TokenKind::RParen,
                            ..
                        }) => Ok(Expr::Unary {
                            op: func,
                            arg: Box::new(arg),
                        }),
                        Some(other) => Err(SoError::FormulaError(format!(
                            "expected `)` closing `{name}(...)` at column {}",
                            other.col
                        ))),
                        None => Err(SoError::FormulaError(format!(
                            "unclosed `{name}(` starting at column {}",
                            tok.col
                        ))),
                    }
                } else {
                    let idx = resolve_param(&name, self.name_map, self.param_names)?;
                    Ok(Expr::Param(idx))
                }
            }
            _ => Err(SoError::FormulaError(format!(
                "unexpected token at column {} in hypothesis expression",
                tok.col
            ))),
        }
    }
}

fn check_depth(depth: usize) -> SoResult<()> {
    if depth > MAX_DEPTH {
        return Err(SoError::FormulaError(format!(
            "hypothesis expression exceeds maximum nesting depth ({MAX_DEPTH})"
        )));
    }
    Ok(())
}

fn parse_constraint(
    input: &str,
    name_map: &HashMap<&str, usize>,
    param_names: &[String],
) -> SoResult<Expr> {
    let tokens = tokenize(input)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        name_map,
        param_names,
    };
    parser.parse_constraint()
}

fn resolve_param(
    name: &str,
    name_map: &HashMap<&str, usize>,
    param_names: &[String],
) -> SoResult<usize> {
    if let Some(&idx) = name_map.get(name) {
        return Ok(idx);
    }
    let p = param_names.len();
    if let Some(digits) = name.strip_prefix('b')
        && !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
    {
        let idx_1based = digits.parse::<usize>().unwrap_or(0);
        if idx_1based >= 1 && idx_1based <= p {
            return Ok(idx_1based - 1);
        }
        return Err(SoError::InvalidInput(format!(
            "positional parameter `{name}` is out of bounds: valid 1-based aliases are b1..=b{p} (named parameters: [{}])",
            param_names.join(", ")
        )));
    }
    Err(SoError::InvalidInput(format!(
        "unknown parameter `{name}` in hypothesis expression; valid parameters are [{}] (or 1-based aliases b1..=b{p})",
        param_names.join(", ")
    )))
}

fn resolve_unary_fn(name: &str) -> SoResult<UnaryFn> {
    match name {
        "exp" => Ok(UnaryFn::Exp),
        "expm1" => Ok(UnaryFn::Expm1),
        "log" | "ln" => Ok(UnaryFn::Ln),
        "log1p" => Ok(UnaryFn::Log1p),
        "sqrt" => Ok(UnaryFn::Sqrt),
        "expit" | "plogis" => Ok(UnaryFn::Expit),
        "logit" | "qlogis" => Ok(UnaryFn::Logit),
        "softplus" => Ok(UnaryFn::Softplus),
        "norm_cdf" | "pnorm" => Ok(UnaryFn::NormCdf),
        "sin" => Ok(UnaryFn::Sin),
        "cos" => Ok(UnaryFn::Cos),
        "tan" => Ok(UnaryFn::Tan),
        "tanh" => Ok(UnaryFn::Tanh),
        "atan" => Ok(UnaryFn::Atan),
        "abs" => Ok(UnaryFn::Abs),
        "sign" | "floor" | "ceil" | "round" | "trunc" | "ifelse" => {
            Err(SoError::InvalidInput(format!(
                "discontinuous function `{name}()` is not permitted in differentiable hypothesis expressions"
            )))
        }
        other => Err(SoError::InvalidInput(format!(
            "unsupported function `{other}()` in hypothesis expression"
        ))),
    }
}

fn eval_expr_dual(expr: &Expr, params: &[Dual]) -> SoResult<Dual> {
    let out = match expr {
        Expr::Const(v) => Dual::constant(*v),
        Expr::Param(idx) => params[*idx],
        Expr::Unary { op, arg } => {
            let u = eval_expr_dual(arg, params)?;
            match op {
                UnaryFn::Neg => -u,
                UnaryFn::Exp => u.exp(),
                UnaryFn::Expm1 => u.exp_m1(),
                UnaryFn::Ln => {
                    if u.val <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "log/ln domain error in hypothesis expression: argument {} <= 0",
                            u.val
                        )));
                    }
                    u.ln()
                }
                UnaryFn::Log1p => {
                    if u.val <= -1.0 {
                        return Err(SoError::InvalidInput(format!(
                            "log1p domain error in hypothesis expression: argument {} <= -1",
                            u.val
                        )));
                    }
                    u.ln_1p()
                }
                UnaryFn::Sqrt => {
                    if u.val < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "sqrt domain error in hypothesis expression: argument {} < 0",
                            u.val
                        )));
                    }
                    if u.val == 0.0 {
                        if u.deriv != 0.0 {
                            return Err(SoError::InvalidInput(
                                "non-differentiable kink: sqrt(0) with non-zero inner derivative in hypothesis expression"
                                    .to_owned(),
                            ));
                        }
                        Dual::constant(0.0)
                    } else {
                        u.sqrt()
                    }
                }
                UnaryFn::Expit => u.expit(),
                UnaryFn::Logit => {
                    if !(u.val > 0.0 && u.val < 1.0) {
                        return Err(SoError::InvalidInput(format!(
                            "logit/qlogis domain error in hypothesis expression: argument {} outside (0, 1)",
                            u.val
                        )));
                    }
                    u.logit()
                }
                UnaryFn::Softplus => u.softplus(),
                UnaryFn::NormCdf => u.norm_cdf(),
                UnaryFn::Sin => u.sin(),
                UnaryFn::Cos => u.cos(),
                UnaryFn::Tan => u.tan(),
                UnaryFn::Tanh => u.tanh(),
                UnaryFn::Atan => u.atan(),
                UnaryFn::Abs => {
                    if u.val == 0.0 && u.deriv != 0.0 {
                        return Err(SoError::InvalidInput(
                            "non-differentiable kink: abs(0) with non-zero inner derivative in hypothesis expression"
                                .to_owned(),
                        ));
                    }
                    u.abs()
                }
            }
        }
        Expr::Binary { op, lhs, rhs } => {
            let a = eval_expr_dual(lhs, params)?;
            let b = eval_expr_dual(rhs, params)?;
            match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a * b,
                BinOp::Div => {
                    if b.val == 0.0 {
                        return Err(SoError::InvalidInput(
                            "division by zero in hypothesis expression".to_owned(),
                        ));
                    }
                    a / b
                }
                BinOp::Pow => {
                    if b.deriv == 0.0 {
                        let e = b.val;
                        if a.val == 0.0 && e < 0.0 {
                            return Err(SoError::InvalidInput(
                                "zero raised to negative power in hypothesis expression".to_owned(),
                            ));
                        }
                        if a.val == 0.0 && e > 0.0 && e < 1.0 && a.deriv != 0.0 {
                            return Err(SoError::InvalidInput(format!(
                                "non-differentiable kink: 0^{e} with non-zero inner derivative in hypothesis expression"
                            )));
                        }
                        if a.val < 0.0 && e.fract() != 0.0 {
                            return Err(SoError::InvalidInput(format!(
                                "negative base ({}) raised to non-integer exponent ({e}) in hypothesis expression",
                                a.val
                            )));
                        }
                        if e.fract() == 0.0 && e >= f64::from(i32::MIN) && e <= f64::from(i32::MAX)
                        {
                            a.powi(e as i32)
                        } else {
                            a.powf(e)
                        }
                    } else {
                        if a.val <= 0.0 {
                            return Err(SoError::InvalidInput(format!(
                                "variable exponent power requires strictly positive base, got {}",
                                a.val
                            )));
                        }
                        a.pow(b)
                    }
                }
            }
        }
    };
    if !out.is_finite() {
        return Err(SoError::NumericalInstability(
            "hypothesis expression evaluation overflowed to non-finite value or derivative"
                .to_owned(),
        ));
    }
    Ok(out)
}
