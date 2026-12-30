//! Stage 4: Automatic Differentiation Lowering Pass for `optim(..., gr = NULL)`.
//!
//! Audits every optimization objective lacking a user-supplied analytical gradient,
//! verifies objective purity and differentiability against StatOxide's `so-autodiff`
//! operators, and assigns either compiled static reverse-mode `so_autodiff::GraphBuilder`
//! (`AdLoweringPlan::ReverseGraph`), forward-mode `so_autodiff::Dual`
//! (`AdLoweringPlan::ForwardDual`), or `so_optim::FiniteDiffObjective` fallback
//! (`AdLoweringPlan::FiniteDiffFallback` + `W001`, or hard `E004` when `require_ad` is set).

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::error::{DiagnosticCode, SoR2Diagnostic, Span};
use crate::ir::{
    AdLoweringPlan, BinaryMathOp, DistEvalKind, DistFamily, IrBinOp, IrClosure, IrExpr, IrExprKind,
    IrModule, IrStmt, IrType, LinAlgOp, OptimMethod, OptimOp, ReduceOp, UnaryMathOp,
};

/// Requested automatic differentiation strategy for `optim(..., gr = NULL)` calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AutodiffMode {
    /// Automatically choose compiled reverse-mode `GraphBuilder` for static/vectorized
    /// objectives and forward-mode `Dual` for piecewise-smooth branching objectives.
    #[default]
    Auto,
    /// Force forward-mode `so_autodiff::Dual` (`forward_grad`).
    ForwardDual,
    /// Force static compiled reverse-mode `so_autodiff::GraphBuilder` (`CompiledGraph`).
    ReverseGraph,
    /// Force 2nd-order exact `so_autodiff::HyperDual` Hessians (`TwiceDiffObjective` +
    /// `so_optim::minimize_trust_region_ncg` / exact observed Fisher covariance).
    HyperDual,
    /// Disable analytical AD and wrap with `so_optim::FiniteDiffObjective`.
    FiniteDiff,
}

impl AutodiffMode {
    /// Parse a CLI `--ad-mode` flag value.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "forward" | "dual" | "forward_dual" => Some(Self::ForwardDual),
            "reverse" | "graph" | "reverse_graph" => Some(Self::ReverseGraph),
            "hyperdual" | "hyper_dual" | "newton" | "second_order" => Some(Self::HyperDual),
            "fd" | "finite_diff" | "finitediff" => Some(Self::FiniteDiff),
            _ => None,
        }
    }
}

/// Summary returned by [`run_autodiff_pass`].
#[derive(Debug, Clone, Default)]
pub struct AutodiffPassReport {
    /// Primary analytical/FD strategy selected across `optim()` calls, if any existed.
    pub strategy_used: Option<AutodiffMode>,
    /// Non-fatal warnings (e.g. `W001` on finite-difference fallback).
    pub warnings: Vec<SoR2Diagnostic>,
    /// Number of automatic numerical hardening rewrites applied across the module.
    pub hardened_rewrites: usize,
}

/// Audit result for a single objective closure.
#[derive(Debug, Clone)]
struct DiffAudit {
    reverse_ok: bool,
    forward_ok: bool,
    reverse_blocker: Option<(Span, String)>,
    forward_blocker: Option<(Span, String)>,
}

impl DiffAudit {
    const fn new() -> Self {
        Self {
            reverse_ok: true,
            forward_ok: true,
            reverse_blocker: None,
            forward_blocker: None,
        }
    }

    fn block_reverse(&mut self, span: Span, reason: impl Into<String>) {
        if self.reverse_ok {
            self.reverse_ok = false;
            self.reverse_blocker = Some((span, reason.into()));
        }
    }

    fn block_both(&mut self, span: Span, reason: impl Into<String>) {
        let msg = reason.into();
        if self.reverse_ok {
            self.reverse_ok = false;
            self.reverse_blocker = Some((span, msg.clone()));
        }
        if self.forward_ok {
            self.forward_ok = false;
            self.forward_blocker = Some((span, msg));
        }
    }
}

/// Automatic IR numerical hardening pass across an entire [`IrModule`].
///
/// Rewrites cancellation- and overflow-prone idioms bottom-up into overflow-safe
/// `so-special` / IEEE-754 primitives:
/// - `log(sum(exp(x)))` -> `logsumexp(x)`
/// - `log(1 + exp(x))` / `log1p(exp(x))` -> `softplus(x)`
/// - `log(1 - exp(x))` -> `log1mexp(x)`
/// - `log(1 + x)` -> `ln_1p(x)`
/// - `exp(x) - 1` -> `exp_m1(x)`
/// - `1 / (1 + exp(-x))` -> `expit(x)`
///
/// Returns the total number of rewrites performed.
pub fn harden_module(module: &mut IrModule) -> usize {
    let mut count = 0usize;
    for func in &mut module.functions {
        count += harden_stmts(&mut func.body);
        if let Some(ret) = &mut func.return_expr {
            count += harden_expr(ret);
        }
    }
    count
}

fn harden_stmts(stmts: &mut [IrStmt]) -> usize {
    let mut count = 0usize;
    for stmt in stmts {
        match stmt {
            IrStmt::Let { value, .. } | IrStmt::Assign { value, .. } | IrStmt::Expr(value) => {
                count += harden_expr(value);
            }
            IrStmt::AssignVecElem1To0 { index, value, .. } => {
                count += harden_expr(index);
                count += harden_expr(value);
            }
            IrStmt::AssignMatElem1To0 {
                row, col, value, ..
            } => {
                count += harden_expr(row);
                count += harden_expr(col);
                count += harden_expr(value);
            }
            IrStmt::AssignMatCol1To0 { col, value, .. } => {
                count += harden_expr(col);
                count += harden_expr(value);
            }
            IrStmt::AssignMatRow1To0 { row, value, .. } => {
                count += harden_expr(row);
                count += harden_expr(value);
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                count += harden_expr(cond);
                count += harden_stmts(then_body);
                count += harden_stmts(else_body);
            }
            IrStmt::ForRange {
                start, end, body, ..
            } => {
                count += harden_expr(start);
                count += harden_expr(end);
                count += harden_stmts(body);
            }
            IrStmt::While { cond, body } => {
                count += harden_expr(cond);
                count += harden_stmts(body);
            }
            IrStmt::Return(Some(e)) => {
                count += harden_expr(e);
            }
            IrStmt::Return(None) | IrStmt::Break | IrStmt::Continue => {}
        }
    }
    count
}

fn harden_closure(closure: &mut IrClosure) -> usize {
    harden_stmts(&mut closure.body) + harden_expr(&mut closure.return_expr)
}

fn is_ir_const_one(expr: &IrExpr) -> bool {
    match &expr.kind {
        IrExprKind::Float(v) => (*v - 1.0).abs() == 0.0,
        IrExprKind::Int(1) => true,
        IrExprKind::CastF64(inner) => is_ir_const_one(inner),
        _ => false,
    }
}

/// Bottom-up numerical hardening rewrite pass for a single [`IrExpr`].
///
/// Returns the total number of rewrites applied within `expr`.
pub fn harden_expr(expr: &mut IrExpr) -> usize {
    let mut count = 0usize;

    // Step 1: Recursively harden child expressions first (bottom-up).
    match &mut expr.kind {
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
        | IrExprKind::FieldAccess { target: a, .. } => {
            count += harden_expr(a);
        }
        IrExprKind::Mad {
            arg,
            center,
            constant,
        } => {
            count += harden_expr(arg);
            if let Some(c) = center {
                count += harden_expr(c);
            }
            count += harden_expr(constant);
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
        | IrExprKind::GlmFit { x: lhs, y: rhs, .. } => {
            count += harden_expr(lhs);
            count += harden_expr(rhs);
        }
        IrExprKind::IndexMatElem1To0 { target, row, col } => {
            count += harden_expr(target);
            count += harden_expr(row);
            count += harden_expr(col);
        }
        IrExprKind::IfElse { cond, yes, no } => {
            count += harden_expr(cond);
            count += harden_expr(yes);
            count += harden_expr(no);
        }
        IrExprKind::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            count += harden_expr(cond);
            count += harden_expr(then_expr);
            count += harden_expr(else_expr);
        }
        IrExprKind::VecConcat(items) | IrExprKind::UserCall { args: items, .. } => {
            for it in items {
                count += harden_expr(it);
            }
        }
        IrExprKind::StructInit { fields, .. } => {
            for (_, v) in fields {
                count += harden_expr(v);
            }
        }
        IrExprKind::Dist { x, .. } => {
            count += harden_expr(x);
        }
        IrExprKind::Optim(opt) => {
            count += harden_expr(&mut opt.par_init);
            count += harden_closure(&mut opt.objective);
            if let Some(g) = &mut opt.grad_fn {
                count += harden_closure(g);
            }
            if let Some(h) = &mut opt.hessian_fn {
                count += harden_closure(h);
            }
            if let Some(lo) = &mut opt.lower {
                count += harden_expr(lo);
            }
            if let Some(hi) = &mut opt.upper {
                count += harden_expr(hi);
            }
            if let Some(ui) = &mut opt.linear_ui {
                count += harden_expr(ui);
            }
            if let Some(ci) = &mut opt.linear_ci {
                count += harden_expr(ci);
            }
        }
        IrExprKind::Uniroot {
            func, lower, upper, ..
        }
        | IrExprKind::Optimize1d {
            func, lower, upper, ..
        }
        | IrExprKind::Integrate {
            func, lower, upper, ..
        } => {
            count += harden_closure(func);
            count += harden_expr(lower);
            count += harden_expr(upper);
        }
        IrExprKind::Apply { mat, func, .. } => {
            count += harden_expr(mat);
            count += harden_closure(func);
        }
        IrExprKind::Sapply { iter, func } => {
            count += harden_expr(iter);
            count += harden_closure(func);
        }
        IrExprKind::Rnorm { n, mean, sd } => {
            count += harden_expr(n);
            count += harden_expr(mean);
            count += harden_expr(sd);
        }
        IrExprKind::Runif { n, min, max } => {
            count += harden_expr(n);
            count += harden_expr(min);
            count += harden_expr(max);
        }
        IrExprKind::LinAlg(_)
        | IrExprKind::Float(_)
        | IrExprKind::Int(_)
        | IrExprKind::Bool(_)
        | IrExprKind::Str(_)
        | IrExprKind::Var(_) => {}
    }

    // Step 2: Apply local algebraic hardening rewrites at this node.
    let span = expr.span;
    let ty = expr.ty.clone();

    // Pattern A: `log(sum(exp(x)))` -> `LogSumExp(x)`
    if let IrExprKind::UnaryMath {
        op: UnaryMathOp::Ln,
        arg,
    } = &expr.kind
        && let IrExprKind::Reduce {
            op: ReduceOp::Sum,
            arg: sum_arg,
        } = &arg.kind
        && let IrExprKind::UnaryMath {
            op: UnaryMathOp::Exp,
            arg: exp_arg,
        } = &sum_arg.kind
    {
        expr.kind = IrExprKind::Reduce {
            op: ReduceOp::LogSumExp,
            arg: exp_arg.clone(),
        };
        expr.ty = IrType::ScalarF64;
        return count + 1;
    }

    // Pattern B: `log1p(exp(x))` -> `Softplus(x)`
    if let IrExprKind::UnaryMath {
        op: UnaryMathOp::Ln1p,
        arg,
    } = &expr.kind
        && let IrExprKind::UnaryMath {
            op: UnaryMathOp::Exp,
            arg: exp_arg,
        } = &arg.kind
    {
        expr.kind = IrExprKind::UnaryMath {
            op: UnaryMathOp::Softplus,
            arg: exp_arg.clone(),
        };
        expr.ty = ty;
        return count + 1;
    }

    // Patterns C, D, E: `log(1 + exp(x))` -> `Softplus(x)`, `log(1 - exp(x))` -> `Log1mexp(x)`, `log(1 + x)` -> `Ln1p(x)`
    if let IrExprKind::UnaryMath {
        op: UnaryMathOp::Ln,
        arg,
    } = &expr.kind
        && let IrExprKind::Binary { op, lhs, rhs } = &arg.kind
    {
        if *op == IrBinOp::Add {
            let other = if is_ir_const_one(lhs) {
                Some(rhs.as_ref())
            } else if is_ir_const_one(rhs) {
                Some(lhs.as_ref())
            } else {
                None
            };
            if let Some(inner) = other {
                if let IrExprKind::UnaryMath {
                    op: UnaryMathOp::Exp,
                    arg: exp_arg,
                } = &inner.kind
                {
                    expr.kind = IrExprKind::UnaryMath {
                        op: UnaryMathOp::Softplus,
                        arg: exp_arg.clone(),
                    };
                    expr.ty = ty;
                    return count + 1;
                }
                expr.kind = IrExprKind::UnaryMath {
                    op: UnaryMathOp::Ln1p,
                    arg: Box::new(inner.clone()),
                };
                expr.ty = ty;
                return count + 1;
            }
        } else if *op == IrBinOp::Sub
            && is_ir_const_one(lhs)
            && let IrExprKind::UnaryMath {
                op: UnaryMathOp::Exp,
                arg: exp_arg,
            } = &rhs.kind
        {
            expr.kind = IrExprKind::UnaryMath {
                op: UnaryMathOp::Log1mexp,
                arg: exp_arg.clone(),
            };
            expr.ty = ty;
            return count + 1;
        }
    }

    // Pattern F: `exp(x) - 1` -> `Expm1(x)`
    if let IrExprKind::Binary {
        op: IrBinOp::Sub,
        lhs,
        rhs,
    } = &expr.kind
        && is_ir_const_one(rhs)
        && let IrExprKind::UnaryMath {
            op: UnaryMathOp::Exp,
            arg: exp_arg,
        } = &lhs.kind
    {
        expr.kind = IrExprKind::UnaryMath {
            op: UnaryMathOp::Expm1,
            arg: exp_arg.clone(),
        };
        expr.ty = ty;
        return count + 1;
    }

    // Pattern G: `1 / (1 + exp(-x))` -> `Expit(x)`
    if let IrExprKind::Binary {
        op: IrBinOp::Div,
        lhs,
        rhs,
    } = &expr.kind
        && is_ir_const_one(lhs)
        && let IrExprKind::Binary {
            op: IrBinOp::Add,
            lhs: dlhs,
            rhs: drhs,
        } = &rhs.kind
    {
        let exp_side = if is_ir_const_one(dlhs) {
            Some(drhs.as_ref())
        } else if is_ir_const_one(drhs) {
            Some(dlhs.as_ref())
        } else {
            None
        };
        if let Some(IrExpr {
            kind:
                IrExprKind::UnaryMath {
                    op: UnaryMathOp::Exp,
                    arg: exp_arg,
                },
            ..
        }) = exp_side
        {
            let x_inner = match &exp_arg.kind {
                IrExprKind::Neg(inner) => inner.as_ref().clone(),
                _ => IrExpr {
                    kind: IrExprKind::Neg(exp_arg.clone()),
                    ty: exp_arg.ty.clone(),
                    span,
                },
            };
            expr.kind = IrExprKind::UnaryMath {
                op: UnaryMathOp::Expit,
                arg: Box::new(x_inner),
            };
            expr.ty = ty;
            return count + 1;
        }
    }

    count
}

/// Run Stage 4 numerical hardening + autodiff analysis and lowering assignment across `module`.
///
/// # Errors
///
/// Returns `Vec<SoR2Diagnostic>` (`E004`) if `require_ad` is `true` and an `optim()`
/// objective contains a non-differentiable construct.
pub fn run_autodiff_pass(
    module: &mut IrModule,
    source: &str,
    mode: AutodiffMode,
    require_ad: bool,
) -> Result<AutodiffPassReport, Vec<SoR2Diagnostic>> {
    let hardened_rewrites = harden_module(module);
    let filename = module.filename.clone();
    let mut ctx = AdPassCtx {
        source,
        filename: &filename,
        mode,
        require_ad,
        strategy_used: None,
        warnings: Vec::new(),
        errors: Vec::new(),
    };

    for func in &mut module.functions {
        ctx.visit_stmts(&mut func.body);
        if let Some(ret) = &mut func.return_expr {
            ctx.visit_expr(ret);
        }
    }

    if ctx.errors.is_empty() {
        Ok(AutodiffPassReport {
            strategy_used: ctx.strategy_used,
            warnings: ctx.warnings,
            hardened_rewrites,
        })
    } else {
        Err(ctx.errors)
    }
}

struct AdPassCtx<'a> {
    source: &'a str,
    filename: &'a str,
    mode: AutodiffMode,
    require_ad: bool,
    strategy_used: Option<AutodiffMode>,
    warnings: Vec<SoR2Diagnostic>,
    errors: Vec<SoR2Diagnostic>,
}

impl AdPassCtx<'_> {
    fn visit_stmts(&mut self, stmts: &mut [IrStmt]) {
        for stmt in stmts {
            match stmt {
                IrStmt::Let { value, .. } | IrStmt::Assign { value, .. } | IrStmt::Expr(value) => {
                    self.visit_expr(value);
                }
                IrStmt::AssignVecElem1To0 { index, value, .. } => {
                    self.visit_expr(index);
                    self.visit_expr(value);
                }
                IrStmt::AssignMatElem1To0 {
                    row, col, value, ..
                } => {
                    self.visit_expr(row);
                    self.visit_expr(col);
                    self.visit_expr(value);
                }
                IrStmt::AssignMatCol1To0 { col, value, .. } => {
                    self.visit_expr(col);
                    self.visit_expr(value);
                }
                IrStmt::AssignMatRow1To0 { row, value, .. } => {
                    self.visit_expr(row);
                    self.visit_expr(value);
                }
                IrStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.visit_expr(cond);
                    self.visit_stmts(then_body);
                    self.visit_stmts(else_body);
                }
                IrStmt::ForRange {
                    start, end, body, ..
                } => {
                    self.visit_expr(start);
                    self.visit_expr(end);
                    self.visit_stmts(body);
                }
                IrStmt::While { cond, body } => {
                    self.visit_expr(cond);
                    self.visit_stmts(body);
                }
                IrStmt::Return(Some(e)) => self.visit_expr(e),
                IrStmt::Return(None) | IrStmt::Break | IrStmt::Continue => {}
            }
        }
    }

    fn visit_expr(&mut self, expr: &mut IrExpr) {
        match &mut expr.kind {
            IrExprKind::Optim(opt) => {
                self.visit_expr(&mut opt.par_init);
                if let Some(lo) = &mut opt.lower {
                    self.visit_expr(lo);
                }
                if let Some(hi) = &mut opt.upper {
                    self.visit_expr(hi);
                }
                if let Some(ui) = &mut opt.linear_ui {
                    self.visit_expr(ui);
                }
                if let Some(ci) = &mut opt.linear_ci {
                    self.visit_expr(ci);
                }
                self.lower_optim_ad(opt);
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
            | IrExprKind::FieldAccess { target: a, .. } => self.visit_expr(a),
            IrExprKind::Mad {
                arg,
                center,
                constant,
            } => {
                self.visit_expr(arg);
                if let Some(c) = center {
                    self.visit_expr(c);
                }
                self.visit_expr(constant);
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
            } => {
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            IrExprKind::IndexMatElem1To0 { target, row, col } => {
                self.visit_expr(target);
                self.visit_expr(row);
                self.visit_expr(col);
            }
            IrExprKind::IfElse { cond, yes, no } => {
                self.visit_expr(cond);
                self.visit_expr(yes);
                self.visit_expr(no);
            }
            IrExprKind::IfExpr {
                cond,
                then_expr,
                else_expr,
            } => {
                self.visit_expr(cond);
                self.visit_expr(then_expr);
                self.visit_expr(else_expr);
            }
            IrExprKind::VecConcat(items) | IrExprKind::UserCall { args: items, .. } => {
                for it in items {
                    self.visit_expr(it);
                }
            }
            IrExprKind::StructInit { fields, .. } => {
                for (_, v) in fields {
                    self.visit_expr(v);
                }
            }
            IrExprKind::Dist { x, .. } => self.visit_expr(x),
            IrExprKind::LinAlg(la) => self.visit_linalg(la),
            IrExprKind::Uniroot { lower, upper, .. }
            | IrExprKind::Optimize1d { lower, upper, .. }
            | IrExprKind::Integrate { lower, upper, .. } => {
                self.visit_expr(lower);
                self.visit_expr(upper);
            }
            IrExprKind::Apply { mat, func, .. } => {
                self.visit_expr(mat);
                self.visit_stmts(&mut func.body);
                self.visit_expr(&mut func.return_expr);
            }
            IrExprKind::Sapply { iter, func } => {
                self.visit_expr(iter);
                self.visit_stmts(&mut func.body);
                self.visit_expr(&mut func.return_expr);
            }
            IrExprKind::ModelMatrix { formula, data } => {
                self.visit_expr(formula);
                self.visit_expr(data);
            }
            IrExprKind::LmFit { x, y } | IrExprKind::GlmFit { x, y, .. } => {
                self.visit_expr(x);
                self.visit_expr(y);
            }
            IrExprKind::Rnorm { n, mean, sd } => {
                self.visit_expr(n);
                self.visit_expr(mean);
                self.visit_expr(sd);
            }
            IrExprKind::Runif { n, min, max } => {
                self.visit_expr(n);
                self.visit_expr(min);
                self.visit_expr(max);
            }
            IrExprKind::Float(_)
            | IrExprKind::Int(_)
            | IrExprKind::Bool(_)
            | IrExprKind::Str(_)
            | IrExprKind::Var(_) => {}
        }
    }

    fn visit_linalg(&mut self, la: &mut LinAlgOp) {
        match la {
            LinAlgOp::MatMul(a, b)
            | LinAlgOp::MatVecMul(a, b)
            | LinAlgOp::Dot(a, b)
            | LinAlgOp::CrossprodMatVec(a, b)
            | LinAlgOp::CrossprodMatMat(a, b)
            | LinAlgOp::TcrossprodMatMat(a, b)
            | LinAlgOp::SolveVec(a, b)
            | LinAlgOp::SolveMat(a, b)
            | LinAlgOp::QrSolve(a, b)
            | LinAlgOp::QrObjSolve(a, b)
            | LinAlgOp::DiagScaledIdentity(a, b)
            | LinAlgOp::Outer(a, b) => {
                self.visit_expr(a);
                self.visit_expr(b);
            }
            LinAlgOp::Transpose(a)
            | LinAlgOp::CrossprodSelf(a)
            | LinAlgOp::TcrossprodSelf(a)
            | LinAlgOp::Inverse(a)
            | LinAlgOp::CholUpper(a)
            | LinAlgOp::QrFactor(a)
            | LinAlgOp::Svd(a)
            | LinAlgOp::SymEigen { mat: a, .. }
            | LinAlgOp::DiagIdentity(a)
            | LinAlgOp::DiagFromVec(a)
            | LinAlgOp::DiagExtract(a)
            | LinAlgOp::Nrow(a)
            | LinAlgOp::Ncol(a)
            | LinAlgOp::Length(a)
            | LinAlgOp::RowSums(a)
            | LinAlgOp::ColSums(a)
            | LinAlgOp::RowMeans(a)
            | LinAlgOp::ColMeans(a)
            | LinAlgOp::Det(a)
            | LinAlgOp::LogAbsDet(a)
            | LinAlgOp::Trace(a)
            | LinAlgOp::L2Norm(a) => self.visit_expr(a),
            LinAlgOp::MatrixCtor {
                data, nrow, ncol, ..
            } => {
                self.visit_expr(data);
                self.visit_expr(nrow);
                self.visit_expr(ncol);
            }
        }
    }

    fn lower_optim_ad(&mut self, opt: &mut OptimOp) {
        if opt.ad_plan != AdLoweringPlan::Pending {
            return;
        }

        let audit = audit_closure(&opt.objective);

        match self.mode {
            AutodiffMode::FiniteDiff => {
                if self.require_ad {
                    self.errors.push(SoR2Diagnostic::new(
                        DiagnosticCode::E004,
                        "`--require-ad` conflicts with `--ad-mode=fd`",
                        self.filename,
                        opt.span,
                        self.source,
                        Some("select `--ad-mode=auto`, `reverse`, or `forward`".to_owned()),
                    ));
                    return;
                }
                opt.ad_plan = AdLoweringPlan::FiniteDiffFallback;
                self.strategy_used = Some(AutodiffMode::FiniteDiff);
            }
            AutodiffMode::ReverseGraph => {
                if audit.reverse_ok {
                    opt.ad_plan = AdLoweringPlan::ReverseGraph;
                    self.strategy_used = Some(AutodiffMode::ReverseGraph);
                } else {
                    let (sp, reason) = audit.reverse_blocker.unwrap_or((
                        opt.span,
                        "objective is not compatible with static reverse-mode graph".to_owned(),
                    ));
                    if self.require_ad {
                        self.errors.push(SoR2Diagnostic::new(
                            DiagnosticCode::E004,
                            format!("cannot lower `optim()` objective to reverse-mode AD graph: {reason}"),
                            self.filename,
                            sp,
                            self.source,
                            Some("rewrite using smooth differentiable primitives or use `--ad-mode=forward`".to_owned()),
                        ));
                    } else {
                        self.warnings.push(SoR2Diagnostic::new(
                            DiagnosticCode::W001,
                            format!("reverse-mode AD unavailable ({reason}); falling back to finite differences"),
                            self.filename,
                            sp,
                            self.source,
                            Some("pass `--ad-mode=forward` if the objective is piecewise smooth".to_owned()),
                        ));
                        opt.ad_plan = AdLoweringPlan::FiniteDiffFallback;
                        self.strategy_used = Some(AutodiffMode::FiniteDiff);
                    }
                }
            }
            AutodiffMode::ForwardDual => {
                if audit.forward_ok {
                    opt.ad_plan = AdLoweringPlan::ForwardDual;
                    self.strategy_used = Some(AutodiffMode::ForwardDual);
                } else {
                    let (sp, reason) = audit.forward_blocker.unwrap_or((
                        opt.span,
                        "objective contains non-differentiable construct".to_owned(),
                    ));
                    if self.require_ad {
                        self.errors.push(SoR2Diagnostic::new(
                            DiagnosticCode::E004,
                            format!("cannot lower `optim()` objective to forward-mode Dual AD: {reason}"),
                            self.filename,
                            sp,
                            self.source,
                            Some("remove discrete/non-differentiable calls from the objective or supply `gr`".to_owned()),
                        ));
                    } else {
                        self.warnings.push(SoR2Diagnostic::new(
                            DiagnosticCode::W001,
                            format!("analytical AD unavailable ({reason}); falling back to finite differences"),
                            self.filename,
                            sp,
                            self.source,
                            None,
                        ));
                        opt.ad_plan = AdLoweringPlan::FiniteDiffFallback;
                        self.strategy_used = Some(AutodiffMode::FiniteDiff);
                    }
                }
            }
            AutodiffMode::HyperDual => {
                if audit.forward_ok {
                    opt.ad_plan = AdLoweringPlan::HyperDualNewton;
                    self.strategy_used = Some(AutodiffMode::HyperDual);
                } else {
                    let (sp, reason) = audit.forward_blocker.unwrap_or((
                        opt.span,
                        "objective contains non-differentiable construct".to_owned(),
                    ));
                    if self.require_ad {
                        self.errors.push(SoR2Diagnostic::new(
                            DiagnosticCode::E004,
                            format!(
                                "cannot lower `optim()` objective to HyperDual 2nd-order AD: {reason}"
                            ),
                            self.filename,
                            sp,
                            self.source,
                            Some(
                                "remove discrete/non-differentiable calls from the objective or supply `gr`"
                                    .to_owned(),
                            ),
                        ));
                    } else {
                        self.warnings.push(SoR2Diagnostic::new(
                            DiagnosticCode::W001,
                            format!(
                                "HyperDual AD unavailable ({reason}); falling back to finite differences"
                            ),
                            self.filename,
                            sp,
                            self.source,
                            None,
                        ));
                        opt.ad_plan = AdLoweringPlan::FiniteDiffFallback;
                        self.strategy_used = Some(AutodiffMode::FiniteDiff);
                    }
                }
            }
            AutodiffMode::Auto => {
                if opt.method == OptimMethod::TrustRegionNcg && audit.forward_ok {
                    opt.ad_plan = AdLoweringPlan::HyperDualNewton;
                    self.strategy_used = Some(AutodiffMode::HyperDual);
                } else if audit.reverse_ok {
                    opt.ad_plan = AdLoweringPlan::ReverseGraph;
                    self.strategy_used = Some(AutodiffMode::ReverseGraph);
                } else if audit.forward_ok {
                    opt.ad_plan = AdLoweringPlan::ForwardDual;
                    self.strategy_used = Some(AutodiffMode::ForwardDual);
                } else {
                    let (sp, reason) = audit.forward_blocker.or(audit.reverse_blocker).unwrap_or((
                        opt.span,
                        "non-differentiable operation in objective".to_owned(),
                    ));
                    if self.require_ad {
                        self.errors.push(SoR2Diagnostic::new(
                            DiagnosticCode::E004,
                            format!("non-differentiable construct in `optim()` objective: {reason}"),
                            self.filename,
                            sp,
                            self.source,
                            Some("replace non-differentiable calls with smooth equivalents or supply an explicit `gr` function".to_owned()),
                        ));
                    } else {
                        self.warnings.push(SoR2Diagnostic::new(
                            DiagnosticCode::W001,
                            format!("objective contains non-differentiable construct ({reason}); falling back to `FiniteDiffObjective`"),
                            self.filename,
                            sp,
                            self.source,
                            Some("rewrite with smooth operations to unlock exact analytical `so-autodiff` gradients".to_owned()),
                        ));
                        opt.ad_plan = AdLoweringPlan::FiniteDiffFallback;
                        self.strategy_used = Some(AutodiffMode::FiniteDiff);
                    }
                }
            }
        }
    }
}

/// Return `true` if `expr` transitively depends on any variable in `active`.
pub(crate) fn expr_is_active(expr: &IrExpr, active: &HashSet<String>) -> bool {
    match &expr.kind {
        IrExprKind::Var(name) => active.contains(name),
        IrExprKind::Neg(a)
        | IrExprKind::Not(a)
        | IrExprKind::CastF64(a)
        | IrExprKind::AsVecF64(a)
        | IrExprKind::UnaryMath { arg: a, .. }
        | IrExprKind::Reduce { arg: a, .. }
        | IrExprKind::CumSum(a)
        | IrExprKind::Rev(a)
        | IrExprKind::Order { arg: a, .. }
        | IrExprKind::Sort { arg: a, .. }
        | IrExprKind::Which(a)
        | IrExprKind::Scale { mat: a, .. }
        | IrExprKind::FieldAccess { target: a, .. } => expr_is_active(a, active),
        IrExprKind::Mad {
            arg,
            center,
            constant,
        } => {
            expr_is_active(arg, active)
                || center.as_deref().is_some_and(|c| expr_is_active(c, active))
                || expr_is_active(constant, active)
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
        | IrExprKind::Sweep {
            mat: lhs,
            stats: rhs,
            ..
        } => expr_is_active(lhs, active) || expr_is_active(rhs, active),
        IrExprKind::IndexVec1To0 { target, .. }
        | IrExprKind::IndexVecByIdx1To0 { target, .. }
        | IrExprKind::IndexVecByMask { target, .. }
        | IrExprKind::IndexMatElem1To0 { target, .. }
        | IrExprKind::IndexMatCol1To0 { target, .. }
        | IrExprKind::IndexMatRow1To0 { target, .. }
        | IrExprKind::IndexMatRows1To0 { target, .. }
        | IrExprKind::IndexMatRowsByMask { target, .. }
        | IrExprKind::IndexMatCols1To0 { target, .. } => expr_is_active(target, active),
        IrExprKind::IfElse { cond, yes, no } => {
            expr_is_active(cond, active)
                || expr_is_active(yes, active)
                || expr_is_active(no, active)
        }
        IrExprKind::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_is_active(cond, active)
                || expr_is_active(then_expr, active)
                || expr_is_active(else_expr, active)
        }
        IrExprKind::VecConcat(items) | IrExprKind::UserCall { args: items, .. } => {
            items.iter().any(|it| expr_is_active(it, active))
        }
        IrExprKind::Dist { family, x, .. } => {
            let fam = match family {
                DistFamily::Normal { mean, sd } => {
                    expr_is_active(mean, active) || expr_is_active(sd, active)
                }
                _ => false,
            };
            expr_is_active(x, active) || fam
        }
        IrExprKind::LinAlg(la) => match la {
            LinAlgOp::MatVecMul(a, b)
            | LinAlgOp::CrossprodMatVec(a, b)
            | LinAlgOp::Dot(a, b)
            | LinAlgOp::MatMul(a, b) => expr_is_active(a, active) || expr_is_active(b, active),
            LinAlgOp::L2Norm(a) => expr_is_active(a, active),
            _ => false,
        },
        _ => false,
    }
}

fn collect_assigned_vars(stmts: &[IrStmt], out: &mut HashSet<String>) {
    for stmt in stmts {
        match stmt {
            IrStmt::Let { name, .. } | IrStmt::Assign { name, .. } => {
                out.insert(name.clone());
            }
            IrStmt::AssignVecElem1To0 { target, .. }
            | IrStmt::AssignMatElem1To0 { target, .. }
            | IrStmt::AssignMatCol1To0 { target, .. }
            | IrStmt::AssignMatRow1To0 { target, .. } => {
                out.insert(target.clone());
            }
            IrStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_assigned_vars(then_body, out);
                collect_assigned_vars(else_body, out);
            }
            IrStmt::ForRange { body, .. } | IrStmt::While { body, .. } => {
                collect_assigned_vars(body, out);
            }
            _ => {}
        }
    }
}

fn propagate_active_stmts(stmts: &[IrStmt], active: &mut HashSet<String>) -> bool {
    let mut changed = false;
    for stmt in stmts {
        match stmt {
            IrStmt::Let { name, value, .. } | IrStmt::Assign { name, value } => {
                if expr_is_active(value, active) && active.insert(name.clone()) {
                    changed = true;
                }
            }
            IrStmt::AssignVecElem1To0 { target, value, .. }
            | IrStmt::AssignMatElem1To0 { target, value, .. }
            | IrStmt::AssignMatCol1To0 { target, value, .. }
            | IrStmt::AssignMatRow1To0 { target, value, .. } => {
                if expr_is_active(value, active) && active.insert(target.clone()) {
                    changed = true;
                }
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                if expr_is_active(cond, active) {
                    let mut touched = HashSet::new();
                    collect_assigned_vars(then_body, &mut touched);
                    collect_assigned_vars(else_body, &mut touched);
                    for v in touched {
                        if active.insert(v) {
                            changed = true;
                        }
                    }
                }
                if propagate_active_stmts(then_body, active) {
                    changed = true;
                }
                if propagate_active_stmts(else_body, active) {
                    changed = true;
                }
            }
            IrStmt::ForRange { body, .. } | IrStmt::While { body, .. } => {
                changed |= propagate_active_stmts(body, active);
            }
            _ => {}
        }
    }
    changed
}

/// Compute the exact fixed-point set of all local variables in `closure` that transitively
/// depend on the optimization parameter (including across loop back-edges and indexed mutations).
pub(crate) fn compute_active_vars(closure: &IrClosure) -> HashSet<String> {
    let mut active = HashSet::new();
    active.insert(closure.param_name.clone());
    while propagate_active_stmts(&closure.body, &mut active) {}
    active
}

/// Audit a closure body and return expression for reverse-mode (`GraphBuilder`) and
/// forward-mode (`Dual`) differentiability.
fn audit_closure(closure: &IrClosure) -> DiffAudit {
    let mut audit = DiffAudit::new();
    let mut active = compute_active_vars(closure);

    audit_stmts(&closure.body, &mut active, &mut audit);
    let _ = audit_expr(&closure.return_expr, &active, &mut audit);
    audit
}

fn audit_stmts(stmts: &[IrStmt], active: &mut HashSet<String>, audit: &mut DiffAudit) {
    for stmt in stmts {
        match stmt {
            IrStmt::Let { name, value, .. } | IrStmt::Assign { name, value } => {
                let is_act = audit_expr(value, active, audit);
                if is_act {
                    active.insert(name.clone());
                }
            }
            IrStmt::AssignVecElem1To0 {
                target,
                index,
                value,
            } => {
                if audit_expr(index, active, audit) {
                    audit.block_both(
                        index.span,
                        "parameter-dependent vector index is not differentiable",
                    );
                }
                if audit_expr(value, active, audit) {
                    active.insert(target.clone());
                }
            }
            IrStmt::AssignMatElem1To0 {
                target,
                row,
                col,
                value,
            } => {
                if audit_expr(row, active, audit) || audit_expr(col, active, audit) {
                    audit.block_both(
                        row.span,
                        "parameter-dependent matrix index is not differentiable",
                    );
                }
                if audit_expr(value, active, audit) {
                    active.insert(target.clone());
                }
            }
            IrStmt::AssignMatCol1To0 { target, col, value } => {
                if audit_expr(col, active, audit) {
                    audit.block_both(
                        col.span,
                        "parameter-dependent matrix column index is not differentiable",
                    );
                }
                if audit_expr(value, active, audit) {
                    audit.block_both(
                        value.span,
                        "active matrix column mutation inside `optim()` is not supported in scalar AD lowering",
                    );
                    active.insert(target.clone());
                }
            }
            IrStmt::AssignMatRow1To0 { target, row, value } => {
                if audit_expr(row, active, audit) {
                    audit.block_both(
                        row.span,
                        "parameter-dependent matrix row index is not differentiable",
                    );
                }
                if audit_expr(value, active, audit) {
                    audit.block_both(
                        value.span,
                        "active matrix row mutation inside `optim()` is not supported in scalar AD lowering",
                    );
                    active.insert(target.clone());
                }
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_act = audit_expr(cond, active, audit);
                if cond_act {
                    audit.block_reverse(
                        cond.span,
                        "parameter-dependent `if` branch requires forward-mode `Dual` AD",
                    );
                }
                audit_stmts(then_body, active, audit);
                audit_stmts(else_body, active, audit);
            }
            IrStmt::ForRange {
                start, end, body, ..
            } => {
                if audit_expr(start, active, audit) || audit_expr(end, active, audit) {
                    audit.block_both(
                        start.span,
                        "parameter-dependent loop bounds are not differentiable",
                    );
                }
                audit_stmts(body, active, audit);
            }
            IrStmt::While { cond, body } => {
                if audit_expr(cond, active, audit) {
                    audit.block_reverse(
                        cond.span,
                        "parameter-dependent `while` loop requires forward-mode `Dual` AD",
                    );
                }
                audit_stmts(body, active, audit);
            }
            IrStmt::Return(Some(e)) | IrStmt::Expr(e) => {
                let _ = audit_expr(e, active, audit);
            }
            IrStmt::Return(None) | IrStmt::Break | IrStmt::Continue => {}
        }
    }
}

/// Inspect `expr`, update `audit` if any non-differentiable active op is found,
/// and return `true` if `expr` depends on the optimization parameter vector.
fn audit_expr(expr: &IrExpr, active: &HashSet<String>, audit: &mut DiffAudit) -> bool {
    match &expr.kind {
        IrExprKind::Float(_) | IrExprKind::Int(_) | IrExprKind::Bool(_) | IrExprKind::Str(_) => {
            false
        }
        IrExprKind::Var(name) => active.contains(name),
        IrExprKind::Neg(a) | IrExprKind::CastF64(a) | IrExprKind::AsVecF64(a) => {
            audit_expr(a, active, audit)
        }
        IrExprKind::Not(a) => {
            let act = audit_expr(a, active, audit);
            if act {
                audit.block_both(
                    expr.span,
                    "boolean negation of parameter-dependent expression",
                );
            }
            act
        }
        IrExprKind::Binary { op, lhs, rhs } => {
            let la = audit_expr(lhs, active, audit);
            let ra = audit_expr(rhs, active, audit);
            if la || ra {
                use crate::ir::IrBinOp;
                match op {
                    IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul | IrBinOp::Div | IrBinOp::Pow => {}
                    IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
                        audit.block_reverse(
                            expr.span,
                            "parameter-dependent inequality comparison requires forward-mode `Dual` AD",
                        );
                    }
                    IrBinOp::Mod | IrBinOp::Eq | IrBinOp::Ne | IrBinOp::And | IrBinOp::Or => {
                        audit.block_both(
                            expr.span,
                            format!("operator `{op:?}` is not differentiable with respect to optimization parameters"),
                        );
                    }
                }
            }
            la || ra
        }
        IrExprKind::UnaryMath { op, arg } => {
            let act = audit_expr(arg, active, audit);
            if act {
                match op {
                    UnaryMathOp::Abs
                    | UnaryMathOp::Sqrt
                    | UnaryMathOp::Exp
                    | UnaryMathOp::Ln
                    | UnaryMathOp::Ln1p
                    | UnaryMathOp::Expm1
                    | UnaryMathOp::Sin
                    | UnaryMathOp::Cos
                    | UnaryMathOp::Tanh
                    | UnaryMathOp::Expit
                    | UnaryMathOp::Logit
                    | UnaryMathOp::Softplus
                    | UnaryMathOp::Log1mexp
                    | UnaryMathOp::Lgamma => {}
                    UnaryMathOp::Tan | UnaryMathOp::Digamma => {
                        audit.block_reverse(
                            expr.span,
                            format!("`{op:?}` is supported in forward-mode `Dual` AD"),
                        );
                    }
                    UnaryMathOp::Tgamma
                    | UnaryMathOp::Trigamma
                    | UnaryMathOp::Floor
                    | UnaryMathOp::Ceil
                    | UnaryMathOp::Round
                    | UnaryMathOp::Sign => {
                        audit.block_both(
                            expr.span,
                            format!("`{op:?}` is not differentiable in `so-autodiff`"),
                        );
                    }
                }
            }
            act
        }
        IrExprKind::BinaryMath { op, lhs, rhs } => {
            let la = audit_expr(lhs, active, audit);
            let ra = audit_expr(rhs, active, audit);
            if la || ra {
                match op {
                    BinaryMathOp::Pmax | BinaryMathOp::Pmin => {
                        audit.block_reverse(
                            expr.span,
                            format!(
                                "`{op:?}` on active parameters requires forward-mode `Dual` AD"
                            ),
                        );
                    }
                    BinaryMathOp::Beta | BinaryMathOp::Lbeta | BinaryMathOp::Polygamma => {
                        audit.block_both(
                            expr.span,
                            format!("`{op:?}` is not differentiable in `so-autodiff`"),
                        );
                    }
                }
            }
            la || ra
        }
        IrExprKind::Reduce { op, arg } => {
            let act = audit_expr(arg, active, audit);
            if act {
                match op {
                    ReduceOp::Sum | ReduceOp::Mean | ReduceOp::LogSumExp => {}
                    ReduceOp::Var | ReduceOp::Sd | ReduceOp::Prod => {
                        audit.block_reverse(
                            expr.span,
                            format!("reduction `{op:?}` requires forward-mode `Dual` AD"),
                        );
                    }
                    ReduceOp::Min
                    | ReduceOp::Max
                    | ReduceOp::Median
                    | ReduceOp::Any
                    | ReduceOp::All => {
                        audit.block_both(
                            expr.span,
                            format!("non-smooth reduction `{op:?}` is not differentiable"),
                        );
                    }
                }
            }
            act
        }
        IrExprKind::LinAlg(la) => audit_linalg(la, expr.span, active, audit),
        IrExprKind::Dist {
            family, eval, x, ..
        } => {
            let xa = audit_expr(x, active, audit);
            match family {
                DistFamily::Normal { mean, sd } => {
                    let ma = audit_expr(mean, active, audit);
                    let sa = audit_expr(sd, active, audit);
                    let any = xa || ma || sa;
                    if any {
                        match eval {
                            DistEvalKind::LogPdf
                            | DistEvalKind::LogCdf
                            | DistEvalKind::LogSf
                            | DistEvalKind::Cdf
                            | DistEvalKind::Sf => {}
                            DistEvalKind::Pdf => {}
                            DistEvalKind::Ppf | DistEvalKind::Isf => {
                                audit.block_both(
                                    expr.span,
                                    "quantile function `qnorm` is not differentiable in `so-autodiff`",
                                );
                            }
                        }
                    }
                    any
                }
                _ => {
                    if xa {
                        audit.block_both(
                            expr.span,
                            "non-Normal distribution density/CDF inside AD objective is not yet lowered to `so-autodiff`",
                        );
                    }
                    xa
                }
            }
        }
        IrExprKind::IfElse { cond, yes, no } => {
            let ca = audit_expr(cond, active, audit);
            let ya = audit_expr(yes, active, audit);
            let na = audit_expr(no, active, audit);
            if ca {
                audit.block_reverse(
                    expr.span,
                    "`ifelse(...)` with parameter-dependent condition requires forward-mode `Dual` AD",
                );
            }
            ca || ya || na
        }
        IrExprKind::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            let ca = audit_expr(cond, active, audit);
            let ta = audit_expr(then_expr, active, audit);
            let ea = audit_expr(else_expr, active, audit);
            if ca {
                audit.block_reverse(
                    expr.span,
                    "parameter-dependent `if/else` expression requires forward-mode `Dual` AD",
                );
            }
            ca || ta || ea
        }
        IrExprKind::IndexVec1To0 { target, index } => {
            let ta = audit_expr(target, active, audit);
            let ia = audit_expr(index, active, audit);
            if ia {
                audit.block_both(
                    index.span,
                    "parameter-dependent vector index is not differentiable",
                );
            }
            ta
        }
        IrExprKind::IndexMatElem1To0 { target, row, col } => {
            let ta = audit_expr(target, active, audit);
            let ra = audit_expr(row, active, audit);
            let ca = audit_expr(col, active, audit);
            if ra || ca {
                audit.block_both(
                    expr.span,
                    "parameter-dependent matrix index is not differentiable",
                );
            }
            ta
        }
        IrExprKind::IndexMatCol1To0 { target, col } => {
            let ta = audit_expr(target, active, audit);
            if audit_expr(col, active, audit) {
                audit.block_both(
                    col.span,
                    "parameter-dependent column index is not differentiable",
                );
            }
            ta
        }
        IrExprKind::IndexMatRow1To0 { target, row } => {
            let ta = audit_expr(target, active, audit);
            if audit_expr(row, active, audit) {
                audit.block_both(
                    row.span,
                    "parameter-dependent row index is not differentiable",
                );
            }
            ta
        }
        IrExprKind::IndexVecByIdx1To0 { target, indices } => {
            let ta = audit_expr(target, active, audit);
            if audit_expr(indices, active, audit) {
                audit.block_both(
                    indices.span,
                    "parameter-dependent index vector is not differentiable",
                );
            }
            ta
        }
        IrExprKind::IndexVecByMask { target, mask } => {
            let ta = audit_expr(target, active, audit);
            if audit_expr(mask, active, audit) {
                audit.block_both(
                    mask.span,
                    "parameter-dependent boolean mask indexing is not differentiable",
                );
            }
            ta
        }
        IrExprKind::IndexMatRows1To0 { target, rows } => {
            let ta = audit_expr(target, active, audit);
            if audit_expr(rows, active, audit) {
                audit.block_both(
                    rows.span,
                    "parameter-dependent row subsetting is not differentiable",
                );
            }
            ta
        }
        IrExprKind::IndexMatRowsByMask { target, mask } => {
            let ta = audit_expr(target, active, audit);
            if audit_expr(mask, active, audit) {
                audit.block_both(
                    mask.span,
                    "parameter-dependent boolean matrix subsetting is not differentiable",
                );
            }
            ta
        }
        IrExprKind::IndexMatCols1To0 { target, cols } => {
            let ta = audit_expr(target, active, audit);
            if audit_expr(cols, active, audit) {
                audit.block_both(
                    cols.span,
                    "parameter-dependent column subsetting is not differentiable",
                );
            }
            ta
        }
        IrExprKind::SeqRange { start, end } => {
            if audit_expr(start, active, audit) || audit_expr(end, active, audit) {
                audit.block_both(
                    expr.span,
                    "parameter-dependent sequence bounds are not differentiable",
                );
            }
            false
        }
        IrExprKind::CumSum(a) | IrExprKind::Rev(a) => audit_expr(a, active, audit),
        IrExprKind::Mad {
            arg,
            center,
            constant,
        } => {
            let act = audit_expr(arg, active, audit)
                || center
                    .as_deref()
                    .is_some_and(|c| audit_expr(c, active, audit))
                || audit_expr(constant, active, audit);
            if act {
                audit.block_both(expr.span, "`mad` is non-smooth and not differentiable");
            }
            act
        }
        IrExprKind::Order { arg, .. } | IrExprKind::Sort { arg, .. } | IrExprKind::Which(arg) => {
            let act = audit_expr(arg, active, audit);
            if act {
                audit.block_both(
                    expr.span,
                    "sorting/ordering/which on active parameters is not differentiable",
                );
            }
            act
        }
        IrExprKind::Sweep { mat, stats, .. } => {
            let act = audit_expr(mat, active, audit) || audit_expr(stats, active, audit);
            if act {
                audit.block_both(
                    expr.span,
                    "matrix `sweep` on active parameters is not supported in scalar AD lowering",
                );
            }
            act
        }
        IrExprKind::Scale { mat, .. } => {
            let act = audit_expr(mat, active, audit);
            if act {
                audit.block_both(
                    expr.span,
                    "matrix `scale` on active parameters is not supported in scalar AD lowering",
                );
            }
            act
        }
        IrExprKind::VecConcat(items) => items.iter().any(|it| audit_expr(it, active, audit)),
        IrExprKind::Rep { value, times } => {
            let va = audit_expr(value, active, audit);
            if audit_expr(times, active, audit) {
                audit.block_both(
                    times.span,
                    "parameter-dependent `rep` length is not differentiable",
                );
            }
            va
        }
        IrExprKind::ZerosVec(n) => {
            if audit_expr(n, active, audit) {
                audit.block_both(
                    n.span,
                    "parameter-dependent vector allocation length is not differentiable",
                );
            }
            false
        }
        IrExprKind::FieldAccess { target, .. } => audit_expr(target, active, audit),
        IrExprKind::StructInit { fields, .. } => {
            fields.iter().any(|(_, e)| audit_expr(e, active, audit))
        }
        IrExprKind::UserCall { args, .. } => {
            let any = args.iter().any(|a| audit_expr(a, active, audit));
            if any {
                audit.block_both(
                    expr.span,
                    "calling external helper function on active parameters inside `optim()` is not inlined for AD",
                );
            }
            any
        }
        IrExprKind::Optim(_) | IrExprKind::Uniroot { .. } | IrExprKind::Optimize1d { .. } => {
            audit.block_both(
                expr.span,
                "nested optimization inside AD objective is not differentiable",
            );
            true
        }
        IrExprKind::IsNa(arg) | IrExprKind::NaOmit(arg) => {
            let act = audit_expr(arg, active, audit);
            if act {
                audit.block_both(
                    expr.span,
                    "`is.na` / `na.omit` on active parameters is not differentiable",
                );
            }
            act
        }
        IrExprKind::Apply { mat, .. } => {
            let act = audit_expr(mat, active, audit);
            if act {
                audit.block_both(
                    expr.span,
                    "`apply` over active parameters is not yet lowered to scalar AD",
                );
            }
            act
        }
        IrExprKind::Sapply { iter, .. } => {
            let act = audit_expr(iter, active, audit);
            if act {
                audit.block_both(
                    expr.span,
                    "`sapply`/`lapply` over active parameters is not yet lowered to scalar AD",
                );
            }
            act
        }
        IrExprKind::ModelMatrix { data, .. } => {
            let act = audit_expr(data, active, audit);
            if act {
                audit.block_both(
                    expr.span,
                    "`model.matrix` on active parameters is not differentiable",
                );
            }
            act
        }
        IrExprKind::LmFit { x, y } | IrExprKind::GlmFit { x, y, .. } => {
            let act = audit_expr(x, active, audit) || audit_expr(y, active, audit);
            if act {
                audit.block_both(
                    expr.span,
                    "nested `lm.fit`/`glm.fit` on active parameters is not differentiable",
                );
            }
            act
        }
        IrExprKind::Integrate { lower, upper, .. } => {
            let act = audit_expr(lower, active, audit) || audit_expr(upper, active, audit);
            if act {
                audit.block_both(
                    expr.span,
                    "parameter-dependent `integrate` bounds are not yet lowered to AD",
                );
            }
            act
        }
        IrExprKind::Rnorm { n, mean, sd } => {
            let act = audit_expr(n, active, audit)
                || audit_expr(mean, active, audit)
                || audit_expr(sd, active, audit);
            if act {
                audit.block_both(
                    expr.span,
                    "stochastic `rnorm` inside AD objective is not differentiable",
                );
            }
            act
        }
        IrExprKind::Runif { n, min, max } => {
            let act = audit_expr(n, active, audit)
                || audit_expr(min, active, audit)
                || audit_expr(max, active, audit);
            if act {
                audit.block_both(
                    expr.span,
                    "stochastic `runif` inside AD objective is not differentiable",
                );
            }
            act
        }
    }
}

fn audit_linalg(
    la: &LinAlgOp,
    span: Span,
    active: &HashSet<String>,
    audit: &mut DiffAudit,
) -> bool {
    match la {
        LinAlgOp::MatVecMul(m, v) | LinAlgOp::CrossprodMatVec(m, v) => {
            let ma = audit_expr(m, active, audit);
            let va = audit_expr(v, active, audit);
            if ma {
                audit.block_both(
                    span,
                    "active matrix factor in matrix-vector product is not lowered to AD",
                );
            }
            ma || va
        }
        LinAlgOp::Dot(a, b) => {
            let aa = audit_expr(a, active, audit);
            let ba = audit_expr(b, active, audit);
            aa || ba
        }
        LinAlgOp::Nrow(a) | LinAlgOp::Ncol(a) | LinAlgOp::Length(a) => {
            let _ = audit_expr(a, active, audit);
            false
        }
        LinAlgOp::L2Norm(a) => audit_expr(a, active, audit),
        other => {
            // Check whether any sub-expression is active; constant linear algebra is fine!
            let any = linalg_has_active(other, active, audit);
            if any {
                audit.block_both(
                    span,
                    "matrix decomposition/product on active parameters is not supported in scalar AD lowering",
                );
            }
            any
        }
    }
}

fn linalg_has_active(la: &LinAlgOp, active: &HashSet<String>, audit: &mut DiffAudit) -> bool {
    match la {
        LinAlgOp::MatMul(a, b)
        | LinAlgOp::MatVecMul(a, b)
        | LinAlgOp::Dot(a, b)
        | LinAlgOp::CrossprodMatVec(a, b)
        | LinAlgOp::CrossprodMatMat(a, b)
        | LinAlgOp::TcrossprodMatMat(a, b)
        | LinAlgOp::SolveVec(a, b)
        | LinAlgOp::SolveMat(a, b)
        | LinAlgOp::QrSolve(a, b)
        | LinAlgOp::QrObjSolve(a, b)
        | LinAlgOp::DiagScaledIdentity(a, b)
        | LinAlgOp::Outer(a, b) => audit_expr(a, active, audit) || audit_expr(b, active, audit),
        LinAlgOp::Transpose(a)
        | LinAlgOp::CrossprodSelf(a)
        | LinAlgOp::TcrossprodSelf(a)
        | LinAlgOp::Inverse(a)
        | LinAlgOp::CholUpper(a)
        | LinAlgOp::QrFactor(a)
        | LinAlgOp::Svd(a)
        | LinAlgOp::SymEigen { mat: a, .. }
        | LinAlgOp::DiagIdentity(a)
        | LinAlgOp::DiagFromVec(a)
        | LinAlgOp::DiagExtract(a)
        | LinAlgOp::Nrow(a)
        | LinAlgOp::Ncol(a)
        | LinAlgOp::Length(a)
        | LinAlgOp::RowSums(a)
        | LinAlgOp::ColSums(a)
        | LinAlgOp::RowMeans(a)
        | LinAlgOp::ColMeans(a)
        | LinAlgOp::Det(a)
        | LinAlgOp::LogAbsDet(a)
        | LinAlgOp::Trace(a)
        | LinAlgOp::L2Norm(a) => audit_expr(a, active, audit),
        LinAlgOp::MatrixCtor {
            data, nrow, ncol, ..
        } => {
            audit_expr(data, active, audit)
                || audit_expr(nrow, active, audit)
                || audit_expr(ncol, active, audit)
        }
    }
}
