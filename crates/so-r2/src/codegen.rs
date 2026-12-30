//! Stage 5: Idiomatic, panic-free Rust module and golden R-oracle parity test codegen.
//!
//! Emits `#![forbid(unsafe_code)]`, zero-`unwrap`, zero-`panic!` Rust source code
//! targeting StatOxide's `so-core`, `so-linalg`, `so-special`, `so-dist`,
//! `so-autodiff`, and `so-optim` kernel crates, alongside a ready-to-run golden
//! parity test suite embedding exact traced inputs and 17-digit R outputs from
//! [`TraceArtifact`].

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;

use crate::autodiff_pass::{AutodiffMode, compute_active_vars, expr_is_active};
use crate::error::{DiagnosticCode, SoR2Diagnostic, Span};
use crate::ir::{
    AdLoweringPlan, BinaryMathOp, DistEvalKind, DistFamily, GlmFamilyIr, IrBinOp, IrClosure,
    IrExpr, IrExprKind, IrFunction, IrModule, IrParam, IrStmt, IrStruct, IrType, LinAlgOp,
    OptimMethod, OptimOp, ReduceOp, TypeOverrides, UnaryMathOp, expr_uses_rng, stmts_use_rng,
    to_rust_ident,
};
use crate::tracer::{TraceArtifact, TracedCall, TracedValue};

/// Configuration for Stage 3–5 compilation and code generation.
#[derive(Debug, Clone)]
pub struct CodegenConfig {
    /// Logical Rust module name used in generated doc headers.
    pub module_name: String,
    /// Automatic differentiation strategy for `optim(..., gr = NULL)`.
    pub ad_mode: AutodiffMode,
    /// When `true`, reject non-differentiable `optim()` objectives with `E004`
    /// instead of falling back to `FiniteDiffObjective` (`W001`).
    pub require_ad: bool,
    /// Explicit `--override name=type` parameter overrides.
    pub overrides: TypeOverrides,
    /// Relative tolerance embedded in generated golden parity tests.
    pub rtol: f64,
    /// Absolute tolerance embedded in generated golden parity tests.
    pub atol: f64,
    /// Whether to run `rustfmt` on emitted Rust source if available on `PATH`.
    pub run_rustfmt: bool,
    /// When `true` (`--infer-adapter`), emit `so-infer` composable inference and/or
    /// `ResamplingPlan` bootstrap wrappers alongside compiled estimators and oracle tests.
    pub emit_infer_adapter: bool,
    /// Optional explicit list of formal R parameter names (`--infer-obs-param <name>`)
    /// treated as row-indexed observation inputs (`len == m` / `nrows == m`) when
    /// disambiguating $m == p$ traces for `so-infer` adapter generation.
    pub infer_obs_params: Option<Vec<String>>,
    /// When `true` (`--parallel`), lower pure `apply`/`sapply`/`lapply`/`vapply`
    /// functionals onto Rayon `into_par_iter()` (and `SoRng::split_streams` when
    /// RNG draws are present).
    pub parallel: bool,
}

impl Default for CodegenConfig {
    fn default() -> Self {
        Self {
            module_name: "translated_estimator".to_owned(),
            ad_mode: AutodiffMode::Auto,
            require_ad: false,
            overrides: TypeOverrides::default(),
            rtol: 1e-8,
            atol: 1e-10,
            run_rustfmt: false,
            emit_infer_adapter: false,
            infer_obs_params: None,
            parallel: false,
        }
    }
}

/// Output artifact emitted by Stage 5 codegen.
#[derive(Debug, Clone)]
pub struct GeneratedArtifact {
    /// Complete `#![forbid(unsafe_code)]`, panic-free Rust module source.
    pub rust_source: String,
    /// Companion golden parity test module (`#[cfg(test)] mod oracle_parity_tests`).
    pub oracle_test_source: String,
    /// Non-fatal compiler warnings accumulated across Stages 2–5.
    pub diagnostics: Vec<SoR2Diagnostic>,
    /// Autodiff strategy selected for `optim()` calls, if any.
    pub ad_strategy_used: Option<AutodiffMode>,
}

/// On-demand private runtime helpers emitted strictly when referenced by generated code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Helper {
    CheckedIndex1To0,
    CheckedUsize,
    CheckedUsizeF64,
    CrossprodMatVec,
    VecBinop,
    VecBoolBinop,
    MatBinop,
    MatVecBinop,
    VecMatBinop,
    MatMap,
    DiagExtract,
    NeumaierMean,
    WelfordVar,
    Median,
    Mad,
    Order,
    Sort,
    Sweep,
    Scale,
    VecMin,
    VecMax,
    OptimOutput,
    SymEigen,
    AdMatVecMul,
    AdCrossprodMatVec,
    AdVecBinop,
    AdConstVecBinop,
    AdVecConstBinop,
    AdNormLogPdf,
    DualMatVecMul,
    DualCrossprodMatVec,
    DualVecBinop,
    DualConstVecBinop,
    DualVecConstBinop,
    HyperDualMatVecMul,
    HyperDualCrossprodMatVec,
    HyperDualVecBinop,
    HyperDualConstVecBinop,
    HyperDualVecConstBinop,
}

/// Emit Rust source code and golden parity test code from a lowered, AD-enriched [`IrModule`].
#[must_use]
pub fn emit_rust_module(
    module: &IrModule,
    trace: &TraceArtifact,
    cfg: &CodegenConfig,
    ad_strategy_used: Option<AutodiffMode>,
) -> GeneratedArtifact {
    let mut helpers = BTreeSet::new();
    let rng_fns: HashSet<String> = module
        .functions
        .iter()
        .filter(|f| f.uses_rng)
        .map(|f| f.rust_name.clone())
        .collect();

    let mut rendered_free_fns = Vec::new();
    let mut rendered_s3_impls: indexmap::IndexMap<String, Vec<String>> = indexmap::IndexMap::new();

    for func in &module.functions {
        let mut fc = FnEmitter::new(func, &mut helpers, cfg.parallel, &rng_fns);
        if let Some(s3) = &func.s3_method {
            let method_code = fc.emit_s3_method(s3);
            rendered_s3_impls
                .entry(s3.target_struct.clone())
                .or_default()
                .push(method_code);
        } else {
            rendered_free_fns.push(fc.emit_function());
        }
    }

    let mut out = String::with_capacity(4096);
    let ad_label = match ad_strategy_used {
        Some(AutodiffMode::ReverseGraph) => "so-autodiff ReverseGraph (CompiledGraph)",
        Some(AutodiffMode::ForwardDual) => "so-autodiff ForwardDual (Dual)",
        Some(AutodiffMode::HyperDual) => "so-autodiff HyperDual (TwiceDiffObjective / Newton)",
        Some(AutodiffMode::FiniteDiff) => "so-optim FiniteDiffObjective",
        Some(AutodiffMode::Auto) | None => "none (analytic estimator)",
    };

    let _ = writeln!(
        out,
        "//! Auto-generated StatOxide Rust module `{}` translated from `{}` by `so-r2`.",
        cfg.module_name, module.filename
    );
    let _ = writeln!(out, "//!");
    let _ = writeln!(
        out,
        "//! - Traced R runtime: `{}`",
        trace.metadata.r_version
    );
    let _ = writeln!(out, "//! - Autodiff lowering: `{ad_label}`");
    let _ = writeln!(out);
    let _ = writeln!(out, "#![forbid(unsafe_code)]");
    let _ = writeln!(
        out,
        "#![allow(unused_variables, unused_mut, unused_parens, reason = \"so-r2 generated code\")]"
    );
    let _ = writeln!(out);

    // Emit synthesized result structs and any inherent S3 `impl <Cls>` blocks.
    for st in &module.structs {
        emit_struct(&mut out, st);
        let _ = writeln!(out);
        if let Some(methods) = rendered_s3_impls.shift_remove(&st.name) {
            let _ = writeln!(out, "impl {} {{", st.name);
            for m in methods {
                out.push_str(&m);
                let _ = writeln!(out);
            }
            let _ = writeln!(out, "}}");
            let _ = writeln!(out);
        }
    }
    for (target_struct, methods) in rendered_s3_impls {
        let _ = writeln!(out, "impl {target_struct} {{");
        for m in methods {
            out.push_str(&m);
            let _ = writeln!(out);
        }
        let _ = writeln!(out, "}}");
        let _ = writeln!(out);
    }

    // Emit standalone functions.
    for fn_code in &rendered_free_fns {
        out.push_str(fn_code);
        let _ = writeln!(out);
    }

    // Emit opt-in `so-infer` composable inference / paired resampling adapters.
    let infer_plans = if cfg.emit_infer_adapter {
        plan_infer_adapters(module, "", trace, cfg).unwrap_or_default()
    } else {
        Vec::new()
    };
    for plan in &infer_plans {
        emit_infer_adapter(&mut out, module, cfg, plan);
    }

    // Emit strictly needed private helpers.
    for helper in &helpers {
        emit_helper(&mut out, *helper);
        let _ = writeln!(out);
    }

    let oracle_test_source = emit_oracle_tests(module, trace, cfg, ad_strategy_used, &infer_plans);

    GeneratedArtifact {
        rust_source: out,
        oracle_test_source,
        diagnostics: module.warnings.clone(),
        ad_strategy_used,
    }
}

fn struct_is_serde_derivable(st: &IrStruct) -> bool {
    st.fields
        .iter()
        .all(|(_, _, ty)| !matches!(ty, IrType::MatF64))
}

fn emit_struct(out: &mut String, st: &IrStruct) {
    let _ = writeln!(
        out,
        "/// Result structure synthesized from R `list(...)` return."
    );
    if struct_is_serde_derivable(st) {
        let _ = writeln!(
            out,
            "#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]"
        );
    } else {
        let _ = writeln!(out, "#[derive(Debug, Clone, PartialEq)]");
    }
    let _ = writeln!(out, "pub struct {} {{", st.name);
    for (rust_field, orig_field, ty) in &st.fields {
        let _ = writeln!(out, "    /// Field `{orig_field}`.");
        let _ = writeln!(out, "    pub {rust_field}: {},", rust_owned_type(ty));
    }
    let _ = writeln!(out, "}}");
}

fn rust_param_type(ty: &IrType) -> String {
    match ty {
        IrType::ScalarF64 => "f64".to_owned(),
        IrType::ScalarI64 => "i64".to_owned(),
        IrType::ScalarBool => "bool".to_owned(),
        IrType::ScalarStr | IrType::Formula => "&str".to_owned(),
        IrType::VecF64 => "&[f64]".to_owned(),
        IrType::VecI64 => "&[i64]".to_owned(),
        IrType::VecBool => "&[bool]".to_owned(),
        IrType::MatF64 => "so_linalg::MatRef<'_, f64>".to_owned(),
        IrType::Table => "&so_core::TableView<'_>".to_owned(),
        IrType::Struct(name) => format!("&{name}"),
        IrType::Option(inner) => format!("Option<{}>", rust_param_type(inner)),
        _ => "f64".to_owned(),
    }
}

fn rust_owned_type(ty: &IrType) -> String {
    match ty {
        IrType::ScalarF64 => "f64".to_owned(),
        IrType::ScalarI64 => "i64".to_owned(),
        IrType::ScalarBool => "bool".to_owned(),
        IrType::ScalarStr | IrType::Formula => "String".to_owned(),
        IrType::VecF64 => "Vec<f64>".to_owned(),
        IrType::VecI64 => "Vec<i64>".to_owned(),
        IrType::VecBool => "Vec<bool>".to_owned(),
        IrType::MatF64 => "so_linalg::Mat<f64>".to_owned(),
        IrType::Table => "so_core::Table".to_owned(),
        IrType::Struct(name) => name.clone(),
        IrType::Option(inner) => format!("Option<{}>", rust_owned_type(inner)),
        IrType::Unit => "()".to_owned(),
        _ => "f64".to_owned(),
    }
}

/// Strip a redundant matching outer `(...)` pair when balanced across the full expression.
fn strip_outer_parens(expr: &str) -> String {
    let mut s = expr.trim();
    while s.starts_with('(') && s.ends_with(')') {
        let mut depth = 0i32;
        let mut wraps_all = true;
        for (idx, ch) in s.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 && idx + 1 < s.len() {
                        wraps_all = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if wraps_all && depth == 0 {
            s = s[1..s.len() - 1].trim();
        } else {
            break;
        }
    }
    s.to_owned()
}

/// Wrap `expr` in `(...)` unless it is a single balanced `{ ... }` block or simple
/// atomic path/identifier expression.
fn wrap_if_compound(expr: &str) -> String {
    let clean = strip_outer_parens(expr);
    if clean.starts_with('{') && clean.ends_with('}') {
        let mut depth = 0i32;
        let mut single_block = true;
        for (idx, ch) in clean.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 && idx + 1 < clean.len() {
                        single_block = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if single_block && depth == 0 {
            return clean;
        }
    }
    let is_simple = !clean.is_empty()
        && clean.chars().all(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '(' | ')' | '[' | ']')
        })
        && !clean.starts_with('-');
    if is_simple {
        clean
    } else {
        format!("({clean})")
    }
}

/// Format an `f64` literal losslessly in valid Rust syntax without triggering `lossy_float_literal`.
#[must_use]
pub fn format_f64_lit(v: f64) -> String {
    if v.is_nan() {
        "f64::NAN".to_owned()
    } else if v == f64::INFINITY {
        "f64::INFINITY".to_owned()
    } else if v == f64::NEG_INFINITY {
        "f64::NEG_INFINITY".to_owned()
    } else {
        let s = format!("{v:?}");
        if s.contains('.') || s.contains('e') || s.contains('E') {
            format!("{s}_f64")
        } else {
            format!("{s}.0_f64")
        }
    }
}

struct FnEmitter<'a> {
    func: &'a IrFunction,
    helpers: &'a mut BTreeSet<Helper>,
    ref_params: HashMap<String, IrType>,
    parallel: bool,
    rng_fns: &'a HashSet<String>,
    rng_var: String,
}

impl<'a> FnEmitter<'a> {
    fn new(
        func: &'a IrFunction,
        helpers: &'a mut BTreeSet<Helper>,
        parallel: bool,
        rng_fns: &'a HashSet<String>,
    ) -> Self {
        let mut ref_params = HashMap::new();
        for p in &func.params {
            if matches!(
                p.ty,
                IrType::MatF64
                    | IrType::VecF64
                    | IrType::VecI64
                    | IrType::VecBool
                    | IrType::ScalarStr
                    | IrType::Formula
            ) {
                ref_params.insert(p.rust_name.clone(), p.ty.clone());
            }
        }
        Self {
            func,
            helpers,
            ref_params,
            parallel,
            rng_fns,
            rng_var: "rng".to_owned(),
        }
    }

    fn emit_function(&mut self) -> String {
        let mut out = String::new();
        if self.func.doc_comments.is_empty() {
            let _ = writeln!(
                out,
                "/// Translated from R function `{}`.",
                self.func.r_name
            );
        } else {
            for line in &self.func.doc_comments {
                let _ = writeln!(out, "/// {line}");
            }
        }
        let _ = writeln!(out, "///");
        let _ = writeln!(out, "/// # Errors");
        let _ = writeln!(out, "///");
        let _ = writeln!(
            out,
            "/// Returns a typed [`so_core::SoError`] on non-finite input, dimension mismatch, singularity, or non-convergence."
        );

        let mut params_sig: Vec<String> = self
            .func
            .params
            .iter()
            .map(|p| format!("{}: {}", p.rust_name, rust_param_type(&p.ty)))
            .collect();
        if self.func.uses_rng {
            params_sig.push("rng: &mut so_core::SoRng".to_owned());
        }
        let ret_ty = rust_owned_type(&self.func.return_ty);

        let _ = writeln!(
            out,
            "pub fn {}({}) -> so_core::SoResult<{ret_ty}> {{",
            self.func.rust_name,
            params_sig.join(", ")
        );

        // Input validation prologue.
        for p in &self.func.params {
            emit_param_validation(&mut out, p);
        }

        // Function body statements.
        for stmt in &self.func.body {
            self.emit_stmt(&mut out, stmt, 1);
        }

        // Implicit return expression.
        if let Some(ret_expr) = &self.func.return_expr {
            let expr_code = strip_outer_parens(&self.emit_owned(ret_expr));
            let _ = writeln!(out, "    Ok({expr_code})");
        } else if self.func.return_ty == IrType::Unit {
            let _ = writeln!(out, "    Ok(())");
        }

        let _ = writeln!(out, "}}");
        out
    }

    fn emit_s3_method(&mut self, s3: &crate::ir::IrS3Method) -> String {
        let mut out = String::new();
        if self.func.doc_comments.is_empty() {
            let _ = writeln!(
                out,
                "    /// S3 method `{}` lowered from R function `{}`.",
                s3.generic, self.func.r_name
            );
        } else {
            for line in &self.func.doc_comments {
                let _ = writeln!(out, "    /// {line}");
            }
        }
        let _ = writeln!(out, "    ///");
        let _ = writeln!(out, "    /// # Errors");
        let _ = writeln!(out, "    ///");
        let _ = writeln!(
            out,
            "    /// Returns a typed [`so_core::SoError`] on invalid input or numerical failure."
        );

        let mut params_sig = vec!["&self".to_owned()];
        for p in self.func.params.iter().skip(1) {
            params_sig.push(format!("{}: {}", p.rust_name, rust_param_type(&p.ty)));
        }
        if self.func.uses_rng {
            params_sig.push("rng: &mut so_core::SoRng".to_owned());
        }
        let ret_ty = rust_owned_type(&self.func.return_ty);

        let _ = writeln!(
            out,
            "    pub fn {}({}) -> so_core::SoResult<{ret_ty}> {{",
            s3.method_name,
            params_sig.join(", ")
        );

        if let Some(self_param) = self.func.params.first() {
            let _ = writeln!(out, "        let {} = self;", self_param.rust_name);
        }

        // Input validation prologue for non-self parameters.
        for p in self.func.params.iter().skip(1) {
            let mut tmp = String::new();
            emit_param_validation(&mut tmp, p);
            for line in tmp.lines() {
                let _ = writeln!(out, "    {line}");
            }
        }

        for stmt in &self.func.body {
            self.emit_stmt(&mut out, stmt, 2);
        }

        if let Some(ret_expr) = &self.func.return_expr {
            let expr_code = strip_outer_parens(&self.emit_owned(ret_expr));
            let _ = writeln!(out, "        Ok({expr_code})");
        } else if self.func.return_ty == IrType::Unit {
            let _ = writeln!(out, "        Ok(())");
        }

        let _ = writeln!(out, "    }}");
        out
    }

    fn emit_stmt(&mut self, out: &mut String, stmt: &IrStmt, indent: usize) {
        let pad = "    ".repeat(indent);
        match stmt {
            IrStmt::Let {
                name,
                mutable,
                value,
                ..
            } => {
                let kw = if *mutable { "let mut" } else { "let" };
                let val_code = strip_outer_parens(&self.emit_owned(value));
                let _ = writeln!(out, "{pad}{kw} {name} = {val_code};");
            }
            IrStmt::Assign { name, value } => {
                let val_code = strip_outer_parens(&self.emit_owned(value));
                let _ = writeln!(out, "{pad}{name} = {val_code};");
            }
            IrStmt::AssignVecElem1To0 {
                target,
                index,
                value,
            } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let idx_code = self.emit_i64(index);
                let val_code = self.emit_owned(value);
                let _ = writeln!(out, "{pad}{{");
                let _ = writeln!(
                    out,
                    "{pad}    let __idx = so_r2_checked_index_1to0({idx_code}, {target}.len(), \"{target}[]\")?;"
                );
                let _ = writeln!(out, "{pad}    {target}[__idx] = {val_code};");
                let _ = writeln!(out, "{pad}}}");
            }
            IrStmt::AssignMatElem1To0 {
                target,
                row,
                col,
                value,
            } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let r_code = self.emit_i64(row);
                let c_code = self.emit_i64(col);
                let val_code = self.emit_f64(value);
                let _ = writeln!(out, "{pad}{{");
                let _ = writeln!(
                    out,
                    "{pad}    let __r = so_r2_checked_index_1to0({r_code}, {target}.nrows(), \"{target}[r, ]\")?;"
                );
                let _ = writeln!(
                    out,
                    "{pad}    let __c = so_r2_checked_index_1to0({c_code}, {target}.ncols(), \"{target}[, c]\")?;"
                );
                let _ = writeln!(out, "{pad}    {target}[(__r, __c)] = {val_code};");
                let _ = writeln!(out, "{pad}}}");
            }
            IrStmt::AssignMatCol1To0 { target, col, value } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let c_code = self.emit_i64(col);
                let val_code = self.emit_f64_vec_ref(value);
                let _ = writeln!(out, "{pad}{{");
                let _ = writeln!(
                    out,
                    "{pad}    let __c = so_r2_checked_index_1to0({c_code}, {target}.ncols(), \"{target}[, c]\")?;"
                );
                let _ = writeln!(out, "{pad}    let __v = {val_code};");
                let _ = writeln!(
                    out,
                    "{pad}    if __v.len() != {target}.nrows() {{ return Err(so_core::SoError::DimensionMismatch {{ context: \"{target}[, c]\".to_owned(), expected: {target}.nrows(), actual: __v.len() }}); }}"
                );
                let _ = writeln!(
                    out,
                    "{pad}    for (__i, &__x) in __v.iter().enumerate() {{ {target}[(__i, __c)] = __x; }}"
                );
                let _ = writeln!(out, "{pad}}}");
            }
            IrStmt::AssignMatRow1To0 { target, row, value } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let r_code = self.emit_i64(row);
                let val_code = self.emit_f64_vec_ref(value);
                let _ = writeln!(out, "{pad}{{");
                let _ = writeln!(
                    out,
                    "{pad}    let __r = so_r2_checked_index_1to0({r_code}, {target}.nrows(), \"{target}[r, ]\")?;"
                );
                let _ = writeln!(out, "{pad}    let __v = {val_code};");
                let _ = writeln!(
                    out,
                    "{pad}    if __v.len() != {target}.ncols() {{ return Err(so_core::SoError::DimensionMismatch {{ context: \"{target}[r, ]\".to_owned(), expected: {target}.ncols(), actual: __v.len() }}); }}"
                );
                let _ = writeln!(
                    out,
                    "{pad}    for (__j, &__x) in __v.iter().enumerate() {{ {target}[(__r, __j)] = __x; }}"
                );
                let _ = writeln!(out, "{pad}}}");
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_code = self.emit_expr(cond);
                let _ = writeln!(out, "{pad}if {cond_code} {{");
                for s in then_body {
                    self.emit_stmt(out, s, indent + 1);
                }
                if else_body.is_empty() {
                    let _ = writeln!(out, "{pad}}}");
                } else {
                    let _ = writeln!(out, "{pad}}} else {{");
                    for s in else_body {
                        self.emit_stmt(out, s, indent + 1);
                    }
                    let _ = writeln!(out, "{pad}}}");
                }
            }
            IrStmt::ForRange {
                var,
                start,
                end,
                descending,
                body,
            } => {
                let s_code = self.emit_i64(start);
                let e_code = self.emit_i64(end);
                if *descending {
                    let _ = writeln!(out, "{pad}for {var} in (({s_code})..=({e_code})).rev() {{");
                } else {
                    let _ = writeln!(out, "{pad}for {var} in ({s_code})..=({e_code}) {{");
                }
                for s in body {
                    self.emit_stmt(out, s, indent + 1);
                }
                let _ = writeln!(out, "{pad}}}");
            }
            IrStmt::While { cond, body } => {
                let c_code = self.emit_expr(cond);
                let _ = writeln!(out, "{pad}while {c_code} {{");
                for s in body {
                    self.emit_stmt(out, s, indent + 1);
                }
                let _ = writeln!(out, "{pad}}}");
            }
            IrStmt::Return(Some(expr)) => {
                let val_code = strip_outer_parens(&self.emit_owned(expr));
                let _ = writeln!(out, "{pad}return Ok({val_code});");
            }
            IrStmt::Return(None) => {
                let _ = writeln!(out, "{pad}return Ok(());");
            }
            IrStmt::Break => {
                let _ = writeln!(out, "{pad}break;");
            }
            IrStmt::Continue => {
                let _ = writeln!(out, "{pad}continue;");
            }
            IrStmt::Expr(expr) => {
                let e_code = self.emit_expr(expr);
                let _ = writeln!(out, "{pad}let _ = {e_code};");
            }
        }
    }

    fn emit_mat_ref(&mut self, expr: &IrExpr) -> String {
        if let IrExprKind::Var(name) = &expr.kind {
            if self.ref_params.get(name) == Some(&IrType::MatF64) {
                return name.clone();
            }
            return format!("{name}.as_ref()");
        }
        format!("({}).as_ref()", self.emit_expr(expr))
    }

    fn emit_mat_binding(&mut self, expr: &IrExpr, var: &str) -> String {
        if let IrExprKind::Var(name) = &expr.kind {
            if self.ref_params.get(name) == Some(&IrType::MatF64) {
                return format!("let {var} = {name};");
            }
            return format!("let {var} = {name}.as_ref();");
        }
        let owned = self.emit_owned(expr);
        format!("let {var}_owner = {owned}; let {var} = {var}_owner.as_ref();")
    }

    fn emit_vec_slice(&mut self, expr: &IrExpr) -> String {
        if let IrExprKind::Var(name) = &expr.kind {
            if matches!(
                self.ref_params.get(name),
                Some(IrType::VecF64 | IrType::VecI64 | IrType::VecBool)
            ) {
                return name.clone();
            }
            return format!("{name}.as_slice()");
        }
        format!("({}).as_slice()", self.emit_expr(expr))
    }

    fn emit_vec_ref(&mut self, expr: &IrExpr) -> String {
        if let IrExprKind::Var(name) = &expr.kind {
            if matches!(
                self.ref_params.get(name),
                Some(IrType::VecF64 | IrType::VecI64 | IrType::VecBool)
            ) {
                return name.clone();
            }
            return format!("{name}.as_slice()");
        }
        format!("&({})", self.emit_expr(expr))
    }

    fn emit_f64_vec_ref(&mut self, expr: &IrExpr) -> String {
        match expr.ty {
            IrType::VecF64 => self.emit_vec_ref(expr),
            IrType::VecI64 => {
                let s = self.emit_vec_slice(expr);
                format!("&({s}.iter().map(|&__v| __v as f64).collect::<Vec<f64>>())")
            }
            IrType::VecBool => {
                let s = self.emit_vec_slice(expr);
                format!(
                    "&({s}.iter().map(|&__b| if __b {{ 1.0_f64 }} else {{ 0.0_f64 }}).collect::<Vec<f64>>())"
                )
            }
            _ => format!("&[{}]", self.emit_f64(expr)),
        }
    }

    fn emit_f64_vec_slice(&mut self, expr: &IrExpr) -> String {
        match expr.ty {
            IrType::VecF64 => self.emit_vec_slice(expr),
            IrType::VecI64 => {
                let s = self.emit_vec_slice(expr);
                format!("({s}.iter().map(|&__v| __v as f64).collect::<Vec<f64>>()).as_slice()")
            }
            IrType::VecBool => {
                let s = self.emit_vec_slice(expr);
                format!(
                    "({s}.iter().map(|&__b| if __b {{ 1.0_f64 }} else {{ 0.0_f64 }}).collect::<Vec<f64>>()).as_slice()"
                )
            }
            _ => format!("([{}]).as_slice()", self.emit_f64(expr)),
        }
    }

    fn emit_owned(&mut self, expr: &IrExpr) -> String {
        if let IrExprKind::Var(name) = &expr.kind {
            if let Some(pty) = self.ref_params.get(name) {
                return match pty {
                    IrType::MatF64 => format!("{name}.to_owned_mat()"),
                    IrType::ScalarStr | IrType::Formula => {
                        format!("{name}.to_owned()")
                    }
                    IrType::VecF64 | IrType::VecI64 | IrType::VecBool => format!("{name}.to_vec()"),
                    _ => name.clone(),
                };
            }
            if matches!(
                expr.ty,
                IrType::VecF64
                    | IrType::VecI64
                    | IrType::VecBool
                    | IrType::MatF64
                    | IrType::ScalarStr
                    | IrType::Struct(_)
            ) {
                return format!("{name}.clone()");
            }
            return name.clone();
        }
        self.emit_expr(expr)
    }

    fn emit_f64(&mut self, expr: &IrExpr) -> String {
        let code = self.emit_expr(expr);
        match expr.ty {
            IrType::ScalarI64 => format!("{} as f64", wrap_if_compound(&code)),
            IrType::ScalarBool => format!(
                "if {} {{ 1.0_f64 }} else {{ 0.0_f64 }}",
                strip_outer_parens(&code)
            ),
            _ => code,
        }
    }

    fn emit_i64(&mut self, expr: &IrExpr) -> String {
        let code = self.emit_expr(expr);
        match expr.ty {
            IrType::ScalarF64 => format!("{}.round() as i64", wrap_if_compound(&code)),
            IrType::ScalarBool => format!(
                "if {} {{ 1_i64 }} else {{ 0_i64 }}",
                strip_outer_parens(&code)
            ),
            _ => code,
        }
    }

    fn emit_usize(&mut self, expr: &IrExpr, ctx: &str) -> String {
        if expr.ty == IrType::ScalarF64 {
            self.helpers.insert(Helper::CheckedUsizeF64);
            let v = self.emit_expr(expr);
            format!("so_r2_checked_usize_f64({v}, \"{ctx}\")?")
        } else {
            self.helpers.insert(Helper::CheckedUsize);
            let v = self.emit_i64(expr);
            format!("so_r2_checked_usize({v}, \"{ctx}\")?")
        }
    }

    fn emit_expr(&mut self, expr: &IrExpr) -> String {
        match &expr.kind {
            IrExprKind::Float(v) => format_f64_lit(*v),
            IrExprKind::Int(v) => format!("{v}_i64"),
            IrExprKind::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
            IrExprKind::Str(s) => format!("{s:?}.to_owned()"),
            IrExprKind::Var(name) => name.clone(),
            IrExprKind::Neg(inner) => match inner.ty {
                IrType::VecF64 => {
                    let s = self.emit_vec_slice(inner);
                    format!("{s}.iter().map(|&__v| -__v).collect::<Vec<f64>>()")
                }
                IrType::MatF64 => {
                    self.helpers.insert(Helper::MatMap);
                    let m = self.emit_mat_ref(inner);
                    format!("so_r2_mat_map({m}, |__v| -__v)")
                }
                _ => format!("-{}", wrap_if_compound(&self.emit_expr(inner))),
            },
            IrExprKind::Not(inner) => match inner.ty {
                IrType::VecBool => {
                    let s = self.emit_vec_slice(inner);
                    format!("{s}.iter().map(|&__b| !__b).collect::<Vec<bool>>()")
                }
                _ => format!("!{}", wrap_if_compound(&self.emit_expr(inner))),
            },
            IrExprKind::CastF64(inner) => self.emit_f64(inner),
            IrExprKind::AsVecF64(inner) => match inner.ty {
                IrType::VecF64 => self.emit_owned(inner),
                IrType::VecI64 => {
                    let s = self.emit_vec_slice(inner);
                    format!("{s}.iter().map(|&__v| __v as f64).collect::<Vec<f64>>()")
                }
                IrType::VecBool => {
                    let s = self.emit_vec_slice(inner);
                    format!(
                        "{s}.iter().map(|&__b| if __b {{ 1.0_f64 }} else {{ 0.0_f64 }}).collect::<Vec<f64>>()"
                    )
                }
                IrType::MatF64 => {
                    let mb = self.emit_mat_binding(inner, "__m");
                    format!(
                        "{{ {mb} let mut __v = Vec::with_capacity(__m.nrows() * __m.ncols()); for __j in 0..__m.ncols() {{ for __i in 0..__m.nrows() {{ __v.push(__m[(__i, __j)]); }} }} __v }}"
                    )
                }
                _ => format!("vec![{}]", self.emit_f64(inner)),
            },
            IrExprKind::Binary { op, lhs, rhs } => self.emit_binary(*op, lhs, rhs),
            IrExprKind::LinAlg(la) => self.emit_linalg(la),
            IrExprKind::UnaryMath { op, arg } => self.emit_unary_math(*op, arg),
            IrExprKind::BinaryMath { op, lhs, rhs } => self.emit_binary_math(*op, lhs, rhs),
            IrExprKind::Reduce { op, arg } => self.emit_reduce(*op, arg),
            IrExprKind::Dist {
                family,
                eval,
                x,
                log_p,
            } => self.emit_dist(family, *eval, x, *log_p),
            IrExprKind::VecConcat(items) => {
                if expr.ty == IrType::VecBool {
                    let mut stmts = String::from("{ let mut __v: Vec<bool> = Vec::new(); ");
                    for it in items {
                        if it.ty == IrType::VecBool {
                            let s = self.emit_vec_slice(it);
                            let _ = write!(stmts, "__v.extend_from_slice({s}); ");
                        } else {
                            let e = self.emit_expr(it);
                            let _ = write!(stmts, "__v.push({e}); ");
                        }
                    }
                    stmts.push_str("__v }");
                    stmts
                } else {
                    let mut stmts = String::from("{ let mut __v: Vec<f64> = Vec::new(); ");
                    for it in items {
                        if it.ty == IrType::VecF64 {
                            let s = self.emit_vec_slice(it);
                            let _ = write!(stmts, "__v.extend_from_slice({s}); ");
                        } else {
                            let e = self.emit_f64(it);
                            let _ = write!(stmts, "__v.push({e}); ");
                        }
                    }
                    stmts.push_str("__v }");
                    stmts
                }
            }
            IrExprKind::Rep { value, times } => {
                let n = self.emit_usize(times, "rep");
                if expr.ty == IrType::VecBool {
                    let v = self.emit_expr(value);
                    format!("vec![{v}; {n}]")
                } else {
                    let v = self.emit_f64(value);
                    format!("vec![{v}; {n}]")
                }
            }
            IrExprKind::ZerosVec(n_expr) => {
                let n = self.emit_usize(n_expr, "numeric");
                format!("vec![0.0_f64; {n}]")
            }
            IrExprKind::IfElse { cond, yes, no } => self.emit_ifelse(cond, yes, no),
            IrExprKind::IfExpr {
                cond,
                then_expr,
                else_expr,
            } => {
                let c = self.emit_expr(cond);
                let t = self.emit_owned(then_expr);
                let e = self.emit_owned(else_expr);
                format!("(if {c} {{ {t} }} else {{ {e} }})")
            }
            IrExprKind::IndexVec1To0 { target, index } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let s = self.emit_vec_ref(target);
                let idx = self.emit_i64(index);
                format!(
                    "{{ let __s = {s}; let __i = so_r2_checked_index_1to0({idx}, __s.len(), \"vector index\")?; __s[__i] }}"
                )
            }
            IrExprKind::IndexMatElem1To0 { target, row, col } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let mb = self.emit_mat_binding(target, "__m");
                let r = self.emit_i64(row);
                let c = self.emit_i64(col);
                format!(
                    "{{ {mb} let __r = so_r2_checked_index_1to0({r}, __m.nrows(), \"matrix row\")?; let __c = so_r2_checked_index_1to0({c}, __m.ncols(), \"matrix col\")?; __m[(__r, __c)] }}"
                )
            }
            IrExprKind::IndexMatCol1To0 { target, col } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let mb = self.emit_mat_binding(target, "__m");
                let c = self.emit_i64(col);
                format!(
                    "{{ {mb} let __c = so_r2_checked_index_1to0({c}, __m.ncols(), \"matrix col\")?; (0..__m.nrows()).map(|__i| __m[(__i, __c)]).collect::<Vec<f64>>() }}"
                )
            }
            IrExprKind::IndexMatRow1To0 { target, row } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let mb = self.emit_mat_binding(target, "__m");
                let r = self.emit_i64(row);
                format!(
                    "{{ {mb} let __r = so_r2_checked_index_1to0({r}, __m.nrows(), \"matrix row\")?; (0..__m.ncols()).map(|__j| __m[(__r, __j)]).collect::<Vec<f64>>() }}"
                )
            }
            IrExprKind::IndexVecByIdx1To0 { target, indices } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let ts = self.emit_vec_ref(target);
                let is = self.emit_vec_ref(indices);
                format!(
                    "{{ let __s = {ts}; let __idx = {is}; let mut __out = Vec::with_capacity(__idx.len()); for &__k in __idx {{ let __i = so_r2_checked_index_1to0(__k, __s.len(), \"vector gather\")?; __out.push(__s[__i]); }} __out }}"
                )
            }
            IrExprKind::IndexVecByMask { target, mask } => {
                let ts = self.emit_vec_ref(target);
                let ms = self.emit_vec_ref(mask);
                format!(
                    "{{ let __s = {ts}; let __m = {ms}; if __s.len() != __m.len() {{ return Err(so_core::SoError::DimensionMismatch {{ context: \"vector mask\".to_owned(), expected: __s.len(), actual: __m.len() }}); }} let mut __out = Vec::new(); for (&__v, &__b) in __s.iter().zip(__m.iter()) {{ if __b {{ __out.push(__v); }} }} __out }}"
                )
            }
            IrExprKind::IndexMatRows1To0 { target, rows } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let mb = self.emit_mat_binding(target, "__m");
                let rs = self.emit_vec_ref(rows);
                format!(
                    "{{ {mb} let __rs = {rs}; let mut __idx = Vec::with_capacity(__rs.len()); for &__k in __rs {{ __idx.push(so_r2_checked_index_1to0(__k, __m.nrows(), \"matrix row gather\")?); }} so_linalg::Mat::from_fn(__idx.len(), __m.ncols(), |__i, __j| __m[(__idx[__i], __j)]) }}"
                )
            }
            IrExprKind::IndexMatRowsByMask { target, mask } => {
                let mb = self.emit_mat_binding(target, "__m");
                let ms = self.emit_vec_ref(mask);
                format!(
                    "{{ {mb} let __mask = {ms}; if __m.nrows() != __mask.len() {{ return Err(so_core::SoError::DimensionMismatch {{ context: \"matrix row mask\".to_owned(), expected: __m.nrows(), actual: __mask.len() }}); }} let __idx: Vec<usize> = __mask.iter().enumerate().filter_map(|(__i, &__b)| if __b {{ Some(__i) }} else {{ None }}).collect(); so_linalg::Mat::from_fn(__idx.len(), __m.ncols(), |__i, __j| __m[(__idx[__i], __j)]) }}"
                )
            }
            IrExprKind::IndexMatCols1To0 { target, cols } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let mb = self.emit_mat_binding(target, "__m");
                let cs = self.emit_vec_ref(cols);
                format!(
                    "{{ {mb} let __cs = {cs}; let mut __idx = Vec::with_capacity(__cs.len()); for &__k in __cs {{ __idx.push(so_r2_checked_index_1to0(__k, __m.ncols(), \"matrix col gather\")?); }} so_linalg::Mat::from_fn(__m.nrows(), __idx.len(), |__i, __j| __m[(__i, __idx[__j])]) }}"
                )
            }
            IrExprKind::SeqRange { start, end } => {
                let s = self.emit_i64(start);
                let e = self.emit_i64(end);
                format!(
                    "{{ let __s = {s}; let __e = {e}; if __s <= __e {{ (__s..=__e).collect::<Vec<i64>>() }} else {{ (__e..=__s).rev().collect::<Vec<i64>>() }} }}"
                )
            }
            IrExprKind::CumSum(arg) => {
                let s = self.emit_f64_vec_ref(arg);
                format!(
                    "{{ let __s = {s}; let mut __acc = so_special::NeumaierSum::new(); let mut __out = Vec::with_capacity(__s.len()); for &__v in __s {{ __acc.add(__v); __out.push(__acc.sum()); }} __out }}"
                )
            }
            IrExprKind::Rev(arg) => {
                let s = self.emit_vec_slice(arg);
                format!("{s}.iter().rev().copied().collect::<Vec<_>>()")
            }
            IrExprKind::Mad {
                arg,
                center,
                constant,
            } => {
                self.helpers.insert(Helper::Median);
                self.helpers.insert(Helper::Mad);
                let s = self.emit_f64_vec_slice(arg);
                let c = match center {
                    Some(ce) => format!("Some({})", self.emit_f64(ce)),
                    None => "None".to_owned(),
                };
                let k = self.emit_f64(constant);
                format!("so_r2_mad({s}, {c}, {k})?")
            }
            IrExprKind::Order { arg, decreasing } => {
                self.helpers.insert(Helper::Order);
                let s = self.emit_f64_vec_slice(arg);
                format!("so_r2_order({s}, {decreasing})")
            }
            IrExprKind::Sort { arg, decreasing } => {
                self.helpers.insert(Helper::Sort);
                let s = self.emit_f64_vec_slice(arg);
                format!("so_r2_sort({s}, {decreasing})")
            }
            IrExprKind::Which(arg) => {
                let s = self.emit_vec_slice(arg);
                format!(
                    "{s}.iter().enumerate().filter_map(|(__i, &__b)| if __b {{ Some((__i + 1) as i64) }} else {{ None }}).collect::<Vec<i64>>()"
                )
            }
            IrExprKind::Sweep {
                mat,
                margin,
                stats,
                op,
            } => {
                self.helpers.insert(Helper::Sweep);
                let m = self.emit_mat_ref(mat);
                let st = self.emit_f64_vec_slice(stats);
                let scalar_op = scalar_binop_closure(*op);
                format!("so_r2_sweep({m}, {margin}_i64, {st}, {scalar_op})?")
            }
            IrExprKind::Scale { mat, center, scale } => {
                self.helpers.insert(Helper::WelfordVar);
                self.helpers.insert(Helper::Scale);
                let m = self.emit_mat_ref(mat);
                format!("so_r2_scale({m}, {center}, {scale})?")
            }
            IrExprKind::StructInit {
                struct_name,
                fields,
            } => {
                let mut parts = Vec::with_capacity(fields.len());
                for (fname, fexpr) in fields {
                    let val = strip_outer_parens(&self.emit_owned(fexpr));
                    parts.push(format!("{fname}: {val}"));
                }
                format!("{struct_name} {{ {} }}", parts.join(", "))
            }
            IrExprKind::FieldAccess { target, field } => {
                let base = self.emit_expr(target);
                match (&target.ty, field.as_str()) {
                    (IrType::OptimResult, "par" | "estimate") => format!("{base}.par.clone()"),
                    (IrType::OptimResult, "value" | "objective" | "minimum" | "barrier.value") => {
                        format!("{base}.value")
                    }
                    (IrType::OptimResult, "convergence" | "code") => format!("{base}.convergence"),
                    (IrType::OptimResult, "hessian") => format!(
                        "{base}.hessian.clone().ok_or_else(|| so_core::SoError::InvalidInput(\"optim() was called without hessian = TRUE\".to_owned()))?"
                    ),
                    (IrType::UnirootResult, "root") => format!("{base}.0"),
                    (IrType::UnirootResult, "f.root") => format!("{base}.1"),
                    (IrType::Optimize1dResult, "minimum" | "maximum") => format!("{base}.0"),
                    (IrType::Optimize1dResult, "objective") => format!("{base}.1"),
                    (IrType::SvdResult, "u") => format!("{base}.u().to_owned_mat()"),
                    (IrType::SvdResult, "d") => format!("{base}.singular_values().to_vec()"),
                    (IrType::SvdResult, "v") => format!("{base}.v().to_owned_mat()"),
                    (IrType::EigenResult, "values") => format!("{base}.values.clone()"),
                    (IrType::EigenResult, "vectors") => format!("{base}.vectors.clone()"),
                    (IrType::LmFitResult, "coefficients") => format!("{base}.coefficients.clone()"),
                    (IrType::LmFitResult, "residuals") => format!("{base}.residuals.clone()"),
                    (IrType::LmFitResult, "fitted.values") => format!("{base}.fitted.clone()"),
                    (IrType::LmFitResult, "rank") => format!("{base}.rank as i64"),
                    (IrType::LmFitResult, "df.residual") => format!("{base}.df_resid"),
                    (IrType::GlmFitResult, "coefficients") => {
                        format!("{base}.coefficients.clone()")
                    }
                    (IrType::GlmFitResult, "residuals") => {
                        format!("{base}.working_residuals.clone()")
                    }
                    (IrType::GlmFitResult, "fitted.values") => format!("{base}.mu.clone()"),
                    (IrType::GlmFitResult, "linear.predictors") => format!("{base}.eta.clone()"),
                    (IrType::GlmFitResult, "deviance") => format!("{base}.deviance"),
                    (IrType::GlmFitResult, "aic") => format!("{base}.aic"),
                    (IrType::GlmFitResult, "df.residual") => format!("{base}.df_resid"),
                    (IrType::GlmFitResult, "converged") => format!("{base}.converged"),
                    (IrType::IntegrateResult, "value") => format!("{base}.0"),
                    (IrType::IntegrateResult, "abs.error") => format!("{base}.1"),
                    _ => {
                        let rf = to_rust_ident(field);
                        if matches!(expr.ty, IrType::VecF64 | IrType::MatF64 | IrType::ScalarStr) {
                            format!("{base}.{rf}.clone()")
                        } else {
                            format!("{base}.{rf}")
                        }
                    }
                }
            }
            IrExprKind::Optim(opt) => self.emit_optim(opt),
            IrExprKind::Uniroot {
                func,
                lower,
                upper,
                tol,
            } => self.emit_uniroot(func, lower, upper, tol.as_deref()),
            IrExprKind::Optimize1d {
                func,
                lower,
                upper,
                maximum,
                tol,
            } => self.emit_optimize_1d(func, lower, upper, *maximum, tol.as_deref()),
            IrExprKind::UserCall { func_name, args } => {
                let mut rendered = Vec::with_capacity(args.len() + 1);
                for a in args {
                    match a.ty {
                        IrType::MatF64 => rendered.push(self.emit_mat_ref(a)),
                        IrType::VecF64 | IrType::VecI64 | IrType::VecBool => {
                            rendered.push(self.emit_vec_slice(a));
                        }
                        IrType::Struct(_) => rendered.push(format!("&({})", self.emit_expr(a))),
                        _ => rendered.push(self.emit_expr(a)),
                    }
                }
                if self.rng_fns.contains(func_name) {
                    if self.rng_var == "rng" {
                        rendered.push("rng".to_owned());
                    } else {
                        rendered.push(format!("&mut {}", self.rng_var));
                    }
                }
                format!("{func_name}({})?", rendered.join(", "))
            }
            IrExprKind::IsNa(arg) => match arg.ty {
                IrType::VecF64 | IrType::VecI64 | IrType::VecBool => {
                    let s = self.emit_f64_vec_slice(arg);
                    format!("{s}.iter().map(|&__v| __v.is_nan()).collect::<Vec<bool>>()")
                }
                _ => {
                    let x = wrap_if_compound(&self.emit_f64(arg));
                    format!("{x}.is_nan()")
                }
            },
            IrExprKind::NaOmit(arg) => match arg.ty {
                IrType::MatF64 => {
                    let mb = self.emit_mat_binding(arg, "__m");
                    format!(
                        "{{ {mb} let __keep: Vec<usize> = (0..__m.nrows()).filter(|&__i| (0..__m.ncols()).all(|__j| !__m[(__i, __j)].is_nan())).collect(); so_linalg::Mat::from_fn(__keep.len(), __m.ncols(), |__i, __j| __m[(__keep[__i], __j)]) }}"
                    )
                }
                _ => {
                    let s = self.emit_f64_vec_slice(arg);
                    format!("{s}.iter().copied().filter(|__v| !__v.is_nan()).collect::<Vec<f64>>()")
                }
            },
            IrExprKind::Apply { mat, margin, func } => {
                self.emit_apply(mat, *margin, func, &expr.ty)
            }
            IrExprKind::Sapply { iter, func } => self.emit_sapply(iter, func, &expr.ty),
            IrExprKind::ModelMatrix { formula, data } => {
                let fml = match &formula.kind {
                    IrExprKind::Str(s) => format!("{s:?}"),
                    _ => {
                        let e = self.emit_expr(formula);
                        if self.ref_params.contains_key(&e) {
                            e
                        } else {
                            format!("{e}.as_str()")
                        }
                    }
                };
                let tbl = self.emit_expr(data);
                format!(
                    "so_formula::Formula::parse({fml})?.materialize({tbl}, so_core::MissingPolicy::Omit)?.x"
                )
            }
            IrExprKind::LmFit { x, y } => {
                let xr = self.emit_mat_ref(x);
                let ys = self.emit_f64_vec_slice(y);
                format!("so_reg::OlsModel::fit({xr}, {ys}, None)?")
            }
            IrExprKind::GlmFit { x, y, family } => {
                let xr = self.emit_mat_ref(x);
                let ys = self.emit_f64_vec_slice(y);
                let fam = match family {
                    GlmFamilyIr::Gaussian => "so_reg::GlmFamily::Gaussian",
                    GlmFamilyIr::Binomial => "so_reg::GlmFamily::Binomial",
                    GlmFamilyIr::Poisson => "so_reg::GlmFamily::Poisson",
                    GlmFamilyIr::Gamma => "so_reg::GlmFamily::Gamma",
                    GlmFamilyIr::InverseGaussian => "so_reg::GlmFamily::InverseGaussian",
                };
                format!("so_reg::GlmModel::fit({xr}, {ys}, &so_reg::GlmConfig::new({fam}), None)?")
            }
            IrExprKind::Integrate {
                func,
                lower,
                upper,
                abs_tol,
                rel_tol,
                subdivisions,
            } => self.emit_integrate(
                func,
                lower,
                upper,
                abs_tol.as_deref(),
                rel_tol.as_deref(),
                subdivisions.as_deref(),
            ),
            IrExprKind::Rnorm { n, mean, sd } => {
                let nu = self.emit_usize(n, "rnorm");
                let mu = self.emit_f64(mean);
                let s = self.emit_f64(sd);
                let rng = self.rng_var.clone();
                format!(
                    "{{ let __n = {nu}; let __mu = {mu}; let __sd = {s}; (0..__n).map(|_| __mu + __sd * {rng}.standard_normal()).collect::<Vec<f64>>() }}"
                )
            }
            IrExprKind::Runif { n, min, max } => {
                let nu = self.emit_usize(n, "runif");
                let lo = self.emit_f64(min);
                let hi = self.emit_f64(max);
                let rng = self.rng_var.clone();
                format!(
                    "{{ let __n = {nu}; let __lo = {lo}; let __hi = {hi}; (0..__n).map(|_| {rng}.uniform(__lo, __hi)).collect::<so_core::SoResult<Vec<f64>>>()? }}"
                )
            }
        }
    }

    fn emit_binary(&mut self, op: IrBinOp, lhs: &IrExpr, rhs: &IrExpr) -> String {
        let is_cmp = matches!(
            op,
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
        );
        let is_logic = matches!(op, IrBinOp::And | IrBinOp::Or);

        // Matrix elementwise operations (including R column-major Vec * Mat broadcasting)
        if lhs.ty == IrType::MatF64 || rhs.ty == IrType::MatF64 {
            let scalar_op = scalar_binop_closure(op);
            return match (&lhs.ty, &rhs.ty) {
                (IrType::MatF64, IrType::MatF64) => {
                    let a = self.emit_mat_ref(lhs);
                    let b = self.emit_mat_ref(rhs);
                    match op {
                        IrBinOp::Add => format!("so_linalg::mat_add({a}, {b})?"),
                        IrBinOp::Sub => format!("so_linalg::mat_sub({a}, {b})?"),
                        _ => {
                            self.helpers.insert(Helper::MatBinop);
                            format!("so_r2_mat_binop({a}, {b}, {scalar_op}, \"matrix {op:?}\")?")
                        }
                    }
                }
                (IrType::MatF64, IrType::VecF64 | IrType::VecI64 | IrType::VecBool) => {
                    self.helpers.insert(Helper::MatVecBinop);
                    let a = self.emit_mat_ref(lhs);
                    let b = self.emit_f64_vec_slice(rhs);
                    format!("so_r2_mat_vec_binop({a}, {b}, {scalar_op}, \"mat-vec {op:?}\")?")
                }
                (IrType::VecF64 | IrType::VecI64 | IrType::VecBool, IrType::MatF64) => {
                    self.helpers.insert(Helper::VecMatBinop);
                    let a = self.emit_f64_vec_slice(lhs);
                    let b = self.emit_mat_ref(rhs);
                    format!("so_r2_vec_mat_binop({a}, {b}, {scalar_op}, \"vec-mat {op:?}\")?")
                }
                (IrType::MatF64, _) => {
                    self.helpers.insert(Helper::MatMap);
                    let a = self.emit_mat_ref(lhs);
                    let s = strip_outer_parens(&self.emit_f64(rhs));
                    format!(
                        "{{ let __s = {s}; let __op = {scalar_op}; so_r2_mat_map({a}, |__v| __op(__v, __s)) }}"
                    )
                }
                _ => {
                    self.helpers.insert(Helper::MatMap);
                    let s = strip_outer_parens(&self.emit_f64(lhs));
                    let b = self.emit_mat_ref(rhs);
                    format!(
                        "{{ let __s = {s}; let __op = {scalar_op}; so_r2_mat_map({b}, |__v| __op(__s, __v)) }}"
                    )
                }
            };
        }

        // Vector boolean comparisons or logical ops
        let l_is_num_vec = matches!(lhs.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
        let r_is_num_vec = matches!(rhs.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
        if is_cmp && (l_is_num_vec || r_is_num_vec) {
            let cmp_op = cmp_binop_closure(op);
            return match (l_is_num_vec, r_is_num_vec) {
                (true, true) => {
                    self.helpers.insert(Helper::VecBoolBinop);
                    let a = self.emit_f64_vec_slice(lhs);
                    let b = self.emit_f64_vec_slice(rhs);
                    format!("so_r2_vec_cmp({a}, {b}, {cmp_op}, \"vector {op:?}\")?")
                }
                (true, false) => {
                    let a = self.emit_f64_vec_slice(lhs);
                    let s = self.emit_f64(rhs);
                    format!(
                        "{{ let __s = {s}; let __op = {cmp_op}; {a}.iter().map(|&__x| __op(__x, __s)).collect::<Vec<bool>>() }}"
                    )
                }
                (false, true | false) => {
                    let s = self.emit_f64(lhs);
                    let b = self.emit_f64_vec_slice(rhs);
                    format!(
                        "{{ let __s = {s}; let __op = {cmp_op}; {b}.iter().map(|&__y| __op(__s, __y)).collect::<Vec<bool>>() }}"
                    )
                }
            };
        }

        if is_logic && (lhs.ty == IrType::VecBool || rhs.ty == IrType::VecBool) {
            let a = self.emit_vec_slice(lhs);
            let b = self.emit_vec_slice(rhs);
            let sym = if op == IrBinOp::And { "&&" } else { "||" };
            return format!(
                "{a}.iter().zip({b}.iter()).map(|(&__x, &__y)| __x {sym} __y).collect::<Vec<bool>>()"
            );
        }

        // Vector arithmetic operations
        if l_is_num_vec || r_is_num_vec {
            let scalar_op = scalar_binop_closure(op);
            return match (l_is_num_vec, r_is_num_vec) {
                (true, true) => {
                    self.helpers.insert(Helper::VecBinop);
                    let a = self.emit_f64_vec_slice(lhs);
                    let b = self.emit_f64_vec_slice(rhs);
                    format!("so_r2_vec_binop({a}, {b}, {scalar_op}, \"vector {op:?}\")?")
                }
                (true, false) => {
                    let a = self.emit_f64_vec_slice(lhs);
                    let s = self.emit_f64(rhs);
                    format!(
                        "{{ let __s = {s}; let __op = {scalar_op}; {a}.iter().map(|&__x| __op(__x, __s)).collect::<Vec<f64>>() }}"
                    )
                }
                (false, true | false) => {
                    let s = self.emit_f64(lhs);
                    let b = self.emit_f64_vec_slice(rhs);
                    format!(
                        "{{ let __s = {s}; let __op = {scalar_op}; {b}.iter().map(|&__y| __op(__s, __y)).collect::<Vec<f64>>() }}"
                    )
                }
            };
        }

        // Pure scalar operations
        if is_logic {
            let l = wrap_if_compound(&self.emit_expr(lhs));
            let r = wrap_if_compound(&self.emit_expr(rhs));
            let sym = if op == IrBinOp::And { "&&" } else { "||" };
            return format!("({l} {sym} {r})");
        }

        if lhs.ty == IrType::ScalarI64
            && rhs.ty == IrType::ScalarI64
            && matches!(
                op,
                IrBinOp::Add
                    | IrBinOp::Sub
                    | IrBinOp::Mul
                    | IrBinOp::Eq
                    | IrBinOp::Ne
                    | IrBinOp::Lt
                    | IrBinOp::Le
                    | IrBinOp::Gt
                    | IrBinOp::Ge
            )
        {
            let l = wrap_if_compound(&self.emit_expr(lhs));
            let r = wrap_if_compound(&self.emit_expr(rhs));
            let sym = binop_symbol(op);
            return format!("({l} {sym} {r})");
        }

        let l = self.emit_f64(lhs);
        let r = self.emit_f64(rhs);
        match op {
            IrBinOp::Pow => format!("{}.powf({})", wrap_if_compound(&l), strip_outer_parens(&r)),
            IrBinOp::Mod => format!(
                "{}.rem_euclid({})",
                wrap_if_compound(&l),
                strip_outer_parens(&r)
            ),
            other => {
                let sym = binop_symbol(other);
                format!("({} {sym} {})", wrap_if_compound(&l), wrap_if_compound(&r))
            }
        }
    }

    fn emit_linalg(&mut self, la: &LinAlgOp) -> String {
        match la {
            LinAlgOp::MatMul(a, b) => {
                let ar = self.emit_mat_ref(a);
                let br = self.emit_mat_ref(b);
                format!("so_linalg::mat_mul({ar}, {br})?")
            }
            LinAlgOp::MatVecMul(a, v) => {
                let ar = self.emit_mat_ref(a);
                let vs = self.emit_vec_slice(v);
                format!("so_linalg::mat_vec_mul({ar}, {vs})?")
            }
            LinAlgOp::Dot(a, b) => {
                let as_s = self.emit_vec_slice(a);
                let bs_s = self.emit_vec_slice(b);
                format!("so_linalg::dot({as_s}, {bs_s})?")
            }
            LinAlgOp::Transpose(x) => {
                let xr = self.emit_mat_ref(x);
                format!("{xr}.transpose().to_owned_mat()")
            }
            LinAlgOp::CrossprodSelf(x) => {
                let xr = self.emit_mat_ref(x);
                format!("so_linalg::gram_xtx({xr})?")
            }
            LinAlgOp::CrossprodMatVec(x, y) => {
                self.helpers.insert(Helper::CrossprodMatVec);
                let xr = self.emit_mat_ref(x);
                let ys = self.emit_vec_slice(y);
                format!("so_r2_crossprod_mat_vec({xr}, {ys})?")
            }
            LinAlgOp::CrossprodMatMat(x, y) => {
                let xr = self.emit_mat_ref(x);
                let yr = self.emit_mat_ref(y);
                format!("so_linalg::mat_mul({xr}.transpose(), {yr})?")
            }
            LinAlgOp::TcrossprodSelf(x) => {
                let xr = self.emit_mat_ref(x);
                format!("so_linalg::gram_xtx({xr}.transpose())?")
            }
            LinAlgOp::TcrossprodMatMat(x, y) => {
                let xr = self.emit_mat_ref(x);
                let yr = self.emit_mat_ref(y);
                format!("so_linalg::mat_mul_t({xr}, {yr})?")
            }
            LinAlgOp::SolveVec(a, b) => {
                let ar = self.emit_mat_ref(a);
                let bs = self.emit_vec_slice(b);
                format!(
                    "so_linalg::col_to_vec(so_linalg::LuSolver::factor({ar})?.solve(so_linalg::col_ref_from_slice({bs}))?.as_ref())"
                )
            }
            LinAlgOp::SolveMat(a, b) => {
                let ar = self.emit_mat_ref(a);
                let br = self.emit_mat_ref(b);
                format!("so_linalg::LuSolver::factor({ar})?.solve_mat({br})?")
            }
            LinAlgOp::Inverse(a) => {
                let ar = self.emit_mat_ref(a);
                format!("so_linalg::LuSolver::factor({ar})?.inverse()?")
            }
            LinAlgOp::CholUpper(a) => {
                let ar = self.emit_mat_ref(a);
                format!(
                    "so_linalg::CholeskySolver::factor({ar})?.lower_factor().transpose().to_owned_mat()"
                )
            }
            LinAlgOp::QrSolve(a, b) => {
                let ar = self.emit_mat_ref(a);
                let bs = self.emit_vec_slice(b);
                format!(
                    "so_linalg::col_to_vec(so_linalg::ColPivQrSolver::factor({ar}, None)?.solve_ls(so_linalg::col_ref_from_slice({bs}))?.as_ref())"
                )
            }
            LinAlgOp::QrFactor(x) => {
                let xr = self.emit_mat_ref(x);
                format!("so_linalg::ColPivQrSolver::factor({xr}, None)?")
            }
            LinAlgOp::QrObjSolve(qr_obj, b) => {
                let q = self.emit_expr(qr_obj);
                let bs = self.emit_vec_slice(b);
                format!(
                    "so_linalg::col_to_vec({q}.solve_ls(so_linalg::col_ref_from_slice({bs}))?.as_ref())"
                )
            }
            LinAlgOp::Svd(x) => {
                let xr = self.emit_mat_ref(x);
                format!("so_linalg::SvdSolver::factor_thin({xr})?")
            }
            LinAlgOp::SymEigen { mat, only_values } => {
                self.helpers.insert(Helper::SymEigen);
                let xr = self.emit_mat_ref(mat);
                format!("so_r2_sym_eigen({xr}, {only_values})?")
            }
            LinAlgOp::DiagIdentity(n) => {
                let nu = self.emit_usize(n, "diag");
                format!("{{ let __n = {nu}; so_linalg::Mat::<f64>::identity(__n, __n) }}")
            }
            LinAlgOp::DiagScaledIdentity(val, n) => {
                let v = self.emit_f64(val);
                let nu = self.emit_usize(n, "diag");
                format!(
                    "{{ let __n = {nu}; let __v = {v}; so_linalg::Mat::from_fn(__n, __n, |__i, __j| if __i == __j {{ __v }} else {{ 0.0_f64 }}) }}"
                )
            }
            LinAlgOp::DiagFromVec(v) => {
                let vs = self.emit_vec_ref(v);
                format!(
                    "{{ let __v = {vs}; let __n = __v.len(); so_linalg::Mat::from_fn(__n, __n, |__i, __j| if __i == __j {{ __v[__i] }} else {{ 0.0_f64 }}) }}"
                )
            }
            LinAlgOp::DiagExtract(a) => {
                self.helpers.insert(Helper::DiagExtract);
                let ar = self.emit_mat_ref(a);
                format!("so_r2_diag_extract({ar})")
            }
            LinAlgOp::Nrow(x) => {
                let xr = self.emit_mat_ref(x);
                format!("{xr}.nrows() as i64")
            }
            LinAlgOp::Ncol(x) => {
                let xr = self.emit_mat_ref(x);
                format!("{xr}.ncols() as i64")
            }
            LinAlgOp::Length(x) => match x.ty {
                IrType::MatF64 => {
                    let xr = self.emit_mat_ref(x);
                    format!("({xr}.nrows() * {xr}.ncols()) as i64")
                }
                IrType::VecF64 | IrType::VecI64 | IrType::VecBool => {
                    let xs = self.emit_vec_slice(x);
                    format!("{xs}.len() as i64")
                }
                _ => "1_i64".to_owned(),
            },
            LinAlgOp::RowSums(x) => {
                let mb = self.emit_mat_binding(x, "__m");
                format!(
                    "{{ {mb} (0..__m.nrows()).map(|__i| {{ let mut __s = so_special::NeumaierSum::new(); for __j in 0..__m.ncols() {{ __s.add(__m[(__i, __j)]); }} __s.sum() }}).collect::<Vec<f64>>() }}"
                )
            }
            LinAlgOp::ColSums(x) => {
                let mb = self.emit_mat_binding(x, "__m");
                format!(
                    "{{ {mb} (0..__m.ncols()).map(|__j| {{ let mut __s = so_special::NeumaierSum::new(); for __i in 0..__m.nrows() {{ __s.add(__m[(__i, __j)]); }} __s.sum() }}).collect::<Vec<f64>>() }}"
                )
            }
            LinAlgOp::RowMeans(x) => {
                let mb = self.emit_mat_binding(x, "__m");
                format!(
                    "{{ {mb} let __nc = __m.ncols().max(1) as f64; (0..__m.nrows()).map(|__i| {{ let mut __s = so_special::NeumaierSum::new(); for __j in 0..__m.ncols() {{ __s.add(__m[(__i, __j)]); }} __s.sum() / __nc }}).collect::<Vec<f64>>() }}"
                )
            }
            LinAlgOp::ColMeans(x) => {
                let mb = self.emit_mat_binding(x, "__m");
                format!(
                    "{{ {mb} let __nr = __m.nrows().max(1) as f64; (0..__m.ncols()).map(|__j| {{ let mut __s = so_special::NeumaierSum::new(); for __i in 0..__m.nrows() {{ __s.add(__m[(__i, __j)]); }} __s.sum() / __nr }}).collect::<Vec<f64>>() }}"
                )
            }
            LinAlgOp::MatrixCtor {
                data,
                nrow,
                ncol,
                byrow,
            } => {
                let nr = self.emit_usize(nrow, "matrix nrow");
                let nc = self.emit_usize(ncol, "matrix ncol");
                if data.ty == IrType::VecF64 {
                    let ds = self.emit_vec_ref(data);
                    if *byrow {
                        format!(
                            "{{ let __d = {ds}; let __nr = {nr}; let __nc = {nc}; so_linalg::Mat::from_fn(__nr, __nc, |__i, __j| if __d.is_empty() {{ 0.0_f64 }} else {{ __d[(__i * __nc + __j) % __d.len()] }}) }}"
                        )
                    } else {
                        format!(
                            "{{ let __d = {ds}; let __nr = {nr}; let __nc = {nc}; so_linalg::Mat::from_fn(__nr, __nc, |__i, __j| if __d.is_empty() {{ 0.0_f64 }} else {{ __d[(__j * __nr + __i) % __d.len()] }}) }}"
                        )
                    }
                } else {
                    let v = self.emit_f64(data);
                    format!("so_linalg::Mat::from_fn({nr}, {nc}, |_, _| {v})")
                }
            }
            LinAlgOp::Outer(x, y) => {
                let xs = self.emit_f64_vec_slice(x);
                let ys = self.emit_f64_vec_slice(y);
                format!(
                    "so_linalg::outer_product(so_linalg::col_ref_from_slice({xs}), so_linalg::col_ref_from_slice({ys}))?"
                )
            }
            LinAlgOp::Det(a) => {
                let ar = self.emit_mat_ref(a);
                format!("so_linalg::LuSolver::factor({ar})?.det()")
            }
            LinAlgOp::LogAbsDet(a) => {
                let ar = self.emit_mat_ref(a);
                format!("so_linalg::LuSolver::factor({ar})?.log_abs_det().1")
            }
            LinAlgOp::Trace(a) => {
                let ar = self.emit_mat_ref(a);
                format!("so_linalg::trace({ar})?")
            }
            LinAlgOp::L2Norm(v) => {
                let vs = self.emit_vec_slice(v);
                format!("so_linalg::l2_norm({vs})")
            }
        }
    }

    fn emit_unary_math(&mut self, op: UnaryMathOp, arg: &IrExpr) -> String {
        match arg.ty {
            IrType::MatF64 => {
                self.helpers.insert(Helper::MatMap);
                let m = self.emit_mat_ref(arg);
                let body = unary_math_scalar_expr(op, "__x");
                format!("so_r2_mat_map({m}, |__x| {body})")
            }
            IrType::VecF64 | IrType::VecI64 => {
                let s = self.emit_f64_vec_slice(arg);
                let body = unary_math_scalar_expr(op, "__x");
                format!("{s}.iter().map(|&__x| {body}).collect::<Vec<f64>>()")
            }
            _ => {
                let x = self.emit_f64(arg);
                unary_math_scalar_expr(op, &x)
            }
        }
    }

    fn emit_binary_math(&mut self, op: BinaryMathOp, lhs: &IrExpr, rhs: &IrExpr) -> String {
        let scalar_op = match op {
            BinaryMathOp::Beta => "|__a: f64, __b: f64| so_special::beta(__a, __b)",
            BinaryMathOp::Lbeta => "|__a: f64, __b: f64| so_special::lbeta(__a, __b)",
            BinaryMathOp::Pmax => "|__a: f64, __b: f64| __a.max(__b)",
            BinaryMathOp::Pmin => "|__a: f64, __b: f64| __a.min(__b)",
            BinaryMathOp::Polygamma => {
                "|__x: f64, __d: f64| so_special::polygamma(__d.max(0.0).round() as u32, __x)"
            }
        };
        match (&lhs.ty, &rhs.ty) {
            (IrType::VecF64, IrType::VecF64) => {
                self.helpers.insert(Helper::VecBinop);
                let a = self.emit_vec_slice(lhs);
                let b = self.emit_vec_slice(rhs);
                format!("so_r2_vec_binop({a}, {b}, {scalar_op}, \"{op:?}\")?")
            }
            (IrType::VecF64, _) => {
                let a = self.emit_vec_slice(lhs);
                let s = self.emit_f64(rhs);
                format!(
                    "{{ let __s = {s}; let __op = {scalar_op}; {a}.iter().map(|&__x| __op(__x, __s)).collect::<Vec<f64>>() }}"
                )
            }
            (_, IrType::VecF64) => {
                let s = self.emit_f64(lhs);
                let b = self.emit_vec_slice(rhs);
                format!(
                    "{{ let __s = {s}; let __op = {scalar_op}; {b}.iter().map(|&__y| __op(__s, __y)).collect::<Vec<f64>>() }}"
                )
            }
            _ => {
                let a = self.emit_f64(lhs);
                let b = self.emit_f64(rhs);
                format!("(({scalar_op})({a}, {b}))")
            }
        }
    }

    fn emit_reduce(&mut self, op: ReduceOp, arg: &IrExpr) -> String {
        if matches!(op, ReduceOp::Any | ReduceOp::All) {
            if arg.ty == IrType::VecBool {
                let s = self.emit_vec_slice(arg);
                return if op == ReduceOp::Any {
                    format!("{s}.iter().any(|&__b| __b)")
                } else {
                    format!("{s}.iter().all(|&__b| __b)")
                };
            }
            return self.emit_expr(arg);
        }
        if arg.ty == IrType::MatF64 {
            let mb = self.emit_mat_binding(arg, "__m");
            let flat = format!(
                "{{ {mb} let mut __v = Vec::with_capacity(__m.nrows() * __m.ncols()); for __j in 0..__m.ncols() {{ for __i in 0..__m.nrows() {{ __v.push(__m[(__i, __j)]); }} }} __v }}"
            );
            return self.emit_reduce_on_slice(op, &format!("({flat}).as_slice()"));
        }
        let s = self.emit_f64_vec_slice(arg);
        self.emit_reduce_on_slice(op, &s)
    }

    fn emit_reduce_on_slice(&mut self, op: ReduceOp, slice_expr: &str) -> String {
        match op {
            ReduceOp::Sum => format!("so_special::NeumaierSum::from_slice({slice_expr}).sum()"),
            ReduceOp::Mean => {
                self.helpers.insert(Helper::NeumaierMean);
                format!("so_r2_mean({slice_expr})?")
            }
            ReduceOp::Var => {
                self.helpers.insert(Helper::WelfordVar);
                format!("so_r2_var({slice_expr})?")
            }
            ReduceOp::Sd => {
                self.helpers.insert(Helper::WelfordVar);
                format!("so_r2_var({slice_expr})?.sqrt()")
            }
            ReduceOp::Min => {
                self.helpers.insert(Helper::VecMin);
                format!("so_r2_min({slice_expr})?")
            }
            ReduceOp::Max => {
                self.helpers.insert(Helper::VecMax);
                format!("so_r2_max({slice_expr})?")
            }
            ReduceOp::Prod => format!("{slice_expr}.iter().copied().product::<f64>()"),
            ReduceOp::LogSumExp => format!("so_special::logsumexp({slice_expr})"),
            ReduceOp::Median => {
                self.helpers.insert(Helper::Median);
                format!("so_r2_median({slice_expr})?")
            }
            ReduceOp::Any => format!("{slice_expr}.iter().any(|&__v| __v != 0.0_f64)"),
            ReduceOp::All => format!("{slice_expr}.iter().all(|&__v| __v != 0.0_f64)"),
        }
    }

    fn emit_dist(
        &mut self,
        family: &DistFamily,
        eval: DistEvalKind,
        x: &IrExpr,
        log_p: bool,
    ) -> String {
        // Handle vectorized Normal parameters (`mean` and/or `sd` are `VecF64`, e.g. `pnorm(c0, mean = mu_vec, sd = tau)`).
        if let DistFamily::Normal { mean, sd } = family
            && (mean.ty.is_numeric_vec() || sd.ty.is_numeric_vec())
        {
            let x_is_vec = x.ty.is_numeric_vec();
            let m_is_vec = mean.ty.is_numeric_vec();
            let s_is_vec = sd.ty.is_numeric_vec();
            let x_bind = if x_is_vec {
                format!("let __xv = {};", self.emit_owned(x))
            } else {
                format!("let __xv = {};", self.emit_f64(x))
            };
            let m_bind = if m_is_vec {
                format!("let __mv = {};", self.emit_owned(mean))
            } else {
                format!("let __mv = {};", self.emit_f64(mean))
            };
            let s_bind = if s_is_vec {
                format!("let __sv = {};", self.emit_owned(sd))
            } else {
                format!("let __sv = {};", self.emit_f64(sd))
            };
            let len_expr = if x_is_vec {
                "__xv.len()"
            } else if m_is_vec {
                "__mv.len()"
            } else {
                "__sv.len()"
            };
            let xi = if x_is_vec { "__xv[__i] as f64" } else { "__xv" };
            let mi = if m_is_vec { "__mv[__i] as f64" } else { "__mv" };
            let si = if s_is_vec { "__sv[__i] as f64" } else { "__sv" };
            let eval_call = match eval {
                DistEvalKind::Pdf => "__d.pdf(__xi)".to_owned(),
                DistEvalKind::LogPdf => "__d.log_pdf(__xi)".to_owned(),
                DistEvalKind::Cdf => "__d.cdf(__xi)".to_owned(),
                DistEvalKind::Sf => "__d.sf(__xi)".to_owned(),
                DistEvalKind::LogCdf => "__d.log_cdf(__xi)".to_owned(),
                DistEvalKind::LogSf => "__d.log_sf(__xi)".to_owned(),
                DistEvalKind::Ppf => {
                    if log_p {
                        "__d.ppf(__xi.exp())".to_owned()
                    } else {
                        "__d.ppf(__xi)".to_owned()
                    }
                }
                DistEvalKind::Isf => {
                    if log_p {
                        "__d.isf(__xi.exp())".to_owned()
                    } else {
                        "__d.isf(__xi)".to_owned()
                    }
                }
            };
            return format!(
                "{{ use so_dist::ContinuousDist as _; {x_bind} {m_bind} {s_bind} let __n = {len_expr}; let mut __out = Vec::with_capacity(__n); for __i in 0..__n {{ let __d = so_dist::Normal::new({mi}, {si})?; let __xi = {xi}; __out.push({eval_call}); }} __out }}"
            );
        }

        let (ctor, is_discrete) = match family {
            DistFamily::Normal { mean, sd } => {
                let m = self.emit_f64(mean);
                let s = self.emit_f64(sd);
                (format!("so_dist::Normal::new({m}, {s})?"), false)
            }
            DistFamily::StudentT { df } => {
                let d = self.emit_f64(df);
                (format!("so_dist::StudentT::new({d})?"), false)
            }
            DistFamily::ChiSquared { df } => {
                let d = self.emit_f64(df);
                (format!("so_dist::ChiSquared::new({d})?"), false)
            }
            DistFamily::FisherF { df1, df2 } => {
                let d1 = self.emit_f64(df1);
                let d2 = self.emit_f64(df2);
                (format!("so_dist::FisherF::new({d1}, {d2})?"), false)
            }
            DistFamily::Gamma {
                shape,
                rate_or_scale,
                is_scale,
            } => {
                let sh = self.emit_f64(shape);
                let rs = self.emit_f64(rate_or_scale);
                if *is_scale {
                    (
                        format!("so_dist::Gamma::from_shape_scale({sh}, {rs})?"),
                        false,
                    )
                } else {
                    (format!("so_dist::Gamma::new({sh}, {rs})?"), false)
                }
            }
            DistFamily::Beta { shape1, shape2 } => {
                let a = self.emit_f64(shape1);
                let b = self.emit_f64(shape2);
                (format!("so_dist::Beta::new({a}, {b})?"), false)
            }
            DistFamily::Exponential { rate } => {
                let r = self.emit_f64(rate);
                (format!("so_dist::Exponential::new({r})?"), false)
            }
            DistFamily::LogNormal { meanlog, sdlog } => {
                let m = self.emit_f64(meanlog);
                let s = self.emit_f64(sdlog);
                (format!("so_dist::LogNormal::new({m}, {s})?"), false)
            }
            DistFamily::Weibull { shape, scale } => {
                let sh = self.emit_f64(shape);
                let sc = self.emit_f64(scale);
                (format!("so_dist::Weibull::new({sh}, {sc})?"), false)
            }
            DistFamily::Uniform { min, max } => {
                let a = self.emit_f64(min);
                let b = self.emit_f64(max);
                (format!("so_dist::Uniform::new({a}, {b})?"), false)
            }
            DistFamily::Cauchy { location, scale } => {
                let l = self.emit_f64(location);
                let s = self.emit_f64(scale);
                (format!("so_dist::Cauchy::new({l}, {s})?"), false)
            }
            DistFamily::Poisson { lambda } => {
                let l = self.emit_f64(lambda);
                (format!("so_dist::Poisson::new({l})?"), true)
            }
            DistFamily::Binomial { size, prob } => {
                let n = self.emit_usize(size, "binom size");
                let p = self.emit_f64(prob);
                (format!("so_dist::Binomial::new({n} as u64, {p})?"), true)
            }
        };

        let trait_use = if is_discrete {
            "use so_dist::DiscreteDist as _;"
        } else {
            "use so_dist::ContinuousDist as _;"
        };

        let eval_call = |arg_var: &str| -> String {
            if is_discrete {
                match eval {
                    DistEvalKind::Pdf => format!("__d.pmf({arg_var}.round() as i64)"),
                    DistEvalKind::LogPdf => format!("__d.log_pmf({arg_var}.round() as i64)"),
                    DistEvalKind::Cdf => format!("__d.cdf({arg_var}.floor() as i64)"),
                    DistEvalKind::Sf => format!("__d.sf({arg_var}.floor() as i64)"),
                    DistEvalKind::LogCdf => format!("__d.cdf({arg_var}.floor() as i64).ln()"),
                    DistEvalKind::LogSf => format!("__d.sf({arg_var}.floor() as i64).ln()"),
                    DistEvalKind::Ppf => {
                        let p = if log_p {
                            format!("{arg_var}.exp()")
                        } else {
                            arg_var.to_owned()
                        };
                        format!("(__d.ppf({p}) as f64)")
                    }
                    DistEvalKind::Isf => {
                        let p = if log_p {
                            format!("1.0_f64 - {arg_var}.exp()")
                        } else {
                            format!("1.0_f64 - {arg_var}")
                        };
                        format!("(__d.ppf({p}) as f64)")
                    }
                }
            } else {
                match eval {
                    DistEvalKind::Pdf => format!("__d.pdf({arg_var})"),
                    DistEvalKind::LogPdf => format!("__d.log_pdf({arg_var})"),
                    DistEvalKind::Cdf => format!("__d.cdf({arg_var})"),
                    DistEvalKind::Sf => format!("__d.sf({arg_var})"),
                    DistEvalKind::LogCdf => format!("__d.log_cdf({arg_var})"),
                    DistEvalKind::LogSf => format!("__d.log_sf({arg_var})"),
                    DistEvalKind::Ppf => {
                        let p = if log_p {
                            format!("{arg_var}.exp()")
                        } else {
                            arg_var.to_owned()
                        };
                        format!("__d.ppf({p})")
                    }
                    DistEvalKind::Isf => {
                        let q = if log_p {
                            format!("{arg_var}.exp()")
                        } else {
                            arg_var.to_owned()
                        };
                        format!("__d.isf({q})")
                    }
                }
            }
        };

        if x.ty == IrType::VecF64 {
            let xs = self.emit_vec_slice(x);
            let call = eval_call("__xi");
            format!(
                "{{ {trait_use} let __d = {ctor}; {xs}.iter().map(|&__xi| {call}).collect::<Vec<f64>>() }}"
            )
        } else {
            let xv = self.emit_f64(x);
            let call = eval_call("__xi");
            format!("{{ {trait_use} let __d = {ctor}; let __xi = {xv}; {call} }}")
        }
    }

    fn emit_ifelse(&mut self, cond: &IrExpr, yes: &IrExpr, no: &IrExpr) -> String {
        if cond.ty == IrType::ScalarBool {
            let c = self.emit_expr(cond);
            let y = self.emit_owned(yes);
            let n = self.emit_owned(no);
            return format!("(if {c} {{ {y} }} else {{ {n} }})");
        }
        let cs = self.emit_vec_ref(cond);
        let y_is_vec = yes.ty == IrType::VecF64;
        let n_is_vec = no.ty == IrType::VecF64;
        let y_code = if y_is_vec {
            self.emit_vec_ref(yes)
        } else {
            self.emit_f64(yes)
        };
        let n_code = if n_is_vec {
            self.emit_vec_ref(no)
        } else {
            self.emit_f64(no)
        };
        let mut s = format!(
            "{{ let __c = {cs}; let __y = {y_code}; let __n = {n_code}; let mut __out = Vec::with_capacity(__c.len()); "
        );
        if y_is_vec {
            s.push_str(
                "if __y.len() != __c.len() { return Err(so_core::SoError::DimensionMismatch { context: \"ifelse yes\".to_owned(), expected: __c.len(), actual: __y.len() }); } ",
            );
        }
        if n_is_vec {
            s.push_str(
                "if __n.len() != __c.len() { return Err(so_core::SoError::DimensionMismatch { context: \"ifelse no\".to_owned(), expected: __c.len(), actual: __n.len() }); } ",
            );
        }
        let y_elem = if y_is_vec { "__y[__i]" } else { "__y" };
        let n_elem = if n_is_vec { "__n[__i]" } else { "__n" };
        let _ = write!(
            s,
            "for __i in 0..__c.len() {{ __out.push(if __c[__i] {{ {y_elem} }} else {{ {n_elem} }}); }} __out }}"
        );
        s
    }

    fn emit_optim(&mut self, opt: &OptimOp) -> String {
        self.helpers.insert(Helper::OptimOutput);
        let par_init_code = self.emit_vec_ref(&opt.par_init);
        let sign = if opt.maximize { -1.0_f64 } else { 1.0_f64 };
        let bounds_code = self.emit_bounds(opt);
        let cfg_code = self.emit_lbfgs_config(opt);

        if opt.method == OptimMethod::ConstrOptimBarrier {
            return self.emit_optim_constr_barrier(opt, &par_init_code, sign, &cfg_code);
        }

        match opt.ad_plan {
            AdLoweringPlan::ReverseGraph => {
                self.emit_optim_reverse_graph(opt, &par_init_code, sign, &bounds_code, &cfg_code)
            }
            AdLoweringPlan::ForwardDual => {
                self.emit_optim_forward_dual(opt, &par_init_code, sign, &bounds_code, &cfg_code)
            }
            AdLoweringPlan::HyperDualNewton => {
                self.emit_optim_hyperdual_newton(opt, &par_init_code, sign, &bounds_code, &cfg_code)
            }
            AdLoweringPlan::UserGradient => {
                self.emit_optim_user_grad(opt, &par_init_code, sign, &bounds_code, &cfg_code)
            }
            AdLoweringPlan::FiniteDiffFallback | AdLoweringPlan::Pending => {
                self.emit_optim_finite_diff(opt, &par_init_code, sign, &bounds_code, &cfg_code)
            }
            AdLoweringPlan::DerivativeFree => {
                self.emit_optim_nelder_mead(opt, &par_init_code, sign)
            }
        }
    }

    fn emit_bounds(&mut self, opt: &OptimOp) -> String {
        if opt.lower.is_none() && opt.upper.is_none() {
            return "so_optim::Bounds::unbounded(__par_init.len())".to_owned();
        }
        let lo_block = match &opt.lower {
            Some(lo) if lo.ty == IrType::VecF64 => {
                let s = self.emit_vec_ref(lo);
                format!(
                    "{{ let __lo = {s}; (0..__dim).map(|__i| {{ let __v = __lo[__i]; if __v.is_finite() {{ Some(__v) }} else {{ None }} }}).collect::<Vec<_>>() }}"
                )
            }
            Some(lo) => {
                let v = self.emit_f64(lo);
                format!(
                    "{{ let __v = {v}; vec![if __v.is_finite() {{ Some(__v) }} else {{ None }}; __dim] }}"
                )
            }
            None => "vec![None; __dim]".to_owned(),
        };
        let hi_block = match &opt.upper {
            Some(hi) if hi.ty == IrType::VecF64 => {
                let s = self.emit_vec_ref(hi);
                format!(
                    "{{ let __hi = {s}; (0..__dim).map(|__i| {{ let __v = __hi[__i]; if __v.is_finite() {{ Some(__v) }} else {{ None }} }}).collect::<Vec<_>>() }}"
                )
            }
            Some(hi) => {
                let v = self.emit_f64(hi);
                format!(
                    "{{ let __v = {v}; vec![if __v.is_finite() {{ Some(__v) }} else {{ None }}; __dim] }}"
                )
            }
            None => "vec![None; __dim]".to_owned(),
        };
        format!(
            "{{ let __dim = __par_init.len(); let __los = {lo_block}; let __his = {hi_block}; so_optim::Bounds::new(__los.into_iter().zip(__his).collect())? }}"
        )
    }

    fn emit_lbfgs_config(&mut self, opt: &OptimOp) -> String {
        let max_iter = match &opt.max_iter {
            Some(mi) => self.emit_usize(mi, "optim maxit"),
            None => "500_usize".to_owned(),
        };
        format!(
            "so_optim::LbfgsConfig {{ optim: so_optim::OptimConfig {{ max_iter: {max_iter}, grad_tol: 1e-10_f64, f_tol: 1e-14_f64, x_tol: 1e-14_f64 }}, ..so_optim::LbfgsConfig::default() }}"
        )
    }

    fn emit_optim_reverse_graph(
        &mut self,
        opt: &OptimOp,
        par_init_code: &str,
        sign: f64,
        bounds_code: &str,
        cfg_code: &str,
    ) -> String {
        let mut graph_body = String::new();
        let active = compute_active_vars(&opt.objective);

        let _ = writeln!(
            graph_body,
            "let mut __gb = so_autodiff::GraphBuilder::new();"
        );
        let _ = writeln!(
            graph_body,
            "let {}: Vec<so_autodiff::Var> = __gb.params(\"{}\", __par_init.len());",
            opt.objective.param_name, opt.objective.param_name
        );

        for stmt in &opt.objective.body {
            self.emit_ad_graph_stmt(&mut graph_body, stmt, &active);
        }

        let out_var = self.emit_ad_graph_expr(&opt.objective.return_expr, &active);
        let _ = writeln!(graph_body, "let __out_var: so_autodiff::Var = {out_var};");
        let _ = writeln!(graph_body, "let __compiled = __gb.compile(__out_var)?;");

        let sign_lit = format_f64_lit(sign);
        let val_out = if sign < 0.0 {
            "-__opt_res.value"
        } else {
            "__opt_res.value"
        };
        let hess_block = if opt.compute_hessian {
            if sign < 0.0 {
                "let mut __h_ws = __obj.graph.new_workspace(); let (_, _, mut __h) = __obj.graph.eval_hessian(&__opt_res.x, &mut __h_ws)?; so_linalg::mat_scal_in_place(-1.0_f64, __h.as_mut())?; let __hess = Some(__h);".to_owned()
            } else {
                "let mut __h_ws = __obj.graph.new_workspace(); let (_, _, __h) = __obj.graph.eval_hessian(&__opt_res.x, &mut __h_ws)?; let __hess = Some(__h);".to_owned()
            }
        } else {
            "let __hess = None;".to_owned()
        };

        let solve_call = match opt.method {
            OptimMethod::Lbfgs => {
                "so_optim::minimize_lbfgs(&__obj, __par_init, &__cfg)?".to_owned()
            }
            OptimMethod::LbfgsB
            | OptimMethod::Bfgs
            | OptimMethod::TrustRegionNcg
            | OptimMethod::ConstrOptimBarrier => {
                "so_optim::minimize_lbfgs_b(&__obj, __par_init, &__bounds, &__cfg)?".to_owned()
            }
            OptimMethod::NelderMead => {
                "so_optim::nelder_mead(&__obj, __par_init, &so_optim::NelderMeadConfig::default())?"
                    .to_owned()
            }
        };

        format!(
            "{{
        let __par_init: &[f64] = {par_init_code};
        {graph_body}
        struct __SoR2GraphObj {{
            graph: so_autodiff::CompiledGraph,
            ws: std::cell::RefCell<so_autodiff::EvalWorkspace>,
            sign: f64,
        }}
        impl so_optim::ScalarObjective for __SoR2GraphObj {{
            fn value(&self, __x: &[f64]) -> so_core::SoResult<f64> {{
                let mut __ws = self.ws.try_borrow_mut().map_err(|_| {{
                    so_core::SoError::NumericalInstability(\"AD workspace already borrowed\".to_owned())
                }})?;
                Ok(self.sign * self.graph.eval_value(__x, &mut __ws)?)
            }}
        }}
        impl so_optim::DiffObjective for __SoR2GraphObj {{
            fn value_and_grad(&self, __x: &[f64], __grad: &mut [f64]) -> so_core::SoResult<f64> {{
                let mut __ws = self.ws.try_borrow_mut().map_err(|_| {{
                    so_core::SoError::NumericalInstability(\"AD workspace already borrowed\".to_owned())
                }})?;
                let (__val, __g) = self.graph.eval_value_and_grad(__x, &mut __ws)?;
                for (__dst, &__src) in __grad.iter_mut().zip(__g.iter()) {{
                    *__dst = self.sign * __src;
                }}
                Ok(self.sign * __val)
            }}
        }}
        let __obj = __SoR2GraphObj {{
            ws: std::cell::RefCell::new(__compiled.new_workspace()),
            graph: __compiled,
            sign: {sign_lit},
        }};
        let __bounds = {bounds_code};
        let __cfg = {cfg_code};
        let __opt_res = {solve_call};
        {hess_block}
        SoR2OptimOutput {{
            par: __opt_res.x,
            value: {val_out},
            convergence: if __opt_res.converged {{ 0_i64 }} else {{ 1_i64 }},
            hessian: __hess,
        }}
    }}"
        )
    }

    fn emit_ad_graph_stmt(&mut self, out: &mut String, stmt: &IrStmt, active: &HashSet<String>) {
        match stmt {
            IrStmt::Let {
                name,
                mutable,
                value,
                ..
            } => {
                let is_act = active.contains(name) || expr_is_active(value, active);
                let kw = if *mutable { "let mut" } else { "let" };
                if is_act {
                    let code = self.emit_ad_graph_expr(value, active);
                    let _ = writeln!(out, "{kw} {name} = {code};");
                } else {
                    let code = self.emit_owned(value);
                    let _ = writeln!(out, "{kw} {name} = {code};");
                }
            }
            IrStmt::Assign { name, value } => {
                if active.contains(name) || expr_is_active(value, active) {
                    let code = self.emit_ad_graph_expr(value, active);
                    let _ = writeln!(out, "{name} = {code};");
                } else {
                    let code = self.emit_owned(value);
                    let _ = writeln!(out, "{name} = {code};");
                }
            }
            IrStmt::AssignVecElem1To0 {
                target,
                index,
                value,
            } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let idx_code = self.emit_i64(index);
                let val_code = if active.contains(target) {
                    self.emit_ad_graph_expr(value, active)
                } else {
                    self.emit_owned(value)
                };
                let _ = writeln!(
                    out,
                    "{{ let __idx = so_r2_checked_index_1to0({idx_code}, {target}.len(), \"{target}[]\")?; {target}[__idx] = {val_code}; }}"
                );
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = self.emit_expr(cond);
                let _ = writeln!(out, "if {c} {{");
                for st in then_body {
                    self.emit_ad_graph_stmt(out, st, active);
                }
                if else_body.is_empty() {
                    let _ = writeln!(out, "}}");
                } else {
                    let _ = writeln!(out, "}} else {{");
                    for st in else_body {
                        self.emit_ad_graph_stmt(out, st, active);
                    }
                    let _ = writeln!(out, "}}");
                }
            }
            IrStmt::ForRange {
                var,
                start,
                end,
                descending,
                body,
            } => {
                let s = self.emit_i64(start);
                let e = self.emit_i64(end);
                if *descending {
                    let _ = writeln!(out, "for {var} in (({s})..=({e})).rev() {{");
                } else {
                    let _ = writeln!(out, "for {var} in ({s})..=({e}) {{");
                }
                for st in body {
                    self.emit_ad_graph_stmt(out, st, active);
                }
                let _ = writeln!(out, "}}");
            }
            IrStmt::While { cond, body } => {
                let c = self.emit_expr(cond);
                let _ = writeln!(out, "while {c} {{");
                for st in body {
                    self.emit_ad_graph_stmt(out, st, active);
                }
                let _ = writeln!(out, "}}");
            }
            IrStmt::Break => {
                let _ = writeln!(out, "break;");
            }
            IrStmt::Continue => {
                let _ = writeln!(out, "continue;");
            }
            _ => {}
        }
    }

    fn emit_ad_graph_expr(&mut self, expr: &IrExpr, active: &HashSet<String>) -> String {
        // Fast-path vector allocators before `!expr_is_active` so active local vectors like
        // `h <- numeric(n)` share a single constant zero node in `GraphBuilder`.
        match &expr.kind {
            IrExprKind::ZerosVec(n_expr) => {
                let n = self.emit_usize(n_expr, "numeric");
                return format!("{{ let __z = __gb.constant(0.0_f64); vec![__z; {n}] }}");
            }
            IrExprKind::Rep { value, times } => {
                let n = self.emit_usize(times, "rep");
                let v = self.emit_ad_graph_expr(value, active);
                return format!("{{ let __v = {v}; vec![__v; {n}] }}");
            }
            _ => {}
        }

        if !expr_is_active(expr, active) {
            if matches!(expr.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool) {
                let s = self.emit_f64_vec_slice(expr);
                return format!(
                    "{s}.iter().map(|&__c| __gb.constant(__c)).collect::<Vec<so_autodiff::Var>>()"
                );
            }
            let c = strip_outer_parens(&self.emit_f64(expr));
            return format!("__gb.constant({c})");
        }

        match &expr.kind {
            IrExprKind::Var(name) => {
                if expr.ty == IrType::VecF64 {
                    format!("{name}.clone()")
                } else {
                    name.clone()
                }
            }
            IrExprKind::Neg(inner) => {
                let a = self.emit_ad_graph_expr(inner, active);
                if inner.ty == IrType::VecF64 {
                    format!(
                        "{{ let __vec = {a}; __vec.iter().map(|&__v| __gb.neg(__v)).collect::<Vec<so_autodiff::Var>>() }}"
                    )
                } else {
                    format!("{{ let __a = {a}; __gb.neg(__a) }}")
                }
            }
            IrExprKind::CastF64(inner) | IrExprKind::AsVecF64(inner) => {
                self.emit_ad_graph_expr(inner, active)
            }
            IrExprKind::LinAlg(la) => match la {
                LinAlgOp::MatVecMul(m, v) => {
                    self.helpers.insert(Helper::AdMatVecMul);
                    let mr = self.emit_mat_ref(m);
                    let va = self.emit_ad_graph_expr(v, active);
                    format!("{{ let __v = {va}; so_r2_ad_mat_vec_mul(&mut __gb, {mr}, &__v)? }}")
                }
                LinAlgOp::CrossprodMatVec(m, v) => {
                    self.helpers.insert(Helper::AdCrossprodMatVec);
                    let mr = self.emit_mat_ref(m);
                    let va = self.emit_ad_graph_expr(v, active);
                    format!(
                        "{{ let __v = {va}; so_r2_ad_crossprod_mat_vec(&mut __gb, {mr}, &__v)? }}"
                    )
                }
                LinAlgOp::Dot(a, b) => {
                    let a_act = expr_is_active(a, active);
                    let b_act = expr_is_active(b, active);
                    match (a_act, b_act) {
                        (true, true) => {
                            let av = self.emit_ad_graph_expr(a, active);
                            let bv = self.emit_ad_graph_expr(b, active);
                            format!("{{ let __a = {av}; let __b = {bv}; __gb.dot(&__a, &__b)? }}")
                        }
                        (true, false) => {
                            let av = self.emit_ad_graph_expr(a, active);
                            let bs = self.emit_vec_slice(b);
                            format!("{{ let __a = {av}; __gb.linear_combination({bs}, &__a)? }}")
                        }
                        (false, true) => {
                            let as_s = self.emit_vec_slice(a);
                            let bv = self.emit_ad_graph_expr(b, active);
                            format!("{{ let __b = {bv}; __gb.linear_combination({as_s}, &__b)? }}")
                        }
                        (false, false) => {
                            let c = self.emit_expr(expr);
                            format!("__gb.constant({c})")
                        }
                    }
                }
                LinAlgOp::L2Norm(v) => {
                    let vv = self.emit_ad_graph_expr(v, active);
                    format!(
                        "{{ let __v = {vv}; let __sq: Vec<so_autodiff::Var> = __v.iter().map(|&__e| __gb.square(__e)).collect(); let __s = __gb.sum(&__sq); __gb.sqrt(__s) }}"
                    )
                }
                _ => "__gb.constant(0.0_f64)".to_owned(),
            },
            IrExprKind::UnaryMath { op, arg } => {
                let a = self.emit_ad_graph_expr(arg, active);
                if arg.ty == IrType::VecF64 {
                    let step = graph_unary_op(*op, "__v");
                    format!(
                        "{{ let __vec = {a}; __vec.iter().map(|&__v| {step}).collect::<Vec<so_autodiff::Var>>() }}"
                    )
                } else {
                    let step = graph_unary_op(*op, "__v");
                    format!("{{ let __v = {a}; {step} }}")
                }
            }
            IrExprKind::Binary { op, lhs, rhs } => self.emit_ad_graph_binary(*op, lhs, rhs, active),
            IrExprKind::Reduce { op, arg } => {
                let v = self.emit_ad_graph_expr(arg, active);
                match op {
                    ReduceOp::Sum => format!("{{ let __v = {v}; __gb.sum(&__v) }}"),
                    ReduceOp::Mean => format!(
                        "{{ let __v = {v}; let __s = __gb.sum(&__v); let __inv = __gb.constant(1.0_f64 / (__v.len().max(1) as f64)); __gb.mul(__s, __inv) }}"
                    ),
                    ReduceOp::LogSumExp => format!("{{ let __v = {v}; __gb.logsumexp(&__v) }}"),
                    _ => format!("{{ let __v = {v}; __gb.sum(&__v) }}"),
                }
            }
            IrExprKind::Dist {
                family: DistFamily::Normal { mean, sd },
                eval,
                x,
                ..
            } => {
                let xv = self.emit_ad_graph_expr(x, active);
                let mv = self.emit_ad_graph_expr(mean, active);
                let sv = self.emit_ad_graph_expr(sd, active);
                let mut scalar_eval = |x_s: &str, m_s: &str, s_s: &str| -> String {
                    match eval {
                        DistEvalKind::LogPdf => {
                            self.helpers.insert(Helper::AdNormLogPdf);
                            format!("so_r2_ad_norm_logpdf(&mut __gb, {x_s}, {m_s}, {s_s})")
                        }
                        DistEvalKind::Pdf => {
                            self.helpers.insert(Helper::AdNormLogPdf);
                            format!(
                                "{{ let __lp = so_r2_ad_norm_logpdf(&mut __gb, {x_s}, {m_s}, {s_s}); __gb.exp(__lp) }}"
                            )
                        }
                        DistEvalKind::LogCdf => format!(
                            "{{ let __d = __gb.sub({x_s}, {m_s}); let __z = __gb.div(__d, {s_s}); __gb.log_ndtr(__z) }}"
                        ),
                        DistEvalKind::LogSf => format!(
                            "{{ let __d = __gb.sub({x_s}, {m_s}); let __z = __gb.div(__d, {s_s}); __gb.log_norm_sf(__z) }}"
                        ),
                        DistEvalKind::Cdf => format!(
                            "{{ let __d = __gb.sub({x_s}, {m_s}); let __z = __gb.div(__d, {s_s}); let __lc = __gb.log_ndtr(__z); __gb.exp(__lc) }}"
                        ),
                        DistEvalKind::Sf => format!(
                            "{{ let __d = __gb.sub({x_s}, {m_s}); let __z = __gb.div(__d, {s_s}); let __ls = __gb.log_norm_sf(__z); __gb.exp(__ls) }}"
                        ),
                        _ => "__gb.constant(0.0_f64)".to_owned(),
                    }
                };
                if x.ty == IrType::VecF64 || mean.ty == IrType::VecF64 {
                    let x_is_v = x.ty == IrType::VecF64;
                    let m_is_v = mean.ty == IrType::VecF64;
                    let s_is_v = sd.ty == IrType::VecF64;
                    let len_expr = if x_is_v { "__xv.len()" } else { "__mv.len()" };
                    let xi = if x_is_v { "__xv[__i]" } else { "__xv" };
                    let mi = if m_is_v { "__mv[__i]" } else { "__mv" };
                    let si = if s_is_v { "__sv[__i]" } else { "__sv" };
                    let body = scalar_eval(xi, mi, si);
                    format!(
                        "{{ let __xv = {xv}; let __mv = {mv}; let __sv = {sv}; let mut __out = Vec::with_capacity({len_expr}); for __i in 0..({len_expr}) {{ __out.push({body}); }} __out }}"
                    )
                } else {
                    let body = scalar_eval("__xv", "__mv", "__sv");
                    format!("{{ let __xv = {xv}; let __mv = {mv}; let __sv = {sv}; {body} }}")
                }
            }
            IrExprKind::IndexVec1To0 { target, index } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let idx = self.emit_i64(index);
                if let IrExprKind::Var(name) = &target.kind
                    && active.contains(name)
                {
                    return format!(
                        "{{ let __i = so_r2_checked_index_1to0({idx}, {name}.len(), \"AD vector index\")?; {name}[__i] }}"
                    );
                }
                let tv = self.emit_ad_graph_expr(target, active);
                format!(
                    "{{ let __tv = {tv}; let __i = so_r2_checked_index_1to0({idx}, __tv.len(), \"AD vector index\")?; __tv[__i] }}"
                )
            }
            IrExprKind::IndexVecByIdx1To0 { target, indices } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let is = self.emit_vec_ref(indices);
                if let IrExprKind::Var(name) = &target.kind
                    && active.contains(name)
                {
                    return format!(
                        "{{ let __idx = {is}; let mut __out = Vec::with_capacity(__idx.len()); for &__k in __idx {{ let __i = so_r2_checked_index_1to0(__k, {name}.len(), \"AD vector gather\")?; __out.push({name}[__i]); }} __out }}"
                    );
                }
                let tv = self.emit_ad_graph_expr(target, active);
                format!(
                    "{{ let __tv = {tv}; let __idx = {is}; let mut __out = Vec::with_capacity(__idx.len()); for &__k in __idx {{ let __i = so_r2_checked_index_1to0(__k, __tv.len(), \"AD vector gather\")?; __out.push(__tv[__i]); }} __out }}"
                )
            }
            IrExprKind::IndexVecByMask { target, mask } => {
                let ms = self.emit_vec_ref(mask);
                let tv = self.emit_ad_graph_expr(target, active);
                format!(
                    "{{ let __tv = {tv}; let __m = {ms}; if __tv.len() != __m.len() {{ return Err(so_core::SoError::DimensionMismatch {{ context: \"AD vector mask\".to_owned(), expected: __tv.len(), actual: __m.len() }}); }} let mut __out = Vec::new(); for (&__v, &__b) in __tv.iter().zip(__m.iter()) {{ if __b {{ __out.push(__v); }} }} __out }}"
                )
            }
            IrExprKind::CumSum(arg) => {
                let av = self.emit_ad_graph_expr(arg, active);
                format!(
                    "{{ let __v = {av}; let mut __out = Vec::with_capacity(__v.len()); let mut __acc: Option<so_autodiff::Var> = None; for &__e in &__v {{ let __next = match __acc {{ Some(__prev) => __gb.add(__prev, __e), None => __e }}; __out.push(__next); __acc = Some(__next); }} __out }}"
                )
            }
            IrExprKind::Rev(arg) => {
                let av = self.emit_ad_graph_expr(arg, active);
                format!("{{ let mut __v = {av}; __v.reverse(); __v }}")
            }
            IrExprKind::IfExpr {
                cond,
                then_expr,
                else_expr,
            } => {
                let c = self.emit_expr(cond);
                let t = self.emit_ad_graph_expr(then_expr, active);
                let e = self.emit_ad_graph_expr(else_expr, active);
                format!("(if {c} {{ {t} }} else {{ {e} }})")
            }
            IrExprKind::IfElse { cond, yes, no } => {
                let yv = self.emit_ad_graph_expr(yes, active);
                let nv = self.emit_ad_graph_expr(no, active);
                if cond.ty == IrType::ScalarBool {
                    let c = self.emit_expr(cond);
                    return format!("(if {c} {{ {yv} }} else {{ {nv} }})");
                }
                let cs = self.emit_vec_ref(cond);
                let y_is_vec = matches!(yes.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
                let n_is_vec = matches!(no.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
                let y_elem = if y_is_vec { "__y[__i]" } else { "__y" };
                let n_elem = if n_is_vec { "__n[__i]" } else { "__n" };
                format!(
                    "{{ let __c = {cs}; let __y = {yv}; let __n = {nv}; (0..__c.len()).map(|__i| if __c[__i] {{ {y_elem} }} else {{ {n_elem} }}).collect::<Vec<so_autodiff::Var>>() }}"
                )
            }
            IrExprKind::VecConcat(items) => {
                let mut s = String::from("{ let mut __v: Vec<so_autodiff::Var> = Vec::new(); ");
                for it in items {
                    let code = self.emit_ad_graph_expr(it, active);
                    if it.ty == IrType::VecF64 {
                        let _ = write!(s, "__v.extend({code}); ");
                    } else {
                        let _ = write!(s, "__v.push({code}); ");
                    }
                }
                s.push_str("__v }");
                s
            }
            _ => "__gb.constant(0.0_f64)".to_owned(),
        }
    }

    fn emit_ad_graph_binary(
        &mut self,
        op: IrBinOp,
        lhs: &IrExpr,
        rhs: &IrExpr,
        active: &HashSet<String>,
    ) -> String {
        let l_vec = matches!(lhs.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
        let r_vec = matches!(rhs.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
        let l_act = expr_is_active(lhs, active);
        let r_act = expr_is_active(rhs, active);
        let op_fn = graph_binop_closure(op);

        // Special fast path for `x^2` -> `gb.square(x)` or `x^const` -> `gb.pow_const(x, p)`.
        if op == IrBinOp::Pow && !r_act && !r_vec {
            let p_code = self.emit_f64(rhs);
            let a_code = self.emit_ad_graph_expr(lhs, active);
            if l_vec {
                return format!(
                    "{{ let __a = {a_code}; let __p = {p_code}; __a.iter().map(|&__v| if (__p - 2.0_f64).abs() == 0.0_f64 {{ __gb.square(__v) }} else {{ __gb.pow_const(__v, __p) }}).collect::<Vec<so_autodiff::Var>>() }}"
                );
            }
            return format!(
                "{{ let __a = {a_code}; let __p = {p_code}; if (__p - 2.0_f64).abs() == 0.0_f64 {{ __gb.square(__a) }} else {{ __gb.pow_const(__a, __p) }} }}"
            );
        }

        match (l_vec, r_vec) {
            (true, true) => match (l_act, r_act) {
                (true, true) => {
                    self.helpers.insert(Helper::AdVecBinop);
                    let a = self.emit_ad_graph_expr(lhs, active);
                    let b = self.emit_ad_graph_expr(rhs, active);
                    format!(
                        "{{ let __lhs = {a}; let __rhs = {b}; so_r2_ad_vec_binop(&mut __gb, &__lhs, &__rhs, {op_fn}, \"AD {op:?}\")? }}"
                    )
                }
                (false, true) => {
                    self.helpers.insert(Helper::AdConstVecBinop);
                    let a = self.emit_f64_vec_slice(lhs);
                    let b = self.emit_ad_graph_expr(rhs, active);
                    format!(
                        "{{ let __rhs = {b}; so_r2_ad_const_vec_binop(&mut __gb, {a}, &__rhs, {op_fn}, \"AD {op:?}\")? }}"
                    )
                }
                (true, false) => {
                    self.helpers.insert(Helper::AdVecConstBinop);
                    let a = self.emit_ad_graph_expr(lhs, active);
                    let b = self.emit_f64_vec_slice(rhs);
                    format!(
                        "{{ let __lhs = {a}; so_r2_ad_vec_const_binop(&mut __gb, &__lhs, {b}, {op_fn}, \"AD {op:?}\")? }}"
                    )
                }
                (false, false) => self.emit_ad_graph_expr(lhs, active),
            },
            (true, false) => {
                let a = self.emit_ad_graph_expr(lhs, active);
                let b = self.emit_ad_graph_expr(rhs, active);
                format!(
                    "{{ let __a = {a}; let __b = {b}; let __op = {op_fn}; __a.iter().map(|&__v| __op(&mut __gb, __v, __b)).collect::<Vec<so_autodiff::Var>>() }}"
                )
            }
            (false, true) => {
                let a = self.emit_ad_graph_expr(lhs, active);
                let b = self.emit_ad_graph_expr(rhs, active);
                format!(
                    "{{ let __a = {a}; let __b = {b}; let __op = {op_fn}; __b.iter().map(|&__v| __op(&mut __gb, __a, __v)).collect::<Vec<so_autodiff::Var>>() }}"
                )
            }
            (false, false) => {
                let a = self.emit_ad_graph_expr(lhs, active);
                let b = self.emit_ad_graph_expr(rhs, active);
                format!("{{ let __a = {a}; let __b = {b}; ({op_fn})(&mut __gb, __a, __b) }}")
            }
        }
    }

    fn emit_optim_forward_dual(
        &mut self,
        opt: &OptimOp,
        par_init_code: &str,
        sign: f64,
        bounds_code: &str,
        cfg_code: &str,
    ) -> String {
        let active = compute_active_vars(&opt.objective);

        let sign_lit = format_f64_lit(sign);
        let par_name = &opt.objective.param_name;

        let mut cap_fields = String::new();
        let mut cap_inits = String::new();
        let mut cap_bindings = String::new();
        let mut saved_ref_params: Vec<(String, Option<IrType>)> = Vec::new();
        for (cname, cty) in &opt.objective.captures {
            let fty = match cty {
                IrType::MatF64 => "so_linalg::MatRef<'__a, f64>".to_owned(),
                IrType::VecF64 => "&'__a [f64]".to_owned(),
                IrType::VecI64 => "&'__a [i64]".to_owned(),
                IrType::VecBool => "&'__a [bool]".to_owned(),
                other => rust_owned_type(other),
            };
            let _ = writeln!(cap_fields, "            {cname}: {fty},");
            let init_val = match cty {
                IrType::MatF64 => {
                    if self.ref_params.get(cname) == Some(&IrType::MatF64) {
                        cname.clone()
                    } else {
                        format!("{cname}.as_ref()")
                    }
                }
                IrType::VecF64 | IrType::VecI64 | IrType::VecBool => {
                    if self.ref_params.contains_key(cname) {
                        cname.clone()
                    } else {
                        format!("{cname}.as_slice()")
                    }
                }
                _ => cname.clone(),
            };
            let _ = writeln!(cap_inits, "            {cname}: {init_val},");
            let _ = writeln!(cap_bindings, "                let {cname} = self.{cname};");
            if matches!(
                cty,
                IrType::MatF64 | IrType::VecF64 | IrType::VecI64 | IrType::VecBool
            ) {
                let prev = self.ref_params.insert(cname.clone(), cty.clone());
                saved_ref_params.push((cname.clone(), prev));
            }
        }

        let mut dual_body = String::new();
        for stmt in &opt.objective.body {
            self.emit_dual_stmt(&mut dual_body, stmt, &active);
        }
        let ret_dual = self.emit_dual_expr(&opt.objective.return_expr, &active);

        let mut hyperdual_method = String::new();
        let hess_block = if opt.compute_hessian {
            let mut hd_body = String::new();
            for stmt in &opt.objective.body {
                self.emit_hyperdual_stmt(&mut hd_body, stmt, &active);
            }
            let ret_hd = self.emit_hyperdual_expr(&opt.objective.return_expr, &active);
            let _ = write!(
                hyperdual_method,
                "
            fn eval_hyperdual(&self, {par_name}: &[so_autodiff::HyperDual]) -> so_core::SoResult<so_autodiff::HyperDual> {{
{cap_bindings}                {hd_body}
                let __res: so_autodiff::HyperDual = {ret_hd};
                Ok(__res * self.sign)
            }}"
            );
            let h_sign = if sign < 0.0 { "-1.0_f64" } else { "1.0_f64" };
            format!(
                "let __hess = {{ let __p = __opt_res.x.len(); let mut __hmat = so_linalg::Mat::<f64>::zeros(__p, __p); let mut __hd: Vec<so_autodiff::HyperDual> = __opt_res.x.iter().copied().map(so_autodiff::HyperDual::constant).collect(); for __i in 0..__p {{ for __j in __i..__p {{ __hd[__i].d1 = 1.0_f64; __hd[__j].d2 = 1.0_f64; let __out = __obj.eval_hyperdual(&__hd)?; let __hij = ({h_sign}) * __out.d12; __hmat[(__i, __j)] = __hij; __hmat[(__j, __i)] = __hij; __hd[__i].d1 = 0.0_f64; __hd[__j].d2 = 0.0_f64; }} }} so_linalg::symmetrize(&mut __hmat)?; Some(__hmat) }};"
            )
        } else {
            "let __hess = None;".to_owned()
        };

        for (cname, prev) in saved_ref_params {
            if let Some(old) = prev {
                self.ref_params.insert(cname, old);
            } else {
                self.ref_params.remove(&cname);
            }
        }

        let needs_lt = opt.objective.captures.iter().any(|(_, ty)| {
            matches!(
                ty,
                IrType::MatF64 | IrType::VecF64 | IrType::VecI64 | IrType::VecBool
            )
        });
        let lt_decl = if needs_lt { "<'__a>" } else { "" };

        let solve_call = if opt.method == OptimMethod::Lbfgs {
            "so_optim::minimize_lbfgs(&__obj, __par_init, &__cfg)?"
        } else {
            "so_optim::minimize_lbfgs_b(&__obj, __par_init, &__bounds, &__cfg)?"
        };
        let bounds_decl = if opt.method == OptimMethod::Lbfgs {
            String::new()
        } else {
            format!("        let __bounds = {bounds_code};\n")
        };

        format!(
            "{{
        let __par_init: &[f64] = {par_init_code};
        struct __SoR2DualObj{lt_decl} {{
{cap_fields}            sign: f64,
        }}
        impl{lt_decl} __SoR2DualObj{lt_decl} {{
            fn eval_dual(&self, {par_name}: &[so_autodiff::Dual]) -> so_core::SoResult<so_autodiff::Dual> {{
{cap_bindings}                {dual_body}
                let __res: so_autodiff::Dual = {ret_dual};
                Ok(__res * self.sign)
            }}{hyperdual_method}
        }}
        impl{lt_decl} so_optim::ScalarObjective for __SoR2DualObj{lt_decl} {{
            fn value(&self, __x: &[f64]) -> so_core::SoResult<f64> {{
                let __d: Vec<so_autodiff::Dual> = __x.iter().copied().map(so_autodiff::Dual::constant).collect();
                Ok(self.eval_dual(&__d)?.val)
            }}
        }}
        impl{lt_decl} so_optim::DiffObjective for __SoR2DualObj{lt_decl} {{
            fn value_and_grad(&self, __x: &[f64], __grad: &mut [f64]) -> so_core::SoResult<f64> {{
                let __n = __x.len();
                let mut __d: Vec<so_autodiff::Dual> = __x.iter().copied().map(so_autodiff::Dual::constant).collect();
                let mut __val = 0.0_f64;
                for __k in 0..__n {{
                    __d[__k].deriv = 1.0_f64;
                    let __out = self.eval_dual(&__d)?;
                    if __k == 0 {{
                        __val = __out.val;
                    }}
                    __grad[__k] = __out.deriv;
                    __d[__k].deriv = 0.0_f64;
                }}
                Ok(__val)
            }}
        }}
        let __obj = __SoR2DualObj {{
{cap_inits}            sign: {sign_lit},
        }};
{bounds_decl}        let __cfg = {cfg_code};
        let __opt_res = {solve_call};
        {hess_block}
        SoR2OptimOutput {{
            par: __opt_res.x,
            value: {},
            convergence: if __opt_res.converged {{ 0_i64 }} else {{ 1_i64 }},
            hessian: __hess,
        }}
    }}",
            if sign < 0.0 {
                "-__opt_res.value"
            } else {
                "__opt_res.value"
            }
        )
    }

    fn emit_optim_hyperdual_newton(
        &mut self,
        opt: &OptimOp,
        par_init_code: &str,
        sign: f64,
        bounds_code: &str,
        cfg_code: &str,
    ) -> String {
        let active = compute_active_vars(&opt.objective);
        let sign_lit = format_f64_lit(sign);
        let par_name = &opt.objective.param_name;

        let mut cap_fields = String::new();
        let mut cap_inits = String::new();
        let mut cap_bindings = String::new();
        let mut saved_ref_params: Vec<(String, Option<IrType>)> = Vec::new();
        for (cname, cty) in &opt.objective.captures {
            let fty = match cty {
                IrType::MatF64 => "so_linalg::MatRef<'__a, f64>".to_owned(),
                IrType::VecF64 => "&'__a [f64]".to_owned(),
                IrType::VecI64 => "&'__a [i64]".to_owned(),
                IrType::VecBool => "&'__a [bool]".to_owned(),
                other => rust_owned_type(other),
            };
            let _ = writeln!(cap_fields, "            {cname}: {fty},");
            let init_val = match cty {
                IrType::MatF64 => {
                    if self.ref_params.get(cname) == Some(&IrType::MatF64) {
                        cname.clone()
                    } else {
                        format!("{cname}.as_ref()")
                    }
                }
                IrType::VecF64 | IrType::VecI64 | IrType::VecBool => {
                    if self.ref_params.contains_key(cname) {
                        cname.clone()
                    } else {
                        format!("{cname}.as_slice()")
                    }
                }
                _ => cname.clone(),
            };
            let _ = writeln!(cap_inits, "            {cname}: {init_val},");
            let _ = writeln!(cap_bindings, "                let {cname} = self.{cname};");
            if matches!(
                cty,
                IrType::MatF64 | IrType::VecF64 | IrType::VecI64 | IrType::VecBool
            ) {
                let prev = self.ref_params.insert(cname.clone(), cty.clone());
                saved_ref_params.push((cname.clone(), prev));
            }
        }

        let mut hd_body = String::new();
        for stmt in &opt.objective.body {
            self.emit_hyperdual_stmt(&mut hd_body, stmt, &active);
        }
        let ret_hd = self.emit_hyperdual_expr(&opt.objective.return_expr, &active);

        for (cname, prev) in saved_ref_params {
            if let Some(old) = prev {
                self.ref_params.insert(cname, old);
            } else {
                self.ref_params.remove(&cname);
            }
        }

        let needs_lt = opt.objective.captures.iter().any(|(_, ty)| {
            matches!(
                ty,
                IrType::MatF64 | IrType::VecF64 | IrType::VecI64 | IrType::VecBool
            )
        });
        let lt_decl = if needs_lt { "<'__a>" } else { "" };
        let has_box_bounds = opt.lower.is_some() || opt.upper.is_some();

        let max_iter = match &opt.max_iter {
            Some(mi) => self.emit_usize(mi, "optim maxit"),
            None => "200_usize".to_owned(),
        };

        let solve_block = if has_box_bounds {
            format!(
                "        let __bounds = {bounds_code};\n        let __cfg = {cfg_code};\n        let __opt_res = so_optim::minimize_lbfgs_b(&__obj, __par_init, &__bounds, &__cfg)?;"
            )
        } else {
            format!(
                "        let __tr_cfg = so_optim::TrustRegionConfig {{ optim: so_optim::OptimConfig {{ max_iter: {max_iter}, grad_tol: 1e-10_f64, f_tol: 1e-14_f64, x_tol: 1e-14_f64 }}, ..so_optim::TrustRegionConfig::default() }};\n        let __opt_res = so_optim::minimize_trust_region_ncg(&__obj, __par_init, &__tr_cfg)?;"
            )
        };

        let hess_block = if opt.compute_hessian {
            if sign < 0.0 {
                "let __hess = { use so_optim::TwiceDiffObjective as _; let mut __hmat = __obj.hessian(&__opt_res.x)?; so_linalg::mat_scal_in_place(-1.0_f64, __hmat.as_mut())?; so_linalg::symmetrize(&mut __hmat)?; Some(__hmat) };".to_owned()
            } else {
                "let __hess = { use so_optim::TwiceDiffObjective as _; let mut __hmat = __obj.hessian(&__opt_res.x)?; so_linalg::symmetrize(&mut __hmat)?; Some(__hmat) };".to_owned()
            }
        } else {
            "let __hess = None;".to_owned()
        };

        format!(
            "{{
        let __par_init: &[f64] = {par_init_code};
        struct __SoR2HyperDualObj{lt_decl} {{
{cap_fields}            sign: f64,
        }}
        impl{lt_decl} __SoR2HyperDualObj{lt_decl} {{
            fn eval_hyperdual(&self, {par_name}: &[so_autodiff::HyperDual]) -> so_core::SoResult<so_autodiff::HyperDual> {{
{cap_bindings}                {hd_body}
                let __res: so_autodiff::HyperDual = {ret_hd};
                Ok(__res * self.sign)
            }}
        }}
        impl{lt_decl} so_optim::ScalarObjective for __SoR2HyperDualObj{lt_decl} {{
            fn value(&self, __x: &[f64]) -> so_core::SoResult<f64> {{
                let __hd: Vec<so_autodiff::HyperDual> = __x.iter().copied().map(so_autodiff::HyperDual::constant).collect();
                Ok(self.eval_hyperdual(&__hd)?.val)
            }}
        }}
        impl{lt_decl} so_optim::DiffObjective for __SoR2HyperDualObj{lt_decl} {{
            fn value_and_grad(&self, __x: &[f64], __grad: &mut [f64]) -> so_core::SoResult<f64> {{
                let __n = __x.len();
                let mut __hd: Vec<so_autodiff::HyperDual> = __x.iter().copied().map(so_autodiff::HyperDual::constant).collect();
                let mut __val = 0.0_f64;
                for __k in 0..__n {{
                    __hd[__k].d1 = 1.0_f64;
                    let __out = self.eval_hyperdual(&__hd)?;
                    if __k == 0 {{
                        __val = __out.val;
                    }}
                    __grad[__k] = __out.d1;
                    __hd[__k].d1 = 0.0_f64;
                }}
                Ok(__val)
            }}
        }}
        impl{lt_decl} so_optim::TwiceDiffObjective for __SoR2HyperDualObj{lt_decl} {{
            fn hessian(&self, __x: &[f64]) -> so_core::SoResult<so_linalg::Mat<f64>> {{
                let __n = __x.len();
                let mut __hmat = so_linalg::Mat::<f64>::zeros(__n, __n);
                let mut __hd: Vec<so_autodiff::HyperDual> = __x.iter().copied().map(so_autodiff::HyperDual::constant).collect();
                for __i in 0..__n {{
                    for __j in __i..__n {{
                        __hd[__i].d1 = 1.0_f64;
                        __hd[__j].d2 = 1.0_f64;
                        let __out = self.eval_hyperdual(&__hd)?;
                        __hmat[(__i, __j)] = __out.d12;
                        __hmat[(__j, __i)] = __out.d12;
                        __hd[__i].d1 = 0.0_f64;
                        __hd[__j].d2 = 0.0_f64;
                    }}
                }}
                so_linalg::symmetrize(&mut __hmat)?;
                Ok(__hmat)
            }}
        }}
        let __obj = __SoR2HyperDualObj {{
{cap_inits}            sign: {sign_lit},
        }};
{solve_block}
        {hess_block}
        SoR2OptimOutput {{
            par: __opt_res.x,
            value: {},
            convergence: if __opt_res.converged {{ 0_i64 }} else {{ 1_i64 }},
            hessian: __hess,
        }}
    }}",
            if sign < 0.0 {
                "-__opt_res.value"
            } else {
                "__opt_res.value"
            }
        )
    }

    fn emit_optim_constr_barrier(
        &mut self,
        opt: &OptimOp,
        par_init_code: &str,
        sign: f64,
        cfg_code: &str,
    ) -> String {
        let active = compute_active_vars(&opt.objective);
        let sign_lit = format_f64_lit(sign);
        let par_name = &opt.objective.param_name;

        let ui_code = match &opt.linear_ui {
            Some(ui) => self.emit_mat_ref(ui),
            None => "so_linalg::Mat::<f64>::zeros(0, 0).as_ref()".to_owned(),
        };
        let ci_code = match &opt.linear_ci {
            Some(ci) => self.emit_f64_vec_slice(ci),
            None => "&[]".to_owned(),
        };

        let mut cap_fields = String::new();
        let mut cap_inits = String::new();
        let mut cap_bindings = String::new();
        let mut saved_ref_params: Vec<(String, Option<IrType>)> = Vec::new();
        for (cname, cty) in &opt.objective.captures {
            let fty = match cty {
                IrType::MatF64 => "so_linalg::MatRef<'__a, f64>".to_owned(),
                IrType::VecF64 => "&'__a [f64]".to_owned(),
                IrType::VecI64 => "&'__a [i64]".to_owned(),
                IrType::VecBool => "&'__a [bool]".to_owned(),
                other => rust_owned_type(other),
            };
            let _ = writeln!(cap_fields, "            {cname}: {fty},");
            let init_val = match cty {
                IrType::MatF64 => {
                    if self.ref_params.get(cname) == Some(&IrType::MatF64) {
                        cname.clone()
                    } else {
                        format!("{cname}.as_ref()")
                    }
                }
                IrType::VecF64 | IrType::VecI64 | IrType::VecBool => {
                    if self.ref_params.contains_key(cname) {
                        cname.clone()
                    } else {
                        format!("{cname}.as_slice()")
                    }
                }
                _ => cname.clone(),
            };
            let _ = writeln!(cap_inits, "            {cname}: {init_val},");
            let _ = writeln!(cap_bindings, "                let {cname} = self.{cname};");
            if matches!(
                cty,
                IrType::MatF64 | IrType::VecF64 | IrType::VecI64 | IrType::VecBool
            ) {
                let prev = self.ref_params.insert(cname.clone(), cty.clone());
                saved_ref_params.push((cname.clone(), prev));
            }
        }

        let mut dual_body = String::new();
        for stmt in &opt.objective.body {
            self.emit_dual_stmt(&mut dual_body, stmt, &active);
        }
        let ret_dual = self.emit_dual_expr(&opt.objective.return_expr, &active);

        for (cname, prev) in saved_ref_params {
            if let Some(old) = prev {
                self.ref_params.insert(cname, old);
            } else {
                self.ref_params.remove(&cname);
            }
        }

        format!(
            "{{
        let __par_init: &[f64] = {par_init_code};
        let __ui: so_linalg::MatRef<'_, f64> = {ui_code};
        let __ci: &[f64] = {ci_code};
        struct __SoR2ConstrObj<'__a> {{
{cap_fields}            ui: so_linalg::MatRef<'__a, f64>,
            ci: &'__a [f64],
            mu: f64,
            sign: f64,
        }}
        impl<'__a> __SoR2ConstrObj<'__a> {{
            fn eval_dual(&self, {par_name}: &[so_autodiff::Dual]) -> so_core::SoResult<so_autodiff::Dual> {{
{cap_bindings}                {dual_body}
                let __res: so_autodiff::Dual = {ret_dual};
                Ok(__res * self.sign)
            }}
        }}
        impl<'__a> so_optim::ScalarObjective for __SoR2ConstrObj<'__a> {{
            fn value(&self, __x: &[f64]) -> so_core::SoResult<f64> {{
                let __slack = so_linalg::mat_vec_mul(self.ui, __x)?;
                let mut __bar = 0.0_f64;
                for (&__s, &__c) in __slack.iter().zip(self.ci.iter()) {{
                    let __gap = __s - __c;
                    if __gap <= 0.0_f64 {{
                        return Ok(f64::INFINITY);
                    }}
                    __bar -= self.mu * __gap.ln();
                }}
                let __d: Vec<so_autodiff::Dual> = __x.iter().copied().map(so_autodiff::Dual::constant).collect();
                Ok(self.eval_dual(&__d)?.val + __bar)
            }}
        }}
        impl<'__a> so_optim::DiffObjective for __SoR2ConstrObj<'__a> {{
            fn value_and_grad(&self, __x: &[f64], __grad: &mut [f64]) -> so_core::SoResult<f64> {{
                let __slack = so_linalg::mat_vec_mul(self.ui, __x)?;
                let mut __bar = 0.0_f64;
                let __n = __x.len();
                let mut __inv_gaps = Vec::with_capacity(self.ci.len());
                for (&__s, &__c) in __slack.iter().zip(self.ci.iter()) {{
                    let __gap = __s - __c;
                    if __gap <= 0.0_f64 {{
                        for __g in __grad.iter_mut() {{
                            *__g = f64::NAN;
                        }}
                        return Ok(f64::INFINITY);
                    }}
                    __bar -= self.mu * __gap.ln();
                    __inv_gaps.push(self.mu / __gap);
                }}
                let mut __d: Vec<so_autodiff::Dual> = __x.iter().copied().map(so_autodiff::Dual::constant).collect();
                let mut __val = 0.0_f64;
                for __k in 0..__n {{
                    __d[__k].deriv = 1.0_f64;
                    let __out = self.eval_dual(&__d)?;
                    if __k == 0 {{
                        __val = __out.val;
                    }}
                    let mut __bg = 0.0_f64;
                    for (__r, &__ig) in __inv_gaps.iter().enumerate() {{
                        __bg -= __ig * self.ui[(__r, __k)];
                    }}
                    __grad[__k] = __out.deriv + __bg;
                    __d[__k].deriv = 0.0_f64;
                }}
                Ok(__val + __bar)
            }}
        }}
        let __cfg = {cfg_code};
        let mut __theta = __par_init.to_vec();
        let mut __mu = 1e-2_f64;
        let mut __last_val = 0.0_f64;
        let mut __converged = false;
        for _ in 0..6_usize {{
            let __obj = __SoR2ConstrObj {{
{cap_inits}                ui: __ui,
                ci: __ci,
                mu: __mu,
                sign: {sign_lit},
            }};
            let __step = so_optim::minimize_lbfgs(&__obj, &__theta, &__cfg)?;
            __theta = __step.x;
            __last_val = __step.value;
            __converged = __step.converged;
            __mu *= 0.1_f64;
        }}
        SoR2OptimOutput {{
            par: __theta,
            value: {},
            convergence: if __converged {{ 0_i64 }} else {{ 1_i64 }},
            hessian: None,
        }}
    }}",
            if sign < 0.0 {
                "-__last_val"
            } else {
                "__last_val"
            }
        )
    }

    fn emit_hyperdual_stmt(&mut self, out: &mut String, stmt: &IrStmt, active: &HashSet<String>) {
        match stmt {
            IrStmt::Let {
                name,
                mutable,
                value,
                ..
            } => {
                let kw = if *mutable { "let mut" } else { "let" };
                if active.contains(name) || expr_is_active(value, active) {
                    let rhs = self.emit_hyperdual_expr(value, active);
                    let _ = writeln!(out, "{kw} {name} = {rhs};");
                } else {
                    let rhs = self.emit_owned(value);
                    let _ = writeln!(out, "{kw} {name} = {rhs};");
                }
            }
            IrStmt::Assign { name, value } => {
                if active.contains(name) || expr_is_active(value, active) {
                    let rhs = self.emit_hyperdual_expr(value, active);
                    let _ = writeln!(out, "{name} = {rhs};");
                } else {
                    let rhs = self.emit_owned(value);
                    let _ = writeln!(out, "{name} = {rhs};");
                }
            }
            IrStmt::AssignVecElem1To0 {
                target,
                index,
                value,
            } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let idx = self.emit_i64(index);
                let val = if active.contains(target) || expr_is_active(value, active) {
                    self.emit_hyperdual_expr(value, active)
                } else {
                    self.emit_owned(value)
                };
                let _ = writeln!(
                    out,
                    "{{ let __i = so_r2_checked_index_1to0({idx}, {target}.len(), \"HyperDual vec assign\")?; {target}[__i] = {val}; }}"
                );
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = self.emit_hyperdual_bool(cond, active);
                let _ = writeln!(out, "if {c} {{");
                for s in then_body {
                    self.emit_hyperdual_stmt(out, s, active);
                }
                if !else_body.is_empty() {
                    let _ = writeln!(out, "}} else {{");
                    for s in else_body {
                        self.emit_hyperdual_stmt(out, s, active);
                    }
                }
                let _ = writeln!(out, "}}");
            }
            IrStmt::ForRange {
                var,
                start,
                end,
                descending,
                body,
            } => {
                let s = self.emit_i64(start);
                let e = self.emit_i64(end);
                if *descending {
                    let _ = writeln!(out, "for {var} in (({e})..=({s})).rev() {{");
                } else {
                    let _ = writeln!(out, "for {var} in ({s})..=({e}) {{");
                }
                for st in body {
                    self.emit_hyperdual_stmt(out, st, active);
                }
                let _ = writeln!(out, "}}");
            }
            IrStmt::While { cond, body } => {
                let c = self.emit_hyperdual_bool(cond, active);
                let _ = writeln!(out, "while {c} {{");
                for st in body {
                    self.emit_hyperdual_stmt(out, st, active);
                }
                let _ = writeln!(out, "}}");
            }
            IrStmt::Break => {
                let _ = writeln!(out, "break;");
            }
            IrStmt::Continue => {
                let _ = writeln!(out, "continue;");
            }
            IrStmt::Return(Some(e)) => {
                let v = self.emit_hyperdual_expr(e, active);
                let _ = writeln!(out, "return Ok(({v}) * self.sign);");
            }
            IrStmt::Return(None) | IrStmt::Expr(_) => {}
            _ => {}
        }
    }

    fn emit_hyperdual_bool(&mut self, expr: &IrExpr, active: &HashSet<String>) -> String {
        if !expr_is_active(expr, active) {
            return self.emit_expr(expr);
        }
        match &expr.kind {
            IrExprKind::Not(inner) => format!("!({})", self.emit_hyperdual_bool(inner, active)),
            IrExprKind::Binary {
                op: op @ (IrBinOp::And | IrBinOp::Or),
                lhs,
                rhs,
            } => {
                let sym = binop_symbol(*op);
                let l = self.emit_hyperdual_bool(lhs, active);
                let r = self.emit_hyperdual_bool(rhs, active);
                format!("(({l}) {sym} ({r}))")
            }
            IrExprKind::Binary { op, lhs, rhs } => {
                let sym = binop_symbol(*op);
                let l = format!("({}).val", self.emit_hyperdual_expr(lhs, active));
                let r = format!("({}).val", self.emit_hyperdual_expr(rhs, active));
                format!("(({l}) {sym} ({r}))")
            }
            _ => self.emit_expr(expr),
        }
    }

    fn emit_hyperdual_expr(&mut self, expr: &IrExpr, active: &HashSet<String>) -> String {
        match &expr.kind {
            IrExprKind::ZerosVec(n_expr) => {
                let n = self.emit_usize(n_expr, "numeric");
                return format!("vec![so_autodiff::HyperDual::constant(0.0_f64); {n}]");
            }
            IrExprKind::Rep { value, times } => {
                let n = self.emit_usize(times, "rep");
                let v = self.emit_hyperdual_expr(value, active);
                return format!("{{ let __v = {v}; vec![__v; {n}] }}");
            }
            _ => {}
        }

        if !expr_is_active(expr, active) {
            if matches!(expr.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool) {
                let s = self.emit_f64_vec_slice(expr);
                return format!(
                    "{s}.iter().copied().map(so_autodiff::HyperDual::constant).collect::<Vec<so_autodiff::HyperDual>>()"
                );
            }
            let c = strip_outer_parens(&self.emit_f64(expr));
            return format!("so_autodiff::HyperDual::constant({c})");
        }

        match &expr.kind {
            IrExprKind::Var(name) => {
                if expr.ty == IrType::VecF64 {
                    format!("{name}.to_vec()")
                } else {
                    name.clone()
                }
            }
            IrExprKind::Neg(inner) => {
                let a = self.emit_hyperdual_expr(inner, active);
                if inner.ty == IrType::VecF64 {
                    format!(
                        "({a}).iter().map(|&__d| -__d).collect::<Vec<so_autodiff::HyperDual>>()"
                    )
                } else {
                    format!("(-({a}))")
                }
            }
            IrExprKind::CastF64(inner) | IrExprKind::AsVecF64(inner) => {
                self.emit_hyperdual_expr(inner, active)
            }
            IrExprKind::LinAlg(la) => match la {
                LinAlgOp::MatVecMul(m, v) => {
                    self.helpers.insert(Helper::HyperDualMatVecMul);
                    let mr = self.emit_mat_ref(m);
                    let va = self.emit_hyperdual_expr(v, active);
                    format!("so_r2_hyperdual_mat_vec_mul({mr}, &({va}))?")
                }
                LinAlgOp::CrossprodMatVec(m, v) => {
                    self.helpers.insert(Helper::HyperDualCrossprodMatVec);
                    let mr = self.emit_mat_ref(m);
                    let va = self.emit_hyperdual_expr(v, active);
                    format!("so_r2_hyperdual_crossprod_mat_vec({mr}, &({va}))?")
                }
                LinAlgOp::Dot(a, b) => {
                    let av = self.emit_hyperdual_expr(a, active);
                    let bv = self.emit_hyperdual_expr(b, active);
                    format!(
                        "{{ let __a = {av}; let __b = {bv}; __a.iter().zip(__b.iter()).fold(so_autodiff::HyperDual::constant(0.0_f64), |__acc, (&__x, &__y)| __acc + __x * __y) }}"
                    )
                }
                LinAlgOp::L2Norm(v) => {
                    let vv = self.emit_hyperdual_expr(v, active);
                    format!(
                        "({vv}).into_iter().fold(so_autodiff::HyperDual::constant(0.0_f64), |__acc, __d| __acc + __d.square()).sqrt()"
                    )
                }
                _ => "so_autodiff::HyperDual::constant(0.0_f64)".to_owned(),
            },
            IrExprKind::UnaryMath { op, arg } => {
                let a = self.emit_hyperdual_expr(arg, active);
                let step = dual_unary_op(*op, "__d");
                if arg.ty == IrType::VecF64 {
                    format!(
                        "({a}).iter().map(|&__d| {step}).collect::<Vec<so_autodiff::HyperDual>>()"
                    )
                } else {
                    format!("{{ let __d = {a}; {step} }}")
                }
            }
            IrExprKind::Binary { op, lhs, rhs } => {
                self.emit_hyperdual_binary(*op, lhs, rhs, active)
            }
            IrExprKind::Reduce { op, arg } => {
                let v = self.emit_hyperdual_expr(arg, active);
                match op {
                    ReduceOp::Sum => format!(
                        "({v}).into_iter().fold(so_autodiff::HyperDual::constant(0.0_f64), |__a, __b| __a + __b)"
                    ),
                    ReduceOp::Mean => format!(
                        "{{ let __v = {v}; let __n = __v.len().max(1) as f64; __v.into_iter().fold(so_autodiff::HyperDual::constant(0.0_f64), |__a, __b| __a + __b) / __n }}"
                    ),
                    ReduceOp::LogSumExp => format!(
                        "{{ let __v = {v}; let __m = __v.iter().map(|__d| __d.val).fold(f64::NEG_INFINITY, f64::max); let __s = __v.iter().fold(so_autodiff::HyperDual::constant(0.0_f64), |__acc, &__d| __acc + (__d - __m).exp()); __s.ln() + __m }}"
                    ),
                    _ => format!(
                        "({v}).into_iter().fold(so_autodiff::HyperDual::constant(0.0_f64), |__a, __b| __a + __b)"
                    ),
                }
            }
            IrExprKind::IfExpr {
                cond,
                then_expr,
                else_expr,
            } => {
                let c = self.emit_hyperdual_bool(cond, active);
                let t = self.emit_hyperdual_expr(then_expr, active);
                let e = self.emit_hyperdual_expr(else_expr, active);
                format!("(if {c} {{ {t} }} else {{ {e} }})")
            }
            IrExprKind::IfElse { cond, yes, no } => {
                let yv = self.emit_hyperdual_expr(yes, active);
                let nv = self.emit_hyperdual_expr(no, active);
                if cond.ty == IrType::ScalarBool {
                    let c = self.emit_hyperdual_bool(cond, active);
                    return format!("(if {c} {{ {yv} }} else {{ {nv} }})");
                }
                let cond_vec = if let IrExprKind::Binary { op, lhs, rhs } = &cond.kind {
                    let sym = binop_symbol(*op);
                    let l_is_v = lhs.ty == IrType::VecF64;
                    let r_is_v = rhs.ty == IrType::VecF64;
                    let lv = self.emit_hyperdual_expr(lhs, active);
                    let rv = self.emit_hyperdual_expr(rhs, active);
                    match (l_is_v, r_is_v) {
                        (true, true) => format!(
                            "{{ let __l = {lv}; let __r = {rv}; __l.iter().zip(__r.iter()).map(|(__a, __b)| __a.val {sym} __b.val).collect::<Vec<bool>>() }}"
                        ),
                        (true, false) => format!(
                            "{{ let __l = {lv}; let __r = ({rv}).val; __l.iter().map(|__a| __a.val {sym} __r).collect::<Vec<bool>>() }}"
                        ),
                        (false, true) => format!(
                            "{{ let __l = ({lv}).val; let __r = {rv}; __r.iter().map(|__b| __l {sym} __b.val).collect::<Vec<bool>>() }}"
                        ),
                        (false, false) => format!("vec![({lv}).val {sym} ({rv}).val]"),
                    }
                } else {
                    self.emit_expr(cond)
                };
                let y_elem = if yes.ty == IrType::VecF64 {
                    "__y[__i]"
                } else {
                    "__y"
                };
                let n_elem = if no.ty == IrType::VecF64 {
                    "__n[__i]"
                } else {
                    "__n"
                };
                format!(
                    "{{ let __c = {cond_vec}; let __y = {yv}; let __n = {nv}; (0..__c.len()).map(|__i| if __c[__i] {{ {y_elem} }} else {{ {n_elem} }}).collect::<Vec<so_autodiff::HyperDual>>() }}"
                )
            }
            IrExprKind::IndexVec1To0 { target, index } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let idx = self.emit_i64(index);
                if let IrExprKind::Var(name) = &target.kind
                    && active.contains(name)
                {
                    return format!(
                        "{{ let __i = so_r2_checked_index_1to0({idx}, {name}.len(), \"HyperDual vector index\")?; {name}[__i] }}"
                    );
                }
                let tv = self.emit_hyperdual_expr(target, active);
                format!(
                    "{{ let __tv = {tv}; let __i = so_r2_checked_index_1to0({idx}, __tv.len(), \"HyperDual vector index\")?; __tv[__i] }}"
                )
            }
            IrExprKind::IndexVecByIdx1To0 { target, indices } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let is = self.emit_vec_ref(indices);
                let tv = self.emit_hyperdual_expr(target, active);
                format!(
                    "{{ let __tv = {tv}; let __idx = {is}; let mut __out = Vec::with_capacity(__idx.len()); for &__k in __idx {{ let __i = so_r2_checked_index_1to0(__k, __tv.len(), \"HyperDual vector gather\")?; __out.push(__tv[__i]); }} __out }}"
                )
            }
            IrExprKind::IndexVecByMask { target, mask } => {
                let ms = self.emit_vec_ref(mask);
                let tv = self.emit_hyperdual_expr(target, active);
                format!(
                    "{{ let __tv = {tv}; let __m = {ms}; if __tv.len() != __m.len() {{ return Err(so_core::SoError::DimensionMismatch {{ context: \"HyperDual vector mask\".to_owned(), expected: __tv.len(), actual: __m.len() }}); }} let mut __out = Vec::new(); for (&__v, &__b) in __tv.iter().zip(__m.iter()) {{ if __b {{ __out.push(__v); }} }} __out }}"
                )
            }
            IrExprKind::CumSum(arg) => {
                let av = self.emit_hyperdual_expr(arg, active);
                format!(
                    "{{ let __v = {av}; let mut __acc = so_autodiff::HyperDual::constant(0.0_f64); let mut __out = Vec::with_capacity(__v.len()); for &__e in &__v {{ __acc += __e; __out.push(__acc); }} __out }}"
                )
            }
            IrExprKind::Rev(arg) => {
                let av = self.emit_hyperdual_expr(arg, active);
                format!("{{ let mut __v = {av}; __v.reverse(); __v }}")
            }
            IrExprKind::BinaryMath { op, lhs, rhs } => {
                let hd_op = match op {
                    BinaryMathOp::Pmax => {
                        "|__a: so_autodiff::HyperDual, __b: so_autodiff::HyperDual| if __a.val >= __b.val { __a } else { __b }"
                    }
                    BinaryMathOp::Pmin => {
                        "|__a: so_autodiff::HyperDual, __b: so_autodiff::HyperDual| if __a.val <= __b.val { __a } else { __b }"
                    }
                    _ => "|__a: so_autodiff::HyperDual, _b: so_autodiff::HyperDual| __a",
                };
                let l_vec = matches!(lhs.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
                let r_vec = matches!(rhs.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
                let a = self.emit_hyperdual_expr(lhs, active);
                let b = self.emit_hyperdual_expr(rhs, active);
                match (l_vec, r_vec) {
                    (true, true) => {
                        self.helpers.insert(Helper::HyperDualVecBinop);
                        format!(
                            "so_r2_hyperdual_vec_binop(&({a}), &({b}), {hd_op}, \"HyperDual {op:?}\")?"
                        )
                    }
                    (true, false) => format!(
                        "{{ let __a = {a}; let __b = {b}; let __op = {hd_op}; __a.iter().map(|&__d| __op(__d, __b)).collect::<Vec<so_autodiff::HyperDual>>() }}"
                    ),
                    (false, true) => format!(
                        "{{ let __a = {a}; let __b = {b}; let __op = {hd_op}; __b.iter().map(|&__d| __op(__a, __d)).collect::<Vec<so_autodiff::HyperDual>>() }}"
                    ),
                    (false, false) => format!("(({hd_op})({a}, {b}))"),
                }
            }
            IrExprKind::VecConcat(items) => {
                let mut s =
                    String::from("{ let mut __v: Vec<so_autodiff::HyperDual> = Vec::new(); ");
                for it in items {
                    let code = self.emit_hyperdual_expr(it, active);
                    if matches!(it.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool) {
                        let _ = write!(s, "__v.extend({code}); ");
                    } else {
                        let _ = write!(s, "__v.push({code}); ");
                    }
                }
                s.push_str("__v }");
                s
            }
            IrExprKind::Dist {
                family: DistFamily::Normal { mean, sd },
                eval,
                x,
                ..
            } => {
                let xv = self.emit_hyperdual_expr(x, active);
                let mv = self.emit_hyperdual_expr(mean, active);
                let sv = self.emit_hyperdual_expr(sd, active);
                let scalar_eval = |x_s: &str, m_s: &str, s_s: &str| -> String {
                    match eval {
                        DistEvalKind::LogPdf => format!(
                            "{{ let __z = ({x_s} - {m_s}) / {s_s}; -so_autodiff::HyperDual::constant(0.5_f64 * (2.0_f64 * std::f64::consts::PI).ln()) - {s_s}.ln() - __z.square() * 0.5_f64 }}"
                        ),
                        DistEvalKind::Pdf => format!(
                            "{{ let __z = ({x_s} - {m_s}) / {s_s}; (-so_autodiff::HyperDual::constant(0.5_f64 * (2.0_f64 * std::f64::consts::PI).ln()) - {s_s}.ln() - __z.square() * 0.5_f64).exp() }}"
                        ),
                        DistEvalKind::LogCdf => format!("(({x_s} - {m_s}) / {s_s}).log_ndtr()"),
                        DistEvalKind::LogSf => format!("(({x_s} - {m_s}) / {s_s}).log_norm_sf()"),
                        DistEvalKind::Cdf => format!("(({x_s} - {m_s}) / {s_s}).norm_cdf()"),
                        DistEvalKind::Sf => format!("(-(({x_s} - {m_s}) / {s_s})).norm_cdf()"),
                        _ => "so_autodiff::HyperDual::constant(0.0_f64)".to_owned(),
                    }
                };
                if x.ty == IrType::VecF64 || mean.ty == IrType::VecF64 {
                    let x_is_v = x.ty == IrType::VecF64;
                    let m_is_v = mean.ty == IrType::VecF64;
                    let s_is_v = sd.ty == IrType::VecF64;
                    let len_expr = if x_is_v { "__xv.len()" } else { "__mv.len()" };
                    let xi = if x_is_v { "__xv[__i]" } else { "__xv" };
                    let mi = if m_is_v { "__mv[__i]" } else { "__mv" };
                    let si = if s_is_v { "__sv[__i]" } else { "__sv" };
                    let body = scalar_eval(xi, mi, si);
                    format!(
                        "{{ let __xv = {xv}; let __mv = {mv}; let __sv = {sv}; (0..({len_expr})).map(|__i| {body}).collect::<Vec<so_autodiff::HyperDual>>() }}"
                    )
                } else {
                    let body = scalar_eval("__xv", "__mv", "__sv");
                    format!("{{ let __xv = {xv}; let __mv = {mv}; let __sv = {sv}; {body} }}")
                }
            }
            _ => "so_autodiff::HyperDual::constant(0.0_f64)".to_owned(),
        }
    }

    fn emit_hyperdual_binary(
        &mut self,
        op: IrBinOp,
        lhs: &IrExpr,
        rhs: &IrExpr,
        active: &HashSet<String>,
    ) -> String {
        let l_vec = matches!(lhs.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
        let r_vec = matches!(rhs.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
        let l_act = expr_is_active(lhs, active);
        let r_act = expr_is_active(rhs, active);
        let op_fn = hyperdual_binop_closure(op);

        match (l_vec, r_vec) {
            (true, true) => match (l_act, r_act) {
                (true, true) => {
                    self.helpers.insert(Helper::HyperDualVecBinop);
                    let a = self.emit_hyperdual_expr(lhs, active);
                    let b = self.emit_hyperdual_expr(rhs, active);
                    format!(
                        "so_r2_hyperdual_vec_binop(&({a}), &({b}), {op_fn}, \"HyperDual {op:?}\")?"
                    )
                }
                (false, true) => {
                    self.helpers.insert(Helper::HyperDualConstVecBinop);
                    let a = self.emit_f64_vec_slice(lhs);
                    let b = self.emit_hyperdual_expr(rhs, active);
                    format!(
                        "so_r2_hyperdual_const_vec_binop({a}, &({b}), {op_fn}, \"HyperDual {op:?}\")?"
                    )
                }
                (true, false) => {
                    self.helpers.insert(Helper::HyperDualVecConstBinop);
                    let a = self.emit_hyperdual_expr(lhs, active);
                    let b = self.emit_f64_vec_slice(rhs);
                    format!(
                        "so_r2_hyperdual_vec_const_binop(&({a}), {b}, {op_fn}, \"HyperDual {op:?}\")?"
                    )
                }
                (false, false) => self.emit_hyperdual_expr(lhs, active),
            },
            (true, false) => {
                let a = self.emit_hyperdual_expr(lhs, active);
                let b = self.emit_hyperdual_expr(rhs, active);
                format!(
                    "{{ let __a = {a}; let __b = {b}; let __op = {op_fn}; __a.iter().map(|&__d| __op(__d, __b)).collect::<Vec<so_autodiff::HyperDual>>() }}"
                )
            }
            (false, true) => {
                let a = self.emit_hyperdual_expr(lhs, active);
                let b = self.emit_hyperdual_expr(rhs, active);
                format!(
                    "{{ let __a = {a}; let __b = {b}; let __op = {op_fn}; __b.iter().map(|&__d| __op(__a, __d)).collect::<Vec<so_autodiff::HyperDual>>() }}"
                )
            }
            (false, false) => {
                let a = self.emit_hyperdual_expr(lhs, active);
                let b = self.emit_hyperdual_expr(rhs, active);
                format!("(({op_fn})({a}, {b}))")
            }
        }
    }

    fn emit_dual_stmt(&mut self, out: &mut String, stmt: &IrStmt, active: &HashSet<String>) {
        match stmt {
            IrStmt::Let {
                name,
                mutable,
                value,
                ..
            } => {
                let kw = if *mutable { "let mut" } else { "let" };
                if active.contains(name) || expr_is_active(value, active) {
                    let code = self.emit_dual_expr(value, active);
                    let _ = writeln!(out, "{kw} {name} = {code};");
                } else {
                    let code = self.emit_owned(value);
                    let _ = writeln!(out, "{kw} {name} = {code};");
                }
            }
            IrStmt::Assign { name, value } => {
                if active.contains(name) || expr_is_active(value, active) {
                    let code = self.emit_dual_expr(value, active);
                    let _ = writeln!(out, "{name} = {code};");
                } else {
                    let code = self.emit_owned(value);
                    let _ = writeln!(out, "{name} = {code};");
                }
            }
            IrStmt::AssignVecElem1To0 {
                target,
                index,
                value,
            } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let idx_code = self.emit_i64(index);
                let val_code = if active.contains(target) {
                    self.emit_dual_expr(value, active)
                } else {
                    self.emit_owned(value)
                };
                let _ = writeln!(
                    out,
                    "{{ let __idx = so_r2_checked_index_1to0({idx_code}, {target}.len(), \"{target}[]\")?; {target}[__idx] = {val_code}; }}"
                );
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = self.emit_dual_bool(cond, active);
                let _ = writeln!(out, "if {c} {{");
                for st in then_body {
                    self.emit_dual_stmt(out, st, active);
                }
                if else_body.is_empty() {
                    let _ = writeln!(out, "}}");
                } else {
                    let _ = writeln!(out, "}} else {{");
                    for st in else_body {
                        self.emit_dual_stmt(out, st, active);
                    }
                    let _ = writeln!(out, "}}");
                }
            }
            IrStmt::ForRange {
                var,
                start,
                end,
                descending,
                body,
            } => {
                let s = self.emit_i64(start);
                let e = self.emit_i64(end);
                if *descending {
                    let _ = writeln!(out, "for {var} in (({s})..=({e})).rev() {{");
                } else {
                    let _ = writeln!(out, "for {var} in ({s})..=({e}) {{");
                }
                for st in body {
                    self.emit_dual_stmt(out, st, active);
                }
                let _ = writeln!(out, "}}");
            }
            IrStmt::While { cond, body } => {
                let c = self.emit_dual_bool(cond, active);
                let _ = writeln!(out, "while {c} {{");
                for st in body {
                    self.emit_dual_stmt(out, st, active);
                }
                let _ = writeln!(out, "}}");
            }
            IrStmt::Break => {
                let _ = writeln!(out, "break;");
            }
            IrStmt::Continue => {
                let _ = writeln!(out, "continue;");
            }
            _ => {}
        }
    }

    fn emit_dual_bool(&mut self, expr: &IrExpr, active: &HashSet<String>) -> String {
        if !expr_is_active(expr, active) {
            return self.emit_expr(expr);
        }
        match &expr.kind {
            IrExprKind::Not(inner) => format!("!({})", self.emit_dual_bool(inner, active)),
            IrExprKind::Binary {
                op: op @ (IrBinOp::And | IrBinOp::Or),
                lhs,
                rhs,
            } => {
                let sym = binop_symbol(*op);
                let l = self.emit_dual_bool(lhs, active);
                let r = self.emit_dual_bool(rhs, active);
                format!("(({l}) {sym} ({r}))")
            }
            IrExprKind::Binary { op, lhs, rhs } => {
                let sym = binop_symbol(*op);
                let l = format!("({}).val", self.emit_dual_expr(lhs, active));
                let r = format!("({}).val", self.emit_dual_expr(rhs, active));
                format!("(({l}) {sym} ({r}))")
            }
            _ => self.emit_expr(expr),
        }
    }

    fn emit_dual_expr(&mut self, expr: &IrExpr, active: &HashSet<String>) -> String {
        match &expr.kind {
            IrExprKind::ZerosVec(n_expr) => {
                let n = self.emit_usize(n_expr, "numeric");
                return format!("vec![so_autodiff::Dual::constant(0.0_f64); {n}]");
            }
            IrExprKind::Rep { value, times } => {
                let n = self.emit_usize(times, "rep");
                let v = self.emit_dual_expr(value, active);
                return format!("{{ let __v = {v}; vec![__v; {n}] }}");
            }
            _ => {}
        }

        if !expr_is_active(expr, active) {
            if matches!(expr.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool) {
                let s = self.emit_f64_vec_slice(expr);
                return format!(
                    "{s}.iter().copied().map(so_autodiff::Dual::constant).collect::<Vec<so_autodiff::Dual>>()"
                );
            }
            let c = strip_outer_parens(&self.emit_f64(expr));
            return format!("so_autodiff::Dual::constant({c})");
        }

        match &expr.kind {
            IrExprKind::Var(name) => {
                if expr.ty == IrType::VecF64 {
                    format!("{name}.to_vec()")
                } else {
                    name.clone()
                }
            }
            IrExprKind::Neg(inner) => {
                let a = self.emit_dual_expr(inner, active);
                if inner.ty == IrType::VecF64 {
                    format!("({a}).iter().map(|&__d| -__d).collect::<Vec<so_autodiff::Dual>>()")
                } else {
                    format!("(-({a}))")
                }
            }
            IrExprKind::CastF64(inner) | IrExprKind::AsVecF64(inner) => {
                self.emit_dual_expr(inner, active)
            }
            IrExprKind::LinAlg(la) => match la {
                LinAlgOp::MatVecMul(m, v) => {
                    self.helpers.insert(Helper::DualMatVecMul);
                    let mr = self.emit_mat_ref(m);
                    let va = self.emit_dual_expr(v, active);
                    format!("so_r2_dual_mat_vec_mul({mr}, &({va}))?")
                }
                LinAlgOp::CrossprodMatVec(m, v) => {
                    self.helpers.insert(Helper::DualCrossprodMatVec);
                    let mr = self.emit_mat_ref(m);
                    let va = self.emit_dual_expr(v, active);
                    format!("so_r2_dual_crossprod_mat_vec({mr}, &({va}))?")
                }
                LinAlgOp::Dot(a, b) => {
                    let av = self.emit_dual_expr(a, active);
                    let bv = self.emit_dual_expr(b, active);
                    format!(
                        "{{ let __a = {av}; let __b = {bv}; __a.iter().zip(__b.iter()).fold(so_autodiff::Dual::constant(0.0_f64), |__acc, (&__x, &__y)| __acc + __x * __y) }}"
                    )
                }
                _ => "so_autodiff::Dual::constant(0.0_f64)".to_owned(),
            },
            IrExprKind::UnaryMath { op, arg } => {
                let a = self.emit_dual_expr(arg, active);
                let step = dual_unary_op(*op, "__d");
                if arg.ty == IrType::VecF64 {
                    format!("({a}).iter().map(|&__d| {step}).collect::<Vec<so_autodiff::Dual>>()")
                } else {
                    format!("{{ let __d = {a}; {step} }}")
                }
            }
            IrExprKind::Binary { op, lhs, rhs } => self.emit_dual_binary(*op, lhs, rhs, active),
            IrExprKind::Reduce { op, arg } => {
                let v = self.emit_dual_expr(arg, active);
                match op {
                    ReduceOp::Sum => format!(
                        "({v}).into_iter().fold(so_autodiff::Dual::constant(0.0_f64), |__a, __b| __a + __b)"
                    ),
                    ReduceOp::Mean => format!(
                        "{{ let __v = {v}; let __n = __v.len().max(1) as f64; __v.into_iter().fold(so_autodiff::Dual::constant(0.0_f64), |__a, __b| __a + __b) / __n }}"
                    ),
                    ReduceOp::LogSumExp => format!(
                        "{{ let __v = {v}; let __m = __v.iter().map(|__d| __d.val).fold(f64::NEG_INFINITY, f64::max); let __s = __v.iter().fold(so_autodiff::Dual::constant(0.0_f64), |__acc, &__d| __acc + (__d - __m).exp()); __s.ln() + __m }}"
                    ),
                    _ => format!(
                        "({v}).into_iter().fold(so_autodiff::Dual::constant(0.0_f64), |__a, __b| __a + __b)"
                    ),
                }
            }
            IrExprKind::IfExpr {
                cond,
                then_expr,
                else_expr,
            } => {
                let c = self.emit_dual_bool(cond, active);
                let t = self.emit_dual_expr(then_expr, active);
                let e = self.emit_dual_expr(else_expr, active);
                format!("(if {c} {{ {t} }} else {{ {e} }})")
            }
            IrExprKind::IfElse { cond, yes, no } => {
                let yv = self.emit_dual_expr(yes, active);
                let nv = self.emit_dual_expr(no, active);
                if cond.ty == IrType::ScalarBool {
                    let c = self.emit_dual_bool(cond, active);
                    return format!("(if {c} {{ {yv} }} else {{ {nv} }})");
                }
                let cond_vec = if let IrExprKind::Binary { op, lhs, rhs } = &cond.kind {
                    let sym = binop_symbol(*op);
                    let l_is_v = lhs.ty == IrType::VecF64;
                    let r_is_v = rhs.ty == IrType::VecF64;
                    let lv = self.emit_dual_expr(lhs, active);
                    let rv = self.emit_dual_expr(rhs, active);
                    match (l_is_v, r_is_v) {
                        (true, true) => format!(
                            "{{ let __l = {lv}; let __r = {rv}; __l.iter().zip(__r.iter()).map(|(__a, __b)| __a.val {sym} __b.val).collect::<Vec<bool>>() }}"
                        ),
                        (true, false) => format!(
                            "{{ let __l = {lv}; let __r = ({rv}).val; __l.iter().map(|__a| __a.val {sym} __r).collect::<Vec<bool>>() }}"
                        ),
                        (false, true) => format!(
                            "{{ let __l = ({lv}).val; let __r = {rv}; __r.iter().map(|__b| __l {sym} __b.val).collect::<Vec<bool>>() }}"
                        ),
                        (false, false) => format!("vec![({lv}).val {sym} ({rv}).val]"),
                    }
                } else {
                    self.emit_expr(cond)
                };
                let y_elem = if yes.ty == IrType::VecF64 {
                    "__y[__i]"
                } else {
                    "__y"
                };
                let n_elem = if no.ty == IrType::VecF64 {
                    "__n[__i]"
                } else {
                    "__n"
                };
                format!(
                    "{{ let __c = {cond_vec}; let __y = {yv}; let __n = {nv}; (0..__c.len()).map(|__i| if __c[__i] {{ {y_elem} }} else {{ {n_elem} }}).collect::<Vec<so_autodiff::Dual>>() }}"
                )
            }
            IrExprKind::IndexVec1To0 { target, index } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let idx = self.emit_i64(index);
                if let IrExprKind::Var(name) = &target.kind
                    && active.contains(name)
                {
                    return format!(
                        "{{ let __i = so_r2_checked_index_1to0({idx}, {name}.len(), \"Dual vector index\")?; {name}[__i] }}"
                    );
                }
                let tv = self.emit_dual_expr(target, active);
                format!(
                    "{{ let __tv = {tv}; let __i = so_r2_checked_index_1to0({idx}, __tv.len(), \"Dual vector index\")?; __tv[__i] }}"
                )
            }
            IrExprKind::IndexVecByIdx1To0 { target, indices } => {
                self.helpers.insert(Helper::CheckedIndex1To0);
                let is = self.emit_vec_ref(indices);
                if let IrExprKind::Var(name) = &target.kind
                    && active.contains(name)
                {
                    return format!(
                        "{{ let __idx = {is}; let mut __out = Vec::with_capacity(__idx.len()); for &__k in __idx {{ let __i = so_r2_checked_index_1to0(__k, {name}.len(), \"Dual vector gather\")?; __out.push({name}[__i]); }} __out }}"
                    );
                }
                let tv = self.emit_dual_expr(target, active);
                format!(
                    "{{ let __tv = {tv}; let __idx = {is}; let mut __out = Vec::with_capacity(__idx.len()); for &__k in __idx {{ let __i = so_r2_checked_index_1to0(__k, __tv.len(), \"Dual vector gather\")?; __out.push(__tv[__i]); }} __out }}"
                )
            }
            IrExprKind::IndexVecByMask { target, mask } => {
                let ms = self.emit_vec_ref(mask);
                let tv = self.emit_dual_expr(target, active);
                format!(
                    "{{ let __tv = {tv}; let __m = {ms}; if __tv.len() != __m.len() {{ return Err(so_core::SoError::DimensionMismatch {{ context: \"Dual vector mask\".to_owned(), expected: __tv.len(), actual: __m.len() }}); }} let mut __out = Vec::new(); for (&__v, &__b) in __tv.iter().zip(__m.iter()) {{ if __b {{ __out.push(__v); }} }} __out }}"
                )
            }
            IrExprKind::CumSum(arg) => {
                let av = self.emit_dual_expr(arg, active);
                format!(
                    "{{ let __v = {av}; let mut __acc = so_autodiff::Dual::constant(0.0_f64); let mut __out = Vec::with_capacity(__v.len()); for &__e in &__v {{ __acc += __e; __out.push(__acc); }} __out }}"
                )
            }
            IrExprKind::Rev(arg) => {
                let av = self.emit_dual_expr(arg, active);
                format!("{{ let mut __v = {av}; __v.reverse(); __v }}")
            }
            IrExprKind::BinaryMath { op, lhs, rhs } => {
                let dual_op = match op {
                    BinaryMathOp::Pmax => {
                        "|__a: so_autodiff::Dual, __b: so_autodiff::Dual| if __a.val >= __b.val { __a } else { __b }"
                    }
                    BinaryMathOp::Pmin => {
                        "|__a: so_autodiff::Dual, __b: so_autodiff::Dual| if __a.val <= __b.val { __a } else { __b }"
                    }
                    _ => "|__a: so_autodiff::Dual, _b: so_autodiff::Dual| __a",
                };
                let l_vec = matches!(lhs.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
                let r_vec = matches!(rhs.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
                let a = self.emit_dual_expr(lhs, active);
                let b = self.emit_dual_expr(rhs, active);
                match (l_vec, r_vec) {
                    (true, true) => {
                        self.helpers.insert(Helper::DualVecBinop);
                        format!("so_r2_dual_vec_binop(&({a}), &({b}), {dual_op}, \"Dual {op:?}\")?")
                    }
                    (true, false) => format!(
                        "{{ let __a = {a}; let __b = {b}; let __op = {dual_op}; __a.iter().map(|&__d| __op(__d, __b)).collect::<Vec<so_autodiff::Dual>>() }}"
                    ),
                    (false, true) => format!(
                        "{{ let __a = {a}; let __b = {b}; let __op = {dual_op}; __b.iter().map(|&__d| __op(__a, __d)).collect::<Vec<so_autodiff::Dual>>() }}"
                    ),
                    (false, false) => format!("(({dual_op})({a}, {b}))"),
                }
            }
            IrExprKind::VecConcat(items) => {
                let mut s = String::from("{ let mut __v: Vec<so_autodiff::Dual> = Vec::new(); ");
                for it in items {
                    let code = self.emit_dual_expr(it, active);
                    if matches!(it.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool) {
                        let _ = write!(s, "__v.extend({code}); ");
                    } else {
                        let _ = write!(s, "__v.push({code}); ");
                    }
                }
                s.push_str("__v }");
                s
            }
            IrExprKind::Dist {
                family: DistFamily::Normal { mean, sd },
                eval,
                x,
                ..
            } => {
                let xv = self.emit_dual_expr(x, active);
                let mv = self.emit_dual_expr(mean, active);
                let sv = self.emit_dual_expr(sd, active);
                let scalar_eval = |x_s: &str, m_s: &str, s_s: &str| -> String {
                    match eval {
                        DistEvalKind::LogPdf => format!(
                            "{{ let __z = ({x_s} - {m_s}) / {s_s}; -so_autodiff::Dual::constant(0.5_f64 * (2.0_f64 * std::f64::consts::PI).ln()) - {s_s}.ln() - __z.square() * 0.5_f64 }}"
                        ),
                        DistEvalKind::Pdf => format!(
                            "{{ let __z = ({x_s} - {m_s}) / {s_s}; (-so_autodiff::Dual::constant(0.5_f64 * (2.0_f64 * std::f64::consts::PI).ln()) - {s_s}.ln() - __z.square() * 0.5_f64).exp() }}"
                        ),
                        DistEvalKind::LogCdf => format!("(({x_s} - {m_s}) / {s_s}).log_ndtr()"),
                        DistEvalKind::LogSf => format!("(({x_s} - {m_s}) / {s_s}).log_norm_sf()"),
                        DistEvalKind::Cdf => format!("(({x_s} - {m_s}) / {s_s}).norm_cdf()"),
                        DistEvalKind::Sf => format!("(-(({x_s} - {m_s}) / {s_s})).norm_cdf()"),
                        _ => "so_autodiff::Dual::constant(0.0_f64)".to_owned(),
                    }
                };
                if x.ty == IrType::VecF64 || mean.ty == IrType::VecF64 {
                    let x_is_v = x.ty == IrType::VecF64;
                    let m_is_v = mean.ty == IrType::VecF64;
                    let s_is_v = sd.ty == IrType::VecF64;
                    let len_expr = if x_is_v { "__xv.len()" } else { "__mv.len()" };
                    let xi = if x_is_v { "__xv[__i]" } else { "__xv" };
                    let mi = if m_is_v { "__mv[__i]" } else { "__mv" };
                    let si = if s_is_v { "__sv[__i]" } else { "__sv" };
                    let body = scalar_eval(xi, mi, si);
                    format!(
                        "{{ let __xv = {xv}; let __mv = {mv}; let __sv = {sv}; (0..({len_expr})).map(|__i| {body}).collect::<Vec<so_autodiff::Dual>>() }}"
                    )
                } else {
                    let body = scalar_eval("__xv", "__mv", "__sv");
                    format!("{{ let __xv = {xv}; let __mv = {mv}; let __sv = {sv}; {body} }}")
                }
            }
            _ => "so_autodiff::Dual::constant(0.0_f64)".to_owned(),
        }
    }

    fn emit_dual_binary(
        &mut self,
        op: IrBinOp,
        lhs: &IrExpr,
        rhs: &IrExpr,
        active: &HashSet<String>,
    ) -> String {
        let l_vec = matches!(lhs.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
        let r_vec = matches!(rhs.ty, IrType::VecF64 | IrType::VecI64 | IrType::VecBool);
        let l_act = expr_is_active(lhs, active);
        let r_act = expr_is_active(rhs, active);
        let op_fn = dual_binop_closure(op);

        match (l_vec, r_vec) {
            (true, true) => match (l_act, r_act) {
                (true, true) => {
                    self.helpers.insert(Helper::DualVecBinop);
                    let a = self.emit_dual_expr(lhs, active);
                    let b = self.emit_dual_expr(rhs, active);
                    format!("so_r2_dual_vec_binop(&({a}), &({b}), {op_fn}, \"Dual {op:?}\")?")
                }
                (false, true) => {
                    self.helpers.insert(Helper::DualConstVecBinop);
                    let a = self.emit_f64_vec_slice(lhs);
                    let b = self.emit_dual_expr(rhs, active);
                    format!("so_r2_dual_const_vec_binop({a}, &({b}), {op_fn}, \"Dual {op:?}\")?")
                }
                (true, false) => {
                    self.helpers.insert(Helper::DualVecConstBinop);
                    let a = self.emit_dual_expr(lhs, active);
                    let b = self.emit_f64_vec_slice(rhs);
                    format!("so_r2_dual_vec_const_binop(&({a}), {b}, {op_fn}, \"Dual {op:?}\")?")
                }
                (false, false) => self.emit_dual_expr(lhs, active),
            },
            (true, false) => {
                let a = self.emit_dual_expr(lhs, active);
                let b = self.emit_dual_expr(rhs, active);
                format!(
                    "{{ let __a = {a}; let __b = {b}; let __op = {op_fn}; __a.iter().map(|&__d| __op(__d, __b)).collect::<Vec<so_autodiff::Dual>>() }}"
                )
            }
            (false, true) => {
                let a = self.emit_dual_expr(lhs, active);
                let b = self.emit_dual_expr(rhs, active);
                format!(
                    "{{ let __a = {a}; let __b = {b}; let __op = {op_fn}; __b.iter().map(|&__d| __op(__a, __d)).collect::<Vec<so_autodiff::Dual>>() }}"
                )
            }
            (false, false) => {
                let a = self.emit_dual_expr(lhs, active);
                let b = self.emit_dual_expr(rhs, active);
                format!("(({op_fn})({a}, {b}))")
            }
        }
    }

    fn emit_scalar_objective_struct(&mut self, closure: &IrClosure, sign: f64) -> (String, String) {
        let sign_lit = format_f64_lit(sign);
        let par_name = &closure.param_name;

        let mut cap_fields = String::new();
        let mut cap_inits = String::new();
        let mut cap_bindings = String::new();
        let mut saved_ref_params: Vec<(String, Option<IrType>)> = Vec::new();
        for (cname, cty) in &closure.captures {
            let fty = match cty {
                IrType::MatF64 => "so_linalg::MatRef<'__a, f64>".to_owned(),
                IrType::VecF64 => "&'__a [f64]".to_owned(),
                IrType::VecI64 => "&'__a [i64]".to_owned(),
                IrType::VecBool => "&'__a [bool]".to_owned(),
                other => rust_owned_type(other),
            };
            let _ = writeln!(cap_fields, "            {cname}: {fty},");
            let init_val = match cty {
                IrType::MatF64 => {
                    if self.ref_params.get(cname) == Some(&IrType::MatF64) {
                        cname.clone()
                    } else {
                        format!("{cname}.as_ref()")
                    }
                }
                IrType::VecF64 | IrType::VecI64 | IrType::VecBool => {
                    if self.ref_params.contains_key(cname) {
                        cname.clone()
                    } else {
                        format!("{cname}.as_slice()")
                    }
                }
                _ => cname.clone(),
            };
            let _ = writeln!(cap_inits, "            {cname}: {init_val},");
            let _ = writeln!(cap_bindings, "                let {cname} = self.{cname};");
            if matches!(
                cty,
                IrType::MatF64 | IrType::VecF64 | IrType::VecI64 | IrType::VecBool
            ) {
                let prev = self.ref_params.insert(cname.clone(), cty.clone());
                saved_ref_params.push((cname.clone(), prev));
            }
        }

        let mut body = String::new();
        let prev_ref = self
            .ref_params
            .insert(closure.param_name.clone(), IrType::VecF64);
        for st in &closure.body {
            self.emit_stmt(&mut body, st, 4);
        }
        let ret_val = self.emit_f64(&closure.return_expr);
        if let Some(old) = prev_ref {
            self.ref_params.insert(closure.param_name.clone(), old);
        } else {
            self.ref_params.remove(&closure.param_name);
        }
        for (cname, prev) in saved_ref_params {
            if let Some(old) = prev {
                self.ref_params.insert(cname, old);
            } else {
                self.ref_params.remove(&cname);
            }
        }
        let needs_lt = closure.captures.iter().any(|(_, ty)| {
            matches!(
                ty,
                IrType::MatF64 | IrType::VecF64 | IrType::VecI64 | IrType::VecBool
            )
        });
        let lt = if needs_lt { "<'__a>" } else { "" };

        let def = format!(
            "struct __SoR2ScalarObj{lt} {{
{cap_fields}            sign: f64,
        }}
        impl{lt} so_optim::ScalarObjective for __SoR2ScalarObj{lt} {{
            fn value(&self, {par_name}: &[f64]) -> so_core::SoResult<f64> {{
{cap_bindings}{body}                Ok(self.sign * ({ret_val}))
            }}
        }}"
        );
        let init = format!(
            "__SoR2ScalarObj {{
{cap_inits}            sign: {sign_lit},
        }}"
        );
        (def, init)
    }

    fn emit_optim_user_grad(
        &mut self,
        opt: &OptimOp,
        par_init_code: &str,
        sign: f64,
        bounds_code: &str,
        cfg_code: &str,
    ) -> String {
        let (scalar_def, scalar_init) = self.emit_scalar_objective_struct(&opt.objective, sign);
        let mut grad_body = String::new();
        let mut grad_ret = "vec![0.0_f64; __x.len()]".to_owned();
        let mut grad_par = "__x".to_owned();
        if let Some(gr) = &opt.grad_fn {
            grad_par = gr.param_name.clone();
            let mut saved_caps: Vec<(String, Option<IrType>)> = Vec::new();
            for (cname, cty) in &opt.objective.captures {
                if matches!(
                    cty,
                    IrType::MatF64 | IrType::VecF64 | IrType::VecI64 | IrType::VecBool
                ) {
                    let prev_c = self.ref_params.insert(cname.clone(), cty.clone());
                    saved_caps.push((cname.clone(), prev_c));
                }
            }
            let prev = self
                .ref_params
                .insert(gr.param_name.clone(), IrType::VecF64);
            for st in &gr.body {
                self.emit_stmt(&mut grad_body, st, 4);
            }
            grad_ret = self.emit_owned(&gr.return_expr);
            if let Some(old) = prev {
                self.ref_params.insert(gr.param_name.clone(), old);
            } else {
                self.ref_params.remove(&gr.param_name);
            }
            for (cname, prev_c) in saved_caps {
                if let Some(old) = prev_c {
                    self.ref_params.insert(cname, old);
                } else {
                    self.ref_params.remove(&cname);
                }
            }
        }
        let mut cap_bindings = String::new();
        for (cname, _) in &opt.objective.captures {
            let _ = writeln!(cap_bindings, "                let {cname} = self.{cname};");
        }
        let needs_lt = opt.objective.captures.iter().any(|(_, ty)| {
            matches!(
                ty,
                IrType::MatF64 | IrType::VecF64 | IrType::VecI64 | IrType::VecBool
            )
        });
        let lt = if needs_lt { "<'__a>" } else { "" };

        format!(
            "{{
        let __par_init: &[f64] = {par_init_code};
        {scalar_def}
        impl{lt} so_optim::DiffObjective for __SoR2ScalarObj{lt} {{
            fn value_and_grad(&self, {grad_par}: &[f64], __grad: &mut [f64]) -> so_core::SoResult<f64> {{
                let __val = so_optim::ScalarObjective::value(self, {grad_par})?;
{cap_bindings}{grad_body}                let __g_vec: Vec<f64> = {grad_ret};
                for (__dst, &__src) in __grad.iter_mut().zip(__g_vec.iter()) {{
                    *__dst = self.sign * __src;
                }}
                Ok(__val)
            }}
        }}
        let __obj = {scalar_init};
        let __bounds = {bounds_code};
        let __cfg = {cfg_code};
        let __opt_res = so_optim::minimize_lbfgs_b(&__obj, __par_init, &__bounds, &__cfg)?;
        SoR2OptimOutput {{
            par: __opt_res.x,
            value: {},
            convergence: if __opt_res.converged {{ 0_i64 }} else {{ 1_i64 }},
            hessian: None,
        }}
    }}",
            if sign < 0.0 {
                "-__opt_res.value"
            } else {
                "__opt_res.value"
            }
        )
    }

    fn emit_optim_finite_diff(
        &mut self,
        opt: &OptimOp,
        par_init_code: &str,
        sign: f64,
        bounds_code: &str,
        cfg_code: &str,
    ) -> String {
        let (scalar_def, scalar_init) = self.emit_scalar_objective_struct(&opt.objective, sign);
        format!(
            "{{
        let __par_init: &[f64] = {par_init_code};
        {scalar_def}
        let __scalar = {scalar_init};
        let __fd = so_optim::FiniteDiffObjective::new(&__scalar);
        let __bounds = {bounds_code};
        let __cfg = {cfg_code};
        let __opt_res = so_optim::minimize_lbfgs_b(&__fd, __par_init, &__bounds, &__cfg)?;
        SoR2OptimOutput {{
            par: __opt_res.x,
            value: {},
            convergence: if __opt_res.converged {{ 0_i64 }} else {{ 1_i64 }},
            hessian: None,
        }}
    }}",
            if sign < 0.0 {
                "-__opt_res.value"
            } else {
                "__opt_res.value"
            }
        )
    }

    fn emit_optim_nelder_mead(&mut self, opt: &OptimOp, par_init_code: &str, sign: f64) -> String {
        let (scalar_def, scalar_init) = self.emit_scalar_objective_struct(&opt.objective, sign);
        format!(
            "{{
        let __par_init: &[f64] = {par_init_code};
        {scalar_def}
        let __scalar = {scalar_init};
        let __opt_res = so_optim::nelder_mead(&__scalar, __par_init, &so_optim::NelderMeadConfig::default())?;
        SoR2OptimOutput {{
            par: __opt_res.x,
            value: {},
            convergence: if __opt_res.converged {{ 0_i64 }} else {{ 1_i64 }},
            hessian: None,
        }}
    }}",
            if sign < 0.0 {
                "-__opt_res.value"
            } else {
                "__opt_res.value"
            }
        )
    }

    fn emit_integrate(
        &mut self,
        func: &IrClosure,
        lower: &IrExpr,
        upper: &IrExpr,
        abs_tol: Option<&IrExpr>,
        rel_tol: Option<&IrExpr>,
        subdivisions: Option<&IrExpr>,
    ) -> String {
        let mut body = String::new();
        for st in &func.body {
            self.emit_stmt(&mut body, st, 2);
        }
        let ret = self.emit_f64(&func.return_expr);
        let lo = self.emit_f64(lower);
        let hi = self.emit_f64(upper);
        let atol = abs_tol.map_or_else(
            || "1.4901161193847656e-8_f64".to_owned(),
            |e| self.emit_f64(e),
        );
        let rtol = rel_tol.map_or_else(
            || "1.4901161193847656e-8_f64".to_owned(),
            |e| self.emit_f64(e),
        );
        let subdiv = subdivisions.map_or_else(
            || "100_usize".to_owned(),
            |e| self.emit_usize(e, "integrate subdivisions"),
        );
        format!(
            "so_special::quad_adaptive(|{}: f64| -> f64 {{ {body} {ret} }}, {lo}, {hi}, {atol}, {rtol}, {subdiv})",
            func.param_name
        )
    }

    fn emit_apply(
        &mut self,
        mat: &IrExpr,
        margin: i64,
        func: &IrClosure,
        out_ty: &IrType,
    ) -> String {
        let uses_rng = stmts_use_rng(&func.body) || expr_uses_rng(&func.return_expr);
        let can_par = self.parallel && closure_is_parallel_safe(func);

        let prev_rng = self.rng_var.clone();
        if can_par && uses_rng {
            self.rng_var = "__stream_rng".to_owned();
        }
        let mut body = String::new();
        for st in &func.body {
            self.emit_stmt(&mut body, st, 2);
        }
        let ret = match out_ty {
            IrType::MatF64 => self.emit_owned(&func.return_expr),
            IrType::VecBool => self.emit_expr(&func.return_expr),
            _ => self.emit_f64(&func.return_expr),
        };
        self.rng_var = prev_rng;

        let slice_extract = if margin == 1 {
            format!(
                "let {}: Vec<f64> = (0..__m.ncols()).map(|__j| __m[(__idx, __j)]).collect();",
                func.param_name
            )
        } else {
            format!(
                "let {}: Vec<f64> = (0..__m.nrows()).map(|__i| __m[(__i, __idx)]).collect();",
                func.param_name
            )
        };
        let count_expr = if margin == 1 {
            "__m.nrows()"
        } else {
            "__m.ncols()"
        };
        let item_ty = match out_ty {
            IrType::MatF64 => "Vec<f64>",
            IrType::VecBool => "bool",
            _ => "f64",
        };

        let items_code = if can_par && uses_rng {
            format!(
                "{{ use rayon::prelude::*; let __streams = rng.split_streams(__count); __streams.into_par_iter().enumerate().map(|(__idx, mut __stream_rng)| -> so_core::SoResult<{item_ty}> {{ {slice_extract} {body} Ok({ret}) }}).collect::<so_core::SoResult<Vec<{item_ty}>>>()? }}"
            )
        } else if can_par {
            format!(
                "{{ use rayon::prelude::*; (0..__count).into_par_iter().map(|__idx| -> so_core::SoResult<{item_ty}> {{ {slice_extract} {body} Ok({ret}) }}).collect::<so_core::SoResult<Vec<{item_ty}>>>()? }}"
            )
        } else {
            format!(
                "(0..__count).map(|__idx| -> so_core::SoResult<{item_ty}> {{ {slice_extract} {body} Ok({ret}) }}).collect::<so_core::SoResult<Vec<{item_ty}>>>()?"
            )
        };

        let mat_binding = if let IrExprKind::Var(name) = &mat.kind
            && self.ref_params.get(name) == Some(&IrType::MatF64)
        {
            format!("let __m = {name};")
        } else {
            let owned = self.emit_owned(mat);
            format!("let __m_owner = {owned}; let __m = __m_owner.as_ref();")
        };

        if *out_ty == IrType::MatF64 {
            format!(
                "{{ {mat_binding} let __count = {count_expr}; let __cols: Vec<Vec<f64>> = {items_code}; let __nr = __cols.first().map_or(0, Vec::len); so_linalg::Mat::from_fn(__nr, __cols.len(), |__i, __j| __cols[__j][__i]) }}"
            )
        } else {
            format!("{{ {mat_binding} let __count = {count_expr}; {items_code} }}")
        }
    }

    fn emit_sapply(&mut self, iter: &IrExpr, func: &IrClosure, out_ty: &IrType) -> String {
        let iter_binding = if let IrExprKind::Var(name) = &iter.kind
            && self.ref_params.contains_key(name)
        {
            format!("let __xs = {name};")
        } else {
            let owned = self.emit_owned(iter);
            format!("let __xs_owner = {owned}; let __xs = __xs_owner.as_slice();")
        };
        let uses_rng = stmts_use_rng(&func.body) || expr_uses_rng(&func.return_expr);
        let can_par = self.parallel && closure_is_parallel_safe(func);

        let prev_rng = self.rng_var.clone();
        if can_par && uses_rng {
            self.rng_var = "__stream_rng".to_owned();
        }
        let mut body = String::new();
        for st in &func.body {
            self.emit_stmt(&mut body, st, 2);
        }
        let ret = match out_ty {
            IrType::MatF64 => self.emit_owned(&func.return_expr),
            IrType::VecBool => self.emit_expr(&func.return_expr),
            _ => self.emit_f64(&func.return_expr),
        };
        self.rng_var = prev_rng;

        let item_ty = match out_ty {
            IrType::MatF64 => "Vec<f64>",
            IrType::VecBool => "bool",
            _ => "f64",
        };
        let p = &func.param_name;

        let items_code = if can_par && uses_rng {
            format!(
                "{{ use rayon::prelude::*; let __streams = rng.split_streams(__xs.len()); __streams.into_par_iter().enumerate().map(|(__idx, mut __stream_rng)| -> so_core::SoResult<{item_ty}> {{ let {p} = __xs[__idx]; {body} Ok({ret}) }}).collect::<so_core::SoResult<Vec<{item_ty}>>>()? }}"
            )
        } else if can_par {
            format!(
                "{{ use rayon::prelude::*; __xs.par_iter().map(|&{p}| -> so_core::SoResult<{item_ty}> {{ {body} Ok({ret}) }}).collect::<so_core::SoResult<Vec<{item_ty}>>>()? }}"
            )
        } else {
            format!(
                "__xs.iter().map(|&{p}| -> so_core::SoResult<{item_ty}> {{ {body} Ok({ret}) }}).collect::<so_core::SoResult<Vec<{item_ty}>>>()?"
            )
        };

        if *out_ty == IrType::MatF64 {
            format!(
                "{{ {iter_binding} let __cols: Vec<Vec<f64>> = {items_code}; let __nr = __cols.first().map_or(0, Vec::len); so_linalg::Mat::from_fn(__nr, __cols.len(), |__i, __j| __cols[__j][__i]) }}"
            )
        } else {
            format!("{{ {iter_binding} {items_code} }}")
        }
    }

    fn emit_uniroot(
        &mut self,
        func: &IrClosure,
        lower: &IrExpr,
        upper: &IrExpr,
        tol: Option<&IrExpr>,
    ) -> String {
        let mut body = String::new();
        for st in &func.body {
            self.emit_stmt(&mut body, st, 2);
        }
        let ret = self.emit_f64(&func.return_expr);
        let lo = self.emit_f64(lower);
        let hi = self.emit_f64(upper);
        let tol_code = match tol {
            Some(t) => self.emit_f64(t),
            None => "1e-10_f64".to_owned(),
        };
        let p = &func.param_name;
        format!(
            "{{ let __f = |{p}: f64| -> so_core::SoResult<f64> {{ {body} Ok({ret}) }}; let __root = so_optim::brent_root_try(&__f, {lo}, {hi}, {tol_code}, 200)?; let __f_root = __f(__root)?; (__root, __f_root) }}"
        )
    }

    fn emit_optimize_1d(
        &mut self,
        func: &IrClosure,
        lower: &IrExpr,
        upper: &IrExpr,
        maximum: bool,
        tol: Option<&IrExpr>,
    ) -> String {
        let mut body = String::new();
        for st in &func.body {
            self.emit_stmt(&mut body, st, 2);
        }
        let ret = self.emit_f64(&func.return_expr);
        let lo = self.emit_f64(lower);
        let hi = self.emit_f64(upper);
        let tol_code = match tol {
            Some(t) => self.emit_f64(t),
            None => "1e-10_f64".to_owned(),
        };
        let sign = if maximum { "-1.0_f64" } else { "1.0_f64" };
        let p = &func.param_name;
        format!(
            "{{ let __f = |{p}: f64| -> so_core::SoResult<f64> {{ {body} Ok(({sign}) * ({ret})) }}; let (__x_opt, __f_opt) = so_optim::brent_min_try(__f, {lo}, {hi}, {tol_code}, 200)?; (__x_opt, ({sign}) * __f_opt) }}"
        )
    }
}

fn emit_param_validation(out: &mut String, p: &IrParam) {
    match p.ty {
        IrType::VecF64 => {
            let _ = writeln!(
                out,
                "    so_core::validate_finite_slice(\"{}\", {})?;",
                p.rust_name, p.rust_name
            );
        }
        IrType::MatF64 => {
            let _ = writeln!(
                out,
                "    so_linalg::validate_finite_mat(\"{}\", {})?;",
                p.rust_name, p.rust_name
            );
        }
        IrType::ScalarF64 => {
            let _ = writeln!(out, "    if !{}.is_finite() {{", p.rust_name);
            let _ = writeln!(
                out,
                "        return Err(so_core::SoError::NonFiniteInput {{ name: \"{}\".to_owned(), index: 0 }});",
                p.rust_name
            );
            let _ = writeln!(out, "    }}");
        }
        _ => {}
    }
}

fn binop_symbol(op: IrBinOp) -> &'static str {
    match op {
        IrBinOp::Add => "+",
        IrBinOp::Sub => "-",
        IrBinOp::Mul => "*",
        IrBinOp::Div => "/",
        IrBinOp::Eq => "==",
        IrBinOp::Ne => "!=",
        IrBinOp::Lt => "<",
        IrBinOp::Le => "<=",
        IrBinOp::Gt => ">",
        IrBinOp::Ge => ">=",
        IrBinOp::And => "&&",
        IrBinOp::Or => "||",
        IrBinOp::Pow | IrBinOp::Mod => "+",
    }
}

fn scalar_binop_closure(op: IrBinOp) -> &'static str {
    match op {
        IrBinOp::Add => "|__a: f64, __b: f64| __a + __b",
        IrBinOp::Sub => "|__a: f64, __b: f64| __a - __b",
        IrBinOp::Mul => "|__a: f64, __b: f64| __a * __b",
        IrBinOp::Div => "|__a: f64, __b: f64| __a / __b",
        IrBinOp::Pow => "|__a: f64, __b: f64| __a.powf(__b)",
        IrBinOp::Mod => "|__a: f64, __b: f64| __a.rem_euclid(__b)",
        _ => "|__a: f64, __b: f64| __a + __b",
    }
}

fn cmp_binop_closure(op: IrBinOp) -> &'static str {
    match op {
        IrBinOp::Eq => "|__a: f64, __b: f64| __a == __b",
        IrBinOp::Ne => "|__a: f64, __b: f64| __a != __b",
        IrBinOp::Lt => "|__a: f64, __b: f64| __a < __b",
        IrBinOp::Le => "|__a: f64, __b: f64| __a <= __b",
        IrBinOp::Gt => "|__a: f64, __b: f64| __a > __b",
        IrBinOp::Ge => "|__a: f64, __b: f64| __a >= __b",
        _ => "|__a: f64, __b: f64| __a == __b",
    }
}

fn unary_math_scalar_expr(op: UnaryMathOp, x: &str) -> String {
    let recv = wrap_if_compound(x);
    let arg = strip_outer_parens(x);
    match op {
        UnaryMathOp::Abs => format!("{recv}.abs()"),
        UnaryMathOp::Sqrt => format!("{recv}.sqrt()"),
        UnaryMathOp::Exp => format!("{recv}.exp()"),
        UnaryMathOp::Ln => format!("{recv}.ln()"),
        UnaryMathOp::Ln1p => format!("{recv}.ln_1p()"),
        UnaryMathOp::Expm1 => format!("{recv}.exp_m1()"),
        UnaryMathOp::Sin => format!("{recv}.sin()"),
        UnaryMathOp::Cos => format!("{recv}.cos()"),
        UnaryMathOp::Tan => format!("{recv}.tan()"),
        UnaryMathOp::Tanh => format!("{recv}.tanh()"),
        UnaryMathOp::Expit => format!("so_special::expit({arg})"),
        UnaryMathOp::Logit => format!("so_special::logit({arg})"),
        UnaryMathOp::Softplus => format!("so_special::softplus({arg})"),
        UnaryMathOp::Log1mexp => format!("so_special::log1mexp({arg})"),
        UnaryMathOp::Lgamma => format!("so_special::lgamma({arg})"),
        UnaryMathOp::Tgamma => format!("so_special::tgamma({arg})"),
        UnaryMathOp::Digamma => format!("so_special::digamma({arg})"),
        UnaryMathOp::Trigamma => format!("so_special::trigamma({arg})"),
        UnaryMathOp::Floor => format!("{recv}.floor()"),
        UnaryMathOp::Ceil => format!("{recv}.ceil()"),
        UnaryMathOp::Round => format!("{recv}.round()"),
        UnaryMathOp::Sign => format!(
            "(if {recv} > 0.0_f64 {{ 1.0_f64 }} else if {recv} < 0.0_f64 {{ -1.0_f64 }} else {{ 0.0_f64 }})"
        ),
    }
}

fn graph_unary_op(op: UnaryMathOp, var: &str) -> String {
    match op {
        UnaryMathOp::Abs => format!("__gb.abs({var})"),
        UnaryMathOp::Sqrt => format!("__gb.sqrt({var})"),
        UnaryMathOp::Exp => format!("__gb.exp({var})"),
        UnaryMathOp::Ln => format!("__gb.ln({var})"),
        UnaryMathOp::Ln1p => format!("__gb.ln_1p({var})"),
        UnaryMathOp::Expm1 => format!(
            "{{ let __e = __gb.exp({var}); let __c1 = __gb.constant(1.0_f64); __gb.sub(__e, __c1) }}"
        ),
        UnaryMathOp::Sin => format!("__gb.sin({var})"),
        UnaryMathOp::Cos => format!("__gb.cos({var})"),
        UnaryMathOp::Tanh => format!("__gb.tanh({var})"),
        UnaryMathOp::Expit => format!("__gb.expit({var})"),
        UnaryMathOp::Logit => format!("__gb.logit({var})"),
        UnaryMathOp::Softplus => format!("__gb.softplus({var})"),
        UnaryMathOp::Log1mexp => format!(
            "{{ let __e = __gb.exp({var}); let __neg_e = __gb.neg(__e); __gb.ln_1p(__neg_e) }}"
        ),
        UnaryMathOp::Lgamma => format!("__gb.lgamma({var})"),
        _ => var.to_owned(),
    }
}

fn graph_binop_closure(op: IrBinOp) -> &'static str {
    match op {
        IrBinOp::Add => "|__g: &mut so_autodiff::GraphBuilder, __a, __b| __g.add(__a, __b)",
        IrBinOp::Sub => "|__g: &mut so_autodiff::GraphBuilder, __a, __b| __g.sub(__a, __b)",
        IrBinOp::Mul => "|__g: &mut so_autodiff::GraphBuilder, __a, __b| __g.mul(__a, __b)",
        IrBinOp::Div => "|__g: &mut so_autodiff::GraphBuilder, __a, __b| __g.div(__a, __b)",
        IrBinOp::Pow => "|__g: &mut so_autodiff::GraphBuilder, __a, __b| __g.pow(__a, __b)",
        _ => "|__g: &mut so_autodiff::GraphBuilder, __a, __b| __g.add(__a, __b)",
    }
}

fn dual_unary_op(op: UnaryMathOp, var: &str) -> String {
    match op {
        UnaryMathOp::Abs => format!("{var}.abs()"),
        UnaryMathOp::Sqrt => format!("{var}.sqrt()"),
        UnaryMathOp::Exp => format!("{var}.exp()"),
        UnaryMathOp::Ln => format!("{var}.ln()"),
        UnaryMathOp::Ln1p => format!("{var}.ln_1p()"),
        UnaryMathOp::Expm1 => format!("{var}.exp_m1()"),
        UnaryMathOp::Sin => format!("{var}.sin()"),
        UnaryMathOp::Cos => format!("{var}.cos()"),
        UnaryMathOp::Tan => format!("{var}.tan()"),
        UnaryMathOp::Tanh => format!("{var}.tanh()"),
        UnaryMathOp::Expit => format!("{var}.expit()"),
        UnaryMathOp::Logit => format!("{var}.logit()"),
        UnaryMathOp::Softplus => format!("{var}.softplus()"),
        UnaryMathOp::Log1mexp => format!(
            "(if {var}.val > -std::f64::consts::LN_2 {{ (-{var}.exp_m1()).ln() }} else {{ (-{var}.exp()).ln_1p() }})"
        ),
        UnaryMathOp::Lgamma => format!("{var}.lgamma()"),
        UnaryMathOp::Digamma => format!("{var}.digamma()"),
        _ => var.to_owned(),
    }
}

fn dual_binop_closure(op: IrBinOp) -> &'static str {
    match op {
        IrBinOp::Add => "|__a: so_autodiff::Dual, __b: so_autodiff::Dual| __a + __b",
        IrBinOp::Sub => "|__a: so_autodiff::Dual, __b: so_autodiff::Dual| __a - __b",
        IrBinOp::Mul => "|__a: so_autodiff::Dual, __b: so_autodiff::Dual| __a * __b",
        IrBinOp::Div => "|__a: so_autodiff::Dual, __b: so_autodiff::Dual| __a / __b",
        IrBinOp::Pow => "|__a: so_autodiff::Dual, __b: so_autodiff::Dual| __a.pow(__b)",
        _ => "|__a: so_autodiff::Dual, __b: so_autodiff::Dual| __a + __b",
    }
}

fn hyperdual_binop_closure(op: IrBinOp) -> &'static str {
    match op {
        IrBinOp::Add => "|__a: so_autodiff::HyperDual, __b: so_autodiff::HyperDual| __a + __b",
        IrBinOp::Sub => "|__a: so_autodiff::HyperDual, __b: so_autodiff::HyperDual| __a - __b",
        IrBinOp::Mul => "|__a: so_autodiff::HyperDual, __b: so_autodiff::HyperDual| __a * __b",
        IrBinOp::Div => "|__a: so_autodiff::HyperDual, __b: so_autodiff::HyperDual| __a / __b",
        IrBinOp::Pow => "|__a: so_autodiff::HyperDual, __b: so_autodiff::HyperDual| __a.pow(__b)",
        _ => "|__a: so_autodiff::HyperDual, __b: so_autodiff::HyperDual| __a + __b",
    }
}

/// Static purity check determining whether a functional closure (`apply`/`sapply`/`lapply`)
/// can be safely lowered onto Rayon parallel iterators (`into_par_iter()`).
fn closure_is_parallel_safe(closure: &IrClosure) -> bool {
    stmts_are_parallel_safe(&closure.body) && expr_is_parallel_safe(&closure.return_expr)
}

fn stmts_are_parallel_safe(stmts: &[IrStmt]) -> bool {
    stmts.iter().all(|s| match s {
        IrStmt::Let { value, .. } | IrStmt::Assign { value, .. } | IrStmt::Expr(value) => {
            expr_is_parallel_safe(value)
        }
        IrStmt::AssignVecElem1To0 { index, value, .. } => {
            expr_is_parallel_safe(index) && expr_is_parallel_safe(value)
        }
        IrStmt::AssignMatElem1To0 {
            row, col, value, ..
        } => {
            expr_is_parallel_safe(row) && expr_is_parallel_safe(col) && expr_is_parallel_safe(value)
        }
        IrStmt::AssignMatCol1To0 { col, value, .. } => {
            expr_is_parallel_safe(col) && expr_is_parallel_safe(value)
        }
        IrStmt::AssignMatRow1To0 { row, value, .. } => {
            expr_is_parallel_safe(row) && expr_is_parallel_safe(value)
        }
        IrStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_is_parallel_safe(cond)
                && stmts_are_parallel_safe(then_body)
                && stmts_are_parallel_safe(else_body)
        }
        IrStmt::ForRange {
            start, end, body, ..
        } => {
            expr_is_parallel_safe(start)
                && expr_is_parallel_safe(end)
                && stmts_are_parallel_safe(body)
        }
        IrStmt::While { cond, body } => {
            expr_is_parallel_safe(cond) && stmts_are_parallel_safe(body)
        }
        IrStmt::Return(Some(e)) => expr_is_parallel_safe(e),
        IrStmt::Return(None) | IrStmt::Break | IrStmt::Continue => true,
    })
}

fn expr_is_parallel_safe(expr: &IrExpr) -> bool {
    match &expr.kind {
        // Nested ReverseGraph uses RefCell<EvalWorkspace>; still safe since constructed per-item,
        // so all compiled IR expressions are pure value transformations!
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
        | IrExprKind::Dist { x: a, .. } => expr_is_parallel_safe(a),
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
        | IrExprKind::LmFit { x: lhs, y: rhs }
        | IrExprKind::GlmFit { x: lhs, y: rhs, .. } => {
            expr_is_parallel_safe(lhs) && expr_is_parallel_safe(rhs)
        }
        IrExprKind::VecConcat(items) | IrExprKind::UserCall { args: items, .. } => {
            items.iter().all(expr_is_parallel_safe)
        }
        _ => true,
    }
}

fn emit_helper(out: &mut String, helper: Helper) {
    let code = match helper {
        Helper::CheckedIndex1To0 => {
            r#"fn so_r2_checked_index_1to0(idx: i64, len: usize, ctx: &str) -> so_core::SoResult<usize> {
    if idx < 1 {
        return Err(so_core::SoError::InvalidInput(format!(
            "{ctx}: 1-based R index must be >= 1, got {idx}"
        )));
    }
    let zero = usize::try_from(idx - 1).map_err(|_| {
        so_core::SoError::InvalidInput(format!("{ctx}: index {idx} overflows usize"))
    })?;
    if zero >= len {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: len,
            actual: zero + 1,
        });
    }
    Ok(zero)
}"#
        }
        Helper::CheckedUsize => {
            r#"fn so_r2_checked_usize(n: i64, ctx: &str) -> so_core::SoResult<usize> {
    usize::try_from(n).map_err(|_| {
        so_core::SoError::InvalidInput(format!("{ctx}: expected non-negative integer, got {n}"))
    })
}"#
        }
        Helper::CheckedUsizeF64 => {
            r#"fn so_r2_checked_usize_f64(n: f64, ctx: &str) -> so_core::SoResult<usize> {
    if !n.is_finite() || n < 0.0_f64 {
        return Err(so_core::SoError::InvalidInput(format!(
            "{ctx}: expected finite non-negative size, got {n}"
        )));
    }
    Ok(n.round() as usize)
}"#
        }
        // Delegate compensated Xᵀy directly to so_linalg::compensated_gemv_t_into.
        Helper::CrossprodMatVec => {
            r#"fn so_r2_crossprod_mat_vec(
    x: so_linalg::MatRef<'_, f64>,
    y: &[f64],
) -> so_core::SoResult<Vec<f64>> {
    if x.nrows() != y.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: "crossprod(X, y)".to_owned(),
            expected: x.nrows(),
            actual: y.len(),
        });
    }
    let mut out = vec![0.0_f64; x.ncols()];
    so_linalg::compensated_gemv_t_into(0.0_f64, &mut out, 1.0_f64, x, y)?;
    Ok(out)
}"#
        }
        Helper::VecBinop => {
            r#"fn so_r2_vec_binop(
    a: &[f64],
    b: &[f64],
    op: impl Fn(f64, f64) -> f64,
    ctx: &str,
) -> so_core::SoResult<Vec<f64>> {
    if a.len() != b.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(&x, &y)| op(x, y)).collect())
}"#
        }
        Helper::VecBoolBinop => {
            r#"fn so_r2_vec_cmp(
    a: &[f64],
    b: &[f64],
    op: impl Fn(f64, f64) -> bool,
    ctx: &str,
) -> so_core::SoResult<Vec<bool>> {
    if a.len() != b.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(&x, &y)| op(x, y)).collect())
}"#
        }
        Helper::MatBinop => {
            r#"fn so_r2_mat_binop(
    a: so_linalg::MatRef<'_, f64>,
    b: so_linalg::MatRef<'_, f64>,
    op: impl Fn(f64, f64) -> f64,
    ctx: &str,
) -> so_core::SoResult<so_linalg::Mat<f64>> {
    if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: a.nrows() * a.ncols(),
            actual: b.nrows() * b.ncols(),
        });
    }
    Ok(so_linalg::Mat::from_fn(a.nrows(), a.ncols(), |i, j| op(a[(i, j)], b[(i, j)])))
}"#
        }
        Helper::MatVecBinop => {
            r#"fn so_r2_mat_vec_binop(
    a: so_linalg::MatRef<'_, f64>,
    b: &[f64],
    op: impl Fn(f64, f64) -> f64,
    ctx: &str,
) -> so_core::SoResult<so_linalg::Mat<f64>> {
    let nr = a.nrows();
    let total = nr * a.ncols();
    if b.is_empty() || total % b.len() != 0 {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: nr,
            actual: b.len(),
        });
    }
    Ok(so_linalg::Mat::from_fn(nr, a.ncols(), |i, j| op(a[(i, j)], b[(j * nr + i) % b.len()])))
}"#
        }
        Helper::VecMatBinop => {
            r#"fn so_r2_vec_mat_binop(
    a: &[f64],
    b: so_linalg::MatRef<'_, f64>,
    op: impl Fn(f64, f64) -> f64,
    ctx: &str,
) -> so_core::SoResult<so_linalg::Mat<f64>> {
    let nr = b.nrows();
    let total = nr * b.ncols();
    if a.is_empty() || total % a.len() != 0 {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: nr,
            actual: a.len(),
        });
    }
    Ok(so_linalg::Mat::from_fn(nr, b.ncols(), |i, j| op(a[(j * nr + i) % a.len()], b[(i, j)])))
}"#
        }
        Helper::MatMap => {
            r#"fn so_r2_mat_map(
    a: so_linalg::MatRef<'_, f64>,
    op: impl Fn(f64) -> f64,
) -> so_linalg::Mat<f64> {
    so_linalg::Mat::from_fn(a.nrows(), a.ncols(), |i, j| op(a[(i, j)]))
}"#
        }
        Helper::DiagExtract => {
            r#"fn so_r2_diag_extract(a: so_linalg::MatRef<'_, f64>) -> Vec<f64> {
    let k = a.nrows().min(a.ncols());
    (0..k).map(|i| a[(i, i)]).collect()
}"#
        }
        Helper::NeumaierMean => {
            r#"fn so_r2_mean(x: &[f64]) -> so_core::SoResult<f64> {
    so_core::validate_non_empty("mean", x)?;
    Ok(so_special::NeumaierSum::from_slice(x).sum() / (x.len() as f64))
}"#
        }
        Helper::WelfordVar => {
            r#"fn so_r2_var(x: &[f64]) -> so_core::SoResult<f64> {
    if x.len() < 2 {
        return Err(so_core::SoError::InsufficientObservations {
            context: "sample variance".to_owned(),
            required: 2,
            actual: x.len(),
        });
    }
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    for (idx, &v) in x.iter().enumerate() {
        let k = (idx + 1) as f64;
        let d = v - mean;
        mean += d / k;
        let d2 = v - mean;
        m2 += d * d2;
    }
    Ok(m2 / ((x.len() - 1) as f64))
}"#
        }
        Helper::Median => {
            r#"fn so_r2_median(x: &[f64]) -> so_core::SoResult<f64> {
    so_core::validate_non_empty("median", x)?;
    let mut buf = x.to_vec();
    buf.sort_by(f64::total_cmp);
    let n = buf.len();
    if n % 2 == 1 {
        Ok(buf[n / 2])
    } else {
        Ok(0.5_f64 * (buf[n / 2 - 1] + buf[n / 2]))
    }
}"#
        }
        Helper::Mad => {
            r#"fn so_r2_mad(x: &[f64], center: Option<f64>, constant: f64) -> so_core::SoResult<f64> {
    let c = match center {
        Some(v) => v,
        None => so_r2_median(x)?,
    };
    let devs: Vec<f64> = x.iter().map(|&v| (v - c).abs()).collect();
    Ok(constant * so_r2_median(&devs)?)
}"#
        }
        Helper::Order => {
            r#"fn so_r2_order(x: &[f64], decreasing: bool) -> Vec<i64> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| {
        let ord = x[a].total_cmp(&x[b]);
        if decreasing { ord.reverse() } else { ord }.then_with(|| a.cmp(&b))
    });
    idx.into_iter().map(|i| (i + 1) as i64).collect()
}"#
        }
        Helper::Sort => {
            r#"fn so_r2_sort(x: &[f64], decreasing: bool) -> Vec<f64> {
    let mut buf = x.to_vec();
    buf.sort_by(|a, b| {
        let ord = a.total_cmp(b);
        if decreasing { ord.reverse() } else { ord }
    });
    buf
}"#
        }
        Helper::Sweep => {
            r#"fn so_r2_sweep(
    a: so_linalg::MatRef<'_, f64>,
    margin: i64,
    stats: &[f64],
    op: impl Fn(f64, f64) -> f64,
) -> so_core::SoResult<so_linalg::Mat<f64>> {
    if margin == 1 {
        if stats.len() != a.nrows() {
            return Err(so_core::SoError::DimensionMismatch {
                context: "sweep(MARGIN = 1)".to_owned(),
                expected: a.nrows(),
                actual: stats.len(),
            });
        }
        Ok(so_linalg::Mat::from_fn(a.nrows(), a.ncols(), |i, j| op(a[(i, j)], stats[i])))
    } else if margin == 2 {
        if stats.len() != a.ncols() {
            return Err(so_core::SoError::DimensionMismatch {
                context: "sweep(MARGIN = 2)".to_owned(),
                expected: a.ncols(),
                actual: stats.len(),
            });
        }
        Ok(so_linalg::Mat::from_fn(a.nrows(), a.ncols(), |i, j| op(a[(i, j)], stats[j])))
    } else {
        Err(so_core::SoError::InvalidInput(format!("sweep: unsupported MARGIN = {margin}")))
    }
}"#
        }
        Helper::Scale => {
            r#"fn so_r2_scale(
    a: so_linalg::MatRef<'_, f64>,
    center: bool,
    scale: bool,
) -> so_core::SoResult<so_linalg::Mat<f64>> {
    let nr = a.nrows();
    let nc = a.ncols();
    let mut out = so_linalg::Mat::<f64>::zeros(nr, nc);
    let mut col_buf = vec![0.0_f64; nr];
    for j in 0..nc {
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = a[(i, j)];
        }
        let mu = if center {
            so_special::NeumaierSum::from_slice(&col_buf).sum() / (nr.max(1) as f64)
        } else {
            0.0_f64
        };
        let sd = if scale {
            if center {
                so_r2_var(&col_buf)?.sqrt()
            } else {
                so_linalg::l2_norm(&col_buf) / ((nr.saturating_sub(1)).max(1) as f64).sqrt()
            }
        } else {
            1.0_f64
        };
        if scale && (!sd.is_finite() || sd <= 0.0_f64) {
            return Err(so_core::SoError::InvalidInput(format!(
                "scale: column {j} has zero or non-finite standard deviation"
            )));
        }
        for i in 0..nr {
            out[(i, j)] = (col_buf[i] - mu) / sd;
        }
    }
    Ok(out)
}"#
        }
        Helper::VecMin => {
            r#"fn so_r2_min(x: &[f64]) -> so_core::SoResult<f64> {
    so_core::validate_non_empty("min", x)?;
    Ok(x.iter().copied().fold(f64::INFINITY, f64::min))
}"#
        }
        Helper::VecMax => {
            r#"fn so_r2_max(x: &[f64]) -> so_core::SoResult<f64> {
    so_core::validate_non_empty("max", x)?;
    Ok(x.iter().copied().fold(f64::NEG_INFINITY, f64::max))
}"#
        }
        Helper::OptimOutput => {
            r#"#[allow(dead_code, reason = "optional optim fields depend on caller usage")]
struct SoR2OptimOutput {
    par: Vec<f64>,
    value: f64,
    convergence: i64,
    hessian: Option<so_linalg::Mat<f64>>,
}"#
        }
        Helper::SymEigen => {
            r#"#[allow(dead_code, reason = "optional eigen fields depend on caller usage")]
struct SoR2EigenOutput {
    values: Vec<f64>,
    vectors: so_linalg::Mat<f64>,
}

fn so_r2_sym_eigen(
    a: so_linalg::MatRef<'_, f64>,
    only_values: bool,
) -> so_core::SoResult<SoR2EigenOutput> {
    if only_values {
        let mut vals = so_linalg::SymEigSolver::eigenvalues_only(a)?;
        vals.reverse();
        return Ok(SoR2EigenOutput {
            values: vals,
            vectors: so_linalg::Mat::<f64>::zeros(0, 0),
        });
    }
    let eig = so_linalg::SymEigSolver::factor(a)?;
    let n = eig.eigenvalues().len();
    let mut vals = eig.eigenvalues().to_vec();
    vals.reverse();
    let vref = eig.eigenvectors();
    let vecs = so_linalg::Mat::from_fn(vref.nrows(), n, |i, j| vref[(i, n - 1 - j)]);
    Ok(SoR2EigenOutput {
        values: vals,
        vectors: vecs,
    })
}"#
        }
        Helper::AdMatVecMul => {
            r#"fn so_r2_ad_mat_vec_mul(
    gb: &mut so_autodiff::GraphBuilder,
    x: so_linalg::MatRef<'_, f64>,
    v: &[so_autodiff::Var],
) -> so_core::SoResult<Vec<so_autodiff::Var>> {
    if x.ncols() != v.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: "AD matrix-vector product".to_owned(),
            expected: x.ncols(),
            actual: v.len(),
        });
    }
    let mut row_w = vec![0.0_f64; x.ncols()];
    let mut out = Vec::with_capacity(x.nrows());
    for i in 0..x.nrows() {
        for (j, slot) in row_w.iter_mut().enumerate() {
            *slot = x[(i, j)];
        }
        out.push(gb.linear_combination(&row_w, v)?);
    }
    Ok(out)
}"#
        }
        Helper::AdCrossprodMatVec => {
            r#"fn so_r2_ad_crossprod_mat_vec(
    gb: &mut so_autodiff::GraphBuilder,
    x: so_linalg::MatRef<'_, f64>,
    v: &[so_autodiff::Var],
) -> so_core::SoResult<Vec<so_autodiff::Var>> {
    if x.nrows() != v.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: "AD crossprod(X, v)".to_owned(),
            expected: x.nrows(),
            actual: v.len(),
        });
    }
    let mut col_w = vec![0.0_f64; x.nrows()];
    let mut out = Vec::with_capacity(x.ncols());
    for j in 0..x.ncols() {
        for (i, slot) in col_w.iter_mut().enumerate() {
            *slot = x[(i, j)];
        }
        out.push(gb.linear_combination(&col_w, v)?);
    }
    Ok(out)
}"#
        }
        Helper::AdVecBinop => {
            r#"fn so_r2_ad_vec_binop(
    gb: &mut so_autodiff::GraphBuilder,
    a: &[so_autodiff::Var],
    b: &[so_autodiff::Var],
    op: impl Fn(&mut so_autodiff::GraphBuilder, so_autodiff::Var, so_autodiff::Var) -> so_autodiff::Var,
    ctx: &str,
) -> so_core::SoResult<Vec<so_autodiff::Var>> {
    if a.len() != b.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(&x, &y)| op(gb, x, y)).collect())
}"#
        }
        Helper::AdConstVecBinop => {
            r#"fn so_r2_ad_const_vec_binop(
    gb: &mut so_autodiff::GraphBuilder,
    a: &[f64],
    b: &[so_autodiff::Var],
    op: impl Fn(&mut so_autodiff::GraphBuilder, so_autodiff::Var, so_autodiff::Var) -> so_autodiff::Var,
    ctx: &str,
) -> so_core::SoResult<Vec<so_autodiff::Var>> {
    if a.len() != b.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(&x, &y)| {
        let xv = gb.constant(x);
        op(gb, xv, y)
    }).collect())
}"#
        }
        Helper::AdVecConstBinop => {
            r#"fn so_r2_ad_vec_const_binop(
    gb: &mut so_autodiff::GraphBuilder,
    a: &[so_autodiff::Var],
    b: &[f64],
    op: impl Fn(&mut so_autodiff::GraphBuilder, so_autodiff::Var, so_autodiff::Var) -> so_autodiff::Var,
    ctx: &str,
) -> so_core::SoResult<Vec<so_autodiff::Var>> {
    if a.len() != b.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(&x, &y)| {
        let yv = gb.constant(y);
        op(gb, x, yv)
    }).collect())
}"#
        }
        Helper::AdNormLogPdf => {
            r#"fn so_r2_ad_norm_logpdf(
    gb: &mut so_autodiff::GraphBuilder,
    x: so_autodiff::Var,
    mu: so_autodiff::Var,
    sd: so_autodiff::Var,
) -> so_autodiff::Var {
    let diff = gb.sub(x, mu);
    let z = gb.div(diff, sd);
    let z2 = gb.square(z);
    let half = gb.constant(0.5_f64);
    let half_z2 = gb.mul(half, z2);
    let ln_sd = gb.ln(sd);
    let c = gb.constant(0.5_f64 * (2.0_f64 * std::f64::consts::PI).ln());
    let s1 = gb.add(c, ln_sd);
    let s2 = gb.add(s1, half_z2);
    gb.neg(s2)
}"#
        }
        Helper::DualMatVecMul => {
            r#"fn so_r2_dual_mat_vec_mul(
    x: so_linalg::MatRef<'_, f64>,
    v: &[so_autodiff::Dual],
) -> so_core::SoResult<Vec<so_autodiff::Dual>> {
    if x.ncols() != v.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: "Dual matrix-vector product".to_owned(),
            expected: x.ncols(),
            actual: v.len(),
        });
    }
    let mut out = vec![so_autodiff::Dual::constant(0.0_f64); x.nrows()];
    for (j, &vj) in v.iter().enumerate() {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot += vj * x[(i, j)];
        }
    }
    Ok(out)
}"#
        }
        Helper::DualCrossprodMatVec => {
            r#"fn so_r2_dual_crossprod_mat_vec(
    x: so_linalg::MatRef<'_, f64>,
    v: &[so_autodiff::Dual],
) -> so_core::SoResult<Vec<so_autodiff::Dual>> {
    if x.nrows() != v.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: "Dual crossprod(X, v)".to_owned(),
            expected: x.nrows(),
            actual: v.len(),
        });
    }
    let mut out = vec![so_autodiff::Dual::constant(0.0_f64); x.ncols()];
    for (j, slot) in out.iter_mut().enumerate() {
        let mut acc = so_autodiff::Dual::constant(0.0_f64);
        for (i, &vi) in v.iter().enumerate() {
            acc += vi * x[(i, j)];
        }
        *slot = acc;
    }
    Ok(out)
}"#
        }
        Helper::DualVecBinop => {
            r#"fn so_r2_dual_vec_binop(
    a: &[so_autodiff::Dual],
    b: &[so_autodiff::Dual],
    op: impl Fn(so_autodiff::Dual, so_autodiff::Dual) -> so_autodiff::Dual,
    ctx: &str,
) -> so_core::SoResult<Vec<so_autodiff::Dual>> {
    if a.len() != b.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(&x, &y)| op(x, y)).collect())
}"#
        }
        Helper::DualConstVecBinop => {
            r#"fn so_r2_dual_const_vec_binop(
    a: &[f64],
    b: &[so_autodiff::Dual],
    op: impl Fn(so_autodiff::Dual, so_autodiff::Dual) -> so_autodiff::Dual,
    ctx: &str,
) -> so_core::SoResult<Vec<so_autodiff::Dual>> {
    if a.len() != b.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(&x, &y)| op(so_autodiff::Dual::constant(x), y)).collect())
}"#
        }
        Helper::DualVecConstBinop => {
            r#"fn so_r2_dual_vec_const_binop(
    a: &[so_autodiff::Dual],
    b: &[f64],
    op: impl Fn(so_autodiff::Dual, so_autodiff::Dual) -> so_autodiff::Dual,
    ctx: &str,
) -> so_core::SoResult<Vec<so_autodiff::Dual>> {
    if a.len() != b.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(&x, &y)| op(x, so_autodiff::Dual::constant(y))).collect())
}"#
        }
        Helper::HyperDualMatVecMul => {
            r#"fn so_r2_hyperdual_mat_vec_mul(
    x: so_linalg::MatRef<'_, f64>,
    v: &[so_autodiff::HyperDual],
) -> so_core::SoResult<Vec<so_autodiff::HyperDual>> {
    if x.ncols() != v.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: "HyperDual matrix-vector product".to_owned(),
            expected: x.ncols(),
            actual: v.len(),
        });
    }
    let mut out = vec![so_autodiff::HyperDual::constant(0.0_f64); x.nrows()];
    for (j, &vj) in v.iter().enumerate() {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot += vj * x[(i, j)];
        }
    }
    Ok(out)
}"#
        }
        Helper::HyperDualCrossprodMatVec => {
            r#"fn so_r2_hyperdual_crossprod_mat_vec(
    x: so_linalg::MatRef<'_, f64>,
    v: &[so_autodiff::HyperDual],
) -> so_core::SoResult<Vec<so_autodiff::HyperDual>> {
    if x.nrows() != v.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: "HyperDual crossprod(X, v)".to_owned(),
            expected: x.nrows(),
            actual: v.len(),
        });
    }
    let mut out = vec![so_autodiff::HyperDual::constant(0.0_f64); x.ncols()];
    for (j, slot) in out.iter_mut().enumerate() {
        let mut acc = so_autodiff::HyperDual::constant(0.0_f64);
        for (i, &vi) in v.iter().enumerate() {
            acc += vi * x[(i, j)];
        }
        *slot = acc;
    }
    Ok(out)
}"#
        }
        Helper::HyperDualVecBinop => {
            r#"fn so_r2_hyperdual_vec_binop(
    a: &[so_autodiff::HyperDual],
    b: &[so_autodiff::HyperDual],
    op: impl Fn(so_autodiff::HyperDual, so_autodiff::HyperDual) -> so_autodiff::HyperDual,
    ctx: &str,
) -> so_core::SoResult<Vec<so_autodiff::HyperDual>> {
    if a.len() != b.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(&x, &y)| op(x, y)).collect())
}"#
        }
        Helper::HyperDualConstVecBinop => {
            r#"fn so_r2_hyperdual_const_vec_binop(
    a: &[f64],
    b: &[so_autodiff::HyperDual],
    op: impl Fn(so_autodiff::HyperDual, so_autodiff::HyperDual) -> so_autodiff::HyperDual,
    ctx: &str,
) -> so_core::SoResult<Vec<so_autodiff::HyperDual>> {
    if a.len() != b.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(&x, &y)| op(so_autodiff::HyperDual::constant(x), y)).collect())
}"#
        }
        Helper::HyperDualVecConstBinop => {
            r#"fn so_r2_hyperdual_vec_const_binop(
    a: &[so_autodiff::HyperDual],
    b: &[f64],
    op: impl Fn(so_autodiff::HyperDual, so_autodiff::HyperDual) -> so_autodiff::HyperDual,
    ctx: &str,
) -> so_core::SoResult<Vec<so_autodiff::HyperDual>> {
    if a.len() != b.len() {
        return Err(so_core::SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(&x, &y)| op(x, so_autodiff::HyperDual::constant(y))).collect())
}"#
        }
    };
    out.push_str(code);
    out.push('\n');
}

/// Emit golden R-oracle parity tests verifying every traced call in [`TraceArtifact`].
fn emit_oracle_tests(
    module: &IrModule,
    trace: &TraceArtifact,
    cfg: &CodegenConfig,
    ad_strategy_used: Option<AutodiffMode>,
    infer_plans: &[InferAdapterPlan],
) -> String {
    let mut out = String::with_capacity(2048);
    let rtol = if ad_strategy_used.is_some() {
        cfg.rtol.max(1e-5)
    } else {
        cfg.rtol
    };
    let atol = if ad_strategy_used.is_some() {
        cfg.atol.max(1e-6)
    } else {
        cfg.atol
    };

    let _ = writeln!(out, "#[cfg(test)]");
    let _ = writeln!(out, "mod oracle_parity_tests {{");
    let _ = writeln!(out, "    use super::*;");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "    fn assert_close(got: f64, expected: f64, rtol: f64, atol: f64, ctx: &str) {{"
    );
    let _ = writeln!(out, "        if expected.is_nan() {{");
    let _ = writeln!(
        out,
        "            assert!(got.is_nan(), \"{{ctx}}: expected NaN, got {{got}}\");"
    );
    let _ = writeln!(out, "            return;");
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "        assert!(");
    let _ = writeln!(out, "            got.is_finite() && expected.is_finite(),");
    let _ = writeln!(
        out,
        "            \"{{ctx}}: non-finite comparison got={{got}}, expected={{expected}}\""
    );
    let _ = writeln!(out, "        );");
    let _ = writeln!(out, "        let diff = (got - expected).abs();");
    let _ = writeln!(out, "        let bound = atol + rtol * expected.abs();");
    let _ = writeln!(out, "        assert!(");
    let _ = writeln!(out, "            diff <= bound,");
    let _ = writeln!(
        out,
        "            \"{{ctx}}: got={{got:.16e}}, expected={{expected:.16e}}, diff={{diff:.3e}} > bound={{bound:.3e}}\""
    );
    let _ = writeln!(out, "        );");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out);

    let structs_map: HashMap<&str, &IrStruct> = module
        .structs
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();

    let mut emitted_any = false;
    for func in &module.functions {
        if func.s3_method.is_some() {
            continue;
        }
        let calls = trace.calls_for(&func.r_name);
        for (call_idx, call) in calls.iter().enumerate() {
            emitted_any = true;
            emit_single_oracle_test(&mut out, func, call, call_idx, &structs_map, rtol, atol);
        }
    }

    if !emitted_any {
        let _ = writeln!(out, "    #[test]");
        let _ = writeln!(out, "    fn no_traced_calls_recorded() {{");
        let _ = writeln!(
            out,
            "        assert_close(1.0, 1.0, 1e-12, 1e-12, \"placeholder\");"
        );
        let _ = writeln!(out, "    }}");
    }

    if cfg.emit_infer_adapter {
        emit_infer_adapter_smoke_tests(&mut out, module, trace, cfg, infer_plans);
    }

    let _ = writeln!(out, "}}");
    out
}

fn emit_single_oracle_test(
    out: &mut String,
    func: &IrFunction,
    call: &TracedCall,
    call_idx: usize,
    structs_map: &HashMap<&str, &IrStruct>,
    rtol: f64,
    atol: f64,
) {
    let test_name = format!("oracle_parity_{}_call_{call_idx}", func.rust_name);
    let _ = writeln!(out, "    #[test]");
    let _ = writeln!(out, "    fn {test_name}() -> so_core::SoResult<()> {{");

    let mut call_args = Vec::with_capacity(func.params.len());
    for param in &func.params {
        let arg_var = format!("arg_{}", param.rust_name);
        if let Some(tv) = call.args.get(&param.r_name) {
            emit_traced_binding(out, &arg_var, &param.ty, tv);
        } else {
            emit_default_binding(out, &arg_var, &param.ty);
        }
        match param.ty {
            IrType::MatF64 => call_args.push(arg_var),
            IrType::VecF64 | IrType::VecI64 | IrType::VecBool => {
                call_args.push(format!("&{arg_var}"));
            }
            IrType::ScalarStr | IrType::Formula => call_args.push(format!("{arg_var}.as_str()")),
            _ => call_args.push(arg_var),
        }
    }

    if func.uses_rng {
        let _ = writeln!(out, "        let mut __rng = so_core::SoRng::seed(42);");
        call_args.push("&mut __rng".to_owned());
    }

    let _ = writeln!(
        out,
        "        let got = {}({})?;",
        func.rust_name,
        call_args.join(", ")
    );

    emit_traced_assertions(
        out,
        "got",
        &func.return_ty,
        &call.result,
        structs_map,
        rtol,
        atol,
        &func.r_name,
    );

    let _ = writeln!(out, "        Ok(())");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out);
}

fn emit_default_binding(out: &mut String, var: &str, ty: &IrType) {
    match ty {
        IrType::ScalarF64 => {
            let _ = writeln!(out, "        let {var}: f64 = 0.0_f64;");
        }
        IrType::ScalarI64 => {
            let _ = writeln!(out, "        let {var}: i64 = 0_i64;");
        }
        IrType::ScalarBool => {
            let _ = writeln!(out, "        let {var}: bool = false;");
        }
        IrType::ScalarStr | IrType::Formula => {
            let _ = writeln!(out, "        let {var}: String = String::new();");
        }
        IrType::VecF64 => {
            let _ = writeln!(out, "        let {var}: Vec<f64> = Vec::new();");
        }
        IrType::VecI64 => {
            let _ = writeln!(out, "        let {var}: Vec<i64> = Vec::new();");
        }
        IrType::VecBool => {
            let _ = writeln!(out, "        let {var}: Vec<bool> = Vec::new();");
        }
        IrType::MatF64 => {
            let _ = writeln!(
                out,
                "        let {var}_mat = so_linalg::Mat::<f64>::zeros(0, 0);"
            );
            let _ = writeln!(out, "        let {var} = {var}_mat.as_ref();");
        }
        IrType::Option(inner) => {
            let _ = writeln!(
                out,
                "        let {var}: Option<{}> = None;",
                rust_param_type(inner)
            );
        }
        _ => {
            let _ = writeln!(out, "        let {var}: f64 = 0.0_f64;");
        }
    }
}

fn emit_traced_binding(out: &mut String, var: &str, ty: &IrType, val: &TracedValue) {
    match (ty, val) {
        (IrType::Option(inner), TracedValue::Null) => {
            let _ = writeln!(
                out,
                "        let {var}: Option<{}> = None;",
                rust_param_type(inner)
            );
        }
        (IrType::Option(inner), non_null) => {
            let inner_var = format!("{var}_inner");
            emit_traced_binding(out, &inner_var, inner, non_null);
            match inner.as_ref() {
                IrType::VecF64 | IrType::VecI64 | IrType::VecBool => {
                    let _ = writeln!(out, "        let {var} = Some({inner_var}.as_slice());");
                }
                IrType::ScalarStr | IrType::Formula => {
                    let _ = writeln!(out, "        let {var} = Some({inner_var}.as_str());");
                }
                _ => {
                    let _ = writeln!(out, "        let {var} = Some({inner_var});");
                }
            }
        }
        (IrType::ScalarF64, TracedValue::ScalarF64 { value }) => {
            let _ = writeln!(out, "        let {var}: f64 = {};", format_f64_lit(value.0));
        }
        (IrType::ScalarF64, TracedValue::ScalarI64 { value }) => {
            let _ = writeln!(
                out,
                "        let {var}: f64 = {};",
                format_f64_lit(*value as f64)
            );
        }
        (IrType::ScalarI64, TracedValue::ScalarI64 { value }) => {
            let _ = writeln!(out, "        let {var}: i64 = {value}_i64;");
        }
        (IrType::ScalarI64, TracedValue::ScalarF64 { value }) => {
            let _ = writeln!(
                out,
                "        let {var}: i64 = {}_i64;",
                value.0.round() as i64
            );
        }
        (IrType::ScalarBool, TracedValue::ScalarBool { value }) => {
            let _ = writeln!(out, "        let {var}: bool = {value};");
        }
        (IrType::ScalarStr | IrType::Formula, TracedValue::ScalarStr { value }) => {
            let _ = writeln!(out, "        let {var}: String = {value:?}.to_owned();");
        }
        (IrType::ScalarStr | IrType::Formula, TracedValue::Formula { text }) => {
            let _ = writeln!(out, "        let {var}: String = {text:?}.to_owned();");
        }
        (IrType::VecF64, TracedValue::VecF64 { values, .. }) => {
            let elems: Vec<String> = values.iter().map(|v| format_f64_lit(v.0)).collect();
            let _ = writeln!(
                out,
                "        let {var}: Vec<f64> = vec![{}];",
                elems.join(", ")
            );
        }
        (IrType::VecF64, TracedValue::ScalarF64 { value }) => {
            let _ = writeln!(
                out,
                "        let {var}: Vec<f64> = vec![{}];",
                format_f64_lit(value.0)
            );
        }
        (IrType::VecF64, TracedValue::ScalarI64 { value }) => {
            let _ = writeln!(
                out,
                "        let {var}: Vec<f64> = vec![{}];",
                format_f64_lit(*value as f64)
            );
        }
        (IrType::VecF64, TracedValue::VecI64 { values, .. }) => {
            let elems: Vec<String> = values.iter().map(|&v| format_f64_lit(v as f64)).collect();
            let _ = writeln!(
                out,
                "        let {var}: Vec<f64> = vec![{}];",
                elems.join(", ")
            );
        }
        (IrType::VecI64, TracedValue::VecI64 { values, .. }) => {
            let elems: Vec<String> = values.iter().map(|v| format!("{v}_i64")).collect();
            let _ = writeln!(
                out,
                "        let {var}: Vec<i64> = vec![{}];",
                elems.join(", ")
            );
        }
        (IrType::VecI64, TracedValue::VecF64 { values, .. }) => {
            let elems: Vec<String> = values
                .iter()
                .map(|v| format!("{}_i64", v.0.round() as i64))
                .collect();
            let _ = writeln!(
                out,
                "        let {var}: Vec<i64> = vec![{}];",
                elems.join(", ")
            );
        }
        (IrType::VecI64, TracedValue::ScalarI64 { value }) => {
            let _ = writeln!(out, "        let {var}: Vec<i64> = vec![{value}_i64];");
        }
        (IrType::VecI64, TracedValue::ScalarF64 { value }) => {
            let _ = writeln!(
                out,
                "        let {var}: Vec<i64> = vec![{}_i64];",
                value.0.round() as i64
            );
        }
        (IrType::VecBool, TracedValue::VecBool { values, .. }) => {
            let elems: Vec<String> = values.iter().map(ToString::to_string).collect();
            let _ = writeln!(
                out,
                "        let {var}: Vec<bool> = vec![{}];",
                elems.join(", ")
            );
        }
        (IrType::VecBool, TracedValue::ScalarBool { value }) => {
            let _ = writeln!(out, "        let {var}: Vec<bool> = vec![{value}];");
        }
        (IrType::MatF64, TracedValue::MatF64 { nrow, ncol, data }) => {
            let elems: Vec<String> = data.iter().map(|v| format_f64_lit(v.0)).collect();
            let _ = writeln!(
                out,
                "        let {var}_data: Vec<f64> = vec![{}];",
                elems.join(", ")
            );
            let _ = writeln!(
                out,
                "        let {var} = so_linalg::mat_ref_col_major(&{var}_data, {nrow}, {ncol})?;"
            );
        }
        _ => emit_default_binding(out, var, ty),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "recursive test assertion emitter threads context, tolerances, and struct schema"
)]
fn emit_traced_assertions(
    out: &mut String,
    got_expr: &str,
    ty: &IrType,
    expected: &TracedValue,
    structs_map: &HashMap<&str, &IrStruct>,
    rtol: f64,
    atol: f64,
    ctx: &str,
) {
    let rtol_lit = format_f64_lit(rtol);
    let atol_lit = format_f64_lit(atol);

    match (ty, expected) {
        (IrType::ScalarF64, TracedValue::ScalarF64 { value }) => {
            let _ = writeln!(
                out,
                "        assert_close({got_expr}, {}, {rtol_lit}, {atol_lit}, {ctx:?});",
                format_f64_lit(value.0)
            );
        }
        (IrType::ScalarF64, TracedValue::ScalarI64 { value }) => {
            let _ = writeln!(
                out,
                "        assert_close({got_expr}, {}, {rtol_lit}, {atol_lit}, {ctx:?});",
                format_f64_lit(*value as f64)
            );
        }
        (IrType::ScalarI64, TracedValue::ScalarI64 { value }) => {
            let _ = writeln!(out, "        assert_eq!({got_expr}, {value}_i64, {ctx:?});");
        }
        (IrType::ScalarI64, TracedValue::ScalarF64 { value }) => {
            let _ = writeln!(
                out,
                "        assert_eq!({got_expr}, {}_i64, {ctx:?});",
                value.0.round() as i64
            );
        }
        (IrType::ScalarBool, TracedValue::ScalarBool { value }) => {
            let _ = writeln!(out, "        assert_eq!({got_expr}, {value}, {ctx:?});");
        }
        (IrType::VecF64, TracedValue::VecF64 { values, .. }) => {
            let elems: Vec<String> = values.iter().map(|v| format_f64_lit(v.0)).collect();
            let _ = writeln!(out, "        {{");
            let _ = writeln!(
                out,
                "            let expected_vec = [{}];",
                elems.join(", ")
            );
            let _ = writeln!(
                out,
                "            assert_eq!({got_expr}.len(), expected_vec.len(), \"{ctx} length\");"
            );
            let _ = writeln!(
                out,
                "            for (idx, (&g, &e)) in {got_expr}.iter().zip(expected_vec.iter()).enumerate() {{"
            );
            let _ = writeln!(
                out,
                "                assert_close(g, e, {rtol_lit}, {atol_lit}, &format!(\"{ctx}[{{idx}}]\"));"
            );
            let _ = writeln!(out, "            }}");
            let _ = writeln!(out, "        }}");
        }
        (IrType::VecF64, TracedValue::MatF64 { data, .. }) => {
            // R sometimes returns an n x 1 matrix for `X %*% beta` where Rust returns Vec<f64>.
            let elems: Vec<String> = data.iter().map(|v| format_f64_lit(v.0)).collect();
            let _ = writeln!(out, "        {{");
            let _ = writeln!(
                out,
                "            let expected_vec = [{}];",
                elems.join(", ")
            );
            let _ = writeln!(
                out,
                "            assert_eq!({got_expr}.len(), expected_vec.len(), \"{ctx} length\");"
            );
            let _ = writeln!(
                out,
                "            for (idx, (&g, &e)) in {got_expr}.iter().zip(expected_vec.iter()).enumerate() {{"
            );
            let _ = writeln!(
                out,
                "                assert_close(g, e, {rtol_lit}, {atol_lit}, &format!(\"{ctx}[{{idx}}]\"));"
            );
            let _ = writeln!(out, "            }}");
            let _ = writeln!(out, "        }}");
        }
        (IrType::VecF64, TracedValue::ScalarF64 { value }) => {
            let _ = writeln!(out, "        assert_eq!({got_expr}.len(), 1);");
            let _ = writeln!(
                out,
                "        assert_close({got_expr}[0], {}, {rtol_lit}, {atol_lit}, {ctx:?});",
                format_f64_lit(value.0)
            );
        }
        (IrType::VecI64, TracedValue::VecI64 { values, .. }) => {
            let elems: Vec<String> = values.iter().map(|v| format!("{v}_i64")).collect();
            let _ = writeln!(
                out,
                "        assert_eq!({got_expr}.as_slice(), &[{}], {ctx:?});",
                elems.join(", ")
            );
        }
        (IrType::VecBool, TracedValue::VecBool { values, .. }) => {
            let elems: Vec<String> = values.iter().map(ToString::to_string).collect();
            let _ = writeln!(
                out,
                "        assert_eq!({got_expr}.as_slice(), &[{}], {ctx:?});",
                elems.join(", ")
            );
        }
        (IrType::MatF64, TracedValue::MatF64 { nrow, ncol, data }) => {
            let elems: Vec<String> = data.iter().map(|v| format_f64_lit(v.0)).collect();
            let _ = writeln!(out, "        {{");
            let _ = writeln!(
                out,
                "            assert_eq!(({got_expr}.nrows(), {got_expr}.ncols()), ({nrow}, {ncol}), \"{ctx} shape\");"
            );
            let _ = writeln!(
                out,
                "            let expected_mat = [{}];",
                elems.join(", ")
            );
            let _ = writeln!(out, "            for j in 0..{ncol} {{");
            let _ = writeln!(out, "                for i in 0..{nrow} {{");
            let _ = writeln!(
                out,
                "                    assert_close({got_expr}[(i, j)], expected_mat[j * {nrow} + i], {rtol_lit}, {atol_lit}, &format!(\"{ctx}[{{i}},{{j}}]\"));"
            );
            let _ = writeln!(out, "                }}");
            let _ = writeln!(out, "            }}");
            let _ = writeln!(out, "        }}");
        }
        (IrType::Struct(sname), TracedValue::ListStruct { fields }) => {
            if let Some(st) = structs_map.get(sname.as_str()) {
                for (rust_f, orig_f, fty) in &st.fields {
                    if let Some(exp_val) = fields.get(orig_f) {
                        let sub_got = format!("{got_expr}.{rust_f}");
                        let sub_ctx = format!("{ctx}.{orig_f}");
                        emit_traced_assertions(
                            out,
                            &sub_got,
                            fty,
                            exp_val,
                            structs_map,
                            rtol,
                            atol,
                            &sub_ctx,
                        );
                    }
                }
            }
        }
        _ => {}
    }
}

// =============================================================================
// Opt-in `so-infer` Composable Inference & ResamplingPlan Adapter Codegen
// =============================================================================

#[derive(Debug, Clone)]
enum InferPathA {
    Scalar {
        est_field: String,
        contrib_field: String,
    },
    MultiCoef {
        coef_field: String,
        contrib_field: String,
    },
}

#[derive(Debug, Clone)]
enum InferPathB {
    DirectScalar,
    StructScalar { est_field: String },
    StructCoef { coef_field: String },
}

#[derive(Debug, Clone)]
struct InferAdapterPlan {
    func_idx: usize,
    obs_param_indices: Vec<usize>,
    obs_len: usize,
    smoke_call_idx: usize,
    path_a: Option<InferPathA>,
    path_b: Option<InferPathB>,
}

fn is_obs_param_type(ty: &IrType) -> bool {
    matches!(
        ty,
        IrType::MatF64 | IrType::VecF64 | IrType::VecI64 | IrType::VecBool
    )
}

fn traced_obs_len(ty: &IrType, tv: &TracedValue) -> Option<usize> {
    match (ty, tv) {
        (IrType::MatF64, TracedValue::MatF64 { nrow, .. }) => Some(*nrow),
        (IrType::VecF64 | IrType::VecI64, TracedValue::VecF64 { values, .. }) => Some(values.len()),
        (IrType::VecF64 | IrType::VecI64, TracedValue::VecI64 { values, .. }) => Some(values.len()),
        (IrType::VecBool, TracedValue::VecBool { values, .. }) => Some(values.len()),
        (
            IrType::VecF64 | IrType::VecI64,
            TracedValue::ScalarF64 { .. } | TracedValue::ScalarI64 { .. },
        )
        | (IrType::VecBool, TracedValue::ScalarBool { .. }) => Some(1),
        _ => None,
    }
}

fn find_struct_field(st: &IrStruct, target_name: &str, expected_ty: &IrType) -> Option<String> {
    st.fields.iter().find_map(|(rust_f, orig_f, fty)| {
        if (orig_f == target_name || rust_f == target_name) && fty == expected_ty {
            Some(rust_f.clone())
        } else {
            None
        }
    })
}

fn infer_call_obs_len(func: &IrFunction, call: &TracedCall) -> Option<usize> {
    if func.params.iter().any(|p| p.ty == IrType::MatF64) {
        for param in &func.params {
            if param.ty == IrType::MatF64
                && let Some(tv) = call.args.get(&param.r_name)
                && let Some(nr) = traced_obs_len(&param.ty, tv)
            {
                return (nr >= 2).then_some(nr);
            }
        }
        return None;
    }
    for param in &func.params {
        if is_obs_param_type(&param.ty)
            && let Some(tv) = call.args.get(&param.r_name)
            && let Some(len) = traced_obs_len(&param.ty, tv)
            && len >= 2
        {
            return Some(len);
        }
    }
    None
}

struct ResolvedObsParams {
    indices: Vec<usize>,
    obs_len: usize,
    smoke_call_idx: usize,
}

fn resolve_func_obs_params(
    func: &IrFunction,
    calls: &[&TracedCall],
    explicit: Option<&[String]>,
    filename: &str,
    source: &str,
) -> Result<Option<ResolvedObsParams>, Vec<SoR2Diagnostic>> {
    // Reject nullable `Option<_>` parameters explicitly: resampling cannot safely guess whether
    // an optional vector/matrix argument is row-indexed across `NULL` and non-`NULL` calls.
    let mut option_errs = Vec::new();
    for param in &func.params {
        if matches!(param.ty, IrType::Option(_)) {
            option_errs.push(SoR2Diagnostic::new(
                DiagnosticCode::E004,
                format!(
                    "`--infer-adapter` does not support nullable `Option<_>` parameter `{}` on `{}`",
                    param.r_name, func.r_name
                ),
                filename,
                param.span,
                source,
                Some(
                    "Use a non-nullable signature (pass explicit non-NULL inputs across traced calls) when enabling `--infer-adapter`."
                        .to_owned(),
                ),
            ));
        }
    }
    if !option_errs.is_empty() {
        return Err(option_errs);
    }

    if let Some(names) = explicit {
        if names.is_empty() {
            return Err(vec![SoR2Diagnostic::new(
                DiagnosticCode::E004,
                "--infer-obs-param list cannot be empty when specified",
                filename,
                func.span,
                source,
                Some(
                    "Provide at least one row-indexed parameter name or omit --infer-obs-param."
                        .to_owned(),
                ),
            )]);
        }
        let mut indices = Vec::with_capacity(names.len());
        let mut param_errs = Vec::new();
        for raw_name in names {
            let Some((p_idx, param)) = func
                .params
                .iter()
                .enumerate()
                .find(|(_, p)| p.r_name == *raw_name || p.rust_name == *raw_name)
            else {
                param_errs.push(SoR2Diagnostic::new(
                    DiagnosticCode::E004,
                    format!(
                        "--infer-obs-param `{raw_name}` does not match any parameter of `{}`",
                        func.r_name
                    ),
                    filename,
                    func.span,
                    source,
                    Some(format!(
                        "Available parameters on `{}`: {}",
                        func.r_name,
                        func.params
                            .iter()
                            .map(|p| p.r_name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )),
                ));
                continue;
            };
            if !is_obs_param_type(&param.ty) {
                param_errs.push(SoR2Diagnostic::new(
                    DiagnosticCode::E004,
                    format!(
                        "--infer-obs-param `{raw_name}` on `{}` has non-observation type `{:?}` (expected MatF64, VecF64, VecI64, or VecBool)",
                        func.r_name, param.ty
                    ),
                    filename,
                    param.span,
                    source,
                    Some("Specify only row-indexed matrix/vector inputs with --infer-obs-param.".to_owned()),
                ));
                continue;
            }
            if !indices.contains(&p_idx) {
                indices.push(p_idx);
            }
        }
        if !param_errs.is_empty() {
            return Err(param_errs);
        }

        let mut best_call: Option<(usize, usize)> = None; // (obs_len, call_idx)
        let mut last_errs: Vec<SoR2Diagnostic> = Vec::new();
        for (call_idx, call) in calls.iter().enumerate() {
            let mut common_m: Option<usize> = None;
            let mut call_errs = Vec::new();
            for &p_idx in &indices {
                let param = &func.params[p_idx];
                let obs_len = call
                    .args
                    .get(&param.r_name)
                    .and_then(|tv| traced_obs_len(&param.ty, tv));
                let Some(len) = obs_len else {
                    call_errs.push(SoR2Diagnostic::new(
                        DiagnosticCode::E004,
                        format!(
                            "--infer-obs-param `{}` on `{}` lacks a traced matrix/vector length in TraceArtifact",
                            param.r_name, func.r_name
                        ),
                        filename,
                        param.span,
                        source,
                        Some("Ensure the example trace passes an observation matrix or vector for this parameter.".to_owned()),
                    ));
                    continue;
                };
                if let Some(m) = common_m {
                    if len != m {
                        return Err(vec![SoR2Diagnostic::new(
                            DiagnosticCode::E004,
                            format!(
                                "--infer-obs-param `{}` on `{}` has traced length {len}, mismatching earlier observation count {m}",
                                param.r_name, func.r_name
                            ),
                            filename,
                            param.span,
                            source,
                            Some("All --infer-obs-param inputs must share the same observation count m.".to_owned()),
                        )]);
                    }
                } else {
                    common_m = Some(len);
                }
            }
            if call_errs.is_empty()
                && let Some(m_k) = common_m
            {
                if m_k >= 2 {
                    if best_call.is_none_or(|(best_m, _)| m_k > best_m) {
                        best_call = Some((m_k, call_idx));
                    }
                } else {
                    last_errs.push(SoR2Diagnostic::new(
                        DiagnosticCode::E004,
                        format!(
                            "--infer-obs-param inputs on `{}` have traced observation count {m_k} < 2",
                            func.r_name
                        ),
                        filename,
                        func.span,
                        source,
                        Some("so-infer adapters require at least m >= 2 observations.".to_owned()),
                    ));
                }
            } else {
                last_errs = call_errs;
            }
        }
        if let Some((obs_len, smoke_call_idx)) = best_call {
            return Ok(Some(ResolvedObsParams {
                indices,
                obs_len,
                smoke_call_idx,
            }));
        }
        return Err(if last_errs.is_empty() {
            vec![SoR2Diagnostic::new(
                DiagnosticCode::E004,
                format!(
                    "--infer-obs-param inputs on `{}` had no traced call with m >= 2 observations",
                    func.r_name
                ),
                filename,
                func.span,
                source,
                Some("Provide a traced call with m >= 2 observations.".to_owned()),
            )]
        } else {
            last_errs
        });
    }

    // Automatic deterministic inference across ALL traced calls with `m_k >= 2`:
    // intersect row-indexed parameters across multi-call traces (automatically disambiguating
    // square `m == p` calls against larger `m > p` calls) and select the largest-`m` call for
    // `smoke_call_idx` (ties broken by earliest call index).
    let mut best_call: Option<(usize, usize)> = None;
    let mut intersected: Option<Vec<usize>> = None;
    for (call_idx, call) in calls.iter().enumerate() {
        let Some(m_k) = infer_call_obs_len(func, call) else {
            continue;
        };
        let call_indices: Vec<usize> = func
            .params
            .iter()
            .enumerate()
            .filter_map(|(idx, param)| {
                if is_obs_param_type(&param.ty)
                    && let Some(tv) = call.args.get(&param.r_name)
                    && traced_obs_len(&param.ty, tv) == Some(m_k)
                {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();
        if best_call.is_none_or(|(best_m, _)| m_k > best_m) {
            best_call = Some((m_k, call_idx));
        }
        match &mut intersected {
            None => intersected = Some(call_indices),
            Some(acc) => acc.retain(|idx| call_indices.contains(idx)),
        }
    }

    match (best_call, intersected) {
        (Some((obs_len, smoke_call_idx)), Some(indices)) if !indices.is_empty() => {
            Ok(Some(ResolvedObsParams {
                indices,
                obs_len,
                smoke_call_idx,
            }))
        }
        _ => Ok(None),
    }
}

fn plan_infer_adapters(
    module: &IrModule,
    source: &str,
    trace: &TraceArtifact,
    cfg: &CodegenConfig,
) -> Result<Vec<InferAdapterPlan>, Vec<SoR2Diagnostic>> {
    let structs_map: HashMap<&str, &IrStruct> = module
        .structs
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();

    let mut plans = Vec::new();
    let mut explicit_errors = Vec::new();
    let traced_fn_count = module
        .functions
        .iter()
        .filter(|f| !trace.calls_for(&f.r_name).is_empty())
        .count();

    for (func_idx, func) in module.functions.iter().enumerate() {
        let calls = trace.calls_for(&func.r_name);
        if calls.is_empty() {
            continue;
        }
        let obs_res = resolve_func_obs_params(
            func,
            &calls,
            cfg.infer_obs_params.as_deref(),
            &module.filename,
            source,
        );
        let ResolvedObsParams {
            indices: obs_param_indices,
            obs_len,
            smoke_call_idx,
        } = match obs_res {
            Ok(Some(resolved)) => resolved,
            Ok(None) => continue,
            Err(errs) => {
                if traced_fn_count <= 1 {
                    return Err(errs);
                }
                explicit_errors.extend(errs);
                continue;
            }
        };

        let path_a = match &func.return_ty {
            IrType::Struct(sname) => structs_map.get(sname.as_str()).and_then(|st| {
                if let (Some(est_field), Some(contrib_field)) = (
                    find_struct_field(st, "estimate", &IrType::ScalarF64),
                    find_struct_field(st, "contributions", &IrType::VecF64),
                ) {
                    Some(InferPathA::Scalar {
                        est_field,
                        contrib_field,
                    })
                } else if let (Some(coef_field), Some(contrib_field)) = (
                    find_struct_field(st, "coef", &IrType::VecF64),
                    find_struct_field(st, "contributions", &IrType::MatF64),
                ) {
                    Some(InferPathA::MultiCoef {
                        coef_field,
                        contrib_field,
                    })
                } else {
                    None
                }
            }),
            _ => None,
        };

        let path_b = match &func.return_ty {
            IrType::ScalarF64 => Some(InferPathB::DirectScalar),
            IrType::Struct(sname) => structs_map.get(sname.as_str()).and_then(|st| {
                find_struct_field(st, "estimate", &IrType::ScalarF64)
                    .map(|est_field| InferPathB::StructScalar { est_field })
                    .or_else(|| {
                        find_struct_field(st, "coef", &IrType::VecF64)
                            .map(|coef_field| InferPathB::StructCoef { coef_field })
                    })
            }),
            _ => None,
        };

        if path_a.is_some() || path_b.is_some() {
            plans.push(InferAdapterPlan {
                func_idx,
                obs_param_indices,
                obs_len,
                smoke_call_idx,
                path_a,
                path_b,
            });
        }
    }

    if !plans.is_empty() {
        return Ok(plans);
    }
    if !explicit_errors.is_empty() {
        return Err(explicit_errors);
    }

    let first_span = module
        .functions
        .first()
        .map_or_else(Span::synthetic, |f| f.span);
    Err(vec![SoR2Diagnostic::new(
        DiagnosticCode::E004,
        format!(
            "`--infer-adapter` could not generate any `so-infer` adapter for `{}`: no traced function has both row-indexed observation inputs (m >= 2) and a supported return schema",
            module.filename
        ),
        &module.filename,
        first_span,
        source,
        Some(
            "Provide a traced function with at least one MatF64/Vec* observation input (m >= 2) returning `f64`, `list(estimate = ..., [contributions = ...])`, or `list(coef = ..., [contributions = ...])`."
                .to_owned(),
        ),
    )])
}

/// Validate `--infer-adapter` eligibility during [`crate::compile_r_to_rust`], returning
/// structured [`SoR2Diagnostic`] errors if `--infer-obs-param` is invalid or zero functions qualify.
pub(crate) fn validate_infer_adapters(
    module: &IrModule,
    source: &str,
    trace: &TraceArtifact,
    cfg: &CodegenConfig,
) -> Result<(), Vec<SoR2Diagnostic>> {
    let _ = plan_infer_adapters(module, source, trace, cfg)?;
    Ok(())
}

fn non_colliding_name(func: &IrFunction, preferred: &str, fallback: &str) -> String {
    if func.params.iter().any(|p| p.rust_name == preferred) {
        fallback.to_owned()
    } else {
        preferred.to_owned()
    }
}

fn emit_obs_len_checks(
    out: &mut String,
    func: &IrFunction,
    obs_indices: &[usize],
    len_var: &str,
    ctx_prefix: &str,
) {
    for &idx in obs_indices {
        let p = &func.params[idx];
        match p.ty {
            IrType::MatF64 => {
                let _ = writeln!(out, "    if {}.nrows() != {len_var} {{", p.rust_name);
                let _ = writeln!(
                    out,
                    "        return Err(so_core::SoError::DimensionMismatch {{ context: \"{ctx_prefix} {} rows\".to_owned(), expected: {len_var}, actual: {}.nrows() }});",
                    p.rust_name, p.rust_name
                );
                let _ = writeln!(out, "    }}");
            }
            IrType::VecF64 | IrType::VecI64 | IrType::VecBool => {
                let _ = writeln!(out, "    if {}.len() != {len_var} {{", p.rust_name);
                let _ = writeln!(
                    out,
                    "        return Err(so_core::SoError::DimensionMismatch {{ context: \"{ctx_prefix} {} len\".to_owned(), expected: {len_var}, actual: {}.len() }});",
                    p.rust_name, p.rust_name
                );
                let _ = writeln!(out, "    }}");
            }
            _ => {}
        }
    }
}

fn emit_gathered_call_args(
    out: &mut String,
    func: &IrFunction,
    obs_set: &HashSet<usize>,
    idx_vec_var: &str,
    var_prefix: &str,
    indent: &str,
) -> String {
    let mut args = Vec::with_capacity(func.params.len());
    for (p_idx, p) in func.params.iter().enumerate() {
        if obs_set.contains(&p_idx) {
            let local_var = format!("{var_prefix}_{}", p.rust_name);
            match p.ty {
                IrType::MatF64 => {
                    let _ = writeln!(
                        out,
                        "{indent}let {local_var} = so_linalg::Mat::from_fn({idx_vec_var}.len(), {}.ncols(), |__r, __c| {}[({idx_vec_var}[__r], __c)]);",
                        p.rust_name, p.rust_name
                    );
                    args.push(format!("{local_var}.as_ref()"));
                }
                IrType::VecF64 => {
                    let _ = writeln!(
                        out,
                        "{indent}let {local_var}: Vec<f64> = {idx_vec_var}.iter().map(|&__r| {}[__r]).collect();",
                        p.rust_name
                    );
                    args.push(format!("&{local_var}"));
                }
                IrType::VecI64 => {
                    let _ = writeln!(
                        out,
                        "{indent}let {local_var}: Vec<i64> = {idx_vec_var}.iter().map(|&__r| {}[__r]).collect();",
                        p.rust_name
                    );
                    args.push(format!("&{local_var}"));
                }
                IrType::VecBool => {
                    let _ = writeln!(
                        out,
                        "{indent}let {local_var}: Vec<bool> = {idx_vec_var}.iter().map(|&__r| {}[__r]).collect();",
                        p.rust_name
                    );
                    args.push(format!("&{local_var}"));
                }
                _ => args.push(p.rust_name.clone()),
            }
        } else {
            args.push(p.rust_name.clone());
        }
    }
    args.join(", ")
}

fn emit_infer_adapter(
    out: &mut String,
    module: &IrModule,
    cfg: &CodegenConfig,
    plan: &InferAdapterPlan,
) {
    let func = &module.functions[plan.func_idx];
    let params_sig: Vec<String> = func
        .params
        .iter()
        .map(|p| format!("{}: {}", p.rust_name, rust_param_type(&p.ty)))
        .collect();
    let params_fwd: Vec<String> = func.params.iter().map(|p| p.rust_name.clone()).collect();
    let obs_set: HashSet<usize> = plan.obs_param_indices.iter().copied().collect();

    // Path A: First-order composable `so_infer::Estimate` wrapper (only when explicit `contributions` exists).
    if let Some(path_a) = &plan.path_a {
        let rows_arg = non_colliding_name(func, "rows", "so_infer_rows");
        match path_a {
            InferPathA::Scalar {
                est_field,
                contrib_field,
            } => {
                let adapter_name = format!("{}_estimate", func.rust_name);
                let _ = writeln!(
                    out,
                    "/// Composable `so-infer` [`so_infer::Estimate`] adapter for [`{}`].",
                    func.rust_name
                );
                let _ = writeln!(out, "///");
                let _ = writeln!(out, "/// # Errors");
                let _ = writeln!(out, "///");
                let _ = writeln!(
                    out,
                    "/// Returns [`so_core::SoError::DimensionMismatch`] on row-count mismatch or propagates estimator and [`so_infer::Estimate::from_contributions`] errors."
                );
                let _ = writeln!(
                    out,
                    "pub fn {adapter_name}({rows_arg}: &so_infer::Rows, {}) -> so_core::SoResult<so_infer::Estimate> {{",
                    params_sig.join(", ")
                );
                let _ = writeln!(out, "    let __m = {rows_arg}.len();");
                emit_obs_len_checks(out, func, &plan.obs_param_indices, "__m", &adapter_name);
                let _ = writeln!(
                    out,
                    "    let __out = {}({})?;",
                    func.rust_name,
                    params_fwd.join(", ")
                );
                let _ = writeln!(
                    out,
                    "    so_infer::Estimate::from_contributions({rows_arg}, __out.{est_field}, &__out.{contrib_field}, \"{}:{}\")",
                    cfg.module_name, func.rust_name
                );
                let _ = writeln!(out, "}}");
                let _ = writeln!(out);
            }
            InferPathA::MultiCoef {
                coef_field,
                contrib_field,
            } => {
                let adapter_name = format!("{}_estimate_coef", func.rust_name);
                let coef_idx_arg = non_colliding_name(func, "coef_index", "so_infer_coef_index");
                let _ = writeln!(
                    out,
                    "/// Composable `so-infer` [`so_infer::Estimate`] adapter for coefficient `{coef_idx_arg}` of [`{}`].",
                    func.rust_name
                );
                let _ = writeln!(out, "///");
                let _ = writeln!(out, "/// # Errors");
                let _ = writeln!(out, "///");
                let _ = writeln!(
                    out,
                    "/// Returns [`so_core::SoError::InvalidInput`] if `{coef_idx_arg}` is out of bounds, [`so_core::SoError::DimensionMismatch`] on shape mismatch, or propagates estimator and [`so_infer::Estimate::from_contributions`] errors."
                );
                let _ = writeln!(
                    out,
                    "pub fn {adapter_name}({rows_arg}: &so_infer::Rows, {}, {coef_idx_arg}: usize) -> so_core::SoResult<so_infer::Estimate> {{",
                    params_sig.join(", ")
                );
                let _ = writeln!(out, "    let __m = {rows_arg}.len();");
                emit_obs_len_checks(out, func, &plan.obs_param_indices, "__m", &adapter_name);
                let _ = writeln!(
                    out,
                    "    let __out = {}({})?;",
                    func.rust_name,
                    params_fwd.join(", ")
                );
                let _ = writeln!(out, "    let __p = __out.{coef_field}.len();");
                let _ = writeln!(out, "    if {coef_idx_arg} >= __p {{");
                let _ = writeln!(
                    out,
                    "        return Err(so_core::SoError::InvalidInput(format!(\"{adapter_name}: coef_index {{{coef_idx_arg}}} out of bounds for {{__p}} coefficient(s)\")));"
                );
                let _ = writeln!(out, "    }}");
                let _ = writeln!(out, "    if __out.{contrib_field}.nrows() != __m {{");
                let _ = writeln!(
                    out,
                    "        return Err(so_core::SoError::DimensionMismatch {{ context: \"{adapter_name} contributions rows\".to_owned(), expected: __m, actual: __out.{contrib_field}.nrows() }});"
                );
                let _ = writeln!(out, "    }}");
                let _ = writeln!(out, "    if __out.{contrib_field}.ncols() != __p {{");
                let _ = writeln!(
                    out,
                    "        return Err(so_core::SoError::DimensionMismatch {{ context: \"{adapter_name} contributions cols\".to_owned(), expected: __p, actual: __out.{contrib_field}.ncols() }});"
                );
                let _ = writeln!(out, "    }}");
                let _ = writeln!(
                    out,
                    "    so_core::validate_finite_slice(\"{coef_field}\", &__out.{coef_field})?;"
                );
                let _ = writeln!(
                    out,
                    "    so_linalg::validate_finite_mat(\"{contrib_field}\", __out.{contrib_field}.as_ref())?;"
                );
                let _ = writeln!(out, "    let mut __signed = Vec::with_capacity(__m);");
                let _ = writeln!(out, "    for __i in 0..__m {{");
                let _ = writeln!(
                    out,
                    "        __signed.push(__out.{contrib_field}[(__i, {coef_idx_arg})]);"
                );
                let _ = writeln!(out, "    }}");
                let _ = writeln!(
                    out,
                    "    so_infer::Estimate::from_contributions({rows_arg}, __out.{coef_field}[{coef_idx_arg}], &__signed, format!(\"{}:{}[{{{coef_idx_arg}}}]\") )",
                    cfg.module_name, func.rust_name
                );
                let _ = writeln!(out, "}}");
                let _ = writeln!(out);
            }
        }
    }

    // Path B: Paired `so_infer::ResamplingPlan` bootstrap wrapper with centered LOO/LOCO jackknife deltas.
    if let Some(path_b) = &plan.path_b {
        let adapter_name = format!("{}_bootstrap_with_plan", func.rust_name);
        let plan_arg = non_colliding_name(func, "plan", "so_infer_plan");
        let is_joint = matches!(path_b, InferPathB::StructCoef { .. });
        let ret_ty = if is_joint {
            "so_infer::BootstrapJointEstimate"
        } else {
            "so_infer::BootstrapEstimate"
        };

        let _ = writeln!(
            out,
            "/// Paired `so-infer` [`so_infer::ResamplingPlan`] bootstrap adapter for [`{}`].",
            func.rust_name
        );
        let _ = writeln!(out, "///");
        let _ = writeln!(out, "/// # Errors");
        let _ = writeln!(out, "///");
        let _ = writeln!(
            out,
            "/// Returns [`so_core::SoError::DimensionMismatch`] on row-count mismatch, or propagates the deterministic smallest-index failing replicate error."
        );
        let _ = writeln!(
            out,
            "pub fn {adapter_name}({plan_arg}: &so_infer::ResamplingPlan, {}) -> so_core::SoResult<{ret_ty}> {{",
            params_sig.join(", ")
        );
        let _ = writeln!(out, "    let __m = {plan_arg}.n_units();");
        emit_obs_len_checks(out, func, &plan.obs_param_indices, "__m", &adapter_name);

        let extract_expr = |call_str: &str| -> String {
            match path_b {
                InferPathB::DirectScalar => call_str.to_owned(),
                InferPathB::StructScalar { est_field } => format!("({call_str}).{est_field}"),
                InferPathB::StructCoef { coef_field } => format!("({call_str}).{coef_field}"),
            }
        };

        let full_call = format!("{}({})?", func.rust_name, params_fwd.join(", "));
        let _ = writeln!(out, "    let __theta_hat = {};", extract_expr(&full_call));
        if is_joint {
            let _ = writeln!(out, "    let __p = __theta_hat.len();");
            let _ = writeln!(out, "    if __p == 0 {{");
            let _ = writeln!(
                out,
                "        return Err(so_core::SoError::InvalidInput(\"{adapter_name}: estimator returned empty coefficient vector\".to_owned()));"
            );
            let _ = writeln!(out, "    }}");
        }

        let _ = writeln!(out, "    let __n_boot = {plan_arg}.n_replicates();");
        let _ = writeln!(
            out,
            "    let mut __idx_buf: Vec<usize> = Vec::with_capacity(__m);"
        );
        if is_joint {
            let _ = writeln!(
                out,
                "    let mut __reps_flat: Vec<f64> = Vec::with_capacity(__n_boot * __p);"
            );
        } else {
            let _ = writeln!(
                out,
                "    let mut __replicates: Vec<f64> = Vec::with_capacity(__n_boot);"
            );
        }

        let _ = writeln!(out, "    for __b in 0..__n_boot {{");
        let _ = writeln!(
            out,
            "        {plan_arg}.draw_replicate_indices(__b, &mut __idx_buf)?;"
        );
        let boot_args =
            emit_gathered_call_args(out, func, &obs_set, "__idx_buf", "__boot", "        ");
        let boot_call = format!("{}({boot_args})?", func.rust_name);
        let _ = writeln!(out, "        let __rep = {};", extract_expr(&boot_call));
        if is_joint {
            let _ = writeln!(out, "        if __rep.len() != __p {{");
            let _ = writeln!(
                out,
                "            return Err(so_core::SoError::DimensionMismatch {{ context: format!(\"{adapter_name} replicate {{__b}} coef len\"), expected: __p, actual: __rep.len() }});"
            );
            let _ = writeln!(out, "        }}");
            let _ = writeln!(out, "        __reps_flat.extend_from_slice(&__rep);");
        } else {
            let _ = writeln!(out, "        __replicates.push(__rep);");
        }
        let _ = writeln!(out, "    }}");

        // Centered LOO (`IidUnits`) / LOCO (`OneWayCluster`, G >= 3) jackknife deltas.
        let _ = writeln!(
            out,
            "    let __jackknife_deltas = match {plan_arg}.scheme() {{"
        );
        let _ = writeln!(out, "        so_infer::ResamplingScheme::IidUnits => {{");
        let cap_iid = if is_joint { "__m * __p" } else { "__m" };
        let _ = writeln!(
            out,
            "            let mut __deltas = Vec::with_capacity({cap_iid});"
        );
        let _ = writeln!(
            out,
            "            let mut __sub_idx = Vec::with_capacity(__m.saturating_sub(1));"
        );
        let _ = writeln!(out, "            let mut __jk_ok = true;");
        let _ = writeln!(out, "            for __drop_u in 0..__m {{");
        let _ = writeln!(out, "                __sub_idx.clear();");
        let _ = writeln!(out, "                for __r in 0..__m {{");
        let _ = writeln!(out, "                    if __r != __drop_u {{");
        let _ = writeln!(out, "                        __sub_idx.push(__r);");
        let _ = writeln!(out, "                    }}");
        let _ = writeln!(out, "                }}");
        let jk_iid_args =
            emit_gathered_call_args(out, func, &obs_set, "__sub_idx", "__jk", "                ");
        emit_jk_delta_update(out, func, path_b, &jk_iid_args, "                ");
        let _ = writeln!(out, "                if !__jk_ok {{ break; }}");
        let _ = writeln!(out, "            }}");
        let _ = writeln!(
            out,
            "            if __jk_ok {{ Some(__deltas) }} else {{ None }}"
        );
        let _ = writeln!(out, "        }}");

        let _ = writeln!(
            out,
            "        so_infer::ResamplingScheme::OneWayCluster => {{"
        );
        let _ = writeln!(
            out,
            "            if let Some(__g_cnt) = {plan_arg}.jackknife_units() {{"
        );
        let cap_loco = if is_joint { "__g_cnt * __p" } else { "__g_cnt" };
        let _ = writeln!(
            out,
            "                let mut __deltas = Vec::with_capacity({cap_loco});"
        );
        let _ = writeln!(out, "                let mut __keep = vec![true; __m];");
        let _ = writeln!(
            out,
            "                let mut __sub_idx = Vec::with_capacity(__m);"
        );
        let _ = writeln!(out, "                let mut __jk_ok = true;");
        let _ = writeln!(out, "                for __drop_g in 0..__g_cnt {{");
        let _ = writeln!(
            out,
            "                    let Some(__members) = {plan_arg}.cluster_members(__drop_g) else {{ __jk_ok = false; break; }};"
        );
        let _ = writeln!(
            out,
            "                    for &__r in __members {{ __keep[__r] = false; }}"
        );
        let _ = writeln!(out, "                    __sub_idx.clear();");
        let _ = writeln!(
            out,
            "                    for (__r, &__kept) in __keep.iter().enumerate() {{ if __kept {{ __sub_idx.push(__r); }} }}"
        );
        let _ = writeln!(
            out,
            "                    for &__r in __members {{ __keep[__r] = true; }}"
        );
        let _ = writeln!(
            out,
            "                    if __sub_idx.is_empty() {{ __jk_ok = false; break; }}"
        );
        let jk_loco_args = emit_gathered_call_args(
            out,
            func,
            &obs_set,
            "__sub_idx",
            "__jk",
            "                    ",
        );
        emit_jk_delta_update(out, func, path_b, &jk_loco_args, "                    ");
        let _ = writeln!(out, "                    if !__jk_ok {{ break; }}");
        let _ = writeln!(out, "                }}");
        let _ = writeln!(
            out,
            "                if __jk_ok {{ Some(__deltas) }} else {{ None }}"
        );
        let _ = writeln!(out, "            }} else {{");
        let _ = writeln!(out, "                None");
        let _ = writeln!(out, "            }}");
        let _ = writeln!(out, "        }}");
        let _ = writeln!(
            out,
            "        so_infer::ResamplingScheme::TimeBlock(_) | so_infer::ResamplingScheme::PanelTimeBlock(_) => None,"
        );
        let _ = writeln!(out, "    }};");

        if is_joint {
            let _ = writeln!(
                out,
                "    so_infer::BootstrapJointEstimate::from_replicates_with_deltas({plan_arg}.clone(), __theta_hat, __reps_flat, __jackknife_deltas, None)"
            );
        } else {
            let _ = writeln!(
                out,
                "    so_infer::BootstrapEstimate::from_replicates_with_deltas({plan_arg}.clone(), __theta_hat, __replicates, __jackknife_deltas)"
            );
        }
        let _ = writeln!(out, "}}");
        let _ = writeln!(out);
    }
}

fn emit_jk_delta_update(
    out: &mut String,
    func: &IrFunction,
    path_b: &InferPathB,
    jk_args: &str,
    indent: &str,
) {
    let _ = writeln!(out, "{indent}match {}({jk_args}) {{", func.rust_name);
    match path_b {
        InferPathB::DirectScalar => {
            let _ = writeln!(out, "{indent}    Ok(__v) => {{");
            let _ = writeln!(out, "{indent}        let __d = __v - __theta_hat;");
            let _ = writeln!(
                out,
                "{indent}        if __d.is_finite() {{ __deltas.push(__d); }} else {{ __jk_ok = false; }}"
            );
            let _ = writeln!(out, "{indent}    }}");
        }
        InferPathB::StructScalar { est_field } => {
            let _ = writeln!(out, "{indent}    Ok(__out) => {{");
            let _ = writeln!(
                out,
                "{indent}        let __d = __out.{est_field} - __theta_hat;"
            );
            let _ = writeln!(
                out,
                "{indent}        if __d.is_finite() {{ __deltas.push(__d); }} else {{ __jk_ok = false; }}"
            );
            let _ = writeln!(out, "{indent}    }}");
        }
        InferPathB::StructCoef { coef_field } => {
            let _ = writeln!(
                out,
                "{indent}    Ok(__out) if __out.{coef_field}.len() == __p => {{"
            );
            let _ = writeln!(out, "{indent}        for __j in 0..__p {{");
            let _ = writeln!(
                out,
                "{indent}            let __d = __out.{coef_field}[__j] - __theta_hat[__j];"
            );
            let _ = writeln!(
                out,
                "{indent}            if __d.is_finite() {{ __deltas.push(__d); }} else {{ __jk_ok = false; break; }}"
            );
            let _ = writeln!(out, "{indent}        }}");
            let _ = writeln!(out, "{indent}    }}");
        }
    }
    let _ = writeln!(out, "{indent}    _ => {{ __jk_ok = false; }}");
    let _ = writeln!(out, "{indent}}}");
}

fn emit_infer_adapter_smoke_tests(
    out: &mut String,
    module: &IrModule,
    trace: &TraceArtifact,
    cfg: &CodegenConfig,
    infer_plans: &[InferAdapterPlan],
) {
    for (plan_idx, plan) in infer_plans.iter().enumerate() {
        let func = &module.functions[plan.func_idx];
        let calls = trace.calls_for(&func.r_name);
        let Some(smoke_call) = calls.get(plan.smoke_call_idx).copied() else {
            continue;
        };
        let test_name = if plan_idx == 0 {
            "oracle_so_infer_adapter_smoke".to_owned()
        } else {
            format!("oracle_so_infer_adapter_smoke_{}", func.rust_name)
        };
        let _ = writeln!(out, "    #[test]");
        let _ = writeln!(out, "    fn {test_name}() -> so_core::SoResult<()> {{");
        let mut call_args = Vec::with_capacity(func.params.len());
        for param in &func.params {
            let arg_var = format!("arg_{}", param.rust_name);
            if let Some(tv) = smoke_call.args.get(&param.r_name) {
                emit_traced_binding(out, &arg_var, &param.ty, tv);
            } else {
                emit_default_binding(out, &arg_var, &param.ty);
            }
            match param.ty {
                IrType::MatF64 => call_args.push(arg_var),
                IrType::VecF64 | IrType::VecI64 | IrType::VecBool => {
                    call_args.push(format!("&{arg_var}"));
                }
                IrType::ScalarStr | IrType::Formula => {
                    call_args.push(format!("{arg_var}.as_str()"));
                }
                _ => call_args.push(arg_var),
            }
        }
        let args_str = call_args.join(", ");
        let _ = writeln!(
            out,
            "        let __ids: Vec<i64> = (0..{} as i64).collect();",
            plan.obs_len
        );
        let _ = writeln!(
            out,
            "        let __sample = so_infer::Sample::new(&__ids, None)?;"
        );
        let _ = writeln!(out, "        let __rows = __sample.rows();");

        if let Some(path_a) = &plan.path_a {
            let _ = writeln!(
                out,
                "        let __hc0 = so_infer::InferenceRequest::new(so_infer::InferenceVcov::Hc0);"
            );
            match path_a {
                InferPathA::Scalar { .. } => {
                    let _ = writeln!(
                        out,
                        "        let __est = {}_estimate(&__rows, {args_str})?;",
                        func.rust_name
                    );
                }
                InferPathA::MultiCoef { .. } => {
                    let _ = writeln!(
                        out,
                        "        let __est = {}_estimate_coef(&__rows, {args_str}, 0)?;",
                        func.rust_name
                    );
                }
            }
            let _ = writeln!(out, "        let __inf = __est.infer(&__hc0)?;");
            let _ = writeln!(out, "        assert!(__inf.estimate.is_finite());");
            let _ = writeln!(out, "        let __rep = __est.evidence(&__hc0)?;");
            let _ = writeln!(
                out,
                "        assert_eq!(__rep.schema_version, so_infer::EVIDENCE_SCHEMA_VERSION);"
            );
        }

        if let Some(path_b) = &plan.path_b {
            let _ = writeln!(
                out,
                "        let __plan = so_infer::ResamplingPlan::iid(&__rows, 25, 202605)?;"
            );
            let _ = writeln!(
                out,
                "        let __bs_raw = {}_bootstrap_with_plan(&__plan, {args_str})?;",
                func.rust_name
            );
            if matches!(path_b, InferPathB::StructCoef { .. }) {
                let _ = writeln!(out, "        let __bs = __bs_raw.component(0)?;");
            } else {
                let _ = writeln!(out, "        let __bs = __bs_raw;");
            }
            let _ = writeln!(out, "        assert!(__bs.std_error().is_finite());");
            let _ = writeln!(
                out,
                "        let __ci = __bs.ci(so_infer::BootstrapCiMethod::Percentile, 0.95)?;"
            );
            let _ = writeln!(
                out,
                "        if __bs.status() == so_infer::BootstrapStatus::Ok {{ assert!(__ci.is_some()); }}"
            );
            let _ = writeln!(
                out,
                "        let __rep_bs = __bs.evidence(\"{}:{}\", so_infer::BootstrapCiMethod::Percentile, 0.95)?;",
                cfg.module_name, func.rust_name
            );
            let _ = writeln!(
                out,
                "        assert_eq!(__rep_bs.schema_version, so_infer::EVIDENCE_SCHEMA_VERSION);"
            );
        }

        let _ = writeln!(out, "        Ok(())");
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out);
    }
}

#[cfg(test)]
mod infer_adapter_tests {
    use indexmap::IndexMap;

    use crate::tracer::TracedFloat;
    use crate::{
        CodegenConfig, DiagnosticCode, TraceArtifact, TracedCall, TracedValue, compile_r_to_rust,
    };

    fn make_trace(
        func: &str,
        args: Vec<(&str, TracedValue)>,
        result: TracedValue,
    ) -> TraceArtifact {
        let mut arg_map = IndexMap::new();
        for (k, v) in args {
            arg_map.insert(k.to_owned(), v);
        }
        let mut trace = TraceArtifact::empty("test.R", "offline-test");
        trace.calls.push(TracedCall {
            function: func.to_owned(),
            args: arg_map,
            result,
        });
        trace
    }

    #[test]
    fn matrix_codegen_owns_transposes_and_propagates_product_errors() {
        let identity = TracedValue::MatF64 {
            nrow: 2,
            ncol: 2,
            data: vec![
                TracedFloat(1.0),
                TracedFloat(0.0),
                TracedFloat(0.0),
                TracedFloat(1.0),
            ],
        };
        let trace = make_trace("ops", vec![("X", identity.clone())], identity);
        let art = compile_r_to_rust(
            "ops <- function(X) { a <- t(X)\n b <- crossprod(a)\n b %*% a }\n",
            "ops.R",
            &trace,
            &CodegenConfig::default(),
        )
        .expect("matrix operations should compile");
        assert!(art.rust_source.contains(".transpose().to_owned_mat()"));
        for prefix in ["so_linalg::gram_xtx(", "so_linalg::mat_mul("] {
            assert!(
                art.rust_source
                    .lines()
                    .any(|line| line.contains(prefix) && line.contains(")?")),
                "{}",
                art.rust_source
            );
        }
    }

    #[test]
    fn infer_adapter_rejects_unqualified_and_invalid_obs_params_with_e004() {
        // 1. Scalar-only function with zero observation-indexed inputs -> hard E004.
        let src_scalar = "add_one <- function(a) { a + 1.0 }\n";
        let tr_scalar = make_trace(
            "add_one",
            vec![(
                "a",
                TracedValue::ScalarF64 {
                    value: TracedFloat(2.0),
                },
            )],
            TracedValue::ScalarF64 {
                value: TracedFloat(3.0),
            },
        );
        let cfg = CodegenConfig {
            emit_infer_adapter: true,
            ..CodegenConfig::default()
        };
        let diags = compile_r_to_rust(src_scalar, "add_one.R", &tr_scalar, &cfg)
            .expect_err("scalar-only target must fail --infer-adapter loudly");
        assert!(diags.iter().any(|d| d.code == DiagnosticCode::E004));

        // 2. Invalid --infer-obs-param name -> hard E004.
        let src_mean = "my_mean <- function(y) { sum(y) / length(y) }\n";
        let tr_mean = make_trace(
            "my_mean",
            vec![(
                "y",
                TracedValue::VecF64 {
                    len: 4,
                    values: vec![
                        TracedFloat(1.0),
                        TracedFloat(2.0),
                        TracedFloat(3.0),
                        TracedFloat(4.0),
                    ],
                },
            )],
            TracedValue::ScalarF64 {
                value: TracedFloat(2.5),
            },
        );
        let cfg_bad_param = CodegenConfig {
            emit_infer_adapter: true,
            infer_obs_params: Some(vec!["missing_param".to_owned()]),
            ..CodegenConfig::default()
        };
        let diags_bad = compile_r_to_rust(src_mean, "my_mean.R", &tr_mean, &cfg_bad_param)
            .expect_err("unknown --infer-obs-param must fail loudly");
        assert!(diags_bad.iter().any(|d| d.code == DiagnosticCode::E004));

        // 3. Disambiguating m == p square trace via explicit --infer-obs-param:
        //    `X` (3x3) and `y` (len 3) are observation-indexed, while `w` (len 3) is forwarded unchanged!
        let src_sq = "sq_est <- function(X, y, w) {\n  sum(as.vector(X %*% w) * y)\n}\n";
        let tr_sq = make_trace(
            "sq_est",
            vec![
                (
                    "X",
                    TracedValue::MatF64 {
                        nrow: 3,
                        ncol: 3,
                        data: vec![TracedFloat(1.0); 9],
                    },
                ),
                (
                    "y",
                    TracedValue::VecF64 {
                        len: 3,
                        values: vec![TracedFloat(1.0), TracedFloat(2.0), TracedFloat(3.0)],
                    },
                ),
                (
                    "w",
                    TracedValue::VecF64 {
                        len: 3,
                        values: vec![TracedFloat(0.2), TracedFloat(0.3), TracedFloat(0.5)],
                    },
                ),
            ],
            TracedValue::ScalarF64 {
                value: TracedFloat(6.0),
            },
        );
        let cfg_sq = CodegenConfig {
            emit_infer_adapter: true,
            infer_obs_params: Some(vec!["X".to_owned(), "y".to_owned()]),
            ..CodegenConfig::default()
        };
        let art = compile_r_to_rust(src_sq, "sq_est.R", &tr_sq, &cfg_sq)
            .expect("explicit --infer-obs-param must disambiguate m == p trace");
        assert!(
            art.rust_source
                .contains("pub fn sq_est_bootstrap_with_plan")
        );
        assert!(art.rust_source.contains("let __boot_x ="));
        assert!(art.rust_source.contains("let __boot_y: Vec<f64> ="));
        assert!(
            !art.rust_source.contains("__boot_w"),
            "non-observation vector `w` must not be resampled when excluded from infer_obs_params"
        );
        // Never emits Path A Estimate wrapper when `contributions` is absent!
        assert!(!art.rust_source.contains("sq_est_estimate"));
        assert!(
            art.oracle_test_source
                .contains("fn oracle_so_infer_adapter_smoke")
        );
    }

    #[test]
    fn infer_adapter_path_a1_scalar_contributions_emits_estimate_and_bootstrap() {
        let src = r#"
mean_with_ic <- function(y) {
  m <- sum(y) / length(y)
  c_vec <- (y - m) / length(y)
  list(estimate = m, contributions = c_vec)
}
"#;
        let tr = make_trace(
            "mean_with_ic",
            vec![(
                "y",
                TracedValue::VecF64 {
                    len: 4,
                    values: vec![
                        TracedFloat(1.0),
                        TracedFloat(2.0),
                        TracedFloat(4.0),
                        TracedFloat(5.0),
                    ],
                },
            )],
            TracedValue::ListStruct {
                fields: IndexMap::from([
                    (
                        "estimate".to_owned(),
                        TracedValue::ScalarF64 {
                            value: TracedFloat(3.0),
                        },
                    ),
                    (
                        "contributions".to_owned(),
                        TracedValue::VecF64 {
                            len: 4,
                            values: vec![
                                TracedFloat(-0.5),
                                TracedFloat(-0.25),
                                TracedFloat(0.25),
                                TracedFloat(0.5),
                            ],
                        },
                    ),
                ]),
            },
        );
        let cfg = CodegenConfig {
            module_name: "mean_ic".to_owned(),
            emit_infer_adapter: true,
            ..CodegenConfig::default()
        };
        let art = compile_r_to_rust(src, "mean_with_ic.R", &tr, &cfg)
            .expect("Path A1 + Path B2 compilation must succeed");
        assert!(art.rust_source.contains("pub fn mean_with_ic_estimate("));
        assert!(
            art.rust_source
                .contains("so_infer::Estimate::from_contributions(")
        );
        assert!(
            art.rust_source
                .contains("pub fn mean_with_ic_bootstrap_with_plan(")
        );
        assert!(
            art.oracle_test_source
                .contains("fn oracle_so_infer_adapter_smoke()")
        );
    }

    #[test]
    fn infer_adapter_round1_regressions_override_vec_i64_option_multicall_and_joint_nan() {
        // 1. `--override grp=vec_i64` on R-traced VecF64 + Formula parameter:
        //    `grp` must be resampled in BOTH auto and explicit `--infer-obs-param` modes,
        //    and oracle test bindings must emit valid `Vec<i64>` and `String` (never `0.0_f64`).
        let src_grp = r#"
grp_mean <- function(y, grp, spec) {
  s <- 0.0
  for (i in seq_len(length(y))) {
    if (grp[i] == 1L) {
      s <- s + y[i]
    }
  }
  s / length(y)
}
"#;
        let tr_grp = make_trace(
            "grp_mean",
            vec![
                (
                    "y",
                    TracedValue::VecF64 {
                        len: 4,
                        values: vec![
                            TracedFloat(1.0),
                            TracedFloat(2.0),
                            TracedFloat(3.0),
                            TracedFloat(4.0),
                        ],
                    },
                ),
                (
                    "grp",
                    TracedValue::VecF64 {
                        len: 4,
                        values: vec![
                            TracedFloat(1.0),
                            TracedFloat(1.0),
                            TracedFloat(2.0),
                            TracedFloat(2.0),
                        ],
                    },
                ),
                (
                    "spec",
                    TracedValue::Formula {
                        text: "y ~ grp".to_owned(),
                    },
                ),
            ],
            TracedValue::ScalarF64 {
                value: TracedFloat(0.75),
            },
        );
        let mut overrides = crate::TypeOverrides::default();
        overrides.insert_spec("grp=vec_i64").expect("override");

        for explicit in [None, Some(vec!["y".to_owned(), "grp".to_owned()])] {
            let cfg = CodegenConfig {
                emit_infer_adapter: true,
                overrides: overrides.clone(),
                infer_obs_params: explicit,
                ..CodegenConfig::default()
            };
            let art = compile_r_to_rust(src_grp, "grp_mean.R", &tr_grp, &cfg)
                .expect("override vec_i64 + Formula must compile cleanly");
            assert!(
                art.rust_source.contains("let __boot_grp: Vec<i64> ="),
                "grp must be resampled in Path B bootstrap"
            );
            assert!(
                art.rust_source.contains("let __jk_grp: Vec<i64> ="),
                "grp must be resampled in LOO/LOCO jackknife"
            );
            assert!(
                art.oracle_test_source
                    .contains("let arg_grp: Vec<i64> = vec![1_i64, 1_i64, 2_i64, 2_i64];")
            );
            assert!(
                art.oracle_test_source
                    .contains("let arg_spec: String = \"y ~ grp\".to_owned();")
            );
        }

        // 2. Nullable `Option<_>` parameter (unified from NULL + VecF64) rejected with E004
        //    under `--infer-adapter`, while normal oracle test emits valid `None`/`Some(...)`.
        let src_opt = r#"
w_mean <- function(y, w) {
  sum(y) / length(y)
}
"#;
        let mut tr_opt = TraceArtifact::empty("w_mean.R", "offline-test");
        tr_opt.calls.push(TracedCall {
            function: "w_mean".to_owned(),
            args: IndexMap::from([
                (
                    "y".to_owned(),
                    TracedValue::VecF64 {
                        len: 4,
                        values: vec![TracedFloat(1.0); 4],
                    },
                ),
                ("w".to_owned(), TracedValue::Null),
            ]),
            result: TracedValue::ScalarF64 {
                value: TracedFloat(1.0),
            },
        });
        tr_opt.calls.push(TracedCall {
            function: "w_mean".to_owned(),
            args: IndexMap::from([
                (
                    "y".to_owned(),
                    TracedValue::VecF64 {
                        len: 4,
                        values: vec![TracedFloat(1.0); 4],
                    },
                ),
                (
                    "w".to_owned(),
                    TracedValue::VecF64 {
                        len: 4,
                        values: vec![TracedFloat(0.25); 4],
                    },
                ),
            ]),
            result: TracedValue::ScalarF64 {
                value: TracedFloat(1.0),
            },
        });
        let diags_opt = compile_r_to_rust(
            src_opt,
            "w_mean.R",
            &tr_opt,
            &CodegenConfig {
                emit_infer_adapter: true,
                ..CodegenConfig::default()
            },
        )
        .expect_err("Option<_> param must fail --infer-adapter with E004");
        assert!(diags_opt.iter().any(|d| d.code == DiagnosticCode::E004));

        let art_opt_plain =
            compile_r_to_rust(src_opt, "w_mean.R", &tr_opt, &CodegenConfig::default())
                .expect("plain codegen with Option<_> must emit valid oracle bindings");
        assert!(
            art_opt_plain
                .oracle_test_source
                .contains("let arg_w: Option<&[f64]> = None;")
        );
        assert!(
            art_opt_plain
                .oracle_test_source
                .contains("let arg_w = Some(arg_w_inner.as_slice());")
        );

        // 3a. Multi-call trace: calls[0] has m=1, calls[1] is square 3x3 (m==p with beta_init len 3),
        //     calls[2] is 6x3 (beta_init still len 3). Automatic mode must:
        //     - NOT fail on calls[0] (m=1),
        //     - intersect obs_param_indices across m>=2 calls -> {X, y} ONLY (excluding beta_init!),
        //     - select calls[2] (m=6) for `oracle_so_infer_adapter_smoke`.
        // 3b. MultiCoef Path A must validate full `coef` and `contributions` finiteness up front!
        let src_multi = r#"
multi_est <- function(X, y, beta_init) {
  n <- nrow(X)
  p <- ncol(X)
  C <- matrix(0.0, nrow = n, ncol = p)
  list(coef = beta_init, contributions = C)
}
"#;
        let mut tr_multi = TraceArtifact::empty("multi_est.R", "offline-test");
        for nrows in [1usize, 3, 6] {
            tr_multi.calls.push(TracedCall {
                function: "multi_est".to_owned(),
                args: IndexMap::from([
                    (
                        "X".to_owned(),
                        TracedValue::MatF64 {
                            nrow: nrows,
                            ncol: 3,
                            data: vec![TracedFloat(1.0); nrows * 3],
                        },
                    ),
                    (
                        "y".to_owned(),
                        TracedValue::VecF64 {
                            len: nrows,
                            values: vec![TracedFloat(2.0); nrows],
                        },
                    ),
                    (
                        "beta_init".to_owned(),
                        TracedValue::VecF64 {
                            len: 3,
                            values: vec![TracedFloat(0.1), TracedFloat(0.2), TracedFloat(0.3)],
                        },
                    ),
                ]),
                result: TracedValue::ListStruct {
                    fields: IndexMap::from([
                        (
                            "coef".to_owned(),
                            TracedValue::VecF64 {
                                len: 3,
                                values: vec![TracedFloat(0.1), TracedFloat(0.2), TracedFloat(0.3)],
                            },
                        ),
                        (
                            "contributions".to_owned(),
                            TracedValue::MatF64 {
                                nrow: nrows,
                                ncol: 3,
                                data: vec![TracedFloat(0.0); nrows * 3],
                            },
                        ),
                    ]),
                },
            });
        }
        let art_multi = compile_r_to_rust(
            src_multi,
            "multi_est.R",
            &tr_multi,
            &CodegenConfig {
                emit_infer_adapter: true,
                ..CodegenConfig::default()
            },
        )
        .expect("multi-call trace with m=1 first and m==p disambiguation must succeed");
        assert!(art_multi.rust_source.contains("let __boot_x ="));
        assert!(art_multi.rust_source.contains("let __boot_y: Vec<f64> ="));
        assert!(
            !art_multi.rust_source.contains("__boot_beta_init"),
            "beta_init (fixed len 3 across m=3 and m=6) must not be resampled"
        );
        assert!(
            art_multi
                .oracle_test_source
                .contains("let __ids: Vec<i64> = (0..6 as i64).collect();"),
            "smoke test must select m=6 call, not m=1 or m=3"
        );
        assert!(
            art_multi
                .rust_source
                .contains("so_core::validate_finite_slice(\"coef\", &__out.coef)?;")
        );
        assert!(art_multi.rust_source.contains(
            "so_linalg::validate_finite_mat(\"contributions\", __out.contributions.as_ref())?;"
        ));
    }
}
