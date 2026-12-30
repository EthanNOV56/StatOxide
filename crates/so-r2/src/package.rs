//! Package-level multi-file R parser, topological call-graph builder, cycle detector,
//! and S3 generic/method discovery for `so-r2` 2.0.
//!
//! Parses all `R/*.R` files in a package directory (or in-memory `(filename, source)`
//! pairs), constructs the static inter-procedural call graph, rejects cyclic recursion
//! cleanly with a structured [`SoR2Diagnostic`] (`E005`), orders definitions in
//! topological callee-before-caller order, and discovers S3 generics (`UseMethod(...)`)
//! and S3 methods (`predict.<cls>`, `vcov.<cls>`, `summary.<cls>`, `confint.<cls>`, ...)
//! ready for lowering into inherent `impl <Cls>` methods on synthesized [`crate::IrStruct`]s.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::error::{DiagnosticCode, SoR2Diagnostic, SoR2Error, Span};
use crate::ir::{IrModule, TypeOverrides, lower_to_ir, to_rust_ident};
use crate::parser::{RArg, RExpr, RIndexArg, RModule, RStmt, parse_r_source};
use crate::tracer::TraceArtifact;

/// Standard base/stats S3 generics recognized even without an explicit `UseMethod(...)` stub.
const STANDARD_S3_GENERICS: &[&str] = &[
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

/// Discovered S3 method metadata in a parsed R package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct S3MethodInfo {
    /// S3 generic name (e.g. `"predict"`, `"vcov"`, `"summary"`, `"confint"`).
    pub generic: String,
    /// Original R S3 class name (e.g. `"ridge_fit"`).
    pub class_name: String,
    /// Full R function name (e.g. `"predict.ridge_fit"`).
    pub r_fn_name: String,
    /// Rust inherent method name (e.g. `"predict"`).
    pub rust_method_name: String,
    /// Source file where the S3 method was declared.
    pub source_file: String,
}

/// Complete package-level parse, call-graph, and S3 dispatch plan.
#[derive(Debug, Clone)]
pub struct PackagePlan {
    /// Deterministic ordered list of R files included in the package.
    pub files: Vec<String>,
    /// Merged synthetic R source text (concatenated with file headers) for diagnostics.
    pub combined_source: String,
    /// Merged AST with top-level functions sorted in topological callee-first order.
    pub merged_ast: RModule,
    /// Topological ordering of all top-level functions (callees before callers).
    pub topo_order: Vec<String>,
    /// Direct intra-package call graph (`caller -> callees`).
    pub call_graph: IndexMap<String, Vec<String>>,
    /// Discovered S3 generics (from standard list + `UseMethod(...)` declarations).
    pub s3_generics: Vec<String>,
    /// Discovered S3 methods (`predict.<cls>`, `vcov.<cls>`, `summary.<cls>`, `confint.<cls>`, ...).
    pub s3_methods: Vec<S3MethodInfo>,
}

/// Discover all `.R` / `.r` source files inside an R package directory (`<dir>/R/` if present,
/// otherwise `<dir>` directly) in deterministic lexicographical order.
///
/// # Errors
///
/// Returns [`SoR2Error::Io`] or [`SoR2Error::InvalidArgument`] if the path is missing or
/// contains no `.R` files.
pub fn discover_package_r_files(path: &Path) -> Result<Vec<PathBuf>, SoR2Error> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(SoR2Error::InvalidArgument(format!(
            "path `{}` does not exist or is neither a file nor a directory",
            path.display()
        )));
    }
    let r_subdir = path.join("R");
    let scan_dir = if r_subdir.is_dir() {
        r_subdir.as_path()
    } else {
        path
    };

    let mut files = Vec::new();
    for entry in fs::read_dir(scan_dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file()
            && p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("r"))
        {
            files.push(p);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(SoR2Error::InvalidArgument(format!(
            "no `.R` source files found under `{}`",
            scan_dir.display()
        )));
    }
    Ok(files)
}

/// Parse an R package directory (`R/*.R` or `*.R`), validate acyclicity of the call graph,
/// topologically order functions, and detect S3 generics and methods.
///
/// # Errors
///
/// Returns [`SoR2Error::Io`] on filesystem failure or [`SoR2Error::CompileFailed`] on syntax
/// errors or cyclic recursion.
pub fn parse_r_package_dir(dir: &Path) -> Result<PackagePlan, SoR2Error> {
    let paths = discover_package_r_files(dir)?;
    let mut loaded: Vec<(String, String)> = Vec::with_capacity(paths.len());
    for p in &paths {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file.R")
            .to_owned();
        let src = fs::read_to_string(p)?;
        loaded.push((name, src));
    }
    let refs: Vec<(&str, &str)> = loaded
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();
    parse_r_package_sources(&refs).map_err(SoR2Error::CompileFailed)
}

/// Parse in-memory `(filename, source)` R package files into a validated, topologically sorted
/// [`PackagePlan`].
///
/// Rejects direct or mutual cyclic recursion with a structured `E005` diagnostic naming the cycle.
///
/// # Errors
///
/// Returns `Vec<SoR2Diagnostic>` on parse errors (`E006`), duplicate definitions, or cyclic
/// recursion (`E005`).
pub fn parse_r_package_sources(files: &[(&str, &str)]) -> Result<PackagePlan, Vec<SoR2Diagnostic>> {
    let mut parsed_modules: Vec<(String, String, RModule)> = Vec::with_capacity(files.len());
    let mut all_errors = Vec::new();
    let mut combined_source = String::new();

    for &(fname, src) in files {
        match parse_r_source(src, fname) {
            Ok(ast) => {
                parsed_modules.push((fname.to_owned(), src.to_owned(), ast));
                combined_source.push_str("# --- ");
                combined_source.push_str(fname);
                combined_source.push_str(" ---\n");
                combined_source.push_str(src);
                if !src.ends_with('\n') {
                    combined_source.push('\n');
                }
            }
            Err(diags) => all_errors.extend(diags),
        }
    }
    if !all_errors.is_empty() {
        return Err(all_errors);
    }

    let mut s3_generics: HashSet<String> =
        STANDARD_S3_GENERICS.iter().map(|&s| s.to_owned()).collect();

    struct FnEntry {
        file: String,
        source: String,
        stmt: RStmt,
        span: Span,
        is_use_method: bool,
    }

    let mut fn_entries: IndexMap<String, FnEntry> = IndexMap::new();
    let mut non_fn_stmts: Vec<RStmt> = Vec::new();

    for (fname, src, module) in &parsed_modules {
        for stmt in &module.stmts {
            if let RExpr::Assign {
                target,
                value,
                is_super: false,
                ..
            } = &stmt.expr
                && let (RExpr::Ident(fn_name, _), RExpr::Function { body, span, .. }) =
                    (target.as_ref(), value.as_ref())
            {
                let is_use_method = extract_use_method(body).is_some();
                if let Some(gen_name) = extract_use_method(body) {
                    s3_generics.insert(gen_name);
                    s3_generics.insert(fn_name.clone());
                }
                if fn_entries.contains_key(fn_name) {
                    all_errors.push(SoR2Diagnostic::new(
                        DiagnosticCode::E005,
                        format!("duplicate top-level function definition `{fn_name}` in package"),
                        fname,
                        *span,
                        src,
                        Some("remove or rename the duplicate definition across `R/*.R`".to_owned()),
                    ));
                    continue;
                }
                fn_entries.insert(
                    fn_name.clone(),
                    FnEntry {
                        file: fname.clone(),
                        source: src.clone(),
                        stmt: stmt.clone(),
                        span: *span,
                        is_use_method,
                    },
                );
            } else {
                non_fn_stmts.push(stmt.clone());
            }
        }
    }

    if !all_errors.is_empty() {
        return Err(all_errors);
    }

    // Build direct call graph across all top-level functions.
    let known_fns: HashSet<String> = fn_entries.keys().cloned().collect();
    let mut call_graph: IndexMap<String, Vec<String>> = IndexMap::new();

    for (fn_name, entry) in &fn_entries {
        let mut callees_set = IndexMap::<String, ()>::new();
        if let RExpr::Assign { value, .. } = &entry.stmt.expr
            && let RExpr::Function { params, body, .. } = value.as_ref()
        {
            let mut shadowed: HashSet<String> = params.iter().map(|p| p.name.clone()).collect();
            collect_direct_calls(body, &known_fns, &mut shadowed, &mut callees_set);
        }
        call_graph.insert(fn_name.clone(), callees_set.into_keys().collect());
    }

    // Topological sort (callees before callers) + cycle detection!
    let topo_order = match topological_sort_call_graph(&call_graph) {
        Ok(order) => order,
        Err(cycle) => {
            let cycle_str = cycle.join(" -> ");
            let (fname, span, src) = cycle
                .first()
                .and_then(|first| fn_entries.get(first))
                .map_or_else(
                    || ("package.R".to_owned(), Span::synthetic(), String::new()),
                    |e| (e.file.clone(), e.span, e.source.clone()),
                );
            return Err(vec![SoR2Diagnostic::new(
                DiagnosticCode::E005,
                format!("cyclic recursion detected in package call graph: {cycle_str}"),
                fname,
                span,
                &src,
                Some(
                    "rewrite recursive helper calls as an explicit iterative `for`/`while` loop"
                        .to_owned(),
                ),
            )]);
        }
    };

    // Detect S3 methods among all non-UseMethod top-level functions.
    let mut s3_methods = Vec::new();
    let mut s3_method_names = HashSet::new();
    for name in &topo_order {
        if let Some(entry) = fn_entries.get(name)
            && !entry.is_use_method
            && let Some((generic, class_name)) = name.split_once('.')
            && !class_name.is_empty()
            && s3_generics.contains(generic)
        {
            s3_method_names.insert(name.clone());
            s3_methods.push(S3MethodInfo {
                generic: generic.to_owned(),
                class_name: class_name.to_owned(),
                r_fn_name: name.clone(),
                rust_method_name: to_rust_ident(generic),
                source_file: entry.file.clone(),
            });
        }
    }

    // Assemble merged AST: regular functions in topological order first, then S3 methods, then non-fn stmts.
    let mut merged_stmts = Vec::with_capacity(fn_entries.len() + non_fn_stmts.len());
    for name in &topo_order {
        if !s3_method_names.contains(name)
            && let Some(entry) = fn_entries.get(name)
        {
            merged_stmts.push(entry.stmt.clone());
        }
    }
    for name in &topo_order {
        if s3_method_names.contains(name)
            && let Some(entry) = fn_entries.get(name)
        {
            merged_stmts.push(entry.stmt.clone());
        }
    }
    merged_stmts.extend(non_fn_stmts);

    let pkg_filename = files
        .first()
        .map_or_else(|| "package.R".to_owned(), |&(f, _)| f.to_owned());

    let mut generics_sorted: Vec<String> = s3_generics.into_iter().collect();
    generics_sorted.sort();

    Ok(PackagePlan {
        files: files.iter().map(|&(f, _)| f.to_owned()).collect(),
        combined_source,
        merged_ast: RModule {
            filename: pkg_filename,
            stmts: merged_stmts,
        },
        topo_order,
        call_graph,
        s3_generics: generics_sorted,
        s3_methods,
    })
}

/// Lower a validated [`PackagePlan`] into a typed [`IrModule`].
///
/// # Errors
///
/// Returns `Vec<SoR2Diagnostic>` if IR lowering fails.
pub fn lower_package_to_ir(
    plan: &PackagePlan,
    trace: &TraceArtifact,
    overrides: &TypeOverrides,
) -> Result<IrModule, Vec<SoR2Diagnostic>> {
    lower_to_ir(&plan.merged_ast, &plan.combined_source, trace, overrides)
}

fn extract_use_method(body: &RExpr) -> Option<String> {
    let target = match body {
        RExpr::Block(stmts, _) => match stmts.as_slice() {
            [only] => unwrap_group(&only.expr),
            _ => return None,
        },
        other => unwrap_group(other),
    };
    if let RExpr::Call { callee, args, .. } = target
        && matches!(callee.as_ref(), RExpr::Ident(n, _) if n == "UseMethod")
        && let Some(RArg::Positional(arg0)) = args.first()
        && let RExpr::Str(gen_name, _) = unwrap_group(arg0)
    {
        return Some(gen_name.clone());
    }
    None
}

fn unwrap_group(mut expr: &RExpr) -> &RExpr {
    while let RExpr::Group(inner, _) = expr {
        expr = inner;
    }
    expr
}

fn collect_direct_calls(
    expr: &RExpr,
    known_fns: &HashSet<String>,
    shadowed: &mut HashSet<String>,
    out: &mut IndexMap<String, ()>,
) {
    match expr {
        RExpr::Call { callee, args, .. } => {
            if let RExpr::Ident(name, _) = unwrap_group(callee)
                && known_fns.contains(name)
                && !shadowed.contains(name)
            {
                out.insert(name.clone(), ());
            } else {
                collect_direct_calls(callee, known_fns, shadowed, out);
            }
            for arg in args {
                let v = match arg {
                    RArg::Positional(e) | RArg::Named { value: e, .. } => e,
                };
                collect_direct_calls(v, known_fns, shadowed, out);
            }
        }
        RExpr::Block(stmts, _) => {
            let saved = shadowed.clone();
            for s in stmts {
                collect_direct_calls(&s.expr, known_fns, shadowed, out);
            }
            *shadowed = saved;
        }
        RExpr::Assign { target, value, .. } => {
            collect_direct_calls(value, known_fns, shadowed, out);
            if let RExpr::Ident(lhs_name, _) = target.as_ref() {
                shadowed.insert(lhs_name.clone());
            } else {
                collect_direct_calls(target, known_fns, shadowed, out);
            }
        }
        RExpr::Function { params, body, .. } => {
            let mut inner_shadowed = shadowed.clone();
            for p in params {
                inner_shadowed.insert(p.name.clone());
            }
            collect_direct_calls(body, known_fns, &mut inner_shadowed, out);
        }
        RExpr::Group(inner, _) | RExpr::Unary { expr: inner, .. } => {
            collect_direct_calls(inner, known_fns, shadowed, out);
        }
        RExpr::Binary { lhs, rhs, .. } => {
            collect_direct_calls(lhs, known_fns, shadowed, out);
            collect_direct_calls(rhs, known_fns, shadowed, out);
        }
        RExpr::Index {
            target, indices, ..
        } => {
            collect_direct_calls(target, known_fns, shadowed, out);
            for idx in indices {
                if let RIndexArg::Expr(e) = idx {
                    collect_direct_calls(e, known_fns, shadowed, out);
                }
            }
        }
        RExpr::Field { target, .. } => collect_direct_calls(target, known_fns, shadowed, out),
        RExpr::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            collect_direct_calls(cond, known_fns, shadowed, out);
            collect_direct_calls(then_branch, known_fns, shadowed, out);
            if let Some(eb) = else_branch {
                collect_direct_calls(eb, known_fns, shadowed, out);
            }
        }
        RExpr::For {
            var, iter, body, ..
        } => {
            collect_direct_calls(iter, known_fns, shadowed, out);
            let mut inner = shadowed.clone();
            inner.insert(var.clone());
            collect_direct_calls(body, known_fns, &mut inner, out);
        }
        RExpr::While { cond, body, .. } => {
            collect_direct_calls(cond, known_fns, shadowed, out);
            collect_direct_calls(body, known_fns, shadowed, out);
        }
        RExpr::Return { value, .. } => {
            if let Some(v) = value {
                collect_direct_calls(v, known_fns, shadowed, out);
            }
        }
        RExpr::Float(..)
        | RExpr::Int(..)
        | RExpr::Bool(..)
        | RExpr::Str(..)
        | RExpr::Null(_)
        | RExpr::Na(_)
        | RExpr::Ident(..)
        | RExpr::Namespace { .. }
        | RExpr::Break(_)
        | RExpr::Next(_) => {}
    }
}

/// Topologically sort `call_graph` (callees before callers) via Kahn's algorithm, returning
/// the exact cycle witness path on cyclic recursion.
fn topological_sort_call_graph(
    call_graph: &IndexMap<String, Vec<String>>,
) -> Result<Vec<String>, Vec<String>> {
    // Edge direction for Kahn's algorithm: callee -> caller (so callees come out first!).
    let mut in_degree: IndexMap<String, usize> = IndexMap::new();
    let mut dependents: HashMap<String, Vec<String>> = HashMap::new();

    for caller in call_graph.keys() {
        in_degree.insert(caller.clone(), 0);
    }
    for (caller, callees) in call_graph {
        for callee in callees {
            if callee == caller {
                return Err(vec![caller.clone(), caller.clone()]);
            }
            if call_graph.contains_key(callee) {
                if let Some(deg) = in_degree.get_mut(caller) {
                    *deg += 1;
                }
                dependents
                    .entry(callee.clone())
                    .or_default()
                    .push(caller.clone());
            }
        }
    }

    let mut queue: VecDeque<String> = in_degree
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(k, _)| k.clone())
        .collect();
    let mut order = Vec::with_capacity(call_graph.len());

    while let Some(node) = queue.pop_front() {
        order.push(node.clone());
        if let Some(deps) = dependents.get(&node) {
            for dep in deps {
                if let Some(deg) = in_degree.get_mut(dep) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        queue.push_back(dep.clone());
                    }
                }
            }
        }
    }

    if order.len() == call_graph.len() {
        Ok(order)
    } else {
        Err(find_cycle_witness(call_graph))
    }
}

/// Locate a deterministic cycle path `a -> b -> ... -> a` using 3-color DFS.
fn find_cycle_witness(call_graph: &IndexMap<String, Vec<String>>) -> Vec<String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Color {
        White,
        Gray,
        Black,
    }

    fn dfs(
        node: &str,
        graph: &IndexMap<String, Vec<String>>,
        colors: &mut HashMap<String, Color>,
        stack: &mut Vec<String>,
    ) -> Option<Vec<String>> {
        colors.insert(node.to_owned(), Color::Gray);
        stack.push(node.to_owned());

        if let Some(neighbors) = graph.get(node) {
            for next in neighbors {
                match colors.get(next).copied().unwrap_or(Color::White) {
                    Color::Gray => {
                        if let Some(pos) = stack.iter().position(|n| n == next) {
                            let mut cycle = stack[pos..].to_vec();
                            cycle.push(next.clone());
                            return Some(cycle);
                        }
                    }
                    Color::White => {
                        if let Some(found) = dfs(next, graph, colors, stack) {
                            return Some(found);
                        }
                    }
                    Color::Black => {}
                }
            }
        }

        let _ = stack.pop();
        colors.insert(node.to_owned(), Color::Black);
        None
    }

    let mut colors = HashMap::new();
    let mut stack = Vec::new();
    for node in call_graph.keys() {
        if colors.get(node).copied().unwrap_or(Color::White) == Color::White
            && let Some(cycle) = dfs(node, call_graph, &mut colors, &mut stack)
        {
            return cycle;
        }
    }
    vec!["<cycle>".to_owned()]
}
