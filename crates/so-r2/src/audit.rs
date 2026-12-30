//! Pure-Rust static AST migration auditor (`so-r2 audit <path>`).
//!
//! Operates 100% offline with zero `Rscript` invocation on either a single `.R`
//! source file or an R package directory (`R/*.R`). Produces both human-readable
//! Markdown reports and machine-readable JSON (`--json`) classifying per-function
//! loop depth, compute hotspots, `so-autodiff` eligibility (`ReverseGraph` /
//! `ForwardDual` / `HyperDual` / `FiniteDiff`), automatic numerical hardening
//! opportunities, unsupported constructs, Rayon parallelization candidates, and
//! expected speedup bands.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{DiagnosticCode, SoR2Diagnostic, SoR2Error};
use crate::package::discover_package_r_files;
use crate::parser::{RArg, RBinOp, RExpr, RIndexArg, RModule, parse_r_source};

/// Primary computational hotspot category detected in an R function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotspotKind {
    /// Tight `for`/`while` loops (MCMC, GARCH recursion, coordinate descent, dynamic programming).
    SequentialLoop,
    /// Numerical optimization (`optim`, `nlminb`, `nlm`, `constrOptim`, `uniroot`, `optimize`).
    NumericalOptim,
    /// Dense linear algebra (`%*%`, `crossprod`, `solve`, `chol`, `qr`, `svd`, `eigen`).
    MatrixHeavy,
    /// Functional resampling / embarrassingly parallel iteration (`apply`, `sapply`, `lapply`, `vapply`).
    ResamplingApply,
    /// Pure scalar / vector arithmetic without loops or optimizers.
    PureScalar,
}

impl HotspotKind {
    /// Canonical `snake_case` label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SequentialLoop => "sequential_loop",
            Self::NumericalOptim => "numerical_optim",
            Self::MatrixHeavy => "matrix_heavy",
            Self::ResamplingApply => "resampling_apply",
            Self::PureScalar => "pure_scalar",
        }
    }
}

/// Static automatic differentiation eligibility classification for an R function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub enum AdEligibility {
    /// Smooth vectorized/loop objective suitable for zero-alloc `so_autodiff::GraphBuilder`.
    ReverseGraph,
    /// Piecewise-smooth objective with branches (`if`/`ifelse`/`pmax`/`pmin`) suitable for `Dual`.
    ForwardDual,
    /// Second-order Newton / `hessian = TRUE` / `nlminb` / `nlm` candidate suitable for `HyperDual`.
    HyperDual,
    /// Contains non-differentiable ops inside optimizer objective (`FiniteDiffObjective` fallback).
    FiniteDiff,
    /// No numerical optimizer present in this function.
    NotApplicable,
}

impl AdEligibility {
    /// Human-readable label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReverseGraph => "ReverseGraph",
            Self::ForwardDual => "ForwardDual",
            Self::HyperDual => "HyperDual",
            Self::FiniteDiff => "FiniteDiff",
            Self::NotApplicable => "NotApplicable",
        }
    }
}

/// Detected cancellation- or overflow-prone numeric expression eligible for automatic hardening.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardeningOpportunity {
    /// Detected R expression idiom (e.g. `"log(sum(exp(x)))"`).
    pub pattern: String,
    /// Target StatOxide hardened primitive (e.g. `"so_special::logsumexp"`).
    pub replacement: String,
    /// 1-based line number in the source file.
    pub line: usize,
}

/// Unsupported R construct diagnostic surfaced during static audit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditUnsupported {
    /// Stable diagnostic code (`E001`, `E002`, `E005`).
    pub code: DiagnosticCode,
    /// Short description of the offending construct.
    pub construct: String,
    /// 1-based source line number.
    pub line: usize,
    /// Actionable migration hint.
    pub suggestion: String,
}

/// Static audit profile for a single top-level R function.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionAudit {
    /// Original R function name.
    pub name: String,
    /// Source file containing the function.
    pub file: String,
    /// 1-based starting line number.
    pub line: usize,
    /// Number of formal parameters.
    pub param_count: usize,
    /// Maximum nested `for`/`while` loop depth.
    pub max_loop_depth: usize,
    /// Detected computational hotspot classes.
    pub hotspots: Vec<HotspotKind>,
    /// Automatic differentiation lowering eligibility.
    pub ad_eligibility: AdEligibility,
    /// Automatic numerical hardening opportunities inside this function.
    pub hardening_opportunities: Vec<HardeningOpportunity>,
    /// Unsupported constructs blocking zero-edit compilation.
    pub unsupported: Vec<AuditUnsupported>,
    /// `true` if pure `apply`/`sapply`/`lapply`/`vapply` functionals qualify for `--parallel`.
    pub parallel_candidate: bool,
    /// Estimated portable Rust `--release` speedup band relative to base R.
    pub speedup_band: String,
}

/// Aggregate summary metrics across all audited files and functions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditSummary {
    /// Total top-level R functions analyzed.
    pub total_functions: usize,
    /// Functions with zero blocking unsupported constructs.
    pub compilable_functions: usize,
    /// Functions containing at least one unsupported construct.
    pub blocked_functions: usize,
    /// Functions containing an optimizer eligible for analytical AD (`ReverseGraph`/`ForwardDual`/`HyperDual`).
    pub ad_upgradable_functions: usize,
    /// Total numerical hardening rewrites detected across the codebase.
    pub hardening_count: usize,
    /// Functions eligible for automatic Rayon `--parallel` lowering.
    pub parallel_candidates: usize,
    /// Overall estimated speedup band for the file/package.
    pub overall_speedup_band: String,
}

/// Complete static audit report produced by [`audit_r_source`] or [`audit_path`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditReport {
    /// Input file or directory path that was audited.
    pub target_path: String,
    /// Source files scanned in deterministic order.
    pub files_scanned: Vec<String>,
    /// Per-function audit findings.
    pub functions: Vec<FunctionAudit>,
    /// Any syntax/parse errors encountered while scanning files.
    pub parse_diagnostics: Vec<SoR2Diagnostic>,
    /// Aggregate summary across all scanned functions.
    pub summary: AuditSummary,
}

impl AuditReport {
    /// Serialize the audit report to pretty-printed JSON (`so-r2 audit --json`).
    ///
    /// # Errors
    ///
    /// Returns [`SoR2Error::Json`] if serialization fails.
    pub fn to_json_pretty(&self) -> Result<String, SoR2Error> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Render a concise, publication-quality Markdown audit report.
    #[must_use]
    pub fn render_markdown(&self) -> String {
        let mut out = String::with_capacity(2048);
        let _ = writeln!(
            out,
            "# `so-r2` Static Migration Audit: `{}`",
            self.target_path
        );
        let _ = writeln!(out);
        let _ = writeln!(out, "## Summary");
        let _ = writeln!(out, "- **Files scanned**: {}", self.files_scanned.len());
        let _ = writeln!(
            out,
            "- **Total functions**: {}",
            self.summary.total_functions
        );
        let _ = writeln!(
            out,
            "- **Compilable (0 blockers)**: {}/{}",
            self.summary.compilable_functions, self.summary.total_functions
        );
        let _ = writeln!(
            out,
            "- **Analytical AD upgradable**: {}",
            self.summary.ad_upgradable_functions
        );
        let _ = writeln!(
            out,
            "- **Numerical hardening opportunities**: {}",
            self.summary.hardening_count
        );
        let _ = writeln!(
            out,
            "- **Rayon `--parallel` candidates**: {}",
            self.summary.parallel_candidates
        );
        let _ = writeln!(
            out,
            "- **Estimated speedup band**: {}",
            self.summary.overall_speedup_band
        );
        let _ = writeln!(out);

        if !self.parse_diagnostics.is_empty() {
            let _ = writeln!(out, "## Parse Diagnostics");
            for d in &self.parse_diagnostics {
                let _ = writeln!(
                    out,
                    "- `{}:{}` [{}]: {}",
                    d.filename, d.span.line, d.code, d.message
                );
            }
            let _ = writeln!(out);
        }

        if !self.functions.is_empty() {
            let _ = writeln!(out, "## Function Breakdown");
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "| Function | File:Line | Loop Depth | Hotspots | AD Eligibility | Hardening | Parallel | Blockers | Speedup Band |"
            );
            let _ = writeln!(
                out,
                "| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :--- |"
            );
            for f in &self.functions {
                let hs: Vec<&str> = f.hotspots.iter().map(|h| h.as_str()).collect();
                let par = if f.parallel_candidate { "yes" } else { "no" };
                let _ = writeln!(
                    out,
                    "| `{}` | `{}:{}` | {} | {} | `{}` | {} | {} | {} | {} |",
                    f.name,
                    f.file,
                    f.line,
                    f.max_loop_depth,
                    hs.join(", "),
                    f.ad_eligibility.as_str(),
                    f.hardening_opportunities.len(),
                    par,
                    f.unsupported.len(),
                    f.speedup_band
                );
            }
            let _ = writeln!(out);
        }

        let any_hardening = self
            .functions
            .iter()
            .any(|f| !f.hardening_opportunities.is_empty());
        if any_hardening {
            let _ = writeln!(out, "## Numerical Hardening Opportunities");
            for f in &self.functions {
                for h in &f.hardening_opportunities {
                    let _ = writeln!(
                        out,
                        "- `{}` (`{}:{}`): `{}` -> `{}`",
                        f.name, f.file, h.line, h.pattern, h.replacement
                    );
                }
            }
            let _ = writeln!(out);
        }

        let any_unsupported = self.functions.iter().any(|f| !f.unsupported.is_empty());
        if any_unsupported {
            let _ = writeln!(out, "## Unsupported Constructs");
            for f in &self.functions {
                for u in &f.unsupported {
                    let _ = writeln!(
                        out,
                        "- `{}` (`{}:{}`) [{}]: {} — *{}*",
                        f.name, f.file, u.line, u.code, u.construct, u.suggestion
                    );
                }
            }
            let _ = writeln!(out);
        }

        out
    }
}

/// Statically audit an in-memory R source string (zero `Rscript` required).
#[must_use]
pub fn audit_r_source(source: &str, filename: &str) -> AuditReport {
    audit_r_sources(filename, &[(filename, source)])
}

/// Statically audit a single `.R` file or an R package directory (`R/*.R`).
///
/// # Errors
///
/// Returns [`SoR2Error::Io`] or [`SoR2Error::InvalidArgument`] if the path cannot be read or
/// contains no `.R` files.
pub fn audit_path(path: &Path) -> Result<AuditReport, SoR2Error> {
    let paths = discover_package_r_files(path)?;
    let mut loaded: Vec<(String, String)> = Vec::with_capacity(paths.len());
    for p in &paths {
        let label = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file.R")
            .to_owned();
        let src = fs::read_to_string(p)?;
        loaded.push((label, src));
    }
    let refs: Vec<(&str, &str)> = loaded
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();
    Ok(audit_r_sources(&path.display().to_string(), &refs))
}

/// Statically audit multiple in-memory `(filename, source)` R files as a package.
#[must_use]
pub fn audit_r_sources(target_path: &str, files: &[(&str, &str)]) -> AuditReport {
    let mut functions = Vec::new();
    let mut parse_diagnostics = Vec::new();
    let files_scanned: Vec<String> = files.iter().map(|&(f, _)| f.to_owned()).collect();

    for &(fname, src) in files {
        match parse_r_source(src, fname) {
            Ok(ast) => audit_module(&ast, &mut functions),
            Err(diags) => parse_diagnostics.extend(diags),
        }
    }

    let summary = build_summary(&functions);
    AuditReport {
        target_path: target_path.to_owned(),
        files_scanned,
        functions,
        parse_diagnostics,
        summary,
    }
}

fn build_summary(functions: &[FunctionAudit]) -> AuditSummary {
    let total_functions = functions.len();
    let compilable_functions = functions
        .iter()
        .filter(|f| f.unsupported.is_empty())
        .count();
    let blocked_functions = total_functions - compilable_functions;
    let ad_upgradable_functions = functions
        .iter()
        .filter(|f| {
            matches!(
                f.ad_eligibility,
                AdEligibility::ReverseGraph | AdEligibility::ForwardDual | AdEligibility::HyperDual
            )
        })
        .count();
    let hardening_count = functions
        .iter()
        .map(|f| f.hardening_opportunities.len())
        .sum();
    let parallel_candidates = functions.iter().filter(|f| f.parallel_candidate).count();

    let max_depth = functions
        .iter()
        .map(|f| f.max_loop_depth)
        .max()
        .unwrap_or(0);
    let has_optim = functions
        .iter()
        .any(|f| f.hotspots.contains(&HotspotKind::NumericalOptim));
    let has_apply = functions
        .iter()
        .any(|f| f.hotspots.contains(&HotspotKind::ResamplingApply));
    let has_mat = functions
        .iter()
        .any(|f| f.hotspots.contains(&HotspotKind::MatrixHeavy));

    let overall_speedup_band = if max_depth >= 2 {
        "25x-150x (nested sequential loops)".to_owned()
    } else if has_optim && ad_upgradable_functions > 0 {
        "10x-60x (analytical so-autodiff + native L-BFGS-B/Newton)".to_owned()
    } else if max_depth == 1 {
        "15x-80x (tight sequential loop eliminated)".to_owned()
    } else if has_apply {
        "5x-30x (iterator / Rayon --parallel lowering)".to_owned()
    } else if has_mat {
        "2x-10x (dense BLAS / so-linalg)".to_owned()
    } else {
        "1.5x-5x (scalar / lightweight)".to_owned()
    };

    AuditSummary {
        total_functions,
        compilable_functions,
        blocked_functions,
        ad_upgradable_functions,
        hardening_count,
        parallel_candidates,
        overall_speedup_band,
    }
}

fn audit_module(ast: &RModule, out: &mut Vec<FunctionAudit>) {
    for stmt in &ast.stmts {
        if let RExpr::Assign {
            target,
            value,
            is_super: false,
            span,
        } = &stmt.expr
            && let (RExpr::Ident(fn_name, _), RExpr::Function { params, body, .. }) =
                (target.as_ref(), value.as_ref())
        {
            let mut acc = FnAuditAcc::default();
            for p in params {
                if p.name == "..." && !is_s3_name(fn_name) {
                    acc.unsupported.push(AuditUnsupported {
                        code: DiagnosticCode::E005,
                        construct: "variadic `...` parameter".to_owned(),
                        line: p.span.line,
                        suggestion: "declare explicit named parameters".to_owned(),
                    });
                }
            }
            acc.visit_expr(body, 0);

            let hotspots: Vec<HotspotKind> = if acc.hotspots.is_empty() {
                vec![HotspotKind::PureScalar]
            } else {
                acc.hotspots.into_iter().collect()
            };

            let ad_eligibility = if !acc.has_optim {
                AdEligibility::NotApplicable
            } else if acc.optim_has_nondiff {
                AdEligibility::FiniteDiff
            } else if acc.optim_wants_hessian {
                AdEligibility::HyperDual
            } else if acc.optim_has_branching {
                AdEligibility::ForwardDual
            } else {
                AdEligibility::ReverseGraph
            };

            let parallel_candidate = acc.has_apply && acc.unsupported.is_empty();
            let speedup_band = estimate_speedup_band(
                acc.max_loop_depth,
                &hotspots,
                ad_eligibility,
                parallel_candidate,
            );

            out.push(FunctionAudit {
                name: fn_name.clone(),
                file: ast.filename.clone(),
                line: span.line,
                param_count: params.len(),
                max_loop_depth: acc.max_loop_depth,
                hotspots,
                ad_eligibility,
                hardening_opportunities: acc.hardening,
                unsupported: acc.unsupported,
                parallel_candidate,
                speedup_band,
            });
        }
    }
}

fn is_s3_name(fn_name: &str) -> bool {
    const GENERICS: &[&str] = &[
        "predict",
        "vcov",
        "summary",
        "confint",
        "coef",
        "fitted",
        "residuals",
        "print",
    ];
    fn_name
        .split_once('.')
        .is_some_and(|(g, cls)| !cls.is_empty() && GENERICS.contains(&g))
}

fn estimate_speedup_band(
    loop_depth: usize,
    hotspots: &[HotspotKind],
    ad: AdEligibility,
    parallel_candidate: bool,
) -> String {
    if loop_depth >= 2 {
        "25x-150x (nested sequential loops)".to_owned()
    } else if matches!(
        ad,
        AdEligibility::ReverseGraph | AdEligibility::ForwardDual | AdEligibility::HyperDual
    ) {
        "10x-60x (analytical so-autodiff + native optimizer)".to_owned()
    } else if loop_depth == 1 {
        "15x-80x (sequential loop)".to_owned()
    } else if parallel_candidate {
        "5x-30x (Rayon --parallel resampling/apply)".to_owned()
    } else if hotspots.contains(&HotspotKind::MatrixHeavy) {
        "2x-10x (matrix/linear algebra)".to_owned()
    } else {
        "1.5x-5x (scalar / lightweight)".to_owned()
    }
}

const AUDIT_DYNAMIC_FNS: &[&str] = &[
    "eval",
    "parse",
    "assign",
    "get",
    "mget",
    "substitute",
    "deparse",
    "bquote",
    "quote",
    "do.call",
    "source",
    "environment",
    "new.env",
    "library",
    "require",
];

const AUDIT_FFI_FNS: &[&str] = &[
    ".Call",
    ".C",
    ".Fortran",
    ".External",
    ".Internal",
    ".Primitive",
];

const AUDIT_LINALG_FNS: &[&str] = &[
    "crossprod",
    "tcrossprod",
    "solve",
    "chol",
    "qr",
    "qr.solve",
    "svd",
    "eigen",
    "outer",
    "det",
    "determinant",
    "lm.fit",
    "glm.fit",
];

const AUDIT_OPTIM_FNS: &[&str] = &[
    "optim",
    "nlminb",
    "nlm",
    "constrOptim",
    "uniroot",
    "optimize",
    "optimise",
];

const AUDIT_APPLY_FNS: &[&str] = &["apply", "sapply", "lapply", "vapply"];

const AUDIT_NONDIFF_FNS: &[&str] = &[
    "floor", "ceiling", "round", "sign", "order", "sort", "which", "median", "mad", "rnorm",
    "runif",
];

#[derive(Default)]
struct FnAuditAcc {
    max_loop_depth: usize,
    hotspots: BTreeSet<HotspotKind>,
    has_optim: bool,
    optim_wants_hessian: bool,
    optim_has_branching: bool,
    optim_has_nondiff: bool,
    has_apply: bool,
    hardening: Vec<HardeningOpportunity>,
    unsupported: Vec<AuditUnsupported>,
    local_closures: HashMap<String, RExpr>,
    in_optim_context: bool,
    revisiting_closure: bool,
}

impl FnAuditAcc {
    fn visit_expr(&mut self, expr: &RExpr, loop_depth: usize) {
        if !self.revisiting_closure {
            self.check_hardening(expr);
        }

        match expr {
            RExpr::For { iter, body, .. } => {
                let next_depth = loop_depth + 1;
                self.max_loop_depth = self.max_loop_depth.max(next_depth);
                self.hotspots.insert(HotspotKind::SequentialLoop);
                self.visit_expr(iter, loop_depth);
                self.visit_expr(body, next_depth);
            }
            RExpr::While { cond, body, .. } => {
                let next_depth = loop_depth + 1;
                self.max_loop_depth = self.max_loop_depth.max(next_depth);
                self.hotspots.insert(HotspotKind::SequentialLoop);
                self.visit_expr(cond, loop_depth);
                self.visit_expr(body, next_depth);
            }
            RExpr::Assign {
                target,
                value,
                is_super,
                span,
            } => {
                if *is_super && !self.revisiting_closure {
                    self.unsupported.push(AuditUnsupported {
                        code: DiagnosticCode::E001,
                        construct: "super-assignment `<<-`".to_owned(),
                        line: span.line,
                        suggestion: "use local `<-` assignment and return updated state".to_owned(),
                    });
                }
                if let (RExpr::Ident(cname, _), RExpr::Function { body, .. }) =
                    (target.as_ref(), value.as_ref())
                {
                    self.local_closures
                        .insert(cname.clone(), body.as_ref().clone());
                }
                self.visit_expr(target, loop_depth);
                self.visit_expr(value, loop_depth);
            }
            RExpr::Namespace {
                package,
                name,
                span,
                ..
            } => {
                if package != "base" && package != "stats" && !self.revisiting_closure {
                    self.unsupported.push(AuditUnsupported {
                        code: DiagnosticCode::E002,
                        construct: format!("external package call `{package}::{name}`"),
                        line: span.line,
                        suggestion: "replace with base-R math or StatOxide kernel/domain API"
                            .to_owned(),
                    });
                }
            }
            RExpr::Call { callee, args, span } => {
                let fn_name = match callee.as_ref() {
                    RExpr::Ident(s, _) => Some(s.as_str()),
                    RExpr::Namespace { package, name, .. }
                        if package == "base" || package == "stats" =>
                    {
                        Some(name.as_str())
                    }
                    RExpr::Namespace {
                        package,
                        name,
                        span: ns_span,
                        ..
                    } => {
                        self.unsupported.push(AuditUnsupported {
                            code: DiagnosticCode::E002,
                            construct: format!("external package call `{package}::{name}(...)`"),
                            line: ns_span.line,
                            suggestion:
                                "replace external package call with pure R math or StatOxide API"
                                    .to_owned(),
                        });
                        None
                    }
                    _ => None,
                };

                if let Some(name) = fn_name {
                    if AUDIT_DYNAMIC_FNS.contains(&name) && !self.revisiting_closure {
                        self.unsupported.push(AuditUnsupported {
                            code: DiagnosticCode::E001,
                            construct: format!("dynamic R construct `{name}(...)`"),
                            line: span.line,
                            suggestion: "remove dynamic evaluation/metaprogramming".to_owned(),
                        });
                    }
                    if AUDIT_FFI_FNS.contains(&name) && !self.revisiting_closure {
                        self.unsupported.push(AuditUnsupported {
                            code: DiagnosticCode::E002,
                            construct: format!("native FFI call `{name}(...)`"),
                            line: span.line,
                            suggestion: "implement directly in pure R or StatOxide kernel"
                                .to_owned(),
                        });
                    }
                    if AUDIT_LINALG_FNS.contains(&name) {
                        self.hotspots.insert(HotspotKind::MatrixHeavy);
                    }
                    if AUDIT_APPLY_FNS.contains(&name) {
                        self.hotspots.insert(HotspotKind::ResamplingApply);
                        self.has_apply = true;
                    }
                    if self.in_optim_context {
                        if matches!(name, "ifelse" | "pmax" | "pmin" | "tan" | "digamma") {
                            self.optim_has_branching = true;
                        }
                        if AUDIT_NONDIFF_FNS.contains(&name) {
                            self.optim_has_nondiff = true;
                        }
                    }
                    if AUDIT_OPTIM_FNS.contains(&name) {
                        self.hotspots.insert(HotspotKind::NumericalOptim);
                        if matches!(name, "optim" | "nlminb" | "nlm" | "constrOptim") {
                            self.has_optim = true;
                            if matches!(name, "nlminb" | "nlm")
                                || has_named_true_arg(args, "hessian")
                            {
                                self.optim_wants_hessian = true;
                            }
                            let prev = self.in_optim_context;
                            self.in_optim_context = true;
                            for arg in args {
                                let v = match arg {
                                    RArg::Positional(e) | RArg::Named { value: e, .. } => e,
                                };
                                self.visit_expr(v, loop_depth);
                                if let RExpr::Ident(cname, _) = unwrap_grp(v)
                                    && let Some(body) = self.local_closures.get(cname).cloned()
                                {
                                    let prev_revisit = self.revisiting_closure;
                                    self.revisiting_closure = true;
                                    self.visit_expr(&body, loop_depth);
                                    self.revisiting_closure = prev_revisit;
                                }
                            }
                            self.in_optim_context = prev;
                            return;
                        }
                    }
                } else {
                    self.visit_expr(callee, loop_depth);
                }

                for arg in args {
                    let v = match arg {
                        RArg::Positional(e) | RArg::Named { value: e, .. } => e,
                    };
                    self.visit_expr(v, loop_depth);
                }
            }
            RExpr::Binary { op, lhs, rhs, .. } => {
                if matches!(op, RBinOp::MatMul) {
                    self.hotspots.insert(HotspotKind::MatrixHeavy);
                }
                self.visit_expr(lhs, loop_depth);
                self.visit_expr(rhs, loop_depth);
            }
            RExpr::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                if self.in_optim_context {
                    self.optim_has_branching = true;
                }
                self.visit_expr(cond, loop_depth);
                self.visit_expr(then_branch, loop_depth);
                if let Some(eb) = else_branch {
                    self.visit_expr(eb, loop_depth);
                }
            }
            RExpr::Block(stmts, _) => {
                for s in stmts {
                    self.visit_expr(&s.expr, loop_depth);
                }
            }
            RExpr::Function { body, .. } => {
                self.visit_expr(body, loop_depth);
            }
            RExpr::Group(inner, _) | RExpr::Unary { expr: inner, .. } => {
                self.visit_expr(inner, loop_depth);
            }
            RExpr::Index {
                target, indices, ..
            } => {
                self.visit_expr(target, loop_depth);
                for idx in indices {
                    if let RIndexArg::Expr(e) = idx {
                        self.visit_expr(e, loop_depth);
                    }
                }
            }
            RExpr::Field { target, .. } => self.visit_expr(target, loop_depth),
            RExpr::Return { value, .. } => {
                if let Some(v) = value {
                    self.visit_expr(v, loop_depth);
                }
            }
            RExpr::Float(..)
            | RExpr::Int(..)
            | RExpr::Bool(..)
            | RExpr::Str(..)
            | RExpr::Null(_)
            | RExpr::Na(_)
            | RExpr::Ident(..)
            | RExpr::Break(_)
            | RExpr::Next(_) => {}
        }
    }

    fn check_hardening(&mut self, expr: &RExpr) {
        let line = expr.span().line;
        // 1. log(sum(exp(x))), log(1 + exp(x)), log(1 - exp(x)), log(1 + x)
        if let RExpr::Call { callee, args, .. } = expr
            && is_call_named(callee, "log")
            && args.len() == 1
            && let Some(RArg::Positional(arg0)) = args.first()
        {
            let inner = unwrap_grp(arg0);
            if let RExpr::Call {
                callee: sc,
                args: sa,
                ..
            } = inner
                && is_call_named(sc, "sum")
                && sa.len() == 1
                && let Some(RArg::Positional(s0)) = sa.first()
                && is_exp_expr(s0)
            {
                self.hardening.push(HardeningOpportunity {
                    pattern: "log(sum(exp(x)))".to_owned(),
                    replacement: "so_special::logsumexp(x)".to_owned(),
                    line,
                });
                return;
            }
            if let RExpr::Binary { op, lhs, rhs, .. } = inner {
                if *op == RBinOp::Add && (is_one(lhs) || is_one(rhs)) {
                    let other = if is_one(lhs) { rhs } else { lhs };
                    if is_exp_expr(other) {
                        self.hardening.push(HardeningOpportunity {
                            pattern: "log(1 + exp(x))".to_owned(),
                            replacement: "so_special::softplus(x)".to_owned(),
                            line,
                        });
                    } else {
                        self.hardening.push(HardeningOpportunity {
                            pattern: "log(1 + x)".to_owned(),
                            replacement: "x.ln_1p()".to_owned(),
                            line,
                        });
                    }
                    return;
                }
                if *op == RBinOp::Sub && is_one(lhs) && is_exp_expr(rhs) {
                    self.hardening.push(HardeningOpportunity {
                        pattern: "log(1 - exp(x))".to_owned(),
                        replacement: "so_special::log1mexp(x)".to_owned(),
                        line,
                    });
                    return;
                }
            }
        }
        // 2. exp(x) - 1
        if let RExpr::Binary {
            op: RBinOp::Sub,
            lhs,
            rhs,
            ..
        } = expr
            && is_exp_expr(lhs)
            && is_one(rhs)
        {
            self.hardening.push(HardeningOpportunity {
                pattern: "exp(x) - 1".to_owned(),
                replacement: "x.exp_m1()".to_owned(),
                line,
            });
            return;
        }
        // 3. 1 / (1 + exp(-x))
        if let RExpr::Binary {
            op: RBinOp::Div,
            lhs,
            rhs,
            ..
        } = expr
            && is_one(lhs)
            && let RExpr::Binary {
                op: RBinOp::Add,
                lhs: dl,
                rhs: dr,
                ..
            } = unwrap_grp(rhs)
            && ((is_one(dl) && is_exp_expr(dr)) || (is_one(dr) && is_exp_expr(dl)))
        {
            self.hardening.push(HardeningOpportunity {
                pattern: "1 / (1 + exp(-x))".to_owned(),
                replacement: "so_special::expit(x)".to_owned(),
                line,
            });
        }
    }
}

fn unwrap_grp(mut e: &RExpr) -> &RExpr {
    while let RExpr::Group(inner, _) = e {
        e = inner;
    }
    e
}

fn is_call_named(callee: &RExpr, target: &str) -> bool {
    match callee {
        RExpr::Ident(n, _) => n == target,
        RExpr::Namespace { package, name, .. } if package == "base" || package == "stats" => {
            name == target
        }
        _ => false,
    }
}

fn is_one(expr: &RExpr) -> bool {
    match unwrap_grp(expr) {
        RExpr::Float(v, _) => (*v - 1.0).abs() == 0.0,
        RExpr::Int(1, _) => true,
        _ => false,
    }
}

fn is_exp_expr(expr: &RExpr) -> bool {
    matches!(
        unwrap_grp(expr),
        RExpr::Call { callee, args, .. } if is_call_named(callee, "exp") && args.len() == 1
    )
}

fn has_named_true_arg(args: &[RArg], name: &str) -> bool {
    args.iter().any(|a| {
        matches!(
            a,
            RArg::Named { name: n, value, .. }
                if n == name && matches!(unwrap_grp(value), RExpr::Bool(true, _))
        )
    })
}
