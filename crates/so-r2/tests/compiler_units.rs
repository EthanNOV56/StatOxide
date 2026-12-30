//! Unit tests covering Stage 2 lexer/parser, Stage 3 hybrid type resolution & IR
//! lowering, Stage 4 autodiff strategy selection, Stage 5 codegen hygiene, and
//! exhaustive `E001`–`E006` / `W001`–`W002` structured diagnostics.

#![allow(
    unused_crate_dependencies,
    clippy::expect_used,
    clippy::panic,
    reason = "unit and diagnostic integration test assertions"
)]

use indexmap::IndexMap;
use so_r2::{
    AdEligibility, AutodiffMode, CodegenConfig, DiagnosticCode, DiagnosticSeverity, HotspotKind,
    IrExprKind, IrType, LinAlgOp, RBinOp, RExpr, RUnaryOp, ReduceOp, ScaffoldConfig, TraceArtifact,
    TracedCall, TracedValue, TypeOverrides, UnaryMathOp, audit_r_source, audit_r_sources,
    compile_r_package_sources, compile_r_to_rust, generate_rpkg_scaffold, harden_module,
    lower_to_ir, parse_r_package_sources, parse_r_source,
};

#[test]
fn parser_enforces_exact_r_operator_precedence_and_nested_brackets() {
    // In R: `-2^2` is `-(2^2)`, `2^3^2` is `2^(3^2)`, and `x[y[1]]` closes two `[` brackets.
    let src = r#"
# Doc comment for foo
foo <- function(x, y, A) {
  a <- -2^2
  b <- 2^3^2
  c <- x[y[1]]
  d <- A[, 2]
  e <- (
    a
    + b
  )
  e + c + sum(d)
}
"#;
    let ast = parse_r_source(src, "prec.R").expect("parse valid R");
    assert_eq!(ast.stmts.len(), 1);
    assert_eq!(ast.stmts[0].doc_comments, vec!["Doc comment for foo"]);

    let RExpr::Assign { value, .. } = &ast.stmts[0].expr else {
        panic!("expected top-level assignment");
    };
    let RExpr::Function { body, .. } = value.as_ref() else {
        panic!("expected function");
    };
    let RExpr::Block(stmts, _) = body.as_ref() else {
        panic!("expected block");
    };
    assert_eq!(stmts.len(), 6);

    // Verify `-2^2` parsed as `Unary(Neg, Binary(Pow, 2, 2))`
    let RExpr::Assign { value: a_val, .. } = &stmts[0].expr else {
        panic!("expected assign a");
    };
    assert!(matches!(
        a_val.as_ref(),
        RExpr::Unary {
            op: RUnaryOp::Neg,
            expr,
            ..
        } if matches!(expr.as_ref(), RExpr::Binary { op: RBinOp::Pow, .. })
    ));

    // Verify `2^3^2` is right-associative: `Binary(Pow, 2, Binary(Pow, 3, 2))`
    let RExpr::Assign { value: b_val, .. } = &stmts[1].expr else {
        panic!("expected assign b");
    };
    assert!(matches!(
        b_val.as_ref(),
        RExpr::Binary {
            op: RBinOp::Pow,
            rhs,
            ..
        } if matches!(rhs.as_ref(), RExpr::Binary { op: RBinOp::Pow, .. })
    ));
}

#[test]
fn ir_disambiguates_scalar_vs_length1_vector_and_applies_overrides() {
    let src = r#"
scale_and_sum <- function(x, alpha) {
  sum(x) * alpha
}
"#;
    // Simulate a toy trace where BOTH `x` and `alpha` were length-1 doubles (`scalar_f64`).
    let mut trace = TraceArtifact::empty("scale.R", "example.R");
    let mut args = IndexMap::new();
    args.insert("x".to_owned(), TracedValue::scalar_f64(3.0));
    args.insert("alpha".to_owned(), TracedValue::scalar_f64(2.0));
    trace.calls.push(TracedCall {
        function: "scale_and_sum".to_owned(),
        args,
        result: TracedValue::scalar_f64(6.0),
    });

    let ast = parse_r_source(src, "scale.R").expect("parse");
    let ir = lower_to_ir(&ast, src, &trace, &TypeOverrides::default()).expect("lower");
    assert_eq!(ir.functions.len(), 1);
    let f = &ir.functions[0];
    // `x` is passed to `sum(x)` -> statically upgraded to VecF64; `alpha` stays ScalarF64!
    assert_eq!(f.params[0].ty, IrType::VecF64);
    assert_eq!(f.params[1].ty, IrType::ScalarF64);

    // Explicit `--override alpha=vec_f64` overrides trace + static inference.
    let mut ov = TypeOverrides::default();
    ov.insert_spec("alpha=vec_f64").expect("valid override");
    let ir_ov = lower_to_ir(&ast, src, &trace, &ov).expect("lower with override");
    assert_eq!(ir_ov.functions[0].params[1].ty, IrType::VecF64);
}

#[test]
fn ir_pattern_matches_softplus_logsumexp_crossprod_trace_and_warns_w002() {
    let src = r#"
patterns <- function(X, v, n) {
  g <- t(X) %*% X
  tr <- sum(diag(g))
  sp <- sum(log(1 + exp(v)))
  lse <- log(sum(exp(v)))
  acc <- 0.0
  for (i in 1:n) {
    acc <- acc + i
  }
  tr + sp + lse + acc
}
"#;
    let mut ov = TypeOverrides::default();
    ov.insert_spec("X=mat_f64").expect("X");
    ov.insert_spec("v=vec_f64").expect("v");
    ov.insert_spec("n=i64").expect("n");

    let ast = parse_r_source(src, "patterns.R").expect("parse");
    let ir = lower_to_ir(&ast, src, &TraceArtifact::empty("patterns.R", "none"), &ov)
        .expect("lower patterns");

    // Verify `W002` emitted for `for (i in 1:n)`
    assert!(
        ir.warnings.iter().any(|w| w.code == DiagnosticCode::W002),
        "expected W002 for 1:n loop, got {:?}",
        ir.warnings
    );

    let body = &ir.functions[0].body;
    // g <- t(X) %*% X -> CrossprodSelf
    assert!(matches!(
        &body[0],
        so_r2::IrStmt::Let {
            value: so_r2::IrExpr {
                kind: IrExprKind::LinAlg(LinAlgOp::CrossprodSelf(_)),
                ..
            },
            ..
        }
    ));
    // tr <- sum(diag(g)) -> Trace
    assert!(matches!(
        &body[1],
        so_r2::IrStmt::Let {
            value: so_r2::IrExpr {
                kind: IrExprKind::LinAlg(LinAlgOp::Trace(_)),
                ..
            },
            ..
        }
    ));
    // sp <- sum(log(1 + exp(v))) -> Reduce(Sum, UnaryMath(Softplus, v))
    assert!(matches!(
        &body[2],
        so_r2::IrStmt::Let {
            value: so_r2::IrExpr {
                kind: IrExprKind::Reduce {
                    op: ReduceOp::Sum,
                    arg,
                },
                ..
            },
            ..
        } if matches!(arg.kind, IrExprKind::UnaryMath { op: UnaryMathOp::Softplus, .. })
    ));
    // lse <- log(sum(exp(v))) -> Reduce(LogSumExp, v)
    assert!(matches!(
        &body[3],
        so_r2::IrStmt::Let {
            value: so_r2::IrExpr {
                kind: IrExprKind::Reduce {
                    op: ReduceOp::LogSumExp,
                    ..
                },
                ..
            },
            ..
        }
    ));
}

#[test]
fn diagnostics_suite_rejects_dynamic_r_external_cran_untraced_params_and_non_diff_ad() {
    let empty_trace = TraceArtifact::empty("bad.R", "none");

    // 1. E001: eval(parse(...))
    let src_eval = "bad_eval <- function(s) {\n  eval(parse(text = s))\n}\n";
    let mut ov_s = TypeOverrides::default();
    ov_s.insert_spec("s=str").expect("ov");
    let cfg_s = CodegenConfig {
        overrides: ov_s,
        ..CodegenConfig::default()
    };
    let diags = compile_r_to_rust(src_eval, "bad_eval.R", &empty_trace, &cfg_s)
        .expect_err("eval(parse(...)) must fail");
    assert_eq!(diags[0].code, DiagnosticCode::E001);
    assert_eq!(diags[0].severity, DiagnosticSeverity::Error);
    assert_eq!(diags[0].span.line, 2);
    assert!(diags[0].snippet.is_some());
    assert!(diags[0].suggestion.is_some());

    // 2. E001: super-assignment `<<-`
    let src_super = "bad_super <- function(x) {\n  x <<- x + 1\n  x\n}\n";
    let mut ov_x = TypeOverrides::default();
    ov_x.insert_spec("x=f64").expect("ov");
    let cfg_x = CodegenConfig {
        overrides: ov_x,
        ..CodegenConfig::default()
    };
    let diags = compile_r_to_rust(src_super, "bad_super.R", &empty_trace, &cfg_x)
        .expect_err("<<- must fail");
    assert_eq!(diags[0].code, DiagnosticCode::E001);
    assert_eq!(diags[0].span.line, 2);

    // 3. E002: external CRAN package `dplyr::mutate(...)`
    let src_cran = "bad_cran <- function(df) {\n  dplyr::mutate(df, z = 1)\n}\n";
    let mut ov_df = TypeOverrides::default();
    ov_df.insert_spec("df=vec_f64").expect("ov");
    let cfg_df = CodegenConfig {
        overrides: ov_df,
        ..CodegenConfig::default()
    };
    let diags = compile_r_to_rust(src_cran, "bad_cran.R", &empty_trace, &cfg_df)
        .expect_err("dplyr::mutate must fail");
    assert_eq!(diags[0].code, DiagnosticCode::E002);
    assert_eq!(diags[0].span.line, 2);
    assert!(diags[0].message.contains("dplyr::mutate"));

    // 4. E003: ambiguous untraced parameter without trace or override
    let src_untraced = "untraced_fn <- function(X, y) {\n  crossprod(X, y)\n}\n";
    let diags = compile_r_to_rust(
        src_untraced,
        "untraced.R",
        &empty_trace,
        &CodegenConfig::default(),
    )
    .expect_err("untraced params must fail with E003");
    assert!(diags.iter().all(|d| d.code == DiagnosticCode::E003));
    assert!(diags.len() >= 2);
    assert_eq!(diags[0].span.line, 1);
    assert!(diags[0].message.contains("`X`"));
    assert!(diags[1].message.contains("`y`"));
    assert!(
        diags[0]
            .suggestion
            .as_deref()
            .unwrap_or("")
            .contains("--override")
    );

    // 5. E004 (require_ad = true) vs W001 (require_ad = false): non-differentiable `floor` in optim()
    let src_nondiff = r#"
step_opt <- function(y) {
  obj <- function(b) {
    sum((y - floor(b[1]))^2)
  }
  fit <- optim(c(0.0), obj, method = "BFGS")
  fit$par
}
"#;
    let mut ov_y = TypeOverrides::default();
    ov_y.insert_spec("y=vec_f64").expect("ov");

    let cfg_req = CodegenConfig {
        overrides: ov_y.clone(),
        require_ad: true,
        ..CodegenConfig::default()
    };
    let diags = compile_r_to_rust(src_nondiff, "nondiff.R", &empty_trace, &cfg_req)
        .expect_err("floor() under --require-ad must fail with E004");
    assert_eq!(diags[0].code, DiagnosticCode::E004);
    assert_eq!(diags[0].span.line, 4);

    let cfg_fb = CodegenConfig {
        overrides: ov_y,
        require_ad: false,
        ..CodegenConfig::default()
    };
    let artifact = compile_r_to_rust(src_nondiff, "nondiff.R", &empty_trace, &cfg_fb)
        .expect("should gracefully fall back to FiniteDiffObjective with W001");
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::FiniteDiff));
    assert!(
        artifact
            .diagnostics
            .iter()
            .any(|d| d.code == DiagnosticCode::W001)
    );
    assert!(artifact.rust_source.contains("FiniteDiffObjective"));

    // 6. E006: syntax error
    let src_bad_syntax = "broken <- function(x {\n  x + 1\n}\n";
    let diags = compile_r_to_rust(
        src_bad_syntax,
        "broken.R",
        &empty_trace,
        &CodegenConfig::default(),
    )
    .expect_err("syntax error must fail with E006");
    assert_eq!(diags[0].code, DiagnosticCode::E006);
    assert_eq!(diags[0].span.line, 1);
}

#[test]
fn codegen_hygiene_contains_zero_unwrap_expect_panic_or_unsafe() {
    let src = r#"
clean_ridge <- function(X, y, lambda) {
  p <- ncol(X)
  A <- crossprod(X) + lambda * diag(p)
  beta <- solve(A, crossprod(X, y))
  list(coef = beta, norm = sum(beta^2))
}
"#;
    let mut ov = TypeOverrides::default();
    ov.insert_spec("X=mat_f64").expect("X");
    ov.insert_spec("y=vec_f64").expect("y");
    ov.insert_spec("lambda=f64").expect("lambda");
    let cfg = CodegenConfig {
        module_name: "clean_ridge".to_owned(),
        overrides: ov,
        ..CodegenConfig::default()
    };
    let artifact = compile_r_to_rust(
        src,
        "clean_ridge.R",
        &TraceArtifact::empty("clean_ridge.R", "offline"),
        &cfg,
    )
    .expect("compile clean_ridge");

    assert!(artifact.rust_source.contains("#![forbid(unsafe_code)]"));
    assert!(!artifact.rust_source.contains(".unwrap("));
    assert!(!artifact.rust_source.contains(".expect("));
    assert!(!artifact.rust_source.contains("panic!("));
    assert!(!artifact.rust_source.contains("unsafe {"));
    assert!(!artifact.oracle_test_source.contains(".unwrap("));
    assert!(!artifact.oracle_test_source.contains(".expect("));
    assert!(!artifact.oracle_test_source.contains("panic!("));
}

#[test]
fn compiler_hardening_covers_loop_scoping_svd_outer_mad_scale_and_recurrent_ad() {
    let src = r#"
hardened_idioms <- function(X, y) {
  n <- nrow(X)
  Z <- scale(X, center = TRUE, scale = TRUE)
  sv <- svd(Z)
  out_mat <- outer(sv$d, sv$d)
  m_scale <- mad(y)
  rc <- rev(cumsum(rev(y)))
  # Verify loop-scoped variables do not leak into subsequent outer re-bindings
  for (k in seq_len(2L)) {
    tmp <- y + k
  }
  tmp <- y * 2.0
  # Recurrent active loop inside optim() -> ReverseGraph AD
  obj <- function(theta) {
    h <- numeric(n)
    h[1] <- exp(theta[1])
    for (t in 2:n) {
      h[t] <- exp(theta[1]) + plogis(theta[2]) * h[t - 1]
    }
    sum(h)
  }
  fit <- optim(c(0.0, 0.0), obj, method = "BFGS", hessian = TRUE)
  list(
    d = sv$d,
    m = m_scale,
    rc = rc,
    tmp = tmp,
    tr = sum(diag(out_mat)),
    par = fit$par
  )
}
"#;
    let mut ov = TypeOverrides::default();
    ov.insert_spec("X=mat_f64").expect("X");
    ov.insert_spec("y=vec_f64").expect("y");
    let cfg = CodegenConfig {
        module_name: "hardened_idioms".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        overrides: ov,
        ..CodegenConfig::default()
    };
    let artifact = compile_r_to_rust(
        src,
        "hardened_idioms.R",
        &TraceArtifact::empty("hardened_idioms.R", "offline"),
        &cfg,
    )
    .expect("compile hardened_idioms");

    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ReverseGraph));
    assert!(artifact.rust_source.contains("SvdSolver::factor_thin"));
    assert!(
        artifact
            .rust_source
            .contains("so_linalg::outer_product(so_linalg::col_ref_from_slice(")
    );
    assert!(artifact.rust_source.contains("so_r2_scale("));
    assert!(artifact.rust_source.contains("so_r2_mad("));
    assert!(artifact.rust_source.contains("let tmp ="));
    assert!(!artifact.rust_source.contains(".unwrap("));
    assert!(!artifact.rust_source.contains(".expect("));
    assert!(!artifact.rust_source.contains("panic!("));
}

#[test]
fn codegen_emits_so_linalg_primitives_for_mat_ops_crossprod_scale_and_hessian() {
    let src = r#"
linalg_emit_test <- function(A, B, y) {
  C <- A + B
  D <- C - B
  cp <- crossprod(D, y)
  sc <- scale(D, center = FALSE, scale = TRUE)
  obj <- function(par) {
    -sum((par - cp)^2)
  }
  fit <- optim(c(0.0, 0.0), obj, method = "BFGS", control = list(fnscale = -1), hessian = TRUE)
  list(par = fit$par, sc = sc, h = fit$hessian)
}
"#;
    let mut ov = TypeOverrides::default();
    ov.insert_spec("A=mat_f64").expect("A");
    ov.insert_spec("B=mat_f64").expect("B");
    ov.insert_spec("y=vec_f64").expect("y");

    let cfg_graph = CodegenConfig {
        module_name: "linalg_emit_graph".to_owned(),
        ad_mode: AutodiffMode::ReverseGraph,
        require_ad: true,
        overrides: ov.clone(),
        ..CodegenConfig::default()
    };
    let art_graph = compile_r_to_rust(
        src,
        "linalg_emit_test.R",
        &TraceArtifact::empty("linalg_emit_test.R", "offline"),
        &cfg_graph,
    )
    .expect("compile ReverseGraph");
    assert!(art_graph.rust_source.contains("so_linalg::mat_add("));
    assert!(art_graph.rust_source.contains("so_linalg::mat_sub("));
    assert!(!art_graph.rust_source.contains("so_r2_mat_binop("));
    assert!(
        art_graph
            .rust_source
            .contains("so_linalg::compensated_gemv_t_into(0.0_f64, &mut out, 1.0_f64, x, y)?")
    );
    assert!(
        art_graph
            .rust_source
            .contains("so_linalg::l2_norm(&col_buf)")
    );
    assert!(
        art_graph
            .rust_source
            .contains("so_linalg::mat_scal_in_place(-1.0_f64, __h.as_mut())?")
    );

    let cfg_dual = CodegenConfig {
        module_name: "linalg_emit_dual".to_owned(),
        ad_mode: AutodiffMode::ForwardDual,
        require_ad: true,
        overrides: ov,
        ..CodegenConfig::default()
    };
    let art_dual = compile_r_to_rust(
        src,
        "linalg_emit_test.R",
        &TraceArtifact::empty("linalg_emit_test.R", "offline"),
        &cfg_dual,
    )
    .expect("compile ForwardDual");
    assert!(
        art_dual
            .rust_source
            .contains("so_linalg::symmetrize(&mut __hmat)?")
    );
    assert!(art_dual.rust_source.contains("so_autodiff::HyperDual"));
}

#[test]
fn audit_static_ast_analyzer_classifies_hotspots_ad_hardening_blockers_and_json_md() {
    let src = r#"
garch_nested <- function(y, n, m) {
  acc <- 0.0
  for (i in seq_len(n)) {
    for (j in seq_len(m)) {
      acc <- acc + y[i]
    }
  }
  acc
}

mle_hessian <- function(x) {
  obj <- function(theta) {
    a <- log(sum(exp(x * theta[1])))
    b <- log(1 + exp(theta[1]))
    c <- log(1 + theta[1])
    d <- exp(theta[1]) - 1
    e <- 1 / (1 + exp(-theta[1]))
    f <- log(1 - exp(-abs(theta[1]) - 0.1))
    a + b + c + d + e + f
  }
  optim(c(0.5), obj, method = "BFGS", hessian = TRUE)
}

piecewise_opt <- function(y) {
  obj <- function(b) {
    sum(ifelse(y > b[1], y - b[1], 0.0))
  }
  optim(c(0.0), obj, method = "BFGS")
}

nondiff_opt <- function(y) {
  obj <- function(b) {
    sum((y - floor(b[1]))^2)
  }
  optim(c(0.0), obj, method = "BFGS")
}

boot_apply <- function(X) {
  apply(X, 2, mean)
}

blocked_fn <- function(df) {
  x <<- 1
  eval(parse(text = "1"))
  dplyr::mutate(df, z = 1)
}
"#;

    let report = audit_r_source(src, "audit_demo.R");
    assert!(report.parse_diagnostics.is_empty());
    assert_eq!(report.summary.total_functions, 6);
    assert_eq!(report.summary.compilable_functions, 5);
    assert_eq!(report.summary.blocked_functions, 1);
    assert_eq!(report.summary.parallel_candidates, 1);

    let garch = report
        .functions
        .iter()
        .find(|f| f.name == "garch_nested")
        .expect("garch_nested");
    assert_eq!(garch.max_loop_depth, 2);
    assert!(garch.hotspots.contains(&HotspotKind::SequentialLoop));

    let mle = report
        .functions
        .iter()
        .find(|f| f.name == "mle_hessian")
        .expect("mle_hessian");
    assert!(mle.hotspots.contains(&HotspotKind::NumericalOptim));
    assert_eq!(mle.ad_eligibility, AdEligibility::HyperDual);
    assert_eq!(mle.hardening_opportunities.len(), 6);

    let pw = report
        .functions
        .iter()
        .find(|f| f.name == "piecewise_opt")
        .expect("piecewise_opt");
    assert_eq!(pw.ad_eligibility, AdEligibility::ForwardDual);

    let nd = report
        .functions
        .iter()
        .find(|f| f.name == "nondiff_opt")
        .expect("nondiff_opt");
    assert_eq!(nd.ad_eligibility, AdEligibility::FiniteDiff);

    let ba = report
        .functions
        .iter()
        .find(|f| f.name == "boot_apply")
        .expect("boot_apply");
    assert!(ba.hotspots.contains(&HotspotKind::ResamplingApply));
    assert!(ba.parallel_candidate);

    let blk = report
        .functions
        .iter()
        .find(|f| f.name == "blocked_fn")
        .expect("blocked_fn");
    assert!(blk.unsupported.len() >= 3);

    let md = report.render_markdown();
    assert!(md.contains("`so-r2` Static Migration Audit"));
    assert!(md.contains("mle_hessian"));
    assert!(md.contains("so_special::log1mexp"));

    let json = report.to_json_pretty().expect("serialize audit json");
    let roundtrip: so_r2::AuditReport = serde_json::from_str(&json).expect("deserialize audit");
    assert_eq!(roundtrip.summary, report.summary);

    // Multi-file package audit
    let pkg_report = audit_r_sources(
        "demo_pkg",
        &[
            ("R/a.R", "f1 <- function(X) crossprod(X)\n"),
            ("R/b.R", "f2 <- function(x) sapply(x, function(v) v^2)\n"),
        ],
    );
    assert_eq!(pkg_report.files_scanned.len(), 2);
    assert_eq!(pkg_report.summary.total_functions, 2);
    assert!(
        pkg_report.functions[0]
            .hotspots
            .contains(&HotspotKind::MatrixHeavy)
    );
    assert!(pkg_report.functions[1].parallel_candidate);
}

#[test]
fn package_multifile_topological_callgraph_cycle_rejection_and_s3_impl_lowering() {
    // Methods and callers appear in earlier files alphabetically than constructor and helpers!
    let files = [
        (
            "R/01_methods.R",
            r#"
predict <- function(object, ...) UseMethod("predict")

predict.my_ridge <- function(object, Xnew, ...) {
  as.vector(Xnew %*% object$coef)
}

vcov.my_ridge <- function(object, ...) {
  object$vcov
}

summary.my_ridge <- function(object, ...) {
  sum(object$coef^2)
}

confint.my_ridge <- function(object, level = 0.95, ...) {
  object$coef * level
}
"#,
        ),
        (
            "R/02_fit.R",
            r#"
my_ridge <- function(X, y, lambda) {
  A <- gram_penalized(X, lambda)
  beta <- solve(A, crossprod(X, y))
  V <- solve(A)
  structure(list(coef = beta, vcov = V), class = "my_ridge")
}
"#,
        ),
        (
            "R/03_helpers.R",
            r#"
gram_penalized <- function(X, lambda) {
  p <- ncol(X)
  crossprod(X) + lambda * diag(p)
}
"#,
        ),
    ];

    let plan = parse_r_package_sources(&files).expect("parse multi-file package");
    let pos_helper = plan
        .topo_order
        .iter()
        .position(|n| n == "gram_penalized")
        .expect("helper in topo order");
    let pos_fit = plan
        .topo_order
        .iter()
        .position(|n| n == "my_ridge")
        .expect("fit in topo order");
    assert!(
        pos_helper < pos_fit,
        "callee `gram_penalized` must precede caller `my_ridge`: {:?}",
        plan.topo_order
    );
    assert_eq!(plan.s3_methods.len(), 4);

    let mut ov = TypeOverrides::default();
    ov.insert_spec("X=mat_f64").expect("X");
    ov.insert_spec("y=vec_f64").expect("y");
    ov.insert_spec("lambda=f64").expect("lambda");
    ov.insert_spec("Xnew=mat_f64").expect("Xnew");

    let cfg = CodegenConfig {
        module_name: "my_ridge_pkg".to_owned(),
        overrides: ov,
        ..CodegenConfig::default()
    };

    let (ir_mod, artifact) = compile_r_package_sources(
        &files,
        &TraceArtifact::empty("my_ridge_pkg", "offline"),
        &cfg,
    )
    .expect("compile multi-file S3 package");

    assert!(ir_mod.structs.iter().any(|s| s.name == "MyRidgeResult"));
    assert!(artifact.rust_source.contains("impl MyRidgeResult {"));
    assert!(artifact.rust_source.contains("pub fn predict(&self,"));
    assert!(artifact.rust_source.contains("pub fn vcov(&self)"));
    assert!(artifact.rust_source.contains("pub fn summary(&self)"));
    assert!(artifact.rust_source.contains("pub fn confint(&self,"));
    assert!(artifact.rust_source.contains("gram_penalized("));
    assert!(!artifact.rust_source.contains("UseMethod"));

    // Verify cyclic recursion is rejected cleanly (direct and mutual cycles).
    let direct_cycle = [("R/cyc.R", "rec <- function(x) rec(x - 1)\n")];
    let diags = parse_r_package_sources(&direct_cycle).expect_err("direct recursion must fail");
    assert_eq!(diags[0].code, DiagnosticCode::E005);
    assert!(diags[0].message.contains("cyclic recursion"));

    let mutual_cycle = [
        ("R/a.R", "fa <- function(x) fb(x)\n"),
        ("R/b.R", "fb <- function(x) fa(x)\n"),
    ];
    let diags2 = parse_r_package_sources(&mutual_cycle).expect_err("mutual recursion must fail");
    assert_eq!(diags2[0].code, DiagnosticCode::E005);
    assert!(diags2[0].message.contains("cyclic recursion"));
}

#[test]
fn scaffold_rpkg_emits_savvy_and_pyo3_skeletons_with_s3_namespace_and_hygiene() {
    let files = [(
        "R/fit.R",
        r#"
ridge_est <- function(X, y, lambda) {
  p <- ncol(X)
  beta <- solve(crossprod(X) + lambda * diag(p), crossprod(X, y))
  structure(list(coef = beta), class = "ridge_est")
}
predict.ridge_est <- function(object, Xnew) {
  as.vector(Xnew %*% object$coef)
}
"#,
    )];
    let mut ov = TypeOverrides::default();
    ov.insert_spec("X=mat_f64").expect("X");
    ov.insert_spec("y=vec_f64").expect("y");
    ov.insert_spec("lambda=f64").expect("lambda");
    ov.insert_spec("Xnew=mat_f64").expect("Xnew");

    let cfg = CodegenConfig {
        module_name: "ridgepkg".to_owned(),
        overrides: ov,
        parallel: true,
        ..CodegenConfig::default()
    };
    let (ir_mod, artifact) =
        compile_r_package_sources(&files, &TraceArtifact::empty("ridgepkg", "offline"), &cfg)
            .expect("compile package");

    let scaf_cfg = ScaffoldConfig {
        package_name: "ridgepkg".to_owned(),
        emit_savvy: true,
        emit_pyo3: true,
        enable_parallel: true,
        ..ScaffoldConfig::default()
    };
    let bundle = generate_rpkg_scaffold(&ir_mod, &artifact, &scaf_cfg);

    let desc = bundle.get("DESCRIPTION").expect("DESCRIPTION");
    assert!(desc.contains("Package: ridgepkg"));

    let ns = bundle.get("NAMESPACE").expect("NAMESPACE");
    assert!(ns.contains("useDynLib(ridgepkg, .registration = TRUE)"));
    assert!(ns.contains("export(ridge_est)"));
    assert!(ns.contains("S3method(predict, ridge_est)"));

    let makevars = bundle.get("src/Makevars").expect("src/Makevars");
    assert!(makevars.contains("cargo build --lib --release"));

    let rust_toml = bundle.get("src/rust/Cargo.toml").expect("savvy Cargo.toml");
    assert!(rust_toml.contains("savvy ="));
    assert!(rust_toml.contains("so-core ="));
    assert!(rust_toml.contains("rayon ="));

    let savvy_lib = bundle.get("src/rust/src/lib.rs").expect("savvy lib.rs");
    assert!(savvy_lib.contains("#![forbid(unsafe_code)]"));
    assert!(savvy_lib.contains("#[savvy]"));
    assert!(!savvy_lib.contains(".unwrap("));
    assert!(!savvy_lib.contains(".expect("));
    assert!(!savvy_lib.contains("panic!("));

    let r_wrap = bundle.get("R/ridgepkg.R").expect("R wrapper");
    assert!(r_wrap.contains("ridge_est <- function(X, y, lambda)"));

    let pyproj = bundle
        .get("python/pyproject.toml")
        .expect("python/pyproject.toml");
    assert!(pyproj.contains("maturin"));

    let py_toml = bundle.get("python/Cargo.toml").expect("python/Cargo.toml");
    assert!(py_toml.contains("pyo3 ="));
    assert!(py_toml.contains("abi3-py311"));

    let py_lib = bundle.get("python/src/lib.rs").expect("python/src/lib.rs");
    assert!(py_lib.contains("#![forbid(unsafe_code)]"));
    assert!(py_lib.contains("#[pyfunction]"));
    assert!(py_lib.contains("#[pymodule]"));
    assert!(!py_lib.contains(".unwrap("));
    assert!(!py_lib.contains("panic!("));
}

#[test]
fn expanded_r_primitives_optimizers_functionals_parallel_rng_and_stats() {
    let src = r#"
full_primitives <- function(X, y, ui, ci, df) {
  # 1. nlminb, nlm, constrOptim
  obj <- function(b) {
    sum((y - as.vector(X %*% b))^2)
  }
  r_nlminb <- nlminb(c(0.0, 0.0), obj, lower = c(-5.0, -5.0), upper = c(5.0, 5.0))
  r_nlm <- nlm(obj, c(0.0, 0.0))
  r_constr <- constrOptim(c(0.5, 0.5), obj, NULL, ui, ci)

  # 2. Statistical, NA, eigendecomp, regression, formula, quadrature
  na_mask <- is.na(y)
  y_clean <- na.omit(y)
  pos_idx <- which(y_clean > 0.0)
  cs <- cumsum(y_clean)
  ys <- sort(y_clean)
  yo <- order(y_clean)
  G <- crossprod(X)
  eg <- eigen(G, symmetric = TRUE)
  mm <- model.matrix(y ~ x1 + x2, df)
  ols <- lm.fit(X, y)
  glm_r <- glm.fit(X, y, family = binomial())
  q <- integrate(function(t) exp(-t^2), 0.0, 1.0)

  # 3. Functionals + RNG
  col_m <- apply(X, 2, mean)
  mc_draws <- sapply(seq_len(4L), function(k) mean(rnorm(10L, 0.0, 1.0)) + mean(runif(10L, 0.0, 1.0)))

  list(
    par_nb = r_nlminb$par,
    val_nb = r_nlminb$objective,
    est_nlm = r_nlm$estimate,
    min_nlm = r_nlm$minimum,
    par_c = r_constr$par,
    n_na = sum(as.numeric(na_mask)),
    n_pos = length(pos_idx),
    cs_sum = sum(cs) + sum(ys) + sum(as.numeric(yo)),
    eig_vals = eg$values,
    mm_nr = nrow(mm),
    ols_b = ols$coefficients,
    glm_b = glm_r$coefficients,
    quad_v = q$value,
    col_m = col_m,
    mc = mc_draws
  )
}
"#;
    let mut ov = TypeOverrides::default();
    ov.insert_spec("X=mat_f64").expect("X");
    ov.insert_spec("y=vec_f64").expect("y");
    ov.insert_spec("ui=mat_f64").expect("ui");
    ov.insert_spec("ci=vec_f64").expect("ci");
    ov.insert_spec("df=table").expect("df");

    // Sequential mode (`parallel = false`)
    let cfg_seq = CodegenConfig {
        module_name: "full_prims_seq".to_owned(),
        overrides: ov.clone(),
        parallel: false,
        ..CodegenConfig::default()
    };
    let art_seq = compile_r_to_rust(
        src,
        "full_prims.R",
        &TraceArtifact::empty("full_prims.R", "offline"),
        &cfg_seq,
    )
    .expect("compile sequential primitives");

    assert!(art_seq.rust_source.contains("rng: &mut so_core::SoRng"));
    assert!(art_seq.rust_source.contains("so_optim::minimize_lbfgs_b("));
    assert!(art_seq.rust_source.contains("so_optim::minimize_lbfgs("));
    assert!(
        art_seq
            .rust_source
            .contains("so_linalg::SymEigSolver::factor(")
    );
    assert!(art_seq.rust_source.contains("so_formula::Formula::parse("));
    assert!(art_seq.rust_source.contains("so_reg::OlsModel::fit("));
    assert!(art_seq.rust_source.contains("so_reg::GlmModel::fit("));
    assert!(art_seq.rust_source.contains("so_special::quad_adaptive("));
    assert!(art_seq.rust_source.contains("standard_normal()"));
    assert!(art_seq.rust_source.contains(".uniform("));
    assert!(art_seq.rust_source.contains(".is_nan()"));
    assert!(!art_seq.rust_source.contains("rayon::prelude::*"));

    // Parallel mode (`--parallel`)
    let cfg_par = CodegenConfig {
        module_name: "full_prims_par".to_owned(),
        overrides: ov,
        parallel: true,
        ..CodegenConfig::default()
    };
    let art_par = compile_r_to_rust(
        src,
        "full_prims.R",
        &TraceArtifact::empty("full_prims.R", "offline"),
        &cfg_par,
    )
    .expect("compile parallel primitives");

    assert!(art_par.rust_source.contains("rayon::prelude::*"));
    assert!(art_par.rust_source.contains("into_par_iter()"));
    assert!(art_par.rust_source.contains("rng.split_streams("));
    assert!(!art_par.rust_source.contains(".unwrap("));
    assert!(!art_par.rust_source.contains("panic!("));
}

#[test]
fn hyperdual_second_order_newton_and_automatic_numerical_hardening_pass() {
    // 1. Test automatic numerical hardening on all 6 canonical expressions.
    let hard_src = r#"
harden_all <- function(v, x) {
  a <- log(sum(exp(v)))
  b <- sum(log(1 + exp(v)))
  c <- log(1 + x)
  d <- exp(x) - 1
  e <- 1 / (1 + exp(-x))
  f <- log(1 - exp(-abs(x) - 0.5))
  a + b + c + d + e + f
}
"#;
    let mut ov = TypeOverrides::default();
    ov.insert_spec("v=vec_f64").expect("v");
    ov.insert_spec("x=f64").expect("x");

    let ast = parse_r_source(hard_src, "harden.R").expect("parse");
    let mut ir = lower_to_ir(
        &ast,
        hard_src,
        &TraceArtifact::empty("harden.R", "offline"),
        &ov,
    )
    .expect("lower");
    let rewrites = harden_module(&mut ir);
    // Note: log(sum(exp(v))) and log(1 + exp(v)) are already recognized at IR lowering,
    // while log(1+x), exp(x)-1, 1/(1+exp(-x)), log(1-exp(...)) are rewritten by harden_module!
    assert!(
        rewrites >= 4,
        "expected >= 4 hardening rewrites, got {rewrites}"
    );

    let cfg_h = CodegenConfig {
        module_name: "hardened_out".to_owned(),
        overrides: ov,
        ..CodegenConfig::default()
    };
    let art_h = compile_r_to_rust(
        hard_src,
        "harden.R",
        &TraceArtifact::empty("harden.R", "offline"),
        &cfg_h,
    )
    .expect("compile hardened_out");
    assert!(art_h.rust_source.contains("so_special::logsumexp("));
    assert!(art_h.rust_source.contains("so_special::softplus("));
    assert!(art_h.rust_source.contains(".ln_1p()"));
    assert!(art_h.rust_source.contains(".exp_m1()"));
    assert!(art_h.rust_source.contains("so_special::expit("));
    assert!(art_h.rust_source.contains("so_special::log1mexp("));

    // 2. Test HyperDual 2nd-order Newton (`TwiceDiffObjective` + `minimize_trust_region_ncg` + exact Hessian).
    let newton_src = r#"
logistic_newton <- function(X, y) {
  nll <- function(beta) {
    eta <- as.vector(X %*% beta)
    sum(log(1 + exp(eta)) - y * eta)
  }
  fit <- optim(c(0.0, 0.0), nll, method = "BFGS", hessian = TRUE)
  list(coef = fit$par, hess = fit$hessian, val = fit$value)
}
"#;
    let mut ov_n = TypeOverrides::default();
    ov_n.insert_spec("X=mat_f64").expect("X");
    ov_n.insert_spec("y=vec_f64").expect("y");
    let cfg_hd = CodegenConfig {
        module_name: "logistic_newton".to_owned(),
        ad_mode: AutodiffMode::HyperDual,
        require_ad: true,
        overrides: ov_n,
        ..CodegenConfig::default()
    };
    let art_hd = compile_r_to_rust(
        newton_src,
        "logistic_newton.R",
        &TraceArtifact::empty("logistic_newton.R", "offline"),
        &cfg_hd,
    )
    .expect("compile HyperDual Newton");

    assert_eq!(art_hd.ad_strategy_used, Some(AutodiffMode::HyperDual));
    assert!(art_hd.rust_source.contains("so_optim::TwiceDiffObjective"));
    assert!(
        art_hd
            .rust_source
            .contains("so_optim::minimize_trust_region_ncg(")
    );
    assert!(art_hd.rust_source.contains("so_autodiff::HyperDual"));
    assert!(art_hd.rust_source.contains("__out.d12"));
    assert!(
        art_hd
            .rust_source
            .contains("so_linalg::symmetrize(&mut __hmat)?")
    );
    assert!(!art_hd.rust_source.contains(".unwrap("));
    assert!(!art_hd.rust_source.contains("panic!("));
}
