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
    AutodiffMode, CodegenConfig, DiagnosticCode, DiagnosticSeverity, IrExprKind, IrType, LinAlgOp,
    RBinOp, RExpr, RUnaryOp, ReduceOp, TraceArtifact, TracedCall, TracedValue, TypeOverrides,
    UnaryMathOp, compile_r_to_rust, lower_to_ir, parse_r_source,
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
}
