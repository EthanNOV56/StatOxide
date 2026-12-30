//! Lightweight pure-Rust static R-code hotspot and numerical-hardening analyzer preview
//! for the StatOxide browser playground (`so_r2_audit_preview` demo).
//!
//! Kept self-contained inside `so-wasm` so `so-wasm` and `so-r2` remain mutually independent
//! surface siblings per `tools/policy.toml`.

use serde::{Deserialize, Serialize};

/// Input parameters for the `so_r2_audit_preview` demo.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct AuditPreviewParams {
    /// R source code snippet to analyze statically.
    #[serde(default = "default_r_code")]
    pub(crate) r_code: String,
}

impl Default for AuditPreviewParams {
    fn default() -> Self {
        Self {
            r_code: default_r_code(),
        }
    }
}

/// Default realistic R estimator snippet showcasing loops, `optim`, and numerical hardening.
pub(crate) fn default_r_code() -> String {
    [
        "fit_ridge_logit <- function(X, y, lambda = 0.1) {",
        "  n <- nrow(X)",
        "  p <- ncol(X)",
        "  nll <- function(beta) {",
        "    eta <- X %*% beta",
        "    loss <- sum(log(1 + exp(eta)) - y * eta)",
        "    loss + 0.5 * lambda * sum(beta * beta)",
        "  }",
        "  opt <- optim(rep(0, p), nll, method = \"BFGS\", hessian = TRUE)",
        "  probs <- 1 / (1 + exp(-(X %*% opt$par)))",
        "  list(par = opt$par, value = opt$value, probs = probs)",
        "}",
        "",
        "bootstrap_means <- function(x, B = 2000) {",
        "  out <- numeric(B)",
        "  for (b in seq_len(B)) {",
        "    idx <- sample.int(length(x), replace = TRUE)",
        "    out[b] <- mean(x[idx])",
        "  }",
        "  out",
        "}",
    ]
    .join("\n")
}

/// Static analysis summary for a single detected R function (or top-level script).
#[derive(Debug, Clone, Serialize)]
pub(crate) struct FunctionAuditPreview {
    /// Function identifier (or `"<top_level>"` when no `function(...)` definition is found).
    pub(crate) name: String,
    /// Number of source lines in the function span.
    pub(crate) line_count: usize,
    /// Maximum detected control-flow loop depth (`for` / `while` / `repeat`).
    pub(crate) max_loop_depth: usize,
    /// Primary hotspot classification.
    pub(crate) hotspot_class: String,
    /// Recommended `so-autodiff` lowering mode.
    pub(crate) ad_eligibility: String,
    /// Expected portable `--release` Rust speedup band over scalar R.
    pub(crate) estimated_speedup_band: String,
    /// Detected numerical-hardening rewrite opportunities.
    pub(crate) hardening_suggestions: Vec<String>,
    /// Unsupported dynamic R metaprogramming constructs detected, if any.
    pub(crate) unsupported_constructs: Vec<String>,
}

/// Aggregate response payload for the `so_r2_audit_preview` playground demo.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct AuditPreviewOutput {
    /// Total non-empty lines scanned.
    pub(crate) total_lines: usize,
    /// Total detected R functions.
    pub(crate) function_count: usize,
    /// Per-function audit rows.
    pub(crate) functions: Vec<FunctionAuditPreview>,
    /// Aggregate numerical hardening rewrite count.
    pub(crate) total_hardening_opportunities: usize,
    /// Recommended `so-r2` CLI invocation for full AST/IR lowering.
    pub(crate) recommended_cli: String,
}

/// Run the static R-code hotspot preview analyzer.
pub(crate) fn analyze_r_source(r_code: &str) -> Result<AuditPreviewOutput, String> {
    let trimmed = r_code.trim();
    if trimmed.is_empty() {
        return Err("r_code must be a non-empty R source string".to_owned());
    }

    let lines: Vec<&str> = r_code.lines().collect();
    let total_lines = lines.iter().filter(|l| !l.trim().is_empty()).count();
    let blocks = extract_top_level_functions(&lines);

    let mut functions = Vec::new();
    if blocks.is_empty() {
        functions.push(audit_block("<top_level>", &lines));
    } else {
        for (name, start, end) in blocks {
            let slice = &lines[start..=end];
            functions.push(audit_block(&name, slice));
        }
    }

    let total_hardening_opportunities: usize = functions
        .iter()
        .map(|f| f.hardening_suggestions.len())
        .sum();

    Ok(AuditPreviewOutput {
        total_lines,
        function_count: functions.len(),
        functions,
        total_hardening_opportunities,
        recommended_cli: "so-r2 audit estimator.R --json && so-r2 translate estimator.R --trace trace.json --ad auto".to_owned(),
    })
}

fn strip_r_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut prev_escape = false;
    for (idx, ch) in line.char_indices() {
        if prev_escape {
            prev_escape = false;
            continue;
        }
        if ch == '\\' && (in_single || in_double) {
            prev_escape = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '#' && !in_single && !in_double {
            return &line[..idx];
        }
    }
    line
}

fn count_brace_delta(code: &str) -> (usize, usize) {
    let mut opens = 0usize;
    let mut closes = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut prev_escape = false;
    for ch in code.chars() {
        if prev_escape {
            prev_escape = false;
            continue;
        }
        if ch == '\\' && (in_single || in_double) {
            prev_escape = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double {
            if ch == '{' {
                opens += 1;
            } else if ch == '}' {
                closes += 1;
            }
        }
    }
    (opens, closes)
}

fn parse_fn_header(code: &str) -> Option<String> {
    let trimmed = code.trim();
    let arrow_pos = trimmed.find("<-").or_else(|| trimmed.find('='))?;
    let lhs = trimmed[..arrow_pos].trim();
    let rhs = trimmed[arrow_pos..]
        .trim_start_matches("<-")
        .trim_start_matches('=')
        .trim();
    if !rhs.starts_with("function") {
        return None;
    }
    let after_kw = rhs.get("function".len()..)?.trim_start();
    if !after_kw.starts_with('(') {
        return None;
    }
    if lhs.is_empty()
        || !lhs
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
    {
        return None;
    }
    Some(lhs.to_owned())
}

fn extract_top_level_functions(lines: &[&str]) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    let mut depth = 0isize;
    let mut active: Option<(String, usize, bool)> = None;

    for (idx, raw) in lines.iter().enumerate() {
        let code = strip_r_comment(raw);
        if depth == 0
            && active.is_none()
            && let Some(name) = parse_fn_header(code)
        {
            active = Some((name, idx, false));
        }

        let (opens, closes) = count_brace_delta(code);
        let prev_depth = depth;
        depth += opens as isize;
        if let Some((_, _, ref mut saw_open)) = active
            && opens > 0
        {
            *saw_open = true;
        }
        depth = (depth - closes as isize).max(0);

        if let Some((name, start, saw_open)) = active.as_ref()
            && ((*saw_open && depth == 0) || (!*saw_open && prev_depth == 0 && idx > *start))
        {
            out.push((name.clone(), *start, idx));
            active = None;
        }
    }

    if let Some((name, start, _)) = active {
        let end = lines.len().saturating_sub(1);
        out.push((name, start, end));
    }
    out
}

fn has_word(haystack: &str, word: &str) -> bool {
    let bytes = haystack.as_bytes();
    let wlen = word.len();
    let mut offset = 0usize;
    while let Some(pos) = haystack[offset..].find(word) {
        let start = offset + pos;
        let end = start + wlen;
        let left_ok = start == 0 || !is_r_ident_byte(bytes[start - 1]);
        let right_ok = end >= bytes.len() || !is_r_ident_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        offset = start + 1;
    }
    false
}

const fn is_r_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'.'
}

fn audit_block(name: &str, lines: &[&str]) -> FunctionAuditPreview {
    let cleaned_lines: Vec<&str> = lines.iter().copied().map(strip_r_comment).collect();
    let joined = cleaned_lines.join("\n");
    let compact: String = joined.chars().filter(|c| !c.is_whitespace()).collect();

    let mut brace_depth = 0usize;
    let mut loop_stack: Vec<usize> = Vec::new();
    let mut max_loop_depth = 0usize;

    for code in &cleaned_lines {
        let starts_loop =
            has_word(code, "for") || has_word(code, "while") || has_word(code, "repeat");
        let (opens, closes) = count_brace_delta(code);
        if starts_loop {
            let target_depth = brace_depth + opens.max(1);
            loop_stack.push(target_depth);
            max_loop_depth = max_loop_depth.max(loop_stack.len());
        }
        brace_depth += opens;
        brace_depth = brace_depth.saturating_sub(closes);
        while let Some(&d) = loop_stack.last() {
            if brace_depth < d {
                loop_stack.pop();
            } else {
                break;
            }
        }
    }

    let has_optim =
        has_word(&joined, "optim") || has_word(&joined, "nlminb") || has_word(&joined, "nlm");
    let has_hessian = compact.contains("hessian=TRUE") || compact.contains("hessian=T");
    let has_resampling = has_word(&joined, "sapply")
        || has_word(&joined, "lapply")
        || has_word(&joined, "vapply")
        || has_word(&joined, "apply")
        || has_word(&joined, "sample")
        || has_word(&joined, "sample.int");
    let has_matrix = joined.contains("%*%")
        || has_word(&joined, "crossprod")
        || has_word(&joined, "tcrossprod")
        || has_word(&joined, "solve")
        || has_word(&joined, "chol")
        || has_word(&joined, "svd")
        || has_word(&joined, "eigen");

    let hotspot_class = if has_optim {
        "numerical_optim"
    } else if max_loop_depth >= 1 && has_resampling {
        "resampling_apply"
    } else if max_loop_depth >= 1 {
        "sequential_loop"
    } else if has_resampling {
        "resampling_apply"
    } else if has_matrix {
        "matrix_heavy"
    } else {
        "lightweight"
    };

    let ad_eligibility = if has_optim && has_hessian {
        "HyperDual (exact 2nd-order Hessian) + ReverseGraph gradient"
    } else if has_optim {
        "ReverseGraph (exact 1st-order gradient for so-optim L-BFGS)"
    } else if has_matrix {
        "ForwardDual / ReverseGraph (smooth differentiable objective)"
    } else {
        "NotApplicable (non-optimization kernel)"
    };

    let estimated_speedup_band = match hotspot_class {
        "numerical_optim" => "20x–150x (analytical so-autodiff + zero-alloc L-BFGS)",
        "sequential_loop" => "30x–200x (native LLVM scalar/SIMD loop lowering)",
        "resampling_apply" => "10x–60x (Rayon parallel streams via SoRng::split_streams)",
        "matrix_heavy" => "3x–15x (LinearSpan fused GEMM/Cholesky/QR)",
        _ => "2x–5x (zero-overhead Rust lowering)",
    };

    let mut hardening_suggestions = Vec::new();
    if compact.contains("log(sum(exp(") {
        hardening_suggestions.push(
            "Rewrite `log(sum(exp(x)))` -> `so_special::logsumexp(&x)` to eliminate overflow/underflow."
                .to_owned(),
        );
    }
    if compact.contains("log(1+exp(") {
        hardening_suggestions.push(
            "Rewrite `log(1 + exp(eta))` -> `so_special::softplus(eta)` for overflow-safe logistic loss."
                .to_owned(),
        );
    }
    if compact.contains("1/(1+exp(-") {
        hardening_suggestions.push(
            "Rewrite `1 / (1 + exp(-eta))` -> `so_special::expit(eta)` for full tail precision."
                .to_owned(),
        );
    }
    if compact.contains("log(1+") && !compact.contains("log(1+exp(") {
        hardening_suggestions.push(
            "Rewrite `log(1 + x)` -> `x.ln_1p()` to prevent catastrophic cancellation near 0."
                .to_owned(),
        );
    }
    if compact.contains("exp(") && compact.contains(")-1") {
        hardening_suggestions.push(
            "Rewrite `exp(x) - 1` -> `x.exp_m1()` to preserve precision for small |x|.".to_owned(),
        );
    }
    if has_word(&joined, "solve") {
        hardening_suggestions.push(
            "Replace explicit `solve(A)` inverse with `CholeskySolver` / `ColPivQrSolver` linear solve."
                .to_owned(),
        );
    }

    let mut unsupported_constructs = Vec::new();
    for dynamic_kw in ["eval", "parse", "assign", "get", "substitute"] {
        if has_word(&joined, dynamic_kw) {
            unsupported_constructs.push(format!(
                "Dynamic metaprogramming `{dynamic_kw}(...)` requires manual refactoring before lowering."
            ));
        }
    }
    if joined.contains("<<-") {
        unsupported_constructs.push(
            "Super-assignment `<<-` mutates enclosing environment; pass mutable state explicitly."
                .to_owned(),
        );
    }

    FunctionAuditPreview {
        name: name.to_owned(),
        line_count: lines.len(),
        max_loop_depth,
        hotspot_class: hotspot_class.to_owned(),
        ad_eligibility: ad_eligibility.to_owned(),
        estimated_speedup_band: estimated_speedup_band.to_owned(),
        hardening_suggestions,
        unsupported_constructs,
    }
}
