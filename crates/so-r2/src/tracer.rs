//! Stage 1: Zero-annotation sandboxed `Rscript --vanilla` runtime tracer.
//!
//! Executes an unmodified R estimator script (`estimator.R`) together with a
//! runnable example script (`example.R`) inside an isolated temporary directory
//! using a self-contained base-R harness (zero CRAN packages required). Captures
//! observed argument types, matrix/vector shapes, named `list(...)` schemas,
//! and 17-digit IEEE-754 golden return values into a replayable JSON
//! [`TraceArtifact`].

use std::fmt;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::validate_non_negative;

use crate::error::SoR2Error;

/// Current JSON schema version for [`TraceArtifact`].
pub const TRACE_SCHEMA_VERSION: u32 = 1;

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Configuration for the sandboxed `Rscript --vanilla` runtime tracer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TracerConfig {
    /// Path or binary name of `Rscript` (default: `"Rscript"`).
    pub rscript_bin: PathBuf,
    /// Wall-clock timeout in seconds for R execution (default: `30`).
    pub timeout_secs: u64,
    /// Optional subset of top-level function names to instrument. When empty, all
    /// top-level functions defined in `estimator.R` are traced.
    pub target_functions: Vec<String>,
}

impl Default for TracerConfig {
    fn default() -> Self {
        Self {
            rscript_bin: PathBuf::from("Rscript"),
            timeout_secs: 30,
            target_functions: Vec::new(),
        }
    }
}

/// Lossless JSON wrapper for IEEE-754 `f64` values including `NaN`, `Inf`, and `-Inf`.
#[derive(Debug, Clone, Copy, Default)]
pub struct TracedFloat(pub f64);

impl PartialEq for TracedFloat {
    fn eq(&self, other: &Self) -> bool {
        if self.0.is_nan() && other.0.is_nan() {
            true
        } else {
            self.0 == other.0
        }
    }
}

impl From<f64> for TracedFloat {
    fn from(v: f64) -> Self {
        Self(v)
    }
}

impl Serialize for TracedFloat {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.0.is_nan() {
            serializer.serialize_str("NaN")
        } else if self.0 == f64::INFINITY {
            serializer.serialize_str("Inf")
        } else if self.0 == f64::NEG_INFINITY {
            serializer.serialize_str("-Inf")
        } else {
            serializer.serialize_f64(self.0)
        }
    }
}

impl<'de> Deserialize<'de> for TracedFloat {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FloatVisitor;

        impl serde::de::Visitor<'_> for FloatVisitor {
            type Value = TracedFloat;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a floating-point number or \"NaN\"/\"Inf\"/\"-Inf\"/\"NA_real_\"")
            }

            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(TracedFloat(v))
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(TracedFloat(v as f64))
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(TracedFloat(v as f64))
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                match v {
                    "NaN" | "NA" | "NA_real_" => Ok(TracedFloat(f64::NAN)),
                    "Inf" | "+Inf" | "Infinity" => Ok(TracedFloat(f64::INFINITY)),
                    "-Inf" | "-Infinity" => Ok(TracedFloat(f64::NEG_INFINITY)),
                    other => other
                        .parse::<f64>()
                        .map(TracedFloat)
                        .map_err(|_| E::custom(format!("invalid float literal `{other}`"))),
                }
            }
        }

        deserializer.deserialize_any(FloatVisitor)
    }
}

/// Typed runtime value captured by the base-R instrumentation harness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TracedValue {
    /// Length-1 numeric scalar (double).
    ScalarF64 {
        /// Captured value.
        value: TracedFloat,
    },
    /// Length-1 integer scalar.
    ScalarI64 {
        /// Captured value.
        value: i64,
    },
    /// Length-1 logical scalar.
    ScalarBool {
        /// Captured value.
        value: bool,
    },
    /// Length-1 character scalar.
    ScalarStr {
        /// Captured string.
        value: String,
    },
    /// Numeric vector (`double`).
    VecF64 {
        /// Number of elements.
        len: usize,
        /// Captured values.
        values: Vec<TracedFloat>,
    },
    /// Integer vector.
    VecI64 {
        /// Number of elements.
        len: usize,
        /// Captured values.
        values: Vec<i64>,
    },
    /// Logical vector.
    VecBool {
        /// Number of elements.
        len: usize,
        /// Captured values.
        values: Vec<bool>,
    },
    /// Dense numeric matrix stored in column-major order matching R and `LinearSpan`.
    MatF64 {
        /// Row count.
        nrow: usize,
        /// Column count.
        ncol: usize,
        /// Column-major entries (`col * nrow + row`).
        data: Vec<TracedFloat>,
    },
    /// Named R `list(...)` structured record.
    ListStruct {
        /// Ordered field names and values.
        fields: IndexMap<String, TracedValue>,
    },
    /// Deparsed R `formula` expression.
    Formula {
        /// Canonical formula text.
        text: String,
    },
    /// R `NULL` value.
    Null,
}

impl TracedValue {
    /// Construct a `ScalarF64` value.
    #[must_use]
    pub const fn scalar_f64(value: f64) -> Self {
        Self::ScalarF64 {
            value: TracedFloat(value),
        }
    }

    /// Construct a `ScalarI64` value.
    #[must_use]
    pub const fn scalar_i64(value: i64) -> Self {
        Self::ScalarI64 { value }
    }

    /// Construct a `ScalarBool` value.
    #[must_use]
    pub const fn scalar_bool(value: bool) -> Self {
        Self::ScalarBool { value }
    }

    /// Construct a `ScalarStr` value.
    #[must_use]
    pub fn scalar_str(value: impl Into<String>) -> Self {
        Self::ScalarStr {
            value: value.into(),
        }
    }

    /// Construct a `VecF64` value from raw `f64` elements.
    #[must_use]
    pub fn vec_f64(values: impl IntoIterator<Item = f64>) -> Self {
        let wrapped: Vec<TracedFloat> = values.into_iter().map(TracedFloat).collect();
        Self::VecF64 {
            len: wrapped.len(),
            values: wrapped,
        }
    }

    /// Construct a column-major `MatF64` value.
    #[must_use]
    pub fn mat_f64_col_major(
        nrow: usize,
        ncol: usize,
        data: impl IntoIterator<Item = f64>,
    ) -> Self {
        Self::MatF64 {
            nrow,
            ncol,
            data: data.into_iter().map(TracedFloat).collect(),
        }
    }

    /// Return a short human-readable type tag describing this traced value.
    #[must_use]
    pub const fn type_tag(&self) -> &'static str {
        match self {
            Self::ScalarF64 { .. } => "scalar_f64",
            Self::ScalarI64 { .. } => "scalar_i64",
            Self::ScalarBool { .. } => "scalar_bool",
            Self::ScalarStr { .. } => "scalar_str",
            Self::VecF64 { .. } => "vec_f64",
            Self::VecI64 { .. } => "vec_i64",
            Self::VecBool { .. } => "vec_bool",
            Self::MatF64 { .. } => "mat_f64",
            Self::ListStruct { .. } => "list_struct",
            Self::Formula { .. } => "formula",
            Self::Null => "null",
        }
    }
}

/// Single observed R function invocation captured by [`trace_r_script`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TracedCall {
    /// Name of the invoked R function.
    pub function: String,
    /// Evaluated formal arguments keyed by parameter name.
    pub args: IndexMap<String, TracedValue>,
    /// Exact golden return value observed from R.
    pub result: TracedValue,
}

/// Provenance metadata captured from the R runtime session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceMetadata {
    /// R version string (`R.version.string`).
    pub r_version: String,
    /// Host platform reported by R (`R.version$platform`).
    pub platform: String,
    /// Elapsed wall-clock execution time of `example.R` in milliseconds.
    pub elapsed_ms: f64,
}

impl Default for TraceMetadata {
    fn default() -> Self {
        Self {
            r_version: "offline".to_owned(),
            platform: "unknown".to_owned(),
            elapsed_ms: 0.0,
        }
    }
}

/// Versioned JSON artifact recording traced R invocations and golden outputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceArtifact {
    /// Schema format version (currently [`TRACE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Basename of the traced estimator R file.
    pub estimator_file: String,
    /// Basename of the executed example R file.
    pub example_file: String,
    /// Runtime metadata from R.
    pub metadata: TraceMetadata,
    /// Chronological list of observed top-level function calls.
    pub calls: Vec<TracedCall>,
}

impl TraceArtifact {
    /// Create an empty offline `TraceArtifact` for unit tests or synthetic traces.
    #[must_use]
    pub fn empty(estimator_file: impl Into<String>, example_file: impl Into<String>) -> Self {
        Self {
            schema_version: TRACE_SCHEMA_VERSION,
            estimator_file: estimator_file.into(),
            example_file: example_file.into(),
            metadata: TraceMetadata::default(),
            calls: Vec::new(),
        }
    }

    /// Return all captured invocations of `fn_name`.
    #[must_use]
    pub fn calls_for(&self, fn_name: &str) -> Vec<&TracedCall> {
        self.calls
            .iter()
            .filter(|call| call.function == fn_name)
            .collect()
    }

    /// Serialize this trace artifact to pretty-printed UTF-8 JSON.
    ///
    /// # Errors
    ///
    /// Returns [`SoR2Error::Json`] if serialization fails.
    pub fn to_json_pretty(&self) -> Result<String, SoR2Error> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Deserialize a `TraceArtifact` from UTF-8 JSON.
    ///
    /// # Errors
    ///
    /// Returns [`SoR2Error::Json`] if parsing fails or [`SoR2Error::Core`] if metadata is invalid.
    pub fn from_json_str(json: &str) -> Result<Self, SoR2Error> {
        let artifact: Self = serde_json::from_str(json)?;
        validate_non_negative("trace.metadata.elapsed_ms", artifact.metadata.elapsed_ms)?;
        Ok(artifact)
    }
}

/// RAII temporary directory guard that deletes its directory upon drop.
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(prefix: &str) -> Result<Self, SoR2Error> {
        let id = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{id}"));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Escape a string for safe embedding inside a single-line R double-quoted string literal.
fn escape_r_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Generate the self-contained base-R tracing harness (zero external R packages).
fn build_r_harness(
    estimator_basename: &str,
    example_basename: &str,
    target_functions: &[String],
) -> String {
    let targets_r = if target_functions.is_empty() {
        "character(0)".to_owned()
    } else {
        let items: Vec<String> = target_functions
            .iter()
            .map(|name| format!("\"{}\"", escape_r_string(name)))
            .collect();
        format!("c({})", items.join(", "))
    };
    let est_esc = escape_r_string(estimator_basename);
    let ex_esc = escape_r_string(example_basename);

    format!(
        r#"# Auto-generated zero-dependency base-R runtime tracer harness for so-r2.
.__so_r2_json_escape__ <- function(s) {{
  s <- as.character(s)
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}}

.__so_r2_fmt_float__ <- function(v) {{
  if (is.na(v) || is.nan(v)) {{
    "\"NaN\""
  }} else if (is.infinite(v)) {{
    if (v > 0) "\"Inf\"" else "\"-Inf\""
  }} else {{
    sprintf("%.17g", v)
  }}
}}

.__so_r2_to_json__ <- function(x) {{
  if (is.null(x)) {{
    return("{{\"kind\":\"null\"}}")
  }}
  if (inherits(x, "formula")) {{
    txt <- paste(deparse(x, width.cutoff = 500L), collapse = " ")
    return(paste0("{{\"kind\":\"formula\",\"text\":", .__so_r2_json_escape__(txt), "}}"))
  }}
  if (is.matrix(x) && (is.double(x) || is.integer(x))) {{
    vals <- vapply(as.double(x), .__so_r2_fmt_float__, character(1))
    return(paste0(
      "{{\"kind\":\"mat_f64\",\"nrow\":", nrow(x),
      ",\"ncol\":", ncol(x),
      ",\"data\":[", paste(vals, collapse = ","), "]}}"
    ))
  }}
  if (is.list(x)) {{
    nms <- names(x)
    n <- length(x)
    entries <- character(n)
    if (n > 0L) {{
      for (i in seq_len(n)) {{
        k <- if (!is.null(nms) && nzchar(nms[[i]])) nms[[i]] else paste0("item_", i)
        entries[[i]] <- paste0(.__so_r2_json_escape__(k), ":", .__so_r2_to_json__(x[[i]]))
      }}
    }}
    return(paste0("{{\"kind\":\"list_struct\",\"fields\":{{", paste(entries, collapse = ","), "}}}}"))
  }}
  if (is.logical(x)) {{
    if (length(x) == 1L) {{
      v <- if (is.na(x[[1L]])) "false" else if (x[[1L]]) "true" else "false"
      return(paste0("{{\"kind\":\"scalar_bool\",\"value\":", v, "}}"))
    }}
    vals <- ifelse(is.na(x) | !x, "false", "true")
    return(paste0("{{\"kind\":\"vec_bool\",\"len\":", length(x), ",\"values\":[", paste(vals, collapse = ","), "]}}"))
  }}
  if (is.integer(x)) {{
    if (length(x) == 1L) {{
      v <- if (is.na(x[[1L]])) 0L else x[[1L]]
      return(paste0("{{\"kind\":\"scalar_i64\",\"value\":", v, "}}"))
    }}
    vals <- ifelse(is.na(x), "0", as.character(x))
    return(paste0("{{\"kind\":\"vec_i64\",\"len\":", length(x), ",\"values\":[", paste(vals, collapse = ","), "]}}"))
  }}
  if (is.double(x)) {{
    if (length(x) == 1L) {{
      return(paste0("{{\"kind\":\"scalar_f64\",\"value\":", .__so_r2_fmt_float__(x[[1L]]), "}}"))
    }}
    vals <- vapply(as.double(x), .__so_r2_fmt_float__, character(1))
    return(paste0("{{\"kind\":\"vec_f64\",\"len\":", length(x), ",\"values\":[", paste(vals, collapse = ","), "]}}"))
  }}
  if (is.character(x)) {{
    if (length(x) == 1L) {{
      return(paste0("{{\"kind\":\"scalar_str\",\"value\":", .__so_r2_json_escape__(x[[1L]]), "}}"))
    }}
    return(paste0("{{\"kind\":\"scalar_str\",\"value\":", .__so_r2_json_escape__(paste(x, collapse = ",")), "}}"))
  }}
  "{{\"kind\":\"null\"}}"
}}

.__so_r2_state__ <- new.env(parent = emptyenv())
.__so_r2_state__$calls <- list()

.__so_r2_wrap__ <- function(.__so_r2_fn_name__, .__so_r2_orig_fn__, .__so_r2_st__) {{
  force(.__so_r2_fn_name__)
  force(.__so_r2_orig_fn__)
  force(.__so_r2_st__)
  .__so_r2_fmls__ <- formals(.__so_r2_orig_fn__)
  .__so_r2_fnames__ <- names(.__so_r2_fmls__)
  .__so_r2_wrapper__ <- function() {{
    .__so_r2_call_env__ <- environment()
    .__so_r2_captured__ <- list()
    if (!is.null(.__so_r2_fnames__)) {{
      for (.__so_r2_nm__ in .__so_r2_fnames__) {{
        if (.__so_r2_nm__ != "...") {{
          .__so_r2_val__ <- tryCatch(
            get(.__so_r2_nm__, envir = .__so_r2_call_env__, inherits = FALSE),
            error = function(e) NULL
          )
          .__so_r2_captured__[[.__so_r2_nm__]] <- .__so_r2_val__
        }}
      }}
    }}
    .__so_r2_res__ <- do.call(.__so_r2_orig_fn__, .__so_r2_captured__)
    .__so_r2_idx__ <- length(.__so_r2_st__$calls) + 1L
    .__so_r2_st__$calls[[.__so_r2_idx__]] <- list(
      fn_name = .__so_r2_fn_name__,
      args = .__so_r2_captured__,
      result = .__so_r2_res__
    )
    .__so_r2_res__
  }}
  formals(.__so_r2_wrapper__) <- .__so_r2_fmls__
  .__so_r2_wrapper__
}}

.__so_r2_env__ <- new.env(parent = globalenv())
base::sys.source("estimator.R", envir = .__so_r2_env__)

.__so_r2_targets__ <- {targets_r}
.__so_r2_defined__ <- ls(envir = .__so_r2_env__, all.names = FALSE)
for (.__so_r2_nm__ in .__so_r2_defined__) {{
  .__so_r2_obj__ <- get(.__so_r2_nm__, envir = .__so_r2_env__, inherits = FALSE)
  if (is.function(.__so_r2_obj__)) {{
    if (length(.__so_r2_targets__) == 0L || (.__so_r2_nm__ %in% .__so_r2_targets__)) {{
      assign(
        .__so_r2_nm__,
        .__so_r2_wrap__(.__so_r2_nm__, .__so_r2_obj__, .__so_r2_state__),
        envir = .__so_r2_env__
      )
    }}
  }}
}}

# Prevent example.R from overwriting instrumented definitions if it calls source("estimator.R").
.__so_r2_orig_basename__ <- "{est_esc}"
.__so_r2_env__$source <- function(file, local = FALSE, ...) {{
  if (is.character(file) && length(file) == 1L) {{
    bn <- basename(file)
    if (bn == "estimator.R" || bn == .__so_r2_orig_basename__) {{
      return(invisible(NULL))
    }}
  }}
  base::source(file = file, local = .__so_r2_env__, ...)
}}

.__so_r2_t0__ <- proc.time()[["elapsed"]]
base::sys.source("example.R", envir = .__so_r2_env__)
.__so_r2_elapsed_ms__ <- max(0.0, (proc.time()[["elapsed"]] - .__so_r2_t0__) * 1000.0)

.__so_r2_call_strs__ <- character(length(.__so_r2_state__$calls))
if (length(.__so_r2_state__$calls) > 0L) {{
  for (i in seq_along(.__so_r2_state__$calls)) {{
    entry <- .__so_r2_state__$calls[[i]]
    arg_nms <- names(entry$args)
    arg_parts <- character(length(entry$args))
    if (length(entry$args) > 0L) {{
      for (j in seq_along(entry$args)) {{
        arg_parts[[j]] <- paste0(
          .__so_r2_json_escape__(arg_nms[[j]]), ":",
          .__so_r2_to_json__(entry$args[[j]])
        )
      }}
    }}
    .__so_r2_call_strs__[[i]] <- paste0(
      "{{\"function\":", .__so_r2_json_escape__(entry$fn_name),
      ",\"args\":{{", paste(arg_parts, collapse = ","), "}}",
      ",\"result\":", .__so_r2_to_json__(entry$result), "}}"
    )
  }}
}}

.__so_r2_json__ <- paste0(
  "{{\n",
  "  \"schema_version\": {schema},\n",
  "  \"estimator_file\": ", .__so_r2_json_escape__("{est_esc}"), ",\n",
  "  \"example_file\": ", .__so_r2_json_escape__("{ex_esc}"), ",\n",
  "  \"metadata\": {{\n",
  "    \"r_version\": ", .__so_r2_json_escape__(R.version.string), ",\n",
  "    \"platform\": ", .__so_r2_json_escape__(R.version$platform), ",\n",
  "    \"elapsed_ms\": ", .__so_r2_fmt_float__(.__so_r2_elapsed_ms__), "\n",
  "  }},\n",
  "  \"calls\": [", paste(.__so_r2_call_strs__, collapse = ","), "]\n",
  "}}\n"
)

writeLines(.__so_r2_json__, con = "trace.json", useBytes = TRUE)
"#,
        schema = TRACE_SCHEMA_VERSION,
    )
}

/// Trace `estimator_path` by executing `example_path` inside an isolated `Rscript --vanilla`
/// subprocess and returning the captured [`TraceArtifact`].
///
/// # Errors
///
/// Returns [`SoR2Error::Io`], [`SoR2Error::RscriptNotFound`], [`SoR2Error::RscriptTimeout`],
/// [`SoR2Error::RscriptFailed`], [`SoR2Error::TraceMissing`], or [`SoR2Error::Json`].
pub fn trace_r_script(
    estimator_path: &Path,
    example_path: &Path,
    cfg: &TracerConfig,
) -> Result<TraceArtifact, SoR2Error> {
    let estimator_src = fs::read_to_string(estimator_path)?;
    let example_src = fs::read_to_string(example_path)?;
    let estimator_name = estimator_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("estimator.R");
    let example_name = example_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("example.R");
    trace_r_sources(
        &estimator_src,
        estimator_name,
        &example_src,
        example_name,
        cfg,
    )
}

/// Trace in-memory R estimator and example source strings inside an isolated `Rscript --vanilla`
/// subprocess.
///
/// # Errors
///
/// Returns [`SoR2Error`] if `Rscript` cannot be launched, times out, fails, or emits malformed JSON.
pub fn trace_r_sources(
    estimator_source: &str,
    estimator_name: &str,
    example_source: &str,
    example_name: &str,
    cfg: &TracerConfig,
) -> Result<TraceArtifact, SoR2Error> {
    let tmp = TempDirGuard::create("so_r2_trace")?;
    let est_file = tmp.path().join("estimator.R");
    let ex_file = tmp.path().join("example.R");
    let harness_file = tmp.path().join("harness.R");
    let trace_file = tmp.path().join("trace.json");
    let stdout_file = tmp.path().join("rscript.stdout.log");
    let stderr_file = tmp.path().join("rscript.stderr.log");

    fs::write(&est_file, estimator_source)?;
    fs::write(&ex_file, example_source)?;
    let harness = build_r_harness(estimator_name, example_name, &cfg.target_functions);
    fs::write(&harness_file, harness)?;

    let stdout_handle = File::create(&stdout_file)?;
    let stderr_handle = File::create(&stderr_file)?;

    let mut child = Command::new(&cfg.rscript_bin)
        .arg("--vanilla")
        .arg("--no-restore")
        .arg("--no-save")
        .arg(&harness_file)
        .current_dir(tmp.path())
        .env("R_PROFILE_USER", "")
        .env("R_ENVIRON_USER", "")
        .stdout(Stdio::from(stdout_handle))
        .stderr(Stdio::from(stderr_handle))
        .spawn()
        .map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                SoR2Error::RscriptNotFound(cfg.rscript_bin.display().to_string())
            } else {
                SoR2Error::Io(err)
            }
        })?;

    let deadline = Instant::now() + Duration::from_secs(cfg.timeout_secs.max(1));
    let exit_status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(SoR2Error::RscriptTimeout {
                timeout_secs: cfg.timeout_secs,
            });
        }
        thread::sleep(Duration::from_millis(10));
    };

    if !exit_status.success() {
        let stderr = fs::read_to_string(&stderr_file).unwrap_or_default();
        return Err(SoR2Error::RscriptFailed {
            status: exit_status.code(),
            stderr: stderr.trim().to_owned(),
        });
    }

    if !trace_file.is_file() {
        let stderr = fs::read_to_string(&stderr_file).unwrap_or_default();
        return Err(SoR2Error::TraceMissing(format!(
            "R harness did not produce trace.json (stderr: {})",
            stderr.trim()
        )));
    }

    let raw_json = fs::read_to_string(&trace_file)?;
    TraceArtifact::from_json_str(&raw_json)
}
