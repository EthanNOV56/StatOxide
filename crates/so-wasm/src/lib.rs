//! Pure-Rust browser WASM playground engine and JSON demo dispatcher for **StatOxide**.
//!
//! `so-wasm` sits in the `surface` tier (`publish = false`, `#![forbid(unsafe_code)]`,
//! `no_build_rs`) and compiles cleanly both natively (with zero WebAssembly toolchain
//! required) and for `wasm32-unknown-unknown` with thin `wasm-bindgen` bindings.
//!
//! All eight interactive playground demos execute through the panic-free pure-Rust JSON
//! entrypoints [`playground_eval`] and [`playground_demos_json`].

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

mod audit_preview;
mod demos;

use serde::{Deserialize, Serialize};
use serde_json::Value;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::wasm_bindgen;

/// Incoming JSON request envelope for [`playground_eval`].
#[derive(Debug, Deserialize)]
struct EvalRequest {
    demo: String,
    #[serde(default)]
    params: Option<Value>,
}

/// Successful JSON response envelope emitted by [`playground_eval`].
#[derive(Debug, Serialize)]
struct EvalOkResponse<'a> {
    ok: bool,
    demo: &'a str,
    version: &'static str,
    title: &'static str,
    crates: Vec<&'static str>,
    result: Value,
}

/// Error JSON response envelope emitted by [`playground_eval`] (never panics).
#[derive(Debug, Serialize)]
struct EvalErrResponse<'a> {
    ok: bool,
    demo: &'a str,
    version: &'static str,
    error: String,
}

fn serialize_json<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value).unwrap_or_else(|err| {
        let escaped = err.to_string().replace('"', "'");
        format!(
            r#"{{"ok":false,"demo":"unknown","version":"{}","error":"serialization error: {escaped}"}}"#,
            so_core::VERSION
        )
    })
}

/// Return the StatOxide workspace SemVer string embedded in this crate.
#[must_use]
pub const fn playground_version() -> &'static str {
    so_core::VERSION
}

/// Return the JSON catalog describing all eight interactive playground demos and their
/// default parameter payloads.
#[must_use]
pub fn playground_demos_json() -> String {
    let catalog = demos::demo_catalog();
    serialize_json(&catalog)
}

/// Evaluate one playground demo request encoded as JSON and return a JSON response string.
///
/// Expected input schema: `{"demo": "<demo_id>", "params": { ... }}` (`"params"` is optional
/// and defaults to each demo's built-in illustrative dataset). Malformed JSON, unknown demo
/// IDs, and statistical validation errors always return a structured `{"ok": false, "error": ...}`
/// payload and never panic.
#[must_use]
pub fn playground_eval(req_json: &str) -> String {
    let req: EvalRequest = match serde_json::from_str(req_json) {
        Ok(parsed) => parsed,
        Err(err) => {
            let resp = EvalErrResponse {
                ok: false,
                demo: "unknown",
                version: so_core::VERSION,
                error: format!("invalid request JSON: {err}"),
            };
            return serialize_json(&resp);
        }
    };

    match demos::run_demo(&req.demo, req.params) {
        Ok(outcome) => {
            let resp = EvalOkResponse {
                ok: true,
                demo: &req.demo,
                version: so_core::VERSION,
                title: outcome.title,
                crates: outcome.crates,
                result: outcome.result,
            };
            serialize_json(&resp)
        }
        Err(error) => {
            let resp = EvalErrResponse {
                ok: false,
                demo: &req.demo,
                version: so_core::VERSION,
                error,
            };
            serialize_json(&resp)
        }
    }
}

/// Browser WebAssembly entrypoint evaluating a JSON demo request string.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
#[must_use]
pub fn eval_demo(req_json: &str) -> String {
    playground_eval(req_json)
}

/// Browser WebAssembly entrypoint returning the JSON catalog of built-in demos.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
#[must_use]
pub fn list_demos() -> String {
    playground_demos_json()
}

/// Browser WebAssembly entrypoint returning the compiled StatOxide SemVer string.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
#[must_use]
pub fn version() -> String {
    playground_version().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_json(raw: &str) -> Result<Value, String> {
        serde_json::from_str(raw).map_err(|e| format!("failed to parse JSON response: {e}"))
    }

    #[test]
    fn catalog_lists_all_eight_demos() -> Result<(), String> {
        let raw = playground_demos_json();
        let val = parse_json(&raw)?;
        let arr = val
            .as_array()
            .ok_or_else(|| "catalog must be a JSON array".to_owned())?;
        assert_eq!(arr.len(), 8);

        let expected = [
            "ols_formula",
            "glm_logit",
            "welch_t_and_mann_whitney",
            "arima_forecast",
            "kaplan_meier_and_cox",
            "bayes_nuts_demo",
            "delong_roc",
            "so_r2_audit_preview",
        ];
        for (idx, exp_id) in expected.iter().enumerate() {
            let id = arr[idx]
                .get("id")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("missing id at index {idx}"))?;
            assert_eq!(id, *exp_id);
        }
        assert!(!playground_version().is_empty());
        Ok(())
    }

    #[test]
    fn all_eight_demos_succeed_with_default_params() -> Result<(), String> {
        let demo_ids = [
            "ols_formula",
            "glm_logit",
            "welch_t_and_mann_whitney",
            "arima_forecast",
            "kaplan_meier_and_cox",
            "bayes_nuts_demo",
            "delong_roc",
            "so_r2_audit_preview",
        ];

        for demo_id in demo_ids {
            let req = format!(r#"{{"demo":"{demo_id}"}}"#);
            let raw = playground_eval(&req);
            let val = parse_json(&raw)?;
            assert_eq!(
                val.get("ok").and_then(Value::as_bool),
                Some(true),
                "demo `{demo_id}` failed: {raw}"
            );
            assert_eq!(val.get("demo").and_then(Value::as_str), Some(demo_id));
            assert!(val.get("result").is_some());
        }
        Ok(())
    }

    #[test]
    fn ols_formula_computes_r2_and_hc3_coefficients() -> Result<(), String> {
        let raw = playground_eval(r#"{"demo":"ols_formula"}"#);
        let val = parse_json(&raw)?;
        assert_eq!(val.get("ok").and_then(Value::as_bool), Some(true));
        let res = val
            .get("result")
            .ok_or_else(|| "missing result".to_owned())?;
        let r2 = res
            .get("r_squared")
            .and_then(Value::as_f64)
            .ok_or_else(|| "missing r_squared".to_owned())?;
        assert!(r2 > 0.95 && r2 <= 1.0);
        let coefs = res
            .get("coefficients")
            .and_then(Value::as_array)
            .ok_or_else(|| "missing coefficients".to_owned())?;
        assert_eq!(coefs.len(), 3);
        Ok(())
    }

    #[test]
    fn delong_roc_returns_valid_auc_ci_and_youden() -> Result<(), String> {
        let raw = playground_eval(r#"{"demo":"delong_roc"}"#);
        let val = parse_json(&raw)?;
        assert_eq!(val.get("ok").and_then(Value::as_bool), Some(true));
        let res = val
            .get("result")
            .ok_or_else(|| "missing result".to_owned())?;
        let auc = res
            .get("auc")
            .and_then(Value::as_f64)
            .ok_or_else(|| "missing auc".to_owned())?;
        let lo = res
            .get("ci_lower")
            .and_then(Value::as_f64)
            .ok_or_else(|| "missing ci_lower".to_owned())?;
        let hi = res
            .get("ci_upper")
            .and_then(Value::as_f64)
            .ok_or_else(|| "missing ci_upper".to_owned())?;
        assert!(auc > 0.85 && auc <= 1.0);
        assert!(lo <= auc && auc <= hi);
        Ok(())
    }

    #[test]
    fn so_r2_audit_preview_detects_hotspots_and_hardening() -> Result<(), String> {
        let raw = playground_eval(r#"{"demo":"so_r2_audit_preview"}"#);
        let val = parse_json(&raw)?;
        assert_eq!(val.get("ok").and_then(Value::as_bool), Some(true));
        let res = val
            .get("result")
            .ok_or_else(|| "missing result".to_owned())?;
        let fn_count = res
            .get("function_count")
            .and_then(Value::as_u64)
            .ok_or_else(|| "missing function_count".to_owned())?;
        assert_eq!(fn_count, 2);
        let hardening = res
            .get("total_hardening_opportunities")
            .and_then(Value::as_u64)
            .ok_or_else(|| "missing total_hardening_opportunities".to_owned())?;
        assert!(hardening >= 2);
        Ok(())
    }

    #[test]
    fn malformed_json_and_invalid_inputs_never_panic() -> Result<(), String> {
        let bad_cases = [
            "",
            "{not valid json",
            r#"{"demo":"nonexistent_demo"}"#,
            r#"{"demo":"ols_formula","params":{"x1":[1.0,2.0],"x2":[1.0],"y":[1.0,2.0]}}"#,
            r#"{"demo":"arima_forecast","params":{"p":9,"d":0,"q":0}}"#,
            r#"{"demo":"delong_roc","params":{"labels":[0,0,0],"scores":[0.1,0.2,0.3]}}"#,
            r#"{"demo":"so_r2_audit_preview","params":{"r_code":"   "}}"#,
        ];

        for req in bad_cases {
            let raw = playground_eval(req);
            let val = parse_json(&raw)?;
            assert_eq!(
                val.get("ok").and_then(Value::as_bool),
                Some(false),
                "expected error response for `{req}`, got `{raw}`"
            );
            let err_msg = val
                .get("error")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("missing error string for `{req}`"))?;
            assert!(!err_msg.is_empty());
        }
        Ok(())
    }
}
