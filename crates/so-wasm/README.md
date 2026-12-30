# `so-wasm` — StatOxide Browser WASM Playground Engine

`so-wasm` is the pure-Rust (`#![forbid(unsafe_code)]`, `publish = false`) browser playground
surface crate for **StatOxide**. It exposes a panic-free JSON dispatcher (`playground_eval` and
`playground_demos_json`) covering eight interactive statistical computing demos, wrapped in thin
`wasm-bindgen` bindings strictly gated under `#[cfg(target_arch = "wasm32")]`.

## Demos Included

1. `ols_formula` — OLS regression with Wilkinson–Rogers formula parsing, HC3 robust SEs, and composable `so-infer` mean inference.
2. `glm_logit` — Binomial logistic GLM with IRLS convergence diagnostics, odds ratios, and deviance metrics.
3. `welch_t_and_mann_whitney` — Two-sample Welch t-test, exact/asymptotic Mann–Whitney U test, and descriptive statistics.
4. `arima_forecast` — State-space ARIMA estimation with multi-step Gaussian prediction intervals.
5. `kaplan_meier_and_cox` — Arm-stratified Kaplan–Meier curves, RMST, log-rank test, and multivariable Cox PH hazard ratios.
6. `bayes_nuts_demo` — Bayesian linear regression via dynamic multinomial NUTS with `r_hat`, Bulk/Tail ESS, PSIS-LOO, and WAIC.
7. `delong_roc` — Sun–Xu exact DeLong ROC curve, AUC confidence interval, and Youden optimal cutoff.
8. `so_r2_audit_preview` — Pure-Rust static R-code hotspot, AD eligibility, and numerical hardening analyzer preview.

## Building for Browser WebAssembly (Optional)

Native builds (`cargo test -p so-wasm`, `cargo clippy --workspace`) require zero WebAssembly
tooling. To compile the optional browser `.wasm` bundle into the static documentation site:

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli
python tools/build_wasm_playground.py
```
