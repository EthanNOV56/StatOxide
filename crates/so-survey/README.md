# `so-survey`

Pure-Rust complex survey sampling and small area estimation for **StatOxide** (R `survey` & `sae` parity):

- Multi-stage stratified cluster designs (`SurveyDesign`, `SurveyDesignBuilder`, `FpcSpec`, all 4 `LonelyPsuPolicy` rules, weight-preserving domain subpopulations via `subset_domain`).
- Exact recursive multi-stage Taylor linearization (`svyrecvar`) with BLAS-3 flat aggregation and AutoInfer 2.0 `Estimate` / `EstimateVec` interoperability.
- Replicate-weight designs (`ReplicateDesign`) supporting BRR, Fay, JK1, JKn, deterministic counter-keyed Rao–Wu–Yue bootstrap, and custom replicate matrices.
- Deville–Särndal (1992) survey calibration (`post_stratify`, `rake`, `calibrate_greg` with `Linear`, `Raking`, and `Logit` bounds) with automatic post-calibration variance residualization and replicate re-calibration.
- Complex survey estimators: `svy_mean`, `svy_total`, `svy_ratio`, `svy_quantile` (Woodruff & Korn–Graubard Beta-Wald), `svy_glm` (Binder sandwich + Rao–Scott Kuonen saddlepoint / Satterthwaite tests), `svy_km`, and `svy_coxph` (weighted Efron/Breslow Cox PH).
- Fay–Herriot (1979) Small Area Estimation (`sae_fay_herriot`) across `Reml`, `Ml`, `FayHerriot`, and `PrasadRao` with exact second-order unbiased MSE.
