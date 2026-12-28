# Crate Specification: `so-tsa`

> **Tier:** Modeling Domain (`domain`)
> **Wave:** Wave 3 (Time Series Analysis, State-Space Kalman Engine, ARIMA/SARIMAX/ETS, VAR/SVAR/VECM/Johansen, Markov Regime-Switching, Financial Volatility / GARCH / DCC, and Dependent Time-Series Bootstrap / SPA / MCS)
> **Status:** Shipped (`0.4.0`)

---

## 1. Scope & Non-Goals

`so-tsa` delivers a unified pure-Rust time-series, macroeconometrics, state-space modeling, and financial econometrics library covering the combined surface of Python `statsmodels.tsa`, `arch`, and R `forecast`/`vars`/`urca`/`rugarch`.

### In Scope

1. **Autocorrelation, Stationarity, Structural-Break & Cointegration Tests (`tests_ts`)** — FFT-accelerated ACF (`so_special::autocovariance_fft`) with Bartlett large-lag SEs, exact Levinson–Durbin Yule–Walker PACF, FFT cross-correlation (`ccf`), Ljung–Box and Box–Pierce portmanteau tests, Engle ARCH-LM, Augmented Dickey–Fuller (`adf_test`) with MacKinnon (1994/2010) response-surface critical values and p-values (`Fixed`, `Aic`, `Bic`, `TStat`), KPSS (`Level`, `Trend`, Hobijn–Franses–Ooms automatic lag selection), Phillips–Perron ($Z_t, Z_\alpha$), Elliott–Rothenberg–Stock DF-GLS, Zivot–Andrews endogenous structural-break unit-root tests (`Const`, `Trend`, `Both`), Lo–MacKinlay homoskedastic & heteroskedasticity-robust variance ratio tests, and Engle–Granger two-step cointegration tests with $N$-variable MacKinnon response surfaces.
2. **Decomposition, Business-Cycle Filters & Spectral Density (`decomp`)** — Classical additive/multiplicative decomposition, Cleveland et al. (1990) STL LOESS decomposition with Tukey biweight outer robustness, Multiple Seasonal-Trend LOESS (`mstl_decompose`), exact $O(n)$ Hodrick–Prescott filter backed by `so_linalg::solve_banded_spd`, Baxter–King symmetric bandpass, Christiano–Fitzgerald asymmetric full-sample bandpass, Hamilton (2018) regression filter, and `rfft`-accelerated Periodogram & Welch Hann-windowed PSD.
3. **Durbin–Koopman General Linear Gaussian State-Space Engine (`statespace`)** — Time-invariant and time-varying `StateSpaceSpec` (`Z, T, R, Q, H, d, c`) with `Stationary` (`solve_discrete_lyapunov`), `Known`, and `Diffuse` initializations; exact Kalman filter (`kalman_filter`) with Joseph-stabilized covariances, prediction-error log-likelihood, native missing-observation (`NaN`) handling, and multi-step `forecast`; Durbin–Koopman backward disturbance & state smoother (`kalman_smoother`) with exact lag-one smoothed cross-covariances; Durbin–Koopman (2002) exact posterior `simulation_smoother`; Unobserved Components structural time-series MLE (`UnobservedComponentsModel::fit`); and PCA-initialized EM Dynamic Factor Models (`DynamicFactorModel::fit`).
4. **ARIMA / SARIMAX, Auto-ARIMA, Hannan–Rissanen ARMA, ETS & Theta Forecasting (`arima`)** — Exact Harvey–Gardner state-space Kalman MLE (`ArimaModel::fit`) enforcing exact stationarity and invertibility via the Jones (1980) / Monahan (1984) unconstrained PACF bijection, fast two-stage sequential-QR `hannan_rissanen_arma` (shared with `ArimaModel::fit` warm starts) and exact Schur–Cohn / step-down Levinson–Durbin `is_ar_stationary` root-stability checker, observed-Hessian SEs, `StateSpaceSpec` export, and exact undifferenced $h$-step prediction intervals; Hyndman–Khandakar stepwise `AutoArima::fit` with KPSS/STL differencing selection; Hyndman et al. innovation state-space `EtsModel::fit` (`ANN`, `AAN`, `AAdN`, `AAA`, `MAM`, etc.); and Hyndman–Billah exact `ThetaModel::fit`.
5. **Multivariate VAR, SVAR, VECM, Johansen & Local Projections (`var`)** — QR-solved `VarModel::fit`, common-sample order selection (`select_var_order`: AIC, BIC, HQIC, FPE), Francis double-shift QR companion eigenvalues & stability check, exact Kronecker Wald & $F$ Granger causality (`granger_causality_test`), reduced-form & Cholesky-orthogonalized IRFs with Rayon-parallel deterministic residual-bootstrap CIs, FEVD, exact multi-step forecasting; `SvarModel::fit` supporting Cholesky short-run, general $A$ / $B$ constraints, and Blanchard–Quah long-run identification; Johansen reduced-rank Trace & Max-Eigenvalue tests (`johansen_test`) with Osterwald-Lenum critical values and Phillips-normalized `VecmModel::fit`; and Jordà (2005) `LocalProjections::fit` with automatic Newey–West HAC standard errors at bandwidth $h$.
6. **Markov Regime-Switching (`regime`)** — $K$-state Hamilton (1989) log-space forward filter, Kim (1994) backward smoother, Baum–Welch / EM weighted-QR estimation with optional L-BFGS polish, ergodic state probabilities, expected regime durations, and switching or pooled variances.
7. **Financial Volatility, DCC-GARCH & Realized Volatility (`garch`)** — Mean specifications (`Zero`, `Constant`, `Arx`, `Harx`), volatility families (`Arch`, `Garch`, `GjrGarch`, `Tarch`, `Egarch`, `Aparch`, `Figarch`, `Ewma`), unit-variance innovation distributions (`Normal`, `StudentT`, `HansenSkewT`, `Ged`) powered by `so-dist`, `arch`-matching EWMA backcast, rescaled MLE, exact Bollerslev–Wooldridge (1992) QML robust sandwich covariance $H^{-1}(G^\top G)H^{-1}$, analytic / parametric-simulation / filtered-historical-bootstrap multi-step volatility forecasts, Engle (2002) two-step `DccGarch::fit`, and high-frequency `realized_variance`, `bipower_variation`, `bns_jump_test`, and non-negative Parzen `realized_kernel`.
8. **Dependent Time-Series Bootstraps, SPA & MCS (`bootstrap_ts`)** — Rayon-parallel bit-deterministic Circular Block Bootstrap, Moving Block Bootstrap, and Politis–Romano Stationary Bootstrap routed through `so_infer::draw_time_block_replicate_indices` (bit-identical to 1D `ResamplingPlan::time_block`), plus cross-domain paired `bootstrap_ts_with_plan`, single-pass multiplicity `bootstrap_sharpe_with_plan` (with `active_min == active_max` constant-plateau guard and `had_ratio = true`), and Künsch (1989) / Politis–Romano (1992b) Blocks-of-Blocks `bootstrap_acf_with_plan` returning `so_infer::BootstrapEstimate`; streaming $O(T)$-scratch Hansen (2005) Superior Predictive Ability (`spa_test`) with guaranteed `p_lower <= p_consistent <= p_upper`; and streaming $O(T)$-scratch Hansen–Lunde–Nason (2011) Model Confidence Set (`model_confidence_set`) with $T_R$ and $T_{\max}$ statistics.

### Explicit Non-Goals & Tier Boundaries

- **No panel HDFE / IV / causal quasi-experiments:** Panel econometrics belong in sibling crate `so-panel`; `so-tsa` has **zero dependency on `so-panel`**.
- **Strict workspace dependency boundary:** Depends strictly on `so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`, `so-infer`, `so-reg`, `rayon`, and `serde`. Zero direct `linearspan`, zero direct `libm`, zero `pyo3`, and `#![forbid(unsafe_code)]`.

---

## 2. Public Rust API Contract

### Primary Types & Entry Points

| Module | Public Entry Points | Primary Result Structs |
| :--- | :--- | :--- |
| `tests_ts` | `acf`, `pacf`, `ccf`, `ljung_box_test`, `box_pierce_test`, `arch_lm_test`, `adf_test`, `kpss_test`, `phillips_perron_test`, `df_gls_test`, `zivot_andrews_test`, `variance_ratio_test`, `engle_granger_test` | `AcfResult`, `ArchLmResult`, `AdfResult`, `KpssResult`, `PhillipsPerronResult`, `DfGlsResult`, `ZivotAndrewsResult`, `VarianceRatioResult`, `EngleGrangerResult` |
| `decomp` | `classical_decompose`, `stl_decompose`, `mstl_decompose`, `hp_filter`, `bk_filter`, `cf_filter`, `hamilton_filter`, `periodogram`, `welch_psd` | `DecomposeResult`, `MstlResult`, `TrendCycleResult`, `HamiltonFilterResult`, `SpectralDensity` |
| `statespace` | `kalman_filter`, `kalman_smoother`, `simulation_smoother`, `UnobservedComponentsModel::fit`, `DynamicFactorModel::fit` | `StateSpaceSpec`, `KalmanFilterResult`, `KalmanSmootherResult`, `StateSpaceForecast`, `UcFit`, `DfmFit` |
| `arima` | `ArimaModel::fit`, `hannan_rissanen_arma`, `is_ar_stationary`, `AutoArima::fit`, `EtsModel::fit`, `ThetaModel::fit` | `ArimaFit`, `HannanRissanenFit`, `ForecastResult`, `EtsFit`, `ThetaFit` |
| `var` | `VarModel::fit`, `select_var_order`, `SvarModel::fit`, `johansen_test`, `VecmModel::fit`, `LocalProjections::fit` | `VarFit`, `VarOrderSelection`, `GrangerResult`, `IrfResult`, `VarForecast`, `SvarFit`, `JohansenResult`, `VecmFit`, `LocalProjectionsResult` |
| `regime` | `MarkovSwitchingModel::fit` | `MarkovSwitchingFit`, `MarkovSwitchingConfig` |
| `garch` | `GarchModel::{fit, fit_with_exog}`, `DccGarch::fit`, `realized_variance`, `bipower_variation`, `bns_jump_test`, `realized_kernel` | `GarchFit`, `GarchForecast`, `DccGarchFit`, `BnsJumpTestResult` |
| `bootstrap_ts` | `circular_block_bootstrap`, `moving_block_bootstrap`, `stationary_bootstrap`, `bootstrap_ts_with_plan`, `bootstrap_sharpe_with_plan`, `bootstrap_acf_with_plan`, `spa_test`, `model_confidence_set` | `BootstrapEstimate`, `SpaResult`, `McsResult`, `SpaConfig`, `McsConfig` |

`SvarFit::irf(steps)` returns `SoResult<Vec<Mat<f64>>>`, including the
impact matrix at horizon zero. Both `irf` and `fevd` check the dimensions
of the impact and lag matrices used at the requested horizons and propagate
failed products.

For each response, variance decomposition accumulates squared impulse
responses in units of the largest absolute response seen through the
current horizon. A larger scale rescales earlier contributions before
adding the new ones. This keeps shares unchanged when the units of a
response would make its raw squares overflow or underflow.

Kalman forecasts use the last available value of each time-varying
parameter when the supplied series ends. A forecast of $h$ steps uses
$h$ observation frames and $h-1$ transitions, starting from the filter's
next state. Each frame used must have finite values and compatible shapes.

### Error Taxonomy (`so_core::SoError`)

- `SoError::NonFiniteInput` — Any `±Inf` (or `NaN` outside state-space missing-observation APIs) in input series, exogenous matrices, or hyperparameters.
- `SoError::DimensionMismatch` — Mismatched row/column counts across `y`, `exog`, `controls`, state-space matrices, or SVAR masks.
- `SoError::InvalidInput` — Invalid lag orders (`lags == 0`, `nlags >= n`), non-positive observations in multiplicative decomposition/ETS, out-of-range smoothing/trim/alpha/block parameters, or zero-variance series where correlation/scale is undefined.
- `SoError::InsufficientObservations` — Series too short after differencing, lagging, or seasonal burning.
- `SoError::SingularMatrix` — Singular innovation covariance, non-invertible $I - \sum A_j$ in Blanchard–Quah SVAR, or degenerate Yule–Walker variance.
- `SoError::ConvergenceFailure` — Non-convergence of discrete Lyapunov or Francis QR eigensolver.

---

## 3. Mathematical & Numerical Invariants

1. **Exact state-space missing-data & Joseph stability:** `kalman_filter` dynamically subsets observed components $O_t$ at every step, preserves PSD covariances via Joseph's symmetric update, and computes exact Durbin–Koopman backward disturbances and lag-one cross-covariances without ad-hoc imputation.
2. **Guaranteed ARMA stationarity & invertibility:** `ArimaModel::fit` parameterizes AR, MA, SAR, and SMA polynomials through the smooth unconstrained Jones–Monahan PACF bijection, keeping all companion roots strictly inside the unit circle throughout optimization while evaluating exact concentrated Harvey–Gardner Kalman likelihoods in $O(r^2)$ per step. `is_ar_stationary` evaluates the exact Schur–Cohn / step-down Levinson–Durbin criterion with explicit $z = \pm 1$ unit-root boundary guards and trailing-zero trimming, and `hannan_rissanen_arma(..., enforce_stability = true)` radially contracts unstable AR or non-invertible MA roots inside the unit circle via bisection.
3. **Scale-invariant GARCH MLE & QML robustness:** `GarchModel::fit` internally rescales observations to unit variance before box-constrained L-BFGS-B optimization, unscales parameters back to natural units, and computes exact Bollerslev–Wooldridge QML sandwich covariances via `so_reg::compute_sandwich_vcov`.
4. **Deterministic parallel reproducibility:** VAR bootstrap IRFs and GARCH simulation/bootstrap forecasts split per-replicate child streams via `SoRng::split_streams`; block/stationary bootstraps, paired `bootstrap_{ts,sharpe,acf}_with_plan`, and streaming `spa_test` / `model_confidence_set` derive counter-keyed streams via `so_infer::draw_time_block_replicate_indices` (`SoRng::replicate_stream`) in $O(T)$ per-thread scratch, guaranteeing bit-identical results across Rayon thread schedules.
5. **Algorithmic derivations:** Detailed derivations and complexity analyses are documented in [tsa-statespace-and-garch.md](../../algorithms/domain/tsa-statespace-and-garch.md).

---

## 4. Surface Exposure Contract

- **Rust umbrella (`statoxide`):** Re-exported as `statoxide::tsa` behind the `tsa` Cargo feature (included in `domain` and default `full`), with primary tests, filters, state-space, ARIMA/ETS, VAR/VECM, GARCH, and bootstrap symbols in `statoxide::prelude`.
- **Python facade (`so-py` / `py-statoxide`):** Shipped as `statoxide.tsa` (`so.tsa`), providing thin zero-copy NumPy wrappers releasing the GIL around `so-tsa` compute across autocorrelation/unit-root/cointegration/DOLS/FMOLS/CCR/BDS tests, STL/MSTL/HP/BK/CF/Hamilton/Welch PSD, Kalman filter/smoother/simulation smoother/UCM/DFM, ARIMA/Auto-ARIMA/ETS/Theta, VAR/SVAR/Johansen/VECM/Local Projections, Markov Switching, GARCH/DCC-GARCH/realized volatility, and Block/Stationary Bootstraps/SPA/MCS.

---

## 5. Oracle Verification Plan

Following [Verification & Oracles](../../architecture/verification-and-oracles.md):

| Component | Reference Oracles | Tolerance Budget |
| :--- | :--- | :--- |
| ACF/PACF, ADF, KPSS, PP, Engle–Granger | `statsmodels.tsa.stattools`, R `tseries` / `urca`, `arch.unitroot` | $\le 10^{-10}$ ACF/PACF; $\le 10^{-4}$ ADF/KPSS/PP statistics & MacKinnon critical values |
| STL, HP, BK, CF, Welch PSD | `statsmodels.tsa.{seasonal,filters}`, `scipy.signal.{periodogram,welch}` | $\le 10^{-11}$ HP linear invariant & exact banded solve; $\le 10^{-8}$ BK/CF/Welch |
| Kalman Filter / Smoother / Sim Smoother | `statsmodels.tsa.statespace`, closed-form steady-state Riccati | $\le 10^{-10}$ log-likelihood, filtered/smoothed states & missing-data masks |
| ARIMA / SARIMAX / Auto-ARIMA / ETS / Theta | `statsmodels.tsa.{statespace.sarimax,exponential_smoothing,forecasting.theta}`, R `forecast` | $\le 10^{-5}$ MLE parameters & log-likelihood; $\le 10^{-10}$ random-walk forecast SEs |
| VAR / SVAR / Johansen / VECM / Local Projections | `statsmodels.tsa.vector_ar`, R `vars` / `urca`, `lpirfs` | $\le 10^{-10}$ VAR OLS/companion eigenvalues/FEVD/Blanchard–Quah zero restrictions; $\le 10^{-8}$ Johansen eigenvalues |
| Markov Regime-Switching | `statsmodels.tsa.regime_switching` | $\le 10^{-5}$ log-likelihood & smoothed regime probabilities |
| GARCH / GJR / EGARCH / TARCH / APARCH / FIGARCH / DCC / RV | Kevin Sheppard's `arch` (`arch_model`, `arch.bootstrap`), R `rugarch` / `rmgarch` | $\le 10^{-4}$ QML parameters, log-likelihood & Bollerslev–Wooldridge SEs; $\le 10^{-12}$ RV/BV/RK |
| Stationary Bootstrap, Hansen SPA & MCS | `arch.bootstrap` (`StationaryBootstrap`, `SPA`, `MCS`) | Exact deterministic seed parity; $p_{\text{lower}} \le p_{\text{consistent}} \le p_{\text{upper}}$; MCS set agreement |
