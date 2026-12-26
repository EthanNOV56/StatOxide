//! Pure-Rust time series analysis, state-space Kalman/Durbin–Koopman modeling,
//! ARIMA/SARIMAX/ETS forecasting, VAR/SVAR/VECM/Johansen multivariate econometrics,
//! Markov regime-switching, GARCH/DCC financial volatility, and dependent time-series
//! bootstrap/SPA/MCS inference for StatOxide.
//!
//! `so-tsa` lives in the `domain` tier and builds strictly on StatOxide `kernel` crates
//! (`so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`, `so-infer`) plus whitelisted `so-reg`,
//! with `#![forbid(unsafe_code)]`, no direct linear algebra or math backend dependencies, and zero
//! panics in non-test library code.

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

pub mod arima;
pub mod bootstrap_ts;
pub mod coint;
pub mod cscv;
pub mod decomp;
pub mod garch;
pub mod regime;
pub mod statespace;
pub mod tests_ts;
pub(crate) mod utils;
pub mod var;

pub use arima::{
    ArimaConfig, ArimaFit, ArimaModel, ArimaOrder, AutoArima, AutoArimaConfig, AutoArimaCriterion,
    EtsConfig, EtsError, EtsFit, EtsModel, EtsSeasonal, EtsSpec, EtsTrend, ForecastResult,
    HannanRissanenFit, SeasonalOrder, ThetaFit, ThetaModel, hannan_rissanen_arma, is_ar_stationary,
};
pub use bootstrap_ts::{
    McsConfig, McsResult, McsStat, SpaConfig, SpaResult, bootstrap_acf_with_plan,
    bootstrap_sharpe_with_plan, bootstrap_ts_with_plan, circular_block_bootstrap,
    model_confidence_set, moving_block_bootstrap, spa_test, stationary_bootstrap,
};
pub use coint::{
    CointRegConfig, CointRegFit, CointTrend, PhillipsOuliarisResult, PoTestType, andrews_bandwidth,
    fit_ccr, fit_dols, fit_fmols, phillips_ouliaris_test,
};
pub use cscv::{CscvConfig, CscvMetric, CscvResult, cscv_overfitting_test};
pub use decomp::{
    DecomposeKind, DecomposeResult, HamiltonFilterResult, MstlConfig, MstlResult, SpectralDensity,
    StlConfig, TrendCycleResult, bk_filter, cf_filter, classical_decompose, hamilton_filter,
    hp_filter, mstl_decompose, periodogram, stl_decompose, welch_psd,
};
pub use garch::{
    BnsJumpTestResult, DccConfig, DccGarch, DccGarchFit, GarchConfig, GarchFit, GarchForecast,
    GarchModel, InnovationDist, MeanSpec, VolForecastMethod, VolSpec, bipower_variation,
    bns_jump_test, realized_kernel, realized_variance,
};
pub use regime::{MarkovSwitchingConfig, MarkovSwitchingFit, MarkovSwitchingModel};
pub use statespace::{
    DfmConfig, DfmFit, DynamicFactorModel, KalmanFilterResult, KalmanSmootherResult, StateInit,
    StateSpaceForecast, StateSpaceSpec, TimeMatrix, TimeVector, UcConfig, UcFit, UcLevel,
    UnobservedComponentsModel, kalman_filter, kalman_smoother, simulation_smoother,
};
pub use tests_ts::{
    AcfResult, AdfResult, AdfTrend, ArEstimate, ArchLmResult, BdsResult, CriticalValues,
    DfGlsResult, DfGlsTrend, EngleGrangerResult, KpssCriticalValues, KpssResult, KpssTrend,
    LagSelection, PhillipsPerronResult, VarianceRatioResult, ZaBreak, ZivotAndrewsResult, acf,
    adf_test, arch_lm_test, bds_test, box_pierce_test, burg, ccf, df_gls_test, engle_granger_test,
    kpss_test, ljung_box_test, pacf, phillips_perron_test, variance_ratio_test, yule_walker,
    zivot_andrews_test,
};
pub use var::{
    GrangerResult, IrfBootstrapConfig, IrfResult, JohansenDetOrder, JohansenResult,
    LocalProjections, LocalProjectionsResult, SvarFit, SvarIdent, SvarModel, VarFit, VarForecast,
    VarLagScore, VarModel, VarOrderSelection, VarTrend, VecmFit, VecmModel, johansen_test,
    select_var_order,
};

#[cfg(test)]
mod tests;
