//! Parallel panel batch forecasting (`ForecastRunner`, `PanelSeries`, `BatchModelSpec`).
//!
//! Dispatches heterogeneous Tier-B forecasting models across independent panel series
//! via Rayon while strictly respecting StatOxide's global parallelism budget
//! (`so_linalg::get_global_parallelism()`) and guaranteeing deterministic input-order
//! output alignment independent of thread scheduling.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfigBuilder, Predictable, SoError, SoResult, validate_finite_slice};
use so_linalg::{Par, get_global_parallelism};

use crate::arima::{
    AutoArima, AutoArimaConfig, EtsConfig, EtsModel, EtsSpec, ForecastResult, ThetaModel,
};
use crate::intermittent::{
    Adida, AutoCes, AutoCesConfig, CrostonClassic, CrostonSba, Imapa, Tbats, TbatsConfig, Tsb,
    seasonal_naive_forecast,
};

/// Single time series in a panel forecast batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanelSeries {
    /// Unique series identifier.
    pub unique_id: String,
    /// Monotonic time coordinate or timestamp index aligned with `y`.
    pub ds: Vec<f64>,
    /// Observed series values.
    pub y: Vec<f64>,
}

impl PanelSeries {
    /// Construct a validated [`PanelSeries`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `ds.len() != y.len()`,
    /// [`SoError::InsufficientObservations`] if empty, or [`SoError::NonFiniteInput`].
    pub fn new(unique_id: impl Into<String>, ds: Vec<f64>, y: Vec<f64>) -> SoResult<Self> {
        if ds.len() != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "PanelSeries ds vs y".to_owned(),
                expected: y.len(),
                actual: ds.len(),
            });
        }
        if y.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: "PanelSeries".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        validate_finite_slice("PanelSeries::ds", &ds)?;
        validate_finite_slice("PanelSeries::y", &y)?;
        Ok(Self {
            unique_id: unique_id.into(),
            ds,
            y,
        })
    }
}

/// Tier-B forecasting model specification supported by [`ForecastRunner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
pub enum BatchModelSpec {
    /// Hyndman–Khandakar stepwise Auto-ARIMA.
    AutoArima(AutoArimaConfig),
    /// Innovation state-space ETS.
    Ets {
        /// ETS `(Error, Trend, Seasonal)` structure.
        spec: EtsSpec,
        /// ETS optimizer configuration.
        config: EtsConfig,
    },
    /// Hyndman–Billah Theta model.
    Theta {
        /// Seasonal period (`0` or `1` for non-seasonal).
        period: usize,
    },
    /// Classical Croston intermittent demand model.
    CrostonClassic {
        /// Smoothing parameter $\alpha \in (0, 1)$.
        alpha: f64,
    },
    /// Syntetos–Boylan Approximation intermittent demand model.
    CrostonSba {
        /// Smoothing parameter $\alpha \in (0, 1)$.
        alpha: f64,
    },
    /// Teunter–Syntetos–Babai intermittent demand model.
    Tsb {
        /// Demand-size smoothing parameter $\alpha_d \in (0, 1)$.
        alpha_d: f64,
        /// Demand-probability smoothing parameter $\alpha_p \in (0, 1)$.
        alpha_p: f64,
    },
    /// ADIDA temporal aggregation intermittent demand model.
    Adida,
    /// IMAPA multi-aggregation intermittent demand model.
    Imapa,
    /// Complex Exponential Smoothing (`AutoCes`).
    AutoCes(AutoCesConfig),
    /// Multi-seasonal trigonometric Box–Cox ARMA state-space model (`Tbats`).
    Tbats(TbatsConfig),
    /// Seasonal naive baseline $\hat{y}_{T+h|T} = y_{T + ((h-1) \bmod m) - m}$.
    SeasonalNaive {
        /// Seasonal period $m \ge 1$.
        period: usize,
    },
}

impl BatchModelSpec {
    /// Short canonical label for this model specification.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::AutoArima(_) => "AutoArima",
            Self::Ets { .. } => "Ets",
            Self::Theta { .. } => "Theta",
            Self::CrostonClassic { .. } => "CrostonClassic",
            Self::CrostonSba { .. } => "CrostonSba",
            Self::Tsb { .. } => "Tsb",
            Self::Adida => "Adida",
            Self::Imapa => "Imapa",
            Self::AutoCes(_) => "AutoCes",
            Self::Tbats(_) => "Tbats",
            Self::SeasonalNaive { .. } => "SeasonalNaive",
        }
    }

    fn fit_and_forecast(&self, y: &[f64], horizon: usize, alpha: f64) -> SoResult<ForecastResult> {
        match self {
            Self::AutoArima(cfg) => {
                let fit = AutoArima::fit(y, cfg)?;
                fit.forecast(horizon, None, alpha)
            }
            Self::Ets { spec, config } => {
                let fit = EtsModel::fit(y, *spec, config)?;
                fit.forecast(horizon, alpha)
            }
            Self::Theta { period } => {
                let fit = ThetaModel::fit(y, *period)?;
                fit.forecast(horizon, alpha)
            }
            Self::CrostonClassic { alpha: a } => {
                let fit = CrostonClassic::fit(y, *a)?;
                fit.forecast(horizon, alpha)
            }
            Self::CrostonSba { alpha: a } => {
                let fit = CrostonSba::fit(y, *a)?;
                fit.forecast(horizon, alpha)
            }
            Self::Tsb { alpha_d, alpha_p } => {
                let fit = Tsb::fit(y, *alpha_d, *alpha_p)?;
                fit.forecast(horizon, alpha)
            }
            Self::Adida => {
                let fit = Adida::fit(y)?;
                fit.forecast(horizon, alpha)
            }
            Self::Imapa => {
                let fit = Imapa::fit(y)?;
                fit.forecast(horizon, alpha)
            }
            Self::AutoCes(cfg) => {
                let fit = AutoCes::fit(y, cfg)?;
                fit.forecast(horizon, alpha)
            }
            Self::Tbats(cfg) => {
                let fit = Tbats::fit(y, cfg)?;
                fit.forecast(horizon, alpha)
            }
            Self::SeasonalNaive { period } => seasonal_naive_forecast(y, *period, horizon, alpha),
        }
    }
}

/// Configuration for [`ForecastRunner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForecastRunnerConfig {
    /// Ordered list of models to fit on every panel series.
    pub models: Vec<BatchModelSpec>,
    /// Forecast horizon $H \ge 1$.
    pub horizon: usize,
    /// Prediction-interval miscoverage level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
}

impl ForecastRunnerConfig {
    /// Create a fluent [`ForecastRunnerBuilder`].
    #[must_use]
    pub fn builder() -> ForecastRunnerBuilder {
        ForecastRunnerBuilder::default()
    }

    /// Validate all runner parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `models` is empty, `horizon == 0`, or `alpha` is
    /// outside `(0, 1)`.
    pub fn validate(&self) -> SoResult<()> {
        if self.models.is_empty() {
            return Err(SoError::InvalidInput(
                "ForecastRunnerConfig requires at least one BatchModelSpec".to_owned(),
            ));
        }
        if self.horizon == 0 {
            return Err(SoError::InvalidInput(
                "ForecastRunnerConfig requires horizon >= 1".to_owned(),
            ));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "ForecastRunnerConfig alpha must be in (0, 1), got {}",
                self.alpha
            )));
        }
        Ok(())
    }
}

/// Fluent builder for [`ForecastRunnerConfig`].
#[derive(Debug, Clone, Default)]
pub struct ForecastRunnerBuilder {
    models: Vec<BatchModelSpec>,
    horizon: Option<usize>,
    alpha: Option<f64>,
}

impl ForecastRunnerBuilder {
    /// Append one [`BatchModelSpec`] to the runner.
    #[must_use]
    pub fn add_model(mut self, model: BatchModelSpec) -> Self {
        self.models.push(model);
        self
    }

    /// Replace the full model list.
    #[must_use]
    pub fn with_models(mut self, models: Vec<BatchModelSpec>) -> Self {
        self.models = models;
        self
    }

    /// Set forecast horizon $H \ge 1$.
    #[must_use]
    pub fn with_horizon(mut self, horizon: usize) -> Self {
        self.horizon = Some(horizon);
        self
    }

    /// Set prediction-interval miscoverage level $\alpha \in (0, 1)$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = Some(alpha);
        self
    }
}

impl ConfigBuilder for ForecastRunnerBuilder {
    type Config = ForecastRunnerConfig;

    fn build(self) -> SoResult<Self::Config> {
        let cfg = ForecastRunnerConfig {
            models: self.models,
            horizon: self.horizon.unwrap_or(1),
            alpha: self.alpha.unwrap_or(0.05),
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Single series' forecasts across all configured models in a [`ForecastPanelResult`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeriesForecast {
    /// Series identifier copied from [`PanelSeries::unique_id`].
    pub unique_id: String,
    /// Model labels in exact `config.models` order.
    pub model_names: Vec<String>,
    /// Multi-step forecast results aligned 1-to-1 with `model_names`.
    pub forecasts: Vec<ForecastResult>,
}

/// Deterministic panel-ordered output of [`ForecastRunner::forecast_panel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForecastPanelResult {
    /// Forecast horizon $H$.
    pub horizon: usize,
    /// Prediction-interval miscoverage level $\alpha$.
    pub alpha: f64,
    /// Per-series forecasts in exact input [`PanelSeries`] order.
    pub series: Vec<SeriesForecast>,
}

/// Parallel batch panel forecaster implementing [`Predictable`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForecastRunner {
    config: ForecastRunnerConfig,
}

impl ForecastRunner {
    /// Construct a validated [`ForecastRunner`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`ForecastRunnerConfig::validate`].
    pub fn new(config: ForecastRunnerConfig) -> SoResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Borrow the underlying [`ForecastRunnerConfig`].
    #[must_use]
    pub const fn config(&self) -> &ForecastRunnerConfig {
        &self.config
    }

    /// Fit and forecast every series in `panel`, dispatching across Rayon workers when
    /// global parallelism permits while preserving deterministic series order.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `panel` is empty, or propagates the
    /// first deterministic series/model error in input order.
    pub fn forecast_panel(&self, panel: &[PanelSeries]) -> SoResult<ForecastPanelResult> {
        if panel.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: "ForecastRunner::forecast_panel".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        for s in panel {
            if s.ds.len() != s.y.len() {
                return Err(SoError::DimensionMismatch {
                    context: format!("PanelSeries '{}' ds vs y", s.unique_id),
                    expected: s.y.len(),
                    actual: s.ds.len(),
                });
            }
            validate_finite_slice("PanelSeries::y", &s.y)?;
        }

        let run_one = |s: &PanelSeries| -> SoResult<SeriesForecast> {
            let mut model_names = Vec::with_capacity(self.config.models.len());
            let mut forecasts = Vec::with_capacity(self.config.models.len());
            for spec in &self.config.models {
                model_names.push(spec.label().to_owned());
                forecasts.push(spec.fit_and_forecast(
                    &s.y,
                    self.config.horizon,
                    self.config.alpha,
                )?);
            }
            Ok(SeriesForecast {
                unique_id: s.unique_id.clone(),
                model_names,
                forecasts,
            })
        };

        let use_seq = matches!(get_global_parallelism(), Par::Seq) || panel.len() < 2;
        let per_series: Vec<SoResult<SeriesForecast>> = if use_seq {
            panel.iter().map(run_one).collect()
        } else {
            panel.par_iter().map(run_one).collect()
        };

        let mut series = Vec::with_capacity(panel.len());
        for item in per_series {
            series.push(item?);
        }

        Ok(ForecastPanelResult {
            horizon: self.config.horizon,
            alpha: self.config.alpha,
            series,
        })
    }
}

impl Predictable<[PanelSeries]> for ForecastRunner {
    type Output = ForecastPanelResult;

    fn predict(&self, input: &[PanelSeries]) -> SoResult<Self::Output> {
        self.forecast_panel(input)
    }
}
