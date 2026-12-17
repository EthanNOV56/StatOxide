# so-tsa

[![Crates.io](https://img.shields.io/crates/v/so-tsa.svg)](https://crates.io/crates/so-tsa)
[![docs.rs](https://docs.rs/so-tsa/badge.svg)](https://docs.rs/so-tsa)

Pure-Rust time series analysis, state-space Kalman filtering/smoothing, ARIMA/ETS, VAR/SVAR/VECM, regime-switching, GARCH/DCC volatility, and time-series inference for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **Diagnostics, filters & decomposition:** ACF/PACF/CCF, ADF, DF-GLS, KPSS, Phillips-Perron, Zivot-Andrews, Ljung-Box, ARCH-LM, BDS, variance ratio, HP/Baxter-King/Christiano-Fitzgerald/Hamilton filters, STL/MSTL, periodogram & Welch PSD.
- **Univariate & state-space:** exact Kalman filter, RTS smoother, Durbin-Koopman simulation smoother, ARIMA/SARIMAX, Auto-ARIMA, ETS, Theta, and Unobserved Components (UCM).
- **Multivariate & regime-switching:** VAR, SVAR (short-run/long-run/Cholesky), OIRF/FEVD/Granger, Local Projections, Engle-Granger, Johansen cointegration & VECM, FMOLS/DOLS/CCR, Dynamic Factor Models, and Hamilton Markov-Switching.
- **Volatility & resampling:** GARCH, EGARCH, GJR-GARCH, APARCH, FIGARCH, DCC-GARCH, realized variance/kernel & BNS jump tests, stationary/moving/circular block bootstrap, Hansen SPA, and Model Confidence Set (MCS).

## Usage

```toml
[dependencies]
so-tsa = "0.6.0"
```

## Documentation

- API docs: <https://docs.rs/so-tsa>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
