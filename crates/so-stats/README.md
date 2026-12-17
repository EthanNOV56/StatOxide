# so-stats

[![Crates.io](https://img.shields.io/crates/v/so-stats.svg)](https://crates.io/crates/so-stats)
[![docs.rs](https://docs.rs/so-stats/badge.svg)](https://docs.rs/so-stats)

Pure-Rust descriptive statistics, correlation, hypothesis testing, multiple testing, FFT-accelerated KDE, deterministic resampling, A/B experimentation, and conformal prediction for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **Descriptive & robust statistics:** Welford/Chan moments, R-1 through R-9 quantiles, Huber location, Rousseeuw-Croux Qn/Sn scale, Box-Cox & Yeo-Johnson transforms.
- **Correlation & dependence:** Pearson, Spearman, Kendall tau-b/c, Somers' D, Chatterjee's xi, partial correlation, distance correlation, HSIC, Cohen's/Fleiss' kappa.
- **Hypothesis & goodness-of-fit tests:** 1-sample/2-sample/paired t-tests, Welch ANOVA, Tukey HSD, Dunnett, Games-Howell, Mann-Whitney U, Wilcoxon, Kruskal-Wallis, Friedman, Brunner-Munzel, Shapiro-Wilk, Anderson-Darling, Lilliefors, KS, Cramér-von Mises, Fisher exact, chi-square, Epps-Singleton, BWS, TOST equivalence, and meta-analysis.
- **Multiple testing, KDE, resampling & experimentation:** Bonferroni/Holm/BH/BY/Romano-Wolf stepdown, FFT 1D & multivariate KDE, BCa/percentile bootstrap & permutation tests, CUPED/CUPAC, mSPRT sequential tests, group-sequential alpha spending, split/CQR/Jackknife+/APS conformal prediction.

## Usage

```toml
[dependencies]
so-stats = "0.6.0"
```

## Documentation

- API docs: <https://docs.rs/so-stats>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
