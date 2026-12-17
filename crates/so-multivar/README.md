# so-multivar

[![Crates.io](https://img.shields.io/crates/v/so-multivar.svg)](https://crates.io/crates/so-multivar)
[![docs.rs](https://docs.rs/so-multivar/badge.svg)](https://docs.rs/so-multivar)

Pure-Rust multivariate statistics, dimension reduction, structural equation modeling (SEM), copulas, and extreme value theory for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **Dimension reduction & latent factors:** PCA, Randomized PCA, Probabilistic PCA, Sparse PCA, Exploratory Factor Analysis (ML/PAF with Varimax/Promax/Oblimin rotations), FastICA, PLS Regression, and regularized CCA.
- **Structural equation modeling (`SemModel`):** lavaan-style formula parser (`=~`, `~`, `~~`), RAM matrix parameterization, ML/MLM/MLR/GLS/WLS/DWLS/ULS estimation, fit indices (CFI, TLI, RMSEA, SRMR), and modification indices.
- **Multivariate inference & clustering:** Hotelling T-squared, MANOVA (Pillai/Wilks/Hotelling-Lawley/Roy), Box's M, Mardia & Henze-Zirkler multivariate normality, LDA/QDA, Gaussian Mixture Models, Ledoit-Wolf/OAS shrinkage covariance, and Graphical Lasso.
- **Copulas & extreme value theory:** Gaussian, Student-t, Clayton, Gumbel, Frank, Joe, and R/C/D-Vine copulas; GEV, GPD, return levels, mean residual life, Hill, and Pickands tail-index estimators.

## Usage

```toml
[dependencies]
so-multivar = "0.6.0"
```

## Documentation

- API docs: <https://docs.rs/so-multivar>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
