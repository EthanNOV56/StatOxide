# so-special

[![Crates.io](https://img.shields.io/crates/v/so-special.svg)](https://crates.io/crates/so-special)
[![docs.rs](https://docs.rs/so-special/badge.svg)](https://docs.rs/so-special)

Audited pure-Rust special functions, tail-accurate inverse CDFs, numerical quadrature, and FFT primitives for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **Gamma, Beta & combinatorics:** `tgamma`, `lgamma`, `lgamma_sign`, `digamma`, `trigamma`, `polygamma`, `beta`, `lbeta`, `gammainc`/`gammaincc` and inverses, `betainc`/`betaincc` and inverses, `ln_factorial`, `ln_binomial`.
- **Error, Normal & Owen's T:** `erf`, `erfc`, `erfcx`, `erfinv`, `erfcinv`, `norm_cdf`, `norm_sf`, `log_ndtr`, `log_norm_sf`, `norm_ppf`, `norm_isf`, `ndtri_exp`, `owens_t`.
- **Bessel, Lambert W, Zeta & Hypergeometric:** `bessel_i*`, `bessel_k*`, `bessel_j*`, `bessel_y*`, `lambert_w0`/`lambert_wm1`, `wright_omega`, `exp1`, `expi`, `zeta`, `hurwitz_zeta`, `spence`, `hyp1f1`, `hyp2f1`, non-central chi-squared, Student-t, and F CDFs.
- **Stable transforms, quadrature & FFT:** `expit`, `logit`, `softplus`, `log1mexp`, `logaddexp`, `logsubexp`, `logsumexp`, `boxcox`/`boxcox1p`, Gauss-Hermite/Gauss-Legendre nodes & adaptive quadrature, radix-2/Bluestein `fft`/`ifft`/`rfft`/`autocovariance_fft`.

## Usage

```toml
[dependencies]
so-special = "0.7.0"
```

## Documentation

- API docs: <https://docs.rs/so-special>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
