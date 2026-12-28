# so-formula

[![Crates.io](https://img.shields.io/crates/v/so-formula.svg)](https://crates.io/crates/so-formula)
[![docs.rs](https://docs.rs/so-formula/badge.svg)](https://docs.rs/so-formula)

Pure-Rust Wilkinson-Rogers formula compiler, categorical contrast coding, spline/polynomial basis builders, and stateful design matrix materializer for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **Full Wilkinson-Rogers &amp; `fixest` grammar:** `y ~ x1 * x2 + I(x1^2) + C(group) + bs(z, df=5) - 1 | firm + year` including interactions (`:`, `*`, `/`), fixed-effects absorption (`|`), varying slopes (`fe[z]`, `fe[[z]]`, `fe1^fe2`), `i()` event-study factors, `sunab()` Sun–Abraham indicators, `Formula::parse_multi` (`sw`/`sw0`/`csw`/`csw0` + multi-LHS), `lme4` random effects, and IV blocks.
- **Categorical contrasts:** Treatment, Sum, Helmert, and Difference contrasts (`ContrastKind`).
- **Basis expansions &amp; exact AD differentiation:** B-splines (`BSplineBasis`), natural cubic splines (`NaturalSplineBasis`), orthogonal &amp; raw polynomials (`PolyState`), and `DualDesignEval` exact `Dual` differentiation with respect to continuous predictors.
- **Stateful prediction encoding (`FormulaEncoding`):** apply training-set category levels, spline knots, and polynomial projections consistently to new data with strict finite-input transform guards.

## Usage

```toml
[dependencies]
so-formula = "0.8.0"
```

## Documentation

- API docs: <https://docs.rs/so-formula>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
