//! Unified pre-1.0 ergonomics traits shared across all StatOxide domain and kernel crates.
//!
//! Designed under `so-core`'s zero-workspace-dependency invariant, these narrow traits let
//! generic statistical pipelines work across heterogeneous fitted models and validated
//! configuration builders without introducing circular crate dependencies:
//!
//! - [`Predictable`] — unified prediction interface (`predict(&self, input: &Input) -> SoResult<Self::Output>`).
//! - [`PostEstimable`] — zero-dependency parameter, standard-error, and row-major covariance
//!   contract extending [`crate::TabularFit`].
//! - [`ConfigBuilder`] — unified fluent configuration builder (`with_*` setters validating in
//!   [`ConfigBuilder::build`]).

use crate::error::SoResult;
use crate::table::TabularFit;

/// Unified prediction trait implemented by fitted estimators and predictive stages.
///
/// Concrete model types retain their inherent `.predict(...)` method dispatch priority while
/// generic cross-domain workflows can bound on `Predictable<Input>`.
pub trait Predictable<Input: ?Sized> {
    /// Prediction output type produced from `input` (for example, `Vec<f64>` or a structured
    /// prediction container).
    type Output;

    /// Generate validated predictions for `input`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::SoError`] if `input` has invalid dimensions, non-finite values, missing
    /// required columns, or triggers numerical instability.
    fn predict(&self, input: &Input) -> SoResult<Self::Output>;
}

/// Zero-dependency post-estimation parameter and covariance contract extending [`TabularFit`].
///
/// Complements `so_infer::post::HypothesisTarget` without depending on `so-linalg` matrix types
/// by exposing a flat row-major $p \times p$ covariance slice.
pub trait PostEstimable: TabularFit {
    /// Canonical parameter names in estimation order (length $p$).
    fn param_names(&self) -> &[String];

    /// Fitted parameter point estimates in estimation order (length $p$).
    fn param_values(&self) -> &[f64];

    /// Parameter standard errors aligned 1-to-1 with [`Self::param_values`] (length $p$).
    fn param_std_errors(&self) -> &[f64];

    /// Row-major $p \times p$ variance-covariance matrix of [`Self::param_values`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::SoError`] if the covariance matrix cannot be materialized or fails
    /// numerical validation.
    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>>;

    /// Residual degrees of freedom for finite-sample $t$/$F$ reference laws, or `None` for
    /// asymptotic normal/$\chi^2$ inference.
    fn residual_df(&self) -> Option<f64> {
        None
    }

    /// Return `true` if the underlying design / parameter parameterization is full rank.
    fn is_full_rank(&self) -> bool {
        true
    }
}

/// Unified pre-1.0 fluent configuration builder trait (`Model::builder()...build()`).
///
/// Fluent `with_*` setters should store options infallibly and defer domain validation to
/// [`Self::build`] (and/or model `fit`), ensuring builders never panic on invalid arguments.
pub trait ConfigBuilder: Sized {
    /// Validated configuration type produced by [`Self::build`].
    type Config;

    /// Validate all configured options and materialize [`Self::Config`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::SoError`] if any configured hyperparameter is non-finite, out of
    /// domain, or mutually incompatible.
    fn build(self) -> SoResult<Self::Config>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::SoError;
    use crate::inference::{CoefficientRow, ConfInt, FitDiagnostics, VcovKind};
    use crate::policy::validate_positive;
    use crate::table::etable;

    #[derive(Debug, Clone, PartialEq)]
    struct DemoConfig {
        ridge: f64,
    }

    #[derive(Debug, Default)]
    struct DemoBuilder {
        ridge: f64,
    }

    impl DemoBuilder {
        fn with_ridge(mut self, ridge: f64) -> Self {
            self.ridge = ridge;
            self
        }
    }

    impl ConfigBuilder for DemoBuilder {
        type Config = DemoConfig;

        fn build(self) -> SoResult<Self::Config> {
            validate_positive("ridge", self.ridge)?;
            Ok(DemoConfig { ridge: self.ridge })
        }
    }

    struct DemoFit {
        names: Vec<String>,
        values: Vec<f64>,
        std_errors: Vec<f64>,
        vcov: Vec<f64>,
    }

    impl Predictable<[f64]> for DemoFit {
        type Output = Vec<f64>;

        fn predict(&self, input: &[f64]) -> SoResult<Self::Output> {
            Ok(input
                .iter()
                .map(|&x| self.values[0] + self.values[1] * x)
                .collect())
        }
    }

    impl TabularFit for DemoFit {
        fn model_label(&self) -> String {
            "Demo".to_owned()
        }

        fn coefficient_rows(&self) -> Vec<CoefficientRow> {
            let mut out = Vec::with_capacity(self.names.len());
            for i in 0..self.names.len() {
                let est = self.values[i];
                let se = self.std_errors[i];
                let ci = ConfInt {
                    lower: est - 1.96 * se,
                    upper: est + 1.96 * se,
                    level: 0.95,
                };
                out.push(CoefficientRow {
                    name: self.names[i].clone(),
                    estimate: est,
                    std_error: se,
                    statistic: est / se,
                    p_value: 0.01,
                    conf_int: ci,
                });
            }
            out
        }

        fn vcov_kind(&self) -> VcovKind {
            VcovKind::HC0
        }

        fn fit_diagnostics(&self) -> FitDiagnostics {
            FitDiagnostics {
                n_obs: 20,
                df_model: 1.0,
                df_resid: 18.0,
                log_likelihood: None,
                aic: None,
                bic: None,
                r_squared: Some(0.95),
                adj_r_squared: Some(0.94),
                converged: true,
                iterations: 1,
                weight_kind: crate::WeightKind::Uniform,
                n_raw: Some(20),
                n_active: Some(20),
                n_eff: Some(20.0),
            }
        }
    }

    impl PostEstimable for DemoFit {
        fn param_names(&self) -> &[String] {
            &self.names
        }

        fn param_values(&self) -> &[f64] {
            &self.values
        }

        fn param_std_errors(&self) -> &[f64] {
            &self.std_errors
        }

        fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
            Ok(self.vcov.clone())
        }
    }

    #[test]
    fn config_builder_validates_in_build() {
        let cfg = DemoBuilder::default().with_ridge(0.25).build();
        assert_eq!(cfg, Ok(DemoConfig { ridge: 0.25 }));

        let bad = DemoBuilder::default().with_ridge(0.0).build();
        assert!(matches!(bad, Err(SoError::InvalidInput(_))));
    }

    #[test]
    fn predictable_and_post_estimable_contracts_work_generically() {
        fn run_predict<M: Predictable<[f64], Output = Vec<f64>>>(
            model: &M,
            xs: &[f64],
        ) -> SoResult<Vec<f64>> {
            model.predict(xs)
        }

        fn check_post<M: PostEstimable>(
            model: &M,
        ) -> SoResult<(usize, usize, usize, usize, Option<f64>, bool, String)> {
            let p = model.param_values().len();
            let n_names = model.param_names().len();
            let n_se = model.param_std_errors().len();
            let vcov = model.param_vcov_row_major()?;
            let tbl = etable(&[model])?;
            Ok((
                p,
                n_names,
                n_se,
                vcov.len(),
                model.residual_df(),
                model.is_full_rank(),
                tbl.to_console(),
            ))
        }

        let fit = DemoFit {
            names: vec!["(Intercept)".to_owned(), "x".to_owned()],
            values: vec![1.0, 2.0],
            std_errors: vec![0.1, 0.2],
            vcov: vec![0.01, 0.0, 0.0, 0.04],
        };

        let preds = run_predict(&fit, &[0.0, 1.5, 3.0]).unwrap_or_default();
        assert_eq!(preds, vec![1.0, 4.0, 7.0]);
        let post = check_post(&fit);
        assert!(post.is_ok());
        if let Ok((p, n_names, n_se, vcov_len, rdf, full_rank, rendered)) = post {
            assert_eq!(p, 2);
            assert_eq!(n_names, 2);
            assert_eq!(n_se, 2);
            assert_eq!(vcov_len, 4);
            assert_eq!(rdf, None);
            assert!(full_rank);
            assert!(rendered.contains("Demo"));
        }
    }
}
