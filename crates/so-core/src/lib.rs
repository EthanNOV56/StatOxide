//! Root kernel crate for the **StatOxide** statistical computing ecosystem.
//!
//! `so-core` has zero workspace dependencies, no `build.rs`, and forbids unsafe code.
//! It defines the shared types and invariants relied on by every `kernel`, `domain`,
//! and `surface` crate in StatOxide:
//!
//! - [`error`] — typed [`SoError`] diagnostics and [`SoResult`] alias (zero silent corruption).
//! - [`policy`] — [`MissingPolicy`] and finite/domain slice validators.
//! - [`rng`] — deterministic pure-Rust ChaCha8 [`SoRng`] with order-independent stream
//!   splitting, counter-keyed replicate streams, 64-bit Lemire indexing, and stratified
//!   K-fold partitioning.
//! - [`data`] — zero-copy columnar views ([`ColumnView`], [`TableView`]), owned [`Table`]
//!   containers, and validated observation [`Weights`].
//! - [`inference`] — unified [`HypothesisTest`], [`ConfInt`], [`VcovKind`], [`HacKernel`],
//!   [`FitDiagnostics`], [`CoefficientRow`], and [`SummaryTable`] contracts with Serde support.
//! - [`table`] — narrow [`TabularFit`] trait and multi-model publication [`ModelTable`] / [`etable`]
//!   renderers (`Console`, `Markdown`, `Latex`, `Html`, `Typst`).
//! - [`model`] — unified zero-dependency [`Predictable`], [`PostEstimable`], and [`ConfigBuilder`]
//!   ergonomics traits shared across StatOxide domains.
//!
//! # Example
//!
//! ```rust
//! use so_core::{OwnedColumn, SoResult, SoRng, Table, validate_finite_slice};
//!
//! fn main() -> SoResult<()> {
//!     let table = Table::from_columns([
//!         ("y", OwnedColumn::F64(vec![1.0, 2.5, 4.0])),
//!         ("grp", OwnedColumn::from_strings(&["a", "b", "a"])),
//!     ])?;
//!
//!     let view = table.as_view();
//!     validate_finite_slice("y", view.f64_column("y")?)?;
//!     assert_eq!(view.nrows(), 3);
//!
//!     let mut rng = SoRng::seed(42);
//!     let folds = rng.kfold_indices(10, 5)?;
//!     assert_eq!(folds.len(), 5);
//!     Ok(())
//! }
//! ```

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

pub mod data;
pub mod error;
pub mod inference;
pub mod model;
pub mod policy;
pub mod rng;
pub mod table;

pub use data::{ColumnView, OwnedColumn, Table, TableView, WeightKind, Weights};
pub use error::{SoError, SoResult};
pub use inference::{
    Alternative, CoefficientRow, ConfInt, FitDiagnostics, HacKernel, HypothesisTest, SummaryTable,
    VcovKind,
};
pub use model::{ConfigBuilder, PostEstimable, Predictable};
pub use policy::{
    MissingPolicy, validate_finite_slice, validate_non_empty, validate_non_negative,
    validate_positive, validate_probability,
};
pub use rng::SoRng;
pub use table::{
    FixedEffectsDisplay, InterceptPosition, ModelColumn, ModelTable, StarPreset, TableFormat,
    TabularFit, UncertaintyDisplay, etable,
};

/// StatOxide workspace version string (SemVer, sourced from `Cargo.toml`).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn version_is_populated() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn error_variants_format_cleanly() {
        let cases = [
            (
                SoError::InvalidInput("bad parameter".to_owned()),
                "invalid input: bad parameter",
            ),
            (
                SoError::DimensionMismatch {
                    context: "design matrix".to_owned(),
                    expected: 10,
                    actual: 8,
                },
                "dimension mismatch (design matrix): expected 10, got 8",
            ),
            (
                SoError::NonFiniteInput {
                    name: "y".to_owned(),
                    index: 3,
                },
                "non-finite input in `y` at index 3",
            ),
            (
                SoError::SingularMatrix("X'X".to_owned()),
                "singular or rank-deficient matrix: X'X",
            ),
            (
                SoError::ConvergenceFailure {
                    algorithm: "IRLS".to_owned(),
                    iterations: 100,
                    detail: "step norm exceeded tolerance".to_owned(),
                },
                "convergence failure in IRLS after 100 iteration(s): step norm exceeded tolerance",
            ),
            (
                SoError::InsufficientObservations {
                    context: "sample variance".to_owned(),
                    required: 2,
                    actual: 1,
                },
                "insufficient observations (sample variance): need at least 2, got 1",
            ),
            (
                SoError::NumericalInstability("log-likelihood overflow".to_owned()),
                "numerical instability: log-likelihood overflow",
            ),
            (
                SoError::FormulaError("unexpected token `+`".to_owned()),
                "formula error: unexpected token `+`",
            ),
            (
                SoError::UnsupportedOperation("unimplemented link".to_owned()),
                "unsupported operation: unimplemented link",
            ),
        ];

        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
            assert_eq!(err.clone(), err);
        }
    }

    #[test]
    fn missing_policy_default_and_variants() {
        assert_eq!(MissingPolicy::default(), MissingPolicy::Propagate);
        assert_ne!(MissingPolicy::Propagate, MissingPolicy::Omit);
        assert_ne!(MissingPolicy::Omit, MissingPolicy::Raise);
    }

    #[test]
    fn validate_finite_slice_accepts_finite_and_rejects_non_finite() {
        assert!(validate_finite_slice("x", &[]).is_ok());
        assert!(validate_finite_slice("x", &[-1.5, 0.0, 42.25]).is_ok());

        assert_eq!(
            validate_finite_slice("x", &[1.0, f64::NAN, 3.0]),
            Err(SoError::NonFiniteInput {
                name: "x".to_owned(),
                index: 1,
            })
        );
        assert_eq!(
            validate_finite_slice("y", &[1.0, 2.0, f64::INFINITY]),
            Err(SoError::NonFiniteInput {
                name: "y".to_owned(),
                index: 2,
            })
        );
        assert_eq!(
            validate_finite_slice("z", &[f64::NEG_INFINITY]),
            Err(SoError::NonFiniteInput {
                name: "z".to_owned(),
                index: 0,
            })
        );
    }

    #[test]
    fn validate_non_empty_enforces_at_least_one_observation() {
        assert!(validate_non_empty("x", &[1.0]).is_ok());
        assert_eq!(
            validate_non_empty::<f64>("x", &[]),
            Err(SoError::InsufficientObservations {
                context: "x".to_owned(),
                required: 1,
                actual: 0,
            })
        );
    }

    #[test]
    fn validate_positive_and_non_negative_enforce_domains() {
        assert!(validate_positive("sigma", 1e-12).is_ok());
        assert!(validate_positive("sigma", 10.0).is_ok());
        assert!(matches!(
            validate_positive("sigma", 0.0),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_positive("sigma", -2.5),
            Err(SoError::InvalidInput(_))
        ));
        assert_eq!(
            validate_positive("sigma", f64::NAN),
            Err(SoError::NonFiniteInput {
                name: "sigma".to_owned(),
                index: 0,
            })
        );

        assert!(validate_non_negative("lambda", 0.0).is_ok());
        assert!(validate_non_negative("lambda", 3.5).is_ok());
        assert!(matches!(
            validate_non_negative("lambda", -1e-9),
            Err(SoError::InvalidInput(_))
        ));
        assert_eq!(
            validate_non_negative("lambda", f64::INFINITY),
            Err(SoError::NonFiniteInput {
                name: "lambda".to_owned(),
                index: 0,
            })
        );
    }

    #[test]
    fn validate_probability_enforces_closed_unit_interval() {
        assert!(validate_probability("p", 0.0).is_ok());
        assert!(validate_probability("p", 0.5).is_ok());
        assert!(validate_probability("p", 1.0).is_ok());

        assert!(matches!(
            validate_probability("p", -1e-12),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_probability("p", 1.0 + 1e-12),
            Err(SoError::InvalidInput(_))
        ));
        assert_eq!(
            validate_probability("p", f64::NAN),
            Err(SoError::NonFiniteInput {
                name: "p".to_owned(),
                index: 0,
            })
        );
    }

    #[test]
    fn rng_is_deterministic_and_streams_are_order_independent() {
        let mut a = SoRng::seed(42);
        let mut b = SoRng::seed(42);
        assert_eq!(a.seed_value(), 42);

        for _ in 0..32 {
            assert_eq!(a.next_u64(), b.next_u64());
            assert_eq!(a.next_f64().to_bits(), b.next_f64().to_bits());
            assert_eq!(a.standard_normal().to_bits(), b.standard_normal().to_bits());
            assert_eq!(
                a.standard_exponential().to_bits(),
                b.standard_exponential().to_bits()
            );
        }

        // Splitting a stream is pure: invariant to prior draws on parent.
        let mut parent = SoRng::seed(2026);
        let mut stream_before = parent.split_stream(7);
        for _ in 0..500 {
            let _ = parent.next_u64();
        }
        let mut stream_after = parent.split_stream(7);
        for _ in 0..16 {
            assert_eq!(stream_before.next_u64(), stream_after.next_u64());
        }

        // `split_streams(k)` matches individual `split_stream(idx)` calls bit-for-bit.
        let mut streams = parent.split_streams(5);
        for (idx, child) in streams.iter_mut().enumerate() {
            let mut direct = parent.split_stream(idx as u64);
            assert_eq!(child.next_u64(), direct.next_u64());
            assert_ne!(child.seed_value(), parent.seed_value());
        }

        // Nested splitting is asymmetric and distinct across stream IDs.
        let nested_12 = parent.split_stream(1).split_stream(2).seed_value();
        let nested_21 = parent.split_stream(2).split_stream(1).seed_value();
        assert_ne!(nested_12, nested_21);

        // Inherent byte-filling works directly on SoRng.
        let mut buf = [0_u8; 16];
        a.fill_bytes(&mut buf);
        assert!(buf.iter().any(|&byte| byte != 0));
    }

    #[test]
    fn rng_continuous_distributions_and_bounds() {
        let mut rng = SoRng::seed(999);
        let n = 10_000;
        let mut norm_sum = 0.0;
        let mut norm_sq = 0.0;
        let mut exp_sum = 0.0;

        for _ in 0..n {
            let u = rng.next_f64();
            assert!((0.0..1.0).contains(&u));

            let x = rng.uniform(-3.5, 4.25).expect("valid interval");
            assert!((-3.5..4.25).contains(&x));

            let z = rng.standard_normal();
            assert!(z.is_finite());
            norm_sum += z;
            norm_sq += z * z;

            let e = rng.standard_exponential();
            assert!(e.is_finite() && e >= 0.0);
            exp_sum += e;
        }

        let norm_mean = norm_sum / (n as f64);
        let norm_var = norm_sq / (n as f64) - norm_mean * norm_mean;
        let exp_mean = exp_sum / (n as f64);
        assert!(norm_mean.abs() < 0.05, "normal mean={norm_mean}");
        assert!((norm_var - 1.0).abs() < 0.08, "normal var={norm_var}");
        assert!((exp_mean - 1.0).abs() < 0.05, "exp mean={exp_mean}");

        // Extreme interval without span overflow.
        let wide = rng.uniform(-1e308, 1e308).expect("wide finite interval");
        assert!(wide.is_finite());

        // Invalid uniform intervals fail with typed errors.
        assert!(matches!(
            rng.uniform(2.0, 2.0),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            rng.uniform(5.0, 1.0),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            rng.uniform(f64::NAN, 1.0),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            rng.uniform(0.0, f64::INFINITY),
            Err(SoError::NonFiniteInput { .. })
        ));
    }

    #[test]
    fn rng_sampling_shuffle_and_kfold_splits() {
        let mut rng = SoRng::seed(12345);

        let mut data: Vec<usize> = (0..20).collect();
        rng.shuffle(&mut data);
        let unique: BTreeSet<usize> = data.iter().copied().collect();
        assert_eq!(unique.len(), 20);
        assert_ne!(data, (0..20).collect::<Vec<_>>());

        // With replacement (bootstrap).
        let boot = rng
            .sample_indices_with_replacement(10, 50)
            .expect("bootstrap sample");
        assert_eq!(boot.len(), 50);
        assert!(boot.iter().all(|&i| i < 10));
        assert_eq!(
            rng.sample_indices_with_replacement(0, 0).expect("empty k"),
            Vec::<usize>::new()
        );
        assert!(matches!(
            rng.sample_indices_with_replacement(0, 3),
            Err(SoError::InsufficientObservations { .. })
        ));

        // Without replacement (Fisher-Yates partial shuffle).
        let sub = rng
            .sample_indices_without_replacement(15, 7)
            .expect("without replacement");
        assert_eq!(sub.len(), 7);
        let sub_set: BTreeSet<usize> = sub.iter().copied().collect();
        assert_eq!(sub_set.len(), 7);
        assert!(sub_set.iter().all(|&i| i < 15));
        assert!(matches!(
            rng.sample_indices_without_replacement(5, 6),
            Err(SoError::InvalidInput(_))
        ));

        // Unstratified K-fold split.
        let folds = rng.kfold_indices(23, 5).expect("5-fold split");
        assert_eq!(folds.len(), 5);
        let sizes: Vec<usize> = folds.iter().map(Vec::len).collect();
        assert_eq!(sizes, vec![5, 5, 5, 4, 4]);
        let mut seen = BTreeSet::new();
        for fold in &folds {
            assert!(fold.windows(2).all(|w| w[0] < w[1]));
            for &idx in fold {
                assert!(seen.insert(idx));
            }
        }
        assert_eq!(seen.len(), 23);
        assert!(matches!(
            rng.kfold_indices(10, 1),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            rng.kfold_indices(3, 5),
            Err(SoError::InsufficientObservations { .. })
        ));

        // Stratified K-fold split preserves binary class counts per fold.
        let strata: Vec<i32> = (0..30).map(|i| if i < 10 { 0 } else { 1 }).collect();
        let sfolds = rng
            .stratified_kfold_indices(&strata, 5)
            .expect("stratified 5-fold");
        assert_eq!(sfolds.len(), 5);
        let mut all_indices = BTreeSet::new();
        for fold in &sfolds {
            assert_eq!(fold.len(), 6);
            assert!(fold.windows(2).all(|w| w[0] < w[1]));
            let n_class0 = fold.iter().filter(|&&i| strata[i] == 0).count();
            let n_class1 = fold.iter().filter(|&&i| strata[i] == 1).count();
            assert_eq!(n_class0, 2);
            assert_eq!(n_class1, 4);
            for &idx in fold {
                assert!(all_indices.insert(idx));
            }
        }
        assert_eq!(all_indices.len(), 30);
    }

    #[test]
    fn owned_column_table_and_zero_copy_views() {
        let cat = OwnedColumn::from_strings(&["west", "east", "north", "east"]);
        let view = cat.as_view();
        let (codes, levels) = view.as_categorical().expect("categorical view");
        assert_eq!(levels, &["east", "north", "west"]);
        assert_eq!(codes, &[2, 0, 1, 0]);
        assert_eq!(view.len(), 4);
        assert!(!view.is_empty());

        // Validated categorical rejects out-of-range codes.
        assert!(matches!(
            OwnedColumn::categorical(vec![0, 2], vec!["a".to_owned(), "b".to_owned()]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            OwnedColumn::categorical(vec![-1], vec!["a".to_owned()]),
            Err(SoError::InvalidInput(_))
        ));

        let table = Table::new()
            .with_column("y", OwnedColumn::F64(vec![1.0, 2.5, 3.0, 4.5]))
            .expect("insert y")
            .with_column("id", OwnedColumn::I64(vec![10, 20, 30, 40]))
            .expect("insert id")
            .with_column("treated", OwnedColumn::Bool(vec![true, false, true, false]))
            .expect("insert treated")
            .with_column("region", cat)
            .expect("insert region");

        assert_eq!(table.nrows(), 4);
        assert_eq!(table.ncols(), 4);
        assert_eq!(table.column_names(), vec!["y", "id", "treated", "region"]);
        assert!(table.validate().is_ok());

        let tview = table.as_view();
        assert_eq!(tview.nrows(), 4);
        assert_eq!(tview.ncols(), 4);
        assert_eq!(tview.column_names(), vec!["y", "id", "treated", "region"]);
        assert_eq!(tview.f64_column("y").expect("y"), &[1.0, 2.5, 3.0, 4.5]);
        assert_eq!(tview.i64_column("id").expect("id"), &[10, 20, 30, 40]);
        assert_eq!(
            tview.bool_column("treated").expect("treated"),
            &[true, false, true, false]
        );
        let (rcodes, rlevels) = tview.categorical_column("region").expect("region");
        assert_eq!(rcodes, &[2, 0, 1, 0]);
        assert_eq!(rlevels.len(), 3);

        // Zero-copy guarantee: borrowed pointer matches owned slice pointer.
        assert_eq!(
            tview.f64_column("y").expect("y").as_ptr(),
            table.f64_column("y").expect("y").as_ptr()
        );

        // Type mismatch & missing column & dimension mismatch errors.
        assert!(matches!(
            tview.f64_column("id"),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            tview.column("missing"),
            Err(SoError::InvalidInput(_))
        ));
        let mut mismatch_view = tview.clone();
        assert_eq!(
            mismatch_view.insert("bad", ColumnView::F64(&[1.0, 2.0])),
            Err(SoError::DimensionMismatch {
                context: "column `bad`".to_owned(),
                expected: 4,
                actual: 2,
            })
        );

        // Zero-row column still enforces length 0 for subsequent columns.
        let empty_tbl = Table::new()
            .with_column("a", OwnedColumn::F64(vec![]))
            .expect("empty col");
        assert_eq!(
            empty_tbl.with_column("b", OwnedColumn::F64(vec![1.0])),
            Err(SoError::DimensionMismatch {
                context: "column `b`".to_owned(),
                expected: 0,
                actual: 1,
            })
        );
    }

    #[test]
    fn weights_validation_and_normalization() {
        let u = Weights::Uniform;
        assert!(u.is_uniform());
        assert!(u.validate_len(5).is_ok());
        assert_eq!(u.sum(5), 5.0);
        assert_eq!(u.normalized(3).expect("norm uniform"), vec![1.0, 1.0, 1.0]);

        let aw = Weights::analytic(vec![0.0, 2.0, 4.0]).expect("valid analytic");
        assert!(!aw.is_uniform());
        assert!(aw.validate_len(3).is_ok());
        assert_eq!(aw.sum(3), 6.0);
        let norm = aw.normalized(3).expect("normalized analytic");
        assert_eq!(norm, vec![0.0, 1.0, 2.0]);

        assert!(matches!(
            aw.validate_len(4),
            Err(SoError::DimensionMismatch {
                expected: 4,
                actual: 3,
                ..
            })
        ));
        assert!(matches!(
            Weights::frequency(vec![]),
            Err(SoError::InsufficientObservations { .. })
        ));
        assert!(matches!(
            Weights::sampling(vec![1.0, -0.5]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            Weights::analytic(vec![0.0, 0.0]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            Weights::frequency(vec![1.0, f64::NAN]),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            Weights::sampling(vec![f64::INFINITY, 1.0]),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));
    }

    #[test]
    fn inference_contracts_and_summary_formatting() {
        let ci = ConfInt::new(0.9926, 1.4764, 0.95).expect("valid CI");
        assert!(ci.contains(1.2));
        assert!(!ci.contains(0.5));
        assert!(!ci.contains(f64::NAN));
        assert!((ci.width() - 0.4838).abs() < 1e-12);

        assert!(matches!(
            ConfInt::new(2.0, 1.0, 0.95),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            ConfInt::new(0.0, 1.0, 1.0),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            ConfInt::new(f64::NAN, 1.0, 0.95),
            Err(SoError::NonFiniteInput { .. })
        ));

        let test = HypothesisTest {
            test_name: "Welch t-test".to_owned(),
            statistic: 3.12,
            p_value: 0.0024,
            df: Some(48.3),
            alternative: Alternative::TwoSided,
            estimate: Some(1.23),
            null_value: Some(0.0),
            conf_int: Some(ci),
        };
        assert!(test.rejects_at(0.05));
        assert!(!test.rejects_at(0.001));
        assert!(!test.rejects_at(0.0));
        assert!(!test.rejects_at(f64::NAN));
        assert!(test.to_string().contains("Welch t-test"));

        let vcov = VcovKind::hac(HacKernel::QuadraticSpectral, Some(4));
        assert_eq!(vcov.to_string(), "HAC (Quadratic Spectral, lags=4)");
        let vcov_ssc = VcovKind::hac_with_correction(HacKernel::Bartlett, Some(2), true);
        assert_eq!(vcov_ssc.to_string(), "HAC (Bartlett, lags=2, ssc=true)");
        assert_eq!(
            VcovKind::hac_with_correction(HacKernel::Parzen, None, true).to_string(),
            "HAC (Parzen, auto lags, ssc=true)"
        );

        let mut summary = SummaryTable::new("OLS Regression Results");
        summary
            .metadata
            .push(("Observations".to_owned(), "100".to_owned()));
        summary
            .metadata
            .push(("R-squared".to_owned(), "0.8542".to_owned()));
        summary.rows.push(CoefficientRow {
            name: "(Intercept)".to_owned(),
            estimate: 1.2345,
            std_error: 0.1234,
            statistic: 10.0041,
            p_value: 1.25e-16,
            conf_int: ci,
        });
        summary.rows.push(CoefficientRow {
            name: "x1|group".to_owned(),
            estimate: -0.4500,
            std_error: 0.2000,
            statistic: -2.2500,
            p_value: 0.0267,
            conf_int: ConfInt::new(-0.847, -0.053, 0.95).expect("valid CI"),
        });
        summary
            .notes
            .push(format!("Covariance estimator: {}", VcovKind::HC3));

        let rendered = summary.to_string();
        assert!(rendered.contains("OLS Regression Results"));
        assert!(rendered.contains("Observations"));
        assert!(rendered.contains("(Intercept)"));
        assert!(rendered.contains("[0.025"));
        assert!(rendered.contains("0.975]"));
        assert!(rendered.contains("1.250e-16"));
        assert!(rendered.contains("Covariance estimator: HC3"));

        let md = summary.to_markdown();
        assert!(md.starts_with("### OLS Regression Results"));
        assert!(md.contains("| (Intercept) |"));
        assert!(md.contains("x1\\|group"));
        assert!(md.contains("- Covariance estimator: HC3"));
    }

    #[test]
    fn serde_json_roundtrips_for_all_core_contracts() {
        let table = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.5, 2.5])),
            ("n", OwnedColumn::I64(vec![1, 2])),
            ("flag", OwnedColumn::Bool(vec![true, false])),
            ("grp", OwnedColumn::from_strings(&["b", "a"])),
        ])
        .expect("build table");
        let json = serde_json::to_string(&table).expect("serialize table");
        let parsed: Table = serde_json::from_str(&json).expect("deserialize table");
        assert_eq!(table, parsed);

        let weights_cases = [
            Weights::Uniform,
            Weights::frequency(vec![1.0, 2.0]).expect("freq"),
            Weights::analytic(vec![0.5, 1.5]).expect("analytic"),
            Weights::sampling(vec![10.0, 20.0]).expect("sampling"),
        ];
        for w in weights_cases {
            let s = serde_json::to_string(&w).expect("serialize weights");
            let back: Weights = serde_json::from_str(&s).expect("deserialize weights");
            assert_eq!(w, back);
        }

        let vcov_cases = [
            VcovKind::Homoskedastic,
            VcovKind::HC0,
            VcovKind::HC1,
            VcovKind::HC2,
            VcovKind::HC3,
            VcovKind::HC4,
            VcovKind::HAC {
                kernel: HacKernel::Parzen,
                lags: None,
                small_sample_correction: false,
            },
            VcovKind::HAC {
                kernel: HacKernel::Bartlett,
                lags: Some(4),
                small_sample_correction: true,
            },
            VcovKind::Clustered {
                groups: 50,
                small_sample_correction: true,
            },
            VcovKind::DriscollKraay { lags: Some(3) },
            VcovKind::Bootstrap {
                n_boot: 500,
                seed: 7,
            },
        ];
        for v in vcov_cases {
            let s = serde_json::to_string(&v).expect("serialize vcov");
            let back: VcovKind = serde_json::from_str(&s).expect("deserialize vcov");
            assert_eq!(v, back);
        }

        // Backwards-compatible serde deserialization when `small_sample_correction` is omitted.
        let legacy_hac_json = r#"{"kind":"h_a_c","kernel":"bartlett","lags":4}"#;
        let legacy_hac: VcovKind =
            serde_json::from_str(legacy_hac_json).expect("deserialize legacy HAC JSON");
        assert_eq!(
            legacy_hac,
            VcovKind::HAC {
                kernel: HacKernel::Bartlett,
                lags: Some(4),
                small_sample_correction: false,
            }
        );

        let diag = FitDiagnostics {
            n_obs: 120,
            df_model: 3.0,
            df_resid: 116.0,
            log_likelihood: Some(-142.3),
            aic: Some(292.6),
            bic: Some(303.75),
            r_squared: Some(0.71),
            adj_r_squared: Some(0.7025),
            converged: true,
            iterations: 1,
            weight_kind: WeightKind::Analytic,
            n_raw: Some(125),
            n_active: Some(118),
            n_eff: Some(118.0),
        };
        let diag_json = serde_json::to_string(&diag).expect("serialize diag");
        let diag_back: FitDiagnostics = serde_json::from_str(&diag_json).expect("deserialize diag");
        assert_eq!(diag, diag_back);

        // Backwards-compatible serde deserialization when ADR-005 fields are omitted.
        let legacy_diag_json = r#"{"n_obs":120,"df_model":3.0,"df_resid":116.0,"log_likelihood":null,"aic":null,"bic":null,"r_squared":null,"adj_r_squared":null,"converged":true,"iterations":1}"#;
        let legacy_diag: FitDiagnostics =
            serde_json::from_str(legacy_diag_json).expect("deserialize legacy diag");
        assert_eq!(legacy_diag.weight_kind, WeightKind::Uniform);
        assert_eq!(legacy_diag.n_raw, None);
        assert_eq!(legacy_diag.n_active, None);
        assert_eq!(legacy_diag.n_eff, None);

        let summary = SummaryTable {
            title: "Test Summary".to_owned(),
            metadata: vec![("Method".to_owned(), "QR".to_owned())],
            rows: vec![CoefficientRow {
                name: "x".to_owned(),
                estimate: 2.0,
                std_error: 0.5,
                statistic: 4.0,
                p_value: 0.0002,
                conf_int: ConfInt::new(1.02, 2.98, 0.95).expect("ci"),
            }],
            notes: vec!["Converged".to_owned()],
        };
        let sum_json = serde_json::to_string(&summary).expect("serialize summary");
        let sum_back: SummaryTable = serde_json::from_str(&sum_json).expect("deserialize summary");
        assert_eq!(summary, sum_back);

        let test = HypothesisTest {
            test_name: "KS test".to_owned(),
            statistic: 0.21,
            p_value: 0.04,
            df: None,
            alternative: Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        };
        let test_json = serde_json::to_string(&test).expect("serialize test");
        let test_back: HypothesisTest = serde_json::from_str(&test_json).expect("deserialize test");
        assert_eq!(test, test_back);
    }

    #[test]
    fn weights_adr005_frequency_equilibration_select_rows_and_ess() {
        // WeightKind discriminant & Display/Serde.
        assert_eq!(Weights::Uniform.kind(), WeightKind::Uniform);
        assert_eq!(
            Weights::frequency(vec![2.0, 0.0, 3.0])
                .expect("freq")
                .kind(),
            WeightKind::Frequency
        );
        assert_eq!(
            Weights::analytic(vec![1.0, 2.0]).expect("analytic").kind(),
            WeightKind::Analytic
        );
        assert_eq!(
            Weights::sampling(vec![1.0, 2.0]).expect("sampling").kind(),
            WeightKind::Sampling
        );
        assert_eq!(WeightKind::default(), WeightKind::Uniform);
        assert_eq!(WeightKind::Sampling.to_string(), "sampling");

        // Zero-tolerance exact integer rule for Frequency (smart constructor AND direct enum literal).
        assert!(matches!(
            Weights::frequency(vec![1.0, 1.5]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            Weights::frequency(vec![1.0 + 1e-9, 2.0]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            Weights::Frequency(vec![1.5, 2.0]).validate(),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            Weights::Frequency(vec![1.0 + 1e-9, 2.0]).validate_len(2),
            Err(SoError::InvalidInput(_))
        ));
        let max_exact = (1_u64 << 53) as f64;
        assert!(Weights::frequency(vec![max_exact]).is_ok());
        assert!(matches!(
            Weights::frequency(vec![max_exact + 2.0]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            Weights::frequency(vec![max_exact, 1.0]),
            Err(SoError::InvalidInput(_))
        ));
        // Negative zero canonicalization.
        let neg_zero_freq = Weights::frequency(vec![-0.0, 2.0]).expect("neg zero canonicalized");
        assert_eq!(neg_zero_freq.as_slice().expect("slice")[0].to_bits(), 0);
        assert_eq!(neg_zero_freq.n_active(2), 1);
        assert_eq!(neg_zero_freq.active_indices(2), vec![1]);
        assert_eq!(neg_zero_freq.n_eff(2).expect("n_eff"), 2.0);
        assert_eq!(neg_zero_freq.kish_ess(2).expect("kish"), 2.0);
        assert_eq!(
            neg_zero_freq.equilibrated_active(2).expect("freq unscaled"),
            vec![2.0]
        );

        // Uniform empty length rejected by validate_len(0).
        assert!(matches!(
            Weights::Uniform.validate_len(0),
            Err(SoError::InsufficientObservations { .. })
        ));

        // Analytic/Sampling exact power-of-two equilibration across extreme scales (including subnormal & 1e308).
        let base = Weights::analytic(vec![0.0, 1.5, 3.0, 0.75]).expect("base");
        let scaled_dyadic =
            Weights::analytic(vec![0.0, 1.5 * 8.0, 3.0 * 8.0, 0.75 * 8.0]).expect("dyadic");
        assert_eq!(
            base.equilibrated_active(4).expect("eq base"),
            scaled_dyadic.equilibrated_active(4).expect("eq dyadic")
        );
        let huge = Weights::sampling(vec![1e308, 0.5e308]).expect("huge");
        let huge_eq = huge.equilibrated_active(2).expect("huge eq");
        assert!(huge_eq[0] >= 1.0 && huge_eq[0] < 2.0);
        assert!((huge_eq[0] / huge_eq[1] - 2.0).abs() < 1e-15);
        assert!((huge.kish_ess(2).expect("huge ess") - 1.8).abs() < 1e-14);
        let huge_norm = huge.normalized(2).expect("huge norm");
        assert!((huge_norm[0] - 4.0 / 3.0).abs() < 1e-14);
        assert!((huge_norm[1] - 2.0 / 3.0).abs() < 1e-14);

        let subnormal = Weights::analytic(vec![f64::from_bits(1), f64::from_bits(2)]).expect("sub");
        let sub_eq = subnormal.equilibrated_active(2).expect("sub eq");
        assert_eq!(sub_eq, vec![0.5, 1.0]);

        // Extreme dynamic range > 2^1074 underflows positive weight to 0.0 -> NumericalInstability.
        let extreme_range = Weights::analytic(vec![1e300, 1e-300]).expect("range");
        assert!(matches!(
            extreme_range.equilibrated_active(2),
            Err(SoError::NumericalInstability(_))
        ));

        // select_rows catches all-zero retained weights and out-of-bounds indices.
        let w = Weights::analytic(vec![0.0, 0.0, 5.0]).expect("w");
        assert!(matches!(
            w.select_rows(&[0, 1]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            w.select_rows(&[0, 3]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            w.select_rows(&[]),
            Err(SoError::InsufficientObservations { .. })
        ));
        let kept_w = w.select_rows(&[1, 2]).expect("kept");
        assert_eq!(kept_w.as_slice().expect("slice"), &[0.0, 5.0]);
        assert_eq!(kept_w.n_active(2), 1);
        assert_eq!(kept_w.n_eff(2).expect("n_eff"), 1.0);

        // Round-2 Substantive #3 regressions: select_rows rejects duplicate/non-ascending indices
        // across all variants (including Uniform) AND rejects unselected ±Inf / negative / fractional Frequency.
        assert!(matches!(
            Weights::frequency(vec![2.0, 3.0])
                .expect("freq")
                .select_rows(&[0, 0]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            Weights::Uniform.select_rows(&[1, 1]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            Weights::Uniform.select_rows(&[1, 0]),
            Err(SoError::InvalidInput(_))
        ));
        assert_eq!(
            Weights::Analytic(vec![1.0, f64::INFINITY]).select_rows(&[0]),
            Err(SoError::NonFiniteInput {
                name: "weights".to_owned(),
                index: 1,
            })
        );
        assert!(matches!(
            Weights::Analytic(vec![1.0, -5.0]).select_rows(&[0]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            Weights::Frequency(vec![2.0, 1.5]).select_rows(&[0]),
            Err(SoError::InvalidInput(_))
        ));
        // Unselected NaN is permitted (omitted row), while selected NaN fails loudly.
        let omitted_nan = Weights::Analytic(vec![1.0, f64::NAN])
            .select_rows(&[0])
            .expect("omitted NaN allowed");
        assert_eq!(omitted_nan.as_slice().expect("slice"), &[1.0]);
        assert_eq!(
            Weights::Analytic(vec![1.0, f64::NAN]).select_rows(&[0, 1]),
            Err(SoError::NonFiniteInput {
                name: "weights".to_owned(),
                index: 1,
            })
        );
        // Non-ascending / duplicate slices also flag has_interior_omission.
        assert!(MissingPolicy::has_interior_omission(&[1, 1]));
        assert!(MissingPolicy::has_interior_omission(&[2, 1]));
    }

    #[test]
    fn missing_policy_estimation_gate_listwise_mask_and_interior_gap() {
        // Estimation policy gate rejects Propagate and accepts Raise/Omit.
        assert!(
            MissingPolicy::Raise
                .validate_for_estimation("OlsModel")
                .is_ok()
        );
        assert!(
            MissingPolicy::Omit
                .validate_for_estimation("OlsModel")
                .is_ok()
        );
        assert!(matches!(
            MissingPolicy::Propagate.validate_for_estimation("OlsModel"),
            Err(SoError::InvalidInput(_))
        ));

        let y = [1.0, f64::NAN, 3.0, 4.0, 5.0];
        let x = [10.0, 20.0, 30.0, f64::NAN, 50.0];
        let kept = MissingPolicy::Omit
            .listwise_kept_rows(5, &[("y", &y), ("x", &x)])
            .expect("omit kept");
        assert_eq!(kept, vec![0, 2, 4]);
        assert!(MissingPolicy::has_interior_omission(&kept));
        assert!(!MissingPolicy::has_interior_omission(&[2, 3, 4]));
        assert!(!MissingPolicy::has_interior_omission(&[0, 1, 2]));
        assert!(!MissingPolicy::has_interior_omission(&[]));
        assert!(!MissingPolicy::has_interior_omission(&[3]));

        // Raise fails on NaN; Propagate fails with InvalidInput when all finite/NaN.
        assert_eq!(
            MissingPolicy::Raise.listwise_kept_rows(5, &[("y", &y), ("x", &x)]),
            Err(SoError::NonFiniteInput {
                name: "y".to_owned(),
                index: 1,
            })
        );
        assert!(matches!(
            MissingPolicy::Propagate.listwise_kept_rows(5, &[("y", &y), ("x", &x)]),
            Err(SoError::InvalidInput(_))
        ));

        // ±Inf ALWAYS returns NonFiniteInput under ALL 3 policies even when another column is NaN on that row.
        let y_nan = [1.0, f64::NAN, 3.0];
        let x_inf = [2.0, f64::INFINITY, 4.0];
        let x_ninf = [2.0, f64::NEG_INFINITY, 4.0];
        for policy in [
            MissingPolicy::Raise,
            MissingPolicy::Omit,
            MissingPolicy::Propagate,
        ] {
            assert_eq!(
                policy.listwise_kept_rows(3, &[("y", &y_nan), ("x", &x_inf)]),
                Err(SoError::NonFiniteInput {
                    name: "x".to_owned(),
                    index: 1,
                })
            );
            assert_eq!(
                policy.listwise_kept_rows(3, &[("y", &y_nan), ("x", &x_ninf)]),
                Err(SoError::NonFiniteInput {
                    name: "x".to_owned(),
                    index: 1,
                })
            );
        }

        // Empty retained sample under Omit fails with InsufficientObservations.
        assert!(matches!(
            MissingPolicy::Omit.listwise_kept_rows(2, &[("y", &[f64::NAN, f64::NAN])]),
            Err(SoError::InsufficientObservations { .. })
        ));
        assert!(matches!(
            MissingPolicy::Omit.listwise_kept_rows(0, &[("y", &[])]),
            Err(SoError::InsufficientObservations { .. })
        ));
        assert!(matches!(
            MissingPolicy::Omit.listwise_kept_rows(3, &[("y", &[1.0, 2.0])]),
            Err(SoError::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
    }
}
