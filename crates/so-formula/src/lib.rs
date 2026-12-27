//! Pure-Rust Wilkinson–Rogers formula compiler, categorical contrast coding,
//! B-spline and natural cubic spline basis constructors, and stateful design matrix
//! materializer for StatOxide.
//!
//! `so-formula` parses classical Wilkinson–Rogers formulas (`+`, `-`, `*`, `/`, `:`, `^`, `.`),
//! inline arithmetic `I(...)`, statistical transforms (`log`, `exp`, `sqrt`, `abs`, `center`,
//! `scale`, `poly`, `C`, `bs`, `ns`, `offset`, `L`, `D`), econometric multi-part fixed-effects
//! and instrumental-variables specifications (`| fe1 + fe2 | (endog ~ z1 + z2)`), and
//! `lme4`-style mixed-effects terms (`(1 + x | g)`, `(1 + x || g)`, `(1 | g1/g2)`).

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

pub mod ast;
pub mod contrasts;
pub mod dual;
pub mod matrix;
pub mod parser;
pub mod splines;

pub use ast::{
    ArithExpr, ArithOp, ContrastRef, ContrastSpec, Factor, FixedEffectTerm, Formula, IndicatorSpec,
    IvSpec, MultiFormula, MultiFormulaSpec, RandomEffectTerm, SunAbSpec, Term, UnaryArithOp,
};
pub use contrasts::{ContrastKind, contrast_column_names, contrast_matrix};
pub use dual::DualDesignEval;
pub use matrix::{
    CategoricalState, DesignMatrix, EncodedBlock, EncodedCategorical, EncodedFactor,
    EncodedFixedEffect, EncodedRandomEffect, EncodedTerm, FittedTransform, FormulaEncoding,
    IndicatorState, PolyState, RandomEffectSpec, SunAbCell, SunAbMetadata, SunAbState, SunAbTarget,
};
pub use splines::{BSplineBasis, NaturalSplineBasis};
