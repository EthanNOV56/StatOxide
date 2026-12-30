//! Pure-Rust nuisance learners, CART decision trees, Honest Random Forests,
//! Generalized Random Forests (Regression, Quantile, Causal, IV), and 256-bin
//! Histogram GBDT for StatOxide.
//!
//! `so-learners` lives in the `domain` tier and is 100% pure Rust + Rayon with
//! zero C/C++ ML FFI dependencies, `#![forbid(unsafe_code)]`, and zero panics in
//! library code.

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

pub(crate) mod arbor;
pub mod forest;
pub mod gbdt;
pub mod grf;
pub mod isotonic;
pub mod linear_learners;
pub mod shap;
pub mod survival_gbdt;
pub mod traits;
pub mod tree;
pub(crate) mod utils;

pub use forest::{
    ForestConfig, RandomForestClassifier, RandomForestClassifierFactory, RandomForestRegressor,
    RandomForestRegressorFactory, SparseForestWeights,
};
pub use gbdt::{
    GbdtConfig, GbdtConfigBuilder, GbdtLoss, HistGbdtClassifier, HistGbdtClassifierFactory,
    HistGbdtRegressor, HistGbdtRegressorFactory,
};
pub use grf::{
    GrfCausalForest, GrfConfig, GrfIvForest, GrfPrediction, GrfQuantileForest, GrfRegressionForest,
};
pub use isotonic::{
    IsotonicCalibrator, IsotonicConfig, IsotonicConfigBuilder, IsotonicDirection,
    IsotonicOutOfBounds, IsotonicRegression,
};
pub use linear_learners::{
    ElasticNetLearner, FittedElasticNet, FittedPenalizedLogit, FittedRidge,
    FittedSplineGamClassifier, FittedSplineGamRegressor, PenalizedLogitLearner, RidgeLearner,
    SplineBasisKind, SplineGamLearner,
};
pub use shap::{
    InterventionalTreeShapExplainer, TreeShapAlgorithm, TreeShapExplainer, TreeShapInteractions,
    TreeShapValues,
};
pub use survival_gbdt::{
    HistGbdtSurvival, SurvivalAftDist, SurvivalGbdtConfig, SurvivalGbdtConfigBuilder,
    SurvivalGbdtLoss, SurvivalTieMethod,
};
pub use traits::{ClassifierFactory, LearnerSpec, Predictor, ProbPredictor, RegressorFactory};
pub use tree::{
    DecisionTreeClassifier, DecisionTreeClassifierFactory, DecisionTreeRegressor,
    DecisionTreeRegressorFactory, TreeConfig, TreeCriterion, TreeNode,
};

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_wave_a5;
