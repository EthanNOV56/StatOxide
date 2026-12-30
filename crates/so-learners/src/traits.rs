//! Unified object-safe predictor and learner factory traits for pure-Rust ML,
//! DoubleML/EconML nuisance estimation, and zero-dependency Python callback bridging.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_probability};
use so_linalg::MatRef;

use crate::forest::{ForestConfig, RandomForestClassifierFactory, RandomForestRegressorFactory};
use crate::gbdt::{GbdtConfig, GbdtLoss, HistGbdtClassifierFactory, HistGbdtRegressorFactory};
use crate::linear_learners::{
    ElasticNetLearner, PenalizedLogitLearner, RidgeLearner, SplineGamLearner,
};
use crate::tree::{
    DecisionTreeClassifierFactory, DecisionTreeRegressorFactory, TreeConfig, TreeCriterion,
};

/// Fitted continuous-response predictor (`Send + Sync`, object-safe).
///
/// Consumed directly by downstream orthogonal causal estimators (`so-causal`) and
/// returned by [`RegressorFactory::fit`].
pub trait Predictor: Send + Sync {
    /// Predict continuous outcomes for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite input entries.
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>>;
}

/// Fitted binary probability predictor (`Send + Sync`, object-safe).
///
/// Every implementation guarantees returned probabilities lie safely within
/// `[1e-12, 1.0 - 1e-12]` so downstream propensity weights and log-likelihoods
/// remain finite and numerically stable.
pub trait ProbPredictor: Send + Sync {
    /// Predict positive-class probabilities $\hat{P}(Y = 1 \mid X)$ for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite input entries.
    fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>>;

    /// Predict binary class labels (`0` or `1`) by thresholding [`Self::predict_proba`] at `threshold`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `threshold` is outside `[0, 1]` or prediction fails.
    fn predict_class(&self, x: MatRef<'_, f64>, threshold: f64) -> SoResult<Vec<u8>> {
        validate_probability("ProbPredictor::predict_class threshold", threshold)?;
        let probs = self.predict_proba(x)?;
        Ok(probs
            .into_iter()
            .map(|p| u8::from(p >= threshold))
            .collect())
    }
}

/// Object-safe deterministic regression learner factory (`Send + Sync`).
///
/// Enables `so-causal` DoubleML/EconML engines to cross-fit arbitrary pure-Rust
/// nuisance models and allows `so-py` to inject Python estimators via a thin
/// adapter without coupling `so-learners` or `so-causal` to Python.
pub trait RegressorFactory: Send + Sync {
    /// Fit a regression predictor on `(x, y)` with optional observation `weights` and deterministic `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, dimensions, weights, or hyperparameters.
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn Predictor>>;
}

/// Object-safe deterministic binary classification learner factory (`Send + Sync`).
pub trait ClassifierFactory: Send + Sync {
    /// Fit a binary probability predictor on `(x, y)` with optional observation `weights` and deterministic `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, dimensions, targets outside `[0, 1]`, or hyperparameters.
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn ProbPredictor>>;
}

/// Declarative specification of built-in pure-Rust nuisance learners with zero-boilerplate
/// constructors for Rust users and `so-causal` pipelines.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum LearnerSpec {
    /// Cross-validated (or fixed-$\lambda$) SVD Ridge regressor.
    RidgeCv(RidgeLearner),
    /// Cross-validated (or fixed-$\lambda$) ElasticNet / Lasso regressor.
    ElasticNetCv(ElasticNetLearner),
    /// L1/L2 penalized logistic classifier (proximal Newton + CD).
    PenalizedLogit(PenalizedLogitLearner),
    /// Natural cubic or B-spline additive GAM learner (supports regression & classification).
    SplineGam(SplineGamLearner),
    /// Single exact CART decision tree (regression or classification).
    DecisionTree(TreeConfig),
    /// Breiman bagged / subsampled Random Forest.
    RandomForest(ForestConfig),
    /// Athey–Imbens Honest Subsampled Random Forest (`honesty = true`).
    HonestForest(ForestConfig),
    /// 256-bin leaf-wise Histogram Gradient Boosted Decision Trees.
    HistGbdt(GbdtConfig),
}

impl LearnerSpec {
    /// Default SVD Ridge regression with analytic GCV penalty selection.
    #[must_use]
    pub fn ridge_cv() -> Self {
        Self::RidgeCv(RidgeLearner::default())
    }

    /// Default K-fold CV ElasticNet regressor with L1/L2 mixing ratio `alpha`.
    #[must_use]
    pub fn elastic_net_cv(alpha: f64) -> Self {
        Self::ElasticNetCv(ElasticNetLearner {
            alpha,
            ..ElasticNetLearner::default()
        })
    }

    /// Default K-fold CV Lasso regressor (`alpha = 1.0`).
    #[must_use]
    pub fn lasso_cv() -> Self {
        Self::elastic_net_cv(1.0)
    }

    /// Default penalized logistic classifier with CV-selected $\lambda$ and mixing `alpha`.
    #[must_use]
    pub fn penalized_logit(alpha: f64) -> Self {
        Self::PenalizedLogit(PenalizedLogitLearner {
            alpha,
            ..PenalizedLogitLearner::default()
        })
    }

    /// Default spline additive GAM learner (P-spline / natural spline).
    #[must_use]
    pub fn spline_gam() -> Self {
        Self::SplineGam(SplineGamLearner::default())
    }

    /// Default CART decision tree with specified `max_depth`.
    #[must_use]
    pub fn decision_tree(max_depth: usize) -> Self {
        Self::DecisionTree(TreeConfig {
            max_depth,
            ..TreeConfig::default()
        })
    }

    /// Default Breiman Random Forest with `n_trees` trees.
    #[must_use]
    pub fn random_forest(n_trees: usize) -> Self {
        Self::RandomForest(ForestConfig {
            n_trees,
            ..ForestConfig::default()
        })
    }

    /// Default Athey–Imbens Honest Subsampled Forest with `n_trees` trees.
    #[must_use]
    pub fn honest_forest(n_trees: usize) -> Self {
        Self::HonestForest(ForestConfig::honest(n_trees))
    }

    /// Default 256-bin Histogram GBDT with `n_estimators` boosting rounds.
    #[must_use]
    pub fn hist_gbdt(n_estimators: usize) -> Self {
        Self::HistGbdt(GbdtConfig {
            n_estimators,
            ..GbdtConfig::default()
        })
    }

    /// Build a boxed [`RegressorFactory`] from this learner specification.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for classification-only learners
    /// (such as [`Self::PenalizedLogit`] or `HistGbdt` configured with [`GbdtLoss::LogLoss`]).
    pub fn into_regressor(&self) -> SoResult<Box<dyn RegressorFactory>> {
        match self {
            Self::RidgeCv(cfg) => Ok(Box::new(cfg.clone())),
            Self::ElasticNetCv(cfg) => Ok(Box::new(cfg.clone())),
            Self::PenalizedLogit(_) => Err(SoError::UnsupportedOperation(
                "LearnerSpec::PenalizedLogit is a binary classifier and cannot be used as a regressor"
                    .to_owned(),
            )),
            Self::SplineGam(cfg) => Ok(Box::new(cfg.clone())),
            Self::DecisionTree(cfg) => {
                let mut reg_cfg = cfg.clone();
                reg_cfg.criterion = TreeCriterion::Mse;
                Ok(Box::new(DecisionTreeRegressorFactory::new(reg_cfg)))
            }
            Self::RandomForest(cfg) => {
                let mut reg_cfg = cfg.clone();
                reg_cfg.criterion = TreeCriterion::Mse;
                Ok(Box::new(RandomForestRegressorFactory::new(reg_cfg)))
            }
            Self::HonestForest(cfg) => {
                let mut reg_cfg = cfg.clone();
                reg_cfg.honesty = true;
                reg_cfg.criterion = TreeCriterion::Mse;
                Ok(Box::new(RandomForestRegressorFactory::new(reg_cfg)))
            }
            Self::HistGbdt(cfg) => {
                if matches!(
                    cfg.loss,
                    GbdtLoss::LogLoss | GbdtLoss::MulticlassSoftmax { .. }
                ) {
                    return Err(SoError::UnsupportedOperation(
                        "LearnerSpec::HistGbdt with LogLoss or MulticlassSoftmax is a classifier; use a regression loss for into_regressor()"
                            .to_owned(),
                    ));
                }
                Ok(Box::new(HistGbdtRegressorFactory::new(cfg.clone())))
            }
        }
    }

    /// Build a boxed [`ClassifierFactory`] from this learner specification.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for continuous-only learners
    /// ([`Self::RidgeCv`], [`Self::ElasticNetCv`]).
    pub fn into_classifier(&self) -> SoResult<Box<dyn ClassifierFactory>> {
        match self {
            Self::RidgeCv(_) | Self::ElasticNetCv(_) => Err(SoError::UnsupportedOperation(
                "RidgeCv and ElasticNetCv are continuous regressors; use PenalizedLogit, SplineGam, RandomForest, HonestForest, or HistGbdt for binary classification"
                    .to_owned(),
            )),
            Self::PenalizedLogit(cfg) => Ok(Box::new(cfg.clone())),
            Self::SplineGam(cfg) => Ok(Box::new(cfg.clone())),
            Self::DecisionTree(cfg) => {
                let mut cls_cfg = cfg.clone();
                if matches!(cls_cfg.criterion, TreeCriterion::Mse) {
                    cls_cfg.criterion = TreeCriterion::Gini;
                }
                Ok(Box::new(DecisionTreeClassifierFactory::new(cls_cfg)))
            }
            Self::RandomForest(cfg) => {
                let mut cls_cfg = cfg.clone();
                if matches!(cls_cfg.criterion, TreeCriterion::Mse) {
                    cls_cfg.criterion = TreeCriterion::Gini;
                }
                Ok(Box::new(RandomForestClassifierFactory::new(cls_cfg)))
            }
            Self::HonestForest(cfg) => {
                let mut cls_cfg = cfg.clone();
                cls_cfg.honesty = true;
                if matches!(cls_cfg.criterion, TreeCriterion::Mse) {
                    cls_cfg.criterion = TreeCriterion::Gini;
                }
                Ok(Box::new(RandomForestClassifierFactory::new(cls_cfg)))
            }
            Self::HistGbdt(cfg) => {
                let mut cls_cfg = cfg.clone();
                cls_cfg.loss = GbdtLoss::LogLoss;
                Ok(Box::new(HistGbdtClassifierFactory::new(cls_cfg)))
            }
        }
    }
}
