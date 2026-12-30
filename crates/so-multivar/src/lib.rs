//! Pure-Rust multivariate analysis, dimension reduction, exploratory factor analysis,
//! lavaan-style Structural Equation Modeling (SEM), multivariate inference, Gaussian mixture
//! models, high-dimensional covariance/precision estimation, elliptical/Archimedean/vine copulas,
//! extreme value theory (EVT), Aitchison compositional data analysis (CoDA), latent class/profile
//! analysis (LCA/LPA), correspondence analysis (CA/MCA), and multidimensional scaling (MDS)
//! for StatOxide.
//!
//! `so-multivar` sits in the `domain` tier and builds strictly on StatOxide `kernel` crates
//! (`so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`) plus whitelisted `so-stats`,
//! with `#![forbid(unsafe_code)]`, zero direct `libm` dependencies, and zero panics
//! in non-test library code.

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

pub mod coda;
pub mod copula;
pub mod correspondence;
pub mod evt;
pub mod ica;
pub mod inference;
pub mod irt;
pub mod latent_class;
pub mod mds;
pub mod pca;
pub mod pls;
pub mod polychoric;
pub mod sem;
pub mod sem_ext;
pub(crate) mod utils;

pub use coda::{
    CompositionalPredictorFit, CompositionalRegressionFit, IlrBasis, aitchison_center,
    aitchison_distance, alr, closure, clr, compositional_predictor_regression,
    compositional_regression, ilr, ilr_basis_matrix, inv_alr, inv_clr, inv_ilr,
    replace_zeros_multiplicative, variation_matrix,
};
pub use copula::{
    BivariateCopula, BivariateCopulaFamily, GaussianCopula, StudentTCopula, VineCopula,
    VineCriterion, VineStructure, pseudo_observations,
};
pub use correspondence::{CaFit, CorrespondenceAnalysis, McaFit, McaMethod};
pub use evt::{
    EvtMethod, GevFit, GpdFit, MeanResidualLifePoint, ReturnLevelResult, TailIndexEstimate,
    hill_estimator, mean_residual_life, pickands_estimator,
};
pub use ica::{FastIca, FastIcaConfig, IcaAlgorithm, IcaFun};
pub use inference::{
    BoxMResult, GaussianMixture, GmmConfig, GmmCovType, GmmFitEvaluation, GraphicalLassoResult,
    HenzeZirklerResult, HotellingResult, LdaModel, LowOverlapPolicy, LowRankLedoitWolfResult,
    ManovaResult, ManovaStat, MardiaTestResult, QdaModel, ShrinkageCovResult, box_m_test, ewma_cov,
    graphical_lasso, henze_zirkler_test, hotelling_t2_1samp, hotelling_t2_2samp, ledoit_wolf_cov,
    ledoit_wolf_cov_low_rank, ledoit_wolf_cov_low_rank_with_ddof, ledoit_wolf_cov_pairwise_nan,
    ledoit_wolf_cov_pairwise_nan_with_options, ledoit_wolf_cov_with_ddof, manova,
    mardia_normality_test, oas_cov, sample_cov_low_rank,
};
pub use irt::{
    DifType, EtsDifFlag, ItemFitSChi2, ItemType, LrDifRow, M2FitResult, MantelHaenszelDifRow,
    MirtAlgorithm, MirtConfig, MirtFit, MirtItemParams, MirtModel, PersonScoreResult, lr_dif,
    mantel_haenszel_dif,
};
pub use latent_class::{
    BlrtResult, LcaConfig, LcaConfigBuilder, LcaFit, LcaModel, LpaConfig, LpaConfigBuilder,
    LpaCovProfile, LpaFit, LpaModel,
};
pub use mds::{Mds, MdsConfig, MdsConfigBuilder, MdsFit, MdsMethod, MdsTieHandling};
pub use pca::{
    CanonicalTest, Cca, FactorAnalysis, FactorAnalysisConfig, FactorMethod, FactorRotation,
    FactorScoreMethod, Pca, PcaConfig, ProbabilisticPca, RandomizedPca, SparsePca,
};
pub use pls::PlsRegression;
pub use polychoric::{
    PolychoricMatrixResult, PolychoricResult, PolyserialResult, bivariate_normal_cdf,
    polychoric_corr, polychoric_matrix, polychoric_matrix_from_mat, polyserial_corr,
    tetrachoric_corr,
};
pub use sem::{
    ModificationIndex, SemConfig, SemEstimator, SemFit, SemFitIndices, SemFormula, SemMissing,
    SemModel, SemModelSpec, SemOperator, SemParamEstimate, SemSeKind, SemTerm,
};
pub use sem_ext::{FimlSemFit, WlsmvSemFit, fit_fiml, fit_wlsmv};

#[cfg(test)]
mod tests;
