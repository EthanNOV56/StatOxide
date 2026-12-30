//! Mixed-effects models (`LmmModel` & `GlmmModel`), structured random-effects covariances
//! (`RandomCovStructure`), and random-effects PCA singularity diagnostics (`RePcaReport`).

pub mod cov;
pub mod glmm;
pub mod lmm;
pub mod repca;

pub use cov::RandomCovStructure;
pub use glmm::{
    GlmmApprox, GlmmConfig, GlmmConfigBuilder, GlmmFamily, GlmmFit, GlmmModel, GlmmRandomTerm,
    GlmmSpec, GlmmSpecBuilder,
};
pub use lmm::{LmmConfig, LmmConfigBuilder, LmmFit, LmmModel, LmmSpec, LmmSpecBuilder};
pub use repca::{DEFAULT_REPCA_TOL, RePcaReport, compute_re_pca};
