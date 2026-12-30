//! Pure-Rust spatial econometrics, exploratory spatial data analysis (ESDA),
//! geographically weighted regression (GWR/MGWR), geostatistics, and 2D FEM SPDE Matérn
//! fields for **StatOxide** (`spdep` / `spatialreg` / `GWmodel` / `gstat` / `PySAL` parity).
//!
//! `so-spatial` lives in the `domain` tier with `#![forbid(unsafe_code)]`, zero panics in
//! library code, and strictly Tier-0 kernel dependencies only (preserving StatOxide's Tier-2
//! `independent_siblings` DAG):
//!
//! - [`weights`]: CSR [`SpatialWeights`] (`from_grid`, `from_polygons`, `from_knn`,
//!   `from_distance_band`, `from_idw`, `from_csr`), [`WeightStyle`], [`IslandPolicy`],
//!   exact $S_0 / S_1 / S_2$ invariants, and Kolmogorov BFS Ord-similarity detection.
//! - [`logdet`]: [`LogDetMethod`] (`ExactSparseSym` via Ord 1975 + 1-time AMD
//!   `SymbolicSparseCholesky` + `SparseSelInv`, `ExactDenseEig`, Pace–LeSage `Chebyshev`,
//!   Barry–Pace `BarryPaceMc`, plus reserved `ExactSparseLu` seam) and [`spatial_log_det`].
//! - [`esda`]: [`moran_i`], [`local_moran_lisa`] (HH/LH/LL/HL quadrants, L1-resident partial
//!   Fisher–Yates conditional permutations, and local BH-FDR), [`bivariate_moran`],
//!   [`geary_c`], [`getis_ord_g`], [`getis_ord_gi_star`], and [`join_counts`].
//! - [`econometrics`]: [`SlxModel`], [`SarModel`], [`SdmModel`], [`SemModel`], [`SararModel`],
//!   [`SpatialGmModel`] (Kelejian–Prucha 2SLS / GM-Error / GM-Error-Het / GSTSLS), all 5
//!   Anselin LM/RLM diagnostics ([`spatial_lm_tests`]), and LeSage–Pace Direct/Indirect/Total
//!   impacts with exact Fisher Information covariance and AutoInfer 2.0 integration.
//! - [`gwr`]: [`GwrModel`] and multiscale [`MgwrModel`] (Fotheringham et al. 2017 / Yu et al.
//!   2020 backfitting, golden-section AICc/CV, local ENP, da Silva–Fotheringham adjusted
//!   significance thresholds).
//! - [`geostat`]: [`empirical_variogram`] (Matheron & Cressie–Hawkins), [`fit_variogram`]
//!   (`Spherical`, `Exponential`, `Gaussian`, `Matern { nu }`), [`OrdinaryKriging`],
//!   [`UniversalKriging`] (with exact Dubrule LOO-CV shortcut), and 2D triangular-mesh
//!   [`FemSpdeMatern`] GMRF inference.
//! - [`point_process`]: 2D spatial point pattern [`ripley_k`], Besag [`ripley_l`],
//!   unbiased `divisor = "d"` [`pair_correlation_g`], [`EdgeCorrection`], [`RectWindow`],
//!   and Rayon-parallel CSR simulation envelopes with MAD and DCLF tests ([`csr_envelope`]).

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

pub mod econometrics;
pub mod esda;
pub mod geostat;
pub mod gwr;
pub mod logdet;
pub mod point_process;
pub(crate) mod serde_util;
pub mod weights;

pub use econometrics::{
    SarFit, SarModel, SararFit, SararModel, SdmFit, SdmModel, SemFit, SemModel, SlxFit, SlxModel,
    SpatialGmConfig, SpatialGmConfigBuilder, SpatialGmFit, SpatialGmMethod, SpatialGmModel,
    SpatialImpactRow, SpatialImpacts, SpatialLmTests, SpatialMlConfig, SpatialMlConfigBuilder,
    SpatialPredictInput, spatial_lm_tests,
};
pub use esda::{
    EsdaConfig, EsdaConfigBuilder, GearyResult, GetisOrdGResult, GetisOrdLocalResult,
    JoinCountStat, JoinCountsResult, JoinSampling, LisaConfig, LisaConfigBuilder, LisaQuadrant,
    LisaResult, MoranResult, VarianceAssumption, bivariate_moran, geary_c, getis_ord_g,
    getis_ord_gi_star, join_counts, local_moran_lisa, moran_i,
};
pub use geostat::{
    EmpiricalVariogram, FemSpdeMatern, KrigingLooCv, KrigingPrediction, OrdinaryKriging,
    SpdePosterior, TriangularMesh2d, UniversalKriging, VariogramEstimator, VariogramFit,
    VariogramModelKind, empirical_variogram, fit_variogram,
};
pub use gwr::{
    GwrConfig, GwrConfigBuilder, GwrCriterion, GwrFit, GwrKernel, GwrModel, GwrPredictInput,
    GwrSigmaMode, MgwrConfig, MgwrConfigBuilder, MgwrConvergence, MgwrFit, MgwrModel,
};
pub use logdet::{LogDetMethod, LogDetResult, spatial_log_det};
pub use point_process::{
    CsrEnvelopeConfig, CsrEnvelopeResult, CsrEnvelopeSummary, CsrProcessKind, EdgeCorrection,
    PairCorrelationResult, RectWindow, RipleyKResult, RipleyLResult, csr_envelope,
    pair_correlation_g, ripley_k, ripley_l,
};
pub use weights::{Contiguity, IslandPolicy, KnnSymmetry, SpatialWeights, WeightStyle};
