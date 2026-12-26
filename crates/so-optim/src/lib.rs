//! Pure-Rust numerical optimization kernel for StatOxide.
//!
//! `so-optim` supplies the complete solver backbone shared across classical MLE,
//! GLM/GEE, Robust & Quantile Regression, MixedLM, GARCH, State-Space/ARIMA,
//! Synthetic Control, Survival Cox/AFT, SEM, Copulas, Penalized Lasso/ElasticNet,
//! and Bayesian MAP/Pathfinder:
//!
//! - [`traits`]: Unified objective traits (`ScalarObjective`, `DiffObjective`,
//!   `TwiceDiffObjective`), box constraints (`Bounds`), solver configs/results,
//!   and central-difference / Richardson finite-difference wrappers.
//! - [`root1d`]: 1D Brent–Dekker root finding, Brent parabolic/golden-section
//!   minimization, and golden-section search.
//! - [`line_search`]: Strong Wolfe (Nocedal & Wright Algorithms 3.5–3.6) and
//!   projected Armijo backtracking line search.
//! - [`simplex`]: Derivative-free Nelder–Mead (Gao–Han 2012 adaptive parameters)
//!   and Powell's conjugate direction-set method.
//! - [`lbfgs`]: Dense BFGS, cyclic zero-allocation L-BFGS, and box-constrained
//!   L-BFGS-B (Byrd–Lu–Nocedal–Zhu generalized Cauchy point + Woodbury subspace solve).
//! - [`newton`]: Trust-Region Newton-CG (Steihaug–Toint truncated CG) and
//!   Levenberg–Marquardt nonlinear least squares (Nielsen damping + QR-augmented solves).
//! - [`irls`]: Generic QR-based step-halving IRLS engine (`ColPivQrSolver` on $\sqrt{W} X$).
//! - [`proximal`]: Weighted ElasticNet coordinate descent with Tibshirani sequential
//!   strong rules and warm-start paths, plus Beck–Teboulle FISTA with adaptive restart
//!   and exact Duchi $O(p \log p)$ simplex projection.
//! - [`ipm`]: Mehrotra predictor-corrector primal-dual interior-point methods for
//!   LP, Quantile Regression LP (Portnoy–Koenker bounded dual), and Convex QP.
//! - [`admm_qp`]: Over-relaxed Woodbury-ADMM solver for composite convex QPs with
//!   low-rank-plus-diagonal curvature, separable $L_1$ center regularization, box
//!   bounds, and linear band constraints.
//! - [`log_barrier_qp`]: Dyadic-equilibrated Spinu damped Newton + Roncalli CCD
//!   solver for strictly convex quadratic-plus-log-barrier problems on $\mathbb{R}^n_{>0}$.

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

pub mod admm_qp;
pub mod ipm;
pub mod irls;
pub mod lbfgs;
pub mod line_search;
pub mod log_barrier_qp;
pub mod newton;
pub mod proximal;
pub mod root1d;
pub mod simplex;
pub mod traits;

pub use admm_qp::{AdmmQpConfig, AdmmQpResult, AdmmWarmStart, solve_woodbury_admm_qp};
pub use ipm::{
    IpmConfig, LpResult, QpResult, QuantileLpResult, solve_lp, solve_qp, solve_quantile_lp,
};
pub use irls::{IrlsConfig, IrlsModel, IrlsResult, solve_irls};
pub use lbfgs::{LbfgsConfig, minimize_bfgs, minimize_lbfgs, minimize_lbfgs_b};
pub use line_search::{
    ArmijoConfig, LineSearchPoint, LineSearchResult, WolfeConfig, armijo_backtracking,
    strong_wolfe_line_search,
};
pub use log_barrier_qp::{LogBarrierQpConfig, LogBarrierQpResult, solve_log_barrier_qp};
pub use newton::{
    LeastSquaresObjective, LevenbergMarquardtConfig, TrustRegionConfig,
    minimize_levenberg_marquardt, minimize_trust_region_ncg,
};
pub use proximal::{
    CenteredGramStats, CoordinateDescentConfig, ElasticNetPathResult, ElasticNetResult,
    FistaConfig, GramAccumulator, GramSufficientStats, StandardizedColumns, ValidatedGram,
    center_gram_sufficient_stats, compute_gram_lambda_max, compute_lambda_max, log_lambda_grid,
    minimize_fista, project_box_simplex, project_box_simplex_in_place, project_simplex,
    project_simplex_in_place, solve_elastic_net_cd, solve_elastic_net_gram_cd,
    solve_elastic_net_gram_path, solve_elastic_net_path, solve_non_negative_gram_ridge_active_set,
    standardize_columns, unscale_elastic_net,
};
pub use root1d::{
    brent_min, brent_min_try, brent_root, brent_root_try, golden_section_min,
    golden_section_min_try,
};
pub use simplex::{NelderMeadConfig, PowellConfig, nelder_mead, powell};
pub use traits::{
    Bounds, DiffObjective, FiniteDiffObjective, OptimConfig, OptimResult, OptimStatus,
    ScalarObjective, TwiceDiffObjective,
};
