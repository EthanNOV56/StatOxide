"""Mechanical Rust public API & cross-surface parity scanner for StatOxide.

Stdlib-only Python 3.11+ module consumed by `tools/coverage_report.py`.
Scans all non-surface Rust crates declared in `tools/policy.toml` alongside
`crates/statoxide/src/lib.rs`, `crates/so-py/src/*.rs`, `py-statoxide/statoxide/*.pyi`,
`crates/*/benches/*.rs`, Rust tests, and (when present) the optional companion
`r-statoxide` repository.

Enforces a permanent shrinking ratchet on:
  1. Complete non-surface crate re-exports in `crates/statoxide/src/lib.rs`.
  2. Zero `crates/so-py/src/*.rs` <-> `py-statoxide/statoxide/*.pyi` stub drift.
  3. Zero new untracked Rust Tier-A APIs (top-level items or tracked methods)
     missing from `so-py`, and zero stale entries in `TRACKED_PYTHON_TIER_A_GAPS`.
  4. Zero new zero-direct-test Rust-only Tier-A APIs, and zero stale entries in
     `TRACKED_ZERO_TEST_RUST_APIS`.

All emitted paths are strictly relative and OSS-clean.
"""

from __future__ import annotations

import ast
import os
import re
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants, regexes, and Tier A / B / C classification tables
# ---------------------------------------------------------------------------

MATRIX_TAKING_CRATES: tuple[str, ...] = (
    "so-linalg",
    "so-optim",
    "so-infer",
    "so-stats",
    "so-reg",
    "so-panel",
    "so-tsa",
    "so-learners",
    "so-causal",
    "so-survival",
    "so-multivar",
)

EXCLUDED_SO_PY_RS_STEMS: frozenset[str] = frozenset({"lib", "arrow_bridge", "numpy_bridge"})
EXCLUDED_PYI_STEMS: frozenset[str] = frozenset({"__init__", "_core"})

# True zero-copy strided RowMajor MatRef constructors (not copying `mat_from_row_major`).
RE_TRUE_ROW_MAJOR = re.compile(r"\b(?:mat_ref_row_major|from_row_major_slice|RowMajor)\b")
RE_COPY_ROW_MAJOR = re.compile(r"\bmat_from_row_major\b")
RE_COL_MAJOR = re.compile(
    r"\b(?:mat_ref_col_major|from_col_major_slice|ColMajor|Mat::from_fn|Mat::zeros|Mat::try_zeros)\b"
)
RE_RUN_CASE = re.compile(r'\b(?:run_case|bench_case)\s*\(\s*"([^"]+)"')
RE_CFG_TEST = re.compile(r"#\s*\[\s*cfg\s*\([^]]*\btest\b[^]]*\)\s*\]")

# Low-level utility/validator/view/plumbing `pub fn`s classified as Tier C.
TIER_C_FN_EXACT: frozenset[str] = frozenset(
    {
        # so-core validators
        "validate_finite_slice",
        "validate_non_empty",
        "validate_non_negative",
        "validate_positive",
        "validate_probability",
        # so-linalg views, error mapping, config, sizing helpers
        "col_ref_from_slice",
        "col_to_vec",
        "get_global_parallelism",
        "map_error",
        "mat_from_row_major",
        "mat_max_abs",
        "mat_ref_col_major",
        "mat_ref_row_major",
        "mat_to_row_major",
        "max_asymmetry",
        "mirror_lower_to_upper_in_place",
        "nearest_pow2_scale",
        "ordered_q_columns",
        "packed_lower_len",
        "pcg_op_workspace_bytes",
        "scale_upper_col_pow2_in_place",
        "set_global_parallelism",
        "validate_finite_mat",
        # so-autodiff index helpers
        "lower_tri_index",
        "lower_tri_len",
        # so-optim helpers
        "center_gram_sufficient_stats",
        "compute_gram_lambda_max",
        "log_lambda_grid",
        "standardize_columns",
        "unscale_elastic_net",
        # so-formula naming helper
        "contrast_column_names",
        # so-infer internal glue helpers
        "collect_bootstrap_outcomes",
        "draw_time_block_replicate_indices",
        "fill_time_block_indices",
        "finish_inference_from_se",
        # so-reg grid/check helpers
        "check_design_cr0_estimability",
        "default_ridge_lambdas",
    }
)

# Computational enums that own fit/sample/forward/inverse/eval entrypoints (Tier A).
TIER_A_ENUMS: frozenset[str] = frozenset({"Bijector", "BivariateCopula"})

# Result/status/contract enums classified as Tier C (not option/mode Tier B).
TIER_C_ENUMS: frozenset[str] = frozenset(
    {
        "ArithExpr",
        "ArithOp",
        "BootstrapStatus",
        "CheckOutcome",
        "ColumnView",
        "Cr0Estimability",
        "Cr0RestrictionKind",
        "DesignColumn",
        "EvidenceParadigm",
        "Factor",
        "FittedTransform",
        "IdentificationMethod",
        "IdentificationResult",
        "InferenceStatus",
        "MethodEvidence",
        "OptimStatus",
        "OwnedColumn",
        "PolicyNode",
        "PosteriorStatus",
        "ProbExpr",
        "SoError",
        "UnaryArithOp",
    }
)

# Primary computational structs whose names do not end in `Model`/`Estimator`/`Solver`.
TIER_A_STRUCTS_EXACT: frozenset[str] = frozenset(
    {
        # so-core
        "SoRng",
        # so-special
        "Complex64",
        "NeumaierSum",
        # so-linalg
        "CholeskySolver",
        "ColPivQrSolver",
        "EquilibratedCholesky",
        "EquilibratedLu",
        "GenSymEig",
        "HdfeSpec",
        "LowRankPlusDiag",
        "LuSolver",
        "SparseCsc",
        "SvdSolver",
        "SymEigSolver",
        # so-autodiff
        "CompiledGraph",
        "Dual",
        "GraphBuilder",
        "HyperDual",
        # so-optim
        "FiniteDiffObjective",
        "GramAccumulator",
        # so-formula
        "BSplineBasis",
        "Formula",
        "NaturalSplineBasis",
        "PolyState",
        # so-infer
        "BootstrapEstimate",
        "BootstrapJointEstimate",
        "Estimate",
        "PosteriorEstimate",
        "ResamplingPlan",
        "Sample",
        # so-stats
        "Kde1d",
        "KdeNd",
        "WelfordAccumulator",
        # so-reg
        "DebiasedLasso",
        "HeckmanTwoStep",
        "KernelReg",
        "MmEstimator",
        "MultinomialLogit",
        "RecursiveLs",
        "RollingOls",
        "SmoothingSpline",
        # so-panel
        "AugmentedSynth",
        "BorusyakImputation",
        "CallawaySantAnna",
        "DynamicPanelGmm",
        "EventStudy",
        "FamaMacBeth",
        "HonestDidSensitivity",
        "SunAbraham",
        "SyntheticControl",
        "SyntheticDid",
        # so-tsa
        "AutoArima",
        "DccGarch",
        "LocalProjections",
        # so-learners
        "DecisionTreeClassifier",
        "DecisionTreeRegressor",
        "ElasticNetLearner",
        "GrfCausalForest",
        "GrfIvForest",
        "GrfQuantileForest",
        "GrfRegressionForest",
        "HistGbdtClassifier",
        "HistGbdtRegressor",
        "PenalizedLogitLearner",
        "RandomForestClassifier",
        "RandomForestRegressor",
        "RidgeLearner",
        "SplineGamLearner",
        # so-causal
        "AipwEstimator",
        "CausalForestDml",
        "CausalGraph",
        "DmlApo",
        "DmlDid",
        "DmlDidCs",
        "DmlIivm",
        "DmlIrm",
        "DmlPliv",
        "DmlPlr",
        "DmlSsm",
        "DrLearner",
        "IpwEstimator",
        "LinearDml",
        "MatchingEstimator",
        "NonParamDml",
        "PolicyTree",
        "RLearner",
        "SLearner",
        "SparseLinearDml",
        "TLearner",
        "TmleEstimator",
        "XLearner",
        # so-survival
        "AalenJohansen",
        "CoxTimeVarying",
        "FlemingHarrington",
        "KaplanMeier",
        "NelsonAalen",
        # so-multivar
        "Cca",
        "FactorAnalysis",
        "FastIca",
        "GaussianCopula",
        "GaussianMixture",
        "GevFit",
        "GpdFit",
        "Pca",
        "PlsRegression",
        "ProbabilisticPca",
        "RandomizedPca",
        "SparsePca",
        "StudentTCopula",
        "VineCopula",
        # so-bayes
        "CompiledBayesModel",
        "ModelBuilder",
    }
)

TIER_B_STRUCT_SUFFIXES: tuple[str, ...] = ("Config", "Request", "Order", "Spec")
TIER_B_STRUCTS_EXACT: frozenset[str] = frozenset(
    {"Bounds", "IvSpec", "RandomEffectSpec", "SemFormula", "SemTerm", "SystemEquation"}
)

_SO_LINALG_BLAS_PLUMBING: tuple[str, ...] = (
    "accurate_mean",
    "accurate_mean_and_residuals",
    "axpy",
    "cholesky_packed_lower_in_place",
    "column_dot",
    "compensated_dot",
    "compensated_gemv_into",
    "compensated_gemv_t_into",
    "dd_add_with_err",
    "dot",
    "frobenius_inner",
    "frobenius_norm",
    "ger_into",
    "givens_qr_merge_in_place",
    "givens_qr_update_row_in_place",
    "gram_xtwx_with_par",
    "gram_xtx_with_par",
    "group_sum_rows",
    "group_sum_rows_coded",
    "group_sum_slice_coded_into",
    "invert_symmetric_spd",
    "mat_add",
    "mat_axpy_in_place",
    "mat_mul",
    "mat_mul_into",
    "mat_mul_t",
    "mat_scal_in_place",
    "mat_sub",
    "mat_vec_mul",
    "mat_vec_mul_into",
    "mat_vec_update",
    "mean_estimate_parts",
    "neumaier_sum",
    "outer_product",
    "quad_form",
    "solve_lower_in_place",
    "solve_lower_transpose_in_place",
    "solve_lower_tri_mat",
    "solve_spd_cg_op_unpreconditioned_into",
    "solve_upper_in_place",
    "solve_upper_transpose_in_place",
    "sterbenz_anchor",
    "sum_triple_products",
    "symmetrize",
    "symv_into",
    "syr2_into",
    "syr_into",
    "syrk_plus_diag_into",
    "trace",
    "trmm_lower_left_in_place",
    "trmm_lower_lower_in_place",
    "trmm_lower_t_right_in_place",
    "trmv_lower_in_place",
    "trmv_lower_t_in_place",
    "trsv_packed_lower_in_place",
    "trsv_packed_lower_t_in_place",
    "weighted_dot",
    "weighted_l2_norm",
    "xpby",
)

_SO_DIST_AD_VAR_HELPERS: tuple[str, ...] = (
    "bernoulli_logit_logpmf_var",
    "beta_logpdf_var",
    "cauchy_logpdf_var",
    "dirichlet_logpdf_var",
    "exponential_logpdf_var",
    "gamma_logpdf_var",
    "half_normal_logpdf_var",
    "inverse_gamma_logpdf_var",
    "laplace_logpdf_var",
    "lkj_cholesky_logpdf_var",
    "lognormal_logpdf_var",
    "normal_logpdf_var",
    "poisson_log_logpmf_var",
    "student_t_logpdf_var",
)

# Intentional Rust-only kernel plumbing or equivalent-covered aliases (excluded from Python leaks).
INTENTIONAL_RUST_ONLY_PLUMBING: dict[tuple[str, str], str] = {
    # so-core
    ("so-core", "SoRng"): "Rust-only deterministic ChaCha8 RNG (surface APIs accept integer seed)",
    # so-special
    ("so-special", "NeumaierSum"): "Low-level compensated summation accumulator struct",
    # so-autodiff
    ("so-autodiff", "CompiledGraph"): "Rust AD graph runtime (exposed via so-bayes ModelBuilder)",
    ("so-autodiff", "Dual"): "Forward-mode dual number primitive (Rust kernel plumbing)",
    ("so-autodiff", "GraphBuilder"): "Static AD graph builder (exposed via so-bayes ModelBuilder)",
    ("so-autodiff", "HyperDual"): "Second-order hyper-dual primitive (Rust kernel plumbing)",
    ("so-autodiff", "forward_grad"): "Rust closure-based forward-mode AD helper",
    ("so-autodiff", "forward_hessian"): "Rust closure-based forward-mode AD Hessian helper",
    ("so-autodiff", "forward_value_grad_hessian"): "Rust closure-based forward-mode AD helper",
    # so-dist AD graph helpers
    **{
        ("so-dist", fn): "Rust AD graph node helper (exposed via so-bayes ModelBuilder)"
        for fn in _SO_DIST_AD_VAR_HELPERS
    },
    # so-linalg low-level BLAS-1/2/in-place/compensated helpers
    **{
        ("so-linalg", fn): "Low-level BLAS-1/2/in-place/compensated kernel primitive"
        for fn in _SO_LINALG_BLAS_PLUMBING
    },
    # so-optim trait/in-place/streaming plumbing or equivalent `_try` variant
    ("so-optim", "GramAccumulator"): "Streaming Rust Gram sufficient-statistics accumulator",
    ("so-optim", "armijo_backtracking"): "Low-level Rust line-search subroutine",
    ("so-optim", "brent_min"): "Infallible Rust variant; Python exposes fallible `brent_min_try`",
    ("so-optim", "brent_root"): "Infallible Rust variant; Python exposes fallible `brent_root_try`",
    (
        "so-optim",
        "golden_section_min",
    ): "Infallible Rust variant; Python exposes fallible `golden_section_min_try`",
    (
        "so-optim",
        "project_box_simplex_in_place",
    ): "In-place mutating variant of project_box_simplex",
    ("so-optim", "project_simplex_in_place"): "In-place mutating variant of project_simplex",
    ("so-optim", "solve_irls"): "Generic Rust `IrlsModel` trait solver (exposed via GLM/GEE)",
    ("so-optim", "strong_wolfe_line_search"): "Low-level Rust line-search subroutine",
    # so-infer chain/slice helpers covered via so-bayes / Estimate handles
    ("so-infer", "bca_ci_endpoints"): "Internal BCa helper (exposed via `BootstrapEstimate.ci`)",
    ("so-infer", "ess_bulk_chains"): "Chain helper exposed via `so.bayes.ess_bulk`",
    ("so-infer", "ess_tail_chains"): "Chain helper exposed via `so.bayes.ess_tail`",
    ("so-infer", "eti_samples"): "Flat-slice helper exposed via `so.bayes.eti`",
    ("so-infer", "hac_kernel_weight"): "Scalar HAC kernel weight evaluator",
    ("so-infer", "hdi_samples"): "Flat-slice helper exposed via `so.bayes.hdi`",
    ("so-infer", "mcse_mean_chains"): "Chain helper exposed via `so.bayes.mcse_mean`",
    ("so-infer", "mcse_sd_chains"): "Chain helper exposed via `so.bayes.mcse_sd`",
    ("so-infer", "r_hat_chains"): "Chain helper exposed via `so.bayes.r_hat`",
    # so-stats closure-taking / in-place / duplicate-alias helpers
    ("so-stats", "WelfordAccumulator"): "Streaming Rust scalar accumulator struct",
    ("so-stats", "bootstrap_subgroup_with_plan"): "Generic Rust closure-taking subgroup bootstrap",
    ("so-stats", "bootstrap_with_plan"): "Generic Rust closure-taking bootstrap producer",
    ("so-stats", "pearson_corr"): "Scalar-only alias; Python & R expose `pearson_r`",
    ("so-stats", "rank_data_into"): "In-place mutating buffer variant of `rank_data`",
    ("so-stats", "spearman_corr"): "Scalar-only alias; Python & R expose `spearman_r`",
    # so-tsa closure-taking helper
    ("so-tsa", "bootstrap_ts_with_plan"): "Generic Rust closure-taking time-series bootstrap",
    # so-survival alias covered by weighted_logrank_test
    (
        "so-survival",
        "logrank_test",
    ): "Unweighted wrapper; Python delegates to `weighted_logrank_test`",
    # so-bayes wrappers covered by zero-copy `*_matrix` / `*_configured`
    ("so-bayes", "ess_bulk"): "Vec<Vec<f64>> wrapper; Python calls zero-copy `ess_bulk_matrix`",
    ("so-bayes", "ess_tail"): "Vec<Vec<f64>> wrapper; Python calls zero-copy `ess_tail_matrix`",
    (
        "so-bayes",
        "hierarchical_normal_model",
    ): "Default-config wrapper; Python calls `hierarchical_normal_model_configured`",
    ("so-bayes", "mcse_mean"): "Vec<Vec<f64>> wrapper; Python calls zero-copy `mcse_mean_matrix`",
    ("so-bayes", "mcse_sd"): "Vec<Vec<f64>> wrapper; Python calls zero-copy `mcse_sd_matrix`",
    ("so-bayes", "r_hat"): "Vec<Vec<f64>> wrapper; Python calls zero-copy `r_hat_matrix`",
}

# Subset of `INTENTIONAL_RUST_ONLY_PLUMBING` covered in Python under an equivalent entrypoint.
EQUIVALENT_COVERED_IN_PY: frozenset[tuple[str, str]] = frozenset(
    {
        ("so-bayes", "ess_bulk"),
        ("so-bayes", "ess_tail"),
        ("so-bayes", "hierarchical_normal_model"),
        ("so-bayes", "mcse_mean"),
        ("so-bayes", "mcse_sd"),
        ("so-bayes", "r_hat"),
        ("so-infer", "bca_ci_endpoints"),
        ("so-infer", "ess_bulk_chains"),
        ("so-infer", "ess_tail_chains"),
        ("so-infer", "eti_samples"),
        ("so-infer", "hdi_samples"),
        ("so-infer", "mcse_mean_chains"),
        ("so-infer", "mcse_sd_chains"),
        ("so-infer", "r_hat_chains"),
        ("so-optim", "brent_min"),
        ("so-optim", "brent_root"),
        ("so-optim", "golden_section_min"),
        ("so-optim", "project_simplex_in_place"),
        ("so-stats", "pearson_corr"),
        ("so-stats", "rank_data_into"),
        ("so-stats", "spearman_corr"),
        ("so-survival", "logrank_test"),
    }
)

# High-value Tier-A methods on structs already bound in `so-py` monitored for surface parity.
TRACKED_TIER_A_METHODS: tuple[tuple[str, str, str, str], ...] = (
    (
        "so-learners",
        "GrfCausalForest",
        "fit_with_nuisance",
        "GRF Causal Forest with caller-supplied custom nuisance learners",
    ),
    ("so-linalg", "SparseCsc", "spmv", "Sparse CSC matrix-vector product"),
    ("so-linalg", "SymEigSolver", "inv_sqrt_psd", "Symmetric PSD inverse square root A^{-1/2}"),
    ("so-linalg", "SymEigSolver", "nearest_psd", "Higham nearest-PSD matrix projection"),
    ("so-linalg", "SymEigSolver", "psd_pinv_with_rank", "Symmetric PSD pseudoinverse + rank"),
    ("so-multivar", "BivariateCopula", "h_func", "Conditional copula h-function C(u|v)"),
    ("so-multivar", "BivariateCopula", "h_inv", "Inverse conditional copula h^{-1}(u|v)"),
    (
        "so-multivar",
        "GaussianMixture",
        "score_samples",
        "Per-observation GMM log-likelihood vector",
    ),
    ("so-multivar", "PlsRegression", "transform_y", "Project response matrix Y onto PLS scores"),
    (
        "so-panel",
        "FeOlsModel",
        "fit_multi",
        "Multi-outcome HDFE FE-OLS reusing demeaning + QR across outcomes",
    ),
    (
        "so-panel",
        "PreparedFeOls",
        "fit_outcome",
        "Prepared HDFE design -> full FeOlsFit on new outcome",
    ),
    (
        "so-reg",
        "RidgeModel",
        "fit_cv_with_options",
        "Ridge GCV/LOOCV with non_negative option",
    ),
    ("so-reg", "RidgeModel", "fit_non_negative", "Non-negative Ridge regression (active-set)"),
    (
        "so-reg",
        "RollingOls",
        "fit_with_config",
        "Rolling OLS with weights, MissingPolicy::Omit, and min_n_obs",
    ),
    (
        "so-survival",
        "KaplanMeierFit",
        "life_table",
        "Full actuarial life table (at_risk, events, censored, survival, SE, CI)",
    ),
)

# Audited pinned/indirect external oracles for Rust-only Tier-A APIs (informational audit).
PINNED_EXTERNAL_ORACLES: dict[tuple[str, str], str] = {
    (
        "so-infer",
        "hac_mean_test",
    ): "Pinned R `sandwich::NeweyWest` oracle in `crates/statoxide/tests/issues_6_to_8_downstream.rs`",
    (
        "so-linalg",
        "gram_xtx",
    ): "Covered in `crates/so-linalg/tests/ecosystem_linalg.rs`",
    (
        "so-multivar",
        "ewma_cov",
    ): "Pinned pandas EWMA oracle in `crates/statoxide/tests/issues_6_to_8_downstream.rs`",
    (
        "so-optim",
        "solve_elastic_net_gram_cd",
    ): "Pinned sklearn ElasticNet oracle in `crates/statoxide/tests/issues_6_to_8_downstream.rs`",
    (
        "so-optim",
        "solve_elastic_net_gram_path",
    ): "Pinned sklearn ElasticNet oracle in `crates/statoxide/tests/issues_6_to_8_downstream.rs`",
    (
        "so-optim",
        "solve_non_negative_gram_ridge_active_set",
    ): "Indirectly verified via `solve_ridge_gram` pinned sklearn Ridge oracle",
    (
        "so-reg",
        "RidgeModel::fit_cv_with_options",
    ): "Verified against `RidgeModel::fit_non_negative` in `issues_6_to_8_downstream.rs`",
    (
        "so-reg",
        "RidgeModel::fit_non_negative",
    ): "Pinned sklearn Ridge(positive=True) oracle in `issues_6_to_8_downstream.rs`",
    (
        "so-reg",
        "solve_ridge_gram",
    ): "Pinned sklearn Ridge(positive=True) oracle in `issues_6_to_8_downstream.rs`",
    (
        "so-special",
        "ncf_log_pdf",
    ): "Indirectly verified via `so.dist` NoncentralF live SciPy oracle",
    (
        "so-special",
        "ncf_sf",
    ): "Indirectly verified via `so.dist` NoncentralF live SciPy oracle",
    (
        "so-special",
        "norm_pdf",
    ): "Indirectly verified via `so.dist` Normal live SciPy oracle",
    (
        "so-special",
        "student_t_cdf",
    ): "Indirectly verified via `so.dist` StudentT live SciPy oracle",
    (
        "so-stats",
        "mean",
    ): "NIST StRD oracle in `crates/so-stats/tests/ecosystem_stats_nist.rs`",
    (
        "so-stats",
        "quantile_sorted",
    ): "Exact Hyndman-Fan R7 oracle in `crates/statoxide/tests/issues_6_to_8_downstream.rs`",
    (
        "so-stats",
        "std_dev",
    ): "NIST StRD oracle in `crates/so-stats/tests/ecosystem_stats_nist.rs`",
    (
        "so-survival",
        "KaplanMeierFit::life_table",
    ): "Covered in `crates/so-survival/tests/ecosystem_survival.rs`",
    (
        "so-tsa",
        "circular_block_bootstrap",
    ): "Covered in `crates/so-tsa/tests/ecosystem_tsa.rs`",
    (
        "so-tsa",
        "moving_block_bootstrap",
    ): "Covered in `crates/so-tsa/tests/ecosystem_tsa.rs`",
}

# ---------------------------------------------------------------------------
# Permanent Shrinking Ratchet Baselines (strictly sorted by `(crate, symbol)`)
# ---------------------------------------------------------------------------
#
# Rules enforced by `tools/coverage_report.py --verify`:
# - Adding a new Rust Tier-A API without binding it in `so-py` FAILS `--verify`.
# - Binding an existing tracked gap in `so-py` FAILS `--verify` until its entry
#   is removed here, ensuring this table strictly shrinks over time.

TRACKED_PYTHON_TIER_A_GAPS: dict[tuple[str, str], str] = {
    # so-infer (3 items)
    ("so-infer", "BootstrapJointEstimate"): "Simultaneous bootstrap confidence band struct",
    ("so-infer", "ess_basic_matrix"): "Basic autocorrelation ESS matrix helper",
    ("so-infer", "hac_mean_test"): "HAC-robust one-sample mean hypothesis test",
    # so-learners (1 method)
    (
        "so-learners",
        "GrfCausalForest::fit_with_nuisance",
    ): "GRF Causal Forest with custom nuisance learners",
    # so-linalg (13 items + 4 methods)
    ("so-linalg", "EquilibratedCholesky"): "Diagonal-equilibrated Cholesky solver",
    ("so-linalg", "EquilibratedLu"): "Row/column-equilibrated LU solver",
    ("so-linalg", "GenSymEig"): "Generalized symmetric definite eigendecomposition",
    ("so-linalg", "LowRankPlusDiag"): "Woodbury low-rank-plus-diagonal linear operator",
    ("so-linalg", "SparseCsc::spmv"): "Sparse CSC matrix-vector product",
    ("so-linalg", "SymEigSolver::inv_sqrt_psd"): "Symmetric PSD inverse square root A^{-1/2}",
    ("so-linalg", "SymEigSolver::nearest_psd"): "Higham nearest-PSD matrix projection",
    ("so-linalg", "SymEigSolver::psd_pinv_with_rank"): "Symmetric PSD pseudoinverse + rank",
    ("so-linalg", "banded_spd_trace_ainv_b"): "Exact trace(A^{-1} B) for banded SPD matrices",
    ("so-linalg", "cholesky_with_jitter"): "Adaptive diagonal-jitter Cholesky factorization",
    ("so-linalg", "factor_equilibrated_qr_mat"): "Column-equilibrated QR factorization helper",
    (
        "so-linalg",
        "generalized_eigenvalues",
    ): "Generalized eigenvalues of symmetric definite pencil",
    ("so-linalg", "gram_xtwx"): "Weighted Gram matrix X^T W X kernel",
    ("so-linalg", "gram_xtx"): "Unweighted Gram matrix X^T X kernel",
    ("so-linalg", "real_eigenvalues"): "Real eigenvalues of a general square matrix",
    ("so-linalg", "solve_symmetric_toeplitz_into"): "Levinson-Durbin symmetric Toeplitz solver",
    ("so-linalg", "symmetric_inverse_or_pinv"): "Symmetric Cholesky inverse with PSD pinv fallback",
    # so-multivar (7 items + 4 methods)
    ("so-multivar", "BivariateCopula::h_func"): "Conditional copula h-function C(u|v)",
    ("so-multivar", "BivariateCopula::h_inv"): "Inverse conditional copula h^{-1}(u|v)",
    ("so-multivar", "GaussianMixture::score_samples"): "Per-observation GMM log-likelihood vector",
    ("so-multivar", "PlsRegression::transform_y"): "Project response matrix Y onto PLS scores",
    ("so-multivar", "ewma_cov"): "Exponentially weighted moving average covariance",
    ("so-multivar", "ledoit_wolf_cov_low_rank"): "Low-rank Ledoit-Wolf shrinkage covariance",
    (
        "so-multivar",
        "ledoit_wolf_cov_low_rank_with_ddof",
    ): "Low-rank Ledoit-Wolf shrinkage covariance with custom ddof",
    (
        "so-multivar",
        "ledoit_wolf_cov_pairwise_nan",
    ): "Pairwise-complete NaN-aware Ledoit-Wolf covariance",
    (
        "so-multivar",
        "ledoit_wolf_cov_pairwise_nan_with_options",
    ): "Pairwise-complete NaN-aware Ledoit-Wolf covariance with custom options",
    (
        "so-multivar",
        "ledoit_wolf_cov_with_ddof",
    ): "Ledoit-Wolf shrinkage covariance with custom ddof",
    ("so-multivar", "sample_cov_low_rank"): "Low-rank sample covariance representation",
    # so-optim (4 items)
    ("so-optim", "project_box_simplex"): "Euclidean projection onto box-constrained simplex",
    ("so-optim", "solve_elastic_net_gram_cd"): "Gram-matrix coordinate-descent ElasticNet solver",
    ("so-optim", "solve_elastic_net_gram_path"): "Gram-matrix ElasticNet regularization path",
    (
        "so-optim",
        "solve_non_negative_gram_ridge_active_set",
    ): "Non-negative Gram Ridge active-set solver",
    # so-panel (2 methods)
    ("so-panel", "FeOlsModel::fit_multi"): "Multi-outcome HDFE FE-OLS reusing demeaning + QR",
    ("so-panel", "PreparedFeOls::fit_outcome"): "Prepared HDFE design -> full FeOlsFit on new y",
    # so-reg (3 items + 3 methods)
    ("so-reg", "RidgeModel::fit_cv_with_options"): "Ridge GCV/LOOCV with non_negative option",
    ("so-reg", "RidgeModel::fit_non_negative"): "Non-negative Ridge regression (active-set)",
    ("so-reg", "RollingOls::fit_with_config"): "Rolling OLS with weights and MissingPolicy::Omit",
    ("so-reg", "compute_sandwich_vcov"): "Generic HC/HAC/cluster sandwich covariance from scores",
    ("so-reg", "solve_ridge_gram"): "Gram-matrix Ridge regression solver",
    ("so-reg", "solve_ridge_gram_path"): "Gram-matrix Ridge regularization path solver",
    # so-special (4 items)
    ("so-special", "ncf_log_pdf"): "Noncentral F log-PDF kernel (indirect via NoncentralF)",
    ("so-special", "ncf_sf"): "Noncentral F survival kernel (indirect via NoncentralF)",
    ("so-special", "norm_pdf"): "Standard normal PDF kernel (indirect via Normal)",
    ("so-special", "student_t_cdf"): "Student-t CDF kernel (indirect via StudentT)",
    # so-stats (16 items)
    ("so-stats", "covariance"): "Scalar sample covariance (Python exposes cov_matrix)",
    ("so-stats", "iqr"): "Interquartile range scalar helper",
    ("so-stats", "mad"): "Median absolute deviation scalar helper",
    ("so-stats", "mean"): "Scalar arithmetic mean (Python exposes describe)",
    ("so-stats", "mean_abs_dev"): "Mean absolute deviation scalar helper",
    ("so-stats", "median"): "Scalar sample median (Python exposes describe/quantile)",
    ("so-stats", "ols_1d"): "Closed-form 1D OLS helper",
    ("so-stats", "quantile_sorted"): "Pre-sorted slice quantile kernel",
    ("so-stats", "rank_gauss"): "Rank-based inverse-normal (GaussRank) transformation",
    ("so-stats", "statistical_power"): "Generic normal-approximation power helper",
    ("so-stats", "std_dev"): "Scalar sample standard deviation (Python exposes describe)",
    ("so-stats", "variance"): "Scalar sample variance (Python exposes describe)",
    ("so-stats", "weighted_zscore"): "Weighted z-score standardization helper",
    ("so-stats", "winsorize_bounds"): "Winsorization threshold pair computation",
    ("so-stats", "wls_1d"): "Closed-form 1D WLS helper",
    ("so-stats", "zscore"): "Unweighted z-score standardization helper",
    # so-survival (1 method)
    ("so-survival", "KaplanMeierFit::life_table"): "Full actuarial life table",
    # so-tsa (5 items)
    ("so-tsa", "circular_block_bootstrap"): "Circular block bootstrap index/sample generator",
    ("so-tsa", "hannan_rissanen_arma"): "Hannan-Rissanen fast ARMA estimation",
    ("so-tsa", "is_ar_stationary"): "AR characteristic polynomial stationarity check",
    ("so-tsa", "moving_block_bootstrap"): "Moving block bootstrap index/sample generator",
    ("so-tsa", "stationary_bootstrap"): "Politis-Romano stationary bootstrap generator",
}

# Zero-direct-test Rust-only Tier-A APIs (ratchet strictly shrinks to 0 as tests are added).
TRACKED_ZERO_TEST_RUST_APIS: dict[tuple[str, str], str] = {
    ("so-linalg", "SymEigSolver::inv_sqrt_psd"): "Needs direct Rust unit/oracle test",
    ("so-linalg", "SymEigSolver::psd_pinv_with_rank"): "Needs direct Rust unit/oracle test",
    ("so-linalg", "cholesky_with_jitter"): "Needs direct Rust unit test for jitter path",
    ("so-linalg", "symmetric_inverse_or_pinv"): "Needs direct Rust unit test for SPD/pinv paths",
    ("so-multivar", "PlsRegression::transform_y"): "Needs direct Rust unit/oracle test",
}


# ---------------------------------------------------------------------------
# Rust comment/string stripper & brace-aware parser
# ---------------------------------------------------------------------------


def strip_rust_comments_and_strings(src: str, *, preserve_strings: bool = False) -> str:
    """Strip Rust `//`, nested `/* ... */`, and string/char literals while preserving newlines."""
    out: list[str] = []
    n = len(src)
    i = 0
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            continue
        if (c == "r" or (c == "b" and i + 1 < n and src[i + 1] == "r")) and (
            i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")
        ):
            j = i + (2 if c == "b" else 1)
            hashes = 0
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                start = i
                j += 1
                end_seq = '"' + "#" * hashes
                end_idx = src.find(end_seq, j)
                end_idx = n if end_idx == -1 else end_idx + len(end_seq)
                chunk = src[start:end_idx]
                out.append(chunk if preserve_strings else '"' + "\n" * chunk.count("\n") + '"')
                i = end_idx
                continue
        if c == '"' or (
            c == "b"
            and i + 1 < n
            and src[i + 1] == '"'
            and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_"))
        ):
            start = i
            i += 2 if c == "b" else 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            chunk = src[start:i]
            out.append(chunk if preserve_strings else '"' + "\n" * chunk.count("\n") + '"')
            continue
        if c == "'":
            if i + 1 < n and src[i + 1] == "\\":
                j = i + 2
                while j < n and src[j] != "'" and src[j] != "\n":
                    j += 1
                if j < n and src[j] == "'":
                    out.append("' '")
                    i = j + 1
                    continue
            elif i + 2 < n and src[i + 2] == "'" and src[i + 1] != "\n":
                out.append("' '")
                i += 3
                continue
        out.append(c)
        i += 1
    return "".join(out)


def split_non_test_and_test(src: str) -> tuple[str, str]:
    """Split stripped Rust source into `(non_test_code, test_code)` via `#[cfg(...test...)]`."""
    n = len(src)
    non_test: list[str] = []
    test_parts: list[str] = []
    i = 0

    while i < n:
        match = RE_CFG_TEST.search(src, i)
        if not match:
            non_test.append(src[i:])
            break
        start = match.start()
        non_test.append(src[i:start])
        j = match.end()
        while j < n:
            while j < n and src[j].isspace():
                j += 1
            if j < n and src[j] == "#" and j + 1 < n and src[j + 1] == "[":
                bdepth = 0
                while j < n:
                    if src[j] == "[":
                        bdepth += 1
                    elif src[j] == "]":
                        bdepth -= 1
                        if bdepth == 0:
                            j += 1
                            break
                    j += 1
                continue
            break
        brace_depth = 0
        saw_brace = False
        while j < n:
            ch = src[j]
            if ch == "{":
                brace_depth += 1
                saw_brace = True
            elif ch == "}":
                brace_depth -= 1
                if saw_brace and brace_depth == 0:
                    j += 1
                    break
            elif ch == ";" and not saw_brace:
                j += 1
                break
            j += 1
        chunk = src[start:j]
        test_parts.append(chunk)
        non_test.append("\n" * chunk.count("\n"))
        i = j

    return "".join(non_test), "\n".join(test_parts)


def find_matching_brace(src: str, open_idx: int) -> int:
    """Return index of matching `}` for `{` at `open_idx`."""
    depth = 0
    for i in range(open_idx, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(src) - 1


def parse_use_tree(tree_str: str) -> list[tuple[str, str]]:
    """Expand a Rust `use` path tree into `[(full_path, local_name), ...]`."""
    tree_str = tree_str.strip().rstrip(";").strip()
    if not tree_str:
        return []

    def split_top_commas(text: str) -> list[str]:
        parts: list[str] = []
        depth = 0
        cur: list[str] = []
        for ch in text:
            if ch == "{":
                depth += 1
                cur.append(ch)
            elif ch == "}":
                depth -= 1
                cur.append(ch)
            elif ch == "," and depth == 0:
                part = "".join(cur).strip()
                if part:
                    parts.append(part)
                cur = []
            else:
                cur.append(ch)
        part = "".join(cur).strip()
        if part:
            parts.append(part)
        return parts

    results: list[tuple[str, str]] = []

    def expand(prefix: str, expr: str) -> None:
        expr = expr.strip()
        if not expr:
            return
        if "{" in expr:
            idx = expr.index("{")
            head = expr[:idx].strip().rstrip(":")
            end = find_matching_brace(expr, idx)
            inner = expr[idx + 1 : end]
            new_prefix = f"{prefix}::{head}" if prefix and head else (head or prefix)
            for item in split_top_commas(inner):
                expand(new_prefix, item)
            return
        as_match = re.match(r"^(.+?)\s+as\s+([A-Za-z_][A-Za-z0-9_]*|_)$", expr)
        if as_match:
            leaf_path = as_match.group(1).strip()
            alias: str | None = as_match.group(2).strip()
        else:
            leaf_path = expr
            alias = None
        if leaf_path == "self":
            full = prefix
            local = alias or prefix.split("::")[-1]
        else:
            full = f"{prefix}::{leaf_path}" if prefix else leaf_path
            local = alias or leaf_path.split("::")[-1]
        results.append((full, local))

    expand("", tree_str)
    return results


def _strip_rust_attrs(header: str) -> str:
    """Strip leading/embedded `#[...]` and `#![...]` attributes from a Rust item header."""
    res: list[str] = []
    k = 0
    length = len(header)
    while k < length:
        if header[k] == "#" and (
            (k + 1 < length and header[k + 1] == "[")
            or (k + 2 < length and header[k + 1] == "!" and header[k + 2] == "[")
        ):
            bdepth = 0
            while k < length:
                if header[k] == "[":
                    bdepth += 1
                elif header[k] == "]":
                    bdepth -= 1
                    if bdepth == 0:
                        k += 1
                        break
                k += 1
        else:
            res.append(header[k])
            k += 1
    return "".join(res).strip()


def _parse_enum_variants(body: str) -> list[str]:
    variants: list[str] = []
    depth = 0
    cur: list[str] = []
    chunks: list[str] = []
    for ch in body:
        if ch in "({[":
            depth += 1
            cur.append(ch)
        elif ch in ")}]":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            chunks.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        chunks.append("".join(cur))
    for chunk in chunks:
        cleaned = _strip_rust_attrs(chunk)
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\b", cleaned)
        if match:
            variants.append(match.group(1))
    return variants


def _parse_methods_in_body(body: str, *, is_trait: bool) -> list[dict[str, Any]]:
    methods: list[dict[str, Any]] = []
    idx = 0
    length = len(body)
    seg_start = 0
    inner_segs: list[str] = []
    while idx < length:
        ch = body[idx]
        if ch == "{":
            inner_segs.append(body[seg_start:idx])
            idx = find_matching_brace(body, idx) + 1
            seg_start = idx
        elif ch == ";":
            inner_segs.append(body[seg_start:idx])
            idx += 1
            seg_start = idx
        else:
            idx += 1

    pattern = (
        r"^(?:(?:const|async|unsafe)\s+)*fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\((.*)"
        if is_trait
        else r"^pub\s+(?!\()(?:(?:const|async|unsafe)\s+)*fn\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\((.*)"
    )
    for raw_seg in inner_segs:
        seg = _strip_rust_attrs(raw_seg)
        if not seg:
            continue
        match = re.match(pattern, seg, re.DOTALL)
        if match:
            has_self = bool(
                re.match(
                    r"^\s*(?:&(?:'[a-zA-Z_][a-zA-Z0-9_]*\s+)?(?:mut\s+)?|mut\s+)?self\b",
                    match.group(2),
                )
            )
            methods.append({"name": match.group(1), "is_assoc_fn": not has_self})
    return methods


def _extract_inherent_impl_target(header: str) -> str | None:
    text = header.strip()
    if not re.match(r"^(?:unsafe\s+)?impl\b", text):
        return None
    text = re.sub(r"^(?:unsafe\s+)?impl\b", "", text).strip()
    if text.startswith("<"):
        angle_depth = 0
        k = 0
        while k < len(text):
            if text[k] == "<":
                angle_depth += 1
            elif text[k] == ">":
                angle_depth -= 1
                if angle_depth == 0:
                    k += 1
                    break
            k += 1
        text = text[k:].strip()
    text = re.split(r"\bwhere\b", text, maxsplit=1)[0].strip()
    angle_depth = 0
    for k, ch in enumerate(text):
        if ch == "<":
            angle_depth += 1
        elif ch == ">":
            angle_depth -= 1
        elif angle_depth == 0 and re.match(r"^\s+for\s+", text[k:]):
            return None
    match = re.match(r"^(?:[A-Za-z_][A-Za-z0-9_]*::)*([A-Za-z_][A-Za-z0-9_]*)", text)
    return match.group(1) if match else None


def extract_top_level_items(code: str) -> dict[str, Any]:
    """Extract depth-0 pub items, modules, pub uses, enum variants, and inherent methods."""
    items: list[dict[str, Any]] = []
    pub_mods: list[str] = []
    priv_mods: list[str] = []
    pub_uses: list[tuple[str, str]] = []
    inherent_impls: dict[str, list[dict[str, Any]]] = defaultdict(list)

    n = len(code)
    i = 0
    cur_start = 0
    segments: list[tuple[str, str | None, int]] = []
    while i < n:
        ch = code[i]
        if ch == "{":
            raw_hdr = code[cur_start:i]
            cleaned_hdr = _strip_rust_attrs(raw_hdr)
            if re.match(
                r"^(?:pub(?:\([^)]*\))?\s+)?(?:use\b|const\s+(?!fn\b)|static\b|type\b)",
                cleaned_hdr,
            ):
                i = find_matching_brace(code, i) + 1
                continue
            end_brace = find_matching_brace(code, i)
            segments.append((raw_hdr, code[i + 1 : end_brace], cur_start))
            i = end_brace + 1
            cur_start = i
        elif ch == ";":
            segments.append((code[cur_start:i], None, cur_start))
            i += 1
            cur_start = i
        else:
            i += 1

    for raw_header, body, start_pos in segments:
        header = _strip_rust_attrs(raw_header)
        if not header:
            continue
        lineno = code.count("\n", 0, start_pos) + 1

        if m := re.match(r"^pub\s+(?!\()mod\s+([A-Za-z_][A-Za-z0-9_]*)$", header):
            pub_mods.append(m.group(1))
        elif m := re.match(r"^(?:pub\([^)]*\)\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)$", header):
            priv_mods.append(m.group(1))
        elif m := re.match(r"^pub\s+(?!\()use\s+(.+)$", header, re.DOTALL):
            pub_uses.extend(parse_use_tree(m.group(1)))
        elif m := re.match(
            r"^pub\s+(?!\()(?:(?:const|async|unsafe)\s+)*fn\s+([A-Za-z_][A-Za-z0-9_]*)\b",
            header,
        ):
            items.append({"name": m.group(1), "kind": "fn", "line": lineno})
        elif m := re.match(r"^pub\s+(?!\()struct\s+([A-Za-z_][A-Za-z0-9_]*)\b", header):
            items.append({"name": m.group(1), "kind": "struct", "line": lineno})
        elif m := re.match(r"^pub\s+(?!\()enum\s+([A-Za-z_][A-Za-z0-9_]*)\b", header):
            items.append(
                {
                    "name": m.group(1),
                    "kind": "enum",
                    "line": lineno,
                    "variants": _parse_enum_variants(body or ""),
                }
            )
        elif m := re.match(
            r"^pub\s+(?!\()(?:unsafe\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)\b", header
        ):
            items.append(
                {
                    "name": m.group(1),
                    "kind": "trait",
                    "line": lineno,
                    "methods": _parse_methods_in_body(body or "", is_trait=True),
                }
            )
        elif m := re.match(r"^pub\s+(?!\()type\s+([A-Za-z_][A-Za-z0-9_]*)\b", header):
            items.append({"name": m.group(1), "kind": "type", "line": lineno})
        elif m := re.match(r"^pub\s+(?!\()(?:const|static)\s+([A-Za-z_][A-Za-z0-9_]*)\b", header):
            items.append({"name": m.group(1), "kind": "const", "line": lineno})
        elif body is not None and re.match(r"^(?:unsafe\s+)?impl\b", header):
            target = _extract_inherent_impl_target(header)
            if target:
                methods = _parse_methods_in_body(body, is_trait=False)
                if methods:
                    inherent_impls[target].extend(methods)

    return {
        "items": items,
        "pub_mods": pub_mods,
        "priv_mods": priv_mods,
        "pub_uses": pub_uses,
        "inherent_impls": dict(inherent_impls),
    }


# ---------------------------------------------------------------------------
# Crate, umbrella, Python stub/consumer, and optional R consumer scanners
# ---------------------------------------------------------------------------


def classify_item(crate: str, item: dict[str, Any]) -> str:
    """Classify an exported Rust public item into `'Tier A'`, `'Tier B'`, or `'Tier C'`."""
    name = item["name"]
    kind = item["kind"]

    if kind in ("trait", "type", "const"):
        return "Tier C"
    if kind == "fn":
        return "Tier C" if name in TIER_C_FN_EXACT else "Tier A"
    if kind == "enum":
        if name in TIER_A_ENUMS:
            return "Tier A"
        return "Tier C" if name in TIER_C_ENUMS else "Tier B"
    if kind == "struct":
        if crate == "so-dist" or name in TIER_A_STRUCTS_EXACT:
            return "Tier A"
        if name.endswith(("Model", "Estimator", "Solver")):
            return "Tier A"
        if name in TIER_B_STRUCTS_EXACT or name.endswith(TIER_B_STRUCT_SUFFIXES):
            return "Tier B"
        return "Tier C"
    return "Tier C"


def scan_crate(repo_root: Path, crate_name: str, tier: str) -> dict[str, Any]:
    """Scan one workspace crate's public Rust API resolved from `src/lib.rs`."""
    src_dir = repo_root / "crates" / crate_name / "src"
    lib_rs = src_dir / "lib.rs"
    lib_code, _ = split_non_test_and_test(
        strip_rust_comments_and_strings(lib_rs.read_text(encoding="utf-8"))
    )
    lib_info = extract_top_level_items(lib_code)

    pub_mod_set = set(lib_info["pub_mods"])
    priv_mod_set = set(lib_info["priv_mods"])
    reexported_from_mod: dict[str, set[str]] = defaultdict(set)
    external_reexports: list[dict[str, Any]] = []

    for full_path, local_name in lib_info["pub_uses"]:
        parts = full_path.split("::")
        if parts[0] in pub_mod_set or parts[0] in priv_mod_set:
            reexported_from_mod[parts[0]].add(parts[-1])
        else:
            external_reexports.append(
                {
                    "name": local_name,
                    "source_path": full_path,
                    "defined_in": f"crates/{crate_name}/src/lib.rs",
                    "reexported_at_root": True,
                }
            )

    all_inherent_impls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for target, methods in lib_info["inherent_impls"].items():
        all_inherent_impls[target].extend(methods)

    exported_items: dict[str, dict[str, Any]] = {}
    for item in lib_info["items"]:
        rec = {
            **item,
            "crate": crate_name,
            "module": "lib",
            "file": f"crates/{crate_name}/src/lib.rs",
            "reexported_at_root": True,
        }
        rec["api_tier"] = classify_item(crate_name, rec)
        exported_items[item["name"]] = rec

    for mod_name in sorted(pub_mod_set | priv_mod_set):
        mod_file = src_dir / f"{mod_name}.rs"
        if not mod_file.is_file():
            mod_file = src_dir / mod_name / "mod.rs"
        if not mod_file.is_file():
            continue
        rel_mod_file = mod_file.relative_to(repo_root).as_posix()
        mod_code, _ = split_non_test_and_test(
            strip_rust_comments_and_strings(mod_file.read_text(encoding="utf-8"))
        )
        mod_info = extract_top_level_items(mod_code)

        for target, methods in mod_info["inherent_impls"].items():
            all_inherent_impls[target].extend(methods)

        is_pub_mod = mod_name in pub_mod_set
        reexp_names = reexported_from_mod.get(mod_name, set())

        if is_pub_mod:
            seen_ext = {e["name"] for e in external_reexports}
            for full_path, local_name in mod_info["pub_uses"]:
                if not full_path.startswith(("crate::", "super::")) and local_name not in seen_ext:
                    seen_ext.add(local_name)
                    external_reexports.append(
                        {
                            "name": local_name,
                            "source_path": full_path,
                            "defined_in": rel_mod_file,
                            "reexported_at_root": local_name in reexp_names,
                        }
                    )

        for item in mod_info["items"]:
            in_root = item["name"] in reexp_names
            if is_pub_mod or in_root:
                key = (
                    item["name"]
                    if item["name"] not in exported_items
                    else f"{mod_name}::{item['name']}"
                )
                rec = {
                    **item,
                    "crate": crate_name,
                    "module": mod_name,
                    "file": rel_mod_file,
                    "reexported_at_root": in_root,
                }
                rec["api_tier"] = classify_item(crate_name, rec)
                exported_items[key] = rec

    for rec in exported_items.values():
        if rec["kind"] in ("struct", "enum"):
            rec["methods"] = all_inherent_impls.get(rec["name"], [])
        elif rec["kind"] == "trait":
            rec.setdefault("methods", [])
        else:
            rec["methods"] = []

    counts = {
        "fn": sum(1 for r in exported_items.values() if r["kind"] == "fn"),
        "struct": sum(1 for r in exported_items.values() if r["kind"] == "struct"),
        "enum": sum(1 for r in exported_items.values() if r["kind"] == "enum"),
        "trait": sum(1 for r in exported_items.values() if r["kind"] == "trait"),
        "type": sum(1 for r in exported_items.values() if r["kind"] == "type"),
        "const": sum(1 for r in exported_items.values() if r["kind"] == "const"),
        "total_items": len(exported_items),
        "pub_methods": sum(len(r["methods"]) for r in exported_items.values()),
        "external_reexports": len(external_reexports),
        "tier_a": sum(1 for r in exported_items.values() if r["api_tier"] == "Tier A"),
        "tier_b": sum(1 for r in exported_items.values() if r["api_tier"] == "Tier B"),
        "tier_c": sum(1 for r in exported_items.values() if r["api_tier"] == "Tier C"),
    }

    return {
        "crate": crate_name,
        "workspace_tier": tier,
        "pub_mods": sorted(pub_mod_set),
        "priv_mods": sorted(priv_mod_set),
        "counts": counts,
        "items": exported_items,
        "external_reexports": external_reexports,
    }


def scan_rust_consumer(paths: list[Path], inventory: dict[str, Any]) -> dict[str, Any]:
    """Extract `so_*` Rust imports, qualified call sites, and scoped enum/type references."""
    crate_names = list(inventory.keys())
    snake_to_crate = {c.replace("-", "_"): c for c in crate_names}
    used: dict[str, set[str]] = {c: set() for c in crate_names}
    scoped: dict[str, set[str]] = defaultdict(set)
    all_code_parts: list[str] = []

    use_re = re.compile(
        r"\buse\s+((?:so_[a-z0-9_]+)(?:::[^{;]*|\s*::\s*\{[^;]*\}|[^;]*));", re.DOTALL
    )
    qual_re = re.compile(
        r"\b(so_[a-z0-9_]+)::([A-Za-z_][A-Za-z0-9_]*)(?:::([A-Za-z_][A-Za-z0-9_]*))?"
    )
    scoped_re = re.compile(r"\b([A-Z][A-Za-z0-9_]*)::([A-Za-z_][A-Za-z0-9_]*)\b")

    for path in paths:
        code, _ = split_non_test_and_test(
            strip_rust_comments_and_strings(path.read_text(encoding="utf-8"))
        )
        all_code_parts.append(code)
        for match in use_re.finditer(code):
            for full_path, _local in parse_use_tree(match.group(1)):
                parts = full_path.split("::")
                if parts[0] in snake_to_crate:
                    crate = snake_to_crate[parts[0]]
                    used[crate].add(parts[-1])
                    if len(parts) >= 3 and parts[-2][:1].isupper():
                        used[crate].add(parts[-2])
                        scoped[parts[-2]].add(parts[-1])
        for match in qual_re.finditer(code):
            sc, seg1, seg2 = match.group(1), match.group(2), match.group(3)
            if sc in snake_to_crate:
                crate = snake_to_crate[sc]
                if seg1 in set(inventory[crate]["pub_mods"]) and seg2:
                    used[crate].add(seg2)
                else:
                    used[crate].add(seg1)
                    if seg2:
                        scoped[seg1].add(seg2)
        for match in scoped_re.finditer(code):
            scoped[match.group(1)].add(match.group(2))

    return {
        "used_sets": {c: used[c] & set(inventory[c]["items"].keys()) for c in crate_names},
        "scoped_sets": scoped,
        "concat_code": "\n".join(all_code_parts),
    }


def scan_statoxide_umbrella(repo_root: Path, inventory: dict[str, Any]) -> dict[str, Any]:
    """Audit `crates/statoxide/src/lib.rs` crate module re-exports and `prelude` coverage."""
    lib_rs = repo_root / "crates" / "statoxide" / "src" / "lib.rs"
    crates = list(inventory.keys())
    snake_to_crate = {c.replace("-", "_"): c for c in crates}

    if not lib_rs.is_file():
        return {
            "crates_expected_count": len(crates),
            "crates_reexported_count": 0,
            "crates_missing_from_umbrella": sorted(crates),
            "prelude_total_items": 0,
            "prelude_tier_a_omissions_total": sum(inventory[c]["counts"]["tier_a"] for c in crates),
            "prelude_tier_b_omissions_total": sum(inventory[c]["counts"]["tier_b"] for c in crates),
            "per_crate": {},
        }

    code, _ = split_non_test_and_test(
        strip_rust_comments_and_strings(lib_rs.read_text(encoding="utf-8"))
    )
    reexported_crates: set[str] = set()
    for match in re.finditer(r"pub\s+use\s+(so_[a-z0-9_]+)(?:\s+as\s+[a-z0-9_]+)?\s*;", code):
        if match.group(1) in snake_to_crate:
            reexported_crates.add(snake_to_crate[match.group(1)])

    pre_used: dict[str, set[str]] = {c: set() for c in crates}
    pre_match = re.search(r"pub\s+mod\s+prelude\s*\{", code)
    if pre_match:
        pre_end = find_matching_brace(code, pre_match.end() - 1)
        pre_body = code[pre_match.end() : pre_end]
        for match in re.finditer(r"pub\s+use\s+(so_[a-z0-9_]+::[^;]+);", pre_body, re.DOTALL):
            for full_path, _local in parse_use_tree(match.group(1)):
                parts = full_path.split("::")
                if parts[0] in snake_to_crate:
                    pre_used[snake_to_crate[parts[0]]].add(parts[-1])

    per_crate: dict[str, Any] = {}
    prelude_total = 0
    prelude_tier_a_omit_total = 0
    prelude_tier_b_omit_total = 0

    for crate in crates:
        items = inventory[crate]["items"]
        in_pre = pre_used[crate] & set(items.keys())
        missing_all = sorted(set(items.keys()) - in_pre)
        missing_tier_a = [k for k in missing_all if items[k]["api_tier"] == "Tier A"]
        missing_tier_b = [k for k in missing_all if items[k]["api_tier"] == "Tier B"]
        not_at_own_root = sorted(k for k, v in items.items() if not v["reexported_at_root"])
        prelude_total += len(in_pre)
        prelude_tier_a_omit_total += len(missing_tier_a)
        prelude_tier_b_omit_total += len(missing_tier_b)
        per_crate[crate] = {
            "crate_reexported_as_module": crate in reexported_crates,
            "prelude_count": len(in_pre),
            "total_items": len(items),
            "missing_tier_a_from_prelude_count": len(missing_tier_a),
            "missing_tier_a_from_prelude": missing_tier_a,
            "missing_tier_b_from_prelude_count": len(missing_tier_b),
            "missing_tier_b_from_prelude": missing_tier_b,
            "not_reexported_at_own_crate_root": not_at_own_root,
        }

    return {
        "crates_expected_count": len(crates),
        "crates_reexported_count": len(reexported_crates),
        "crates_missing_from_umbrella": sorted(set(crates) - reexported_crates),
        "prelude_total_items": prelude_total,
        "prelude_tier_a_omissions_total": prelude_tier_a_omit_total,
        "prelude_tier_b_omissions_total": prelude_tier_b_omit_total,
        "per_crate": per_crate,
    }


def _extract_pyi_public_symbols(pyi_file: Path) -> set[str]:
    tree = ast.parse(pyi_file.read_text(encoding="utf-8"), filename=str(pyi_file))
    pyi_syms: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                pyi_syms.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "__all__"
                    and isinstance(node.value, (ast.List, ast.Tuple))
                ):
                    pyi_syms = {
                        elt.value
                        for elt in node.value.elts
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    }
    return pyi_syms


def scan_pyi_and_so_py_sync(repo_root: Path) -> dict[str, Any]:
    """Verify exact symbol parity between `crates/so-py/src/*.rs` and `py-statoxide/statoxide/*.pyi`."""
    py_src = repo_root / "crates" / "so-py" / "src"
    pyi_dir = repo_root / "py-statoxide" / "statoxide"
    per_mod: dict[str, Any] = {}
    drift_modules: list[str] = []
    missing_pyi_files: list[str] = []
    missing_rs_files: list[str] = []
    total_pyi_symbols = 0

    rs_stems: set[str] = set()
    for mod_rs in sorted(py_src.glob("*.rs")) if py_src.is_dir() else []:
        stem = mod_rs.stem
        if stem in EXCLUDED_SO_PY_RS_STEMS:
            continue
        rs_stems.add(stem)
        src = strip_rust_comments_and_strings(
            mod_rs.read_text(encoding="utf-8"), preserve_strings=True
        )
        reg_fns = set(re.findall(r"wrap_pyfunction!\(\s*([A-Za-z0-9_]+)\s*,", src))
        fn_renames = {
            m.group(2): m.group(1)
            for m in re.finditer(
                r'#\[pyo3\([^]]*name\s*=\s*"([^"]+)"[^]]*\)\][\s\S]{0,300}?'
                r"fn\s+([A-Za-z0-9_]+)\s*(?:<|\()",
                src,
            )
        }
        reg_cls = set(re.findall(r"add_class::<([A-Za-z0-9_]+)>\(", src))
        cls_renames = {
            m.group(2): m.group(1)
            for m in re.finditer(
                r'#\[pyclass\([^]]*name\s*=\s*"([^"]+)"[^]]*\)\][\s\S]{0,200}?'
                r"struct\s+([A-Za-z0-9_]+)\b",
                src,
            )
        }
        reg_attrs = set(re.findall(r'sub\.add\(\s*"([^"]+)"\s*,', src))
        py_exposed = (
            {fn_renames.get(f, f) for f in reg_fns}
            | {cls_renames.get(c, c) for c in reg_cls}
            | reg_attrs
        )

        pyi_file = pyi_dir / f"{stem}.pyi"
        if not pyi_file.is_file():
            missing_pyi_files.append(f"py-statoxide/statoxide/{stem}.pyi")
            drift_modules.append(stem)
            per_mod[stem] = {
                "pyi_file": f"py-statoxide/statoxide/{stem}.pyi",
                "rs_file": f"crates/so-py/src/{stem}.rs",
                "rs_exposed_count": len(py_exposed),
                "pyi_symbol_count": 0,
                "in_rs_only": sorted(py_exposed),
                "in_pyi_only": [],
            }
            continue

        pyi_syms = _extract_pyi_public_symbols(pyi_file)
        in_rs_only = sorted(py_exposed - pyi_syms)
        in_pyi_only = sorted(pyi_syms - py_exposed)
        if in_rs_only or in_pyi_only:
            drift_modules.append(stem)
        total_pyi_symbols += len(pyi_syms)
        per_mod[stem] = {
            "pyi_file": f"py-statoxide/statoxide/{stem}.pyi",
            "rs_file": f"crates/so-py/src/{stem}.rs",
            "rs_exposed_count": len(py_exposed),
            "pyi_symbol_count": len(pyi_syms),
            "in_rs_only": in_rs_only,
            "in_pyi_only": in_pyi_only,
        }

    # Detect orphaned `.pyi` submodules lacking a matching `crates/so-py/src/<mod>.rs`.
    for pyi_file in sorted(pyi_dir.glob("*.pyi")) if pyi_dir.is_dir() else []:
        stem = pyi_file.stem
        if stem in EXCLUDED_PYI_STEMS or stem.startswith("_") or stem in rs_stems:
            continue
        missing_rs_files.append(f"crates/so-py/src/{stem}.rs")
        drift_modules.append(stem)
        pyi_syms = _extract_pyi_public_symbols(pyi_file)
        total_pyi_symbols += len(pyi_syms)
        per_mod[stem] = {
            "pyi_file": f"py-statoxide/statoxide/{stem}.pyi",
            "rs_file": f"crates/so-py/src/{stem}.rs",
            "rs_exposed_count": 0,
            "pyi_symbol_count": len(pyi_syms),
            "in_rs_only": [],
            "in_pyi_only": sorted(pyi_syms),
        }

    return {
        "submodule_count": len(per_mod),
        "total_submodule_pyi_symbols": total_pyi_symbols,
        "drift_modules": sorted(set(drift_modules)),
        "missing_pyi_files": sorted(missing_pyi_files),
        "missing_rs_files": sorted(missing_rs_files),
        "per_module": per_mod,
    }


def _relative_repo_label(target_dir: Path, repo_root: Path) -> str:
    """Return an OSS-clean relative POSIX label from `repo_root` to `target_dir`."""
    try:
        return Path(os.path.relpath(target_dir, repo_root)).as_posix()
    except ValueError:
        return target_dir.name


def resolve_r_repo(
    repo_root: Path,
    *,
    r_repo: Path | None = None,
    no_r_repo: bool = False,
) -> tuple[Path | None, str | None]:
    """Locate optional companion `r-statoxide` checkout without leaking absolute paths."""
    if no_r_repo:
        return None, None
    if r_repo is not None:
        if r_repo.is_absolute() or r_repo.exists():
            candidate = r_repo.resolve()
        else:
            candidate = (repo_root / r_repo).resolve()
    else:
        candidate = (repo_root.parent / "r-statoxide").resolve()
    if not (candidate / "DESCRIPTION").is_file():
        return None, None
    return candidate, _relative_repo_label(candidate, repo_root)


# ---------------------------------------------------------------------------
# Enum variant, tracked method, R-surface, dual-layout & Rust-only oracle scans
# ---------------------------------------------------------------------------


def _variant_to_snake(variant: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", variant)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def check_enum_variant_gaps(
    inventory: dict[str, Any], consumer: dict[str, Any]
) -> list[dict[str, Any]]:
    """Find Tier-A/B enum variants unreferenced in a consumer that already uses that enum."""
    gaps: list[dict[str, Any]] = []
    concat = consumer["concat_code"]

    for crate, cinfo in inventory.items():
        used_set = consumer["used_sets"][crate]
        for name, rec in sorted(cinfo["items"].items()):
            if rec["kind"] != "enum" or rec["api_tier"] not in ("Tier A", "Tier B"):
                continue
            if name not in used_set:
                continue
            variants = rec.get("variants", [])
            scoped_used = consumer["scoped_sets"].get(name, set())
            missing = [
                v
                for v in variants
                if v not in scoped_used
                and _variant_to_snake(v) not in scoped_used
                and f"{name}::{v}" not in concat
                and f"{name}::{_variant_to_snake(v)}" not in concat
            ]
            if missing:
                gaps.append(
                    {
                        "crate": crate,
                        "enum": name,
                        "total_variants": len(variants),
                        "missing_variants": missing,
                        "used_variants": [v for v in variants if v not in missing],
                    }
                )
    return gaps


def check_tier_a_method_gaps_so_py(
    repo_root: Path, inventory: dict[str, Any], py_consumer: dict[str, Any]
) -> list[dict[str, Any]]:
    """Verify tracked Tier-A struct methods against `crates/so-py/src/`."""
    concat = py_consumer["concat_code"]
    mod_code_cache: dict[str, str] = {}
    gaps: list[dict[str, Any]] = []

    for crate, struct_name, method_name, desc in TRACKED_TIER_A_METHODS:
        crate_info = inventory.get(crate)
        if not crate_info:
            continue
        rec = crate_info["items"].get(struct_name)
        if not rec:
            continue
        method_map = {m["name"]: m for m in rec.get("methods", [])}
        if method_name not in method_map:
            continue

        if method_map[method_name]["is_assoc_fn"]:
            called = f"{struct_name}::{method_name}(" in concat
        else:
            if crate not in mod_code_cache:
                mod_stem = crate.removeprefix("so-")
                mod_files = [repo_root / "crates" / "so-py" / "src" / f"{mod_stem}.rs"]
                if mod_stem != "infer":
                    mod_files.append(repo_root / "crates" / "so-py" / "src" / "infer.rs")
                mod_code_cache[crate] = "\n".join(
                    split_non_test_and_test(
                        strip_rust_comments_and_strings(p.read_text(encoding="utf-8"))
                    )[0]
                    for p in mod_files
                    if p.is_file()
                )
            mod_code = mod_code_cache[crate]
            called = f"{struct_name}::{method_name}(" in mod_code or f".{method_name}(" in mod_code

        if not called:
            gaps.append(
                {
                    "crate": crate,
                    "struct": struct_name,
                    "method": method_name,
                    "qualified": f"{struct_name}::{method_name}",
                    "description": desc,
                }
            )
    return gaps


def _is_r_equivalent_covered(crate: str, symbol: str, r_used: set[str], r_concat: str) -> bool:
    """Return True if a Rust symbol is covered in `r-statoxide` via an equivalent entrypoint."""
    if crate == "so-bayes":
        return (
            (symbol == "CompiledBayesModel" and ".compile(" in r_concat)
            or symbol.endswith("_matrix")
            or symbol == "hierarchical_normal_model_configured"
        )
    if crate == "so-optim":
        return (
            (symbol in ("brent_min", "brent_root") and f"{symbol}_try" in r_used)
            or symbol == "golden_section_min_try"
            or (symbol == "project_simplex_in_place" and "project_simplex" in r_used)
        )
    if crate == "so-survival":
        return (
            (symbol == "logrank_test" and "weighted_logrank_test" in r_used)
            or (symbol == "concordance_index" and "concordance_index_details" in r_used)
            or (
                symbol in ("cox_zph_test", "cox_zph_test_with_coef")
                and ".cox_zph_test(" in r_concat
            )
        )
    if crate == "so-stats":
        return (
            symbol in ("pearson_corr", "spearman_corr") and f"{symbol[:-5]}_r" in r_used
        ) or symbol == "rank_data_into"
    if crate == "so-infer":
        return symbol in {
            "bca_ci_endpoints",
            "ess_bulk_chains",
            "ess_tail_chains",
            "eti_samples",
            "hdi_samples",
            "mcse_mean_chains",
            "mcse_sd_chains",
            "r_hat_chains",
        }
    return False


def scan_r_surface(
    r_root: Path,
    r_rel_label: str,
    so_dev_version: str,
    inventory: dict[str, Any],
    py_consumer: dict[str, Any],
) -> dict[str, Any]:
    """Scan optional companion `r-statoxide` repository read-only with relative paths."""
    rust_src_dir = r_root / "src" / "rust" / "src"
    r_files = sorted(rust_src_dir.rglob("*.rs")) if rust_src_dir.is_dir() else []
    r_consumer = scan_rust_consumer(r_files, inventory)

    cargo_toml = r_root / "src" / "rust" / "Cargo.toml"
    r_pkg_version = "unknown"
    target_so_versions: list[str] = []
    if cargo_toml.is_file():
        with cargo_toml.open("rb") as fh:
            manifest = tomllib.load(fh)
        r_pkg_version = str(manifest.get("package", {}).get("version", "unknown"))
        deps = manifest.get("dependencies", {})
        so_vers: set[str] = set()
        for dep_name, dep_spec in deps.items():
            if not dep_name.startswith("so-"):
                continue
            if isinstance(dep_spec, str):
                so_vers.add(dep_spec)
            elif isinstance(dep_spec, dict) and "version" in dep_spec:
                so_vers.add(str(dep_spec["version"]))
        target_so_versions = sorted(so_vers)

    ns_file = r_root / "NAMESPACE"
    ns_text = ns_file.read_text(encoding="utf-8") if ns_file.is_file() else ""
    ns_exports = re.findall(r"^export\(([^)]+)\)", ns_text, re.MULTILINE)
    s3_methods = re.findall(r"^S3method\(([^)]+)\)", ns_text, re.MULTILINE)

    ns_r_file = r_root / "R" / "namespace.R"
    so_env_counts: dict[str, int] = {}
    if ns_r_file.is_file():
        ns_r_text = ns_r_file.read_text(encoding="utf-8")
        for match in re.finditer(
            r"^\s{2}([a-z_]+)\s*=\s*make_locked_env\(list\(", ns_r_text, re.MULTILINE
        ):
            dom = match.group(1)
            idx = match.end()
            depth = 2
            while idx < len(ns_r_text) and depth > 0:
                if ns_r_text[idx] == "(":
                    depth += 1
                elif ns_r_text[idx] == ")":
                    depth -= 1
                idx += 1
            body = ns_r_text[match.end() : idx - 2]
            so_env_counts[dom] = len(
                re.findall(r"^\s{4}([a-zA-Z0-9_]+)\s*=\s*function\b", body, re.MULTILINE)
            )

    per_crate: dict[str, Any] = {}
    r_exposed_missing_in_py: dict[str, list[str]] = {}
    r_concat = r_consumer["concat_code"]

    for crate, cinfo in inventory.items():
        items = cinfo["items"]
        py_used = py_consumer["used_sets"][crate]
        r_used = r_consumer["used_sets"][crate]
        tier_a_all = sorted(k for k, v in items.items() if v["api_tier"] == "Tier A")
        r_missing_a = [k for k in tier_a_all if k not in r_used]
        r_missing_candidates = [
            k
            for k in r_missing_a
            if (crate, k) not in INTENTIONAL_RUST_ONLY_PLUMBING
            or (crate, k) in EQUIVALENT_COVERED_IN_PY
        ]
        r_genuine = [
            k
            for k in r_missing_candidates
            if not _is_r_equivalent_covered(crate, k, r_used, r_concat)
        ]
        missing_in_py = [
            k for k in r_genuine if k in py_used or (crate, k) in EQUIVALENT_COVERED_IN_PY
        ]
        missing_rust_only = [k for k in r_genuine if k not in missing_in_py]

        per_crate[crate] = {
            "tier_a_total": len(tier_a_all),
            "tier_a_in_r_direct": len(tier_a_all) - len(r_missing_a),
            "tier_a_genuine_missing_count": len(r_genuine),
            "tier_a_missing_exposed_in_py_count": len(missing_in_py),
            "tier_a_missing_exposed_in_py": missing_in_py,
            "tier_a_missing_rust_only_count": len(missing_rust_only),
            "tier_a_missing_rust_only": missing_rust_only,
        }

        r_only_a = [
            k
            for k in tier_a_all
            if k in r_used and k not in py_used and (crate, k) not in EQUIVALENT_COVERED_IN_PY
        ]
        if r_only_a:
            r_exposed_missing_in_py[crate] = r_only_a

    r_enum_gaps = check_enum_variant_gaps(inventory, r_consumer)
    mb_methods = [
        m["name"]
        for m in inventory.get("so-bayes", {})
        .get("items", {})
        .get("ModelBuilder", {})
        .get("methods", [])
    ]
    r_mb_missing = [
        m
        for m in mb_methods
        if m != "graph_mut" and f".{m}(" not in r_concat and f"::{m}(" not in r_concat
    ]

    return {
        "available": True,
        "repo_path": r_rel_label,
        "r_package_version": r_pkg_version,
        "so_dev_workspace_version": so_dev_version,
        "target_so_versions": target_so_versions,
        "namespace_exports_count": len(ns_exports),
        "s3_methods_count": len(s3_methods),
        "so_env_total_domain_bindings": sum(so_env_counts.values()),
        "so_env_domain_counts": so_env_counts,
        "total_genuine_tier_a_missing": sum(
            v["tier_a_genuine_missing_count"] for v in per_crate.values()
        ),
        "total_missing_exposed_in_py": sum(
            v["tier_a_missing_exposed_in_py_count"] for v in per_crate.values()
        ),
        "total_missing_rust_only": sum(
            v["tier_a_missing_rust_only_count"] for v in per_crate.values()
        ),
        "r_exposed_underlying_rust_tier_a_missing_in_py": r_exposed_missing_in_py,
        "model_builder_missing_non_plumbing_count": len(r_mb_missing),
        "model_builder_missing_non_plumbing": r_mb_missing,
        "infer_missing_prepared_fe_ols": "PreparedFeOls" not in r_concat,
        "missing_enum_variants_on_exposed_enums": r_enum_gaps,
        "per_crate": per_crate,
    }


def scan_rust_benches_and_dual_layout(repo_root: Path, inventory: dict[str, Any]) -> dict[str, Any]:
    """Audit Layer-1 Rust benchmark Tier-A coverage and explicit `RowMajor` + `ColMajor` tests."""
    per_crate_bench: dict[str, Any] = {}
    dual_layout_per_crate: dict[str, Any] = {}

    for crate, cinfo in inventory.items():
        snake_crate = crate.replace("-", "_")
        bdir = repo_root / "crates" / crate / "benches"
        bfiles = sorted(bdir.glob("*.rs")) if bdir.is_dir() else []

        bench_cases: list[str] = []
        bench_used_items: set[str] = set()
        bench_has_true_rm = False
        bench_has_copy_rm = False
        bench_has_cm = False
        bench_files_rel: list[str] = []

        for bfile in bfiles:
            bench_files_rel.append(bfile.relative_to(repo_root).as_posix())
            raw = bfile.read_text(encoding="utf-8")
            code_str = strip_rust_comments_and_strings(raw, preserve_strings=True)
            code = strip_rust_comments_and_strings(raw, preserve_strings=False)
            bench_cases.extend(RE_RUN_CASE.findall(code_str))
            for match in re.finditer(rf"\buse\s+({snake_crate}::[^;]+);", code, re.DOTALL):
                for full_path, _ in parse_use_tree(match.group(1)):
                    bench_used_items.add(full_path.split("::")[-1])
            for match in re.finditer(rf"\b{snake_crate}::([A-Za-z_][A-Za-z0-9_]*)", code):
                bench_used_items.add(match.group(1))
            if RE_TRUE_ROW_MAJOR.search(code):
                bench_has_true_rm = True
            if RE_COPY_ROW_MAJOR.search(code):
                bench_has_copy_rm = True
            if RE_COL_MAJOR.search(code):
                bench_has_cm = True

        tier_a_items = sorted(k for k, v in cinfo["items"].items() if v["api_tier"] == "Tier A")
        tier_a_non_plumbing = [
            k for k in tier_a_items if (crate, k) not in INTENTIONAL_RUST_ONLY_PLUMBING
        ]
        bench_tier_a_covered = sorted(set(tier_a_items) & bench_used_items)
        bench_tier_a_non_plumbing_missing = sorted(set(tier_a_non_plumbing) - bench_used_items)

        per_crate_bench[crate] = {
            "bench_files": bench_files_rel,
            "case_count": len(bench_cases),
            "tier_a_total": len(tier_a_items),
            "tier_a_benchmarked_count": len(bench_tier_a_covered),
            "tier_a_non_plumbing_missing_bench_count": len(bench_tier_a_non_plumbing_missing),
            "tier_a_non_plumbing_missing_bench": bench_tier_a_non_plumbing_missing,
            "bench_has_true_row_major": bench_has_true_rm,
            "bench_has_col_major": bench_has_cm,
            "bench_has_dual_layout": bench_has_true_rm and bench_has_cm,
            "bench_uses_copy_row_major_only": bench_has_copy_rm and not bench_has_true_rm,
        }

        # Dual-layout test audit across `src/*.rs` (`#[cfg(test)]`) and `tests/**/*.rs`.
        src_dir = repo_root / "crates" / crate / "src"
        test_dir = repo_root / "crates" / crate / "tests"
        non_empty_rm_tests: list[str] = []
        empty_only_rm_tests: list[str] = []
        copy_only_test_files: list[str] = []
        takes_mat_ref = False

        src_files = sorted(src_dir.rglob("*.rs")) if src_dir.is_dir() else []
        for path in src_files:
            stripped = strip_rust_comments_and_strings(path.read_text(encoding="utf-8"))
            if path.name != "tests.rs":
                non_t, _ = split_non_test_and_test(stripped)
                if "MatRef" in non_t:
                    takes_mat_ref = True

        test_sources = list(src_files) + (
            sorted(test_dir.rglob("*.rs")) if test_dir.is_dir() else []
        )
        for path in test_sources:
            stripped = strip_rust_comments_and_strings(path.read_text(encoding="utf-8"))
            is_dedicated_test = "tests" in path.relative_to(repo_root / "crates" / crate).parts or (
                path.name == "tests.rs"
            )
            tcode = stripped if is_dedicated_test else split_non_test_and_test(stripped)[1]
            if not tcode.strip():
                continue
            rel = path.relative_to(repo_root).as_posix()
            if RE_TRUE_ROW_MAJOR.search(tcode):
                for part in re.split(r"(?=\bfn\s+[A-Za-z0-9_]+\s*\()", tcode):
                    fm = re.match(r"\bfn\s+([A-Za-z0-9_]+)\s*\(", part)
                    if not fm or not RE_TRUE_ROW_MAJOR.search(part):
                        continue
                    rm_calls = re.findall(
                        r"(?:mat_ref_row_major|from_row_major_slice)\s*\(([^)]*)\)", part
                    )
                    if rm_calls and all(c.strip().startswith("&[]") for c in rm_calls):
                        empty_only_rm_tests.append(f"{rel}::{fm.group(1)}")
                    else:
                        non_empty_rm_tests.append(f"{rel}::{fm.group(1)}")
            elif RE_COPY_ROW_MAJOR.search(tcode):
                copy_only_test_files.append(rel)

        dual_layout_per_crate[crate] = {
            "is_matrix_taking_target": crate in MATRIX_TAKING_CRATES,
            "public_api_takes_mat_ref": takes_mat_ref,
            "has_non_empty_row_major_tests": len(non_empty_rm_tests) > 0,
            "non_empty_row_major_test_count": len(non_empty_rm_tests),
            "empty_only_row_major_test_count": len(empty_only_rm_tests),
            "copy_row_major_only_test_file_count": len(copy_only_test_files),
            "has_dual_layout_rust_bench": bench_has_true_rm and bench_has_cm,
        }

    matrix_present = [c for c in MATRIX_TAKING_CRATES if c in dual_layout_per_crate]
    bench_missing = [
        c for c in matrix_present if not dual_layout_per_crate[c]["has_dual_layout_rust_bench"]
    ]
    rm_test_missing = [
        c for c in matrix_present if not dual_layout_per_crate[c]["has_non_empty_row_major_tests"]
    ]

    return {
        "layer1_rust_benches": {
            "total_bench_cases": sum(b["case_count"] for b in per_crate_bench.values()),
            "total_tier_a_benchmarked": sum(
                b["tier_a_benchmarked_count"] for b in per_crate_bench.values()
            ),
            "total_tier_a_non_plumbing_missing_bench": sum(
                b["tier_a_non_plumbing_missing_bench_count"] for b in per_crate_bench.values()
            ),
            "per_crate": per_crate_bench,
        },
        "dual_layout_audit": {
            "matrix_taking_crates_total": len(matrix_present),
            "dual_layout_rust_bench_covered": len(matrix_present) - len(bench_missing),
            "dual_layout_rust_bench_missing": bench_missing,
            "non_empty_row_major_tests_covered": len(matrix_present) - len(rm_test_missing),
            "non_empty_row_major_tests_missing": rm_test_missing,
            "per_crate": dual_layout_per_crate,
        },
    }


def scan_rust_only_oracle_status(
    repo_root: Path,
    inventory: dict[str, Any],
    py_consumer: dict[str, Any],
    py_method_gaps: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit test & external oracle status for every genuine Rust-only Tier-A API."""
    stat_tests_dir = repo_root / "crates" / "statoxide" / "tests"
    stat_tests_txt = (
        "\n".join(
            strip_rust_comments_and_strings(p.read_text(encoding="utf-8"))
            for p in sorted(stat_tests_dir.rglob("*.rs"))
        )
        if stat_tests_dir.is_dir()
        else ""
    )

    eco_txt_cache: dict[str, str] = {}
    unit_txt_cache: dict[str, str] = {}

    def crate_test_texts(crate: str) -> tuple[str, str]:
        if crate not in eco_txt_cache:
            eco_dir = repo_root / "crates" / crate / "tests"
            eco_txt_cache[crate] = (
                "\n".join(
                    strip_rust_comments_and_strings(p.read_text(encoding="utf-8"))
                    for p in sorted(eco_dir.rglob("*.rs"))
                )
                if eco_dir.is_dir()
                else ""
            )
        if crate not in unit_txt_cache:
            src_dir = repo_root / "crates" / crate / "src"
            parts: list[str] = []
            for path in sorted(src_dir.rglob("*.rs")) if src_dir.is_dir() else []:
                stripped = strip_rust_comments_and_strings(path.read_text(encoding="utf-8"))
                parts.append(
                    stripped if path.name == "tests.rs" else split_non_test_and_test(stripped)[1]
                )
            unit_txt_cache[crate] = "\n".join(parts)
        return eco_txt_cache[crate], unit_txt_cache[crate]

    def build_record(
        crate: str, symbol: str, search_token: str, kind: str, rel_file: str
    ) -> dict[str, Any]:
        eco_txt, unit_txt = crate_test_texts(crate)
        token_re = re.compile(rf"\b{re.escape(search_token)}\b")
        in_eco = bool(token_re.search(eco_txt))
        in_umb = bool(token_re.search(stat_tests_txt))
        in_unit = bool(token_re.search(unit_txt))
        pinned = PINNED_EXTERNAL_ORACLES.get((crate, symbol))
        if not (in_eco or in_umb or in_unit):
            status = "untested_directly"
        elif pinned:
            status = "pinned_or_indirect_oracle_only"
        elif in_eco:
            status = "ecosystem_rust_test_only"
        else:
            status = "internal_unit_test_only_no_external_oracle"
        return {
            "crate": crate,
            "symbol": symbol,
            "kind": kind,
            "file": rel_file,
            "in_ecosystem_rust_tests": in_eco,
            "in_umbrella_tests": in_umb,
            "in_unit_tests": in_unit,
            "oracle_status": status,
            "note": pinned or "No live or pinned external ecosystem oracle found",
        }

    records: list[dict[str, Any]] = []
    for crate, cinfo in inventory.items():
        py_used = py_consumer["used_sets"][crate]
        for name, rec in sorted(cinfo["items"].items()):
            if (
                rec["api_tier"] != "Tier A"
                or name in py_used
                or (crate, name) in INTENTIONAL_RUST_ONLY_PLUMBING
            ):
                continue
            records.append(build_record(crate, name, name, rec["kind"], rec["file"]))

    for mg in py_method_gaps:
        crate = mg["crate"]
        struct_file = inventory[crate]["items"][mg["struct"]]["file"]
        records.append(build_record(crate, mg["qualified"], mg["method"], "method", struct_file))

    records.sort(key=lambda r: (r["crate"], r["symbol"]))
    no_ext_oracle = [
        r
        for r in records
        if r["oracle_status"] in ("internal_unit_test_only_no_external_oracle", "untested_directly")
    ]
    untested = [
        {"crate": r["crate"], "symbol": r["symbol"]}
        for r in records
        if r["oracle_status"] == "untested_directly"
    ]

    return {
        "total_genuine_rust_only_tier_a": len(records),
        "lacking_any_external_oracle_count": len(no_ext_oracle),
        "untested_directly_count": len(untested),
        "untested_directly": untested,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Permanent Shrinking Ratchet Evaluator & Top-Level Entrypoint
# ---------------------------------------------------------------------------


def evaluate_ratchet(
    umbrella: dict[str, Any],
    pyi_sync: dict[str, Any],
    python_surface: dict[str, Any],
    rust_only_oracles: dict[str, Any],
    *,
    tracked_python_gaps: dict[tuple[str, str], str] | None = None,
    tracked_zero_test_apis: dict[tuple[str, str], str] | None = None,
) -> dict[str, Any]:
    """Evaluate all four hard shrinking-ratchet gates and return structured findings."""
    py_baseline = TRACKED_PYTHON_TIER_A_GAPS if tracked_python_gaps is None else tracked_python_gaps
    zero_baseline = (
        TRACKED_ZERO_TEST_RUST_APIS if tracked_zero_test_apis is None else tracked_zero_test_apis
    )

    errors: list[str] = []

    # Gate 1: Every non-surface crate in `tools/policy.toml` must be re-exported by `statoxide`.
    umbrella_missing: list[str] = list(umbrella["crates_missing_from_umbrella"])
    if umbrella_missing:
        errors.append(
            "non-surface crates missing from crates/statoxide/src/lib.rs: "
            + ", ".join(umbrella_missing)
        )

    # Gate 2: Zero drift between `crates/so-py/src/*.rs` and `py-statoxide/statoxide/*.pyi`.
    drift_modules: list[str] = list(pyi_sync["drift_modules"])
    if drift_modules:
        details: list[str] = []
        for mod in drift_modules:
            info = pyi_sync["per_module"].get(mod, {})
            parts: list[str] = []
            if info.get("in_rs_only"):
                parts.append(f"in_rs_only={info['in_rs_only']}")
            if info.get("in_pyi_only"):
                parts.append(f"in_pyi_only={info['in_pyi_only']}")
            details.append(f"{mod} ({'; '.join(parts)})" if parts else mod)
        errors.append("so-py <-> .pyi stub drift detected: " + ", ".join(details))

    # Gate 3: Shrinking ratchet for Rust Tier-A APIs missing from `so-py`.
    py_baseline_keys = list(py_baseline.keys())
    if py_baseline_keys != sorted(py_baseline_keys):
        errors.append(
            "TRACKED_PYTHON_TIER_A_GAPS in tools/rust_surface_parity.py is not sorted by "
            "(crate, symbol)"
        )

    actual_py_gaps: set[tuple[str, str]] = set()
    for crate, g in python_surface["per_crate"].items():
        for sym in g["tier_a_genuine_missing"]:
            actual_py_gaps.add((crate, sym))
    for mg in python_surface["unexposed_tier_a_methods"]:
        actual_py_gaps.add((mg["crate"], mg["qualified"]))

    tracked_py_set = set(py_baseline_keys)
    new_py_gaps = sorted(actual_py_gaps - tracked_py_set)
    stale_py_gaps = sorted(tracked_py_set - actual_py_gaps)

    if new_py_gaps:
        errors.append(
            f"new untracked Rust Tier-A APIs missing from so-py ({len(new_py_gaps)}): "
            + ", ".join(f"{c}::{s}" for c, s in new_py_gaps)
            + " — bind in crates/so-py/src/ or document in TRACKED_PYTHON_TIER_A_GAPS"
        )
    if stale_py_gaps:
        errors.append(
            f"stale TRACKED_PYTHON_TIER_A_GAPS entries now resolved ({len(stale_py_gaps)}): "
            + ", ".join(f"{c}::{s}" for c, s in stale_py_gaps)
            + " — remove from tools/rust_surface_parity.py to shrink the ratchet"
        )

    # Gate 4: Shrinking ratchet for zero-direct-test Rust-only Tier-A APIs.
    zero_baseline_keys = list(zero_baseline.keys())
    if zero_baseline_keys != sorted(zero_baseline_keys):
        errors.append(
            "TRACKED_ZERO_TEST_RUST_APIS in tools/rust_surface_parity.py is not sorted by "
            "(crate, symbol)"
        )

    actual_zero_test: set[tuple[str, str]] = {
        (entry["crate"], entry["symbol"]) for entry in rust_only_oracles["untested_directly"]
    }
    tracked_zero_set = set(zero_baseline_keys)
    new_zero_test = sorted(actual_zero_test - tracked_zero_set)
    stale_zero_test = sorted(tracked_zero_set - actual_zero_test)

    if new_zero_test:
        errors.append(
            f"new zero-direct-test Rust-only Tier-A APIs ({len(new_zero_test)}): "
            + ", ".join(f"{c}::{s}" for c, s in new_zero_test)
            + " — add direct Rust tests before merging"
        )
    if stale_zero_test:
        errors.append(
            f"stale TRACKED_ZERO_TEST_RUST_APIS entries now tested ({len(stale_zero_test)}): "
            + ", ".join(f"{c}::{s}" for c, s in stale_zero_test)
            + " — remove from tools/rust_surface_parity.py to shrink the ratchet"
        )

    return {
        "ok": len(errors) == 0,
        "umbrella_missing_crates": umbrella_missing,
        "pyi_drift_modules": drift_modules,
        "python_tier_a_gaps": {
            "baseline_count": len(tracked_py_set),
            "actual_count": len(actual_py_gaps),
            "new_untracked": [f"{c}::{s}" for c, s in new_py_gaps],
            "stale_tracked": [f"{c}::{s}" for c, s in stale_py_gaps],
        },
        "zero_test_rust_apis": {
            "baseline_count": len(tracked_zero_set),
            "actual_count": len(actual_zero_test),
            "new_untracked": [f"{c}::{s}" for c, s in new_zero_test],
            "stale_tracked": [f"{c}::{s}" for c, s in stale_zero_test],
        },
        "errors": errors,
    }


def _workspace_version(repo_root: Path) -> str:
    cargo_toml = repo_root / "Cargo.toml"
    if not cargo_toml.is_file():
        return "unknown"
    with cargo_toml.open("rb") as fh:
        data = tomllib.load(fh)
    return str(data.get("workspace", {}).get("package", {}).get("version", "unknown"))


def scan_rust_surface_parity(
    repo_root: Path,
    crate_tiers: dict[str, str],
    *,
    r_repo: Path | None = None,
    no_r_repo: bool = False,
) -> dict[str, Any]:
    """Run the complete Rust public API & cross-surface parity audit."""
    non_surface_crates = [(c, t) for c, t in crate_tiers.items() if t != "surface"]
    inventory = {crate: scan_crate(repo_root, crate, tier) for crate, tier in non_surface_crates}

    so_py_dir = repo_root / "crates" / "so-py" / "src"
    py_files = sorted(so_py_dir.glob("*.rs")) if so_py_dir.is_dir() else []
    py_consumer = scan_rust_consumer(py_files, inventory)

    umbrella = scan_statoxide_umbrella(repo_root, inventory)
    pyi_sync = scan_pyi_and_so_py_sync(repo_root)
    py_enum_gaps = check_enum_variant_gaps(inventory, py_consumer)
    py_method_gaps = check_tier_a_method_gaps_so_py(repo_root, inventory, py_consumer)

    py_gaps_per_crate: dict[str, Any] = {}
    for crate, _ in non_surface_crates:
        items = inventory[crate]["items"]
        py_used = py_consumer["used_sets"][crate]
        tier_a_all = sorted(k for k, v in items.items() if v["api_tier"] == "Tier A")
        tier_b_all = sorted(k for k, v in items.items() if v["api_tier"] == "Tier B")

        py_missing_a = [k for k in tier_a_all if k not in py_used]
        py_missing_a_genuine = [
            k for k in py_missing_a if (crate, k) not in INTENTIONAL_RUST_ONLY_PLUMBING
        ]
        py_missing_a_equiv = [k for k in py_missing_a if (crate, k) in EQUIVALENT_COVERED_IN_PY]
        py_missing_a_plumbing = [
            k
            for k in py_missing_a
            if (crate, k) in INTENTIONAL_RUST_ONLY_PLUMBING
            and (crate, k) not in EQUIVALENT_COVERED_IN_PY
        ]
        py_gaps_per_crate[crate] = {
            "tier_a_total": len(tier_a_all),
            "tier_a_in_py_direct": len(tier_a_all) - len(py_missing_a),
            "tier_a_equiv_covered_in_py": len(py_missing_a_equiv),
            "tier_a_intentional_rust_plumbing": len(py_missing_a_plumbing),
            "tier_a_genuine_missing_count": len(py_missing_a_genuine),
            "tier_a_genuine_missing": py_missing_a_genuine,
            "tier_b_missing_from_py": [k for k in tier_b_all if k not in py_used],
        }

    mb_methods = [
        m["name"]
        for m in inventory.get("so-bayes", {})
        .get("items", {})
        .get("ModelBuilder", {})
        .get("methods", [])
    ]
    py_concat = py_consumer["concat_code"]
    py_mb_missing = [
        m
        for m in mb_methods
        if m != "graph_mut" and f".{m}(" not in py_concat and f"::{m}(" not in py_concat
    ]

    total_py_item_gaps = sum(v["tier_a_genuine_missing_count"] for v in py_gaps_per_crate.values())
    python_surface: dict[str, Any] = {
        "total_tier_a_items": sum(v["tier_a_total"] for v in py_gaps_per_crate.values()),
        "total_genuine_tier_a_items_missing": total_py_item_gaps,
        "total_tracked_tier_a_methods_missing": len(py_method_gaps),
        "total_genuine_tier_a_gaps": total_py_item_gaps + len(py_method_gaps),
        "total_missing_enum_variants": sum(len(g["missing_variants"]) for g in py_enum_gaps),
        "per_crate": py_gaps_per_crate,
        "unexposed_tier_a_methods": py_method_gaps,
        "missing_enum_variants": py_enum_gaps,
        "model_builder_missing_non_plumbing": py_mb_missing,
    }

    so_dev_version = _workspace_version(repo_root)
    r_root, r_rel_label = resolve_r_repo(repo_root, r_repo=r_repo, no_r_repo=no_r_repo)
    r_surface: dict[str, Any] = (
        scan_r_surface(r_root, r_rel_label, so_dev_version, inventory, py_consumer)
        if r_root is not None and r_rel_label is not None
        else {"available": False}
    )

    rust_bench_and_layout = scan_rust_benches_and_dual_layout(repo_root, inventory)
    rust_only_oracles = scan_rust_only_oracle_status(
        repo_root, inventory, py_consumer, py_method_gaps
    )
    ratchet = evaluate_ratchet(umbrella, pyi_sync, python_surface, rust_only_oracles)

    totals: Counter[str] = Counter()
    for crate, _ in non_surface_crates:
        for key, val in inventory[crate]["counts"].items():
            totals[key] += val

    inventory_summary = {
        "totals": dict(totals),
        "per_crate": {
            crate: {
                "workspace_tier": inventory[crate]["workspace_tier"],
                "counts": inventory[crate]["counts"],
                "not_reexported_at_own_crate_root": umbrella["per_crate"]
                .get(crate, {})
                .get("not_reexported_at_own_crate_root", []),
            }
            for crate, _ in non_surface_crates
        },
    }

    return {
        "so_dev_version": so_dev_version,
        "non_surface_crates": [c for c, _ in non_surface_crates],
        "inventory": inventory_summary,
        "statoxide_umbrella": umbrella,
        "so_py_stub_sync": pyi_sync,
        "python_surface": python_surface,
        "r_surface": r_surface,
        "rust_verification": {
            "layer1_rust_benches": rust_bench_and_layout["layer1_rust_benches"],
            "dual_layout_audit": rust_bench_and_layout["dual_layout_audit"],
            "rust_only_tier_a_oracle_audit": rust_only_oracles,
        },
        "ratchet": ratchet,
    }


# ---------------------------------------------------------------------------
# Concise Markdown & stdout renderers for `tools/coverage_report.py`
# ---------------------------------------------------------------------------


def render_markdown_section(parity: dict[str, Any]) -> list[str]:
    """Render concise, high-signal Markdown tables for `ecosystem-coverage.md`."""
    inv = parity["inventory"]
    totals = inv["totals"]
    umb = parity["statoxide_umbrella"]
    sync = parity["so_py_stub_sync"]
    py = parity["python_surface"]
    r_surf = parity["r_surface"]
    rv = parity["rust_verification"]
    benches = rv["layer1_rust_benches"]
    dl = rv["dual_layout_audit"]
    ora = rv["rust_only_tier_a_oracle_audit"]
    ratchet = parity["ratchet"]
    py_rat = ratchet["python_tier_a_gaps"]
    zt_rat = ratchet["zero_test_rust_apis"]

    lines: list[str] = [
        "",
        "## Rust Public API & Cross-Surface Parity",
        "",
        (
            f"- **Shrinking Ratchet Gate:** `{'PASS' if ratchet['ok'] else 'FAIL'}` — "
            f"`{umb['crates_reexported_count']}/{umb['crates_expected_count']}` crates in "
            f"`statoxide` umbrella, `{len(sync['drift_modules'])}/{sync['submodule_count']}` "
            f"`so-py` <-> `.pyi` drift (`{sync['total_submodule_pyi_symbols']}` symbols), "
            f"Python Tier-A ratchet `{py_rat['actual_count']}/{py_rat['baseline_count']}` "
            f"(`{py['total_genuine_tier_a_items_missing']}` items + "
            f"`{py['total_tracked_tier_a_methods_missing']}` tracked methods; "
            f"`{len(py_rat['new_untracked'])}` new, `{len(py_rat['stale_tracked'])}` stale), "
            f"Zero-direct-test Rust-only Tier-A ratchet "
            f"`{zt_rat['actual_count']}/{zt_rat['baseline_count']}` "
            f"(`{len(zt_rat['new_untracked'])}` new, `{len(zt_rat['stale_tracked'])}` stale)."
        ),
        (
            f"- **Rust Public API Inventory ({len(parity['non_surface_crates'])} non-surface "
            f"crates):** `{totals['total_items']}` items (`{totals['tier_a']}` Tier A, "
            f"`{totals['tier_b']}` Tier B, `{totals['tier_c']}` Tier C), "
            f"`{totals['pub_methods']}` pub methods, `{totals['external_reexports']}` external "
            f"re-exports; `statoxide::prelude` omits `{umb['prelude_tier_a_omissions_total']}` "
            f"Tier-A and `{umb['prelude_tier_b_omissions_total']}` Tier-B items (informational)."
        ),
        (
            f"- **Dual-Layout Audit ({dl['matrix_taking_crates_total']} matrix-taking crates, "
            f"informational):** `{dl['dual_layout_rust_bench_covered']}/"
            f"{dl['matrix_taking_crates_total']}` dual-layout Rust benches (missing: "
            + (
                ", ".join(f"`{c}`" for c in dl["dual_layout_rust_bench_missing"])
                if dl["dual_layout_rust_bench_missing"]
                else "none"
            )
            + f"); `{dl['non_empty_row_major_tests_covered']}/"
            f"{dl['matrix_taking_crates_total']}` non-empty `RowMajor` Rust test suites (missing: "
            + (
                ", ".join(f"`{c}`" for c in dl["non_empty_row_major_tests_missing"])
                if dl["non_empty_row_major_tests_missing"]
                else "none"
            )
            + ")."
        ),
        (
            f"- **Rust-Only Tier-A External Oracle Audit (informational):** "
            f"`{ora['total_genuine_rust_only_tier_a']}` Rust-only Tier-A APIs, "
            f"`{ora['lacking_any_external_oracle_count']}` lacking any external oracle, "
            f"`{ora['untested_directly_count']}` zero-direct-test ("
            + (
                ", ".join(f"`{e['crate']}::{e['symbol']}`" for e in ora["untested_directly"])
                if ora["untested_directly"]
                else "none"
            )
            + ")."
        ),
        "",
        "### Per-Crate Rust API, Python Parity & Dual-Layout Matrix",
        "",
        (
            "| Crate | Tier | Pub Items (Tier A) | Prelude (Tier-A Omit) | "
            "Py Direct / Equiv / Plumb | Py Gaps | Rust Bench Tier-A (Gap) | "
            "Dual-Layout Bench / RM Tests |"
        ),
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for crate in parity["non_surface_crates"]:
        c_inv = inv["per_crate"][crate]
        cnt = c_inv["counts"]
        c_umb = umb["per_crate"].get(crate, {})
        c_py = py["per_crate"][crate]
        c_bench = benches["per_crate"][crate]
        c_dl = dl["per_crate"][crate]

        dl_cell = (
            ("YES" if c_dl["has_dual_layout_rust_bench"] else "NO")
            + " / "
            + (
                f"YES ({c_dl['non_empty_row_major_test_count']})"
                if c_dl["has_non_empty_row_major_tests"]
                else "NO (0)"
            )
            if c_dl["is_matrix_taking_target"]
            else "-"
        )
        lines.append(
            f"| `{crate}` | `{c_inv['workspace_tier']}` | "
            f"{cnt['total_items']} ({cnt['tier_a']}) | "
            f"{c_umb.get('prelude_count', 0)}/{cnt['total_items']} "
            f"({c_umb.get('missing_tier_a_from_prelude_count', 0)}) | "
            f"{c_py['tier_a_in_py_direct']} / {c_py['tier_a_equiv_covered_in_py']} / "
            f"{c_py['tier_a_intentional_rust_plumbing']} | "
            f"{c_py['tier_a_genuine_missing_count']} | "
            f"{c_bench['tier_a_benchmarked_count']}/{c_bench['tier_a_total']} "
            f"({c_bench['tier_a_non_plumbing_missing_bench_count']}) | "
            f"{dl_cell} |"
        )

    if py["unexposed_tier_a_methods"]:
        lines.extend(
            [
                "",
                "### Tracked Unexposed Tier-A Methods in `so-py`",
                "",
                "| Crate | Rust Method | Missing Capability |",
                "| :--- | :--- | :--- |",
            ]
        )
        for mg in py["unexposed_tier_a_methods"]:
            lines.append(f"| `{mg['crate']}` | `{mg['qualified']}` | {mg['description']} |")

    if py["missing_enum_variants"]:
        variants_str = "; ".join(
            f"`{eg['crate']}::{eg['enum']}` missing {', '.join(f'`{v}`' for v in eg['missing_variants'])}"
            for eg in py["missing_enum_variants"]
        )
        lines.extend(["", f"- **Missing Tier-B Enum Variants in `so-py`:** {variants_str}"])

    lines.extend(["", "### Companion R Surface (`r-statoxide`, Optional / Informational)", ""])
    if not r_surf.get("available"):
        lines.append(
            "- Companion R repository not detected (single-repo CI mode; optional informational "
            "R parity scan skipped)."
        )
    else:
        lines.append(
            f"- **Repository:** `{r_surf['repo_path']}` (package `v{r_surf['r_package_version']}`, "
            f"targets `so-*` `{', '.join(r_surf['target_so_versions']) or 'unknown'}` vs "
            f"`so-dev` `v{r_surf['so_dev_workspace_version']}`): "
            f"`{r_surf['namespace_exports_count']}` exports, `{r_surf['s3_methods_count']}` S3 "
            f"methods, `{r_surf['so_env_total_domain_bindings']}` `so$<domain>` bindings."
        )
        lines.append(
            f"- **R Tier-A Parity Gaps:** `{r_surf['total_genuine_tier_a_missing']}` total "
            f"(`{r_surf['total_missing_exposed_in_py']}` already in Python `so-py` + "
            f"`{r_surf['total_missing_rust_only']}` Rust-only); "
            f"`ModelBuilder` missing `{r_surf['model_builder_missing_non_plumbing_count']}` "
            f"methods; `r`-exposed underlying Rust APIs missing in Python: "
            f"`{len(r_surf['r_exposed_underlying_rust_tier_a_missing_in_py'])}`."
        )
        lines.extend(
            [
                "",
                "| Crate | Rust Tier-A | Direct in R | Missing (in Py) | Missing (Rust-only) | Total Missing |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for crate in parity["non_surface_crates"]:
            g = r_surf["per_crate"][crate]
            if g["tier_a_genuine_missing_count"] == 0 and g["tier_a_in_r_direct"] == 0:
                continue
            lines.append(
                f"| `{crate}` | {g['tier_a_total']} | {g['tier_a_in_r_direct']} | "
                f"{g['tier_a_missing_exposed_in_py_count']} | "
                f"{g['tier_a_missing_rust_only_count']} | "
                f"**{g['tier_a_genuine_missing_count']}** |"
            )

    return lines


def render_stdout_lines(parity: dict[str, Any]) -> list[str]:
    """Render compact terminal summary lines for `tools/coverage_report.py`."""
    totals = parity["inventory"]["totals"]
    umb = parity["statoxide_umbrella"]
    sync = parity["so_py_stub_sync"]
    py = parity["python_surface"]
    r_surf = parity["r_surface"]
    dl = parity["rust_verification"]["dual_layout_audit"]
    ora = parity["rust_verification"]["rust_only_tier_a_oracle_audit"]
    ratchet = parity["ratchet"]
    py_rat = ratchet["python_tier_a_gaps"]
    zt_rat = ratchet["zero_test_rust_apis"]

    r_line = (
        f"{r_surf['repo_path']} v{r_surf['r_package_version']} "
        f"({r_surf['namespace_exports_count']} exports, "
        f"{r_surf['total_genuine_tier_a_missing']} Tier-A missing: "
        f"{r_surf['total_missing_exposed_in_py']} in Py + "
        f"{r_surf['total_missing_rust_only']} Rust-only)"
        if r_surf.get("available")
        else "not available (single-repo CI mode)"
    )

    return [
        "",
        "Rust Surface Parity & Shrinking Ratchet:",
        (
            f"  Rust Public API  : {totals['total_items']} items "
            f"(Tier A={totals['tier_a']}, Tier B={totals['tier_b']}, Tier C={totals['tier_c']}) | "
            f"{totals['pub_methods']} pub methods across {len(parity['non_surface_crates'])} crates"
        ),
        (
            f"  Umbrella / Stubs : {umb['crates_reexported_count']}/{umb['crates_expected_count']} "
            f"crates in statoxide | {len(sync['drift_modules'])}/{sync['submodule_count']} "
            f"so-py <-> .pyi drift ({sync['total_submodule_pyi_symbols']} stub symbols)"
        ),
        (
            f"  Py Tier-A Ratchet: {py_rat['actual_count']}/{py_rat['baseline_count']} tracked "
            f"({py['total_genuine_tier_a_items_missing']} items + "
            f"{py['total_tracked_tier_a_methods_missing']} methods; "
            f"{len(py_rat['new_untracked'])} new, {len(py_rat['stale_tracked'])} stale)"
        ),
        (
            f"  Zero-Test Ratchet: {zt_rat['actual_count']}/{zt_rat['baseline_count']} tracked "
            f"({len(zt_rat['new_untracked'])} new, {len(zt_rat['stale_tracked'])} stale) | "
            f"{ora['lacking_any_external_oracle_count']}/{ora['total_genuine_rust_only_tier_a']} "
            "Rust-only lack external oracle"
        ),
        (
            f"  Dual-Layout ({dl['matrix_taking_crates_total']}) : "
            f"{dl['dual_layout_rust_bench_covered']}/{dl['matrix_taking_crates_total']} "
            "dual-layout Rust benches (missing: "
            + (
                ", ".join(dl["dual_layout_rust_bench_missing"])
                if dl["dual_layout_rust_bench_missing"]
                else "none"
            )
            + ")"
        ),
        (
            f"  RowMajor Tests   : {dl['non_empty_row_major_tests_covered']}/"
            f"{dl['matrix_taking_crates_total']} matrix crates (missing: "
            + (
                ", ".join(dl["non_empty_row_major_tests_missing"])
                if dl["non_empty_row_major_tests_missing"]
                else "none"
            )
            + ")"
        ),
        f"  Companion R Repo : {r_line}",
        f"  Ratchet Status   : {'PASS' if ratchet['ok'] else 'FAIL'}",
    ]
