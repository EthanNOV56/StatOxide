//! Authoritative dense, sparse, banded, matrix-equation, and HDFE linear algebra kernel
//! for StatOxide.
//!
//! LinearSpan owns the numerical kernels. This crate owns StatOxide's
//! error mapping, statistical reductions, HDFE and parallelism policy.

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

pub mod decomp;
pub mod fft;
pub mod group;
pub mod hdfe;
pub mod matrix_eq;
pub mod sparse;
pub mod view;
pub mod vml;

pub use linearspan::blas::{givens_rotation, householder_reflector};
pub use linearspan::dense::qr::{
    merge_triangular_qr, merge_triangular_qr_into, triangular_qr_merge_workspace_bytes,
    triangular_qr_panel_workspace_bytes, update_triangular_qr_panel_in_place,
};
pub use linearspan::{
    Col, ColMut, ColRef, Mat, MatMut, MatRef, NeumaierSum, Par, Workspace, exact_pow2_scale,
    with_fma, with_simd,
};
use std::sync::RwLock;

static GLOBAL_PAR: RwLock<Par> = RwLock::new(Par::Auto);

/// Set the process-wide default for StatOxide factorizations and matrix products.
pub fn set_global_parallelism(par: Par) {
    *GLOBAL_PAR
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = par;
}

/// Return the requested parallelism before applying size and nesting thresholds.
#[must_use]
pub fn get_global_parallelism() -> Par {
    *GLOBAL_PAR
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub use decomp::{
    CholeskyJitterPolicy, CholeskySolver, ColPivQrSolver, EquilibratedCholesky, EquilibratedLu,
    EquilibratedQrMat, GenSymEig, LowRankWoodbury, LuSolver, SvdSolver, SymEigSolver,
    cholesky_packed_lower_in_place, cholesky_with_jitter, factor_equilibrated_qr_mat,
    generalized_eigenvalues, givens_qr_merge_in_place, givens_qr_update_row_in_place,
    invert_symmetric_spd, ordered_q_columns, packed_lower_len, real_eigenvalues,
    scale_upper_col_pow2_in_place, solve_symmetric_toeplitz_into, symmetric_inverse_or_pinv,
    trsv_packed_lower_in_place, trsv_packed_lower_t_in_place,
};
pub use group::{
    MeanEstimateParts, MeanResidualsParts, accurate_mean, accurate_mean_and_residuals,
    dd_add_with_err, group_sum_rows, group_sum_rows_coded, group_sum_slice_coded_into,
    mean_estimate_parts, neumaier_sum, two_sum,
};
pub use hdfe::{HdfeDemeanOutput, HdfeResult, HdfeSlopeSpec, HdfeSpec};
pub use matrix_eq::{
    khatri_rao, kronecker, solve_discrete_lyapunov, solve_discrete_sylvester, woodbury_update,
};
pub use sparse::{
    SparseCholesky, SparseSelInv, SymbolicSparseCholesky, sparse_spd_trace_ainv_b_with_workspace,
};
pub use sparse::{
    SparseCsc, banded_spd_trace_ainv_b, pcg_op_workspace_bytes, solve_banded_spd,
    solve_spd_cg_op_unpreconditioned_into,
};
pub use view::{
    L2NormAccumulator, LowRankPlusDiag, PrevalidatedMat, ProductWorkspace, axpy,
    col_ref_from_slice, col_to_vec, column_dot, compensated_dot, compensated_gemv_into,
    compensated_gemv_t_into, dot, dot_gradual, frobenius_inner, frobenius_norm, gemv_gradual_into,
    gemv_t_gradual_into, ger_into, gram_xtwx, gram_xtwx_with_par, gram_xtx, gram_xtx_with_par,
    inf_norm, l2_norm, mat_add, mat_axpy_in_place, mat_from_row_major, mat_max_abs, mat_mul,
    mat_mul_into, mat_mul_t, mat_mul_with_par, mat_ref_col_major, mat_ref_row_major,
    mat_scal_in_place, mat_sub, mat_to_row_major, mat_vec_mul, mat_vec_mul_into, mat_vec_update,
    max_asymmetry, mirror_lower_to_upper_in_place, nearest_pow2_scale, outer_product,
    pow2_exponent, quad_form, scal, scale_by_pow2_exp, shrink_off_diagonal_in_place,
    solve_lower_in_place, solve_lower_transpose_in_place, solve_lower_tri_mat,
    solve_upper_in_place, solve_upper_transpose_in_place, sterbenz_anchor, sum_triple_products,
    symmetrize, symv_into, syr_into, syr2_into, syrk_plus_diag_into, trace,
    trmm_lower_left_in_place, trmm_lower_lower_in_place, trmm_lower_t_right_in_place,
    trmv_lower_in_place, trmv_lower_t_in_place, two_prod, validate_finite_mat, weighted_dot,
    weighted_l2_norm, xpby,
};

/// Convert a LinearSpan failure to the corresponding statistical diagnostic.
pub fn map_error(error: linearspan::Error) -> so_core::SoError {
    use linearspan::Error;
    use so_core::SoError;
    match error {
        Error::InvalidInput { detail } => SoError::InvalidInput(detail),
        Error::DimensionMismatch {
            context,
            expected,
            actual,
        } => SoError::DimensionMismatch {
            context,
            expected,
            actual,
        },
        Error::NonFiniteInput { name, index } => SoError::NonFiniteInput { name, index },
        Error::SingularMatrix { detail } => SoError::SingularMatrix(detail),
        Error::NotPositiveDefinite { .. } => SoError::SingularMatrix(error.to_string()),
        Error::ConvergenceFailure {
            algorithm,
            iterations,
            detail,
        } => SoError::ConvergenceFailure {
            algorithm,
            iterations,
            detail,
        },
        Error::NumericalInstability { detail } => SoError::NumericalInstability(detail),
        Error::AllocationFailed { .. } => SoError::NumericalInstability(error.to_string()),
    }
}

// Let LinearSpan decide when threading pays off, then apply the process
// budget. Avoid locking the global setting for small calls and nested work.
#[inline]
fn apply_budget(policy: Par) -> Par {
    if !cfg!(feature = "rayon") || policy == Par::Seq {
        Par::Seq
    } else {
        get_global_parallelism()
    }
}

#[inline]
fn auto_factor_par(m: usize, n: usize) -> Par {
    apply_budget(linearspan::core::auto_factor_par(m, n))
}

#[inline]
fn auto_gemm_par(m: usize, n: usize, k: usize) -> Par {
    apply_budget(linearspan::core::auto_gemm_par(m, k, n))
}

#[cfg(test)]
mod reference;
