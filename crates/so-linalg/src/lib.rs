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
pub mod group;
pub mod hdfe;
pub mod matrix_eq;
pub mod sparse;
pub mod view;

pub use linearspan::{Col, ColMut, ColRef, Mat, MatMut, MatRef, Par, exact_pow2_scale};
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

pub use decomp::{CholeskySolver, ColPivQrSolver, LuSolver, SvdSolver, SymEigSolver};
pub use group::{
    MeanEstimateParts, MeanResidualsParts, accurate_mean, accurate_mean_and_residuals,
    dd_add_with_err, group_sum_rows, group_sum_rows_coded, group_sum_slice_coded_into,
    mean_estimate_parts, neumaier_sum, two_sum,
};
pub use hdfe::{HdfeDemeanOutput, HdfeResult, HdfeSpec};
pub use matrix_eq::{
    khatri_rao, kronecker, solve_discrete_lyapunov, solve_discrete_sylvester, woodbury_update,
};
pub use sparse::{SparseCsc, banded_spd_trace_ainv_b, solve_banded_spd};
pub use view::{
    col_ref_from_slice, col_to_vec, dot, frobenius_norm, gram_xtwx, gram_xtwx_with_par, gram_xtx,
    gram_xtx_with_par, l2_norm, mat_from_row_major, mat_mul, mat_mul_t, mat_ref_col_major,
    mat_ref_row_major, mat_to_row_major, mat_vec_mul, mat_vec_mul_into, outer_product,
    sum_triple_products, trace, validate_finite_mat,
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
