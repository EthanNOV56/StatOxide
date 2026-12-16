//! Authoritative dense, sparse, banded, matrix-equation, and HDFE linear algebra kernel
//! for StatOxide.
//!
//! `so-linalg` is the sole workspace crate permitted to depend directly on `faer`.
//! Core vocabulary types (`Mat`, `MatRef`, `MatMut`, `Col`, `ColRef`, `ColMut`,
//! `Row`, `RowRef`, `RowMut`, `Side`, `Par`, `Scale`) are re-exported at the crate
//! root so higher tiers never depend on `faer` directly.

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

pub use faer::{
    Col, ColMut, ColRef, Mat, MatMut, MatRef, Par, Row, RowMut, RowRef, Scale, Side,
    get_global_parallelism, set_global_parallelism,
};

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
pub use sparse::{SparseCsc, solve_banded_spd};
pub use view::{
    col_ref_from_slice, col_to_vec, dot, frobenius_norm, gram_xtwx, gram_xtwx_with_par, gram_xtx,
    gram_xtx_with_par, l2_norm, mat_from_row_major, mat_ref_col_major, mat_ref_row_major,
    mat_to_row_major, outer_product, trace, validate_finite_mat,
};

/// Returns `true` when executing inside an outer Rayon worker thread.
#[inline]
pub(crate) fn in_outer_rayon_worker() -> bool {
    #[cfg(feature = "rayon")]
    {
        rayon::current_thread_index().is_some()
    }
    #[cfg(not(feature = "rayon"))]
    {
        false
    }
}

/// Select `Par::Seq` when global parallelism is `Seq`, when already executing inside an
/// outer Rayon worker thread (preventing nested thread-pool contention), or when matrix
/// dimensions/FLOPs fall below the multi-threading amortization threshold.
#[inline]
pub(crate) fn auto_factor_par(m: usize, n: usize) -> Par {
    let global = faer::get_global_parallelism();
    if matches!(global, Par::Seq) || in_outer_rayon_worker() {
        return Par::Seq;
    }
    let k = m.min(n);
    let work = (m as u128)
        .saturating_mul(n as u128)
        .saturating_mul(k as u128);
    if k < 128 || work < 16_000_000 {
        Par::Seq
    } else {
        global
    }
}

/// Select `Par::Seq` for GEMM / triangular kernels when global parallelism is `Seq`,
/// inside an outer Rayon worker thread, or below the BLAS-3 threading threshold.
#[inline]
pub(crate) fn auto_gemm_par(m: usize, n: usize, k: usize) -> Par {
    let global = faer::get_global_parallelism();
    if matches!(global, Par::Seq) || in_outer_rayon_worker() {
        return Par::Seq;
    }
    let work = (m as u128)
        .saturating_mul(n as u128)
        .saturating_mul(k as u128);
    if m.min(n) < 64 || work < 32_000_000 {
        Par::Seq
    } else {
        global
    }
}
