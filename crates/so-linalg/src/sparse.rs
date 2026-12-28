//! Sparse Compressed Sparse Column (CSC) linear algebra and exact $O(n b^2)$
//! banded symmetric positive definite (SPD) Cholesky solvers.

use linearspan::sparse::{
    CscView, SparseCholesky as LsSparseCholesky, SparseSelInv as LsSparseSelInv,
    SymbolicSparseCholesky as LsSymbolicSparseCholesky,
};
use linearspan::{CscMat, Mat, Workspace};
use so_core::{SoError, SoResult, validate_finite_slice, validate_positive};

/// Compressed Sparse Column (CSC) matrix backed by LinearSpan.
///
/// Duplicate coordinates supplied during construction are deterministically summed.
#[derive(Debug, Clone)]
pub struct SparseCsc {
    inner: CscMat,
}

impl SparseCsc {
    /// Construct a `nrows x ncols` sparse CSC matrix from `(row, col, value)` triplets.
    ///
    /// Duplicate `(row, col)` entries are summed deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if dimensions are zero or any coordinate is out
    /// of bounds, [`SoError::NonFiniteInput`] if any value is non-finite, or
    /// [`SoError::NumericalInstability`] on sparse index/allocation failure.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> SoResult<Self> {
        if nrows == 0 || ncols == 0 {
            return Err(SoError::InvalidInput(format!(
                "SparseCsc::from_triplets: dimensions must be positive, got {nrows}x{ncols}"
            )));
        }
        let inner = CscMat::from_triplets(nrows, ncols, triplets).map_err(crate::map_error)?;
        Ok(Self { inner })
    }

    /// Construct a validated owned CSC matrix from raw `col_ptr`, `row_idx`, and `values`
    /// buffers, preserving explicit `0.0` entries on the structural pattern.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
    /// [`SoError::NonFiniteInput`] if the CSC buffers violate structural or finiteness invariants.
    pub fn from_csc(
        nrows: usize,
        ncols: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<usize>,
        values: Vec<f64>,
    ) -> SoResult<Self> {
        let inner =
            CscMat::new(nrows, ncols, col_ptr, row_idx, values).map_err(crate::map_error)?;
        Ok(Self { inner })
    }

    /// Scatter `(row, col, value)` entries into a pre-allocated `dst_values` buffer matching
    /// this matrix's fixed CSC structural pattern, without altering `col_ptr` or `row_idx`.
    ///
    /// `dst_values` is zeroed before accumulation so unvisited pattern slots retain explicit
    /// `0.0` values and duplicate coordinates sum deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `dst_values.len() != self.nnz()`,
    /// [`SoError::NonFiniteInput`] if any entry value is non-finite, or
    /// [`SoError::InvalidInput`] if any `(row, col)` lies outside the fixed CSC pattern.
    pub fn scatter_values_into(
        &self,
        entries: &[(usize, usize, f64)],
        dst_values: &mut [f64],
    ) -> SoResult<()> {
        scatter_into_csc_pattern(
            self.nrows(),
            self.ncols(),
            self.col_ptr(),
            self.row_idx(),
            entries,
            dst_values,
        )
    }

    /// Number of rows.
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    /// Number of columns.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    /// Number of stored non-zero entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    /// Lookup entry `(row, col)`, returning `0.0` if absent or out of bounds.
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> f64 {
        self.inner.get_or_zero(row, col)
    }

    /// CSC column pointer slice of length `ncols + 1`.
    #[must_use]
    pub fn col_ptr(&self) -> &[usize] {
        self.inner.col_ptr()
    }

    /// CSC row index slice.
    #[must_use]
    pub fn row_idx(&self) -> &[usize] {
        self.inner.row_idx()
    }

    /// CSC non-zero values slice.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        self.inner.values()
    }

    /// Convert to a dense [`Mat<f64>`].
    ///
    /// Returns an error if the dense shape or its allocation is too large.
    pub fn to_dense(&self) -> SoResult<Mat<f64>> {
        let data = self.inner.to_dense_col_major().map_err(crate::map_error)?;
        Mat::from_col_major_vec(data, self.nrows(), self.ncols()).map_err(crate::map_error)
    }

    /// Compute the sparse matrix-vector product $y = A x$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.len() != self.ncols()`, or
    /// [`SoError::NonFiniteInput`] if `x` contains non-finite values.
    pub fn spmv(&self, x: &[f64]) -> SoResult<Vec<f64>> {
        linearspan::sparse::spmv_csc(self.inner.as_view(), x).map_err(crate::map_error)
    }

    /// Solve a symmetric positive definite linear system $A x = b$ via
    /// Jacobi-preconditioned Conjugate Gradient (zero fill-in, zero allocations inside
    /// the iteration loop).
    ///
    /// The matrix `self` must store the full symmetric matrix (both upper and lower
    /// triangles) so `spmv` computes $A p$ accurately.
    ///
    /// Convergence is declared when $\|b - A x\|_2 \le \text{tol} \cdot \|b\|_2$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] for non-square or mismatched RHS,
    /// [`SoError::InvalidInput`] if `tol <= 0` or `max_iter == 0`,
    /// [`SoError::NonFiniteInput`] if `b` or `tol` is non-finite,
    /// [`SoError::SingularMatrix`] if any diagonal entry or curvature $p^\top A p$ is non-positive,
    /// or [`SoError::ConvergenceFailure`] if tolerance is not achieved within `max_iter`.
    pub fn solve_spd_cg(&self, b: &[f64], tol: f64, max_iter: usize) -> SoResult<Vec<f64>> {
        validate_positive("tol", tol)?;
        if max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SparseCsc::solve_spd_cg: max_iter must be at least 1".to_owned(),
            ));
        }

        self.inner
            .solve_spd_cg(b, tol, max_iter)
            .map_err(crate::map_error)
    }

    /// Solve a symmetric positive definite linear system $A x = b$ via exact sparse
    /// simplicial Cholesky factorization ($L L^\top$ with AMD fill-reducing
    /// ordering) provided by LinearSpan.
    ///
    /// Only the lower triangular part (`row >= col`) of `self` is accessed, so both
    /// full symmetric and lower-triangular sparse representations are accepted.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] for non-square or mismatched RHS,
    /// [`SoError::NonFiniteInput`] if `b` contains non-finite values,
    /// [`SoError::SingularMatrix`] if `self` is not strictly positive definite, or
    /// [`SoError::NumericalInstability`] if sparse symbolic/numeric allocation fails.
    pub fn solve_spd_cholesky(&self, b: &[f64]) -> SoResult<Vec<f64>> {
        self.inner.solve_spd_cholesky(b).map_err(crate::map_error)
    }
}

/// Scatter `(row, col, value)` entries into a fixed CSC value slice (`dst_values`),
/// preserving exact structural indices (`col_ptr`, `row_idx`) and explicit `0.0`s.
fn scatter_into_csc_pattern(
    nrows: usize,
    ncols: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    entries: &[(usize, usize, f64)],
    dst_values: &mut [f64],
) -> SoResult<()> {
    let nnz = row_idx.len();
    if dst_values.len() != nnz {
        return Err(SoError::DimensionMismatch {
            context: "scatter_values_into destination slice".to_owned(),
            expected: nnz,
            actual: dst_values.len(),
        });
    }
    dst_values.fill(0.0);
    for (idx, &(row, col, val)) in entries.iter().enumerate() {
        if !val.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "scatter_values_into entry".to_owned(),
                index: idx,
            });
        }
        if row >= nrows || col >= ncols {
            return Err(SoError::InvalidInput(format!(
                "scatter_values_into: coordinate ({row}, {col}) out of bounds for {nrows}x{ncols}"
            )));
        }
        let start = col_ptr[col];
        let end = col_ptr[col + 1];
        let rows = &row_idx[start..end];
        let pos = rows.binary_search(&row).map_err(|_| {
            SoError::InvalidInput(format!(
                "scatter_values_into: coordinate ({row}, {col}) is not in the fixed CSC pattern"
            ))
        })?;
        let updated = dst_values[start + pos] + val;
        if !updated.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "scatter_values_into: non-finite sum at ({row}, {col})"
            )));
        }
        dst_values[start + pos] = updated;
    }
    Ok(())
}

/// Extract the strictly lower-triangular (`row >= col`) CSC structural pattern from `col_ptr`
/// and `row_idx`.
fn extract_lower_pattern(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let mut lower_col_ptr = Vec::with_capacity(n + 1);
    lower_col_ptr.push(0);
    let mut lower_row_idx = Vec::new();
    for col in 0..n {
        let rows = &row_idx[col_ptr[col]..col_ptr[col + 1]];
        let off = rows.partition_point(|&r| r < col);
        lower_row_idx.extend_from_slice(&rows[off..]);
        lower_col_ptr.push(lower_row_idx.len());
    }
    (lower_col_ptr, lower_row_idx)
}

/// Reusable fill-reducing symbolic analysis for 3-phase sparse Cholesky factorization
/// ($P D A D P^\top = L L^\top$) backed by LinearSpan.
///
/// Stores the fixed lower-triangle (`row >= col`) CSC structural pattern alongside the
/// AMD ordering and elimination tree so repeated numeric refactorizations scatter values
/// in place without altering structural indices.
#[derive(Debug, Clone)]
pub struct SymbolicSparseCholesky {
    inner: LsSymbolicSparseCholesky,
    lower_col_ptr: Vec<usize>,
    lower_row_idx: Vec<usize>,
}

impl SymbolicSparseCholesky {
    /// Analyze the lower-triangle (`row >= col`) sparsity pattern of a square [`SparseCsc`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `pattern` is not square, or
    /// [`SoError::NumericalInstability`] if symbolic allocation or nonzero counts overflow.
    pub fn analyze(pattern: &SparseCsc) -> SoResult<Self> {
        let n = pattern.nrows();
        if pattern.ncols() != n {
            return Err(SoError::DimensionMismatch {
                context: "SymbolicSparseCholesky::analyze matrix must be square".to_owned(),
                expected: n,
                actual: pattern.ncols(),
            });
        }
        let inner =
            LsSymbolicSparseCholesky::analyze(pattern.inner.as_view()).map_err(crate::map_error)?;
        let (lower_col_ptr, lower_row_idx) =
            extract_lower_pattern(n, pattern.col_ptr(), pattern.row_idx());
        Ok(Self {
            inner,
            lower_col_ptr,
            lower_row_idx,
        })
    }

    /// Analyze a square lower-triangular (`row >= col`) CSC structural pattern directly
    /// from `(n, lower_col_ptr, lower_row_idx)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::DimensionMismatch`] if the CSC
    /// buffers are invalid or contain strict upper-triangle (`row < col`) entries.
    pub fn analyze_lower_pattern(
        n: usize,
        lower_col_ptr: Vec<usize>,
        lower_row_idx: Vec<usize>,
    ) -> SoResult<Self> {
        if lower_col_ptr.len() != n.saturating_add(1) {
            return Err(SoError::DimensionMismatch {
                context: "SymbolicSparseCholesky::analyze_lower_pattern col_ptr".to_owned(),
                expected: n.saturating_add(1),
                actual: lower_col_ptr.len(),
            });
        }
        let nnz = lower_row_idx.len();
        for col in 0..n {
            let start = lower_col_ptr[col];
            let end = lower_col_ptr[col + 1];
            if end < start || end > nnz {
                return Err(SoError::InvalidInput(format!(
                    "SymbolicSparseCholesky::analyze_lower_pattern: invalid column range [{start}..{end}] at col {col}"
                )));
            }
            for &row in &lower_row_idx[start..end] {
                if row < col {
                    return Err(SoError::InvalidInput(format!(
                        "SymbolicSparseCholesky::analyze_lower_pattern: strict upper entry ({row}, {col}) not permitted"
                    )));
                }
            }
        }
        let zeros = vec![0.0_f64; nnz];
        let view =
            CscView::new(n, n, &lower_col_ptr, &lower_row_idx, &zeros).map_err(crate::map_error)?;
        let inner = LsSymbolicSparseCholesky::analyze(view).map_err(crate::map_error)?;
        Ok(Self {
            inner,
            lower_col_ptr,
            lower_row_idx,
        })
    }

    /// Scatter lower-triangle `(row, col, value)` entries (`row >= col`) into `dst_values`
    /// matching this symbolic factor's fixed lower-triangle CSC structural pattern.
    ///
    /// `dst_values` is zeroed before accumulation so explicit `0.0`s are preserved and
    /// subsequent [`SparseCholesky::refactor_values_into`] calls never alter structural indices.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `dst_values.len() != self.lower_nnz()`,
    /// [`SoError::NonFiniteInput`] if any value is non-finite, or [`SoError::InvalidInput`]
    /// if any `(row, col)` has `row < col` or lies outside the fixed lower-triangle pattern.
    pub fn scatter_values_into(
        &self,
        entries: &[(usize, usize, f64)],
        dst_values: &mut [f64],
    ) -> SoResult<()> {
        let n = self.len();
        scatter_into_csc_pattern(
            n,
            n,
            &self.lower_col_ptr,
            &self.lower_row_idx,
            entries,
            dst_values,
        )
    }

    /// Exact [`Workspace`] byte capacity required for zero-allocation numeric factorization.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NumericalInstability`] if the workspace size overflows `isize::MAX`.
    pub fn factor_workspace_bytes(&self) -> SoResult<usize> {
        self.inner
            .factor_workspace_bytes()
            .map_err(crate::map_error)
    }

    /// Matrix dimension `n`.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` if `n == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Number of stored nonzeros in the lower-triangular Cholesky factor $L$.
    #[inline]
    #[must_use]
    pub fn nnz_l(&self) -> usize {
        self.inner.nnz_l()
    }

    /// Number of stored entries in the fixed lower-triangle CSC input pattern.
    #[inline]
    #[must_use]
    pub fn lower_nnz(&self) -> usize {
        self.lower_row_idx.len()
    }

    /// Fixed lower-triangle CSC input column pointers (length `n + 1`).
    #[inline]
    #[must_use]
    pub fn lower_col_ptr(&self) -> &[usize] {
        &self.lower_col_ptr
    }

    /// Fixed lower-triangle CSC input row indices (length `lower_nnz()`).
    #[inline]
    #[must_use]
    pub fn lower_row_idx(&self) -> &[usize] {
        &self.lower_row_idx
    }

    /// Fill-reducing permutation of length `n`.
    #[inline]
    #[must_use]
    pub fn perm(&self) -> &[usize] {
        self.inner.perm()
    }

    /// Inverse permutation of length `n`.
    #[inline]
    #[must_use]
    pub fn inv_perm(&self) -> &[usize] {
        self.inner.inv_perm()
    }

    /// CSC column pointers of factor $L$ (length `n + 1`).
    #[inline]
    #[must_use]
    pub fn col_ptr(&self) -> &[usize] {
        self.inner.col_ptr()
    }

    /// Postordered elimination tree of $P A P^\top$.
    #[inline]
    #[must_use]
    pub fn parent(&self) -> &[usize] {
        self.inner.parent()
    }
}

/// Reusable symmetric sparse selected inverse $A^{-1}$ on the filled Cholesky sparsity
/// pattern $\operatorname{pattern}(P^\top (L + L^\top) P)$ in original coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseSelInv {
    inner: LsSparseSelInv,
}

impl SparseSelInv {
    /// Preallocate a reusable [`SparseSelInv`] buffer matching the filled Cholesky sparsity
    /// pattern $\operatorname{pattern}(P^\top (L + L^\top) P)$ of `symbolic`, without requiring
    /// a numeric [`SparseCholesky`] factor beforehand.
    ///
    /// Pairing `SparseSelInv::from_symbolic(&sym)` with [`SparseCholesky::selected_inverse_into`]
    /// and a pre-sized [`Workspace`] enables strictly zero-allocation selected inversion
    /// starting at iteration 0.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NumericalInstability`] if the symmetric nonzero count overflows `usize`
    /// or buffer allocation fails.
    pub fn from_symbolic(symbolic: &SymbolicSparseCholesky) -> SoResult<Self> {
        let inner = LsSparseSelInv::from_symbolic(&symbolic.inner).map_err(crate::map_error)?;
        Ok(Self { inner })
    }

    /// Number of rows (`n`).
    #[inline]
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    /// Number of columns (`n`).
    #[inline]
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    /// Matrix dimension (`n`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` if `n == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Total number of stored symmetric entries (`2 * nnz(L) - n`).
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    /// Canonical CSC column pointers (length `n + 1`).
    #[inline]
    #[must_use]
    pub fn col_ptr(&self) -> &[usize] {
        self.inner.col_ptr()
    }

    /// Canonical strictly-increasing CSC row indices (length `nnz()`).
    #[inline]
    #[must_use]
    pub fn row_idx(&self) -> &[usize] {
        self.inner.row_idx()
    }

    /// Stored inverse values $(A^{-1})_{i, j}$ on the filled Cholesky pattern.
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[f64] {
        self.inner.values()
    }

    /// Borrow `(row_indices, values)` for `col`, or `None` if `col >= ncols()`.
    #[inline]
    #[must_use]
    pub fn col_entries(&self, col: usize) -> Option<(&[usize], &[f64])> {
        self.inner.col_entries(col)
    }

    /// Look up $(A^{-1})_{\text{row}, \text{col}}$ if `(row, col)` lies in the filled
    /// Cholesky sparsity pattern, returning `None` outside that pattern or out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<f64> {
        self.inner.get(row, col)
    }

    /// Convert this selected inverse into an owned symmetric [`SparseCsc`] without copying.
    ///
    /// # Errors
    ///
    /// Propagates any CSC validation error.
    pub fn into_csc(self) -> SoResult<SparseCsc> {
        let inner = self.inner.into_csc().map_err(crate::map_error)?;
        Ok(SparseCsc { inner })
    }
}

/// Reusable 3-phase sparse Cholesky factorization $P D A D P^\top = L L^\top$ with fail-closed
/// validity tracking and zero-allocation numeric refactorization, triangular solves, and
/// Takahashi selected inversion.
#[derive(Debug, Clone)]
pub struct SparseCholesky {
    symbolic: SymbolicSparseCholesky,
    inner: LsSparseCholesky,
    valid: bool,
}

impl SparseCholesky {
    #[inline]
    fn ensure_valid(&self) -> SoResult<()> {
        if !self.valid {
            return Err(SoError::SingularMatrix(
                "SparseCholesky factor is invalid after a failed refactorization".to_owned(),
            ));
        }
        Ok(())
    }

    /// Factorize a symmetric positive definite [`SparseCsc`] in one shot (symbolic + numeric).
    ///
    /// Only the lower triangle (`row >= col`) of `a` is accessed.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`],
    /// [`SoError::SingularMatrix`] if `a` is not strictly SPD, or
    /// [`SoError::NumericalInstability`].
    pub fn factor(a: &SparseCsc) -> SoResult<Self> {
        let symbolic = SymbolicSparseCholesky::analyze(a)?;
        let mut ws = Workspace::new();
        Self::factor_with_symbolic(&symbolic, a, &mut ws)
    }

    /// Factorize a symmetric positive definite [`SparseCsc`] reusing a precomputed
    /// [`SymbolicSparseCholesky`] and scratch [`Workspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InvalidInput`] on pattern mismatch,
    /// [`SoError::SingularMatrix`] if `a` is not strictly SPD, or [`SoError::NumericalInstability`].
    pub fn factor_with_symbolic(
        symbolic: &SymbolicSparseCholesky,
        a: &SparseCsc,
        ws: &mut Workspace,
    ) -> SoResult<Self> {
        let inner = LsSparseCholesky::factor_with_symbolic(&symbolic.inner, a.inner.as_view(), ws)
            .map_err(crate::map_error)?;
        Ok(Self {
            symbolic: symbolic.clone(),
            inner,
            valid: true,
        })
    }

    /// Factorize directly from a flat value slice `lower_values` matching
    /// `symbolic.lower_col_ptr()` and `symbolic.lower_row_idx()`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `lower_values.len() != symbolic.lower_nnz()`,
    /// [`SoError::NonFiniteInput`] if any value is non-finite, [`SoError::SingularMatrix`]
    /// if the matrix is not strictly SPD, or [`SoError::NumericalInstability`].
    pub fn factor_values_with_symbolic(
        symbolic: &SymbolicSparseCholesky,
        lower_values: &[f64],
        ws: &mut Workspace,
    ) -> SoResult<Self> {
        let n = symbolic.len();
        let view = CscView::new(
            n,
            n,
            &symbolic.lower_col_ptr,
            &symbolic.lower_row_idx,
            lower_values,
        )
        .map_err(crate::map_error)?;
        let inner = LsSparseCholesky::factor_with_symbolic(&symbolic.inner, view, ws)
            .map_err(crate::map_error)?;
        Ok(Self {
            symbolic: symbolic.clone(),
            inner,
            valid: true,
        })
    }

    /// Refactorize a new [`SparseCsc`] in place with the same lower-triangle (`row >= col`)
    /// sparsity pattern using reusable `ws` (zero heap allocations once `ws` is sized).
    ///
    /// Fail-closed: if refactorization fails (for example on a non-SPD trial matrix),
    /// `self.is_valid()` becomes `false` and all subsequent `log_det`, `solve_into`, and
    /// `selected_inverse_into` calls return [`SoError::SingularMatrix`] until a subsequent
    /// refactorization succeeds.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InvalidInput`] on pattern mismatch,
    /// [`SoError::SingularMatrix`] if `a` is not strictly SPD, or [`SoError::NumericalInstability`].
    pub fn refactor_into(&mut self, a: &SparseCsc, ws: &mut Workspace) -> SoResult<()> {
        self.valid = false;
        self.inner
            .refactor_into(a.inner.as_view(), ws)
            .map_err(crate::map_error)?;
        self.valid = true;
        Ok(())
    }

    /// Refactorize directly from a flat value slice `lower_values` matching the fixed
    /// lower-triangle CSC structural pattern in `self.symbolic()` (zero heap allocations).
    ///
    /// Fail-closed: any failed trial marks `self.is_valid() == false` so stale factors or
    /// `NaN` log-determinants can never leak into downstream calls.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `lower_values.len() != self.symbolic().lower_nnz()`,
    /// [`SoError::NonFiniteInput`] if any value is non-finite, [`SoError::SingularMatrix`] if
    /// the matrix is not strictly SPD, or [`SoError::NumericalInstability`].
    pub fn refactor_values_into(
        &mut self,
        lower_values: &[f64],
        ws: &mut Workspace,
    ) -> SoResult<()> {
        self.valid = false;
        let n = self.symbolic.len();
        let view = CscView::new(
            n,
            n,
            &self.symbolic.lower_col_ptr,
            &self.symbolic.lower_row_idx,
            lower_values,
        )
        .map_err(crate::map_error)?;
        self.inner
            .refactor_into(view, ws)
            .map_err(crate::map_error)?;
        self.valid = true;
        Ok(())
    }

    /// Returns `true` iff the most recent factorization or refactorization succeeded.
    #[inline]
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    /// Borrow the reusable [`SymbolicSparseCholesky`] associated with this factor.
    #[inline]
    #[must_use]
    pub const fn symbolic(&self) -> &SymbolicSparseCholesky {
        &self.symbolic
    }

    /// Exact [`Workspace`] byte capacity required for zero-allocation [`Self::refactor_into`]
    /// and [`Self::refactor_values_into`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NumericalInstability`] if the workspace byte count overflows.
    pub fn refactor_workspace_bytes(&self) -> SoResult<usize> {
        self.inner
            .refactor_workspace_bytes()
            .map_err(crate::map_error)
    }

    /// Exact [`Workspace`] byte capacity required for zero-allocation
    /// [`Self::selected_inverse_into`], [`Self::inverse_diag_into`], and
    /// [`sparse_spd_trace_ainv_b_with_workspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NumericalInstability`] if the workspace byte count overflows.
    pub fn selinv_workspace_bytes(&self) -> SoResult<usize> {
        self.inner
            .selinv_workspace_bytes()
            .map_err(crate::map_error)
    }

    /// Natural logarithm of the determinant $\ln \det(A)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] if this factor was invalidated by a failed
    /// refactorization, or [`SoError::NumericalInstability`] if `log_det` is non-finite.
    pub fn log_det(&self) -> SoResult<f64> {
        self.ensure_valid()?;
        let ld = self.inner.log_det();
        if !ld.is_finite() {
            return Err(SoError::NumericalInstability(
                "SparseCholesky::log_det produced non-finite value".to_owned(),
            ));
        }
        Ok(ld)
    }

    /// Solve $A x = b$, returning $x$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] if invalidated, or propagates dimension,
    /// finiteness, and numerical errors from LinearSpan.
    pub fn solve(&self, b: &[f64]) -> SoResult<Vec<f64>> {
        self.ensure_valid()?;
        self.inner.solve(b).map_err(crate::map_error)
    }

    /// Solve $A x = b$ into `x` using caller-supplied scratch slice `work` (length `>= self.len()`),
    /// performing zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] if invalidated, or propagates dimension,
    /// finiteness, and numerical errors from LinearSpan.
    pub fn solve_into(&self, b: &[f64], x: &mut [f64], work: &mut [f64]) -> SoResult<()> {
        self.ensure_valid()?;
        self.inner.solve_into(b, x, work).map_err(crate::map_error)
    }

    /// Compute exact entries of $A^{-1}$ on the filled Cholesky sparsity pattern via
    /// Takahashi selected inversion.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] if invalidated, or propagates numerical errors.
    pub fn selected_inverse(&self) -> SoResult<SparseSelInv> {
        self.ensure_valid()?;
        let inner = self.inner.selected_inverse().map_err(crate::map_error)?;
        Ok(SparseSelInv { inner })
    }

    /// Recompute exact entries of $A^{-1}$ on the filled Cholesky pattern into a
    /// preallocated [`SparseSelInv`] using `ws` (zero heap allocations once `ws` is sized).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] if invalidated, [`SoError::DimensionMismatch`] or
    /// [`SoError::InvalidInput`] if `out` has an incompatible symbolic pattern, or
    /// [`SoError::NumericalInstability`] on overflow/underflow.
    pub fn selected_inverse_into(
        &self,
        out: &mut SparseSelInv,
        ws: &mut Workspace,
    ) -> SoResult<()> {
        self.ensure_valid()?;
        self.inner
            .selected_inverse_into(&mut out.inner, ws)
            .map_err(crate::map_error)
    }

    /// Compute the exact diagonal $\operatorname{diag}(A^{-1})$ via sparse selected inversion.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] if invalidated, or propagates numerical errors.
    pub fn inverse_diag(&self) -> SoResult<Vec<f64>> {
        self.ensure_valid()?;
        self.inner.inverse_diag().map_err(crate::map_error)
    }

    /// Compute the exact diagonal $\operatorname{diag}(A^{-1})$ into `diag_out` using `ws`
    /// (zero heap allocations once `ws` is sized).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] if invalidated, [`SoError::DimensionMismatch`] on
    /// length mismatch, or [`SoError::NumericalInstability`].
    pub fn inverse_diag_into(&self, diag_out: &mut [f64], ws: &mut Workspace) -> SoResult<()> {
        self.ensure_valid()?;
        self.inner
            .inverse_diag_into(diag_out, ws)
            .map_err(crate::map_error)
    }

    /// Matrix dimension `n`.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` if `n == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Total number of stored nonzeros in the lower-triangular Cholesky factor $L$.
    #[inline]
    #[must_use]
    pub fn nnz_l(&self) -> usize {
        self.inner.nnz_l()
    }

    /// Fill-reducing permutation of length `n`.
    #[inline]
    #[must_use]
    pub fn perm(&self) -> &[usize] {
        self.inner.perm()
    }

    /// Inverse permutation of length `n`.
    #[inline]
    #[must_use]
    pub fn inv_perm(&self) -> &[usize] {
        self.inner.inv_perm()
    }
}

/// Compute the exact trace $\operatorname{tr}(A^{-1} B)$ for a factored sparse SPD matrix
/// $A$ and a symmetric matrix $B$ whose lower-triangle (`row >= col`) sparsity pattern lies
/// inside the filled Cholesky pattern $\operatorname{pattern}(P^\top (L + L^\top) P)$,
/// using reusable scratch `ws` (zero heap allocations once `ws` is sized).
///
/// # Errors
///
/// Returns [`SoError::SingularMatrix`] if `factor` was invalidated by a failed
/// refactorization, [`SoError::DimensionMismatch`] if `b` is not `n x n`,
/// [`SoError::InvalidInput`] if `b` has a lower-triangle entry outside the filled Cholesky
/// pattern, or [`SoError::NumericalInstability`] on overflow/underflow.
pub fn sparse_spd_trace_ainv_b_with_workspace(
    factor: &SparseCholesky,
    b: &SparseCsc,
    ws: &mut Workspace,
) -> SoResult<f64> {
    factor.ensure_valid()?;
    linearspan::sparse::sparse_spd_trace_ainv_b_with_workspace(&factor.inner, b.inner.as_view(), ws)
        .map_err(crate::map_error)
}

/// Solve a banded symmetric positive definite system $A x = b$ in $O(n b^2)$ time and
/// $O(n b)$ memory via exact banded Cholesky factorization ($A = L L^\top$).
///
/// Ideal for tridiagonal ($b = 1$) and pentadiagonal ($b = 2$) systems such as the
/// Hodrick–Prescott filter ($I + \lambda D_2^\top D_2$) and cubic smoothing splines.
///
/// After factorization, check for Schur pivots at most 1/1024 of the
/// original diagonal. For flagged systems, reuse the factor for LinearSpan's
/// iterative refinement (up to four corrections). The pivot test is a
/// heuristic, not a condition bound.
///
/// # Band Storage Layout
///
/// `lower_bands` has length $b + 1$, where $b$ is the half-bandwidth:
/// - `lower_bands[0]` has length $n$ and stores the main diagonal $A_{j, j}$.
/// - `lower_bands[k]` ($1 \le k \le b$) stores the $k$-th subdiagonal $A_{j + k, j}$
///   at index $j \in [0, n - k)$. Both compact length `n - k` and LAPACK/SciPy-style
///   padded length `n` (ignoring the trailing `k` entries) are accepted.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `lower_bands` or `b` is empty or bandwidth $\ge n$,
/// [`SoError::DimensionMismatch`] if any band length is incompatible with `b.len()`,
/// [`SoError::NonFiniteInput`] if any active entry or RHS element is non-finite, or
/// [`SoError::SingularMatrix`] if `A` is not strictly positive definite.
pub fn solve_banded_spd(lower_bands: &[Vec<f64>], b: &[f64]) -> SoResult<Vec<f64>> {
    if lower_bands.is_empty() {
        return Err(SoError::InvalidInput(
            "solve_banded_spd: lower_bands must contain at least the main diagonal".to_owned(),
        ));
    }
    let n = b.len();
    if n == 0 {
        return Err(SoError::InvalidInput(
            "solve_banded_spd: rhs must be non-empty".to_owned(),
        ));
    }
    let bw = lower_bands.len() - 1;
    if bw >= n {
        return Err(SoError::InvalidInput(format!(
            "solve_banded_spd: half-bandwidth ({bw}) must be strictly less than dimension ({n})"
        )));
    }
    validate_finite_slice("b", b)?;

    let bands: Vec<_> = lower_bands.iter().map(Vec::as_slice).collect();
    if bands[0].len() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_banded_spd main diagonal".to_owned(),
            expected: n,
            actual: bands[0].len(),
        });
    }
    let factor = linearspan::BandedCholesky::factor(&bands).map_err(crate::map_error)?;
    // Preserve the HP filter's small-pivot trigger. LinearSpan evaluates
    // compensated residuals and checks convergence of successive corrections.
    if bw == 0
        || !bands[0]
            .iter()
            .enumerate()
            .any(|(i, &d)| factor.factor_entry(i, i) <= d.sqrt() / 32.0)
    {
        return factor.solve(b).map_err(crate::map_error);
    }
    let bytes =
        linearspan::Workspace::bytes_for::<f64>(n.saturating_mul(2)).map_err(crate::map_error)?;
    let mut ws = linearspan::Workspace::with_capacity_bytes(bytes).map_err(crate::map_error)?;
    let mut x = vec![0.; n];
    factor
        .solve_refined_into(&bands, b, &mut x, &mut ws)
        .map_err(crate::map_error)?;
    Ok(x)
}

/// Return the 64-byte aligned [`Workspace`] byte budget for
/// [`solve_spd_cg_op_unpreconditioned_into`] on an `n`-dimensional linear system.
pub fn pcg_op_workspace_bytes(n: usize) -> SoResult<usize> {
    linearspan::pcg_op_workspace_bytes(n).map_err(crate::map_error)
}

/// Solve an `n`-dimensional symmetric positive-definite linear system $A x = b$ via
/// unpreconditioned matrix-free Conjugate Gradient using reusable scratch `ws`.
///
/// The slice `x` supplies the initial guess and is overwritten with the solution. Returns the
/// number of CG iterations executed.
pub fn solve_spd_cg_op_unpreconditioned_into<FA>(
    n: usize,
    mut apply_a: FA,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
    ws: &mut Workspace,
) -> SoResult<usize>
where
    FA: FnMut(&[f64], &mut [f64]) -> SoResult<()>,
{
    let mut callback_err: Option<SoError> = None;
    let res = linearspan::solve_spd_cg_op_unpreconditioned_into(
        n,
        |p, ap| match apply_a(p, ap) {
            Ok(()) => Ok(()),
            Err(err) => {
                callback_err = Some(err);
                Err(linearspan::Error::NumericalInstability {
                    detail: String::new(),
                })
            }
        },
        b,
        x,
        tol,
        max_iter,
        ws,
    );
    match res {
        Ok(iters) => Ok(iters),
        Err(err) => Err(callback_err.unwrap_or_else(|| crate::map_error(err))),
    }
}

/// Trace of A⁻¹B for two symmetric band matrices in lower-band storage.
/// Used by penalized smoothing fits to evaluate effective degrees of freedom.
pub fn banded_spd_trace_ainv_b(a: &[Vec<f64>], b: &[Vec<f64>]) -> SoResult<f64> {
    let a: Vec<_> = a.iter().map(Vec::as_slice).collect();
    let b: Vec<_> = b.iter().map(Vec::as_slice).collect();
    let factor = linearspan::BandedCholesky::factor(&a).map_err(crate::map_error)?;
    linearspan::banded_spd_trace_ainv_b(&factor, &b).map_err(crate::map_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decomp::CholeskySolver;
    use crate::view::col_ref_from_slice;

    #[test]
    fn oversized_sparse_shape_fails_only_on_dense_conversion() {
        let sp = SparseCsc::from_triplets(usize::MAX, 2, &[]).unwrap();
        assert!(matches!(sp.to_dense(), Err(SoError::InvalidInput(_))));
    }

    #[test]
    fn banded_trace_counts_both_triangles_and_ignores_padding() {
        // A^{-1} = [[3, -1], [-1, 2]] / 5.
        let a = [vec![2., 3.], vec![1.]];
        let b = [vec![7., 11.], vec![4., f64::NAN]];
        let trace = banded_spd_trace_ainv_b(&a, &b).unwrap();
        assert!((trace - 7.).abs() < 1e-13);
        assert!(matches!(
            banded_spd_trace_ainv_b(&a, &[vec![f64::NAN, 1.]]),
            Err(SoError::NonFiniteInput { .. })
        ));
    }

    #[test]
    fn sparse_and_banded_errors_keep_statoxide_diagnostics() {
        let a = SparseCsc::from_triplets(2, 2, &[(0, 0, 2.0), (1, 1, -1.0)]).unwrap();
        assert!(matches!(
            a.solve_spd_cholesky(&[1.0, 1.0]),
            Err(SoError::SingularMatrix(_))
        ));
        assert!(matches!(
            a.solve_spd_cg(&[1.0, 1.0], 1e-8, 10),
            Err(SoError::SingularMatrix(_))
        ));
        assert!(matches!(
            a.spmv(&[1.0, f64::NAN]),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            a.spmv(&[1.0]),
            Err(SoError::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            solve_banded_spd(&[vec![0.0]], &[1.0]),
            Err(SoError::SingularMatrix(_))
        ));
        assert!(matches!(
            solve_banded_spd(&[vec![0.0]], &[1.0, 2.0]),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            SparseCsc::from_triplets(1, 1, &[(0, 0, f64::MAX), (0, 0, f64::MAX)]),
            Err(SoError::NumericalInstability(_))
        ));
    }

    fn build_hp_filter_bands(n: usize, lambda: f64) -> Vec<Vec<f64>> {
        // A = I + lambda * D2^T D2 (pentadiagonal SPD for n >= 4, lambda > 0)
        let mut d0 = vec![1.0 + 6.0 * lambda; n];
        d0[0] = 1.0 + lambda;
        d0[n - 1] = 1.0 + lambda;
        d0[1] = 1.0 + 5.0 * lambda;
        d0[n - 2] = 1.0 + 5.0 * lambda;

        let mut d1 = vec![-4.0 * lambda; n - 1];
        d1[0] = -2.0 * lambda;
        d1[n - 2] = -2.0 * lambda;

        let d2 = vec![lambda; n - 2];
        vec![d0, d1, d2]
    }

    #[test]
    fn small_schur_pivots_preserve_constant_solutions_across_bandwidths() {
        // Every row sums to one. Before refinement the final HP cycle
        // was -3.23e-11 despite a constant input.
        for bands in [
            build_hp_filter_bands(5, 14400.0),
            vec![vec![100000001.; 2], vec![-100000000., f64::NAN]],
        ] {
            // The small scale requires exact replay of the product tails.
            for scale in [1.0, 2.0_f64.powi(-950)] {
                let rhs = vec![10. * scale; bands[0].len()];
                let trend = solve_banded_spd(&bands, &rhs).unwrap();
                for value in trend {
                    assert!((value / scale - 10.).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn banded_spd_hp_filter_matches_dense_cholesky_and_preserves_linear_trend() {
        let n = 40;
        let lambda = 1600.0;
        let bands = build_hp_filter_bands(n, lambda);

        // Build identical dense matrix for reference verification.
        let mut dense = Mat::<f64>::zeros(n, n);
        for (k, band) in bands.iter().enumerate() {
            for (j, &val) in band.iter().enumerate() {
                dense[(j + k, j)] = val;
                dense[(j, j + k)] = val;
            }
        }

        let y: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64;
                2.5 + 0.4 * t + (0.3 * t).sin() * 1.2
            })
            .collect();

        let x_banded = solve_banded_spd(&bands, &y).unwrap();
        let chol = CholeskySolver::factor(dense.as_ref()).unwrap();
        let x_dense = chol.solve(col_ref_from_slice(&y)).unwrap();

        for (i, &xb) in x_banded.iter().enumerate() {
            assert!(
                (xb - x_dense[i]).abs() < 1e-11,
                "HP mismatch at {i}: banded={xb} vs dense={}",
                x_dense[i]
            );
        }

        // Exact linear trend y_t = a + c*t is a fixed point of HP filter (D2 y = 0).
        let linear: Vec<f64> = (0..n).map(|i| 3.0 - 0.75 * (i as f64)).collect();
        let trend = solve_banded_spd(&bands, &linear).unwrap();
        for (i, (&t, &orig)) in trend.iter().zip(linear.iter()).enumerate() {
            assert!((t - orig).abs() < 1e-10, "linear trend drift at {i}");
        }

        // Also verify LAPACK/SciPy padded band length n works identically.
        let mut padded = bands.clone();
        padded[1].push(999.0);
        padded[2].extend_from_slice(&[999.0, 999.0]);
        let x_padded = solve_banded_spd(&padded, &y).unwrap();
        for (&a, &b) in x_banded.iter().zip(x_padded.iter()) {
            assert!((a - b).abs() < 1e-14);
        }
    }

    #[test]
    fn sparse_csc_cg_and_cholesky_match_dense_solve() {
        // 25x25 symmetric diagonally dominant sparse SPD matrix with duplicate triplet summing.
        let n = 25;
        let mut triplets = Vec::new();
        for i in 0..n {
            // Split diagonal across two duplicate triplets to verify deterministic summing.
            triplets.push((i, i, 3.0));
            triplets.push((i, i, 2.5));
            if i + 1 < n {
                triplets.push((i, i + 1, -1.0));
                triplets.push((i + 1, i, -1.0));
            }
            if i + 4 < n {
                triplets.push((i, i + 4, -0.35));
                triplets.push((i + 4, i, -0.35));
            }
        }

        let sp = SparseCsc::from_triplets(n, n, &triplets).unwrap();
        assert!((sp.get(0, 0) - 5.5).abs() < 1e-14);

        let b: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 13) as f64 - 5.0).collect();

        let x_cg = sp.solve_spd_cg(&b, 1e-12, 500).unwrap();
        let x_chol = sp.solve_spd_cholesky(&b).unwrap();

        let dense = sp.to_dense().unwrap();
        let dense_chol = CholeskySolver::factor(dense.as_ref()).unwrap();
        let x_dense = dense_chol.solve(col_ref_from_slice(&b)).unwrap();

        for i in 0..n {
            assert!((x_cg[i] - x_dense[i]).abs() < 1e-10);
            assert!((x_chol[i] - x_dense[i]).abs() < 1e-12);
        }

        // Verify spmv residual ||A x - b||_2 < 1e-11
        let ax = sp.spmv(&x_chol).unwrap();
        let res_sq: f64 = ax
            .iter()
            .zip(b.iter())
            .map(|(&a, &bi)| (a - bi).powi(2))
            .sum();
        assert!(res_sq.sqrt() < 1e-11);
    }

    #[test]
    fn matrix_free_unpreconditioned_cg_matches_dense_and_propagates_callback_error() {
        let n = 6;
        let bytes = pcg_op_workspace_bytes(n).unwrap();
        assert!(bytes >= n * 4 * size_of::<f64>());
        let mut ws = Workspace::with_capacity_bytes(bytes).unwrap();
        let cap = ws.capacity_bytes();

        // 1D tridiagonal SPD operator A: diag = 4, off-diag = -1.
        let b = [3.0, 2.0, 2.0, 2.0, 2.0, 3.0];
        let mut x = [0.0; 6];
        let iters = solve_spd_cg_op_unpreconditioned_into(
            n,
            |p, ap| {
                for i in 0..n {
                    let mut acc = 4.0 * p[i];
                    if i > 0 {
                        acc -= p[i - 1];
                    }
                    if i + 1 < n {
                        acc -= p[i + 1];
                    }
                    ap[i] = acc;
                }
                Ok(())
            },
            &b,
            &mut x,
            1e-12,
            50,
            &mut ws,
        )
        .unwrap();
        assert!(iters > 0 && iters <= n);
        assert_eq!(ws.capacity_bytes(), cap);
        for &xi in &x {
            assert!((xi - 1.0).abs() < 1e-12, "got {xi}");
        }

        // Callback SoError must round-trip untouched.
        let mut x_err = [0.0; 6];
        let err = solve_spd_cg_op_unpreconditioned_into(
            n,
            |_p, _ap| Err(SoError::InvalidInput("custom operator abort".to_owned())),
            &b,
            &mut x_err,
            1e-12,
            10,
            &mut ws,
        )
        .unwrap_err();
        assert!(matches!(err, SoError::InvalidInput(ref msg) if msg == "custom operator abort"));
    }

    #[test]
    fn three_phase_cholesky_selinv_trace_and_fail_closed_guard() {
        // 5x5 tridiagonal SPD matrix A and symmetric matrix B on the same lower pattern.
        let n = 5;
        let a_triplets = [
            (0, 0, 4.0),
            (1, 0, -1.0),
            (1, 1, 4.0),
            (2, 1, -1.0),
            (2, 2, 4.0),
            (3, 2, -1.0),
            (3, 3, 4.0),
            (4, 3, -1.0),
            (4, 4, 4.0),
        ];
        let a_csc = SparseCsc::from_triplets(n, n, &a_triplets).unwrap();
        let sym = SymbolicSparseCholesky::analyze(&a_csc).unwrap();
        assert_eq!(sym.len(), n);
        assert_eq!(sym.lower_nnz(), a_triplets.len());

        let mut vals = vec![0.0_f64; sym.lower_nnz()];
        sym.scatter_values_into(&a_triplets, &mut vals).unwrap();

        let ws_bytes = sym.factor_workspace_bytes().unwrap();
        let mut ws = Workspace::with_capacity_bytes(ws_bytes.max(1024)).unwrap();
        let mut chol = SparseCholesky::factor_values_with_symbolic(&sym, &vals, &mut ws).unwrap();
        assert!(chol.is_valid());

        // Compare against dense Cholesky inverse, log_det, solve, and trace(A^-1 B).
        let mut dense_a = Mat::<f64>::zeros(n, n);
        for &(r, c, v) in &a_triplets {
            dense_a[(r, c)] = v;
            dense_a[(c, r)] = v;
        }
        let dense_chol = CholeskySolver::factor(dense_a.as_ref()).unwrap();
        let dense_inv = dense_chol.inverse().unwrap();

        assert!((chol.log_det().unwrap() - dense_chol.log_det()).abs() < 1e-13);

        let b_rhs = [1.0, -2.0, 3.0, -1.5, 0.5];
        let mut x_sp = vec![0.0; n];
        let mut solve_work = vec![0.0; n];
        chol.solve_into(&b_rhs, &mut x_sp, &mut solve_work).unwrap();
        let x_dense = dense_chol.solve(col_ref_from_slice(&b_rhs)).unwrap();
        for i in 0..n {
            assert!((x_sp[i] - x_dense[i]).abs() < 1e-13);
        }

        let selinv_bytes = chol.selinv_workspace_bytes().unwrap();
        let mut selinv_ws = Workspace::with_capacity_bytes(selinv_bytes).unwrap();
        let mut selinv = chol.selected_inverse().unwrap();
        let cap_before = selinv_ws.capacity_bytes();
        chol.selected_inverse_into(&mut selinv, &mut selinv_ws)
            .unwrap();
        assert_eq!(selinv_ws.capacity_bytes(), cap_before);
        for &(r, c, _) in &a_triplets {
            let got = selinv.get(r, c).unwrap();
            assert!((got - dense_inv[(r, c)]).abs() < 1e-13);
            assert_eq!(selinv.get(r, c), selinv.get(c, r));
        }

        let b_triplets = [
            (0, 0, 2.0),
            (1, 0, 0.5),
            (1, 1, 3.0),
            (2, 1, -0.25),
            (2, 2, 1.5),
            (3, 2, 0.4),
            (3, 3, 2.5),
            (4, 3, -0.7),
            (4, 4, 1.0),
        ];
        let b_csc = SparseCsc::from_triplets(n, n, &b_triplets).unwrap();
        let tr_sp = sparse_spd_trace_ainv_b_with_workspace(&chol, &b_csc, &mut selinv_ws).unwrap();
        let mut tr_dense = 0.0;
        for &(r, c, v) in &b_triplets {
            if r == c {
                tr_dense += dense_inv[(r, r)] * v;
            } else {
                tr_dense += 2.0 * dense_inv[(r, c)] * v;
            }
        }
        assert!((tr_sp - tr_dense).abs() < 1e-13);

        // Scatter explicit 0.0 on off-diagonals (fixed structural pattern preserved!) and refactor.
        let diag_only = [
            (0, 0, 2.0),
            (1, 1, 3.0),
            (2, 2, 4.0),
            (3, 3, 5.0),
            (4, 4, 6.0),
        ];
        sym.scatter_values_into(&diag_only, &mut vals).unwrap();
        chol.refactor_values_into(&vals, &mut ws).unwrap();
        assert!(chol.is_valid());
        let expected_ld = (2.0 * 3.0 * 4.0 * 5.0 * 6.0_f64).ln();
        assert!((chol.log_det().unwrap() - expected_ld).abs() < 1e-13);

        // Guard 2: Indefinite mid-elimination pivot (positive diagonals, too-large off-diagonal)
        // must fail with SingularMatrix and leave chol invalidated across all readers!
        let indef_triplets = [
            (0, 0, 1.0),
            (1, 0, 3.0),
            (1, 1, 1.0),
            (2, 1, 0.0),
            (2, 2, 1.0),
            (3, 2, 0.0),
            (3, 3, 1.0),
            (4, 3, 0.0),
            (4, 4, 1.0),
        ];
        sym.scatter_values_into(&indef_triplets, &mut vals).unwrap();
        assert!(matches!(
            chol.refactor_values_into(&vals, &mut ws),
            Err(SoError::SingularMatrix(_))
        ));
        assert!(!chol.is_valid());
        assert!(matches!(chol.log_det(), Err(SoError::SingularMatrix(_))));
        assert!(matches!(
            chol.solve_into(&b_rhs, &mut x_sp, &mut solve_work),
            Err(SoError::SingularMatrix(_))
        ));
        assert!(matches!(
            chol.selected_inverse_into(&mut selinv, &mut selinv_ws),
            Err(SoError::SingularMatrix(_))
        ));
        assert!(matches!(
            sparse_spd_trace_ainv_b_with_workspace(&chol, &b_csc, &mut selinv_ws),
            Err(SoError::SingularMatrix(_))
        ));

        // Recover cleanly after a valid SPD refactorization.
        sym.scatter_values_into(&a_triplets, &mut vals).unwrap();
        chol.refactor_values_into(&vals, &mut ws).unwrap();
        assert!(chol.is_valid());
        assert!((chol.log_det().unwrap() - dense_chol.log_det()).abs() < 1e-13);

        // Upfront non-positive diagonal also invalidates fail-closed.
        let neg_diag = [
            (0, 0, -1.0),
            (1, 1, 2.0),
            (2, 2, 2.0),
            (3, 3, 2.0),
            (4, 4, 2.0),
        ];
        sym.scatter_values_into(&neg_diag, &mut vals).unwrap();
        assert!(matches!(
            chol.refactor_values_into(&vals, &mut ws),
            Err(SoError::SingularMatrix(_))
        ));
        assert!(!chol.is_valid());
        assert!(matches!(chol.log_det(), Err(SoError::SingularMatrix(_))));

        // Scatter rejects coordinates outside the fixed pattern.
        assert!(matches!(
            sym.scatter_values_into(&[(4, 0, 1.0)], &mut vals),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn selinv_from_symbolic_stationary_ar1_cycle_d1000_subnormal_fill_decay() {
        // Stationary circulant AR(1) precision matrix Q of dimension d_u = 1000 with rho = 0.1
        // and closing cycle entry (999, 0, -rho). Closing the 1000-ring induces chordal fill-in
        // across >330 hops where rho^k < 2^-1075 decays into IEEE-754 subnormals/zero.
        let n = 1000_usize;
        let rho = 0.1_f64;
        let diag = 1.0 + rho * rho;
        let mut triplets = Vec::with_capacity(2 * n);
        for i in 0..n {
            triplets.push((i, i, diag));
            if i + 1 < n {
                triplets.push((i + 1, i, -rho));
            }
        }
        triplets.push((n - 1, 0, -rho));

        let a_csc = SparseCsc::from_triplets(n, n, &triplets).unwrap();
        let sym = SymbolicSparseCholesky::analyze(&a_csc).unwrap();
        let mut selinv = SparseSelInv::from_symbolic(&sym).unwrap();
        assert_eq!(selinv.len(), n);
        assert_eq!(selinv.nnz(), 2 * sym.nnz_l() - n);

        let factor_bytes = sym.factor_workspace_bytes().unwrap();
        let mut factor_ws = Workspace::with_capacity_bytes(factor_bytes).unwrap();
        let chol = SparseCholesky::factor_with_symbolic(&sym, &a_csc, &mut factor_ws).unwrap();

        let selinv_bytes = chol.selinv_workspace_bytes().unwrap();
        let mut selinv_ws = Workspace::with_capacity_bytes(selinv_bytes).unwrap();
        let cap_before = selinv_ws.capacity_bytes();
        let ptr_before = selinv.values().as_ptr();
        chol.selected_inverse_into(&mut selinv, &mut selinv_ws)
            .unwrap();
        assert_eq!(selinv_ws.capacity_bytes(), cap_before);
        assert_eq!(selinv.values().as_ptr(), ptr_before);
        assert!(selinv.values().iter().all(|v| v.is_finite()));

        // Exact circulant AR(1) inverse entries: diag = 1 / (1 - rho^2), neighbor = rho / (1 - rho^2).
        let exact_diag = 1.0 / (1.0 - rho * rho);
        let exact_adj = rho / (1.0 - rho * rho);
        for i in 0..n {
            let d_got = selinv.get(i, i).unwrap();
            assert!(
                (d_got - exact_diag).abs() <= 1e-12,
                "diag[{i}] mismatch: got {d_got}, expected {exact_diag}"
            );
            if i + 1 < n {
                let adj_got = selinv.get(i + 1, i).unwrap();
                assert!(
                    (adj_got - exact_adj).abs() <= 1e-12,
                    "adj({},{i}) mismatch: got {adj_got}, expected {exact_adj}",
                    i + 1
                );
            }
        }
        let cycle_got = selinv.get(n - 1, 0).unwrap();
        assert!((cycle_got - exact_adj).abs() <= 1e-12);

        // Verify exact trace identity tr(A^-1 A) == n with zero workspace growth.
        let tr = sparse_spd_trace_ainv_b_with_workspace(&chol, &a_csc, &mut selinv_ws).unwrap();
        assert_eq!(selinv_ws.capacity_bytes(), cap_before);
        assert!(
            (tr - (n as f64)).abs() <= 1e-10,
            "tr(A^-1 A) = {tr}, expected {n}"
        );
    }
}
