//! Sparse Compressed Sparse Column (CSC) linear algebra and exact $O(n b^2)$
//! banded symmetric positive definite (SPD) Cholesky solvers.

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
}
