//! Statistical solver interfaces with explicit StatOxide diagnostics.
use crate::{auto_factor_par, map_error};
pub use linearspan::CholeskyJitterPolicy;
use linearspan::{Col, ColMut, ColRef, Mat, MatMut, MatRef, Par, Workspace};
use so_core::{SoError, SoResult};

/// Guard small/medium dense Cholesky (`n < 768`) onto sequential execution to avoid
/// multi-thread panel DAG spin-wait and barrier cliffs on hybrid P/E-core CPUs while
/// keeping large (`n >= 768`) factorizations parallel.
#[inline]
fn cholesky_auto_par(m: usize, n: usize) -> Par {
    if m.min(n) < 768 {
        Par::Seq
    } else {
        auto_factor_par(m, n)
    }
}

/// Diagonally equilibrated strict SPD Cholesky factorization $A = D^{-1} C D^{-1}$ with
/// $C = L_C L_C^\top$ and exact conditioning gate $\lambda_{\min}(C) > k \cdot 10^{-12} \lambda_{\max}(C)$.
pub struct EquilibratedCholesky(linearspan::dense::EquilibratedCholesky);

impl EquilibratedCholesky {
    /// Factor a symmetric matrix strictly without diagonal jitter; fails with
    /// [`SoError::SingularMatrix`] if non-PD or numerically rank-deficient.
    pub fn factor_strict(a: MatRef<'_, f64>, context: &str) -> SoResult<Self> {
        let n = a.nrows();
        if n == 0 || a.ncols() != n {
            return Err(SoError::DimensionMismatch {
                context: format!("{context} covariance"),
                expected: n,
                actual: a.ncols(),
            });
        }
        let mut d = Vec::with_capacity(n);
        for i in 0..n {
            let diag = a[(i, i)];
            if !diag.is_finite() || diag <= 0.0 {
                return Err(SoError::SingularMatrix(format!(
                    "{context}: non-positive diagonal variance at index {i}"
                )));
            }
            d.push(crate::nearest_pow2_scale(diag.sqrt()).recip());
        }
        let c = Mat::from_fn(n, n, |i, j| d[i] * a[(i, j)].midpoint(a[(j, i)]) * d[j]);
        let vals = SymEigSolver::eigenvalues_only(c.as_ref())?;
        let lmin = vals[0];
        let lmax = vals[n - 1];
        if !lmin.is_finite()
            || !lmax.is_finite()
            || lmax <= 0.0
            || lmin <= (n as f64) * 1e-12 * lmax
        {
            return Err(SoError::SingularMatrix(format!(
                "{context}: covariance matrix is singular or ill-conditioned (lmin={lmin:.3e}, lmax={lmax:.3e})"
            )));
        }
        // Keep the statistical conditioning test on the original dyadic grid.
        // LinearSpan chooses its own exponents for the solve.
        drop(c);
        let mut sym = a.to_owned_mat();
        crate::symmetrize(&mut sym)?;
        linearspan::dense::EquilibratedCholesky::factor_with_par_and_policy(
            sym.as_ref(),
            cholesky_auto_par(n, n),
            linearspan::dense::CholeskyJitterPolicy::Strict,
        )
        .map(Self)
        .map_err(map_error)
    }

    /// Factor a symmetric matrix with diagonal equilibration and an explicit jitter policy.
    pub fn factor_with_policy(a: MatRef<'_, f64>, policy: CholeskyJitterPolicy) -> SoResult<Self> {
        crate::validate_finite_mat("a", a)?;
        linearspan::dense::EquilibratedCholesky::factor_with_par_and_policy(
            a,
            cholesky_auto_par(a.nrows(), a.ncols()),
            policy,
        )
        .map(Self)
        .map_err(map_error)
    }

    /// Inverse in original units.
    pub fn inverse(&self) -> SoResult<Mat<f64>> {
        self.0.inverse().map_err(map_error)
    }
    /// Log determinant in original units.
    #[must_use]
    pub fn log_det(&self) -> f64 {
        self.0.log_det()
    }
    /// Recover L in A = L Lᵀ.
    pub fn lower_factor(&self) -> SoResult<Mat<f64>> {
        self.0.lower_factor().map_err(map_error)
    }
    /// Solve A x = b for a single RHS column.
    pub fn solve(&self, b: ColRef<'_, f64>) -> SoResult<Col<f64>> {
        self.0.solve(b).map_err(map_error)
    }
    /// Solve A X = B.
    pub fn solve_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        self.0.solve_mat(b).map_err(map_error)
    }
    /// Solve L X = B without materializing L.
    pub fn solve_lower_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        self.0.solve_lower_mat(b).map_err(map_error)
    }
    /// Solve Lᵀ X = B without materializing L.
    pub fn solve_upper_t_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        self.0.solve_upper_t_mat(b).map_err(map_error)
    }
    /// Solve L x = b in place without materializing L. Leaves `b` unchanged on error.
    pub fn solve_lower_in_place(&self, b: &mut [f64]) -> SoResult<()> {
        const STACK_LEN: usize = 64;
        let n = b.len();
        if n <= STACK_LEN {
            let mut rhs = [0.0_f64; STACK_LEN];
            rhs[..n].copy_from_slice(b);
            self.0
                .solve_lower_into(ColRef::from_slice(&rhs[..n]), ColMut::from_slice_mut(b))
                .map_err(map_error)
        } else {
            let sol = self
                .0
                .solve_lower(ColRef::from_slice(b))
                .map_err(map_error)?;
            b.copy_from_slice(sol.as_slice());
            Ok(())
        }
    }
    /// Solve Lᵀ x = b in place without materializing L. Leaves `b` unchanged on error.
    pub fn solve_upper_t_in_place(&self, b: &mut [f64]) -> SoResult<()> {
        const STACK_LEN: usize = 64;
        let n = b.len();
        if n <= STACK_LEN {
            let mut rhs = [0.0_f64; STACK_LEN];
            rhs[..n].copy_from_slice(b);
            self.0
                .solve_upper_t_into(ColRef::from_slice(&rhs[..n]), ColMut::from_slice_mut(b))
                .map_err(map_error)
        } else {
            let sol = self
                .0
                .solve_upper_t(ColRef::from_slice(b))
                .map_err(map_error)?;
            b.copy_from_slice(sol.as_slice());
            Ok(())
        }
    }
    /// Solve A x = b with compensated iterative refinement using `original_a` and `ws`.
    pub fn solve_refined_into(
        &self,
        original_a: MatRef<'_, f64>,
        b: ColRef<'_, f64>,
        out: ColMut<'_, f64>,
        ws: &mut Workspace,
    ) -> SoResult<()> {
        self.0
            .solve_refined_into(original_a, b, out, ws)
            .map_err(map_error)
    }
}

/// Select columns of the unpivoted Householder Q, retaining column order
/// and completing dependent directions. An absolute pivot floor is optional
/// for callers that require independent constraints.
pub fn ordered_q_columns(
    a: MatRef<'_, f64>,
    columns: std::ops::Range<usize>,
    min_pivot: Option<f64>,
) -> SoResult<Mat<f64>> {
    if columns.start > columns.end
        || columns.end > a.nrows()
        || min_pivot.is_some_and(|x| x < 0. || !x.is_finite())
    {
        return Err(SoError::InvalidInput(
            "invalid Q column range or pivot floor".into(),
        ));
    }
    let qr = linearspan::UnpivotedQr::factor_with_par(a, auto_factor_par(a.nrows(), a.ncols()))
        .map_err(map_error)?;
    if let Some(floor) = min_pivot
        && let Some((j, _)) = qr
            .r_diag_abs()
            .iter()
            .enumerate()
            .find(|&(_, &diag)| diag <= floor)
    {
        return Err(SoError::SingularMatrix(format!(
            "dependent constraint at column {j}"
        )));
    }
    qr.q_cols(columns).map_err(map_error)
}

/// Strictly invert a symmetric positive-definite matrix using diagonal equilibration,
/// Cholesky factorization, and an explicit eigenvalue condition guard (zero LU/SVD fallback).
pub fn invert_symmetric_spd(a: MatRef<'_, f64>, context: &str) -> SoResult<Mat<f64>> {
    if a.nrows() != a.ncols() || a.nrows() == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: requires a non-empty square matrix"
        )));
    }
    crate::validate_finite_mat(context, a)?;
    let d = a.nrows();
    let sym = Mat::from_fn(d, d, |i, j| a[(i, j)].midpoint(a[(j, i)]));
    let mut diag_inv_sqrt = Vec::with_capacity(d);
    for j in 0..d {
        let dj = sym[(j, j)];
        if !dj.is_finite() || dj <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "{context}: matrix is not positive definite (diagonal[{j}] = {dj:.3e})"
            )));
        }
        diag_inv_sqrt.push(1.0 / dj.sqrt());
    }
    let corr = Mat::from_fn(d, d, |i, j| {
        if i == j {
            1.0
        } else {
            sym[(i, j)] * diag_inv_sqrt[i] * diag_inv_sqrt[j]
        }
    });
    if crate::validate_finite_mat("corr", corr.as_ref()).is_err() {
        return Err(SoError::SingularMatrix(format!(
            "{context}: diagonal equilibration overflowed finite precision"
        )));
    }
    let chol = CholeskySolver::factor(corr.as_ref()).map_err(|_| {
        SoError::SingularMatrix(format!("{context}: matrix is rank-deficient or indefinite"))
    })?;
    let evs = SymEigSolver::eigenvalues_only(corr.as_ref())?;
    let lmin = evs[0];
    let lmax = evs[d - 1];
    if !lmin.is_finite() || !lmax.is_finite() || lmax <= 0.0 || lmin <= (d as f64) * 1e-12 * lmax {
        return Err(SoError::SingularMatrix(format!(
            "{context}: matrix is rank-deficient (min/max equilibrated eig = {lmin:.3e} / {lmax:.3e})"
        )));
    }
    let corr_inv = chol.inverse()?;
    let mut inv = Mat::from_fn(d, d, |i, j| {
        (diag_inv_sqrt[i] * corr_inv[(i, j)]) * diag_inv_sqrt[j]
    });
    if crate::validate_finite_mat("inv", inv.as_ref()).is_err() {
        return Err(SoError::NumericalInstability(format!(
            "{context}: inverted covariance overflowed finite precision"
        )));
    }
    crate::symmetrize(&mut inv)?;
    Ok(inv)
}

/// Invert a symmetric matrix, using LU for indefinite matrices and a
/// relative-cutoff SVD pseudoinverse (1e-10) for singular ones.
pub fn symmetric_inverse_or_pinv(a: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    match CholeskySolver::factor(a) {
        Ok(chol) => return chol.inverse(),
        Err(SoError::SingularMatrix(_)) => {}
        Err(e) => return Err(e),
    }
    let mut inv = match LuSolver::factor(a) {
        Ok(lu) => lu.inverse()?,
        Err(SoError::SingularMatrix(_)) => SvdSolver::factor_thin(a)?.pinv(Some(1e-10))?,
        Err(e) => return Err(e),
    };
    crate::symmetrize(&mut inv)?;
    Ok(inv)
}

/// General real matrix spectrum, including complex conjugate pairs.
pub fn real_eigenvalues(a: MatRef<'_, f64>) -> SoResult<Vec<linearspan::core::Complex64>> {
    linearspan::dense::real_eigenvalues(a).map_err(map_error)
}

/// Generalized symmetric-definite eigensolver for $A v = \lambda B v$ with $B$ positive definite.
#[derive(Debug, Clone)]
pub struct GenSymEig(linearspan::GenSymEig);

impl GenSymEig {
    /// Factor $A v = \lambda B v$ with automatic parallelism dispatch.
    pub fn factor(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<Self> {
        Self::factor_with_par(a, b, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Factor $A v = \lambda B v$ using an explicit parallelism policy `par`.
    pub fn factor_with_par(a: MatRef<'_, f64>, b: MatRef<'_, f64>, par: Par) -> SoResult<Self> {
        linearspan::GenSymEig::factor_with_par(a, b, par)
            .map(Self)
            .map_err(map_error)
    }

    /// Matrix dimension $n$.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.0.len()
    }

    /// Generalized eigenvalues in ascending order ($\lambda_0 \le \dots \le \lambda_{n-1}$).
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        self.0.eigenvalues()
    }

    /// $B$-orthonormal generalized eigenvector matrix $V$ ($V^\top B V = I$).
    #[must_use]
    pub fn eigenvectors(&self) -> MatRef<'_, f64> {
        self.0.eigenvectors()
    }
}

/// Eigenvalues in ascending order for A x = λ B x with B positive definite.
pub fn generalized_eigenvalues(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
    GenSymEig::factor(a, b).map(|eig| eig.eigenvalues().to_vec())
}

/// Solve an $n \times n$ symmetric positive-definite Toeplitz system $T x = b$ into `out` using `ws`.
pub fn solve_symmetric_toeplitz_into(
    first_col: &[f64],
    rhs: &[f64],
    out: &mut [f64],
    ws: &mut Workspace,
) -> SoResult<()> {
    linearspan::solve_symmetric_toeplitz_into(first_col, rhs, out, ws).map_err(map_error)
}

/// Number of entries `n * (n + 1) / 2` in a packed lower-triangular buffer of dimension `n`.
pub fn packed_lower_len(n: usize) -> SoResult<usize> {
    linearspan::packed_lower_len(n).map_err(map_error)
}

/// In-place Cholesky factorization $A = L L^\top$ of a row-major packed lower-triangular matrix.
pub fn cholesky_packed_lower_in_place(n: usize, packed_lower: &mut [f64]) -> SoResult<()> {
    linearspan::cholesky_packed_lower_in_place(n, packed_lower).map_err(map_error)
}

/// Forward substitution $L x = b$ in place for a row-major packed lower-triangular factor `packed_lower`.
pub fn trsv_packed_lower_in_place(n: usize, packed_lower: &[f64], rhs: &mut [f64]) -> SoResult<()> {
    linearspan::trsv_packed_lower_in_place(n, packed_lower, rhs).map_err(map_error)
}

/// Back substitution $L^\top x = b$ in place for a row-major packed lower-triangular factor `packed_lower`.
pub fn trsv_packed_lower_t_in_place(
    n: usize,
    packed_lower: &[f64],
    rhs: &mut [f64],
) -> SoResult<()> {
    linearspan::trsv_packed_lower_t_in_place(n, packed_lower, rhs).map_err(map_error)
}

/// Rotate a single row `row` into an upper-triangular factor `r` in place via Givens rotations.
pub fn givens_qr_update_row_in_place(
    r: MatMut<'_, f64>,
    row: &[f64],
    scratch: &mut [f64],
) -> SoResult<()> {
    linearspan::givens_qr_update_row_in_place(r, row, scratch).map_err(map_error)
}

/// Merge an upper-triangular factor `src` into `dst` in place via band-aware Givens rotations.
pub fn givens_qr_merge_in_place(
    dst: MatMut<'_, f64>,
    src: MatRef<'_, f64>,
    scratch: &mut [f64],
) -> SoResult<()> {
    linearspan::givens_qr_merge_in_place(dst, src, scratch).map_err(map_error)
}

/// Scale column `col` of an upper-triangular matrix `r` in place by $2^{\text{exp\_delta}}$.
pub fn scale_upper_col_pow2_in_place(
    r: MatMut<'_, f64>,
    col: usize,
    exp_delta: i32,
) -> SoResult<()> {
    linearspan::scale_upper_col_pow2_in_place(r, col, exp_delta).map_err(map_error)
}

/// Row- and column-equilibrated LU with solutions in the original units.
pub struct EquilibratedLu(linearspan::dense::EquilibratedLu);
impl EquilibratedLu {
    /// Factor a nonsingular square matrix.
    pub fn factor(a: MatRef<'_, f64>) -> SoResult<Self> {
        linearspan::dense::EquilibratedLu::factor_with_par(a, auto_factor_par(a.nrows(), a.ncols()))
            .map(Self)
            .map_err(map_error)
    }
    /// Logarithm of the absolute determinant.
    pub fn log_abs_det(&self) -> f64 {
        self.0.log_abs_det().1
    }
    /// Solve all columns of the right hand side.
    pub fn solve_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        self.0.solve_mat(b).map_err(map_error)
    }
    /// Compute the inverse in original units.
    pub fn inverse(&self) -> SoResult<Mat<f64>> {
        self.0.inverse().map_err(map_error)
    }
}

/// Retry singular covariance factors with 1e-12 through 1e-6 of the
/// maximum absolute diagonal, subject to a caller-selected scale floor.
pub fn cholesky_with_jitter(a: MatRef<'_, f64>, scale_floor: f64) -> SoResult<CholeskySolver> {
    if !scale_floor.is_finite() || scale_floor < 0.0 {
        return Err(SoError::InvalidInput("invalid jitter scale floor".into()));
    }
    match CholeskySolver::factor(a) {
        Err(SoError::SingularMatrix(_)) => {}
        result => return result,
    }
    let n = a.nrows();
    let scale = (0..n).map(|i| a[(i, i)].abs()).fold(scale_floor, f64::max);
    if scale > 0.0 {
        let mut shifted = a.to_owned_mat();
        crate::symmetrize(&mut shifted)?;
        for rel in [1e-12, 1e-10, 1e-8, 1e-6] {
            for i in 0..n {
                shifted[(i, i)] = a[(i, i)] + scale * rel;
            }
            match CholeskySolver::factor(shifted.as_ref()) {
                Err(SoError::SingularMatrix(_)) => {}
                result => return result,
            }
        }
    }
    Err(SoError::SingularMatrix(
        "matrix is not positive definite after diagonal stabilization".into(),
    ))
}

/// Result tuple of [`factor_equilibrated_qr_mat`]: `(qr, scales, is_zero, a_eq)`.
pub type EquilibratedQrMat = (ColPivQrSolver, Vec<f64>, Vec<bool>, Mat<f64>);

/// Column-equilibrated QR factorization returning `(qr, scales, is_zero, a_eq)` where
/// `a_eq[(i, j)] = a[(i, j)] / scales[j]` using exact powers of two.
pub fn factor_equilibrated_qr_mat(
    a: MatRef<'_, f64>,
    rel_tol_rows: usize,
) -> SoResult<EquilibratedQrMat> {
    crate::validate_finite_mat("QR design", a)?;
    let m = a.nrows();
    let p = a.ncols();
    let mut scales = vec![1.0_f64; p];
    let mut is_zero = vec![false; p];
    for j in 0..p {
        let mut max_abs = 0.0_f64;
        for i in 0..m {
            max_abs = max_abs.max(a[(i, j)].abs());
        }
        if max_abs == 0.0 {
            is_zero[j] = true;
        } else {
            scales[j] = crate::exact_pow2_scale(max_abs);
        }
    }
    let a_eq = Mat::from_fn(m, p, |i, j| {
        if is_zero[j] {
            0.0
        } else {
            a[(i, j)] / scales[j]
        }
    });
    let rel_tol = (rel_tol_rows.max(p) as f64) * f64::EPSILON;
    let qr = ColPivQrSolver::factor(a_eq.as_ref(), Some(rel_tol))?;
    Ok((qr, scales, is_zero, a_eq))
}

/// LinearSpan [`linearspan::ColPivQr`] factorization with StatOxide error handling.
#[derive(Debug, Clone)]
pub struct ColPivQrSolver(linearspan::ColPivQr);

impl ColPivQrSolver {
    /// Column-equilibrated QR. Solutions and inverse Gram matrices use original units.
    pub fn factor_equilibrated(a: MatRef<'_, f64>) -> SoResult<Self> {
        let tol = a.nrows().max(a.ncols()) as f64 * f64::EPSILON;
        linearspan::ColPivQr::factor_equilibrated_with_tol_and_par(
            a,
            tol,
            auto_factor_par(a.nrows(), a.ncols()),
        )
        .map(Self)
        .map_err(map_error)
    }
    /// Compute the rank-revealing QR factorization of `a` with automatic FLOP- and
    /// outer-Rayon-aware parallelism dispatch.
    ///
    /// `tol` is a relative tolerance multiplied by $\max_i |R_{ii}|$; when `None`,
    /// defaults to $\max(m, n) \cdot \varepsilon_{\text{mach}}$.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::InvalidInput`] if `a` is empty or `tol` is negative, or
    /// [`so_core::SoError::NonFiniteInput`] if `a` or `tol` contains non-finite values.
    pub fn factor(a: MatRef<'_, f64>, tol: Option<f64>) -> SoResult<Self> {
        Self::factor_with_par(a, tol, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Compute the rank-revealing QR factorization of `a` using an explicit parallelism
    /// policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::InvalidInput`] if `a` is empty or `tol` is negative, or
    /// [`so_core::SoError::NonFiniteInput`] if `a` or `tol` contains non-finite values.
    pub fn factor_with_par(a: MatRef<'_, f64>, tol: Option<f64>, par: Par) -> SoResult<Self> {
        match tol {
            Some(tol) => linearspan::ColPivQr::factor_with_tol_and_par(a, tol, par),
            None => linearspan::ColPivQr::factor_with_par(a, par),
        }
        .map(Self)
        .map_err(map_error)
    }

    /// Number of rows $m$ of the factored matrix.
    pub fn nrows(&self) -> usize {
        self.0.nrows()
    }

    /// Number of columns $p$ of the factored matrix.
    pub fn ncols(&self) -> usize {
        self.0.ncols()
    }

    /// Numerical rank $r \le \min(m, p)$ determined from the diagonal of $R$.
    pub fn rank(&self) -> usize {
        self.0.rank()
    }

    /// Effective absolute diagonal threshold applied to $|R_{ii}|$ for rank detection.
    pub fn tolerance(&self) -> f64 {
        self.0.tolerance()
    }

    /// Returns `true` if `self.rank() == self.nrows().min(self.ncols())`.
    pub fn is_full_rank(&self) -> bool {
        self.0.is_full_rank()
    }

    /// Column pivot order: `pivot_order()[j]` is the original column index placed
    /// at pivoted position `j`.
    pub fn pivot_order(&self) -> Vec<usize> {
        self.0.pivot_order().to_vec()
    }

    /// Indices of the `rank()` linearly independent original columns selected by pivoting.
    pub fn independent_columns(&self) -> Vec<usize> {
        self.0.independent_columns().to_vec()
    }

    /// Solve the least-squares problem $\min_x \|A x - b\|_2$ for a single RHS column.
    ///
    /// When $A$ is rank-deficient ($r < p$), returns the basic pivoted solution where
    /// the $p - r$ dependent columns are set to `0.0` while minimizing $\|A x - b\|_2$.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::DimensionMismatch`] if `b.nrows() != self.nrows()`, or
    /// [`so_core::SoError::NonFiniteInput`] if `b` contains non-finite values.
    pub fn solve_ls(&self, b: ColRef<'_, f64>) -> SoResult<Col<f64>> {
        self.0.solve_ls(b).map_err(map_error)
    }

    /// Solve the least-squares problem $\min_X \|A X - B\|_F$ for multiple RHS columns.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::DimensionMismatch`] if `b.nrows() != self.nrows()`, or
    /// [`so_core::SoError::NonFiniteInput`] if `b` contains non-finite values.
    pub fn solve_ls_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        self.0.solve_ls_mat(b).map_err(map_error)
    }

    /// Compute the pivoted generalized inverse $(X^\top X)^+$ via $R_{11}^{-1} R_{11}^{-\top}$
    /// without ever forming $X^\top X$.
    ///
    /// For full column rank ($r = p$), this equals the exact inverse $(X^\top X)^{-1}$.
    /// For rank-deficient designs ($r < p$), it returns the symmetric reflexive generalized
    /// inverse $\Pi \operatorname{diag}(R_{11}^{-1} R_{11}^{-\top}, 0) \Pi^\top$ matching
    /// the basic pivoted least-squares estimator.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::NumericalInstability`] if inverting $R_{11}$ overflows to non-finite values.
    pub fn xtx_pinv(&self) -> SoResult<Mat<f64>> {
        self.0.xtx_pinv().map_err(map_error)
    }

    /// Compute the leverage diagonal $h_{ii} = \|Q_{i, 0..r}\|_2^2$ directly from the first
    /// $r$ columns of thin $Q$ in $O(m r^2)$ BLAS-3 time without forming the $m \times m$ hat matrix.
    pub fn hat_diag(&self) -> SoResult<Vec<f64>> {
        self.0.hat_diag().map_err(map_error)
    }

    /// Compute the $p \times p$ pivoted inverse-transpose factor $M = R^{-\top} \Pi^\top$
    /// for a full-column-rank factorization ($r = p$) without squaring the condition number
    /// into $(X^\top X)^{-1} = M^\top M$.
    ///
    /// For any vector $s \in \mathbb{R}^p$, $M s = R^{-\top} \Pi^\top s$ satisfies
    /// $\|M s\|_2^2 = s^\top (X^\top X)^{-1} s$.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::SingularMatrix`] if `self.rank() < self.ncols()` or
    /// [`so_core::SoError::NumericalInstability`] if the triangular solve overflows.
    pub fn r_inv_transpose(&self) -> SoResult<Mat<f64>> {
        self.0.r_inv_transpose().map_err(map_error)
    }

    /// Compute the exact bilinear form $a^\top (X^\top X)^{-1} b = (R^{-\top}\Pi^\top a)^\top
    /// (R^{-\top}\Pi^\top b)$ for a full-column-rank design ($r = p$) without forming
    /// $X^\top X$ or squaring the condition number in the triangular solve.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::SingularMatrix`] if `self.rank() < self.ncols()`,
    /// [`so_core::SoError::DimensionMismatch`] if `left.len() != self.ncols()` or
    /// `right.len() != self.ncols()`, [`so_core::SoError::NonFiniteInput`] on non-finite entries,
    /// or [`so_core::SoError::NumericalInstability`] on non-finite intermediate values.
    pub fn solve_xtx_inv_bilinear(&self, left: &[f64], right: &[f64]) -> SoResult<f64> {
        self.0
            .solve_xtx_inv_bilinear(left, right)
            .map_err(map_error)
    }

    /// Compute the contrast score-projection vector $X (X^\top X)^{-1} v = Q (R^{-\top} \Pi^\top v)$
    /// for a full-column-rank design ($r = p$) without forming $X^\top X$ or squaring the
    /// condition number.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::SingularMatrix`] if `self.rank() < self.ncols()`,
    /// [`so_core::SoError::DimensionMismatch`] if `contrast.len() != self.ncols()`,
    /// [`so_core::SoError::NonFiniteInput`] if `contrast` has non-finite entries, or
    /// [`so_core::SoError::NumericalInstability`] if the triangular solve or Householder apply overflows.
    pub fn solve_x_xtx_inv_contrast(&self, contrast: &[f64]) -> SoResult<Vec<f64>> {
        self.0.solve_x_xtx_inv_contrast(contrast).map_err(map_error)
    }

    /// Compute multi-RHS contrast score-projection columns
    /// $Z = X (X^\top X)^{-1} L = Q (R^{-\top} \Pi^\top L) \in \mathbb{R}^{m \times k}$
    /// into caller-supplied `out_z` using a single BLAS-3 lower-triangular solve and a
    /// single block Householder apply across all $k$ columns without forming $X^\top X$.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::SingularMatrix`] if `self.rank() < self.ncols()`,
    /// [`so_core::SoError::DimensionMismatch`] if `contrasts.nrows() != self.ncols()`,
    /// `out_z.nrows() != self.nrows()`, or `out_z.ncols() != contrasts.ncols()`,
    /// [`so_core::SoError::NonFiniteInput`] if `contrasts` has non-finite entries, or
    /// [`so_core::SoError::NumericalInstability`] if the triangular solve or Householder apply overflows.
    pub fn solve_x_xtx_inv_contrasts(
        &self,
        contrasts: MatRef<'_, f64>,
        out_z: MatMut<'_, f64>,
    ) -> SoResult<()> {
        self.0
            .solve_x_xtx_inv_contrasts(contrasts, out_z)
            .map_err(map_error)
    }
}

/// LinearSpan [`linearspan::ThinSvd`] factorization with StatOxide error handling.
#[derive(Debug, Clone)]
pub struct SvdSolver(linearspan::ThinSvd);

impl SvdSolver {
    /// Compute the thin SVD of `a` with $U \in \mathbb{R}^{m \times k}$,
    /// $\Sigma \in \mathbb{R}^{k \times k}$, and $V \in \mathbb{R}^{n \times k}$,
    /// where $k = \min(m, n)$, using automatic FLOP- and outer-Rayon-aware parallelism dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::InvalidInput`] if `a` is empty, [`so_core::SoError::NonFiniteInput`]
    /// if `a` contains non-finite entries, or [`so_core::SoError::ConvergenceFailure`] if the
    /// underlying bidiagonal SVD fails to converge.
    pub fn factor_thin(a: MatRef<'_, f64>) -> SoResult<Self> {
        Self::factor_thin_with_par(a, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Compute the thin SVD of `a` using an explicit parallelism policy `par`.
    ///
    /// LinearSpan uses power-of-two scaling to protect extreme inputs.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::InvalidInput`] if `a` is empty, [`so_core::SoError::NonFiniteInput`]
    /// if `a` contains non-finite entries, [`so_core::SoError::NumericalInstability`] if a
    /// rescaled singular value overflows `f64::MAX`, or [`so_core::SoError::ConvergenceFailure`]
    /// if the underlying bidiagonal SVD fails to converge.
    pub fn factor_thin_with_par(a: MatRef<'_, f64>, par: Par) -> SoResult<Self> {
        linearspan::ThinSvd::factor_thin_with_par(a, par)
            .map(Self)
            .map_err(map_error)
    }

    /// Number of rows $m$ of the factored matrix.
    pub fn nrows(&self) -> usize {
        self.0.nrows()
    }

    /// Number of columns $n$ of the factored matrix.
    pub fn ncols(&self) -> usize {
        self.0.ncols()
    }

    /// Singular values in non-increasing order.
    pub fn singular_values(&self) -> &[f64] {
        self.0.singular_values()
    }

    /// Thin left singular vector matrix $U \in \mathbb{R}^{m \times \min(m, n)}$.
    pub fn u(&self) -> MatRef<'_, f64> {
        self.0.u()
    }

    /// Thin right singular vector matrix $V \in \mathbb{R}^{n \times \min(m, n)}$.
    pub fn v(&self) -> MatRef<'_, f64> {
        self.0.v()
    }

    /// Numerical rank counting singular values strictly exceeding `tol * sigma_max`.
    ///
    /// When `tol` is `None`, uses the standard relative threshold
    /// $\max(m, n) \cdot \varepsilon_{\text{mach}} \cdot \sigma_{\max}$.
    /// An explicit tolerance must be finite and nonnegative.
    pub fn rank(&self, tol: Option<f64>) -> SoResult<usize> {
        self.0.rank(tol).map_err(map_error)
    }

    /// Spectral condition number $\kappa_2(A) = \sigma_{\max} / \sigma_{\min}$
    /// (`f64::INFINITY` if singular or zero).
    pub fn condition_number(&self) -> f64 {
        self.0.condition_number()
    }

    /// Minimum-norm least-squares solution $x = V \Sigma^+ U^\top b$.
    ///
    /// Singular values $\le \text{tol} \cdot \sigma_{\max}$ are truncated to zero.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::DimensionMismatch`] if `b.nrows() != self.nrows()`,
    /// [`so_core::SoError::InvalidInput`] if `tol` is negative, or [`so_core::SoError::NonFiniteInput`]
    /// if `b` or `tol` contains non-finite values.
    pub fn solve_ls(&self, b: ColRef<'_, f64>, tol: Option<f64>) -> SoResult<Col<f64>> {
        self.0.solve_ls(b, tol).map_err(map_error)
    }

    /// Moore-Penrose pseudoinverse $A^+ = V \Sigma^+ U^\top \in \mathbb{R}^{n \times m}$.
    /// An explicit tolerance must be finite and nonnegative.
    pub fn pinv(&self, tol: Option<f64>) -> SoResult<Mat<f64>> {
        self.0.pinv(tol).map_err(map_error)
    }
}

/// LinearSpan [`linearspan::Cholesky`] factorization with StatOxide error handling.
#[derive(Debug, Clone)]
pub struct CholeskySolver(linearspan::Cholesky);

impl CholeskySolver {
    /// Solve Lᵀ X = B for the factor A = L Lᵀ.
    pub fn solve_upper_t_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        self.0.solve_upper_t_mat(b).map_err(map_error)
    }
    /// Factor a symmetric positive definite matrix $A = L L^\top$ using its lower triangle
    /// with automatic FLOP- and outer-Rayon-aware parallelism dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::InvalidInput`] if `a` is empty, [`so_core::SoError::DimensionMismatch`]
    /// if `a` is not square, [`so_core::SoError::NonFiniteInput`] if any entry is non-finite,
    /// or [`so_core::SoError::SingularMatrix`] if `a` is not strictly positive definite.
    pub fn factor(a: MatRef<'_, f64>) -> SoResult<Self> {
        Self::factor_with_par(a, cholesky_auto_par(a.nrows(), a.ncols()))
    }

    /// Factor a symmetric positive definite matrix $A = L L^\top$ using its lower triangle
    /// and an explicit parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::InvalidInput`] if `a` is empty, [`so_core::SoError::DimensionMismatch`]
    /// if `a` is not square, [`so_core::SoError::NonFiniteInput`] if any entry is non-finite,
    /// or [`so_core::SoError::SingularMatrix`] if `a` is not strictly positive definite.
    pub fn factor_with_par(a: MatRef<'_, f64>, par: Par) -> SoResult<Self> {
        crate::validate_finite_mat("a", a)?;
        linearspan::Cholesky::factor_with_par(a, par)
            .map(Self)
            .map_err(map_error)
    }

    /// Matrix dimension $n$.
    pub fn dim(&self) -> usize {
        self.0.dim()
    }

    /// Solve $A x = b$ for a single RHS column.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::DimensionMismatch`] if `b.nrows() != self.dim()`, or
    /// [`so_core::SoError::NonFiniteInput`] if `b` contains non-finite entries.
    pub fn solve(&self, b: ColRef<'_, f64>) -> SoResult<Col<f64>> {
        self.0.solve(b).map_err(map_error)
    }

    /// Solve $A X = B$ for multiple RHS columns.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::DimensionMismatch`] if `b.nrows() != self.dim()`, or
    /// [`so_core::SoError::NonFiniteInput`] if `b` contains non-finite entries.
    pub fn solve_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        self.0.solve_mat(b).map_err(map_error)
    }

    /// Solve the lower triangular system $L x = b$ (e.g., whitening $L^{-1} v$ in GLS/MVN/HMC).
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::DimensionMismatch`] if `b.nrows() != self.dim()`, or
    /// [`so_core::SoError::NonFiniteInput`] if `b` contains non-finite entries.
    pub fn solve_lower(&self, b: ColRef<'_, f64>) -> SoResult<Col<f64>> {
        self.0.solve_lower(b).map_err(map_error)
    }

    /// Solve the lower triangular system $L X = B$ for multiple RHS columns.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::DimensionMismatch`] if `b.nrows() != self.dim()`, or
    /// [`so_core::SoError::NonFiniteInput`] if `b` contains non-finite entries.
    pub fn solve_lower_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        self.0.solve_lower_mat(b).map_err(map_error)
    }

    /// Compute the symmetric inverse $A^{-1}$.
    pub fn inverse(&self) -> SoResult<Mat<f64>> {
        self.0.inverse().map_err(map_error)
    }

    /// Overflow-free log-determinant $\ln |A| = 2 \sum_{i=0}^{n-1} \ln L_{ii}$.
    pub fn log_det(&self) -> f64 {
        self.0.log_det()
    }

    /// View of the lower triangular Cholesky factor $L$ ($A = L L^\top$).
    pub fn lower_factor(&self) -> MatRef<'_, f64> {
        self.0.lower_factor()
    }

    /// Solve $A x = b$ with compensated iterative refinement using `original_a` and `ws`.
    pub fn solve_refined_into(
        &self,
        original_a: MatRef<'_, f64>,
        b: ColRef<'_, f64>,
        out: ColMut<'_, f64>,
        ws: &mut Workspace,
    ) -> SoResult<()> {
        self.0
            .solve_refined_into(original_a, b, out, ws)
            .map_err(map_error)
    }

    /// Compute the row quadratic forms $\text{out}_i = a_i^\top A^{-1} a_i = \|L^{-1} a_i\|_2^2$
    /// into `out` using cache-blocked triangular solves and reusable scratch `ws`.
    pub fn row_quad_form_inv_into(
        &self,
        a: MatRef<'_, f64>,
        out: &mut [f64],
        ws: &mut Workspace,
    ) -> SoResult<()> {
        self.0.row_quad_form_inv_into(a, out, ws).map_err(map_error)
    }
}

/// LinearSpan [`linearspan::SymEig`] factorization with StatOxide error handling.
#[derive(Debug, Clone)]
pub struct SymEigSolver(linearspan::SymEig);

impl SymEigSolver {
    /// Invert positive eigenvalues above the relative cutoff, returning the retained rank.
    pub fn psd_pinv_with_rank(&self, rel_tol: f64) -> SoResult<(Mat<f64>, usize)> {
        self.0.psd_pinv_with_rank(Some(rel_tol)).map_err(map_error)
    }
    /// Inverse square root on the retained positive eigenspace.
    pub fn inv_sqrt_psd(&self, rel_tol: f64) -> SoResult<Mat<f64>> {
        self.0.inv_sqrt_psd(Some(rel_tol)).map_err(map_error)
    }

    /// Compute the symmetric eigendecomposition of `a` with automatic FLOP- and
    /// outer-Rayon-aware parallelism dispatch.
    ///
    /// LinearSpan uses power-of-two scaling to protect extreme inputs.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::InvalidInput`] if `a` is empty, [`so_core::SoError::DimensionMismatch`]
    /// if `a` is not square, [`so_core::SoError::NonFiniteInput`] if any entry is non-finite,
    /// [`so_core::SoError::NumericalInstability`] if a rescaled eigenvalue overflows the finite
    /// `f64` range, or [`so_core::SoError::ConvergenceFailure`] if the tridiagonal EVD fails to
    /// converge.
    pub fn factor(a: MatRef<'_, f64>) -> SoResult<Self> {
        // Avoid Rayon per-panel barrier contention on small/medium symmetric EVD (n < 768).
        let par = if a.nrows().min(a.ncols()) < 768 {
            Par::Seq
        } else {
            match auto_factor_par(a.nrows(), a.ncols()) {
                Par::Auto => {
                    let budget = Par::Auto.partition_budget();
                    if budget <= 1 {
                        Par::Seq
                    } else {
                        Par::Threads(budget)
                    }
                }
                other => other,
            }
        };
        Self::factor_with_par(a, par)
    }

    /// Compute the symmetric eigendecomposition of `a` using an explicit parallelism
    /// policy `par`.
    ///
    /// LinearSpan uses power-of-two scaling to protect extreme inputs.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::InvalidInput`] if `a` is empty, [`so_core::SoError::DimensionMismatch`]
    /// if `a` is not square, [`so_core::SoError::NonFiniteInput`] if any entry is non-finite,
    /// [`so_core::SoError::NumericalInstability`] if a rescaled eigenvalue overflows the finite
    /// `f64` range, or [`so_core::SoError::ConvergenceFailure`] if the tridiagonal EVD fails to
    /// converge.
    pub fn factor_with_par(a: MatRef<'_, f64>, par: Par) -> SoResult<Self> {
        linearspan::SymEig::factor_with_par(a, par)
            .map(Self)
            .map_err(map_error)
    }

    /// Compute only the eigenvalues of the symmetric part $\frac{1}{2}(A + A^\top)$ in
    /// non-decreasing (ascending) order ($\lambda_0 \le \dots \le \lambda_{n-1}$) without
    /// forming eigenvectors, using automatic parallelism dispatch.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor`].
    pub fn eigenvalues_only(a: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        // Avoid Rayon per-panel barrier contention on small/medium symmetric EVD (n < 768),
        // matching `Self::factor`.
        let par = if a.nrows().min(a.ncols()) < 768 {
            Par::Seq
        } else {
            auto_factor_par(a.nrows(), a.ncols())
        };
        Self::eigenvalues_only_with_par(a, par)
    }

    /// Compute only the eigenvalues of the symmetric part $\frac{1}{2}(A + A^\top)$ in
    /// non-decreasing (ascending) order without forming eigenvectors, using an explicit
    /// parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor_with_par`].
    pub fn eigenvalues_only_with_par(a: MatRef<'_, f64>, par: Par) -> SoResult<Vec<f64>> {
        linearspan::SymEig::eigenvalues_only_with_par(a, par).map_err(map_error)
    }

    /// Effective number of active positive eigenvalues (inverse participation ratio)
    /// $\operatorname{PR}(A) = (\sum_{\lambda_i > 0} \lambda_i)^2 / \sum_{\lambda_i > 0} \lambda_i^2$
    /// computed directly from eigenvalues without forming eigenvectors.
    ///
    /// Returns `0.0` when no eigenvalues are strictly positive; otherwise bounded in `[1, n]`
    /// with power-of-two scaling for 0-ULP dyadic scale invariance.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::eigenvalues_only`].
    pub fn participation_ratio_from_matrix(a: MatRef<'_, f64>) -> SoResult<f64> {
        let vals = Self::eigenvalues_only(a)?;
        let max_pos = vals.iter().copied().fold(0.0_f64, f64::max);
        if max_pos <= 0.0 || !max_pos.is_finite() {
            return Ok(0.0);
        }
        let max_exp = crate::pow2_exponent(max_pos);
        let mut sum_u = 0.0_f64;
        let mut sum_u2 = 0.0_f64;
        for &lam in &vals {
            if lam > 0.0 {
                let u = crate::scale_by_pow2_exp(lam, -max_exp);
                sum_u += u;
                sum_u2 = u.mul_add(u, sum_u2);
            }
        }
        if sum_u2 > 0.0 && sum_u.is_finite() && sum_u2.is_finite() {
            Ok(((sum_u * sum_u) / sum_u2).clamp(1.0, vals.len() as f64))
        } else {
            Ok(0.0)
        }
    }

    /// Matrix dimension $n$.
    pub fn dim(&self) -> usize {
        self.0.len()
    }

    /// Eigenvalues in non-decreasing (ascending) order ($\lambda_0 \le \dots \le \lambda_{n-1}$).
    pub fn eigenvalues(&self) -> &[f64] {
        self.0.eigenvalues()
    }

    /// Orthonormal eigenvector matrix $U$, where column `j` corresponds to `eigenvalues()[j]`.
    pub fn eigenvectors(&self) -> MatRef<'_, f64> {
        self.0.eigenvectors()
    }

    /// Spectral condition number $\kappa_2(A) = \max_i |\lambda_i| / \min_i |\lambda_i|$
    /// (`f64::INFINITY` if singular or zero).
    #[must_use]
    pub fn condition_number(&self) -> f64 {
        self.0.condition_number()
    }

    /// Effective number of active positive eigenvalues (inverse participation ratio):
    /// $\operatorname{PR}(A) = (\sum_{\lambda_i > 0} \lambda_i)^2 / \sum_{\lambda_i > 0} \lambda_i^2$.
    ///
    /// Returns `0.0` when no eigenvalues are strictly positive; otherwise bounded in `[1, n]`
    /// with power-of-two scaling for 0-ULP dyadic scale invariance.
    #[must_use]
    pub fn participation_ratio(&self) -> f64 {
        self.0.participation_ratio()
    }

    /// Project onto the cone of symmetric matrices with eigenvalues at least
    /// `min_eig` by clipping the spectrum. The floor must be finite and nonnegative.
    pub fn nearest_psd(&self, min_eig: f64) -> SoResult<Mat<f64>> {
        self.0.project_psd(min_eig).map_err(map_error)
    }

    /// Project a symmetric matrix `a` in place onto eigenvalues $\ge \text{min\_eig}$ using `ws`.
    pub fn nearest_psd_in_place(
        a: MatMut<'_, f64>,
        min_eig: f64,
        ws: &mut Workspace,
    ) -> SoResult<()> {
        linearspan::SymEig::nearest_psd_in_place(a, min_eig, ws).map_err(map_error)
    }

    /// Project `a` onto eigenvalues $\ge \max(\text{abs\_floor}, \text{rel\_floor} \cdot \lambda_{\max}^+)$.
    pub fn nearest_psd_with_rel_floor(
        a: MatRef<'_, f64>,
        abs_floor: f64,
        rel_floor: f64,
    ) -> SoResult<Mat<f64>> {
        linearspan::SymEig::nearest_psd_with_rel_floor(a, abs_floor, rel_floor).map_err(map_error)
    }

    /// Project a symmetric matrix `a` in place onto eigenvalues
    /// $\ge \max(\text{abs\_floor}, \text{rel\_floor} \cdot \lambda_{\max}^+)$ using reusable
    /// scratch `ws` (`0` heap allocations after warm-up). Matches [`Self::nearest_psd_with_rel_floor`]
    /// bitwise and leaves `a` unmodified on error.
    pub fn nearest_psd_with_rel_floor_in_place(
        a: MatMut<'_, f64>,
        abs_floor: f64,
        rel_floor: f64,
        ws: &mut Workspace,
    ) -> SoResult<()> {
        linearspan::SymEig::nearest_psd_with_rel_floor_in_place(a, abs_floor, rel_floor, ws)
            .map_err(map_error)
    }

    /// Roy–Vetterli (2007) spectral-entropy effective rank:
    /// $\operatorname{erank}(A) = \exp\!\left(-\sum_i p_i \ln p_i\right)$ where
    /// $p_i = |\lambda_i| / \sum_j |\lambda_j|$.
    ///
    /// Normalizes eigenvalues by an exact power of two before summing so effective rank
    /// is overflow-free up to `f64::MAX`, underflow-free down to subnormals, and strictly
    /// bounded in $[1, n]$ for every non-zero matrix (returning `0.0` for the zero matrix).
    pub fn effective_rank(&self) -> f64 {
        self.0.effective_rank()
    }

    /// Symmetric positive-semidefinite matrix square root
    /// $A^{1/2} = U \operatorname{diag}(\sqrt{\max(\lambda_i, 0)}) U^\top$.
    pub fn sqrt_psd(&self) -> SoResult<Mat<f64>> {
        self.0.sqrt_psd().map_err(map_error)
    }
}

/// LinearSpan [`linearspan::Lu`] factorization with StatOxide error handling.
#[derive(Debug, Clone)]
pub struct LuSolver(linearspan::Lu);

impl LuSolver {
    /// Compute the partial-pivoting LU factorization of square matrix `a` with automatic
    /// FLOP- and outer-Rayon-aware parallelism dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::InvalidInput`] if `a` is empty, [`so_core::SoError::DimensionMismatch`]
    /// if `a` is not square, [`so_core::SoError::NonFiniteInput`] if any entry is non-finite,
    /// or [`so_core::SoError::SingularMatrix`] if `a` is numerically singular.
    pub fn factor(a: MatRef<'_, f64>) -> SoResult<Self> {
        Self::factor_with_par(a, cholesky_auto_par(a.nrows(), a.ncols()))
    }

    /// Compute the partial-pivoting LU factorization of square matrix `a` using an
    /// explicit parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::InvalidInput`] if `a` is empty, [`so_core::SoError::DimensionMismatch`]
    /// if `a` is not square, [`so_core::SoError::NonFiniteInput`] if any entry is non-finite,
    /// or [`so_core::SoError::SingularMatrix`] if `a` is numerically singular.
    pub fn factor_with_par(a: MatRef<'_, f64>, par: Par) -> SoResult<Self> {
        linearspan::Lu::factor_with_par(a, par)
            .map(Self)
            .map_err(map_error)
    }

    /// Matrix dimension $n$.
    pub fn dim(&self) -> usize {
        self.0.dim()
    }

    /// Solve $A x = b$ for a single RHS column.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::DimensionMismatch`] if `b.nrows() != self.dim()`, or
    /// [`so_core::SoError::NonFiniteInput`] if `b` contains non-finite values.
    pub fn solve(&self, b: ColRef<'_, f64>) -> SoResult<Col<f64>> {
        self.0.solve(b).map_err(map_error)
    }

    /// Solve $A X = B$ for multiple RHS columns.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::DimensionMismatch`] if `b.nrows() != self.dim()`, or
    /// [`so_core::SoError::NonFiniteInput`] if `b` contains non-finite values.
    pub fn solve_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        self.0.solve_mat(b).map_err(map_error)
    }

    /// Compute the explicit matrix inverse $A^{-1}$.
    pub fn inverse(&self) -> SoResult<Mat<f64>> {
        self.0.inverse().map_err(map_error)
    }

    /// Determinant $\det(A) = \det(P) \prod_{i=0}^{n-1} U_{ii}$.
    pub fn det(&self) -> f64 {
        self.0.det()
    }

    /// Overflow-safe sign and log absolute determinant `(sign, ln |det(A)|)`.
    ///
    /// Matches `numpy.linalg.slogdet`: `sign` is `+1.0` or `-1.0`, and the second
    /// element is $\sum_{i=0}^{n-1} \ln |U_{ii}|$.
    pub fn log_abs_det(&self) -> (f64, f64) {
        self.0.log_abs_det()
    }
}

/// Reusable factored solver for symmetric positive-definite low-rank-plus-diagonal systems
/// $H = \operatorname{diag}(d) + \alpha B^\top B$ ($d_i > 0$, $\alpha \ge 0$, $B \in \mathbb{R}^{K \times N}$),
/// backed by [`linearspan::dense::LowRankWoodbury`].
#[derive(Debug, Clone)]
pub struct LowRankWoodbury(linearspan::dense::LowRankWoodbury);

impl LowRankWoodbury {
    /// Factor $H = \operatorname{diag}(\text{diag}) + \alpha B^\top B$ with automatic
    /// parallelism dispatch (`auto_gemm_par`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `diag.len() != b.ncols()`,
    /// [`SoError::NonFiniteInput`] if `alpha`, `diag`, or `b` contains `NaN` or infinite values,
    /// [`SoError::InvalidInput`] if `alpha < 0.0` or `b`'s byte count overflows `usize`,
    /// [`SoError::SingularMatrix`] if any `diag[i] <= 0.0`, or
    /// [`SoError::NumericalInstability`] on allocation or numerical range failure.
    pub fn factor_low_rank_plus_diag(
        alpha: f64,
        b: MatRef<'_, f64>,
        diag: &[f64],
    ) -> SoResult<Self> {
        let par = crate::auto_gemm_par(b.nrows(), b.nrows(), b.ncols());
        linearspan::dense::LowRankWoodbury::factor_low_rank_plus_diag_with_par(alpha, b, diag, par)
            .map(Self)
            .map_err(map_error)
    }

    /// Symmetric system dimension $N$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.0.dim()
    }

    /// Low-rank factor row dimension $K$.
    #[inline]
    #[must_use]
    pub const fn rank_dim(&self) -> usize {
        self.0.rank_dim()
    }

    /// Exact Matrix Determinant Lemma log-determinant
    /// $\ln \det(H) = \sum_{i=0}^{N-1} \ln d_i + \ln \det(I_K + \alpha B D^{-1} B^\top)$.
    #[inline]
    #[must_use]
    pub const fn log_det(&self) -> f64 {
        self.0.log_det()
    }

    /// Required 64-byte aligned [`Workspace`] capacity in bytes for [`Self::solve_in_place`].
    #[inline]
    #[must_use]
    pub const fn workspace_bytes(&self) -> usize {
        self.0.workspace_bytes()
    }

    /// Solve $H x = \text{rhs}$ for a single right-hand side slice of length $N$.
    pub fn solve(&self, rhs: &[f64]) -> SoResult<Col<f64>> {
        self.0.solve(rhs).map_err(map_error)
    }

    /// Solve $H x = \text{rhs}$ in place using pre-allocated scratch `ws`.
    pub fn solve_in_place(&self, rhs: &mut [f64], ws: &mut Workspace) -> SoResult<()> {
        self.0.solve_in_place(rhs, ws).map_err(map_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto_gemm_par;
    use crate::reference::{diff, product};
    use crate::view::{frobenius_norm, gram_xtx, mat_from_row_major};
    use so_core::SoError;

    #[test]
    fn real_and_generalized_spectra_match_small_analytic_problems() -> SoResult<()> {
        let rotation = mat_from_row_major(&[0., -1., 1., 0.], 2, 2)?;
        let roots = real_eigenvalues(rotation.as_ref())?;
        assert_eq!(roots.len(), 2);
        assert!(
            roots
                .iter()
                .all(|z| z.re.abs() < 1e-14 && (z.im.abs() - 1.).abs() < 1e-14)
        );
        assert!((roots[0].im + roots[1].im).abs() < 1e-14);
        let a = mat_from_row_major(&[6., 0., 0., 2.], 2, 2)?;
        let b = mat_from_row_major(&[2., 0., 0., 4.], 2, 2)?;
        let roots = generalized_eigenvalues(a.as_ref(), b.as_ref())?;
        assert!((roots[0] - 0.5).abs() < 1e-14 && (roots[1] - 3.).abs() < 1e-14);
        let bad = Mat::zeros(2, 2);
        assert!(generalized_eigenvalues(a.as_ref(), bad.as_ref()).is_err());
        Ok(())
    }

    #[test]
    fn ordered_q_keeps_scores_in_order_and_completes_dependent_columns() -> SoResult<()> {
        let a = mat_from_row_major(&[1., 0., 0., 10., 0., 0.], 3, 2)?;
        let q = ordered_q_columns(a.as_ref(), 0..2, None)?;
        assert_eq!(q[(0, 0)].abs(), 1.);
        assert_eq!(q[(1, 1)].abs(), 1.);
        let duplicate = Mat::from_fn(3, 2, |i, _| (i + 1) as f64);
        let q = ordered_q_columns(duplicate.as_ref(), 0..2, None)?;
        assert_eq!(q.ncols(), 2);
        let gram = gram_xtx(q.as_ref())?;
        for i in 0..2 {
            assert!((gram[(i, i)] - 1.).abs() < 1e-14);
        }
        assert!(gram[(0, 1)].abs() < 1e-14);
        assert!(ordered_q_columns(duplicate.as_ref(), 2..3, Some(1e-14)).is_err());
        let constraints = mat_from_row_major(&[1., 0., 0., 1., 1., 1.], 3, 2)?;
        let tail = ordered_q_columns(constraints.as_ref(), 2..3, Some(1e-14))?;
        for i in 0..2 {
            assert!((tail[(i, 0)] + tail[(2, 0)]).abs() < 1e-14);
        }
        assert!((tail[(2, 0)].abs() - 1. / 3f64.sqrt()).abs() < 1e-14);
        Ok(())
    }

    #[test]
    fn scaled_design_distinguishes_zero_from_invalid_columns() -> SoResult<()> {
        let mut x = Mat::from_fn(
            3,
            2,
            |i, j| if j == 0 { (i + 1) as f64 * 1e200 } else { 0.0 },
        );
        let (qr, scales, zero, scaled) = super::factor_equilibrated_qr_mat(x.as_ref(), 3)?;
        assert_eq!(qr.rank(), 1);
        assert_eq!(zero, [false, true]);
        assert_eq!(scaled[(2, 0)] * scales[0], x[(2, 0)]);
        x[(1, 1)] = f64::INFINITY;
        assert!(super::factor_equilibrated_qr_mat(x.as_ref(), 3).is_err());
        Ok(())
    }

    #[test]
    fn equilibrated_factors_preserve_original_units_and_reject_bad_rhs() -> SoResult<()> {
        let a = mat_from_row_major(&[2f64.powi(-600), 0., 0., 2f64.powi(600)], 2, 2)?;
        let b = mat_from_row_major(&[2f64.powi(-300), 0., 0., 2f64.powi(300)], 2, 2)?;
        let chol = EquilibratedCholesky::factor_strict(a.as_ref(), "mixed scale")?;
        let lu = EquilibratedLu::factor(a.as_ref())?;
        let eye = Mat::identity(2, 2);
        for x in [
            chol.solve_lower_mat(b.as_ref())?,
            chol.solve_upper_t_mat(b.as_ref())?,
            chol.solve_mat(a.as_ref())?,
            lu.solve_mat(a.as_ref())?,
        ] {
            assert_eq!(x, eye);
        }
        let bad = Mat::zeros(1, 1);
        assert!(chol.solve_lower_mat(bad.as_ref()).is_err());
        assert!(chol.solve_mat(bad.as_ref()).is_err());
        let near = mat_from_row_major(&[1., 1., 1., 1. + 1e-14], 2, 2)?;
        assert!(matches!(
            EquilibratedCholesky::factor_strict(near.as_ref(), "near singular"),
            Err(SoError::SingularMatrix(_))
        ));
        let qr = ColPivQrSolver::factor_equilibrated(b.as_ref())?;
        assert_eq!(qr.rank(), 2);
        let inv = qr.xtx_pinv()?;
        assert_eq!(inv[(0, 0)], a[(1, 1)]);
        assert_eq!(inv[(1, 1)], a[(0, 0)]);
        Ok(())
    }

    #[test]
    fn finite_midpoints_and_full_quadratic_forms() -> SoResult<()> {
        let mut a = mat_from_row_major(&[0., f64::MAX, f64::MAX, 0.], 2, 2)?;
        crate::symmetrize(&mut a)?;
        assert_eq!(a[(1, 0)], f64::MAX);
        a[(0, 1)] = 3.;
        a[(1, 0)] = 1.;
        assert_eq!(crate::quad_form(&[1., 2.], a.as_ref())?, 8.);
        crate::symmetrize(&mut a)?;
        assert_eq!(a[(0, 1)], 2.);
        a[(0, 1)] = f64::NAN;
        assert!(crate::quad_form(&[1., 0.], a.as_ref()).is_err());
        assert!(crate::symmetrize(&mut a).is_err());
        Ok(())
    }

    fn hilbert(n: usize) -> Mat<f64> {
        Mat::from_fn(n, n, |i, j| 1.0 / ((i + j + 1) as f64))
    }

    #[test]
    fn relative_rank_and_fit_survive_extreme_uniform_scaling() {
        for scale in [1e-200, 1., 1e200] {
            let a = Mat::from_fn(
                3,
                2,
                |i, j| if i == j { scale * [1., 0.125][j] } else { 0. },
            );
            let b = Col::from_fn(3, |i| scale * [2., 0.25, 0.][i]);
            let qr = ColPivQrSolver::factor(a.as_ref(), Some(0.25)).unwrap();
            let svd = SvdSolver::factor_thin(a.as_ref()).unwrap();
            assert_eq!(qr.rank(), 1);
            assert_eq!(svd.rank(Some(0.25)).unwrap(), 1);
            for x in [
                qr.solve_ls(b.as_ref()).unwrap(),
                svd.solve_ls(b.as_ref(), Some(0.25)).unwrap(),
            ] {
                assert!((x[0] - 2.).abs() < 1e-13);
                assert_eq!(x[1], 0.);
            }
        }
    }

    #[test]
    fn diagnostics_reject_invalid_cutoffs_and_poisoned_upper_triangle() {
        let mut m = Mat::identity(2, 2);
        let svd = SvdSolver::factor_thin(m.as_ref()).unwrap();
        assert!(matches!(svd.rank(Some(-1.)), Err(SoError::InvalidInput(_))));
        assert!(matches!(
            svd.pinv(Some(f64::NAN)),
            Err(SoError::NonFiniteInput { .. })
        ));
        let eig = SymEigSolver::factor(m.as_ref()).unwrap();
        assert!(matches!(
            eig.nearest_psd(-1.),
            Err(SoError::InvalidInput(_))
        ));
        m[(0, 1)] = f64::INFINITY;
        assert!(matches!(
            CholeskySolver::factor(m.as_ref()),
            Err(SoError::NonFiniteInput { index: 2, .. })
        ));
    }

    #[test]
    fn col_piv_qr_matches_svd_on_ill_conditioned_hilbert() {
        let n = 8;
        let h = hilbert(n);
        let x_true = Col::from_fn(n, |i| (i as f64 + 1.0) * 0.5 - 1.5);
        let b_mat = product(h.as_ref(), x_true.as_mat());
        let b = Col::from_fn(n, |i| b_mat[(i, 0)]);

        let qr = ColPivQrSolver::factor(h.as_ref(), None).unwrap();
        let svd = SvdSolver::factor_thin(h.as_ref()).unwrap();

        assert_eq!(qr.rank(), n);
        assert!(qr.is_full_rank());
        assert_eq!(svd.rank(None).unwrap(), n);
        assert!(svd.condition_number() > 1e9);

        let x_qr = qr.solve_ls(b.as_ref()).unwrap();
        let x_svd = svd.solve_ls(b.as_ref(), None).unwrap();

        for i in 0..n {
            assert!(
                (x_qr[i] - x_true[i]).abs() < 1e-5,
                "qr error at {i}: got {}, expected {}",
                x_qr[i],
                x_true[i]
            );
            assert!(
                (x_qr[i] - x_svd[i]).abs() < 1e-5,
                "qr vs svd diff at {i}: {} vs {}",
                x_qr[i],
                x_svd[i]
            );
        }
    }

    #[test]
    fn col_piv_qr_longley_style_collinear_and_rank_deficient() {
        // Longley-scale covariates (large uncentered year + GNP scale) plus an exact collinear column.
        let years = [
            1947.0, 1948.0, 1949.0, 1950.0, 1951.0, 1952.0, 1953.0, 1954.0, 1955.0, 1956.0,
        ];
        let gnp = [
            234_289.0, 259_426.0, 258_054.0, 284_599.0, 328_975.0, 346_999.0, 365_385.0, 363_112.0,
            397_469.0, 419_180.0,
        ];
        let n = years.len();
        // Column 3 = 2 * col0 + 0.01 * col1 (exact collinearity!)
        let x = Mat::from_fn(n, 4, |i, j| match j {
            0 => 1.0,
            1 => years[i],
            2 => gnp[i],
            _ => 2.0 + 0.01 * years[i],
        });
        let y = Col::from_fn(n, |i| {
            10.0 + 0.25 * years[i] + 1e-4 * gnp[i] + ((i % 3) as f64 - 1.0) * 0.5
        });

        let qr = ColPivQrSolver::factor(x.as_ref(), None).unwrap();
        let svd = SvdSolver::factor_thin(x.as_ref()).unwrap();

        assert_eq!(qr.rank(), 3);
        assert!(!qr.is_full_rank());
        assert_eq!(svd.rank(None).unwrap(), 3);
        assert_eq!(qr.independent_columns().len(), 3);

        let beta_qr = qr.solve_ls(y.as_ref()).unwrap();
        let beta_svd = svd.solve_ls(y.as_ref(), None).unwrap();

        // Fitted values X * beta must match identically between QR basic and SVD min-norm solutions.
        let fit_qr = product(x.as_ref(), beta_qr.as_mat());
        let fit_svd = product(x.as_ref(), beta_svd.as_mat());
        let diff = diff(fit_qr.as_ref(), fit_svd.as_ref());
        assert!(frobenius_norm(diff.as_ref()).unwrap() < 1e-9);

        // Hat diagonal sum equals rank and matches exact rational leverage and
        // column-equilibrated SVD U_r U_r^T to < 1e-11.
        // Note: on this uncentered Longley-scale matrix, unscaled kappa_2(X) ~ 6.8e8
        // (while column-equilibrated kappa_2(X D) ~ 6.8e2), so unscaled X * pinv(X)
        // suffers ~1e-7 cancellation loss whereas ColPivQR (column-scale invariant)
        // and equilibrated SVD U_r U_r^T both retain ~12 digits of accuracy.
        let h_diag = qr.hat_diag().unwrap();
        let h_sum: f64 = h_diag.iter().sum();
        assert!((h_sum - 3.0).abs() < 1e-12);

        let h_exact = [
            0.348_412_821_111_795,
            0.286_881_770_830_491,
            0.434_654_016_480_775,
            0.231_153_437_963_186,
            0.290_938_594_074_663,
            0.224_102_445_605_630,
            0.202_338_770_417_646,
            0.386_947_144_734_857,
            0.249_043_363_609_631,
            0.345_527_635_171_326,
        ];

        // Column-equilibrated SVD spans the exact same column space with kappa ~ 680.
        let col_norms: Vec<f64> = (0..4)
            .map(|j| frobenius_norm(x.as_ref().col(j).unwrap()).unwrap())
            .collect();
        let x_eq = Mat::from_fn(n, 4, |i, j| x[(i, j)] / col_norms[j]);
        let svd_eq = SvdSolver::factor_thin(x_eq.as_ref()).unwrap();
        assert_eq!(svd_eq.rank(None).unwrap(), 3);
        let u_eq = svd_eq.u();

        for (i, (&hi, &h_ref)) in h_diag.iter().zip(h_exact.iter()).enumerate() {
            let h_svd_eq: f64 = (0..3).map(|j| u_eq[(i, j)] * u_eq[(i, j)]).sum();
            assert!(
                (hi - h_ref).abs() < 1e-11,
                "hat_diag vs exact rational at {i}: qr={hi}, exact={h_ref}"
            );
            assert!(
                (hi - h_svd_eq).abs() < 1e-11,
                "hat_diag vs equilibrated SVD at {i}: qr={hi}, svd_eq={h_svd_eq}"
            );
        }

        // Unscaled X * pinv(X) still matches within the expected kappa_2(X) * eps bound (~1e-7).
        let pinv = svd.pinv(None).unwrap();
        let hat_unscaled = product(x.as_ref(), pinv.as_ref());
        for (i, &hi) in h_diag.iter().enumerate() {
            assert!((hi - hat_unscaled[(i, i)]).abs() < 1e-6);
        }
    }

    #[test]
    fn col_piv_qr_handles_exact_zero_columns_cleanly() {
        let x = mat_from_row_major(
            &[
                1.0, 0.0, 2.0, //
                1.0, 0.0, -1.0, //
                1.0, 0.0, 3.0, //
                1.0, 0.0, 0.0,
            ],
            4,
            3,
        )
        .unwrap();
        let y = Col::from_fn(4, |i| [5.0, -1.0, 7.0, 1.0][i]);

        let qr = ColPivQrSolver::factor(x.as_ref(), None).unwrap();
        assert_eq!(qr.rank(), 2);
        let beta = qr.solve_ls(y.as_ref()).unwrap();
        assert!((beta[0] - 1.0).abs() < 1e-13);
        assert_eq!(beta[1], 0.0);
        assert!((beta[2] - 2.0).abs() < 1e-13);

        let h_diag = qr.hat_diag().unwrap();
        assert!(h_diag.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!((h_diag.iter().sum::<f64>() - 2.0).abs() < 1e-13);

        let pinv = qr.xtx_pinv().unwrap();
        assert_eq!(pinv[(1, 1)], 0.0);
        assert!(crate::validate_finite_mat("output", pinv.as_ref()).is_ok());
    }

    #[test]
    fn col_piv_qr_xtx_pinv_and_hat_diag_match_exact_full_rank() {
        let x = mat_from_row_major(
            &[
                1.0, 2.0, -1.0, //
                1.0, -1.0, 3.0, //
                1.0, 4.0, 2.0, //
                1.0, 0.5, -2.5, //
                1.0, -3.0, 1.5, //
                1.0, 2.5, 0.5,
            ],
            6,
            3,
        )
        .unwrap();

        let qr = ColPivQrSolver::factor(x.as_ref(), None).unwrap();
        let xtx = gram_xtx(x.as_ref()).unwrap();
        let chol = CholeskySolver::factor(xtx.as_ref()).unwrap();
        let expected_inv = chol.inverse().unwrap();
        let qr_inv = qr.xtx_pinv().unwrap();

        let err = diff(qr_inv.as_ref(), expected_inv.as_ref());
        assert!(frobenius_norm(err.as_ref()).unwrap() < 1e-12);

        let hat_full = product(
            product(x.as_ref(), expected_inv.as_ref()).as_ref(),
            x.as_ref().transpose(),
        );
        let h_diag = qr.hat_diag().unwrap();
        for (i, &hi) in h_diag.iter().enumerate() {
            assert!((hi - hat_full[(i, i)]).abs() < 1e-13);
        }
    }

    #[test]
    fn col_piv_qr_blocked_fast_path_matches_pivoted_to_1e_13() {
        let m = 200;
        let p = 12;
        let x = Mat::from_fn(m, p, |i, j| {
            if j == 0 {
                1.0
            } else {
                let t = (i as f64 + 1.0) * 0.07;
                let k = j as f64;
                (t * k).sin() + 0.5 * (t * (k + 0.5)).cos()
            }
        });
        let y = Col::from_fn(m, |i| {
            let mut acc = 1.5;
            for j in 1..p {
                acc += ((j as f64) * 0.25 - 1.0) * x[(i, j)];
            }
            acc + 0.1 * ((i as f64) * 0.31).sin()
        });
        let b_mat = Mat::from_fn(m, 3, |i, c| {
            y[i] * (1.0 + 0.2 * (c as f64)) + ((i + c) as f64 * 0.13).cos()
        });

        let fast = ColPivQrSolver::factor(x.as_ref(), None).unwrap();

        assert_eq!(fast.rank(), p);
        assert!(fast.is_full_rank());
        assert_eq!(fast.pivot_order(), (0..p).collect::<Vec<_>>());
        assert_eq!(fast.independent_columns(), (0..p).collect::<Vec<_>>());

        // The rank remains full but the fast-path acceptance threshold exceeds the diagonal ratio.
        let piv = ColPivQrSolver::factor_with_par(x.as_ref(), Some(0.095), Par::Seq).unwrap();
        assert_eq!(piv.rank(), p);
        assert_ne!(piv.pivot_order(), fast.pivot_order());

        let beta_fast = fast.solve_ls(y.as_ref()).unwrap();
        let beta_piv = piv.solve_ls(y.as_ref()).unwrap();
        for j in 0..p {
            assert!(
                (beta_fast[j] - beta_piv[j]).abs() < 1e-13,
                "solve_ls diff at {j}: {} vs {}",
                beta_fast[j],
                beta_piv[j]
            );
        }

        let mat_fast = fast.solve_ls_mat(b_mat.as_ref()).unwrap();
        let mat_piv = piv.solve_ls_mat(b_mat.as_ref()).unwrap();
        assert!(
            frobenius_norm(diff(mat_fast.as_ref(), mat_piv.as_ref()).as_ref()).unwrap() < 1e-13
        );

        let pinv_fast = fast.xtx_pinv().unwrap();
        let pinv_piv = piv.xtx_pinv().unwrap();
        assert!(
            frobenius_norm(diff(pinv_fast.as_ref(), pinv_piv.as_ref()).as_ref()).unwrap() < 1e-13
        );

        let h_fast = fast.hat_diag().unwrap();
        let h_piv = piv.hat_diag().unwrap();
        for (i, (&hf, &hp)) in h_fast.iter().zip(h_piv.iter()).enumerate() {
            assert!(
                (hf - hp).abs() < 1e-13,
                "hat_diag diff at {i}: {hf} vs {hp}"
            );
        }

        // Verify ill-conditioned Hilbert H_8 automatically falls back to Pivoted.
        let h8 = hilbert(8);
        let h8_qr = ColPivQrSolver::factor(h8.as_ref(), None).unwrap();
        assert_ne!(h8_qr.pivot_order(), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn cholesky_log_det_solve_lower_and_inverse() {
        let a = mat_from_row_major(
            &[
                4.0, 1.0, -0.5, //
                1.0, 3.0, 0.5, //
                -0.5, 0.5, 2.5,
            ],
            3,
            3,
        )
        .unwrap();
        let chol = CholeskySolver::factor(a.as_ref()).unwrap();

        let inv = chol.inverse().unwrap();
        let eye = product(a.as_ref(), inv.as_ref());
        for i in 0..3 {
            for j in 0..3 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((eye[(i, j)] - target).abs() < 1e-13);
            }
        }

        let lu = LuSolver::factor(a.as_ref()).unwrap();
        assert!((chol.log_det() - lu.det().ln()).abs() < 1e-13);

        let v = Col::from_fn(3, |i| (i as f64) + 1.5);
        let z = chol.solve_lower(v.as_ref()).unwrap();
        let l = chol.lower_factor();
        let lz = product(l, z.as_mat());
        for i in 0..3 {
            assert!((lz[(i, 0)] - v[i]).abs() < 1e-13);
        }

        // Indefinite matrix must return SingularMatrix.
        let indef = mat_from_row_major(&[1.0, 2.0, 2.0, 1.0], 2, 2).unwrap();
        assert!(matches!(
            CholeskySolver::factor(indef.as_ref()),
            Err(SoError::SingularMatrix(_))
        ));
    }

    #[test]
    fn sym_eig_nearest_psd_idempotent_effective_rank_and_sqrt() {
        // Symmetric matrix with one negative eigenvalue (-1.0) and two positive eigenvalues.
        let a = mat_from_row_major(
            &[
                1.0, 2.0, 0.0, //
                2.0, 1.0, 0.0, //
                0.0, 0.0, 4.0,
            ],
            3,
            3,
        )
        .unwrap();
        let eig = SymEigSolver::factor(a.as_ref()).unwrap();
        let evals = eig.eigenvalues();
        // Ascending order: -1, 3, 4
        assert!((evals[0] - (-1.0)).abs() < 1e-13);
        assert!((evals[1] - 3.0).abs() < 1e-13);
        assert!((evals[2] - 4.0).abs() < 1e-13);

        let psd1 = eig.nearest_psd(0.0).unwrap();
        let eig_psd1 = SymEigSolver::factor(psd1.as_ref()).unwrap();
        assert!(eig_psd1.eigenvalues()[0] >= -1e-13);
        let psd2 = eig_psd1.nearest_psd(0.0).unwrap();
        assert!(frobenius_norm(diff(psd1.as_ref(), psd2.as_ref()).as_ref()).unwrap() < 1e-13);

        // sqrt_psd squared reconstructs psd1.
        let root = eig_psd1.sqrt_psd().unwrap();
        let recon = product(root.as_ref(), root.as_ref());
        assert!(frobenius_norm(diff(recon.as_ref(), psd1.as_ref()).as_ref()).unwrap() < 1e-12);

        // Identity effective rank equals dimension.
        let eye = Mat::<f64>::identity(4, 4);
        let eig_eye = SymEigSolver::factor(eye.as_ref()).unwrap();
        assert!((eig_eye.effective_rank() - 4.0).abs() < 1e-13);
    }

    #[test]
    fn sym_eig_equilibrates_extreme_scales_effective_rank_and_psd_reconstructions() {
        let min_sub = f64::from_bits(1); // 2^-1074 ≈ 5e-324

        // 1. Exact Issue #10 reproducer & off-diagonal symmetric [[0, c], [c, 0]] across
        // [5e-324, 1.2e308] (catches pre-EVD a+b overflow at 1.2e308 and subnormal flush at 5e-324).
        for &c in &[min_sub, 1e-320_f64, 1e-160, 1.0, 1e160, 1.2e308] {
            let m = Mat::from_fn(2, 2, |i, j| if i == j { 0.0 } else { c });
            let eig = SymEigSolver::factor(m.as_ref()).unwrap();
            let evals = eig.eigenvalues();
            if c == min_sub {
                assert!((evals[0] + c).abs() <= min_sub);
                assert!((evals[1] - c).abs() <= min_sub);
            } else {
                assert!(
                    ((evals[0] + c) / c).abs() <= 1e-13,
                    "c={c:e}, evals={evals:?}"
                );
                assert!(
                    ((evals[1] - c) / c).abs() <= 1e-13,
                    "c={c:e}, evals={evals:?}"
                );
            }
            let u = eig.eigenvectors();
            let utu = product(u.transpose(), u);
            let eye2 = Mat::<f64>::identity(2, 2);
            assert!(
                frobenius_norm(diff(utu.as_ref(), eye2.as_ref()).as_ref()).unwrap() <= 1e-13,
                "c={c:e}, orthonormality failed"
            );
            assert!(
                (eig.effective_rank() - 2.0).abs() <= 1e-13 && eig.effective_rank() <= 2.0,
                "c={c:e}, erank={}",
                eig.effective_rank()
            );
        }

        // Direct extreme-scale diagonal & correlated 3x3 orthogonal similarity Q * diag(L) * Q^T.
        let s3 = 3.0_f64.sqrt();
        let s2 = 2.0_f64.sqrt();
        let s6 = 6.0_f64.sqrt();
        let q = mat_from_row_major(
            &[
                1.0 / s3,
                1.0 / s2,
                1.0 / s6, //
                1.0 / s3,
                -1.0 / s2,
                1.0 / s6, //
                1.0 / s3,
                0.0,
                -2.0 / s6,
            ],
            3,
            3,
        )
        .unwrap();
        let base_eigs = [-1.5_f64, 2.0, 5.0];
        let base_a = Mat::from_fn(3, 3, |i, j| {
            (0..3).map(|k| q[(i, k)] * base_eigs[k] * q[(j, k)]).sum()
        });
        let eig_base = SymEigSolver::factor(base_a.as_ref()).unwrap();
        let erank_base = eig_base.effective_rank();

        // Dyadic scaling 2^k in [2^-1020, 2^1020]: 0-ULP on effective_rank(), <= 2 ULP on eigenvalues.
        for &pow in &[-1020_i32, -500, -100, 100, 500, 1020] {
            let c = 2.0_f64.powi(pow);
            let scaled = Mat::from_fn(3, 3, |i, j| base_a[(i, j)] * c);
            let eig_s = SymEigSolver::factor(scaled.as_ref()).unwrap();
            assert_eq!(
                eig_s.effective_rank().to_bits(),
                erank_base.to_bits(),
                "dyadic 2^{pow} erank drift"
            );
            for k in 0..3 {
                let expected = eig_base.eigenvalues()[k] * c;
                let rel = (eig_s.eigenvalues()[k] - expected).abs() / expected.abs();
                assert!(rel <= 1e-15, "dyadic 2^{pow}, k={k}, rel={rel:e}");
            }
        }

        // Decimal scaling across [1e-310, 1e307]: eigenvalues, erank, nearest_psd, and sqrt_psd.
        for &c in &[1e-310_f64, 1e-200, 1e-160, 1e160, 1e200, 1e307] {
            let scaled = Mat::from_fn(3, 3, |i, j| base_a[(i, j)] * c);
            let eig_s = SymEigSolver::factor(scaled.as_ref()).unwrap();
            assert!(
                (eig_s.effective_rank() - erank_base).abs() <= 1e-13,
                "decimal c={c:e} erank mismatch"
            );
            for (k, &base_eig) in base_eigs.iter().enumerate() {
                let expected = base_eig * c;
                let rel = (eig_s.eigenvalues()[k] - expected).abs() / expected.abs();
                assert!(rel <= 1e-13, "decimal c={c:e}, k={k}, rel={rel:e}");
            }
            let u = eig_s.eigenvectors();
            let eye3 = Mat::<f64>::identity(3, 3);
            assert!(
                frobenius_norm(diff(product(u.transpose(), u).as_ref(), eye3.as_ref()).as_ref())
                    .unwrap()
                    <= 1e-13
            );

            // Equilibrated nearest_psd & sqrt_psd reconstruction accuracy at extreme scales.
            let psd = eig_s.nearest_psd(0.0).unwrap();
            let eig_psd = SymEigSolver::factor(psd.as_ref()).unwrap();
            assert!(eig_psd.eigenvalues()[0] >= -1e-13 * c);
            assert!(((eig_psd.eigenvalues()[1] - 2.0 * c) / (2.0 * c)).abs() <= 1e-13);
            assert!(((eig_psd.eigenvalues()[2] - 5.0 * c) / (5.0 * c)).abs() <= 1e-13);

            let root = eig_s.sqrt_psd().unwrap();
            let eig_root = SymEigSolver::factor(root.as_ref()).unwrap();
            assert!(eig_root.eigenvalues()[0] >= -1e-13 * c.sqrt());
            assert!(
                ((eig_root.eigenvalues()[1] - (2.0 * c).sqrt()) / (2.0 * c).sqrt()).abs() <= 1e-13
            );
            assert!(
                ((eig_root.eigenvalues()[2] - (5.0 * c).sqrt()) / (5.0 * c).sqrt()).abs() <= 1e-13
            );
        }

        // Subnormal nearest_psd & sqrt_psd (no double-quantization trace inflation at 2^-1074).
        let six_sub = 6.0 * min_sub;
        let sub_rot = Mat::from_fn(2, 2, |i, j| if i == j { 0.0 } else { six_sub });
        let eig_sub = SymEigSolver::factor(sub_rot.as_ref()).unwrap();
        let psd_sub = eig_sub.nearest_psd(0.0).unwrap();
        // True nearest_psd of [[0, 6u], [6u, 0]] is [[3u, 3u], [3u, 3u]] with trace 6u.
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (psd_sub[(i, j)] - 3.0 * min_sub).abs() <= min_sub,
                    "subnormal nearest_psd[({i},{j})]={:e}",
                    psd_sub[(i, j)]
                );
            }
        }
        // Single-ULP subnormal [[0, u], [u, 0]]: trace of nearest_psd must not inflate to 2u.
        let one_sub_rot = Mat::from_fn(2, 2, |i, j| if i == j { 0.0 } else { min_sub });
        let eig_one_sub = SymEigSolver::factor(one_sub_rot.as_ref()).unwrap();
        let psd_one_sub = eig_one_sub.nearest_psd(0.0).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!((psd_one_sub[(i, j)] - 0.5 * min_sub).abs() <= min_sub);
            }
        }
        let sqrt_one_sub = eig_one_sub.sqrt_psd().unwrap();
        let expected_sqrt_entry = 0.5 * min_sub.sqrt(); // exact normal ~ 1.111e-162
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    ((sqrt_one_sub[(i, j)] - expected_sqrt_entry) / expected_sqrt_entry).abs()
                        <= 1e-13
                );
            }
        }

        // All-negative nearest_psd short-circuits cleanly to exact zeros.
        let neg = Mat::from_fn(2, 2, |i, j| if i == j { -2.0 } else { 0.0 });
        let psd_zero = SymEigSolver::factor(neg.as_ref())
            .unwrap()
            .nearest_psd(0.0)
            .unwrap();
        assert_eq!(frobenius_norm(psd_zero.as_ref()).unwrap(), 0.0);

        // Zero matrix exact contract.
        let zeros = Mat::<f64>::zeros(3, 3);
        let eig_zero = SymEigSolver::factor(zeros.as_ref()).unwrap();
        assert_eq!(eig_zero.eigenvalues(), &[0.0, 0.0, 0.0]);
        assert_eq!(eig_zero.effective_rank(), 0.0);

        // effective_rank(I_n) <= n strictly for n = 1..=64 and erank(diag(1e308, 1e308, 1e308)) == 3.0.
        for n in 1..=64 {
            let eye = Mat::<f64>::identity(n, n);
            let er = SymEigSolver::factor(eye.as_ref()).unwrap().effective_rank();
            assert!(er <= n as f64, "n={n}, erank={er:.17} exceeded n");
            assert!(
                (er - n as f64).abs() <= 1e-13 * (n as f64),
                "n={n}, erank={er:.17} drifted from n"
            );
        }
        let huge_diag = Mat::from_fn(3, 3, |i, j| if i == j { 1.0e308 } else { 0.0 });
        let eig_hd = SymEigSolver::factor(huge_diag.as_ref()).unwrap();
        let er_hd = eig_hd.effective_rank();
        assert!(
            er_hd <= 3.0 && (er_hd - 3.0).abs() <= 1e-14,
            "er_hd={er_hd:.17}"
        );

        // Negative test: 4x4 all-1e308 has true eigenvalue 4e308 > f64::MAX -> NumericalInstability.
        let overflow_sym = Mat::from_fn(4, 4, |_, _| 1.0e308);
        assert!(matches!(
            SymEigSolver::factor(overflow_sym.as_ref()),
            Err(SoError::NumericalInstability(_))
        ));

        // Phase C regression: reconstruct_from_diag near f64::MAX must stay finite
        // (respecting the exact spectral-norm bound |(U diag(d) U^T)_{ij}| <= max_k |d_k|).
        // Counterexample A: nearest_psd(f64::MAX) on O(1) 2x2 and 3x3 orthogonal matrices.
        let ce_a2 = mat_from_row_major(&[2.0, 2.1, 2.1, 3.0], 2, 2).unwrap();
        let psd_max_2 = SymEigSolver::factor(ce_a2.as_ref())
            .unwrap()
            .nearest_psd(f64::MAX)
            .unwrap();
        assert!(crate::validate_finite_mat("output", psd_max_2.as_ref()).is_ok());
        for i in 0..2 {
            assert!(((psd_max_2[(i, i)] - f64::MAX) / f64::MAX).abs() <= 1e-14);
        }
        assert!((psd_max_2[(0, 1)] / f64::MAX).abs() <= 1e-14);
        assert_eq!(psd_max_2[(0, 1)], psd_max_2[(1, 0)]);

        let psd_max_3 = eig_base.nearest_psd(f64::MAX).unwrap();
        assert!(crate::validate_finite_mat("output", psd_max_3.as_ref()).is_ok());
        for i in 0..3 {
            assert!(((psd_max_3[(i, i)] - f64::MAX) / f64::MAX).abs() <= 1e-14);
        }

        // A rotation near the rounding boundary exercises reconstruction at MAX.
        let q_up = std::f64::consts::FRAC_1_SQRT_2.next_up();
        let rotated = mat_from_row_major(&[1., q_up, q_up, 1.], 2, 2).unwrap();
        let forced_solver = SymEigSolver::factor(rotated.as_ref()).unwrap();
        let psd_forced = forced_solver.nearest_psd(f64::MAX).unwrap();
        assert!(crate::validate_finite_mat("output", psd_forced.as_ref()).is_ok());
        assert_eq!(psd_forced[(0, 0)], f64::MAX);
        assert_eq!(psd_forced[(1, 1)], f64::MAX);

        // Counterexample B: nearest_psd(0.0) on rotated near-f64::MAX SPD matrix.
        let ce_b = mat_from_row_major(
            &[
                1.797_693_134_862_315_5e308,
                -1.902_297_227_095_462_3e291,
                -1.902_297_227_095_462_3e291,
                f64::MAX,
            ],
            2,
            2,
        )
        .unwrap();
        let psd_ce_b = SymEigSolver::factor(ce_b.as_ref())
            .unwrap()
            .nearest_psd(0.0)
            .unwrap();
        assert!(crate::validate_finite_mat("output", psd_ce_b.as_ref()).is_ok());
        assert_eq!(psd_ce_b[(0, 1)], psd_ce_b[(1, 0)]);
    }

    #[test]
    fn lu_solver_det_log_abs_det_and_singularity() {
        let a = mat_from_row_major(
            &[
                0.0, 2.0, 1.0, //
                3.0, -1.0, 2.0, //
                1.0, 4.0, -2.0,
            ],
            3,
            3,
        )
        .unwrap();
        let lu = LuSolver::factor(a.as_ref()).unwrap();
        // Exact determinant = 0 - 2*(-6-2) + 1*(12+1) = 16 + 13 = 29
        assert!((lu.det() - 29.0).abs() < 1e-12);
        let (sign, log_abs) = lu.log_abs_det();
        assert_eq!(sign, 1.0);
        assert!((log_abs - 29.0_f64.ln()).abs() < 1e-12);

        let b = Col::from_fn(3, |i| (i + 1) as f64);
        let x = lu.solve(b.as_ref()).unwrap();
        let ax = product(a.as_ref(), x.as_mat());
        for i in 0..3 {
            assert!((ax[(i, 0)] - b[i]).abs() < 1e-13);
        }

        let singular = mat_from_row_major(&[1.0, 2.0, 2.0, 4.0], 2, 2).unwrap();
        assert!(matches!(
            LuSolver::factor(singular.as_ref()),
            Err(SoError::SingularMatrix(_))
        ));
    }

    #[test]
    fn col_piv_qr_solve_x_xtx_inv_contrast_blocked_pivoted_and_errors() {
        // 1. Blocked well-conditioned tall matrix: X (X^T X)^{-1} v vs direct inverse.
        let x_well = mat_from_row_major(
            &[
                1.0, 0.0, 2.0, //
                1.0, 1.0, 1.0, //
                1.0, 2.0, 3.0, //
                1.0, 3.0, 1.0, //
                1.0, 4.0, 5.0, //
                1.0, 5.0, 2.0,
            ],
            6,
            3,
        )
        .unwrap();
        let qr_well = ColPivQrSolver::factor(x_well.as_ref(), None).unwrap();
        let xtx_inv = qr_well.xtx_pinv().unwrap();
        let v = [0.5, -1.25, 0.75];
        let z = qr_well.solve_x_xtx_inv_contrast(&v).unwrap();
        let mut xtx_inv_v = [0.0; 3];
        for j in 0..3 {
            for k in 0..3 {
                xtx_inv_v[j] += xtx_inv[(j, k)] * v[k];
            }
        }
        for i in 0..6 {
            let expected = (0..3).map(|j| x_well[(i, j)] * xtx_inv_v[j]).sum::<f64>();
            assert!(
                (z[i] - expected).abs() < 1e-13,
                "row {i}: {} vs {expected}",
                z[i]
            );
        }

        // 2. Forced column-pivoted path via large column scale disparity (triggers pivoted fallback).
        let x_piv = mat_from_row_major(
            &[
                1e-5, 1e5, 1.0, //
                2e-5, 2e5, 0.5, //
                3e-5, -1e5, 2.0, //
                4e-5, 3e5, -1.0, //
                5e-5, 0.5e5, 1.5,
            ],
            5,
            3,
        )
        .unwrap();
        let qr_piv = ColPivQrSolver::factor(x_piv.as_ref(), None).unwrap();
        assert_eq!(qr_piv.rank(), 3);
        assert_ne!(qr_piv.pivot_order(), vec![0, 1, 2]);
        let xtx_inv_piv = qr_piv.xtx_pinv().unwrap();
        for col_idx in 0..3 {
            let mut e_j = [0.0; 3];
            e_j[col_idx] = 1.0;
            let got = qr_piv.solve_x_xtx_inv_contrast(&e_j).unwrap();
            for i in 0..5 {
                let expected = (0..3)
                    .map(|k| x_piv[(i, k)] * xtx_inv_piv[(k, col_idx)])
                    .sum::<f64>();
                let scale = expected.abs().max(1.0);
                assert!(
                    (got[i] - expected).abs() <= 1e-10 * scale,
                    "col {col_idx} row {i}: {} vs {expected}",
                    got[i]
                );
            }
        }

        // 3. Error cases: rank-deficient, dimension mismatch, non-finite contrast.
        let x_sing = mat_from_row_major(&[1.0, 2.0, 2.0, 4.0, 3.0, 6.0], 3, 2).unwrap();
        let qr_sing = ColPivQrSolver::factor(x_sing.as_ref(), None).unwrap();
        assert!(matches!(
            qr_sing.solve_x_xtx_inv_contrast(&[1.0, 0.0]),
            Err(SoError::SingularMatrix(_))
        ));
        assert!(matches!(
            qr_well.solve_x_xtx_inv_contrast(&[1.0, 0.0]),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            qr_well.solve_x_xtx_inv_contrast(&[1.0, f64::NAN, 0.0]),
            Err(SoError::NonFiniteInput { .. })
        ));

        // 4. Bilinear form a^T (X^T X)^{-1} b matches xtx_pinv on blocked & forced-pivot matrices.
        let u = [-0.25, 1.5, 0.5];
        let bil_well = qr_well.solve_xtx_inv_bilinear(&u, &v).unwrap();
        let mut expected_well = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                expected_well += u[i] * xtx_inv[(i, j)] * v[j];
            }
        }
        assert!((bil_well - expected_well).abs() < 1e-13);

        for i in 0..3 {
            for j in 0..3 {
                let mut ei = [0.0; 3];
                let mut ej = [0.0; 3];
                ei[i] = 1.0;
                ej[j] = 1.0;
                let got = qr_piv.solve_xtx_inv_bilinear(&ei, &ej).unwrap();
                let exp = xtx_inv_piv[(i, j)];
                let scale = exp.abs().max(1.0);
                assert!(
                    (got - exp).abs() <= 1e-10 * scale,
                    "bilinear ({i},{j}): {got} vs {exp}"
                );
            }
        }

        assert!(matches!(
            qr_sing.solve_xtx_inv_bilinear(&[1.0, 0.0], &[0.0, 1.0]),
            Err(SoError::SingularMatrix(_))
        ));
        assert!(matches!(
            qr_well.solve_xtx_inv_bilinear(&[1.0, 0.0], &[1.0, 0.0, 0.0]),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            qr_well.solve_xtx_inv_bilinear(&[1.0, 0.0, 0.0], &[1.0, f64::INFINITY, 0.0]),
            Err(SoError::NonFiniteInput { .. })
        ));
    }

    #[test]
    fn col_piv_qr_solve_xtx_inv_bilinear_rejects_nonzero_product_underflow() {
        // Uniform finite scale 1e165 keeps the matrix well-conditioned and full-rank in QR,
        // producing normal finite R^{-T} e_1 ~ 5e-166 whose square underflows to 0.0 in f64;
        // solve_xtx_inv_bilinear must fail explicitly rather than silently returning 0.0.
        let s = 1e165_f64;
        let x =
            mat_from_row_major(&[s, -1.5 * s, s, -0.5 * s, s, 0.5 * s, s, 1.5 * s], 4, 2).unwrap();
        let qr = ColPivQrSolver::factor(x.as_ref(), None).unwrap();
        assert!(qr.is_full_rank());
        assert!(matches!(
            qr.solve_xtx_inv_bilinear(&[0.0, 1.0], &[0.0, 1.0]),
            Err(SoError::NumericalInstability(_))
        ));
        assert!(matches!(
            qr.solve_xtx_inv_bilinear(&[1.0, 0.0], &[1.0, 0.0]),
            Err(SoError::NumericalInstability(_))
        ));
    }

    #[test]
    fn explicit_par_and_auto_dispatch_parity_across_all_solvers() {
        use crate::view::{gram_xtwx, gram_xtwx_with_par, gram_xtx_with_par};
        use crate::{get_global_parallelism, set_global_parallelism};

        // Synthetic well-conditioned rectangular, wide, and SPD matrices.
        let mut state = 42_u64;
        let mut next_val = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state as f64) / (u64::MAX as f64)) * 2.0 - 1.0
        };
        let rect = Mat::from_fn(24, 8, |_, _| next_val());
        let wide = Mat::from_fn(6, 10, |_, _| next_val());
        let sq = Mat::from_fn(12, 12, |i, j| next_val() + if i == j { 6.0 } else { 0.0 });
        let sym = Mat::from_fn(12, 12, |i, j| sq[(i, j)].midpoint(sq[(j, i)]));
        let mut spd = gram_xtx_with_par(rect.as_ref(), Par::Seq).unwrap();
        for i in 0..8 {
            spd[(i, i)] += 1.0;
        }
        let weights: Vec<f64> = (0..24).map(|i| 0.5 + (i as f64) * 0.1).collect();
        let rhs_rect = Col::from_fn(24, |i| (i as f64) * 0.25 - 1.0);
        let rhs_wide = Col::from_fn(6, |i| (i as f64) + 0.5);
        let rhs_sq = Col::from_fn(12, |i| (i as f64) - 3.0);
        let rhs_spd = Col::from_fn(8, |i| (i as f64) + 1.0);

        #[cfg(feature = "rayon")]
        let pars = [Par::Seq, Par::Threads(4)];
        #[cfg(not(feature = "rayon"))]
        let pars = [Par::Seq];

        let svd_seq = SvdSolver::factor_thin_with_par(rect.as_ref(), Par::Seq).unwrap();
        let evd_seq = SymEigSolver::factor_with_par(sym.as_ref(), Par::Seq).unwrap();
        let qr_seq = ColPivQrSolver::factor_with_par(rect.as_ref(), None, Par::Seq).unwrap();
        let qrw_seq = ColPivQrSolver::factor_with_par(wide.as_ref(), None, Par::Seq).unwrap();
        let chol_seq = CholeskySolver::factor_with_par(spd.as_ref(), Par::Seq).unwrap();
        let lu_seq = LuSolver::factor_with_par(sq.as_ref(), Par::Seq).unwrap();
        let g_seq = gram_xtx_with_par(rect.as_ref(), Par::Seq).unwrap();
        let gw_seq = gram_xtwx_with_par(rect.as_ref(), &weights, Par::Seq).unwrap();

        // Check Cholesky & LU exact inverses and solves against identity.
        let chol_inv = chol_seq.inverse().unwrap();
        let chol_prod = product(spd.as_ref(), chol_inv.as_ref());
        let eye8 = Mat::<f64>::identity(8, 8);
        assert!(frobenius_norm(diff(chol_prod.as_ref(), eye8.as_ref()).as_ref()).unwrap() < 1e-12);
        assert!(
            frobenius_norm(diff(chol_inv.as_ref(), chol_inv.as_ref().transpose()).as_ref())
                .unwrap()
                == 0.0
        );

        let lu_inv = lu_seq.inverse().unwrap();
        let lu_prod = product(sq.as_ref(), lu_inv.as_ref());
        let eye12 = Mat::<f64>::identity(12, 12);
        assert!(frobenius_norm(diff(lu_prod.as_ref(), eye12.as_ref()).as_ref()).unwrap() < 1e-12);

        let x_chol = chol_seq.solve(rhs_spd.as_ref()).unwrap();
        let res_chol = diff(
            product(spd.as_ref(), x_chol.as_mat()).as_ref(),
            rhs_spd.as_mat(),
        );
        assert!(frobenius_norm(res_chol.as_ref()).unwrap() < 1e-12);

        let x_lu = lu_seq.solve(rhs_sq.as_ref()).unwrap();
        let res_lu = diff(
            product(sq.as_ref(), x_lu.as_mat()).as_ref(),
            rhs_sq.as_mat(),
        );
        assert!(frobenius_norm(res_lu.as_ref()).unwrap() < 1e-12);

        // Underdetermined wide QR must fit exact RHS via basic pivoted solve.
        let x_wide = qrw_seq.solve_ls(rhs_wide.as_ref()).unwrap();
        let res_wide = diff(
            product(wide.as_ref(), x_wide.as_mat()).as_ref(),
            rhs_wide.as_mat(),
        );
        assert!(frobenius_norm(res_wide.as_ref()).unwrap() < 1e-12);

        for &par in &pars {
            let svd_p = SvdSolver::factor_thin_with_par(rect.as_ref(), par).unwrap();
            for (&a, &b) in svd_p
                .singular_values()
                .iter()
                .zip(svd_seq.singular_values().iter())
            {
                assert!((a - b).abs() < 1e-12);
            }

            let evd_p = SymEigSolver::factor_with_par(sym.as_ref(), par).unwrap();
            for (&a, &b) in evd_p.eigenvalues().iter().zip(evd_seq.eigenvalues().iter()) {
                assert!((a - b).abs() < 1e-12);
            }

            let qr_p = ColPivQrSolver::factor_with_par(rect.as_ref(), None, par).unwrap();
            let sol_p = qr_p.solve_ls(rhs_rect.as_ref()).unwrap();
            let sol_s = qr_seq.solve_ls(rhs_rect.as_ref()).unwrap();
            assert!(frobenius_norm(diff(sol_p.as_mat(), sol_s.as_mat()).as_ref()).unwrap() < 1e-12);

            let chol_p = CholeskySolver::factor_with_par(spd.as_ref(), par).unwrap();
            assert!((chol_p.log_det() - chol_seq.log_det()).abs() < 1e-12);
            assert!(
                frobenius_norm(
                    diff(chol_p.inverse().unwrap().as_ref(), chol_inv.as_ref()).as_ref()
                )
                .unwrap()
                    < 1e-12
            );

            let lu_p = LuSolver::factor_with_par(sq.as_ref(), par).unwrap();
            assert!((lu_p.det() - lu_seq.det()).abs() < 1e-10 * lu_seq.det().abs().max(1.0));
            assert!(
                frobenius_norm(diff(lu_p.inverse().unwrap().as_ref(), lu_inv.as_ref()).as_ref())
                    .unwrap()
                    < 1e-12
            );

            let g_p = gram_xtx_with_par(rect.as_ref(), par).unwrap();
            assert!(frobenius_norm(diff(g_p.as_ref(), g_seq.as_ref()).as_ref()).unwrap() < 1e-12);

            let gw_p = gram_xtwx_with_par(rect.as_ref(), &weights, par).unwrap();
            assert!(frobenius_norm(diff(gw_p.as_ref(), gw_seq.as_ref()).as_ref()).unwrap() < 1e-12);
        }

        // Default wrappers match explicit sequential results.
        assert!(
            frobenius_norm(
                diff(gram_xtx(rect.as_ref()).unwrap().as_ref(), g_seq.as_ref()).as_ref()
            )
            .unwrap()
                < 1e-12
        );
        assert!(
            frobenius_norm(
                diff(
                    gram_xtwx(rect.as_ref(), &weights).unwrap().as_ref(),
                    gw_seq.as_ref()
                )
                .as_ref()
            )
            .unwrap()
                < 1e-12
        );

        // Threshold heuristic selects Par::Seq for small/medium workloads (e.g. 2000x38, 100x100).
        assert!(matches!(auto_factor_par(2000, 38), Par::Seq));
        assert!(matches!(auto_factor_par(100, 100), Par::Seq));
        assert!(matches!(auto_gemm_par(38, 38, 2000), Par::Seq));

        // Re-exported global parallelism getter/setter roundtrip.
        let prev = get_global_parallelism();
        set_global_parallelism(Par::Threads(3));
        let expected = if cfg!(feature = "rayon") {
            Par::Threads(3)
        } else {
            Par::Seq
        };
        assert_eq!(auto_factor_par(1024, 1024), expected);
        assert_eq!(auto_gemm_par(1024, 1024, 32), expected);
        assert_eq!(auto_gemm_par(1024, 32, 1024), Par::Seq);
        set_global_parallelism(Par::Seq);
        assert!(matches!(get_global_parallelism(), Par::Seq));
        assert!(matches!(auto_factor_par(1024, 1024), Par::Seq));
        set_global_parallelism(prev);

        // Dimension-product heuristics must not overflow usize on extreme inputs.
        let _ = auto_factor_par(usize::MAX, usize::MAX);
        let _ = auto_gemm_par(1, usize::MAX, usize::MAX);

        // SvdSolver equilibration across extreme IEEE-754 scales (including subnormal 1e-310
        // and huge 1e200) must recover exact scaled singular values and rank without underflow/overflow.
        let base_a = Mat::from_fn(6, 2, |i, j| {
            if j == 0 {
                (i + 1) as f64
            } else {
                [1.0, -1.0, 2.0, -2.0, 1.0, -1.0][i]
            }
        });
        let svd_base = SvdSolver::factor_thin(base_a.as_ref()).unwrap();
        let s_base = svd_base.singular_values();
        for &scale in &[1e-200_f64, 1e-310, 1e200] {
            let a_sc = Mat::from_fn(6, 2, |i, j| base_a[(i, j)] * scale);
            let svd_sc = SvdSolver::factor_thin(a_sc.as_ref()).unwrap();
            assert_eq!(svd_sc.rank(None).unwrap(), 2, "scale={scale:e}");
            let s_sc = svd_sc.singular_values();
            for c in 0..2 {
                let expected = s_base[c] * scale;
                assert!(
                    s_sc[c].is_finite() && ((s_sc[c] - expected) / expected).abs() < 1e-13,
                    "scale={scale:e}, s[{c}]={:e} vs {:e}",
                    s_sc[c],
                    expected
                );
            }
            // Verify U * diag(s) * V^T reconstructs A accurately in equilibrated coordinates.
            let u = svd_sc.u();
            let v = svd_sc.v();
            let mut max_rel = 0.0_f64;
            for i in 0..6 {
                for j in 0..2 {
                    let rec = u[(i, 0)] * s_base[0] * v[(j, 0)] + u[(i, 1)] * s_base[1] * v[(j, 1)];
                    max_rel = max_rel.max((rec - base_a[(i, j)]).abs());
                }
            }
            assert!(max_rel < 1e-13, "scale={scale:e}, max_rel={max_rel:e}");
        }

        // True singular-value overflow (4 * 1e308 > f64::MAX) must fail explicitly.
        let overflow_a = Mat::from_fn(4, 4, |_, _| 1.0e308);
        assert!(matches!(
            SvdSolver::factor_thin(overflow_a.as_ref()),
            Err(so_core::SoError::NumericalInstability(_))
        ));
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn outer_rayon_par_iter_forces_inner_seq_and_matches_sequential() {
        use rayon::prelude::*;

        let make_mat = |seed: u64| {
            let mut s = seed.max(1);
            let mut next_u = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s as f64) / (u64::MAX as f64)) * 2.0 - 1.0
            };
            Mat::from_fn(120, 24, |_, _| next_u())
        };
        let mats: Vec<Mat<f64>> = (0..16).map(|k| make_mat(100 + k)).collect();
        let seq_s0: Vec<f64> = mats
            .iter()
            .map(|m| {
                SvdSolver::factor_thin_with_par(m.as_ref(), Par::Seq)
                    .unwrap()
                    .singular_values()[0]
            })
            .collect();
        let par_results: Vec<(f64, bool, bool)> = mats
            .par_iter()
            .map(|m| {
                let in_worker = rayon::current_thread_index().is_some();
                let large_forced_seq = matches!(auto_factor_par(1024, 1024), Par::Seq);
                let s0 = SvdSolver::factor_thin(m.as_ref())
                    .unwrap()
                    .singular_values()[0];
                (s0, in_worker, large_forced_seq)
            })
            .collect();

        for (idx, (&s_seq, &(s_par, in_worker, large_forced_seq))) in
            seq_s0.iter().zip(par_results.iter()).enumerate()
        {
            assert!(in_worker, "worker {idx} should detect outer rayon thread");
            assert!(
                large_forced_seq,
                "worker {idx} should force Par::Seq even for 1024x1024"
            );
            assert!(
                (s_seq - s_par).abs() < 1e-12,
                "mismatch at {idx}: {s_seq} vs {s_par}"
            );
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    #[ignore = "Release timing benchmark reproducing downstream SVD/EVD parallelism workloads"]
    #[allow(
        clippy::print_stdout,
        reason = "ignored release benchmark prints timing table for verification"
    )]
    fn bench_issue5_svd_and_evd_parallelism_workloads() {
        use rayon::prelude::*;
        use std::time::Instant;

        let synthetic_mat = |m: usize, n: usize, seed: u64| {
            let mut s = seed.max(1);
            let mut next_u = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s as f64) / (u64::MAX as f64)) * 2.0 - 1.0
            };
            Mat::from_fn(m, n, |_, _| next_u())
        };

        let x = synthetic_mat(2000, 38, 42);
        let mats: Vec<Mat<f64>> = (0..16).map(|k| synthetic_mat(2000, 38, 100 + k)).collect();
        let a = synthetic_mat(100, 100, 7);
        let sym = Mat::from_fn(100, 100, |i, j| a[(i, j)].midpoint(a[(j, i)]));

        // Warm up Rayon thread pool, allocator pages, and SVD/EVD instruction caches.
        let _ = mats.par_iter().map(|m| m[(0, 0)]).sum::<f64>();
        let _ = SvdSolver::factor_thin(x.as_ref()).unwrap();
        let _ = SymEigSolver::factor(sym.as_ref()).unwrap();

        fn median_of_5(mut f: impl FnMut() -> f64) -> (std::time::Duration, f64) {
            let mut times = Vec::with_capacity(5);
            let mut last = 0.0;
            for _ in 0..5 {
                let t = Instant::now();
                last = f();
                times.push(t.elapsed());
            }
            times.sort();
            (times[2], last)
        }

        // 1) Single thin SVD (2000 x 38): auto vs forced Par::Threads(4).
        let (dt_svd_auto, s0_auto) = median_of_5(|| {
            SvdSolver::factor_thin(x.as_ref())
                .unwrap()
                .singular_values()[0]
        });
        let (dt_svd_par, s0_par) = median_of_5(|| {
            SvdSolver::factor_thin_with_par(x.as_ref(), Par::Threads(4))
                .unwrap()
                .singular_values()[0]
        });
        assert!((s0_auto - s0_par).abs() < 1e-11);

        // 2) 16-way outer par_iter of thin SVD (2000 x 38): auto vs forced nested Par::Threads(4).
        let (dt_par_auto, sum_auto) = median_of_5(|| {
            mats.par_iter()
                .map(|m| {
                    SvdSolver::factor_thin(m.as_ref())
                        .unwrap()
                        .singular_values()[0]
                })
                .sum()
        });
        let (dt_par_nested, sum_nested) = median_of_5(|| {
            mats.par_iter()
                .map(|m| {
                    SvdSolver::factor_thin_with_par(m.as_ref(), Par::Threads(4))
                        .unwrap()
                        .singular_values()[0]
                })
                .sum()
        });
        assert!((sum_auto - sum_nested).abs() < 1e-10);

        // 3) Single symmetric EVD (100 x 100): auto vs forced Par::Threads(4).
        let (dt_eig_auto, lmax_auto) =
            median_of_5(|| SymEigSolver::factor(sym.as_ref()).unwrap().eigenvalues()[99]);
        let (dt_eig_par, lmax_par) = median_of_5(|| {
            SymEigSolver::factor_with_par(sym.as_ref(), Par::Threads(4))
                .unwrap()
                .eigenvalues()[99]
        });
        assert!((lmax_auto - lmax_par).abs() < 1e-11);

        println!(
            "SvdSolver(2000x38) single (median/5):   auto={:?}, forced_rayon={:?}",
            dt_svd_auto, dt_svd_par
        );
        println!(
            "SvdSolver(2000x38) 16x par (median/5):  auto={:?}, nested_rayon={:?}",
            dt_par_auto, dt_par_nested
        );
        println!(
            "SymEigSolver(100x100) single (med/5):   auto={:?}, forced_rayon={:?}",
            dt_eig_auto, dt_eig_par
        );
    }

    #[test]
    fn packed_cholesky_toeplitz_and_givens_qr_wrappers() -> SoResult<()> {
        // 1. Packed lower-triangular Cholesky and triangular solves.
        let n = 3;
        assert_eq!(packed_lower_len(n)?, 6);
        // SPD matrix [[4, 1, -0.5], [1, 3, 0.5], [-0.5, 0.5, 2.5]]
        let dense = mat_from_row_major(&[4.0, 1.0, -0.5, 1.0, 3.0, 0.5, -0.5, 0.5, 2.5], n, n)?;
        let mut packed = vec![4.0, 1.0, 3.0, -0.5, 0.5, 2.5];
        cholesky_packed_lower_in_place(n, &mut packed)?;
        let rhs = [1.0, -2.0, 3.5];
        let mut sol = rhs;
        trsv_packed_lower_in_place(n, &packed, &mut sol)?;
        trsv_packed_lower_t_in_place(n, &packed, &mut sol)?;
        let dense_sol = CholeskySolver::factor(dense.as_ref())?.solve(ColRef::from_slice(&rhs))?;
        for i in 0..n {
            assert!((sol[i] - dense_sol[i]).abs() < 1e-13);
        }
        let mut indef = vec![1.0, 2.0, 1.0];
        assert!(matches!(
            cholesky_packed_lower_in_place(2, &mut indef),
            Err(SoError::SingularMatrix(_))
        ));

        // 2. Symmetric positive-definite Toeplitz solver.
        let first_col = [1.0, 0.5, 0.25];
        let b = [0.5, 0.25, 0.125];
        let mut x_into = [0.0; 3];
        let mut ws = Workspace::new();
        solve_symmetric_toeplitz_into(&first_col, &b, &mut x_into, &mut ws)?;
        assert!(
            (x_into[0] - 0.5).abs() < 1e-14 && x_into[1].abs() < 1e-14 && x_into[2].abs() < 1e-14
        );
        let mut bad_out = [0.0; 2];
        assert!(matches!(
            solve_symmetric_toeplitz_into(&[1.0, 2.0], &[1.0, 1.0], &mut bad_out, &mut ws),
            Err(SoError::SingularMatrix(_))
        ));

        // 3. Givens QR row update, merge, and power-of-two column scaling.
        let rows = [
            [1.0, 2.0, 3.0],
            [1.0, -1.0, 0.5],
            [1.0, 0.5, -2.0],
            [1.0, 3.0, 1.5],
        ];
        let mut r1 = Mat::zeros(3, 3);
        let mut r2 = Mat::zeros(3, 3);
        let mut scratch = [0.0; 3];
        givens_qr_update_row_in_place(r1.as_mut(), &rows[0], &mut scratch)?;
        givens_qr_update_row_in_place(r1.as_mut(), &rows[1], &mut scratch)?;
        givens_qr_update_row_in_place(r2.as_mut(), &rows[2], &mut scratch)?;
        givens_qr_update_row_in_place(r2.as_mut(), &rows[3], &mut scratch)?;
        givens_qr_merge_in_place(r1.as_mut(), r2.as_ref(), &mut scratch)?;
        let full_x = mat_from_row_major(
            &[1.0, 2.0, 3.0, 1.0, -1.0, 0.5, 1.0, 0.5, -2.0, 1.0, 3.0, 1.5],
            4,
            3,
        )?;
        let g_merged = gram_xtx(r1.as_ref())?;
        let g_ref = gram_xtx(full_x.as_ref())?;
        assert!(frobenius_norm(diff(g_merged.as_ref(), g_ref.as_ref()).as_ref())? < 1e-12);
        let before_col1 = [r1[(0, 1)], r1[(1, 1)], r1[(2, 1)]];
        scale_upper_col_pow2_in_place(r1.as_mut(), 1, 2)?;
        assert_eq!(r1[(0, 1)], before_col1[0] * 4.0);
        assert_eq!(r1[(1, 1)], before_col1[1] * 4.0);
        Ok(())
    }

    #[test]
    fn gen_sym_eig_refined_solves_row_quad_form_and_symeig_helpers() -> SoResult<()> {
        // 1. GenSymEig eigenvalues and B-orthonormal eigenvectors (V^T B V = I, A V = B V Lambda).
        let a = mat_from_row_major(&[5.0, 1.0, 1.0, 3.0], 2, 2)?;
        let b = mat_from_row_major(&[2.0, 0.5, 0.5, 4.0], 2, 2)?;
        let geig = GenSymEig::factor(a.as_ref(), b.as_ref())?;
        assert_eq!(geig.dim(), 2);
        let v = geig.eigenvectors();
        let vtbv = product(product(v.transpose(), b.as_ref()).as_ref(), v);
        let eye2 = Mat::identity(2, 2);
        assert!(frobenius_norm(diff(vtbv.as_ref(), eye2.as_ref()).as_ref())? < 1e-13);
        let av = product(a.as_ref(), v);
        let bv = product(b.as_ref(), v);
        for j in 0..2 {
            let lam = geig.eigenvalues()[j];
            for i in 0..2 {
                assert!((av[(i, j)] - lam * bv[(i, j)]).abs() < 1e-13);
            }
        }

        // 2. CholeskySolver::solve_refined_into and row_quad_form_inv_into.
        let x = mat_from_row_major(
            &[
                1.0, 2.0, -1.0, 1.0, -1.0, 3.0, 1.0, 4.0, 2.0, 1.0, 0.5, -2.5,
            ],
            4,
            3,
        )?;
        let gram = gram_xtx(x.as_ref())?;
        let chol = CholeskySolver::factor(gram.as_ref())?;
        let mut ws = Workspace::new();
        let rhs = [2.0, -1.0, 3.0];
        let mut refined = Col::zeros(3);
        chol.solve_refined_into(
            gram.as_ref(),
            ColRef::from_slice(&rhs),
            refined.as_mut(),
            &mut ws,
        )?;
        let ax = crate::mat_vec_mul(gram.as_ref(), refined.as_slice())?;
        for i in 0..3 {
            assert!((ax[i] - rhs[i]).abs() < 1e-13);
        }

        let mut hat = [0.0; 4];
        chol.row_quad_form_inv_into(x.as_ref(), &mut hat, &mut ws)?;
        let qr_hat = ColPivQrSolver::factor(x.as_ref(), None)?.hat_diag()?;
        for i in 0..4 {
            assert!((hat[i] - qr_hat[i]).abs() < 1e-13);
        }

        // 3. EquilibratedCholesky::{factor_with_policy, solve,
        //    solve_lower_in_place, solve_upper_t_in_place, solve_refined_into}.
        let mixed = mat_from_row_major(&[2.0_f64.powi(-400), 0.0, 0.0, 2.0_f64.powi(400)], 2, 2)?;
        let eq =
            EquilibratedCholesky::factor_with_policy(mixed.as_ref(), CholeskyJitterPolicy::Strict)?;
        let rhs_mixed = [2.0_f64.powi(-200), 2.0_f64.powi(200)];
        let sol_eq = eq.solve(ColRef::from_slice(&rhs_mixed))?;
        assert!((sol_eq[0] - 2.0_f64.powi(200)).abs() / 2.0_f64.powi(200) < 1e-14);
        assert!((sol_eq[1] - 2.0_f64.powi(-200)).abs() / 2.0_f64.powi(-200) < 1e-14);

        let mut b_low = rhs_mixed;
        eq.solve_lower_in_place(&mut b_low)?;
        assert_eq!(b_low, [1.0, 1.0]);
        let mut b_up = rhs_mixed;
        eq.solve_upper_t_in_place(&mut b_up)?;
        assert_eq!(b_up, [1.0, 1.0]);
        // Dimension mismatch leaves buffer untouched; large n (> 64) exercises non-stack path.
        let mut bad_buf = [42.0];
        assert!(eq.solve_lower_in_place(&mut bad_buf).is_err());
        assert_eq!(bad_buf, [42.0]);
        let big = Mat::from_fn(70, 70, |i, j| if i == j { 4.0 } else { 0.0 });
        let eq_big =
            EquilibratedCholesky::factor_with_policy(big.as_ref(), CholeskyJitterPolicy::Strict)?;
        let mut big_b = vec![2.0; 70];
        eq_big.solve_lower_in_place(&mut big_b)?;
        assert!(big_b.iter().all(|&v| (v - 1.0).abs() < 1e-14));
        eq_big.solve_upper_t_in_place(&mut big_b)?;
        assert!(big_b.iter().all(|&v| (v - 0.5).abs() < 1e-14));
        let mut eq_ref = Col::zeros(2);
        eq.solve_refined_into(
            mixed.as_ref(),
            ColRef::from_slice(&rhs_mixed),
            eq_ref.as_mut(),
            &mut ws,
        )?;
        assert!((eq_ref[0] - sol_eq[0]).abs() <= 1e-14 * sol_eq[0].abs());
        assert!((eq_ref[1] - sol_eq[1]).abs() <= 1e-14 * sol_eq[1].abs());

        // Adaptive jitter recovers mildly singular matrix.
        let sing = mat_from_row_major(&[1.0, 1.0, 1.0, 1.0], 2, 2)?;
        let eq_jit = EquilibratedCholesky::factor_with_policy(
            sing.as_ref(),
            CholeskyJitterPolicy::default_adaptive(),
        )?;
        assert!(eq_jit.solve(ColRef::from_slice(&[2.0, 2.0])).is_ok());

        // Phase C #43 Finding #4 regression: poisoned strict upper triangle must be rejected.
        for bad_val in [f64::NAN, f64::INFINITY] {
            let mut poisoned = Mat::identity(2, 2);
            poisoned[(0, 1)] = bad_val;
            for policy in [
                CholeskyJitterPolicy::Strict,
                CholeskyJitterPolicy::default_adaptive(),
            ] {
                assert!(matches!(
                    EquilibratedCholesky::factor_with_policy(poisoned.as_ref(), policy),
                    Err(SoError::NonFiniteInput { index: 2, .. })
                ));
            }
        }

        // 4. ColPivQrSolver::factor_equilibrated & SymEigSolver helpers.
        let qr_eq = ColPivQrSolver::factor_equilibrated(mixed.as_ref())?;
        assert_eq!(qr_eq.rank(), 2);

        let mut indef = mat_from_row_major(&[1.0, 2.0, 2.0, 1.0], 2, 2)?;
        let eig_indef = SymEigSolver::factor(indef.as_ref())?;
        assert!((eig_indef.condition_number() - 3.0).abs() < 1e-13);
        let rel_psd = SymEigSolver::nearest_psd_with_rel_floor(indef.as_ref(), 0.0, 0.1)?;
        let eig_rel = SymEigSolver::factor(rel_psd.as_ref())?;
        assert!((eig_rel.eigenvalues()[0] - 0.3).abs() < 1e-13);
        assert!((eig_rel.eigenvalues()[1] - 3.0).abs() < 1e-13);
        SymEigSolver::nearest_psd_in_place(indef.as_mut(), 0.25, &mut ws)?;
        let eig_ip = SymEigSolver::factor(indef.as_ref())?;
        assert!((eig_ip.eigenvalues()[0] - 0.25).abs() < 1e-13);
        assert!((eig_ip.eigenvalues()[1] - 3.0).abs() < 1e-13);
        Ok(())
    }

    /// Exact 4x4 orthogonal Walsh–Hadamard matrix Q_4 (entries +/-0.5, 0-ULP Q_4^T Q_4 == I_4)
    /// generating A = Q_4 diag(eigs) Q_4^T with exact known spectrum across arbitrary scales.
    fn spectral_walsh_4(eigs: [f64; 4]) -> Mat<f64> {
        const Q: [[f64; 4]; 4] = [
            [0.5, 0.5, 0.5, 0.5],
            [0.5, -0.5, 0.5, -0.5],
            [0.5, 0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5, 0.5],
        ];
        Mat::from_fn(4, 4, |i, j| {
            (0..4).map(|k| Q[i][k] * eigs[k] * Q[j][k]).sum()
        })
    }

    #[test]
    fn cholesky_with_jitter_spd_psd_near_singular_scales_and_errors() -> SoResult<()> {
        // 1. Strict SPD succeeds with zero jitter on both ColMajor and RowMajor layouts.
        let spd = spectral_walsh_4([0.5, 1.5, 3.0, 6.0]);
        let spd_inv_ref = spectral_walsh_4([2.0, 1.0 / 1.5, 1.0 / 3.0, 1.0 / 6.0]);
        let spd_rm_data = crate::mat_to_row_major(spd.as_ref());
        let spd_rm = crate::mat_ref_row_major(&spd_rm_data, 4, 4)?;
        for view in [spd.as_ref(), spd_rm] {
            let chol = cholesky_with_jitter(view, 0.0)?;
            let l = chol.lower_factor();
            let recon = product(l, l.transpose());
            assert!(frobenius_norm(diff(recon.as_ref(), spd.as_ref()).as_ref())? < 1e-13);
            let inv = chol.inverse()?;
            assert!(frobenius_norm(diff(inv.as_ref(), spd_inv_ref.as_ref()).as_ref())? < 1e-13);
        }

        // 2. Rank-deficient PSD fails strict Cholesky, succeeds via minimal 1e-12 relative jitter.
        let psd = spectral_walsh_4([0.0, 0.0, 2.0, 6.0]);
        assert!(matches!(
            CholeskySolver::factor(psd.as_ref()),
            Err(SoError::SingularMatrix(_))
        ));
        let max_diag_psd = (0..4).map(|i| psd[(i, i)].abs()).fold(0.0_f64, f64::max);
        let chol_psd = cholesky_with_jitter(psd.as_ref(), 0.0)?;
        let l_psd = chol_psd.lower_factor();
        let recon_psd = product(l_psd, l_psd.transpose());
        let expected_psd = Mat::from_fn(4, 4, |i, j| {
            psd[(i, j)] + if i == j { 1e-12 * max_diag_psd } else { 0.0 }
        });
        assert!(frobenius_norm(diff(recon_psd.as_ref(), expected_psd.as_ref()).as_ref())? < 1e-12);
        let rhs = Col::from_fn(4, |i| (i as f64) + 1.0);
        let sol = chol_psd.solve(rhs.as_ref())?;
        let ax = product(expected_psd.as_ref(), sol.as_mat());
        let backward_err = frobenius_norm(diff(ax.as_ref(), rhs.as_mat()).as_ref())?
            / (frobenius_norm(expected_psd.as_ref())? * frobenius_norm(sol.as_mat())?);
        assert!(backward_err < 1e-13, "backward_err={backward_err:e}");

        // 3. Near-singular with tiny negative eigenvalue (-5e-9): requires 1e-8 jitter tier.
        let near_sing = spectral_walsh_4([-5e-9, 1.0, 2.0, 5.0]);
        let max_diag_ns = (0..4)
            .map(|i| near_sing[(i, i)].abs())
            .fold(0.0_f64, f64::max);
        let chol_ns = cholesky_with_jitter(near_sing.as_ref(), 0.0)?;
        let l_ns = chol_ns.lower_factor();
        let recon_ns = product(l_ns, l_ns.transpose());
        let expected_ns = Mat::from_fn(4, 4, |i, j| {
            near_sing[(i, j)] + if i == j { 1e-8 * max_diag_ns } else { 0.0 }
        });
        assert!(frobenius_norm(diff(recon_ns.as_ref(), expected_ns.as_ref()).as_ref())? < 1e-12);

        // 4. Zero matrix respects scale_floor; strongly indefinite matrix still fails cleanly.
        let zeros = Mat::<f64>::zeros(3, 3);
        assert!(matches!(
            cholesky_with_jitter(zeros.as_ref(), 0.0),
            Err(SoError::SingularMatrix(_))
        ));
        let chol_z = cholesky_with_jitter(zeros.as_ref(), 1.0)?;
        let l_z = chol_z.lower_factor();
        for i in 0..3 {
            assert!((l_z[(i, i)] - 1e-6).abs() < 1e-18);
        }
        let strong_indef = spectral_walsh_4([-1.0, 1.0, 2.0, 3.0]);
        assert!(matches!(
            cholesky_with_jitter(strong_indef.as_ref(), 1.0),
            Err(SoError::SingularMatrix(_))
        ));

        // 5. Extreme scales (1e-120 and 1e120) for both SPD and rank-deficient PSD.
        for &scale in &[1e-120_f64, 1e120] {
            let spd_s = spectral_walsh_4([0.5 * scale, 1.5 * scale, 3.0 * scale, 6.0 * scale]);
            let chol_s = cholesky_with_jitter(spd_s.as_ref(), 0.0)?;
            let l_s = chol_s.lower_factor();
            let rec_s = product(l_s, l_s.transpose());
            let rel = frobenius_norm(diff(rec_s.as_ref(), spd_s.as_ref()).as_ref())?
                / frobenius_norm(spd_s.as_ref())?;
            assert!(rel < 1e-13, "SPD scale={scale:e}, rel={rel:e}");

            let psd_s = spectral_walsh_4([0.0, 0.0, 2.0 * scale, 6.0 * scale]);
            let chol_ps = cholesky_with_jitter(psd_s.as_ref(), 0.0)?;
            let l_ps = chol_ps.lower_factor();
            let rec_ps = product(l_ps, l_ps.transpose());
            let rel_ps = frobenius_norm(diff(rec_ps.as_ref(), psd_s.as_ref()).as_ref())?
                / frobenius_norm(psd_s.as_ref())?;
            assert!(rel_ps < 1e-10, "PSD scale={scale:e}, rel={rel_ps:e}");
        }

        // 6. Error rejection: invalid scale_floor, NaN/Inf matrix entries, and non-square shape.
        for bad_floor in [-1e-6, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                cholesky_with_jitter(spd.as_ref(), bad_floor),
                Err(SoError::InvalidInput(_))
            ));
        }
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut poisoned = spd.clone();
            poisoned[(0, 2)] = bad_val;
            assert!(matches!(
                cholesky_with_jitter(poisoned.as_ref(), 0.0),
                Err(SoError::NonFiniteInput { .. })
            ));
        }
        let rect = Mat::<f64>::zeros(2, 3);
        assert!(matches!(
            cholesky_with_jitter(rect.as_ref(), 0.0),
            Err(SoError::DimensionMismatch { .. })
        ));
        Ok(())
    }

    #[test]
    fn symmetric_inverse_or_pinv_spd_indefinite_singular_scales_and_errors() -> SoResult<()> {
        let eye4 = Mat::<f64>::identity(4, 4);

        // 1. Strict SPD (Cholesky fast path) across ColMajor and RowMajor layouts.
        let spd = spectral_walsh_4([0.5, 1.0, 2.0, 8.0]);
        let spd_exact = spectral_walsh_4([2.0, 1.0, 0.5, 0.125]);
        let spd_rm_buf = crate::mat_to_row_major(spd.as_ref());
        let spd_rm = crate::mat_ref_row_major(&spd_rm_buf, 4, 4)?;
        for view in [spd.as_ref(), spd_rm] {
            let inv = symmetric_inverse_or_pinv(view)?;
            assert!(frobenius_norm(diff(inv.as_ref(), spd_exact.as_ref()).as_ref())? < 1e-13);
            let prod = product(spd.as_ref(), inv.as_ref());
            assert!(frobenius_norm(diff(prod.as_ref(), eye4.as_ref()).as_ref())? < 1e-13);
            assert_eq!(crate::max_asymmetry(inv.as_ref())?, 0.0);
        }

        // 2. Nonsingular indefinite symmetric matrix (LU fallback path).
        let indef = spectral_walsh_4([-4.0, -0.5, 2.0, 8.0]);
        let indef_exact = spectral_walsh_4([-0.25, -2.0, 0.5, 0.125]);
        let indef_inv = symmetric_inverse_or_pinv(indef.as_ref())?;
        assert!(frobenius_norm(diff(indef_inv.as_ref(), indef_exact.as_ref()).as_ref())? < 1e-13);
        assert!(
            frobenius_norm(
                diff(
                    product(indef.as_ref(), indef_inv.as_ref()).as_ref(),
                    eye4.as_ref()
                )
                .as_ref()
            )? < 1e-13
        );
        assert_eq!(crate::max_asymmetry(indef_inv.as_ref())?, 0.0);

        // 3. Rank-deficient PSD and rank-deficient indefinite (SVD pinv path):
        //    verify exact spectral pinv and all four Moore–Penrose axioms.
        for (eigs, pinv_eigs) in [
            ([0.0, 0.0, 2.0, 8.0], [0.0, 0.0, 0.5, 0.125]),
            ([-4.0, 0.0, 2.0, 0.0], [-0.25, 0.0, 0.5, 0.0]),
        ] {
            let a = spectral_walsh_4(eigs);
            let expected = spectral_walsh_4(pinv_eigs);
            let pinv = symmetric_inverse_or_pinv(a.as_ref())?;
            assert!(frobenius_norm(diff(pinv.as_ref(), expected.as_ref()).as_ref())? < 1e-13);
            assert_eq!(crate::max_asymmetry(pinv.as_ref())?, 0.0);

            let a_pinv = product(a.as_ref(), pinv.as_ref());
            let pinv_a = product(pinv.as_ref(), a.as_ref());
            let a_pinv_a = product(a_pinv.as_ref(), a.as_ref());
            let pinv_a_pinv = product(pinv_a.as_ref(), pinv.as_ref());
            assert!(frobenius_norm(diff(a_pinv_a.as_ref(), a.as_ref()).as_ref())? < 1e-12);
            assert!(frobenius_norm(diff(pinv_a_pinv.as_ref(), pinv.as_ref()).as_ref())? < 1e-12);
            assert!(
                frobenius_norm(diff(a_pinv.as_ref(), a_pinv.as_ref().transpose()).as_ref())?
                    < 1e-13
            );
            assert!(
                frobenius_norm(diff(pinv_a.as_ref(), pinv_a.as_ref().transpose()).as_ref())?
                    < 1e-13
            );
        }

        // 4. Zero matrix returns exact zero matrix.
        let z_pinv = symmetric_inverse_or_pinv(Mat::<f64>::zeros(3, 3).as_ref())?;
        assert_eq!(frobenius_norm(z_pinv.as_ref())?, 0.0);

        // 5. Extreme scales (1e-120 and 1e120) for both SPD and rank-deficient PSD.
        for &scale in &[1e-120_f64, 1e120] {
            let inv_scale = 1.0 / scale;
            let spd_s = spectral_walsh_4([0.5 * scale, 1.0 * scale, 2.0 * scale, 8.0 * scale]);
            let exp_s = spectral_walsh_4([
                2.0 * inv_scale,
                1.0 * inv_scale,
                0.5 * inv_scale,
                0.125 * inv_scale,
            ]);
            let got_s = symmetric_inverse_or_pinv(spd_s.as_ref())?;
            let rel_s = frobenius_norm(diff(got_s.as_ref(), exp_s.as_ref()).as_ref())?
                / frobenius_norm(exp_s.as_ref())?;
            assert!(rel_s < 1e-12, "SPD scale={scale:e}, rel={rel_s:e}");
            assert!(
                frobenius_norm(
                    diff(
                        product(spd_s.as_ref(), got_s.as_ref()).as_ref(),
                        eye4.as_ref()
                    )
                    .as_ref()
                )? < 1e-12
            );

            let psd_s = spectral_walsh_4([0.0, 0.0, 2.0 * scale, 8.0 * scale]);
            let exp_ps = spectral_walsh_4([0.0, 0.0, 0.5 * inv_scale, 0.125 * inv_scale]);
            let got_ps = symmetric_inverse_or_pinv(psd_s.as_ref())?;
            let rel_ps = frobenius_norm(diff(got_ps.as_ref(), exp_ps.as_ref()).as_ref())?
                / frobenius_norm(exp_ps.as_ref())?;
            assert!(rel_ps < 1e-12, "PSD scale={scale:e}, rel={rel_ps:e}");
            let a_pa = product(
                product(psd_s.as_ref(), got_ps.as_ref()).as_ref(),
                psd_s.as_ref(),
            );
            let rel_id = frobenius_norm(diff(a_pa.as_ref(), psd_s.as_ref()).as_ref())?
                / frobenius_norm(psd_s.as_ref())?;
            assert!(rel_id < 1e-12, "PSD A A+ A scale={scale:e}, rel={rel_id:e}");
        }

        // 6. Error rejection: NaN / Inf entries and non-square shape.
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad = spd.clone();
            bad[(1, 3)] = bad_val;
            assert!(matches!(
                symmetric_inverse_or_pinv(bad.as_ref()),
                Err(SoError::NonFiniteInput { .. })
            ));
        }
        assert!(matches!(
            symmetric_inverse_or_pinv(Mat::<f64>::zeros(2, 3).as_ref()),
            Err(SoError::DimensionMismatch { .. })
        ));
        Ok(())
    }

    #[test]
    fn sym_eig_inv_sqrt_psd_and_psd_pinv_with_rank_identities_scales_and_errors() -> SoResult<()> {
        let eye4 = Mat::<f64>::identity(4, 4);

        // 1. Strict SPD across ColMajor and RowMajor layouts:
        //    A^{-1/2} A A^{-1/2} = I, (A^{-1/2})^2 = A^{-1}, A A^+ A = A, rank == 4.
        let spd = spectral_walsh_4([0.25, 1.0, 4.0, 16.0]);
        let inv_sqrt_exact = spectral_walsh_4([2.0, 1.0, 0.5, 0.25]);
        let pinv_exact = spectral_walsh_4([4.0, 1.0, 0.25, 0.0625]);
        let chol_inv = CholeskySolver::factor(spd.as_ref())?.inverse()?;
        let spd_rm_buf = crate::mat_to_row_major(spd.as_ref());
        let spd_rm = crate::mat_ref_row_major(&spd_rm_buf, 4, 4)?;

        for view in [spd.as_ref(), spd_rm] {
            let eig = SymEigSolver::factor(view)?;
            let inv_sqrt = eig.inv_sqrt_psd(1e-12)?;
            assert!(
                frobenius_norm(diff(inv_sqrt.as_ref(), inv_sqrt_exact.as_ref()).as_ref())? < 1e-13
            );
            assert_eq!(crate::max_asymmetry(inv_sqrt.as_ref())?, 0.0);

            let whitened = product(
                product(inv_sqrt.as_ref(), spd.as_ref()).as_ref(),
                inv_sqrt.as_ref(),
            );
            assert!(frobenius_norm(diff(whitened.as_ref(), eye4.as_ref()).as_ref())? < 1e-13);

            let sq = product(inv_sqrt.as_ref(), inv_sqrt.as_ref());
            assert!(frobenius_norm(diff(sq.as_ref(), chol_inv.as_ref()).as_ref())? < 1e-13);

            let root = eig.sqrt_psd()?;
            let root_inv = product(inv_sqrt.as_ref(), root.as_ref());
            assert!(frobenius_norm(diff(root_inv.as_ref(), eye4.as_ref()).as_ref())? < 1e-13);

            let (pinv, rank) = eig.psd_pinv_with_rank(1e-12)?;
            assert_eq!(rank, 4);
            assert!(frobenius_norm(diff(pinv.as_ref(), pinv_exact.as_ref()).as_ref())? < 1e-13);
            assert!(frobenius_norm(diff(pinv.as_ref(), chol_inv.as_ref()).as_ref())? < 1e-13);
            assert_eq!(crate::max_asymmetry(pinv.as_ref())?, 0.0);
            let a_pinv_a = product(product(spd.as_ref(), pinv.as_ref()).as_ref(), spd.as_ref());
            assert!(frobenius_norm(diff(a_pinv_a.as_ref(), spd.as_ref()).as_ref())? < 1e-12);
        }

        // 2. Rank-deficient PSD (exact zeros and sub-threshold eigenvalue 1e-13 <= 1e-10 * 16).
        let psd_exact_zero = spectral_walsh_4([0.0, 0.0, 4.0, 16.0]);
        let psd_tiny = spectral_walsh_4([0.0, 1e-13, 4.0, 16.0]);
        let exp_isqrt_r2 = spectral_walsh_4([0.0, 0.0, 0.5, 0.25]);
        let exp_pinv_r2 = spectral_walsh_4([0.0, 0.0, 0.25, 0.0625]);
        for mat in [&psd_exact_zero, &psd_tiny] {
            let eig = SymEigSolver::factor(mat.as_ref())?;
            let inv_sqrt = eig.inv_sqrt_psd(1e-10)?;
            let (pinv, rank) = eig.psd_pinv_with_rank(1e-10)?;
            assert_eq!(rank, 2);
            assert!(
                frobenius_norm(diff(inv_sqrt.as_ref(), exp_isqrt_r2.as_ref()).as_ref())? < 1e-13
            );
            assert!(frobenius_norm(diff(pinv.as_ref(), exp_pinv_r2.as_ref()).as_ref())? < 1e-13);
            assert_eq!(crate::max_asymmetry(inv_sqrt.as_ref())?, 0.0);
            assert_eq!(crate::max_asymmetry(pinv.as_ref())?, 0.0);

            // (A^{+1/2})^2 == A^+ and P = A^{+1/2} A A^{+1/2} is orthogonal projector of rank 2.
            let isqrt_sq = product(inv_sqrt.as_ref(), inv_sqrt.as_ref());
            assert!(frobenius_norm(diff(isqrt_sq.as_ref(), pinv.as_ref()).as_ref())? < 1e-13);
            let proj = product(
                product(inv_sqrt.as_ref(), mat.as_ref()).as_ref(),
                inv_sqrt.as_ref(),
            );
            let proj2 = product(proj.as_ref(), proj.as_ref());
            assert!(frobenius_norm(diff(proj2.as_ref(), proj.as_ref()).as_ref())? < 1e-13);
            assert!((crate::trace(proj.as_ref())? - 2.0).abs() < 1e-13);

            let pinv_a_pinv = product(product(pinv.as_ref(), mat.as_ref()).as_ref(), pinv.as_ref());
            assert!(frobenius_norm(diff(pinv_a_pinv.as_ref(), pinv.as_ref()).as_ref())? < 1e-13);
        }
        let eig_zero_psd = SymEigSolver::factor(psd_exact_zero.as_ref())?;
        let (pinv_zero_psd, _) = eig_zero_psd.psd_pinv_with_rank(1e-10)?;
        let a_pinv_a_psd = product(
            product(psd_exact_zero.as_ref(), pinv_zero_psd.as_ref()).as_ref(),
            psd_exact_zero.as_ref(),
        );
        assert!(
            frobenius_norm(diff(a_pinv_a_psd.as_ref(), psd_exact_zero.as_ref()).as_ref())? < 1e-12
        );

        // 3. Indefinite matrix drops negative eigenvalues cleanly.
        let indef = spectral_walsh_4([-9.0, 0.0, 4.0, 16.0]);
        let eig_indef = SymEigSolver::factor(indef.as_ref())?;
        let isqrt_indef = eig_indef.inv_sqrt_psd(1e-12)?;
        let (pinv_indef, rank_indef) = eig_indef.psd_pinv_with_rank(1e-12)?;
        assert_eq!(rank_indef, 2);
        assert!(
            frobenius_norm(diff(isqrt_indef.as_ref(), exp_isqrt_r2.as_ref()).as_ref())? < 1e-13
        );
        assert!(frobenius_norm(diff(pinv_indef.as_ref(), exp_pinv_r2.as_ref()).as_ref())? < 1e-13);

        // 4. Negative-definite, diagonal nonpositive, and zero matrices return zero matrix and rank 0.
        //    (Note: linearspan's relative cutoff uses `max(lambda_max, 0)`, so a dense rotated
        //    matrix whose exact 0 eigenvalue perturbs to `+O(eps)` is tested via strictly negative
        //    rotated spectrum plus exact-diagonal nonpositive spectrum.)
        let neg_def = spectral_walsh_4([-4.0, -2.0, -1.0, -0.5]);
        let diag_nonpos = Mat::from_fn(4, 4, |i, j| {
            if i == j {
                [-4.0, -2.0, -1.0, 0.0][i]
            } else {
                0.0
            }
        });
        for m in [neg_def, diag_nonpos, Mat::<f64>::zeros(4, 4)] {
            let eig = SymEigSolver::factor(m.as_ref())?;
            let isqrt = eig.inv_sqrt_psd(1e-12)?;
            let (pinv, rank) = eig.psd_pinv_with_rank(1e-12)?;
            assert_eq!(rank, 0);
            assert_eq!(frobenius_norm(isqrt.as_ref())?, 0.0);
            assert_eq!(frobenius_norm(pinv.as_ref())?, 0.0);
        }

        // 5. Extreme scales (1e-120 and 1e120) preserve exact rank and algebraic identities.
        for &scale in &[1e-120_f64, 1e120] {
            let inv_s = 1.0 / scale;
            let inv_sqrt_s = inv_s.sqrt();

            let spd_s = spectral_walsh_4([0.25 * scale, scale, 4.0 * scale, 16.0 * scale]);
            let eig_s = SymEigSolver::factor(spd_s.as_ref())?;
            let isqrt_s = eig_s.inv_sqrt_psd(1e-12)?;
            let exp_is_s = spectral_walsh_4([
                2.0 * inv_sqrt_s,
                inv_sqrt_s,
                0.5 * inv_sqrt_s,
                0.25 * inv_sqrt_s,
            ]);
            let rel_is = frobenius_norm(diff(isqrt_s.as_ref(), exp_is_s.as_ref()).as_ref())?
                / frobenius_norm(exp_is_s.as_ref())?;
            assert!(
                rel_is < 1e-12,
                "inv_sqrt_psd scale={scale:e}, rel={rel_is:e}"
            );
            let white_s = product(
                product(isqrt_s.as_ref(), spd_s.as_ref()).as_ref(),
                isqrt_s.as_ref(),
            );
            assert!(frobenius_norm(diff(white_s.as_ref(), eye4.as_ref()).as_ref())? < 1e-12);

            let (pinv_s, rank_s) = eig_s.psd_pinv_with_rank(1e-12)?;
            assert_eq!(rank_s, 4);
            let exp_p_s = spectral_walsh_4([4.0 * inv_s, inv_s, 0.25 * inv_s, 0.0625 * inv_s]);
            let rel_p = frobenius_norm(diff(pinv_s.as_ref(), exp_p_s.as_ref()).as_ref())?
                / frobenius_norm(exp_p_s.as_ref())?;
            assert!(
                rel_p < 1e-12,
                "psd_pinv_with_rank scale={scale:e}, rel={rel_p:e}"
            );

            let psd_s = spectral_walsh_4([0.0, 0.0, 4.0 * scale, 16.0 * scale]);
            let eig_ps = SymEigSolver::factor(psd_s.as_ref())?;
            let (pinv_ps, rank_ps) = eig_ps.psd_pinv_with_rank(1e-12)?;
            assert_eq!(rank_ps, 2);
            let a_pa = product(
                product(psd_s.as_ref(), pinv_ps.as_ref()).as_ref(),
                psd_s.as_ref(),
            );
            let rel_id = frobenius_norm(diff(a_pa.as_ref(), psd_s.as_ref()).as_ref())?
                / frobenius_norm(psd_s.as_ref())?;
            assert!(rel_id < 1e-12, "PSD A A+ A scale={scale:e}, rel={rel_id:e}");
            let pa_p = product(
                product(pinv_ps.as_ref(), psd_s.as_ref()).as_ref(),
                pinv_ps.as_ref(),
            );
            let rel_id2 = frobenius_norm(diff(pa_p.as_ref(), pinv_ps.as_ref()).as_ref())?
                / frobenius_norm(pinv_ps.as_ref())?;
            assert!(
                rel_id2 < 1e-12,
                "PSD A+ A A+ scale={scale:e}, rel={rel_id2:e}"
            );
        }

        // 6. Error rejection: invalid rel_tol and NaN/Inf input matrices.
        let eig_spd = SymEigSolver::factor(spd.as_ref())?;
        assert!(matches!(
            eig_spd.inv_sqrt_psd(-1e-6),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            eig_spd.psd_pinv_with_rank(-1e-6),
            Err(SoError::InvalidInput(_))
        ));
        for bad_tol in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                eig_spd.inv_sqrt_psd(bad_tol),
                Err(SoError::NonFiniteInput { .. })
            ));
            assert!(matches!(
                eig_spd.psd_pinv_with_rank(bad_tol),
                Err(SoError::NonFiniteInput { .. })
            ));
        }
        for bad_val in [f64::NAN, f64::INFINITY] {
            let mut bad = spd.clone();
            bad[(2, 0)] = bad_val;
            assert!(matches!(
                SymEigSolver::factor(bad.as_ref()),
                Err(SoError::NonFiniteInput { .. })
            ));
        }
        Ok(())
    }

    #[test]
    fn sym_eig_factor_auto_par_resolution_matches_seq_across_layouts() -> SoResult<()> {
        let n = 64usize;
        let sym = Mat::from_fn(n, n, |i, j| {
            let a = (i.min(j) + 1) as f64;
            let b = (i.max(j) + 1) as f64;
            let diag = if i == j { 4.0 } else { 0.0 };
            diag + (0.17 * a + 0.31 * b).sin() / (1.0 + (b - a))
        });
        let rm_buf = crate::mat_to_row_major(sym.as_ref());
        let rm = crate::mat_ref_row_major(&rm_buf, n, n)?;

        let seq = SymEigSolver::factor_with_par(sym.as_ref(), Par::Seq)?;
        for view in [sym.as_ref(), rm] {
            let auto_fit = SymEigSolver::factor(view)?;
            for (k, (&got, &expected)) in auto_fit
                .eigenvalues()
                .iter()
                .zip(seq.eigenvalues().iter())
                .enumerate()
            {
                assert!(
                    (got - expected).abs() < 1e-11,
                    "eigenvalue {k}: {got} vs {expected}"
                );
            }
            let u = auto_fit.eigenvectors();
            let u_lam = Mat::from_fn(n, n, |i, j| u[(i, j)] * auto_fit.eigenvalues()[j]);
            let recon = product(u_lam.as_ref(), u.transpose());
            assert!(frobenius_norm(diff(recon.as_ref(), sym.as_ref()).as_ref())? < 1e-11);
        }
        Ok(())
    }

    #[test]
    fn low_rank_woodbury_matches_dense_cholesky_across_layouts_k0_and_errors() -> SoResult<()> {
        let n = 6usize;
        let k = 2usize;
        let b_row = [
            0.5, -1.2, 0.8, 0.3, -0.4, 1.1, -0.7, 0.4, 1.5, -0.9, 0.6, -0.2,
        ];
        let b_cm = mat_from_row_major(&b_row, k, n)?;
        let b_rm = crate::mat_ref_row_major(&b_row, k, n)?;
        let diag = [1.5, 2.0, 0.75, 4.0, 1.25, 3.5];
        let alpha = 1.75;
        let rhs = [1.0, -2.0, 0.5, 3.0, -1.5, 2.25];

        // Dense reference H = diag(d) + alpha * B^T * B.
        let btb = gram_xtx(b_cm.as_ref())?;
        let mut h_dense = Mat::from_fn(n, n, |i, j| alpha * btb[(i, j)]);
        for (i, &di) in diag.iter().enumerate() {
            h_dense[(i, i)] += di;
        }
        let chol = CholeskySolver::factor(h_dense.as_ref())?;
        let x_ref = chol.solve(crate::col_ref_from_slice(&rhs))?;

        for view in [b_cm.as_ref(), b_rm] {
            let factor = LowRankWoodbury::factor_low_rank_plus_diag(alpha, view, &diag)?;
            assert_eq!(factor.dim(), n);
            assert_eq!(factor.rank_dim(), k);
            assert!((factor.log_det() - chol.log_det()).abs() <= 1e-12);

            let x = factor.solve(&rhs)?;
            let mut x_ip = rhs;
            let mut ws =
                Workspace::with_capacity_bytes(factor.workspace_bytes()).map_err(map_error)?;
            factor.solve_in_place(&mut x_ip, &mut ws)?;
            for i in 0..n {
                assert!((x[i] - x_ref[i]).abs() <= 1e-12);
                assert_eq!(x[i].to_bits(), x_ip[i].to_bits());
            }
        }

        // High-contrast diagonal triggers stabilized QR fallback and stays accurate.
        let diag_hc = [1e-4, 1.0, 1e4, 1e-3, 1e3, 2.0];
        let mut h_hc = Mat::from_fn(n, n, |i, j| alpha * btb[(i, j)]);
        for (i, &di) in diag_hc.iter().enumerate() {
            h_hc[(i, i)] += di;
        }
        let chol_hc = CholeskySolver::factor(h_hc.as_ref())?;
        let x_hc_ref = chol_hc.solve(crate::col_ref_from_slice(&rhs))?;
        let factor_hc = LowRankWoodbury::factor_low_rank_plus_diag(alpha, b_rm, &diag_hc)?;
        let x_hc = factor_hc.solve(&rhs)?;
        assert!((factor_hc.log_det() - chol_hc.log_det()).abs() <= 1e-11);
        for i in 0..n {
            assert!((x_hc[i] - x_hc_ref[i]).abs() <= 1e-10 * x_hc_ref[i].abs().max(1.0));
        }

        // K = 0 (empty 0 x N factor) reduces to exact diagonal solve.
        let b_k0 = crate::mat_ref_col_major(&[], 0, n)?;
        let f_k0 = LowRankWoodbury::factor_low_rank_plus_diag(alpha, b_k0, &diag)?;
        assert_eq!(f_k0.dim(), n);
        assert_eq!(f_k0.rank_dim(), 0);
        assert_eq!(f_k0.workspace_bytes(), 0);
        let expected_ld: f64 = diag.iter().map(|d| d.ln()).sum();
        assert!((f_k0.log_det() - expected_ld).abs() <= 1e-14);
        let x_k0 = f_k0.solve(&rhs)?;
        for i in 0..n {
            assert!((x_k0[i] - rhs[i] / diag[i]).abs() <= 1e-15);
        }

        // Negative & non-finite error guards.
        assert!(matches!(
            LowRankWoodbury::factor_low_rank_plus_diag(-0.1, b_cm.as_ref(), &diag),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            LowRankWoodbury::factor_low_rank_plus_diag(f64::NAN, b_cm.as_ref(), &diag),
            Err(SoError::NonFiniteInput { .. })
        ));
        let mut diag_zero = diag;
        diag_zero[2] = 0.0;
        assert!(matches!(
            LowRankWoodbury::factor_low_rank_plus_diag(alpha, b_cm.as_ref(), &diag_zero),
            Err(SoError::SingularMatrix(_))
        ));
        let mut diag_nan = diag;
        diag_nan[1] = f64::INFINITY;
        assert!(matches!(
            LowRankWoodbury::factor_low_rank_plus_diag(alpha, b_cm.as_ref(), &diag_nan),
            Err(SoError::NonFiniteInput { .. })
        ));
        let mut b_nan = b_cm.clone();
        b_nan[(1, 4)] = f64::NAN;
        assert!(matches!(
            LowRankWoodbury::factor_low_rank_plus_diag(alpha, b_nan.as_ref(), &diag),
            Err(SoError::NonFiniteInput { .. })
        ));
        let f_ok = LowRankWoodbury::factor_low_rank_plus_diag(alpha, b_cm.as_ref(), &diag)?;
        let mut bad_rhs = rhs;
        bad_rhs[3] = f64::NAN;
        assert!(matches!(
            f_ok.solve(&bad_rhs),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            f_ok.solve(&[1.0, 2.0]),
            Err(SoError::DimensionMismatch { .. })
        ));
        Ok(())
    }

    #[test]
    fn sym_eig_participation_ratio_and_nearest_psd_rel_floor_in_place() -> SoResult<()> {
        // 1. Participation ratio: identity -> n, rank-1 -> 1.0, mixed -> (sum lam+)^2 / sum lam+^2,
        //    all non-positive -> 0.0, exact dyadic scale invariance across 2^±500.
        let eye4 = Mat::from_fn(4, 4, |i, j| if i == j { 1.0 } else { 0.0 });
        assert!((SymEigSolver::factor(eye4.as_ref())?.participation_ratio() - 4.0).abs() <= 1e-14);

        let rank1 = mat_from_row_major(&[1.0, 2.0, 2.0, 4.0], 2, 2)?;
        assert!((SymEigSolver::factor(rank1.as_ref())?.participation_ratio() - 1.0).abs() <= 1e-14);

        let mixed = Mat::from_fn(5, 5, |i, j| {
            if i == j {
                [4.0, 2.0, 1.0, 0.0, -3.0][i]
            } else {
                0.0
            }
        });
        // Positive eigenvalues: 4, 2, 1 => (7^2) / (16 + 4 + 1) = 49 / 21 = 7/3.
        let pr_base = SymEigSolver::factor(mixed.as_ref())?.participation_ratio();
        assert!((pr_base - 49.0 / 21.0).abs() <= 1e-14);
        for &exp in &[-500_i32, 500_i32] {
            let scaled = Mat::from_fn(5, 5, |i, j| crate::scale_by_pow2_exp(mixed[(i, j)], exp));
            let pr_s = SymEigSolver::factor(scaled.as_ref())?.participation_ratio();
            assert_eq!(pr_s.to_bits(), pr_base.to_bits());
        }

        let neg = Mat::from_fn(3, 3, |i, j| if i == j { -(i as f64) } else { 0.0 });
        assert_eq!(
            SymEigSolver::factor(neg.as_ref())?.participation_ratio(),
            0.0
        );
        assert_eq!(
            SymEigSolver::participation_ratio_from_matrix(neg.as_ref())?,
            0.0
        );

        // Verify eigenvalues_only + participation_ratio_from_matrix match full SymEigSolver::factor
        // across dense ColMajor and RowMajor layouts and extreme dyadic scales.
        let dense_raw = [
            4.0, 1.5, -0.5, 0.25, 1.5, 3.0, 0.75, -0.5, -0.5, 0.75, 2.5, 1.0, 0.25, -0.5, 1.0, 5.0,
        ];
        let dense_cm = mat_from_row_major(&dense_raw, 4, 4)?;
        let dense_rm = crate::mat_ref_row_major(&dense_raw, 4, 4)?;
        let full_eig = SymEigSolver::factor(dense_cm.as_ref())?;
        let vals_cm = SymEigSolver::eigenvalues_only(dense_cm.as_ref())?;
        let vals_rm = SymEigSolver::eigenvalues_only(dense_rm)?;
        for (k, &v_ref) in full_eig.eigenvalues().iter().enumerate() {
            assert!((vals_cm[k] - v_ref).abs() <= 1e-13);
            assert!((vals_rm[k] - v_ref).abs() <= 1e-13);
        }
        let pr_full = full_eig.participation_ratio();
        let pr_cm = SymEigSolver::participation_ratio_from_matrix(dense_cm.as_ref())?;
        let pr_rm = SymEigSolver::participation_ratio_from_matrix(dense_rm)?;
        assert!((pr_cm - pr_full).abs() <= 1e-13);
        assert!((pr_rm - pr_full).abs() <= 1e-13);
        for &exp in &[-500_i32, 500_i32] {
            let scaled = Mat::from_fn(4, 4, |i, j| crate::scale_by_pow2_exp(dense_cm[(i, j)], exp));
            let pr_s = SymEigSolver::participation_ratio_from_matrix(scaled.as_ref())?;
            assert_eq!(pr_s.to_bits(), pr_cm.to_bits());
        }

        // 2. nearest_psd_with_rel_floor_in_place matches nearest_psd_with_rel_floor bitwise
        //    on both ColMajor and RowMajor buffers, and leaves input untouched on error.
        let raw = [2.0, 3.0, 0.5, 3.0, 1.0, -1.5, 0.5, -1.5, 4.0];
        let a = mat_from_row_major(&raw, 3, 3)?;
        let expected = SymEigSolver::nearest_psd_with_rel_floor(a.as_ref(), 1e-4, 0.1)?;

        let mut cm = a.clone();
        let mut ws = Workspace::new();
        SymEigSolver::nearest_psd_with_rel_floor_in_place(cm.as_mut(), 1e-4, 0.1, &mut ws)?;
        for j in 0..3 {
            for i in 0..3 {
                assert_eq!(cm[(i, j)].to_bits(), expected[(i, j)].to_bits());
            }
        }

        let mut rm_buf = raw;
        let rm_mut = MatMut::from_row_major_slice_mut(&mut rm_buf, 3, 3).map_err(map_error)?;
        SymEigSolver::nearest_psd_with_rel_floor_in_place(rm_mut, 1e-4, 0.1, &mut ws)?;
        assert_eq!(
            rm_buf.as_slice(),
            crate::mat_to_row_major(expected.as_ref()).as_slice()
        );

        // Atomic error preservation on invalid rel_floor / NaN input.
        let mut untouched = a.clone();
        assert!(matches!(
            SymEigSolver::nearest_psd_with_rel_floor_in_place(
                untouched.as_mut(),
                0.0,
                -0.1,
                &mut ws
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert_eq!(crate::mat_to_row_major(untouched.as_ref()), raw);
        Ok(())
    }
}
