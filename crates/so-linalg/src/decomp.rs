//! Numerically stable dense matrix decompositions and linear solvers backed by `faer`.
//!
//! All solvers validate non-empty dimensions and finite entries up front and return
//! typed [`SoError`] diagnostics rather than silently corrupting results or panicking.

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltError, cholesky_in_place as llt_cholesky_in_place,
    cholesky_in_place_scratch as llt_cholesky_in_place_scratch,
};
use faer::linalg::cholesky::llt::inverse::{
    inverse as llt_inverse, inverse_scratch as llt_inverse_scratch,
};
use faer::linalg::cholesky::llt::solve::{
    solve_in_place_scratch as llt_solve_in_place_scratch,
    solve_in_place_with_conj as llt_solve_in_place_with_conj,
};
use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
use faer::linalg::householder::{
    apply_block_householder_sequence_on_the_left_in_place_scratch,
    apply_block_householder_sequence_on_the_left_in_place_with_conj,
    apply_block_householder_sequence_transpose_on_the_left_in_place_scratch,
    apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj,
};
use faer::linalg::lu::partial_pivoting::factor::{
    lu_in_place as lu_partial_piv_in_place, lu_in_place_scratch as lu_partial_piv_in_place_scratch,
};
use faer::linalg::matmul::matmul;
use faer::linalg::qr::col_pivoting::factor::{
    qr_in_place as col_piv_qr_in_place, qr_in_place_scratch as col_piv_qr_in_place_scratch,
};
use faer::linalg::qr::no_pivoting::factor::{
    qr_in_place as blocked_qr_in_place, qr_in_place_scratch as blocked_qr_in_place_scratch,
    recommended_block_size as qr_recommended_block_size,
};
use faer::linalg::svd::{ComputeSvdVectors, svd as svd_compute, svd_scratch};
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_unit_lower_triangular_in_place,
    solve_upper_triangular_in_place,
};
use faer::{Accum, Col, ColRef, Conj, Mat, MatMut, MatRef, Par};
use so_core::{SoError, SoResult};

use crate::group::neumaier_sum;
use crate::view::{symmetrize_in_place, validate_finite_col, validate_finite_mat};
use crate::{auto_factor_par, auto_gemm_par};

/// Exact power-of-two scale extractor $2^{\lfloor \log_2 v \rfloor}$ for finite $v > 0$,
/// supporting both IEEE-754 normals and subnormals with zero mantissa rounding.
#[inline]
fn exact_pow2_scale(v: f64) -> f64 {
    debug_assert!(v.is_finite() && v > 0.0);
    if v >= f64::MIN_POSITIVE {
        f64::from_bits(v.to_bits() & 0x7ff0_0000_0000_0000)
    } else {
        let bits = v.to_bits();
        let highest_bit = 63 - bits.leading_zeros();
        f64::from_bits(1_u64 << highest_bit)
    }
}

fn validate_non_empty_mat(context: &str, a: MatRef<'_, f64>) -> SoResult<()> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: matrix must be non-empty, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    Ok(())
}

fn validate_square_mat(context: &str, a: MatRef<'_, f64>) -> SoResult<()> {
    validate_non_empty_mat(context, a)?;
    if a.nrows() != a.ncols() {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} (must be square)"),
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    Ok(())
}

fn validate_opt_tol(name: &str, tol: Option<f64>) -> SoResult<Option<f64>> {
    if let Some(t) = tol {
        if !t.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: name.to_owned(),
                index: 0,
            });
        }
        if t < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "`{name}` must be non-negative, got {t}"
            )));
        }
        Ok(Some(t))
    } else {
        Ok(None)
    }
}

#[derive(Debug, Clone)]
enum QrFactorInner {
    Blocked {
        qr: Mat<f64>,
        q_coeff: Mat<f64>,
    },
    Pivoted {
        qr: Mat<f64>,
        q_coeff: Mat<f64>,
        col_perm_fwd: Vec<usize>,
    },
}

impl QrFactorInner {
    fn q_basis(&self) -> MatRef<'_, f64> {
        let qr = match self {
            Self::Blocked { qr, .. } | Self::Pivoted { qr, .. } => qr.as_ref(),
        };
        let k = qr.nrows().min(qr.ncols());
        qr.get(.., ..k)
    }

    fn q_coeff(&self) -> MatRef<'_, f64> {
        match self {
            Self::Blocked { q_coeff, .. } | Self::Pivoted { q_coeff, .. } => q_coeff.as_ref(),
        }
    }

    fn thin_r(&self) -> MatRef<'_, f64> {
        let qr = match self {
            Self::Blocked { qr, .. } | Self::Pivoted { qr, .. } => qr.as_ref(),
        };
        let k = qr.nrows().min(qr.ncols());
        qr.get(..k, ..)
    }
}

/// Rank-revealing QR solver ($A \Pi = Q R$) with automatic blocked BLAS-3 fast path.
///
/// Preferred solver for ordinary/weighted least squares and ill-conditioned design
/// matrices (e.g., NIST StRD benchmarks) because it avoids squaring the condition
/// number via normal equations $X^\top X$.
///
/// For tall or square well-conditioned full-rank matrices ($m \ge p$ and
/// $\min_i |R_{ii}| > \max(10^{-8}, 10 \tau_{\text{rel}}) \max_i |R_{ii}|$),
/// uses `faer`'s blocked BLAS-3 QR factorization directly. Whenever rank deficiency,
/// ill-conditioning, exact zero columns, or underdetermined dimensions ($m < p$) are
/// detected, it seamlessly falls back to full column-pivoted QR (`col_piv_qr`).
///
/// Rank-deficient systems are solved via the basic pivoted least-squares convention
/// (aliased / linearly dependent columns receive coefficient `0.0`, matching LINPACK
/// `dqrdc2` and R `lm.fit`).
#[derive(Debug, Clone)]
pub struct ColPivQrSolver {
    inner: QrFactorInner,
    nrows: usize,
    ncols: usize,
    rank: usize,
    effective_tol: f64,
}

impl ColPivQrSolver {
    fn factor_pivoted_inner(a: MatRef<'_, f64>, rel: f64, par: Par) -> Self {
        let nrows = a.nrows();
        let ncols = a.ncols();
        let k = nrows.min(ncols);

        let mut qr = a.to_owned();
        let block_size = qr_recommended_block_size::<f64>(nrows, ncols);
        let mut q_coeff = Mat::<f64>::zeros(block_size, k);
        let mut col_perm_fwd = vec![0usize; ncols];
        let mut col_perm_bwd = vec![0usize; ncols];
        let mut mem = MemBuffer::new(col_piv_qr_in_place_scratch::<usize, f64>(
            nrows,
            ncols,
            block_size,
            par,
            Default::default(),
        ));
        col_piv_qr_in_place(
            qr.as_mut(),
            q_coeff.as_mut(),
            &mut col_perm_fwd,
            &mut col_perm_bwd,
            par,
            MemStack::new(&mut mem),
            Default::default(),
        );

        let mut max_diag = 0.0_f64;
        for i in 0..k {
            max_diag = max_diag.max(qr[(i, i)].abs());
        }

        let effective_tol = rel * max_diag;
        let mut rank = 0usize;
        if max_diag > 0.0 {
            for i in 0..k {
                if qr[(i, i)].abs() > effective_tol {
                    rank = i + 1;
                } else {
                    break;
                }
            }
        }

        Self {
            inner: QrFactorInner::Pivoted {
                qr,
                q_coeff,
                col_perm_fwd,
            },
            nrows,
            ncols,
            rank,
            effective_tol,
        }
    }

    /// Compute the rank-revealing QR factorization of `a` with automatic FLOP- and
    /// outer-Rayon-aware parallelism dispatch.
    ///
    /// Attempts `faer`'s blocked BLAS-3 QR first when `a.nrows() >= a.ncols()` and
    /// accepts it whenever all $R$ diagonal entries are finite and satisfy
    /// $\min_i |R_{ii}| > \max(10^{-8}, 10 \tau_{\text{rel}}) \max_i |R_{ii}|$.
    /// Otherwise falls back to column-pivoted QR for exact rank detection and stability.
    ///
    /// `tol` is a relative tolerance multiplied by $\max_i |R_{ii}|$; when `None`,
    /// defaults to $\max(m, n) \cdot \varepsilon_{\text{mach}}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `a` is empty or `tol` is negative, or
    /// [`SoError::NonFiniteInput`] if `a` or `tol` contains non-finite values.
    pub fn factor(a: MatRef<'_, f64>, tol: Option<f64>) -> SoResult<Self> {
        Self::factor_with_par(a, tol, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Compute the rank-revealing QR factorization of `a` using an explicit parallelism
    /// policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `a` is empty or `tol` is negative, or
    /// [`SoError::NonFiniteInput`] if `a` or `tol` contains non-finite values.
    pub fn factor_with_par(a: MatRef<'_, f64>, tol: Option<f64>, par: Par) -> SoResult<Self> {
        validate_non_empty_mat("ColPivQrSolver::factor", a)?;
        validate_finite_mat("a", a)?;
        let tol = validate_opt_tol("tol", tol)?;

        let nrows = a.nrows();
        let ncols = a.ncols();
        let rel = tol.unwrap_or_else(|| (nrows.max(ncols) as f64) * f64::EPSILON);

        if nrows >= ncols {
            let mut qr = a.to_owned();
            let block_size = qr_recommended_block_size::<f64>(nrows, ncols);
            let mut q_coeff = Mat::<f64>::zeros(block_size, ncols);
            let mut mem = MemBuffer::new(blocked_qr_in_place_scratch::<f64>(
                nrows,
                ncols,
                block_size,
                par,
                Default::default(),
            ));
            blocked_qr_in_place(
                qr.as_mut(),
                q_coeff.as_mut(),
                par,
                MemStack::new(&mut mem),
                Default::default(),
            );

            let mut max_diag = 0.0_f64;
            let mut min_diag = f64::INFINITY;
            let mut all_finite = true;
            for i in 0..ncols {
                let d = qr[(i, i)].abs();
                if !d.is_finite() {
                    all_finite = false;
                    break;
                }
                max_diag = max_diag.max(d);
                min_diag = min_diag.min(d);
            }
            let fast_rel = 1e-8_f64.max(10.0 * rel);
            if all_finite && max_diag > 0.0 && min_diag > fast_rel * max_diag {
                return Ok(Self {
                    inner: QrFactorInner::Blocked { qr, q_coeff },
                    nrows,
                    ncols,
                    rank: ncols,
                    effective_tol: rel * max_diag,
                });
            }
        }

        Ok(Self::factor_pivoted_inner(a, rel, par))
    }

    /// Number of rows $m$ of the factored matrix.
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns $p$ of the factored matrix.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Numerical rank $r \le \min(m, p)$ determined from the diagonal of $R$.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Effective absolute diagonal threshold applied to $|R_{ii}|$ for rank detection.
    #[must_use]
    pub fn tolerance(&self) -> f64 {
        self.effective_tol
    }

    /// Returns `true` if `self.rank() == self.nrows().min(self.ncols())`.
    #[must_use]
    pub fn is_full_rank(&self) -> bool {
        self.rank == self.nrows.min(self.ncols)
    }

    /// Column pivot order: `pivot_order()[j]` is the original column index placed
    /// at pivoted position `j`.
    #[must_use]
    pub fn pivot_order(&self) -> Vec<usize> {
        match &self.inner {
            QrFactorInner::Blocked { .. } => (0..self.ncols).collect(),
            QrFactorInner::Pivoted { col_perm_fwd, .. } => col_perm_fwd.clone(),
        }
    }

    /// Indices of the `rank()` linearly independent original columns selected by pivoting.
    #[must_use]
    pub fn independent_columns(&self) -> Vec<usize> {
        match &self.inner {
            QrFactorInner::Blocked { .. } => (0..self.rank).collect(),
            QrFactorInner::Pivoted { col_perm_fwd, .. } => col_perm_fwd[..self.rank].to_vec(),
        }
    }

    /// Solve the least-squares problem $\min_x \|A x - b\|_2$ for a single RHS column.
    ///
    /// When $A$ is rank-deficient ($r < p$), returns the basic pivoted solution where
    /// the $p - r$ dependent columns are set to `0.0` while minimizing $\|A x - b\|_2$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `b.nrows() != self.nrows()`, or
    /// [`SoError::NonFiniteInput`] if `b` contains non-finite values.
    pub fn solve_ls(&self, b: ColRef<'_, f64>) -> SoResult<Col<f64>> {
        let sol = self.solve_ls_mat(b.as_mat())?;
        Ok(Col::from_fn(self.ncols, |i| sol[(i, 0)]))
    }

    /// Solve the least-squares problem $\min_X \|A X - B\|_F$ for multiple RHS columns.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `b.nrows() != self.nrows()`, or
    /// [`SoError::NonFiniteInput`] if `b` contains non-finite values.
    pub fn solve_ls_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if b.nrows() != self.nrows {
            return Err(SoError::DimensionMismatch {
                context: "ColPivQrSolver::solve_ls_mat rhs rows".to_owned(),
                expected: self.nrows,
                actual: b.nrows(),
            });
        }
        validate_finite_mat("b", b)?;

        let nrhs = b.ncols();
        let p = self.ncols;
        let r = self.rank;
        if nrhs == 0 || r == 0 {
            return Ok(Mat::<f64>::zeros(p, nrhs));
        }

        let mut qtb = b.to_owned();
        let par = auto_gemm_par(self.nrows, nrhs, self.ncols);
        let q_basis = self.inner.q_basis();
        let q_coeff = self.inner.q_coeff();
        let block_size = q_coeff.nrows();
        let mut mem = MemBuffer::new(
            apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<f64>(
                self.nrows, block_size, nrhs,
            ),
        );
        apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
            q_basis,
            q_coeff,
            Conj::No,
            qtb.as_mut(),
            par,
            MemStack::new(&mut mem),
        );

        let r11 = self.inner.thin_r().get(..r, ..r);
        solve_upper_triangular_in_place(r11, qtb.as_mut().subrows_mut(0, r), par);

        let out = match &self.inner {
            QrFactorInner::Blocked { .. } => qtb.as_ref().get(..p, ..).to_owned(),
            QrFactorInner::Pivoted { col_perm_fwd, .. } => {
                let mut unpiv = Mat::<f64>::zeros(p, nrhs);
                for col in 0..nrhs {
                    for (j, &orig_idx) in col_perm_fwd[..r].iter().enumerate() {
                        unpiv[(orig_idx, col)] = qtb[(j, col)];
                    }
                }
                unpiv
            }
        };
        if !out.as_ref().is_all_finite() {
            return Err(SoError::NumericalInstability(
                "ColPivQrSolver::solve_ls_mat produced non-finite solution".to_owned(),
            ));
        }
        Ok(out)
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
    /// Returns [`SoError::NumericalInstability`] if inverting $R_{11}$ overflows to non-finite values.
    pub fn xtx_pinv(&self) -> SoResult<Mat<f64>> {
        let p = self.ncols;
        let r = self.rank;
        if r == 0 {
            return Ok(Mat::<f64>::zeros(p, p));
        }

        let par = auto_gemm_par(r, r, r);
        let r11 = self.inner.thin_r().get(..r, ..r);
        let mut r11_inv = Mat::<f64>::identity(r, r);
        solve_upper_triangular_in_place(r11, r11_inv.as_mut(), par);

        let mut gram_inv_piv = Mat::<f64>::zeros(r, r);
        matmul(
            gram_inv_piv.as_mut(),
            Accum::Replace,
            r11_inv.as_ref(),
            r11_inv.as_ref().transpose(),
            1.0,
            par,
        );

        let out = match &self.inner {
            QrFactorInner::Blocked { .. } => {
                symmetrize_in_place(&mut gram_inv_piv);
                gram_inv_piv
            }
            QrFactorInner::Pivoted { col_perm_fwd, .. } => {
                let mut unpiv = Mat::<f64>::zeros(p, p);
                for (j, &orig_j) in col_perm_fwd[..r].iter().enumerate() {
                    unpiv[(orig_j, orig_j)] = gram_inv_piv[(j, j)];
                    for (offset, &orig_i) in col_perm_fwd[(j + 1)..r].iter().enumerate() {
                        let i = j + 1 + offset;
                        let avg = 0.5 * (gram_inv_piv[(i, j)] + gram_inv_piv[(j, i)]);
                        unpiv[(orig_i, orig_j)] = avg;
                        unpiv[(orig_j, orig_i)] = avg;
                    }
                }
                unpiv
            }
        };

        if !out.as_ref().is_all_finite() {
            return Err(SoError::NumericalInstability(
                "ColPivQrSolver::xtx_pinv overflowed while inverting R11".to_owned(),
            ));
        }
        Ok(out)
    }

    /// Compute the leverage diagonal $h_{ii} = \|Q_{i, 0..r}\|_2^2$ directly from the first
    /// $r$ columns of thin $Q$ in $O(m r^2)$ BLAS-3 time without forming the $m \times m$ hat matrix.
    #[must_use]
    pub fn hat_diag(&self) -> Vec<f64> {
        let mut h = vec![0.0_f64; self.nrows];
        if self.rank == 0 {
            return h;
        }

        let mut q_r = Mat::<f64>::identity(self.nrows, self.rank);
        let par = auto_gemm_par(self.nrows, self.rank, self.rank);
        let q_basis = self.inner.q_basis().get(.., ..self.rank);
        let q_coeff = self.inner.q_coeff().get(.., ..self.rank);
        let block_size = q_coeff.nrows();
        let mut mem = MemBuffer::new(
            apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(
                self.nrows, block_size, self.rank,
            ),
        );
        apply_block_householder_sequence_on_the_left_in_place_with_conj(
            q_basis,
            q_coeff,
            Conj::No,
            q_r.as_mut(),
            par,
            MemStack::new(&mut mem),
        );

        for j in 0..self.rank {
            for (i, slot) in h.iter_mut().enumerate() {
                let v = q_r[(i, j)];
                *slot += v * v;
            }
        }
        h
    }

    /// Solve the $p \times p$ lower-triangular pivoted system $R^\top u = \Pi^\top v$
    /// for a validated full-column-rank factorization ($r = p$).
    fn solve_r_transpose_pivoted(
        &self,
        context: &str,
        name: &str,
        vec: &[f64],
    ) -> SoResult<Vec<f64>> {
        let p = self.ncols;
        if vec.len() != p {
            return Err(SoError::DimensionMismatch {
                context: format!("{context} {name}"),
                expected: p,
                actual: vec.len(),
            });
        }
        if self.rank < p {
            return Err(SoError::SingularMatrix(format!(
                "{context} requires full column rank {p}, got {}",
                self.rank
            )));
        }
        for (index, &v) in vec.iter().enumerate() {
            if !v.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: name.to_owned(),
                    index,
                });
            }
        }

        let mut rhs = Mat::<f64>::zeros(p, 1);
        match &self.inner {
            QrFactorInner::Blocked { .. } => {
                for (j, &val) in vec.iter().enumerate() {
                    rhs[(j, 0)] = val;
                }
            }
            QrFactorInner::Pivoted { col_perm_fwd, .. } => {
                for (j, &orig_idx) in col_perm_fwd[..p].iter().enumerate() {
                    rhs[(j, 0)] = vec[orig_idx];
                }
            }
        }

        let par = auto_gemm_par(p, 1, p);
        let r_t = self.inner.thin_r().get(..p, ..p).transpose();
        solve_lower_triangular_in_place(r_t, rhs.as_mut(), par);

        let mut out = Vec::with_capacity(p);
        for j in 0..p {
            let val = rhs[(j, 0)];
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "{context}: R^T triangular solve produced non-finite value"
                )));
            }
            out.push(val);
        }
        Ok(out)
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
    /// Returns [`SoError::SingularMatrix`] if `self.rank() < self.ncols()` or
    /// [`SoError::NumericalInstability`] if the triangular solve overflows.
    pub fn r_inv_transpose(&self) -> SoResult<Mat<f64>> {
        let p = self.ncols;
        if self.rank < p {
            return Err(SoError::SingularMatrix(format!(
                "ColPivQrSolver::r_inv_transpose requires full column rank {p}, got {}",
                self.rank
            )));
        }
        if p == 0 {
            return Ok(Mat::zeros(0, 0));
        }

        let par = auto_gemm_par(p, p, p);
        let r_t = self.inner.thin_r().get(..p, ..p).transpose();
        let mut u = Mat::<f64>::identity(p, p);
        solve_lower_triangular_in_place(r_t, u.as_mut(), par);

        let out = match &self.inner {
            QrFactorInner::Blocked { .. } => u,
            QrFactorInner::Pivoted { col_perm_fwd, .. } => {
                let mut m = Mat::<f64>::zeros(p, p);
                for (k, &orig_col) in col_perm_fwd[..p].iter().enumerate() {
                    for i in 0..p {
                        m[(i, orig_col)] = u[(i, k)];
                    }
                }
                m
            }
        };

        if !out.as_ref().is_all_finite() {
            return Err(SoError::NumericalInstability(
                "ColPivQrSolver::r_inv_transpose overflowed while inverting R^T".to_owned(),
            ));
        }
        Ok(out)
    }

    /// Compute the exact bilinear form $a^\top (X^\top X)^{-1} b = (R^{-\top}\Pi^\top a)^\top
    /// (R^{-\top}\Pi^\top b)$ for a full-column-rank design ($r = p$) without forming
    /// $X^\top X$ or squaring the condition number in the triangular solve.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] if `self.rank() < self.ncols()`,
    /// [`SoError::DimensionMismatch`] if `left.len() != self.ncols()` or
    /// `right.len() != self.ncols()`, [`SoError::NonFiniteInput`] on non-finite entries,
    /// or [`SoError::NumericalInstability`] on non-finite intermediate values.
    pub fn solve_xtx_inv_bilinear(&self, left: &[f64], right: &[f64]) -> SoResult<f64> {
        let u_left =
            self.solve_r_transpose_pivoted("ColPivQrSolver::solve_xtx_inv_bilinear", "left", left)?;
        let u_right = self.solve_r_transpose_pivoted(
            "ColPivQrSolver::solve_xtx_inv_bilinear",
            "right",
            right,
        )?;
        let mut products = Vec::with_capacity(u_left.len());
        for (&a, &b) in u_left.iter().zip(u_right.iter()) {
            let prod = a * b;
            if !prod.is_finite() || (a != 0.0 && b != 0.0 && prod == 0.0) {
                return Err(SoError::NumericalInstability(
                    "ColPivQrSolver::solve_xtx_inv_bilinear: nonzero product not representable in f64"
                        .to_owned(),
                ));
            }
            products.push(prod);
        }
        neumaier_sum(&products)
    }

    /// Compute the contrast score-projection vector $X (X^\top X)^{-1} v = Q (R^{-\top} \Pi^\top v)$
    /// for a full-column-rank design ($r = p$) without forming $X^\top X$ or squaring the
    /// condition number.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] if `self.rank() < self.ncols()`,
    /// [`SoError::DimensionMismatch`] if `contrast.len() != self.ncols()`,
    /// [`SoError::NonFiniteInput`] if `contrast` has non-finite entries, or
    /// [`SoError::NumericalInstability`] if the triangular solve or Householder apply overflows.
    pub fn solve_x_xtx_inv_contrast(&self, contrast: &[f64]) -> SoResult<Vec<f64>> {
        let p = self.ncols;
        let u = self.solve_r_transpose_pivoted(
            "ColPivQrSolver::solve_x_xtx_inv_contrast",
            "contrast",
            contrast,
        )?;

        let mut h = Mat::<f64>::zeros(self.nrows, 1);
        for (j, &val) in u.iter().enumerate() {
            h[(j, 0)] = val;
        }

        // Apply thin Q to [u; 0] in place via Householder sequence.
        let par = auto_gemm_par(self.nrows, 1, p);
        let q_basis = self.inner.q_basis().get(.., ..p);
        let q_coeff = self.inner.q_coeff().get(.., ..p);
        let block_size = q_coeff.nrows();
        let mut mem = MemBuffer::new(
            apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(
                self.nrows, block_size, 1,
            ),
        );
        apply_block_householder_sequence_on_the_left_in_place_with_conj(
            q_basis,
            q_coeff,
            Conj::No,
            h.as_mut(),
            par,
            MemStack::new(&mut mem),
        );

        let mut out = Vec::with_capacity(self.nrows);
        for i in 0..self.nrows {
            let val = h[(i, 0)];
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(
                    "ColPivQrSolver::solve_x_xtx_inv_contrast produced non-finite value".to_owned(),
                ));
            }
            out.push(val);
        }
        Ok(out)
    }

    /// Compute multi-RHS contrast score-projection columns
    /// $Z = X (X^\top X)^{-1} L = Q (R^{-\top} \Pi^\top L) \in \mathbb{R}^{m \times k}$
    /// into caller-supplied `out_z` using a single BLAS-3 lower-triangular solve and a
    /// single block Householder apply across all $k$ columns without forming $X^\top X$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] if `self.rank() < self.ncols()`,
    /// [`SoError::DimensionMismatch`] if `contrasts.nrows() != self.ncols()`,
    /// `out_z.nrows() != self.nrows()`, or `out_z.ncols() != contrasts.ncols()`,
    /// [`SoError::NonFiniteInput`] if `contrasts` has non-finite entries, or
    /// [`SoError::NumericalInstability`] if the triangular solve or Householder apply overflows.
    pub fn solve_x_xtx_inv_contrasts(
        &self,
        contrasts: MatRef<'_, f64>,
        mut out_z: MatMut<'_, f64>,
    ) -> SoResult<()> {
        let p = self.ncols;
        let k = contrasts.ncols();
        if contrasts.nrows() != p {
            return Err(SoError::DimensionMismatch {
                context: "ColPivQrSolver::solve_x_xtx_inv_contrasts contrasts rows".to_owned(),
                expected: p,
                actual: contrasts.nrows(),
            });
        }
        if out_z.nrows() != self.nrows {
            return Err(SoError::DimensionMismatch {
                context: "ColPivQrSolver::solve_x_xtx_inv_contrasts out_z rows".to_owned(),
                expected: self.nrows,
                actual: out_z.nrows(),
            });
        }
        if out_z.ncols() != k {
            return Err(SoError::DimensionMismatch {
                context: "ColPivQrSolver::solve_x_xtx_inv_contrasts out_z cols".to_owned(),
                expected: k,
                actual: out_z.ncols(),
            });
        }
        if self.rank < p {
            return Err(SoError::SingularMatrix(format!(
                "ColPivQrSolver::solve_x_xtx_inv_contrasts requires full column rank {p}, got {}",
                self.rank
            )));
        }
        for col in 0..k {
            for row in 0..p {
                if !contrasts[(row, col)].is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "contrasts".to_owned(),
                        index: col * p + row,
                    });
                }
            }
        }
        if k == 0 {
            return Ok(());
        }

        let mut rhs = Mat::<f64>::zeros(p, k);
        match &self.inner {
            QrFactorInner::Blocked { .. } => {
                for col in 0..k {
                    for row in 0..p {
                        rhs[(row, col)] = contrasts[(row, col)];
                    }
                }
            }
            QrFactorInner::Pivoted { col_perm_fwd, .. } => {
                for col in 0..k {
                    for (j, &orig_idx) in col_perm_fwd[..p].iter().enumerate() {
                        rhs[(j, col)] = contrasts[(orig_idx, col)];
                    }
                }
            }
        }

        let par = auto_gemm_par(self.nrows, k, p);
        let r_t = self.inner.thin_r().get(..p, ..p).transpose();
        solve_lower_triangular_in_place(r_t, rhs.as_mut(), par);

        out_z.fill(0.0);
        for col in 0..k {
            for row in 0..p {
                let val = rhs[(row, col)];
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "ColPivQrSolver::solve_x_xtx_inv_contrasts: R^T triangular solve produced non-finite value"
                            .to_owned(),
                    ));
                }
                out_z[(row, col)] = val;
            }
        }

        let q_basis = self.inner.q_basis().get(.., ..p);
        let q_coeff = self.inner.q_coeff().get(.., ..p);
        let block_size = q_coeff.nrows();
        let mut mem = MemBuffer::new(
            apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(
                self.nrows, block_size, k,
            ),
        );
        apply_block_householder_sequence_on_the_left_in_place_with_conj(
            q_basis,
            q_coeff,
            Conj::No,
            out_z.as_mut(),
            par,
            MemStack::new(&mut mem),
        );

        for col in 0..k {
            for i in 0..self.nrows {
                if !out_z[(i, col)].is_finite() {
                    return Err(SoError::NumericalInstability(
                        "ColPivQrSolver::solve_x_xtx_inv_contrasts produced non-finite value"
                            .to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Thin Singular Value Decomposition solver ($A = U \Sigma V^\top$).
///
/// Singular values are guaranteed non-negative and sorted in non-increasing order
/// ($\sigma_0 \ge \sigma_1 \ge \dots \ge \sigma_{k-1} \ge 0$).
#[derive(Debug, Clone)]
pub struct SvdSolver {
    u: Mat<f64>,
    v: Mat<f64>,
    s: Vec<f64>,
    nrows: usize,
    ncols: usize,
}

impl SvdSolver {
    /// Compute the thin SVD of `a` with $U \in \mathbb{R}^{m \times k}$,
    /// $\Sigma \in \mathbb{R}^{k \times k}$, and $V \in \mathbb{R}^{n \times k}$,
    /// where $k = \min(m, n)$, using automatic FLOP- and outer-Rayon-aware parallelism dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `a` is empty, [`SoError::NonFiniteInput`]
    /// if `a` contains non-finite entries, or [`SoError::ConvergenceFailure`] if the
    /// underlying bidiagonal SVD fails to converge.
    pub fn factor_thin(a: MatRef<'_, f64>) -> SoResult<Self> {
        Self::factor_thin_with_par(a, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Compute the thin SVD of `a` using an explicit parallelism policy `par`.
    ///
    /// Automatically equilibrates inputs with $\max |A_{ij}| \notin [10^{-100}, 10^{100}]$
    /// by an exact power of two before invoking the bidiagonal SVD kernel, preventing
    /// Householder norm underflow/overflow across the full IEEE-754 finite range.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `a` is empty, [`SoError::NonFiniteInput`]
    /// if `a` contains non-finite entries, [`SoError::NumericalInstability`] if a
    /// rescaled singular value overflows `f64::MAX`, or [`SoError::ConvergenceFailure`]
    /// if the underlying bidiagonal SVD fails to converge.
    pub fn factor_thin_with_par(a: MatRef<'_, f64>, par: Par) -> SoResult<Self> {
        validate_non_empty_mat("SvdSolver::factor_thin", a)?;
        validate_finite_mat("a", a)?;

        let m = a.nrows();
        let n = a.ncols();
        let size = m.min(n);

        let mut max_abs = 0.0_f64;
        for j in 0..n {
            for i in 0..m {
                let v = a[(i, j)].abs();
                if v > max_abs {
                    max_abs = v;
                }
            }
        }
        let scale = if max_abs > 0.0 && !(1e-100..=1e100).contains(&max_abs) {
            exact_pow2_scale(max_abs)
        } else {
            1.0
        };

        let mut u = Mat::<f64>::zeros(m, size);
        let mut v = Mat::<f64>::zeros(n, size);
        let mut s_diag = Diag::<f64>::zeros(size);
        let compute = ComputeSvdVectors::Thin;
        let mut mem = MemBuffer::new(svd_scratch::<f64>(
            m,
            n,
            compute,
            compute,
            par,
            Default::default(),
        ));

        let res = if scale == 1.0 {
            svd_compute(
                a,
                s_diag.as_mut(),
                Some(u.as_mut()),
                Some(v.as_mut()),
                par,
                MemStack::new(&mut mem),
                Default::default(),
            )
        } else {
            let a_scaled = Mat::from_fn(m, n, |i, j| a[(i, j)] / scale);
            svd_compute(
                a_scaled.as_ref(),
                s_diag.as_mut(),
                Some(u.as_mut()),
                Some(v.as_mut()),
                par,
                MemStack::new(&mut mem),
                Default::default(),
            )
        };
        res.map_err(|_| SoError::ConvergenceFailure {
            algorithm: "thin SVD".to_owned(),
            iterations: 0,
            detail: "bidiagonal SVD iteration failed to converge".to_owned(),
        })?;

        let mut s = Vec::with_capacity(size);
        for &sv in s_diag.column_vector().iter() {
            let scaled = sv * scale;
            if !scaled.is_finite() {
                return Err(SoError::NumericalInstability(
                    "SVD singular value overflows f64 range".to_owned(),
                ));
            }
            s.push(scaled);
        }

        Ok(Self {
            u,
            v,
            s,
            nrows: m,
            ncols: n,
        })
    }

    /// Number of rows $m$ of the factored matrix.
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns $n$ of the factored matrix.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Singular values in non-increasing order.
    #[must_use]
    pub fn singular_values(&self) -> &[f64] {
        &self.s
    }

    /// Thin left singular vector matrix $U \in \mathbb{R}^{m \times \min(m, n)}$.
    #[must_use]
    pub fn u(&self) -> MatRef<'_, f64> {
        self.u.as_ref()
    }

    /// Thin right singular vector matrix $V \in \mathbb{R}^{n \times \min(m, n)}$.
    #[must_use]
    pub fn v(&self) -> MatRef<'_, f64> {
        self.v.as_ref()
    }

    fn effective_threshold(&self, tol: Option<f64>) -> f64 {
        let s_max = self.s.first().copied().unwrap_or(0.0);
        if s_max <= 0.0 {
            return 0.0;
        }
        let rel = match tol {
            Some(t) if t.is_finite() && t >= 0.0 => t,
            _ => (self.nrows.max(self.ncols) as f64) * f64::EPSILON,
        };
        rel * s_max
    }

    /// Numerical rank counting singular values strictly exceeding `tol * sigma_max`.
    ///
    /// When `tol` is `None`, uses the standard relative threshold
    /// $\max(m, n) \cdot \varepsilon_{\text{mach}} \cdot \sigma_{\max}$.
    #[must_use]
    pub fn rank(&self, tol: Option<f64>) -> usize {
        let s_max = self.s.first().copied().unwrap_or(0.0);
        if s_max <= 0.0 {
            return 0;
        }
        let thresh = self.effective_threshold(tol);
        self.s.iter().filter(|&&sv| sv > thresh).count()
    }

    /// Spectral condition number $\kappa_2(A) = \sigma_{\max} / \sigma_{\min}$
    /// (`f64::INFINITY` if singular or zero).
    #[must_use]
    pub fn condition_number(&self) -> f64 {
        let (Some(&s_max), Some(&s_min)) = (self.s.first(), self.s.last()) else {
            return f64::INFINITY;
        };
        if s_max <= 0.0 || s_min <= 0.0 {
            f64::INFINITY
        } else {
            s_max / s_min
        }
    }

    /// Minimum-norm least-squares solution $x = V \Sigma^+ U^\top b$.
    ///
    /// Singular values $\le \text{tol} \cdot \sigma_{\max}$ are truncated to zero.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `b.nrows() != self.nrows()`,
    /// [`SoError::InvalidInput`] if `tol` is negative, or [`SoError::NonFiniteInput`]
    /// if `b` or `tol` contains non-finite values.
    pub fn solve_ls(&self, b: ColRef<'_, f64>, tol: Option<f64>) -> SoResult<Col<f64>> {
        if b.nrows() != self.nrows {
            return Err(SoError::DimensionMismatch {
                context: "SvdSolver::solve_ls rhs length".to_owned(),
                expected: self.nrows,
                actual: b.nrows(),
            });
        }
        validate_finite_col("b", b)?;
        let tol = validate_opt_tol("tol", tol)?;

        let k = self.s.len();
        let par_u = auto_gemm_par(k, 1, self.nrows);
        let mut ut_b = Mat::<f64>::zeros(k, 1);
        matmul(
            ut_b.as_mut(),
            Accum::Replace,
            self.u.as_ref().transpose(),
            b.as_mat(),
            1.0,
            par_u,
        );

        let s_max = self.s.first().copied().unwrap_or(0.0);
        let thresh = self.effective_threshold(tol);
        for (i, &sv) in self.s.iter().enumerate() {
            if s_max > 0.0 && sv > thresh {
                ut_b[(i, 0)] /= sv;
            } else {
                ut_b[(i, 0)] = 0.0;
            }
        }

        let par_v = auto_gemm_par(self.ncols, 1, k);
        let mut x = Mat::<f64>::zeros(self.ncols, 1);
        matmul(
            x.as_mut(),
            Accum::Replace,
            self.v.as_ref(),
            ut_b.as_ref(),
            1.0,
            par_v,
        );
        Ok(Col::from_fn(self.ncols, |i| x[(i, 0)]))
    }

    /// Moore-Penrose pseudoinverse $A^+ = V \Sigma^+ U^\top \in \mathbb{R}^{n \times m}$.
    #[must_use]
    pub fn pinv(&self, tol: Option<f64>) -> Mat<f64> {
        let k = self.s.len();
        let s_max = self.s.first().copied().unwrap_or(0.0);
        let thresh = self.effective_threshold(tol);

        let mut v_sinv = Mat::<f64>::zeros(self.ncols, k);
        for (j, &sv) in self.s.iter().enumerate() {
            if s_max > 0.0 && sv > thresh {
                let inv_s = 1.0 / sv;
                for i in 0..self.ncols {
                    v_sinv[(i, j)] = self.v[(i, j)] * inv_s;
                }
            }
        }

        let mut out = Mat::<f64>::zeros(self.ncols, self.nrows);
        let par = auto_gemm_par(self.ncols, self.nrows, k);
        matmul(
            out.as_mut(),
            Accum::Replace,
            v_sinv.as_ref(),
            self.u.as_ref().transpose(),
            1.0,
            par,
        );
        out
    }
}

/// Symmetric Positive Definite (SPD) Cholesky solver ($A = L L^\top$).
#[derive(Debug, Clone)]
pub struct CholeskySolver {
    l: Mat<f64>,
    dim: usize,
}

impl CholeskySolver {
    /// Factor a symmetric positive definite matrix $A = L L^\top$ using its lower triangle
    /// with automatic FLOP- and outer-Rayon-aware parallelism dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `a` is empty, [`SoError::DimensionMismatch`]
    /// if `a` is not square, [`SoError::NonFiniteInput`] if any entry is non-finite,
    /// or [`SoError::SingularMatrix`] if `a` is not strictly positive definite.
    pub fn factor(a: MatRef<'_, f64>) -> SoResult<Self> {
        Self::factor_with_par(a, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Factor a symmetric positive definite matrix $A = L L^\top$ using its lower triangle
    /// and an explicit parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `a` is empty, [`SoError::DimensionMismatch`]
    /// if `a` is not square, [`SoError::NonFiniteInput`] if any entry is non-finite,
    /// or [`SoError::SingularMatrix`] if `a` is not strictly positive definite.
    pub fn factor_with_par(a: MatRef<'_, f64>, par: Par) -> SoResult<Self> {
        validate_square_mat("CholeskySolver::factor", a)?;
        validate_finite_mat("a", a)?;

        let dim = a.nrows();
        let mut l = Mat::<f64>::zeros(dim, dim);
        l.copy_from_triangular_lower(a);
        let mut mem = MemBuffer::new(llt_cholesky_in_place_scratch::<f64>(
            dim,
            par,
            Default::default(),
        ));
        llt_cholesky_in_place(
            l.as_mut(),
            Default::default(),
            par,
            MemStack::new(&mut mem),
            Default::default(),
        )
        .map_err(|err| match err {
            LltError::NonPositivePivot { index } => SoError::SingularMatrix(format!(
                "matrix is not symmetric positive definite (non-positive pivot at index {index})"
            )),
        })?;
        for j in 0..dim {
            for i in 0..j {
                l[(i, j)] = 0.0;
            }
        }
        Ok(Self { l, dim })
    }

    /// Matrix dimension $n$.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Solve $A x = b$ for a single RHS column.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `b.nrows() != self.dim()`, or
    /// [`SoError::NonFiniteInput`] if `b` contains non-finite entries.
    pub fn solve(&self, b: ColRef<'_, f64>) -> SoResult<Col<f64>> {
        let sol = self.solve_mat(b.as_mat())?;
        Ok(Col::from_fn(self.dim, |i| sol[(i, 0)]))
    }

    /// Solve $A X = B$ for multiple RHS columns.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `b.nrows() != self.dim()`, or
    /// [`SoError::NonFiniteInput`] if `b` contains non-finite entries.
    pub fn solve_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if b.nrows() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "CholeskySolver::solve_mat rhs rows".to_owned(),
                expected: self.dim,
                actual: b.nrows(),
            });
        }
        validate_finite_mat("b", b)?;
        let mut out = b.to_owned();
        if b.ncols() > 0 {
            let par = auto_gemm_par(self.dim, b.ncols(), self.dim);
            let mut mem =
                MemBuffer::new(llt_solve_in_place_scratch::<f64>(self.dim, b.ncols(), par));
            llt_solve_in_place_with_conj(
                self.l.as_ref(),
                Conj::No,
                out.as_mut(),
                par,
                MemStack::new(&mut mem),
            );
        }
        Ok(out)
    }

    /// Solve the lower triangular system $L x = b$ (e.g., whitening $L^{-1} v$ in GLS/MVN/HMC).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `b.nrows() != self.dim()`, or
    /// [`SoError::NonFiniteInput`] if `b` contains non-finite entries.
    pub fn solve_lower(&self, b: ColRef<'_, f64>) -> SoResult<Col<f64>> {
        let sol = self.solve_lower_mat(b.as_mat())?;
        Ok(Col::from_fn(self.dim, |i| sol[(i, 0)]))
    }

    /// Solve the lower triangular system $L X = B$ for multiple RHS columns.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `b.nrows() != self.dim()`, or
    /// [`SoError::NonFiniteInput`] if `b` contains non-finite entries.
    pub fn solve_lower_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if b.nrows() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "CholeskySolver::solve_lower_mat rhs rows".to_owned(),
                expected: self.dim,
                actual: b.nrows(),
            });
        }
        validate_finite_mat("b", b)?;
        let mut out = b.to_owned();
        if b.ncols() > 0 {
            let par = auto_gemm_par(self.dim, b.ncols(), self.dim);
            solve_lower_triangular_in_place(self.l.as_ref(), out.as_mut(), par);
        }
        Ok(out)
    }

    /// Compute the symmetric inverse $A^{-1}$.
    #[must_use]
    pub fn inverse(&self) -> Mat<f64> {
        let n = self.dim;
        let mut out = Mat::<f64>::zeros(n, n);
        let par = auto_gemm_par(n, n, n);
        let mut mem = MemBuffer::new(llt_inverse_scratch::<f64>(n, par));
        llt_inverse(out.as_mut(), self.l.as_ref(), par, MemStack::new(&mut mem));
        for j in 0..n {
            for i in 0..j {
                out[(i, j)] = out[(j, i)];
            }
        }
        out
    }

    /// Overflow-free log-determinant $\ln |A| = 2 \sum_{i=0}^{n-1} \ln L_{ii}$.
    #[must_use]
    pub fn log_det(&self) -> f64 {
        let mut sum = 0.0_f64;
        for i in 0..self.dim {
            sum += self.l[(i, i)].ln();
        }
        2.0 * sum
    }

    /// View of the lower triangular Cholesky factor $L$ ($A = L L^\top$).
    #[must_use]
    pub fn lower_factor(&self) -> MatRef<'_, f64> {
        self.l.as_ref()
    }
}

/// Symmetric eigendecomposition solver ($A = U \Lambda U^\top$).
///
/// Eigenvalues are sorted in **non-decreasing (ascending)** order
/// ($\lambda_0 \le \lambda_1 \le \dots \le \lambda_{n-1}$), matching LAPACK `dsyevd`,
/// NumPy/SciPy `eigh`, and `faer`.
#[derive(Debug, Clone)]
pub struct SymEigSolver {
    eigenvalues: Vec<f64>,
    eigenvectors: Mat<f64>,
}

impl SymEigSolver {
    /// Compute the symmetric eigendecomposition of `a` with automatic FLOP- and
    /// outer-Rayon-aware parallelism dispatch.
    ///
    /// Input is explicitly symmetrized as $\frac{1}{2}(A + A^\top)$ before factorization
    /// to eliminate floating-point asymmetry. Matrices whose maximum entry magnitude lies
    /// outside $[10^{-100}, 10^{100}]$ (including IEEE-754 subnormals down to $2^{-1074}$
    /// and large matrices up to `f64::MAX`) are automatically pre-equilibrated by an exact
    /// power of two prior to symmetrization and unscaled after factorization, avoiding
    /// intermediate overflow/underflow without introducing mantissa rounding. Eigenvalues
    /// are returned in non-decreasing order ($\lambda_0 \le \dots \le \lambda_{n-1}$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `a` is empty, [`SoError::DimensionMismatch`]
    /// if `a` is not square, [`SoError::NonFiniteInput`] if any entry is non-finite,
    /// [`SoError::NumericalInstability`] if a rescaled eigenvalue overflows the finite
    /// `f64` range, or [`SoError::ConvergenceFailure`] if the tridiagonal EVD fails to
    /// converge.
    pub fn factor(a: MatRef<'_, f64>) -> SoResult<Self> {
        Self::factor_with_par(a, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Compute the symmetric eigendecomposition of `a` using an explicit parallelism
    /// policy `par`.
    ///
    /// Automatically pre-equilibrates extreme-scale matrices ($\max_{i,j} |A_{ij}| \notin
    /// [10^{-100}, 10^{100}]$, including subnormals) by an exact power of two prior to
    /// symmetrization and unscales eigenvalues afterward.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `a` is empty, [`SoError::DimensionMismatch`]
    /// if `a` is not square, [`SoError::NonFiniteInput`] if any entry is non-finite,
    /// [`SoError::NumericalInstability`] if a rescaled eigenvalue overflows the finite
    /// `f64` range, or [`SoError::ConvergenceFailure`] if the tridiagonal EVD fails to
    /// converge.
    pub fn factor_with_par(a: MatRef<'_, f64>, par: Par) -> SoResult<Self> {
        validate_square_mat("SymEigSolver::factor", a)?;
        validate_finite_mat("a", a)?;

        let n = a.nrows();
        let mut max_abs = 0.0_f64;
        for j in 0..n {
            for i in 0..n {
                let v = a[(i, j)].abs();
                if v > max_abs {
                    max_abs = v;
                }
            }
        }
        let scale = if max_abs > 0.0 && !(1e-100..=1e100).contains(&max_abs) {
            exact_pow2_scale(max_abs)
        } else {
            1.0
        };

        let sym = if scale == 1.0 {
            Mat::from_fn(n, n, |i, j| 0.5 * (a[(i, j)] + a[(j, i)]))
        } else {
            Mat::from_fn(n, n, |i, j| {
                0.5 * ((a[(i, j)] / scale) + (a[(j, i)] / scale))
            })
        };
        let mut eigenvectors = Mat::<f64>::zeros(n, n);
        let mut s_diag = Diag::<f64>::zeros(n);
        let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
            n,
            ComputeEigenvectors::Yes,
            par,
            Default::default(),
        ));
        self_adjoint_evd(
            sym.as_ref(),
            s_diag.as_mut(),
            Some(eigenvectors.as_mut()),
            par,
            MemStack::new(&mut mem),
            Default::default(),
        )
        .map_err(|_| SoError::ConvergenceFailure {
            algorithm: "symmetric EVD".to_owned(),
            iterations: 0,
            detail: "symmetric eigendecomposition failed to converge".to_owned(),
        })?;

        let mut eigenvalues = Vec::with_capacity(n);
        for &ev in s_diag.column_vector().iter() {
            let scaled = ev * scale;
            if !scaled.is_finite() {
                return Err(SoError::NumericalInstability(
                    "symmetric EVD eigenvalue overflows f64 range".to_owned(),
                ));
            }
            eigenvalues.push(scaled);
        }
        Ok(Self {
            eigenvalues,
            eigenvectors,
        })
    }

    /// Matrix dimension $n$.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.eigenvalues.len()
    }

    /// Eigenvalues in non-decreasing (ascending) order ($\lambda_0 \le \dots \le \lambda_{n-1}$).
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Orthonormal eigenvector matrix $U$, where column `j` corresponds to `eigenvalues()[j]`.
    #[must_use]
    pub fn eigenvectors(&self) -> MatRef<'_, f64> {
        self.eigenvectors.as_ref()
    }

    fn reconstruct_from_diag(&self, diag: &[f64]) -> Mat<f64> {
        let n = self.eigenvalues.len();
        let max_d = diag.iter().fold(0.0_f64, |acc, &d| acc.max(d.abs()));
        if max_d == 0.0 {
            return Mat::<f64>::zeros(n, n);
        }
        let scale = if !(1e-100..=1e100).contains(&max_d) {
            exact_pow2_scale(max_d)
        } else {
            1.0
        };
        let mut scaled = Mat::<f64>::zeros(n, n);
        for (j, &dj) in diag.iter().enumerate() {
            let d_eq = if scale == 1.0 { dj } else { dj / scale };
            for i in 0..n {
                scaled[(i, j)] = self.eigenvectors[(i, j)] * d_eq;
            }
        }
        let mut out = Mat::<f64>::zeros(n, n);
        let par = auto_gemm_par(n, n, n);
        matmul(
            out.as_mut(),
            Accum::Replace,
            scaled.as_ref(),
            self.eigenvectors.as_ref().transpose(),
            1.0,
            par,
        );
        symmetrize_in_place(&mut out);
        if scale != 1.0 {
            for j in 0..n {
                for i in 0..n {
                    out[(i, j)] = (out[(i, j)] * scale).clamp(-max_d, max_d);
                }
            }
        }
        out
    }

    /// Spectral projection onto the symmetric positive-semidefinite cone
    /// $\{S \succeq \max(\text{min\_eig}, 0) I\}$ by clipping eigenvalues below
    /// `min_eig.max(0.0)` and reconstructing $U \operatorname{diag}(\tilde{\lambda}) U^\top$.
    ///
    /// For `min_eig == 0.0`, this is the unique Frobenius-norm nearest PSD matrix
    /// and is idempotent.
    #[must_use]
    pub fn nearest_psd(&self, min_eig: f64) -> Mat<f64> {
        let floor = if min_eig.is_finite() {
            min_eig.max(0.0)
        } else {
            0.0
        };
        let clipped: Vec<f64> = self.eigenvalues.iter().map(|&ev| ev.max(floor)).collect();
        self.reconstruct_from_diag(&clipped)
    }

    /// Roy–Vetterli (2007) spectral-entropy effective rank:
    /// $\operatorname{erank}(A) = \exp\!\left(-\sum_i p_i \ln p_i\right)$ where
    /// $p_i = |\lambda_i| / \sum_j |\lambda_j|$.
    ///
    /// Normalizes eigenvalues by an exact power of two before summing so effective rank
    /// is overflow-free up to `f64::MAX`, underflow-free down to subnormals, and strictly
    /// bounded in $[1, n]$ for every non-zero matrix (returning `0.0` for the zero matrix).
    #[must_use]
    pub fn effective_rank(&self) -> f64 {
        let max_abs = self
            .eigenvalues
            .iter()
            .fold(0.0_f64, |acc, &ev| acc.max(ev.abs()));
        if max_abs <= 0.0 || !max_abs.is_finite() {
            return 0.0;
        }
        let scale = exact_pow2_scale(max_abs);
        let mut sum_w = 0.0_f64;
        for &ev in &self.eigenvalues {
            sum_w += ev.abs() / scale;
        }
        if sum_w <= 0.0 || !sum_w.is_finite() {
            return 0.0;
        }
        let mut entropy = 0.0_f64;
        for &ev in &self.eigenvalues {
            let p = (ev.abs() / scale) / sum_w;
            if p > 0.0 {
                entropy -= p * p.ln();
            }
        }
        entropy.exp().clamp(1.0, self.eigenvalues.len() as f64)
    }

    /// Symmetric positive-semidefinite matrix square root
    /// $A^{1/2} = U \operatorname{diag}(\sqrt{\max(\lambda_i, 0)}) U^\top$.
    #[must_use]
    pub fn sqrt_psd(&self) -> Mat<f64> {
        let roots: Vec<f64> = self
            .eigenvalues
            .iter()
            .map(|&ev| ev.max(0.0).sqrt())
            .collect();
        self.reconstruct_from_diag(&roots)
    }
}

/// General square LU solver with partial row pivoting ($P A = L U$).
#[derive(Debug, Clone)]
pub struct LuSolver {
    lu: Mat<f64>,
    row_perm_fwd: Vec<usize>,
    dim: usize,
    parity_sign: f64,
}

fn permutation_sign(perm: &[usize]) -> f64 {
    let n = perm.len();
    let mut visited = vec![false; n];
    let mut cycles = 0usize;
    for start in 0..n {
        if visited[start] {
            continue;
        }
        cycles += 1;
        let mut cur = start;
        while !visited[cur] {
            visited[cur] = true;
            cur = perm[cur];
        }
    }
    if (n - cycles).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

impl LuSolver {
    /// Compute the partial-pivoting LU factorization of square matrix `a` with automatic
    /// FLOP- and outer-Rayon-aware parallelism dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `a` is empty, [`SoError::DimensionMismatch`]
    /// if `a` is not square, [`SoError::NonFiniteInput`] if any entry is non-finite,
    /// or [`SoError::SingularMatrix`] if `a` is numerically singular.
    pub fn factor(a: MatRef<'_, f64>) -> SoResult<Self> {
        Self::factor_with_par(a, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Compute the partial-pivoting LU factorization of square matrix `a` using an
    /// explicit parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `a` is empty, [`SoError::DimensionMismatch`]
    /// if `a` is not square, [`SoError::NonFiniteInput`] if any entry is non-finite,
    /// or [`SoError::SingularMatrix`] if `a` is numerically singular.
    pub fn factor_with_par(a: MatRef<'_, f64>, par: Par) -> SoResult<Self> {
        validate_square_mat("LuSolver::factor", a)?;
        validate_finite_mat("a", a)?;

        let dim = a.nrows();
        let mut lu = a.to_owned();
        let mut row_perm_fwd = vec![0usize; dim];
        let mut row_perm_bwd = vec![0usize; dim];
        let mut mem = MemBuffer::new(lu_partial_piv_in_place_scratch::<usize, f64>(
            dim,
            dim,
            par,
            Default::default(),
        ));
        lu_partial_piv_in_place(
            lu.as_mut(),
            &mut row_perm_fwd,
            &mut row_perm_bwd,
            par,
            MemStack::new(&mut mem),
            Default::default(),
        );

        let mut max_diag = 0.0_f64;
        let mut min_diag = f64::INFINITY;
        for i in 0..dim {
            let d = lu[(i, i)].abs();
            if !d.is_finite() {
                return Err(SoError::NumericalInstability(
                    "LU factorization produced non-finite pivot".to_owned(),
                ));
            }
            max_diag = max_diag.max(d);
            min_diag = min_diag.min(d);
        }

        let singular_tol = (dim as f64) * f64::EPSILON * max_diag;
        if max_diag == 0.0 || min_diag <= singular_tol {
            return Err(SoError::SingularMatrix(format!(
                "LU pivot below singularity threshold (min |U_ii| = {min_diag:.3e}, max |U_ii| = {max_diag:.3e})"
            )));
        }

        let parity_sign = permutation_sign(&row_perm_fwd);
        Ok(Self {
            lu,
            row_perm_fwd,
            dim,
            parity_sign,
        })
    }

    /// Matrix dimension $n$.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Solve $A x = b$ for a single RHS column.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `b.nrows() != self.dim()`, or
    /// [`SoError::NonFiniteInput`] if `b` contains non-finite values.
    pub fn solve(&self, b: ColRef<'_, f64>) -> SoResult<Col<f64>> {
        let sol = self.solve_mat(b.as_mat())?;
        Ok(Col::from_fn(self.dim, |i| sol[(i, 0)]))
    }

    /// Solve $A X = B$ for multiple RHS columns.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `b.nrows() != self.dim()`, or
    /// [`SoError::NonFiniteInput`] if `b` contains non-finite values.
    pub fn solve_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if b.nrows() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "LuSolver::solve_mat rhs rows".to_owned(),
                expected: self.dim,
                actual: b.nrows(),
            });
        }
        validate_finite_mat("b", b)?;
        let nrhs = b.ncols();
        let mut out = Mat::<f64>::zeros(self.dim, nrhs);
        if nrhs == 0 {
            return Ok(out);
        }
        for col in 0..nrhs {
            for (i, &src_row) in self.row_perm_fwd.iter().enumerate() {
                out[(i, col)] = b[(src_row, col)];
            }
        }
        let par = auto_gemm_par(self.dim, nrhs, self.dim);
        solve_unit_lower_triangular_in_place(self.lu.as_ref(), out.as_mut(), par);
        solve_upper_triangular_in_place(self.lu.as_ref(), out.as_mut(), par);
        Ok(out)
    }

    /// Compute the explicit matrix inverse $A^{-1}$.
    #[must_use]
    pub fn inverse(&self) -> Mat<f64> {
        let n = self.dim;
        let mut out = Mat::<f64>::zeros(n, n);
        for (i, &src_row) in self.row_perm_fwd.iter().enumerate() {
            out[(i, src_row)] = 1.0;
        }
        let par = auto_gemm_par(n, n, n);
        solve_unit_lower_triangular_in_place(self.lu.as_ref(), out.as_mut(), par);
        solve_upper_triangular_in_place(self.lu.as_ref(), out.as_mut(), par);
        out
    }

    /// Determinant $\det(A) = \det(P) \prod_{i=0}^{n-1} U_{ii}$.
    #[must_use]
    pub fn det(&self) -> f64 {
        let mut prod = self.parity_sign;
        for i in 0..self.dim {
            prod *= self.lu[(i, i)];
        }
        prod
    }

    /// Overflow-safe sign and log absolute determinant `(sign, ln |det(A)|)`.
    ///
    /// Matches `numpy.linalg.slogdet`: `sign` is `+1.0` or `-1.0`, and the second
    /// element is $\sum_{i=0}^{n-1} \ln |U_{ii}|$.
    #[must_use]
    pub fn log_abs_det(&self) -> (f64, f64) {
        let mut sign = self.parity_sign;
        let mut log_abs = 0.0_f64;
        for i in 0..self.dim {
            let d = self.lu[(i, i)];
            if d < 0.0 {
                sign = -sign;
            }
            log_abs += d.abs().ln();
        }
        (sign, log_abs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::{frobenius_norm, gram_xtx, mat_from_row_major};

    fn hilbert(n: usize) -> Mat<f64> {
        Mat::from_fn(n, n, |i, j| 1.0 / ((i + j + 1) as f64))
    }

    #[test]
    fn col_piv_qr_matches_svd_on_ill_conditioned_hilbert() {
        let n = 8;
        let h = hilbert(n);
        let x_true = Col::from_fn(n, |i| (i as f64 + 1.0) * 0.5 - 1.5);
        let b_mat = &h * x_true.as_ref().as_mat();
        let b = Col::from_fn(n, |i| b_mat[(i, 0)]);

        let qr = ColPivQrSolver::factor(h.as_ref(), None).unwrap();
        let svd = SvdSolver::factor_thin(h.as_ref()).unwrap();

        assert_eq!(qr.rank(), n);
        assert!(qr.is_full_rank());
        assert_eq!(svd.rank(None), n);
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
        assert_eq!(svd.rank(None), 3);
        assert_eq!(qr.independent_columns().len(), 3);

        let beta_qr = qr.solve_ls(y.as_ref()).unwrap();
        let beta_svd = svd.solve_ls(y.as_ref(), None).unwrap();

        // Fitted values X * beta must match identically between QR basic and SVD min-norm solutions.
        let fit_qr = &x * beta_qr.as_ref().as_mat();
        let fit_svd = &x * beta_svd.as_ref().as_mat();
        let diff = &fit_qr - &fit_svd;
        assert!(frobenius_norm(diff.as_ref()) < 1e-9);

        // Hat diagonal sum equals rank and matches exact rational leverage and
        // column-equilibrated SVD U_r U_r^T to < 1e-11.
        // Note: on this uncentered Longley-scale matrix, unscaled kappa_2(X) ~ 6.8e8
        // (while column-equilibrated kappa_2(X D) ~ 6.8e2), so unscaled X * pinv(X)
        // suffers ~1e-7 cancellation loss whereas ColPivQR (column-scale invariant)
        // and equilibrated SVD U_r U_r^T both retain ~12 digits of accuracy.
        let h_diag = qr.hat_diag();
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
        let col_norms: Vec<f64> = (0..4).map(|j| x.as_ref().col(j).norm_l2()).collect();
        let x_eq = Mat::from_fn(n, 4, |i, j| x[(i, j)] / col_norms[j]);
        let svd_eq = SvdSolver::factor_thin(x_eq.as_ref()).unwrap();
        assert_eq!(svd_eq.rank(None), 3);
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
        let pinv = svd.pinv(None);
        let hat_unscaled = &x * &pinv;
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

        let h_diag = qr.hat_diag();
        assert!(h_diag.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!((h_diag.iter().sum::<f64>() - 2.0).abs() < 1e-13);

        let pinv = qr.xtx_pinv().unwrap();
        assert_eq!(pinv[(1, 1)], 0.0);
        assert!(pinv.as_ref().is_all_finite());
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
        let xtx = gram_xtx(x.as_ref());
        let chol = CholeskySolver::factor(xtx.as_ref()).unwrap();
        let expected_inv = chol.inverse();
        let qr_inv = qr.xtx_pinv().unwrap();

        let err = &qr_inv - &expected_inv;
        assert!(frobenius_norm(err.as_ref()) < 1e-12);

        let hat_full = &x * &expected_inv * x.as_ref().transpose();
        let h_diag = qr.hat_diag();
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
        assert!(matches!(fast.inner, QrFactorInner::Blocked { .. }));
        assert_eq!(fast.rank(), p);
        assert!(fast.is_full_rank());
        assert_eq!(fast.pivot_order(), (0..p).collect::<Vec<_>>());
        assert_eq!(fast.independent_columns(), (0..p).collect::<Vec<_>>());

        let piv =
            ColPivQrSolver::factor_pivoted_inner(x.as_ref(), (m as f64) * f64::EPSILON, Par::Seq);
        assert!(matches!(piv.inner, QrFactorInner::Pivoted { .. }));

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
        assert!(frobenius_norm((&mat_fast - &mat_piv).as_ref()) < 1e-13);

        let pinv_fast = fast.xtx_pinv().unwrap();
        let pinv_piv = piv.xtx_pinv().unwrap();
        assert!(frobenius_norm((&pinv_fast - &pinv_piv).as_ref()) < 1e-13);

        let h_fast = fast.hat_diag();
        let h_piv = piv.hat_diag();
        for (i, (&hf, &hp)) in h_fast.iter().zip(h_piv.iter()).enumerate() {
            assert!(
                (hf - hp).abs() < 1e-13,
                "hat_diag diff at {i}: {hf} vs {hp}"
            );
        }

        // Verify ill-conditioned Hilbert H_8 automatically falls back to Pivoted.
        let h8 = hilbert(8);
        let h8_qr = ColPivQrSolver::factor(h8.as_ref(), None).unwrap();
        assert!(matches!(h8_qr.inner, QrFactorInner::Pivoted { .. }));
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

        let inv = chol.inverse();
        let eye = &a * &inv;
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
        let lz = l * z.as_ref().as_mat();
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

        let psd1 = eig.nearest_psd(0.0);
        let eig_psd1 = SymEigSolver::factor(psd1.as_ref()).unwrap();
        assert!(eig_psd1.eigenvalues()[0] >= -1e-13);
        let psd2 = eig_psd1.nearest_psd(0.0);
        assert!(frobenius_norm((&psd1 - &psd2).as_ref()) < 1e-13);

        // sqrt_psd squared reconstructs psd1.
        let root = eig_psd1.sqrt_psd();
        let recon = &root * &root;
        assert!(frobenius_norm((&recon - &psd1).as_ref()) < 1e-12);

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
            let utu = u.transpose() * u;
            let eye2 = Mat::<f64>::identity(2, 2);
            assert!(
                frobenius_norm((&utu - &eye2).as_ref()) <= 1e-13,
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
            for k in 0..3 {
                let expected = base_eigs[k] * c;
                let rel = (eig_s.eigenvalues()[k] - expected).abs() / expected.abs();
                assert!(rel <= 1e-13, "decimal c={c:e}, k={k}, rel={rel:e}");
            }
            let u = eig_s.eigenvectors();
            let eye3 = Mat::<f64>::identity(3, 3);
            assert!(frobenius_norm((&(u.transpose() * u) - &eye3).as_ref()) <= 1e-13);

            // Equilibrated nearest_psd & sqrt_psd reconstruction accuracy at extreme scales.
            let psd = eig_s.nearest_psd(0.0);
            let eig_psd = SymEigSolver::factor(psd.as_ref()).unwrap();
            assert!(eig_psd.eigenvalues()[0] >= -1e-13 * c);
            assert!(((eig_psd.eigenvalues()[1] - 2.0 * c) / (2.0 * c)).abs() <= 1e-13);
            assert!(((eig_psd.eigenvalues()[2] - 5.0 * c) / (5.0 * c)).abs() <= 1e-13);

            let root = eig_s.sqrt_psd();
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
        let psd_sub = eig_sub.nearest_psd(0.0);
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
        let psd_one_sub = eig_one_sub.nearest_psd(0.0);
        for i in 0..2 {
            for j in 0..2 {
                assert!((psd_one_sub[(i, j)] - 0.5 * min_sub).abs() <= min_sub);
            }
        }
        let sqrt_one_sub = eig_one_sub.sqrt_psd();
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
        let psd_zero = SymEigSolver::factor(neg.as_ref()).unwrap().nearest_psd(0.0);
        assert_eq!(frobenius_norm(psd_zero.as_ref()), 0.0);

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
            .nearest_psd(f64::MAX);
        assert!(psd_max_2.as_ref().is_all_finite());
        for i in 0..2 {
            assert!(((psd_max_2[(i, i)] - f64::MAX) / f64::MAX).abs() <= 1e-14);
        }
        assert!((psd_max_2[(0, 1)] / f64::MAX).abs() <= 1e-14);
        assert_eq!(psd_max_2[(0, 1)], psd_max_2[(1, 0)]);

        let psd_max_3 = eig_base.nearest_psd(f64::MAX);
        assert!(psd_max_3.as_ref().is_all_finite());
        for i in 0..3 {
            assert!(((psd_max_3[(i, i)] - f64::MAX) / f64::MAX).abs() <= 1e-14);
        }

        // Deterministic +Inf clamp test (independent of FMA / optimization level):
        // eigenvector row squared norm = 1 + 2^-51 pushes unscaled GEMM entry to 2.0 * 2^1023 = +Inf,
        // which reconstruct_from_diag must clamp cleanly to exact f64::MAX.
        let q_up = std::f64::consts::FRAC_1_SQRT_2.next_up();
        let forced_solver = SymEigSolver {
            eigenvalues: vec![f64::MAX, f64::MAX],
            eigenvectors: mat_from_row_major(&[q_up, q_up, -q_up, q_up], 2, 2).unwrap(),
        };
        let psd_forced = forced_solver.nearest_psd(f64::MAX);
        assert!(psd_forced.as_ref().is_all_finite());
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
            .nearest_psd(0.0);
        assert!(psd_ce_b.as_ref().is_all_finite());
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
        let ax = &a * x.as_ref().as_mat();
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
        let sym = Mat::from_fn(12, 12, |i, j| 0.5 * (sq[(i, j)] + sq[(j, i)]));
        let mut spd = gram_xtx_with_par(rect.as_ref(), Par::Seq);
        for i in 0..8 {
            spd[(i, i)] += 1.0;
        }
        let weights: Vec<f64> = (0..24).map(|i| 0.5 + (i as f64) * 0.1).collect();
        let rhs_rect = Col::from_fn(24, |i| (i as f64) * 0.25 - 1.0);
        let rhs_wide = Col::from_fn(6, |i| (i as f64) + 0.5);
        let rhs_sq = Col::from_fn(12, |i| (i as f64) - 3.0);
        let rhs_spd = Col::from_fn(8, |i| (i as f64) + 1.0);

        #[cfg(feature = "rayon")]
        let pars = [Par::Seq, Par::rayon(0)];
        #[cfg(not(feature = "rayon"))]
        let pars = [Par::Seq];

        let svd_seq = SvdSolver::factor_thin_with_par(rect.as_ref(), Par::Seq).unwrap();
        let evd_seq = SymEigSolver::factor_with_par(sym.as_ref(), Par::Seq).unwrap();
        let qr_seq = ColPivQrSolver::factor_with_par(rect.as_ref(), None, Par::Seq).unwrap();
        let qrw_seq = ColPivQrSolver::factor_with_par(wide.as_ref(), None, Par::Seq).unwrap();
        let chol_seq = CholeskySolver::factor_with_par(spd.as_ref(), Par::Seq).unwrap();
        let lu_seq = LuSolver::factor_with_par(sq.as_ref(), Par::Seq).unwrap();
        let g_seq = gram_xtx_with_par(rect.as_ref(), Par::Seq);
        let gw_seq = gram_xtwx_with_par(rect.as_ref(), &weights, Par::Seq).unwrap();

        // Check Cholesky & LU exact inverses and solves against identity.
        let chol_inv = chol_seq.inverse();
        let chol_prod = &spd * &chol_inv;
        let eye8 = Mat::<f64>::identity(8, 8);
        assert!(frobenius_norm((&chol_prod - &eye8).as_ref()) < 1e-12);
        assert!(frobenius_norm((&chol_inv - chol_inv.transpose()).as_ref()) == 0.0);

        let lu_inv = lu_seq.inverse();
        let lu_prod = &sq * &lu_inv;
        let eye12 = Mat::<f64>::identity(12, 12);
        assert!(frobenius_norm((&lu_prod - &eye12).as_ref()) < 1e-12);

        let x_chol = chol_seq.solve(rhs_spd.as_ref()).unwrap();
        let res_chol = &spd * x_chol.as_ref().as_mat() - rhs_spd.as_ref().as_mat();
        assert!(frobenius_norm(res_chol.as_ref()) < 1e-12);

        let x_lu = lu_seq.solve(rhs_sq.as_ref()).unwrap();
        let res_lu = &sq * x_lu.as_ref().as_mat() - rhs_sq.as_ref().as_mat();
        assert!(frobenius_norm(res_lu.as_ref()) < 1e-12);

        // Underdetermined wide QR must fit exact RHS via basic pivoted solve.
        let x_wide = qrw_seq.solve_ls(rhs_wide.as_ref()).unwrap();
        let res_wide = &wide * x_wide.as_ref().as_mat() - rhs_wide.as_ref().as_mat();
        assert!(frobenius_norm(res_wide.as_ref()) < 1e-12);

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
            assert!(frobenius_norm((sol_p.as_mat() - sol_s.as_mat()).as_ref()) < 1e-12);

            let chol_p = CholeskySolver::factor_with_par(spd.as_ref(), par).unwrap();
            assert!((chol_p.log_det() - chol_seq.log_det()).abs() < 1e-12);
            assert!(frobenius_norm((chol_p.inverse() - &chol_inv).as_ref()) < 1e-12);

            let lu_p = LuSolver::factor_with_par(sq.as_ref(), par).unwrap();
            assert!((lu_p.det() - lu_seq.det()).abs() < 1e-10 * lu_seq.det().abs().max(1.0));
            assert!(frobenius_norm((lu_p.inverse() - &lu_inv).as_ref()) < 1e-12);

            let g_p = gram_xtx_with_par(rect.as_ref(), par);
            assert!(frobenius_norm((&g_p - &g_seq).as_ref()) < 1e-12);

            let gw_p = gram_xtwx_with_par(rect.as_ref(), &weights, par).unwrap();
            assert!(frobenius_norm((&gw_p - &gw_seq).as_ref()) < 1e-12);
        }

        // Default wrappers match explicit sequential results.
        assert!(frobenius_norm((gram_xtx(rect.as_ref()) - &g_seq).as_ref()) < 1e-12);
        assert!(
            frobenius_norm((gram_xtwx(rect.as_ref(), &weights).unwrap() - &gw_seq).as_ref())
                < 1e-12
        );

        // Threshold heuristic selects Par::Seq for small/medium workloads (e.g. 2000x38, 100x100).
        assert!(matches!(auto_factor_par(2000, 38), Par::Seq));
        assert!(matches!(auto_factor_par(100, 100), Par::Seq));
        assert!(matches!(auto_gemm_par(38, 38, 2000), Par::Seq));

        // Re-exported global parallelism getter/setter roundtrip.
        let prev = get_global_parallelism();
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
            assert_eq!(svd_sc.rank(None), 2, "scale={scale:e}");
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
                let in_worker = crate::in_outer_rayon_worker();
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
        let sym = Mat::from_fn(100, 100, |i, j| 0.5 * (a[(i, j)] + a[(j, i)]));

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

        // 1) Single thin SVD (2000 x 38): auto vs forced Par::rayon(0).
        let (dt_svd_auto, s0_auto) = median_of_5(|| {
            SvdSolver::factor_thin(x.as_ref())
                .unwrap()
                .singular_values()[0]
        });
        let (dt_svd_par, s0_par) = median_of_5(|| {
            SvdSolver::factor_thin_with_par(x.as_ref(), Par::rayon(0))
                .unwrap()
                .singular_values()[0]
        });
        assert!((s0_auto - s0_par).abs() < 1e-11);

        // 2) 16-way outer par_iter of thin SVD (2000 x 38): auto vs forced nested Par::rayon(0).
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
                    SvdSolver::factor_thin_with_par(m.as_ref(), Par::rayon(0))
                        .unwrap()
                        .singular_values()[0]
                })
                .sum()
        });
        assert!((sum_auto - sum_nested).abs() < 1e-10);

        // 3) Single symmetric EVD (100 x 100): auto vs forced Par::rayon(0).
        let (dt_eig_auto, lmax_auto) =
            median_of_5(|| SymEigSolver::factor(sym.as_ref()).unwrap().eigenvalues()[99]);
        let (dt_eig_par, lmax_par) = median_of_5(|| {
            SymEigSolver::factor_with_par(sym.as_ref(), Par::rayon(0))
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
}
