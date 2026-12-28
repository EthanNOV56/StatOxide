//! Zero-copy matrix and column views, layout conversions and LinearSpan products.
use crate::{auto_gemm_par, map_error};
pub use linearspan::blas::scal;
pub use linearspan::core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan::{Col, ColRef, Mat, MatMut, MatRef, Par, ValidatedMat, Workspace, blas};
pub use linearspan::{L2NormAccumulator, inf_norm, l2_norm, two_prod};
use so_core::{SoError, SoResult, validate_finite_slice};

/// Validate that every entry of matrix `m` is finite (`!is_nan() && !is_infinite()`).
///
/// Elements are scanned column-major for cache locality; the returned `index` in
/// [`so_core::SoError::NonFiniteInput`] is the zero-based column-major linear offset
/// `col * nrows + row`.
///
/// # Errors
///
/// Returns [`so_core::SoError::NonFiniteInput`] on the first non-finite entry.
pub fn validate_finite_mat(name: &str, m: MatRef<'_, f64>) -> SoResult<()> {
    linearspan::core::validate_finite_mat_named(name, m).map_err(map_error)
}

/// Create a zero-copy column-major [`MatRef`] over `data`.
///
/// # Errors
///
/// Returns [`so_core::SoError::DimensionMismatch`] if `data.len() != nrows * ncols`, or
/// [`so_core::SoError::InvalidInput`] if `nrows * ncols` overflows `usize`.
pub fn mat_ref_col_major(data: &[f64], nrows: usize, ncols: usize) -> SoResult<MatRef<'_, f64>> {
    MatRef::from_col_major_slice(data, nrows, ncols).map_err(map_error)
}

/// Create a zero-copy strided row-major [`MatRef`] over `data`.
///
/// # Errors
///
/// Returns [`so_core::SoError::DimensionMismatch`] if `data.len() != nrows * ncols`, or
/// [`so_core::SoError::InvalidInput`] if `nrows * ncols` overflows `usize`.
pub fn mat_ref_row_major(data: &[f64], nrows: usize, ncols: usize) -> SoResult<MatRef<'_, f64>> {
    MatRef::from_row_major_slice(data, nrows, ncols).map_err(map_error)
}

/// Create a zero-copy [`ColRef`] view over a contiguous slice.
#[must_use]
pub fn col_ref_from_slice(data: &[f64]) -> ColRef<'_, f64> {
    ColRef::from_slice(data)
}

/// Copy row-major slice `data` into an owned, column-major, SIMD-aligned [`Mat<f64>`]
/// after verifying that every element is finite.
///
/// # Errors
///
/// Returns [`so_core::SoError::DimensionMismatch`] if `data.len() != nrows * ncols`,
/// [`so_core::SoError::InvalidInput`] if `nrows * ncols` overflows `usize`, or
/// [`so_core::SoError::NonFiniteInput`] if any entry is `NaN` or infinite.
pub fn mat_from_row_major(data: &[f64], nrows: usize, ncols: usize) -> SoResult<Mat<f64>> {
    let view = mat_ref_row_major(data, nrows, ncols)?;
    validate_finite_slice("matrix", data)?;
    let mut out = Mat::try_zeros(nrows, ncols).map_err(map_error)?;
    out.as_mut().copy_from(view).map_err(map_error)?;
    Ok(out)
}

/// Copy a [`MatRef`] into a contiguous row-major `Vec<f64>`.
#[must_use]
pub fn mat_to_row_major(m: MatRef<'_, f64>) -> Vec<f64> {
    let nrows = m.nrows();
    let ncols = m.ncols();
    if nrows == 0 || ncols == 0 {
        return Vec::new();
    }
    if let Some(slice) = m.try_as_row_major_slice() {
        return slice.to_vec();
    }
    let len = nrows.saturating_mul(ncols);
    let mut out = vec![0.0_f64; len];
    if let Ok(dst) = MatMut::from_row_major_slice_mut(&mut out, nrows, ncols)
        && blas::transpose_tile_col_to_row(m, dst).is_ok()
    {
        return out;
    }
    for i in 0..nrows {
        let row_base = i * ncols;
        for j in 0..ncols {
            out[row_base + j] = m[(i, j)];
        }
    }
    out
}

/// Copy a [`ColRef`] into a contiguous `Vec<f64>`.
#[must_use]
pub fn col_to_vec(c: ColRef<'_, f64>) -> Vec<f64> {
    c.to_vec()
}

/// Compute A B for model and covariance calculations.
pub fn mat_mul(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    blas::gemm(a, b, auto_gemm_par(a.nrows(), b.ncols(), a.ncols())).map_err(map_error)
}

/// Compute A B using an explicit parallelism policy `par`.
pub fn mat_mul_with_par(a: MatRef<'_, f64>, b: MatRef<'_, f64>, par: Par) -> SoResult<Mat<f64>> {
    blas::gemm(a, b, par).map_err(map_error)
}

/// Compute out = beta * out + A B without allocating another output matrix.
pub fn mat_mul_into(
    beta: f64,
    out: &mut Mat<f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> SoResult<()> {
    ProductWorkspace::default().mul_into(beta, out.as_mut(), 1.0, a, b)
}

/// Compute A Bᵀ without materializing the transpose.
pub fn mat_mul_t(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    mat_mul(a, b.transpose())
}

/// Multiply a design matrix by a coefficient vector.
pub fn mat_vec_mul(a: MatRef<'_, f64>, v: &[f64]) -> SoResult<Vec<f64>> {
    if v.len() != a.ncols() {
        return Err(SoError::DimensionMismatch {
            context: "gemv x length".to_owned(),
            expected: a.ncols(),
            actual: v.len(),
        });
    }
    // Returning an aligned LinearSpan column as a Vec would copy its storage.
    let mut out = Vec::new();
    out.try_reserve_exact(a.nrows()).map_err(|err| {
        SoError::NumericalInstability(format!("cannot allocate matrix-vector output: {err}"))
    })?;
    out.resize(a.nrows(), 0.);
    mat_vec_mul_into(a, v, &mut out)?;
    Ok(out)
}

/// Compute A v in caller-owned storage for optimization loops.
pub fn mat_vec_mul_into(a: MatRef<'_, f64>, v: &[f64], out: &mut [f64]) -> SoResult<()> {
    mat_vec_update(0., out, 1., a, v)
}

/// Apply out = beta * out + alpha * A v. The output is unspecified on error.
pub fn mat_vec_update(
    beta: f64,
    out: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    v: &[f64],
) -> SoResult<()> {
    if beta == 1.
        && alpha.abs() == 1.
        && a.ncols() == 1
        && v.len() == 1
        && let Some(x) = a.try_as_col_major_slice()
    {
        validate_finite_slice("v", v)?;
        validate_finite_slice("a", x)?;
        blas::axpy(alpha * v[0], x, out).map_err(map_error)?;
        return validate_finite_slice("updated vector", out)
            .map_err(|_| SoError::NumericalInstability("non-finite AXPY result".into()));
    }
    // LinearSpan permits zero coefficients or empty output to skip validating `v`/`a`.
    // Statistical products must still reject non-finite entries.
    if v.len() == a.ncols() && out.len() == a.nrows() && alpha.is_finite() && beta.is_finite() {
        if alpha == 0. || out.is_empty() {
            validate_finite_slice("v", v)?;
        }
        if alpha == 0. || out.is_empty() || v.contains(&0.0) {
            validate_finite_mat("a", a)?;
        }
    }
    blas::gemv_into(beta, out, alpha, a, v).map_err(map_error)
}

/// Immutable dense matrix validated once at construction time via
/// [`linearspan::ValidatedMat`].
///
/// Repeated matrix-vector products on immutable design or factor matrices (such as
/// fused GLM nodes inside `so-autodiff::CompiledGraph` leapfrog loops) validate only
/// the $O(m + n)$ input/output vectors per call and dispatch directly through
/// LinearSpan's pre-validated BLAS-2 kernels with zero re-scan of `A`.
#[derive(Debug, Clone)]
pub struct PrevalidatedMat {
    inner: ValidatedMat<f64>,
}

impl PrevalidatedMat {
    /// Construct a pre-validated row-major matrix from `data` of shape `(nrows, ncols)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on shape overflow, [`SoError::DimensionMismatch`]
    /// if `data.len() != nrows * ncols`, or [`SoError::NonFiniteInput`] on any non-finite entry
    /// (with canonical column-major index `col * nrows + row`).
    pub fn from_row_major(data: Vec<f64>, nrows: usize, ncols: usize) -> SoResult<Self> {
        let mat = Mat::from_row_major_vec(data, nrows, ncols).map_err(map_error)?;
        let inner = ValidatedMat::new(mat).map_err(map_error)?;
        Ok(Self { inner })
    }

    /// Construct a pre-validated column-major matrix from `data` of shape `(nrows, ncols)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on shape overflow, [`SoError::DimensionMismatch`]
    /// if `data.len() != nrows * ncols`, or [`SoError::NonFiniteInput`] on any non-finite entry.
    pub fn from_col_major(data: Vec<f64>, nrows: usize, ncols: usize) -> SoResult<Self> {
        let mat = Mat::from_col_major_vec(data, nrows, ncols).map_err(map_error)?;
        let inner = ValidatedMat::new(mat).map_err(map_error)?;
        Ok(Self { inner })
    }

    /// Construct a pre-validated column-major matrix from an existing [`MatRef<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if any entry of `mat` is `NaN` or infinite, or
    /// [`SoError::NumericalInstability`] if allocation fails.
    pub fn from_mat(mat: MatRef<'_, f64>) -> SoResult<Self> {
        let mut owned = Mat::try_zeros(mat.nrows(), mat.ncols()).map_err(map_error)?;
        owned.as_mut().copy_from(mat).map_err(map_error)?;
        let inner = ValidatedMat::new(owned).map_err(map_error)?;
        Ok(Self { inner })
    }

    /// Number of rows.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    /// Number of columns.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    /// Whether every entry of the matrix lies in the ordinary IEEE-754 range (`0` or `[2^-280, 2^280)`).
    #[inline]
    #[must_use]
    pub const fn is_ordinary(&self) -> bool {
        self.inner.is_ordinary()
    }

    /// Borrow the underlying contiguous buffer (row-major or column-major per constructor).
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        let m = self.inner.as_mat_ref();
        m.try_as_row_major_slice()
            .or_else(|| m.try_as_col_major_slice())
            .unwrap_or(&[])
    }

    /// Borrow a zero-copy [`MatRef`] view over the validated storage.
    ///
    /// # Errors
    ///
    /// Infallible for valid instances (retained as [`SoResult`] for API stability).
    #[inline]
    pub fn as_mat_ref(&self) -> SoResult<MatRef<'_, f64>> {
        Ok(self.inner.as_mat_ref())
    }

    /// Compute `out = A * v` in caller-owned storage without re-scanning `A`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
    /// [`SoError::NumericalInstability`].
    #[inline]
    pub fn mat_vec_mul_into(&self, v: &[f64], out: &mut [f64]) -> SoResult<()> {
        self.mat_vec_update(0.0, out, 1.0, v)
    }

    /// Apply `out = beta * out + alpha * A * v` without re-scanning `A`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
    /// [`SoError::NumericalInstability`].
    #[inline]
    pub fn mat_vec_update(
        &self,
        beta: f64,
        out: &mut [f64],
        alpha: f64,
        v: &[f64],
    ) -> SoResult<()> {
        if v.len() == self.ncols()
            && out.len() == self.nrows()
            && alpha.is_finite()
            && beta.is_finite()
            && (alpha == 0.0 || out.is_empty())
        {
            validate_finite_slice("v", v)?;
        }
        self.inner
            .as_validated_ref()
            .gemv_into(beta, out, alpha, v)
            .map_err(map_error)
    }

    /// Apply `out = beta * out + alpha * A^T * v` without re-scanning `A`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
    /// [`SoError::NumericalInstability`].
    #[inline]
    pub fn mat_vec_t_update(
        &self,
        beta: f64,
        out: &mut [f64],
        alpha: f64,
        v: &[f64],
    ) -> SoResult<()> {
        if v.len() == self.nrows()
            && out.len() == self.ncols()
            && alpha.is_finite()
            && beta.is_finite()
            && (alpha == 0.0 || out.is_empty())
        {
            validate_finite_slice("v", v)?;
        }
        self.inner
            .as_validated_ref()
            .transpose()
            .gemv_into(beta, out, alpha, v)
            .map_err(map_error)
    }

    /// Compute `out = A * v` with IEEE-754 gradual underflow without re-scanning `A`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
    /// [`SoError::NumericalInstability`] on genuine overflow beyond `f64::MAX`.
    #[inline]
    pub fn mat_vec_gradual_into(&self, v: &[f64], out: &mut [f64]) -> SoResult<()> {
        self.mat_vec_gradual_update(0.0, out, 1.0, v)
    }

    /// Apply `out = beta * out + alpha * A * v` with IEEE-754 gradual underflow without
    /// re-scanning `A`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
    /// [`SoError::NumericalInstability`] on genuine overflow beyond `f64::MAX`.
    #[inline]
    pub fn mat_vec_gradual_update(
        &self,
        beta: f64,
        out: &mut [f64],
        alpha: f64,
        v: &[f64],
    ) -> SoResult<()> {
        if v.len() == self.ncols()
            && out.len() == self.nrows()
            && alpha.is_finite()
            && beta.is_finite()
            && (alpha == 0.0 || out.is_empty())
        {
            validate_finite_slice("v", v)?;
        }
        self.inner
            .as_validated_ref()
            .gemv_gradual_into(beta, out, alpha, v)
            .map_err(map_error)
    }

    /// Apply `out = beta * out + alpha * A^T * v` with IEEE-754 gradual underflow without
    /// re-scanning `A`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
    /// [`SoError::NumericalInstability`] on genuine overflow beyond `f64::MAX`.
    #[inline]
    pub fn mat_vec_t_gradual_update(
        &self,
        beta: f64,
        out: &mut [f64],
        alpha: f64,
        v: &[f64],
    ) -> SoResult<()> {
        if v.len() == self.nrows()
            && out.len() == self.ncols()
            && alpha.is_finite()
            && beta.is_finite()
            && (alpha == 0.0 || out.is_empty())
        {
            validate_finite_slice("v", v)?;
        }
        self.inner
            .as_validated_ref()
            .transpose()
            .gemv_gradual_into(beta, out, alpha, v)
            .map_err(map_error)
    }
}

/// Compute the symmetric Gram matrix $X^\top X$ using cache-blocked SIMD GEMM with
/// automatic FLOP- and outer-Rayon-aware parallelism dispatch.
///
/// The returned matrix is explicitly symmetrized so upper and lower triangles are
/// bitwise identical.
pub fn gram_xtx(x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    gram_xtx_with_par(x, auto_gemm_par(x.ncols(), x.ncols(), x.nrows()))
}

/// Compute the symmetric Gram matrix $X^\top X$ using an explicit parallelism policy `par`.
///
/// The returned matrix is explicitly symmetrized so upper and lower triangles are
/// bitwise identical.
pub fn gram_xtx_with_par(x: MatRef<'_, f64>, par: Par) -> SoResult<Mat<f64>> {
    let mut out = Mat::try_zeros(x.ncols(), x.ncols()).map_err(map_error)?;
    blas::gram_xtx_into(out.as_mut(), x, par, &mut Workspace::new()).map_err(map_error)?;
    Ok(out)
}

/// Reusable packing storage for matrix and weighted Gram products.
#[derive(Default)]
pub struct ProductWorkspace(Workspace);

impl ProductWorkspace {
    /// Apply out = beta * out + alpha * A B to a borrowed output panel.
    pub fn mul_into(
        &mut self,
        beta: f64,
        mut out: crate::MatMut<'_, f64>,
        alpha: f64,
        a: MatRef<'_, f64>,
        b: MatRef<'_, f64>,
    ) -> SoResult<()> {
        if beta == 1.
            && alpha.abs() == 1.
            && a.ncols() == 1
            && b.nrows() == 1
            && let (Some(x), Some(y)) = (a.try_as_col_major_slice(), b.try_as_row_major_slice())
        {
            validate_finite_slice("a", x)?;
            validate_finite_slice("b", y)?;
            blas::ger_into(alpha, x, y, out.reborrow_mut()).map_err(map_error)?;
            return validate_finite_mat("updated matrix", out.as_ref())
                .map_err(|_| SoError::NumericalInstability("non-finite rank-one update".into()));
        }
        if alpha == 0. {
            validate_finite_mat("a", a)?;
            validate_finite_mat("b", b)?;
        }
        blas::gemm_into(
            beta,
            out,
            alpha,
            a,
            b,
            auto_gemm_par(a.nrows(), b.ncols(), a.ncols()),
            &mut self.0,
        )
        .map_err(map_error)
    }

    /// Overwrite a square output with Xᵀ diag(w) X, retaining backend scratch.
    pub fn weighted_into(
        &mut self,
        out: &mut Mat<f64>,
        x: MatRef<'_, f64>,
        w: &[f64],
    ) -> SoResult<()> {
        blas::gram_xtwx_into(
            out.as_mut(),
            x,
            w,
            auto_gemm_par(x.ncols(), x.ncols(), x.nrows()),
            &mut self.0,
        )
        .map_err(map_error)
    }
}

/// Elementwise sum of equally shaped finite matrices.
pub fn mat_add(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    blas::mat_add(a, b).map_err(map_error)
}

/// Elementwise difference of equally shaped finite matrices.
pub fn mat_sub(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    blas::mat_sub(a, b).map_err(map_error)
}

/// Update `y` in place via $Y \leftarrow \alpha X + Y$ with zero heap allocations.
pub fn mat_axpy_in_place(alpha: f64, x: MatRef<'_, f64>, y: MatMut<'_, f64>) -> SoResult<()> {
    blas::mat_axpy_in_place(alpha, x, y).map_err(map_error)
}

/// Scale `a` in place via $A \leftarrow \alpha A$ with zero heap allocations.
pub fn mat_scal_in_place(alpha: f64, a: MatMut<'_, f64>) -> SoResult<()> {
    blas::mat_scal_in_place(alpha, a).map_err(map_error)
}

/// Mirror the lower triangle ($i \ge j$) of a square matrix onto its strict upper triangle.
pub fn mirror_lower_to_upper_in_place(a: MatMut<'_, f64>) -> SoResult<()> {
    blas::mirror_lower_to_upper_in_place(a).map_err(map_error)
}

/// Compute the symmetric weighted Gram matrix $X^\top \operatorname{diag}(w) X$ with
/// automatic FLOP- and outer-Rayon-aware parallelism dispatch.
///
/// Supports arbitrary finite weights (including zero or signed weights without
/// taking square roots) while preserving bitwise symmetry of the result.
///
/// # Errors
///
/// Returns [`so_core::SoError::DimensionMismatch`] if `w.len() != x.nrows()`, or
/// [`so_core::SoError::NonFiniteInput`] if `x` or `w` contains non-finite values.
pub fn gram_xtwx(x: MatRef<'_, f64>, w: &[f64]) -> SoResult<Mat<f64>> {
    gram_xtwx_with_par(x, w, auto_gemm_par(x.ncols(), x.ncols(), x.nrows()))
}

/// Compute the symmetric weighted Gram matrix $X^\top \operatorname{diag}(w) X$ using an
/// explicit parallelism policy `par`.
///
/// # Errors
///
/// Returns [`so_core::SoError::DimensionMismatch`] if `w.len() != x.nrows()`, or
/// [`so_core::SoError::NonFiniteInput`] if `x` or `w` contains non-finite values.
pub fn gram_xtwx_with_par(x: MatRef<'_, f64>, w: &[f64], par: Par) -> SoResult<Mat<f64>> {
    let mut out = Mat::try_zeros(x.ncols(), x.ncols()).map_err(map_error)?;
    blas::gram_xtwx_into(out.as_mut(), x, w, par, &mut Workspace::new()).map_err(map_error)?;
    Ok(out)
}

/// Sum products of three factors exactly, rounding only the final sum.
///
/// # Errors
/// Rejects non-finite factors, overflow and nonzero sums rounding to zero.
pub fn sum_triple_products(terms: impl IntoIterator<Item = [f64; 3]>) -> SoResult<f64> {
    linearspan::core::exact::sum_triple_products(terms).map_err(map_error)
}

/// Compute the Euclidean inner product $\sum_i a_i b_i$.
///
/// # Errors
///
/// Returns [`so_core::SoError::DimensionMismatch`] if `a.len() != b.len()`.
pub fn dot(a: &[f64], b: &[f64]) -> SoResult<f64> {
    linearspan::blas::dot(a, b).map_err(crate::map_error)
}

/// Compute the Euclidean inner product $\sum_i a_i b_i$ with IEEE-754 gradual underflow.
///
/// Matches [`dot`] on all normal-range, exact-cancellation, non-finite, and overflow inputs,
/// while accepting mathematically nonzero sums that underflow into binary64 subnormals or
/// `±0.0` instead of returning [`SoError::NumericalInstability`].
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `a.len() != b.len()`,
/// [`SoError::NonFiniteInput`] on non-finite entries, or
/// [`SoError::NumericalInstability`] if the exact inner product overflows `f64::MAX`.
#[inline]
pub fn dot_gradual(a: &[f64], b: &[f64]) -> SoResult<f64> {
    linearspan::dot_gradual(a, b).map_err(map_error)
}

/// Apply $y \leftarrow \beta y + \alpha A x$ in place with IEEE-754 gradual underflow.
///
/// Rejects non-finite matrix entries even when masked by `alpha == 0.0` or zero entries of `x`,
/// and fails closed on genuine overflow beyond `f64::MAX`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
/// [`SoError::NumericalInstability`].
pub fn gemv_gradual_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> SoResult<()> {
    if x.len() == a.ncols() && y.len() == a.nrows() && alpha.is_finite() && beta.is_finite() {
        if alpha == 0.0 || y.is_empty() {
            validate_finite_slice("x", x)?;
        }
        if alpha == 0.0 || y.is_empty() || x.contains(&0.0) {
            validate_finite_mat("a", a)?;
        }
    }
    linearspan::gemv_gradual_into(beta, y, alpha, a, x).map_err(map_error)
}

/// Apply $y \leftarrow \beta y + \alpha A^\top x$ in place with IEEE-754 gradual underflow.
///
/// Rejects non-finite matrix entries even when masked by `alpha == 0.0` or zero entries of `x`,
/// and fails closed on genuine overflow beyond `f64::MAX`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
/// [`SoError::NumericalInstability`].
pub fn gemv_t_gradual_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> SoResult<()> {
    if x.len() == a.nrows() && y.len() == a.ncols() && alpha.is_finite() && beta.is_finite() {
        if alpha == 0.0 || y.is_empty() {
            validate_finite_slice("x", x)?;
        }
        if alpha == 0.0 || y.is_empty() || x.contains(&0.0) {
            validate_finite_mat("a", a)?;
        }
    }
    linearspan::gemv_t_gradual_into(beta, y, alpha, a, x).map_err(map_error)
}

/// Compensated inner product with exact fixed-point replay on heavy cancellation or extreme scales.
#[inline]
pub fn compensated_dot(a: &[f64], b: &[f64]) -> SoResult<f64> {
    blas::compensated_dot(a, b).map_err(map_error)
}

/// Weighted inner product $\sum_i w_i x_i y_i$ with compensated accumulation and exact replay.
#[inline]
pub fn weighted_dot(x: &[f64], y: &[f64], w: &[f64]) -> SoResult<f64> {
    blas::weighted_dot(x, y, w).map_err(map_error)
}

/// Update `y` in place via $y \leftarrow \alpha x + y$.
#[inline]
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) -> SoResult<()> {
    blas::axpy(alpha, x, y).map_err(map_error)
}

/// Update `y` in place via $y \leftarrow x + \beta y$.
#[inline]
pub fn xpby(x: &[f64], beta: f64, y: &mut [f64]) -> SoResult<()> {
    blas::xpby(x, beta, y).map_err(map_error)
}

/// Rank-1 update $A \leftarrow A + \alpha x y^\top$ in place.
pub fn ger_into(alpha: f64, x: &[f64], y: &[f64], a: MatMut<'_, f64>) -> SoResult<()> {
    blas::ger_into(alpha, x, y, a).map_err(map_error)
}

/// Symmetric matrix-vector product $y \leftarrow \beta y + \alpha A x$ reading the lower triangle of `a_sym`.
pub fn symv_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a_sym: MatRef<'_, f64>,
    x: &[f64],
) -> SoResult<()> {
    blas::symv_into(beta, y, alpha, a_sym, x).map_err(map_error)
}

/// Symmetric rank-1 update $A \leftarrow \beta A + \alpha x x^\top$ in place.
pub fn syr_into(beta: f64, a: MatMut<'_, f64>, alpha: f64, x: &[f64]) -> SoResult<()> {
    blas::syr_into(beta, a, alpha, x).map_err(map_error)
}

/// Symmetric rank-2 update $A \leftarrow \beta A + \alpha (x y^\top + y x^\top)$ in place.
pub fn syr2_into(beta: f64, a: MatMut<'_, f64>, alpha: f64, x: &[f64], y: &[f64]) -> SoResult<()> {
    blas::syr2_into(beta, a, alpha, x, y).map_err(map_error)
}

/// Symmetric low-rank-plus-diagonal covariance matrix $\text{out} \leftarrow \operatorname{diag}(d) + \text{scale} \cdot B^\top B$.
pub fn syrk_plus_diag_into(
    out: MatMut<'_, f64>,
    diag: &[f64],
    scale: f64,
    b: MatRef<'_, f64>,
    ws: &mut Workspace,
) -> SoResult<()> {
    let par = auto_gemm_par(out.nrows(), out.ncols(), b.nrows());
    blas::syrk_plus_diag_into(out, diag, scale, b, par, ws).map_err(map_error)
}

/// Compensated matrix-vector product $y \leftarrow \beta y + \alpha A x$.
pub fn compensated_gemv_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> SoResult<()> {
    blas::compensated_gemv_into(beta, y, alpha, a, x).map_err(map_error)
}

/// Compensated transposed matrix-vector product $y \leftarrow \beta y + \alpha A^\top x$.
pub fn compensated_gemv_t_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> SoResult<()> {
    blas::compensated_gemv_t_into(beta, y, alpha, a, x).map_err(map_error)
}

/// Multiply $x \leftarrow L x$ in place for a lower triangular matrix `l`.
pub fn trmv_lower_in_place(l: MatRef<'_, f64>, x: &mut [f64]) -> SoResult<()> {
    blas::trmv_lower_in_place(l, x).map_err(map_error)
}

/// Multiply $x \leftarrow L^\top x$ in place for a lower triangular matrix `l`.
pub fn trmv_lower_t_in_place(l: MatRef<'_, f64>, x: &mut [f64]) -> SoResult<()> {
    blas::trmv_lower_t_in_place(l, x).map_err(map_error)
}

/// Multiply $Z \leftarrow L Z$ in place for a lower triangular matrix `l`.
pub fn trmm_lower_left_in_place(l: MatRef<'_, f64>, z: MatMut<'_, f64>) -> SoResult<()> {
    let par = auto_gemm_par(l.nrows(), z.ncols(), l.ncols());
    blas::trmm_lower_left_in_place(l, z, par, &mut Workspace::new()).map_err(map_error)
}

/// Multiply $Z \leftarrow Z L^\top$ in place for a lower triangular matrix `l`.
pub fn trmm_lower_t_right_in_place(l: MatRef<'_, f64>, z: MatMut<'_, f64>) -> SoResult<()> {
    let par = auto_gemm_par(z.nrows(), l.nrows(), l.ncols());
    blas::trmm_lower_t_right_in_place(l, z, par, &mut Workspace::new()).map_err(map_error)
}

/// Multiply $L_2 \leftarrow L_1 L_2$ in place for lower triangular matrices `l1` and `l2`.
pub fn trmm_lower_lower_in_place(l1: MatRef<'_, f64>, l2: MatMut<'_, f64>) -> SoResult<()> {
    let par = auto_gemm_par(l1.nrows(), l2.ncols(), l1.ncols());
    blas::trmm_lower_lower_in_place(l1, l2, par, &mut Workspace::new()).map_err(map_error)
}

/// Weighted Euclidean norm $\sqrt{\sum_i w_i v_i^2}$ for nonnegative weights.
pub fn weighted_l2_norm(values: &[f64], weights: &[f64]) -> SoResult<f64> {
    linearspan::weighted_l2_norm(values, weights).map_err(map_error)
}

/// Maximum absolute entry $\max_{i,j} |A_{ij}|$ of a finite matrix.
pub fn mat_max_abs(a: MatRef<'_, f64>) -> SoResult<f64> {
    linearspan::mat_max_abs(a).map_err(map_error)
}

/// Maximum symmetry discrepancy $\max_{i < j} |A_{ij} - A_{ji}|$ of a finite square matrix.
pub fn max_asymmetry(a: MatRef<'_, f64>) -> SoResult<f64> {
    linearspan::max_asymmetry(a).map_err(map_error)
}

/// Overflow-safe replicate-local Sterbenz anchor over active bounds `[active_min, active_max]`.
///
/// When all active values share one sign and satisfy `max / min <= 2` (equivalently
/// `max - min <= |min|`), subtracting the anchor is 0-ULP exact in IEEE-754 binary64
/// by Sterbenz's Lemma. Otherwise returns `0.0`.
#[inline]
#[must_use]
pub fn sterbenz_anchor(active_min: f64, active_max: f64) -> f64 {
    if active_min > 0.0 && (active_max - active_min) <= active_min {
        active_min
    } else if active_max < 0.0 && (active_max - active_min) <= -active_max {
        active_max
    } else {
        0.0
    }
}

/// Zero-copy symmetric $N \times N$ low-rank-plus-diagonal linear operator
/// $H = \alpha B^\top B + \operatorname{diag}(d)$ backed by LinearSpan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LowRankPlusDiag<'a>(linearspan::LowRankPlusDiag<'a>);

impl<'a> LowRankPlusDiag<'a> {
    /// Construct $H = \alpha B^\top B + \text{diag} \cdot I_N$ for a $T \times N$ factor `b`.
    pub fn with_scalar_diag(alpha: f64, b: MatRef<'a, f64>, diag: f64) -> SoResult<Self> {
        linearspan::LowRankPlusDiag::with_scalar_diag(alpha, b, diag)
            .map(Self)
            .map_err(map_error)
    }

    /// Construct $H = \alpha B^\top B + \operatorname{diag}(d)$ for a $T \times N$ factor `b`
    /// and coordinate-wise diagonal vector `diag` of length $N$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `diag.len() != b.ncols()`,
    /// [`SoError::InvalidInput`] on addressable size overflow, or [`SoError::NonFiniteInput`]
    /// if `alpha`, `diag`, or `b` contains `NaN` or infinite values.
    pub fn with_diag(alpha: f64, b: MatRef<'a, f64>, diag: &'a [f64]) -> SoResult<Self> {
        linearspan::LowRankPlusDiag::with_diag(alpha, b, diag)
            .map(Self)
            .map_err(map_error)
    }

    /// Operator dimension $N = B.\text{ncols}()$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.0.dim()
    }

    /// Low-rank factor row dimension $T = B.\text{nrows}()$.
    #[inline]
    #[must_use]
    pub const fn rank_dim(&self) -> usize {
        self.0.rank_dim()
    }

    /// Scalar multiplier $\alpha$ on $B^\top B$.
    #[inline]
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.0.alpha()
    }

    /// Borrowed $T \times N$ factor matrix $B$.
    #[inline]
    #[must_use]
    pub const fn factor(&self) -> MatRef<'a, f64> {
        self.0.factor()
    }

    /// Compute $y = (\alpha B^\top B + \operatorname{diag}(d)) v$.
    pub fn matvec(&self, v: &[f64]) -> SoResult<Col<f64>> {
        self.0.matvec(v).map_err(map_error)
    }

    /// Compute $v^\top (\alpha B^\top B + \operatorname{diag}(d)) v$ without allocating.
    pub fn quad_form(&self, v: &[f64]) -> SoResult<f64> {
        self.0.quad_form(v).map_err(map_error)
    }
}

/// Nearest normal power of two in log space, or one for an invalid scale.
#[must_use]
pub fn nearest_pow2_scale(val: f64) -> f64 {
    if !val.is_finite() || val <= 0.0 {
        return 1.0;
    }
    2.0_f64.powi((val.log2().round() as i32).clamp(-1022, 1023))
}

/// Compute vᵀ M v. Preserve the contribution of both triangles when
/// roundoff or a caller-provided covariance makes them unequal.
pub fn quad_form(v: &[f64], m: MatRef<'_, f64>) -> SoResult<f64> {
    if v.len() != m.nrows() || m.nrows() != m.ncols() {
        return blas::quad_form(v, m).map_err(map_error);
    }
    if (0..v.len()).any(|i| (0..i).any(|j| m[(i, j)] != m[(j, i)])) {
        validate_finite_mat("quadratic form", m)?;
        validate_finite_slice("v", v)?;
        return sum_triple_products(v.iter().enumerate().flat_map(|(j, &vj)| {
            v.iter()
                .enumerate()
                .map(move |(i, &vi)| [vi, m[(i, j)], vj])
        }));
    }
    blas::quad_form(v, m).map_err(map_error)
}

/// Average both triangles of a finite square matrix without overflowing.
pub fn symmetrize(m: &mut Mat<f64>) -> SoResult<()> {
    blas::symmetrize_in_place(m.as_mut()).map_err(map_error)
}

/// Shrink off-diagonal entries of a square matrix in place by `(1.0 - shrinkage)` while
/// preserving every diagonal entry bit-for-bit.
///
/// Validates finiteness and dimensions before mutating `mat`, so any error leaves `mat`
/// completely unmodified.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `mat` is not square, [`SoError::NonFiniteInput`]
/// if `shrinkage` or any entry of `mat` is `NaN` or infinite, or [`SoError::InvalidInput`] if
/// `shrinkage` lies outside `[0.0, 1.0]`.
pub fn shrink_off_diagonal_in_place(mut mat: MatMut<'_, f64>, shrinkage: f64) -> SoResult<()> {
    let n = mat.nrows();
    if n != mat.ncols() {
        return Err(SoError::DimensionMismatch {
            context: "shrink_off_diagonal_in_place (must be square)".to_owned(),
            expected: n,
            actual: mat.ncols(),
        });
    }
    if !shrinkage.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "shrinkage".to_owned(),
            index: 0,
        });
    }
    if !(0.0..=1.0).contains(&shrinkage) {
        return Err(SoError::InvalidInput(format!(
            "shrink_off_diagonal_in_place: shrinkage must lie in [0.0, 1.0], got {shrinkage}"
        )));
    }
    if n == 0 {
        return Ok(());
    }
    if n == 1 || shrinkage == 0.0 {
        validate_finite_mat("mat", mat.as_ref())?;
        return Ok(());
    }
    let mut diag = Vec::with_capacity(n);
    for i in 0..n {
        diag.push(mat[(i, i)]);
    }
    if shrinkage == 1.0 {
        validate_finite_mat("mat", mat.as_ref())?;
        mat.fill(0.0);
    } else {
        let keep = 1.0 - shrinkage;
        blas::mat_scal_in_place(keep, mat.reborrow_mut()).map_err(map_error)?;
    }
    for (i, d) in diag.into_iter().enumerate() {
        mat[(i, i)] = d;
    }
    Ok(())
}

/// Solve L X = B for an explicit lower triangular factor.
pub fn solve_lower_tri_mat(l: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let mut out = b.to_owned_mat();
    blas::trsm_lower_left_in_place(
        l,
        out.as_mut(),
        crate::auto_factor_par(l.nrows(), l.ncols()),
        &mut Workspace::new(),
    )
    .map_err(map_error)?;
    Ok(out)
}

/// Solve L x = b in caller storage.
pub fn solve_lower_in_place(l: MatRef<'_, f64>, b: &mut [f64]) -> SoResult<()> {
    blas::trsv_lower_in_place(l, b).map_err(map_error)
}

/// Solve Lᵀ x = b in caller storage.
pub fn solve_lower_transpose_in_place(l: MatRef<'_, f64>, b: &mut [f64]) -> SoResult<()> {
    blas::trsv_lower_t_in_place(l, b).map_err(map_error)
}

/// Solve R x = b in caller storage.
pub fn solve_upper_in_place(r: MatRef<'_, f64>, b: &mut [f64]) -> SoResult<()> {
    blas::trsv_upper_in_place(r, b).map_err(map_error)
}

/// Solve Rᵀ x = b in caller storage.
pub fn solve_upper_transpose_in_place(r: MatRef<'_, f64>, b: &mut [f64]) -> SoResult<()> {
    blas::trsv_upper_t_in_place(r, b).map_err(map_error)
}

#[cfg(test)]
const fn pow2_f64(exp: i32) -> f64 {
    f64::from_bits(((1023 + exp) as u64) << 52)
}

/// Compute the rank-1 outer product $a b^\top$.
pub fn outer_product(a: ColRef<'_, f64>, b: ColRef<'_, f64>) -> SoResult<Mat<f64>> {
    mat_mul_t(a.as_mat(), b.as_mat())
}

/// Compute the trace $\sum_i M_{ii}$ of a square matrix.
///
/// # Errors
///
/// Returns [`so_core::SoError::DimensionMismatch`] if `m` is not square.
pub fn trace(m: MatRef<'_, f64>) -> SoResult<f64> {
    blas::trace(m).map_err(map_error)
}

/// Inner product of selected columns, including columns of transposed views.
pub fn column_dot(a: MatRef<'_, f64>, i: usize, b: MatRef<'_, f64>, j: usize) -> SoResult<f64> {
    let x = a.col(i).map_err(map_error)?;
    let y = b.col(j).map_err(map_error)?;
    if let (Some(u), Some(v)) = (x.try_as_col_major_slice(), y.try_as_col_major_slice()) {
        return dot(u, v);
    }
    frobenius_inner(x, y)
}

/// Sum `A[i,j] B[i,j]` without allocating a product. For tr(AB), pass Bᵀ.
/// Replay at full product precision if a product overflows or the compensated
/// accumulator signals cancellation.
pub fn frobenius_inner(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<f64> {
    blas::frobenius_inner(a, b).map_err(map_error)
}

/// Overflow- and underflow-safe Frobenius norm $\|M\|_F = \sqrt{\sum_{i,j} M_{ij}^2}$.
pub fn frobenius_norm(m: MatRef<'_, f64>) -> SoResult<f64> {
    linearspan::frobenius_norm(m).map_err(map_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use linearspan::Col;
    use so_core::SoError;

    #[test]
    fn exact_triples_cancel_overflowing_terms_before_rounding() {
        let tiny = f64::from_bits(1);
        let terms = [[f64::MAX, 2., 1.], [tiny, 0.5, 2.], [-f64::MAX, 1., 2.]];
        assert_eq!(sum_triple_products(terms).unwrap(), tiny);
        for term in [[f64::MAX, 2., 1.], [tiny, 0.5, 1.]] {
            assert!(matches!(
                sum_triple_products([term]),
                Err(SoError::NumericalInstability(_))
            ));
        }
        assert!(matches!(
            sum_triple_products([[0., f64::NAN, 1.]]),
            Err(SoError::NonFiniteInput { .. })
        ));
    }

    #[test]
    fn transposed_products_preserve_rectangular_layout_and_reject_truncation() {
        let a = mat_ref_row_major(&[1., 2., 3., 4., 5., 6.], 2, 3).unwrap();
        let b = mat_ref_col_major(&[1., -1., 2., 0.], 2, 2).unwrap();
        let left = mat_mul(a.transpose(), b).unwrap();
        let right = mat_mul_t(b.transpose(), a.transpose()).unwrap();
        assert_eq!(mat_to_row_major(left.as_ref()), [-3., 2., -3., 4., -3., 6.]);
        assert_eq!(right.as_ref(), left.as_ref().transpose());
        let mut out = [f64::NAN; 3];
        mat_vec_mul_into(a.transpose(), &[1., -1.], &mut out).unwrap();
        assert_eq!(out, [-3.; 3]);
        assert_eq!(mat_vec_mul(a.transpose(), &[1., -1.]).unwrap(), out);
        assert!(matches!(
            mat_vec_mul(a, &[1., f64::INFINITY, 2.]),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
        for v in [&[1.][..], &[1., 2., 3.]] {
            assert!(matches!(
                mat_vec_mul(a.transpose(), v),
                Err(SoError::DimensionMismatch { .. })
            ));
        }
        assert!(matches!(
            mat_mul_t(a, b),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            mat_vec_mul_into(a, &[1., 2., 3.], &mut out),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert_eq!(out, [-3.; 3]);
    }

    #[test]
    fn scalar_gemm_checks_both_operands_and_inner_dimensions() {
        let a = mat_ref_row_major(&[-2.], 1, 1).unwrap();
        let zero = mat_ref_row_major(&[0.], 1, 1).unwrap();
        let bad = mat_ref_row_major(&[f64::NAN], 1, 1).unwrap();
        assert_eq!(mat_mul_t(a, a).unwrap()[(0, 0)], 4.);
        for result in [mat_mul(zero, bad), mat_mul(bad, zero)] {
            assert!(matches!(
                result,
                Err(SoError::NonFiniteInput { index: 0, .. })
            ));
        }
        let col = mat_ref_col_major(&[1., 2.], 2, 1).unwrap();
        for result in [mat_mul(a, col), mat_mul(col.transpose(), a)] {
            assert!(matches!(result, Err(SoError::DimensionMismatch { .. })));
        }
    }

    #[test]
    fn overflowing_gemm_terms_must_not_leak_nan_after_cancellation() {
        // LinearSpan #3. Both terms overflow in ordinary arithmetic, but
        // an exact product accumulator can recover the true sum.
        let a = mat_ref_row_major(&[f64::MAX, f64::MAX], 1, 2).unwrap();
        let b = mat_ref_col_major(&[2., -2.], 2, 1).unwrap();
        match mat_mul(a, b) {
            Ok(out) => assert_eq!(mat_to_row_major(out.as_ref()), [0.]),
            Err(err) => assert!(matches!(err, SoError::NumericalInstability(_))),
        }
    }

    #[test]
    fn checked_products_reject_masked_nan_and_overflow() {
        let a = mat_ref_row_major(&[1., f64::NAN, 2., 0.], 2, 2).unwrap();
        let large = mat_ref_row_major(&[f64::MAX], 1, 1).unwrap();
        let two = mat_ref_row_major(&[2.], 1, 1).unwrap();
        for product in [
            mat_mul(large, two),
            crate::kronecker(large, two),
            crate::khatri_rao(large, two),
            gram_xtx(large),
            gram_xtwx(large, &[1.]),
        ] {
            assert!(matches!(product, Err(SoError::NumericalInstability(_))));
        }
        let v = [1., -0.];
        let mut out = [42., 13.];
        assert!(matches!(
            mat_vec_mul(a, &v),
            Err(SoError::NonFiniteInput { index: 2, .. })
        ));
        assert!(matches!(
            mat_vec_mul_into(a, &v, &mut out),
            Err(SoError::NonFiniteInput { index: 2, .. })
        ));
        assert_eq!(out, [42., 13.]);
        assert!(matches!(
            outer_product(col_ref_from_slice(&[f64::NAN]), col_ref_from_slice(&[0.])),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            outer_product(col_ref_from_slice(&[f64::MAX]), col_ref_from_slice(&[2.])),
            Err(SoError::NumericalInstability(_))
        ));
    }

    #[test]
    fn views_and_roundtrips_work() {
        let row_data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let row_view = mat_ref_row_major(&row_data, 2, 3).unwrap();
        assert_eq!(row_view[(0, 0)], 1.0);
        assert_eq!(row_view[(0, 2)], 3.0);
        assert_eq!(row_view[(1, 0)], 4.0);
        assert_eq!(row_view[(1, 2)], 6.0);

        let owned = mat_from_row_major(&row_data, 2, 3).unwrap();
        assert_eq!(mat_to_row_major(owned.as_ref()), row_data);

        let col_data = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
        let col_view = mat_ref_col_major(&col_data, 2, 3).unwrap();
        assert_eq!(col_view, owned.as_ref());

        let c = col_ref_from_slice(&[7.0, 8.0, 9.0]);
        assert_eq!(col_to_vec(c), vec![7.0, 8.0, 9.0]);
    }

    #[test]
    fn finite_and_dimension_validation_catch_errors() {
        assert!(matches!(
            mat_ref_row_major(&[1.0, 2.0, 3.0], 2, 2),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            mat_from_row_major(&[1.0, f64::NAN, 3.0, 4.0], 2, 2),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
        let bad = mat_ref_col_major(&[1.0, 2.0, f64::INFINITY, 4.0], 2, 2).unwrap();
        assert!(matches!(
            validate_finite_mat("bad", bad),
            Err(SoError::NonFiniteInput { index: 2, .. })
        ));
    }

    #[test]
    fn reuse_weighted_gram_across_signed_weights_and_strides() -> SoResult<()> {
        let a = mat_ref_row_major(&[1., 2., 3., 4., 5., 6.], 2, 3)?;
        let mut ws = ProductWorkspace::default();
        let mut out = Mat::zeros(2, 2);
        ws.weighted_into(&mut out, a.transpose(), &[1., 0., -1.])?;
        assert_eq!(mat_to_row_major(out.as_ref()), [-8., -14., -14., -20.]);
        ws.weighted_into(&mut out, a.transpose(), &[0., 1., 0.])?;
        assert_eq!(mat_to_row_major(out.as_ref()), [4., 10., 10., 25.]);
        assert!(ws.weighted_into(&mut out, a.transpose(), &[1.]).is_err());
        Ok(())
    }

    #[test]
    fn frobenius_inner_respects_strides_and_replays_overflow() -> SoResult<()> {
        let a = mat_ref_row_major(&[1., 2., 3., 4., 5., 6.], 2, 3)?;
        let b = mat_ref_row_major(&[1., 2., 3., 4., 5., 6.], 3, 2)?;
        assert_eq!(frobenius_inner(a, b.transpose())?, 86.);
        assert_eq!(column_dot(a, 1, a, 2)?, 36.);
        assert_eq!(column_dot(a.transpose(), 0, a.transpose(), 1)?, 32.);
        assert!(column_dot(a, 3, a, 1).is_err());
        assert!(frobenius_inner(a, b).is_err());
        let x = mat_ref_row_major(&[f64::MAX, 1., -f64::MAX], 3, 1)?;
        let y = mat_ref_row_major(&[2., 1., 2.], 3, 1)?;
        assert_eq!(frobenius_inner(x, y)?, 1.);
        Ok(())
    }

    #[test]
    fn rank_one_panel_checks_masked_inputs_and_preserves_sentinels() -> SoResult<()> {
        let x = mat_ref_col_major(&[1., 2.], 2, 1)?;
        let y = mat_ref_row_major(&[3., 4.], 1, 2)?;
        let mut out = Mat::from_fn(4, 2, |_, _| 10.);
        let mut ws = ProductWorkspace::default();
        ws.mul_into(
            1.,
            out.as_mut().subrows_mut(1, 2).map_err(map_error)?,
            -1.,
            x,
            y,
        )?;
        assert_eq!(
            mat_to_row_major(out.as_ref()),
            [10., 10., 7., 6., 4., 2., 10., 10.]
        );
        let mut v = [10., 10.];
        mat_vec_update(1., &mut v, -1., x, &[3.])?;
        assert_eq!(v, [7., 4.]);
        let bad = mat_ref_col_major(&[f64::NAN, 0.], 2, 1)?;
        assert!(mat_vec_update(1., &mut v, 1., bad, &[0.]).is_err());
        assert!(mat_vec_update(1., &mut v, 0., x, &[f64::NAN]).is_err());
        assert!(
            ws.mul_into(
                1.,
                out.as_mut().subrows_mut(1, 2).map_err(map_error)?,
                1.,
                bad,
                mat_ref_row_major(&[0., 0.], 1, 2)?
            )
            .is_err()
        );
        assert!(mat_vec_update(1., &mut v, 1., x, &[f64::MAX]).is_err());
        Ok(())
    }

    #[test]
    fn matrix_product_overwrites_or_accumulates_in_place() -> SoResult<()> {
        let x = mat_ref_row_major(&[1., 2., 3., 4.], 2, 2)?;
        let mut out = Mat::identity(2, 2);
        mat_mul_into(1., &mut out, x, x.transpose())?;
        assert_eq!(mat_to_row_major(out.as_ref()), [6., 11., 11., 26.]);
        mat_mul_into(0., &mut out, x.transpose(), x)?;
        assert_eq!(mat_to_row_major(out.as_ref()), [10., 14., 14., 20.]);
        Ok(())
    }

    #[test]
    fn compensated_contrasts_and_checked_elementwise_products() -> SoResult<()> {
        assert_eq!(compensated_dot(&[1e20, 1., -1e20], &[1.; 3])?, 1.);
        assert!(compensated_dot(&[1.], &[]).is_err());
        assert!(compensated_dot(&[f64::MAX], &[2.]).is_err());
        assert!(inf_norm(&[1., f64::NAN, 2.]).is_nan());
        let a = Mat::from_fn(2, 1, |_, _| f64::MAX);
        assert!(mat_add(a.as_ref(), a.as_ref()).is_err());
        assert!(mat_sub(a.as_ref(), a.as_ref().transpose()).is_err());
        assert_eq!(mat_sub(a.as_ref(), a.as_ref())?[(1, 0)], 0.);
        Ok(())
    }

    #[test]
    fn gram_dot_norm_outer_trace_match_exact_math() {
        let x = mat_from_row_major(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2).unwrap();
        let g = gram_xtx(x.as_ref()).unwrap();
        assert!((g[(0, 0)] - 35.0).abs() < 1e-12);
        assert!((g[(0, 1)] - 44.0).abs() < 1e-12);
        assert_eq!(g[(0, 1)], g[(1, 0)]);
        assert!((g[(1, 1)] - 56.0).abs() < 1e-12);

        let w = [2.0, 0.5, 3.0];
        let gw = gram_xtwx(x.as_ref(), &w).unwrap();
        let expected_00 = 2.0 * 1.0 + 0.5 * 9.0 + 3.0 * 25.0;
        let expected_01 = 2.0 * 2.0 + 0.5 * 12.0 + 3.0 * 30.0;
        let expected_11 = 2.0 * 4.0 + 0.5 * 16.0 + 3.0 * 36.0;
        assert!((gw[(0, 0)] - expected_00).abs() < 1e-12);
        assert!((gw[(0, 1)] - expected_01).abs() < 1e-12);
        assert_eq!(gw[(0, 1)], gw[(1, 0)]);
        assert!((gw[(1, 1)] - expected_11).abs() < 1e-12);

        assert!(
            (dot(&[1.0, 2.0, 3.0, 4.0, 5.0], &[2.0, -1.0, 0.5, 3.0, 1.0]).unwrap() - 18.5).abs()
                < 1e-12
        );
        assert!((l2_norm(&[3.0, 4.0]) - 5.0).abs() < 1e-14);
        assert_eq!(l2_norm(&[]), 0.0);
        assert_eq!(l2_norm(&[0.0, -0.0]), 0.0);
        assert!((l2_norm(&[1e200, -1e200]) / (2.0_f64.sqrt() * 1e200) - 1.0).abs() < 1e-14);
        assert!((l2_norm(&[1e-200, -1e-200]) / (2.0_f64.sqrt() * 1e-200) - 1.0).abs() < 1e-14);
        assert!((l2_norm(&[1e-320, -1e-320]) / (2.0_f64.sqrt() * 1e-320) - 1.0).abs() < 1e-3);
        // Minimum positive subnormal matches `f64::hypot` bit-for-bit.
        let min_sub = f64::from_bits(1);
        assert_eq!(l2_norm(&[min_sub, min_sub]), min_sub.hypot(min_sub));
        assert_eq!(l2_norm(&[min_sub, min_sub, min_sub]), f64::from_bits(2));
        // Exact boundary near f64::MAX: representable norm matches `f64::hypot` (f64::MAX)
        // without spurious overflow, while genuine overflows still return +inf.
        let bx = 1.447_252_578_929_594e308_f64;
        let by = 1.066_377_315_921_873_6e308_f64;
        assert_eq!(l2_norm(&[bx, by]), f64::MAX);
        assert_eq!(l2_norm(&[bx, by]), bx.hypot(by));
        let b_below = pow2_f64(997);
        let b_above = pow2_f64(998);
        assert_eq!(l2_norm(&[f64::MAX, b_below]), f64::MAX.hypot(b_below));
        assert!(l2_norm(&[f64::MAX, b_above]).is_infinite());
        assert!((l2_norm(&[1e308, 1e308]) / (2.0_f64.sqrt() * 1e308) - 1.0).abs() < 1e-14);
        assert!(l2_norm(&[1.5e308, 1.5e308]).is_infinite());
        assert!(l2_norm(&[1.0, f64::NAN]).is_nan());
        assert!(l2_norm(&[1.0, f64::NEG_INFINITY]).is_infinite());
        assert!((frobenius_norm(x.as_ref()).unwrap() - 91.0_f64.sqrt()).abs() < 1e-13);

        let a = Col::from_fn(2, |i| (i + 1) as f64);
        let b = Col::from_fn(3, |j| (j + 2) as f64);
        let op = outer_product(a.as_ref(), b.as_ref()).unwrap();
        assert_eq!(op.shape(), (2, 3));
        assert_eq!(op[(1, 2)], 8.0);

        let sq = mat_from_row_major(&[2.0, 1.0, 3.0, 5.0], 2, 2).unwrap();
        assert!((trace(sq.as_ref()).unwrap() - 7.0).abs() < 1e-14);
        assert!(matches!(
            trace(x.as_ref()),
            Err(SoError::DimensionMismatch { .. })
        ));

        // symmetrize_in_place must avoid overflow near f64::MAX and flush at min subnormal.
        let mut huge_sym = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 1) => 1.2e308,
            (1, 0) => 1.4e308,
            _ => 0.0,
        });
        blas::symmetrize_in_place(huge_sym.as_mut()).unwrap();
        assert_eq!(huge_sym[(0, 1)], huge_sym[(1, 0)]);
        assert!(((huge_sym[(0, 1)] - 1.3e308) / 1.3e308).abs() < 1e-15);

        let mut sub_sym = Mat::from_fn(2, 2, |i, j| if i == j { 0.0 } else { min_sub });
        blas::symmetrize_in_place(sub_sym.as_mut()).unwrap();
        assert_eq!(sub_sym[(0, 1)], min_sub);
        assert_eq!(sub_sym[(1, 0)], min_sub);
    }

    #[test]
    fn blas_and_matrix_ops_wrappers_match_exact_math() -> SoResult<()> {
        let mut y = [1.0, 2.0, 3.0];
        axpy(2.0, &[3.0, -1.0, 0.5], &mut y)?;
        assert_eq!(y, [7.0, 0.0, 4.0]);
        scal(0.5, &mut y);
        assert_eq!(y, [3.5, 0.0, 2.0]);
        xpby(&[1.0, 2.0, 3.0], 2.0, &mut y)?;
        assert_eq!(y, [8.0, 2.0, 7.0]);
        assert!(axpy(1.0, &[1.0], &mut y).is_err());

        assert_eq!(
            weighted_dot(&[1e20, 1.0, -1e20], &[1.0; 3], &[2.0, 3.5, 2.0])?,
            3.5
        );
        assert!(
            (weighted_l2_norm(&[3.0, 4.0], &[4.0, 9.0])? - (36.0_f64 + 144.0).sqrt()).abs() < 1e-14
        );

        let mut acc = L2NormAccumulator::new();
        acc.add(3e200);
        acc.add_slice(&[-4e200]);
        assert_eq!(acc.finish(), l2_norm(&[3e200, -4e200]));

        let mut a = Mat::zeros(2, 2);
        ger_into(2.0, &[1.0, 3.0], &[2.0, -1.0], a.as_mut())?;
        assert_eq!(mat_to_row_major(a.as_ref()), [4.0, -2.0, 12.0, -6.0]);

        let mut sym = mat_from_row_major(&[2.0, 1.0, 1.0, 3.0], 2, 2)?;
        let mut out_v = [0.0; 2];
        symv_into(0.0, &mut out_v, 1.0, sym.as_ref(), &[1.0, -2.0])?;
        assert_eq!(out_v, [0.0, -5.0]);
        syr_into(1.0, sym.as_mut(), 2.0, &[1.0, 2.0])?;
        assert_eq!(mat_to_row_major(sym.as_ref()), [4.0, 5.0, 5.0, 11.0]);
        syr2_into(1.0, sym.as_mut(), 0.5, &[2.0, 0.0], &[0.0, 3.0])?;
        assert_eq!(mat_to_row_major(sym.as_ref()), [4.0, 8.0, 8.0, 11.0]);

        let b_fac = mat_from_row_major(&[1.0, 2.0, -1.0, 0.0], 2, 2)?;
        let mut cov = Mat::zeros(2, 2);
        let mut ws = Workspace::new();
        syrk_plus_diag_into(cov.as_mut(), &[1.0, 3.0], 0.5, b_fac.as_ref(), &mut ws)?;
        assert_eq!(mat_to_row_major(cov.as_ref()), [2.0, 1.0, 1.0, 5.0]);

        let mut cg = [0.0; 2];
        let mut cgt = [0.0; 2];
        compensated_gemv_into(0.0, &mut cg, 1.0, b_fac.as_ref(), &[1.0, 1.0])?;
        compensated_gemv_t_into(0.0, &mut cgt, 1.0, b_fac.as_ref(), &[1.0, 1.0])?;
        assert_eq!(cg, [3.0, -1.0]);
        assert_eq!(cgt, [0.0, 2.0]);

        let l = mat_from_row_major(&[2.0, 0.0, 3.0, 4.0], 2, 2)?;
        let mut x_tri = [1.0, 2.0];
        trmv_lower_in_place(l.as_ref(), &mut x_tri)?;
        assert_eq!(x_tri, [2.0, 11.0]);
        solve_lower_in_place(l.as_ref(), &mut x_tri)?;
        assert!((x_tri[0] - 1.0).abs() < 1e-14 && (x_tri[1] - 2.0).abs() < 1e-14);
        trmv_lower_t_in_place(l.as_ref(), &mut x_tri)?;
        assert_eq!(x_tri, [8.0, 8.0]);
        solve_lower_transpose_in_place(l.as_ref(), &mut x_tri)?;
        assert!((x_tri[0] - 1.0).abs() < 1e-14 && (x_tri[1] - 2.0).abs() < 1e-14);

        let mut z = mat_from_row_major(&[1.0, 2.0, 3.0, 4.0], 2, 2)?;
        trmm_lower_left_in_place(l.as_ref(), z.as_mut())?;
        trmm_lower_t_right_in_place(l.as_ref(), z.as_mut())?;
        assert_eq!(mat_to_row_major(z.as_ref()), [4.0, 22.0, 30.0, 133.0]);
        let mut l2 = l.clone();
        trmm_lower_lower_in_place(l.as_ref(), l2.as_mut())?;
        assert_eq!(mat_to_row_major(l2.as_ref()), [4.0, 0.0, 18.0, 16.0]);

        let mut m = mat_from_row_major(&[1.0, 99.0, -3.5, 2.0], 2, 2)?;
        assert_eq!(mat_max_abs(m.as_ref())?, 99.0);
        assert_eq!(max_asymmetry(m.as_ref())?, 102.5);
        mirror_lower_to_upper_in_place(m.as_mut())?;
        assert_eq!(max_asymmetry(m.as_ref())?, 0.0);
        assert_eq!(m[(0, 1)], -3.5);
        mat_scal_in_place(2.0, m.as_mut())?;
        mat_axpy_in_place(-1.0, l.as_ref(), m.as_mut())?;
        assert_eq!(mat_to_row_major(m.as_ref()), [0.0, -7.0, -10.0, 0.0]);

        assert_eq!(pow2_exponent(6.0), 2);
        assert_eq!(scale_by_pow2_exp(1.5, 3), 12.0);
        let (hi, lo) = two_prod(1.0 + f64::EPSILON, 1.0 + f64::EPSILON);
        assert_eq!(hi, 1.0 + 2.0 * f64::EPSILON);
        assert_eq!(lo, f64::EPSILON * f64::EPSILON);
        Ok(())
    }

    #[test]
    fn low_rank_plus_diag_and_sterbenz_anchor_contracts() -> SoResult<()> {
        let b_raw = [1.0, 2.0, -1.0, 0.0, 1.0, 2.0];
        let b = mat_from_row_major(&b_raw, 2, 3)?;
        let b_rm = mat_ref_row_major(&b_raw, 2, 3)?;
        let op = LowRankPlusDiag::with_scalar_diag(0.5, b.as_ref(), 2.0)?;
        assert_eq!(op.dim(), 3);
        assert_eq!(op.rank_dim(), 2);
        assert_eq!(op.alpha(), 0.5);
        assert_eq!(op.factor().shape(), (2, 3));

        let v = [2.0, -1.0, 1.0];
        let y_col = op.matvec(&v)?;
        assert_eq!(y_col.as_slice(), &[3.5, -2.5, 3.5]);
        assert!((op.quad_form(&v)? - 13.0).abs() <= 1e-14);
        assert!(matches!(
            op.matvec(&[1.0, 2.0]),
            Err(SoError::DimensionMismatch { .. })
        ));

        // Vector diagonal: H = 0.5 * B^T B + diag([1.0, 2.0, 3.0]), both ColMajor & RowMajor.
        let diag = [1.0, 2.0, 3.0];
        let op_cm = LowRankPlusDiag::with_diag(0.5, b.as_ref(), &diag)?;
        let op_rm = LowRankPlusDiag::with_diag(0.5, b_rm, &diag)?;
        assert_eq!(op_cm.dim(), 3);
        assert_eq!(op_cm.rank_dim(), 2);
        assert_eq!(op_rm.dim(), 3);
        assert_eq!(op_rm.rank_dim(), 2);
        let y_vec_cm = op_cm.matvec(&v)?;
        let y_vec_rm = op_rm.matvec(&v)?;
        assert_eq!(y_vec_cm.as_slice(), &[1.5, -2.5, 4.5]);
        assert_eq!(y_vec_rm.as_slice(), y_vec_cm.as_slice());
        assert!((op_cm.quad_form(&v)? - 10.0).abs() <= 1e-14);
        assert!((op_rm.quad_form(&v)? - 10.0).abs() <= 1e-14);

        // Zero-rank (T = 0) factor matrix.
        let b_empty = mat_ref_col_major(&[], 0, 3)?;
        let op_zero_rank = LowRankPlusDiag::with_diag(1.5, b_empty, &diag)?;
        assert_eq!(op_zero_rank.dim(), 3);
        assert_eq!(op_zero_rank.rank_dim(), 0);
        assert_eq!(op_zero_rank.matvec(&v)?.as_slice(), &[2.0, -2.0, 3.0]);
        assert!((op_zero_rank.quad_form(&v)? - 9.0).abs() <= 1e-14);

        // Validation: diag length mismatch & non-finite inputs.
        assert!(matches!(
            LowRankPlusDiag::with_diag(0.5, b.as_ref(), &[1.0, 2.0]),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            LowRankPlusDiag::with_diag(f64::NAN, b.as_ref(), &diag),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            LowRankPlusDiag::with_diag(0.5, b.as_ref(), &[1.0, f64::INFINITY, 3.0]),
            Err(SoError::NonFiniteInput { .. })
        ));

        // Sterbenz anchor: exact when same sign and max / min <= 2; zero otherwise.
        assert_eq!(sterbenz_anchor(100.0, 150.0), 100.0);
        assert_eq!(sterbenz_anchor(100.0, 200.0), 100.0);
        assert_eq!(sterbenz_anchor(100.0, 200.1), 0.0);
        assert_eq!(sterbenz_anchor(-200.0, -100.0), -100.0);
        assert_eq!(sterbenz_anchor(-200.1, -100.0), 0.0);
        assert_eq!(sterbenz_anchor(-1.0, 1.0), 0.0);
        assert_eq!(sterbenz_anchor(0.0, 1.0), 0.0);
        Ok(())
    }

    #[test]
    fn shrink_off_diagonal_in_place_layouts_boundaries_and_atomic_errors() -> SoResult<()> {
        let raw = [4.0, 1.2, -0.8, 1.2, 9.0, 2.4, -0.8, 2.4, 16.0];
        let mut cm = mat_from_row_major(&raw, 3, 3)?;
        let mut rm_buf = raw;
        let rm_mut = MatMut::from_row_major_slice_mut(&mut rm_buf, 3, 3).map_err(map_error)?;

        shrink_off_diagonal_in_place(cm.as_mut(), 0.25)?;
        shrink_off_diagonal_in_place(rm_mut, 0.25)?;
        assert_eq!(mat_to_row_major(cm.as_ref()), rm_buf);
        for i in 0..3 {
            assert_eq!(cm[(i, i)].to_bits(), raw[i * 3 + i].to_bits());
            for j in 0..3 {
                if i != j {
                    assert!((cm[(i, j)] - 0.75 * raw[i * 3 + j]).abs() <= 1e-15);
                }
            }
        }

        // shrinkage = 0.0 is a bitwise no-op; shrinkage = 1.0 zeroes off-diagonals exactly.
        let snap = mat_to_row_major(cm.as_ref());
        shrink_off_diagonal_in_place(cm.as_mut(), 0.0)?;
        assert_eq!(mat_to_row_major(cm.as_ref()), snap);
        shrink_off_diagonal_in_place(cm.as_mut(), 1.0)?;
        for i in 0..3 {
            assert_eq!(cm[(i, i)].to_bits(), raw[i * 3 + i].to_bits());
            for j in 0..3 {
                if i != j {
                    assert_eq!(cm[(i, j)].to_bits(), 0.0_f64.to_bits());
                }
            }
        }

        // Empty 0x0 and 1x1 matrices succeed cleanly.
        let mut empty_buf: [f64; 0] = [];
        let empty_mut =
            MatMut::from_col_major_slice_mut(&mut empty_buf, 0, 0).map_err(map_error)?;
        shrink_off_diagonal_in_place(empty_mut, 0.5)?;
        let mut one_mat = mat_from_row_major(&[7.5], 1, 1)?;
        shrink_off_diagonal_in_place(one_mat.as_mut(), 0.5)?;
        assert_eq!(one_mat[(0, 0)], 7.5);

        // Non-square, out-of-range shrinkage, non-finite shrinkage, and non-finite matrix
        // must fail atomically without modifying input entries.
        let mut rect = mat_from_row_major(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)?;
        assert!(matches!(
            shrink_off_diagonal_in_place(rect.as_mut(), 0.5),
            Err(SoError::DimensionMismatch { .. })
        ));
        let mut m = mat_from_row_major(&raw, 3, 3)?;
        for bad in [-0.01, 1.01, -1.0] {
            assert!(matches!(
                shrink_off_diagonal_in_place(m.as_mut(), bad),
                Err(SoError::InvalidInput(_))
            ));
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                shrink_off_diagonal_in_place(m.as_mut(), bad),
                Err(SoError::NonFiniteInput { .. })
            ));
        }
        assert_eq!(mat_to_row_major(m.as_ref()), raw);

        let mut bad_m = mat_from_row_major(&raw, 3, 3)?;
        bad_m[(2, 1)] = f64::NAN;
        assert!(matches!(
            shrink_off_diagonal_in_place(bad_m.as_mut(), 0.5),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert_eq!(bad_m[(0, 1)], raw[1]);
        assert_eq!(bad_m[(1, 0)], raw[3]);
        Ok(())
    }

    #[test]
    fn mat_to_row_major_handles_empty_tiled_strided_row_major_and_nonfinite() -> SoResult<()> {
        // 1. Empty shapes return empty Vec without error.
        for (r, c) in [(0, 0), (0, 5), (5, 0)] {
            let empty = mat_ref_col_major(&[], r, c)?;
            assert!(mat_to_row_major(empty).is_empty());
        }

        // 2. Column-major owned matrices crossing 4x4 tile and 128-column strip boundaries.
        for &(nrows, ncols) in &[(1, 1), (1, 7), (7, 1), (5, 7), (13, 19), (133, 131)] {
            let m = Mat::from_fn(nrows, ncols, |i, j| (i * 1000 + j) as f64 * 0.25 - 3.5);
            let rm = mat_to_row_major(m.as_ref());
            assert_eq!(rm.len(), nrows * ncols);
            for i in 0..nrows {
                for j in 0..ncols {
                    assert_eq!(rm[i * ncols + j], m[(i, j)]);
                }
            }
        }

        // 3. Strided column-major subview, contiguous row-major fast path, and transposed view.
        let big = Mat::from_fn(25, 30, |i, j| (i as f64) * 100.0 + (j as f64));
        let sub = big
            .as_ref()
            .subrows(3, 17)
            .map_err(map_error)?
            .subcols(5, 19)
            .map_err(map_error)?;
        let sub_rm = mat_to_row_major(sub);
        assert_eq!(sub_rm.len(), 17 * 19);
        for i in 0..17 {
            for j in 0..19 {
                assert_eq!(sub_rm[i * 19 + j], big[(i + 3, j + 5)]);
            }
        }

        let row_src = [1.5, -2.5, 3.25, 4.0, -5.5, 6.75];
        let row_view = mat_ref_row_major(&row_src, 2, 3)?;
        assert_eq!(mat_to_row_major(row_view), row_src);
        assert_eq!(
            mat_to_row_major(row_view.transpose()),
            [1.5, 4.0, -2.5, -5.5, 3.25, 6.75]
        );

        // 4. Non-finite entries are copied without panicking or losing bit patterns.
        let special = mat_ref_col_major(&[1.0, f64::INFINITY, f64::NAN, f64::NEG_INFINITY], 2, 2)?;
        let special_rm = mat_to_row_major(special);
        assert_eq!(special_rm[0], 1.0);
        assert!(special_rm[1].is_nan());
        assert_eq!(special_rm[2], f64::INFINITY);
        assert_eq!(special_rm[3], f64::NEG_INFINITY);
        Ok(())
    }

    #[test]
    fn prevalidated_mat_matches_checked_gemv_bit_for_bit_and_guards_extremes() {
        let nrows = 17;
        let ncols = 11;
        let raw_rm: Vec<f64> = (0..nrows * ncols)
            .map(|k| ((k % 19) as f64 - 9.0) * 0.375)
            .collect();
        let raw_cm: Vec<f64> = (0..ncols)
            .flat_map(|j| {
                let row_ref = raw_rm.as_slice();
                (0..nrows).map(move |i| row_ref[i * ncols + j])
            })
            .collect();

        let pm_rm = PrevalidatedMat::from_row_major(raw_rm.clone(), nrows, ncols).unwrap();
        let pm_cm = PrevalidatedMat::from_col_major(raw_cm.clone(), nrows, ncols).unwrap();
        assert!(pm_rm.is_ordinary());
        assert!(pm_cm.is_ordinary());

        let v: Vec<f64> = (0..ncols).map(|j| 0.5 * (j as f64) - 2.25).collect();
        let w: Vec<f64> = (0..nrows).map(|i| -0.25 * (i as f64) + 1.5).collect();

        for (pm, view) in [
            (&pm_rm, mat_ref_row_major(&raw_rm, nrows, ncols).unwrap()),
            (&pm_cm, mat_ref_col_major(&raw_cm, nrows, ncols).unwrap()),
        ] {
            // Forward beta=0, alpha=1: 0-ULP parity with mat_vec_mul_into.
            let mut got = vec![f64::NAN; nrows];
            let mut ref_out = vec![f64::NAN; nrows];
            pm.mat_vec_mul_into(&v, &mut got).unwrap();
            mat_vec_mul_into(view, &v, &mut ref_out).unwrap();
            for (g, r) in got.iter().zip(ref_out.iter()) {
                assert_eq!(g.to_bits(), r.to_bits());
            }

            // Transposed update beta=0.75, alpha=-1.25: 0-ULP parity with mat_vec_update.
            let mut got_t: Vec<f64> = (0..ncols).map(|j| (j as f64) * 0.1).collect();
            let mut ref_t = got_t.clone();
            pm.mat_vec_t_update(0.75, &mut got_t, -1.25, &w).unwrap();
            mat_vec_update(0.75, &mut ref_t, -1.25, view.transpose(), &w).unwrap();
            for (g, r) in got_t.iter().zip(ref_t.iter()) {
                assert_eq!(g.to_bits(), r.to_bits());
            }
        }

        // Rejects NaN/Inf at construction (canonical col-major index `col * nrows + row`) and at call time.
        let mut bad = raw_rm.clone();
        bad[5] = f64::NAN;
        assert!(matches!(
            PrevalidatedMat::from_row_major(bad, nrows, ncols),
            Err(SoError::NonFiniteInput { index, .. }) if index == 5 * nrows
        ));
        let mut bad_v = v.clone();
        bad_v[3] = f64::INFINITY;
        let mut out = vec![0.0; nrows];
        assert!(matches!(
            pm_rm.mat_vec_mul_into(&bad_v, &mut out),
            Err(SoError::NonFiniteInput { index: 3, .. })
        ));

        // Non-ordinary extreme matrix falls back cleanly to exact checked GEMV.
        let ext = PrevalidatedMat::from_row_major(vec![1e200, 1e-200, 1.0, 2.0], 2, 2).unwrap();
        assert!(!ext.is_ordinary());
        let mut ext_out = [0.0; 2];
        ext.mat_vec_mul_into(&[1e-200, 1e200], &mut ext_out)
            .unwrap();
        assert!((ext_out[0] - 2.0).abs() < 1e-14);

        // Gradual underflow permits tiny subnormal products to flush to 0.0 while rejecting overflow.
        let tiny = PrevalidatedMat::from_row_major(vec![1e-200; 4], 2, 2).unwrap();
        let mut tiny_out = [1.0; 2];
        tiny.mat_vec_gradual_into(&[1e-200, 1e-200], &mut tiny_out)
            .unwrap();
        assert_eq!(tiny_out, [0.0, 0.0]);
        let mut tiny_t = [1.0; 2];
        tiny.mat_vec_t_gradual_update(0.0, &mut tiny_t, 1.0, &[1e-200, 1e-200])
            .unwrap();
        assert_eq!(tiny_t, [0.0, 0.0]);
        let huge = PrevalidatedMat::from_row_major(vec![1e200; 4], 2, 2).unwrap();
        let mut huge_out = [0.0; 2];
        assert!(matches!(
            huge.mat_vec_gradual_into(&[1e200, 1e200], &mut huge_out),
            Err(SoError::NumericalInstability(_))
        ));
        assert_eq!(dot_gradual(&[1e-200; 600], &[1e-200; 600]).unwrap(), 0.0);
        assert!(matches!(
            dot_gradual(&[1e200; 4], &[1e200; 4]),
            Err(SoError::NumericalInstability(_))
        ));
    }

    #[test]
    fn gradual_gemv_and_zero_mask_finiteness_guards_across_layouts() {
        let nrows = 5;
        let ncols = 4;
        let raw_rm: Vec<f64> = (0..nrows * ncols)
            .map(|k| ((k % 11) as f64 - 5.0) * 0.5)
            .collect();
        let raw_cm: Vec<f64> = (0..ncols)
            .flat_map(|j| {
                let row_ref = raw_rm.as_slice();
                (0..nrows).map(move |i| row_ref[i * ncols + j])
            })
            .collect();

        let pm_rm = PrevalidatedMat::from_row_major(raw_rm.clone(), nrows, ncols).unwrap();
        let pm_cm = PrevalidatedMat::from_col_major(raw_cm.clone(), nrows, ncols).unwrap();
        let view_rm = mat_ref_row_major(&raw_rm, nrows, ncols).unwrap();
        let view_cm = mat_ref_col_major(&raw_cm, nrows, ncols).unwrap();

        let x = [1.25, -0.5, 2.0, -1.75];
        let w = [0.75, -1.25, 0.5, 2.25, -0.25];
        let y_init = [0.5, -1.0, 1.5, -2.0, 2.5];
        let yt_init = [-0.5, 1.0, -1.5, 2.0];

        // 1. Non-trivial (alpha, beta) parity across RowMajor and ColMajor for gemv_gradual_into,
        //    gemv_t_gradual_into, PrevalidatedMat::mat_vec_gradual_update, and mat_vec_t_gradual_update.
        let mut ref_fwd = y_init.to_vec();
        mat_vec_update(0.75, &mut ref_fwd, -1.5, view_cm, &x).unwrap();
        let mut ref_t = yt_init.to_vec();
        mat_vec_update(-0.5, &mut ref_t, 1.25, view_cm.transpose(), &w).unwrap();

        for (pm, view) in [(&pm_rm, view_rm), (&pm_cm, view_cm)] {
            let mut got_g = y_init.to_vec();
            gemv_gradual_into(0.75, &mut got_g, -1.5, view, &x).unwrap();
            let mut got_pm = y_init.to_vec();
            pm.mat_vec_gradual_update(0.75, &mut got_pm, -1.5, &x)
                .unwrap();
            for i in 0..nrows {
                assert_eq!(got_g[i].to_bits(), ref_fwd[i].to_bits());
                assert_eq!(got_pm[i].to_bits(), ref_fwd[i].to_bits());
            }

            let mut got_gt = yt_init.to_vec();
            gemv_t_gradual_into(-0.5, &mut got_gt, 1.25, view, &w).unwrap();
            let mut got_pmt = yt_init.to_vec();
            pm.mat_vec_t_gradual_update(-0.5, &mut got_pmt, 1.25, &w)
                .unwrap();
            for j in 0..ncols {
                assert_eq!(got_gt[j].to_bits(), ref_t[j].to_bits());
                assert_eq!(got_pmt[j].to_bits(), ref_t[j].to_bits());
            }
        }

        // 2. Subnormal underflow flushes cleanly to 0.0 (preserving beta * y), while genuine
        //    overflow fails closed with NumericalInstability.
        let tiny_rm = [1e-200; 4];
        let tiny_view = mat_ref_row_major(&tiny_rm, 2, 2).unwrap();
        let tiny_pm = PrevalidatedMat::from_row_major(tiny_rm.to_vec(), 2, 2).unwrap();
        let mut out_sub = [2.0, -4.0];
        gemv_gradual_into(0.5, &mut out_sub, 1.0, tiny_view, &[1e-200, 1e-200]).unwrap();
        assert_eq!(out_sub, [1.0, -2.0]);
        let mut out_sub_t = [2.0, -4.0];
        gemv_t_gradual_into(0.5, &mut out_sub_t, 1.0, tiny_view, &[1e-200, 1e-200]).unwrap();
        assert_eq!(out_sub_t, [1.0, -2.0]);
        let mut out_sub_pm = [2.0, -4.0];
        tiny_pm
            .mat_vec_gradual_update(0.5, &mut out_sub_pm, 1.0, &[1e-200, 1e-200])
            .unwrap();
        assert_eq!(out_sub_pm, [1.0, -2.0]);

        let huge_rm = [1e200; 4];
        let huge_view = mat_ref_row_major(&huge_rm, 2, 2).unwrap();
        let mut out_ov = [0.0; 2];
        assert!(matches!(
            gemv_gradual_into(0.0, &mut out_ov, 1.0, huge_view, &[1e200, 1e200]),
            Err(SoError::NumericalInstability(_))
        ));
        assert!(matches!(
            gemv_t_gradual_into(0.0, &mut out_ov, 1.0, huge_view, &[1e200, 1e200]),
            Err(SoError::NumericalInstability(_))
        ));

        // 3. Zero-mask finiteness red line (S1): alpha == 0.0, x[j] == 0.0, and 0-row/0-col
        //    empty-output matrices must never swallow NaN/Inf in v/x or A.
        let mut out2 = [0.0; 2];
        let ok_pm = PrevalidatedMat::from_row_major(vec![1.0; 4], 2, 2).unwrap();
        let bad_v = [1.0, f64::NAN];
        let bad_inf = [f64::NEG_INFINITY, 1.0];
        assert!(matches!(
            ok_pm.mat_vec_update(0.0, &mut out2, 0.0, &bad_v),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            ok_pm.mat_vec_t_update(0.0, &mut out2, 0.0, &bad_v),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            ok_pm.mat_vec_gradual_update(0.0, &mut out2, 0.0, &bad_inf),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));
        assert!(matches!(
            ok_pm.mat_vec_t_gradual_update(0.0, &mut out2, 0.0, &bad_inf),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));

        let nan_mat_data = [1.0, f64::NAN, 2.0, 3.0];
        let nan_mat = mat_ref_row_major(&nan_mat_data, 2, 2).unwrap();
        assert!(matches!(
            gemv_gradual_into(0.0, &mut out2, 1.0, nan_mat, &[1.0, 0.0]),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            gemv_t_gradual_into(0.0, &mut out2, 1.0, nan_mat, &[0.0, 1.0]),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            gemv_gradual_into(0.0, &mut out2, 0.0, nan_mat, &[1.0, 2.0]),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            gemv_t_gradual_into(0.0, &mut out2, 0.0, nan_mat, &[1.0, 2.0]),
            Err(SoError::NonFiniteInput { .. })
        ));

        // 0-row (forward) and 0-col (transpose) empty-output matrices must reject non-finite v/x.
        let empty_rows_pm = PrevalidatedMat::from_row_major(vec![], 0, 2).unwrap();
        let empty_cols_pm = PrevalidatedMat::from_row_major(vec![], 2, 0).unwrap();
        let empty_rows_view = mat_ref_row_major(&[], 0, 2).unwrap();
        let empty_cols_view = mat_ref_row_major(&[], 2, 0).unwrap();
        assert!(matches!(
            empty_rows_pm.mat_vec_mul_into(&bad_v, &mut []),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            empty_rows_pm.mat_vec_gradual_into(&bad_inf, &mut []),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));
        assert!(matches!(
            empty_cols_pm.mat_vec_t_update(0.0, &mut [], 1.0, &bad_v),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            empty_cols_pm.mat_vec_t_gradual_update(0.0, &mut [], 1.0, &bad_inf),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));
        assert!(matches!(
            mat_vec_update(0.0, &mut [], 1.0, empty_rows_view, &bad_v),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            gemv_gradual_into(0.0, &mut [], 1.0, empty_rows_view, &bad_v),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            gemv_t_gradual_into(0.0, &mut [], 1.0, empty_cols_view, &bad_inf),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));
    }
}
