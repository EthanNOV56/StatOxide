//! Zero-copy matrix and column views, layout conversions and LinearSpan products.
use crate::{auto_gemm_par, map_error};
pub use linearspan::l2_norm;
use linearspan::{ColRef, Mat, MatRef, Par, Workspace, blas};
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
    let mut out = Vec::with_capacity(nrows.saturating_mul(ncols));
    for i in 0..nrows {
        for j in 0..ncols {
            out.push(m[(i, j)]);
        }
    }
    out
}

/// Copy a [`ColRef`] into a contiguous `Vec<f64>`.
#[must_use]
pub fn col_to_vec(c: ColRef<'_, f64>) -> Vec<f64> {
    c.to_vec()
}

// LinearSpan 0.1.1 validates GEMM and tensor-product inputs only.
// Overflow in a computed entry is a numerical failure, not bad input.
pub(crate) fn checked_product(product: Result<Mat<f64>, linearspan::Error>) -> SoResult<Mat<f64>> {
    let out = product.map_err(map_error)?;
    validate_finite_mat("product", out.as_ref())
        .map_err(|err| so_core::SoError::NumericalInstability(err.to_string()))?;
    Ok(out)
}

/// Compute A B for model and covariance calculations.
pub fn mat_mul(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    // Scalar state-space updates avoid GEMM setup while retaining LinearSpan's
    // checked product and fallible output allocation.
    if a.nrows() == 1 && a.ncols() == 1 && b.nrows() == 1 && b.ncols() == 1 {
        let value = dot(&[a[(0, 0)]], &[b[(0, 0)]])?;
        let mut out = Mat::try_zeros(1, 1).map_err(map_error)?;
        out[(0, 0)] = value;
        return Ok(out);
    }
    checked_product(blas::gemm(
        a,
        b,
        auto_gemm_par(a.nrows(), b.ncols(), a.ncols()),
    ))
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
    // LinearSpan permits zero coefficients to mask non-finite matrix entries.
    // Statistical products must still reject those entries.
    if v.len() == a.ncols() && v.contains(&0.0) {
        validate_finite_mat("a", a)?;
    }
    blas::gemv_into(0.0, out, 1.0, a, v).map_err(map_error)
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
}
