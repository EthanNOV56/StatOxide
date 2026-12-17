//! Zero-copy matrix/vector views, layout conversions, finite validation, and
//! basic Gram / inner-product kernels backed by `faer`.

use faer::linalg::matmul::matmul;
use faer::{Accum, ColRef, Mat, MatRef, Par};
use so_core::{SoError, SoResult, validate_finite_slice};

use crate::auto_gemm_par;
use crate::group::ExactAccumulator;

/// Validate that every entry of matrix `m` is finite (`!is_nan() && !is_infinite()`).
///
/// Elements are scanned column-major for cache locality; the returned `index` in
/// [`SoError::NonFiniteInput`] is the zero-based column-major linear offset
/// `col * nrows + row`.
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] on the first non-finite entry.
pub fn validate_finite_mat(name: &str, m: MatRef<'_, f64>) -> SoResult<()> {
    let nrows = m.nrows();
    let ncols = m.ncols();
    for j in 0..ncols {
        for i in 0..nrows {
            if !m[(i, j)].is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: name.to_owned(),
                    index: j * nrows + i,
                });
            }
        }
    }
    Ok(())
}

/// Validate that every entry of column `c` is finite.
pub(crate) fn validate_finite_col(name: &str, c: ColRef<'_, f64>) -> SoResult<()> {
    for (index, &value) in c.iter().enumerate() {
        if !value.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: name.to_owned(),
                index,
            });
        }
    }
    Ok(())
}

fn check_slice_shape(context: &str, len: usize, nrows: usize, ncols: usize) -> SoResult<()> {
    let expected = nrows.checked_mul(ncols).ok_or_else(|| {
        SoError::InvalidInput(format!(
            "{context}: dimensions ({nrows} x {ncols}) overflow usize"
        ))
    })?;
    if len != expected {
        return Err(SoError::DimensionMismatch {
            context: context.to_owned(),
            expected,
            actual: len,
        });
    }
    Ok(())
}

/// Create a zero-copy column-major [`MatRef`] over `data`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `data.len() != nrows * ncols`, or
/// [`SoError::InvalidInput`] if `nrows * ncols` overflows `usize`.
pub fn mat_ref_col_major(data: &[f64], nrows: usize, ncols: usize) -> SoResult<MatRef<'_, f64>> {
    check_slice_shape("column-major matrix view", data.len(), nrows, ncols)?;
    Ok(MatRef::from_column_major_slice(data, nrows, ncols))
}

/// Create a zero-copy strided row-major [`MatRef`] over `data`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `data.len() != nrows * ncols`, or
/// [`SoError::InvalidInput`] if `nrows * ncols` overflows `usize`.
pub fn mat_ref_row_major(data: &[f64], nrows: usize, ncols: usize) -> SoResult<MatRef<'_, f64>> {
    check_slice_shape("row-major matrix view", data.len(), nrows, ncols)?;
    Ok(MatRef::from_row_major_slice(data, nrows, ncols))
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
/// Returns [`SoError::DimensionMismatch`] if `data.len() != nrows * ncols`,
/// [`SoError::InvalidInput`] if `nrows * ncols` overflows `usize`, or
/// [`SoError::NonFiniteInput`] if any entry is `NaN` or infinite.
pub fn mat_from_row_major(data: &[f64], nrows: usize, ncols: usize) -> SoResult<Mat<f64>> {
    check_slice_shape("row-major matrix copy", data.len(), nrows, ncols)?;
    validate_finite_slice("matrix", data)?;
    Ok(MatRef::from_row_major_slice(data, nrows, ncols).to_owned())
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
    c.iter().copied().collect()
}

/// Symmetrize a square matrix in place by averaging off-diagonal pairs without
/// overflowing near `f64::MAX` or flushing subnormals.
pub(crate) fn symmetrize_in_place(m: &mut Mat<f64>) {
    let n = m.nrows();
    for j in 0..n {
        for i in (j + 1)..n {
            let a = m[(i, j)];
            let b = m[(j, i)];
            let avg = if a == b {
                a
            } else if a.abs() <= 1.0e300 && b.abs() <= 1.0e300 {
                0.5 * (a + b)
            } else {
                0.5 * a + 0.5 * b
            };
            m[(i, j)] = avg;
            m[(j, i)] = avg;
        }
    }
}

/// Compute the symmetric Gram matrix $X^\top X$ using cache-blocked SIMD GEMM with
/// automatic FLOP- and outer-Rayon-aware parallelism dispatch.
///
/// The returned matrix is explicitly symmetrized so upper and lower triangles are
/// bitwise identical.
#[must_use]
pub fn gram_xtx(x: MatRef<'_, f64>) -> Mat<f64> {
    gram_xtx_with_par(x, auto_gemm_par(x.ncols(), x.ncols(), x.nrows()))
}

/// Compute the symmetric Gram matrix $X^\top X$ using an explicit parallelism policy `par`.
///
/// The returned matrix is explicitly symmetrized so upper and lower triangles are
/// bitwise identical.
#[must_use]
pub fn gram_xtx_with_par(x: MatRef<'_, f64>, par: Par) -> Mat<f64> {
    let p = x.ncols();
    let mut out = Mat::<f64>::zeros(p, p);
    if p == 0 || x.nrows() == 0 {
        return out;
    }
    matmul(out.as_mut(), Accum::Replace, x.transpose(), x, 1.0, par);
    symmetrize_in_place(&mut out);
    out
}

/// Compute the symmetric weighted Gram matrix $X^\top \operatorname{diag}(w) X$ with
/// automatic FLOP- and outer-Rayon-aware parallelism dispatch.
///
/// Supports arbitrary finite weights (including zero or signed weights without
/// taking square roots) while preserving bitwise symmetry of the result.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `w.len() != x.nrows()`, or
/// [`SoError::NonFiniteInput`] if `x` or `w` contains non-finite values.
pub fn gram_xtwx(x: MatRef<'_, f64>, w: &[f64]) -> SoResult<Mat<f64>> {
    gram_xtwx_with_par(x, w, auto_gemm_par(x.ncols(), x.ncols(), x.nrows()))
}

/// Compute the symmetric weighted Gram matrix $X^\top \operatorname{diag}(w) X$ using an
/// explicit parallelism policy `par`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `w.len() != x.nrows()`, or
/// [`SoError::NonFiniteInput`] if `x` or `w` contains non-finite values.
pub fn gram_xtwx_with_par(x: MatRef<'_, f64>, w: &[f64], par: Par) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    if w.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "weighted Gram weights".to_owned(),
            expected: n,
            actual: w.len(),
        });
    }
    validate_finite_slice("weights", w)?;
    validate_finite_mat("x", x)?;

    let mut out = Mat::<f64>::zeros(p, p);
    if p == 0 || n == 0 {
        return Ok(out);
    }

    let mut wx = Mat::<f64>::zeros(n, p);
    for j in 0..p {
        for (i, &wi) in w.iter().enumerate() {
            wx[(i, j)] = wi * x[(i, j)];
        }
    }
    matmul(
        out.as_mut(),
        Accum::Replace,
        x.transpose(),
        wx.as_ref(),
        1.0,
        par,
    );
    symmetrize_in_place(&mut out);
    Ok(out)
}

/// Compute the Euclidean inner product $\sum_i a_i b_i$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `a.len() != b.len()`.
pub fn dot(a: &[f64], b: &[f64]) -> SoResult<f64> {
    if a.len() != b.len() {
        return Err(SoError::DimensionMismatch {
            context: "dot product".to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(dot_unchecked(a, b))
}

/// Internal unrolled dot product assuming equal slice lengths.
#[inline]
pub(crate) fn dot_unchecked(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut rem = 0.0_f64;
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        rem += x * y;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

const fn pow2_f64(exp: i32) -> f64 {
    f64::from_bits(((1023 + exp) as u64) << 52)
}

/// Exact `TwoProd` verification near `f64::MAX` so finite representable norms never
/// spuriously overflow while genuinely overflowing norms still return `+inf`.
fn verify_large_l2_norm_boundary(x: &[f64]) -> f64 {
    const SCALE_DOWN: f64 = pow2_f64(-600);
    const SCALE_UP: f64 = pow2_f64(600);
    // Exact half-ULP of f64::MAX (2^970) scaled by 2^-600 = 2^370.
    const HALF_ULP_MAX_SCALED: f64 = pow2_f64(370);

    let mut sum_sq = ExactAccumulator::default();
    for &v in x {
        let a = v * SCALE_DOWN;
        let hi = a * a;
        let lo = a.mul_add(a, -hi);
        sum_sq.add(hi);
        sum_sq.add(lo);
    }

    let m_s = f64::MAX * SCALE_DOWN;
    let mm_hi = m_s * m_s;
    let mm_lo = m_s.mul_add(m_s, -mm_hi);
    // Exact IEEE-754 overflow cutoff T_s^2 = (m_s + half_ulp)^2 = m_s^2 + 2*m_s*h + h^2.
    let two_mh = (2.0 * m_s) * HALF_ULP_MAX_SCALED;
    let hh = HALF_ULP_MAX_SCALED * HALF_ULP_MAX_SCALED;

    let mut diff_cutoff = sum_sq.clone();
    diff_cutoff.add(-mm_hi);
    diff_cutoff.add(-mm_lo);
    diff_cutoff.add(-two_mh);
    diff_cutoff.add(-hh);
    if diff_cutoff.finalize_checked().is_none_or(|d| d >= 0.0) {
        return f64::INFINITY;
    }

    // Norm is provably strictly below the IEEE-754 overflow threshold T.
    let mut diff_max = sum_sq.clone();
    diff_max.add(-mm_hi);
    diff_max.add(-mm_lo);
    if diff_max.finalize_checked().is_some_and(|d| d >= 0.0) {
        return f64::MAX;
    }

    match sum_sq.finalize_checked() {
        Some(s) => (s.sqrt() * SCALE_UP).min(f64::MAX),
        None => f64::INFINITY,
    }
}

/// Overflow- and underflow-safe Euclidean ($\ell_2$) norm $\|x\|_2$ with exact power-of-2
/// scaling, deterministic Neumaier compensated accumulation of squares, and exact `TwoProd`
/// boundary verification near `f64::MAX`.
///
/// Exact power-of-2 scaling avoids mantissa rounding on scale/unscale, preserves subnormal
/// precision down to `f64::from_bits(1)`, and avoids spurious overflow for representable
/// norms close to `f64::MAX` without clamping genuine overflows.
#[must_use]
pub fn l2_norm(x: &[f64]) -> f64 {
    const HI_THRESH: f64 = pow2_f64(450);
    const LO_THRESH: f64 = pow2_f64(-450);
    const SCALE_DOWN: f64 = pow2_f64(-600);
    const SCALE_UP: f64 = pow2_f64(600);

    let mut max_abs = 0.0_f64;
    for &v in x {
        if v.is_nan() {
            return f64::NAN;
        }
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 || max_abs.is_infinite() {
        return max_abs;
    }

    let (scale, unscale, check_large_boundary) = if max_abs >= HI_THRESH {
        (SCALE_DOWN, SCALE_UP, true)
    } else if max_abs <= LO_THRESH {
        (SCALE_UP, SCALE_DOWN, false)
    } else {
        (1.0, 1.0, false)
    };

    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    if scale == 1.0 {
        for &v in x {
            let sq = v * v;
            let t = sum + sq;
            if sum >= sq {
                comp += (sum - t) + sq;
            } else {
                comp += (sq - t) + sum;
            }
            sum = t;
        }
    } else {
        for &v in x {
            let s = v * scale;
            let sq = s * s;
            let t = sum + sq;
            if sum >= sq {
                comp += (sum - t) + sq;
            } else {
                comp += (sq - t) + sum;
            }
            sum = t;
        }
    }

    let res = (sum + comp).sqrt() * unscale;
    if check_large_boundary && (!res.is_finite() || res >= f64::MAX * (1.0 - 1e-12)) {
        return verify_large_l2_norm_boundary(x);
    }
    res
}

/// Compute the rank-1 outer product $a b^\top$.
#[must_use]
pub fn outer_product(a: ColRef<'_, f64>, b: ColRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), b.nrows(), |i, j| a[i] * b[j])
}

/// Compute the trace $\sum_i M_{ii}$ of a square matrix.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `m` is not square.
pub fn trace(m: MatRef<'_, f64>) -> SoResult<f64> {
    if m.nrows() != m.ncols() {
        return Err(SoError::DimensionMismatch {
            context: "matrix trace (must be square)".to_owned(),
            expected: m.nrows(),
            actual: m.ncols(),
        });
    }
    let mut sum = 0.0_f64;
    for i in 0..m.nrows() {
        sum += m[(i, i)];
    }
    Ok(sum)
}

/// Overflow- and underflow-safe Frobenius norm $\|M\|_F = \sqrt{\sum_{i,j} M_{ij}^2}$.
#[must_use]
pub fn frobenius_norm(m: MatRef<'_, f64>) -> f64 {
    m.norm_l2()
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Col;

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
        let g = gram_xtx(x.as_ref());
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
        assert!((frobenius_norm(x.as_ref()) - 91.0_f64.sqrt()).abs() < 1e-13);

        let a = Col::from_fn(2, |i| (i + 1) as f64);
        let b = Col::from_fn(3, |j| (j + 2) as f64);
        let op = outer_product(a.as_ref(), b.as_ref());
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
        symmetrize_in_place(&mut huge_sym);
        assert_eq!(huge_sym[(0, 1)], huge_sym[(1, 0)]);
        assert!(((huge_sym[(0, 1)] - 1.3e308) / 1.3e308).abs() < 1e-15);

        let mut sub_sym = Mat::from_fn(2, 2, |i, j| if i == j { 0.0 } else { min_sub });
        symmetrize_in_place(&mut sub_sym);
        assert_eq!(sub_sym[(0, 1)], min_sub);
        assert_eq!(sub_sym[(1, 0)], min_sub);
    }
}
