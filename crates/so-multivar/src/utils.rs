//! Internal linear-algebra, matrix serialization, orthonormalization, and numerical
//! helpers shared across `so-multivar` modules.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{SoError, SoResult};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, LuSolver, Mat, MatRef, SvdSolver, SymEigSolver,
    mat_from_row_major, mat_to_row_major, validate_finite_mat,
};
use so_special::NeumaierSum;

/// Exact Euler–Mascheroni constant $\gamma$.
pub(crate) const EULER_GAMMA: f64 = std::f64::consts::EULER_GAMMA;

/// Exact $\frac{1}{2} \ln(2 \pi)$.
pub(crate) const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// Serde helper for owned [`Mat<f64>`] fields.
pub(crate) mod serde_mat {
    use super::*;

    pub(crate) fn serialize<S>(mat: &Mat<f64>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let payload = (mat.nrows(), mat.ncols(), mat_to_row_major(mat.as_ref()));
        payload.serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D>(deserializer: D) -> Result<Mat<f64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let (nrows, ncols, data) = <(usize, usize, Vec<f64>)>::deserialize(deserializer)?;
        mat_from_row_major(&data, nrows, ncols).map_err(serde::de::Error::custom)
    }
}

/// Serde helper for `Vec<Mat<f64>>` fields.
pub(crate) mod serde_vec_mat {
    use super::*;

    pub(crate) fn serialize<S>(mats: &[Mat<f64>], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let payload: Vec<(usize, usize, Vec<f64>)> = mats
            .iter()
            .map(|m| (m.nrows(), m.ncols(), mat_to_row_major(m.as_ref())))
            .collect();
        payload.serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D>(deserializer: D) -> Result<Vec<Mat<f64>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let items = Vec::<(usize, usize, Vec<f64>)>::deserialize(deserializer)?;
        let mut out = Vec::with_capacity(items.len());
        for (nrows, ncols, data) in items {
            out.push(mat_from_row_major(&data, nrows, ncols).map_err(serde::de::Error::custom)?);
        }
        Ok(out)
    }
}

/// Validate that a matrix has at least `min_rows` rows, `min_cols` columns, and all finite entries.
pub(crate) fn validate_data_mat(
    context: &str,
    x: MatRef<'_, f64>,
    min_rows: usize,
    min_cols: usize,
) -> SoResult<()> {
    if x.ncols() < min_cols {
        return Err(SoError::InvalidInput(format!(
            "{context}: need at least {min_cols} column(s), got {}",
            x.ncols()
        )));
    }
    if x.nrows() < min_rows {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: min_rows,
            actual: x.nrows(),
        });
    }
    validate_finite_mat(context, x)
}

/// Validate a square symmetric finite matrix within relative tolerance `1e-8`.
pub(crate) fn validate_square_symmetric(context: &str, m: MatRef<'_, f64>) -> SoResult<()> {
    if m.nrows() == 0 || m.ncols() == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: matrix must be non-empty"
        )));
    }
    if m.nrows() != m.ncols() {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} (must be square)"),
            expected: m.nrows(),
            actual: m.ncols(),
        });
    }
    validate_finite_mat(context, m)?;
    let p = m.nrows();
    for j in 0..p {
        for i in (j + 1)..p {
            let a = m[(i, j)];
            let b = m[(j, i)];
            let tol = 1e-8 * a.abs().max(b.abs()).max(1.0);
            if (a - b).abs() > tol {
                return Err(SoError::InvalidInput(format!(
                    "{context}: matrix is not symmetric at ({i}, {j}): {a} != {b}"
                )));
            }
        }
    }
    Ok(())
}

/// Symmetrize a square matrix in place by averaging off-diagonal entries.
pub(crate) fn symmetrize(m: &mut Mat<f64>) {
    let n = m.nrows().min(m.ncols());
    for j in 0..n {
        for i in (j + 1)..n {
            let avg = 0.5 * (m[(i, j)] + m[(j, i)]);
            m[(i, j)] = avg;
            m[(j, i)] = avg;
        }
    }
}

/// Dense matrix product $A B$.
pub(crate) fn mat_mul(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    let mut out = Mat::<f64>::zeros(m, n);
    for j in 0..n {
        for l in 0..k {
            let blj = b[(l, j)];
            if blj != 0.0 {
                for i in 0..m {
                    out[(i, j)] += a[(i, l)] * blj;
                }
            }
        }
    }
    out
}

/// Dense matrix product $A B^\top$.
pub(crate) fn mat_mul_t(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.nrows();
    let mut out = Mat::<f64>::zeros(m, n);
    for j in 0..n {
        for l in 0..k {
            let bjl = b[(j, l)];
            if bjl != 0.0 {
                for i in 0..m {
                    out[(i, j)] += a[(i, l)] * bjl;
                }
            }
        }
    }
    out
}

/// Dense matrix product $A^\top B$.
pub(crate) fn mat_t_mul(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let k = a.nrows();
    let m = a.ncols();
    let n = b.ncols();
    let mut out = Mat::<f64>::zeros(m, n);
    for j in 0..n {
        for i in 0..m {
            let mut acc = 0.0_f64;
            for l in 0..k {
                acc += a[(l, i)] * b[(l, j)];
            }
            out[(i, j)] = acc;
        }
    }
    out
}

/// Dense matrix subtraction $A - B$.
pub(crate) fn mat_sub(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] - b[(i, j)])
}

/// Solve upper-triangular system $L^\top X = B$ where `l` is a lower-triangular factor.
pub(crate) fn solve_upper_from_lower_t(l: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let n = l.nrows();
    let nrhs = b.ncols();
    let mut out = b.to_owned_mat();
    for col in 0..nrhs {
        for i in (0..n).rev() {
            let mut acc = out[(i, col)];
            for k in (i + 1)..n {
                acc -= l[(k, i)] * out[(k, col)];
            }
            out[(i, col)] = acc / l[(i, i)];
        }
    }
    out
}

/// Compute column means and sample standard deviations (`ddof`) with compensated summation.
pub(crate) fn column_means_and_stds(x: MatRef<'_, f64>, ddof: usize) -> (Vec<f64>, Vec<f64>) {
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;
    let denom = (n.saturating_sub(ddof).max(1)) as f64;
    let mut means = vec![0.0_f64; p];
    let mut stds = vec![0.0_f64; p];

    for j in 0..p {
        let mut s = NeumaierSum::new();
        for i in 0..n {
            s.add(x[(i, j)]);
        }
        let m0 = s.sum() / nf;
        let mut corr = NeumaierSum::new();
        for i in 0..n {
            corr.add(x[(i, j)] - m0);
        }
        let mu = m0 + corr.sum() / nf;
        means[j] = mu;

        let mut s2 = NeumaierSum::new();
        let mut s1 = NeumaierSum::new();
        for i in 0..n {
            let d = x[(i, j)] - mu;
            s2.add(d * d);
            s1.add(d);
        }
        let c = s1.sum();
        let sse = (s2.sum() - (c * c) / nf).max(0.0);
        stds[j] = (sse / denom).sqrt();
    }
    (means, stds)
}

/// Center (and optionally standardize by `ddof = 1` sample std) matrix `x`.
pub(crate) fn center_and_scale(
    context: &str,
    x: MatRef<'_, f64>,
    standardize: bool,
) -> SoResult<(Mat<f64>, Vec<f64>, Vec<f64>)> {
    let n = x.nrows();
    let p = x.ncols();
    let (means, raw_stds) = column_means_and_stds(x, 1);
    let mut scales = vec![1.0_f64; p];
    if standardize {
        for (j, (&sd, slot)) in raw_stds.iter().zip(scales.iter_mut()).enumerate() {
            if sd <= 0.0 || !sd.is_finite() {
                return Err(SoError::InvalidInput(format!(
                    "{context}: column {j} has zero variance and cannot be standardized"
                )));
            }
            *slot = sd;
        }
    }
    let z = Mat::from_fn(n, p, |i, j| (x[(i, j)] - means[j]) / scales[j]);
    Ok((z, means, scales))
}

/// Enforce deterministic sign convention on right singular vectors $V$ (largest-abs entry
/// in each column positive) and flip the matching columns of $U$ (if provided).
pub(crate) fn deterministic_sign_flip(v: &mut Mat<f64>, mut u: Option<&mut Mat<f64>>) {
    let rows_v = v.nrows();
    let cols = v.ncols();
    for k in 0..cols {
        let mut max_abs = 0.0_f64;
        let mut sign = 1.0_f64;
        for i in 0..rows_v {
            let val = v[(i, k)];
            let a = val.abs();
            if a > max_abs {
                max_abs = a;
                sign = if val < 0.0 { -1.0 } else { 1.0 };
            }
        }
        if sign < 0.0 {
            for i in 0..rows_v {
                v[(i, k)] = -v[(i, k)];
            }
            if let Some(u_mat) = u.as_deref_mut() {
                for i in 0..u_mat.nrows() {
                    u_mat[(i, k)] = -u_mat[(i, k)];
                }
            }
        }
    }
}

/// Compute an orthonormal column basis $Q \in \mathbb{R}^{m \times r}$ ($r \le \min(m, n)$)
/// spanning the range of $A \in \mathbb{R}^{m \times n}$ using Householder QR reflections.
pub(crate) fn orthonormal_basis(a: MatRef<'_, f64>) -> Mat<f64> {
    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n);
    let mut r = a.to_owned_mat();
    let mut householders: Vec<(Vec<f64>, f64)> = Vec::with_capacity(k);

    for col in 0..k {
        let len = m - col;
        let mut norm_sq = 0.0_f64;
        for i in col..m {
            let v = r[(i, col)];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm <= 1e-300 {
            householders.push((vec![0.0; len], 0.0));
            continue;
        }
        let mut v = vec![0.0_f64; len];
        for (idx, i) in (col..m).enumerate() {
            v[idx] = r[(i, col)];
        }
        let alpha = if v[0] >= 0.0 { -norm } else { norm };
        v[0] -= alpha;
        let v_sq: f64 = v.iter().map(|&x| x * x).sum();
        if v_sq <= 1e-300 {
            householders.push((vec![0.0; len], 0.0));
            continue;
        }
        let beta = 2.0 / v_sq;
        for j in col..n {
            let mut dot_val = 0.0_f64;
            for (idx, i) in (col..m).enumerate() {
                dot_val += v[idx] * r[(i, j)];
            }
            let scale = beta * dot_val;
            for (idx, i) in (col..m).enumerate() {
                r[(i, j)] -= scale * v[idx];
            }
        }
        householders.push((v, beta));
    }

    // Accumulate thin Q = H_0 H_1 ... H_{k-1} [I_k; 0] backwards
    let mut q = Mat::<f64>::zeros(m, k);
    for i in 0..k {
        q[(i, i)] = 1.0;
    }
    for (col, (v, beta)) in householders.iter().enumerate().rev() {
        if *beta == 0.0 {
            continue;
        }
        for j in col..k {
            let mut dot_val = 0.0_f64;
            for (idx, i) in (col..m).enumerate() {
                dot_val += v[idx] * q[(i, j)];
            }
            let scale = *beta * dot_val;
            for (idx, i) in (col..m).enumerate() {
                q[(i, j)] -= scale * v[idx];
            }
        }
    }
    q
}

/// Exact power-of-two scale $2^{\lfloor \log_2 v \rfloor}$ for finite $v > 0$
/// (0-ULP mantissa preservation across IEEE-754 normals and subnormals).
#[inline]
pub(crate) fn exact_pow2_scale(v: f64) -> f64 {
    debug_assert!(v.is_finite() && v > 0.0);
    if v >= f64::MIN_POSITIVE {
        f64::from_bits(v.to_bits() & 0x7ff0_0000_0000_0000)
    } else {
        let bits = v.to_bits();
        let highest_bit = 63 - bits.leading_zeros();
        f64::from_bits(1_u64 << highest_bit)
    }
}

/// Column-equilibrated rank-revealing QR factorization returning the numerical rank of `a`.
pub(crate) fn equilibrated_col_rank(a: MatRef<'_, f64>) -> SoResult<usize> {
    let m = a.nrows();
    let p = a.ncols();
    let mut scales = vec![1.0_f64; p];
    let mut is_zero = vec![false; p];
    for j in 0..p {
        let mut max_abs = 0.0_f64;
        for i in 0..m {
            max_abs = max_abs.max(a[(i, j)].abs());
        }
        if max_abs == 0.0 || !max_abs.is_finite() {
            is_zero[j] = true;
        } else {
            scales[j] = exact_pow2_scale(max_abs);
        }
    }
    let a_eq = Mat::from_fn(m, p, |i, j| {
        if is_zero[j] {
            0.0
        } else {
            a[(i, j)] / scales[j]
        }
    });
    let rel_tol = (m.max(p) as f64) * f64::EPSILON;
    let qr = ColPivQrSolver::factor(a_eq.as_ref(), Some(rel_tol))?;
    Ok(qr.rank())
}

/// Strictly invert a symmetric positive-definite matrix using diagonal equilibration,
/// Cholesky factorization, and an explicit eigenvalue condition guard (zero LU/SVD fallback).
pub(crate) fn invert_symmetric_spd(a: MatRef<'_, f64>, context: &str) -> SoResult<Mat<f64>> {
    if a.nrows() != a.ncols() || a.nrows() == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: requires a non-empty square matrix"
        )));
    }
    validate_finite_mat(context, a)?;
    let d = a.nrows();
    let sym = Mat::from_fn(d, d, |i, j| 0.5 * (a[(i, j)] + a[(j, i)]));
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
    if so_linalg::validate_finite_mat("corr", corr.as_ref()).is_err() {
        return Err(SoError::SingularMatrix(format!(
            "{context}: diagonal equilibration overflowed finite precision"
        )));
    }
    let chol = CholeskySolver::factor(corr.as_ref()).map_err(|_| {
        SoError::SingularMatrix(format!(
            "{context}: Fisher information matrix is rank-deficient or indefinite"
        ))
    })?;
    let eig = SymEigSolver::factor(corr.as_ref())?;
    let evs = eig.eigenvalues();
    let lmin = evs[0];
    let lmax = evs[d - 1];
    if !lmin.is_finite() || !lmax.is_finite() || lmax <= 0.0 || lmin <= (d as f64) * 1e-12 * lmax {
        return Err(SoError::SingularMatrix(format!(
            "{context}: Fisher information matrix is rank-deficient (min/max equilibrated eig = {lmin:.3e} / {lmax:.3e})"
        )));
    }
    let corr_inv = chol.inverse()?;
    let mut inv = Mat::from_fn(d, d, |i, j| {
        (diag_inv_sqrt[i] * corr_inv[(i, j)]) * diag_inv_sqrt[j]
    });
    symmetrize(&mut inv);
    if so_linalg::validate_finite_mat("inv", inv.as_ref()).is_err() {
        return Err(SoError::NumericalInstability(format!(
            "{context}: inverted covariance overflowed finite precision"
        )));
    }
    Ok(inv)
}

/// Invert a symmetric matrix using Cholesky when SPD, falling back to LU or SVD pseudoinverse.
pub(crate) fn invert_symmetric_safe(a: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    if let Ok(chol) = CholeskySolver::factor(a) {
        return chol.inverse();
    }
    if let Ok(lu) = LuSolver::factor(a) {
        let mut inv = lu.inverse()?;
        symmetrize(&mut inv);
        return Ok(inv);
    }
    let svd = SvdSolver::factor_thin(a)?;
    let mut pinv = svd.pinv(Some(1e-10))?;
    symmetrize(&mut pinv);
    Ok(pinv)
}

/// Project a symmetric matrix onto the nearest correlation matrix with minimum eigenvalue `min_eig`.
pub(crate) fn nearest_spd_correlation(a: MatRef<'_, f64>, min_eig: f64) -> SoResult<Mat<f64>> {
    let p = a.nrows();
    let eig = SymEigSolver::factor(a)?;
    let mut psd = eig.nearest_psd(min_eig.max(1e-6))?;
    let mut inv_d = vec![1.0_f64; p];
    for (i, slot) in inv_d.iter_mut().enumerate() {
        *slot = 1.0 / psd[(i, i)].max(1e-12).sqrt();
    }
    for j in 0..p {
        for i in 0..p {
            if i == j {
                psd[(i, j)] = 1.0;
            } else {
                psd[(i, j)] = (psd[(i, j)] * inv_d[i] * inv_d[j]).clamp(-0.999_999, 0.999_999);
            }
        }
    }
    symmetrize(&mut psd);
    Ok(psd)
}

/// Factor a symmetric positive-definite matrix via Cholesky, adding tiny diagonal jitter only if needed.
pub(crate) fn cholesky_with_jitter(a: MatRef<'_, f64>) -> SoResult<CholeskySolver> {
    if let Ok(chol) = CholeskySolver::factor(a) {
        return Ok(chol);
    }
    let n = a.nrows();
    let mut scale = 0.0_f64;
    for i in 0..n {
        scale = scale.max(a[(i, i)].abs());
    }
    let base = scale.max(1.0);
    for exp in [-12.0_f64, -10.0, -8.0, -6.0] {
        let jitter = base * 10.0_f64.powf(exp);
        let shifted = Mat::from_fn(n, n, |i, j| {
            let v = 0.5 * (a[(i, j)] + a[(j, i)]);
            if i == j { v + jitter } else { v }
        });
        if let Ok(chol) = CholeskySolver::factor(shifted.as_ref()) {
            return Ok(chol);
        }
    }
    Err(SoError::SingularMatrix(
        "matrix is not symmetric positive definite even after diagonal stabilization".to_owned(),
    ))
}

/// Compute AIC and BIC from log-likelihood, free parameter count `k`, and sample size `n`.
pub(crate) fn aic_bic(log_lik: f64, k: usize, n: usize) -> (f64, f64) {
    let kf = k as f64;
    let nf = n.max(1) as f64;
    (-2.0 * log_lik + 2.0 * kf, -2.0 * log_lik + kf * nf.ln())
}
