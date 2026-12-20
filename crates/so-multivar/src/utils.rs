//! Internal linear-algebra, matrix serialization, orthonormalization, and numerical
//! helpers shared across `so-multivar` modules.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{SoError, SoResult};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, SymEigSolver, l2_norm, mat_from_row_major,
    mat_max_abs, mat_to_row_major, validate_finite_mat,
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

pub(crate) use so_linalg::symmetrize;

pub(crate) use so_linalg::mat_sub;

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

pub(crate) use so_linalg::exact_pow2_scale;

/// Column-equilibrated rank-revealing QR factorization returning the numerical rank of `a`.
pub(crate) fn equilibrated_col_rank(a: MatRef<'_, f64>) -> SoResult<usize> {
    Ok(ColPivQrSolver::factor_equilibrated(a)?.rank())
}

pub(crate) use so_linalg::invert_symmetric_spd;

pub(crate) use so_linalg::symmetric_inverse_or_pinv as invert_symmetric_safe;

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
    symmetrize(&mut psd)?;
    Ok(psd)
}

/// Preserve the model's original diagonal jitter scale.
pub(crate) fn cholesky_with_jitter(a: MatRef<'_, f64>) -> SoResult<CholeskySolver> {
    so_linalg::cholesky_with_jitter(a, 1.0)
}

/// Compute $X^\top X$ via [`so_linalg::gram_xtx`], falling back on bounded subnormal
/// underflow (`< 2^-1075`) to exact squared Euclidean diagonal norms and bounded off-diagonal
/// inner products mapped to `0.0`.
pub(crate) fn safe_gram_xtx(x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    match so_linalg::gram_xtx(x) {
        Ok(g) => Ok(g),
        Err(SoError::NumericalInstability(_)) if mat_max_abs(x)? <= 1e100 => {
            let n = x.nrows();
            let p = x.ncols();
            let mut g = Mat::<f64>::zeros(p, p);
            let mut col_i = vec![0.0_f64; n];
            let mut col_j = vec![0.0_f64; n];
            for j in 0..p {
                for (r, slot) in col_j.iter_mut().enumerate() {
                    *slot = x[(r, j)];
                }
                let nrm = l2_norm(&col_j);
                g[(j, j)] = nrm * nrm;
                for i in 0..j {
                    for (r, slot) in col_i.iter_mut().enumerate() {
                        *slot = x[(r, i)];
                    }
                    let d = match so_linalg::dot(&col_i, &col_j) {
                        Ok(v) => v,
                        Err(SoError::NumericalInstability(_)) => 0.0,
                        Err(e) => return Err(e),
                    };
                    g[(i, j)] = d;
                    g[(j, i)] = d;
                }
            }
            Ok(g)
        }
        Err(e) => Err(e),
    }
}

/// Compute AIC and BIC from log-likelihood, free parameter count `k`, and sample size `n`.
pub(crate) fn aic_bic(log_lik: f64, k: usize, n: usize) -> (f64, f64) {
    let kf = k as f64;
    let nf = n.max(1) as f64;
    (-2.0 * log_lik + 2.0 * kf, -2.0 * log_lik + kf * nf.ln())
}
