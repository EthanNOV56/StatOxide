//! Internal linear-algebra, serialization, eigensolver, and statistical helpers shared
//! across `so-tsa` modules.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{SoError, SoResult, validate_finite_slice};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, SymEigSolver, frobenius_norm, mat_from_row_major,
    mat_mul, mat_mul_t, mat_to_row_major,
};
use so_special::{Complex64, NeumaierSum};

/// Exact $\frac{1}{2} \ln(2\pi)$.
pub(crate) const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// Exact $\sqrt{2 / \pi} = \mathbb{E}[|Z|]$ for $Z \sim N(0, 1)$.
pub(crate) const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;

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

/// Serde helper for `Vec<Complex64>` stored as `(re, im)` pairs.
pub(crate) mod serde_vec_complex {
    use super::*;

    pub(crate) fn serialize<S>(vals: &[Complex64], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let pairs: Vec<(f64, f64)> = vals.iter().map(|z| (z.re, z.im)).collect();
        pairs.serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D>(deserializer: D) -> Result<Vec<Complex64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let pairs = Vec::<(f64, f64)>::deserialize(deserializer)?;
        Ok(pairs
            .into_iter()
            .map(|(re, im)| Complex64::new(re, im))
            .collect())
    }
}

/// Compensated arithmetic mean via Neumaier summation.
pub(crate) fn mean_slice(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    NeumaierSum::from_slice(x).sum() / (x.len() as f64)
}

/// Sample variance with denominator `n - ddof` via two-pass compensated summation.
pub(crate) fn variance_slice(x: &[f64], ddof: usize) -> f64 {
    if x.len() <= ddof {
        return 0.0;
    }
    let m = mean_slice(x);
    let mut sum = NeumaierSum::new();
    for &v in x {
        let d = v - m;
        sum.add(d * d);
    }
    sum.sum() / ((x.len() - ddof) as f64)
}

/// Validate a non-empty finite slice with minimum required length.
pub(crate) fn validate_series(name: &str, x: &[f64], min_len: usize) -> SoResult<()> {
    if x.len() < min_len {
        return Err(SoError::InsufficientObservations {
            context: name.to_owned(),
            required: min_len,
            actual: x.len(),
        });
    }
    validate_finite_slice(name, x)
}

pub(crate) use so_linalg::symmetrize;

pub(crate) use so_linalg::{mat_add, mat_sub};

/// Symmetric quadratic triple product $A P A^\top$, explicitly symmetrized.
pub(crate) fn quad_aba_t(a: MatRef<'_, f64>, p: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let ap = mat_mul(a, p)?;
    let mut out = mat_mul_t(ap.as_ref(), a)?;
    symmetrize(&mut out)?;
    Ok(out)
}

pub(crate) use so_linalg::symmetric_inverse_or_pinv as invert_symmetric_safe;

pub(crate) use so_linalg::nearest_pow2_scale as exact_pow2_scale;

/// Overflow-checked squared Euclidean norm $\|v\|_2^2$ via [`so_linalg::l2_norm`],
/// returning `Ok(0.0)` instead of `NumericalInstability` when near-zero residuals underflow.
pub(crate) fn safe_norm_sq(v: &[f64]) -> SoResult<f64> {
    let nrm = so_linalg::l2_norm(v);
    let sq = nrm * nrm;
    if !sq.is_finite() {
        return Err(SoError::NumericalInstability(
            "squared Euclidean norm overflowed finite precision".to_owned(),
        ));
    }
    Ok(sq)
}

/// Quadratic form $v^\top M v$ mapping bounded subnormal underflow (`< 2^-1075`)
/// to `Ok(0.0)` while preserving overflow and non-finite errors.
pub(crate) fn safe_quad_form(v: &[f64], m: MatRef<'_, f64>) -> SoResult<f64> {
    match so_linalg::quad_form(v, m) {
        Ok(val) => Ok(val),
        Err(SoError::NumericalInstability(_))
            if so_linalg::inf_norm(v) <= 1e80 && so_linalg::mat_max_abs(m)? <= 1e80 =>
        {
            Ok(0.0)
        }
        Err(err) => Err(err),
    }
}

/// Compensated inner product that maps bounded subnormal underflow (`< 2^-1075`) to `Ok(0.0)`
/// while preserving overflow and non-finite errors.
pub(crate) fn safe_compensated_dot(a: &[f64], b: &[f64]) -> SoResult<f64> {
    match so_linalg::compensated_dot(a, b) {
        Ok(v) => Ok(v),
        Err(SoError::NumericalInstability(_))
            if so_linalg::inf_norm(a) <= 1e100 && so_linalg::inf_norm(b) <= 1e100 =>
        {
            Ok(0.0)
        }
        Err(err) => Err(err),
    }
}

/// Compensated matrix-vector product `y <- beta * y + alpha * A * x` that falls back
/// row-by-row via [`safe_compensated_dot`] when a bounded row product underflows below `2^-1075`.
pub(crate) fn safe_compensated_gemv_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> SoResult<()> {
    let y_orig = (beta != 0.0).then(|| y.to_vec());
    match so_linalg::compensated_gemv_into(beta, y, alpha, a, x) {
        Ok(()) => Ok(()),
        Err(SoError::NumericalInstability(_))
            if alpha.abs() <= 1e100
                && beta.abs() <= 1e100
                && so_linalg::inf_norm(x) <= 1e100
                && so_linalg::mat_max_abs(a)? <= 1e100 =>
        {
            let mut row_buf = vec![0.0_f64; a.ncols()];
            for (r, slot) in y.iter_mut().enumerate() {
                for (c, rb) in row_buf.iter_mut().enumerate() {
                    *rb = a[(r, c)];
                }
                let prod = alpha * safe_compensated_dot(&row_buf, x)?;
                *slot = if let Some(ref orig) = y_orig {
                    beta * orig[r] + prod
                } else {
                    prod
                };
            }
            Ok(())
        }
        Err(err) => Err(err),
    }
}

/// Column-equilibrated full-rank QR least-squares solver for multi-response regression
/// $\min_B \|X B - Y\|_F$ returning `(B, (X^T X)^{-1})`.
///
/// Rejects rank-deficient design matrices with [`SoError::SingularMatrix`] regardless
/// of column scale disparity.
pub(crate) fn equilibrated_ls_full_rank(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    context: &str,
) -> SoResult<(Mat<f64>, Mat<f64>)> {
    let p = x.ncols();
    if p == 0 {
        return Ok((Mat::<f64>::zeros(0, y.ncols()), Mat::<f64>::zeros(0, 0)));
    }
    let qr = ColPivQrSolver::factor_equilibrated(x)?;
    if qr.rank() < p {
        return Err(SoError::SingularMatrix(format!(
            "{context}: rank-deficient regressor matrix (rank {} < {p})",
            qr.rank()
        )));
    }
    let b = qr.solve_ls_mat(y)?;
    let mut xtx_inv = qr.xtx_pinv()?;
    symmetrize(&mut xtx_inv)?;
    Ok((b, xtx_inv))
}

pub(crate) use so_linalg::{EquilibratedCholesky, EquilibratedLu};

/// Preserve the model's original diagonal jitter scale.
pub(crate) fn cholesky_with_jitter(a: MatRef<'_, f64>) -> SoResult<CholeskySolver> {
    so_linalg::cholesky_with_jitter(a, 0.0)
}

/// Compute a symmetric PSD square root factor $L$ ($L L^\top \approx \Sigma$) suitable
/// for sampling $x = \mu + L z$ even when $\Sigma$ is rank-deficient or zero.
pub(crate) fn psd_sampling_factor(cov: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let n = cov.nrows();
    if n == 0 {
        return Ok(Mat::<f64>::zeros(0, 0));
    }
    if frobenius_norm(cov)? == 0.0 {
        return Ok(Mat::<f64>::zeros(n, n));
    }
    if let Ok(chol) = CholeskySolver::factor(cov) {
        return Ok(chol.lower_factor().to_owned_mat());
    }
    let eig = SymEigSolver::factor(cov)?;
    eig.sqrt_psd()
}

/// Compute information criteria `(aic, aicc, bic)` from log-likelihood, parameter count `k`,
/// and effective sample size `n`.
pub(crate) fn info_criteria(log_lik: f64, k: usize, n: usize) -> (f64, f64, f64) {
    let kf = k as f64;
    let nf = n.max(1) as f64;
    let aic = -2.0 * log_lik + 2.0 * kf;
    let aicc = if n > k + 1 {
        aic + (2.0 * kf * (kf + 1.0)) / ((n - k - 1) as f64)
    } else {
        f64::INFINITY
    };
    let bic = -2.0 * log_lik + kf * nf.ln();
    (aic, aicc, bic)
}

/// Median of a finite non-empty slice without mutating the caller's slice.
pub(crate) fn median_slice(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut buf = values.to_vec();
    buf.sort_by(f64::total_cmp);
    let m = buf.len();
    if m.is_multiple_of(2) {
        0.5 * (buf[m / 2 - 1] + buf[m / 2])
    } else {
        buf[m / 2]
    }
}

/// Convert backend eigenvalues to the public time-series complex type.
pub(crate) fn real_matrix_eigenvalues(a: MatRef<'_, f64>) -> SoResult<Vec<Complex64>> {
    Ok(so_linalg::real_eigenvalues(a)?
        .into_iter()
        .map(|z| Complex64 { re: z.re, im: z.im })
        .collect())
}
