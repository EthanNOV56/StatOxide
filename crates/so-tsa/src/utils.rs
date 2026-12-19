//! Internal linear-algebra, serialization, eigensolver, and statistical helpers shared
//! across `so-tsa` modules.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{SoError, SoResult, validate_finite_slice};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, LuSolver, Mat, MatRef, SvdSolver, SymEigSolver,
    mat_from_row_major, mat_to_row_major,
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

/// Dense matrix addition $A + B$.
pub(crate) fn mat_add(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] + b[(i, j)])
}

/// Dense matrix subtraction $A - B$.
pub(crate) fn mat_sub(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] - b[(i, j)])
}

/// Dense matrix-vector product $A v$.
pub(crate) fn mat_vec_mul(a: MatRef<'_, f64>, v: &[f64]) -> Vec<f64> {
    let m = a.nrows();
    let n = a.ncols();
    let mut out = vec![0.0_f64; m];
    for (j, &vj) in v.iter().enumerate().take(n) {
        if vj != 0.0 {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot += a[(i, j)] * vj;
            }
        }
    }
    out
}

/// Dense transposed matrix-vector product $A^\top v$.
pub(crate) fn mat_t_vec_mul(a: MatRef<'_, f64>, v: &[f64]) -> Vec<f64> {
    let m = a.nrows();
    let n = a.ncols();
    let mut out = vec![0.0_f64; n];
    for (j, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for (i, &vi) in v.iter().enumerate().take(m) {
            acc += a[(i, j)] * vi;
        }
        *slot = acc;
    }
    out
}

/// Symmetric quadratic triple product $A P A^\top$, explicitly symmetrized.
pub(crate) fn quad_aba_t(a: MatRef<'_, f64>, p: MatRef<'_, f64>) -> Mat<f64> {
    let ap = mat_mul(a, p);
    let mut out = mat_mul_t(ap.as_ref(), a);
    symmetrize(&mut out);
    out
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

/// Return the nearest exact power of two $2^k$ to a strictly positive finite `val`
/// (returning `1.0` for non-positive or non-finite values). Scaling by $2^k$ modifies
/// only the IEEE-754 exponent with zero mantissa rounding error.
pub(crate) fn exact_pow2_scale(val: f64) -> f64 {
    if !val.is_finite() || val <= 0.0 {
        return 1.0;
    }
    let exp = (val.log2().round() as i32).clamp(-1022, 1023);
    2.0_f64.powi(exp)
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
    let n = x.nrows();
    let p = x.ncols();
    if p == 0 {
        return Ok((Mat::<f64>::zeros(0, y.ncols()), Mat::<f64>::zeros(0, 0)));
    }
    let mut scales = Vec::with_capacity(p);
    for j in 0..p {
        let mut ss = 0.0_f64;
        for i in 0..n {
            let v = x[(i, j)];
            ss += v * v;
        }
        let norm = ss.sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "{context}: regressor column {j} is identically zero"
            )));
        }
        scales.push(exact_pow2_scale(norm));
    }
    let x_eq = Mat::from_fn(n, p, |i, j| x[(i, j)] / scales[j]);
    let qr = ColPivQrSolver::factor(x_eq.as_ref(), None)?;
    if qr.rank() < p {
        return Err(SoError::SingularMatrix(format!(
            "{context}: rank-deficient regressor matrix (rank {} < {p})",
            qr.rank()
        )));
    }
    let b_eq = qr.solve_ls_mat(y)?;
    let b = Mat::from_fn(p, y.ncols(), |i, j| b_eq[(i, j)] / scales[i]);
    let inv_eq = qr.xtx_pinv()?;
    let mut xtx_inv = Mat::from_fn(p, p, |i, j| inv_eq[(i, j)] / (scales[i] * scales[j]));
    symmetrize(&mut xtx_inv);
    Ok((b, xtx_inv))
}

/// Diagonally equilibrated strict SPD Cholesky factorization $A = D^{-1} C D^{-1}$ with
/// $C = L_C L_C^\top$ and exact conditioning gate $\lambda_{\min}(C) > k \cdot 10^{-12} \lambda_{\max}(C)$.
pub(crate) struct EquilibratedCholesky {
    chol_c: CholeskySolver,
    /// Diagonal equilibration weights $d_i = 2^{-k_i} \approx a_{ii}^{-1/2}$.
    d: Vec<f64>,
}

impl EquilibratedCholesky {
    /// Factor a symmetric matrix strictly without diagonal jitter; fails with
    /// [`SoError::SingularMatrix`] if non-PD or numerically rank-deficient.
    pub(crate) fn factor_strict(a: MatRef<'_, f64>, context: &str) -> SoResult<Self> {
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
            d.push(exact_pow2_scale(diag.sqrt()).recip());
        }
        let c = Mat::from_fn(n, n, |i, j| d[i] * (0.5 * (a[(i, j)] + a[(j, i)])) * d[j]);
        let eig = SymEigSolver::factor(c.as_ref())?;
        let vals = eig.eigenvalues();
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
        let chol_c = CholeskySolver::factor(c.as_ref())?;
        Ok(Self { chol_c, d })
    }

    /// Exact $\log \det(A) = \log \det(C) - 2 \sum_i \ln d_i$.
    pub(crate) fn log_det(&self) -> f64 {
        let sum_log_d: f64 = self.d.iter().map(|&di| di.ln()).sum();
        self.chol_c.log_det() - 2.0 * sum_log_d
    }

    /// Exact lower-triangular Cholesky factor $L_A = D^{-1} L_C$ satisfying $L_A L_A^\top = A$.
    pub(crate) fn lower_factor(&self) -> Mat<f64> {
        let n = self.d.len();
        let lc = self.chol_c.lower_factor();
        Mat::from_fn(
            n,
            n,
            |i, j| if i >= j { lc[(i, j)] / self.d[i] } else { 0.0 },
        )
    }

    /// Solve $A X = B$ via $X = D C^{-1} (D B)$.
    pub(crate) fn solve_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let n = self.d.len();
        let db = Mat::from_fn(n, b.ncols(), |i, j| self.d[i] * b[(i, j)]);
        let y = self.chol_c.solve_mat(db.as_ref())?;
        Ok(Mat::from_fn(n, b.ncols(), |i, j| self.d[i] * y[(i, j)]))
    }

    /// Solve $L_A X = B$ via $X = L_C^{-1} (D B)$.
    pub(crate) fn solve_lower_mat(&self, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let n = self.d.len();
        let db = Mat::from_fn(n, b.ncols(), |i, j| self.d[i] * b[(i, j)]);
        self.chol_c.solve_lower_mat(db.as_ref())
    }

    /// Solve $L_A^\top V = U$ via $L_C^\top W = U$ and $V = D W$.
    pub(crate) fn solve_upper_t_mat(&self, u: MatRef<'_, f64>) -> Mat<f64> {
        let n = self.d.len();
        let ncols = u.ncols();
        let lc = self.chol_c.lower_factor();
        let mut w = u.to_owned_mat();
        for col in 0..ncols {
            for i in (0..n).rev() {
                let mut rhs = w[(i, col)];
                for j in (i + 1)..n {
                    rhs -= lc[(j, i)] * w[(j, col)];
                }
                w[(i, col)] = rhs / lc[(i, i)];
            }
        }
        Mat::from_fn(n, ncols, |i, j| self.d[i] * w[(i, j)])
    }
}

/// Row- and column-equilibrated strict LU factorization $A = D_r A_{\mathrm{eq}} D_c$
/// using exact power-of-two scaling so mixed-scale systems (e.g. `[1e8, 1e-8]`) never trip
/// spurious pivot-ratio singularity errors.
pub(crate) struct EquilibratedLu {
    d_row: Vec<f64>,
    d_col: Vec<f64>,
    lu_eq: LuSolver,
}

impl EquilibratedLu {
    pub(crate) fn factor(a: MatRef<'_, f64>) -> SoResult<Self> {
        let k = a.nrows();
        if k != a.ncols() {
            return Err(SoError::DimensionMismatch {
                context: "EquilibratedLu requires square matrix".to_owned(),
                expected: k,
                actual: a.ncols(),
            });
        }
        let mut d_row = Vec::with_capacity(k);
        for i in 0..k {
            let mut row_max = 0.0_f64;
            for j in 0..k {
                row_max = row_max.max(a[(i, j)].abs());
            }
            if !row_max.is_finite() || row_max <= 0.0 {
                return Err(SoError::SingularMatrix(format!(
                    "EquilibratedLu: zero or non-finite row {i}"
                )));
            }
            d_row.push(exact_pow2_scale(row_max));
        }
        let mut d_col = Vec::with_capacity(k);
        for j in 0..k {
            let mut col_max = 0.0_f64;
            for (i, &dr) in d_row.iter().enumerate() {
                col_max = col_max.max((a[(i, j)] / dr).abs());
            }
            if !col_max.is_finite() || col_max <= 0.0 {
                return Err(SoError::SingularMatrix(format!(
                    "EquilibratedLu: zero or non-finite column {j}"
                )));
            }
            d_col.push(exact_pow2_scale(col_max));
        }
        let a_eq = Mat::from_fn(k, k, |i, j| (a[(i, j)] / d_row[i]) / d_col[j]);
        let lu_eq = LuSolver::factor(a_eq.as_ref())?;
        Ok(Self {
            d_row,
            d_col,
            lu_eq,
        })
    }

    pub(crate) fn log_abs_det(&self) -> f64 {
        let (_, eq_log) = self.lu_eq.log_abs_det();
        let shift: f64 = self
            .d_row
            .iter()
            .chain(self.d_col.iter())
            .map(|&d| d.ln())
            .sum();
        eq_log + shift
    }

    pub(crate) fn solve_mat(&self, rhs: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let k = self.d_row.len();
        let ncols = rhs.ncols();
        let rhs_eq = Mat::from_fn(k, ncols, |i, j| rhs[(i, j)] / self.d_row[i]);
        let y = self.lu_eq.solve_mat(rhs_eq.as_ref())?;
        Ok(Mat::from_fn(k, ncols, |i, j| y[(i, j)] / self.d_col[i]))
    }

    pub(crate) fn inverse(&self) -> SoResult<Mat<f64>> {
        let k = self.d_row.len();
        let inv_eq = self.lu_eq.inverse()?;
        Ok(Mat::from_fn(k, k, |i, j| {
            (inv_eq[(i, j)] / self.d_col[i]) / self.d_row[j]
        }))
    }
}

/// Factor a symmetric positive-definite matrix via Cholesky, returning a tiny scale-relative
/// jitter-stabilized factor only if eigenvalues hover at floating-point zero.
pub(crate) fn cholesky_with_jitter(a: MatRef<'_, f64>) -> SoResult<CholeskySolver> {
    if let Ok(chol) = CholeskySolver::factor(a) {
        return Ok(chol);
    }
    let n = a.nrows();
    let mut scale = 0.0_f64;
    for i in 0..n {
        scale = scale.max(a[(i, i)].abs());
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(SoError::SingularMatrix(
            "matrix has zero or non-finite diagonal scale".to_owned(),
        ));
    }
    for exp in [-12.0_f64, -10.0, -8.0, -6.0] {
        let jitter = scale * 10.0_f64.powf(exp);
        let shifted = Mat::from_fn(n, n, |i, j| {
            let v = 0.5 * (a[(i, j)] + a[(j, i)]);
            if i == j { v + jitter } else { v }
        });
        if let Ok(chol) = CholeskySolver::factor(shifted.as_ref()) {
            return Ok(chol);
        }
    }
    Err(SoError::SingularMatrix(
        "matrix is not positive definite even after diagonal stabilization".to_owned(),
    ))
}

/// Compute a symmetric PSD square root factor $L$ ($L L^\top \approx \Sigma$) suitable
/// for sampling $x = \mu + L z$ even when $\Sigma$ is rank-deficient or zero.
pub(crate) fn psd_sampling_factor(cov: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let n = cov.nrows();
    if n == 0 {
        return Ok(Mat::<f64>::zeros(0, 0));
    }
    let mut max_abs = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            max_abs = max_abs.max(cov[(i, j)].abs());
        }
    }
    if max_abs == 0.0 {
        return Ok(Mat::<f64>::zeros(n, n));
    }
    if let Ok(chol) = CholeskySolver::factor(cov) {
        let low = chol.lower_factor();
        return Ok(Mat::from_fn(
            n,
            n,
            |i, j| if i >= j { low[(i, j)] } else { 0.0 },
        ));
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

/// Compute all complex eigenvalues of a real square matrix $A \in \mathbb{R}^{n \times n}$
/// via Householder reduction to Upper Hessenberg form followed by Francis implicit
/// double-shift QR iteration with Wilkinson exceptional shifts.
pub(crate) fn real_matrix_eigenvalues(a: MatRef<'_, f64>) -> SoResult<Vec<Complex64>> {
    let n = a.nrows();
    if n == 0 || a.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: "real_matrix_eigenvalues (must be square non-empty)".to_owned(),
            expected: n,
            actual: a.ncols(),
        });
    }
    if n == 1 {
        return Ok(vec![Complex64::from_real(a[(0, 0)])]);
    }

    // Step 1: Copy into row-major buffer and reduce to Upper Hessenberg form via Householder reflections.
    let mut h = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            h[i * n + j] = a[(i, j)];
        }
    }

    for k in 0..n.saturating_sub(2) {
        let mut scale = 0.0_f64;
        for i in (k + 1)..n {
            scale += h[i * n + k].abs();
        }
        if scale == 0.0 {
            continue;
        }
        let mut sigma_sq = 0.0_f64;
        let mut v = vec![0.0_f64; n - k - 1];
        for (idx, i) in ((k + 1)..n).enumerate() {
            let scaled = h[i * n + k] / scale;
            v[idx] = scaled;
            sigma_sq += scaled * scaled;
        }
        let norm = sigma_sq.sqrt();
        let alpha = if v[0] >= 0.0 { -norm } else { norm };
        v[0] -= alpha;
        let v_norm_sq: f64 = v.iter().map(|&x| x * x).sum();
        if v_norm_sq <= 1e-300 {
            continue;
        }
        let two_over_vtv = 2.0 / v_norm_sq;

        // Apply H_k from left: H[k+1..n, k..n] -= (2 / v^T v) v (v^T H[k+1..n, k..n])
        for j in k..n {
            let mut dot = 0.0_f64;
            for (idx, i) in ((k + 1)..n).enumerate() {
                dot += v[idx] * h[i * n + j];
            }
            let factor = two_over_vtv * dot;
            for (idx, i) in ((k + 1)..n).enumerate() {
                h[i * n + j] -= factor * v[idx];
            }
        }
        // Apply H_k from right: H[0..n, k+1..n] -= (2 / v^T v) (H[0..n, k+1..n] v) v^T
        for i in 0..n {
            let mut dot = 0.0_f64;
            for (idx, j) in ((k + 1)..n).enumerate() {
                dot += h[i * n + j] * v[idx];
            }
            let factor = two_over_vtv * dot;
            for (idx, j) in ((k + 1)..n).enumerate() {
                h[i * n + j] -= factor * v[idx];
            }
        }
        // Clean sub-subdiagonal numerical noise.
        for i in (k + 2)..n {
            h[i * n + k] = 0.0;
        }
    }

    // Step 2: Implicit Francis double-shift QR iteration.
    let mut eigs = Vec::with_capacity(n);
    let eps = f64::EPSILON;
    let mut hi = n; // active upper index (exclusive): working on [0..hi]
    let max_total_iters = 60 * n;
    let mut total_iters = 0usize;
    let mut stag_iters = 0usize;

    while hi > 0 {
        if hi == 1 {
            eigs.push(Complex64::from_real(h[0]));
            break;
        }

        // Find smallest active block start `lo` where subdiagonal is negligible.
        let mut lo = hi - 1;
        while lo > 0 {
            let sub = h[lo * n + (lo - 1)].abs();
            let diag_sum = h[(lo - 1) * n + (lo - 1)].abs() + h[lo * n + lo].abs();
            let tol = if diag_sum > 0.0 { eps * diag_sum } else { eps };
            if sub <= tol {
                h[lo * n + (lo - 1)] = 0.0;
                break;
            }
            lo -= 1;
        }

        let block_size = hi - lo;
        if block_size == 1 {
            eigs.push(Complex64::from_real(h[(hi - 1) * n + (hi - 1)]));
            hi -= 1;
            stag_iters = 0;
            continue;
        }
        if block_size == 2 {
            let i0 = hi - 2;
            let i1 = hi - 1;
            let a00 = h[i0 * n + i0];
            let a01 = h[i0 * n + i1];
            let a10 = h[i1 * n + i0];
            let a11 = h[i1 * n + i1];
            let half_tr = 0.5 * (a00 + a11);
            let half_diff = 0.5 * (a00 - a11);
            let disc = half_diff * half_diff + a01 * a10;
            if disc >= 0.0 {
                let s = disc.sqrt();
                eigs.push(Complex64::from_real(half_tr + s));
                eigs.push(Complex64::from_real(half_tr - s));
            } else {
                let s = (-disc).sqrt();
                eigs.push(Complex64::new(half_tr, s));
                eigs.push(Complex64::new(half_tr, -s));
            }
            hi -= 2;
            stag_iters = 0;
            continue;
        }

        total_iters += 1;
        stag_iters += 1;
        if total_iters > max_total_iters {
            return Err(SoError::ConvergenceFailure {
                algorithm: "Francis double-shift QR eigensolver".to_owned(),
                iterations: total_iters,
                detail: "failed to converge to real Schur form".to_owned(),
            });
        }

        // Compute double-shift trace `s` and determinant `t`.
        let m1 = hi - 2;
        let m2 = hi - 1;
        let (s_shift, t_shift) = if stag_iters.is_multiple_of(10) {
            // Exceptional Wilkinson shift to break symmetry/cyclic stalls.
            let w = h[m2 * n + m1].abs() + h[m1 * n + (m1 - 1)].abs();
            let s = 1.5 * w;
            let t = 0.4375 * w * w;
            (s, t)
        } else {
            let a = h[m1 * n + m1];
            let b = h[m1 * n + m2];
            let c = h[m2 * n + m1];
            let d = h[m2 * n + m2];
            (a + d, a * d - b * c)
        };

        // First column of M = H^2 - s H + t I for active block [lo..hi].
        let h00 = h[lo * n + lo];
        let h01 = h[lo * n + (lo + 1)];
        let h10 = h[(lo + 1) * n + lo];
        let h11 = h[(lo + 1) * n + (lo + 1)];
        let h21 = h[(lo + 2) * n + (lo + 1)];

        let mut x = h00 * h00 + h01 * h10 - s_shift * h00 + t_shift;
        let mut y = h10 * (h00 + h11 - s_shift);
        let mut z = h10 * h21;

        // Bulge chasing down the active Hessenberg block [lo..hi].
        for k in lo..(hi - 2) {
            let scale = x.abs() + y.abs() + z.abs();
            if scale > 0.0 {
                let xs = x / scale;
                let ys = y / scale;
                let zs = z / scale;
                let norm = (xs * xs + ys * ys + zs * zs).sqrt();
                let sign_x = if xs >= 0.0 { norm } else { -norm };
                let v0 = xs + sign_x;
                let v1 = ys;
                let v2 = zs;
                let v_sq = v0 * v0 + v1 * v1 + v2 * v2;
                if v_sq > 0.0 {
                    let tau = 2.0 / v_sq;
                    let col_start = k.saturating_sub(1).max(lo);
                    for j in col_start..hi {
                        let dot =
                            v0 * h[k * n + j] + v1 * h[(k + 1) * n + j] + v2 * h[(k + 2) * n + j];
                        let f = tau * dot;
                        h[k * n + j] -= f * v0;
                        h[(k + 1) * n + j] -= f * v1;
                        h[(k + 2) * n + j] -= f * v2;
                    }
                    let row_end = (k + 4).min(hi);
                    for i in lo..row_end {
                        let dot =
                            v0 * h[i * n + k] + v1 * h[i * n + (k + 1)] + v2 * h[i * n + (k + 2)];
                        let f = tau * dot;
                        h[i * n + k] -= f * v0;
                        h[i * n + (k + 1)] -= f * v1;
                        h[i * n + (k + 2)] -= f * v2;
                    }
                }
            }
            if k + 3 < hi {
                x = h[(k + 1) * n + k];
                y = h[(k + 2) * n + k];
                z = h[(k + 3) * n + k];
            }
        }

        // Final 2x2 Householder reflection on rows/cols (hi - 2, hi - 1).
        let k_last = hi - 2;
        let x_last = h[k_last * n + (k_last - 1)];
        let y_last = h[(k_last + 1) * n + (k_last - 1)];
        let scale = x_last.abs() + y_last.abs();
        if scale > 0.0 {
            let xs = x_last / scale;
            let ys = y_last / scale;
            let norm = xs.hypot(ys);
            let sign_x = if xs >= 0.0 { norm } else { -norm };
            let v0 = xs + sign_x;
            let v1 = ys;
            let v_sq = v0 * v0 + v1 * v1;
            if v_sq > 0.0 {
                let tau = 2.0 / v_sq;
                for j in (k_last - 1)..hi {
                    let dot = v0 * h[k_last * n + j] + v1 * h[(k_last + 1) * n + j];
                    let f = tau * dot;
                    h[k_last * n + j] -= f * v0;
                    h[(k_last + 1) * n + j] -= f * v1;
                }
                for i in lo..hi {
                    let dot = v0 * h[i * n + k_last] + v1 * h[i * n + (k_last + 1)];
                    let f = tau * dot;
                    h[i * n + k_last] -= f * v0;
                    h[i * n + (k_last + 1)] -= f * v1;
                }
                h[(k_last + 1) * n + (k_last - 1)] = 0.0;
            }
        }
    }

    Ok(eigs)
}
