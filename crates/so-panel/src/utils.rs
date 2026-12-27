//! Internal numerical, linear-algebra, covariance, inference, and serialization helpers
//! shared across `so-panel` modules.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{
    Alternative, CoefficientRow, ConfInt, HypothesisTest, SoError, SoResult, SummaryTable,
    WeightKind, Weights, validate_finite_slice, validate_non_empty,
};
use so_dist::{ChiSquared, ContinuousDist, FisherF, Normal, StudentT};
use so_linalg::{
    ColPivQrSolver, EquilibratedCholesky, LuSolver, Mat, MatRef, SymEigSolver, col_ref_from_slice,
    col_to_vec, mat_from_row_major, mat_mul, mat_mul_t, mat_to_row_major, mat_vec_mul,
    validate_finite_mat,
};
use so_reg::{ClusterSpec, VcovRequest, compute_sandwich_vcov};

use crate::panel::PanelVcovSpec;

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

pub(crate) use so_linalg::symmetrize;

/// Quadratic form $v^\top M v$ mapping bounded subnormal underflow (`< 2^-1075`)
/// to `Ok(0.0)` while preserving overflow and non-finite errors.
pub(crate) fn quad_form(v: &[f64], m: MatRef<'_, f64>) -> SoResult<f64> {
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

/// Symmetric Gram matrix $X^\top X$ that falls back column-by-column via [`safe_norm_sq`]
/// and [`safe_dot`] when bounded entries (`<= 1e100`) have subnormal inner products `< 2^-1075`.
pub(crate) fn safe_gram_xtx(x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    match so_linalg::gram_xtx(x) {
        Ok(g) => Ok(g),
        Err(SoError::NumericalInstability(_)) if so_linalg::mat_max_abs(x)? <= 1e100 => {
            let n = x.nrows();
            let p = x.ncols();
            let cols: Vec<Vec<f64>> = (0..p)
                .map(|j| (0..n).map(|i| x[(i, j)]).collect())
                .collect();
            let mut out = Mat::<f64>::zeros(p, p);
            for j in 0..p {
                out[(j, j)] = safe_norm_sq(&cols[j])?;
                for i in (j + 1)..p {
                    let val = safe_dot(&cols[i], &cols[j])?;
                    out[(i, j)] = val;
                    out[(j, i)] = val;
                }
            }
            Ok(out)
        }
        Err(err) => Err(err),
    }
}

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

/// Inner product that maps bounded subnormal underflow (`< 2^-1075`) to `Ok(0.0)`
/// while preserving overflow and non-finite errors.
pub(crate) fn safe_dot(a: &[f64], b: &[f64]) -> SoResult<f64> {
    match so_linalg::dot(a, b) {
        Ok(v) => Ok(v),
        Err(SoError::NumericalInstability(_))
            if so_linalg::inf_norm(a) <= 1e100 && so_linalg::inf_norm(b) <= 1e100 =>
        {
            Ok(0.0)
        }
        Err(err) => Err(err),
    }
}

/// Strictly invert a symmetric positive-definite matrix using exact power-of-two diagonal
/// equilibration, eigenvalue conditioning check ($\lambda_{\min} > d \cdot 10^{-12} \lambda_{\max}$),
/// and exact Cholesky factorization (zero LU/SVD pseudoinverse fallbacks and zero jitter).
pub(crate) fn invert_symmetric(a: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    if a.nrows() != a.ncols() || a.nrows() == 0 {
        return Err(SoError::InvalidInput(
            "invert_symmetric requires a non-empty square matrix".to_owned(),
        ));
    }
    so_linalg::EquilibratedCholesky::factor_strict(a, "invert_symmetric")?.inverse()
}

/// Solve a (possibly indefinite) symmetric linear system $A x = b$ via symmetric
/// power-of-two equilibration, SVD conditioning check, and exact LU factorization
/// without pseudoinverse fallback.
pub(crate) fn solve_equilibrated_symmetric_lu(
    a: MatRef<'_, f64>,
    rhs: &[f64],
    context: &str,
) -> SoResult<Vec<f64>> {
    let d = a.nrows();
    if d == 0 || a.ncols() != d || rhs.len() != d {
        return Err(SoError::DimensionMismatch {
            context: context.to_owned(),
            expected: d,
            actual: rhs.len(),
        });
    }
    validate_finite_mat(context, a)?;
    let sym = Mat::from_fn(d, d, |i, j| a[(i, j)].midpoint(a[(j, i)]));
    let mut scales = Vec::with_capacity(d);
    for i in 0..d {
        let diag_abs = sym[(i, i)].abs();
        let ref_val = if diag_abs > 0.0 {
            diag_abs
        } else {
            let mut row_max = 0.0_f64;
            for j in 0..d {
                row_max = row_max.max(sym[(i, j)].abs());
            }
            if row_max == 0.0 {
                return Err(SoError::SingularMatrix(format!(
                    "{context}: row {i} is identically zero"
                )));
            }
            row_max
        };
        scales.push(exact_pow2_scale(ref_val.sqrt()).recip());
    }
    let c = Mat::from_fn(d, d, |i, j| scales[i] * sym[(i, j)] * scales[j]);
    let eig = SymEigSolver::factor(c.as_ref())?;
    let cond = eig.condition_number();
    if !cond.is_finite() || cond >= 1.0 / ((d as f64) * 1e-12) {
        return Err(SoError::SingularMatrix(format!(
            "{context}: symmetric system matrix is singular or ill-conditioned (cond={cond:.3e})"
        )));
    }
    let lu = LuSolver::factor(c.as_ref())?;
    let d_rhs: Vec<f64> = rhs
        .iter()
        .zip(scales.iter())
        .map(|(&b, &s)| s * b)
        .collect();
    let y = col_to_vec(lu.solve(col_ref_from_slice(&d_rhs))?.as_ref());
    Ok(y.iter()
        .zip(scales.iter())
        .map(|(&yi, &s)| s * yi)
        .collect())
}

/// Strictly invert the lower Cholesky factor $L$ of an SPD covariance matrix $\Sigma = L L^\top$,
/// returning $L^{-1}$ via exact power-of-two diagonal equilibration without ridge jitter.
pub(crate) fn cholesky_inverse_lower_strict(
    sigma: MatRef<'_, f64>,
    context: &str,
) -> SoResult<Mat<f64>> {
    let m = sigma.nrows();
    if m == 0 || sigma.ncols() != m {
        return Err(SoError::InvalidInput(format!(
            "{context}: covariance matrix must be square and non-empty"
        )));
    }
    so_linalg::EquilibratedCholesky::factor_strict(sigma, context)?
        .solve_lower_mat(Mat::identity(m, m).as_ref())
}

/// Full-rank QR with solutions returned in the original predictor units.
pub(crate) fn equilibrated_qr_full_rank(
    x: MatRef<'_, f64>,
    context: &str,
) -> SoResult<ColPivQrSolver> {
    let qr = ColPivQrSolver::factor_equilibrated(x)?;
    if qr.rank() < x.ncols() {
        return Err(SoError::SingularMatrix(format!(
            "{context}: design matrix is rank-deficient (rank {} < {})",
            qr.rank(),
            x.ncols()
        )));
    }
    Ok(qr)
}

/// Power-of-two equilibration from column norms, optionally divided by √n for CUE.
pub(crate) fn column_scales(x: MatRef<'_, f64>, divisor: f64) -> SoResult<Vec<f64>> {
    (0..x.ncols())
        .map(|j| {
            let col = x.col(j).map_err(so_linalg::map_error)?;
            Ok(exact_pow2_scale(so_linalg::frobenius_norm(col)? / divisor))
        })
        .collect()
}

/// Column-equilibrated full-rank QR factorization of a projected design matrix
/// $\hat{X} = P_Z X$ using **pre-projection** column 2-norm scales from `x_orig`.
///
/// Using pre-projection scales makes $\hat{X}_{\mathrm{eq}} = P_Z (X D_X^{-1})$ invariant to
/// arbitrary mixed regressor scales while preserving zero-first-stage contraction ratios
/// ($\|P_Z x_j\|_2 / \|x_j\|_2 \approx 10^{-15}$ when $X_{\mathrm{endog}} \perp Z$), preventing
/// rounding noise from being inflated to full rank.
pub(crate) fn equilibrated_projected_qr_full_rank(
    x_orig: MatRef<'_, f64>,
    x_hat: MatRef<'_, f64>,
    context: &str,
) -> SoResult<(ColPivQrSolver, Vec<f64>)> {
    let n = x_orig.nrows();
    let k = x_orig.ncols();
    let mut x_scales = Vec::with_capacity(k);
    for j in 0..k {
        let col = x_orig.col(j).map_err(so_linalg::map_error)?;
        let norm = so_linalg::frobenius_norm(col)?;
        if !norm.is_finite() || norm <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "{context}: regressor column {j} is identically zero"
            )));
        }
        x_scales.push(exact_pow2_scale(norm));
    }
    let x_hat_eq = Mat::from_fn(n, k, |i, j| x_hat[(i, j)] / x_scales[j]);
    let qr = ColPivQrSolver::factor(x_hat_eq.as_ref(), Some(1e-10))?;
    if qr.rank() < k {
        return Err(SoError::SingularMatrix(format!(
            "{context}: projected design is rank-deficient or instruments are orthogonal to endogenous regressors (rank {} < {k})",
            qr.rank()
        )));
    }
    Ok((qr, x_scales))
}

/// Column-equilibrated rank-revealing QR factorization returning `(qr, x_eq, col_scales)`.
///
/// Zero columns retain unit scale (`1.0`) so rank deficiency is preserved without division by zero.
pub(crate) fn column_equilibrated_qr(
    x: MatRef<'_, f64>,
) -> SoResult<(ColPivQrSolver, Mat<f64>, Vec<f64>)> {
    let n = x.nrows();
    let p = x.ncols();
    let scales = column_scales(x, 1.0)?;
    let x_eq = Mat::from_fn(n, p, |i, j| x[(i, j)] / scales[j]);
    let qr = ColPivQrSolver::factor(x_eq.as_ref(), None)?;
    Ok((qr, x_eq, scales))
}

/// Unscale least-squares vector solution from [`equilibrated_projected_qr_full_rank`].
pub(crate) fn equilibrated_ls_vec(
    qr: &ColPivQrSolver,
    scales: &[f64],
    y: &[f64],
) -> SoResult<Vec<f64>> {
    let sol = col_to_vec(qr.solve_ls(col_ref_from_slice(y))?.as_ref());
    Ok(sol
        .iter()
        .zip(scales.iter())
        .map(|(&b, &s)| b / s)
        .collect())
}

/// Unscale $(X^\top X)^{-1}$ from [`equilibrated_projected_qr_full_rank`].
pub(crate) fn equilibrated_xtx_inv(qr: &ColPivQrSolver, scales: &[f64]) -> SoResult<Mat<f64>> {
    let p = scales.len();
    let inv_eq = qr.xtx_pinv()?;
    let mut inv = Mat::from_fn(p, p, |i, j| inv_eq[(i, j)] / (scales[i] * scales[j]));
    symmetrize(&mut inv)?;
    Ok(inv)
}

/// Diagonally-equilibrated symmetric positive-eigenvalue Moore–Penrose / invariant generalized
/// inverse and its numerical rank.
///
/// Positive-diagonal rows and columns are scaled by exact power-of-two $D_i = \text{pow2}(\sqrt{A_{ii}})^{-1}$
/// before spectral truncation (`ev > rel_tol * max_ev`), so mixed-scale moment matrices never
/// truncate valid $O(1)$ moments alongside $10^{12}$ moments.
pub(crate) fn psd_pinv_with_rank(a: MatRef<'_, f64>, rel_tol: f64) -> SoResult<(Mat<f64>, usize)> {
    let d = a.nrows();
    if d == 0 || a.ncols() != d {
        return Err(SoError::InvalidInput(
            "psd_pinv_with_rank requires a non-empty square matrix".to_owned(),
        ));
    }
    let sym = Mat::from_fn(d, d, |i, j| a[(i, j)].midpoint(a[(j, i)]));
    let mut scales = Vec::with_capacity(d);
    let mut any_pos = false;
    for i in 0..d {
        let diag = sym[(i, i)];
        if diag.is_finite() && diag > 0.0 {
            scales.push(exact_pow2_scale(diag.sqrt()).recip());
            any_pos = true;
        } else {
            scales.push(0.0);
        }
    }
    if !any_pos {
        return Ok((Mat::<f64>::zeros(d, d), 0));
    }
    let c = Mat::from_fn(d, d, |i, j| scales[i] * sym[(i, j)] * scales[j]);
    let eig = SymEigSolver::factor(c.as_ref())?;
    let (c_pinv, rank) = eig.psd_pinv_with_rank(rel_tol)?;
    let mut pinv = Mat::from_fn(d, d, |i, j| scales[i] * c_pinv[(i, j)] * scales[j]);
    symmetrize(&mut pinv)?;
    Ok((pinv, rank))
}

/// Evaluate the diagonally equilibrated PSD generalized-inverse quadratic form
/// $v^\top A^+ v = (D v)^\top (D A D)^+ (D v)$ and its numerical rank without materializing
/// the unscaled inverse $A^+ = D (D A D)^+ D$, avoiding overflow when $A$ has extreme scales
/// (e.g., $10^{-312}$ or $10^{+300}$).
pub(crate) fn equilibrated_psd_quad_form(
    v: &[f64],
    a: MatRef<'_, f64>,
    rel_tol: f64,
) -> SoResult<(f64, usize)> {
    let d = a.nrows();
    if d == 0 || a.ncols() != d || v.len() != d {
        return Err(SoError::DimensionMismatch {
            context: "equilibrated_psd_quad_form".to_owned(),
            expected: d,
            actual: v.len(),
        });
    }
    let sym = Mat::from_fn(d, d, |i, j| a[(i, j)].midpoint(a[(j, i)]));
    let mut scales = Vec::with_capacity(d);
    let mut any_pos = false;
    for i in 0..d {
        let diag = sym[(i, i)];
        if diag.is_finite() && diag > 0.0 {
            scales.push(exact_pow2_scale(diag.sqrt()).recip());
            any_pos = true;
        } else {
            scales.push(0.0);
        }
    }
    if !any_pos {
        return Ok((0.0, 0));
    }
    let c = Mat::from_fn(d, d, |i, j| (scales[i] * sym[(i, j)]) * scales[j]);
    let eig = SymEigSolver::factor(c.as_ref())?;
    let (c_pinv, rank) = eig.psd_pinv_with_rank(rel_tol)?;
    if rank == 0 {
        return Ok((0.0, 0));
    }
    let dv: Vec<f64> = v
        .iter()
        .zip(scales.iter())
        .map(|(&vi, &si)| vi * si)
        .collect();
    let q = quad_form(&dv, c_pinv.as_ref())?.max(0.0);
    Ok((q, rank))
}

/// Extract column vectors from a matrix for [`so_linalg::HdfeSpec::demean_columns`].
pub(crate) fn mat_to_col_vecs(x: MatRef<'_, f64>) -> Vec<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let mut cols = Vec::with_capacity(p);
    for j in 0..p {
        let mut col = Vec::with_capacity(n);
        for i in 0..n {
            col.push(x[(i, j)]);
        }
        cols.push(col);
    }
    cols
}

/// Assemble a [`Mat<f64>`] from equal-length column vectors.
pub(crate) fn mat_from_col_vecs(cols: &[Vec<f64>], n_rows: usize) -> Mat<f64> {
    let p = cols.len();
    Mat::from_fn(n_rows, p, |i, j| cols[j][i])
}

/// Count distinct `usize` identifiers deterministically.
pub(crate) fn count_distinct(ids: &[usize]) -> usize {
    let set: BTreeSet<usize> = ids.iter().copied().collect();
    set.len()
}

/// Check whether fixed-effect dimension `fe` is strictly nested within cluster dimension `cluster`
/// (every unique FE level maps to exactly one cluster label).
pub(crate) fn is_fe_nested_in_cluster(fe: &[usize], cluster: &[usize]) -> bool {
    if fe.len() != cluster.len() || fe.is_empty() {
        return false;
    }
    let mut map: BTreeMap<usize, usize> = BTreeMap::new();
    for (&f, &c) in fe.iter().zip(cluster.iter()) {
        if let Some(&prev) = map.get(&f) {
            if prev != c {
                return false;
            }
        } else {
            map.insert(f, c);
        }
    }
    true
}

/// Validate design matrix `x` and response vector `y`, returning `(n_obs, n_features)`.
pub(crate) fn validate_xy(
    context: &str,
    x: MatRef<'_, f64>,
    y: &[f64],
) -> SoResult<(usize, usize)> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: design matrix must be non-empty, got {n}x{p}"
        )));
    }
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} response y"),
            expected: n,
            actual: y.len(),
        });
    }
    validate_finite_mat("x", x)?;
    validate_finite_slice("y", y)?;
    Ok((n, p))
}

/// Validate significance level `alpha` lies strictly in `(0, 1)`.
pub(crate) fn validate_alpha(alpha: f64) -> SoResult<()> {
    if !alpha.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "alpha".to_owned(),
            index: 0,
        });
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "significance level alpha must lie strictly in (0, 1), got {alpha}"
        )));
    }
    Ok(())
}

/// Resolve optional column names or generate `["x0", "x1", ...]`.
pub(crate) fn resolve_col_names(p: usize, col_names: Option<&[String]>) -> SoResult<Vec<String>> {
    match col_names {
        Some(names) => {
            if names.len() != p {
                return Err(SoError::DimensionMismatch {
                    context: "col_names".to_owned(),
                    expected: p,
                    actual: names.len(),
                });
            }
            Ok(names.to_vec())
        }
        None => Ok((0..p).map(|j| format!("x{j}")).collect()),
    }
}

/// Return `true` if any column of `x` is a non-zero constant vector (intercept column).
pub(crate) fn has_constant_column(x: MatRef<'_, f64>) -> bool {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 {
        return false;
    }
    for j in 0..p {
        let first = x[(0, j)];
        if first.abs() <= 1e-12 {
            continue;
        }
        let tol = 1e-12 * first.abs().max(1.0);
        let mut is_const = true;
        for i in 1..n {
            if (x[(i, j)] - first).abs() > tol {
                is_const = false;
                break;
            }
        }
        if is_const {
            return true;
        }
    }
    false
}

/// Extract standard errors $\sqrt{\max(V_{jj}, 0)}$ from covariance diagonal.
pub(crate) fn std_errors_from_vcov(vcov: MatRef<'_, f64>) -> Vec<f64> {
    let p = vcov.nrows().min(vcov.ncols());
    (0..p).map(|j| vcov[(j, j)].max(0.0).sqrt()).collect()
}

/// Two-sided standard normal p-value from a z-statistic.
pub(crate) fn normal_two_sided_p(z: f64) -> f64 {
    if !z.is_finite() {
        return 1.0;
    }
    let dist = Normal::standard();
    (2.0 * dist.sf(z.abs())).clamp(0.0, 1.0)
}

/// Upper-tail $\chi^2$ p-value.
pub(crate) fn chi2_sf(stat: f64, df: f64) -> SoResult<f64> {
    let dist = ChiSquared::new(df)?;
    Ok(dist.sf(stat.max(0.0)).clamp(0.0, 1.0))
}

/// Upper-tail $F$ p-value.
pub(crate) fn f_sf(stat: f64, df1: f64, df2: f64) -> SoResult<f64> {
    let dist = FisherF::new(df1, df2)?;
    Ok(dist.sf(stat.max(0.0)).clamp(0.0, 1.0))
}

/// Compute asymptotic normal z-statistics, two-sided p-values, and `(1 - alpha)` CIs.
pub(crate) fn normal_inference(
    params: &[f64],
    std_errors: &[f64],
    alpha: f64,
) -> SoResult<(Vec<f64>, Vec<f64>, Vec<ConfInt>)> {
    validate_alpha(alpha)?;
    let level = 1.0 - alpha;
    let dist = Normal::standard();
    let z_crit = dist.ppf(1.0 - 0.5 * alpha);
    let mut z_vals = Vec::with_capacity(params.len());
    let mut p_vals = Vec::with_capacity(params.len());
    let mut cis = Vec::with_capacity(params.len());

    for (&est, &se) in params.iter().zip(std_errors.iter()) {
        if se > 0.0 && se.is_finite() && est.is_finite() {
            let z = est / se;
            let p = (2.0 * dist.sf(z.abs())).clamp(0.0, 1.0);
            let half = z_crit * se;
            z_vals.push(z);
            p_vals.push(p);
            cis.push(ConfInt::new(est - half, est + half, level)?);
        } else {
            let safe_est = if est.is_finite() { est } else { 0.0 };
            z_vals.push(0.0);
            p_vals.push(1.0);
            cis.push(ConfInt::new(safe_est, safe_est, level)?);
        }
    }
    Ok((z_vals, p_vals, cis))
}

/// Compute finite-sample Student-t statistics, two-sided p-values, and `(1 - alpha)` CIs.
pub(crate) fn t_inference(
    params: &[f64],
    std_errors: &[f64],
    df: f64,
    alpha: f64,
) -> SoResult<(Vec<f64>, Vec<f64>, Vec<ConfInt>)> {
    if !df.is_finite() || df <= 0.0 {
        return normal_inference(params, std_errors, alpha);
    }
    validate_alpha(alpha)?;
    let level = 1.0 - alpha;
    let t_dist = StudentT::new(df)?;
    let t_crit = t_dist.ppf(1.0 - 0.5 * alpha);
    let mut t_vals = Vec::with_capacity(params.len());
    let mut p_vals = Vec::with_capacity(params.len());
    let mut cis = Vec::with_capacity(params.len());

    for (&est, &se) in params.iter().zip(std_errors.iter()) {
        if se > 0.0 && se.is_finite() && est.is_finite() {
            let t = est / se;
            let p = (2.0 * t_dist.sf(t.abs())).clamp(0.0, 1.0);
            let half = t_crit * se;
            t_vals.push(t);
            p_vals.push(p);
            cis.push(ConfInt::new(est - half, est + half, level)?);
        } else {
            let safe_est = if est.is_finite() { est } else { 0.0 };
            t_vals.push(0.0);
            p_vals.push(1.0);
            cis.push(ConfInt::new(safe_est, safe_est, level)?);
        }
    }
    Ok((t_vals, p_vals, cis))
}

/// Compute covariance via `so_reg::compute_sandwich_vcov` from a [`PanelVcovSpec`].
pub(crate) struct SandwichInputs<'a> {
    pub(crate) bread: MatRef<'a, f64>,
    pub(crate) scores: MatRef<'a, f64>,
    pub(crate) spec: &'a PanelVcovSpec,
    pub(crate) df_resid: f64,
    pub(crate) sigma2: Option<f64>,
    pub(crate) hat_diag: Option<&'a [f64]>,
}

/// Refuse leverage-adjusted `HC2`/`HC3`/`HC4` covariance whenever fixed effects are absorbed
/// (`absorbed_dof > 0`), because demeaned-design leverage $\tilde{h}_{ii}$ omits the absorbed
/// fixed-effect projection diagonal $(P_{D, W})_{ii} > 0$ and yields anti-conservative SEs.
pub(crate) fn validate_panel_vcov_for_absorbed_fe(
    spec: &PanelVcovSpec,
    absorbed_dof: usize,
) -> SoResult<()> {
    if absorbed_dof > 0
        && matches!(
            spec,
            PanelVcovSpec::HC2 | PanelVcovSpec::HC3 | PanelVcovSpec::HC4
        )
    {
        return Err(SoError::UnsupportedOperation(
            "HC2, HC3, and HC4 covariance are unsupported when fixed effects are absorbed (absorbed_dof > 0): \
             demeaned-design leverage h_tilde_ii understates full-model leverage h_ii = (P_D)_ii + h_tilde_ii \
             and produces anti-conservative standard errors; use HC0, HC1, or Clustered covariance instead"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Validate ADR-005 `Weights × PanelVcovSpec` compatibility and mandatory refusals.
pub(crate) fn validate_panel_vcov_for_weights(
    spec: &PanelVcovSpec,
    weight_kind: WeightKind,
    has_interior_omission: bool,
    has_zero_weight: bool,
) -> SoResult<()> {
    match weight_kind {
        WeightKind::Sampling => match spec {
            PanelVcovSpec::Homoskedastic => {
                return Err(SoError::InvalidInput(
                    "Weights::Sampling (pweight) does not support Homoskedastic covariance; use HC0, HC1, Clustered, or DriscollKraay"
                        .to_owned(),
                ));
            }
            PanelVcovSpec::HC2 | PanelVcovSpec::HC3 | PanelVcovSpec::HC4 => {
                return Err(SoError::UnsupportedOperation(
                    "Weights::Sampling (pweight) does not support leverage-adjusted HC2/HC3/HC4 covariance; use HC0, HC1, Clustered, or DriscollKraay"
                        .to_owned(),
                ));
            }
            PanelVcovSpec::Hac { .. } => {
                return Err(SoError::UnsupportedOperation(
                    "Weights::Sampling (pweight) does not support 1D HAC covariance; use DriscollKraay for panel time dependence"
                        .to_owned(),
                ));
            }
            _ => {}
        },
        WeightKind::Frequency => {
            if matches!(spec, PanelVcovSpec::Hac { .. }) {
                return Err(SoError::UnsupportedOperation(
                    "Weights::Frequency (fweight) does not support 1D HAC covariance because row replication breaks calendar lag spacing"
                        .to_owned(),
                ));
            }
        }
        WeightKind::Uniform | WeightKind::Analytic => {}
    }

    if matches!(spec, PanelVcovSpec::Hac { .. }) {
        if has_interior_omission {
            return Err(SoError::InvalidInput(
                "HAC covariance is undefined when interior observations were omitted by MissingPolicy::Omit"
                    .to_owned(),
            ));
        }
        if has_zero_weight {
            return Err(SoError::InvalidInput(
                "HAC covariance requires strictly positive weights (w_t > 0) for every retained observation"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

/// Extract active weights aligned to `active_indices` (already strictly positive after
/// zero-weight and HDFE singleton pruning), equilibrating `Analytic`/`Sampling` weights by
/// exact power-of-two scaling (0-ULP mantissa preserving) and returning
/// `(active_weights_norm, weight_scale, n_eff)`.
pub(crate) fn equilibrate_active_weights_for_panel(
    weights: &Weights,
    active_indices: &[usize],
    n_input: usize,
) -> SoResult<(Option<Vec<f64>>, f64, f64)> {
    weights.validate_len(n_input)?;
    let n_act = active_indices.len();
    if n_act == 0 {
        return Err(SoError::InsufficientObservations {
            context: "panel active sample".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    match weights {
        Weights::Uniform => Ok((None, 1.0, n_act as f64)),
        Weights::Frequency(w) => {
            let mut act_w = Vec::with_capacity(n_act);
            let mut total: u64 = 0;
            for &idx in active_indices {
                let wi = w[idx];
                act_w.push(wi);
                total = total.checked_add(wi as u64).ok_or_else(|| {
                    SoError::InvalidInput(
                        "frequency weight sum overflowed u64 precision".to_owned(),
                    )
                })?;
            }
            if total == 0 {
                return Err(SoError::InvalidInput(
                    "sum of active frequency weights must be strictly positive".to_owned(),
                ));
            }
            Ok((Some(act_w), 1.0, total as f64))
        }
        Weights::Analytic(w) | Weights::Sampling(w) => {
            let raw_act: Vec<f64> = active_indices.iter().map(|&i| w[i]).collect();
            let typed_act = if matches!(weights, Weights::Sampling(_)) {
                Weights::Sampling(raw_act.clone())
            } else {
                Weights::Analytic(raw_act.clone())
            };
            let eq_act = typed_act.equilibrated_active(n_act)?;
            let scale = raw_act[0] / eq_act[0];
            Ok((Some(eq_act), scale, n_act as f64))
        }
    }
}

/// Dispatch [`PanelVcovSpec`] to [`so_reg::compute_sandwich_vcov`] and return `(vcov, t_df)`.
pub(crate) fn compute_panel_vcov(inp: &SandwichInputs<'_>) -> SoResult<(Mat<f64>, Option<f64>)> {
    compute_panel_vcov_weighted(inp, WeightKind::Uniform, None, false)
}

/// Dispatch [`PanelVcovSpec`] with ADR-005 weight semantics and interior-omission metadata
/// to [`so_reg::compute_sandwich_vcov`] and return `(vcov, t_df)`.
pub(crate) fn compute_panel_vcov_weighted(
    inp: &SandwichInputs<'_>,
    weight_kind: WeightKind,
    weights: Option<&[f64]>,
    has_interior_omission: bool,
) -> SoResult<(Mat<f64>, Option<f64>)> {
    let kind = inp.spec.to_vcov_kind();
    let mut req = VcovRequest::new(kind, inp.df_resid)
        .with_weight_kind(weight_kind)
        .with_has_interior_omission(has_interior_omission);
    if let Some(w) = weights {
        req.weights = Some(w);
    }
    if let Some(s2) = inp.sigma2 {
        req = req.with_sigma2(s2);
    }
    if let Some(h) = inp.hat_diag {
        req = req.with_hat_diag(h);
    }

    match inp.spec {
        PanelVcovSpec::OneWayCluster { clusters, .. } => {
            let g = count_distinct(clusters);
            req = req.with_cluster(ClusterSpec::OneWay(clusters));
            let vcov = compute_sandwich_vcov(inp.bread, inp.scores, &req)?;
            Ok((vcov, Some((g.saturating_sub(1)).max(1) as f64)))
        }
        PanelVcovSpec::MultiWayCluster {
            clusters, clip_psd, ..
        } => {
            let slices: Vec<&[usize]> = clusters.iter().map(Vec::as_slice).collect();
            let min_g = clusters
                .iter()
                .map(|c| count_distinct(c))
                .min()
                .unwrap_or(2);
            req = req
                .with_cluster(ClusterSpec::MultiWay(slices))
                .with_clip_psd(*clip_psd);
            let vcov = compute_sandwich_vcov(inp.bread, inp.scores, &req)?;
            Ok((vcov, Some((min_g.saturating_sub(1)).max(1) as f64)))
        }
        PanelVcovSpec::DriscollKraay { time_ids, lags } => {
            let t_cnt = count_distinct(time_ids);
            req = req.with_cluster(ClusterSpec::DriscollKraay {
                time_ids,
                lags: *lags,
            });
            let vcov = compute_sandwich_vcov(inp.bread, inp.scores, &req)?;
            Ok((vcov, Some((t_cnt.saturating_sub(1)).max(1) as f64)))
        }
        _ => {
            let vcov = compute_sandwich_vcov(inp.bread, inp.scores, &req)?;
            let df_t = if inp.df_resid.is_finite() && inp.df_resid > 0.0 {
                Some(inp.df_resid)
            } else {
                None
            };
            Ok((vcov, df_t))
        }
    }
}

/// Borrowed parameter arrays for assembling a [`SummaryTable`].
pub(crate) struct CoefTableInput<'a> {
    pub(crate) names: &'a [String],
    pub(crate) estimates: &'a [f64],
    pub(crate) std_errors: &'a [f64],
    pub(crate) statistics: &'a [f64],
    pub(crate) p_values: &'a [f64],
    pub(crate) conf_int: &'a [ConfInt],
}

/// Build a standardized [`SummaryTable`].
pub(crate) fn build_summary_table(
    title: &str,
    metadata: Vec<(String, String)>,
    coefs: &CoefTableInput<'_>,
    notes: Vec<String>,
) -> SummaryTable {
    let mut table = SummaryTable::new(title);
    table.metadata = metadata;
    let m = coefs.names.len();
    table.rows.reserve(m);
    for i in 0..m {
        table.rows.push(CoefficientRow {
            name: coefs.names[i].clone(),
            estimate: coefs.estimates[i],
            std_error: coefs.std_errors[i],
            statistic: coefs.statistics[i],
            p_value: coefs.p_values[i],
            conf_int: coefs.conf_int[i],
        });
    }
    table.notes = notes;
    table
}

/// Linear Wald test $H_0: R \beta = q$ (F-test if `df_resid` is `Some`, else $\chi^2$).
pub(crate) fn wald_linear_test(
    params: &[f64],
    vcov: MatRef<'_, f64>,
    r_mat: MatRef<'_, f64>,
    q_vec: &[f64],
    df_resid: Option<f64>,
) -> SoResult<HypothesisTest> {
    let p = params.len();
    let m = r_mat.nrows();
    if m == 0 {
        return Err(SoError::InvalidInput(
            "Wald test requires at least one restriction row".to_owned(),
        ));
    }
    if r_mat.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "Wald test R columns".to_owned(),
            expected: p,
            actual: r_mat.ncols(),
        });
    }
    if q_vec.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "Wald test q length".to_owned(),
            expected: m,
            actual: q_vec.len(),
        });
    }
    validate_finite_mat("R", r_mat)?;
    validate_finite_slice("q", q_vec)?;

    let rb = mat_vec_mul(r_mat, params)?;
    let diff: Vec<f64> = rb.iter().zip(q_vec.iter()).map(|(&a, &b)| a - b).collect();
    let rv = mat_mul(r_mat, vcov)?;
    let mut rvr = mat_mul_t(rv.as_ref(), r_mat)?;
    symmetrize(&mut rvr)?;

    let (w_stat, rank) = equilibrated_psd_quad_form(&diff, rvr.as_ref(), 1e-10)?;
    if rank == 0 {
        return Err(SoError::SingularMatrix(
            "Wald test covariance block R V R' has numerical rank 0".to_owned(),
        ));
    }
    let rf = rank as f64;

    if let Some(dfr) = df_resid
        && dfr.is_finite()
        && dfr > 0.0
    {
        let f_stat = w_stat / rf;
        let p_val = f_sf(f_stat, rf, dfr)?;
        Ok(HypothesisTest {
            test_name: "Wald F-test".to_owned(),
            statistic: f_stat,
            p_value: p_val,
            df: Some(rf),
            alternative: Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        })
    } else {
        let p_val = chi2_sf(w_stat, rf)?;
        Ok(HypothesisTest {
            test_name: "Wald chi-squared test".to_owned(),
            statistic: w_stat,
            p_value: p_val,
            df: Some(rf),
            alternative: Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        })
    }
}

/// R Type-7 linear-interpolated quantile on a non-empty finite slice.
pub(crate) fn quantile_type7(values: &[f64], prob: f64) -> SoResult<f64> {
    validate_non_empty("quantile", values)?;
    validate_finite_slice("quantile", values)?;
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 1 {
        return Ok(sorted[0]);
    }
    let p = prob.clamp(0.0, 1.0);
    let h = p * ((n - 1) as f64);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let frac = h - (lo as f64);
    Ok(sorted[lo] + frac * (sorted[hi] - sorted[lo]))
}

/// Return `true` iff `vcov` is a finite, strictly positive-definite `(p, p)` covariance matrix
/// (zero-variance or rank-deficient covariances return `false`).
pub(crate) fn vcov_is_full_rank(vcov: MatRef<'_, f64>, p: usize) -> bool {
    if p == 0 || vcov.nrows() != p || vcov.ncols() != p {
        return false;
    }
    if validate_finite_mat("vcov", vcov).is_err() {
        return false;
    }
    let mut diag_inv_sqrt = Vec::with_capacity(p);
    for j in 0..p {
        let dj = vcov[(j, j)];
        if !dj.is_finite() || dj <= 0.0 {
            return false;
        }
        let inv_s = 1.0 / dj.sqrt();
        if !inv_s.is_finite() {
            return false;
        }
        diag_inv_sqrt.push(inv_s);
    }
    let corr = Mat::from_fn(p, p, |i, j| {
        if i == j {
            1.0
        } else {
            let s = vcov[(i, j)].midpoint(vcov[(j, i)]);
            (s * diag_inv_sqrt[i]) * diag_inv_sqrt[j]
        }
    });
    if validate_finite_mat("corr", corr.as_ref()).is_err() {
        return false;
    }
    if EquilibratedCholesky::factor_strict(corr.as_ref(), "vcov_is_full_rank").is_err() {
        return false;
    }
    let Ok(evs) = SymEigSolver::eigenvalues_only(corr.as_ref()) else {
        return false;
    };
    let lmin = evs[0];
    let lmax = evs[p - 1];
    lmin.is_finite() && lmax.is_finite() && lmax > 0.0 && lmin > (p as f64) * 1e-12 * lmax
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_qr_preserves_extreme_columns_and_zero_policy() -> SoResult<()> {
        let scales = [2.0_f64.powi(600), 2.0_f64.powi(-600), 0.0];
        let x = Mat::from_fn(4, 3, |i, j| if i == j { scales[j] } else { 0.0 });
        let (qr, eq, actual) = column_equilibrated_qr(x.as_ref())?;
        assert_eq!(actual, [scales[0], scales[1], 1.0]);
        assert_eq!(qr.rank(), 2);
        assert_eq!((eq[(0, 0)], eq[(1, 1)]), (1., 1.));
        assert_eq!(
            column_scales(x.as_ref(), 2.)?,
            [scales[0] / 2., scales[1] / 2., 1.]
        );
        let design = x.as_ref().subcols(0, 2).map_err(so_linalg::map_error)?;
        assert_eq!(
            equilibrated_projected_qr_full_rank(design, design, "test")?
                .0
                .rank(),
            2
        );
        assert!(matches!(
            equilibrated_projected_qr_full_rank(x.as_ref(), x.as_ref(), "test"),
            Err(SoError::SingularMatrix(_))
        ));
        Ok(())
    }
}
