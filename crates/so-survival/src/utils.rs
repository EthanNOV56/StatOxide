//! Internal validation, linear algebra, statistical inference, and serialization
//! utilities shared across `so-survival` modules.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{
    CoefficientRow, ColumnView, ConfInt, SoError, SoResult, SummaryTable, TableView,
    validate_finite_slice, validate_non_empty,
};
use so_dist::{ChiSquared, ContinuousDist};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, SymEigSolver, col_ref_from_slice,
    mat_from_row_major, mat_to_row_major, validate_finite_mat,
};
use so_special::{NeumaierSum, log_norm_sf, norm_ppf, norm_sf};

/// Exact value of $\frac{1}{2} \ln(2\pi)$.
pub(crate) const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// Serde adapter serializing a [`Mat<f64>`] as `(nrows, ncols, row_major_data)`.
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

/// Validate a non-empty, finite survival duration slice.
///
/// Rejects negative durations always, and rejects zero durations when `strictly_positive` is `true`.
pub(crate) fn validate_durations(
    name: &str,
    durations: &[f64],
    strictly_positive: bool,
) -> SoResult<()> {
    validate_non_empty(name, durations)?;
    validate_finite_slice(name, durations)?;
    for (idx, &t) in durations.iter().enumerate() {
        if strictly_positive {
            if t <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{name}[{idx}] must be strictly positive, got {t}"
                )));
            }
        } else if t < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "{name}[{idx}] must be non-negative, got {t}"
            )));
        }
    }
    Ok(())
}

/// Validate optional non-negative case weights with positive total weight.
///
/// Returns an owned `Vec<f64>` of length `n` (filled with `1.0` when `weights` is `None`).
pub(crate) fn validate_weights_opt(n: usize, weights: Option<&[f64]>) -> SoResult<Vec<f64>> {
    match weights {
        None => Ok(vec![1.0_f64; n]),
        Some(w) => {
            if w.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "survival case weights".to_owned(),
                    expected: n,
                    actual: w.len(),
                });
            }
            validate_finite_slice("weights", w)?;
            let mut sum = 0.0_f64;
            for (idx, &wi) in w.iter().enumerate() {
                if wi < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "weights[{idx}] must be non-negative, got {wi}"
                    )));
                }
                sum += wi;
            }
            if !sum.is_finite() || sum <= 0.0 {
                return Err(SoError::InvalidInput(
                    "sum of case weights must be strictly positive".to_owned(),
                ));
            }
            Ok(w.to_vec())
        }
    }
}

/// Validate significance level `alpha` strictly inside `(0, 1)`.
pub(crate) fn validate_alpha(alpha: f64) -> SoResult<()> {
    if !alpha.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "alpha".to_owned(),
            index: 0,
        });
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "alpha must lie strictly in (0, 1), got {alpha}"
        )));
    }
    Ok(())
}

/// Validate `(x, durations, events)` dimensions, finiteness, and duration positivity.
pub(crate) fn validate_design_survival(
    x: MatRef<'_, f64>,
    durations: &[f64],
    events: &[bool],
    strictly_positive: bool,
    allow_zero_cols: bool,
) -> SoResult<()> {
    validate_durations("durations", durations, strictly_positive)?;
    let n = durations.len();
    if events.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "events".to_owned(),
            expected: n,
            actual: events.len(),
        });
    }
    if x.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: "design matrix rows".to_owned(),
            expected: n,
            actual: x.nrows(),
        });
    }
    if !allow_zero_cols && x.ncols() == 0 {
        return Err(SoError::InvalidInput(
            "design matrix must have at least one covariate column".to_owned(),
        ));
    }
    validate_finite_mat("x", x)?;
    Ok(())
}

/// Resolve explicit column names or generate default `x0, x1, ...` labels.
pub(crate) fn resolve_col_names(p: usize, provided: Option<&[String]>) -> SoResult<Vec<String>> {
    match provided {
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

/// Two-sided standard normal critical value $z_{1 - \alpha/2}$.
#[inline]
pub(crate) fn z_critical(alpha: f64) -> f64 {
    norm_ppf(1.0 - 0.5 * alpha)
}

/// Upper-tail $\chi^2$ survival probability $P(\chi^2_{\text{df}} \ge \text{stat})$.
pub(crate) fn chisq_sf(stat: f64, df: f64) -> SoResult<f64> {
    if !stat.is_finite() {
        return Ok(if stat.is_sign_positive() && stat.is_infinite() {
            0.0
        } else {
            f64::NAN
        });
    }
    if stat <= 0.0 {
        return Ok(1.0);
    }
    let dist = ChiSquared::new(df)?;
    Ok(dist.sf(stat).clamp(0.0, 1.0))
}

/// Extract parameter standard errors $\sqrt{\max(V_{jj}, 0)}$ from a covariance matrix.
pub(crate) fn std_errors_from_vcov(vcov: MatRef<'_, f64>) -> Vec<f64> {
    let p = vcov.nrows().min(vcov.ncols());
    (0..p).map(|j| vcov[(j, j)].max(0.0).sqrt()).collect()
}

/// Build Wald $z$-statistics, two-sided normal $p$-values, and $(1 - \alpha)$ CIs.
pub(crate) fn build_wald_inference(
    estimates: &[f64],
    std_errors: &[f64],
    alpha: f64,
) -> SoResult<(Vec<f64>, Vec<f64>, Vec<ConfInt>)> {
    validate_alpha(alpha)?;
    let p = estimates.len();
    let z_crit = z_critical(alpha);
    let level = 1.0 - alpha;

    let mut z_values = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    let mut conf_int = Vec::with_capacity(p);

    for (&est, &se) in estimates.iter().zip(std_errors.iter()) {
        let (z, pv) = if se > 0.0 && se.is_finite() {
            let zv = est / se;
            let pval = (2.0 * norm_sf(zv.abs())).clamp(0.0, 1.0);
            (zv, pval)
        } else {
            (0.0, 1.0)
        };
        let half_w = if se.is_finite() && se >= 0.0 {
            z_crit * se
        } else {
            0.0
        };
        z_values.push(z);
        p_values.push(pv);
        conf_int.push(ConfInt::new(est - half_w, est + half_w, level)?);
    }

    Ok((z_values, p_values, conf_int))
}

/// Symmetrize a square matrix in place by averaging off-diagonal pairs.
pub(crate) fn symmetrize(m: &mut Mat<f64>) {
    let p = m.nrows();
    for j in 0..p {
        for i in (j + 1)..p {
            let avg = 0.5 * (m[(i, j)] + m[(j, i)]);
            m[(i, j)] = avg;
            m[(j, i)] = avg;
        }
    }
}

/// Dense matrix-matrix product $A B$.
pub(crate) fn mat_mul(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    let mut out = Mat::<f64>::zeros(m, n);
    for j in 0..n {
        for l in 0..k {
            let b_lj = b[(l, j)];
            if b_lj != 0.0 {
                for i in 0..m {
                    out[(i, j)] += a[(i, l)] * b_lj;
                }
            }
        }
    }
    out
}

/// Dense matrix-vector product $A v$.
pub(crate) fn mat_vec_mul(a: MatRef<'_, f64>, v: &[f64]) -> Vec<f64> {
    let m = a.nrows();
    let n = a.ncols();
    let mut out = vec![0.0_f64; m];
    for (j, &vj) in v.iter().enumerate().take(n) {
        if vj != 0.0 {
            for (i, slot) in out.iter_mut().enumerate().take(m) {
                *slot += a[(i, j)] * vj;
            }
        }
    }
    out
}

/// Symmetric quadratic form $v^\top M v$.
pub(crate) fn quad_form(v: &[f64], m: MatRef<'_, f64>) -> f64 {
    let p = v.len();
    let mut acc = 0.0_f64;
    for i in 0..p {
        let vi = v[i];
        if vi == 0.0 {
            continue;
        }
        let mut row_dot = 0.0_f64;
        for (j, &vj) in v.iter().enumerate() {
            row_dot += m[(i, j)] * vj;
        }
        acc += vi * row_dot;
    }
    acc
}

/// Invert a symmetric positive-semidefinite information matrix, returning `(inverse, effective_rank)`.
///
/// Uses exact Cholesky inversion when strictly positive definite, falling back to symmetric
/// eigendecomposition Moore–Penrose pseudoinverse on positive eigenvalues exceeding
/// `1e-12 * max_eig`.
pub(crate) fn invert_info_matrix(info: MatRef<'_, f64>) -> SoResult<(Mat<f64>, usize)> {
    let p = info.nrows();
    if p == 0 {
        return Ok((Mat::<f64>::zeros(0, 0), 0));
    }
    let sym = Mat::from_fn(p, p, |i, j| 0.5 * (info[(i, j)] + info[(j, i)]));
    if let Ok(chol) = CholeskySolver::factor(sym.as_ref()) {
        let mut inv = chol.inverse()?;
        symmetrize(&mut inv);
        if so_linalg::validate_finite_mat("inverse", inv.as_ref()).is_ok() {
            return Ok((inv, p));
        }
    }

    let eig = SymEigSolver::factor(sym.as_ref())?;
    let evals = eig.eigenvalues();
    let evecs = eig.eigenvectors();
    let max_ev = evals.iter().copied().fold(0.0_f64, f64::max);
    if max_ev <= 0.0 || !max_ev.is_finite() {
        return Err(SoError::SingularMatrix(
            "information matrix has no positive eigenvalues".to_owned(),
        ));
    }
    let tol = (p as f64) * 1e-12 * max_ev;
    let mut rank = 0usize;
    let mut inv = Mat::<f64>::zeros(p, p);
    for (k, &ev) in evals.iter().enumerate() {
        if ev > tol {
            rank += 1;
            let inv_ev = 1.0 / ev;
            for j in 0..p {
                let u_jk = evecs[(j, k)] * inv_ev;
                for i in 0..p {
                    inv[(i, j)] += evecs[(i, k)] * u_jk;
                }
            }
        }
    }
    symmetrize(&mut inv);
    Ok((inv, rank))
}

/// Exact power-of-two scale factor `2^floor(log2(v))` for finite positive `v`.
#[inline]
pub(crate) fn exact_pow2_scale(v: f64) -> f64 {
    if !v.is_finite() || v <= 0.0 {
        return 1.0;
    }
    let bits = v.to_bits();
    let exp_bits = (bits >> 52) & 0x7ff;
    if exp_bits == 0 {
        let scaled = v * f64::from_bits((1023_u64 + 64) << 52);
        let e = (((scaled.to_bits() >> 52) & 0x7ff) as i32) - 1023 - 64;
        2.0_f64.powi(e)
    } else {
        f64::from_bits(exp_bits << 52)
    }
}

/// Verify that design matrix `x` (optionally augmented with a leading constant intercept column)
/// has full numerical column rank via power-of-two column-equilibrated pivoted QR.
pub(crate) fn check_design_full_rank(
    x: MatRef<'_, f64>,
    include_intercept: bool,
    context: &str,
) -> SoResult<()> {
    let n = x.nrows();
    let p = x.ncols();
    if p == 0 {
        return Ok(());
    }
    let total_cols = p + usize::from(include_intercept);
    if n < total_cols {
        return Err(SoError::SingularMatrix(format!(
            "{context}: design matrix has fewer rows ({n}) than columns ({total_cols})"
        )));
    }
    let mut x_eq = Mat::<f64>::zeros(n, total_cols);
    let offset = usize::from(include_intercept);
    if include_intercept {
        for i in 0..n {
            x_eq[(i, 0)] = 1.0;
        }
    }
    let nf = n as f64;
    for j in 0..p {
        let mean_j = if include_intercept {
            let mut acc = NeumaierSum::new();
            for i in 0..n {
                acc.add(x[(i, j)]);
            }
            acc.sum() / nf
        } else {
            0.0
        };
        let mut max_abs = 0.0_f64;
        for i in 0..n {
            let v = if include_intercept {
                x[(i, j)] - mean_j
            } else {
                x[(i, j)]
            };
            max_abs = max_abs.max(v.abs());
        }
        if !max_abs.is_finite() || max_abs == 0.0 {
            let detail = if include_intercept {
                format!("{context}: design column {j} is constant (collinear with intercept)")
            } else {
                format!("{context}: design column {j} is identically zero")
            };
            return Err(SoError::SingularMatrix(detail));
        }
        let s = exact_pow2_scale(max_abs);
        for i in 0..n {
            let v = if include_intercept {
                x[(i, j)] - mean_j
            } else {
                x[(i, j)]
            };
            x_eq[(i, offset + j)] = v / s;
        }
    }
    let qr = ColPivQrSolver::factor(x_eq.as_ref(), None)?;
    if qr.rank() < total_cols {
        return Err(SoError::SingularMatrix(format!(
            "{context}: design matrix is rank-deficient (rank {} < {total_cols})",
            qr.rank()
        )));
    }
    Ok(())
}

/// Center (when `center` is `true`) and exact-power-of-two equilibrate covariate columns.
/// Returns `(x_eq, centers, scales)` satisfying `x[(i, j)] = centers[j] + scales[j] * x_eq[(i, j)]`.
pub(crate) fn equilibrate_design(
    x: MatRef<'_, f64>,
    center: bool,
) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let n = x.nrows();
    let p = x.ncols();
    let nf = (n.max(1)) as f64;
    let mut centers = vec![0.0_f64; p];
    let mut scales = vec![1.0_f64; p];
    let mut x_eq = Mat::<f64>::zeros(n, p);
    for j in 0..p {
        let cj = if center && n > 0 {
            let mut acc = NeumaierSum::new();
            for i in 0..n {
                acc.add(x[(i, j)]);
            }
            acc.sum() / nf
        } else {
            0.0
        };
        centers[j] = cj;
        let mut ss = 0.0_f64;
        let mut max_abs = 0.0_f64;
        for i in 0..n {
            let d = x[(i, j)] - cj;
            ss += d * d;
            max_abs = max_abs.max(d.abs());
        }
        let rms = (ss / nf).sqrt();
        let ref_scale = if rms.is_finite() && rms > 0.0 {
            rms
        } else {
            max_abs
        };
        let sj = if ref_scale.is_finite() && ref_scale > 0.0 {
            exact_pow2_scale(ref_scale)
        } else {
            1.0
        };
        scales[j] = sj;
        let inv_sj = 1.0 / sj;
        for i in 0..n {
            x_eq[(i, j)] = (x[(i, j)] - cj) * inv_sj;
        }
    }
    (x_eq, centers, scales)
}

/// Compute exact power-of-two column RMS scales for a row-major centered design matrix.
pub(crate) fn compute_centered_col_scales(
    x_centered_rm: &[f64],
    n: usize,
    p: usize,
    weights: Option<&[f64]>,
) -> Vec<f64> {
    let mut scales = vec![1.0_f64; p];
    if n == 0 || p == 0 {
        return scales;
    }
    let w_tot = weights.map_or(n as f64, |w| w.iter().sum::<f64>().max(1e-300));
    for (j, slot) in scales.iter_mut().enumerate() {
        let mut ss = 0.0_f64;
        let mut max_abs = 0.0_f64;
        for i in 0..n {
            let v = x_centered_rm[i * p + j];
            let wi = weights.map_or(1.0, |w| w[i]);
            ss += wi * v * v;
            max_abs = max_abs.max(v.abs());
        }
        let rms = (ss / w_tot).sqrt();
        let ref_scale = if rms.is_finite() && rms > 0.0 {
            rms
        } else {
            max_abs
        };
        if ref_scale.is_finite() && ref_scale > 0.0 {
            *slot = exact_pow2_scale(ref_scale);
        }
    }
    scales
}

/// Strictly invert a symmetric positive-definite observed Fisher information matrix via
/// diagonal equilibration, spectral condition verification, and exact Cholesky inversion.
///
/// Rejects rank-deficient, indefinite, or non-finite Fisher matrices loudly with
/// [`SoError::SingularMatrix`] (zero Moore–Penrose pseudoinverse fallback).
pub(crate) fn invert_spd_fisher(info: MatRef<'_, f64>, context: &str) -> SoResult<Mat<f64>> {
    let p = info.nrows();
    if p == 0 {
        return Ok(Mat::<f64>::zeros(0, 0));
    }
    let sym = Mat::from_fn(p, p, |i, j| 0.5 * (info[(i, j)] + info[(j, i)]));
    let mut diag_sqrt = Vec::with_capacity(p);
    for j in 0..p {
        let djj = sym[(j, j)];
        if !djj.is_finite() || djj <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "{context}: observed Fisher information is not positive definite (diagonal[{j}] = {djj:.3e})"
            )));
        }
        diag_sqrt.push(djj.sqrt());
    }
    let mut corr = Mat::from_fn(p, p, |i, j| {
        if i == j {
            1.0
        } else {
            (sym[(i, j)] / diag_sqrt[i]) / diag_sqrt[j]
        }
    });
    symmetrize(&mut corr);

    let eig = SymEigSolver::factor(corr.as_ref())?;
    let evals = eig.eigenvalues();
    let lmin = evals.iter().copied().fold(f64::INFINITY, f64::min);
    let lmax = evals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !lmin.is_finite() || !lmax.is_finite() || lmax <= 0.0 || lmin <= (p as f64) * 1e-12 * lmax {
        return Err(SoError::SingularMatrix(format!(
            "{context}: observed Fisher information is rank-deficient or non-positive-definite (min_eig = {lmin:.3e}, max_eig = {lmax:.3e})"
        )));
    }

    let chol = CholeskySolver::factor(corr.as_ref()).map_err(|_| {
        SoError::SingularMatrix(format!(
            "{context}: observed Fisher information failed SPD Cholesky factorization"
        ))
    })?;
    let c_inv = chol.inverse()?;
    let mut inv = Mat::from_fn(p, p, |i, j| (c_inv[(i, j)] / diag_sqrt[i]) / diag_sqrt[j]);
    symmetrize(&mut inv);
    if so_linalg::validate_finite_mat("inverse", inv.as_ref()).is_err() {
        return Err(SoError::SingularMatrix(format!(
            "{context}: inverted Fisher information contains non-finite entries"
        )));
    }
    Ok(inv)
}

/// Validated null-equilibrated Cholesky factorization of a Cox partial-likelihood observed
/// Fisher information matrix $\hat{I}(\hat{\beta}) = D_0 C(\hat{\beta}) D_0$.
pub(crate) struct CoxFisherFactor {
    chol_c1: CholeskySolver,
    d0: Vec<f64>,
    pub(crate) min_rel_eig: f64,
}

impl CoxFisherFactor {
    /// Solve $\hat{I}(\hat{\beta})\, c = u$ in equilibrated coordinates via exact Cholesky
    /// triangular solves (never forming a pseudoinverse).
    pub(crate) fn solve(&self, u: &[f64]) -> SoResult<Vec<f64>> {
        let p = self.d0.len();
        if p == 0 {
            return Ok(Vec::new());
        }
        let rhs: Vec<f64> = u
            .iter()
            .zip(self.d0.iter())
            .map(|(&ui, &d)| ui / d)
            .collect();
        let sol_c1 = self.chol_c1.solve(col_ref_from_slice(&rhs))?;
        let mut out = Vec::with_capacity(p);
        for (i, &si) in sol_c1.iter().enumerate() {
            let v = si / self.d0[i];
            if !v.is_finite() {
                return Err(SoError::NumericalInstability(
                    "Cox Fisher Cholesky solve produced non-finite contribution".to_owned(),
                ));
            }
            out.push(v);
        }
        Ok(out)
    }

    /// Invert $\hat{I}(\hat{\beta})^{-1} = D_0^{-1} C(\hat{\beta})^{-1} D_0^{-1}$.
    pub(crate) fn inverse(&self, context: &str) -> SoResult<Mat<f64>> {
        let p = self.d0.len();
        if p == 0 {
            return Ok(Mat::<f64>::zeros(0, 0));
        }
        let c1_inv = self.chol_c1.inverse()?;
        let mut inv = Mat::from_fn(p, p, |i, j| (c1_inv[(i, j)] / self.d0[i]) / self.d0[j]);
        symmetrize(&mut inv);
        if so_linalg::validate_finite_mat("inverse", inv.as_ref()).is_err() {
            return Err(SoError::NumericalInstability(format!(
                "{context}: inverted observed Fisher information contains non-finite entries"
            )));
        }
        Ok(inv)
    }
}

/// Scale-invariant null-equilibrated Cox/Fine-Gray partial-likelihood Fisher validation and
/// exact Cholesky factorization.
///
/// 1. Validates full-rank design identifiability from null Fisher information $\hat{I}(0)$
///    (returning [`SoError::SingularMatrix`] on zero-variance or collinear covariates).
/// 2. Forms scale-free relative curvature $C(\hat{\beta})_{ab} = \hat{I}_{ab}(\hat{\beta}) /
///    \sqrt{\hat{I}_{aa}(0)\hat{I}_{bb}(0)}$ and rejects partial/monotone separation whenever
///    diagonal curvature ratio $\le 10^{-8}$, $\lambda_{\min}(C(\hat{\beta})) \le 10^{-8}$,
///    or Cholesky fails (returning [`SoError::NumericalInstability`]).
pub(crate) fn validate_and_factor_cox_fisher(
    info_null: MatRef<'_, f64>,
    info_final: MatRef<'_, f64>,
    context: &str,
) -> SoResult<CoxFisherFactor> {
    let p = info_null.nrows();
    if p == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: empty Fisher information matrix"
        )));
    }
    let sym0 = Mat::from_fn(p, p, |i, j| 0.5 * (info_null[(i, j)] + info_null[(j, i)]));
    let mut d0 = Vec::with_capacity(p);
    for j in 0..p {
        let i0jj = sym0[(j, j)];
        if !i0jj.is_finite() || i0jj <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "{context}: covariate {j} has zero variance across active event risk sets"
            )));
        }
        d0.push(i0jj.sqrt());
    }
    let mut c0 = Mat::from_fn(p, p, |i, j| {
        if i == j {
            1.0
        } else {
            (sym0[(i, j)] / d0[i]) / d0[j]
        }
    });
    symmetrize(&mut c0);

    let eig0 = SymEigSolver::factor(c0.as_ref())?;
    let ev0 = eig0.eigenvalues();
    let lmin0 = ev0.iter().copied().fold(f64::INFINITY, f64::min);
    let lmax0 = ev0.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !lmin0.is_finite()
        || !lmax0.is_finite()
        || lmax0 <= 0.0
        || lmin0 <= (p as f64) * 1e-12 * lmax0
    {
        return Err(SoError::SingularMatrix(format!(
            "{context}: design matrix is collinear across active event risk sets (min_rel_eig = {:.3e})",
            lmin0 / lmax0.max(1e-300)
        )));
    }

    let sym1 = Mat::from_fn(p, p, |i, j| 0.5 * (info_final[(i, j)] + info_final[(j, i)]));
    for j in 0..p {
        let ratio = sym1[(j, j)] / sym0[(j, j)];
        if !ratio.is_finite() || ratio <= 1e-8 {
            return Err(SoError::NumericalInstability(format!(
                "{context}: partial likelihood separation / monotone likelihood detected (diagonal curvature ratio[{j}] = {ratio:.3e})"
            )));
        }
    }
    let mut c1 = Mat::from_fn(p, p, |i, j| (sym1[(i, j)] / d0[i]) / d0[j]);
    symmetrize(&mut c1);

    let eig1 = SymEigSolver::factor(c1.as_ref())?;
    let ev1 = eig1.eigenvalues();
    let lmin1 = ev1.iter().copied().fold(f64::INFINITY, f64::min);
    let lmax1 = ev1.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min_rel_eig = lmin1 / lmax1.max(1e-300);
    if !lmin1.is_finite()
        || !lmax1.is_finite()
        || lmax1 <= 0.0
        || lmin1 <= 1e-8
        || lmin1 <= (p as f64) * 1e-12 * lmax1
    {
        return Err(SoError::NumericalInstability(format!(
            "{context}: partial likelihood separation / monotone likelihood detected: observed Fisher curvature collapsed (min_eig = {lmin1:.3e}, min_rel_eig = {min_rel_eig:.3e})"
        )));
    }

    let chol_c1 = CholeskySolver::factor(c1.as_ref()).map_err(|_| {
        SoError::NumericalInstability(format!(
            "{context}: partial likelihood separation / monotone likelihood detected: Fisher matrix failed SPD Cholesky"
        ))
    })?;
    Ok(CoxFisherFactor {
        chol_c1,
        d0,
        min_rel_eig,
    })
}

/// Scale-invariant null-equilibrated Cox/Fine-Gray partial-likelihood Fisher validation and
/// exact Cholesky inversion.
///
/// Returns `(naive_vcov, min_rel_eig)`.
pub(crate) fn validate_and_invert_cox_fisher(
    info_null: MatRef<'_, f64>,
    info_final: MatRef<'_, f64>,
    context: &str,
) -> SoResult<(Mat<f64>, f64)> {
    if info_null.nrows() == 0 {
        return Ok((Mat::<f64>::zeros(0, 0), 1.0));
    }
    let factor = validate_and_factor_cox_fisher(info_null, info_final, context)?;
    let inv = factor.inverse(context)?;
    Ok((inv, factor.min_rel_eig))
}

/// Dispatch Fisher inversion for Cox/Fine-Gray models according to penalization regime:
/// - Unpenalized (`penalizer == 0.0`): strict null-equilibrated validation via [`validate_and_invert_cox_fisher`].
/// - Ridge / Elastic-Net (`l1_ratio < 1.0`): strict SPD inversion on ridge-augmented Hessian.
/// - Pure L1 Lasso (`l1_ratio == 1.0`): strict SPD inversion on the active non-zero support submatrix.
pub(crate) fn invert_penalized_cox_fisher(
    info_null: MatRef<'_, f64>,
    info_final: MatRef<'_, f64>,
    beta: &[f64],
    penalizer: f64,
    l1_ratio: f64,
    context: &str,
) -> SoResult<Mat<f64>> {
    if penalizer == 0.0 {
        return validate_and_invert_cox_fisher(info_null, info_final, context).map(|(v, _)| v);
    }
    if l1_ratio < 1.0 {
        return invert_spd_fisher(info_final, context);
    }
    let p = beta.len();
    let active: Vec<usize> = beta
        .iter()
        .enumerate()
        .filter_map(|(j, &b)| (b.abs() > 0.0).then_some(j))
        .collect();
    if active.is_empty() {
        return Ok(Mat::<f64>::zeros(p, p));
    }
    let k = active.len();
    let sub_info = Mat::from_fn(k, k, |a, b| info_final[(active[a], active[b])]);
    let sub_inv = invert_spd_fisher(sub_info.as_ref(), context)?;
    let mut full = Mat::<f64>::zeros(p, p);
    for a in 0..k {
        for b in 0..k {
            full[(active[a], active[b])] = sub_inv[(a, b)];
        }
    }
    symmetrize(&mut full);
    Ok(full)
}

/// Solve $(I + \delta I_p) \Delta = g$ for Newton–Raphson ascent on a concave log-likelihood.
///
/// Uses Cholesky directly when $I$ is strictly SPD, otherwise applies escalating Levenberg–Marquardt
/// diagonal damping so the returned step is always a strict ascent direction ($g^\top \Delta > 0$).
pub(crate) fn solve_damped_spd(info: MatRef<'_, f64>, rhs: &[f64]) -> SoResult<Vec<f64>> {
    let p = info.nrows();
    if p == 0 {
        return Ok(Vec::new());
    }
    let sym = Mat::from_fn(p, p, |i, j| 0.5 * (info[(i, j)] + info[(j, i)]));
    let max_diag = (0..p).map(|i| sym[(i, i)].abs()).fold(0.0_f64, f64::max);
    if !max_diag.is_finite() || max_diag == 0.0 {
        return Ok(vec![0.0; p]);
    }
    let fallback_s = exact_pow2_scale(max_diag.sqrt());
    let scales: Vec<f64> = (0..p)
        .map(|i| {
            let d = sym[(i, i)].abs();
            if d.is_finite() && d > 0.0 {
                exact_pow2_scale(d.sqrt())
            } else {
                fallback_s
            }
        })
        .collect();
    let eq = Mat::from_fn(p, p, |i, j| (sym[(i, j)] / scales[i]) / scales[j]);
    let rhs_eq: Vec<f64> = (0..p).map(|i| rhs[i] / scales[i]).collect();
    let rhs_col = col_ref_from_slice(&rhs_eq);

    if let Ok(chol) = CholeskySolver::factor(eq.as_ref()) {
        let sol = chol.solve(rhs_col)?;
        let out: Vec<f64> = sol
            .iter()
            .enumerate()
            .map(|(i, &v)| v / scales[i])
            .collect();
        if out.iter().all(|v| v.is_finite()) {
            return Ok(out);
        }
    }

    let eq_max = (0..p).map(|i| eq[(i, i)].abs()).fold(0.0_f64, f64::max);
    let mut damp = 1e-8 * eq_max.max(f64::MIN_POSITIVE);
    let mut damped = eq;
    for _ in 0..16 {
        for i in 0..p {
            damped[(i, i)] += damp;
        }
        if let Ok(chol) = CholeskySolver::factor(damped.as_ref()) {
            let sol = chol.solve(rhs_col)?;
            let out: Vec<f64> = sol
                .iter()
                .enumerate()
                .map(|(i, &v)| v / scales[i])
                .collect();
            if out.iter().all(|v| v.is_finite()) {
                return Ok(out);
            }
        }
        damp *= 10.0;
    }

    // Spectral fallback ensuring strict ascent along positive-curvature directions.
    let (inv, _) = invert_info_matrix(info)?;
    Ok(mat_vec_mul(inv.as_ref(), rhs))
}

/// Inputs bundled for constructing a formatted [`SummaryTable`].
pub(crate) struct SummarySpec<'a> {
    pub(crate) title: &'a str,
    pub(crate) metadata: Vec<(String, String)>,
    pub(crate) col_names: &'a [String],
    pub(crate) estimates: &'a [f64],
    pub(crate) std_errors: &'a [f64],
    pub(crate) z_values: &'a [f64],
    pub(crate) p_values: &'a [f64],
    pub(crate) conf_int: &'a [ConfInt],
    pub(crate) notes: Vec<String>,
}

/// Assemble a standardized [`SummaryTable`] from coefficient vectors and metadata.
pub(crate) fn build_summary_table(spec: &SummarySpec<'_>) -> SummaryTable {
    let mut table = SummaryTable::new(spec.title);
    table.metadata = spec.metadata.clone();
    table.notes = spec.notes.clone();
    for i in 0..spec.estimates.len() {
        let name = spec
            .col_names
            .get(i)
            .cloned()
            .unwrap_or_else(|| format!("x{i}"));
        table.rows.push(CoefficientRow {
            name,
            estimate: spec.estimates[i],
            std_error: spec.std_errors[i],
            statistic: spec.z_values[i],
            p_value: spec.p_values[i],
            conf_int: spec.conf_int[i],
        });
    }
    table
}

/// Extract a boolean event indicator column from a [`TableView`].
///
/// Accepts `Bool`, `I64` (`0`/`1`), or `F64` (`0.0`/`1.0`) columns.
pub(crate) fn extract_event_column(table: &TableView<'_>, event_col: &str) -> SoResult<Vec<bool>> {
    match table.column(event_col)? {
        ColumnView::Bool(vals) => Ok(vals.to_vec()),
        ColumnView::I64(vals) => {
            let mut out = Vec::with_capacity(vals.len());
            for (idx, &v) in vals.iter().enumerate() {
                match v {
                    0 => out.push(false),
                    1 => out.push(true),
                    _ => {
                        return Err(SoError::InvalidInput(format!(
                            "event column `{event_col}`[{idx}] must be 0 or 1, got {v}"
                        )));
                    }
                }
            }
            Ok(out)
        }
        ColumnView::F64(vals) => {
            let mut out = Vec::with_capacity(vals.len());
            for (idx, &v) in vals.iter().enumerate() {
                if !v.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: event_col.to_owned(),
                        index: idx,
                    });
                }
                if v == 0.0 {
                    out.push(false);
                } else if v == 1.0 {
                    out.push(true);
                } else {
                    return Err(SoError::InvalidInput(format!(
                        "event column `{event_col}`[{idx}] must be 0.0 or 1.0, got {v}"
                    )));
                }
            }
            Ok(out)
        }
        other => Err(SoError::InvalidInput(format!(
            "event column `{event_col}` has unsupported type `{}`; expected bool, i64, or f64",
            other.dtype_name()
        ))),
    }
}

/// Overflow- and underflow-safe derivative $\frac{d}{dz} \ln \Phi(-z) = -\frac{\phi(z)}{\Phi(-z)}$.
///
/// Uses `log_norm_sf` for $z \le 25$ and Laplace's exact continued fraction for $z > 25$.
#[inline]
pub(crate) fn log_norm_sf_deriv(z: f64) -> f64 {
    if z > 25.0 {
        // Laplace continued fraction: phi(z) / Phi(-z) = z + 1/(z + 2/(z + 3/(z + ...)))
        let mut cf = z;
        for k in (1..=8).rev() {
            cf = z + (k as f64) / cf;
        }
        -cf
    } else {
        let log_phi = -HALF_LN_2PI - 0.5 * z * z;
        let log_sf = log_norm_sf(z);
        -(log_phi - log_sf).exp()
    }
}

/// Overflow- and underflow-safe derivative $\frac{d}{dz} \ln \Phi(z) = +\frac{\phi(z)}{\Phi(z)}$.
#[inline]
pub(crate) fn log_norm_cdf_deriv(z: f64) -> f64 {
    -log_norm_sf_deriv(-z)
}
