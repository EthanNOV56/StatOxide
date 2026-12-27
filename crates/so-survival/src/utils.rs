//! Internal validation, linear algebra, statistical inference, and serialization
//! utilities shared across `so-survival` modules.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{
    CoefficientRow, ColumnView, ConfInt, SoError, SoResult, SummaryTable, TableView,
    validate_finite_slice, validate_non_empty,
};
use so_dist::{ChiSquared, ContinuousDist};
use so_linalg::{
    CholeskyJitterPolicy, CholeskySolver, EquilibratedCholesky, Mat, MatRef, SymEigSolver,
    accurate_mean_and_residuals, col_ref_from_slice, col_to_vec, factor_equilibrated_qr_mat,
    inf_norm, invert_symmetric_spd, l2_norm, mat_from_row_major, mat_max_abs, mat_to_row_major,
    mat_vec_mul, neumaier_sum, validate_finite_mat, weighted_l2_norm,
};
use so_special::{log_norm_sf, norm_ppf, norm_sf};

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

pub(crate) use so_linalg::symmetrize;

/// Evaluate $v^\top M v$, mapping bounded nonzero subnormal underflow (`< 2^-1075`) to `0.0`.
pub(crate) fn quad_form(v: &[f64], m: MatRef<'_, f64>) -> SoResult<f64> {
    match so_linalg::quad_form(v, m) {
        Ok(q) => Ok(q),
        Err(SoError::NumericalInstability(_)) if inf_norm(v) <= 1e80 && mat_max_abs(m)? <= 1e80 => {
            Ok(0.0)
        }
        Err(e) => Err(e),
    }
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

/// Invert a symmetric positive-semidefinite information matrix, returning `(inverse, effective_rank)`.
///
/// Uses exact Cholesky inversion when strictly positive definite, falling back to symmetric
/// eigendecomposition Moore–Penrose pseudoinverse on positive eigenvalues exceeding
/// `p * 1e-12 * max_eig`.
pub(crate) fn invert_info_matrix(info: MatRef<'_, f64>) -> SoResult<(Mat<f64>, usize)> {
    let p = info.nrows();
    if p == 0 {
        return Ok((Mat::<f64>::zeros(0, 0), 0));
    }
    let sym = Mat::from_fn(p, p, |i, j| info[(i, j)].midpoint(info[(j, i)]));
    if let Ok(chol) = CholeskySolver::factor(sym.as_ref()) {
        let mut inv = chol.inverse()?;
        symmetrize(&mut inv)?;
        if so_linalg::validate_finite_mat("inverse", inv.as_ref()).is_ok() {
            return Ok((inv, p));
        }
    }

    let eig = SymEigSolver::factor(sym.as_ref())?;
    let (inv, rank) = eig.psd_pinv_with_rank((p as f64) * 1e-12)?;
    if rank == 0 {
        return Err(SoError::SingularMatrix(
            "information matrix has no positive eigenvalues".into(),
        ));
    }
    Ok((inv, rank))
}

pub(crate) use so_linalg::exact_pow2_scale;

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
    let mut x_aug = Mat::<f64>::zeros(n, total_cols);
    let offset = usize::from(include_intercept);
    if include_intercept {
        for i in 0..n {
            x_aug[(i, 0)] = 1.0;
        }
    }
    let mut col_buf = vec![0.0_f64; n];
    for j in 0..p {
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = x[(i, j)];
        }
        if include_intercept {
            let parts = accurate_mean_and_residuals(&col_buf)?;
            for (i, &r) in parts.residuals.iter().enumerate() {
                x_aug[(i, offset + j)] = r;
            }
        } else {
            for (i, &v) in col_buf.iter().enumerate() {
                x_aug[(i, offset + j)] = v;
            }
        }
    }
    let (qr, _, is_zero, _) = factor_equilibrated_qr_mat(x_aug.as_ref(), n)?;
    for j in 0..p {
        if is_zero[offset + j] {
            let detail = if include_intercept {
                format!("{context}: design column {j} is constant (collinear with intercept)")
            } else {
                format!("{context}: design column {j} is identically zero")
            };
            return Err(SoError::SingularMatrix(detail));
        }
    }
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
) -> SoResult<(Mat<f64>, Vec<f64>, Vec<f64>)> {
    let n = x.nrows();
    let p = x.ncols();
    let nf = (n.max(1)) as f64;
    let mut centers = vec![0.0_f64; p];
    let mut scales = vec![1.0_f64; p];
    let mut x_eq = Mat::<f64>::zeros(n, p);
    if n == 0 || p == 0 {
        return Ok((x_eq, centers, scales));
    }
    let mut col_buf = vec![0.0_f64; n];
    for j in 0..p {
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = x[(i, j)];
        }
        let (cj, vals) = if center {
            let parts = accurate_mean_and_residuals(&col_buf)?;
            (parts.mean, parts.residuals)
        } else {
            (0.0, col_buf.clone())
        };
        centers[j] = cj;
        let norm = l2_norm(&vals);
        let rms = norm / nf.sqrt();
        let max_abs = inf_norm(&vals);
        let ref_scale = if rms.is_finite() && rms > 0.0 {
            rms
        } else {
            max_abs
        };
        let sj = if ref_scale.is_finite() && ref_scale > 0.0 {
            exact_pow2_scale(ref_scale).max(f64::MIN_POSITIVE)
        } else {
            1.0
        };
        scales[j] = sj;
        for (i, &d) in vals.iter().enumerate() {
            x_eq[(i, j)] = d / sj;
        }
    }
    Ok((x_eq, centers, scales))
}

/// Compute exact power-of-two column RMS scales for a row-major centered design matrix.
pub(crate) fn compute_centered_col_scales(
    x_centered_rm: &[f64],
    n: usize,
    p: usize,
    weights: Option<&[f64]>,
) -> SoResult<Vec<f64>> {
    let mut scales = vec![1.0_f64; p];
    if n == 0 || p == 0 {
        return Ok(scales);
    }
    let w_norm_opt = if let Some(w) = weights {
        let w_max = inf_norm(w);
        if w_max.is_finite() && w_max > 0.0 {
            let w_scale = exact_pow2_scale(w_max);
            let w_norm: Vec<f64> = w.iter().map(|&wi| wi / w_scale).collect();
            let w_tot = neumaier_sum(&w_norm)?.max(f64::MIN_POSITIVE);
            Some((w_norm, w_tot.sqrt()))
        } else {
            None
        }
    } else {
        None
    };
    let n_sqrt = (n as f64).sqrt();
    let mut col_buf = vec![0.0_f64; n];
    for (j, slot) in scales.iter_mut().enumerate() {
        for (i, dst) in col_buf.iter_mut().enumerate() {
            *dst = x_centered_rm[i * p + j];
        }
        let max_abs = inf_norm(&col_buf);
        if !max_abs.is_finite() || max_abs == 0.0 {
            continue;
        }
        let sx = exact_pow2_scale(max_abs);
        for v in &mut col_buf {
            *v /= sx;
        }
        let norm = match &w_norm_opt {
            Some((w_norm, _)) => weighted_l2_norm(&col_buf, w_norm)?,
            None => l2_norm(&col_buf),
        };
        let denom = w_norm_opt.as_ref().map_or(n_sqrt, |(_, s)| *s);
        let rms = (norm / denom) * sx;
        let ref_scale = if rms.is_finite() && rms > 0.0 {
            rms
        } else {
            max_abs
        };
        if ref_scale.is_finite() && ref_scale > 0.0 {
            *slot = exact_pow2_scale(ref_scale).max(f64::MIN_POSITIVE);
        }
    }
    Ok(scales)
}

/// Validated null-equilibrated Cholesky factorization of a Cox partial-likelihood observed
/// Fisher information matrix $\hat{I}(\hat{\beta}) = D_0 C(\hat{\beta}) D_0$.
pub(crate) struct CoxFisherFactor {
    chol_c1: CholeskySolver,
    d0: Vec<f64>,
    pub(crate) min_rel_eig: f64,
}

impl CoxFisherFactor {
    /// Batched solve $\hat{I}(\hat{\beta})\, C = U$ for a $p \times m$ matrix `u_mat`
    /// in equilibrated coordinates via exact Cholesky triangular solves.
    pub(crate) fn solve_mat(&self, u_mat: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let p = self.d0.len();
        let m = u_mat.ncols();
        if p == 0 || m == 0 {
            return Ok(Mat::<f64>::zeros(p, m));
        }
        let rhs = Mat::from_fn(p, m, |i, k| u_mat[(i, k)] / self.d0[i]);
        let sol_c1 = self.chol_c1.solve_mat(rhs.as_ref())?;
        let out = Mat::from_fn(p, m, |i, k| sol_c1[(i, k)] / self.d0[i]);
        if validate_finite_mat("Cox Fisher Cholesky solve", out.as_ref()).is_err() {
            return Err(SoError::NumericalInstability(
                "Cox Fisher Cholesky solve produced non-finite contribution".to_owned(),
            ));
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
        symmetrize(&mut inv)?;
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
    let sym0 = Mat::from_fn(p, p, |i, j| info_null[(i, j)].midpoint(info_null[(j, i)]));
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
    symmetrize(&mut c0)?;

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

    let sym1 = Mat::from_fn(p, p, |i, j| info_final[(i, j)].midpoint(info_final[(j, i)]));
    for j in 0..p {
        let ratio = sym1[(j, j)] / sym0[(j, j)];
        if !ratio.is_finite() || ratio <= 1e-8 {
            return Err(SoError::NumericalInstability(format!(
                "{context}: partial likelihood separation / monotone likelihood detected (diagonal curvature ratio[{j}] = {ratio:.3e})"
            )));
        }
    }
    let mut c1 = Mat::from_fn(p, p, |i, j| (sym1[(i, j)] / d0[i]) / d0[j]);
    symmetrize(&mut c1)?;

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
        if info_final.nrows() == 0 {
            return Ok(Mat::<f64>::zeros(0, 0));
        }
        return invert_symmetric_spd(info_final, context);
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
    let sub_inv = invert_symmetric_spd(sub_info.as_ref(), context)?;
    let mut full = Mat::<f64>::zeros(p, p);
    for a in 0..k {
        for b in 0..k {
            full[(active[a], active[b])] = sub_inv[(a, b)];
        }
    }
    symmetrize(&mut full)?;
    Ok(full)
}

/// Solve $(I + \delta I_p) \Delta = g$ for Newton–Raphson ascent on a concave log-likelihood.
///
/// Uses diagonally equilibrated Cholesky with adaptive relative damping when positive curvature
/// exists, falling back to spectral ascent when `info` has non-positive diagonals or damping fails.
pub(crate) fn solve_damped_spd(info: MatRef<'_, f64>, rhs: &[f64]) -> SoResult<Vec<f64>> {
    let p = info.nrows();
    if p == 0 {
        return Ok(Vec::new());
    }
    let sym = Mat::from_fn(p, p, |i, j| info[(i, j)].midpoint(info[(j, i)]));
    let mut max_abs = 0.0_f64;
    let mut max_pos_diag = 0.0_f64;
    for i in 0..p {
        let d = sym[(i, i)];
        if !d.is_finite() {
            return Ok(vec![0.0; p]);
        }
        max_abs = max_abs.max(d.abs());
        if d > 0.0 {
            max_pos_diag = max_pos_diag.max(d);
        }
    }
    if max_abs == 0.0 || max_pos_diag == 0.0 {
        return Ok(vec![0.0; p]);
    }
    let policy = CholeskyJitterPolicy::AdaptiveRelative {
        initial_jitter: 1e-8,
        growth: 10.0,
        max_retries: 16,
    };
    if let Ok(chol) = EquilibratedCholesky::factor_with_policy(sym.as_ref(), policy)
        && let Ok(sol) = chol.solve(col_ref_from_slice(rhs))
        && sol.as_slice().iter().all(|v| v.is_finite())
    {
        return Ok(col_to_vec(sol.as_ref()));
    }

    // Spectral fallback ensuring strict ascent along positive-curvature directions.
    // If curvature has completely collapsed (no positive eigenvalues or non-finite step),
    // return a zero step so Newton exits and delegates collinearity vs. separation
    // classification to `validate_and_factor_cox_fisher`.
    match invert_info_matrix(info) {
        Ok((inv, _)) => match mat_vec_mul(inv.as_ref(), rhs) {
            Ok(step) if step.iter().all(|v| v.is_finite()) => Ok(step),
            _ => Ok(vec![0.0; p]),
        },
        Err(_) => Ok(vec![0.0; p]),
    }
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

/// Return `true` iff `vcov` is a finite, strictly positive-definite `(p, p)` covariance matrix
/// (zero-variance, L1-zeroed, or rank-deficient covariances return `false`).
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
