//! Penalized linear, logistic, and spline-GAM nuisance learners wrapping `so-reg`,
//! `so-optim`, and `so-formula` under the unified [`RegressorFactory`] / [`ClassifierFactory`]
//! contracts.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, SoRng, validate_finite_slice, validate_non_negative, validate_positive,
    validate_probability,
};
use so_formula::{BSplineBasis, NaturalSplineBasis};
use so_linalg::{
    CholeskySolver, Mat, MatRef, Par, Workspace, accurate_mean_and_residuals, axpy, dot, gram_xtx,
    gram_xtx_with_par, mat_vec_mul, mat_vec_mul_into, scal, solve_lower_in_place,
    solve_lower_transpose_in_place, two_prod, two_sum, validate_finite_mat,
};
use so_optim::{
    CoordinateDescentConfig, ElasticNetResult, compute_lambda_max, solve_elastic_net_cd,
    solve_elastic_net_path,
};
use so_reg::{
    ElasticNetModel, GamConfig, GamFit, GamModel, GlmFamily, PenalizedLogitConfig,
    PenalizedLogitFit, PenalizedLogitModel, RidgeCvCriterion, RidgeFit, RidgeModel,
};
use so_special::{expit, softplus};

use crate::traits::{ClassifierFactory, Predictor, ProbPredictor, RegressorFactory};
use crate::utils::{
    clip_prob, linear_predict, subset_mat, subset_slice, validate_binary_targets,
    validate_predict_x, validate_xyw,
};

// ============================================================================
// 1. RidgeLearner (SVD Closed-Form Ridge with GCV/LOOCV and Exact Weighting)
// ============================================================================

/// SVD closed-form Ridge regression learner with analytic GCV/LOOCV or fixed $\lambda$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RidgeLearner {
    /// Optional fixed regularization strength $\lambda \ge 0$ (`None` selects via CV).
    pub lambda: Option<f64>,
    /// Optional explicit $\lambda$ candidate grid for CV (`None` uses automatic log-spaced grid).
    pub lambdas: Option<Vec<f64>>,
    /// Analytic CV selection criterion (`Gcv` or `Loocv`).
    pub criterion: RidgeCvCriterion,
    /// Fit an unpenalized intercept (default `true`).
    pub fit_intercept: bool,
}

impl Default for RidgeLearner {
    fn default() -> Self {
        Self {
            lambda: None,
            lambdas: None,
            criterion: RidgeCvCriterion::Gcv,
            fit_intercept: true,
        }
    }
}

/// Fitted Ridge predictor returned by [`RidgeLearner::fit_model`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedRidge {
    /// Underlying `so-reg` Ridge fit.
    pub fit: RidgeFit,
}

impl FittedRidge {
    /// Predict continuous outcomes $\hat{\beta}_0 + X \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        self.fit.predict(x)
    }
}

impl Predictor for FittedRidge {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        self.fit.predict(x)
    }
}

/// Lightweight fitted linear predictor returned by [`RidgeLearner`] via [`RegressorFactory::fit`]
/// when full [`RidgeFit`] diagnostics (`fitted`, `residuals`, `gcv`, `loocv`) are not needed.
struct FastRidgePredictor {
    intercept: f64,
    coefficients: Vec<f64>,
}

impl Predictor for FastRidgePredictor {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("FastRidgePredictor::predict", x, self.coefficients.len())?;
        linear_predict(x, &self.coefficients, self.intercept)
    }
}

struct ScannedXy {
    x_sums: Vec<f64>,
    x_max: f64,
    y_sum: f64,
    y_max: f64,
}

/// Validate finiteness/dimensions of `(x, y)` while simultaneously scanning per-column sums
/// and global `max_abs` in a single cache-friendly pass.
///
/// Any `NaN` or `±Inf` poisons the floating-point sum to non-finite under IEEE-754 arithmetic,
/// triggering exact column-major / index error reporting via `validate_finite_mat` /
/// `validate_finite_slice`.
fn validate_and_scan_xy(context: &str, x: MatRef<'_, f64>, y: &[f64]) -> SoResult<ScannedXy> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if p == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: feature matrix `x` must have at least 1 column"
        )));
    }
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} target `y`"),
            expected: n,
            actual: y.len(),
        });
    }

    let mut x_sums = vec![0.0_f64; p];
    let mut x_max = 0.0_f64;
    let mut any_non_finite_x = false;

    if let Some(col_slice) = x.try_as_col_major_slice() {
        for (j, col) in col_slice.chunks_exact(n).enumerate() {
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            let mut m0 = 0.0_f64;
            let mut m1 = 0.0_f64;
            let mut m2 = 0.0_f64;
            let mut m3 = 0.0_f64;
            let (chunks, rem) = col.as_chunks::<4>();
            for ch in chunks {
                s0 += ch[0];
                s1 += ch[1];
                s2 += ch[2];
                s3 += ch[3];
                m0 = m0.max(ch[0].abs());
                m1 = m1.max(ch[1].abs());
                m2 = m2.max(ch[2].abs());
                m3 = m3.max(ch[3].abs());
            }
            let mut csum = (s0 + s1) + (s2 + s3);
            let mut cmax = m0.max(m1).max(m2.max(m3));
            for &v in rem {
                csum += v;
                cmax = cmax.max(v.abs());
            }
            if !csum.is_finite() {
                any_non_finite_x = true;
            }
            x_sums[j] = csum;
            x_max = x_max.max(cmax);
        }
    } else if let Some(row_slice) = x.try_as_row_major_slice() {
        for row in row_slice.chunks_exact(p) {
            for (slot, &v) in x_sums.iter_mut().zip(row.iter()) {
                *slot += v;
                x_max = x_max.max(v.abs());
            }
        }
        any_non_finite_x = x_sums.iter().any(|s| !s.is_finite());
    } else {
        for (j, slot) in x_sums.iter_mut().enumerate() {
            let mut csum = 0.0_f64;
            for i in 0..n {
                let v = x[(i, j)];
                csum += v;
                x_max = x_max.max(v.abs());
            }
            if !csum.is_finite() {
                any_non_finite_x = true;
            }
            *slot = csum;
        }
    }
    if any_non_finite_x {
        validate_finite_mat("x", x)?;
    }

    let mut ys0 = 0.0_f64;
    let mut ys1 = 0.0_f64;
    let mut ys2 = 0.0_f64;
    let mut ys3 = 0.0_f64;
    let mut ym0 = 0.0_f64;
    let mut ym1 = 0.0_f64;
    let mut ym2 = 0.0_f64;
    let mut ym3 = 0.0_f64;
    let (y_chunks, y_rem) = y.as_chunks::<4>();
    for ch in y_chunks {
        ys0 += ch[0];
        ys1 += ch[1];
        ys2 += ch[2];
        ys3 += ch[3];
        ym0 = ym0.max(ch[0].abs());
        ym1 = ym1.max(ch[1].abs());
        ym2 = ym2.max(ch[2].abs());
        ym3 = ym3.max(ch[3].abs());
    }
    let mut y_sum = (ys0 + ys1) + (ys2 + ys3);
    let mut y_max = ym0.max(ym1).max(ym2.max(ym3));
    for &v in y_rem {
        y_sum += v;
        y_max = y_max.max(v.abs());
    }
    if !y_sum.is_finite() {
        validate_finite_slice("y", y)?;
    }

    Ok(ScannedXy {
        x_sums,
        x_max,
        y_sum,
        y_max,
    })
}

struct CenteredY {
    y_c: Vec<f64>,
    y_mean_hi: f64,
    y_mean_lo: f64,
}

fn center_y_fast(y: &[f64], y_sum: f64, y_max: f64, fit_intercept: bool) -> SoResult<CenteredY> {
    if !fit_intercept {
        return Ok(CenteredY {
            y_c: y.to_vec(),
            y_mean_hi: 0.0,
            y_mean_lo: 0.0,
        });
    }
    let n = y.len();
    let nf = n as f64;
    let m0 = y_sum / nf;
    let mut corr = 0.0_f64;
    let mut max_dev = 0.0_f64;
    for &yi in y {
        let d = yi - m0;
        corr += d;
        max_dev = max_dev.max(d.abs());
    }
    // Severe shift risk (e.g. y + 1e7 or constant nonzero y): use exact two-part centering.
    if y_max > 0.0 && max_dev <= 1e-3 * y_max {
        let parts = accurate_mean_and_residuals(y)?;
        return Ok(CenteredY {
            y_c: parts.residuals,
            y_mean_hi: parts.mean,
            y_mean_lo: parts.mean_lo,
        });
    }
    corr /= nf;
    let (y_mean_hi, y_mean_lo) = two_sum(m0, corr);
    let mut y_c = Vec::with_capacity(n);
    for &yi in y {
        y_c.push((yi - m0) - corr);
    }
    Ok(CenteredY {
        y_c,
        y_mean_hi,
        y_mean_lo,
    })
}

fn xt_vec_mul_fast(x: MatRef<'_, f64>, v: &[f64]) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    if let Some(col_slice) = x.try_as_col_major_slice() {
        let mut out = Vec::with_capacity(p);
        for col in col_slice.chunks_exact(n) {
            out.push(dot(col, v)?);
        }
        return Ok(out);
    }
    mat_vec_mul(x.transpose(), v)
}

fn ridge_compensated_intercept(
    y_mean_hi: f64,
    y_mean_lo: f64,
    x_mean_hi: &[f64],
    x_mean_lo: &[f64],
    coefficients: &[f64],
) -> Option<f64> {
    let mut hi = y_mean_hi;
    let mut lo = y_mean_lo;
    let mut comp = 0.0_f64;
    for ((&xm_hi, &xm_lo), &bj) in x_mean_hi
        .iter()
        .zip(x_mean_lo.iter())
        .zip(coefficients.iter())
    {
        let (prod_hi, prod_lo) = two_prod(xm_hi, bj);
        if !prod_hi.is_finite() || !prod_lo.is_finite() {
            return None;
        }
        let (s, e1) = two_sum(hi, -prod_hi);
        if !s.is_finite() || !e1.is_finite() {
            return None;
        }
        hi = s;
        let term_lo = xm_lo * bj;
        if !term_lo.is_finite() {
            return None;
        }
        let (t, e2) = two_sum(lo, (e1 - prod_lo) - term_lo);
        if !t.is_finite() || !e2.is_finite() {
            return None;
        }
        lo = t;
        comp += e2;
    }
    let out = hi + (lo + comp);
    out.is_finite().then_some(out)
}

enum CholeskyRidgeOutput {
    PredictOnly {
        intercept: f64,
        coefficients: Vec<f64>,
    },
    FullFit(RidgeFit),
}

/// Equilibrated-Cholesky fast path for fixed-$\lambda$ Ridge regression ($\lambda > 0$, $p \le n$).
///
/// Returns `Ok(None)` to trigger exact SVD fallback (`RidgeModel::fit`) whenever $\lambda = 0$,
/// $p > n$, scales risk overflow/underflow, a column lies near SVD's singular-value truncation
/// boundary, Cholesky fails, the equilibrated condition upper bound exceeds $4 \times 10^3$, or
/// the KKT normal-equation residual exceeds $10^{-11}$.
fn try_fit_ridge_cholesky(
    x: MatRef<'_, f64>,
    y: &[f64],
    scanned: &ScannedXy,
    lambda: f64,
    fit_intercept: bool,
    compute_diagnostics: bool,
) -> SoResult<Option<CholeskyRidgeOutput>> {
    let n = x.nrows();
    let p = x.ncols();

    if lambda <= 0.0 || p > n {
        return Ok(None);
    }
    if scanned.x_max == 0.0 || !(1e-100..=1e100).contains(&scanned.x_max) {
        return Ok(None);
    }
    if scanned.y_max > 0.0 && !(1e-100..=1e100).contains(&scanned.y_max) {
        return Ok(None);
    }
    if !(1e-100..=1e100).contains(&lambda) {
        return Ok(None);
    }

    let nf = n as f64;
    let use_seq = rayon::current_thread_index().is_some()
        || n.saturating_mul(p).saturating_mul(p) < 4_000_000;

    let cy = center_y_fast(y, scanned.y_sum, scanned.y_max, fit_intercept)?;

    let mut x_mean_hi = vec![0.0_f64; p];
    let mut x_mean_lo = vec![0.0_f64; p];
    let mut x_c_owned: Option<Mat<f64>> = None;

    let (g_c, rhs_c) = if !fit_intercept {
        let g = if use_seq {
            gram_xtx_with_par(x, Par::Seq)?
        } else {
            gram_xtx(x)?
        };
        let c = xt_vec_mul_fast(x, &cy.y_c)?;
        (g, c)
    } else {
        for (dst, &s) in x_mean_hi.iter_mut().zip(scanned.x_sums.iter()) {
            *dst = s / nf;
        }
        let g_raw = if use_seq {
            gram_xtx_with_par(x, Par::Seq)?
        } else {
            gram_xtx(x)?
        };

        let mut needs_explicit_center = false;
        let mut needs_exact_center = false;
        for (j, &xm) in x_mean_hi.iter().enumerate() {
            let g_jj = g_raw[(j, j)];
            let mean_term = nf * xm * xm;
            if mean_term > 0.25 * g_jj {
                needs_explicit_center = true;
                if mean_term > 0.999_999 * g_jj {
                    needs_exact_center = true;
                    break;
                }
            }
        }

        if !needs_explicit_center {
            // Zero-copy centered Gram: G_c = X^T X - n * x_mean * x_mean^T (<= 0.5 bit loss).
            let mut g = g_raw;
            for (j, &xmj) in x_mean_hi.iter().enumerate() {
                let n_xmj = nf * xmj;
                for (i, &xmi) in x_mean_hi.iter().enumerate().take(j + 1) {
                    let val = g[(i, j)] - xmi * n_xmj;
                    g[(i, j)] = val;
                    g[(j, i)] = val;
                }
                if g[(j, j)] < 0.0 {
                    g[(j, j)] = 0.0;
                }
            }
            let mut c = xt_vec_mul_fast(x, &cy.y_c)?;
            let yc_sum: f64 = cy.y_c.iter().sum();
            if yc_sum != 0.0 {
                for (cj, &xmj) in c.iter_mut().zip(x_mean_hi.iter()) {
                    *cj -= xmj * yc_sum;
                }
            }
            (g, c)
        } else if !needs_exact_center {
            // Moderately shifted columns (e.g. Uniform(0, 1)): fast 2-pass explicit centering.
            let mut x_c = Mat::<f64>::zeros(n, p);
            if let Some(dst) = x_c.try_as_col_major_slice_mut() {
                if let Some(src_col) = x.try_as_col_major_slice() {
                    for (j, (s_col, d_col)) in src_col
                        .chunks_exact(n)
                        .zip(dst.chunks_exact_mut(n))
                        .enumerate()
                    {
                        let m0 = x_mean_hi[j];
                        let mut corr = 0.0_f64;
                        for &v in s_col {
                            corr += v - m0;
                        }
                        corr /= nf;
                        let (mh, ml) = two_sum(m0, corr);
                        x_mean_hi[j] = mh;
                        x_mean_lo[j] = ml;
                        for (out_v, &in_v) in d_col.iter_mut().zip(s_col.iter()) {
                            *out_v = (in_v - m0) - corr;
                        }
                    }
                } else {
                    for (j, d_col) in dst.chunks_exact_mut(n).enumerate() {
                        let m0 = x_mean_hi[j];
                        let mut corr = 0.0_f64;
                        for (i, out_v) in d_col.iter_mut().enumerate() {
                            let diff = x[(i, j)] - m0;
                            corr += diff;
                            *out_v = diff;
                        }
                        corr /= nf;
                        let (mh, ml) = two_sum(m0, corr);
                        x_mean_hi[j] = mh;
                        x_mean_lo[j] = ml;
                        for out_v in d_col.iter_mut() {
                            *out_v -= corr;
                        }
                    }
                }
            } else {
                for (j, (xmh, xml)) in x_mean_hi.iter_mut().zip(x_mean_lo.iter_mut()).enumerate() {
                    let m0 = *xmh;
                    let mut corr = 0.0_f64;
                    for i in 0..n {
                        corr += x[(i, j)] - m0;
                    }
                    corr /= nf;
                    let (mh, ml) = two_sum(m0, corr);
                    *xmh = mh;
                    *xml = ml;
                    for i in 0..n {
                        x_c[(i, j)] = (x[(i, j)] - m0) - corr;
                    }
                }
            }
            let g = if use_seq {
                gram_xtx_with_par(x_c.as_ref(), Par::Seq)?
            } else {
                gram_xtx(x_c.as_ref())?
            };
            let c = xt_vec_mul_fast(x_c.as_ref(), &cy.y_c)?;
            x_c_owned = Some(x_c);
            (g, c)
        } else {
            // Severely shifted or constant columns (+1e7, +2^48): exact two-part centering.
            let mut x_c = Mat::<f64>::zeros(n, p);
            let mut col_buf = vec![0.0_f64; n];
            for (j, (xmh, xml)) in x_mean_hi.iter_mut().zip(x_mean_lo.iter_mut()).enumerate() {
                if let Some(src_col) = x.try_as_col_major_slice() {
                    col_buf.copy_from_slice(&src_col[j * n..(j + 1) * n]);
                } else {
                    for (i, slot) in col_buf.iter_mut().enumerate() {
                        *slot = x[(i, j)];
                    }
                }
                let parts = accurate_mean_and_residuals(&col_buf)?;
                *xmh = parts.mean;
                *xml = parts.mean_lo;
                if let Some(dst) = x_c.try_as_col_major_slice_mut() {
                    dst[j * n..(j + 1) * n].copy_from_slice(&parts.residuals);
                } else {
                    for (i, &r) in parts.residuals.iter().enumerate() {
                        x_c[(i, j)] = r;
                    }
                }
            }
            let g = if use_seq {
                gram_xtx_with_par(x_c.as_ref(), Par::Seq)?
            } else {
                gram_xtx(x_c.as_ref())?
            };
            let c = xt_vec_mul_fast(x_c.as_ref(), &cy.y_c)?;
            x_c_owned = Some(x_c);
            (g, c)
        }
    };

    // Guard against zero-variance designs or near-zero noise columns near SVD's truncation boundary.
    let mut g_max = 0.0_f64;
    for j in 0..p {
        let gjj = g_c[(j, j)];
        if !gjj.is_finite() || gjj < 0.0 {
            return Ok(None);
        }
        g_max = g_max.max(gjj);
    }
    if g_max == 0.0 {
        return Ok(None);
    }
    let thresh_ratio = 10.0 * (n.max(p) as f64) * f64::EPSILON;
    let trunc_sq = thresh_ratio * thresh_ratio * (p as f64) * g_max;
    for j in 0..p {
        let gjj = g_c[(j, j)];
        if gjj > 0.0 && gjj <= trunc_sq {
            return Ok(None);
        }
    }

    // Unit-diagonal equilibration: A_eq = D^{-1} (G_c + lambda I) D^{-1}.
    let mut inv_d = Vec::with_capacity(p);
    for j in 0..p {
        let a_jj = g_c[(j, j)] + lambda;
        if !a_jj.is_finite() || a_jj <= 0.0 {
            return Ok(None);
        }
        let s = 1.0 / a_jj.sqrt();
        if !s.is_finite() || s == 0.0 {
            return Ok(None);
        }
        inv_d.push(s);
    }

    let mut a_eq = Mat::<f64>::zeros(p, p);
    let mut norm1_a_eq = 0.0_f64;
    for (j, &idj) in inv_d.iter().enumerate() {
        a_eq[(j, j)] = 1.0;
        let mut col_l1 = 1.0_f64;
        for (i, &idi) in inv_d.iter().enumerate() {
            if i != j {
                let sym_ij = g_c[(i, j)].midpoint(g_c[(j, i)]);
                let val = (sym_ij * idi) * idj;
                if !val.is_finite() {
                    return Ok(None);
                }
                a_eq[(i, j)] = val;
                col_l1 += val.abs();
            }
        }
        norm1_a_eq = norm1_a_eq.max(col_l1);
    }

    let chol = match if use_seq || p <= 128 {
        CholeskySolver::factor_with_par(a_eq.as_ref(), Par::Seq)
    } else {
        CholeskySolver::factor(a_eq.as_ref())
    } {
        Ok(c) => c,
        Err(_) => return Ok(None),
    };

    let l = chol.lower_factor();
    for j in 0..p {
        let ljj = l[(j, j)];
        if !ljj.is_finite() || ljj <= 1e-3 {
            return Ok(None);
        }
    }

    // Rigorous spectral condition bound: kappa_2(A_eq) <= ||A_eq||_1 * ||L^{-1}||_F^2.
    // Requiring <= 4000 guarantees forward error <= kappa_2(A_eq) * eps < 1e-12.
    let mut frob_l_inv_sq = 0.0_f64;
    let mut col_u = vec![0.0_f64; p];
    for j in 0..p {
        let diag_val = 1.0 / l[(j, j)];
        col_u[j] = diag_val;
        let mut col_sq = diag_val * diag_val;
        for i in (j + 1)..p {
            let mut sum = 0.0_f64;
            for (offset, &uk) in col_u[j..i].iter().enumerate() {
                sum += l[(i, j + offset)] * uk;
            }
            let ui = -sum / l[(i, i)];
            col_u[i] = ui;
            col_sq += ui * ui;
        }
        frob_l_inv_sq += col_sq;
    }
    let cond_upper = norm1_a_eq * frob_l_inv_sq;
    if !cond_upper.is_finite() || cond_upper > 4_000.0 {
        return Ok(None);
    }

    // Solve L L^T z = D^{-1} c in place and unscale beta = D^{-1} z.
    let mut sol = Vec::with_capacity(p);
    for (&cj, &idj) in rhs_c.iter().zip(inv_d.iter()) {
        let v = cj * idj;
        if !v.is_finite() {
            return Ok(None);
        }
        sol.push(v);
    }
    if solve_lower_in_place(l, &mut sol).is_err()
        || solve_lower_transpose_in_place(l, &mut sol).is_err()
    {
        return Ok(None);
    }
    for (bj, &idj) in sol.iter_mut().zip(inv_d.iter()) {
        *bj *= idj;
        if !bj.is_finite() {
            return Ok(None);
        }
    }
    let coefficients = sol;

    // Exact KKT normal-equation residual guard: ||(G_c + lambda I) beta - c||_inf.
    let mut max_res = 0.0_f64;
    let mut max_scale = 0.0_f64;
    for (i, (&ci, &bi)) in rhs_c.iter().zip(coefficients.iter()).enumerate() {
        let mut lhs = lambda * bi;
        let mut abs_lhs = lhs.abs();
        for (j, &bj) in coefficients.iter().enumerate() {
            let term = g_c[(i, j)] * bj;
            lhs += term;
            abs_lhs += term.abs();
        }
        let res = (lhs - ci).abs();
        if !res.is_finite() {
            return Ok(None);
        }
        max_res = max_res.max(res);
        max_scale = max_scale.max(ci.abs()).max(abs_lhs);
    }
    if max_scale > 0.0 && max_res > 1e-11 * max_scale {
        return Ok(None);
    }

    let intercept = if fit_intercept {
        let Some(b0) = ridge_compensated_intercept(
            cy.y_mean_hi,
            cy.y_mean_lo,
            &x_mean_hi,
            &x_mean_lo,
            &coefficients,
        ) else {
            return Ok(None);
        };
        b0
    } else {
        0.0
    };

    if !compute_diagnostics {
        return Ok(Some(CholeskyRidgeOutput::PredictOnly {
            intercept,
            coefficients,
        }));
    }

    // Full RidgeFit diagnostics (`fitted`, `residuals`, `effective_df`, `gcv`, `loocv`)
    // via 64-row cache-blocked `CholeskySolver::row_quad_form_inv_into`.
    let fit_c_vec = if let Some(ref xc) = x_c_owned {
        mat_vec_mul(xc.as_ref(), &coefficients)?
    } else if fit_intercept {
        let mut raw_fit = mat_vec_mul(x, &coefficients)?;
        let mean_shift = dot(&x_mean_hi, &coefficients)?;
        for v in &mut raw_fit {
            *v -= mean_shift;
        }
        raw_fit
    } else {
        mat_vec_mul(x, &coefficients)?
    };

    const PANEL_ROWS: usize = 64;
    let mut h_c = vec![0.0_f64; n];
    let mut panel = Mat::<f64>::zeros(PANEL_ROWS.min(n), p);
    let mut ws = Workspace::new();
    let mut r0 = 0usize;
    while r0 < n {
        let kb = (n - r0).min(PANEL_ROWS);
        if let Some(ref xc) = x_c_owned {
            for (j, &idj) in inv_d.iter().enumerate() {
                for r in 0..kb {
                    let v = xc[(r0 + r, j)] * idj;
                    if !v.is_finite() {
                        return Ok(None);
                    }
                    panel[(r, j)] = v;
                }
            }
        } else if fit_intercept {
            for (j, (&xmj, &idj)) in x_mean_hi.iter().zip(inv_d.iter()).enumerate() {
                for r in 0..kb {
                    let v = (x[(r0 + r, j)] - xmj) * idj;
                    if !v.is_finite() {
                        return Ok(None);
                    }
                    panel[(r, j)] = v;
                }
            }
        } else {
            for (j, &idj) in inv_d.iter().enumerate() {
                for r in 0..kb {
                    let v = x[(r0 + r, j)] * idj;
                    if !v.is_finite() {
                        return Ok(None);
                    }
                    panel[(r, j)] = v;
                }
            }
        }
        let Ok(panel_view) = panel.as_ref().subrows(0, kb) else {
            return Ok(None);
        };
        if chol
            .row_quad_form_inv_into(panel_view, &mut h_c[r0..(r0 + kb)], &mut ws)
            .is_err()
        {
            return Ok(None);
        }
        r0 += kb;
    }

    let base_df = if fit_intercept { 1.0 } else { 0.0 };
    let base_h = if fit_intercept { 1.0 / nf } else { 0.0 };
    let mut effective_df = base_df;
    let mut fitted = Vec::with_capacity(n);
    let mut residuals = Vec::with_capacity(n);
    let mut rss = 0.0_f64;
    let mut loocv_sum = 0.0_f64;

    for ((&yci, &fit_c), &hci) in cy.y_c.iter().zip(fit_c_vec.iter()).zip(h_c.iter()) {
        if !hci.is_finite() {
            return Ok(None);
        }
        effective_df += hci;
        let hii = base_h + hci;
        let r = yci - fit_c;
        let f = (fit_c + cy.y_mean_lo) + cy.y_mean_hi;
        if !r.is_finite() || !f.is_finite() {
            return Ok(None);
        }
        fitted.push(f);
        residuals.push(r);
        rss += r * r;
        let om_h = (1.0 - hii).max(1e-12);
        let loo_r = r / om_h;
        loocv_sum += loo_r * loo_r;
    }

    let denom_gcv = (1.0 - effective_df / nf).max(1e-12);
    let gcv = (rss / nf) / (denom_gcv * denom_gcv);
    let loocv = loocv_sum / nf;
    if !gcv.is_finite() || !loocv.is_finite() || !effective_df.is_finite() {
        return Ok(None);
    }

    Ok(Some(CholeskyRidgeOutput::FullFit(RidgeFit {
        intercept,
        coefficients,
        lambda,
        effective_df,
        gcv,
        loocv,
        fitted,
        residuals,
    })))
}

struct WeightedRidgeXy {
    x_w: Mat<f64>,
    y_w: Vec<f64>,
    x_mean: Vec<f64>,
    y_mean: f64,
}

fn build_weighted_ridge_xy(
    x: MatRef<'_, f64>,
    y: &[f64],
    w: &[f64],
    n: usize,
    p: usize,
    fit_intercept: bool,
) -> SoResult<WeightedRidgeXy> {
    let w_sum: f64 = w.iter().sum();
    let scale = (n as f64) / w_sum;
    let (x_mean, y_mean) = if fit_intercept {
        let mut xm = vec![0.0_f64; p];
        mat_vec_mul_into(x.transpose(), w, &mut xm)?;
        scal(1.0 / w_sum, &mut xm);
        let ym = dot(w, y)? / w_sum;
        (xm, ym)
    } else {
        (vec![0.0_f64; p], 0.0)
    };

    let sqrt_w: Vec<f64> = w.iter().map(|&wi| (wi * scale).sqrt()).collect();
    let x_w = Mat::from_fn(n, p, |i, j| sqrt_w[i] * (x[(i, j)] - x_mean[j]));
    let y_w: Vec<f64> = y
        .iter()
        .zip(sqrt_w.iter())
        .map(|(&yi, &sw)| sw * (yi - y_mean))
        .collect();
    Ok(WeightedRidgeXy {
        x_w,
        y_w,
        x_mean,
        y_mean,
    })
}

impl RidgeLearner {
    /// Fit a Ridge regression model with optional observation `weights`.
    ///
    /// Uses an equilibrated-Cholesky fast path for fixed $\lambda > 0$ and $p \le n$ with
    /// automatic fallback to exact SVD (`so_reg::RidgeModel::fit`) whenever $\lambda = 0$,
    /// $p > n$, extreme scales, or ill-conditioning arise.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, dimensions, weights, or negative $\lambda$.
    pub fn fit_model(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
    ) -> SoResult<FittedRidge> {
        let fit = match weights {
            None => {
                let scanned = validate_and_scan_xy("RidgeLearner", x, y)?;
                if let Some(lam) = self.lambda {
                    validate_non_negative("RidgeLearner::lambda", lam)?;
                    if let Some(CholeskyRidgeOutput::FullFit(fast_fit)) =
                        try_fit_ridge_cholesky(x, y, &scanned, lam, self.fit_intercept, true)?
                    {
                        fast_fit
                    } else {
                        RidgeModel::fit(x, y, lam, self.fit_intercept)?
                    }
                } else {
                    RidgeModel::fit_cv(
                        x,
                        y,
                        self.lambdas.as_deref(),
                        self.criterion,
                        self.fit_intercept,
                    )?
                    .best_fit
                }
            }
            Some(w) => {
                let (n, p) = validate_xyw("RidgeLearner", x, y, Some(w))?;
                if let Some(lam) = self.lambda {
                    validate_non_negative("RidgeLearner::lambda", lam)?;
                }
                let WeightedRidgeXy {
                    x_w,
                    y_w,
                    x_mean,
                    y_mean,
                } = build_weighted_ridge_xy(x, y, w, n, p, self.fit_intercept)?;

                let mut base = match self.lambda {
                    Some(lam) => {
                        let scanned_w = validate_and_scan_xy("RidgeLearner", x_w.as_ref(), &y_w)?;
                        if let Some(CholeskyRidgeOutput::FullFit(fast_fit)) =
                            try_fit_ridge_cholesky(
                                x_w.as_ref(),
                                &y_w,
                                &scanned_w,
                                lam,
                                false,
                                true,
                            )?
                        {
                            fast_fit
                        } else {
                            RidgeModel::fit(x_w.as_ref(), &y_w, lam, false)?
                        }
                    }
                    None => {
                        RidgeModel::fit_cv(
                            x_w.as_ref(),
                            &y_w,
                            self.lambdas.as_deref(),
                            self.criterion,
                            false,
                        )?
                        .best_fit
                    }
                };
                if self.fit_intercept {
                    let shift = dot(&x_mean, &base.coefficients)?;
                    base.intercept = y_mean - shift;
                }
                let fitted = linear_predict(x, &base.coefficients, base.intercept)?;
                let residuals: Vec<f64> = y
                    .iter()
                    .zip(fitted.iter())
                    .map(|(&yi, &fi)| yi - fi)
                    .collect();
                base.fitted = fitted;
                base.residuals = residuals;
                base
            }
        };
        Ok(FittedRidge { fit })
    }
}

impl RegressorFactory for RidgeLearner {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        _seed: u64,
    ) -> SoResult<Box<dyn Predictor>> {
        if let Some(lam) = self.lambda {
            match weights {
                None => {
                    let scanned = validate_and_scan_xy("RidgeLearner", x, y)?;
                    validate_non_negative("RidgeLearner::lambda", lam)?;
                    if let Some(CholeskyRidgeOutput::PredictOnly {
                        intercept,
                        coefficients,
                    }) = try_fit_ridge_cholesky(x, y, &scanned, lam, self.fit_intercept, false)?
                    {
                        return Ok(Box::new(FastRidgePredictor {
                            intercept,
                            coefficients,
                        }));
                    }
                    let fit = RidgeModel::fit(x, y, lam, self.fit_intercept)?;
                    return Ok(Box::new(FittedRidge { fit }));
                }
                Some(w) => {
                    let (n, p) = validate_xyw("RidgeLearner", x, y, Some(w))?;
                    validate_non_negative("RidgeLearner::lambda", lam)?;
                    let WeightedRidgeXy {
                        x_w,
                        y_w,
                        x_mean,
                        y_mean,
                    } = build_weighted_ridge_xy(x, y, w, n, p, self.fit_intercept)?;
                    let scanned_w = validate_and_scan_xy("RidgeLearner", x_w.as_ref(), &y_w)?;
                    let coefficients =
                        if let Some(CholeskyRidgeOutput::PredictOnly { coefficients, .. }) =
                            try_fit_ridge_cholesky(
                                x_w.as_ref(),
                                &y_w,
                                &scanned_w,
                                lam,
                                false,
                                false,
                            )?
                        {
                            coefficients
                        } else {
                            RidgeModel::fit(x_w.as_ref(), &y_w, lam, false)?.coefficients
                        };
                    let intercept = if self.fit_intercept {
                        y_mean - dot(&x_mean, &coefficients)?
                    } else {
                        0.0
                    };
                    return Ok(Box::new(FastRidgePredictor {
                        intercept,
                        coefficients,
                    }));
                }
            }
        }
        Ok(Box::new(self.fit_model(x, y, weights)?))
    }
}

// ============================================================================
// 2. ElasticNetLearner (Warm-Started CD + Deterministic K-Fold CV)
// ============================================================================

/// Penalized ElasticNet / Lasso learner supporting fixed $\lambda$ or deterministic K-fold CV.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElasticNetLearner {
    /// L1/L2 mixing ratio $\alpha \in [0, 1]$ (`1.0` = Lasso, `0.0` = Ridge; default `0.5`).
    pub alpha: f64,
    /// Optional fixed regularization strength $\lambda \ge 0$ (`None` runs K-fold CV).
    pub lambda: Option<f64>,
    /// Optional candidate $\lambda$ grid for CV.
    pub lambdas: Option<Vec<f64>>,
    /// Number of CV folds when `lambda` is `None` (default `5`).
    pub n_folds: usize,
    /// Select the sparser `lambda_1se` rule instead of `lambda_min` (default `false`).
    pub use_1se: bool,
    /// Fit an unpenalized intercept (default `true`).
    pub fit_intercept: bool,
    /// Maximum coordinate-descent iterations per $\lambda$ (default `10_000`).
    pub max_iter: usize,
    /// KKT convergence tolerance (default `1e-8`).
    pub tol: f64,
}

impl Default for ElasticNetLearner {
    fn default() -> Self {
        Self {
            alpha: 0.5,
            lambda: None,
            lambdas: None,
            n_folds: 5,
            use_1se: false,
            fit_intercept: true,
            max_iter: 10_000,
            tol: 1e-8,
        }
    }
}

/// Fitted ElasticNet predictor returned by [`ElasticNetLearner::fit_model`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedElasticNet {
    /// Underlying `so-optim` ElasticNet solution.
    pub result: ElasticNetResult,
}

impl FittedElasticNet {
    /// Predict continuous outcomes $\hat{\beta}_0 + X \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("FittedElasticNet::predict", x, self.result.coef.len())?;
        linear_predict(x, &self.result.coef, self.result.intercept)
    }
}

impl Predictor for FittedElasticNet {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict(self, x)
    }
}

impl ElasticNetLearner {
    fn cd_config(&self) -> CoordinateDescentConfig {
        CoordinateDescentConfig {
            alpha: self.alpha,
            fit_intercept: self.fit_intercept,
            non_negative: false,
            max_iter: self.max_iter,
            tol: self.tol,
            penalty_factors: None,
        }
    }

    /// Fit an ElasticNet / Lasso model with optional weights and deterministic CV `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, weights, or hyperparameters.
    pub fn fit_model(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<FittedElasticNet> {
        let (n, _p) = validate_xyw("ElasticNetLearner", x, y, weights)?;
        validate_probability("ElasticNetLearner::alpha", self.alpha)?;
        let cd_cfg = self.cd_config();

        // Exact power-of-two y-equilibration so coordinate descent KKT stopping tolerances
        // remain scale-safe on tiny/huge targets (e.g. |y| ~ 1e-9 or 1e9).
        let y_mean = if self.fit_intercept {
            y.iter().sum::<f64>() / (n as f64)
        } else {
            0.0
        };
        let y_rms = (y.iter().map(|&v| (v - y_mean).powi(2)).sum::<f64>() / (n as f64)).sqrt();
        let y_max_abs = y.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let y_ref = if y_rms.is_finite() && y_rms > 0.0 {
            y_rms
        } else {
            y_max_abs
        };
        let s_y = if y_ref.is_finite() && y_ref > 0.0 {
            let exp = y_ref.log2().round() as i32;
            2.0_f64.powi(exp.clamp(-1000, 1000))
        } else {
            1.0
        };
        let inv_sy = 1.0 / s_y;
        let y_scaled: Vec<f64> = y.iter().map(|&v| v * inv_sy).collect();

        // In auto-CV mode (neither `lambda` nor `lambdas` supplied), run ElasticNet with
        // unchanged `self.alpha` on equilibrated `y_scaled` so L1/L2 mixing remains scale-free
        // across [1e-20, 1e+20] instead of collapsing into extreme L2 shrinkage at large |y|.
        // For caller-supplied raw-unit `lambda`/`lambdas`, apply the exact algebraic re-weighting
        //   lam_tilde * alpha_tilde = lam * alpha / s_y,
        //   lam_tilde * (1 - alpha_tilde) = lam * (1 - alpha).
        let is_auto_cv = self.lambda.is_none() && self.lambdas.is_none();
        let (factor, lam_unscale, cd_cfg_scaled) = if is_auto_cv {
            (1.0_f64, s_y, cd_cfg.clone())
        } else {
            let f = self.alpha * inv_sy + (1.0 - self.alpha);
            let alpha_eff = ((self.alpha * inv_sy) / f).clamp(0.0, 1.0);
            (
                f,
                1.0 / f,
                CoordinateDescentConfig {
                    alpha: alpha_eff,
                    ..cd_cfg.clone()
                },
            )
        };
        let unscale_result = |mut res: ElasticNetResult| -> ElasticNetResult {
            res.intercept *= s_y;
            for bj in &mut res.coef {
                *bj *= s_y;
            }
            res.lambda *= lam_unscale;
            res.objective *= s_y * s_y;
            res.max_kkt_violation *= s_y;
            res
        };

        if let Some(lam) = self.lambda {
            validate_non_negative("ElasticNetLearner::lambda", lam)?;
            let lam_eff = lam * factor;
            let res = match weights {
                None => ElasticNetModel::fit(x, &y_scaled, lam_eff, &cd_cfg_scaled)?,
                Some(w) => solve_elastic_net_cd(x, &y_scaled, Some(w), lam_eff, &cd_cfg_scaled)?,
            };
            return Ok(FittedElasticNet {
                result: unscale_result(res),
            });
        }

        let mut grid_eff: Vec<f64> = match &self.lambdas {
            Some(lams) => {
                if lams.is_empty() {
                    return Err(SoError::InvalidInput(
                        "ElasticNetLearner::lambdas must be non-empty".to_owned(),
                    ));
                }
                lams.iter().map(|&l| l * factor).collect()
            }
            None => {
                let lam_max_scaled = compute_lambda_max(x, &y_scaled, weights, &cd_cfg_scaled)?;
                if !lam_max_scaled.is_finite() || lam_max_scaled <= 0.0 {
                    vec![0.0]
                } else {
                    let min_ratio = if x.nrows() < x.ncols() { 1e-2 } else { 1e-4 };
                    let hi = lam_max_scaled.ln();
                    let lo = (lam_max_scaled * min_ratio).ln();
                    let m = if weights.is_none() { 50usize } else { 40usize };
                    (0..m)
                        .map(|k| (hi + (lo - hi) * (k as f64) / ((m - 1) as f64)).exp())
                        .collect()
                }
            }
        };

        if weights.is_none() {
            let folds = self.n_folds.min(n).max(2);
            let cv = ElasticNetModel::fit_cv(
                x,
                &y_scaled,
                Some(&grid_eff),
                folds,
                seed,
                &cd_cfg_scaled,
            )?;
            let chosen = if self.use_1se { cv.fit_1se } else { cv.fit_min };
            return Ok(FittedElasticNet {
                result: unscale_result(chosen),
            });
        }

        // Weighted K-fold CV along warm-started ElasticNet path.
        let Some(w) = weights else {
            return Err(SoError::InvalidInput(
                "ElasticNetLearner internal weight state mismatch".to_owned(),
            ));
        };
        grid_eff.sort_by(|a, b| b.total_cmp(a));
        let k_lam = grid_eff.len();
        let n_folds = self.n_folds.min(n).max(2);
        let mut rng = SoRng::seed(seed);
        let folds = rng.kfold_indices(n, n_folds)?;

        let fold_res: Vec<SoResult<Vec<f64>>> = (0..n_folds)
            .into_par_iter()
            .map(|f_idx| {
                let val_rows = &folds[f_idx];
                let mut is_val = vec![false; n];
                for &idx in val_rows {
                    is_val[idx] = true;
                }
                let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
                let x_tr = subset_mat(x, &train_rows);
                let y_tr = subset_slice(&y_scaled, &train_rows);
                let w_tr = subset_slice(w, &train_rows);
                let path = solve_elastic_net_path(
                    x_tr.as_ref(),
                    &y_tr,
                    Some(&w_tr),
                    &grid_eff,
                    &cd_cfg_scaled,
                )?;
                let x_val = subset_mat(x, val_rows);
                let mut mse = Vec::with_capacity(k_lam);
                for lam_idx in 0..k_lam {
                    let b0 = path.intercepts[lam_idx];
                    let coef = &path.coefs[lam_idx];
                    let preds = linear_predict(x_val.as_ref(), coef, b0)?;
                    let mut w_sse = 0.0_f64;
                    let mut w_tot = 0.0_f64;
                    for (&row, &pred) in val_rows.iter().zip(preds.iter()) {
                        let diff = y_scaled[row] - pred;
                        w_sse += w[row] * diff * diff;
                        w_tot += w[row];
                    }
                    mse.push(if w_tot > 0.0 { w_sse / w_tot } else { 0.0 });
                }
                Ok(mse)
            })
            .collect();

        let mut per_fold = Vec::with_capacity(n_folds);
        for res in fold_res {
            per_fold.push(res?);
        }
        let kf = n_folds as f64;
        let mut mean_mse = vec![0.0_f64; k_lam];
        let mut se_mse = vec![0.0_f64; k_lam];
        for (l_idx, (m_slot, s_slot)) in mean_mse.iter_mut().zip(se_mse.iter_mut()).enumerate() {
            let m: f64 = per_fold.iter().map(|fm| fm[l_idx]).sum::<f64>() / kf;
            let var: f64 = per_fold
                .iter()
                .map(|fm| (fm[l_idx] - m).powi(2))
                .sum::<f64>()
                / (kf - 1.0).max(1.0);
            *m_slot = m;
            *s_slot = (var / kf).sqrt();
        }
        let mut min_idx = 0usize;
        let mut best_val = f64::INFINITY;
        for (idx, &m) in mean_mse.iter().enumerate() {
            if m < best_val {
                best_val = m;
                min_idx = idx;
            }
        }
        let chosen_idx = if self.use_1se {
            let thresh = best_val + se_mse[min_idx];
            (0..=min_idx)
                .find(|&idx| mean_mse[idx] <= thresh)
                .unwrap_or(min_idx)
        } else {
            min_idx
        };

        let result =
            solve_elastic_net_cd(x, &y_scaled, Some(w), grid_eff[chosen_idx], &cd_cfg_scaled)?;
        Ok(FittedElasticNet {
            result: unscale_result(result),
        })
    }
}

impl RegressorFactory for ElasticNetLearner {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn Predictor>> {
        Ok(Box::new(self.fit_model(x, y, weights, seed)?))
    }
}

// ============================================================================
// 3. PenalizedLogitLearner (L1/L2 Penalized Logistic Classifier via `so-reg`)
// ============================================================================

/// L1/L2 penalized logistic classifier supporting fixed $\lambda$ or deterministic K-fold CV.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PenalizedLogitLearner {
    /// Optional fixed regularization strength $\lambda \ge 0$ (`None` selects via K-fold log-loss CV).
    pub lambda: Option<f64>,
    /// Optional candidate $\lambda$ grid for CV.
    pub lambdas: Option<Vec<f64>>,
    /// ElasticNet L1/L2 mixing ratio $\alpha \in [0, 1]$ (`0.0` = L2 Ridge, `1.0` = L1 Lasso; default `0.0`).
    pub alpha: f64,
    /// Number of CV folds when `lambda` is `None` (default `5`).
    pub n_folds: usize,
    /// Fit an unpenalized intercept (default `true`).
    pub fit_intercept: bool,
    /// Maximum outer proximal-Newton IRLS iterations (default `100`).
    pub max_iter: usize,
    /// Outer convergence tolerance (default `1e-7`).
    pub tol: f64,
}

impl Default for PenalizedLogitLearner {
    fn default() -> Self {
        Self {
            lambda: None,
            lambdas: None,
            alpha: 0.0,
            n_folds: 5,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-7,
        }
    }
}

/// Fitted penalized logistic classifier returned by [`PenalizedLogitLearner::fit_model`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedPenalizedLogit {
    /// Underlying `so-reg` penalized logistic fit.
    pub fit: PenalizedLogitFit,
}

impl FittedPenalizedLogit {
    /// Predict positive-class probabilities clipped safely to `[1e-12, 1 - 1e-12]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let raw = self.fit.predict_proba(x)?;
        Ok(raw.into_iter().map(clip_prob).collect())
    }
}

impl ProbPredictor for FittedPenalizedLogit {
    fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict_proba(self, x)
    }
}

/// Fit weighted L1/L2 penalized logistic regression using proximal Newton IRLS + weighted CD.
fn fit_weighted_penalized_logit(
    x: MatRef<'_, f64>,
    y: &[f64],
    obs_w: &[f64],
    cfg: &PenalizedLogitConfig,
) -> SoResult<PenalizedLogitFit> {
    let n = x.nrows();
    let p = x.ncols();
    let w_obs_sum: f64 = obs_w.iter().sum();

    let eval_obj = |b0: f64, beta: &[f64]| -> SoResult<(f64, f64)> {
        let eta_vec = linear_predict(x, beta, b0)?;
        let mut w_ll = 0.0_f64;
        for ((&yi, &ei), &owi) in y.iter().zip(eta_vec.iter()).zip(obs_w.iter()) {
            let e = ei.clamp(-35.0, 35.0);
            w_ll += owi * (yi * e - softplus(e));
        }
        let pen: f64 = beta
            .iter()
            .map(|&bj| cfg.lambda * (cfg.alpha * bj.abs() + 0.5 * (1.0 - cfg.alpha) * bj * bj))
            .sum();
        Ok((-w_ll / w_obs_sum + pen, w_ll))
    };

    let y_bar = (dot(y, obs_w)? / w_obs_sum).clamp(1e-4, 1.0 - 1e-4);
    let mut intercept = if cfg.fit_intercept {
        (y_bar / (1.0 - y_bar)).ln()
    } else {
        0.0
    };
    let mut beta = vec![0.0_f64; p];
    let (mut cur_obj, mut cur_ll) = eval_obj(intercept, &beta)?;

    let cd_cfg = CoordinateDescentConfig {
        alpha: cfg.alpha,
        fit_intercept: cfg.fit_intercept,
        non_negative: false,
        max_iter: 5000,
        tol: (cfg.tol * 0.1).min(1e-10),
        penalty_factors: None,
    };

    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..cfg.max_iter {
        iterations = iter + 1;
        let eta_vec = linear_predict(x, &beta, intercept)?;
        let mut irls_w = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);
        let mut w_sum = 0.0_f64;
        for ((&yi, &ei), &owi) in y.iter().zip(eta_vec.iter()).zip(obs_w.iter()) {
            let eta = ei.clamp(-30.0, 30.0);
            let prob = expit(eta);
            let var_p = (prob * (1.0 - prob)).max(1e-6);
            let wi = owi * var_p;
            w_sum += wi;
            irls_w.push(wi);
            z.push(eta + (yi - prob) / var_p);
        }
        if w_sum <= 0.0 {
            break;
        }
        let eff_lambda = cfg.lambda * (w_obs_sum / w_sum);
        let cd_res = solve_elastic_net_cd(x, &z, Some(&irls_w), eff_lambda, &cd_cfg)?;

        let d0 = cd_res.intercept - intercept;
        let d_beta: Vec<f64> = cd_res
            .coef
            .iter()
            .zip(beta.iter())
            .map(|(&cn, &co)| cn - co)
            .collect();

        let mut step = 1.0_f64;
        let mut accepted = None;
        let mut cand_beta = vec![0.0_f64; p];
        for _ in 0..25 {
            let cand_b0 = intercept + step * d0;
            cand_beta.copy_from_slice(&beta);
            axpy(step, &d_beta, &mut cand_beta)?;
            let (cand_obj, cand_ll) = eval_obj(cand_b0, &cand_beta)?;
            if cand_obj <= cur_obj + 1e-12 * cur_obj.abs().max(1.0) {
                accepted = Some((cand_b0, cand_beta.clone(), cand_obj, cand_ll));
                break;
            }
            step *= 0.5;
        }
        let Some((next_b0, next_beta, next_obj, next_ll)) = accepted else {
            break;
        };
        let max_delta = (next_b0 - intercept).abs().max(
            next_beta
                .iter()
                .zip(beta.iter())
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs())),
        );
        let scale = next_b0
            .abs()
            .max(next_beta.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs())));
        intercept = next_b0;
        beta = next_beta;
        cur_obj = next_obj;
        cur_ll = next_ll;
        if max_delta <= cfg.tol * scale {
            converged = true;
            break;
        }
    }

    Ok(PenalizedLogitFit {
        intercept,
        coefficients: beta,
        lambda: cfg.lambda,
        alpha: cfg.alpha,
        objective: cur_obj,
        log_likelihood: cur_ll,
        iterations,
        converged,
    })
}

impl PenalizedLogitLearner {
    fn fit_single(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        lambda: f64,
    ) -> SoResult<PenalizedLogitFit> {
        let cfg = PenalizedLogitConfig {
            lambda,
            alpha: self.alpha,
            fit_intercept: self.fit_intercept,
            max_iter: self.max_iter,
            tol: self.tol,
        };
        match weights {
            None => PenalizedLogitModel::fit(x, y, &cfg),
            Some(w) => fit_weighted_penalized_logit(x, y, w, &cfg),
        }
    }

    /// Fit a penalized logistic classifier with optional observation `weights` and CV `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary targets, or invalid hyperparameters.
    pub fn fit_model(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<FittedPenalizedLogit> {
        let (n, _p) = validate_xyw("PenalizedLogitLearner", x, y, weights)?;
        validate_binary_targets("PenalizedLogitLearner", y)?;
        validate_probability("PenalizedLogitLearner::alpha", self.alpha)?;
        validate_positive("PenalizedLogitLearner::tol", self.tol)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "PenalizedLogitLearner::max_iter must be at least 1".to_owned(),
            ));
        }

        if let Some(lam) = self.lambda {
            validate_non_negative("PenalizedLogitLearner::lambda", lam)?;
            let fit = self.fit_single(x, y, weights, lam)?;
            return Ok(FittedPenalizedLogit { fit });
        }

        let grid: Vec<f64> = match &self.lambdas {
            Some(lams) => {
                if lams.is_empty() {
                    return Err(SoError::InvalidInput(
                        "PenalizedLogitLearner::lambdas must be non-empty".to_owned(),
                    ));
                }
                for &lam in lams {
                    validate_non_negative("PenalizedLogitLearner::lambda", lam)?;
                }
                lams.clone()
            }
            None => vec![1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0],
        };

        let n_folds = self.n_folds.min(n).max(2);
        let mut rng = SoRng::seed(seed);
        let strata: Vec<i32> = y.iter().map(|&yi| i32::from(yi >= 0.5)).collect();
        let folds = rng
            .stratified_kfold_indices(&strata, n_folds)
            .or_else(|_| rng.kfold_indices(n, n_folds))?;

        let losses: Vec<SoResult<f64>> = grid
            .par_iter()
            .map(|&lam| {
                let mut total_loss = 0.0_f64;
                let mut total_w = 0.0_f64;
                for val_rows in &folds {
                    let mut is_val = vec![false; n];
                    for &idx in val_rows {
                        is_val[idx] = true;
                    }
                    let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
                    let x_tr = subset_mat(x, &train_rows);
                    let y_tr = subset_slice(y, &train_rows);
                    let w_tr = weights.map(|w| subset_slice(w, &train_rows));
                    let fit_f = self.fit_single(x_tr.as_ref(), &y_tr, w_tr.as_deref(), lam)?;
                    let x_val = subset_mat(x, val_rows);
                    let probs = fit_f.predict_proba(x_val.as_ref())?;
                    for (local_i, &row) in val_rows.iter().enumerate() {
                        let p_hat = clip_prob(probs[local_i]);
                        let wi = weights.map_or(1.0, |w| w[row]);
                        let yi = y[row];
                        total_loss -= wi * (yi * p_hat.ln() + (1.0 - yi) * (1.0 - p_hat).ln());
                        total_w += wi;
                    }
                }
                Ok(if total_w > 0.0 {
                    total_loss / total_w
                } else {
                    f64::INFINITY
                })
            })
            .collect();

        let mut best_lam = grid[0];
        let mut best_loss = f64::INFINITY;
        for (&lam, res) in grid.iter().zip(losses) {
            let loss = res?;
            if loss < best_loss {
                best_loss = loss;
                best_lam = lam;
            }
        }
        let fit = self.fit_single(x, y, weights, best_lam)?;
        Ok(FittedPenalizedLogit { fit })
    }
}

impl ClassifierFactory for PenalizedLogitLearner {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn ProbPredictor>> {
        Ok(Box::new(self.fit_model(x, y, weights, seed)?))
    }
}

// ============================================================================
// 4. SplineGamLearner (B-Spline `so-reg::GamModel` & Natural Cubic Spline GAM)
// ============================================================================

/// Spline basis family used by [`SplineGamLearner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplineBasisKind {
    /// Eilers–Marx P-spline GAM powered directly by `so_reg::GamModel` (with automatic
    /// fallback for constant/binary columns or weighted fits).
    #[default]
    BSpline,
    /// Additive natural cubic spline basis via `so_formula::NaturalSplineBasis` + CV Ridge/Logit.
    NaturalSpline,
}

/// Additive spline Generalized Additive Model learner supporting both continuous regression
/// (`RegressorFactory`) and binary probability classification (`ClassifierFactory`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplineGamLearner {
    /// Spline basis kind (`BSpline` or `NaturalSpline`).
    pub basis_kind: SplineBasisKind,
    /// Number of basis functions / degrees of freedom per continuous feature (default `6`).
    pub n_basis: usize,
    /// B-spline polynomial degree when `basis_kind == BSpline` (default `3`).
    pub degree: usize,
    /// Optional explicit per-feature roughness penalties for `GamModel`.
    pub lambdas: Option<Vec<f64>>,
    /// Maximum PIRLS / IRLS iterations (default `100`).
    pub max_iter: usize,
    /// Convergence tolerance (default `1e-7`).
    pub tol: f64,
}

impl Default for SplineGamLearner {
    fn default() -> Self {
        Self {
            basis_kind: SplineBasisKind::BSpline,
            n_basis: 6,
            degree: 3,
            lambdas: None,
            max_iter: 100,
            tol: 1e-7,
        }
    }
}

/// Per-feature additive basis transformer used when fitting natural splines, weighted GAMs,
/// or matrices containing binary/constant columns.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum ColumnExpansion {
    /// Constant column in training data (contributes zero columns).
    Constant,
    /// Low-cardinality / binary column passed linearly (centered).
    Linear { mean: f64 },
    /// Natural cubic spline basis (`so_formula::NaturalSplineBasis`).
    Natural(NaturalSplineBasis),
    /// B-spline basis (`so_formula::BSplineBasis`).
    BSpline(BSplineBasis),
}

impl ColumnExpansion {
    fn ncols(&self) -> usize {
        match self {
            Self::Constant => 0,
            Self::Linear { .. } => 1,
            Self::Natural(b) => b.df(),
            Self::BSpline(b) => b.df(),
        }
    }

    fn eval_into(&self, col: &[f64], dest: &mut Mat<f64>, col_offset: usize) -> SoResult<()> {
        match self {
            Self::Constant => Ok(()),
            Self::Linear { mean } => {
                for (i, &v) in col.iter().enumerate() {
                    dest[(i, col_offset)] = v - mean;
                }
                Ok(())
            }
            Self::Natural(basis) => {
                let mat = basis.eval(col)?;
                for j in 0..mat.ncols() {
                    for i in 0..mat.nrows() {
                        dest[(i, col_offset + j)] = mat[(i, j)];
                    }
                }
                Ok(())
            }
            Self::BSpline(basis) => {
                let mat = basis.eval(col)?;
                for j in 0..mat.ncols() {
                    for i in 0..mat.nrows() {
                        dest[(i, col_offset + j)] = mat[(i, j)];
                    }
                }
                Ok(())
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum SplineRegBackend {
    DirectGam(Box<GamFit>),
    ExpandedRidge {
        expansions: Vec<ColumnExpansion>,
        fit: FittedRidge,
    },
    Constant {
        mean: f64,
    },
}

/// Fitted spline GAM regressor returned by [`SplineGamLearner::fit_regressor`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedSplineGamRegressor {
    n_features: usize,
    backend: SplineRegBackend,
}

impl FittedSplineGamRegressor {
    /// Predict continuous responses for `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("FittedSplineGamRegressor::predict", x, self.n_features)?;
        match &self.backend {
            SplineRegBackend::DirectGam(gam) => {
                let cols = extract_columns(x);
                let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
                gam.predict(&slices)
            }
            SplineRegBackend::ExpandedRidge { expansions, fit } => {
                let design = eval_expansions(x, expansions)?;
                fit.predict(design.as_ref())
            }
            SplineRegBackend::Constant { mean } => Ok(vec![*mean; x.nrows()]),
        }
    }
}

impl Predictor for FittedSplineGamRegressor {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict(self, x)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum SplineClsBackend {
    DirectGam(Box<GamFit>),
    ExpandedLogit {
        expansions: Vec<ColumnExpansion>,
        fit: FittedPenalizedLogit,
    },
    Constant {
        prob: f64,
    },
}

/// Fitted spline GAM binary classifier returned by [`SplineGamLearner::fit_classifier`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedSplineGamClassifier {
    n_features: usize,
    backend: SplineClsBackend,
}

impl FittedSplineGamClassifier {
    /// Predict positive-class probabilities clipped safely to `[1e-12, 1 - 1e-12]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x(
            "FittedSplineGamClassifier::predict_proba",
            x,
            self.n_features,
        )?;
        match &self.backend {
            SplineClsBackend::DirectGam(gam) => {
                let cols = extract_columns(x);
                let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
                let raw = gam.predict(&slices)?;
                Ok(raw.into_iter().map(clip_prob).collect())
            }
            SplineClsBackend::ExpandedLogit { expansions, fit } => {
                let design = eval_expansions(x, expansions)?;
                fit.predict_proba(design.as_ref())
            }
            SplineClsBackend::Constant { prob } => Ok(vec![clip_prob(*prob); x.nrows()]),
        }
    }
}

impl ProbPredictor for FittedSplineGamClassifier {
    fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict_proba(self, x)
    }
}

fn extract_columns(x: MatRef<'_, f64>) -> Vec<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    (0..p)
        .map(|j| (0..n).map(|i| x[(i, j)]).collect())
        .collect()
}

fn count_distinct(col: &[f64]) -> usize {
    let mut sorted = col.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.dedup();
    sorted.len()
}

fn build_expansions(
    cols: &[Vec<f64>],
    kind: SplineBasisKind,
    n_basis: usize,
    degree: usize,
) -> SoResult<(Vec<ColumnExpansion>, Mat<f64>)> {
    let n = cols.first().map_or(0, Vec::len);
    let mut expansions = Vec::with_capacity(cols.len());
    let mut total_cols = 0usize;

    for col in cols {
        let n_uniq = count_distinct(col);
        let exp = if n_uniq <= 1 {
            ColumnExpansion::Constant
        } else if n_uniq <= 3 {
            let mean = col.iter().sum::<f64>() / (n as f64);
            ColumnExpansion::Linear { mean }
        } else {
            match kind {
                SplineBasisKind::NaturalSpline => {
                    let df = n_basis.min(n_uniq.saturating_sub(1)).max(2);
                    match NaturalSplineBasis::fit(col, df, false) {
                        Ok(basis) => ColumnExpansion::Natural(basis),
                        Err(_) => {
                            let mean = col.iter().sum::<f64>() / (n as f64);
                            ColumnExpansion::Linear { mean }
                        }
                    }
                }
                SplineBasisKind::BSpline => {
                    let deg = degree.min(n_uniq.saturating_sub(2)).max(1);
                    let df = n_basis.max(deg + 1).min(n_uniq + deg - 1);
                    match BSplineBasis::fit(col, df, deg, false) {
                        Ok(basis) => ColumnExpansion::BSpline(basis),
                        Err(_) => {
                            let mean = col.iter().sum::<f64>() / (n as f64);
                            ColumnExpansion::Linear { mean }
                        }
                    }
                }
            }
        };
        total_cols += exp.ncols();
        expansions.push(exp);
    }

    let mut design = Mat::<f64>::zeros(n, total_cols);
    let mut offset = 0usize;
    for (col, exp) in cols.iter().zip(expansions.iter()) {
        exp.eval_into(col, &mut design, offset)?;
        offset += exp.ncols();
    }
    Ok((expansions, design))
}

fn eval_expansions(x: MatRef<'_, f64>, expansions: &[ColumnExpansion]) -> SoResult<Mat<f64>> {
    let cols = extract_columns(x);
    let total_cols: usize = expansions.iter().map(ColumnExpansion::ncols).sum();
    let mut design = Mat::<f64>::zeros(x.nrows(), total_cols);
    let mut offset = 0usize;
    for (col, exp) in cols.iter().zip(expansions.iter()) {
        exp.eval_into(col, &mut design, offset)?;
        offset += exp.ncols();
    }
    Ok(design)
}

impl SplineGamLearner {
    fn validate_config(&self) -> SoResult<()> {
        if self.degree == 0 {
            return Err(SoError::InvalidInput(
                "SplineGamLearner::degree must be at least 1".to_owned(),
            ));
        }
        if self.n_basis < 2 {
            return Err(SoError::InvalidInput(
                "SplineGamLearner::n_basis must be at least 2".to_owned(),
            ));
        }
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SplineGamLearner::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("SplineGamLearner::tol", self.tol)
    }

    /// Fit an additive spline GAM regressor.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, dimensions, weights, or hyperparameters.
    pub fn fit_regressor(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
    ) -> SoResult<FittedSplineGamRegressor> {
        let (_n, p) = validate_xyw("SplineGamLearner::fit_regressor", x, y, weights)?;
        self.validate_config()?;
        let cols = extract_columns(x);

        let all_continuous = cols.iter().all(|c| count_distinct(c) > 3);
        let min_gam_basis = self.degree + 2;
        if self.basis_kind == SplineBasisKind::BSpline
            && weights.is_none()
            && all_continuous
            && self.n_basis >= min_gam_basis
            && (self.lambdas.is_some() || p <= 3)
        {
            let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
            let gam_cfg = GamConfig {
                n_basis: self.n_basis,
                degree: self.degree,
                link: None,
                lambdas: self.lambdas.clone(),
                max_iter: self.max_iter,
                tol: self.tol,
            };
            if let Ok(gam) = GamModel::fit(&slices, y, GlmFamily::Gaussian, &gam_cfg) {
                return Ok(FittedSplineGamRegressor {
                    n_features: p,
                    backend: SplineRegBackend::DirectGam(Box::new(gam)),
                });
            }
        }

        let (expansions, design) =
            build_expansions(&cols, self.basis_kind, self.n_basis, self.degree)?;
        if design.ncols() == 0 {
            let mean = crate::utils::weighted_mean(y, weights)?;
            return Ok(FittedSplineGamRegressor {
                n_features: p,
                backend: SplineRegBackend::Constant { mean },
            });
        }
        let fit = RidgeLearner::default().fit_model(design.as_ref(), y, weights)?;
        Ok(FittedSplineGamRegressor {
            n_features: p,
            backend: SplineRegBackend::ExpandedRidge { expansions, fit },
        })
    }

    /// Fit an additive spline GAM binary classifier.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, non-binary targets, weights, or hyperparameters.
    pub fn fit_classifier(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<FittedSplineGamClassifier> {
        let (_n, p) = validate_xyw("SplineGamLearner::fit_classifier", x, y, weights)?;
        validate_binary_targets("SplineGamLearner::fit_classifier", y)?;
        self.validate_config()?;
        let cols = extract_columns(x);

        let all_continuous = cols.iter().all(|c| count_distinct(c) > 3);
        let min_gam_basis = self.degree + 2;
        if self.basis_kind == SplineBasisKind::BSpline
            && weights.is_none()
            && all_continuous
            && self.n_basis >= min_gam_basis
            && (self.lambdas.is_some() || p <= 3)
        {
            let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
            let gam_cfg = GamConfig {
                n_basis: self.n_basis,
                degree: self.degree,
                link: None,
                lambdas: self.lambdas.clone(),
                max_iter: self.max_iter,
                tol: self.tol,
            };
            if let Ok(gam) = GamModel::fit(&slices, y, GlmFamily::Binomial, &gam_cfg) {
                return Ok(FittedSplineGamClassifier {
                    n_features: p,
                    backend: SplineClsBackend::DirectGam(Box::new(gam)),
                });
            }
        }

        let (expansions, design) =
            build_expansions(&cols, self.basis_kind, self.n_basis, self.degree)?;
        if design.ncols() == 0 {
            let prob = crate::utils::weighted_mean(y, weights)?;
            return Ok(FittedSplineGamClassifier {
                n_features: p,
                backend: SplineClsBackend::Constant { prob },
            });
        }
        let fit = PenalizedLogitLearner {
            alpha: 0.0,
            max_iter: self.max_iter,
            tol: self.tol,
            ..PenalizedLogitLearner::default()
        }
        .fit_model(design.as_ref(), y, weights, seed)?;
        Ok(FittedSplineGamClassifier {
            n_features: p,
            backend: SplineClsBackend::ExpandedLogit { expansions, fit },
        })
    }
}

impl RegressorFactory for SplineGamLearner {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        _seed: u64,
    ) -> SoResult<Box<dyn Predictor>> {
        Ok(Box::new(self.fit_regressor(x, y, weights)?))
    }
}

impl ClassifierFactory for SplineGamLearner {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn ProbPredictor>> {
        Ok(Box::new(self.fit_classifier(x, y, weights, seed)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use so_linalg::{mat_ref_row_major, mat_to_row_major};

    fn assert_close(got: f64, exp: f64, tol: f64, label: &str) {
        let diff = (got - exp).abs();
        let scale = exp.abs().max(1.0);
        assert!(
            diff <= tol * scale,
            "{label}: got={got:.16e}, exp={exp:.16e}, diff={diff:.3e} (tol={:.3e})",
            tol * scale
        );
    }

    fn assert_ridge_fit_parity(got: &RidgeFit, exp: &RidgeFit, tol: f64, label: &str) {
        assert_close(
            got.intercept,
            exp.intercept,
            tol,
            &format!("{label} intercept"),
        );
        assert_eq!(got.coefficients.len(), exp.coefficients.len());
        for (j, (&a, &b)) in got
            .coefficients
            .iter()
            .zip(exp.coefficients.iter())
            .enumerate()
        {
            assert_close(a, b, tol, &format!("{label} coef[{j}]"));
        }
        assert_close(
            got.effective_df,
            exp.effective_df,
            tol,
            &format!("{label} effective_df"),
        );
        assert_close(got.gcv, exp.gcv, tol, &format!("{label} gcv"));
        assert_close(got.loocv, exp.loocv, tol, &format!("{label} loocv"));
        for (i, (&a, &b)) in got.fitted.iter().zip(exp.fitted.iter()).enumerate() {
            assert_close(a, b, tol, &format!("{label} fitted[{i}]"));
        }
        for (i, (&a, &b)) in got.residuals.iter().zip(exp.residuals.iter()).enumerate() {
            assert_close(a, b, tol, &format!("{label} residuals[{i}]"));
        }
    }

    #[test]
    fn ridge_cholesky_matches_svd_unweighted_weighted_standardized_unstandardized() {
        let mut rng = SoRng::seed(202612);
        let n = 320usize;
        let p = 12usize;
        let x_std = Mat::from_fn(n, p, |_, _| rng.standard_normal());
        let x_te = Mat::from_fn(40, p, |_, _| rng.standard_normal());
        let beta_true: Vec<f64> = (0..p)
            .map(|j| if j % 2 == 0 { 1.2 } else { -0.7 } / ((j + 1) as f64).sqrt())
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let mut lin = 2.5;
                for (j, &bj) in beta_true.iter().enumerate() {
                    lin += x_std[(i, j)] * bj;
                }
                lin + 0.4 * rng.standard_normal()
            })
            .collect();
        let weights: Vec<f64> = (0..n).map(|_| 0.25 + 2.5 * rng.next_f64()).collect();

        // Unstandardized positively shifted design with heterogeneous column scales.
        let x_unstd = Mat::from_fn(n, p, |i, j| {
            let scale = if j % 3 == 0 {
                50.0
            } else if j % 3 == 1 {
                0.05
            } else {
                3.0
            };
            scale * (x_std[(i, j)] + 2.0)
        });
        let x_unstd_te = Mat::from_fn(40, p, |i, j| {
            let scale = if j % 3 == 0 {
                50.0
            } else if j % 3 == 1 {
                0.05
            } else {
                3.0
            };
            scale * (x_te[(i, j)] + 2.0)
        });
        let x_std_row_buf = mat_to_row_major(x_std.as_ref());
        let x_std_row = mat_ref_row_major(&x_std_row_buf, n, p).unwrap();

        for &fit_intercept in &[true, false] {
            for &lam in &[0.05_f64, 1.0, 25.0] {
                let learner = RidgeLearner {
                    lambda: Some(lam),
                    fit_intercept,
                    ..RidgeLearner::default()
                };

                // 1. Standardized column-major & row-major (Tier 1 zero-copy fast path).
                let scanned = validate_and_scan_xy("test", x_std.as_ref(), &y).unwrap();
                assert!(
                    try_fit_ridge_cholesky(x_std.as_ref(), &y, &scanned, lam, fit_intercept, false)
                        .unwrap()
                        .is_some(),
                    "standardized design must hit Cholesky fast path"
                );
                let svd_ref = RidgeModel::fit(x_std.as_ref(), &y, lam, fit_intercept).unwrap();
                let fast_col = learner.fit_model(x_std.as_ref(), &y, None).unwrap();
                let fast_row = learner.fit_model(x_std_row, &y, None).unwrap();
                assert_ridge_fit_parity(&fast_col.fit, &svd_ref, 1e-12, "std col");
                assert_ridge_fit_parity(&fast_row.fit, &svd_ref, 1e-12, "std row");

                let fac_pred = RegressorFactory::fit(&learner, x_std.as_ref(), &y, None, 0)
                    .unwrap()
                    .predict(x_te.as_ref())
                    .unwrap();
                let svd_pred = svd_ref.predict(x_te.as_ref()).unwrap();
                for (i, (&a, &b)) in fac_pred.iter().zip(svd_pred.iter()).enumerate() {
                    assert_close(a, b, 1e-12, &format!("std factory pred[{i}]"));
                }

                // 2. Unstandardized positively shifted & multi-scale (Tier 2 fast centering).
                let scanned_u = validate_and_scan_xy("test", x_unstd.as_ref(), &y).unwrap();
                assert!(
                    try_fit_ridge_cholesky(
                        x_unstd.as_ref(),
                        &y,
                        &scanned_u,
                        lam,
                        fit_intercept,
                        true
                    )
                    .unwrap()
                    .is_some(),
                    "unstandardized well-conditioned design must hit Cholesky fast path"
                );
                let svd_u = RidgeModel::fit(x_unstd.as_ref(), &y, lam, fit_intercept).unwrap();
                let fast_u = learner.fit_model(x_unstd.as_ref(), &y, None).unwrap();
                assert_ridge_fit_parity(&fast_u.fit, &svd_u, 1e-12, "unstd");

                let fac_u_pred = RegressorFactory::fit(&learner, x_unstd.as_ref(), &y, None, 0)
                    .unwrap()
                    .predict(x_unstd_te.as_ref())
                    .unwrap();
                let svd_u_pred = svd_u.predict(x_unstd_te.as_ref()).unwrap();
                for (i, (&a, &b)) in fac_u_pred.iter().zip(svd_u_pred.iter()).enumerate() {
                    assert_close(a, b, 1e-12, &format!("unstd factory pred[{i}]"));
                }

                // 3. Weighted Ridge parity vs direct SVD on weighted transformed system.
                let WeightedRidgeXy {
                    x_w,
                    y_w,
                    x_mean,
                    y_mean,
                } = build_weighted_ridge_xy(x_std.as_ref(), &y, &weights, n, p, fit_intercept)
                    .unwrap();
                let mut svd_w = RidgeModel::fit(x_w.as_ref(), &y_w, lam, false).unwrap();
                if fit_intercept {
                    svd_w.intercept = y_mean - dot(&x_mean, &svd_w.coefficients).unwrap();
                }
                svd_w.fitted =
                    linear_predict(x_std.as_ref(), &svd_w.coefficients, svd_w.intercept).unwrap();
                svd_w.residuals = y
                    .iter()
                    .zip(svd_w.fitted.iter())
                    .map(|(&yi, &fi)| yi - fi)
                    .collect();

                let fast_w = learner
                    .fit_model(x_std.as_ref(), &y, Some(&weights))
                    .unwrap();
                assert_ridge_fit_parity(&fast_w.fit, &svd_w, 1e-12, "weighted");

                let fac_w_pred =
                    RegressorFactory::fit(&learner, x_std.as_ref(), &y, Some(&weights), 0)
                        .unwrap()
                        .predict(x_te.as_ref())
                        .unwrap();
                let svd_w_pred = svd_w.predict(x_te.as_ref()).unwrap();
                for (i, (&a, &b)) in fac_w_pred.iter().zip(svd_w_pred.iter()).enumerate() {
                    assert_close(a, b, 1e-12, &format!("weighted factory pred[{i}]"));
                }
            }
        }
    }

    #[test]
    fn ridge_cholesky_shifted_collinear_zero_lambda_high_dim_and_scale_safeguards() {
        let mut rng = SoRng::seed(202613);
        let n = 120usize;
        let p = 5usize;
        let x_base = Mat::from_fn(n, p, |_, _| rng.standard_normal());
        let y_base: Vec<f64> = (0..n)
            .map(|i| {
                1.5 + 2.0 * x_base[(i, 0)] - 1.0 * x_base[(i, 1)]
                    + 0.5 * x_base[(i, 2)]
                    + 0.2 * rng.standard_normal()
            })
            .collect();

        // 1. Shifted (+1e7) X and (+1e7) y: exact two-part centering path matches SVD to < 1e-12.
        let shift = 1e7_f64;
        let x_sh = Mat::from_fn(n, p, |i, j| x_base[(i, j)] + shift * ((j + 1) as f64));
        let y_sh: Vec<f64> = y_base.iter().map(|&v| v + shift).collect();
        let learner_1 = RidgeLearner {
            lambda: Some(1.0),
            fit_intercept: true,
            ..RidgeLearner::default()
        };
        let scanned_sh = validate_and_scan_xy("shift", x_sh.as_ref(), &y_sh).unwrap();
        assert!(
            try_fit_ridge_cholesky(x_sh.as_ref(), &y_sh, &scanned_sh, 1.0, true, true)
                .unwrap()
                .is_some(),
            "shifted well-conditioned design must stay fast with exact two-part centering"
        );
        let fast_sh = learner_1.fit_model(x_sh.as_ref(), &y_sh, None).unwrap();
        let svd_sh = RidgeModel::fit(x_sh.as_ref(), &y_sh, 1.0, true).unwrap();
        assert_ridge_fit_parity(&fast_sh.fit, &svd_sh, 1e-12, "shifted +1e7");

        // 2. Exact collinearity (col2 = col0 + col1) across lambda = 1.0, 1e-12, 1e-35, 0.0.
        let x_col = Mat::from_fn(n, 3, |i, j| match j {
            0 => x_base[(i, 0)],
            1 => x_base[(i, 1)],
            2 => x_base[(i, 0)] + x_base[(i, 1)],
            _ => 0.0,
        });
        for &lam in &[1.0_f64, 1e-8, 1e-35, 0.0] {
            let l = RidgeLearner {
                lambda: Some(lam),
                fit_intercept: true,
                ..RidgeLearner::default()
            };
            let got = l.fit_model(x_col.as_ref(), &y_base, None).unwrap();
            let exp = RidgeModel::fit(x_col.as_ref(), &y_base, lam, true).unwrap();
            assert_ridge_fit_parity(&got.fit, &exp, 1e-12, &format!("collinear lam={lam:e}"));
            let fac_p = RegressorFactory::fit(&l, x_col.as_ref(), &y_base, None, 0)
                .unwrap()
                .predict(x_col.as_ref())
                .unwrap();
            let svd_p = exp.predict(x_col.as_ref()).unwrap();
            for (i, (&a, &b)) in fac_p.iter().zip(svd_p.iter()).enumerate() {
                assert_close(a, b, 1e-12, &format!("collinear lam={lam:e} pred[{i}]"));
            }
        }
        // Tiny/zero lambda on collinear design must fall back to SVD (return None from Cholesky).
        let scanned_col = validate_and_scan_xy("col", x_col.as_ref(), &y_base).unwrap();
        for &tiny_lam in &[0.0_f64, 1e-35, 1e-12] {
            assert!(
                try_fit_ridge_cholesky(
                    x_col.as_ref(),
                    &y_base,
                    &scanned_col,
                    tiny_lam,
                    true,
                    false
                )
                .unwrap()
                .is_none(),
                "collinear design with lam={tiny_lam:e} must fall back to SVD"
            );
        }

        // 3. High-dimensional p > n must fall back to SVD and match exactly.
        let x_wide = Mat::from_fn(15, 30, |_, _| rng.standard_normal());
        let y_wide: Vec<f64> = (0..15).map(|i| y_base[i]).collect();
        let scanned_w = validate_and_scan_xy("wide", x_wide.as_ref(), &y_wide).unwrap();
        assert!(
            try_fit_ridge_cholesky(x_wide.as_ref(), &y_wide, &scanned_w, 1.0, true, false)
                .unwrap()
                .is_none(),
            "p > n must fall back to SVD"
        );
        let got_wide = learner_1.fit_model(x_wide.as_ref(), &y_wide, None).unwrap();
        let exp_wide = RidgeModel::fit(x_wide.as_ref(), &y_wide, 1.0, true).unwrap();
        assert_ridge_fit_parity(&got_wide.fit, &exp_wide, 1e-12, "p > n");

        // 4. Extreme scales: y * 1e-9 stays on fast path; x * 1e150 / 1e-150 falls back to SVD.
        let y_tiny: Vec<f64> = y_base.iter().map(|&v| v * 1e-9).collect();
        let got_tiny = learner_1.fit_model(x_base.as_ref(), &y_tiny, None).unwrap();
        let exp_tiny = RidgeModel::fit(x_base.as_ref(), &y_tiny, 1.0, true).unwrap();
        assert_ridge_fit_parity(&got_tiny.fit, &exp_tiny, 1e-12, "y * 1e-9");

        for &scale in &[1e150_f64, 1e-150] {
            let x_ext = Mat::from_fn(n, p, |i, j| x_base[(i, j)] * scale);
            let scanned_e = validate_and_scan_xy("ext", x_ext.as_ref(), &y_base).unwrap();
            assert!(
                try_fit_ridge_cholesky(x_ext.as_ref(), &y_base, &scanned_e, 1.0, true, false)
                    .unwrap()
                    .is_none()
            );
            let got_ext = learner_1.fit_model(x_ext.as_ref(), &y_base, None).unwrap();
            let exp_ext = RidgeModel::fit(x_ext.as_ref(), &y_base, 1.0, true).unwrap();
            assert_ridge_fit_parity(&got_ext.fit, &exp_ext, 1e-12, &format!("scale={scale:e}"));
        }

        // 5. Constant nonzero column mixed with continuous features matches SVD to < 1e-12.
        let x_const = Mat::from_fn(n, 3, |i, j| match j {
            0 => 7.25,
            1 => x_base[(i, 0)],
            _ => x_base[(i, 1)],
        });
        let got_c = learner_1
            .fit_model(x_const.as_ref(), &y_base, None)
            .unwrap();
        let exp_c = RidgeModel::fit(x_const.as_ref(), &y_base, 1.0, true).unwrap();
        assert_ridge_fit_parity(&got_c.fit, &exp_c, 1e-12, "constant col");

        // 6. Non-finite inputs return exact NonFiniteInput errors.
        let mut x_nan = x_base.clone();
        x_nan[(3, 2)] = f64::NAN;
        assert!(matches!(
            learner_1.fit_model(x_nan.as_ref(), &y_base, None),
            Err(SoError::NonFiniteInput { ref name, .. }) if name == "x"
        ));
        let mut y_inf = y_base.clone();
        y_inf[5] = f64::INFINITY;
        assert!(matches!(
            learner_1.fit_model(x_base.as_ref(), &y_inf, None),
            Err(SoError::NonFiniteInput { ref name, .. }) if name == "y"
        ));
    }
}
