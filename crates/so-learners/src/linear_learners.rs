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
    CholeskySolver, Mat, MatRef, Par, ProductWorkspace, Workspace, accurate_mean_and_residuals,
    axpy, dot, exact_pow2_scale, get_global_parallelism, gram_xtx, gram_xtx_with_par, inf_norm,
    map_error, mat_axpy_in_place, mat_ref_col_major, mat_ref_row_major, mat_vec_mul,
    mat_vec_mul_into, pow2_exponent, scal, scale_by_pow2_exp, solve_lower_in_place,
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
    clip_prob, linear_predict, subset_slice, validate_binary_targets, validate_predict_x,
    validate_xyw,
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
                let x_tr = subset_mat_tiled(x, &train_rows);
                let y_tr = subset_slice(&y_scaled, &train_rows);
                let w_tr = subset_slice(w, &train_rows);
                let path = solve_elastic_net_path(
                    x_tr.as_ref(),
                    &y_tr,
                    Some(&w_tr),
                    &grid_eff,
                    &cd_cfg_scaled,
                )?;
                let x_val = subset_mat_tiled(x, val_rows);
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

/// Extract selected rows of `x` into a contiguous column-major [`Mat<f64>`] using
/// layout-aware cache-tiled streaming (avoiding strided column reads on C-order matrices).
fn subset_mat_tiled(x: MatRef<'_, f64>, rows: &[usize]) -> Mat<f64> {
    let n_src = x.nrows();
    let n_sub = rows.len();
    let p = x.ncols();
    if n_sub == 0 || p == 0 || n_src == 0 {
        return Mat::<f64>::zeros(n_sub, p);
    }
    let mut out = Mat::<f64>::zeros(n_sub, p);
    if let Some(dst) = out.try_as_col_major_slice_mut() {
        if let Some((src, cs)) = x.try_strided_col_major() {
            for (j, d_col) in dst.chunks_exact_mut(n_sub).enumerate() {
                let s_col = &src[j * cs..j * cs + n_src];
                for (d_slot, &r) in d_col.iter_mut().zip(rows.iter()) {
                    *d_slot = s_col[r];
                }
            }
            return out;
        }
        if let Some((src, rs)) = x.try_strided_row_major() {
            const ROW_TILE: usize = 64;
            const COL_TILE: usize = 16;
            let mut tile = [0.0_f64; ROW_TILE * COL_TILE];
            let mut r0 = 0usize;
            while r0 < n_sub {
                let r1 = (r0 + ROW_TILE).min(n_sub);
                let row_slice = &rows[r0..r1];
                let mut j0 = 0usize;
                while j0 < p {
                    let j1 = (j0 + COL_TILE).min(p);
                    let cb = j1 - j0;
                    for (lr, &r) in row_slice.iter().enumerate() {
                        let s_row = &src[r * rs + j0..r * rs + j1];
                        tile[lr * cb..lr * cb + cb].copy_from_slice(s_row);
                    }
                    for lc in 0..cb {
                        let d_col = &mut dst[(j0 + lc) * n_sub + r0..(j0 + lc) * n_sub + r1];
                        for (lr, d_slot) in d_col.iter_mut().enumerate() {
                            *d_slot = tile[lr * cb + lc];
                        }
                    }
                    j0 = j1;
                }
                r0 = r1;
            }
            return out;
        }
    }
    Mat::from_fn(n_sub, p, |i, j| x[(rows[i], j)])
}

/// Normalize non-negative observation weights without overflow/underflow, returning
/// `(u_norm, w_obs_sum)` where `sum(u_norm) == 1.0`.
fn normalize_obs_weights(obs_w: &[f64]) -> SoResult<(Vec<f64>, f64)> {
    let w_max = inf_norm(obs_w);
    if !w_max.is_finite() || w_max <= 0.0 {
        return Err(SoError::InvalidInput(
            "PenalizedLogitLearner: sum of observation weights must be strictly positive"
                .to_owned(),
        ));
    }
    let w_scale = exact_pow2_scale(w_max);
    let inv_scale = 1.0 / w_scale;
    let mut u_norm = Vec::with_capacity(obs_w.len());
    let mut scaled_sum = 0.0_f64;
    for &wi in obs_w {
        let s = wi * inv_scale;
        scaled_sum += s;
        u_norm.push(s);
    }
    if !scaled_sum.is_finite() || scaled_sum <= 0.0 {
        return Err(SoError::InvalidInput(
            "PenalizedLogitLearner: sum of observation weights must be strictly positive"
                .to_owned(),
        ));
    }
    scal(1.0 / scaled_sum, &mut u_norm);
    Ok((u_norm, scaled_sum * w_scale))
}

struct PreparedLogitX<'a> {
    x_owned: Option<Mat<f64>>,
    x_orig: MatRef<'a, f64>,
    x_mean_hi: Vec<f64>,
    x_mean_lo: Vec<f64>,
    centered: bool,
    col_exp: Vec<i32>,
    needs_scale: bool,
}

impl PreparedLogitX<'_> {
    #[inline]
    fn as_ref(&self) -> MatRef<'_, f64> {
        match &self.x_owned {
            Some(m) => m.as_ref(),
            None => self.x_orig,
        }
    }
}

/// Choose exact per-column power-of-two equilibration exponent `e` (`col_scale = 2^e`)
/// for a column with maximum absolute magnitude `m`. Returns `0` for normal-scale or zero columns.
#[inline]
fn logit_col_equil_exp(m: f64, lambda: f64) -> i32 {
    if !m.is_finite() || m <= 0.0 || (1e-100..=1e100).contains(&m) {
        return 0;
    }
    let e_raw = pow2_exponent(m);
    if m > 1e100 || lambda == 0.0 {
        return e_raw;
    }
    let target = scale_by_pow2_exp(lambda, -2 * e_raw);
    if target.is_finite() && target <= 1e250 {
        e_raw
    } else {
        let cap = (lambda / 1e200).sqrt();
        if cap.is_finite() && cap > 0.0 && cap < 1.0 {
            pow2_exponent(cap)
        } else {
            0
        }
    }
}

/// Inspect feature matrix `x` once for large-shift cancellation risk and extreme per-column scale.
///
/// Well-conditioned, unshifted designs (both C-order and F-order) are borrowed zero-copy.
/// Severely shifted designs (e.g. `+1e7`) are centered once via exact two-pass
/// `accurate_mean_and_residuals`, and extreme-magnitude columns (`< 1e-100` or `> 1e100`) are
/// independently power-of-two equilibrated per column so mixed-scale features never drop smaller
/// normal-scale columns or underflow Gram diagonals.
fn prepare_logit_x(
    x: MatRef<'_, f64>,
    fit_intercept: bool,
    lambda: f64,
) -> SoResult<PreparedLogitX<'_>> {
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;
    let mut col_sum = vec![0.0_f64; p];
    let mut col_min = vec![f64::INFINITY; p];
    let mut col_max = vec![f64::NEG_INFINITY; p];

    if let Some((src, cs)) = x.try_strided_col_major() {
        for j in 0..p {
            let col = &src[j * cs..j * cs + n];
            let mut csum = 0.0_f64;
            let mut cmin = f64::INFINITY;
            let mut cmax = f64::NEG_INFINITY;
            for &v in col {
                csum += v;
                if v < cmin {
                    cmin = v;
                }
                if v > cmax {
                    cmax = v;
                }
            }
            col_sum[j] = csum;
            col_min[j] = cmin;
            col_max[j] = cmax;
        }
    } else if let Some((src, rs)) = x.try_strided_row_major() {
        for i in 0..n {
            let row = &src[i * rs..i * rs + p];
            for (j, &v) in row.iter().enumerate() {
                col_sum[j] += v;
                if v < col_min[j] {
                    col_min[j] = v;
                }
                if v > col_max[j] {
                    col_max[j] = v;
                }
            }
        }
    } else {
        for j in 0..p {
            let mut csum = 0.0_f64;
            let mut cmin = f64::INFINITY;
            let mut cmax = f64::NEG_INFINITY;
            for i in 0..n {
                let v = x[(i, j)];
                csum += v;
                if v < cmin {
                    cmin = v;
                }
                if v > cmax {
                    cmax = v;
                }
            }
            col_sum[j] = csum;
            col_min[j] = cmin;
            col_max[j] = cmax;
        }
    }

    let needs_center = fit_intercept
        && (0..p).any(|j| {
            let range = col_max[j] - col_min[j];
            let mean_abs = (col_sum[j] / nf).abs();
            (range == 0.0 && col_min[j] != 0.0)
                || (range > 0.0 && (!mean_abs.is_finite() || mean_abs > 10.0 * range))
        });

    if needs_center {
        let mut x_c = Mat::<f64>::zeros(n, p);
        let mut x_mean_hi = vec![0.0_f64; p];
        let mut x_mean_lo = vec![0.0_f64; p];
        let mut col_buf = vec![0.0_f64; n];
        let mut col_exp = vec![0_i32; p];
        let mut needs_scale = false;
        for (j, (xmh, xml)) in x_mean_hi.iter_mut().zip(x_mean_lo.iter_mut()).enumerate() {
            if let Some((src, cs)) = x.try_strided_col_major() {
                col_buf.copy_from_slice(&src[j * cs..j * cs + n]);
            } else {
                for (i, slot) in col_buf.iter_mut().enumerate() {
                    *slot = x[(i, j)];
                }
            }
            let parts = accurate_mean_and_residuals(&col_buf)?;
            *xmh = parts.mean;
            *xml = parts.mean_lo;
            let c_mag = inf_norm(&parts.residuals);
            let e = logit_col_equil_exp(c_mag, lambda);
            col_exp[j] = e;
            if e != 0 {
                needs_scale = true;
            }
            if let Some(dst) = x_c.try_as_col_major_slice_mut() {
                let d_col = &mut dst[j * n..(j + 1) * n];
                if e == 0 {
                    d_col.copy_from_slice(&parts.residuals);
                } else {
                    for (slot, &r) in d_col.iter_mut().zip(parts.residuals.iter()) {
                        *slot = scale_by_pow2_exp(r, -e);
                    }
                }
            } else if e == 0 {
                for (i, &r) in parts.residuals.iter().enumerate() {
                    x_c[(i, j)] = r;
                }
            } else {
                for (i, &r) in parts.residuals.iter().enumerate() {
                    x_c[(i, j)] = scale_by_pow2_exp(r, -e);
                }
            }
        }
        return Ok(PreparedLogitX {
            x_owned: Some(x_c),
            x_orig: x,
            x_mean_hi,
            x_mean_lo,
            centered: true,
            col_exp,
            needs_scale,
        });
    }

    let mut col_exp = vec![0_i32; p];
    let mut needs_scale = false;
    for j in 0..p {
        let c_mag = col_min[j].abs().max(col_max[j].abs());
        let e = logit_col_equil_exp(c_mag, lambda);
        col_exp[j] = e;
        if e != 0 {
            needs_scale = true;
        }
    }

    if needs_scale {
        let mut x_s = Mat::<f64>::zeros(n, p);
        if let Some(dst) = x_s.try_as_col_major_slice_mut() {
            if let Some((src, cs)) = x.try_strided_col_major() {
                for (j, d_col) in dst.chunks_exact_mut(n).enumerate() {
                    let s_col = &src[j * cs..j * cs + n];
                    let e = col_exp[j];
                    if e == 0 {
                        d_col.copy_from_slice(s_col);
                    } else {
                        for (d_slot, &v) in d_col.iter_mut().zip(s_col.iter()) {
                            *d_slot = scale_by_pow2_exp(v, -e);
                        }
                    }
                }
            } else if let Some((src, rs)) = x.try_strided_row_major() {
                for i in 0..n {
                    let s_row = &src[i * rs..i * rs + p];
                    for (j, (&v, &e)) in s_row.iter().zip(col_exp.iter()).enumerate() {
                        dst[j * n + i] = if e == 0 { v } else { scale_by_pow2_exp(v, -e) };
                    }
                }
            } else {
                for (j, &e) in col_exp.iter().enumerate() {
                    for i in 0..n {
                        let v = x[(i, j)];
                        dst[j * n + i] = if e == 0 { v } else { scale_by_pow2_exp(v, -e) };
                    }
                }
            }
        } else {
            for (j, &e) in col_exp.iter().enumerate() {
                for i in 0..n {
                    let v = x[(i, j)];
                    x_s[(i, j)] = if e == 0 { v } else { scale_by_pow2_exp(v, -e) };
                }
            }
        }
        return Ok(PreparedLogitX {
            x_owned: Some(x_s),
            x_orig: x,
            x_mean_hi: Vec::new(),
            x_mean_lo: Vec::new(),
            centered: false,
            col_exp,
            needs_scale: true,
        });
    }

    Ok(PreparedLogitX {
        x_owned: None,
        x_orig: x,
        x_mean_hi: Vec::new(),
        x_mean_lo: Vec::new(),
        centered: false,
        col_exp: Vec::new(),
        needs_scale: false,
    })
}

/// Dimensionless dual convergence test requiring both unfloored parameter convergence and
/// log-odds linear-predictor convergence.
#[inline]
fn weighted_logit_step_converged(
    eta_b0_delta: f64,
    max_delta: f64,
    beta: &[f64],
    next_b0: f64,
    eta_xb_delta: f64,
    xb_inf: f64,
    tol: f64,
) -> bool {
    let beta_inf = inf_norm(beta);
    let param_scale = if beta_inf > 0.0 {
        next_b0.abs().max(beta_inf)
    } else {
        next_b0.abs().max(1.0)
    };
    let eta_delta = eta_b0_delta + eta_xb_delta;
    let eta_scale = 1.0 + next_b0.abs() + xb_inf;
    max_delta <= tol * param_scale && eta_delta <= tol * eta_scale
}

#[inline]
fn weighted_logit_chunk_count(n: usize, p: usize) -> usize {
    if p <= 128 && n >= 2048 {
        8
    } else if p <= 128 && n >= 1024 {
        4
    } else {
        1
    }
}

struct WeightedLogitChunkOut {
    gram: Mat<f64>,
    xtg: Vec<f64>,
    mw: Vec<f64>,
    w1: f64,
    g1: f64,
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal L2-tiled weighted logit chunk assembler taking validated read-only slices"
)]
fn assemble_weighted_logit_chunk(
    x: MatRef<'_, f64>,
    y: &[f64],
    u_norm: &[f64],
    xb: &[f64],
    intercept: f64,
    fit_intercept: bool,
    c_start: usize,
    c_end: usize,
    par_gram: Par,
) -> SoResult<WeightedLogitChunkOut> {
    let p = x.ncols();
    let tile_base = (16_384 / p.max(1)).clamp(256, 512);
    let buf_cap = (c_end - c_start).min(tile_base + 255);
    let mut tile_buf = vec![0.0_f64; buf_cap * p];
    let mut w_tile = vec![0.0_f64; buf_cap];
    let mut sw_tile = vec![0.0_f64; buf_cap];
    let mut g_tile = vec![0.0_f64; buf_cap];

    let mut local_gram = Mat::<f64>::zeros(p, p);
    let mut local_xtg = vec![0.0_f64; p];
    let mut local_mw = if fit_intercept {
        vec![0.0_f64; p]
    } else {
        Vec::new()
    };
    let mut w1 = 0.0_f64;
    let mut g1 = 0.0_f64;
    let mut prod_ws: Option<ProductWorkspace> = None;
    let mut fallback_gram: Option<Mat<f64>> = None;

    let mut t0 = c_start;
    while t0 < c_end {
        let rem = c_end - t0;
        let t_rows = if rem <= buf_cap { rem } else { tile_base };
        let t1 = t0 + t_rows;

        for (k, ((&yi, &xbi), &ui)) in y[t0..t1]
            .iter()
            .zip(xb[t0..t1].iter())
            .zip(u_norm[t0..t1].iter())
            .enumerate()
        {
            let eta = (intercept + xbi).clamp(-35.0, 35.0);
            let prob = expit(eta);
            let var_p = (prob * (1.0 - prob)).max(1e-6);
            let w_val = ui * var_p;
            let g_val = ui * (prob - yi);
            w_tile[k] = w_val;
            sw_tile[k] = w_val.sqrt();
            g_tile[k] = g_val;
            w1 += w_val;
            g1 += g_val;
        }

        let is_rm = if let Some((src, rs)) = x.try_strided_row_major() {
            if fit_intercept {
                for local_i in 0..t_rows {
                    let s_row = &src[(t0 + local_i) * rs..(t0 + local_i) * rs + p];
                    let d_row = &mut tile_buf[local_i * p..(local_i + 1) * p];
                    let sw = sw_tile[local_i];
                    let gi = g_tile[local_i];
                    let wi = w_tile[local_i];
                    for (((dst, &xv), g_acc), w_acc) in d_row
                        .iter_mut()
                        .zip(s_row.iter())
                        .zip(local_xtg.iter_mut())
                        .zip(local_mw.iter_mut())
                    {
                        *dst = sw * xv;
                        *g_acc += gi * xv;
                        *w_acc += wi * xv;
                    }
                }
            } else {
                for local_i in 0..t_rows {
                    let s_row = &src[(t0 + local_i) * rs..(t0 + local_i) * rs + p];
                    let d_row = &mut tile_buf[local_i * p..(local_i + 1) * p];
                    let sw = sw_tile[local_i];
                    let gi = g_tile[local_i];
                    for ((dst, &xv), g_acc) in
                        d_row.iter_mut().zip(s_row.iter()).zip(local_xtg.iter_mut())
                    {
                        *dst = sw * xv;
                        *g_acc += gi * xv;
                    }
                }
            }
            true
        } else if let Some((src, cs)) = x.try_strided_col_major() {
            let sws = &sw_tile[..t_rows];
            let gs = &g_tile[..t_rows];
            let ws = &w_tile[..t_rows];
            for j in 0..p {
                let s_col = &src[j * cs + t0..j * cs + t1];
                let d_col = &mut tile_buf[j * t_rows..(j + 1) * t_rows];
                let mut g_acc = 0.0_f64;
                if fit_intercept {
                    let mut w_acc = 0.0_f64;
                    for ((((&xv, d_slot), &swv), &gv), &wv) in s_col
                        .iter()
                        .zip(d_col.iter_mut())
                        .zip(sws.iter())
                        .zip(gs.iter())
                        .zip(ws.iter())
                    {
                        *d_slot = swv * xv;
                        g_acc += gv * xv;
                        w_acc += wv * xv;
                    }
                    local_mw[j] += w_acc;
                } else {
                    for (((&xv, d_slot), &swv), &gv) in s_col
                        .iter()
                        .zip(d_col.iter_mut())
                        .zip(sws.iter())
                        .zip(gs.iter())
                    {
                        *d_slot = swv * xv;
                        g_acc += gv * xv;
                    }
                }
                local_xtg[j] += g_acc;
            }
            false
        } else {
            for j in 0..p {
                let d_col = &mut tile_buf[j * t_rows..(j + 1) * t_rows];
                let mut g_acc = 0.0_f64;
                let mut w_acc = 0.0_f64;
                for local_i in 0..t_rows {
                    let xv = x[(t0 + local_i, j)];
                    d_col[local_i] = sw_tile[local_i] * xv;
                    g_acc += g_tile[local_i] * xv;
                    if fit_intercept {
                        w_acc += w_tile[local_i] * xv;
                    }
                }
                local_xtg[j] += g_acc;
                if fit_intercept {
                    local_mw[j] += w_acc;
                }
            }
            false
        };

        let slice = &tile_buf[..t_rows * p];
        let tile_ref = if is_rm {
            mat_ref_row_major(slice, t_rows, p)?
        } else {
            mat_ref_col_major(slice, t_rows, p)?
        };
        match gram_xtx_with_par(tile_ref, par_gram) {
            Ok(g_part) => mat_axpy_in_place(1.0, g_part.as_ref(), local_gram.as_mut())?,
            Err(SoError::NumericalInstability(_)) => {
                let ws = prod_ws.get_or_insert_with(ProductWorkspace::default);
                let fg = fallback_gram.get_or_insert_with(|| Mat::<f64>::zeros(p, p));
                let x_sub = x.subrows(t0, t_rows).map_err(map_error)?;
                ws.weighted_into(fg, x_sub, &w_tile[..t_rows])?;
                mat_axpy_in_place(1.0, fg.as_ref(), local_gram.as_mut())?;
            }
            Err(err) => return Err(err),
        }
        t0 = t1;
    }

    Ok(WeightedLogitChunkOut {
        gram: local_gram,
        xtg: local_xtg,
        mw: local_mw,
        w1,
        g1,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "fused weighted L2 logit assembler writing into preallocated caller buffers"
)]
fn assemble_weighted_logit_system(
    x: MatRef<'_, f64>,
    y: &[f64],
    u_norm: &[f64],
    xb: &[f64],
    intercept: f64,
    fit_intercept: bool,
    xtwx: &mut Mat<f64>,
    xtg: &mut [f64],
    mw: &mut [f64],
) -> SoResult<(f64, f64)> {
    let n = x.nrows();
    let p = x.ncols();
    let n_chunks = weighted_logit_chunk_count(n, p);
    if n_chunks > 1 {
        let partials: Vec<SoResult<WeightedLogitChunkOut>> = (0..n_chunks)
            .into_par_iter()
            .map(|idx| {
                let c_start = idx * n / n_chunks;
                let c_end = (idx + 1) * n / n_chunks;
                assemble_weighted_logit_chunk(
                    x,
                    y,
                    u_norm,
                    xb,
                    intercept,
                    fit_intercept,
                    c_start,
                    c_end,
                    Par::Seq,
                )
            })
            .collect();
        xtwx.as_mut().fill(0.0);
        xtg.fill(0.0);
        if fit_intercept {
            mw.fill(0.0);
        }
        let mut w1 = 0.0_f64;
        let mut g1 = 0.0_f64;
        for part_res in partials {
            let part = part_res?;
            mat_axpy_in_place(1.0, part.gram.as_ref(), xtwx.as_mut())?;
            for (dst, &v) in xtg.iter_mut().zip(part.xtg.iter()) {
                *dst += v;
            }
            if fit_intercept {
                for (dst, &v) in mw.iter_mut().zip(part.mw.iter()) {
                    *dst += v;
                }
            }
            w1 += part.w1;
            g1 += part.g1;
        }
        Ok((w1, g1))
    } else {
        let par_gram = if p > 128 {
            get_global_parallelism()
        } else {
            Par::Seq
        };
        let part = assemble_weighted_logit_chunk(
            x,
            y,
            u_norm,
            xb,
            intercept,
            fit_intercept,
            0,
            n,
            par_gram,
        )?;
        xtwx.as_mut()
            .copy_from(part.gram.as_ref())
            .map_err(map_error)?;
        xtg.copy_from_slice(&part.xtg);
        if fit_intercept {
            mw.copy_from_slice(&part.mw);
        }
        Ok((part.w1, part.g1))
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "fused weighted GEMV + step-1 normalized log-likelihood + inf-norm pass"
)]
fn compute_weighted_dxb_and_trial_ll(
    x: MatRef<'_, f64>,
    y: &[f64],
    u_norm: &[f64],
    xb: &[f64],
    d_beta: &[f64],
    cand_b0_1: f64,
    d_xb: &mut [f64],
) -> SoResult<(f64, f64)> {
    let n = x.nrows();
    let p = x.ncols();
    let n_chunks = weighted_logit_chunk_count(n, p);

    let eval_chunk = |start: usize, d_chunk: &mut [f64]| -> SoResult<(f64, f64)> {
        let len = d_chunk.len();
        let end = start + len;
        let y_sub = &y[start..end];
        let u_sub = &u_norm[start..end];
        let xb_sub = &xb[start..end];
        let mut ll_local = 0.0_f64;
        let mut max_dxb = 0.0_f64;

        if let Some((src, rs)) = x.try_strided_row_major() {
            let (bq, brem) = d_beta.as_chunks::<4>();
            for (local_i, (((dst, &yi), &xbi), &ui)) in d_chunk
                .iter_mut()
                .zip(y_sub.iter())
                .zip(xb_sub.iter())
                .zip(u_sub.iter())
                .enumerate()
            {
                let row = &src[(start + local_i) * rs..(start + local_i) * rs + p];
                let (rq, rrem) = row.as_chunks::<4>();
                let mut s0 = 0.0_f64;
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;
                let mut s3 = 0.0_f64;
                for (rv, bv) in rq.iter().zip(bq.iter()) {
                    s0 += rv[0] * bv[0];
                    s1 += rv[1] * bv[1];
                    s2 += rv[2] * bv[2];
                    s3 += rv[3] * bv[3];
                }
                for (&rv, &bv) in rrem.iter().zip(brem.iter()) {
                    s0 += rv * bv;
                }
                let dxbi = (s0 + s1) + (s2 + s3);
                *dst = dxbi;
                let ad = dxbi.abs();
                if ad > max_dxb {
                    max_dxb = ad;
                }
                let eta = (cand_b0_1 + xbi + dxbi).clamp(-35.0, 35.0);
                ll_local += ui * (yi * eta - softplus(eta));
            }
        } else if let Some((src, cs)) = x.try_strided_col_major() {
            d_chunk.fill(0.0);
            for (j, &dbj) in d_beta.iter().enumerate() {
                if dbj == 0.0 {
                    continue;
                }
                let s_col = &src[j * cs + start..j * cs + end];
                for (dst, &xv) in d_chunk.iter_mut().zip(s_col.iter()) {
                    *dst += dbj * xv;
                }
            }
            for (((&dxbi, &yi), &xbi), &ui) in d_chunk
                .iter()
                .zip(y_sub.iter())
                .zip(xb_sub.iter())
                .zip(u_sub.iter())
            {
                let ad = dxbi.abs();
                if ad > max_dxb {
                    max_dxb = ad;
                }
                let eta = (cand_b0_1 + xbi + dxbi).clamp(-35.0, 35.0);
                ll_local += ui * (yi * eta - softplus(eta));
            }
        } else {
            let x_sub = x.subrows(start, len).map_err(map_error)?;
            mat_vec_mul_into(x_sub, d_beta, d_chunk)?;
            for (((&dxbi, &yi), &xbi), &ui) in d_chunk
                .iter()
                .zip(y_sub.iter())
                .zip(xb_sub.iter())
                .zip(u_sub.iter())
            {
                let ad = dxbi.abs();
                if ad > max_dxb {
                    max_dxb = ad;
                }
                let eta = (cand_b0_1 + xbi + dxbi).clamp(-35.0, 35.0);
                ll_local += ui * (yi * eta - softplus(eta));
            }
        }

        Ok((ll_local, max_dxb))
    };

    if n_chunks > 1 {
        let chunk_len = n.div_ceil(n_chunks);
        let partials: Vec<SoResult<(f64, f64)>> = d_xb
            .par_chunks_mut(chunk_len)
            .enumerate()
            .map(|(c, d_chunk)| eval_chunk(c * chunk_len, d_chunk))
            .collect();
        let mut ll_total = 0.0_f64;
        let mut max_dxb = 0.0_f64;
        for part_res in partials {
            let (ll_c, mx_c) = part_res?;
            ll_total += ll_c;
            if mx_c > max_dxb {
                max_dxb = mx_c;
            }
        }
        Ok((ll_total, max_dxb))
    } else {
        eval_chunk(0, d_xb)
    }
}

/// Solve symmetric positive-(semi)definite `h_mat * d_beta = rhs` via unit-diagonal
/// equilibrated Cholesky with scale-invariant Levenberg-Marquardt damping fallback.
fn solve_equilibrated_spd_lm_into(
    h_mat: MatRef<'_, f64>,
    rhs: &[f64],
    h_eq: &mut Mat<f64>,
    inv_d: &mut [f64],
    sol: &mut [f64],
    d_beta: &mut [f64],
) -> SoResult<()> {
    let p = rhs.len();
    let mut any_pos = false;
    for (j, slot) in inv_d.iter_mut().enumerate() {
        let diag = h_mat[(j, j)];
        if diag.is_finite() && diag > 0.0 {
            let s = 1.0 / diag.sqrt();
            *slot = if s.is_finite() { s } else { 0.0 };
            any_pos = true;
        } else {
            *slot = 0.0;
        }
    }
    if !any_pos {
        d_beta.fill(0.0);
        return Ok(());
    }

    for (j, &idj) in inv_d.iter().enumerate() {
        h_eq[(j, j)] = 1.0;
        for (i, &idi) in inv_d.iter().enumerate().take(j) {
            let val = if idi > 0.0 && idj > 0.0 {
                (h_mat[(i, j)].midpoint(h_mat[(j, i)]) * idi) * idj
            } else {
                0.0
            };
            let v = if val.is_finite() { val } else { 0.0 };
            h_eq[(i, j)] = v;
            h_eq[(j, i)] = v;
        }
    }

    let jitters = [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0];
    let mut factored: Option<CholeskySolver> = None;
    for &jitter in &jitters {
        if jitter > 0.0 {
            for j in 0..p {
                h_eq[(j, j)] = 1.0 + jitter;
            }
        }
        let res = if p <= 128 {
            CholeskySolver::factor_with_par(h_eq.as_ref(), Par::Seq)
        } else {
            CholeskySolver::factor(h_eq.as_ref())
        };
        if let Ok(chol) = res {
            factored = Some(chol);
            break;
        }
    }

    let Some(chol) = factored else {
        return Err(SoError::SingularMatrix(
            "PenalizedLogitLearner: L2 Newton Hessian remained indefinite after LM damping"
                .to_owned(),
        ));
    };

    for ((dst, &rj), &idj) in sol.iter_mut().zip(rhs.iter()).zip(inv_d.iter()) {
        *dst = rj * idj;
    }
    let l = chol.lower_factor();
    solve_lower_in_place(l, sol)?;
    solve_lower_transpose_in_place(l, sol)?;
    for ((dst, &sj), &idj) in d_beta.iter_mut().zip(sol.iter()).zip(inv_d.iter()) {
        *dst = sj * idj;
    }
    Ok(())
}

/// Exact $p \times p$ Schur-complement damped Newton-Cholesky solver for weighted pure-L2
/// (`alpha == 0.0`) penalized logistic regression with zero per-iteration matrix copies and
/// per-column power-of-two equilibration.
fn fit_weighted_penalized_logit_l2(
    x: MatRef<'_, f64>,
    y: &[f64],
    u_norm: &[f64],
    w_obs_sum: f64,
    cfg: &PenalizedLogitConfig,
) -> SoResult<PenalizedLogitFit> {
    let n = x.nrows();
    let p = x.ncols();
    let prep = prepare_logit_x(x, cfg.fit_intercept, cfg.lambda)?;
    let x_ref = prep.as_ref();

    let sqrt_lam_raw = cfg.lambda.sqrt();
    let mut lam_vec = vec![cfg.lambda; p];
    let mut sqrt_lam_vec = vec![sqrt_lam_raw; p];
    let mut col_clamped = vec![false; p];
    if prep.needs_scale {
        for j in 0..p {
            let e = prep.col_exp[j];
            if e != 0 {
                let s_l = scale_by_pow2_exp(sqrt_lam_raw, -e);
                let l_j = scale_by_pow2_exp(cfg.lambda, -2 * e);
                sqrt_lam_vec[j] = s_l;
                lam_vec[j] = l_j;
                if cfg.lambda > 0.0 && (!s_l.is_finite() || !l_j.is_finite()) {
                    col_clamped[j] = true;
                }
            }
        }
    } else if cfg.lambda > 0.0 && (!cfg.lambda.is_finite() || !sqrt_lam_raw.is_finite()) {
        col_clamped.fill(true);
    }
    let all_clamped = col_clamped.iter().all(|&c| c);

    let y_bar = dot(y, u_norm)?.clamp(1e-4, 1.0 - 1e-4);
    let mut intercept = if cfg.fit_intercept {
        (y_bar / (1.0 - y_bar)).ln()
    } else {
        0.0
    };
    let mut beta = vec![0.0_f64; p];
    let mut xb = vec![0.0_f64; n];
    let mut d_xb = vec![0.0_f64; n];
    let mut mw = vec![0.0_f64; p];
    let mut xtg = vec![0.0_f64; p];
    let mut rhs = vec![0.0_f64; p];
    let mut inv_d = vec![0.0_f64; p];
    let mut sol = vec![0.0_f64; p];
    let mut d_beta = vec![0.0_f64; p];
    let mut xtwx = Mat::<f64>::zeros(p, p);
    let mut h_eq = Mat::<f64>::zeros(p, p);

    let eta0 = intercept.clamp(-35.0, 35.0);
    let sp0 = softplus(eta0);
    let mut cur_norm_ll = 0.0_f64;
    for (&yi, &ui) in y.iter().zip(u_norm.iter()) {
        cur_norm_ll += ui * (yi * eta0 - sp0);
    }
    let mut cur_obj = -cur_norm_ll;

    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..cfg.max_iter {
        iterations = iter + 1;
        let (w1, g1) = if all_clamped {
            let mut w_acc = 0.0_f64;
            let mut g_acc = 0.0_f64;
            for ((&yi, &xbi), &ui) in y.iter().zip(xb.iter()).zip(u_norm.iter()) {
                let eta = (intercept + xbi).clamp(-35.0, 35.0);
                let prob = expit(eta);
                let var_p = (prob * (1.0 - prob)).max(1e-6);
                w_acc += ui * var_p;
                g_acc += ui * (prob - yi);
            }
            (w_acc, g_acc)
        } else {
            assemble_weighted_logit_system(
                x_ref,
                y,
                u_norm,
                &xb,
                intercept,
                cfg.fit_intercept,
                &mut xtwx,
                &mut xtg,
                &mut mw,
            )?
        };
        if !w1.is_finite() || w1 <= 0.0 {
            break;
        }

        let d0 = if all_clamped {
            d_beta.fill(0.0);
            if cfg.fit_intercept { -g1 / w1 } else { 0.0 }
        } else {
            if cfg.fit_intercept {
                scal(1.0 / w1, &mut mw);
                for (j, &mwj) in mw.iter().enumerate() {
                    if col_clamped[j] {
                        for i in 0..p {
                            xtwx[(i, j)] = 0.0;
                            xtwx[(j, i)] = 0.0;
                        }
                        xtwx[(j, j)] = 1.0;
                        rhs[j] = 0.0;
                        continue;
                    }
                    let w1_mwj = w1 * mwj;
                    for (i, &mwi) in mw.iter().enumerate().take(j + 1) {
                        if col_clamped[i] {
                            xtwx[(i, j)] = 0.0;
                            xtwx[(j, i)] = 0.0;
                        } else {
                            let val = xtwx[(i, j)] - mwi * w1_mwj;
                            xtwx[(i, j)] = val;
                            xtwx[(j, i)] = val;
                        }
                    }
                    xtwx[(j, j)] = xtwx[(j, j)].max(0.0) + lam_vec[j];
                    let pen_grad = (sqrt_lam_vec[j] * beta[j]) * sqrt_lam_vec[j];
                    rhs[j] = -(xtg[j] - g1 * mwj + pen_grad);
                }
            } else {
                for j in 0..p {
                    if col_clamped[j] {
                        for i in 0..p {
                            xtwx[(i, j)] = 0.0;
                            xtwx[(j, i)] = 0.0;
                        }
                        xtwx[(j, j)] = 1.0;
                        rhs[j] = 0.0;
                    } else {
                        xtwx[(j, j)] = xtwx[(j, j)].max(0.0) + lam_vec[j];
                        let pen_grad = (sqrt_lam_vec[j] * beta[j]) * sqrt_lam_vec[j];
                        rhs[j] = -(xtg[j] + pen_grad);
                    }
                }
            }

            solve_equilibrated_spd_lm_into(
                xtwx.as_ref(),
                &rhs,
                &mut h_eq,
                &mut inv_d,
                &mut sol,
                &mut d_beta,
            )?;
            for (db, &clamped) in d_beta.iter_mut().zip(col_clamped.iter()) {
                if clamped {
                    *db = 0.0;
                }
            }

            if cfg.fit_intercept {
                -g1 / w1 - dot(&mw, &d_beta)?
            } else {
                0.0
            }
        };

        let cand_b0_1 = if cfg.fit_intercept {
            intercept + d0
        } else {
            0.0
        };
        let (ll_1, d_xb_inf) = if all_clamped {
            d_xb.fill(0.0);
            let mut ll_acc = 0.0_f64;
            for ((&yi, &xbi), &ui) in y.iter().zip(xb.iter()).zip(u_norm.iter()) {
                let eta = (cand_b0_1 + xbi).clamp(-35.0, 35.0);
                ll_acc += ui * (yi * eta - softplus(eta));
            }
            (ll_acc, 0.0)
        } else {
            compute_weighted_dxb_and_trial_ll(x_ref, y, u_norm, &xb, &d_beta, cand_b0_1, &mut d_xb)?
        };

        let eval_pen = |step: f64| -> f64 {
            if all_clamped {
                return 0.0;
            }
            let mut pen = 0.0_f64;
            for (((&bj, &dbj), &s_lj), &clamped) in beta
                .iter()
                .zip(d_beta.iter())
                .zip(sqrt_lam_vec.iter())
                .zip(col_clamped.iter())
            {
                if !clamped {
                    let t = s_lj * (bj + step * dbj);
                    pen += 0.5 * t * t;
                }
            }
            pen
        };

        let cand_obj_1 = -ll_1 + eval_pen(1.0);
        let mut accepted =
            if cand_obj_1.is_finite() && cand_obj_1 <= cur_obj + 1e-12 * cur_obj.abs().max(1.0) {
                Some((1.0_f64, cand_b0_1, cand_obj_1, ll_1))
            } else {
                None
            };

        if accepted.is_none() {
            let mut step = 0.5_f64;
            for _ in 1..25 {
                let cand_b0 = if cfg.fit_intercept {
                    intercept + step * d0
                } else {
                    0.0
                };
                let mut cand_norm_ll = 0.0_f64;
                for (((&yi, &xbi), &dxbi), &ui) in
                    y.iter().zip(xb.iter()).zip(d_xb.iter()).zip(u_norm.iter())
                {
                    let eta = (cand_b0 + xbi + step * dxbi).clamp(-35.0, 35.0);
                    cand_norm_ll += ui * (yi * eta - softplus(eta));
                }
                let cand_obj = -cand_norm_ll + eval_pen(step);
                if cand_obj.is_finite() && cand_obj <= cur_obj + 1e-12 * cur_obj.abs().max(1.0) {
                    accepted = Some((step, cand_b0, cand_obj, cand_norm_ll));
                    break;
                }
                step *= 0.5;
            }
        }

        let Some((acc_step, next_b0, next_obj, next_norm_ll)) = accepted else {
            let full_delta = d0
                .abs()
                .max(d_beta.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())));
            let xb_inf = inf_norm(&xb);
            if weighted_logit_step_converged(
                d0.abs(),
                full_delta,
                &beta,
                intercept,
                d_xb_inf,
                xb_inf,
                cfg.tol,
            ) {
                converged = true;
            }
            break;
        };

        let max_delta = (acc_step * d0).abs().max(
            d_beta
                .iter()
                .fold(0.0_f64, |acc, &dbj| acc.max((acc_step * dbj).abs())),
        );
        axpy(acc_step, &d_beta, &mut beta)?;
        let mut xb_inf = 0.0_f64;
        for (xbi, &dxbi) in xb.iter_mut().zip(d_xb.iter()) {
            let v = *xbi + acc_step * dxbi;
            *xbi = v;
            let av = v.abs();
            if av > xb_inf {
                xb_inf = av;
            }
        }
        intercept = next_b0;
        cur_obj = next_obj;
        cur_norm_ll = next_norm_ll;

        if weighted_logit_step_converged(
            (acc_step * d0).abs(),
            max_delta,
            &beta,
            next_b0,
            acc_step * d_xb_inf,
            xb_inf,
            cfg.tol,
        ) {
            converged = true;
            break;
        }
    }

    if prep.needs_scale {
        for (j, (bj, &e)) in beta.iter_mut().zip(prep.col_exp.iter()).enumerate() {
            if e != 0 {
                let v = scale_by_pow2_exp(*bj, -e);
                if !v.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "PenalizedLogitLearner: unscaled coefficient[{j}] overflowed finite f64"
                    )));
                }
                *bj = v;
            }
        }
    }
    if prep.centered {
        if let Some(b0) =
            ridge_compensated_intercept(intercept, 0.0, &prep.x_mean_hi, &prep.x_mean_lo, &beta)
        {
            intercept = b0;
        } else {
            intercept -= dot(&prep.x_mean_hi, &beta)?;
        }
        if !intercept.is_finite() {
            return Err(SoError::NumericalInstability(
                "PenalizedLogitLearner: unscaled intercept overflowed finite f64".to_owned(),
            ));
        }
    }

    Ok(PenalizedLogitFit {
        intercept,
        coefficients: beta,
        lambda: cfg.lambda,
        alpha: cfg.alpha,
        objective: cur_obj,
        log_likelihood: cur_norm_ll * w_obs_sum,
        iterations,
        converged,
    })
}

/// Fit weighted L1/L2 penalized logistic regression using Schur-complement Newton-Cholesky
/// for pure L2 (`alpha == 0.0`) and column-major cached proximal-Newton IRLS + CD for `alpha > 0.0`.
fn fit_weighted_penalized_logit(
    x: MatRef<'_, f64>,
    y: &[f64],
    obs_w: &[f64],
    cfg: &PenalizedLogitConfig,
) -> SoResult<PenalizedLogitFit> {
    let (u_norm, w_obs_sum) = normalize_obs_weights(obs_w)?;
    if cfg.alpha == 0.0 {
        return fit_weighted_penalized_logit_l2(x, y, &u_norm, w_obs_sum, cfg);
    }

    let n = x.nrows();
    let p = x.ncols();

    // Materialize column-major layout once outside the outer IRLS loop so inner CD
    // never re-transposes C-order inputs on every outer Newton step.
    let x_col_owned = if x.try_strided_col_major().is_some() {
        None
    } else {
        let mut out = Mat::<f64>::zeros(n, p);
        if let Some((src, rs)) = x.try_strided_row_major()
            && let Some(dst) = out.try_as_col_major_slice_mut()
        {
            const TILE: usize = 32;
            for i0 in (0..n).step_by(TILE) {
                let i1 = (i0 + TILE).min(n);
                for j0 in (0..p).step_by(TILE) {
                    let j1 = (j0 + TILE).min(p);
                    for i in i0..i1 {
                        let r_off = i * rs;
                        for j in j0..j1 {
                            dst[j * n + i] = src[r_off + j];
                        }
                    }
                }
            }
        } else {
            for j in 0..p {
                for i in 0..n {
                    out[(i, j)] = x[(i, j)];
                }
            }
        }
        Some(out)
    };
    let x_ref = match &x_col_owned {
        Some(m) => m.as_ref(),
        None => x,
    };

    let y_bar = dot(y, &u_norm)?.clamp(1e-4, 1.0 - 1e-4);
    let mut intercept = if cfg.fit_intercept {
        (y_bar / (1.0 - y_bar)).ln()
    } else {
        0.0
    };
    let mut beta = vec![0.0_f64; p];
    let mut xb = vec![0.0_f64; n];
    let mut d_xb = vec![0.0_f64; n];
    let mut irls_w = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];
    let mut d_beta = vec![0.0_f64; p];

    let mut cur_norm_ll = 0.0_f64;
    for (&yi, &ui) in y.iter().zip(u_norm.iter()) {
        let eta = intercept.clamp(-35.0, 35.0);
        cur_norm_ll += ui * (yi * eta - softplus(eta));
    }
    let mut cur_obj = -cur_norm_ll;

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
        let mut w_sum = 0.0_f64;
        for ((((wi, zi), &yi), &xbi), &ui) in irls_w
            .iter_mut()
            .zip(z.iter_mut())
            .zip(y.iter())
            .zip(xb.iter())
            .zip(u_norm.iter())
        {
            let eta = (intercept + xbi).clamp(-30.0, 30.0);
            let prob = expit(eta);
            let var_p = (prob * (1.0 - prob)).max(1e-6);
            let w_val = ui * var_p;
            w_sum += w_val;
            *wi = w_val;
            *zi = eta + (yi - prob) / var_p;
        }
        if !w_sum.is_finite() || w_sum <= 0.0 {
            break;
        }
        let eff_lambda = cfg.lambda / w_sum;
        let cd_res = solve_elastic_net_cd(x_ref, &z, Some(&irls_w), eff_lambda, &cd_cfg)?;

        let d0 = cd_res.intercept - intercept;
        for ((db, &cn), &co) in d_beta.iter_mut().zip(cd_res.coef.iter()).zip(beta.iter()) {
            *db = cn - co;
        }
        mat_vec_mul_into(x_ref, &d_beta, &mut d_xb)?;

        let mut step = 1.0_f64;
        let mut accepted = None;
        for _ in 0..25 {
            let cand_b0 = if cfg.fit_intercept {
                intercept + step * d0
            } else {
                0.0
            };
            let mut cand_norm_ll = 0.0_f64;
            for (((&yi, &xbi), &dxbi), &ui) in
                y.iter().zip(xb.iter()).zip(d_xb.iter()).zip(u_norm.iter())
            {
                let eta = (cand_b0 + xbi + step * dxbi).clamp(-35.0, 35.0);
                cand_norm_ll += ui * (yi * eta - softplus(eta));
            }
            let mut pen = 0.0_f64;
            for (&bj, &dbj) in beta.iter().zip(d_beta.iter()) {
                let c = bj + step * dbj;
                pen += cfg.lambda * (cfg.alpha * c.abs() + 0.5 * (1.0 - cfg.alpha) * c * c);
            }
            let cand_obj = -cand_norm_ll + pen;
            if cand_obj.is_finite() && cand_obj <= cur_obj + 1e-12 * cur_obj.abs().max(1.0) {
                accepted = Some((step, cand_b0, cand_obj, cand_norm_ll));
                break;
            }
            step *= 0.5;
        }
        let Some((acc_step, next_b0, next_obj, next_norm_ll)) = accepted else {
            break;
        };
        let max_delta = (acc_step * d0).abs().max(
            d_beta
                .iter()
                .fold(0.0_f64, |acc, &dbj| acc.max((acc_step * dbj).abs())),
        );
        let d_xb_inf = inf_norm(&d_xb);
        axpy(acc_step, &d_beta, &mut beta)?;
        axpy(acc_step, &d_xb, &mut xb)?;
        let xb_inf = inf_norm(&xb);
        intercept = next_b0;
        cur_obj = next_obj;
        cur_norm_ll = next_norm_ll;

        if weighted_logit_step_converged(
            (acc_step * d0).abs(),
            max_delta,
            &beta,
            next_b0,
            acc_step * d_xb_inf,
            xb_inf,
            cfg.tol,
        ) {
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
        log_likelihood: cur_norm_ll * w_obs_sum,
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
        validate_probability("PenalizedLogitLearner::alpha", self.alpha)?;
        validate_positive("PenalizedLogitLearner::tol", self.tol)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "PenalizedLogitLearner::max_iter must be at least 1".to_owned(),
            ));
        }

        if let Some(lam) = self.lambda {
            validate_non_negative("PenalizedLogitLearner::lambda", lam)?;
            if weights.is_none() {
                let n = x.nrows();
                let p = x.ncols();
                if n == 0 {
                    return Err(SoError::InsufficientObservations {
                        context: "PenalizedLogitLearner".to_owned(),
                        required: 1,
                        actual: 0,
                    });
                }
                if p == 0 {
                    return Err(SoError::InvalidInput(
                        "PenalizedLogitLearner: feature matrix `x` must have at least 1 column"
                            .to_owned(),
                    ));
                }
                if y.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "PenalizedLogitLearner target `y`".to_owned(),
                        expected: n,
                        actual: y.len(),
                    });
                }
                // `PenalizedLogitModel::fit` validates finiteness of `x` and `y` and `y in [0, 1]` once.
                let fit = self.fit_single(x, y, None, lam)?;
                return Ok(FittedPenalizedLogit { fit });
            }
            let (_n, _p) = validate_xyw("PenalizedLogitLearner", x, y, weights)?;
            validate_binary_targets("PenalizedLogitLearner", y)?;
            let fit = self.fit_single(x, y, weights, lam)?;
            return Ok(FittedPenalizedLogit { fit });
        }

        let (n, _p) = validate_xyw("PenalizedLogitLearner", x, y, weights)?;
        validate_binary_targets("PenalizedLogitLearner", y)?;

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

        let losses: Vec<f64> = if n_folds >= 4 || grid.len() <= 1 {
            // Build each fold's `(x_tr, x_val)` once and evaluate all lambdas on it,
            // then sum across folds in deterministic `0..n_folds` order (`1T == 4T`).
            let per_fold: Vec<SoResult<Vec<(f64, f64)>>> = folds
                .par_iter()
                .map(|val_rows| {
                    let mut is_val = vec![false; n];
                    for &idx in val_rows {
                        is_val[idx] = true;
                    }
                    let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
                    let x_tr = subset_mat_tiled(x, &train_rows);
                    let y_tr = subset_slice(y, &train_rows);
                    let w_tr = weights.map(|w| subset_slice(w, &train_rows));
                    let x_val = subset_mat_tiled(x, val_rows);
                    let mut fold_out = Vec::with_capacity(grid.len());
                    for &lam in &grid {
                        let fit_f = self.fit_single(x_tr.as_ref(), &y_tr, w_tr.as_deref(), lam)?;
                        let probs = fit_f.predict_proba(x_val.as_ref())?;
                        let mut fold_loss = 0.0_f64;
                        let mut fold_w = 0.0_f64;
                        for (local_i, &row) in val_rows.iter().enumerate() {
                            let p_hat = clip_prob(probs[local_i]);
                            let wi = weights.map_or(1.0, |w| w[row]);
                            let yi = y[row];
                            fold_loss -= wi * (yi * p_hat.ln() + (1.0 - yi) * (1.0 - p_hat).ln());
                            fold_w += wi;
                        }
                        fold_out.push((fold_loss, fold_w));
                    }
                    Ok(fold_out)
                })
                .collect();

            let mut tot_loss = vec![0.0_f64; grid.len()];
            let mut tot_w = vec![0.0_f64; grid.len()];
            for res in per_fold {
                let fold_vals = res?;
                for (l_idx, &(fl, fw)) in fold_vals.iter().enumerate() {
                    tot_loss[l_idx] += fl;
                    tot_w[l_idx] += fw;
                }
            }
            tot_loss
                .into_iter()
                .zip(tot_w)
                .map(|(tl, tw)| if tw > 0.0 { tl / tw } else { f64::INFINITY })
                .collect()
        } else {
            // Few folds (< 4) and multiple lambdas: precompute the 2-3 fold splits once
            // and parallelize across the lambda grid.
            struct LogitFoldSplit<'a> {
                val_rows: &'a [usize],
                x_tr: Mat<f64>,
                y_tr: Vec<f64>,
                w_tr: Option<Vec<f64>>,
                x_val: Mat<f64>,
            }
            let fold_splits: Vec<LogitFoldSplit<'_>> = folds
                .iter()
                .map(|val_rows| {
                    let mut is_val = vec![false; n];
                    for &idx in val_rows {
                        is_val[idx] = true;
                    }
                    let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
                    LogitFoldSplit {
                        val_rows,
                        x_tr: subset_mat_tiled(x, &train_rows),
                        y_tr: subset_slice(y, &train_rows),
                        w_tr: weights.map(|w| subset_slice(w, &train_rows)),
                        x_val: subset_mat_tiled(x, val_rows),
                    }
                })
                .collect();

            let res_vec: Vec<SoResult<f64>> = grid
                .par_iter()
                .map(|&lam| {
                    let mut total_loss = 0.0_f64;
                    let mut total_w = 0.0_f64;
                    for split in &fold_splits {
                        let fit_f = self.fit_single(
                            split.x_tr.as_ref(),
                            &split.y_tr,
                            split.w_tr.as_deref(),
                            lam,
                        )?;
                        let probs = fit_f.predict_proba(split.x_val.as_ref())?;
                        for (local_i, &row) in split.val_rows.iter().enumerate() {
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
            let mut out = Vec::with_capacity(res_vec.len());
            for r in res_vec {
                out.push(r?);
            }
            out
        };

        let mut best_lam = grid[0];
        let mut best_loss = f64::INFINITY;
        for (&lam, loss) in grid.iter().zip(losses) {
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

    /// Independent textbook weighted L2 logistic gradient oracle (zero shared fast-path helpers).
    fn direct_weighted_l2_logit_kkt_grad(
        x: MatRef<'_, f64>,
        y: &[f64],
        obs_w: &[f64],
        b0: f64,
        beta: &[f64],
        lambda: f64,
        fit_intercept: bool,
    ) -> (f64, Vec<f64>) {
        let n = x.nrows();
        let p = x.ncols();
        let u_sum: f64 = obs_w.iter().sum();
        let mut g0 = 0.0_f64;
        let mut g_beta = vec![0.0_f64; p];
        for i in 0..n {
            let mut eta = b0;
            for (j, &bj) in beta.iter().enumerate() {
                eta += x[(i, j)] * bj;
            }
            let prob = expit(eta.clamp(-35.0, 35.0));
            let diff = obs_w[i] * (prob - y[i]) / u_sum;
            g0 += diff;
            for (j, slot) in g_beta.iter_mut().enumerate() {
                *slot += diff * x[(i, j)];
            }
        }
        for (slot, &bj) in g_beta.iter_mut().zip(beta.iter()) {
            *slot += lambda * bj;
        }
        if !fit_intercept {
            g0 = 0.0;
        }
        (g0, g_beta)
    }

    #[test]
    fn penalized_logit_weighted_l2_matches_independent_kkt_cd_limit_and_layouts() -> SoResult<()> {
        let mut rng = SoRng::seed(202620);
        let n = 360usize;
        let p = 8usize;
        let x_col = Mat::from_fn(n, p, |_, _| rng.standard_normal());
        let x_row_buf = mat_to_row_major(x_col.as_ref());
        let x_row = mat_ref_row_major(&x_row_buf, n, p)?;
        let beta_true = [0.9, -0.7, 0.5, 0.0, -0.4, 0.3, 0.0, 0.25];
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let mut eta = -0.3;
                for (j, &bj) in beta_true.iter().enumerate() {
                    eta += x_col[(i, j)] * bj;
                }
                if rng.next_f64() < expit(eta) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let obs_w: Vec<f64> = (0..n).map(|_| 0.2 + 3.0 * rng.next_f64()).collect();
        let uniform_w = vec![2.5_f64; n];

        for &fit_intercept in &[true, false] {
            for &lam in &[1e-3_f64, 0.05, 0.5] {
                let learner_l2 = PenalizedLogitLearner {
                    lambda: Some(lam),
                    alpha: 0.0,
                    fit_intercept,
                    max_iter: 200,
                    tol: 1e-10,
                    ..PenalizedLogitLearner::default()
                };
                let fit_col = learner_l2.fit_model(x_col.as_ref(), &y, Some(&obs_w), 1)?;
                let fit_row = learner_l2.fit_model(x_row, &y, Some(&obs_w), 1)?;
                assert!(fit_col.fit.converged);
                assert!(fit_row.fit.converged);

                // 1. Exact textbook KKT stationarity check (independent of Newton solver).
                let (g0, g_beta) = direct_weighted_l2_logit_kkt_grad(
                    x_col.as_ref(),
                    &y,
                    &obs_w,
                    fit_col.fit.intercept,
                    &fit_col.fit.coefficients,
                    lam,
                    fit_intercept,
                );
                assert!(g0.abs() <= 1e-8, "g0={g0:.3e}");
                for (j, &gj) in g_beta.iter().enumerate() {
                    assert!(gj.abs() <= 1e-8, "g_beta[{j}]={gj:.3e}");
                }
                if !fit_intercept {
                    assert_eq!(fit_col.fit.intercept, 0.0);
                }

                // 2. C-order == F-order parity.
                assert_close(
                    fit_col.fit.intercept,
                    fit_row.fit.intercept,
                    1e-12,
                    "l2 layout b0",
                );
                for (j, (&a, &b)) in fit_col
                    .fit
                    .coefficients
                    .iter()
                    .zip(fit_row.fit.coefficients.iter())
                    .enumerate()
                {
                    assert_close(a, b, 1e-12, &format!("l2 layout coef[{j}]"));
                }

                // 3. Parity against independent CD limit (alpha = 1e-15 bypasses L2 fast path).
                let learner_cd = PenalizedLogitLearner {
                    lambda: Some(lam),
                    alpha: 1e-15,
                    fit_intercept,
                    max_iter: 200,
                    tol: 1e-10,
                    ..PenalizedLogitLearner::default()
                };
                let fit_cd = learner_cd.fit_model(x_col.as_ref(), &y, Some(&obs_w), 1)?;
                assert!(fit_cd.fit.converged);
                assert_close(
                    fit_col.fit.intercept,
                    fit_cd.fit.intercept,
                    1e-7,
                    "l2 vs cd b0",
                );
                for (j, (&a, &b)) in fit_col
                    .fit
                    .coefficients
                    .iter()
                    .zip(fit_cd.fit.coefficients.iter())
                    .enumerate()
                {
                    assert_close(a, b, 1e-7, &format!("l2 vs cd coef[{j}]"));
                }

                // 4. Uniform-weight parity vs unweighted `PenalizedLogitModel::fit`.
                let fit_unw = learner_l2.fit_model(x_col.as_ref(), &y, None, 1)?;
                let fit_uni = learner_l2.fit_model(x_col.as_ref(), &y, Some(&uniform_w), 1)?;
                assert_close(
                    fit_uni.fit.intercept,
                    fit_unw.fit.intercept,
                    1e-9,
                    "uniform vs unweighted b0",
                );
                for (j, (&a, &b)) in fit_uni
                    .fit
                    .coefficients
                    .iter()
                    .zip(fit_unw.fit.coefficients.iter())
                    .enumerate()
                {
                    assert_close(a, b, 1e-9, &format!("uniform vs unweighted coef[{j}]"));
                }
            }
        }

        // 5. Weighted ElasticNet (`alpha = 0.5`): C-order == F-order and CV parity.
        let enet_logit = PenalizedLogitLearner {
            lambda: Some(0.02),
            alpha: 0.5,
            fit_intercept: true,
            max_iter: 200,
            tol: 1e-9,
            ..PenalizedLogitLearner::default()
        };
        let en_col = enet_logit.fit_model(x_col.as_ref(), &y, Some(&obs_w), 7)?;
        let en_row = enet_logit.fit_model(x_row, &y, Some(&obs_w), 7)?;
        assert!(en_col.fit.converged);
        assert_close(
            en_col.fit.intercept,
            en_row.fit.intercept,
            1e-11,
            "enet layout b0",
        );
        for (j, (&a, &b)) in en_col
            .fit
            .coefficients
            .iter()
            .zip(en_row.fit.coefficients.iter())
            .enumerate()
        {
            assert_close(a, b, 1e-11, &format!("enet layout coef[{j}]"));
        }

        // 6. CV mode across both `n_folds >= 4` and `n_folds = 3` branches: C-order == F-order.
        for &nf in &[3usize, 5] {
            let cv_learner = PenalizedLogitLearner {
                lambda: None,
                lambdas: Some(vec![1e-3, 1e-2, 0.1]),
                alpha: 0.0,
                n_folds: nf,
                fit_intercept: true,
                max_iter: 200,
                tol: 1e-8,
            };
            let cv_col = cv_learner.fit_model(x_col.as_ref(), &y, Some(&obs_w), 99)?;
            let cv_row = cv_learner.fit_model(x_row, &y, Some(&obs_w), 99)?;
            assert_eq!(cv_col.fit.lambda, cv_row.fit.lambda);
            assert_close(
                cv_col.fit.intercept,
                cv_row.fit.intercept,
                1e-10,
                "cv layout b0",
            );
        }
        Ok(())
    }

    #[test]
    fn penalized_logit_weighted_adversarial_shift_scales_collinear_and_errors() -> SoResult<()> {
        let mut rng = SoRng::seed(202621);
        let n = 180usize;
        let p = 4usize;
        let x_base = Mat::from_fn(n, p, |_, _| rng.standard_normal());
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let eta = 0.4 + 0.8 * x_base[(i, 0)] - 0.6 * x_base[(i, 1)] + 0.3 * x_base[(i, 2)];
                if rng.next_f64() < expit(eta) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let obs_w: Vec<f64> = (0..n).map(|_| 0.5 + 1.5 * rng.next_f64()).collect();

        let learner = PenalizedLogitLearner {
            lambda: Some(0.05),
            alpha: 0.0,
            fit_intercept: true,
            max_iter: 200,
            tol: 1e-10,
            ..PenalizedLogitLearner::default()
        };
        let base_fit = learner.fit_model(x_base.as_ref(), &y, Some(&obs_w), 1)?;
        let base_probs = base_fit.predict_proba(x_base.as_ref())?;

        // 1. +1e7 covariate shift invariance.
        let shift = 1e7_f64;
        let x_sh = Mat::from_fn(n, p, |i, j| x_base[(i, j)] + shift * ((j + 1) as f64));
        let sh_fit = learner.fit_model(x_sh.as_ref(), &y, Some(&obs_w), 1)?;
        let sh_probs = sh_fit.predict_proba(x_sh.as_ref())?;
        assert!(sh_fit.fit.converged);
        for (j, (&a, &b)) in sh_fit
            .fit
            .coefficients
            .iter()
            .zip(base_fit.fit.coefficients.iter())
            .enumerate()
        {
            assert_close(a, b, 1e-8, &format!("+1e7 shift coef[{j}]"));
        }
        for (i, (&a, &b)) in sh_probs.iter().zip(base_probs.iter()).enumerate() {
            assert_close(a, b, 1e-8, &format!("+1e7 shift prob[{i}]"));
        }

        // 2. Extreme feature scales (1e-140 and 1e140) with scale-adjusted lambda = 0.05 * s^2:
        //    leaves exact predicted probabilities invariant and scales beta by 1 / s.
        for &scale in &[1e-140_f64, 1e140] {
            let x_sc = Mat::from_fn(n, p, |i, j| x_base[(i, j)] * scale);
            let lam_sc = (0.05 * scale) * scale;
            let l_sc = PenalizedLogitLearner {
                lambda: Some(lam_sc),
                alpha: 0.0,
                fit_intercept: true,
                max_iter: 200,
                tol: 1e-10,
                ..PenalizedLogitLearner::default()
            };
            let sc_fit = l_sc.fit_model(x_sc.as_ref(), &y, Some(&obs_w), 1)?;
            assert!(sc_fit.fit.converged, "scale={scale:e} must converge");
            assert_close(
                sc_fit.fit.intercept,
                base_fit.fit.intercept,
                1e-9,
                &format!("scale={scale:e} b0"),
            );
            for (j, (&got, &exp)) in sc_fit
                .fit
                .coefficients
                .iter()
                .zip(base_fit.fit.coefficients.iter())
                .enumerate()
            {
                assert_close(
                    got * scale,
                    exp,
                    1e-9,
                    &format!("scale={scale:e} coef[{j}]"),
                );
            }

            // Raw unscaled lambda at extreme feature scales must also converge cleanly with zero NaN.
            let raw_fit = learner.fit_model(x_sc.as_ref(), &y, Some(&obs_w), 1)?;
            assert!(raw_fit.fit.intercept.is_finite());
            assert!(raw_fit.fit.coefficients.iter().all(|v| v.is_finite()));
            let raw_probs = raw_fit.predict_proba(x_sc.as_ref())?;
            assert!(
                raw_probs
                    .iter()
                    .all(|&pr| pr.is_finite() && pr > 0.0 && pr < 1.0)
            );
        }

        // 3. Extreme weight scales (1e-140, 1e140) preserve exact fit invariance.
        for &w_scale in &[1e-140_f64, 1e140] {
            let w_ext: Vec<f64> = obs_w.iter().map(|&wi| wi * w_scale).collect();
            let w_fit = learner.fit_model(x_base.as_ref(), &y, Some(&w_ext), 1)?;
            assert!(w_fit.fit.converged);
            assert_close(
                w_fit.fit.intercept,
                base_fit.fit.intercept,
                1e-11,
                &format!("w_scale={w_scale:e} b0"),
            );
            for (j, (&a, &b)) in w_fit
                .fit
                .coefficients
                .iter()
                .zip(base_fit.fit.coefficients.iter())
                .enumerate()
            {
                assert_close(a, b, 1e-11, &format!("w_scale={w_scale:e} coef[{j}]"));
            }
        }

        // 4. Perfectly collinear columns (col2 = col0 + col1) with lambda > 0 and lambda = 0.
        let x_col = Mat::from_fn(n, 3, |i, j| match j {
            0 => x_base[(i, 0)],
            1 => x_base[(i, 1)],
            _ => x_base[(i, 0)] + x_base[(i, 1)],
        });
        for &lam in &[0.05_f64, 0.0] {
            let l_col = PenalizedLogitLearner {
                lambda: Some(lam),
                alpha: 0.0,
                fit_intercept: true,
                max_iter: 200,
                tol: 1e-9,
                ..PenalizedLogitLearner::default()
            };
            let fit_c = l_col.fit_model(x_col.as_ref(), &y, Some(&obs_w), 1)?;
            assert!(fit_c.fit.intercept.is_finite());
            assert!(fit_c.fit.coefficients.iter().all(|v| v.is_finite()));
            if lam > 0.0 {
                let (g0, gb) = direct_weighted_l2_logit_kkt_grad(
                    x_col.as_ref(),
                    &y,
                    &obs_w,
                    fit_c.fit.intercept,
                    &fit_c.fit.coefficients,
                    lam,
                    true,
                );
                assert!(g0.abs() <= 1e-7);
                assert!(gb.iter().all(|&v| v.abs() <= 1e-7));
            }
        }

        // 5. Complete separation with lambda > 0 and lambda = 0.
        let y_sep: Vec<f64> = (0..n)
            .map(|i| if x_base[(i, 0)] >= 0.0 { 1.0 } else { 0.0 })
            .collect();
        for &lam in &[0.1_f64, 0.0] {
            let l_sep = PenalizedLogitLearner {
                lambda: Some(lam),
                alpha: 0.0,
                fit_intercept: true,
                max_iter: 100,
                tol: 1e-8,
                ..PenalizedLogitLearner::default()
            };
            let fit_s = l_sep.fit_model(x_base.as_ref(), &y_sep, Some(&obs_w), 1)?;
            let ps = fit_s.predict_proba(x_base.as_ref())?;
            assert!(ps.iter().all(|&pr| pr.is_finite() && pr > 0.0 && pr < 1.0));
            if lam > 0.0 {
                assert!(fit_s.fit.converged);
                let (g0, gb) = direct_weighted_l2_logit_kkt_grad(
                    x_base.as_ref(),
                    &y_sep,
                    &obs_w,
                    fit_s.fit.intercept,
                    &fit_s.fit.coefficients,
                    lam,
                    true,
                );
                assert!(g0.abs() <= 1e-6);
                assert!(gb.iter().all(|&v| v.abs() <= 1e-6));
            }
        }

        // 6. Non-finite and invalid inputs return typed `SoError`.
        let mut x_nan = x_base.clone();
        x_nan[(2, 1)] = f64::NAN;
        assert!(matches!(
            learner.fit_model(x_nan.as_ref(), &y, Some(&obs_w), 1),
            Err(SoError::NonFiniteInput { ref name, .. }) if name == "x"
        ));
        assert!(matches!(
            learner.fit_model(x_nan.as_ref(), &y, None, 1),
            Err(SoError::NonFiniteInput { ref name, .. }) if name == "x"
        ));
        let mut y_bad = y.clone();
        y_bad[0] = 1.5;
        assert!(matches!(
            learner.fit_model(x_base.as_ref(), &y_bad, Some(&obs_w), 1),
            Err(SoError::InvalidInput(_))
        ));
        let mut w_neg = obs_w.clone();
        w_neg[0] = -1.0;
        assert!(matches!(
            learner.fit_model(x_base.as_ref(), &y, Some(&w_neg), 1),
            Err(SoError::InvalidInput(_))
        ));
        Ok(())
    }

    #[test]
    fn penalized_logit_phase_c_mixed_scale_subnormal_and_large_scale_convergence() -> SoResult<()> {
        let mut rng = SoRng::seed(202_699);
        let n = 400usize;
        let obs_w: Vec<f64> = (0..n).map(|i| 0.5 + ((i % 7) as f64) * 0.2).collect();

        // Counterexample A1: X = [1e160 * z0, z1] with lambda = 0.05 and lambda = 0.0.
        // Per-column equilibration must keep col 1 active and recover its O(1) coefficient.
        let z2 = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
        let y2: Vec<f64> = (0..n)
            .map(|i| {
                let p = expit(0.2 + 0.9 * z2[(i, 0)] - 1.1 * z2[(i, 1)]);
                if rng.next_f64() < p { 1.0 } else { 0.0 }
            })
            .collect();

        let x_mix_hi = Mat::from_fn(n, 2, |i, j| {
            if j == 0 {
                1e160 * z2[(i, 0)]
            } else {
                z2[(i, 1)]
            }
        });
        for &lam in &[0.05_f64, 0.0] {
            let lrn = PenalizedLogitLearner {
                lambda: Some(lam),
                alpha: 0.0,
                fit_intercept: true,
                max_iter: 100,
                tol: 1e-10,
                ..PenalizedLogitLearner::default()
            };
            let fit_mix = lrn.fit_model(x_mix_hi.as_ref(), &y2, Some(&obs_w), 1)?;
            assert!(fit_mix.fit.converged);
            // Reference: z0 unpenalized (lam / 1e320 == 0), z1 penalized by lam -> col 1 must be O(-1), NOT 0!
            assert!(
                fit_mix.fit.coefficients[1].abs() > 0.5,
                "lam={lam}: mixed-scale col 1 silently dropped: coef={:?}",
                fit_mix.fit.coefficients
            );
            assert!(
                (fit_mix.fit.coefficients[0] * 1e160).abs() > 0.3,
                "lam={lam}: mixed-scale col 0 lost: coef={:?}",
                fit_mix.fit.coefficients
            );
            let (g0, gb) = direct_weighted_l2_logit_kkt_grad(
                x_mix_hi.as_ref(),
                &y2,
                &obs_w,
                fit_mix.fit.intercept,
                &fit_mix.fit.coefficients,
                lam,
                true,
            );
            assert!(g0.abs() <= 1e-7, "lam={lam} g0={g0:.3e}");
            assert!(gb[1].abs() <= 1e-7, "lam={lam} gb[1]={:.3e}", gb[1]);
        }

        // Counterexample A2: X = [z0, 1e-165 * z1] with lambda = 0.0.
        let x_mix_lo = Mat::from_fn(n, 2, |i, j| {
            if j == 1 {
                1e-165 * z2[(i, 1)]
            } else {
                z2[(i, 0)]
            }
        });
        let lrn_unreg = PenalizedLogitLearner {
            lambda: Some(0.0),
            alpha: 0.0,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-10,
            ..PenalizedLogitLearner::default()
        };
        let fit_z2 = lrn_unreg.fit_model(z2.as_ref(), &y2, Some(&obs_w), 1)?;
        let fit_lo = lrn_unreg.fit_model(x_mix_lo.as_ref(), &y2, Some(&obs_w), 1)?;
        assert!(fit_lo.fit.converged);
        assert_close(
            fit_lo.fit.intercept,
            fit_z2.fit.intercept,
            1e-8,
            "mix_lo b0",
        );
        assert_close(
            fit_lo.fit.coefficients[0],
            fit_z2.fit.coefficients[0],
            1e-8,
            "mix_lo coef[0]",
        );
        assert_close(
            fit_lo.fit.coefficients[1] * 1e-165,
            fit_z2.fit.coefficients[1],
            1e-8,
            "mix_lo coef[1]",
        );

        // Counterexample B: Subnormal X = 1e-310 * Z with lambda = 0.0 must reject overflow
        // with Err(SoError::NumericalInstability) rather than returning ±Inf / NaN.
        let x_sub = Mat::from_fn(n, 2, |i, j| 1e-310 * z2[(i, j)]);
        for fit_int in [false, true] {
            let lrn_sub = PenalizedLogitLearner {
                lambda: Some(0.0),
                alpha: 0.0,
                fit_intercept: fit_int,
                max_iter: 100,
                tol: 1e-10,
                ..PenalizedLogitLearner::default()
            };
            assert!(
                matches!(
                    lrn_sub.fit_model(x_sub.as_ref(), &y2, Some(&obs_w), 1),
                    Err(SoError::NumericalInstability(_))
                ),
                "subnormal X (fit_intercept={fit_int}) must return NumericalInstability"
            );
        }

        // Finding #2 Counterexample: X = 1e15 * Z (inside [1e-100, 1e100] zero-copy band),
        // lambda = 0, tol = 1e-10 must NOT exit prematurely at Iteration 1.
        let z4 = Mat::from_fn(n, 4, |_, _| rng.standard_normal());
        let b4 = [1.2_f64, -0.9, 0.7, -0.5];
        let y4: Vec<f64> = (0..n)
            .map(|i| {
                let eta = b4[0] * z4[(i, 0)]
                    + b4[1] * z4[(i, 1)]
                    + b4[2] * z4[(i, 2)]
                    + b4[3] * z4[(i, 3)];
                if rng.next_f64() < expit(eta) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let x_1e15 = Mat::from_fn(n, 4, |i, j| 1e15 * z4[(i, j)]);
        for fit_int in [false, true] {
            let lrn15 = PenalizedLogitLearner {
                lambda: Some(0.0),
                alpha: 0.0,
                fit_intercept: fit_int,
                max_iter: 100,
                tol: 1e-10,
                ..PenalizedLogitLearner::default()
            };
            let fit_ref = lrn15.fit_model(z4.as_ref(), &y4, Some(&obs_w), 1)?;
            let fit_big = lrn15.fit_model(x_1e15.as_ref(), &y4, Some(&obs_w), 1)?;
            assert!(fit_big.fit.converged && fit_big.fit.iterations > 1);
            assert_close(
                fit_big.fit.intercept,
                fit_ref.fit.intercept,
                1e-8,
                &format!("1e15 fit_int={fit_int} b0"),
            );
            for j in 0..4 {
                assert_close(
                    fit_big.fit.coefficients[j] * 1e15,
                    fit_ref.fit.coefficients[j],
                    1e-8,
                    &format!("1e15 fit_int={fit_int} coef[{j}]"),
                );
            }
        }
        Ok(())
    }
}
