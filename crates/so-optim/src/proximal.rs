//! Non-smooth convex optimization: Coordinate Descent for weighted ElasticNet with
//! Tibshirani sequential strong rules and warm-start regularization paths, plus
//! Beck–Teboulle FISTA with O'Donoghue–Candès adaptive restart and exact Duchi
//! $O(p \log p)$ simplex projection.

use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, validate_finite_slice, validate_non_negative, validate_positive,
    validate_probability,
};
use so_linalg::{
    Mat, MatRef, Par, SymEigSolver, accurate_mean, axpy, compensated_dot, dd_add_with_err,
    gram_xtwx, gram_xtx, l2_norm, mat_add, mat_max_abs, mat_scal_in_place, mat_vec_mul_into,
    max_asymmetry, neumaier_sum, pow2_exponent, quad_form, scal, scale_by_pow2_exp, symmetrize,
    syr_into, two_prod, two_sum, validate_finite_mat, weighted_dot, weighted_l2_norm,
};

use crate::traits::{
    DiffObjective, OptimConfig, OptimResult, OptimStatus, inf_norm, validate_x0, vec_dot,
};

/// Configuration for weighted ElasticNet coordinate descent (`solve_elastic_net_cd` and
/// `solve_elastic_net_path`).
///
/// Minimizes
///
/// $$\frac{1}{2 W} \sum_{i=1}^n w_i (y_i - \beta_0 - x_i^\top \beta)^2 + \lambda \alpha \sum_{j=1}^p \gamma_j |\beta_j| + \frac{1}{2} \lambda (1 - \alpha) \sum_{j=1}^p \gamma_j \beta_j^2$$
///
/// where $W = \sum_i w_i$ (uniform weights give $W = n$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoordinateDescentConfig {
    /// L1/L2 mixing ratio $\alpha \in [0, 1]$ (`1.0` = Lasso, `0.0` = Ridge; default `1.0`).
    pub alpha: f64,
    /// Fit an unpenalized intercept $\beta_0$ (default `true`).
    pub fit_intercept: bool,
    /// Enforce non-negativity constraints $\beta_j \ge 0$ (default `false`).
    pub non_negative: bool,
    /// Maximum coordinate-descent passes per $\lambda$ (default `10_000`).
    pub max_iter: usize,
    /// Exact subgradient KKT optimality tolerance (default `1e-10`).
    pub tol: f64,
    /// Optional non-negative per-feature penalty factors $\gamma_j$ (default `None` $\implies$ all `1.0`).
    pub penalty_factors: Option<Vec<f64>>,
}

impl Default for CoordinateDescentConfig {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            fit_intercept: true,
            non_negative: false,
            max_iter: 10_000,
            tol: 1e-10,
            penalty_factors: None,
        }
    }
}

impl CoordinateDescentConfig {
    /// Validate coordinate-descent configuration against feature count `p`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
    /// [`SoError::NonFiniteInput`].
    pub fn validate(&self, p: usize) -> SoResult<()> {
        validate_probability("CoordinateDescentConfig::alpha", self.alpha)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "CoordinateDescentConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_non_negative("CoordinateDescentConfig::tol", self.tol)?;
        if let Some(pf) = &self.penalty_factors {
            if pf.len() != p {
                return Err(SoError::DimensionMismatch {
                    context: "CoordinateDescentConfig::penalty_factors".to_owned(),
                    expected: p,
                    actual: pf.len(),
                });
            }
            validate_finite_slice("penalty_factors", pf)?;
            for (idx, &v) in pf.iter().enumerate() {
                if v < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "penalty_factors[{idx}] must be non-negative, got {v}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Solution for a single ElasticNet penalty value $\lambda$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElasticNetResult {
    /// Estimated intercept $\hat{\beta}_0$ (`0.0` when `fit_intercept == false`).
    pub intercept: f64,
    /// Estimated coefficient vector $\hat{\beta} \in \mathbb{R}^p$.
    pub coef: Vec<f64>,
    /// Regularization strength $\lambda$.
    pub lambda: f64,
    /// Terminal penalized objective value.
    pub objective: f64,
    /// Maximum subgradient KKT violation across all coefficients (and intercept).
    pub max_kkt_violation: f64,
    /// Number of coordinate-descent sweeps executed.
    pub iterations: usize,
    /// `true` if `max_kkt_violation <= config.tol`.
    pub converged: bool,
}

/// Solution along a warm-started ElasticNet regularization path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElasticNetPathResult {
    /// Penalty values $\lambda_0, \dots, \lambda_{K-1}$ in evaluation order.
    pub lambdas: Vec<f64>,
    /// Intercepts $\hat{\beta}_0(\lambda_k)$ along the path.
    pub intercepts: Vec<f64>,
    /// Coefficient vectors $\hat{\beta}(\lambda_k)$ along the path.
    pub coefs: Vec<Vec<f64>>,
    /// Terminal objective values along the path.
    pub objectives: Vec<f64>,
    /// Maximum KKT violations along the path.
    pub max_kkt_violations: Vec<f64>,
    /// Iteration counts per $\lambda_k$.
    pub iterations: Vec<usize>,
    /// Convergence flags per $\lambda_k$.
    pub converged: Vec<bool>,
}

#[inline]
fn soft_threshold(z: f64, thresh: f64, non_negative: bool) -> f64 {
    if non_negative {
        (z - thresh).max(0.0)
    } else if z > thresh {
        z - thresh
    } else if z < -thresh {
        z + thresh
    } else {
        0.0
    }
}

/// Maximum feature dimension `p` for single-lambda $O(p^2)$ Gram-covariance coordinate descent.
const GRAM_SINGLE_MAX_P: usize = 256;

/// Maximum feature dimension `p` for multi-lambda regularization-path Gram-covariance CD.
const GRAM_PATH_MAX_P: usize = 512;

/// Column-contiguous backing view for direct residual-update coordinate descent.
///
/// Borrows `x` with zero copy when `x` is already column-major (including strided column-major
/// subviews), and performs one cache-tiled transpose to column-major storage otherwise.
enum XColStore<'a> {
    Borrowed(MatRef<'a, f64>),
    Owned(Mat<f64>),
}

impl<'a> XColStore<'a> {
    fn from_mat_ref(x: MatRef<'a, f64>) -> SoResult<Self> {
        if x.try_strided_col_major().is_some() {
            Ok(Self::Borrowed(x))
        } else {
            Ok(Self::Owned(copy_to_col_major(x)?))
        }
    }

    #[inline]
    fn as_ref(&self) -> MatRef<'_, f64> {
        match self {
            Self::Borrowed(m) => *m,
            Self::Owned(m) => m.as_ref(),
        }
    }

    #[inline]
    fn col_slice(&self, j: usize) -> Option<&[f64]> {
        let m = self.as_ref();
        let (data, col_stride) = m.try_strided_col_major()?;
        let n = m.nrows();
        let start = j * col_stride;
        data.get(start..start + n)
    }
}

fn copy_to_col_major(x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let mut out = Mat::<f64>::try_zeros(n, p).map_err(so_linalg::map_error)?;
    if let Some((src, col_stride)) = x.try_strided_col_major()
        && let Some(dst) = out.try_as_col_major_slice_mut()
    {
        for j in 0..p {
            let src_off = j * col_stride;
            dst[j * n..(j + 1) * n].copy_from_slice(&src[src_off..src_off + n]);
        }
        return Ok(out);
    }
    if let Some((src, row_stride)) = x.try_strided_row_major()
        && let Some(dst) = out.try_as_col_major_slice_mut()
    {
        const TILE: usize = 32;
        for i0 in (0..n).step_by(TILE) {
            let i_end = (i0 + TILE).min(n);
            for j0 in (0..p).step_by(TILE) {
                let j_end = (j0 + TILE).min(p);
                for i in i0..i_end {
                    let row_off = i * row_stride;
                    for j in j0..j_end {
                        dst[j * n + i] = src[row_off + j];
                    }
                }
            }
        }
        return Ok(out);
    }
    for j in 0..p {
        for i in 0..n {
            out[(i, j)] = x[(i, j)];
        }
    }
    Ok(out)
}

#[inline]
fn effective_coord_penalties(lam1: f64, lam2: f64, gj: f64) -> (f64, f64) {
    let l1 = if gj == 0.0 || lam1 == 0.0 {
        0.0
    } else {
        lam1 * gj
    };
    let l2 = if gj == 0.0 || lam2 == 0.0 {
        0.0
    } else {
        lam2 * gj
    };
    (l1, l2)
}

#[inline]
fn kkt_violation_coord(bj: f64, g_loss_j: f64, l1: f64, l2: f64, non_negative: bool) -> f64 {
    let g_smooth = g_loss_j + l2 * bj;
    if non_negative {
        if bj > 0.0 {
            (g_smooth + l1).abs()
        } else {
            (-(g_smooth + l1)).max(0.0)
        }
    } else if bj > 0.0 {
        (g_smooth + l1).abs()
    } else if bj < 0.0 {
        (g_smooth - l1).abs()
    } else {
        (g_smooth.abs() - l1).max(0.0)
    }
}

/// Shared column-major Gram view driving $O(p^2)$ covariance-update coordinate descent for
/// both raw-matrix [`solve_elastic_net_cd`] / [`solve_elastic_net_path`] and sufficient-statistic
/// [`solve_elastic_net_gram_cd`] / [`solve_elastic_net_gram_path`].
struct GramCdView<'a> {
    a_mat: MatRef<'a, f64>,
    a_flat: Option<&'a [f64]>,
    a_diag: &'a [f64],
    b_vec: &'a [f64],
    gamma: &'a [f64],
    config: &'a CoordinateDescentConfig,
}

#[inline]
fn recompute_gram_grad_view(view: &GramCdView<'_>, coef: &[f64], g_loss: &mut [f64]) {
    let p = coef.len();
    for (slot, &bk) in g_loss.iter_mut().zip(view.b_vec.iter()) {
        *slot = -bk;
    }
    if let Some(a_flat) = view.a_flat {
        for (j, &bj) in coef.iter().enumerate() {
            if bj != 0.0 {
                let col = &a_flat[j * p..(j + 1) * p];
                for (slot, &akj) in g_loss.iter_mut().zip(col.iter()) {
                    *slot += bj * akj;
                }
            }
        }
    } else {
        for (j, &bj) in coef.iter().enumerate() {
            if bj != 0.0 {
                for (k, slot) in g_loss.iter_mut().enumerate().take(p) {
                    *slot += bj * view.a_mat[(k, j)];
                }
            }
        }
    }
}

#[inline]
fn gram_coord_step_view(
    view: &GramCdView<'_>,
    coef: &mut [f64],
    g_loss: &mut [f64],
    j: usize,
    lam1: f64,
    lam2: f64,
) -> f64 {
    let old = coef[j];
    let adj = view.a_diag[j];
    let z = adj * old - g_loss[j];
    let (l1, l2) = effective_coord_penalties(lam1, lam2, view.gamma[j]);
    let denom = adj + l2;
    let new_val = if denom > 0.0 && denom.is_finite() {
        soft_threshold(z, l1, view.config.non_negative) / denom
    } else {
        0.0
    };
    let delta = new_val - old;
    if delta != 0.0 {
        coef[j] = new_val;
        let p = coef.len();
        if let Some(a_flat) = view.a_flat {
            let col = &a_flat[j * p..(j + 1) * p];
            for (slot, &akj) in g_loss.iter_mut().zip(col.iter()) {
                *slot += delta * akj;
            }
        } else {
            for (k, slot) in g_loss.iter_mut().enumerate().take(p) {
                *slot += delta * view.a_mat[(k, j)];
            }
        }
    }
    delta
}

fn check_gram_kkt_view(
    view: &GramCdView<'_>,
    coef: &[f64],
    g_loss: &[f64],
    lam1: f64,
    lam2: f64,
    violators: &mut Vec<usize>,
) -> f64 {
    let tol = view.config.tol;
    let non_negative = view.config.non_negative;

    violators.clear();
    let mut max_viol = 0.0_f64;
    for (j, ((&bj, &gj_loss), &gam)) in coef
        .iter()
        .zip(g_loss.iter())
        .zip(view.gamma.iter())
        .enumerate()
    {
        let (l1, l2) = effective_coord_penalties(lam1, lam2, gam);
        let viol = kkt_violation_coord(bj, gj_loss, l1, l2, non_negative);
        if viol > max_viol {
            max_viol = viol;
        }
        if viol > tol {
            violators.push(j);
        }
    }
    max_viol
}

/// Core $O(p^2)$ active-set covariance-update coordinate descent with Tibshirani sequential
/// strong rules and exact KKT certification.
fn solve_gram_cd_core(
    view: &GramCdView<'_>,
    coef: &mut [f64],
    g_loss: &mut [f64],
    lam1: f64,
    lam2: f64,
    strong_thresh_base: Option<f64>,
) -> (f64, usize, bool) {
    let p = coef.len();
    let tol = view.config.tol;
    let max_iter = view.config.max_iter;
    let non_negative = view.config.non_negative;
    let inner_tol = tol * 0.1;

    let mut in_strong = vec![false; p];
    let mut in_active = vec![false; p];
    let mut strong_set: Vec<usize> = Vec::with_capacity(p);
    let mut active_set: Vec<usize> = Vec::with_capacity(p);

    if let Some(thresh_base) = strong_thresh_base {
        for j in 0..p {
            let gj = view.gamma[j];
            let is_act = coef[j] != 0.0 || gj == 0.0;
            let keep = if is_act {
                true
            } else if non_negative {
                -g_loss[j] >= thresh_base * gj
            } else {
                g_loss[j].abs() >= thresh_base * gj
            };
            if keep {
                in_strong[j] = true;
                strong_set.push(j);
            }
            if is_act {
                in_active[j] = true;
                active_set.push(j);
            }
        }
    } else {
        for j in 0..p {
            in_strong[j] = true;
            strong_set.push(j);
            if coef[j] != 0.0 || view.gamma[j] == 0.0 {
                in_active[j] = true;
                active_set.push(j);
            }
        }
    }

    let mut iterations = 0usize;
    let mut violators = Vec::with_capacity(p);
    let mut fresh_grad = true;

    while iterations < max_iter {
        // Phase 1: Cycle over active set until gradient-unit step stabilizes.
        let mut phase1_any_move = false;
        let mut phase1_sweeps = 0usize;
        while iterations < max_iter && !active_set.is_empty() {
            iterations += 1;
            phase1_sweeps += 1;
            let mut max_step = 0.0_f64;
            for &j in &active_set {
                let d = gram_coord_step_view(view, coef, g_loss, j, lam1, lam2);
                if d != 0.0 {
                    phase1_any_move = true;
                    let (_, l2) = effective_coord_penalties(lam1, lam2, view.gamma[j]);
                    let g_step = (d * (view.a_diag[j] + l2)).abs();
                    if g_step > max_step {
                        max_step = g_step;
                    }
                }
            }
            if max_step <= inner_tol {
                break;
            }
            if phase1_sweeps.is_multiple_of(256) {
                recompute_gram_grad_view(view, coef, g_loss);
            }
        }

        // Phase 2: Sweep features in strong set not yet in active set.
        if iterations < max_iter {
            let mut added_strong = false;
            let was_empty = active_set.is_empty();
            for &j in &strong_set {
                if !in_active[j] {
                    let d = gram_coord_step_view(view, coef, g_loss, j, lam1, lam2);
                    if d != 0.0 {
                        in_active[j] = true;
                        active_set.push(j);
                        added_strong = true;
                    }
                }
            }
            if added_strong || was_empty {
                iterations += 1;
            }
            if added_strong {
                fresh_grad = false;
                continue;
            }
        }

        // Phase 3: Exact O(p * |A|) gradient refresh and global KKT verification.
        recompute_gram_grad_view(view, coef, g_loss);
        let max_viol = check_gram_kkt_view(view, coef, g_loss, lam1, lam2, &mut violators);
        if max_viol <= tol {
            return (max_viol, iterations, true);
        }

        let mut added = false;
        for &j in &violators {
            if !in_strong[j] {
                in_strong[j] = true;
                strong_set.push(j);
            }
            if !in_active[j] {
                in_active[j] = true;
                active_set.push(j);
                added = true;
            }
        }
        if !added {
            if !phase1_any_move && fresh_grad {
                // Full active-set pass from exact gradient moved zero coordinates
                // (e.g., degenerate zero diagonal with non-zero b_vec and lambda == 0,
                // or sub-ULP tol fixed point).
                return (max_viol, iterations, false);
            }
            if active_set.is_empty() {
                for (j, slot) in in_active.iter_mut().enumerate().take(p) {
                    if !*slot {
                        *slot = true;
                        active_set.push(j);
                    }
                }
            }
        }
        fresh_grad = true;
    }

    recompute_gram_grad_view(view, coef, g_loss);
    let max_viol = check_gram_kkt_view(view, coef, g_loss, lam1, lam2, &mut violators);
    (max_viol, iterations, max_viol <= tol)
}

struct ElasticNetProblem<'a> {
    x_store: XColStore<'a>,
    y: &'a [f64],
    w_tilde: Option<&'a [f64]>,
    inv_n: f64,
    use_fast_dot: bool,
    a_diag: Vec<f64>,
    gamma: Vec<f64>,
    config: &'a CoordinateDescentConfig,
}

struct ElasticNetState {
    intercept: f64,
    coef: Vec<f64>,
    resid: Vec<f64>,
}

fn normalize_weights(n: usize, weights: Option<&[f64]>, context: &str) -> SoResult<Vec<f64>> {
    match weights {
        Some(w) => {
            if w.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: format!("{context} weights"),
                    expected: n,
                    actual: w.len(),
                });
            }
            validate_finite_slice("weights", w)?;
            for (idx, &wi) in w.iter().enumerate() {
                if wi < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "{context}: weight at index {idx} is negative ({wi})"
                    )));
                }
            }
            let total = neumaier_sum(w)?;
            if total <= 0.0 || !total.is_finite() {
                return Err(SoError::InvalidInput(format!(
                    "{context}: sum of weights must be strictly positive"
                )));
            }
            let mut out = w.to_vec();
            scal(1.0 / total, &mut out);
            Ok(out)
        }
        None => Ok(vec![1.0 / (n as f64); n]),
    }
}

fn validate_elastic_net_inputs(
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: Option<&[f64]>,
    config: &CoordinateDescentConfig,
) -> SoResult<(usize, usize, Option<Vec<f64>>)> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "ElasticNet: design matrix must be non-empty, got {n}x{p}"
        )));
    }
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "ElasticNet response y".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    validate_finite_slice("y", y)?;
    config.validate(p)?;

    let w_tilde = match weights {
        Some(w) => Some(normalize_weights(n, Some(w), "ElasticNet")?),
        None => None,
    };
    Ok((n, p, w_tilde))
}

#[inline]
fn fast_weighted_dot(a: &[f64], b: &[f64], w: &[f64]) -> SoResult<f64> {
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    let (cw, rw) = w.as_chunks::<4>();
    let mut s = [0.0_f64; 4];
    for ((xa, xb), xw) in ca.iter().zip(cb.iter()).zip(cw.iter()) {
        s[0] += (xa[0] * xw[0]) * xb[0];
        s[1] += (xa[1] * xw[1]) * xb[1];
        s[2] += (xa[2] * xw[2]) * xb[2];
        s[3] += (xa[3] * xw[3]) * xb[3];
    }
    let mut rem = 0.0_f64;
    for ((&xa, &xb), &xw) in ra.iter().zip(rb.iter()).zip(rw.iter()) {
        rem += (xa * xw) * xb;
    }
    let sum = ((s[0] + s[1]) + (s[2] + s[3])) + rem;
    if sum.is_finite() {
        Ok(sum)
    } else {
        weighted_dot(a, b, w)
    }
}

#[inline]
fn slice_weighted_dot(
    col: &[f64],
    v: &[f64],
    w_tilde: Option<&[f64]>,
    inv_n: f64,
    fast: bool,
) -> SoResult<f64> {
    match w_tilde {
        Some(wt) => {
            if fast {
                fast_weighted_dot(col, v, wt)
            } else {
                weighted_dot(col, v, wt)
            }
        }
        None => {
            if fast {
                Ok(vec_dot(col, v)? * inv_n)
            } else {
                match compensated_dot(col, v) {
                    Ok(val) => Ok(val * inv_n),
                    Err(SoError::NumericalInstability(_)) => {
                        let uniform = vec![inv_n; col.len()];
                        weighted_dot(col, v, &uniform)
                    }
                    Err(e) => Err(e),
                }
            }
        }
    }
}

fn prob_col_dot(prob: &ElasticNetProblem<'_>, j: usize, v: &[f64], fast: bool) -> SoResult<f64> {
    if let Some(col) = prob.x_store.col_slice(j) {
        return slice_weighted_dot(col, v, prob.w_tilde, prob.inv_n, fast);
    }
    let xm = prob.x_store.as_ref();
    let mut col_buf = vec![0.0_f64; xm.nrows()];
    for (i, slot) in col_buf.iter_mut().enumerate() {
        *slot = xm[(i, j)];
    }
    slice_weighted_dot(&col_buf, v, prob.w_tilde, prob.inv_n, fast)
}

#[inline]
fn weighted_mean_slice(values: &[f64], w_tilde: Option<&[f64]>, inv_n: f64) -> SoResult<f64> {
    match w_tilde {
        Some(wt) => safe_compensated_dot(wt, values),
        None => Ok(neumaier_sum(values)? * inv_n),
    }
}

/// Compute a shift-invariant weighted mean with exact constant-slice preservation
/// (including non-dyadic constants such as `1.0 / 3.0`).
fn compute_accurate_mean_slice(values: &[f64], w_tilde: Option<&[f64]>) -> SoResult<f64> {
    let (active_min, active_max) = match w_tilde {
        Some(wt) => {
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for (&v, &wi) in values.iter().zip(wt.iter()) {
                if wi > 0.0 {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            }
            (mn, mx)
        }
        None => {
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for &v in values {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            (mn, mx)
        }
    };

    if active_min == active_max {
        Ok(active_min)
    } else {
        match w_tilde {
            Some(wt) => safe_compensated_dot(wt, values),
            None => accurate_mean(values),
        }
    }
}

fn prepare_elastic_net_validated<'a>(
    x: MatRef<'a, f64>,
    y: &'a [f64],
    w_tilde: Option<&'a [f64]>,
    config: &'a CoordinateDescentConfig,
) -> SoResult<ElasticNetProblem<'a>> {
    validate_finite_mat("x", x)?;
    let n = x.nrows();
    let p = x.ncols();
    let inv_n = 1.0 / (n as f64);
    let x_store = XColStore::from_mat_ref(x)?;

    let y_max = inf_norm(y);
    let w_tiny = w_tilde.is_some_and(|wt| wt.iter().any(|&wi| wi > 0.0 && wi < 1e-120));
    let mut use_fast_dot = !w_tiny && (y_max == 0.0 || (1e-120..=1e120).contains(&y_max));

    let mut a_diag = vec![0.0_f64; p];
    let mut col_buf = Vec::new();
    for (j, slot) in a_diag.iter_mut().enumerate() {
        let diag = if let Some(col) = x_store.col_slice(j) {
            slice_weighted_dot(col, col, w_tilde, inv_n, false)?
        } else {
            let xm = x_store.as_ref();
            col_buf.resize(n, 0.0);
            for (i, dst) in col_buf.iter_mut().enumerate() {
                *dst = xm[(i, j)];
            }
            slice_weighted_dot(&col_buf, &col_buf, w_tilde, inv_n, false)?
        };
        if !diag.is_finite() || diag > 1e240 || (diag > 0.0 && diag < 1e-240) {
            use_fast_dot = false;
        }
        *slot = diag;
    }

    let gamma = config
        .penalty_factors
        .clone()
        .unwrap_or_else(|| vec![1.0_f64; p]);

    Ok(ElasticNetProblem {
        x_store,
        y,
        w_tilde,
        inv_n,
        use_fast_dot,
        a_diag,
        gamma,
        config,
    })
}

fn recompute_residual(prob: &ElasticNetProblem<'_>, state: &mut ElasticNetState) {
    for (r, &yi) in state.resid.iter_mut().zip(prob.y.iter()) {
        *r = yi - state.intercept;
    }
    let xm = prob.x_store.as_ref();
    for (j, &bj) in state.coef.iter().enumerate() {
        if bj != 0.0 {
            if let Some(col) = prob.x_store.col_slice(j) {
                let _ = axpy(-bj, col, &mut state.resid);
            } else {
                for (i, r) in state.resid.iter_mut().enumerate() {
                    *r -= bj * xm[(i, j)];
                }
            }
        }
    }
}

fn compute_objective(
    prob: &ElasticNetProblem<'_>,
    state: &ElasticNetState,
    lambda: f64,
) -> SoResult<f64> {
    let mse =
        0.5 * slice_weighted_dot(&state.resid, &state.resid, prob.w_tilde, prob.inv_n, false)?;
    let alpha = prob.config.alpha;
    let lam1 = lambda * alpha;
    let lam2 = lambda * (1.0 - alpha);
    let mut pen = 0.0_f64;
    for (&bj, &gj) in state.coef.iter().zip(prob.gamma.iter()) {
        if bj != 0.0 {
            let (l1, l2) = effective_coord_penalties(lam1, lam2, gj);
            pen += l1 * bj.abs() + 0.5 * l2 * bj * bj;
        }
    }
    Ok(mse + pen)
}

fn coordinate_step(
    prob: &ElasticNetProblem<'_>,
    state: &mut ElasticNetState,
    j: usize,
    lambda: f64,
) -> SoResult<f64> {
    let corr = prob_col_dot(prob, j, &state.resid, prob.use_fast_dot)?;
    let old = state.coef[j];
    let z = corr + prob.a_diag[j] * old;

    let lam1 = lambda * prob.config.alpha;
    let lam2 = lambda * (1.0 - prob.config.alpha);
    let (l1, l2) = effective_coord_penalties(lam1, lam2, prob.gamma[j]);
    let denom = prob.a_diag[j] + l2;
    let new_val = if denom > 0.0 && denom.is_finite() {
        soft_threshold(z, l1, prob.config.non_negative) / denom
    } else {
        0.0
    };

    let delta = new_val - old;
    if delta != 0.0 {
        state.coef[j] = new_val;
        if let Some(col) = prob.x_store.col_slice(j) {
            axpy(-delta, col, &mut state.resid)?;
        } else {
            let xm = prob.x_store.as_ref();
            for (i, r) in state.resid.iter_mut().enumerate() {
                *r -= delta * xm[(i, j)];
            }
        }
    }
    Ok(delta)
}

fn intercept_step(prob: &ElasticNetProblem<'_>, state: &mut ElasticNetState) -> SoResult<f64> {
    if !prob.config.fit_intercept {
        return Ok(0.0);
    }
    let delta = match prob.w_tilde {
        Some(wt) => vec_dot(wt, &state.resid)?,
        None => {
            let (chunks, rem) = state.resid.as_chunks::<4>();
            let mut s = [0.0_f64; 4];
            for c in chunks {
                s[0] += c[0];
                s[1] += c[1];
                s[2] += c[2];
                s[3] += c[3];
            }
            let mut sr = 0.0_f64;
            for &r in rem {
                sr += r;
            }
            let sum = ((s[0] + s[1]) + (s[2] + s[3])) + sr;
            if sum.is_finite() {
                sum * prob.inv_n
            } else {
                neumaier_sum(&state.resid)? * prob.inv_n
            }
        }
    };
    if delta != 0.0 {
        state.intercept += delta;
        for r in &mut state.resid {
            *r -= delta;
        }
    }
    Ok(delta)
}

/// Evaluate exact subgradient KKT violation across all $p$ coordinates (and intercept),
/// collecting any features violating `tol`.
fn check_kkt_all(
    prob: &ElasticNetProblem<'_>,
    state: &ElasticNetState,
    lambda: f64,
    violators: &mut Vec<usize>,
) -> SoResult<f64> {
    let p = prob.x_store.as_ref().ncols();
    let alpha = prob.config.alpha;
    let lam1 = lambda * alpha;
    let lam2 = lambda * (1.0 - alpha);
    let tol = prob.config.tol;

    violators.clear();
    let mut max_viol = 0.0_f64;

    if prob.config.fit_intercept {
        let g0 = weighted_mean_slice(&state.resid, prob.w_tilde, prob.inv_n)?;
        max_viol = max_viol.max(g0.abs());
    }

    for j in 0..p {
        let grad_loss = -prob_col_dot(prob, j, &state.resid, false)?;
        let bj = state.coef[j];
        let (l1, l2) = effective_coord_penalties(lam1, lam2, prob.gamma[j]);
        let viol = kkt_violation_coord(bj, grad_loss, l1, l2, prob.config.non_negative);
        if viol > max_viol {
            max_viol = viol;
        }
        if viol > tol {
            violators.push(j);
        }
    }
    Ok(max_viol)
}

/// Solve ElasticNet at a single `lambda` with Tibshirani sequential strong rules,
/// active-set cycling, and full-coordinate KKT verification within an explicit iteration budget.
fn solve_single_lambda_budget(
    prob: &ElasticNetProblem<'_>,
    state: &mut ElasticNetState,
    lambda: f64,
    lambda_prev: Option<f64>,
    max_iter: usize,
) -> SoResult<(f64, usize, bool)> {
    let p = prob.x_store.as_ref().ncols();
    let alpha = prob.config.alpha;
    let lam2 = lambda * (1.0 - alpha);
    let tol = prob.config.tol;

    // Initialize Tibshirani (2012) sequential strong set S
    let mut in_strong = vec![false; p];
    let mut in_active = vec![false; p];
    let mut strong_set: Vec<usize> = Vec::with_capacity(p);
    let mut active_set: Vec<usize> = Vec::with_capacity(p);

    if let Some(lam_prev) = lambda_prev
        && alpha > 0.0
        && lambda > 0.0
        && lam_prev >= lambda
    {
        let thresh_base = (alpha * (lambda + (lambda - lam_prev))).max(0.0);
        for j in 0..p {
            let gj = prob.gamma[j];
            let active_now = state.coef[j] != 0.0 || gj == 0.0;
            let keep = if active_now {
                true
            } else {
                let corr = prob_col_dot(prob, j, &state.resid, prob.use_fast_dot)?;
                let score = if prob.config.non_negative {
                    corr
                } else {
                    corr.abs()
                };
                score >= gj * thresh_base
            };
            if keep {
                in_strong[j] = true;
                strong_set.push(j);
                if active_now {
                    in_active[j] = true;
                    active_set.push(j);
                }
            }
        }
    } else {
        for j in 0..p {
            in_strong[j] = true;
            strong_set.push(j);
            if state.coef[j] != 0.0 || prob.gamma[j] == 0.0 {
                in_active[j] = true;
                active_set.push(j);
            }
        }
    }

    let mut iterations = 0usize;
    let mut violators = Vec::new();
    let inner_tol = tol * 0.1;

    while iterations < max_iter {
        // 1. Cycle over active set until stabilized
        while iterations < max_iter && !active_set.is_empty() {
            iterations += 1;
            let mut max_change = intercept_step(prob, state)?.abs();
            for &j in &active_set {
                let d = coordinate_step(prob, state, j, lambda)?;
                if d != 0.0 {
                    let (_, l2) = effective_coord_penalties(0.0, lam2, prob.gamma[j]);
                    let scaled = d.abs() * (prob.a_diag[j] + l2);
                    if scaled > max_change {
                        max_change = scaled;
                    }
                }
            }
            if max_change <= inner_tol {
                break;
            }
        }

        // 2. Sweep remaining features in strong set S not yet in active set
        if iterations < max_iter {
            let was_empty = active_set.is_empty();
            let mut any_new_active = false;
            if was_empty && intercept_step(prob, state)?.abs() > inner_tol {
                any_new_active = true;
            }
            for &j in &strong_set {
                if !in_active[j] {
                    let d = coordinate_step(prob, state, j, lambda)?;
                    if d != 0.0 {
                        in_active[j] = true;
                        active_set.push(j);
                        any_new_active = true;
                    }
                }
            }
            if any_new_active || was_empty {
                iterations += 1;
            }
            if any_new_active {
                continue;
            }
        }

        // 3. Recompute exact residual (eliminating rank-1 drift) and verify global KKT
        recompute_residual(prob, state);
        let max_viol = check_kkt_all(prob, state, lambda, &mut violators)?;
        if max_viol <= tol {
            return Ok((max_viol, iterations, true));
        }

        // Add any KKT violators (including those outside strong set) into S and A
        let mut added = false;
        for &j in &violators {
            if !in_strong[j] {
                in_strong[j] = true;
                strong_set.push(j);
                added = true;
            }
            if !in_active[j] {
                in_active[j] = true;
                active_set.push(j);
                added = true;
            }
        }
        // If intercept alone violated or active_set empty, update intercept / expand active set
        if !added && active_set.is_empty() {
            if violators.is_empty() && prob.config.fit_intercept {
                let _ = intercept_step(prob, state)?;
                iterations += 1;
            } else {
                for (j, slot) in in_active.iter_mut().enumerate().take(p) {
                    if !*slot {
                        *slot = true;
                        active_set.push(j);
                    }
                }
            }
        }
    }

    recompute_residual(prob, state);
    let max_viol = check_kkt_all(prob, state, lambda, &mut violators)?;
    Ok((max_viol, iterations, max_viol <= tol))
}

fn solve_single_lambda(
    prob: &ElasticNetProblem<'_>,
    state: &mut ElasticNetState,
    lambda: f64,
    lambda_prev: Option<f64>,
) -> SoResult<(f64, usize, bool)> {
    solve_single_lambda_budget(prob, state, lambda, lambda_prev, prob.config.max_iter)
}

/// Precomputed $p \times p$ weighted Gram problem in raw gradient units for $O(p^2)$
/// coordinate descent inside [`solve_elastic_net_cd`] and [`solve_elastic_net_path`].
struct RawGramProblem<'a> {
    a_mat: Mat<f64>,
    a_diag: Vec<f64>,
    b_vec: Vec<f64>,
    x_mean: Vec<f64>,
    x_mean_lo: Vec<f64>,
    y_mean: f64,
    y_mean_lo: f64,
    y_ss: f64,
    y_c: Vec<f64>,
    centered_x: Option<Mat<f64>>,
    gamma: Vec<f64>,
    n: usize,
    config: &'a CoordinateDescentConfig,
}

impl RawGramProblem<'_> {
    #[inline]
    fn as_view(&self) -> GramCdView<'_> {
        GramCdView {
            a_mat: self.a_mat.as_ref(),
            a_flat: self.a_mat.try_as_col_major_slice(),
            a_diag: &self.a_diag,
            b_vec: &self.b_vec,
            gamma: &self.gamma,
            config: self.config,
        }
    }

    fn recover_intercept(&self, coef: &[f64]) -> SoResult<f64> {
        if !self.config.fit_intercept {
            return Ok(0.0);
        }
        let hi = self.y_mean - safe_compensated_dot(&self.x_mean, coef)?;
        let lo = if self.x_mean_lo.is_empty() {
            self.y_mean_lo
        } else {
            self.y_mean_lo - safe_compensated_dot(&self.x_mean_lo, coef)?
        };
        Ok(hi + lo)
    }
}

#[derive(Clone, Copy)]
struct RawDataRef<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    w_tilde: Option<&'a [f64]>,
}

struct CenteredDesign {
    x_c: Mat<f64>,
    x_mean_lo: Vec<f64>,
    xty: Vec<f64>,
}

/// Lazily materialized doubly-centered $(X_c, y_c)$ workspace used for shift-invariant
/// residual-space KKT verification and polishing when `fit_intercept == true`.
struct CenteredPolishStore<'a> {
    x_c_store: XColStore<'a>,
    y_c: Vec<f64>,
    x_mean: Vec<f64>,
    x_mean_lo: Vec<f64>,
    y_mean: f64,
    y_mean_lo: f64,
    a_diag: Vec<f64>,
    gamma: Vec<f64>,
    inv_n: f64,
    use_fast_dot: bool,
    config_no_int: CoordinateDescentConfig,
}

impl CenteredPolishStore<'_> {
    fn as_problem<'p>(&'p self, w_tilde: Option<&'p [f64]>) -> ElasticNetProblem<'p> {
        ElasticNetProblem {
            x_store: XColStore::Borrowed(self.x_c_store.as_ref()),
            y: &self.y_c,
            w_tilde,
            inv_n: self.inv_n,
            use_fast_dot: self.use_fast_dot,
            a_diag: self.a_diag.clone(),
            gamma: self.gamma.clone(),
            config: &self.config_no_int,
        }
    }

    fn recover_intercept(&self, coef: &[f64]) -> SoResult<f64> {
        let hi = self.y_mean - safe_compensated_dot(&self.x_mean, coef)?;
        let lo = self.y_mean_lo - safe_compensated_dot(&self.x_mean_lo, coef)?;
        Ok(hi + lo)
    }
}

#[derive(Default)]
struct PolishCache<'a> {
    uncentered: Option<ElasticNetProblem<'a>>,
    centered: Option<CenteredPolishStore<'a>>,
}

struct GramStepOutcome {
    intercept: f64,
    objective: f64,
    max_kkt_violation: f64,
    iterations: usize,
    converged: bool,
}

/// Single layout-aware streaming pass over `x` computing weighted column means (when
/// `fit_intercept`) and cross-product `xty = X^T diag(w) y_eff`.
fn scan_x_mean_and_xty(
    x: MatRef<'_, f64>,
    y_eff: &[f64],
    w_tilde: Option<&[f64]>,
    fit_intercept: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n = x.nrows();
    let p = x.ncols();
    let inv_n = 1.0 / (n as f64);
    let mut x_mean = vec![0.0_f64; p];
    let mut xty = vec![0.0_f64; p];

    if let Some(wt) = w_tilde {
        let wy_eff: Vec<f64> = wt.iter().zip(y_eff.iter()).map(|(&w, &y)| w * y).collect();
        if let Some((data, col_stride)) = x.try_strided_col_major() {
            let (w_chunks, w_rem) = wt.as_chunks::<4>();
            let (wy_chunks, wy_rem) = wy_eff.as_chunks::<4>();
            for (j, (xm_slot, xy_slot)) in x_mean.iter_mut().zip(xty.iter_mut()).enumerate() {
                let col = &data[j * col_stride..j * col_stride + n];
                let (c_chunks, c_rem) = col.as_chunks::<4>();
                if fit_intercept {
                    let mut s = [0.0_f64; 4];
                    let mut d = [0.0_f64; 4];
                    for ((cx, cw), cwy) in
                        c_chunks.iter().zip(w_chunks.iter()).zip(wy_chunks.iter())
                    {
                        s[0] += cx[0] * cw[0];
                        s[1] += cx[1] * cw[1];
                        s[2] += cx[2] * cw[2];
                        s[3] += cx[3] * cw[3];
                        d[0] += cx[0] * cwy[0];
                        d[1] += cx[1] * cwy[1];
                        d[2] += cx[2] * cwy[2];
                        d[3] += cx[3] * cwy[3];
                    }
                    let (mut sr, mut dr) = (0.0_f64, 0.0_f64);
                    for ((&v, &wi), &wyi) in c_rem.iter().zip(w_rem.iter()).zip(wy_rem.iter()) {
                        sr += v * wi;
                        dr += v * wyi;
                    }
                    *xm_slot = ((s[0] + s[1]) + (s[2] + s[3])) + sr;
                    *xy_slot = ((d[0] + d[1]) + (d[2] + d[3])) + dr;
                } else {
                    let mut d = [0.0_f64; 4];
                    for (cx, cwy) in c_chunks.iter().zip(wy_chunks.iter()) {
                        d[0] += cx[0] * cwy[0];
                        d[1] += cx[1] * cwy[1];
                        d[2] += cx[2] * cwy[2];
                        d[3] += cx[3] * cwy[3];
                    }
                    let mut dr = 0.0_f64;
                    for (&v, &wyi) in c_rem.iter().zip(wy_rem.iter()) {
                        dr += v * wyi;
                    }
                    *xy_slot = ((d[0] + d[1]) + (d[2] + d[3])) + dr;
                }
            }
        } else if let Some((data, row_stride)) = x.try_strided_row_major() {
            if fit_intercept {
                for (i, (&wi, &wyi)) in wt.iter().zip(wy_eff.iter()).enumerate() {
                    let row = &data[i * row_stride..i * row_stride + p];
                    for ((xm, xy), &v) in x_mean.iter_mut().zip(xty.iter_mut()).zip(row.iter()) {
                        *xm += v * wi;
                        *xy += v * wyi;
                    }
                }
            } else {
                for (i, &wyi) in wy_eff.iter().enumerate() {
                    let row = &data[i * row_stride..i * row_stride + p];
                    for (xy, &v) in xty.iter_mut().zip(row.iter()) {
                        *xy += v * wyi;
                    }
                }
            }
        } else if x.row_stride() > x.col_stride() {
            for (i, (&wi, &wyi)) in wt.iter().zip(wy_eff.iter()).enumerate() {
                for (j, (xm, xy)) in x_mean.iter_mut().zip(xty.iter_mut()).enumerate() {
                    let v = x[(i, j)];
                    if fit_intercept {
                        *xm += v * wi;
                    }
                    *xy += v * wyi;
                }
            }
        } else {
            for (j, (xm, xy)) in x_mean.iter_mut().zip(xty.iter_mut()).enumerate() {
                let (mut s, mut d) = (0.0_f64, 0.0_f64);
                for (i, (&wi, &wyi)) in wt.iter().zip(wy_eff.iter()).enumerate() {
                    let v = x[(i, j)];
                    if fit_intercept {
                        s += v * wi;
                    }
                    d += v * wyi;
                }
                *xm = s;
                *xy = d;
            }
        }
        return (x_mean, xty);
    }

    // Unweighted path: uniform weights 1 / n.
    if let Some((data, col_stride)) = x.try_strided_col_major() {
        let (y_chunks, y_rem) = y_eff.as_chunks::<4>();
        for (j, (xm_slot, xy_slot)) in x_mean.iter_mut().zip(xty.iter_mut()).enumerate() {
            let col = &data[j * col_stride..j * col_stride + n];
            let (c_chunks, c_rem) = col.as_chunks::<4>();
            if fit_intercept {
                let mut s = [0.0_f64; 4];
                let mut d = [0.0_f64; 4];
                for (cx, cy) in c_chunks.iter().zip(y_chunks.iter()) {
                    s[0] += cx[0];
                    s[1] += cx[1];
                    s[2] += cx[2];
                    s[3] += cx[3];
                    d[0] += cx[0] * cy[0];
                    d[1] += cx[1] * cy[1];
                    d[2] += cx[2] * cy[2];
                    d[3] += cx[3] * cy[3];
                }
                let (mut sr, mut dr) = (0.0_f64, 0.0_f64);
                for (&v, &yi) in c_rem.iter().zip(y_rem.iter()) {
                    sr += v;
                    dr += v * yi;
                }
                *xm_slot = (((s[0] + s[1]) + (s[2] + s[3])) + sr) * inv_n;
                *xy_slot = (((d[0] + d[1]) + (d[2] + d[3])) + dr) * inv_n;
            } else {
                let mut d = [0.0_f64; 4];
                for (cx, cy) in c_chunks.iter().zip(y_chunks.iter()) {
                    d[0] += cx[0] * cy[0];
                    d[1] += cx[1] * cy[1];
                    d[2] += cx[2] * cy[2];
                    d[3] += cx[3] * cy[3];
                }
                let mut dr = 0.0_f64;
                for (&v, &yi) in c_rem.iter().zip(y_rem.iter()) {
                    dr += v * yi;
                }
                *xy_slot = (((d[0] + d[1]) + (d[2] + d[3])) + dr) * inv_n;
            }
        }
    } else if let Some((data, row_stride)) = x.try_strided_row_major() {
        if fit_intercept {
            for (i, &yi) in y_eff.iter().enumerate() {
                let row = &data[i * row_stride..i * row_stride + p];
                for ((xm, xy), &v) in x_mean.iter_mut().zip(xty.iter_mut()).zip(row.iter()) {
                    *xm += v;
                    *xy += v * yi;
                }
            }
            scal(inv_n, &mut x_mean);
            scal(inv_n, &mut xty);
        } else {
            for (i, &yi) in y_eff.iter().enumerate() {
                let row = &data[i * row_stride..i * row_stride + p];
                for (xy, &v) in xty.iter_mut().zip(row.iter()) {
                    *xy += v * yi;
                }
            }
            scal(inv_n, &mut xty);
        }
    } else if x.row_stride() > x.col_stride() {
        for (i, &yi) in y_eff.iter().enumerate() {
            for (j, (xm, xy)) in x_mean.iter_mut().zip(xty.iter_mut()).enumerate() {
                let v = x[(i, j)];
                if fit_intercept {
                    *xm += v;
                }
                *xy += v * yi;
            }
        }
        if fit_intercept {
            scal(inv_n, &mut x_mean);
        }
        scal(inv_n, &mut xty);
    } else {
        for (j, (xm, xy)) in x_mean.iter_mut().zip(xty.iter_mut()).enumerate() {
            let (mut s, mut d) = (0.0_f64, 0.0_f64);
            for (i, &yi) in y_eff.iter().enumerate() {
                let v = x[(i, j)];
                if fit_intercept {
                    s += v;
                }
                d += v * yi;
            }
            *xm = s * inv_n;
            *xy = d * inv_n;
        }
    }

    (x_mean, xty)
}

/// Compute shift-invariant weighted column means with exact constant-column preservation
/// (including non-dyadic constants such as `1.0 / 3.0`).
fn compute_accurate_col_means(x: MatRef<'_, f64>, w_tilde: Option<&[f64]>) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let mut means = vec![0.0_f64; p];
    let mut col_buf = Vec::new();

    for (j, mean_slot) in means.iter_mut().enumerate() {
        let col_slice: &[f64] = if let Some((data, col_stride)) = x.try_strided_col_major() {
            let start = j * col_stride;
            &data[start..start + n]
        } else {
            col_buf.resize(n, 0.0);
            for (i, dst) in col_buf.iter_mut().enumerate() {
                *dst = x[(i, j)];
            }
            &col_buf
        };
        *mean_slot = compute_accurate_mean_slice(col_slice, w_tilde)?;
    }
    Ok(means)
}

/// Materialize doubly-centered $X_c = X - \mathbf{1}(\bar{x}_w + \bar{x}_{w,\text{lo}})^\top$
/// (preserving row/column layout) and compute centered $X_c^\top \operatorname{diag}(\tilde{w}) y_c$.
///
/// The second-pass residual-mean correction eliminates floating-point rounding of large column
/// means (such as $+10^7$ shifts) while preserving exact zero columns for constant features.
fn build_centered_x_and_xty(
    x: MatRef<'_, f64>,
    x_mean: &[f64],
    y_eff: &[f64],
    w_tilde: Option<&[f64]>,
) -> SoResult<Option<CenteredDesign>> {
    let n = x.nrows();
    let p = x.ncols();
    let inv_n = 1.0 / (n as f64);
    let mut x_mean_lo = vec![0.0_f64; p];
    let mut xty = vec![0.0_f64; p];

    let wy_buf: Option<Vec<f64>> =
        w_tilde.map(|wt| wt.iter().zip(y_eff.iter()).map(|(&w, &y)| w * y).collect());
    let y_scale = wy_buf.as_deref().unwrap_or(y_eff);

    let x_c = if x.try_strided_col_major().is_none()
        && let Some((src, row_stride)) = x.try_strided_row_major()
    {
        let mut xc = Mat::<f64>::try_zeros_row_major(n, p).map_err(so_linalg::map_error)?;
        if let Some(dst) = xc.try_as_row_major_slice_mut() {
            if let Some(wt) = w_tilde {
                for (i, (&wi, dst_row)) in wt.iter().zip(dst.chunks_exact_mut(p)).enumerate() {
                    let src_row = &src[i * row_stride..i * row_stride + p];
                    for (((d_slot, lo_slot), &v), &mu) in dst_row
                        .iter_mut()
                        .zip(x_mean_lo.iter_mut())
                        .zip(src_row.iter())
                        .zip(x_mean.iter())
                    {
                        let c = v - mu;
                        if !c.is_finite() {
                            return Ok(None);
                        }
                        *d_slot = c;
                        *lo_slot += wi * c;
                    }
                }
            } else {
                for (i, dst_row) in dst.chunks_exact_mut(p).enumerate() {
                    let src_row = &src[i * row_stride..i * row_stride + p];
                    for (((d_slot, lo_slot), &v), &mu) in dst_row
                        .iter_mut()
                        .zip(x_mean_lo.iter_mut())
                        .zip(src_row.iter())
                        .zip(x_mean.iter())
                    {
                        let c = v - mu;
                        if !c.is_finite() {
                            return Ok(None);
                        }
                        *d_slot = c;
                        *lo_slot += c;
                    }
                }
                scal(inv_n, &mut x_mean_lo);
            }
            if x_mean_lo.iter().any(|v| !v.is_finite()) {
                return Ok(None);
            }
            for (&yi, dst_row) in y_scale.iter().zip(dst.chunks_exact_mut(p)) {
                for ((d_slot, xy_slot), &mu_lo) in
                    dst_row.iter_mut().zip(xty.iter_mut()).zip(x_mean_lo.iter())
                {
                    let c = *d_slot - mu_lo;
                    if !c.is_finite() {
                        return Ok(None);
                    }
                    *d_slot = c;
                    *xy_slot += c * yi;
                }
            }
        }
        xc
    } else {
        let mut xc = Mat::<f64>::try_zeros(n, p).map_err(so_linalg::map_error)?;
        if let Some(dst) = xc.try_as_col_major_slice_mut() {
            for (j, (((dst_col, xy_slot), lo_slot), &mu)) in dst
                .chunks_exact_mut(n)
                .zip(xty.iter_mut())
                .zip(x_mean_lo.iter_mut())
                .zip(x_mean.iter())
                .enumerate()
            {
                if let Some((src, col_stride)) = x.try_strided_col_major() {
                    let src_col = &src[j * col_stride..j * col_stride + n];
                    for (d_slot, &v) in dst_col.iter_mut().zip(src_col.iter()) {
                        let c = v - mu;
                        if !c.is_finite() {
                            return Ok(None);
                        }
                        *d_slot = c;
                    }
                } else {
                    for (i, d_slot) in dst_col.iter_mut().enumerate() {
                        let c = x[(i, j)] - mu;
                        if !c.is_finite() {
                            return Ok(None);
                        }
                        *d_slot = c;
                    }
                }
                let mu_lo = weighted_mean_slice(dst_col, w_tilde, inv_n)?;
                if !mu_lo.is_finite() {
                    return Ok(None);
                }
                *lo_slot = mu_lo;
                let mut d = 0.0_f64;
                if mu_lo != 0.0 {
                    for (d_slot, &yi) in dst_col.iter_mut().zip(y_scale.iter()) {
                        let c = *d_slot - mu_lo;
                        if !c.is_finite() {
                            return Ok(None);
                        }
                        *d_slot = c;
                        d += c * yi;
                    }
                } else {
                    for (&c, &yi) in dst_col.iter().zip(y_scale.iter()) {
                        d += c * yi;
                    }
                }
                *xy_slot = d;
            }
        }
        xc
    };

    if w_tilde.is_none() {
        scal(inv_n, &mut xty);
    }
    if xty.iter().any(|v| !v.is_finite()) {
        return Ok(None);
    }
    Ok(Some(CenteredDesign {
        x_c,
        x_mean_lo,
        xty,
    }))
}

/// Attempt to construct a scale-safe, shift-invariant $p \times p$ weighted Gram problem.
///
/// Returns `Ok(None)` on extreme scales where forming $X^\top X$ risks overflow/underflow so
/// callers fall back cleanly to the direct residual-update solver with exact replay.
fn try_build_raw_gram_problem<'a>(
    x: MatRef<'a, f64>,
    y: &'a [f64],
    w_tilde: Option<&[f64]>,
    config: &'a CoordinateDescentConfig,
) -> SoResult<Option<RawGramProblem<'a>>> {
    let n = x.nrows();
    let p = x.ncols();
    let inv_n = 1.0 / (n as f64);

    let y_max = inf_norm(y);
    if y_max > 1e120 || (y_max > 0.0 && y_max < 1e-120) {
        return Ok(None);
    }
    if let Some(wt) = w_tilde
        && wt.iter().any(|&wi| wi > 0.0 && wi < 1e-120)
    {
        return Ok(None);
    }

    let y_mean = if config.fit_intercept {
        compute_accurate_mean_slice(y, w_tilde)?
    } else {
        0.0
    };
    if !y_mean.is_finite() {
        return Ok(None);
    }

    let mut y_c_buf = Vec::new();
    let mut y_mean_lo = 0.0_f64;
    let mut y_eff_mean = 0.0_f64;
    let y_ss = if config.fit_intercept {
        y_c_buf.resize(n, 0.0);
        let mut ss = 0.0_f64;
        if let Some(wt) = w_tilde {
            for ((dst, &yi), &wi) in y_c_buf.iter_mut().zip(y.iter()).zip(wt.iter()) {
                let yc = yi - y_mean;
                *dst = yc;
                y_eff_mean += wi * yc;
                ss += (wi * yc) * yc;
            }
        } else {
            let mut sum_yc = 0.0_f64;
            for (dst, &yi) in y_c_buf.iter_mut().zip(y.iter()) {
                let yc = yi - y_mean;
                *dst = yc;
                sum_yc += yc;
                ss += yc * yc;
            }
            y_eff_mean = sum_yc * inv_n;
            ss *= inv_n;
        }
        if y_eff_mean != 0.0 && y_mean * y_mean > ss {
            let y_corr = weighted_mean_slice(&y_c_buf, w_tilde, inv_n)?;
            if y_corr != 0.0 && y_corr.is_finite() {
                y_mean_lo = y_corr;
                let mut ss2 = 0.0_f64;
                if let Some(wt) = w_tilde {
                    for (dst, &wi) in y_c_buf.iter_mut().zip(wt.iter()) {
                        *dst -= y_corr;
                        ss2 += (wi * *dst) * *dst;
                    }
                } else {
                    for dst in &mut y_c_buf {
                        *dst -= y_corr;
                        ss2 += *dst * *dst;
                    }
                    ss2 *= inv_n;
                }
                ss = ss2;
                y_eff_mean = 0.0;
            }
        }
        ss
    } else if let Some(wt) = w_tilde {
        fast_weighted_dot(y, y, wt)?
    } else {
        vec_dot(y, y)? * inv_n
    };
    if !y_ss.is_finite() || y_ss > 1e240 {
        return Ok(None);
    }

    let y_eff: &[f64] = if config.fit_intercept { &y_c_buf } else { y };
    let (mut x_mean, mut xty) = scan_x_mean_and_xty(x, y_eff, w_tilde, config.fit_intercept);
    if config.fit_intercept && y_eff_mean != 0.0 {
        for (xy, &xm) in xty.iter_mut().zip(x_mean.iter()) {
            *xy -= xm * y_eff_mean;
        }
    }
    if x_mean.iter().any(|v| !v.is_finite()) || xty.iter().any(|v| !v.is_finite()) {
        validate_finite_mat("x", x)?;
        return Ok(None);
    }
    if x_mean.iter().any(|v| v.abs() > 1e120) || xty.iter().any(|v| v.abs() > 1e240) {
        return Ok(None);
    }

    let mut a_mat = match w_tilde {
        Some(wt) => match gram_xtwx(x, wt) {
            Ok(g) => g,
            Err(SoError::NumericalInstability(_)) => return Ok(None),
            Err(e) => return Err(e),
        },
        None => match gram_xtx(x) {
            Ok(g) => g,
            Err(SoError::NumericalInstability(_)) => return Ok(None),
            Err(e) => return Err(e),
        },
    };
    let gram_scale = if w_tilde.is_none() { inv_n } else { 1.0 };

    let mut needs_explicit_centering = false;
    for j in 0..p {
        let g_jj = a_mat[(j, j)] * gram_scale;
        if !g_jj.is_finite() || g_jj > 1e240 {
            return Ok(None);
        }
        if g_jj == 0.0 && (x_mean[j] != 0.0 || xty[j] != 0.0) {
            return Ok(None);
        }
        if g_jj > 0.0 && g_jj < 1e-240 {
            return Ok(None);
        }
        if config.fit_intercept {
            let mu = x_mean[j];
            if mu * mu > 0.5 * g_jj {
                needs_explicit_centering = true;
            }
        }
    }

    let mut x_mean_lo = Vec::new();
    let mut centered_x = None;
    if needs_explicit_centering {
        x_mean = compute_accurate_col_means(x, w_tilde)?;
        if x_mean.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        let Some(centered) = build_centered_x_and_xty(x, &x_mean, y_eff, w_tilde)? else {
            return Ok(None);
        };
        xty = centered.xty;
        x_mean_lo = centered.x_mean_lo;
        a_mat = match w_tilde {
            Some(wt) => match gram_xtwx(centered.x_c.as_ref(), wt) {
                Ok(g) => g,
                Err(SoError::NumericalInstability(_)) => return Ok(None),
                Err(e) => return Err(e),
            },
            None => {
                let mut g = match gram_xtx(centered.x_c.as_ref()) {
                    Ok(g) => g,
                    Err(SoError::NumericalInstability(_)) => return Ok(None),
                    Err(e) => return Err(e),
                };
                mat_scal_in_place(inv_n, g.as_mut())?;
                g
            }
        };
        for j in 0..p {
            let a_jj = a_mat[(j, j)];
            if !a_jj.is_finite() || a_jj > 1e240 || (a_jj > 0.0 && a_jj < 1e-240) {
                return Ok(None);
            }
        }
        centered_x = Some(centered.x_c);
    } else if config.fit_intercept {
        match syr_into(gram_scale, a_mat.as_mut(), -1.0, &x_mean) {
            Ok(()) => {}
            Err(SoError::NumericalInstability(_)) => return Ok(None),
            Err(e) => return Err(e),
        }
    } else if w_tilde.is_none() {
        mat_scal_in_place(inv_n, a_mat.as_mut())?;
    }

    let a_diag: Vec<f64> = (0..p).map(|j| a_mat[(j, j)].max(0.0)).collect();
    let gamma = config
        .penalty_factors
        .clone()
        .unwrap_or_else(|| vec![1.0_f64; p]);

    Ok(Some(RawGramProblem {
        a_mat,
        a_diag,
        b_vec: xty,
        x_mean,
        x_mean_lo,
        y_mean,
        y_mean_lo,
        y_ss,
        y_c: y_c_buf,
        centered_x,
        gamma,
        n,
        config,
    }))
}

fn compute_exact_mse(
    raw: RawDataRef<'_>,
    gram_prob: &RawGramProblem<'_>,
    coef: &[f64],
) -> SoResult<f64> {
    let n = raw.x.nrows();
    let fit_intercept = gram_prob.config.fit_intercept;
    let mut resid = if fit_intercept && gram_prob.y_c.len() == n {
        gram_prob.y_c.clone()
    } else if fit_intercept {
        raw.y.iter().map(|&yi| yi - gram_prob.y_mean).collect()
    } else {
        raw.y.to_vec()
    };

    if fit_intercept && let Some(xc) = gram_prob.centered_x.as_ref() {
        let xm = xc.as_ref();
        if let Some((data, col_stride)) = xm.try_strided_col_major() {
            for (j, &bj) in coef.iter().enumerate() {
                if bj != 0.0 {
                    let start = j * col_stride;
                    axpy(-bj, &data[start..start + n], &mut resid)?;
                }
            }
        } else if let Some((data, row_stride)) = xm.try_strided_row_major() {
            let active: Vec<(usize, f64)> = coef
                .iter()
                .enumerate()
                .filter_map(|(j, &bj)| (bj != 0.0).then_some((j, bj)))
                .collect();
            if !active.is_empty() {
                let p = xm.ncols();
                for (i, r) in resid.iter_mut().enumerate() {
                    let row = &data[i * row_stride..i * row_stride + p];
                    let mut pred = 0.0_f64;
                    for &(j, bj) in &active {
                        pred += row[j] * bj;
                    }
                    *r -= pred;
                }
            }
        } else {
            for (i, r) in resid.iter_mut().enumerate() {
                let mut pred = 0.0_f64;
                for (j, &bj) in coef.iter().enumerate() {
                    if bj != 0.0 {
                        pred += xm[(i, j)] * bj;
                    }
                }
                *r -= pred;
            }
        }
        let inv_n = 1.0 / (n as f64);
        return Ok(0.5 * slice_weighted_dot(&resid, &resid, raw.w_tilde, inv_n, false)?);
    }

    if !fit_intercept && let Some((data, col_stride)) = raw.x.try_strided_col_major() {
        for (j, &bj) in coef.iter().enumerate() {
            if bj != 0.0 {
                let start = j * col_stride;
                axpy(-bj, &data[start..start + n], &mut resid)?;
            }
        }
    } else if let Some((data, col_stride)) = raw.x.try_strided_col_major() {
        for (j, (&bj, &mu_j)) in coef.iter().zip(gram_prob.x_mean.iter()).enumerate() {
            if bj != 0.0 {
                let col = &data[j * col_stride..j * col_stride + n];
                for (r, &xij) in resid.iter_mut().zip(col.iter()) {
                    *r -= bj * (xij - mu_j);
                }
            }
        }
    } else if let Some((data, row_stride)) = raw.x.try_strided_row_major() {
        let active: Vec<(usize, f64, f64)> = coef
            .iter()
            .zip(gram_prob.x_mean.iter())
            .enumerate()
            .filter_map(|(j, (&bj, &mu_j))| {
                (bj != 0.0).then_some((j, bj, if fit_intercept { mu_j } else { 0.0 }))
            })
            .collect();
        if !active.is_empty() {
            let p = raw.x.ncols();
            for (i, r) in resid.iter_mut().enumerate() {
                let row = &data[i * row_stride..i * row_stride + p];
                let mut pred = 0.0_f64;
                for &(j, bj, mu_j) in &active {
                    pred += (row[j] - mu_j) * bj;
                }
                *r -= pred;
            }
        }
    } else {
        for (i, r) in resid.iter_mut().enumerate() {
            let mut pred = 0.0_f64;
            for (j, (&bj, &mu_j)) in coef.iter().zip(gram_prob.x_mean.iter()).enumerate() {
                if bj != 0.0 {
                    let shift = if fit_intercept { mu_j } else { 0.0 };
                    pred += (raw.x[(i, j)] - shift) * bj;
                }
            }
            *r -= pred;
        }
    }

    let inv_n = 1.0 / (n as f64);
    Ok(0.5 * slice_weighted_dot(&resid, &resid, raw.w_tilde, inv_n, false)?)
}

/// Build the column-major doubly-centered $(X_c, y_c)$ store for residual-space KKT
/// certification and polishing without shift-induced cancellation or intercept coupling.
fn build_centered_polish_store<'a>(
    raw: RawDataRef<'a>,
    gram_prob: &'a RawGramProblem<'a>,
) -> SoResult<CenteredPolishStore<'a>> {
    let n = raw.x.nrows();
    let p = raw.x.ncols();
    let inv_n = 1.0 / (n as f64);

    let (x_c_store, x_mean, x_mean_lo) = if let Some(xc) = gram_prob.centered_x.as_ref() {
        let store = XColStore::from_mat_ref(xc.as_ref())?;
        let lo = if gram_prob.x_mean_lo.is_empty() {
            vec![0.0_f64; p]
        } else {
            gram_prob.x_mean_lo.clone()
        };
        (store, gram_prob.x_mean.clone(), lo)
    } else {
        validate_finite_mat("x", raw.x)?;
        let x_mean = compute_accurate_col_means(raw.x, raw.w_tilde)?;
        let mut x_c = copy_to_col_major(raw.x)?;
        let mut x_mean_lo = vec![0.0_f64; p];
        if let Some(dst) = x_c.try_as_col_major_slice_mut() {
            for ((col, &mu), lo_slot) in dst
                .chunks_exact_mut(n)
                .zip(x_mean.iter())
                .zip(x_mean_lo.iter_mut())
            {
                if mu != 0.0 {
                    for v in col.iter_mut() {
                        *v -= mu;
                    }
                }
                let mu_lo = weighted_mean_slice(col, raw.w_tilde, inv_n)?;
                if mu_lo != 0.0 && mu_lo.is_finite() {
                    for v in col.iter_mut() {
                        *v -= mu_lo;
                    }
                    *lo_slot = mu_lo;
                }
            }
        }
        (XColStore::Owned(x_c), x_mean, x_mean_lo)
    };

    let mut y_c = if gram_prob.y_c.len() == n {
        gram_prob.y_c.clone()
    } else {
        raw.y.iter().map(|&yi| yi - gram_prob.y_mean).collect()
    };
    let mut y_mean_lo = gram_prob.y_mean_lo;
    let y_corr = weighted_mean_slice(&y_c, raw.w_tilde, inv_n)?;
    if y_corr != 0.0 && y_corr.is_finite() {
        for v in &mut y_c {
            *v -= y_corr;
        }
        y_mean_lo += y_corr;
    }

    let y_max = inf_norm(&y_c);
    let w_tiny = raw
        .w_tilde
        .is_some_and(|wt| wt.iter().any(|&wi| wi > 0.0 && wi < 1e-120));
    let mut use_fast_dot = !w_tiny && (y_max == 0.0 || (1e-120..=1e120).contains(&y_max));

    let mut a_diag = vec![0.0_f64; p];
    let mut col_buf = Vec::new();
    for (j, slot) in a_diag.iter_mut().enumerate() {
        let diag = if let Some(col) = x_c_store.col_slice(j) {
            slice_weighted_dot(col, col, raw.w_tilde, inv_n, false)?
        } else {
            let xm = x_c_store.as_ref();
            col_buf.resize(n, 0.0);
            for (i, dst) in col_buf.iter_mut().enumerate() {
                *dst = xm[(i, j)];
            }
            slice_weighted_dot(&col_buf, &col_buf, raw.w_tilde, inv_n, false)?
        };
        if !diag.is_finite() || diag > 1e240 || (diag > 0.0 && diag < 1e-240) {
            use_fast_dot = false;
        }
        *slot = diag;
    }

    let mut config_no_int = gram_prob.config.clone();
    config_no_int.fit_intercept = false;

    Ok(CenteredPolishStore {
        x_c_store,
        y_c,
        x_mean,
        x_mean_lo,
        y_mean: gram_prob.y_mean,
        y_mean_lo,
        a_diag,
        gamma: gram_prob.gamma.clone(),
        inv_n,
        use_fast_dot,
        config_no_int,
    })
}

/// Verify KKT and, if needed, polish `coef` in residual space on a zero-intercept problem
/// (either centered `(X_c, y_c)` when `fit_intercept == true`, or raw `(X, y)` otherwise).
fn run_residual_polish(
    prob: &ElasticNetProblem<'_>,
    gram_prob: &RawGramProblem<'_>,
    coef: &mut [f64],
    g_loss: &mut [f64],
    lambda: f64,
    prior_iterations: usize,
) -> SoResult<(f64, f64, usize, bool)> {
    let mut state = ElasticNetState {
        intercept: 0.0,
        coef: coef.to_vec(),
        resid: vec![0.0_f64; prob.y.len()],
    };
    recompute_residual(prob, &mut state);
    let mut violators = Vec::new();
    let true_viol = check_kkt_all(prob, &state, lambda, &mut violators)?;
    if true_viol <= gram_prob.config.tol {
        let objective = compute_objective(prob, &state, lambda)?;
        return Ok((objective, true_viol, prior_iterations, true));
    }
    let rem_iter = gram_prob.config.max_iter.saturating_sub(prior_iterations);
    let (pol_viol, pol_iters, pol_conv) =
        solve_single_lambda_budget(prob, &mut state, lambda, None, rem_iter)?;
    coef.copy_from_slice(&state.coef);
    let view = gram_prob.as_view();
    recompute_gram_grad_view(&view, coef, g_loss);
    let objective = compute_objective(prob, &state, lambda)?;
    Ok((objective, pol_viol, prior_iterations + pol_iters, pol_conv))
}

/// Certify a Gram-CD step against an a posteriori Gram-to-residual gradient error bound,
/// lazily polishing in centered residual space (when `fit_intercept == true`) or raw residual
/// space (when `fit_intercept == false`) whenever collinearity or tight tolerances require it.
fn finalize_raw_gram_step<'a>(
    raw: RawDataRef<'a>,
    gram_prob: &'a RawGramProblem<'a>,
    polish_cache: &mut PolishCache<'a>,
    coef: &mut [f64],
    g_loss: &mut [f64],
    lambda: f64,
    gram_status: (f64, usize, bool),
) -> SoResult<GramStepOutcome> {
    let (max_viol, iterations, converged) = gram_status;

    let mut a_max_sqrt = 0.0_f64;
    let mut s_beta = 0.0_f64;
    for (&ad, &bj) in gram_prob.a_diag.iter().zip(coef.iter()) {
        let sd = ad.sqrt();
        if sd > a_max_sqrt {
            a_max_sqrt = sd;
        }
        if bj != 0.0 {
            s_beta += sd * bj.abs();
        }
    }
    let s_y = gram_prob.y_ss.sqrt();
    let eps_n = 16.0 * (gram_prob.n as f64).sqrt() * f64::EPSILON;
    let gram_grad_err_bound = eps_n * a_max_sqrt * (s_beta + s_y);

    let needs_residual_polish = iterations < gram_prob.config.max_iter
        && (!converged || max_viol + gram_grad_err_bound > gram_prob.config.tol);

    if needs_residual_polish {
        if gram_prob.config.fit_intercept {
            let store = match &mut polish_cache.centered {
                Some(store) => store,
                None => polish_cache
                    .centered
                    .insert(build_centered_polish_store(raw, gram_prob)?),
            };
            let centered_prob = store.as_problem(raw.w_tilde);
            let (objective, final_viol, total_iters, final_conv) =
                run_residual_polish(&centered_prob, gram_prob, coef, g_loss, lambda, iterations)?;
            let intercept = store.recover_intercept(coef)?;
            return Ok(GramStepOutcome {
                intercept,
                objective,
                max_kkt_violation: final_viol,
                iterations: total_iters,
                converged: final_conv,
            });
        }

        let direct_prob = match &mut polish_cache.uncentered {
            Some(prob) => prob,
            None => polish_cache
                .uncentered
                .insert(prepare_elastic_net_validated(
                    raw.x,
                    raw.y,
                    raw.w_tilde,
                    gram_prob.config,
                )?),
        };
        let (objective, final_viol, total_iters, final_conv) =
            run_residual_polish(direct_prob, gram_prob, coef, g_loss, lambda, iterations)?;
        return Ok(GramStepOutcome {
            intercept: 0.0,
            objective,
            max_kkt_violation: final_viol,
            iterations: total_iters,
            converged: final_conv,
        });
    }

    let intercept = gram_prob.recover_intercept(coef)?;
    let mut quad = 0.0_f64;
    for ((&bj, &gj), &bk) in coef.iter().zip(g_loss.iter()).zip(gram_prob.b_vec.iter()) {
        if bj != 0.0 {
            quad += 0.5 * bj * (gj - bk);
        }
    }
    let mse_gram = 0.5 * gram_prob.y_ss + quad;
    let mse_err_bound = eps_n * (gram_prob.y_ss + s_beta * s_beta);
    let mse = if s_beta == 0.0 || (mse_gram > 0.0 && mse_err_bound <= 1e-8 * mse_gram) {
        mse_gram.max(0.0)
    } else {
        compute_exact_mse(raw, gram_prob, coef)?
    };
    let alpha = gram_prob.config.alpha;
    let lam1 = lambda * alpha;
    let lam2 = lambda * (1.0 - alpha);
    let mut pen = 0.0_f64;
    for (&bj, &gj) in coef.iter().zip(gram_prob.gamma.iter()) {
        if bj != 0.0 {
            let (l1, l2) = effective_coord_penalties(lam1, lam2, gj);
            pen += l1 * bj.abs() + 0.5 * l2 * bj * bj;
        }
    }
    Ok(GramStepOutcome {
        intercept,
        objective: mse + pen,
        max_kkt_violation: max_viol,
        iterations,
        converged,
    })
}

fn solve_elastic_net_cd_direct_validated(
    x: MatRef<'_, f64>,
    y: &[f64],
    w_tilde: Option<&[f64]>,
    lambda: f64,
    config: &CoordinateDescentConfig,
) -> SoResult<ElasticNetResult> {
    let prob = prepare_elastic_net_validated(x, y, w_tilde, config)?;
    let intercept0 = if config.fit_intercept {
        weighted_mean_slice(y, prob.w_tilde, prob.inv_n)?
    } else {
        0.0
    };
    let resid0: Vec<f64> = y.iter().map(|&yi| yi - intercept0).collect();
    let mut state = ElasticNetState {
        intercept: intercept0,
        coef: vec![0.0_f64; x.ncols()],
        resid: resid0,
    };

    let (max_kkt_violation, iterations, converged) =
        solve_single_lambda(&prob, &mut state, lambda, None)?;
    let objective = compute_objective(&prob, &state, lambda)?;

    Ok(ElasticNetResult {
        intercept: state.intercept,
        coef: state.coef,
        lambda,
        objective,
        max_kkt_violation,
        iterations,
        converged,
    })
}

fn solve_elastic_net_path_direct_validated(
    x: MatRef<'_, f64>,
    y: &[f64],
    w_tilde: Option<&[f64]>,
    lambdas: &[f64],
    config: &CoordinateDescentConfig,
) -> SoResult<ElasticNetPathResult> {
    let prob = prepare_elastic_net_validated(x, y, w_tilde, config)?;
    let intercept0 = if config.fit_intercept {
        weighted_mean_slice(y, prob.w_tilde, prob.inv_n)?
    } else {
        0.0
    };
    let resid0: Vec<f64> = y.iter().map(|&yi| yi - intercept0).collect();
    let mut state = ElasticNetState {
        intercept: intercept0,
        coef: vec![0.0_f64; x.ncols()],
        resid: resid0,
    };

    let k = lambdas.len();
    let mut intercepts = Vec::with_capacity(k);
    let mut coefs = Vec::with_capacity(k);
    let mut objectives = Vec::with_capacity(k);
    let mut max_kkt_violations = Vec::with_capacity(k);
    let mut iterations = Vec::with_capacity(k);
    let mut converged = Vec::with_capacity(k);

    let mut lam_prev: Option<f64> = None;
    for &lam in lambdas {
        let (kkt, iters, conv) = solve_single_lambda(&prob, &mut state, lam, lam_prev)?;
        let obj = compute_objective(&prob, &state, lam)?;

        intercepts.push(state.intercept);
        coefs.push(state.coef.clone());
        objectives.push(obj);
        max_kkt_violations.push(kkt);
        iterations.push(iters);
        converged.push(conv);
        lam_prev = Some(lam);
    }

    Ok(ElasticNetPathResult {
        lambdas: lambdas.to_vec(),
        intercepts,
        coefs,
        objectives,
        max_kkt_violations,
        iterations,
        converged,
    })
}

/// Standardized design matrix and per-column centering/scaling statistics produced by
/// [`standardize_columns`].
#[derive(Debug, Clone)]
pub struct StandardizedColumns {
    /// Standardized $n \times p$ design matrix with zero-variance columns set to `0.0`.
    pub x: Mat<f64>,
    /// Weighted column means (`0.0` for all columns when `center == false`).
    pub means: Vec<f64>,
    /// Weighted population standard deviations (`0.0` for zero-variance columns).
    pub stds: Vec<f64>,
}

/// Standardize each column of design matrix `x` using optional non-negative sample `weights`.
///
/// When `center == true`, each column $j$ is shifted by its weighted mean
/// $\mu_j = \sum_i \tilde{w}_i x_{ij}$ (otherwise $\mu_j = 0$) and divided by its
/// overflow-safe weighted population standard deviation
/// $\sigma_j = \sqrt{\sum_i \tilde{w}_i (x_{ij} - \mu_j)^2}$ where
/// $\tilde{w}_i = w_i / \sum_k w_k$. Constant / zero-variance columns yield `stds[j] == 0.0`
/// and all-zero entries in column `j` of the returned matrix.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `x` is empty, any weight is negative, or weights sum
/// to zero; [`SoError::DimensionMismatch`] if `weights.len() != x.nrows()`;
/// [`SoError::NonFiniteInput`] if `x` or `weights` contains non-finite values; or
/// [`SoError::NumericalInstability`] if column statistics or standardized entries overflow.
pub fn standardize_columns(
    x: MatRef<'_, f64>,
    weights: Option<&[f64]>,
    center: bool,
) -> SoResult<StandardizedColumns> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "standardize_columns: design matrix must be non-empty, got {n}x{p}"
        )));
    }
    validate_finite_mat("x", x)?;
    let w_norm = normalize_weights(n, weights, "standardize_columns")?;

    let mut means = vec![0.0_f64; p];
    let mut stds = vec![0.0_f64; p];
    let mut x_std = Mat::<f64>::zeros(n, p);
    let mut col_buf = vec![0.0_f64; n];

    for j in 0..p {
        let mut active_min = f64::INFINITY;
        let mut active_max = f64::NEG_INFINITY;
        for (i, (&wi, dst)) in w_norm.iter().zip(col_buf.iter_mut()).enumerate() {
            let v = x[(i, j)];
            *dst = v;
            if wi > 0.0 {
                active_min = active_min.min(v);
                active_max = active_max.max(v);
            }
        }

        let mu = if center {
            if active_min == active_max {
                active_min
            } else {
                safe_compensated_dot(&w_norm, &col_buf)?
            }
        } else {
            0.0
        };
        if !mu.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "standardize_columns: non-finite column mean at column {j}"
            )));
        }
        means[j] = mu;

        if center && active_min == active_max {
            stds[j] = 0.0;
            continue;
        }

        if mu != 0.0 {
            for v in &mut col_buf {
                *v -= mu;
                if !v.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "standardize_columns: centered value overflowed at column {j}"
                    )));
                }
            }
        }

        let sd = weighted_l2_norm(&col_buf, &w_norm)?;
        if !sd.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "standardize_columns: non-finite standard deviation at column {j}"
            )));
        }
        stds[j] = sd;

        if sd > 0.0 {
            for (i, &val) in col_buf.iter().enumerate() {
                let scaled = val / sd;
                if !scaled.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "standardize_columns: standardized entry overflowed at ({i}, {j})"
                    )));
                }
                x_std[(i, j)] = scaled;
            }
        }
    }

    Ok(StandardizedColumns {
        x: x_std,
        means,
        stds,
    })
}

fn safe_compensated_dot(a: &[f64], b: &[f64]) -> SoResult<f64> {
    match compensated_dot(a, b) {
        Ok(v) => Ok(v),
        Err(SoError::NumericalInstability(msg)) => {
            let max_a = inf_norm(a);
            let max_b = inf_norm(b);
            let exp_bound = if max_a == 0.0 || max_b == 0.0 {
                i32::MIN
            } else {
                pow2_exponent(max_a)
                    .saturating_add(pow2_exponent(max_b))
                    .saturating_add(pow2_exponent((a.len() as f64).max(1.0)))
                    .saturating_add(3)
            };
            if exp_bound < 0 {
                Ok(0.0)
            } else {
                Err(SoError::NumericalInstability(msg))
            }
        }
        Err(e) => Err(e),
    }
}

fn safe_quad_form(v: &[f64], m: MatRef<'_, f64>) -> SoResult<f64> {
    match quad_form(v, m) {
        Ok(val) => Ok(val),
        Err(SoError::NumericalInstability(msg)) => {
            let max_v = inf_norm(v);
            let max_m = mat_max_abs(m)?;
            let exp_bound = if max_v == 0.0 || max_m == 0.0 {
                i32::MIN
            } else {
                pow2_exponent(max_v)
                    .saturating_mul(2)
                    .saturating_add(pow2_exponent(max_m))
                    .saturating_add(pow2_exponent((v.len() as f64).max(1.0)).saturating_mul(2))
                    .saturating_add(5)
            };
            if exp_bound < 0 {
                Ok(0.0)
            } else {
                Err(SoError::NumericalInstability(msg))
            }
        }
        Err(e) => Err(e),
    }
}

/// Map ElasticNet coefficients and intercept fitted on standardized columns back to the
/// original feature scale: $\beta_j \leftarrow \tilde{\beta}_j / \sigma_j$ (or `0.0` when
/// $\sigma_j == 0$) and $\beta_0 \leftarrow \tilde{\beta}_0 - \sum_j \mu_j \beta_j$ when
/// `fit_intercept == true`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `coef`, `means`, and `stds` differ in length;
/// [`SoError::NonFiniteInput`] if any input value is non-finite; [`SoError::InvalidInput`]
/// if any entry of `stds` is negative; or [`SoError::NumericalInstability`] if rescaling
/// overflows finite `f64`.
pub fn unscale_elastic_net(
    coef: &mut [f64],
    intercept: &mut f64,
    means: &[f64],
    stds: &[f64],
    fit_intercept: bool,
) -> SoResult<()> {
    let p = coef.len();
    if means.len() != p {
        return Err(SoError::DimensionMismatch {
            context: "unscale_elastic_net means".to_owned(),
            expected: p,
            actual: means.len(),
        });
    }
    if stds.len() != p {
        return Err(SoError::DimensionMismatch {
            context: "unscale_elastic_net stds".to_owned(),
            expected: p,
            actual: stds.len(),
        });
    }
    validate_finite_slice("coef", coef)?;
    validate_finite_slice("means", means)?;
    validate_finite_slice("stds", stds)?;
    if !intercept.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "intercept".to_owned(),
            index: 0,
        });
    }
    for (j, &sd) in stds.iter().enumerate() {
        if sd < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "unscale_elastic_net: stds[{j}] must be non-negative, got {sd}"
            )));
        }
    }

    let mut unscaled = vec![0.0_f64; p];
    for (j, ((dst, &c), &sd)) in unscaled
        .iter_mut()
        .zip(coef.iter())
        .zip(stds.iter())
        .enumerate()
    {
        if sd > 0.0 {
            let val = c / sd;
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "unscale_elastic_net: coefficient {j} overflowed during unscaling"
                )));
            }
            *dst = val;
        } else {
            *dst = 0.0;
        }
    }

    let new_intercept = if fit_intercept {
        let shift = safe_compensated_dot(means, &unscaled)?;
        let val = *intercept - shift;
        if !val.is_finite() {
            return Err(SoError::NumericalInstability(
                "unscale_elastic_net: intercept overflowed during unscaling".to_owned(),
            ));
        }
        val
    } else {
        *intercept
    };

    coef.copy_from_slice(&unscaled);
    *intercept = new_intercept;
    Ok(())
}

/// Compute the smallest penalty $\lambda_{\max}$ at which the exact Lasso/ElasticNet
/// solution satisfies $\hat{\beta} = 0$.
///
/// # Errors
///
/// Returns validation errors if `x`, `y`, `weights`, or `config` are invalid.
pub fn compute_lambda_max(
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: Option<&[f64]>,
    config: &CoordinateDescentConfig,
) -> SoResult<f64> {
    let (n, p, w_tilde) = validate_elastic_net_inputs(x, y, weights, config)?;
    validate_finite_mat("x", x)?;
    let inv_n = 1.0 / (n as f64);
    let y_bar = if config.fit_intercept {
        weighted_mean_slice(y, w_tilde.as_deref(), inv_n)?
    } else {
        0.0
    };
    let alpha_eff = if config.alpha > 0.0 {
        config.alpha
    } else {
        1e-3
    };
    let y_centered: Vec<f64> = y.iter().map(|&yi| yi - y_bar).collect();

    let mut lam_max = 0.0_f64;
    let mut col_buf = Vec::new();
    for j in 0..p {
        let gj = config.penalty_factors.as_ref().map_or(1.0, |pf| pf[j]);
        if gj <= 0.0 {
            continue;
        }
        let corr = if let Some((data, col_stride)) = x.try_strided_col_major() {
            let col = &data[j * col_stride..j * col_stride + n];
            slice_weighted_dot(col, &y_centered, w_tilde.as_deref(), inv_n, false)?
        } else {
            col_buf.resize(n, 0.0);
            for (i, dst) in col_buf.iter_mut().enumerate() {
                *dst = x[(i, j)];
            }
            slice_weighted_dot(&col_buf, &y_centered, w_tilde.as_deref(), inv_n, false)?
        };
        let num = if config.non_negative {
            corr.max(0.0)
        } else {
            corr.abs()
        };
        lam_max = lam_max.max(num / (alpha_eff * gj));
    }
    Ok(lam_max)
}

/// Solve weighted ElasticNet ($L_1 + L_2$) penalized least squares at a single penalty
/// `lambda` using active-set coordinate descent with exact KKT verification.
///
/// Automatically dispatches tall-skinny problems ($p \le 256$, $n \ge 2p$) onto BLAS-3
/// weighted Gram formation plus $O(p^2)$ covariance-update coordinate descent with
/// shift-invariant explicit centering and a posteriori residual verification/polishing,
/// falling back cleanly to column-contiguous direct residual-update CD for wide ($p \gg n$),
/// large-$p$, or extreme-scale inputs.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] if any input or configuration value is invalid.
pub fn solve_elastic_net_cd(
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: Option<&[f64]>,
    lambda: f64,
    config: &CoordinateDescentConfig,
) -> SoResult<ElasticNetResult> {
    validate_non_negative("lambda", lambda)?;
    let (n, p, w_tilde) = validate_elastic_net_inputs(x, y, weights, config)?;

    if p <= GRAM_SINGLE_MAX_P
        && n >= 2 * p
        && let Some(gram_prob) = try_build_raw_gram_problem(x, y, w_tilde.as_deref(), config)?
    {
        let view = gram_prob.as_view();
        let mut coef = vec![0.0_f64; p];
        let mut g_loss: Vec<f64> = gram_prob.b_vec.iter().map(|&bk| -bk).collect();
        let lam1 = lambda * config.alpha;
        let lam2 = lambda * (1.0 - config.alpha);
        let status = solve_gram_cd_core(&view, &mut coef, &mut g_loss, lam1, lam2, None);
        let raw = RawDataRef {
            x,
            y,
            w_tilde: w_tilde.as_deref(),
        };
        let mut polish_cache = PolishCache::default();
        let out = finalize_raw_gram_step(
            raw,
            &gram_prob,
            &mut polish_cache,
            &mut coef,
            &mut g_loss,
            lambda,
            status,
        )?;
        return Ok(ElasticNetResult {
            intercept: out.intercept,
            coef,
            lambda,
            objective: out.objective,
            max_kkt_violation: out.max_kkt_violation,
            iterations: out.iterations,
            converged: out.converged,
        });
    }

    solve_elastic_net_cd_direct_validated(x, y, w_tilde.as_deref(), lambda, config)
}

/// Solve a warm-started ElasticNet regularization path across `lambdas` using
/// Tibshirani sequential strong rules and exact KKT checks at every path point.
///
/// For maximum warm-start efficiency, pass `lambdas` in decreasing order
/// ($\lambda_0 \ge \lambda_1 \ge \dots \ge \lambda_{K-1} \ge 0$).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `lambdas` is empty or contains negative entries,
/// or validation errors from inputs/config.
pub fn solve_elastic_net_path(
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: Option<&[f64]>,
    lambdas: &[f64],
    config: &CoordinateDescentConfig,
) -> SoResult<ElasticNetPathResult> {
    if lambdas.is_empty() {
        return Err(SoError::InvalidInput(
            "solve_elastic_net_path: `lambdas` must be non-empty".to_owned(),
        ));
    }
    validate_finite_slice("lambdas", lambdas)?;
    for (idx, &lam) in lambdas.iter().enumerate() {
        if lam < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "solve_elastic_net_path: lambda[{idx}] must be non-negative, got {lam}"
            )));
        }
    }

    let (n, p, w_tilde) = validate_elastic_net_inputs(x, y, weights, config)?;
    let use_gram = (p <= GRAM_SINGLE_MAX_P && n >= 2 * p)
        || (lambdas.len() >= 2 && p <= GRAM_PATH_MAX_P && n >= p);

    if use_gram
        && let Some(gram_prob) = try_build_raw_gram_problem(x, y, w_tilde.as_deref(), config)?
    {
        let view = gram_prob.as_view();
        let mut coef = vec![0.0_f64; p];
        let mut g_loss: Vec<f64> = gram_prob.b_vec.iter().map(|&bk| -bk).collect();
        let k = lambdas.len();
        let mut intercepts = Vec::with_capacity(k);
        let mut coefs = Vec::with_capacity(k);
        let mut objectives = Vec::with_capacity(k);
        let mut max_kkt_violations = Vec::with_capacity(k);
        let mut iterations = Vec::with_capacity(k);
        let mut converged = Vec::with_capacity(k);

        let raw = RawDataRef {
            x,
            y,
            w_tilde: w_tilde.as_deref(),
        };
        let mut polish_cache = PolishCache::default();
        let mut lam_prev: Option<f64> = None;
        let alpha = config.alpha;
        for &lam in lambdas {
            let lam1 = lam * alpha;
            let lam2 = lam * (1.0 - alpha);
            let strong_thresh = lam_prev.and_then(|lp| {
                (alpha > 0.0 && lam > 0.0 && lp >= lam)
                    .then(|| (alpha * (lam + (lam - lp))).max(0.0))
            });
            let status =
                solve_gram_cd_core(&view, &mut coef, &mut g_loss, lam1, lam2, strong_thresh);
            let out = finalize_raw_gram_step(
                raw,
                &gram_prob,
                &mut polish_cache,
                &mut coef,
                &mut g_loss,
                lam,
                status,
            )?;

            intercepts.push(out.intercept);
            coefs.push(coef.clone());
            objectives.push(out.objective);
            max_kkt_violations.push(out.max_kkt_violation);
            iterations.push(out.iterations);
            converged.push(out.converged);
            lam_prev = Some(lam);
        }

        return Ok(ElasticNetPathResult {
            lambdas: lambdas.to_vec(),
            intercepts,
            coefs,
            objectives,
            max_kkt_violations,
            iterations,
            converged,
        });
    }

    solve_elastic_net_path_direct_validated(x, y, w_tilde.as_deref(), lambdas, config)
}

// ============================================================================
// Gram-Matrix Sufficient-Statistic ElasticNet Solvers (O(p^2) Walk-Forward / CV)
// ============================================================================

/// Sufficient statistics $(X^\top X, X^\top y, n)$ (centered or uncentered) for $O(p^2)$
/// Gram-matrix Ridge and ElasticNet fitting without materializing the $n \times p$ design matrix.
///
/// When `x_mean` and `y_mean` are both `Some`, `xtx` and `xty` are interpreted as centered
/// sufficient statistics ($G_c = X_c^\top X_c$, $c_c = X_c^\top y_c$) and the unpenalized
/// intercept is recovered via $\hat{\beta}_0 = \bar{y} - \bar{x}^\top \hat{\beta}$.
#[derive(Debug, Clone, Copy)]
pub struct GramSufficientStats<'a> {
    /// Symmetric $p \times p$ effective Gram matrix ($G_c = X_c^\top X_c$ when centered, else $X^\top X$).
    pub xtx: MatRef<'a, f64>,
    /// Length-$p$ effective cross-product vector ($c_c = X_c^\top y_c$ when centered, else $X^\top y$).
    pub xty: &'a [f64],
    /// Effective observation count $n \ge 1$.
    pub n: usize,
    /// Optional feature means $\bar{x} \in \mathbb{R}^p$ paired with `y_mean` for intercept recovery.
    pub x_mean: Option<&'a [f64]>,
    /// Optional response mean $\bar{y}$ paired with `x_mean`.
    pub y_mean: Option<f64>,
}

/// Validated, symmetrized, PSD-stabilized Gram matrix and its eigendecomposition produced by
/// [`GramSufficientStats::validate_psd`].
#[derive(Debug, Clone)]
pub struct ValidatedGram {
    /// Positive-semidefinite stabilized $p \times p$ Gram matrix $\bar{G}_{\text{PSD}}$.
    pub g_psd: Mat<f64>,
    /// Non-negative eigenvalues of $\bar{G}_{\text{PSD}}$ in ascending order.
    pub eigenvalues: Vec<f64>,
    /// Orthogonal eigenvector matrix $U$ ($p \times p$) such that $\bar{G}_{\text{PSD}} = U \operatorname{diag}(d) U^\top$.
    pub eigenvectors: Mat<f64>,
}

/// Center uncentered sufficient statistics $(X^\top X, X^\top y, \sum x_i, \sum y_i, n)$ into
/// centered `(G_c, c_c, x_mean, y_mean)` in $O(p^2)$ time for walk-forward / purged-CV updates.
///
/// Computes $\bar{x} = s_x / n$, $\bar{y} = s_y / n$,
/// $G_{c, ij} = \frac{1}{2}(G_{ij} + G_{ji}) - s_{x, i} \bar{x}_j$, and
/// $c_{c, j} = c_j - s_{x, j} \bar{y}$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `n == 0`, [`SoError::InvalidInput`] if
/// dimensions are empty or `xtx_uncentered` is asymmetric, [`SoError::DimensionMismatch`] on
/// shape mismatch, or [`SoError::NonFiniteInput`] / [`SoError::NumericalInstability`] on
/// non-finite values.
#[allow(
    clippy::type_complexity,
    reason = "Explicit 4-tuple (G_c, c_c, x_mean, y_mean) return avoids an extra wrapper type"
)]
pub fn center_gram_sufficient_stats(
    xtx_uncentered: MatRef<'_, f64>,
    xty_uncentered: &[f64],
    sum_x: &[f64],
    sum_y: f64,
    n: usize,
) -> SoResult<(Mat<f64>, Vec<f64>, Vec<f64>, f64)> {
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: "center_gram_sufficient_stats".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let p = xtx_uncentered.nrows();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "center_gram_sufficient_stats: Gram matrix must be non-empty".to_owned(),
        ));
    }
    if xtx_uncentered.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "center_gram_sufficient_stats xtx_uncentered".to_owned(),
            expected: p,
            actual: xtx_uncentered.ncols(),
        });
    }
    if xty_uncentered.len() != p {
        return Err(SoError::DimensionMismatch {
            context: "center_gram_sufficient_stats xty_uncentered".to_owned(),
            expected: p,
            actual: xty_uncentered.len(),
        });
    }
    if sum_x.len() != p {
        return Err(SoError::DimensionMismatch {
            context: "center_gram_sufficient_stats sum_x".to_owned(),
            expected: p,
            actual: sum_x.len(),
        });
    }
    validate_finite_mat("xtx_uncentered", xtx_uncentered)?;
    validate_finite_slice("xty_uncentered", xty_uncentered)?;
    validate_finite_slice("sum_x", sum_x)?;
    if !sum_y.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "sum_y".to_owned(),
            index: 0,
        });
    }

    let nf = n as f64;
    let x_mean: Vec<f64> = sum_x.iter().map(|&sx| sx / nf).collect();
    let y_mean = sum_y / nf;
    if !y_mean.is_finite() || x_mean.iter().any(|v| !v.is_finite()) {
        return Err(SoError::NumericalInstability(
            "center_gram_sufficient_stats: non-finite mean".to_owned(),
        ));
    }

    let g_max = mat_max_abs(xtx_uncentered)?;
    let asym_tol = 1e-8 * g_max;
    let max_asym = match max_asymmetry(xtx_uncentered) {
        Ok(v) => v,
        Err(SoError::NumericalInstability(_)) => f64::INFINITY,
        Err(e) => return Err(e),
    };
    if max_asym > asym_tol {
        return Err(SoError::InvalidInput(format!(
            "center_gram_sufficient_stats: xtx_uncentered is not symmetric (max_diff={max_asym:.3e} > tol={asym_tol:.3e})"
        )));
    }
    let mut g_c = xtx_uncentered.to_owned_mat();
    symmetrize(&mut g_c)?;
    syr_into(1.0, g_c.as_mut(), -nf, &x_mean)?;

    // Snap benign negative rounding jitter on constant non-dyadic columns (e.g. [1/3; n])
    // to exact zero while rejecting true negative diagonals with NumericalInstability.
    let g_diag_max = (0..p)
        .map(|i| xtx_uncentered[(i, i)].abs())
        .fold(0.0_f64, f64::max);
    let tol_factor = 64.0 * nf * f64::EPSILON;
    let mut snapped_zero = vec![false; p];
    for i in 0..p {
        let g_ii_abs = xtx_uncentered[(i, i)].abs();
        let diag_val = g_c[(i, i)];
        if !diag_val.is_finite() {
            return Err(SoError::NumericalInstability(
                "center_gram_sufficient_stats: centered sufficient statistics overflowed"
                    .to_owned(),
            ));
        }
        if diag_val.abs() <= tol_factor * g_ii_abs {
            g_c[(i, i)] = 0.0;
            snapped_zero[i] = true;
        } else if diag_val < -1e-8 * g_diag_max {
            return Err(SoError::NumericalInstability(format!(
                "center_gram_sufficient_stats: negative centered diagonal g_c[{i},{i}]={diag_val:.3e} (scale={g_diag_max:.3e})"
            )));
        }
    }
    for (i, &is_zero) in snapped_zero.iter().enumerate() {
        if !is_zero {
            continue;
        }
        let g_ii_sqrt = xtx_uncentered[(i, i)].abs().sqrt();
        for j in 0..p {
            if i == j {
                continue;
            }
            let bound = tol_factor * g_ii_sqrt * xtx_uncentered[(j, j)].abs().sqrt();
            if g_c[(i, j)].abs() <= bound {
                g_c[(i, j)] = 0.0;
                g_c[(j, i)] = 0.0;
            }
        }
    }

    let c_c: Vec<f64> = xty_uncentered
        .iter()
        .zip(sum_x.iter())
        .map(|(&xy, &sx)| xy - sx * y_mean)
        .collect();

    if so_linalg::validate_finite_mat("g_c", g_c.as_ref()).is_err()
        || c_c.iter().any(|v| !v.is_finite())
    {
        return Err(SoError::NumericalInstability(
            "center_gram_sufficient_stats: centered sufficient statistics overflowed".to_owned(),
        ));
    }
    Ok((g_c, c_c, x_mean, y_mean))
}

struct CenteredMseRef<'a> {
    m_xx: MatRef<'a, f64>,
    m_xy: &'a [f64],
    m_yy: f64,
    x_mean: &'a [f64],
    x_mean_comp: Option<&'a [f64]>,
    y_mean: f64,
    y_mean_comp: f64,
    n: usize,
}

fn eval_centered_gram_mse(
    view: &CenteredMseRef<'_>,
    coef: &[f64],
    intercept: f64,
    context: &str,
) -> SoResult<f64> {
    if view.n == 0 {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let p = view.x_mean.len();
    if coef.len() != p {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} coef"),
            expected: p,
            actual: coef.len(),
        });
    }
    validate_finite_slice("coef", coef)?;
    if !intercept.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "intercept".to_owned(),
            index: 0,
        });
    }

    let mxy_b = safe_compensated_dot(view.m_xy, coef)?;
    let b_mxx_b = safe_quad_form(coef, view.m_xx)?;
    let q_c = view.m_yy - 2.0 * mxy_b + b_mxx_b;
    let q_scale = view.m_yy.abs() + 2.0 * mxy_b.abs() + b_mxx_b.abs();

    // Evaluate delta0 = (y_mean + y_mean_comp) - intercept - sum_j (x_mean[j] + x_mean_comp[j]) * coef[j]
    // in 106-bit double-double precision to preserve shift invariance under large offsets (+1e8).
    let ((mut d_hi, mut d_lo), _) =
        dd_add_with_err(view.y_mean, view.y_mean_comp, -intercept, 0.0)?;
    for (j, (&xm, &bj)) in view.x_mean.iter().zip(coef.iter()).enumerate() {
        let xmc = view.x_mean_comp.map_or(0.0, |c| c[j]);
        let (p_hi, p_lo1) = two_prod(xm, bj);
        let p_lo = p_lo1 + xmc * bj;
        if !p_hi.is_finite() || !p_lo.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "{context}: intercept residual overflowed finite f64"
            )));
        }
        let ((nh, nl), _) = dd_add_with_err(d_hi, d_lo, -p_hi, -p_lo)?;
        d_hi = nh;
        d_lo = nl;
    }
    let delta0 = d_hi + d_lo;
    if !q_c.is_finite()
        || !delta0.is_finite()
        || (q_scale > 0.0 && q_c < -1e-8 * q_scale)
        || (q_scale == 0.0 && q_c < 0.0)
    {
        return Err(SoError::NumericalInstability(format!(
            "{context}: centered quadratic form is non-finite or significantly negative (q_c={q_c:.3e})"
        )));
    }

    let mse = q_c.max(0.0) / (view.n as f64) + delta0 * delta0;
    if !mse.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{context}: MSE overflowed finite f64"
        )));
    }
    Ok(mse)
}

/// Owned centered sufficient statistics produced by [`GramAccumulator::center`].
///
/// Separates finalized centered sufficient statistics from mutable row accumulation so
/// post-centering row insertion is prevented at compile time.
#[derive(Debug, Clone)]
pub struct CenteredGramStats {
    /// Centered $p \times p$ Gram matrix $M_{xx} = X_c^\top X_c$.
    pub xtx_c: Mat<f64>,
    /// Centered length-$p$ cross-product vector $M_{xy} = X_c^\top y_c$.
    pub xty_c: Vec<f64>,
    /// Feature means $\bar{x} \in \mathbb{R}^p$.
    pub x_mean: Vec<f64>,
    /// Response mean $\bar{y}$.
    pub y_mean: f64,
    /// Centered response sum of squares $M_{yy} = \sum_{i=1}^n (y_i - \bar{y})^2$.
    pub y_ss: f64,
    /// Observation count $n \ge 1$.
    pub n: usize,
}

impl CenteredGramStats {
    /// Borrow centered sufficient statistics as a [`GramSufficientStats`] view for
    /// [`solve_elastic_net_gram_cd`] / [`solve_elastic_net_gram_path`].
    #[must_use]
    pub fn as_stats(&self) -> GramSufficientStats<'_> {
        GramSufficientStats {
            xtx: self.xtx_c.as_ref(),
            xty: &self.xty_c,
            n: self.n,
            x_mean: Some(&self.x_mean),
            y_mean: Some(self.y_mean),
        }
    }

    /// Evaluate the shift-invariant mean squared error
    /// $\frac{1}{n}\sum_{i=1}^n (y_i - \beta_0 - x_i^\top \beta)^2$ in $O(p^2)$ time.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], or [`SoError::NumericalInstability`].
    pub fn mse(&self, coef: &[f64], intercept: f64) -> SoResult<f64> {
        let view = CenteredMseRef {
            m_xx: self.xtx_c.as_ref(),
            m_xy: &self.xty_c,
            m_yy: self.y_ss,
            x_mean: &self.x_mean,
            x_mean_comp: None,
            y_mean: self.y_mean,
            y_mean_comp: 0.0,
            n: self.n,
        };
        eval_centered_gram_mse(&view, coef, intercept, "CenteredGramStats::mse")
    }
}

/// Additive-only owned sufficient-statistic accumulator maintaining both uncentered
/// $(X^\top X, X^\top y)$ and Chan–Golub–LeVeque (1979) centered co-moments
/// $(\bar{x}, \bar{y}, M_{xx}, M_{xy}, M_{yy}, n)$ with manifest PSD preservation.
#[derive(Debug, Clone)]
pub struct GramAccumulator {
    p: usize,
    n: usize,
    xtx: Mat<f64>,
    xty: Vec<f64>,
    mean_x: Vec<f64>,
    mean_x_comp: Vec<f64>,
    mean_y: f64,
    mean_y_comp: f64,
    m_xx: Mat<f64>,
    m_xy: Vec<f64>,
    m_yy: f64,
}

impl GramAccumulator {
    /// Construct an empty `p`-feature accumulator (`n == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `p == 0`.
    pub fn zeros(p: usize) -> SoResult<Self> {
        if p == 0 {
            return Err(SoError::InvalidInput(
                "GramAccumulator::zeros: feature dimension p must be at least 1".to_owned(),
            ));
        }
        Ok(Self {
            p,
            n: 0,
            xtx: Mat::zeros(p, p),
            xty: vec![0.0_f64; p],
            mean_x: vec![0.0_f64; p],
            mean_x_comp: vec![0.0_f64; p],
            mean_y: 0.0,
            mean_y_comp: 0.0,
            m_xx: Mat::zeros(p, p),
            m_xy: vec![0.0_f64; p],
            m_yy: 0.0,
        })
    }

    /// Number of accumulated observations $n$.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Number of features $p$.
    #[must_use]
    pub const fn p(&self) -> usize {
        self.p
    }

    /// Accumulate one observation `(x, y)` using symmetric rank-1 Chan–Golub–LeVeque updates.
    ///
    /// Atomic on failure: if validation fails or any intermediate overflows `f64::MAX`,
    /// `self` is left completely unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.len() != self.p()`,
    /// [`SoError::NonFiniteInput`] if `x` or `y` is non-finite, or
    /// [`SoError::NumericalInstability`] on arithmetic overflow.
    pub fn add_row(&mut self, x: &[f64], y: f64) -> SoResult<()> {
        if x.len() != self.p {
            return Err(SoError::DimensionMismatch {
                context: "GramAccumulator::add_row x".to_owned(),
                expected: self.p,
                actual: x.len(),
            });
        }
        validate_finite_slice("x", x)?;
        if !y.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "y".to_owned(),
                index: 0,
            });
        }
        let n_new = self.n.checked_add(1).ok_or_else(|| {
            SoError::NumericalInstability("GramAccumulator::add_row count overflowed".to_owned())
        })?;

        let mut new_xtx = self.xtx.clone();
        syr_into(1.0, new_xtx.as_mut(), 1.0, x).map_err(|_| {
            SoError::NumericalInstability("GramAccumulator::add_row xtx overflowed".to_owned())
        })?;
        let mut new_xty = self.xty.clone();
        for (dst, &xi) in new_xty.iter_mut().zip(x.iter()) {
            *dst += xi * y;
            if !dst.is_finite() {
                return Err(SoError::NumericalInstability(
                    "GramAccumulator::add_row xty overflowed".to_owned(),
                ));
            }
        }

        if self.n == 0 {
            if validate_finite_mat("xtx", new_xtx.as_ref()).is_err() {
                return Err(SoError::NumericalInstability(
                    "GramAccumulator::add_row xtx overflowed".to_owned(),
                ));
            }
            self.n = 1;
            self.xtx = new_xtx;
            self.xty = new_xty;
            self.mean_x.copy_from_slice(x);
            self.mean_x_comp.fill(0.0);
            self.mean_y = y;
            self.mean_y_comp = 0.0;
            return Ok(());
        }

        let nf_new = n_new as f64;
        let w = (self.n as f64) / nf_new;
        let mut dx = vec![0.0_f64; self.p];
        let mut new_mean_x = vec![0.0_f64; self.p];
        let mut new_mean_x_comp = vec![0.0_f64; self.p];
        for (((d_slot, m_slot), mc_slot), (&xi, (&mx, &mxc))) in dx
            .iter_mut()
            .zip(new_mean_x.iter_mut())
            .zip(new_mean_x_comp.iter_mut())
            .zip(
                x.iter()
                    .zip(self.mean_x.iter().zip(self.mean_x_comp.iter())),
            )
        {
            let d = (xi - mx) - mxc;
            let (m_hi, e1) = two_sum(mx, d / nf_new);
            let (m_norm, mc_norm) = two_sum(m_hi, mxc + e1);
            if !d.is_finite() || !m_norm.is_finite() || !mc_norm.is_finite() {
                return Err(SoError::NumericalInstability(
                    "GramAccumulator::add_row mean update overflowed".to_owned(),
                ));
            }
            *d_slot = d;
            *m_slot = m_norm;
            *mc_slot = mc_norm;
        }
        let dy = (y - self.mean_y) - self.mean_y_comp;
        let (my_hi, ey1) = two_sum(self.mean_y, dy / nf_new);
        let (new_mean_y, new_mean_y_comp) = two_sum(my_hi, self.mean_y_comp + ey1);
        let new_m_yy = self.m_yy + w * dy * dy;
        if !dy.is_finite()
            || !new_mean_y.is_finite()
            || !new_mean_y_comp.is_finite()
            || !new_m_yy.is_finite()
        {
            return Err(SoError::NumericalInstability(
                "GramAccumulator::add_row response moment overflowed".to_owned(),
            ));
        }

        let mut new_m_xx = self.m_xx.clone();
        syr_into(1.0, new_m_xx.as_mut(), w, &dx).map_err(|_| {
            SoError::NumericalInstability("GramAccumulator::add_row m_xx overflowed".to_owned())
        })?;
        let mut new_m_xy = self.m_xy.clone();
        for (dst, &dxi) in new_m_xy.iter_mut().zip(dx.iter()) {
            *dst += w * dxi * dy;
            if !dst.is_finite() {
                return Err(SoError::NumericalInstability(
                    "GramAccumulator::add_row m_xy overflowed".to_owned(),
                ));
            }
        }
        if validate_finite_mat("xtx", new_xtx.as_ref()).is_err()
            || validate_finite_mat("m_xx", new_m_xx.as_ref()).is_err()
        {
            return Err(SoError::NumericalInstability(
                "GramAccumulator::add_row matrix moment overflowed".to_owned(),
            ));
        }

        self.n = n_new;
        self.xtx = new_xtx;
        self.xty = new_xty;
        self.mean_x = new_mean_x;
        self.mean_x_comp = new_mean_x_comp;
        self.mean_y = new_mean_y;
        self.mean_y_comp = new_mean_y_comp;
        self.m_xx = new_m_xx;
        self.m_xy = new_m_xy;
        self.m_yy = new_m_yy;
        Ok(())
    }

    /// Merge another accumulator into `self` using exact Chan–Golub–LeVeque parallel merging.
    ///
    /// Atomic on failure: if dimensions differ or any merged entry overflows `f64::MAX`,
    /// `self` is left completely unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `self.p() != other.p()`, or
    /// [`SoError::NumericalInstability`] on arithmetic overflow.
    pub fn add_assign(&mut self, other: &Self) -> SoResult<()> {
        if self.p != other.p {
            return Err(SoError::DimensionMismatch {
                context: "GramAccumulator::add_assign".to_owned(),
                expected: self.p,
                actual: other.p,
            });
        }
        if other.n == 0 {
            return Ok(());
        }
        if self.n == 0 {
            *self = other.clone();
            return Ok(());
        }

        let n_a = self.n.checked_add(other.n).ok_or_else(|| {
            SoError::NumericalInstability("GramAccumulator::add_assign count overflowed".to_owned())
        })?;
        let n_b = self.n as f64;
        let n_c = other.n as f64;
        let n_af = n_a as f64;
        let frac_c = n_c / n_af;
        let w = (n_b / n_af) * n_c;

        let mut delta_x = vec![0.0_f64; self.p];
        let mut new_mean_x = vec![0.0_f64; self.p];
        let mut new_mean_x_comp = vec![0.0_f64; self.p];
        for (((dx_slot, mx_slot), mxc_slot), ((&mb, &mbc), (&mc, &mcc))) in delta_x
            .iter_mut()
            .zip(new_mean_x.iter_mut())
            .zip(new_mean_x_comp.iter_mut())
            .zip(
                self.mean_x
                    .iter()
                    .zip(self.mean_x_comp.iter())
                    .zip(other.mean_x.iter().zip(other.mean_x_comp.iter())),
            )
        {
            let d = (mc - mb) + (mcc - mbc);
            let (m_hi, e1) = two_sum(mb, frac_c * d);
            let (m_norm, mc_norm) = two_sum(m_hi, mbc + e1);
            if !d.is_finite() || !m_norm.is_finite() || !mc_norm.is_finite() {
                return Err(SoError::NumericalInstability(
                    "GramAccumulator::add_assign mean merge overflowed".to_owned(),
                ));
            }
            *dx_slot = d;
            *mx_slot = m_norm;
            *mxc_slot = mc_norm;
        }
        let delta_y = (other.mean_y - self.mean_y) + (other.mean_y_comp - self.mean_y_comp);
        let (my_hi, ey1) = two_sum(self.mean_y, frac_c * delta_y);
        let (new_mean_y, new_mean_y_comp) = two_sum(my_hi, self.mean_y_comp + ey1);
        let new_m_yy = self.m_yy + other.m_yy + w * delta_y * delta_y;
        if !delta_y.is_finite()
            || !new_mean_y.is_finite()
            || !new_mean_y_comp.is_finite()
            || !new_m_yy.is_finite()
        {
            return Err(SoError::NumericalInstability(
                "GramAccumulator::add_assign response merge overflowed".to_owned(),
            ));
        }

        let mut new_m_xx = mat_add(self.m_xx.as_ref(), other.m_xx.as_ref()).map_err(|_| {
            SoError::NumericalInstability("GramAccumulator::add_assign m_xx overflowed".to_owned())
        })?;
        syr_into(1.0, new_m_xx.as_mut(), w, &delta_x).map_err(|_| {
            SoError::NumericalInstability("GramAccumulator::add_assign m_xx overflowed".to_owned())
        })?;

        let new_xtx = mat_add(self.xtx.as_ref(), other.xtx.as_ref()).map_err(|_| {
            SoError::NumericalInstability("GramAccumulator::add_assign xtx overflowed".to_owned())
        })?;

        let mut new_m_xy = vec![0.0_f64; self.p];
        let mut new_xty = vec![0.0_f64; self.p];
        for (((mxy_slot, xty_slot), (&mxy_b, &mxy_c)), ((&xty_b, &xty_c), &dxi)) in new_m_xy
            .iter_mut()
            .zip(new_xty.iter_mut())
            .zip(self.m_xy.iter().zip(other.m_xy.iter()))
            .zip(self.xty.iter().zip(other.xty.iter()).zip(delta_x.iter()))
        {
            let mxy_val = mxy_b + mxy_c + w * dxi * delta_y;
            let xty_val = xty_b + xty_c;
            if !mxy_val.is_finite() || !xty_val.is_finite() {
                return Err(SoError::NumericalInstability(
                    "GramAccumulator::add_assign cross-product merge overflowed".to_owned(),
                ));
            }
            *mxy_slot = mxy_val;
            *xty_slot = xty_val;
        }
        if validate_finite_mat("xtx", new_xtx.as_ref()).is_err()
            || validate_finite_mat("m_xx", new_m_xx.as_ref()).is_err()
        {
            return Err(SoError::NumericalInstability(
                "GramAccumulator::add_assign matrix merge overflowed".to_owned(),
            ));
        }

        self.n = n_a;
        self.xtx = new_xtx;
        self.xty = new_xty;
        self.mean_x = new_mean_x;
        self.mean_x_comp = new_mean_x_comp;
        self.mean_y = new_mean_y;
        self.mean_y_comp = new_mean_y_comp;
        self.m_xx = new_m_xx;
        self.m_xy = new_m_xy;
        self.m_yy = new_m_yy;
        Ok(())
    }

    /// Borrow uncentered sufficient statistics $(X^\top X, X^\top y, n)$ in $O(1)$ time with
    /// zero allocations.
    #[must_use]
    pub fn as_stats(&self) -> GramSufficientStats<'_> {
        GramSufficientStats {
            xtx: self.xtx.as_ref(),
            xty: &self.xty,
            n: self.n,
            x_mean: None,
            y_mean: None,
        }
    }

    /// Finalize Chan-centered sufficient statistics as an owned [`CenteredGramStats`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `self.n() == 0`.
    pub fn center(&self) -> SoResult<CenteredGramStats> {
        if self.n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "GramAccumulator::center".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        Ok(CenteredGramStats {
            xtx_c: self.m_xx.clone(),
            xty_c: self.m_xy.clone(),
            x_mean: self.mean_x.clone(),
            y_mean: self.mean_y,
            y_ss: self.m_yy,
            n: self.n,
        })
    }

    /// Evaluate the shift-invariant mean squared error
    /// $\frac{1}{n}\sum_{i=1}^n (y_i - \beta_0 - x_i^\top \beta)^2$ in $O(p^2)$ time.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `self.n() == 0`,
    /// [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
    /// [`SoError::NumericalInstability`].
    pub fn mse(&self, coef: &[f64], intercept: f64) -> SoResult<f64> {
        let view = CenteredMseRef {
            m_xx: self.m_xx.as_ref(),
            m_xy: &self.m_xy,
            m_yy: self.m_yy,
            x_mean: &self.mean_x,
            x_mean_comp: Some(&self.mean_x_comp),
            y_mean: self.mean_y,
            y_mean_comp: self.mean_y_comp,
            n: self.n,
        };
        eval_centered_gram_mse(&view, coef, intercept, "GramAccumulator::mse")
    }
}

/// Construct a descending log-spaced regularization grid of length `n_lambdas` spanning
/// `[lambda_max, lambda_min]` with exact pinned endpoints `out[0] == lambda_max` and
/// `out[n_lambdas - 1] == lambda_min`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `n_lambdas == 0`, `lambda_min <= 0`, `lambda_max <= 0`,
/// or `lambda_min > lambda_max`, or [`SoError::NonFiniteInput`] if either bound is non-finite.
pub fn log_lambda_grid(lambda_min: f64, lambda_max: f64, n_lambdas: usize) -> SoResult<Vec<f64>> {
    if n_lambdas == 0 {
        return Err(SoError::InvalidInput(
            "log_lambda_grid: n_lambdas must be at least 1".to_owned(),
        ));
    }
    validate_positive("lambda_min", lambda_min)?;
    validate_positive("lambda_max", lambda_max)?;
    if lambda_min > lambda_max {
        return Err(SoError::InvalidInput(format!(
            "log_lambda_grid: lambda_min ({lambda_min}) exceeds lambda_max ({lambda_max})"
        )));
    }
    if n_lambdas == 1 {
        return Ok(vec![lambda_max]);
    }

    let log_max = lambda_max.ln();
    let log_min = lambda_min.ln();
    let denom = (n_lambdas - 1) as f64;
    let mut out = Vec::with_capacity(n_lambdas);
    out.push(lambda_max);
    for k in 1..(n_lambdas - 1) {
        let frac = (k as f64) / denom;
        let val = (log_max + frac * (log_min - log_max))
            .exp()
            .clamp(lambda_min, lambda_max);
        out.push(val);
    }
    out.push(lambda_min);
    Ok(out)
}

/// Compute the smallest penalty $\lambda_{\max}$ at which the Gram-matrix ElasticNet solution
/// satisfies $\hat{\beta} = 0$ (exact sufficient-statistic counterpart to [`compute_lambda_max`]).
///
/// # Errors
///
/// Returns validation errors if `gram` or `config` are invalid, or
/// [`SoError::NumericalInstability`] if $\lambda_{\max}$ overflows `f64::MAX`.
pub fn compute_gram_lambda_max(
    gram: &GramSufficientStats<'_>,
    config: &CoordinateDescentConfig,
) -> SoResult<f64> {
    let p = gram.xtx.nrows();
    config.validate(p)?;
    if !config.fit_intercept && gram.x_mean.is_some() {
        return Err(SoError::InvalidInput(
            "GramSufficientStats provides x_mean/y_mean for intercept recovery, but config.fit_intercept is false"
                .to_owned(),
        ));
    }
    let _ = gram.validate_psd()?;
    let nf = gram.n as f64;
    let alpha_eff = if config.alpha > 0.0 {
        config.alpha
    } else {
        1e-3
    };
    let mut lam_max = 0.0_f64;
    for (j, &xty_j) in gram.xty.iter().enumerate() {
        let gj = config.penalty_factors.as_ref().map_or(1.0, |pf| pf[j]);
        if gj <= 0.0 {
            continue;
        }
        let corr = xty_j / nf;
        let num = if config.non_negative {
            corr.max(0.0)
        } else {
            corr.abs()
        };
        lam_max = lam_max.max(num / (alpha_eff * gj));
    }
    if !lam_max.is_finite() {
        return Err(SoError::NumericalInstability(
            "compute_gram_lambda_max: lambda_max overflowed finite f64".to_owned(),
        ));
    }
    Ok(lam_max)
}

/// Solve the non-negative quadratic program
/// $\min_{\beta \ge 0} \frac{1}{2} \beta^\top (\bar{G}_{\text{PSD}} + \lambda I_p) \beta - c^\top \beta$
/// via Lawson–Hanson active-set NNLS/QP with exact rank-deficiency detection and
/// Carathéodory nullspace reduction.
///
/// Provides finite-termination active-set polishing when coordinate descent stalls on
/// strongly collinear active positive features with small $\lambda$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::InsufficientObservations`],
/// [`SoError::DimensionMismatch`], or [`SoError::NonFiniteInput`] on invalid inputs;
/// [`SoError::SingularMatrix`] when $\lambda = 0$ and `xty` has a non-trivial component
/// outside $\operatorname{range}(\bar{G}_{\text{PSD}})$; [`SoError::NumericalInstability`]
/// on overflow; or [`SoError::ConvergenceFailure`] if the outer pivot budget is exceeded.
pub fn solve_non_negative_gram_ridge_active_set(
    g_psd: MatRef<'_, f64>,
    xty: &[f64],
    n: usize,
    lambda: f64,
    init_coef: Option<&[f64]>,
    tol: f64,
) -> SoResult<Vec<f64>> {
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: "solve_non_negative_gram_ridge_active_set".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let p = g_psd.nrows();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "solve_non_negative_gram_ridge_active_set: g_psd must be non-empty".to_owned(),
        ));
    }
    if g_psd.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "solve_non_negative_gram_ridge_active_set g_psd columns".to_owned(),
            expected: p,
            actual: g_psd.ncols(),
        });
    }
    if xty.len() != p {
        return Err(SoError::DimensionMismatch {
            context: "solve_non_negative_gram_ridge_active_set xty".to_owned(),
            expected: p,
            actual: xty.len(),
        });
    }
    validate_finite_mat("g_psd", g_psd)?;
    validate_finite_slice("xty", xty)?;
    validate_non_negative("lambda", lambda)?;
    validate_positive("tol", tol)?;
    if let Some(ws) = init_coef {
        if ws.len() != p {
            return Err(SoError::DimensionMismatch {
                context: "solve_non_negative_gram_ridge_active_set init_coef".to_owned(),
                expected: p,
                actual: ws.len(),
            });
        }
        validate_finite_slice("init_coef", ws)?;
    }

    let c_max = inf_norm(xty);
    if c_max == 0.0 {
        return Ok(vec![0.0_f64; p]);
    }
    let g_max = mat_max_abs(g_psd)?;
    let h_ref = g_max.max(lambda);
    if h_ref == 0.0 {
        if xty.iter().any(|&v| v > 0.0) {
            return Err(SoError::SingularMatrix(
                "non-negative Gram ridge objective is unbounded below (zero Gram with positive xty and lambda == 0)"
                    .to_owned(),
            ));
        }
        return Ok(vec![0.0_f64; p]);
    }

    let e_h = pow2_exponent(h_ref);
    let e_c = pow2_exponent(c_max);
    let coef_exp = e_c - e_h;
    let lam_sc = scale_by_pow2_exp(lambda, -e_h);
    let mut h_mat = Mat::from_fn(p, p, |i, j| {
        let base = scale_by_pow2_exp(g_psd[(i, j)], -e_h);
        if i == j { base + lam_sc } else { base }
    });
    symmetrize(&mut h_mat)?;
    let c_vec: Vec<f64> = xty.iter().map(|&v| scale_by_pow2_exp(v, -e_c)).collect();

    let h_diag_max = (0..p)
        .map(|j| h_mat[(j, j)])
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let tau_eig = 16.0 * (p as f64) * f64::EPSILON * h_diag_max;
    let g_scale = inf_norm(&c_vec).max(1.0);
    let kkt_tol = tol * g_scale;

    let mut beta = vec![0.0_f64; p];
    let mut in_passive = vec![false; p];
    if let Some(ws) = init_coef {
        for ((b_slot, p_slot), &val) in beta.iter_mut().zip(in_passive.iter_mut()).zip(ws.iter()) {
            let scaled = scale_by_pow2_exp(val, -coef_exp);
            if scaled.is_finite() && scaled > 0.0 {
                *b_slot = scaled;
                *p_slot = true;
            }
        }
    }

    let solve_passive = |beta: &mut [f64], in_passive: &mut [bool]| -> SoResult<()> {
        let max_inner = 4 * p + 20;
        for _ in 0..max_inner {
            let passive: Vec<usize> = in_passive
                .iter()
                .enumerate()
                .filter_map(|(j, &active)| active.then_some(j))
                .collect();
            let k = passive.len();
            if k == 0 {
                return Ok(());
            }

            let h_pp = Mat::from_fn(k, k, |a, b| h_mat[(passive[a], passive[b])]);
            let c_p: Vec<f64> = passive.iter().map(|&j| c_vec[j]).collect();
            let eig = SymEigSolver::factor_with_par(h_pp.as_ref(), Par::Seq)?;
            let evals = eig.eigenvalues();
            let evecs = eig.eigenvectors();
            let c_p_norm = l2_norm(&c_p);

            // Inspect null eigenvectors for unbounded recession rays vs boundary-hitting descent.
            let mut descent_dir: Option<Vec<f64>> = None;
            for (r, &mu) in evals.iter().enumerate() {
                if mu > tau_eig {
                    break;
                }
                let mut v_dot_c = 0.0_f64;
                for (a, &ca) in c_p.iter().enumerate() {
                    v_dot_c += evecs[(a, r)] * ca;
                }
                if v_dot_c.abs() > 1e-12 * c_p_norm {
                    let sign = v_dot_c.signum();
                    let d: Vec<f64> = (0..k).map(|a| sign * evecs[(a, r)]).collect();
                    let min_d = d.iter().copied().fold(f64::INFINITY, f64::min);
                    if min_d >= -1e-12 {
                        if lambda == 0.0 && v_dot_c.abs() > 1e-7 * c_p_norm {
                            return Err(SoError::SingularMatrix(
                                "non-negative Gram ridge: feasible recession ray in ker(G) at lambda == 0"
                                    .to_owned(),
                            ));
                        }
                    } else if descent_dir.is_none() {
                        descent_dir = Some(d);
                    }
                }
            }
            if let Some(d) = descent_dir {
                let mut t_star = f64::INFINITY;
                let mut drop_a = 0usize;
                for (a, (&j, &da)) in passive.iter().zip(d.iter()).enumerate() {
                    if da < -1e-12 {
                        let ratio = beta[j] / (-da);
                        if ratio < t_star {
                            t_star = ratio;
                            drop_a = a;
                        }
                    }
                }
                let beta_scale = passive
                    .iter()
                    .map(|&j| beta[j])
                    .fold(0.0_f64, f64::max)
                    .max(1.0);
                for (a, (&j, &da)) in passive.iter().zip(d.iter()).enumerate() {
                    let updated = (beta[j] + t_star * da).max(0.0);
                    if a == drop_a || updated <= 1e-15 * beta_scale {
                        beta[j] = 0.0;
                        in_passive[j] = false;
                    } else {
                        beta[j] = updated;
                    }
                }
                continue;
            }

            let mut gamma_p = vec![0.0_f64; k];
            for (r, &mu) in evals.iter().enumerate() {
                if mu <= tau_eig {
                    continue;
                }
                let mut v_dot_c = 0.0_f64;
                for (a, &ca) in c_p.iter().enumerate() {
                    v_dot_c += evecs[(a, r)] * ca;
                }
                let coeff = v_dot_c / mu;
                for (a, g_slot) in gamma_p.iter_mut().enumerate() {
                    *g_slot += coeff * evecs[(a, r)];
                }
            }

            if gamma_p.iter().any(|v| !v.is_finite()) {
                return Err(SoError::NumericalInstability(
                    "solve_non_negative_gram_ridge_active_set: passive solve overflowed".to_owned(),
                ));
            }

            if gamma_p.iter().all(|&g| g > 0.0) {
                for (&j, &ga) in passive.iter().zip(gamma_p.iter()) {
                    beta[j] = ga;
                }
                return Ok(());
            }

            // Standard Lawson-Hanson interpolation step to feasibility boundary.
            let mut alpha = f64::INFINITY;
            let mut drop_a = 0usize;
            for (a, (&j, &ga)) in passive.iter().zip(gamma_p.iter()).enumerate() {
                if ga <= 0.0 {
                    let bj = beta[j];
                    let denom = bj - ga;
                    let ratio = if denom > 0.0 { bj / denom } else { 0.0 };
                    if ratio < alpha {
                        alpha = ratio;
                        drop_a = a;
                    }
                }
            }
            let beta_scale = passive
                .iter()
                .map(|&j| beta[j])
                .fold(0.0_f64, f64::max)
                .max(1.0);
            for (a, (&j, &ga)) in passive.iter().zip(gamma_p.iter()).enumerate() {
                let updated = beta[j] + alpha * (ga - beta[j]);
                if a == drop_a || updated <= 1e-15 * beta_scale {
                    beta[j] = 0.0;
                    in_passive[j] = false;
                } else {
                    beta[j] = updated;
                }
            }
        }
        Err(SoError::ConvergenceFailure {
            algorithm: "solve_non_negative_gram_ridge_active_set(inner)".to_owned(),
            iterations: 4 * p + 20,
            detail: "inner active-set loop did not terminate".to_owned(),
        })
    };

    if in_passive.iter().any(|&v| v) {
        solve_passive(&mut beta, &mut in_passive)?;
    }

    let max_outer = 3 * p.max(10);
    let mut grad = vec![0.0_f64; p];
    let mut converged = false;
    for _ in 0..max_outer {
        mat_vec_mul_into(h_mat.as_ref(), &beta, &mut grad)?;
        axpy(-1.0, &c_vec, &mut grad)?;

        let mut best_j: Option<usize> = None;
        let mut min_g = -kkt_tol;
        for (j, (&gj, &active)) in grad.iter().zip(in_passive.iter()).enumerate() {
            if !active && gj < min_g {
                min_g = gj;
                best_j = Some(j);
            }
        }
        let Some(enter_j) = best_j else {
            converged = true;
            break;
        };
        in_passive[enter_j] = true;
        solve_passive(&mut beta, &mut in_passive)?;
    }

    if !converged {
        mat_vec_mul_into(h_mat.as_ref(), &beta, &mut grad)?;
        axpy(-1.0, &c_vec, &mut grad)?;
        let max_viol = beta
            .iter()
            .zip(grad.iter())
            .map(|(&bj, &gj)| if bj > 0.0 { gj.abs() } else { (-gj).max(0.0) })
            .fold(0.0_f64, f64::max);
        if max_viol > 1e-9 * g_scale {
            return Err(SoError::ConvergenceFailure {
                algorithm: "solve_non_negative_gram_ridge_active_set".to_owned(),
                iterations: max_outer,
                detail: format!("max_kkt_violation={:.3e}", max_viol / g_scale),
            });
        }
    }

    let mut out = Vec::with_capacity(p);
    for &bj in &beta {
        let val = scale_by_pow2_exp(bj, coef_exp).max(0.0);
        if !val.is_finite() {
            return Err(SoError::NumericalInstability(
                "solve_non_negative_gram_ridge_active_set: unscaled coefficient overflowed"
                    .to_owned(),
            ));
        }
        out.push(val);
    }
    Ok(out)
}

impl GramSufficientStats<'_> {
    /// Validate dimensions, finiteness, symmetry, diagonal/Cauchy–Schwarz PSD bounds, and
    /// spectral definiteness of `self.xtx`.
    ///
    /// - Hard-rejects true indefiniteness ($\lambda_{\min} < -10^{-8} \lambda_{\max}$, negative
    ///   diagonals, or Cauchy–Schwarz violations) with [`SoError::NumericalInstability`].
    /// - Projects benign floating-point subtraction jitter in $[-10^{-8} \lambda_{\max}, 0)$
    ///   onto the PSD cone via [`SymEigSolver::nearest_psd`] so downstream quadratic problems
    ///   remain convex and bounded below.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], [`SoError::InvalidInput`], or [`SoError::NumericalInstability`].
    pub fn validate_psd(&self) -> SoResult<ValidatedGram> {
        if self.n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "GramSufficientStats::n".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        let p = self.xtx.nrows();
        if p == 0 {
            return Err(SoError::InvalidInput(
                "GramSufficientStats: Gram matrix `xtx` must be non-empty".to_owned(),
            ));
        }
        if self.xtx.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "GramSufficientStats::xtx columns".to_owned(),
                expected: p,
                actual: self.xtx.ncols(),
            });
        }
        if self.xty.len() != p {
            return Err(SoError::DimensionMismatch {
                context: "GramSufficientStats::xty".to_owned(),
                expected: p,
                actual: self.xty.len(),
            });
        }
        validate_finite_mat("xtx", self.xtx)?;
        validate_finite_slice("xty", self.xty)?;

        match (self.x_mean, self.y_mean) {
            (Some(xm), Some(ym)) => {
                if xm.len() != p {
                    return Err(SoError::DimensionMismatch {
                        context: "GramSufficientStats::x_mean".to_owned(),
                        expected: p,
                        actual: xm.len(),
                    });
                }
                validate_finite_slice("x_mean", xm)?;
                if !ym.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "y_mean".to_owned(),
                        index: 0,
                    });
                }
            }
            (None, None) => {}
            _ => {
                return Err(SoError::InvalidInput(
                    "GramSufficientStats: `x_mean` and `y_mean` must either both be Some or both be None"
                        .to_owned(),
                ));
            }
        }

        // Asymmetry guard + symmetrization.
        let g_max = mat_max_abs(self.xtx)?;
        if g_max == 0.0 {
            return Ok(ValidatedGram {
                g_psd: Mat::zeros(p, p),
                eigenvalues: vec![0.0_f64; p],
                eigenvectors: Mat::identity(p, p),
            });
        }

        let asym_tol = 1e-8 * g_max;
        let max_asym = match max_asymmetry(self.xtx) {
            Ok(v) => v,
            Err(SoError::NumericalInstability(_)) => f64::INFINITY,
            Err(e) => return Err(e),
        };
        if max_asym > asym_tol {
            return Err(SoError::InvalidInput(format!(
                "Gram matrix xtx is not symmetric (max_diff={max_asym:.3e} > tol={asym_tol:.3e})"
            )));
        }
        let mut g_sym = self.xtx.to_owned_mat();
        symmetrize(&mut g_sym)?;
        let d_max = (0..p)
            .map(|i| g_sym[(i, i)])
            .fold(f64::NEG_INFINITY, f64::max);

        let d_ref = if d_max > 0.0 { d_max } else { g_max };
        let s_d = if !(1.0e-150..=1.0e150).contains(&d_ref) {
            so_linalg::exact_pow2_scale(d_ref)
        } else {
            1.0
        };
        let d_ref_s = d_ref / s_d;
        for i in 0..p {
            let gii = g_sym[(i, i)];
            if (gii / s_d) < -1e-10 * d_ref_s {
                return Err(SoError::NumericalInstability(format!(
                    "Gram matrix xtx has negative diagonal g[{i},{i}]={gii:.3e} (scale={d_ref:.3e})"
                )));
            }
        }
        for i in 0..p {
            let gii_s = (g_sym[(i, i)] / s_d).max(0.0);
            for j in (i + 1)..p {
                let gjj_s = (g_sym[(j, j)] / s_d).max(0.0);
                let bound_s = gii_s.sqrt() * gjj_s.sqrt() + 1e-8 * d_ref_s;
                if (g_sym[(i, j)] / s_d).abs() > bound_s {
                    return Err(SoError::NumericalInstability(format!(
                        "Gram matrix xtx violates positive-semidefinite Cauchy-Schwarz inequality at ({i}, {j}): |{:.3e}| > {:.3e}",
                        g_sym[(i, j)],
                        bound_s * s_d
                    )));
                }
            }
        }

        // Scale-safe sequential EVD (SymEigSolver equilibrates extreme scales internally;
        // Par::Seq avoids thread-pool overhead for small p).
        let eig = SymEigSolver::factor_with_par(g_sym.as_ref(), Par::Seq)?;
        let evals = eig.eigenvalues();
        let lam_min = evals[0];
        let lam_max = evals[p - 1].max(0.0);
        let lam_ref = if lam_max > 0.0 { lam_max } else { g_max };
        let s_lam = if lam_ref > 0.0 && !(1.0e-150..=1.0e150).contains(&lam_ref) {
            so_linalg::exact_pow2_scale(lam_ref)
        } else {
            1.0
        };
        if (lam_min / s_lam) < -1e-8 * (lam_ref / s_lam) {
            return Err(SoError::NumericalInstability(format!(
                "Gram matrix xtx is indefinite (min_eig={lam_min:.3e}, max_eig={lam_max:.3e})"
            )));
        }

        let eigenvalues: Vec<f64> = evals.iter().map(|&ev| ev.max(0.0)).collect();
        let eigenvectors = eig.eigenvectors().to_owned_mat();
        let g_psd = if lam_min < 0.0 {
            eig.nearest_psd(0.0)?
        } else {
            g_sym
        };

        Ok(ValidatedGram {
            g_psd,
            eigenvalues,
            eigenvectors,
        })
    }
}

struct GramElasticNetProblem<'a> {
    a_mat: Mat<f64>,
    a_diag: Vec<f64>,
    b_vec: Vec<f64>,
    gamma: Vec<f64>,
    s_a: f64,
    s_b: f64,
    coef_scale: f64,
    config: &'a CoordinateDescentConfig,
}

fn build_gram_enet_problem<'a>(
    gram: &GramSufficientStats<'_>,
    config: &'a CoordinateDescentConfig,
) -> SoResult<GramElasticNetProblem<'a>> {
    let p = gram.xtx.nrows();
    config.validate(p)?;
    if !config.fit_intercept && gram.x_mean.is_some() {
        return Err(SoError::InvalidInput(
            "GramSufficientStats provides x_mean/y_mean for intercept recovery, but config.fit_intercept is false"
                .to_owned(),
        ));
    }
    let validated = gram.validate_psd()?;
    let nf = gram.n as f64;

    // Exact power-of-two equilibration of A = G_psd / n and b = xty / n so subgradient KKT
    // tolerances and coordinate steps stay strictly scale-equivariant across [1e-100, 1e100]
    // (including subnormal-adjacent G / n when G ~ 1e-310), while staying bit-identical (s=1)
    // when A and b are already O(1).
    let g_max = mat_max_abs(validated.g_psd.as_ref())?;
    let mut a_mat = validated.g_psd;
    let s_a = if g_max == 0.0 {
        1.0
    } else {
        let a_max_est = g_max / nf;
        if (0.5..=2.0).contains(&a_max_est) {
            mat_scal_in_place(1.0 / nf, a_mat.as_mut())?;
            1.0
        } else if a_max_est >= f64::MIN_POSITIVE {
            let sa = so_linalg::exact_pow2_scale(a_max_est);
            mat_scal_in_place(1.0 / sa, a_mat.as_mut())?;
            mat_scal_in_place(1.0 / nf, a_mat.as_mut())?;
            sa
        } else {
            // Subnormal-safe scaling: divide by power-of-two g-scale before dividing by n.
            let sg = so_linalg::exact_pow2_scale(g_max);
            let n_p2 = so_linalg::exact_pow2_scale(nf);
            let sa = sg / n_p2;
            let n_ratio = n_p2 / nf;
            mat_scal_in_place(1.0 / sg, a_mat.as_mut())?;
            mat_scal_in_place(n_ratio, a_mat.as_mut())?;
            if sa > 0.0 { sa } else { 1.0 }
        }
    };
    let a_diag: Vec<f64> = (0..p).map(|j| a_mat[(j, j)].max(0.0)).collect();

    let c_max = inf_norm(gram.xty);
    let mut b_vec = gram.xty.to_vec();
    let s_b = if c_max == 0.0 {
        b_vec.fill(0.0);
        1.0
    } else {
        let b_max_est = c_max / nf;
        if (0.5..=2.0).contains(&b_max_est) {
            scal(1.0 / nf, &mut b_vec);
            1.0
        } else if b_max_est >= f64::MIN_POSITIVE {
            let sb = so_linalg::exact_pow2_scale(b_max_est);
            scal(1.0 / sb, &mut b_vec);
            scal(1.0 / nf, &mut b_vec);
            sb
        } else {
            let sc = so_linalg::exact_pow2_scale(c_max);
            let n_p2 = so_linalg::exact_pow2_scale(nf);
            let sb = sc / n_p2;
            let n_ratio = n_p2 / nf;
            scal(1.0 / sc, &mut b_vec);
            scal(n_ratio, &mut b_vec);
            if sb > 0.0 { sb } else { 1.0 }
        }
    };

    let coef_scale = s_b / s_a;
    if !coef_scale.is_finite() || coef_scale <= 0.0 {
        return Err(SoError::NumericalInstability(
            "GramSufficientStats: extreme ratio between xty and xtx scales overflows f64"
                .to_owned(),
        ));
    }

    let gamma = config
        .penalty_factors
        .clone()
        .unwrap_or_else(|| vec![1.0_f64; p]);
    Ok(GramElasticNetProblem {
        a_mat,
        a_diag,
        b_vec,
        gamma,
        s_a,
        s_b,
        coef_scale,
        config,
    })
}

impl GramElasticNetProblem<'_> {
    #[inline]
    fn as_view(&self) -> GramCdView<'_> {
        GramCdView {
            a_mat: self.a_mat.as_ref(),
            a_flat: self.a_mat.try_as_col_major_slice(),
            a_diag: &self.a_diag,
            b_vec: &self.b_vec,
            gamma: &self.gamma,
            config: self.config,
        }
    }
}

#[inline]
fn recompute_gram_grad(prob: &GramElasticNetProblem<'_>, coef: &[f64], g_loss: &mut [f64]) {
    let view = prob.as_view();
    recompute_gram_grad_view(&view, coef, g_loss);
}

fn compute_gram_objective(
    prob: &GramElasticNetProblem<'_>,
    coef: &[f64],
    g_loss: &[f64],
    lam1_eff: f64,
    lam2_eff: f64,
) -> f64 {
    // Scaled objective: 0.5 * tilde_beta^T A_tilde tilde_beta - b_tilde^T tilde_beta
    //   + sum_j gamma_j (lam1_eff * |tilde_beta_j| + 0.5 * lam2_eff * tilde_beta_j^2)
    // True unscaled objective equals (s_b * coef_scale) * scaled_objective.
    let mut quad = 0.0_f64;
    for ((&bj, &gj), &bk) in coef.iter().zip(g_loss.iter()).zip(prob.b_vec.iter()) {
        if bj != 0.0 {
            quad += 0.5 * bj * (gj - bk);
        }
    }
    let mut pen = 0.0_f64;
    for (&bj, &gam) in coef.iter().zip(prob.gamma.iter()) {
        if bj != 0.0 {
            let (l1, l2) = effective_coord_penalties(lam1_eff, lam2_eff, gam);
            pen += l1 * bj.abs() + 0.5 * l2 * bj * bj;
        }
    }
    ((quad + pen) * prob.s_b) * prob.coef_scale
}

#[inline]
fn gram_effective_penalties(prob: &GramElasticNetProblem<'_>, lambda: f64) -> (f64, f64) {
    let alpha = prob.config.alpha;
    let lam1_eff = if alpha > 0.0 {
        (lambda / prob.s_b) * alpha
    } else {
        0.0
    };
    let lam2_eff = if alpha < 1.0 {
        (lambda / prob.s_a) * (1.0 - alpha)
    } else {
        0.0
    };
    (lam1_eff, lam2_eff)
}

fn solve_gram_single_lambda(
    prob: &GramElasticNetProblem<'_>,
    coef: &mut [f64],
    g_loss: &mut [f64],
    lambda: f64,
    lambda_prev: Option<f64>,
) -> (f64, usize, bool) {
    let alpha = prob.config.alpha;
    let (lam1_eff, lam2_eff) = gram_effective_penalties(prob, lambda);

    // Extreme-penalty exact zero limit when effective scaled penalty overflows f64.
    if !lam1_eff.is_finite() || !lam2_eff.is_finite() {
        for slot in coef.iter_mut() {
            *slot = 0.0;
        }
        recompute_gram_grad(prob, coef, g_loss);
        return (0.0, 0, true);
    }

    let strong_thresh = lambda_prev.and_then(|lam_prev| {
        if alpha > 0.0 && lambda > 0.0 && lam_prev >= lambda {
            let lam1_prev_eff = (lam_prev / prob.s_b) * alpha;
            Some((lam1_eff + (lam1_eff - lam1_prev_eff)).max(0.0))
        } else {
            None
        }
    });
    let view = prob.as_view();
    solve_gram_cd_core(&view, coef, g_loss, lam1_eff, lam2_eff, strong_thresh)
}

/// Solve ElasticNet ($L_1 + L_2$) directly from $p \times p$ sufficient statistics
/// [`GramSufficientStats`] using $O(p^2)$ power-of-two equilibrated covariance-update
/// coordinate descent.
///
/// Minimizes
///
/// $$\frac{1}{2n}\beta^\top \bar{G}_{\text{PSD}}\beta - \frac{1}{n}c^\top \beta + \lambda \sum_{j=1}^p \gamma_j \left(\alpha|\beta_j| + \frac{1-\alpha}{2}\beta_j^2\right)$$
///
/// (matching raw-matrix [`solve_elastic_net_cd`] up to the constant $\frac{1}{2n}\|y_c\|_2^2$
/// in `objective`), with optional `warm_start` and non-negativity constraint
/// `config.non_negative`. Internally equilibrates $(A, b)$ by exact powers of two so KKT
/// optimality (`max_kkt_violation <= config.tol` in normalized gradient units) is strictly
/// scale-equivariant across $[10^{-100}, 10^{+100}]$.
///
/// # Errors
///
/// Returns [`SoError`] on invalid `lambda`, inconsistent `config.fit_intercept` vs.
/// `gram.x_mean`, invalid `warm_start`, asymmetric or indefinite `gram.xtx`, or invalid config.
pub fn solve_elastic_net_gram_cd(
    gram: &GramSufficientStats<'_>,
    lambda: f64,
    warm_start: Option<&[f64]>,
    config: &CoordinateDescentConfig,
) -> SoResult<ElasticNetResult> {
    validate_non_negative("lambda", lambda)?;
    let prob = build_gram_enet_problem(gram, config)?;
    let p = gram.xtx.nrows();

    let mut tilde_coef = vec![0.0_f64; p];
    if let Some(ws) = warm_start {
        if ws.len() != p {
            return Err(SoError::DimensionMismatch {
                context: "solve_elastic_net_gram_cd warm_start".to_owned(),
                expected: p,
                actual: ws.len(),
            });
        }
        validate_finite_slice("warm_start", ws)?;
        for (dst, &val) in tilde_coef.iter_mut().zip(ws.iter()) {
            let scaled = val / prob.coef_scale;
            *dst = if config.non_negative {
                scaled.max(0.0)
            } else {
                scaled
            };
        }
    }

    let mut g_loss = vec![0.0_f64; p];
    recompute_gram_grad(&prob, &tilde_coef, &mut g_loss);
    let (max_kkt_violation, iterations, converged) =
        solve_gram_single_lambda(&prob, &mut tilde_coef, &mut g_loss, lambda, None);
    let (lam1_eff, lam2_eff) = gram_effective_penalties(&prob, lambda);
    let objective = compute_gram_objective(&prob, &tilde_coef, &g_loss, lam1_eff, lam2_eff);
    let coef: Vec<f64> = tilde_coef.iter().map(|&v| v * prob.coef_scale).collect();
    if coef.iter().any(|v| !v.is_finite()) {
        return Err(SoError::NumericalInstability(
            "solve_elastic_net_gram_cd: unscaled coefficients overflowed f64".to_owned(),
        ));
    }
    let intercept = match (config.fit_intercept, gram.x_mean, gram.y_mean) {
        (true, Some(xm), Some(ym)) => ym - vec_dot(xm, &coef)?,
        _ => 0.0,
    };

    Ok(ElasticNetResult {
        intercept,
        coef,
        lambda,
        objective,
        max_kkt_violation,
        iterations,
        converged,
    })
}

/// Solve a warm-started ElasticNet regularization path across `lambdas` directly from
/// $p \times p$ sufficient statistics [`GramSufficientStats`], running PSD validation and EVD
/// once for the entire path and cycling with $O(p^2)$ equilibrated covariance updates and
/// sequential strong rules.
///
/// For optimal warm-start efficiency, pass `lambdas` in decreasing order.
///
/// # Errors
///
/// Returns [`SoError`] on empty/negative/non-finite `lambdas`, invalid `config`, or asymmetric /
/// indefinite `gram.xtx`.
pub fn solve_elastic_net_gram_path(
    gram: &GramSufficientStats<'_>,
    lambdas: &[f64],
    config: &CoordinateDescentConfig,
) -> SoResult<Vec<ElasticNetResult>> {
    if lambdas.is_empty() {
        return Err(SoError::InvalidInput(
            "solve_elastic_net_gram_path: `lambdas` must be non-empty".to_owned(),
        ));
    }
    validate_finite_slice("lambdas", lambdas)?;
    for (idx, &lam) in lambdas.iter().enumerate() {
        if lam < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "solve_elastic_net_gram_path: lambda[{idx}] must be non-negative, got {lam}"
            )));
        }
    }

    let prob = build_gram_enet_problem(gram, config)?;
    let p = gram.xtx.nrows();
    let mut tilde_coef = vec![0.0_f64; p];
    let mut g_loss: Vec<f64> = prob.b_vec.iter().map(|&bk| -bk).collect();

    let mut out = Vec::with_capacity(lambdas.len());
    let mut lam_prev: Option<f64> = None;
    for &lam in lambdas {
        let (max_kkt_violation, iterations, converged) =
            solve_gram_single_lambda(&prob, &mut tilde_coef, &mut g_loss, lam, lam_prev);
        let (lam1_eff, lam2_eff) = gram_effective_penalties(&prob, lam);
        let objective = compute_gram_objective(&prob, &tilde_coef, &g_loss, lam1_eff, lam2_eff);
        let coef: Vec<f64> = tilde_coef.iter().map(|&v| v * prob.coef_scale).collect();
        if coef.iter().any(|v| !v.is_finite()) {
            return Err(SoError::NumericalInstability(
                "solve_elastic_net_gram_path: unscaled coefficients overflowed f64".to_owned(),
            ));
        }
        let intercept = match (config.fit_intercept, gram.x_mean, gram.y_mean) {
            (true, Some(xm), Some(ym)) => ym - vec_dot(xm, &coef)?,
            _ => 0.0,
        };
        out.push(ElasticNetResult {
            intercept,
            coef,
            lambda: lam,
            objective,
            max_kkt_violation,
            iterations,
            converged,
        });
        lam_prev = Some(lam);
    }
    Ok(out)
}

// ============================================================================
// Exact Duchi O(p log p) Simplex Projection & FISTA
// ============================================================================

/// Exact Euclidean projection of `v` onto the scaled probability simplex
/// $\Delta_r = \{ x \in \mathbb{R}^p : x_i \ge 0,\; \sum_{i=1}^p x_i = r \}$
/// using Duchi, Shalev-Shwartz, Singer & Chandra (2008) in $O(p \log p)$ time.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if `v` is empty/non-finite
/// or `radius <= 0` / non-finite.
pub fn project_simplex(v: &[f64], radius: f64) -> SoResult<Vec<f64>> {
    let mut out = v.to_vec();
    project_simplex_in_place(&mut out, radius)?;
    Ok(out)
}

/// In-place variant of [`project_simplex`].
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid inputs.
pub fn project_simplex_in_place(v: &mut [f64], radius: f64) -> SoResult<()> {
    if v.is_empty() {
        return Err(SoError::InvalidInput(
            "project_simplex: input vector must be non-empty".to_owned(),
        ));
    }
    validate_finite_slice("v", v)?;
    validate_positive("radius", radius)?;

    let mut u = v.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));

    let mut cumsum = 0.0_f64;
    let mut rho = 0usize;
    let mut cumsum_rho = 0.0_f64;
    for (j, &uj) in u.iter().enumerate() {
        cumsum += uj;
        let test = uj - (cumsum - radius) / ((j + 1) as f64);
        if test > 0.0 {
            rho = j;
            cumsum_rho = cumsum;
        }
    }

    let theta = (cumsum_rho - radius) / ((rho + 1) as f64);
    for vi in v.iter_mut() {
        *vi = (*vi - theta).max(0.0);
    }
    Ok(())
}

/// Zero-allocation compensated scalar sum backed by Knuth's [`so_linalg::two_sum`].
#[derive(Clone, Copy)]
struct CompSum {
    sum: f64,
    comp: f64,
}

impl CompSum {
    #[inline]
    const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    #[inline]
    fn add(&mut self, x: f64) {
        let (s, e) = two_sum(self.sum, x);
        self.sum = s;
        self.comp += e;
    }

    #[inline]
    fn value(self) -> f64 {
        self.sum + self.comp
    }
}

#[inline]
fn scale_bound_pow2(val: f64, exp: i32) -> f64 {
    if val.is_finite() {
        scale_by_pow2_exp(val, exp)
    } else {
        val
    }
}

/// Exact Euclidean projection of `v` onto the box-constrained simplex hyperplane
/// $\{x \in \mathbb{R}^p : \ell_i \le x_i \le u_i,\; \sum_{i=1}^p x_i = \text{target\_sum}\}$,
/// supporting infinite one-sided or two-sided bounds ($\ell_i = -\infty$, $u_i = +\infty$)
/// and arbitrary scales across $[10^{-250}, 10^{+250}]$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `v` is empty, `lb[i] > ub[i]`, `lb[i] == +Inf`,
/// `ub[i] == -Inf`, or the box-sum constraint is infeasible (`sum(lb) > target_sum` or
/// `sum(ub) < target_sum`); [`SoError::DimensionMismatch`] if `lb.len() != v.len()` or
/// `ub.len() != v.len()`; [`SoError::NonFiniteInput`] if `v` or `target_sum` is non-finite
/// or `lb`/`ub` contains `NaN`; or [`SoError::NumericalInstability`] on bracket overflow.
pub fn project_box_simplex(
    v: &[f64],
    lb: &[f64],
    ub: &[f64],
    target_sum: f64,
) -> SoResult<Vec<f64>> {
    let mut out = v.to_vec();
    project_box_simplex_in_place(&mut out, lb, ub, target_sum)?;
    Ok(out)
}

/// Zero-allocation in-place variant of [`project_box_simplex`] using power-of-two
/// equilibration and safeguarded piecewise-linear Newton–bisection on the KKT dual equation
/// $\Phi(\theta) = \sum_{i=1}^p \operatorname{clamp}(v_i - \theta, \ell_i, u_i) - s = 0$.
///
/// # Errors
///
/// Returns the same validation and infeasibility errors as [`project_box_simplex`].
pub fn project_box_simplex_in_place(
    v: &mut [f64],
    lb: &[f64],
    ub: &[f64],
    target_sum: f64,
) -> SoResult<()> {
    let p = v.len();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "project_box_simplex: input vector must be non-empty".to_owned(),
        ));
    }
    if lb.len() != p {
        return Err(SoError::DimensionMismatch {
            context: "project_box_simplex lb".to_owned(),
            expected: p,
            actual: lb.len(),
        });
    }
    if ub.len() != p {
        return Err(SoError::DimensionMismatch {
            context: "project_box_simplex ub".to_owned(),
            expected: p,
            actual: ub.len(),
        });
    }
    validate_finite_slice("v", v)?;
    if !target_sum.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "target_sum".to_owned(),
            index: 0,
        });
    }
    let mut max_mag = target_sum.abs().max(inf_norm(v));
    for (i, (&li, &ui)) in lb.iter().zip(ub.iter()).enumerate() {
        if li.is_nan() {
            return Err(SoError::NonFiniteInput {
                name: "lb".to_owned(),
                index: i,
            });
        }
        if ui.is_nan() {
            return Err(SoError::NonFiniteInput {
                name: "ub".to_owned(),
                index: i,
            });
        }
        if li == f64::INFINITY {
            return Err(SoError::InvalidInput(format!(
                "project_box_simplex: lb[{i}] cannot be +infinity"
            )));
        }
        if ui == f64::NEG_INFINITY {
            return Err(SoError::InvalidInput(format!(
                "project_box_simplex: ub[{i}] cannot be -infinity"
            )));
        }
        if li > ui {
            return Err(SoError::InvalidInput(format!(
                "project_box_simplex: lower bound lb[{i}] ({li}) exceeds upper bound ub[{i}] ({ui})"
            )));
        }
        if li.is_finite() {
            max_mag = max_mag.max(li.abs());
        }
        if ui.is_finite() {
            max_mag = max_mag.max(ui.abs());
        }
    }

    if max_mag == 0.0 {
        v.fill(0.0);
        return Ok(());
    }

    let scale_exp = pow2_exponent(max_mag);
    let s_t = scale_by_pow2_exp(target_sum, -scale_exp);

    let mut all_lb_finite = true;
    let mut all_ub_finite = true;
    let mut k_neg_inf: Option<usize> = None;
    let mut k_pos_inf: Option<usize> = None;
    let mut sum_lb_acc = CompSum::new();
    let mut sum_lb_abs = CompSum::new();
    let mut sum_ub_acc = CompSum::new();
    let mut sum_ub_abs = CompSum::new();
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;

    for (i, (&vi_raw, (&li_raw, &ui_raw))) in v.iter().zip(lb.iter().zip(ub.iter())).enumerate() {
        let vi = scale_by_pow2_exp(vi_raw, -scale_exp);
        v_min = v_min.min(vi);
        v_max = v_max.max(vi);
        if li_raw.is_finite() {
            let li = scale_by_pow2_exp(li_raw, -scale_exp);
            sum_lb_acc.add(li);
            sum_lb_abs.add(li.abs());
        } else {
            all_lb_finite = false;
            if k_neg_inf.is_none() {
                k_neg_inf = Some(i);
            }
        }
        if ui_raw.is_finite() {
            let ui = scale_by_pow2_exp(ui_raw, -scale_exp);
            sum_ub_acc.add(ui);
            sum_ub_abs.add(ui.abs());
        } else {
            all_ub_finite = false;
            if k_pos_inf.is_none() {
                k_pos_inf = Some(i);
            }
        }
    }

    let pf = p as f64;
    if all_lb_finite {
        let s_min = sum_lb_acc.value();
        let tau_lo = 8.0 * pf * f64::EPSILON * s_t.abs().max(sum_lb_abs.value());
        if s_min > s_t + tau_lo {
            return Err(SoError::InvalidInput(
                "project_box_simplex: infeasible lower bounds (sum(lb) > target_sum)".to_owned(),
            ));
        }
        if s_t <= s_min {
            v.copy_from_slice(lb);
            return Ok(());
        }
    }
    if all_ub_finite {
        let s_max = sum_ub_acc.value();
        let tau_hi = 8.0 * pf * f64::EPSILON * s_t.abs().max(sum_ub_abs.value());
        if s_max < s_t - tau_hi {
            return Err(SoError::InvalidInput(
                "project_box_simplex: infeasible upper bounds (sum(ub) < target_sum)".to_owned(),
            ));
        }
        if s_t >= s_max {
            v.copy_from_slice(ub);
            return Ok(());
        }
    }

    // Construct exact finite bracket [theta_lo, theta_hi] with Phi(theta_lo) >= 0 >= Phi(theta_hi).
    let mut theta_lo = if let Some(kp) = k_pos_inf {
        let mut sum_b_minus = CompSum::new();
        for (i, (&vi_raw, &ui_raw)) in v.iter().zip(ub.iter()).enumerate() {
            if i == kp {
                continue;
            }
            let vi = scale_by_pow2_exp(vi_raw, -scale_exp);
            let ui = scale_bound_pow2(ui_raw, -scale_exp);
            sum_b_minus.add((vi - v_min).min(ui));
        }
        let v_kp = scale_by_pow2_exp(v[kp], -scale_exp);
        v_min.min(v_kp + sum_b_minus.value() - s_t - 1.0)
    } else {
        v.iter()
            .zip(ub.iter())
            .map(|(&vi_raw, &ui_raw)| {
                scale_by_pow2_exp(vi_raw, -scale_exp) - scale_by_pow2_exp(ui_raw, -scale_exp)
            })
            .fold(f64::INFINITY, f64::min)
    };

    let mut theta_hi = if let Some(km) = k_neg_inf {
        let mut sum_b_plus = CompSum::new();
        for (i, (&vi_raw, &li_raw)) in v.iter().zip(lb.iter()).enumerate() {
            if i == km {
                continue;
            }
            let vi = scale_by_pow2_exp(vi_raw, -scale_exp);
            let li = scale_bound_pow2(li_raw, -scale_exp);
            sum_b_plus.add((vi - v_max).max(li));
        }
        let v_km = scale_by_pow2_exp(v[km], -scale_exp);
        v_max.max(v_km + sum_b_plus.value() - s_t + 1.0)
    } else {
        v.iter()
            .zip(lb.iter())
            .map(|(&vi_raw, &li_raw)| {
                scale_by_pow2_exp(vi_raw, -scale_exp) - scale_by_pow2_exp(li_raw, -scale_exp)
            })
            .fold(f64::NEG_INFINITY, f64::max)
    };

    if !theta_lo.is_finite() || !theta_hi.is_finite() {
        return Err(SoError::NumericalInstability(
            "project_box_simplex: dual bracket overflowed finite f64".to_owned(),
        ));
    }

    let eval_phi = |theta: f64| -> (f64, usize) {
        let mut sum_x = CompSum::new();
        let mut m_free = 0usize;
        for (&vi_raw, (&li_raw, &ui_raw)) in v.iter().zip(lb.iter().zip(ub.iter())) {
            let vi = scale_by_pow2_exp(vi_raw, -scale_exp);
            let li = scale_bound_pow2(li_raw, -scale_exp);
            let ui = scale_bound_pow2(ui_raw, -scale_exp);
            let raw = vi - theta;
            if raw <= li {
                sum_x.add(li);
            } else if raw >= ui {
                sum_x.add(ui);
            } else {
                sum_x.add(raw);
                m_free += 1;
            }
        }
        sum_x.add(-s_t);
        (sum_x.value(), m_free)
    };

    let phi_tol = 4.0 * pf * f64::EPSILON * s_t.abs().max(1.0);
    let mut theta = theta_lo.midpoint(theta_hi);

    for _ in 0..80 {
        let (phi, m_free) = eval_phi(theta);
        if phi > 0.0 {
            theta_lo = theta_lo.max(theta);
        } else if phi < 0.0 {
            theta_hi = theta_hi.min(theta);
        } else {
            break;
        }
        if phi.abs() <= phi_tol
            || (theta_hi - theta_lo)
                <= 2.0 * f64::EPSILON * theta_lo.abs().max(theta_hi.abs()).max(1.0)
        {
            break;
        }
        let next_theta = if m_free > 0 {
            let cand = theta + phi / (m_free as f64);
            if cand > theta_lo && cand < theta_hi {
                cand
            } else {
                theta_lo.midpoint(theta_hi)
            }
        } else {
            theta_lo.midpoint(theta_hi)
        };
        theta = next_theta;
    }

    // Exact free-set mean polish if interior free coordinates exist.
    let (phi_final, m_free) = eval_phi(theta);
    if m_free > 0 {
        let theta_polish = theta + phi_final / (m_free as f64);
        if theta_polish.is_finite() {
            let (phi_pol, _) = eval_phi(theta_polish);
            if phi_pol.abs() <= phi_final.abs() {
                theta = theta_polish;
            }
        }
    }

    for (vi_slot, (&li_raw, &ui_raw)) in v.iter_mut().zip(lb.iter().zip(ub.iter())) {
        let vi = scale_by_pow2_exp(*vi_slot, -scale_exp);
        let li = scale_bound_pow2(li_raw, -scale_exp);
        let ui = scale_bound_pow2(ui_raw, -scale_exp);
        let clamped_scaled = (vi - theta).clamp(li, ui);
        *vi_slot = scale_by_pow2_exp(clamped_scaled, scale_exp).clamp(li_raw, ui_raw);
    }
    Ok(())
}

/// Configuration for Beck–Teboulle FISTA with adaptive backtracking and restart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FistaConfig {
    /// Stopping tolerances (`grad_tol` tests the proximal gradient mapping norm) and budget.
    pub optim: OptimConfig,
    /// Initial Lipschitz smoothness estimate $L_0 > 0$ (default `1.0`).
    pub initial_lipschitz: f64,
    /// Backtracking multiplier $\eta > 1$ when the quadratic upper bound fails (default `2.0`).
    pub backtrack_factor: f64,
    /// Enable O'Donoghue–Candès (2015) adaptive gradient restart (default `true`).
    pub adaptive_restart: bool,
}

impl Default for FistaConfig {
    fn default() -> Self {
        Self {
            optim: OptimConfig::default(),
            initial_lipschitz: 1.0,
            backtrack_factor: 2.0,
            adaptive_restart: true,
        }
    }
}

impl FistaConfig {
    /// Validate FISTA configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn validate(&self) -> SoResult<()> {
        self.optim.validate()?;
        validate_positive("FistaConfig::initial_lipschitz", self.initial_lipschitz)?;
        validate_positive("FistaConfig::backtrack_factor", self.backtrack_factor)?;
        if self.backtrack_factor <= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "FistaConfig::backtrack_factor must exceed 1.0, got {}",
                self.backtrack_factor
            )));
        }
        Ok(())
    }
}

/// Minimize a composite convex objective $f(x) + g(x)$ via Beck–Teboulle (2009) FISTA
/// with adaptive Lipschitz backtracking and O'Donoghue–Candès (2015) gradient restart.
///
/// The closure `prox(v, step, out)` must write $\operatorname{prox}_{\text{step} \cdot g}(v)$
/// into `out` (e.g., simplex projection, soft-thresholding, or box projection).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid inputs or config,
/// or propagates errors from `smooth` or `prox`.
pub fn minimize_fista<F, P>(
    smooth: &F,
    mut prox: P,
    x0: &[f64],
    config: &FistaConfig,
) -> SoResult<OptimResult>
where
    F: DiffObjective + ?Sized,
    P: FnMut(&[f64], f64, &mut [f64]) -> SoResult<()>,
{
    validate_x0(x0)?;
    config.validate()?;

    let n = x0.len();
    let mut x = x0.to_vec();
    let mut y = x.clone();
    let mut grad_y = vec![0.0_f64; n];
    let mut v_buf = vec![0.0_f64; n];
    let mut x_next = vec![0.0_f64; n];
    let mut dx = vec![0.0_f64; n];
    let mut x_check = vec![0.0_f64; n];

    let mut t = 1.0_f64;
    let mut lip = config.initial_lipschitz;
    let mut n_evals = 0usize;
    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;
    let mut f_cur = smooth.value(&x)?;
    n_evals += 1;
    let mut last_pg_norm = f64::INFINITY;

    for iter in 0..config.optim.max_iter {
        iterations = iter + 1;

        let f_y = smooth.value_and_grad(&y, &mut grad_y)?;
        n_evals += 1;
        if !f_y.is_finite() || !grad_y.iter().all(|g| g.is_finite()) {
            return Err(SoError::NumericalInstability(
                "minimize_fista: non-finite smooth value or gradient".to_owned(),
            ));
        }

        // Mild adaptive decrease of Lipschitz estimate before backtracking
        lip = (lip * 0.9).max(1e-8);

        let mut accepted_f: Option<f64> = None;
        for _ in 0..60 {
            let step = 1.0 / lip;
            for ((vb, &yi), &gi) in v_buf.iter_mut().zip(y.iter()).zip(grad_y.iter()) {
                *vb = yi - step * gi;
            }
            prox(&v_buf, step, &mut x_next)?;

            for ((d, &xn), &yi) in dx.iter_mut().zip(x_next.iter()).zip(y.iter()) {
                *d = xn - yi;
            }
            let quad_upper = f_y + vec_dot(&grad_y, &dx)? + 0.5 * lip * vec_dot(&dx, &dx)?;

            n_evals += 1;
            if let Ok(f_next) = smooth.value(&x_next)
                && f_next.is_finite()
                && f_next <= quad_upper + 1e-12 * f_y.abs().max(1.0)
            {
                accepted_f = Some(f_next);
                break;
            }
            lip *= config.backtrack_factor;
        }

        let Some(f_next) = accepted_f else {
            status = OptimStatus::LineSearchFailed;
            break;
        };

        let pg_y = lip * inf_norm(&dx);
        let mut step_inf = 0.0_f64;
        let mut restart_dot = 0.0_f64;
        for ((&xn, &xo), &yi) in x_next.iter().zip(x.iter()).zip(y.iter()) {
            let diff = xn - xo;
            step_inf = step_inf.max(diff.abs());
            restart_dot += (yi - xn) * diff;
        }

        // O'Donoghue-Candes (2015) adaptive gradient restart
        let (t_next, restarted) = if config.adaptive_restart && restart_dot > 0.0 {
            (1.0, true)
        } else {
            (0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt()), false)
        };

        if restarted {
            y.copy_from_slice(&x_next);
        } else {
            let beta = (t - 1.0) / t_next;
            for ((yi, &xn), &xo) in y.iter_mut().zip(x_next.iter()).zip(x.iter()) {
                *yi = xn + beta * (xn - xo);
            }
        }

        x.copy_from_slice(&x_next);
        f_cur = f_next;
        t = t_next;
        last_pg_norm = pg_y;

        // Verify exact proximal gradient mapping at x when candidate looks converged
        if pg_y <= config.optim.grad_tol || step_inf <= config.optim.x_tol {
            let f_x = smooth.value_and_grad(&x, &mut grad_y)?;
            n_evals += 1;
            let step = 1.0 / lip;
            for ((vb, &xi), &gi) in v_buf.iter_mut().zip(x.iter()).zip(grad_y.iter()) {
                *vb = xi - step * gi;
            }
            prox(&v_buf, step, &mut x_check)?;
            let mut true_pg = 0.0_f64;
            for (&xi, &xc) in x.iter().zip(x_check.iter()) {
                true_pg = true_pg.max(lip * (xi - xc).abs());
            }
            f_cur = f_x;
            last_pg_norm = true_pg;
            if true_pg <= config.optim.grad_tol {
                status = OptimStatus::Converged;
                break;
            }
        }
    }

    let mut final_grad = vec![0.0_f64; n];
    let _ = smooth.value_and_grad(&x, &mut final_grad);

    Ok(OptimResult {
        x,
        value: f_cur,
        grad: Some(final_grad),
        grad_norm: last_pg_norm,
        iterations,
        n_evals,
        converged: status == OptimStatus::Converged,
        status,
        inv_hessian: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::ScalarObjective;
    use so_linalg::mat_from_row_major;

    #[test]
    fn elastic_net_cd_and_path_satisfy_exact_subgradient_kkt() {
        // Synthetic regression dataset with 12 obs x 5 features (correlated columns)
        let n = 12;
        let p = 5;
        let mut x_data = Vec::with_capacity(n * p);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f64) - 5.5;
            let x0 = t * 0.4;
            let x1 = (t * 0.7).sin();
            let x2 = x0 * 0.6 + (t * 0.3).cos();
            let x3 = (t * 1.1).cos();
            let x4 = 0.2 * x1 - 0.3 * x3 + 0.1 * t;
            x_data.extend_from_slice(&[x0, x1, x2, x3, x4]);
            y.push(1.5 + 2.0 * x0 - 1.2 * x1 + 0.5 * x3 + 0.05 * (t * 1.7).sin());
        }
        let x = mat_from_row_major(&x_data, n, p).unwrap();

        // ElasticNet (alpha = 0.7) single lambda
        let cfg = CoordinateDescentConfig {
            alpha: 0.7,
            fit_intercept: true,
            non_negative: false,
            max_iter: 10_000,
            tol: 1e-11,
            penalty_factors: None,
        };
        let lam_max = compute_lambda_max(x.as_ref(), &y, None, &cfg).unwrap();
        assert!(lam_max > 0.0);

        let res = solve_elastic_net_cd(x.as_ref(), &y, None, 0.2 * lam_max, &cfg).unwrap();
        assert!(res.converged, "kkt={:.3e}", res.max_kkt_violation);
        assert!(res.max_kkt_violation < 1e-10);

        // Verify exact KKT manually from first principles
        let mut resid = vec![0.0; n];
        for i in 0..n {
            let mut pred = res.intercept;
            for j in 0..p {
                pred += x[(i, j)] * res.coef[j];
            }
            resid[i] = y[i] - pred;
        }
        let lam = 0.2 * lam_max;
        let l1 = lam * cfg.alpha;
        let l2 = lam * (1.0 - cfg.alpha);
        for j in 0..p {
            let mut g = 0.0;
            for i in 0..n {
                g -= x[(i, j)] * resid[i] / (n as f64);
            }
            g += l2 * res.coef[j];
            if res.coef[j] == 0.0 {
                assert!(g.abs() <= l1 + 1e-10, "zero coef KKT violated at j={j}");
            } else {
                assert!(
                    (g + l1 * res.coef[j].signum()).abs() < 1e-10,
                    "nonzero coef KKT violated at j={j}"
                );
            }
        }

        // Warm-start path from lam_max down to 0.01 * lam_max
        let path_lams: Vec<f64> = (0..10)
            .map(|k| lam_max * (0.01_f64).powf((k as f64) / 9.0))
            .collect();
        let path = solve_elastic_net_path(x.as_ref(), &y, None, &path_lams, &cfg).unwrap();
        assert_eq!(path.coefs.len(), 10);
        // At lambda_max (with 1e-12 guard for floating-point rounding), all coefficients vanish
        assert!(path.coefs[0].iter().all(|&b| b.abs() < 1e-12));
        let zero_res =
            solve_elastic_net_cd(x.as_ref(), &y, None, lam_max * (1.0 + 1e-9), &cfg).unwrap();
        assert!(zero_res.coef.iter().all(|&b| b == 0.0));
        for (k, (&conv, &kkt)) in path
            .converged
            .iter()
            .zip(path.max_kkt_violations.iter())
            .enumerate()
        {
            assert!(conv && kkt < 1e-10, "path step {k} kkt={kkt:.3e}");
        }
    }

    #[test]
    fn fista_with_simplex_projection_solves_simplex_quadratic() {
        // min 0.5 * ||A w - b||_2^2  s.t.  w >= 0, sum(w) = 1
        struct SimplexQuad {
            a: Vec<[f64; 3]>,
            b: Vec<f64>,
        }
        impl ScalarObjective for SimplexQuad {
            fn value(&self, w: &[f64]) -> SoResult<f64> {
                let mut s = 0.0;
                for (row, &bi) in self.a.iter().zip(self.b.iter()) {
                    let r = row[0] * w[0] + row[1] * w[1] + row[2] * w[2] - bi;
                    s += 0.5 * r * r;
                }
                Ok(s)
            }
        }
        impl DiffObjective for SimplexQuad {
            fn value_and_grad(&self, w: &[f64], grad: &mut [f64]) -> SoResult<f64> {
                grad.fill(0.0);
                let mut s = 0.0;
                for (row, &bi) in self.a.iter().zip(self.b.iter()) {
                    let r = row[0] * w[0] + row[1] * w[1] + row[2] * w[2] - bi;
                    s += 0.5 * r * r;
                    grad[0] += row[0] * r;
                    grad[1] += row[1] * r;
                    grad[2] += row[2] * r;
                }
                Ok(s)
            }
        }

        // True simplex point w* = [0.6, 0.0, 0.4] (boundary on coord 1)
        let a = vec![
            [1.0, 0.2, 0.0],
            [0.0, 1.5, 1.0],
            [0.5, -0.5, 2.0],
            [2.0, 0.1, -0.5],
        ];
        let b: Vec<f64> = a.iter().map(|r| 0.6 * r[0] + 0.4 * r[2]).collect();
        let obj = SimplexQuad { a, b };

        let cfg = FistaConfig {
            optim: OptimConfig {
                max_iter: 1000,
                grad_tol: 1e-11,
                f_tol: 1e-15,
                x_tol: 1e-15,
            },
            initial_lipschitz: 1.0,
            backtrack_factor: 2.0,
            adaptive_restart: true,
        };

        let res = minimize_fista(
            &obj,
            |v, _step, out| {
                out.copy_from_slice(v);
                project_simplex_in_place(out, 1.0)
            },
            &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            &cfg,
        )
        .unwrap();

        assert!(
            res.converged,
            "status={:?}, pg={}",
            res.status, res.grad_norm
        );
        assert!((res.x[0] - 0.6).abs() < 1e-9, "w={:?}", res.x);
        assert!(res.x[1].abs() < 1e-9, "w={:?}", res.x);
        assert!((res.x[2] - 0.4).abs() < 1e-9, "w={:?}", res.x);
        assert!((res.x.iter().sum::<f64>() - 1.0).abs() < 1e-13);
    }

    #[test]
    fn gram_validate_psd_handles_extreme_scales_overflow_and_subnormal_indefiniteness() {
        // 1. Valid PSD Gram matrices across [1e-320, 1e308] succeed with accurate finite spectrum.
        for &c in &[1e-320_f64, 1e-160, 1.0, 1e160, 1.0e308] {
            let g = Mat::from_fn(2, 2, |i, j| if i == j { c } else { 0.5 * c });
            let stats = GramSufficientStats {
                xtx: g.as_ref(),
                xty: &[0.0, 0.0],
                n: 10,
                x_mean: None,
                y_mean: None,
            };
            let v = stats.validate_psd().unwrap();
            assert!(v.eigenvalues.iter().all(|e| e.is_finite() && *e >= 0.0));
            let rel_tol = if c < f64::MIN_POSITIVE { 1e-3 } else { 1e-13 };
            assert!(
                ((v.eigenvalues[0] - 0.5 * c) / (0.5 * c)).abs() <= rel_tol,
                "c={c:e}, e0={:e}",
                v.eigenvalues[0]
            );
            assert!(
                ((v.eigenvalues[1] - 1.5 * c) / (1.5 * c)).abs() <= rel_tol,
                "c={c:e}, e1={:e}",
                v.eigenvalues[1]
            );
        }

        // 2. Overflow-safe asymmetry rejection near f64::MAX (gij - gji would overflow without 0.5 scaling).
        let huge_asym = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) | (1, 1) => 1.2e308,
            (0, 1) => 1.0e308,
            _ => -1.0e308,
        });
        assert!(matches!(
            GramSufficientStats {
                xtx: huge_asym.as_ref(),
                xty: &[0.0, 0.0],
                n: 10,
                x_mean: None,
                y_mean: None,
            }
            .validate_psd(),
            Err(SoError::InvalidInput(_))
        ));

        // 3. Overflowing spectrum (4x4 all-1e308 => lambda_max = 4e308 > f64::MAX) must reject explicitly.
        let overflow_gram = Mat::from_fn(4, 4, |_, _| 1.0e308);
        assert!(matches!(
            GramSufficientStats {
                xtx: overflow_gram.as_ref(),
                xty: &[0.0; 4],
                n: 10,
                x_mean: None,
                y_mean: None,
            }
            .validate_psd(),
            Err(SoError::NumericalInstability(_))
        ));

        // 4. Subnormal indefinite 3x3 Gram matrix passing diagonal & Cauchy-Schwarz checks
        //    (G_ii = 1e-320, G_01 = G_02 = 0.9e-320, G_12 = -0.9e-320 => lambda_min = -0.8e-320)
        //    must be rejected with NumericalInstability (no -1e-8 * lam_ref underflow to -0.0).
        let c = 1e-320_f64;
        let sub_indef = Mat::from_fn(3, 3, |i, j| match (i, j) {
            (0, 0) | (1, 1) | (2, 2) => c,
            (0, 1) | (1, 0) | (0, 2) | (2, 0) => 0.9 * c,
            _ => -0.9 * c,
        });
        assert!(matches!(
            GramSufficientStats {
                xtx: sub_indef.as_ref(),
                xty: &[0.0; 3],
                n: 10,
                x_mean: None,
                y_mean: None,
            }
            .validate_psd(),
            Err(SoError::NumericalInstability(_))
        ));

        // 5. Subnormal negative diagonal must also reject cleanly via normalized s_d threshold.
        let sub_neg_diag = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) => c,
            (1, 1) => -c,
            _ => 0.0,
        });
        assert!(matches!(
            GramSufficientStats {
                xtx: sub_neg_diag.as_ref(),
                xty: &[0.0, 0.0],
                n: 10,
                x_mean: None,
                y_mean: None,
            }
            .validate_psd(),
            Err(SoError::NumericalInstability(_))
        ));

        // 6. Phase C regression: near-f64::MAX rotated SPD 2x2 block combined with benign
        //    negative jitter g[2,2] = -1e296 must project cleanly to finite g_psd (no +Inf leak).
        let near_max_jitter = Mat::from_fn(3, 3, |i, j| match (i, j) {
            (0, 0) => 1.797_693_134_862_315_5e308,
            (0, 1) | (1, 0) => -1.902_297_227_095_462_3e291,
            (1, 1) => f64::MAX,
            (2, 2) => -1.0e296,
            _ => 0.0,
        });
        let v_near_max = GramSufficientStats {
            xtx: near_max_jitter.as_ref(),
            xty: &[0.0; 3],
            n: 10,
            x_mean: None,
            y_mean: None,
        }
        .validate_psd()
        .unwrap();
        assert!(so_linalg::validate_finite_mat("PSD Gram", v_near_max.g_psd.as_ref()).is_ok());
        assert!(
            v_near_max
                .eigenvalues
                .iter()
                .all(|e| e.is_finite() && *e >= 0.0)
        );

        // 7. Phase C regression: high-scale Cauchy-Schwarz violation near f64::MAX
        //    (|g01| = 0.6 * MAX > sqrt(MAX * 0.25 * MAX) = 0.5 * MAX) must reject cleanly
        //    (no bound_s overflow to +Inf).
        let cs_near_max = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) => f64::MAX,
            (1, 1) => 0.25 * f64::MAX,
            _ => 0.6 * f64::MAX,
        });
        assert!(matches!(
            GramSufficientStats {
                xtx: cs_near_max.as_ref(),
                xty: &[0.0, 0.0],
                n: 10,
                x_mean: None,
                y_mean: None,
            }
            .validate_psd(),
            Err(SoError::NumericalInstability(_))
        ));
    }

    #[test]
    fn standardize_columns_and_unscale_elastic_net_validate_and_match_exact_scaling() {
        // Column 0: varying, Column 1: constant (zero variance), Column 2: large scale
        let x = mat_from_row_major(
            &[
                1.0, 7.0, 1000.0, 2.0, 7.0, 2000.0, 4.0, 7.0, 3000.0, 5.0, 7.0, 5000.0,
            ],
            4,
            3,
        )
        .unwrap();
        let w = [1.0, 2.0, 2.0, 1.0];

        let std_res = standardize_columns(x.as_ref(), Some(&w), true).unwrap();
        assert_eq!(std_res.means.len(), 3);
        assert_eq!(std_res.stds.len(), 3);
        // Constant column gets exact zero std and zero standardized entries.
        assert_eq!(std_res.means[1], 7.0);
        assert_eq!(std_res.stds[1], 0.0);
        for i in 0..4 {
            assert_eq!(std_res.x[(i, 1)], 0.0);
        }
        // Weighted mean of standardized active columns is 0, weighted variance is 1.
        let w_sum: f64 = w.iter().sum();
        for j in [0usize, 2] {
            let mu_s: f64 = (0..4).map(|i| (w[i] / w_sum) * std_res.x[(i, j)]).sum();
            let var_s: f64 = (0..4)
                .map(|i| (w[i] / w_sum) * std_res.x[(i, j)].powi(2))
                .sum();
            assert!(mu_s.abs() < 1e-14, "col {j} mean={mu_s}");
            assert!((var_s - 1.0).abs() < 1e-14, "col {j} var={var_s}");
        }

        // Round-trip ElasticNet unscaling matches predictions identically on original X.
        let y = [2.5, 4.1, 6.2, 8.9];
        let cfg = CoordinateDescentConfig {
            alpha: 0.5,
            fit_intercept: true,
            non_negative: false,
            max_iter: 10_000,
            tol: 1e-12,
            penalty_factors: None,
        };
        let mut solved = solve_elastic_net_cd(std_res.x.as_ref(), &y, Some(&w), 0.1, &cfg).unwrap();
        let pred_std: Vec<f64> = (0..4)
            .map(|i| {
                solved.intercept
                    + (0..3)
                        .map(|j| std_res.x[(i, j)] * solved.coef[j])
                        .sum::<f64>()
            })
            .collect();
        unscale_elastic_net(
            &mut solved.coef,
            &mut solved.intercept,
            &std_res.means,
            &std_res.stds,
            true,
        )
        .unwrap();
        assert_eq!(solved.coef[1], 0.0);
        for (i, &ps) in pred_std.iter().enumerate() {
            let pred_orig =
                solved.intercept + (0..3).map(|j| x[(i, j)] * solved.coef[j]).sum::<f64>();
            assert!(
                (pred_orig - ps).abs() < 1e-12,
                "row {i}: orig={pred_orig} vs std={ps}"
            );
        }

        // Non-finite, negative weight, negative std, and dimension-mismatch validation.
        let mut x_nan = x.clone();
        x_nan[(1, 0)] = f64::NAN;
        assert!(matches!(
            standardize_columns(x_nan.as_ref(), None, true),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            standardize_columns(x.as_ref(), Some(&[1.0, -0.5, 1.0, 1.0]), true),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            standardize_columns(x.as_ref(), Some(&[0.0, 0.0, 0.0, 0.0]), true),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            standardize_columns(x.as_ref(), Some(&[1.0, 1.0]), true),
            Err(SoError::DimensionMismatch { .. })
        ));

        let mut c = [1.0, 2.0];
        let mut b0 = 0.5;
        assert!(matches!(
            unscale_elastic_net(&mut c, &mut b0, &[0.0, 0.0], &[1.0, -1.0], true),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            unscale_elastic_net(&mut c, &mut b0, &[0.0], &[1.0, 1.0], true),
            Err(SoError::DimensionMismatch { .. })
        ));
        let mut b0_nan = f64::NAN;
        assert!(matches!(
            unscale_elastic_net(&mut c, &mut b0_nan, &[0.0, 0.0], &[1.0, 1.0], true),
            Err(SoError::NonFiniteInput { .. })
        ));
    }

    #[test]
    fn gram_accumulator_chan_merge_shift_invariance_and_constant_column_fix() {
        // Synthetic dataset with exact dyadic values so +1e8 shifts are 0-ULP exact inputs.
        let rows = [
            ([1.0, -2.0, 0.5], 3.25),
            ([2.5, 0.5, -1.0], -0.75),
            ([-0.5, 3.0, 2.0], 5.0),
            ([4.0, -1.0, 1.5], 2.5),
            ([0.25, 1.25, -0.75], 1.0),
            ([-1.5, -0.5, 3.0], 4.75),
        ];
        let mut full = GramAccumulator::zeros(3).unwrap();
        let mut part_a = GramAccumulator::zeros(3).unwrap();
        let mut part_b = GramAccumulator::zeros(3).unwrap();
        for (idx, &(x, y)) in rows.iter().enumerate() {
            full.add_row(&x, y).unwrap();
            if idx < 3 {
                part_a.add_row(&x, y).unwrap();
            } else {
                part_b.add_row(&x, y).unwrap();
            }
        }
        part_a.add_assign(&part_b).unwrap();
        assert_eq!(full.n(), 6);
        assert_eq!(part_a.n(), 6);

        let c_full = full.center().unwrap();
        let c_merged = part_a.center().unwrap();
        for i in 0..3 {
            assert!((c_full.x_mean[i] - c_merged.x_mean[i]).abs() < 1e-13);
            assert!((c_full.xty_c[i] - c_merged.xty_c[i]).abs() < 1e-13);
            for j in 0..3 {
                assert!((c_full.xtx_c[(i, j)] - c_merged.xtx_c[(i, j)]).abs() < 1e-13);
            }
        }

        // Direct MSE reference parity (exact dyadic beta & beta0 so +1e8 shifted intercept is exact)
        let beta = [0.75, -0.5, 1.25];
        let beta0 = 1.25;
        let direct_mse: f64 = rows
            .iter()
            .map(|&(x, y)| {
                let pred = beta0 + x[0] * beta[0] + x[1] * beta[1] + x[2] * beta[2];
                (y - pred).powi(2)
            })
            .sum::<f64>()
            / (rows.len() as f64);
        assert!((full.mse(&beta, beta0).unwrap() - direct_mse).abs() < 1e-13);
        assert!((c_full.mse(&beta, beta0).unwrap() - direct_mse).abs() < 1e-13);

        // +1e8 shift invariance on centered Gram & MSE
        let shift = 1.0e8;
        let mut shifted = GramAccumulator::zeros(3).unwrap();
        for &(x, y) in &rows {
            shifted
                .add_row(&[x[0] + shift, x[1] + shift, x[2] + shift], y + shift)
                .unwrap();
        }
        let c_sh = shifted.center().unwrap();
        for i in 0..3 {
            assert!((c_sh.xty_c[i] - c_full.xty_c[i]).abs() < 1e-11);
            for j in 0..3 {
                assert!((c_sh.xtx_c[(i, j)] - c_full.xtx_c[(i, j)]).abs() < 1e-11);
            }
        }
        let beta0_sh = beta0 + shift - shift * beta.iter().sum::<f64>();
        assert!((shifted.mse(&beta, beta0_sh).unwrap() - direct_mse).abs() < 1e-11);

        // Constant non-dyadic column [1/3; 5] passes both GramAccumulator::center and
        // center_gram_sufficient_stats + validate_psd with exact 0 eigenvalues.
        let val = 1.0 / 3.0;
        let mut const_acc = GramAccumulator::zeros(1).unwrap();
        for _ in 0..5 {
            const_acc.add_row(&[val], 1.0).unwrap();
        }
        let c_const = const_acc.center().unwrap();
        let v_const = c_const.as_stats().validate_psd().unwrap();
        assert_eq!(v_const.eigenvalues, vec![0.0]);

        let g_raw = Mat::from_fn(1, 1, |_, _| 5.0 * val * val);
        let (gc, cc, xm, ym) =
            center_gram_sufficient_stats(g_raw.as_ref(), &[5.0 * val], &[5.0 * val], 5.0, 5)
                .unwrap();
        let stats_raw = GramSufficientStats {
            xtx: gc.as_ref(),
            xty: &cc,
            n: 5,
            x_mean: Some(&xm),
            y_mean: Some(ym),
        };
        assert_eq!(stats_raw.validate_psd().unwrap().eigenvalues, vec![0.0]);

        // Atomic overflow guard & empty/zero errors
        assert!(matches!(
            GramAccumulator::zeros(0),
            Err(SoError::InvalidInput(_))
        ));
        let empty = GramAccumulator::zeros(2).unwrap();
        assert!(matches!(
            empty.center(),
            Err(SoError::InsufficientObservations { .. })
        ));
        assert!(matches!(
            empty.mse(&[0.0, 0.0], 0.0),
            Err(SoError::InsufficientObservations { .. })
        ));
        let mut atomic = GramAccumulator::zeros(1).unwrap();
        atomic.add_row(&[2.0], 3.0).unwrap();
        assert!(matches!(
            atomic.add_row(&[1.0e200], 1.0e200),
            Err(SoError::NumericalInstability(_))
        ));
        assert_eq!(atomic.n(), 1);
        assert_eq!(atomic.as_stats().xtx[(0, 0)], 4.0);
        assert_eq!(atomic.as_stats().xty[0], 6.0);
    }

    #[test]
    fn project_box_simplex_kkt_invariance_infinite_bounds_and_infeasibility() {
        // 1. Matches project_simplex when lb = 0, ub = +Inf, target_sum = r > 0.
        let v = [1.5, -0.3, 2.2, 0.4, -1.1];
        let r = 2.5;
        let p_ref = project_simplex(&v, r).unwrap();
        let p_box = project_box_simplex(&v, &[0.0; 5], &[f64::INFINITY; 5], r).unwrap();
        for (&a, &b) in p_ref.iter().zip(p_box.iter()) {
            assert!((a - b).abs() < 1e-13 * r);
        }

        // 2. Unbounded hyperplane projection (lb = -Inf, ub = +Inf) equals v - ((sum v - s)/p) * 1.
        let s = -1.25;
        let p_hyp =
            project_box_simplex(&v, &[f64::NEG_INFINITY; 5], &[f64::INFINITY; 5], s).unwrap();
        let shift = (v.iter().sum::<f64>() - s) / 5.0;
        for (&vi, &xi) in v.iter().zip(p_hyp.iter()) {
            assert!((xi - (vi - shift)).abs() < 1e-14);
        }

        // 3. Mixed finite and infinite bounds with shift and extreme scale equivariance.
        let lb = [-0.5, 0.1, f64::NEG_INFINITY, 0.0, -1.0];
        let ub = [0.6, 0.4, 1.5, f64::INFINITY, 0.2];
        let target = 1.0;
        let x_star = project_box_simplex(&v, &lb, &ub, target).unwrap();
        assert!((x_star.iter().sum::<f64>() - target).abs() < 1e-14);
        for ((&xi, &li), &ui) in x_star.iter().zip(lb.iter()).zip(ub.iter()) {
            assert!(xi >= li && xi <= ui);
        }

        // Shift invariance: (v + c, lb + c, ub + c, s + p * c) -> x* + c.
        let c_shift = 100.0;
        let v_sh: Vec<f64> = v.iter().map(|&x| x + c_shift).collect();
        let lb_sh: Vec<f64> = lb.iter().map(|&x| x + c_shift).collect();
        let ub_sh: Vec<f64> = ub.iter().map(|&x| x + c_shift).collect();
        let x_sh = project_box_simplex(&v_sh, &lb_sh, &ub_sh, target + 5.0 * c_shift).unwrap();
        for (&xs, &xo) in x_sh.iter().zip(x_star.iter()) {
            assert!((xs - (xo + c_shift)).abs() < 1e-12);
        }

        // Extreme scale equivariance across [1e-250, 1e250].
        for &scale in &[1.0e-250_f64, 1.0e250_f64] {
            let v_sc: Vec<f64> = v.iter().map(|&x| x * scale).collect();
            let lb_sc: Vec<f64> = lb
                .iter()
                .map(|&x| if x.is_finite() { x * scale } else { x })
                .collect();
            let ub_sc: Vec<f64> = ub
                .iter()
                .map(|&x| if x.is_finite() { x * scale } else { x })
                .collect();
            let x_sc = project_box_simplex(&v_sc, &lb_sc, &ub_sc, target * scale).unwrap();
            for (&xs, &xo) in x_sc.iter().zip(x_star.iter()) {
                assert!((xs - xo * scale).abs() <= 1e-12 * scale);
            }
        }

        // 4. Negative & infeasibility checks.
        assert!(matches!(
            project_box_simplex(&[1.0, 2.0], &[1.0, 1.0], &[0.5, 2.0], 1.5),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            project_box_simplex(&[1.0, 2.0], &[1.0, 1.0], &[2.0, 2.0], 1.5),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            project_box_simplex(&[1.0, 2.0], &[0.0, 0.0], &[0.5, 0.5], 1.5),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            project_box_simplex(
                &[1.0, 2.0],
                &[f64::INFINITY, 0.0],
                &[f64::INFINITY, 1.0],
                1.0
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            project_box_simplex(&[1.0, 2.0], &[0.0, 0.0], &[f64::NEG_INFINITY, 1.0], 1.0),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            project_box_simplex(&[1.0, f64::NAN], &[0.0, 0.0], &[1.0, 1.0], 1.0),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            project_box_simplex(&[1.0, 2.0], &[0.0, 0.0], &[1.0, 1.0], f64::INFINITY),
            Err(SoError::NonFiniteInput { .. })
        ));
    }

    #[test]
    fn log_lambda_grid_gram_lambda_max_and_collinear_active_set_nnls() {
        // 1. Descending log-spaced grid with exact pinned endpoints.
        let grid = log_lambda_grid(1e-4, 1e2, 7).unwrap();
        assert_eq!(grid.len(), 7);
        assert_eq!(grid[0], 1e2);
        assert_eq!(grid[6], 1e-4);
        for w in grid.windows(2) {
            assert!(w[0] > w[1]);
        }
        assert!(matches!(
            log_lambda_grid(1.0, 0.5, 5),
            Err(SoError::InvalidInput(_))
        ));

        // 2. compute_gram_lambda_max matches compute_lambda_max on centered Gram.
        let x = mat_from_row_major(&[1.0, 2.0, 2.0, 1.0, 3.0, 4.0, 4.0, 3.0], 4, 2).unwrap();
        let y = [1.0, 2.5, 3.0, 5.0];
        let cfg = CoordinateDescentConfig::default();
        let mut acc = GramAccumulator::zeros(2).unwrap();
        for i in 0..4 {
            acc.add_row(&[x[(i, 0)], x[(i, 1)]], y[i]).unwrap();
        }
        let centered = acc.center().unwrap();
        let lmax_raw = compute_lambda_max(x.as_ref(), &y, None, &cfg).unwrap();
        let lmax_gram = compute_gram_lambda_max(&centered.as_stats(), &cfg).unwrap();
        assert!((lmax_raw - lmax_gram).abs() < 1e-13);

        // 3. Strongly collinear pair (rho = 1 - 1e-9), lambda = 0, both true weights positive.
        let rho = 1.0 - 1.0e-9;
        let g_coll = mat_from_row_major(&[1.0, rho, rho, 1.0], 2, 2).unwrap();
        let b_true = [0.6, 0.4];
        let c_coll = [
            g_coll[(0, 0)] * b_true[0] + g_coll[(0, 1)] * b_true[1],
            g_coll[(1, 0)] * b_true[0] + g_coll[(1, 1)] * b_true[1],
        ];
        let sol = solve_non_negative_gram_ridge_active_set(
            g_coll.as_ref(),
            &c_coll,
            100,
            0.0,
            None,
            1e-11,
        )
        .unwrap();
        assert!((sol[0] - b_true[0]).abs() < 1e-5, "sol={sol:?}");
        assert!((sol[1] - b_true[1]).abs() < 1e-5, "sol={sol:?}");

        // 4. Inconsistent rank-deficient Gram at lambda = 0 rejects with SingularMatrix.
        let g_bad = mat_from_row_major(&[1.0, -1.0, -1.0, 1.0], 2, 2).unwrap();
        assert!(matches!(
            solve_non_negative_gram_ridge_active_set(
                g_bad.as_ref(),
                &[1.0, 1.0],
                10,
                0.0,
                None,
                1e-11
            ),
            Err(SoError::SingularMatrix(_))
        ));
    }

    #[test]
    fn phase_c_regressions_box_simplex_active_set_subnormal_mse_and_constant_center() {
        // Finding #1: 1e-20 scale box-simplex projection must preserve full precision & sum.
        let x_tiny = project_box_simplex(
            &[4.0e-20, 3.0e-20, 1.0e-20, -1.0e-20],
            &[0.0; 4],
            &[2.0e-20; 4],
            2.0e-20,
        )
        .unwrap();
        let expected_tiny = [1.5e-20, 0.5e-20, 0.0, 0.0];
        for (&got, &want) in x_tiny.iter().zip(expected_tiny.iter()) {
            assert!((got - want).abs() <= 1e-34, "got={x_tiny:?}");
        }
        assert!((x_tiny.iter().sum::<f64>() - 2.0e-20).abs() <= 1e-34);

        // Finding #2A: large n = 10_000_000 collinear SPD Gram must not ping-pong.
        let g_large_n = mat_from_row_major(&[1.0, 1.0 - 1.5e-9, 1.0 - 1.5e-9, 1.0], 2, 2).unwrap();
        let sol_a = solve_non_negative_gram_ridge_active_set(
            g_large_n.as_ref(),
            &[1.0, 1.0],
            10_000_000,
            0.0,
            None,
            1e-12,
        )
        .unwrap();
        let expected_a = 1.0 / (2.0 - 1.5e-9);
        assert!((sol_a[0] - expected_a).abs() < 1e-11, "sol_a={sol_a:?}");
        assert!((sol_a[1] - expected_a).abs() < 1e-11, "sol_a={sol_a:?}");

        // Finding #2B: bounded rank-deficient QP with warm start hits boundary [0.0, 2.0].
        let g_rank1 = mat_from_row_major(&[1.0, 1.0, 1.0, 1.0], 2, 2).unwrap();
        let sol_b = solve_non_negative_gram_ridge_active_set(
            g_rank1.as_ref(),
            &[1.0, 2.0],
            10,
            0.0,
            Some(&[0.5, 0.5]),
            1e-12,
        )
        .unwrap();
        assert!(sol_b[0].abs() < 1e-12, "sol_b={sol_b:?}");
        assert!((sol_b[1] - 2.0).abs() < 1e-12, "sol_b={sol_b:?}");

        // Finding #3: subnormal-underflowing coef in mse() and unscale_elastic_net() maps to 0.0.
        let mut acc = GramAccumulator::zeros(1).unwrap();
        acc.add_row(&[1.0], 2.0).unwrap();
        acc.add_row(&[3.0], 4.0).unwrap();
        let mse_tiny = acc.mse(&[1.0e-200], 0.0).unwrap();
        assert!((mse_tiny - 10.0).abs() < 1e-13, "mse_tiny={mse_tiny}");

        let mut coef_tiny = [1.0e-200];
        let mut int_tiny = 1.0;
        unscale_elastic_net(&mut coef_tiny, &mut int_tiny, &[1.0e-200], &[1.0], true).unwrap();
        assert_eq!(coef_tiny, [1.0e-200]);
        assert_eq!(int_tiny, 1.0);

        // Finding #4: two constant non-dyadic columns [0.1, 0.2] snap positive/negative jitter.
        let n_const = 10usize;
        let mut g_const = Mat::<f64>::zeros(2, 2);
        let mut sum_x = [0.0_f64; 2];
        let mut xty_c = [0.0_f64; 2];
        for _ in 0..n_const {
            let row = [0.1_f64, 0.2_f64];
            for i in 0..2 {
                sum_x[i] += row[i];
                xty_c[i] += row[i];
                for j in 0..2 {
                    g_const[(i, j)] += row[i] * row[j];
                }
            }
        }
        let (gc, cc, xm, ym) =
            center_gram_sufficient_stats(g_const.as_ref(), &xty_c, &sum_x, n_const as f64, n_const)
                .unwrap();
        let stats_c = GramSufficientStats {
            xtx: gc.as_ref(),
            xty: &cc,
            n: n_const,
            x_mean: Some(&xm),
            y_mean: Some(ym),
        };
        assert_eq!(stats_c.validate_psd().unwrap().eigenvalues, vec![0.0, 0.0]);

        // Phase C #59 Finding #3: standardize_columns with subnormal cancelling mean (1.25e-324 -> 0.0).
        let x_sub = mat_from_row_major(&[1.0e-320, -1.0e-320 + 5.0e-324, 0.0, 0.0], 4, 1).unwrap();
        let std_sub = standardize_columns(x_sub.as_ref(), None, true).unwrap();
        assert_eq!(std_sub.means, vec![0.0]);
        assert!(std_sub.stds[0] > 0.0 && std_sub.stds[0].is_finite());
        assert!(so_linalg::validate_finite_mat("x_std_sub", std_sub.x.as_ref()).is_ok());
    }

    fn direct_cd_reference(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        lambda: f64,
        config: &CoordinateDescentConfig,
    ) -> ElasticNetResult {
        validate_non_negative("lambda", lambda).unwrap();
        let (_, _, w_tilde) = validate_elastic_net_inputs(x, y, weights, config).unwrap();
        solve_elastic_net_cd_direct_validated(x, y, w_tilde.as_deref(), lambda, config).unwrap()
    }

    fn direct_path_reference(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        lambdas: &[f64],
        config: &CoordinateDescentConfig,
    ) -> ElasticNetPathResult {
        let (_, _, w_tilde) = validate_elastic_net_inputs(x, y, weights, config).unwrap();
        solve_elastic_net_path_direct_validated(x, y, w_tilde.as_deref(), lambdas, config).unwrap()
    }

    /// Independent two-pass weighted mean `(hi, lo)` and centered values for non-homologous
    /// test oracles (shares zero solver helpers).
    fn oracle_two_pass_center(vals: &[f64], w: &[f64]) -> (f64, f64, Vec<f64>) {
        let mut active_min = f64::INFINITY;
        let mut active_max = f64::NEG_INFINITY;
        for (&v, &wi) in vals.iter().zip(w.iter()) {
            if wi > 0.0 {
                active_min = active_min.min(v);
                active_max = active_max.max(v);
            }
        }
        if active_min == active_max {
            return (active_min, 0.0, vec![0.0_f64; vals.len()]);
        }
        let mu_hi = compensated_dot(w, vals).unwrap();
        let mut centered: Vec<f64> = vals.iter().map(|&v| v - mu_hi).collect();
        let mu_lo = compensated_dot(w, &centered).unwrap();
        if mu_lo != 0.0 {
            for v in &mut centered {
                *v -= mu_lo;
            }
        }
        (mu_hi, mu_lo, centered)
    }

    fn oracle_norm_weights(n: usize, weights: Option<&[f64]>) -> Vec<f64> {
        match weights {
            Some(raw) => {
                let s: f64 = raw.iter().sum();
                raw.iter().map(|&wi| wi / s).collect()
            }
            None => vec![1.0 / (n as f64); n],
        }
    }

    /// Independent first-principles subgradient KKT, intercept optimality, and penalized
    /// objective verifier (shares zero solver helpers, Gram logic, or screening heuristics).
    fn verify_independent_kkt_and_objective(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        lambda: f64,
        config: &CoordinateDescentConfig,
        res: &ElasticNetResult,
        label: &str,
    ) {
        let n = x.nrows();
        let p = x.ncols();
        let w = oracle_norm_weights(n, weights);

        let mut x_eff = vec![vec![0.0_f64; n]; p];
        let (y_eff, y_hi, y_lo, x_hi, x_lo) = if config.fit_intercept {
            let (yh, yl, yc) = oracle_two_pass_center(y, &w);
            let mut xh = vec![0.0_f64; p];
            let mut xl = vec![0.0_f64; p];
            for (j, ((mh_slot, ml_slot), col_dst)) in xh
                .iter_mut()
                .zip(xl.iter_mut())
                .zip(x_eff.iter_mut())
                .enumerate()
            {
                let col: Vec<f64> = (0..n).map(|i| x[(i, j)]).collect();
                let (mh, ml, cc) = oracle_two_pass_center(&col, &w);
                *mh_slot = mh;
                *ml_slot = ml;
                *col_dst = cc;
            }
            (yc, yh, yl, xh, xl)
        } else {
            for (j, col_dst) in x_eff.iter_mut().enumerate() {
                for (i, slot) in col_dst.iter_mut().enumerate() {
                    *slot = x[(i, j)];
                }
            }
            (y.to_vec(), 0.0, 0.0, vec![0.0; p], vec![0.0; p])
        };

        if config.fit_intercept {
            let expected_int = (y_hi - compensated_dot(&x_hi, &res.coef).unwrap())
                + (y_lo - compensated_dot(&x_lo, &res.coef).unwrap());
            let int_scale = y_hi.abs()
                + x_hi
                    .iter()
                    .zip(res.coef.iter())
                    .map(|(&m, &b)| (m * b).abs())
                    .sum::<f64>();
            let int_tol = 64.0 * f64::EPSILON * int_scale.max(1.0) + 1e-11;
            assert!(
                (res.intercept - expected_int).abs() <= int_tol,
                "{label}: independent intercept mismatch {:.3e} > {int_tol:.3e} (got={}, expected={})",
                (res.intercept - expected_int).abs(),
                res.intercept,
                expected_int
            );
        } else {
            assert_eq!(res.intercept, 0.0, "{label}: intercept must be 0.0");
        }

        let mut resid = y_eff;
        for (j, &bj) in res.coef.iter().enumerate() {
            if bj != 0.0 {
                for (r, &xij) in resid.iter_mut().zip(x_eff[j].iter()) {
                    *r -= bj * xij;
                }
            }
        }

        let wr: Vec<f64> = w
            .iter()
            .zip(resid.iter())
            .map(|(&wi, &ri)| wi * ri)
            .collect();
        let mut max_kkt = 0.0_f64;
        let mut pen = 0.0_f64;
        for (j, (&bj, x_col)) in res.coef.iter().zip(x_eff.iter()).enumerate() {
            if config.non_negative {
                assert!(bj >= 0.0, "{label}: non-negative violation coef[{j}]={bj}");
            }
            let gj = config.penalty_factors.as_ref().map_or(1.0, |pf| pf[j]);
            let l1 = lambda * config.alpha * gj;
            let l2 = lambda * (1.0 - config.alpha) * gj;
            let g_loss = -compensated_dot(x_col, &wr).unwrap();
            let g_smooth = g_loss + l2 * bj;
            let viol = if config.non_negative {
                if bj > 0.0 {
                    (g_smooth + l1).abs()
                } else {
                    (-(g_smooth + l1)).max(0.0)
                }
            } else if bj > 0.0 {
                (g_smooth + l1).abs()
            } else if bj < 0.0 {
                (g_smooth - l1).abs()
            } else {
                (g_smooth.abs() - l1).max(0.0)
            };
            max_kkt = max_kkt.max(viol);
            pen += l1 * bj.abs() + 0.5 * l2 * bj * bj;
        }

        let kkt_bound = config.tol * 1.1 + 1e-14;
        assert!(
            max_kkt <= kkt_bound,
            "{label}: independent KKT violation {max_kkt:.3e} > {kkt_bound:.3e} (reported={:.3e})",
            res.max_kkt_violation
        );

        let expected_obj = 0.5 * compensated_dot(&wr, &resid).unwrap() + pen;
        let obj_tol = (config.tol * 100.0).max(1e-11) * expected_obj.abs().max(1.0);
        assert!(
            (res.objective - expected_obj).abs() <= obj_tol,
            "{label}: independent objective mismatch {:.3e} > {obj_tol:.3e} (got={}, expected={})",
            (res.objective - expected_obj).abs(),
            res.objective,
            expected_obj
        );
    }

    /// Genuinely non-homologous textbook full-sweep cyclic coordinate descent oracle:
    /// no Gram matrix, no strong rules, no active-set screening, and independent two-pass
    /// centering when `fit_intercept == true`.
    fn naive_textbook_enet_cd(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        lambda: f64,
        config: &CoordinateDescentConfig,
    ) -> (f64, Vec<f64>, f64) {
        let n = x.nrows();
        let p = x.ncols();
        let w = oracle_norm_weights(n, weights);

        let mut x_cols = vec![vec![0.0_f64; n]; p];
        let (y_eff, y_hi, y_lo, x_hi, x_lo) = if config.fit_intercept {
            let (yh, yl, yc) = oracle_two_pass_center(y, &w);
            let mut xh = vec![0.0_f64; p];
            let mut xl = vec![0.0_f64; p];
            for j in 0..p {
                let col: Vec<f64> = (0..n).map(|i| x[(i, j)]).collect();
                let (mh, ml, cc) = oracle_two_pass_center(&col, &w);
                xh[j] = mh;
                xl[j] = ml;
                x_cols[j] = cc;
            }
            (yc, yh, yl, xh, xl)
        } else {
            for j in 0..p {
                for i in 0..n {
                    x_cols[j][i] = x[(i, j)];
                }
            }
            (y.to_vec(), 0.0, 0.0, vec![0.0; p], vec![0.0; p])
        };

        let a_diag: Vec<f64> = (0..p)
            .map(|j| {
                w.iter()
                    .zip(x_cols[j].iter())
                    .map(|(&wi, &v)| wi * v * v)
                    .sum::<f64>()
            })
            .collect();
        let mut beta = vec![0.0_f64; p];
        let mut resid = y_eff.clone();
        let target_tol = config.tol * 0.25;

        for iter in 0..config.max_iter {
            let mut max_step = 0.0_f64;
            for j in 0..p {
                let gj = config.penalty_factors.as_ref().map_or(1.0, |pf| pf[j]);
                let l1 = lambda * config.alpha * gj;
                let l2 = lambda * (1.0 - config.alpha) * gj;
                let denom = a_diag[j] + l2;
                let old = beta[j];
                let new_val = if denom > 0.0 {
                    let corr: f64 = w
                        .iter()
                        .zip(x_cols[j].iter())
                        .zip(resid.iter())
                        .map(|((&wi, &xij), &ri)| wi * xij * ri)
                        .sum();
                    let z = corr + a_diag[j] * old;
                    let shrunken = if config.non_negative {
                        (z - l1).max(0.0)
                    } else if z > l1 {
                        z - l1
                    } else if z < -l1 {
                        z + l1
                    } else {
                        0.0
                    };
                    shrunken / denom
                } else {
                    0.0
                };
                let delta = new_val - old;
                if delta != 0.0 {
                    beta[j] = new_val;
                    for (r, &xij) in resid.iter_mut().zip(x_cols[j].iter()) {
                        *r -= delta * xij;
                    }
                    max_step = max_step.max(delta.abs() * denom);
                }
            }

            if max_step <= target_tol || iter % 64 == 63 {
                resid.copy_from_slice(&y_eff);
                for (j, &bj) in beta.iter().enumerate() {
                    if bj != 0.0 {
                        for (r, &xij) in resid.iter_mut().zip(x_cols[j].iter()) {
                            *r -= bj * xij;
                        }
                    }
                }
                let mut max_viol = 0.0_f64;
                for j in 0..p {
                    let gj = config.penalty_factors.as_ref().map_or(1.0, |pf| pf[j]);
                    let l1 = lambda * config.alpha * gj;
                    let l2 = lambda * (1.0 - config.alpha) * gj;
                    let g_loss: f64 = -w
                        .iter()
                        .zip(x_cols[j].iter())
                        .zip(resid.iter())
                        .map(|((&wi, &xij), &ri)| wi * xij * ri)
                        .sum::<f64>();
                    let s = g_loss + l2 * beta[j];
                    let v = if config.non_negative {
                        if beta[j] > 0.0 {
                            (s + l1).abs()
                        } else {
                            (-(s + l1)).max(0.0)
                        }
                    } else if beta[j] > 0.0 {
                        (s + l1).abs()
                    } else if beta[j] < 0.0 {
                        (s - l1).abs()
                    } else {
                        (s.abs() - l1).max(0.0)
                    };
                    max_viol = max_viol.max(v);
                }
                if max_viol <= target_tol {
                    break;
                }
            }
        }

        let intercept = if config.fit_intercept {
            (y_hi - compensated_dot(&x_hi, &beta).unwrap())
                + (y_lo - compensated_dot(&x_lo, &beta).unwrap())
        } else {
            0.0
        };
        let mut pen = 0.0_f64;
        for (j, &bj) in beta.iter().enumerate() {
            let gj = config.penalty_factors.as_ref().map_or(1.0, |pf| pf[j]);
            pen += lambda * config.alpha * gj * bj.abs()
                + 0.5 * lambda * (1.0 - config.alpha) * gj * bj * bj;
        }
        let mse: f64 = 0.5
            * w.iter()
                .zip(resid.iter())
                .map(|(&wi, &ri)| wi * ri * ri)
                .sum::<f64>();
        (intercept, beta, mse + pen)
    }

    fn assert_enet_close(got: &ElasticNetResult, want: &ElasticNetResult, tol: f64, label: &str) {
        assert!(
            got.converged,
            "{label}: fast solver failed to converge (kkt={:.3e})",
            got.max_kkt_violation
        );
        assert!(
            want.converged,
            "{label}: direct solver failed to converge (kkt={:.3e})",
            want.max_kkt_violation
        );
        assert!(
            (got.intercept - want.intercept).abs() <= tol,
            "{label}: intercept diff {:.3e} > {tol:.1e} (got={}, want={})",
            (got.intercept - want.intercept).abs(),
            got.intercept,
            want.intercept
        );
        let max_coef_diff = got
            .coef
            .iter()
            .zip(want.coef.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_coef_diff <= tol,
            "{label}: coef max_diff {:.3e} > {tol:.1e}",
            max_coef_diff
        );
        assert!(
            (got.objective - want.objective).abs() <= tol * want.objective.abs().max(1.0),
            "{label}: objective diff {:.3e} (got={}, want={})",
            (got.objective - want.objective).abs(),
            got.objective,
            want.objective
        );
    }

    #[test]
    fn fast_gram_cd_matches_direct_residual_cd_on_well_conditioned_both_layouts() {
        let n = 160usize;
        let p = 18usize;
        let mut row_data = Vec::with_capacity(n * p);
        let mut y = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f64) * 0.13 + 0.07;
            let mut row = [0.0_f64; 18];
            for (j, slot) in row.iter_mut().enumerate() {
                let jf = (j + 1) as f64;
                *slot = (t * jf * 0.37 + jf * 0.5).sin() + 0.35 * (t * (jf * 0.23 + 0.11)).cos();
            }
            row_data.extend_from_slice(&row);
            let yi = 1.75 + 2.2 * row[0] - 1.6 * row[1] + 0.95 * row[4] - 0.7 * row[9]
                + 0.25 * (t * 3.1).sin();
            y.push(yi);
            weights.push(if i % 17 == 0 {
                0.0
            } else {
                0.4 + ((i * 7) % 11) as f64 * 0.25
            });
        }
        let x_rm = so_linalg::mat_ref_row_major(&row_data, n, p).unwrap();
        let x_cm = mat_from_row_major(&row_data, n, p).unwrap();

        let mut pf = vec![1.0_f64; p];
        pf[0] = 0.0; // Unpenalized feature
        pf[3] = 2.5;

        let configs = [
            (
                "lasso_int",
                0.08,
                None,
                CoordinateDescentConfig {
                    alpha: 1.0,
                    fit_intercept: true,
                    non_negative: false,
                    max_iter: 20_000,
                    tol: 1e-12,
                    penalty_factors: None,
                },
            ),
            (
                "enet_int_tol1e-8",
                0.05,
                None,
                CoordinateDescentConfig {
                    alpha: 0.5,
                    fit_intercept: true,
                    non_negative: false,
                    max_iter: 20_000,
                    tol: 1e-8,
                    penalty_factors: None,
                },
            ),
            (
                "ridge_int",
                0.25,
                None,
                CoordinateDescentConfig {
                    alpha: 0.0,
                    fit_intercept: true,
                    non_negative: false,
                    max_iter: 20_000,
                    tol: 1e-12,
                    penalty_factors: None,
                },
            ),
            (
                "enet_no_int_nn",
                0.06,
                None,
                CoordinateDescentConfig {
                    alpha: 0.7,
                    fit_intercept: false,
                    non_negative: true,
                    max_iter: 20_000,
                    tol: 1e-12,
                    penalty_factors: None,
                },
            ),
            (
                "weighted_with_zeros_pf",
                0.10,
                Some(weights.as_slice()),
                CoordinateDescentConfig {
                    alpha: 0.6,
                    fit_intercept: true,
                    non_negative: false,
                    max_iter: 20_000,
                    tol: 1e-12,
                    penalty_factors: Some(pf),
                },
            ),
            (
                "above_lambda_max",
                50.0,
                None,
                CoordinateDescentConfig {
                    alpha: 0.8,
                    fit_intercept: true,
                    non_negative: false,
                    max_iter: 10_000,
                    tol: 1e-12,
                    penalty_factors: None,
                },
            ),
        ];

        for (label, lam, w_opt, cfg) in configs {
            let tol_cmp = if cfg.tol <= 1e-11 { 1e-10 } else { 1e-7 };
            let got_rm = solve_elastic_net_cd(x_rm, &y, w_opt, lam, &cfg).unwrap();
            let got_cm = solve_elastic_net_cd(x_cm.as_ref(), &y, w_opt, lam, &cfg).unwrap();
            let direct = direct_cd_reference(x_cm.as_ref(), &y, w_opt, lam, &cfg);
            assert_enet_close(&got_rm, &direct, tol_cmp, label);
            assert_enet_close(&got_cm, &direct, tol_cmp, label);
            assert_enet_close(&got_rm, &got_cm, 1e-11, label);
            verify_independent_kkt_and_objective(x_rm, &y, w_opt, lam, &cfg, &got_rm, label);
            verify_independent_kkt_and_objective(
                x_cm.as_ref(),
                &y,
                w_opt,
                lam,
                &cfg,
                &got_cm,
                label,
            );
            if label == "above_lambda_max" {
                assert!(got_rm.coef.iter().all(|&b| b == 0.0));
            }
        }

        // Regularization path parity (Gram path vs direct path, C-order and F-order).
        let cfg_path = CoordinateDescentConfig {
            alpha: 0.5,
            fit_intercept: true,
            non_negative: false,
            max_iter: 20_000,
            tol: 1e-11,
            penalty_factors: None,
        };
        let lmax = compute_lambda_max(x_rm, &y, Some(&weights), &cfg_path).unwrap();
        let path_lams: Vec<f64> = (0..8)
            .map(|k| lmax * (0.02_f64).powf((k as f64) / 7.0))
            .collect();
        let fast_path_rm =
            solve_elastic_net_path(x_rm, &y, Some(&weights), &path_lams, &cfg_path).unwrap();
        let fast_path_cm =
            solve_elastic_net_path(x_cm.as_ref(), &y, Some(&weights), &path_lams, &cfg_path)
                .unwrap();
        let direct_path =
            direct_path_reference(x_cm.as_ref(), &y, Some(&weights), &path_lams, &cfg_path);
        for k in 0..path_lams.len() {
            assert!(fast_path_rm.converged[k] && fast_path_cm.converged[k]);
            assert!((fast_path_rm.intercepts[k] - direct_path.intercepts[k]).abs() < 1e-10);
            assert!((fast_path_cm.intercepts[k] - direct_path.intercepts[k]).abs() < 1e-10);
            for j in 0..p {
                assert!((fast_path_rm.coefs[k][j] - direct_path.coefs[k][j]).abs() < 1e-10);
                assert!((fast_path_cm.coefs[k][j] - direct_path.coefs[k][j]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn fast_gram_cd_adversarial_zero_constant_shifted_collinear_extreme_and_wide() {
        // 1. Zero column, non-dyadic constant column [1/3; n], and +1e7 shifted columns
        //    (triggers shift-invariant explicit centering path).
        let n = 80usize;
        let p = 6usize;
        let shift = 1.0e7_f64;
        let mut base_row = Vec::with_capacity(n * p);
        let mut shifted_row = Vec::with_capacity(n * p);
        let mut quantized_base_row = Vec::with_capacity(n * p);
        let mut y_base = Vec::with_capacity(n);
        let mut y_shifted = Vec::with_capacity(n);
        let mut y_quantized_base = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f64) * 0.2 - 8.0;
            let c0 = (t * 0.5).sin();
            let c1 = (t * 0.9).cos();
            let c2 = 0.0; // exact zero column
            let c3 = 1.0 / 3.0; // exact non-dyadic constant column
            let c4 = 0.4 * c0 - 0.5 * c1 + 0.3 * (t * 1.3).sin();
            let c5 = (t * 0.35).cos();
            let s0 = c0 + shift;
            let s1 = c1 - shift;
            let s4 = c4 + shift;
            base_row.extend_from_slice(&[c0, c1, c2, c3, c4, c5]);
            shifted_row.extend_from_slice(&[s0, s1, c2, c3, s4, c5]);
            // Exact unshifted counterpart of the f64-quantized shifted inputs (since ulp(1e7) ~ 1.86e-9).
            quantized_base_row.extend_from_slice(&[s0 - shift, s1 + shift, c2, c3, s4 - shift, c5]);
            let yi = 2.0 + 1.5 * c0 - 1.2 * c1 + 0.8 * c4 + 0.1 * (t * 2.1).sin();
            let ys = yi + 5.0e6;
            y_base.push(yi);
            y_shifted.push(ys);
            y_quantized_base.push(ys - 5.0e6);
        }
        let x_base = so_linalg::mat_ref_row_major(&base_row, n, p).unwrap();
        let x_shifted = so_linalg::mat_ref_row_major(&shifted_row, n, p).unwrap();
        let x_quantized_base = so_linalg::mat_ref_row_major(&quantized_base_row, n, p).unwrap();
        let cfg = CoordinateDescentConfig {
            alpha: 0.5,
            fit_intercept: true,
            non_negative: false,
            max_iter: 20_000,
            tol: 1e-11,
            penalty_factors: None,
        };
        let res_base = solve_elastic_net_cd(x_base, &y_base, None, 0.05, &cfg).unwrap();
        let res_direct = direct_cd_reference(x_base, &y_base, None, 0.05, &cfg);
        assert_enet_close(&res_base, &res_direct, 1e-10, "zero_and_const_col");
        assert_eq!(res_base.coef[2], 0.0);
        assert_eq!(res_base.coef[3], 0.0);

        let res_qbase =
            solve_elastic_net_cd(x_quantized_base, &y_quantized_base, None, 0.05, &cfg).unwrap();
        let res_shifted = solve_elastic_net_cd(x_shifted, &y_shifted, None, 0.05, &cfg).unwrap();
        assert!(res_shifted.converged);
        assert_eq!(res_shifted.coef[2], 0.0);
        assert_eq!(res_shifted.coef[3], 0.0);
        verify_independent_kkt_and_objective(
            x_shifted,
            &y_shifted,
            None,
            0.05,
            &cfg,
            &res_shifted,
            "shifted_non_dyadic",
        );
        for j in 0..p {
            assert!(
                (res_shifted.coef[j] - res_qbase.coef[j]).abs() < 1e-10,
                "exact shift invariance failed at col {j}: shifted={} vs qbase={}",
                res_shifted.coef[j],
                res_qbase.coef[j]
            );
            assert!(
                (res_shifted.coef[j] - res_base.coef[j]).abs() < 1e-9,
                "quantized shift bound exceeded at col {j}: shifted={} vs base={}",
                res_shifted.coef[j],
                res_base.coef[j]
            );
        }

        // 2. Strongly collinear columns (x1 = x0 + 1e-7 * z) with both regularized and tiny lambda
        //    (verifies automatic a posteriori residual polishing when Gram rounding bound triggers).
        let n_col = 100usize;
        let p_col = 5usize;
        let mut col_data = Vec::with_capacity(n_col * p_col);
        let mut y_col = Vec::with_capacity(n_col);
        for i in 0..n_col {
            let t = (i as f64) * 0.17;
            let x0 = (t * 0.8).sin();
            let z = (t * 1.9).cos();
            let x1 = x0 + 1.0e-7 * z;
            let x2 = (t * 0.4).cos();
            let x3 = 0.5 * x0 + 0.5 * x2 + 1.0e-7 * (t * 2.7).sin();
            let x4 = (t * 1.3).sin();
            col_data.extend_from_slice(&[x0, x1, x2, x3, x4]);
            y_col.push(1.0 + 2.0 * x0 - 0.5 * x2 + 0.7 * x4 + 0.05 * z);
        }
        let x_coll = so_linalg::mat_ref_row_major(&col_data, n_col, p_col).unwrap();
        for &lam in &[0.05_f64, 0.005] {
            let cfg_coll = CoordinateDescentConfig {
                alpha: 0.5,
                fit_intercept: true,
                non_negative: false,
                max_iter: 50_000,
                tol: 1e-13,
                penalty_factors: None,
            };
            let got = solve_elastic_net_cd(x_coll, &y_col, None, lam, &cfg_coll).unwrap();
            let want = direct_cd_reference(x_coll, &y_col, None, lam, &cfg_coll);
            assert_enet_close(&got, &want, 1e-10, "collinear");
        }

        // 3. Noiseless exact fit at lambda = 0 (exercises exact residual MSE fallback).
        let mut y_exact = Vec::with_capacity(n);
        let mut fullrank_row = Vec::with_capacity(n * 4);
        for i in 0..n {
            let base = i * p;
            let (c0, c1, c4, c5) = (
                base_row[base],
                base_row[base + 1],
                base_row[base + 4],
                base_row[base + 5],
            );
            fullrank_row.extend_from_slice(&[c0, c1, c4, c5]);
            y_exact.push(1.25 + 2.0 * c0 - 1.5 * c1 + 0.5 * c5);
        }
        let cfg_ols = CoordinateDescentConfig {
            alpha: 1.0,
            fit_intercept: true,
            non_negative: false,
            max_iter: 20_000,
            tol: 1e-12,
            penalty_factors: None,
        };
        // 3a. With constant column c3 = 1/3 at lambda = 0, centered Gram CD puts exact 0 on
        //     zero/constant columns and recovers the canonical true intercept (1.25), whereas
        //     uncentered direct CD may split intercept + coef[3]/3 arbitrarily (same objective 0).
        let got_ols = solve_elastic_net_cd(x_base, &y_exact, None, 0.0, &cfg_ols).unwrap();
        let want_ols = direct_cd_reference(x_base, &y_exact, None, 0.0, &cfg_ols);
        assert!(got_ols.converged && want_ols.converged);
        assert!((got_ols.intercept - 1.25).abs() < 1e-11);
        assert_eq!(got_ols.coef[2], 0.0);
        assert_eq!(got_ols.coef[3], 0.0);
        let expected_ols_coef = [2.0, -1.5, 0.0, 0.0, 0.0, 0.5];
        for (j, (&got_j, &exp_j)) in got_ols
            .coef
            .iter()
            .zip(expected_ols_coef.iter())
            .enumerate()
        {
            assert!(
                (got_j - exp_j).abs() < 1e-11,
                "noiseless_ols_const_col: coef[{j}] got={got_j} expected={exp_j}"
            );
        }
        assert!(got_ols.objective >= 0.0 && got_ols.objective < 1e-20);
        assert!(want_ols.objective >= 0.0 && want_ols.objective < 1e-20);
        assert!(((want_ols.intercept + want_ols.coef[3] / 3.0) - got_ols.intercept).abs() < 1e-10);
        verify_independent_kkt_and_objective(
            x_base,
            &y_exact,
            None,
            0.0,
            &cfg_ols,
            &got_ols,
            "noiseless_ols_const_col",
        );

        // 3b. Full-rank design without constant column has a unique lambda = 0 OLS solution.
        let x_fullrank = so_linalg::mat_ref_row_major(&fullrank_row, n, 4).unwrap();
        let got_ols_fr = solve_elastic_net_cd(x_fullrank, &y_exact, None, 0.0, &cfg_ols).unwrap();
        let want_ols_fr = direct_cd_reference(x_fullrank, &y_exact, None, 0.0, &cfg_ols);
        assert_enet_close(&got_ols_fr, &want_ols_fr, 1e-10, "noiseless_ols_fullrank");
        assert!(got_ols_fr.objective >= 0.0 && got_ols_fr.objective < 1e-20);
        verify_independent_kkt_and_objective(
            x_fullrank,
            &y_exact,
            None,
            0.0,
            &cfg_ols,
            &got_ols_fr,
            "noiseless_ols_fullrank",
        );

        // 4. Extreme scales (1e-140 and 1e140 trigger direct fallback cleanly, plus mixed 1e4/1e-4).
        let x_small =
            mat_from_row_major(&[1.0, -0.5, 2.0, 1.0, -1.0, 2.0, 0.5, -1.5], 4, 2).unwrap();
        let y_small = [1.5, 3.0, -0.5, 0.25];
        for &scale in &[1.0e-140_f64, 1.0e140_f64] {
            let x_ext = Mat::from_fn(4, 2, |i, j| x_small[(i, j)] * scale);
            let y_ext: Vec<f64> = y_small.iter().map(|&v| v * scale).collect();
            let cfg_ext = CoordinateDescentConfig {
                alpha: 0.5,
                fit_intercept: false,
                non_negative: false,
                max_iter: 20_000,
                tol: 1e-10 * scale * scale,
                penalty_factors: None,
            };
            let res_ext =
                solve_elastic_net_cd(x_ext.as_ref(), &y_ext, None, 0.1 * scale * scale, &cfg_ext)
                    .unwrap();
            assert!(res_ext.converged);
            assert!(res_ext.coef.iter().all(|v| v.is_finite()));
            assert_eq!(res_ext.intercept, 0.0);
        }

        // Mixed column scales (1e4 vs 1e-4) in tall-skinny Gram regime.
        let mut mixed_row = Vec::with_capacity(n * 4);
        let mut y_mixed = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f64) * 0.15;
            let m0 = 1.0e4 * (t * 0.7).sin();
            let m1 = 1.0e-4 * (t * 1.1).cos();
            let m2 = (t * 0.5).cos();
            let m3 = 1.0e2 * (t * 1.7).sin();
            mixed_row.extend_from_slice(&[m0, m1, m2, m3]);
            y_mixed.push(0.5 + 1.0e-4 * m0 + 1.0e4 * m1 - 0.8 * m2);
        }
        let x_mixed = so_linalg::mat_ref_row_major(&mixed_row, n, 4).unwrap();
        let cfg_mixed = CoordinateDescentConfig {
            alpha: 0.5,
            fit_intercept: true,
            non_negative: false,
            max_iter: 20_000,
            tol: 1e-11,
            penalty_factors: None,
        };
        let got_mixed = solve_elastic_net_cd(x_mixed, &y_mixed, None, 0.02, &cfg_mixed).unwrap();
        let want_mixed = direct_cd_reference(x_mixed, &y_mixed, None, 0.02, &cfg_mixed);
        assert_enet_close(&got_mixed, &want_mixed, 1e-10, "mixed_scale");

        // 5. High-dimensional wide regime (p > n) across both C-order and F-order.
        let n_w = 25usize;
        let p_w = 70usize;
        let mut wide_row = Vec::with_capacity(n_w * p_w);
        let mut y_wide = Vec::with_capacity(n_w);
        for i in 0..n_w {
            let t = (i as f64) * 0.21;
            let mut row = vec![0.0_f64; p_w];
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = (t * ((j + 1) as f64) * 0.31 + (j as f64) * 0.7).sin();
            }
            wide_row.extend_from_slice(&row);
            y_wide.push(1.0 + 1.8 * row[0] - 1.2 * row[5] + 0.9 * row[12]);
        }
        let x_wide_rm = so_linalg::mat_ref_row_major(&wide_row, n_w, p_w).unwrap();
        let x_wide_cm = mat_from_row_major(&wide_row, n_w, p_w).unwrap();
        let cfg_wide = CoordinateDescentConfig {
            alpha: 0.8,
            fit_intercept: true,
            non_negative: false,
            max_iter: 20_000,
            tol: 1e-11,
            penalty_factors: None,
        };
        let got_wide_rm = solve_elastic_net_cd(x_wide_rm, &y_wide, None, 0.15, &cfg_wide).unwrap();
        let got_wide_cm =
            solve_elastic_net_cd(x_wide_cm.as_ref(), &y_wide, None, 0.15, &cfg_wide).unwrap();
        assert_enet_close(&got_wide_rm, &got_wide_cm, 1e-12, "wide_c_vs_f");

        // 6. Non-finite x in Gram regime rejects with canonical column-major NonFiniteInput index.
        let mut bad_row = base_row.clone();
        // Put NaN at (row=3, col=1) -> canonical col-major index = 1 * n + 3.
        bad_row[3 * p + 1] = f64::NAN;
        let x_bad_rm = so_linalg::mat_ref_row_major(&bad_row, n, p).unwrap();
        assert!(matches!(
            solve_elastic_net_cd(x_bad_rm, &y_base, None, 0.05, &cfg),
            Err(SoError::NonFiniteInput { name, index }) if name == "x" && index == n + 3
        ));
    }

    #[test]
    fn fast_gram_cd_shifted_1e7_tight_tol_1e_13_centered_polish_regression() {
        // Regression for centered residual-space polish under +1e7 shifts and tol = 1e-13
        // (guarantees Gram rounding bound > tol triggers polish across both C-order & F-order,
        // unweighted & weighted with zeros, single-lambda & path, plus collinear polish loops).
        let n = 80usize;
        let p = 6usize;
        let x_shift = 1.0e7_f64;
        let y_shift = 5.0e6_f64;

        // Exact dyadic features (multiples of 0.125 = 2^-3) so x + 1e7 is 0-ULP exact in f64.
        let mut base_row = Vec::with_capacity(n * p);
        let mut shifted_row = Vec::with_capacity(n * p);
        let mut y_base = Vec::with_capacity(n);
        let mut y_shifted = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        for i in 0..n {
            let k0 = ((i as isize * 7) % 33) - 16;
            let k1 = ((i as isize * 11 + 5) % 31) - 15;
            let k4 = ((i as isize * 13 + 3) % 29) - 14;
            let k5 = ((i as isize * 17 + 7) % 27) - 13;
            let c0 = (k0 as f64) * 0.25;
            let c1 = (k1 as f64) * 0.25;
            let c2 = 0.0; // exact zero column
            let c3 = 1.0 / 3.0; // exact non-dyadic constant column
            let c4 = 0.5 * c0 - 0.5 * c1 + (k4 as f64) * 0.125;
            let c5 = (k5 as f64) * 0.25;
            let noise = (((i as isize * 19 + 1) % 9) - 4) as f64 * 0.125;

            base_row.extend_from_slice(&[c0, c1, c2, c3, c4, c5]);
            shifted_row.extend_from_slice(&[c0 + x_shift, c1 - x_shift, c2, c3, c4 + x_shift, c5]);
            let yi = 2.0 + 1.5 * c0 - 1.25 * c1 + 0.75 * c4 + noise;
            y_base.push(yi);
            y_shifted.push(yi + y_shift);
            weights.push(if i % 13 == 0 {
                0.0
            } else {
                0.5 + ((i * 5) % 7) as f64 * 0.25
            });
        }

        let x_base_rm = so_linalg::mat_ref_row_major(&base_row, n, p).unwrap();
        let x_shift_rm = so_linalg::mat_ref_row_major(&shifted_row, n, p).unwrap();
        let x_shift_cm = mat_from_row_major(&shifted_row, n, p).unwrap();

        let cfg = CoordinateDescentConfig {
            alpha: 0.5,
            fit_intercept: true,
            non_negative: false,
            max_iter: 30_000,
            tol: 1e-13,
            penalty_factors: None,
        };

        for (w_label, w_opt) in [("unweighted", None), ("weighted", Some(weights.as_slice()))] {
            let base = solve_elastic_net_cd(x_base_rm, &y_base, w_opt, 0.05, &cfg).unwrap();
            let got_rm = solve_elastic_net_cd(x_shift_rm, &y_shifted, w_opt, 0.05, &cfg).unwrap();
            let got_cm =
                solve_elastic_net_cd(x_shift_cm.as_ref(), &y_shifted, w_opt, 0.05, &cfg).unwrap();
            let (_, tb_coef, tb_obj) =
                naive_textbook_enet_cd(x_shift_rm, &y_shifted, w_opt, 0.05, &cfg);

            for (layout, res) in [("C", &got_rm), ("F", &got_cm)] {
                let tag = format!("shifted_1e7_tol1e-13_{w_label}_{layout}");
                assert!(
                    res.converged && res.max_kkt_violation <= 1e-13,
                    "{tag}: failed to converge to 1e-13 (conv={}, kkt={:.3e})",
                    res.converged,
                    res.max_kkt_violation
                );
                assert_eq!(res.coef[2], 0.0, "{tag}: zero column must have 0 coef");
                assert_eq!(res.coef[3], 0.0, "{tag}: constant column must have 0 coef");
                for j in 0..p {
                    assert!(
                        (res.coef[j] - base.coef[j]).abs() < 1e-12,
                        "{tag}: shift invariance diff at col {j}: {:.3e}",
                        (res.coef[j] - base.coef[j]).abs()
                    );
                    assert!(
                        (res.coef[j] - tb_coef[j]).abs() < 1e-11,
                        "{tag}: textbook CD diff at col {j}: {:.3e}",
                        (res.coef[j] - tb_coef[j]).abs()
                    );
                }
                assert!(
                    (res.objective - tb_obj).abs() < 1e-11 * tb_obj.abs().max(1.0),
                    "{tag}: objective diff vs textbook CD: {:.3e}",
                    (res.objective - tb_obj).abs()
                );
                verify_independent_kkt_and_objective(
                    x_shift_rm, &y_shifted, w_opt, 0.05, &cfg, res, &tag,
                );
            }
        }

        // Regularization path reuse of cached CenteredPolishStore across multiple lambdas.
        let path_lams = [0.8, 0.25, 0.05, 0.01];
        let base_path =
            solve_elastic_net_path(x_base_rm, &y_base, Some(&weights), &path_lams, &cfg).unwrap();
        let shift_path_rm =
            solve_elastic_net_path(x_shift_rm, &y_shifted, Some(&weights), &path_lams, &cfg)
                .unwrap();
        let shift_path_cm = solve_elastic_net_path(
            x_shift_cm.as_ref(),
            &y_shifted,
            Some(&weights),
            &path_lams,
            &cfg,
        )
        .unwrap();
        for (k, &lam) in path_lams.iter().enumerate() {
            for (layout, path) in [("C", &shift_path_rm), ("F", &shift_path_cm)] {
                let tag = format!("shifted_1e7_path_{layout}_k{k}");
                assert!(
                    path.converged[k] && path.max_kkt_violations[k] <= 1e-13,
                    "{tag}: path failed to converge (kkt={:.3e})",
                    path.max_kkt_violations[k]
                );
                assert_eq!(path.coefs[k][2], 0.0);
                assert_eq!(path.coefs[k][3], 0.0);
                for j in 0..p {
                    assert!(
                        (path.coefs[k][j] - base_path.coefs[k][j]).abs() < 1e-12,
                        "{tag}: coef[{j}] shift diff {:.3e}",
                        (path.coefs[k][j] - base_path.coefs[k][j]).abs()
                    );
                }
                let step_res = ElasticNetResult {
                    intercept: path.intercepts[k],
                    coef: path.coefs[k].clone(),
                    lambda: lam,
                    objective: path.objectives[k],
                    max_kkt_violation: path.max_kkt_violations[k],
                    iterations: path.iterations[k],
                    converged: path.converged[k],
                };
                verify_independent_kkt_and_objective(
                    x_shift_rm,
                    &y_shifted,
                    Some(&weights),
                    lam,
                    &cfg,
                    &step_res,
                    &tag,
                );
            }
        }

        // Strongly collinear +1e7-shifted design (x1 = x0 + 2^-20 * z, exact in f64 at +1e7,
        // Gram cond ~ 10^12) at tol = 1e-13 forces multi-sweep centered residual CD polishing.
        let n_c = 64usize;
        let p_c = 4usize;
        let eps_coll = f64::from_bits((1023u64 - 20) << 52); // exact 2^-20
        let mut coll_base = Vec::with_capacity(n_c * p_c);
        let mut coll_shift = Vec::with_capacity(n_c * p_c);
        let mut yc_base = Vec::with_capacity(n_c);
        let mut yc_shift = Vec::with_capacity(n_c);
        for i in 0..n_c {
            let x0 = (((i as isize * 7) % 33) - 16) as f64 * 0.25;
            let z = (((i as isize * 13 + 3) % 17) - 8) as f64 * 0.25;
            let x1 = x0 + eps_coll * z;
            let x2 = (((i as isize * 11 + 5) % 29) - 14) as f64 * 0.25;
            let x3 = (((i as isize * 17 + 1) % 25) - 12) as f64 * 0.25;
            coll_base.extend_from_slice(&[x0, x1, x2, x3]);
            coll_shift.extend_from_slice(&[x0 + x_shift, x1 + x_shift, x2 - x_shift, x3]);
            let yi = 1.5 + 2.0 * x0 - 0.75 * x2 + 0.5 * x3 + 0.25 * z;
            yc_base.push(yi);
            yc_shift.push(yi + y_shift);
        }
        let x_cb = so_linalg::mat_ref_row_major(&coll_base, n_c, p_c).unwrap();
        let x_cs = so_linalg::mat_ref_row_major(&coll_shift, n_c, p_c).unwrap();
        let cfg_coll = CoordinateDescentConfig {
            alpha: 0.5,
            fit_intercept: true,
            non_negative: false,
            max_iter: 50_000,
            tol: 1e-13,
            penalty_factors: None,
        };
        let res_cb = solve_elastic_net_cd(x_cb, &yc_base, None, 0.05, &cfg_coll).unwrap();
        let res_cs = solve_elastic_net_cd(x_cs, &yc_shift, None, 0.05, &cfg_coll).unwrap();
        let (_, tb_coll_coef, tb_coll_obj) =
            naive_textbook_enet_cd(x_cs, &yc_shift, None, 0.05, &cfg_coll);

        assert!(
            res_cs.converged && res_cs.max_kkt_violation <= 1e-13,
            "collinear_shifted_1e7: failed to converge (conv={}, kkt={:.3e})",
            res_cs.converged,
            res_cs.max_kkt_violation
        );
        for j in 0..p_c {
            assert!(
                (res_cs.coef[j] - res_cb.coef[j]).abs() < 1e-10,
                "collinear_shifted_1e7: shift diff at col {j}: {:.3e}",
                (res_cs.coef[j] - res_cb.coef[j]).abs()
            );
            assert!(
                (res_cs.coef[j] - tb_coll_coef[j]).abs() < 1e-10,
                "collinear_shifted_1e7: textbook diff at col {j}: {:.3e}",
                (res_cs.coef[j] - tb_coll_coef[j]).abs()
            );
        }
        assert!(
            (res_cs.objective - tb_coll_obj).abs() < 1e-11 * tb_coll_obj.abs().max(1.0),
            "collinear_shifted_1e7: objective diff {:.3e}",
            (res_cs.objective - tb_coll_obj).abs()
        );
        verify_independent_kkt_and_objective(
            x_cs,
            &yc_shift,
            None,
            0.05,
            &cfg_coll,
            &res_cs,
            "collinear_shifted_1e7",
        );
    }
}
