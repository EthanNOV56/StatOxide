//! Functional Data Analysis (FDA): dense & roughness-penalized FPCA, sparse irregular
//! FPCA via PACE (Yao–Müller–Wang), Scalar-on-Function Regression (`SoFR`, Wood 2011 REML),
//! Function-on-Scalar Regression (`FoSR`, Reiss et al. 2010 penalized GLS), tie-exact
//! $O(M n \log n)$ functional depth (`modified_band_depth`, `fraiman_muniz_depth`), and
//! monotone curve registration (`register_landmark` PCHIP & `register_srvf` elastic DP).

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{
    SoError, SoResult, SoRng, validate_finite_slice, validate_non_negative, validate_positive,
};
use so_formula::BSplineBasis;
use so_linalg::{
    CholeskyJitterPolicy, CholeskySolver, EquilibratedCholesky, Mat, MatRef, Par, SymEigSolver,
    Workspace, accurate_mean, accurate_mean_and_residuals, col_ref_from_slice, gram_xtx, kronecker,
    map_error, mat_from_row_major, mat_mul, mat_mul_t, mat_to_row_major, mat_vec_mul,
    triangular_qr_panel_workspace_bytes, update_triangular_qr_panel_in_place, validate_finite_mat,
};
use so_optim::brent_min;
use so_special::{NeumaierSum, norm_ppf};

use crate::gam::basis::{diff_penalty, mat_inf_norm};
use crate::gam::reml::{
    GamSmoothingMethod, GaussianSufficientStats, PenaltyBlock, SmoothTestRow, assemble_u_plus,
    compute_post_fit_stats, optimize_gaussian_smoothing, optimize_nongauss_reml_ml,
    r_factor_from_gram, solve_pirls_general,
};
use crate::glm::{GlmFamily, GlmLink};
use crate::utils::{quantile_type7, serde_mat, symmetrize};

// ============================================================================
// Shared Helpers (Serde, Plain Dot, Quadrature, B-Spline Builders, PCHIP)
// ============================================================================

/// Serde helper for `Vec<Mat<f64>>`.
mod serde_vec_mat {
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
        let payload = Vec::<(usize, usize, Vec<f64>)>::deserialize(deserializer)?;
        payload
            .into_iter()
            .map(|(r, c, data)| mat_from_row_major(&data, r, c).map_err(serde::de::Error::custom))
            .collect()
    }
}

#[inline]
fn plain_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Validate a strictly increasing finite grid `t_0 < t_1 < ... < t_{M-1}` with `M >= min_len`.
fn validate_grid(context: &str, grid: &[f64], min_len: usize) -> SoResult<()> {
    if grid.len() < min_len {
        return Err(SoError::InsufficientObservations {
            context: format!("{context} grid"),
            required: min_len,
            actual: grid.len(),
        });
    }
    validate_finite_slice("grid", grid)?;
    for w in grid.windows(2) {
        if w[1] <= w[0] {
            return Err(SoError::InvalidInput(format!(
                "{context}: grid must be strictly increasing, got {} >= {}",
                w[0], w[1]
            )));
        }
    }
    Ok(())
}

/// Build an owned column-major copy of a `MatRef` for deterministic layout-independent math.
fn copy_mat_deterministic(m: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)])
}

/// Numerical quadrature rule for functional inner products $\int f(t) g(t)\,dt$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuadratureRule {
    /// Composite trapezoidal rule (supports arbitrary strictly increasing grids; default).
    #[default]
    Trapezoidal,
    /// Composite Simpson's 1/3 rule (requires odd grid size $M \ge 3$ and uniform spacing).
    Simpson,
}

/// Compute strictly positive quadrature weights $w_0, \dots, w_{M-1} > 0$ on a strictly
/// increasing grid $t_0 < \dots < t_{M-1}$.
///
/// # Errors
///
/// Returns [`SoError`] if `grid` is too short, non-finite, non-increasing, or if
/// `QuadratureRule::Simpson` is requested on an even-length or non-uniform grid.
pub fn quadrature_weights(grid: &[f64], rule: QuadratureRule) -> SoResult<Vec<f64>> {
    validate_grid("quadrature_weights", grid, 2)?;
    let m = grid.len();
    match rule {
        QuadratureRule::Trapezoidal => {
            let mut w = vec![0.0_f64; m];
            w[0] = 0.5 * (grid[1] - grid[0]);
            for i in 1..(m - 1) {
                w[i] = 0.5 * (grid[i + 1] - grid[i - 1]);
            }
            w[m - 1] = 0.5 * (grid[m - 1] - grid[m - 2]);
            Ok(w)
        }
        QuadratureRule::Simpson => {
            if m < 3 || m.is_multiple_of(2) {
                return Err(SoError::InvalidInput(format!(
                    "quadrature_weights(Simpson) requires odd grid length >= 3, got {m}"
                )));
            }
            let h = grid[1] - grid[0];
            for i in 1..(m - 1) {
                let hi = grid[i + 1] - grid[i];
                if (hi - h).abs() > 1e-9 * h.abs().max(1.0) {
                    return Err(SoError::InvalidInput(
                        "quadrature_weights(Simpson) requires a uniform grid".to_owned(),
                    ));
                }
            }
            let mut w = vec![0.0_f64; m];
            let h3 = h / 3.0;
            w[0] = h3;
            w[m - 1] = h3;
            for (i, slot) in w.iter_mut().enumerate().take(m - 1).skip(1) {
                *slot = if i.is_multiple_of(2) {
                    2.0 * h3
                } else {
                    4.0 * h3
                };
            }
            Ok(w)
        }
    }
}

/// Build an unconstrained uniform-knot `BSplineBasis` with `n_basis` basis functions of `degree`
/// on `\[lo, hi\]` (with `include_intercept = true`).
fn build_uniform_bspline(
    lo: f64,
    hi: f64,
    n_basis: usize,
    degree: usize,
) -> SoResult<BSplineBasis> {
    if degree == 0 {
        return Err(SoError::InvalidInput(
            "B-spline degree must be at least 1".to_owned(),
        ));
    }
    let min_df = degree + 1;
    if n_basis < min_df {
        return Err(SoError::InvalidInput(format!(
            "B-spline n_basis must be at least degree + 1 ({min_df}), got {n_basis}"
        )));
    }
    let n_interior = n_basis - min_df;
    let mut interior = Vec::with_capacity(n_interior);
    for k in 1..=n_interior {
        let frac = (k as f64) / ((n_interior + 1) as f64);
        interior.push(lo + frac * (hi - lo));
    }
    BSplineBasis::from_knots([lo, hi], interior, degree, true)
}

/// Canonical eigenfunction sign convention: flip column `k` if its first argmax-$|\phi_k(t_m)|$
/// entry is negative.
fn canonicalize_eigenfunction_sign(phi: &mut Mat<f64>, col: usize) {
    let m = phi.nrows();
    let mut max_abs = -1.0_f64;
    let mut argmax = 0usize;
    for i in 0..m {
        let a = phi[(i, col)].abs();
        if a > max_abs {
            max_abs = a;
            argmax = i;
        }
    }
    if phi[(argmax, col)] < 0.0 {
        for i in 0..m {
            phi[(i, col)] = -phi[(i, col)];
        }
    }
}

/// Fritsch–Carlson (1980) monotone piecewise cubic Hermite interpolating polynomial (PCHIP).
struct PchipInterpolant {
    x: Vec<f64>,
    y: Vec<f64>,
    d: Vec<f64>,
}

impl PchipInterpolant {
    fn fit(x: &[f64], y: &[f64]) -> SoResult<Self> {
        let n = x.len();
        if n < 2 {
            return Err(SoError::InsufficientObservations {
                context: "PCHIP interpolant".to_owned(),
                required: 2,
                actual: n,
            });
        }
        if y.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "PCHIP y length".to_owned(),
                expected: n,
                actual: y.len(),
            });
        }
        let mut h = Vec::with_capacity(n - 1);
        let mut delta = Vec::with_capacity(n - 1);
        for i in 0..(n - 1) {
            let hi = x[i + 1] - x[i];
            if hi <= 0.0 {
                return Err(SoError::InvalidInput(
                    "PCHIP knots must be strictly increasing".to_owned(),
                ));
            }
            h.push(hi);
            delta.push((y[i + 1] - y[i]) / hi);
        }

        let mut d = vec![0.0_f64; n];
        if n == 2 {
            d[0] = delta[0];
            d[1] = delta[0];
            return Ok(Self {
                x: x.to_vec(),
                y: y.to_vec(),
                d,
            });
        }

        // Interior slopes via weighted harmonic mean (Fritsch & Carlson 1980 / Moler 2004).
        for k in 1..(n - 1) {
            if delta[k - 1] * delta[k] > 0.0 {
                let w1 = 2.0 * h[k] + h[k - 1];
                let w2 = h[k] + 2.0 * h[k - 1];
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
            } else {
                d[k] = 0.0;
            }
        }

        // Endpoint slopes (non-centered three-point formula with shape preservation).
        let mut d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1]);
        if d0 * delta[0] <= 0.0 {
            d0 = 0.0;
        } else if delta[0] * delta[1] <= 0.0 && d0.abs() > 3.0 * delta[0].abs() {
            d0 = 3.0 * delta[0];
        }
        d[0] = d0;

        let m = n - 1;
        let mut dm = ((2.0 * h[m - 1] + h[m - 2]) * delta[m - 1] - h[m - 1] * delta[m - 2])
            / (h[m - 1] + h[m - 2]);
        if dm * delta[m - 1] <= 0.0 {
            dm = 0.0;
        } else if delta[m - 1] * delta[m - 2] <= 0.0 && dm.abs() > 3.0 * delta[m - 1].abs() {
            dm = 3.0 * delta[m - 1];
        }
        d[m] = dm;

        Ok(Self {
            x: x.to_vec(),
            y: y.to_vec(),
            d,
        })
    }

    #[inline]
    fn eval(&self, xq: f64) -> f64 {
        let n = self.x.len();
        let xc = xq.clamp(self.x[0], self.x[n - 1]);
        if xc <= self.x[0] {
            return self.y[0];
        }
        if xc >= self.x[n - 1] {
            return self.y[n - 1];
        }
        // Binary search for span self.x[k] <= xc < self.x[k+1].
        let mut lo = 0usize;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if self.x[mid] <= xc {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let h = self.x[lo + 1] - self.x[lo];
        let t = (xc - self.x[lo]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * self.y[lo] + h10 * h * self.d[lo] + h01 * self.y[lo + 1] + h11 * h * self.d[lo + 1]
    }
}

/// Compute pointwise & simultaneous $(1 - \alpha)$ sup-norm bands for a functional coefficient
/// $\hat{\beta} = B \hat{b}$ given basis $B \in \mathbb{R}^{M \times K}$ and posterior covariance
/// $V_b \in \mathbb{R}^{K \times K}$ (`#291 §4.3`).
#[allow(
    clippy::type_complexity,
    reason = "internal tuple bundling beta, SEs, pointwise bands, simultaneous bands, and crit"
)]
fn compute_functional_bands(
    basis: MatRef<'_, f64>,
    b_coef: &[f64],
    v_b: MatRef<'_, f64>,
    alpha: f64,
    n_sim_draws: usize,
    seed: u64,
) -> SoResult<(
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    f64,
)> {
    let m = basis.nrows();
    let k = basis.ncols();
    let beta = mat_vec_mul(basis, b_coef)?;

    let mut v_sym = v_b.to_owned_mat();
    symmetrize(&mut v_sym)?;
    let eig = SymEigSolver::factor_with_par(v_sym.as_ref(), Par::Seq)?;
    let vals = eig.eigenvalues();
    let vecs = eig.eigenvectors();
    // L_b = Q * diag(sqrt(max(lambda, 0)))
    let l_b = Mat::from_fn(k, k, |i, j| vecs[(i, j)] * vals[j].max(0.0).sqrt());
    // B * L_b (M x K)
    let bl = mat_mul(basis, l_b.as_ref())?;

    let mut std_errors = Vec::with_capacity(m);
    for i in 0..m {
        let mut var_i = 0.0_f64;
        for c in 0..k {
            let v = bl[(i, c)];
            var_i += v * v;
        }
        std_errors.push(var_i.max(0.0).sqrt());
    }

    let z_crit = norm_ppf(1.0 - 0.5 * alpha);
    let mut pw_lo = Vec::with_capacity(m);
    let mut pw_hi = Vec::with_capacity(m);
    for i in 0..m {
        let half = z_crit * std_errors[i];
        pw_lo.push(beta[i] - half);
        pw_hi.push(beta[i] + half);
    }

    let n_draws = n_sim_draws.max(100);
    // Pre-normalize rows of B * L_b by 1 / SE_i outside the simulation loop.
    let mut bl_norm = Mat::zeros(m, k);
    let mut active_rows = Vec::with_capacity(m);
    for i in 0..m {
        let se = std_errors[i];
        if se > 1e-15 {
            let inv_se = 1.0 / se;
            for c in 0..k {
                bl_norm[(i, c)] = bl[(i, c)] * inv_se;
            }
            active_rows.push(i);
        }
    }
    let mut rng = SoRng::seed(seed);
    let mut sup_stats = Vec::with_capacity(n_draws);
    let mut z_draw = vec![0.0_f64; k];
    for _ in 0..n_draws {
        for slot in &mut z_draw {
            *slot = rng.standard_normal();
        }
        let mut sup = 0.0_f64;
        for &i in &active_rows {
            let mut val = 0.0_f64;
            for c in 0..k {
                val += bl_norm[(i, c)] * z_draw[c];
            }
            let a = val.abs();
            if a > sup {
                sup = a;
            }
        }
        sup_stats.push(sup);
    }
    let sim_crit = quantile_type7(&sup_stats, 1.0 - alpha)?.max(z_crit);
    let mut sim_lo = Vec::with_capacity(m);
    let mut sim_hi = Vec::with_capacity(m);
    for i in 0..m {
        let half = sim_crit * std_errors[i];
        sim_lo.push(beta[i] - half);
        sim_hi.push(beta[i] + half);
    }

    Ok((beta, std_errors, pw_lo, pw_hi, sim_lo, sim_hi, sim_crit))
}

/// Fit a 1D cubic P-spline with GCV-selected smoothing parameter to scattered `(t_i, y_i)` pairs,
/// returning `(basis_obj, coefs, best_lambda)`.
fn fit_1d_pspline_gcv(
    t: &[f64],
    y: &[f64],
    lo: f64,
    hi: f64,
    n_basis: usize,
) -> SoResult<(BSplineBasis, Vec<f64>, f64)> {
    let n = t.len();
    let k = n_basis.max(5);
    let basis = build_uniform_bspline(lo, hi, k, 3)?;
    let b_mat = basis.eval(t)?;
    let mut btb = gram_xtx(b_mat.as_ref())?;
    symmetrize(&mut btb)?;
    let bty = mat_vec_mul(b_mat.as_ref().transpose(), y)?;
    let yty = plain_dot(y, y);
    let p_mat = diff_penalty(k, 2)?;

    let tr_btb: f64 = (0..k).map(|j| btb[(j, j)]).sum();
    let tr_p: f64 = (0..k).map(|j| p_mat[(j, j)]).sum();
    let base_scale = if tr_p > 0.0 && tr_btb > 0.0 {
        tr_btb / tr_p
    } else {
        1.0
    };

    let nf = n as f64;
    let mut best_gcv = f64::INFINITY;
    let mut best_lam = base_scale;
    let mut best_coef = vec![0.0_f64; k];

    for step in 0..29 {
        let log10_fac = -6.0 + 12.0 * (step as f64) / 28.0;
        let lam = base_scale * 10.0_f64.powf(log10_fac);
        let mut h = Mat::from_fn(k, k, |i, j| {
            let ridge = if i == j {
                1e-10 * tr_btb.max(1.0) / (k as f64)
            } else {
                0.0
            };
            btb[(i, j)] + lam * p_mat[(i, j)] + ridge
        });
        symmetrize(&mut h)?;
        let Ok(chol) = CholeskySolver::factor(h.as_ref()) else {
            continue;
        };
        let Ok(coef_col) = chol.solve(col_ref_from_slice(&bty)) else {
            continue;
        };
        let coef = coef_col.into_vec();
        let Ok(h_inv) = chol.inverse() else {
            continue;
        };
        // edf = tr(H^{-1} B^T B)
        let mut edf = 0.0_f64;
        for i in 0..k {
            for j in 0..k {
                edf += h_inv[(i, j)] * btb[(j, i)];
            }
        }
        // RSS = y^T y - 2 c^T B^T y + c^T (B^T B) c
        let btb_c = mat_vec_mul(btb.as_ref(), &coef)?;
        let rss = (yty - 2.0 * plain_dot(&coef, &bty) + plain_dot(&coef, &btb_c)).max(0.0);
        let denom = (1.0 - edf / nf).max(1e-6);
        let gcv = (rss / nf) / (denom * denom);
        if gcv.is_finite() && gcv < best_gcv {
            best_gcv = gcv;
            best_lam = lam;
            best_coef = coef;
        }
    }

    Ok((basis, best_coef, best_lam))
}

// ============================================================================
// 4.1 Regular Dense & Roughness-Penalized FPCA (Ramsay & Silverman 2005)
// ============================================================================

/// Configuration for dense [`Fpca::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FpcaConfig {
    /// Fixed number of principal components $K$ (`None` selects by `variance_explained`).
    pub n_components: Option<usize>,
    /// Target cumulative proportion of variance explained in `(0, 1]` when `n_components` is
    /// `None` (default `0.95`).
    pub variance_explained: f64,
    /// Silverman (1996) roughness penalty $\lambda_s \ge 0$ (`0.0` = unpenalized FPCA; default `0.0`).
    pub smoothing_lambda: f64,
    /// Quadrature rule for functional inner products (default `QuadratureRule::Trapezoidal`).
    pub quadrature: QuadratureRule,
}

impl Default for FpcaConfig {
    fn default() -> Self {
        Self {
            n_components: None,
            variance_explained: 0.95,
            smoothing_lambda: 0.0,
            quadrature: QuadratureRule::Trapezoidal,
        }
    }
}

impl FpcaConfig {
    fn validate(&self) -> SoResult<()> {
        if let Some(k) = self.n_components
            && k == 0
        {
            return Err(SoError::InvalidInput(
                "FpcaConfig::n_components must be at least 1".to_owned(),
            ));
        }
        if !self.variance_explained.is_finite()
            || self.variance_explained <= 0.0
            || self.variance_explained > 1.0
        {
            return Err(SoError::InvalidInput(format!(
                "FpcaConfig::variance_explained must lie in (0, 1], got {}",
                self.variance_explained
            )));
        }
        validate_non_negative("FpcaConfig::smoothing_lambda", self.smoothing_lambda)?;
        Ok(())
    }
}

/// Fitted dense Functional Principal Component Analysis model returned by [`Fpca::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FpcaFit {
    /// Evaluation grid $t_0 < \dots < t_{M-1}$.
    pub grid: Vec<f64>,
    /// Quadrature weights $w_0, \dots, w_{M-1}$.
    pub weights: Vec<f64>,
    /// Sample mean function $\hat{\mu}(t_m)$.
    pub mean: Vec<f64>,
    /// Principal component eigenvalues $\hat{\lambda}_1 \ge \dots \ge \hat{\lambda}_K > 0$.
    pub eigenvalues: Vec<f64>,
    /// Proportion of total positive variance explained by each component.
    pub variance_ratio: Vec<f64>,
    /// Cumulative proportion of variance explained.
    pub cumulative_variance_ratio: Vec<f64>,
    /// Orthonormal eigenfunctions $\hat{\Phi} \in \mathbb{R}^{M \times K}$ satisfying
    /// $\hat{\Phi}^\top W \hat{\Phi} = I_K$.
    #[serde(with = "serde_mat")]
    pub eigenfunctions: Mat<f64>,
    /// Principal component scores $\hat{\Xi} = X_c W \hat{\Phi} \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
    /// Sample covariance surface $\hat{C} \in \mathbb{R}^{M \times M}$.
    #[serde(with = "serde_mat")]
    pub covariance: Mat<f64>,
}

impl FpcaFit {
    /// Project new curves $X_{\text{new}} \in \mathbb{R}^{n_{\text{new}} \times M}$ onto the fitted
    /// eigenfunctions via $\Xi_{\text{new}} = (X_{\text{new}} - \mathbf{1}\hat{\mu}^\top) W \hat{\Phi}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on grid-length mismatch or non-finite inputs.
    pub fn project(&self, curves: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let m = self.grid.len();
        if curves.ncols() != m {
            return Err(SoError::DimensionMismatch {
                context: "FpcaFit::project grid columns".to_owned(),
                expected: m,
                actual: curves.ncols(),
            });
        }
        validate_finite_mat("curves", curves)?;
        let n = curves.nrows();
        let xw = Mat::from_fn(n, m, |i, j| {
            (curves[(i, j)] - self.mean[j]) * self.weights[j]
        });
        mat_mul(xw.as_ref(), self.eigenfunctions.as_ref())
    }

    /// Reconstruct curves $\hat{X} = \mathbf{1}\hat{\mu}^\top + \Xi \hat{\Phi}^\top$ from scores
    /// $\Xi \in \mathbb{R}^{n_{\text{new}} \times K}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on component-count mismatch or non-finite scores.
    pub fn reconstruct(&self, scores: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let k = self.eigenfunctions.ncols();
        if scores.ncols() != k {
            return Err(SoError::DimensionMismatch {
                context: "FpcaFit::reconstruct score columns".to_owned(),
                expected: k,
                actual: scores.ncols(),
            });
        }
        validate_finite_mat("scores", scores)?;
        let centered = mat_mul_t(scores, self.eigenfunctions.as_ref())?;
        let n = scores.nrows();
        let m = self.grid.len();
        Ok(Mat::from_fn(n, m, |i, j| centered[(i, j)] + self.mean[j]))
    }
}

/// Build the second divided-difference roughness penalty $R_2 = D_2^\top W_{\text{int}} D_2$
/// on a strictly increasing grid $t_0 < \dots < t_{M-1}$ ($M \ge 3$).
fn grid_second_deriv_penalty(grid: &[f64]) -> SoResult<Mat<f64>> {
    let m = grid.len();
    if m < 3 {
        return Ok(Mat::zeros(m, m));
    }
    let rows = m - 2;
    let mut d2_w = Mat::zeros(rows, m);
    for i in 0..rows {
        let h0 = grid[i + 1] - grid[i];
        let h1 = grid[i + 2] - grid[i + 1];
        let h_avg = 0.5 * (h0 + h1);
        let sw = h_avg.sqrt();
        // Second divided difference: 2 * ((f_{i+2}-f_{i+1})/h1 - (f_{i+1}-f_i)/h0) / (h0 + h1)
        let inv_sum = 2.0 / (h0 + h1);
        d2_w[(i, i)] = sw * inv_sum / h0;
        d2_w[(i, i + 1)] = -sw * inv_sum * (1.0 / h0 + 1.0 / h1);
        d2_w[(i, i + 2)] = sw * inv_sum / h1;
    }
    let mut r2 = gram_xtx(d2_w.as_ref())?;
    symmetrize(&mut r2)?;
    Ok(r2)
}

// ============================================================================
// 4.2 Sparse Irregular FPCA — PACE (Yao, Müller & Wang 2005; R `fdapace` Parity)
// ============================================================================

/// Single subject's irregularly sampled noisy functional observations $(t_{ij}, Y_{ij})_{j=1}^{N_i}$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseCurve {
    /// Observation timestamps $t_{i, 1}, \dots, t_{i, N_i}$.
    pub times: Vec<f64>,
    /// Observed noisy values $Y_{i, 1}, \dots, Y_{i, N_i}$.
    pub values: Vec<f64>,
}

/// Configuration for sparse irregular FPCA via PACE ([`Fpca::fit_sparse`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaceConfig {
    /// Optional explicit evaluation grid (`None` generates a uniform grid of `grid_size` points).
    pub grid: Option<Vec<f64>>,
    /// Number of grid points when `grid` is `None` (default `51`, must be $\ge 5$).
    pub grid_size: usize,
    /// Fixed number of principal components $K$ (`None` selects by `variance_explained`).
    pub n_components: Option<usize>,
    /// Cumulative variance threshold in `(0, 1]` when `n_components` is `None` (default `0.95`).
    pub variance_explained: f64,
    /// Cubic B-spline basis dimension for 1D mean & diagonal variance smoothers (default `10`).
    pub mean_n_basis: usize,
    /// Marginal cubic B-spline basis dimension $K_G$ for the 2D off-diagonal covariance smoother
    /// (default `8`).
    pub cov_n_basis: usize,
}

impl Default for PaceConfig {
    fn default() -> Self {
        Self {
            grid: None,
            grid_size: 51,
            n_components: None,
            variance_explained: 0.95,
            mean_n_basis: 10,
            cov_n_basis: 8,
        }
    }
}

impl PaceConfig {
    fn validate(&self) -> SoResult<()> {
        if let Some(ref g) = self.grid {
            validate_grid("PaceConfig::grid", g, 5)?;
        } else if self.grid_size < 5 {
            return Err(SoError::InvalidInput(format!(
                "PaceConfig::grid_size must be at least 5, got {}",
                self.grid_size
            )));
        }
        if let Some(k) = self.n_components
            && k == 0
        {
            return Err(SoError::InvalidInput(
                "PaceConfig::n_components must be at least 1".to_owned(),
            ));
        }
        if !self.variance_explained.is_finite()
            || self.variance_explained <= 0.0
            || self.variance_explained > 1.0
        {
            return Err(SoError::InvalidInput(format!(
                "PaceConfig::variance_explained must lie in (0, 1], got {}",
                self.variance_explained
            )));
        }
        if self.mean_n_basis < 5 {
            return Err(SoError::InvalidInput(format!(
                "PaceConfig::mean_n_basis must be at least 5, got {}",
                self.mean_n_basis
            )));
        }
        if self.cov_n_basis < 5 {
            return Err(SoError::InvalidInput(format!(
                "PaceConfig::cov_n_basis must be at least 5, got {}",
                self.cov_n_basis
            )));
        }
        Ok(())
    }
}

/// Fitted PACE (Principal Analysis by Conditional Expectation) sparse FPCA model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaceFit {
    /// Regular evaluation grid $g_0 < \dots < g_{M-1}$.
    pub grid: Vec<f64>,
    /// Trapezoidal quadrature weights on `grid`.
    pub weights: Vec<f64>,
    /// Estimated smooth mean function $\hat{\mu}(g_m)$.
    pub mean: Vec<f64>,
    /// Positive truncated eigenvalues $\hat{\lambda}_1 \ge \dots \ge \hat{\lambda}_K > 0$.
    pub eigenvalues: Vec<f64>,
    /// Proportion of positive covariance variance explained per component.
    pub variance_ratio: Vec<f64>,
    /// Orthonormal eigenfunctions $\hat{\Phi} \in \mathbb{R}^{M \times K}$ ($\hat{\Phi}^\top W \hat{\Phi} = I_K$).
    #[serde(with = "serde_mat")]
    pub eigenfunctions: Mat<f64>,
    /// PSD-truncated smooth covariance surface $\hat{G}_{\text{PSD}} = \hat{\Phi}\Lambda\hat{\Phi}^\top$.
    #[serde(with = "serde_mat")]
    pub covariance_psd: Mat<f64>,
    /// Estimated measurement-error variance $\hat{\sigma}^2 > 0$.
    pub noise_variance: f64,
    /// PACE BLUP conditional-expectation scores $\hat{\Xi} \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
    /// Per-subject conditional score posterior covariances $\Omega_i = \operatorname{Cov}(\xi_i \mid Y_i) \in \mathbb{R}^{K \times K}$.
    #[serde(with = "serde_vec_mat")]
    pub score_covs: Vec<Mat<f64>>,
    /// Reconstructed subject trajectories $\hat{X}_i(g_m) = \hat{\mu}(g_m) + (\hat{\Phi}\hat{\xi}_i)_m$.
    #[serde(with = "serde_mat")]
    pub reconstructed: Mat<f64>,
    /// Pointwise posterior standard errors $\sqrt{(\hat{\Phi}\Omega_i\hat{\Phi}^\top)_{mm}}$.
    #[serde(with = "serde_mat")]
    pub reconstructed_se: Mat<f64>,
}

impl PaceFit {
    /// Compute PACE BLUP conditional-expectation scores, posterior covariance, reconstructed curve,
    /// and pointwise posterior SEs for a new sparse subject.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on mismatched or non-finite subject observations.
    #[allow(
        clippy::type_complexity,
        reason = "4-tuple prediction output (scores, score_cov, reconstructed, reconstructed_se)"
    )]
    pub fn predict_subject(
        &self,
        curve: &SparseCurve,
    ) -> SoResult<(Vec<f64>, Mat<f64>, Vec<f64>, Vec<f64>)> {
        if curve.times.len() != curve.values.len() {
            return Err(SoError::DimensionMismatch {
                context: "PaceFit::predict_subject times vs values".to_owned(),
                expected: curve.times.len(),
                actual: curve.values.len(),
            });
        }
        validate_finite_slice("curve.times", &curve.times)?;
        validate_finite_slice("curve.values", &curve.values)?;

        let m = self.grid.len();
        let k = self.eigenfunctions.ncols();
        let mean_interp = PchipInterpolant::fit(&self.grid, &self.mean)?;
        let mut phi_interps = Vec::with_capacity(k);
        for c in 0..k {
            let col: Vec<f64> = (0..m).map(|r| self.eigenfunctions[(r, c)]).collect();
            phi_interps.push(PchipInterpolant::fit(&self.grid, &col)?);
        }

        pace_blup_one(
            curve,
            &self.mean,
            self.eigenfunctions.as_ref(),
            &self.eigenvalues,
            self.noise_variance,
            &mean_interp,
            &phi_interps,
        )
    }
}

type PaceBlupOut = (Vec<f64>, Mat<f64>, Vec<f64>, Vec<f64>);

/// Cancellation-free $O(N_i K^2 + K^3)$ PACE BLUP score & posterior covariance for one subject.
fn pace_blup_one(
    curve: &SparseCurve,
    mean_grid: &[f64],
    phi_grid: MatRef<'_, f64>,
    eigenvalues: &[f64],
    sigma2: f64,
    mean_interp: &PchipInterpolant,
    phi_interps: &[PchipInterpolant],
) -> SoResult<PaceBlupOut> {
    let m = mean_grid.len();
    let k = eigenvalues.len();
    let ni = curve.times.len();

    if ni == 0 {
        let scores = vec![0.0_f64; k];
        let omega = Mat::from_fn(k, k, |a, b| if a == b { eigenvalues[a] } else { 0.0 });
        let mut se = Vec::with_capacity(m);
        for r in 0..m {
            let mut v = 0.0_f64;
            for c in 0..k {
                let p = phi_grid[(r, c)];
                v += eigenvalues[c] * p * p;
            }
            se.push(v.max(0.0).sqrt());
        }
        return Ok((scores, omega, mean_grid.to_vec(), se));
    }

    let mut r_i = Vec::with_capacity(ni);
    let mut phi_i = Mat::zeros(ni, k);
    for j in 0..ni {
        let tj = curve.times[j];
        r_i.push(curve.values[j] - mean_interp.eval(tj));
        for c in 0..k {
            phi_i[(j, c)] = phi_interps[c].eval(tj);
        }
    }

    let sqrt_lam: Vec<f64> = eigenvalues.iter().map(|&l| l.max(0.0).sqrt()).collect();
    let mut ptp = gram_xtx(phi_i.as_ref())?;
    symmetrize(&mut ptp)?;

    // A_i = sigma2 * I_K + Lambda^{1/2} (Phi_i^T Phi_i) Lambda^{1/2}
    let mut a_mat = Mat::from_fn(k, k, |a, b| {
        let base = sqrt_lam[a] * ptp[(a, b)] * sqrt_lam[b];
        if a == b { base + sigma2 } else { base }
    });
    symmetrize(&mut a_mat)?;
    let chol = CholeskySolver::factor(a_mat.as_ref())?;

    // rhs = Lambda^{1/2} Phi_i^T r_i
    let ptr = mat_vec_mul(phi_i.as_ref().transpose(), &r_i)?;
    let rhs: Vec<f64> = ptr
        .iter()
        .zip(sqrt_lam.iter())
        .map(|(&v, &sl)| sl * v)
        .collect();
    let sol = chol.solve(col_ref_from_slice(&rhs))?.into_vec();
    let scores: Vec<f64> = sol
        .iter()
        .zip(sqrt_lam.iter())
        .map(|(&v, &sl)| sl * v)
        .collect();

    // Omega_i = sigma2 * Lambda^{1/2} A_i^{-1} Lambda^{1/2}
    let a_inv = chol.inverse()?;
    let mut omega = Mat::from_fn(k, k, |a, b| {
        sigma2 * sqrt_lam[a] * a_inv[(a, b)] * sqrt_lam[b]
    });
    symmetrize(&mut omega)?;

    // Reconstructed curve and pointwise SE.
    let phi_xi = mat_vec_mul(phi_grid, &scores)?;
    let recon: Vec<f64> = mean_grid
        .iter()
        .zip(phi_xi.iter())
        .map(|(&mu, &dx)| mu + dx)
        .collect();

    let phi_omega = mat_mul(phi_grid, omega.as_ref())?;
    let mut se = Vec::with_capacity(m);
    for r in 0..m {
        let mut var_r = 0.0_f64;
        for c in 0..k {
            var_r += phi_omega[(r, c)] * phi_grid[(r, c)];
        }
        se.push(var_r.max(0.0).sqrt());
    }

    Ok((scores, omega, recon, se))
}

/// Functional Principal Component Analysis (dense, smooth, and sparse PACE).
#[derive(Debug, Clone, Copy)]
pub struct Fpca;

impl Fpca {
    /// Fit dense (or Silverman 1996 roughness-penalized) FPCA on regular curves
    /// `curves` ($n \times M$) evaluated on strictly increasing `grid` (length $M$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, $n < 2$, non-increasing grid, or non-finite data.
    pub fn fit(curves: MatRef<'_, f64>, grid: &[f64], config: &FpcaConfig) -> SoResult<FpcaFit> {
        let n = curves.nrows();
        let m = curves.ncols();
        if n < 2 {
            return Err(SoError::InsufficientObservations {
                context: "Fpca::fit curves".to_owned(),
                required: 2,
                actual: n,
            });
        }
        validate_grid("Fpca::fit", grid, 2)?;
        if grid.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "Fpca::fit curves columns vs grid".to_owned(),
                expected: grid.len(),
                actual: m,
            });
        }
        validate_finite_mat("curves", curves)?;
        config.validate()?;

        let weights = quadrature_weights(grid, config.quadrature)?;
        let x_det = copy_mat_deterministic(curves);

        // Column means & centered curves.
        let mut mean = Vec::with_capacity(m);
        let mut x_c = Mat::zeros(n, m);
        for j in 0..m {
            let col: Vec<f64> = (0..n).map(|i| x_det[(i, j)]).collect();
            let parts = accurate_mean_and_residuals(&col)?;
            mean.push(parts.mean);
            for (i, &r) in parts.residuals.iter().enumerate() {
                x_c[(i, j)] = r;
            }
        }

        // Sample covariance C = (1 / (n - 1)) X_c^T X_c
        let mut cov = gram_xtx(x_c.as_ref())?;
        let inv_nm1 = 1.0 / ((n - 1) as f64);
        for j in 0..m {
            for i in 0..m {
                cov[(i, j)] *= inv_nm1;
            }
        }
        symmetrize(&mut cov)?;

        let sqrt_w: Vec<f64> = weights.iter().map(|&w| w.sqrt()).collect();

        // Solve weighted (or Silverman roughness-penalized) eigenproblem.
        let (all_eigs_desc, phi_all) = if config.smoothing_lambda <= 0.0 {
            let mut a_sym = Mat::from_fn(m, m, |i, j| sqrt_w[i] * cov[(i, j)] * sqrt_w[j]);
            symmetrize(&mut a_sym)?;
            let eig = SymEigSolver::factor(a_sym.as_ref())?;
            let vals = eig.eigenvalues();
            let vecs = eig.eigenvectors();
            // Sort descending (SymEigSolver returns ascending).
            let mut desc_vals = Vec::with_capacity(m);
            let mut phi_mat = Mat::zeros(m, m);
            for k_idx in 0..m {
                let src = m - 1 - k_idx;
                desc_vals.push(vals[src]);
                for i in 0..m {
                    phi_mat[(i, k_idx)] = vecs[(i, src)] / sqrt_w[i];
                }
            }
            (desc_vals, phi_mat)
        } else {
            let r2 = grid_second_deriv_penalty(grid)?;
            let mut s_mat = Mat::from_fn(m, m, |i, j| {
                let w_ij = if i == j { weights[i] } else { 0.0 };
                w_ij + config.smoothing_lambda * r2[(i, j)]
            });
            symmetrize(&mut s_mat)?;
            let chol = CholeskySolver::factor(s_mat.as_ref())?;
            let eye = Mat::from_fn(m, m, |i, j| if i == j { 1.0 } else { 0.0 });
            let l_inv = chol.solve_lower_mat(eye.as_ref())?;

            // M = L_S^{-1} (W C W) L_S^{-T}
            let wcw = Mat::from_fn(m, m, |i, j| weights[i] * cov[(i, j)] * weights[j]);
            let tmp = mat_mul(l_inv.as_ref(), wcw.as_ref())?;
            let mut m_sym = mat_mul_t(tmp.as_ref(), l_inv.as_ref())?;
            symmetrize(&mut m_sym)?;

            let eig = SymEigSolver::factor(m_sym.as_ref())?;
            let vals = eig.eigenvalues();
            let vecs = eig.eigenvectors();
            let mut desc_vals = Vec::with_capacity(m);
            let mut phi_mat = Mat::zeros(m, m);
            // phi_k = normalize_W(L_S^{-T} u_k)
            let raw_vecs = mat_mul(l_inv.as_ref().transpose(), vecs)?;
            for k_idx in 0..m {
                let src = m - 1 - k_idx;
                let mut w_norm_sq = 0.0_f64;
                for i in 0..m {
                    let v = raw_vecs[(i, src)];
                    w_norm_sq += weights[i] * v * v;
                }
                let inv_nrm = if w_norm_sq > 0.0 {
                    1.0 / w_norm_sq.sqrt()
                } else {
                    0.0
                };
                for i in 0..m {
                    phi_mat[(i, k_idx)] = raw_vecs[(i, src)] * inv_nrm;
                }
                // Effective variance captured by smoothed eigenfunction: phi_k^T W C W phi_k.
                let mut w_phi = vec![0.0_f64; m];
                for i in 0..m {
                    w_phi[i] = weights[i] * phi_mat[(i, k_idx)];
                }
                let c_wphi = mat_vec_mul(cov.as_ref(), &w_phi)?;
                let lam_eff = plain_dot(&w_phi, &c_wphi).max(0.0);
                // Preserve ordering from generalized spectrum while reporting positive variance.
                let _ = vals[src];
                desc_vals.push(lam_eff);
            }
            (desc_vals, phi_mat)
        };

        let max_ev = all_eigs_desc.first().copied().unwrap_or(0.0);
        let pos_tol = (m as f64) * 1e-12 * max_ev.max(1e-30);
        let n_pos = all_eigs_desc
            .iter()
            .take_while(|&&v| v > pos_tol)
            .count()
            .max(1);
        let total_pos: f64 = all_eigs_desc.iter().take(n_pos).sum::<f64>().max(1e-30);

        let k_sel = match config.n_components {
            Some(k) => k.min(n_pos),
            None => {
                let mut cum = 0.0_f64;
                let mut k_auto = n_pos;
                for (idx, &ev) in all_eigs_desc.iter().take(n_pos).enumerate() {
                    cum += ev / total_pos;
                    if cum >= config.variance_explained {
                        k_auto = idx + 1;
                        break;
                    }
                }
                k_auto
            }
        };

        let eigenvalues: Vec<f64> = all_eigs_desc.iter().take(k_sel).copied().collect();
        let variance_ratio: Vec<f64> = eigenvalues.iter().map(|&ev| ev / total_pos).collect();
        let mut cumulative_variance_ratio = Vec::with_capacity(k_sel);
        let mut acc = 0.0_f64;
        for &r in &variance_ratio {
            acc += r;
            cumulative_variance_ratio.push(acc.min(1.0));
        }

        let mut eigenfunctions = Mat::from_fn(m, k_sel, |i, j| phi_all[(i, j)]);
        for c in 0..k_sel {
            canonicalize_eigenfunction_sign(&mut eigenfunctions, c);
        }

        // Scores Xi = X_c W Phi
        let xc_w = Mat::from_fn(n, m, |i, j| x_c[(i, j)] * weights[j]);
        let scores = mat_mul(xc_w.as_ref(), eigenfunctions.as_ref())?;

        Ok(FpcaFit {
            grid: grid.to_vec(),
            weights,
            mean,
            eigenvalues,
            variance_ratio,
            cumulative_variance_ratio,
            eigenfunctions,
            scores,
            covariance: cov,
        })
    }

    /// Fit sparse irregular Functional Principal Component Analysis via PACE
    /// (Yao, Müller & Wang 2005).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `subjects` has fewer than 2 subjects or
    /// zero off-diagonal within-subject pairs (`#295 #3`), or validation errors on non-finite data.
    pub fn fit_sparse(subjects: &[SparseCurve], config: &PaceConfig) -> SoResult<PaceFit> {
        config.validate()?;
        let n = subjects.len();
        if n < 2 {
            return Err(SoError::InsufficientObservations {
                context: "Fpca::fit_sparse subjects".to_owned(),
                required: 2,
                actual: n,
            });
        }

        let mut all_t = Vec::new();
        let mut all_y = Vec::new();
        let mut n_offdiag_pairs = 0usize;
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;

        for (i, subj) in subjects.iter().enumerate() {
            if subj.times.len() != subj.values.len() {
                return Err(SoError::DimensionMismatch {
                    context: format!("Fpca::fit_sparse subject[{i}] times vs values"),
                    expected: subj.times.len(),
                    actual: subj.values.len(),
                });
            }
            validate_finite_slice("subject.times", &subj.times)?;
            validate_finite_slice("subject.values", &subj.values)?;
            let ni = subj.times.len();
            if ni >= 2 {
                n_offdiag_pairs += ni * (ni - 1);
            }
            for (&ti, &yi) in subj.times.iter().zip(subj.values.iter()) {
                if ti < t_min {
                    t_min = ti;
                }
                if ti > t_max {
                    t_max = ti;
                }
                all_t.push(ti);
                all_y.push(yi);
            }
        }

        // Mandatory #295 #3 guard: require at least 1 off-diagonal within-subject pair.
        if n_offdiag_pairs < 1 {
            return Err(SoError::InsufficientObservations {
                context: "Fpca::fit_sparse PACE off-diagonal pairs (need at least one subject with >= 2 observations)".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if !t_min.is_finite() || !t_max.is_finite() || t_max <= t_min {
            return Err(SoError::InvalidInput(
                "Fpca::fit_sparse: observed timestamps must span a strictly positive interval"
                    .to_owned(),
            ));
        }

        let grid: Vec<f64> = match config.grid {
            Some(ref g) => g.clone(),
            None => {
                let m = config.grid_size;
                (0..m)
                    .map(|idx| t_min + (t_max - t_min) * (idx as f64) / ((m - 1) as f64))
                    .collect()
            }
        };
        let m = grid.len();
        let weights = quadrature_weights(&grid, QuadratureRule::Trapezoidal)?;
        let dom_lo = t_min.min(grid[0]);
        let dom_hi = t_max.max(grid[m - 1]);

        // 1. Pooled smooth mean mu_hat(t) via 1D cubic P-spline (GCV).
        let (mean_basis, mean_coef, _) =
            fit_1d_pspline_gcv(&all_t, &all_y, dom_lo, dom_hi, config.mean_n_basis)?;
        let b_mean_grid = mean_basis.eval(&grid)?;
        let mean = mat_vec_mul(b_mean_grid.as_ref(), &mean_coef)?;

        // Subject residuals r_{ij} = Y_{ij} - mu_hat(t_{ij}).
        let mut subj_resids: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut all_r2 = Vec::with_capacity(all_t.len());
        for subj in subjects {
            if subj.times.is_empty() {
                subj_resids.push(Vec::new());
                continue;
            }
            let b_i = mean_basis.eval(&subj.times)?;
            let mu_i = mat_vec_mul(b_i.as_ref(), &mean_coef)?;
            let mut r_i = Vec::with_capacity(subj.times.len());
            for (&yi, &mui) in subj.values.iter().zip(mu_i.iter()) {
                let r = yi - mui;
                r_i.push(r);
                all_r2.push(r * r);
            }
            subj_resids.push(r_i);
        }

        // 2. Off-diagonal 2D tensor-product cubic P-spline covariance smoother.
        let kg = config.cov_n_basis;
        let k2 = kg * kg;
        let cov_basis = build_uniform_bspline(dom_lo, dom_hi, kg, 3)?;
        let mut h_2d = Mat::zeros(k2, k2);
        let mut c_2d = vec![0.0_f64; k2];
        let mut raw_y2_sum = NeumaierSum::new();

        for (subj, r_i) in subjects.iter().zip(subj_resids.iter()) {
            let ni = subj.times.len();
            if ni < 2 {
                continue;
            }
            let b_i = cov_basis.eval(&subj.times)?;
            // v_i = B_i^T r_i (length kg)
            let v_i = mat_vec_mul(b_i.as_ref().transpose(), r_i)?;
            // M_i = B_i^T B_i (kg x kg)
            let m_i = gram_xtx(b_i.as_ref())?;

            // Off-diagonal sum of squared raw covariances: (sum r^2)^2 - sum r^4
            let mut s_r2 = 0.0_f64;
            let mut s_r4 = 0.0_f64;
            for &r in r_i {
                let r2 = r * r;
                s_r2 += r2;
                s_r4 += r2 * r2;
            }
            raw_y2_sum.add(s_r2 * s_r2 - s_r4);

            // RHS c_2d += vec(v_i v_i^T - B_i^T diag(r_i^2) B_i)
            for a in 0..kg {
                for b in 0..kg {
                    let mut diag_ab = 0.0_f64;
                    for j in 0..ni {
                        diag_ab += b_i[(j, a)] * b_i[(j, b)] * r_i[j] * r_i[j];
                    }
                    c_2d[a * kg + b] += v_i[a] * v_i[b] - diag_ab;
                }
            }

            // Normal matrix H_2d += M_i \otimes M_i - sum_j (B_{ij} \otimes B_{ij})(B_{ij} \otimes B_{ij})^T
            for a in 0..kg {
                for c in 0..kg {
                    let mac = m_i[(a, c)];
                    if mac == 0.0 {
                        continue;
                    }
                    for b in 0..kg {
                        let row = a * kg + b;
                        for d in 0..kg {
                            h_2d[(row, c * kg + d)] += mac * m_i[(b, d)];
                        }
                    }
                }
            }

            // Subtract diagonal j == l contributions exploiting B-spline sparsity (<= 4 nonzeros/row).
            let mut nz_cols: Vec<(usize, f64)> = Vec::with_capacity(6);
            for j in 0..ni {
                nz_cols.clear();
                for a in 0..kg {
                    let v = b_i[(j, a)];
                    if v != 0.0 {
                        nz_cols.push((a, v));
                    }
                }
                let mut pairs: Vec<(usize, f64)> =
                    Vec::with_capacity(nz_cols.len() * nz_cols.len());
                for &(a, va) in &nz_cols {
                    for &(b, vb) in &nz_cols {
                        pairs.push((a * kg + b, va * vb));
                    }
                }
                for &(row, u_r) in &pairs {
                    for &(col, u_c) in &pairs {
                        h_2d[(row, col)] -= u_r * u_c;
                    }
                }
            }
        }
        symmetrize(&mut h_2d)?;

        // 2D isotropic penalty P_2D = P_2 \otimes I + I \otimes P_2.
        let p2_1d = diff_penalty(kg, 2)?;
        let eye_kg = Mat::from_fn(kg, kg, |i, j| if i == j { 1.0 } else { 0.0 });
        let p_a = kronecker(p2_1d.as_ref(), eye_kg.as_ref())?;
        let p_b = kronecker(eye_kg.as_ref(), p2_1d.as_ref())?;
        let mut p_2d = Mat::from_fn(k2, k2, |i, j| p_a[(i, j)] + p_b[(i, j)]);
        symmetrize(&mut p_2d)?;

        let tr_h: f64 = (0..k2).map(|j| h_2d[(j, j)]).sum();
        let tr_p: f64 = (0..k2).map(|j| p_2d[(j, j)]).sum();
        let cov_scale = if tr_p > 0.0 && tr_h > 0.0 {
            tr_h / tr_p
        } else {
            1.0
        };
        let n_pairs_f = n_offdiag_pairs as f64;
        let y2_tot = raw_y2_sum.sum();

        let mut best_gcv = f64::INFINITY;
        let mut best_theta = vec![0.0_f64; k2];
        for step in 0..25 {
            let log10_fac = -5.0 + 10.0 * (step as f64) / 24.0;
            let lam = cov_scale * 10.0_f64.powf(log10_fac);
            let mut h_pen = Mat::from_fn(k2, k2, |i, j| {
                let jitter = if i == j {
                    1e-8 * tr_h.max(1.0) / (k2 as f64)
                } else {
                    0.0
                };
                h_2d[(i, j)] + lam * p_2d[(i, j)] + jitter
            });
            symmetrize(&mut h_pen)?;
            let Ok(chol) = CholeskySolver::factor(h_pen.as_ref()) else {
                continue;
            };
            let Ok(th_col) = chol.solve(col_ref_from_slice(&c_2d)) else {
                continue;
            };
            let th = th_col.into_vec();
            let Ok(h_inv) = chol.inverse() else {
                continue;
            };
            let mut edf = 0.0_f64;
            for i in 0..k2 {
                for j in 0..k2 {
                    edf += h_inv[(i, j)] * h_2d[(j, i)];
                }
            }
            let h_th = mat_vec_mul(h_2d.as_ref(), &th)?;
            let rss = (y2_tot - 2.0 * plain_dot(&th, &c_2d) + plain_dot(&th, &h_th)).max(0.0);
            let denom = (1.0 - edf / n_pairs_f).max(1e-6);
            let gcv = (rss / n_pairs_f) / (denom * denom);
            if gcv.is_finite() && gcv < best_gcv {
                best_gcv = gcv;
                best_theta = th;
            }
        }

        // Evaluate G_raw = B_g * Theta * B_g^T and symmetrize.
        let b_cov_grid = cov_basis.eval(&grid)?;
        let theta_mat = Mat::from_fn(kg, kg, |a, b| best_theta[a * kg + b]);
        let tmp_g = mat_mul(b_cov_grid.as_ref(), theta_mat.as_ref())?;
        let mut g_raw = mat_mul_t(tmp_g.as_ref(), b_cov_grid.as_ref())?;
        symmetrize(&mut g_raw)?;

        // W-weighted eigendecomposition and strict positive truncation.
        let sqrt_w: Vec<f64> = weights.iter().map(|&w| w.sqrt()).collect();
        let mut wg_sym = Mat::from_fn(m, m, |i, j| sqrt_w[i] * g_raw[(i, j)] * sqrt_w[j]);
        symmetrize(&mut wg_sym)?;
        let eig = SymEigSolver::factor(wg_sym.as_ref())?;
        let vals = eig.eigenvalues();
        let vecs = eig.eigenvectors();

        let mut pos_eigs = Vec::new();
        let mut pos_src = Vec::new();
        let max_ev = vals.last().copied().unwrap_or(0.0);
        let pos_floor = (m as f64) * 1e-12 * max_ev.max(1e-30);
        for k_idx in 0..m {
            let src = m - 1 - k_idx;
            if vals[src] > pos_floor {
                pos_eigs.push(vals[src]);
                pos_src.push(src);
            }
        }
        if pos_eigs.is_empty() {
            // Fallback single flat mode with tiny positive variance if covariance is identically 0.
            pos_eigs.push(1e-8);
            pos_src.push(m - 1);
        }

        let total_pos: f64 = pos_eigs.iter().sum::<f64>().max(1e-30);
        let k_sel = match config.n_components {
            Some(k) => k.min(pos_eigs.len()),
            None => {
                let mut cum = 0.0_f64;
                let mut k_auto = pos_eigs.len();
                for (idx, &ev) in pos_eigs.iter().enumerate() {
                    cum += ev / total_pos;
                    if cum >= config.variance_explained {
                        k_auto = idx + 1;
                        break;
                    }
                }
                k_auto
            }
        };

        let eigenvalues: Vec<f64> = pos_eigs.iter().take(k_sel).copied().collect();
        let variance_ratio: Vec<f64> = eigenvalues.iter().map(|&ev| ev / total_pos).collect();
        let mut eigenfunctions = Mat::from_fn(m, k_sel, |i, c| {
            let src = pos_src[c];
            vecs[(i, src)] / sqrt_w[i]
        });
        for c in 0..k_sel {
            canonicalize_eigenfunction_sign(&mut eigenfunctions, c);
        }

        // G_PSD = Phi Lambda Phi^T
        let phi_lam = Mat::from_fn(m, k_sel, |i, c| eigenfunctions[(i, c)] * eigenvalues[c]);
        let mut covariance_psd = mat_mul_t(phi_lam.as_ref(), eigenfunctions.as_ref())?;
        symmetrize(&mut covariance_psd)?;

        // 3. Inner-half-interval noise variance sigma^2 (Yao et al. 2005 Eq. 4).
        let (v_basis, v_coef, _) =
            fit_1d_pspline_gcv(&all_t, &all_r2, dom_lo, dom_hi, config.mean_n_basis)?;
        let b_v_grid = v_basis.eval(&grid)?;
        let v_diag = mat_vec_mul(b_v_grid.as_ref(), &v_coef)?;

        let span = grid[m - 1] - grid[0];
        let t1_lo = grid[0] + 0.25 * span;
        let t1_hi = grid[0] + 0.75 * span;
        let diff_diag: Vec<f64> = (0..m)
            .map(|idx| v_diag[idx] - covariance_psd[(idx, idx)])
            .collect();
        let diff_interp = PchipInterpolant::fit(&grid, &diff_diag)?;

        let mut inner_pts = vec![t1_lo];
        for &g in &grid {
            if g > t1_lo && g < t1_hi {
                inner_pts.push(g);
            }
        }
        inner_pts.push(t1_hi);
        let mut integral = 0.0_f64;
        for w in inner_pts.windows(2) {
            let f0 = diff_interp.eval(w[0]);
            let f1 = diff_interp.eval(w[1]);
            integral += 0.5 * (f0 + f1) * (w[1] - w[0]);
        }
        let max_g_diag = (0..m)
            .map(|idx| covariance_psd[(idx, idx)])
            .fold(0.0_f64, f64::max);
        let noise_variance = (2.0 * integral / span).max(1e-8 * max_g_diag.max(1e-12));

        // 4. Exact PACE BLUP scores, posterior covariances, and reconstructed curves.
        let mean_interp = PchipInterpolant::fit(&grid, &mean)?;
        let mut phi_interps = Vec::with_capacity(k_sel);
        for c in 0..k_sel {
            let col: Vec<f64> = (0..m).map(|r| eigenfunctions[(r, c)]).collect();
            phi_interps.push(PchipInterpolant::fit(&grid, &col)?);
        }

        let mut scores = Mat::zeros(n, k_sel);
        let mut score_covs = Vec::with_capacity(n);
        let mut reconstructed = Mat::zeros(n, m);
        let mut reconstructed_se = Mat::zeros(n, m);

        for (i, subj) in subjects.iter().enumerate() {
            let (xi_i, om_i, rec_i, se_i) = pace_blup_one(
                subj,
                &mean,
                eigenfunctions.as_ref(),
                &eigenvalues,
                noise_variance,
                &mean_interp,
                &phi_interps,
            )?;
            for c in 0..k_sel {
                scores[(i, c)] = xi_i[c];
            }
            for r in 0..m {
                reconstructed[(i, r)] = rec_i[r];
                reconstructed_se[(i, r)] = se_i[r];
            }
            score_covs.push(om_i);
        }

        Ok(PaceFit {
            grid,
            weights,
            mean,
            eigenvalues,
            variance_ratio,
            eigenfunctions,
            covariance_psd,
            noise_variance,
            scores,
            score_covs,
            reconstructed,
            reconstructed_se,
        })
    }
}

// ============================================================================
// 4.3 ScalarOnFunctionReg (`SoFR`, Wood 2011 REML Engine via `crate::gam::reml`)
// ============================================================================

/// Specification for one functional predictor block $X^{(\ell)} \in \mathbb{R}^{n \times M_\ell}$
/// in [`ScalarOnFunctionReg::fit`].
#[derive(Debug, Clone)]
pub struct FunctionalPredictor<'a> {
    /// Functional observations ($n \times M_\ell$).
    pub curves: MatRef<'a, f64>,
    /// Strictly increasing evaluation grid $t_0 < \dots < t_{M_\ell - 1}$.
    pub grid: &'a [f64],
    /// Number of B-spline basis functions $K_\ell$ (default `15`).
    pub n_basis: usize,
    /// B-spline polynomial degree (default `3`).
    pub degree: usize,
    /// Difference penalty order (default `2`).
    pub pen_order: usize,
}

impl<'a> FunctionalPredictor<'a> {
    /// Construct a [`FunctionalPredictor`] with default cubic P-spline settings
    /// (`n_basis = 15`, `degree = 3`, `pen_order = 2`).
    #[must_use]
    pub fn new(curves: MatRef<'a, f64>, grid: &'a [f64]) -> Self {
        Self {
            curves,
            grid,
            n_basis: 15,
            degree: 3,
            pen_order: 2,
        }
    }
}

/// Configuration for [`ScalarOnFunctionReg::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SofrConfig {
    /// GLM response family (`Gaussian`, `Binomial`, `Poisson`, `Gamma`; default `Gaussian`).
    pub family: GlmFamily,
    /// Optional explicit link function (`None` uses the family's canonical/default link).
    pub link: Option<GlmLink>,
    /// Smoothing-parameter selection criterion (`Reml`, `Ml`, `Gcv`, `Ubre`; default `Reml`).
    pub method: GamSmoothingMethod,
    /// Significance level $\alpha \in (0, 1)$ for pointwise & simultaneous bands (default `0.05`).
    pub alpha: f64,
    /// Number of posterior simulation draws for simultaneous sup-norm bands (default `2_000`).
    pub n_sim_draws: usize,
    /// Deterministic PRNG seed for simultaneous band simulation (default `42`).
    pub seed: u64,
    /// Maximum PIRLS iterations for non-Gaussian families (default `100`).
    pub max_iter: usize,
}

impl Default for SofrConfig {
    fn default() -> Self {
        Self {
            family: GlmFamily::Gaussian,
            link: None,
            method: GamSmoothingMethod::Reml,
            alpha: 0.05,
            n_sim_draws: 2_000,
            seed: 42,
            max_iter: 100,
        }
    }
}

impl SofrConfig {
    fn validate(&self) -> SoResult<()> {
        self.family.validate()?;
        if let Some(link) = self.link {
            link.validate()?;
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "SofrConfig::alpha must lie in (0, 1), got {}",
                self.alpha
            )));
        }
        if self.n_sim_draws < 100 {
            return Err(SoError::InvalidInput(format!(
                "SofrConfig::n_sim_draws must be at least 100, got {}",
                self.n_sim_draws
            )));
        }
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SofrConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Fitted functional coefficient effect $\hat{\beta}_\ell(t)$ in [`SofrFit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionalEffectFit {
    /// Evaluation grid $t_0 < \dots < t_{M_\ell - 1}$.
    pub grid: Vec<f64>,
    /// Quadrature weights $w_0, \dots, w_{M_\ell - 1}$.
    pub weights: Vec<f64>,
    /// Training column means $\bar{X}^{(\ell)}(t_m)$ subtracted before integration.
    pub curve_mean: Vec<f64>,
    /// Estimated B-spline basis coefficients $\hat{b}_\ell \in \mathbb{R}^{K_\ell}$.
    pub basis_coefs: Vec<f64>,
    /// Estimated coefficient function $\hat{\beta}_\ell(t_m)$ on `grid`.
    pub beta: Vec<f64>,
    /// Pointwise Bayesian standard errors $\operatorname{SE}_\ell(t_m)$.
    pub std_errors: Vec<f64>,
    /// Pointwise $(1 - \alpha)$ lower confidence band.
    pub pointwise_lower: Vec<f64>,
    /// Pointwise $(1 - \alpha)$ upper confidence band.
    pub pointwise_upper: Vec<f64>,
    /// Simultaneous $(1 - \alpha)$ sup-norm lower confidence band.
    pub simultaneous_lower: Vec<f64>,
    /// Simultaneous $(1 - \alpha)$ sup-norm upper confidence band.
    pub simultaneous_upper: Vec<f64>,
    /// Simultaneous sup-norm critical multiplier $q_{\ell, 1-\alpha}^{\text{sim}}$.
    pub simultaneous_crit: f64,
    /// Effective degrees of freedom for this functional term.
    pub edf: f64,
    /// Selected smoothing parameter $\hat{\lambda}_\ell$.
    pub lambda: f64,
    /// Wood (2013) approximate significance test for this functional effect.
    pub test: SmoothTestRow,
}

/// Fitted Scalar-on-Function Regression model returned by [`ScalarOnFunctionReg::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SofrFit {
    /// Estimated intercept $\hat{\beta}_0$.
    pub intercept: f64,
    /// Estimated scalar covariate coefficients $\hat{\gamma}$.
    pub scalar_coefs: Vec<f64>,
    /// Standard errors for `scalar_coefs`.
    pub scalar_std_errors: Vec<f64>,
    /// Fitted functional coefficient blocks aligned with input `functional_x`.
    pub functional_effects: Vec<FunctionalEffectFit>,
    /// Fitted mean responses $\hat{\mu}_i$.
    pub fitted: Vec<f64>,
    /// Fitted linear predictors $\hat{\eta}_i$.
    pub linear_predictor: Vec<f64>,
    /// Response residuals $y_i - \hat{\mu}_i$.
    pub residuals: Vec<f64>,
    /// Estimated (or unit) dispersion scale $\hat{\phi}$.
    pub scale: f64,
    /// Total effective degrees of freedom.
    pub edf_total: f64,
    /// Response family.
    pub family: GlmFamily,
    /// Link function used.
    pub link: GlmLink,
    /// Smoothing selection method used.
    pub method: GamSmoothingMethod,
    /// Convergence indicator.
    pub converged: bool,
}

impl SofrFit {
    /// Predict linear predictors $\hat{\eta}_{\text{new}} = \hat{\beta}_0 + Z_{\text{new}}\hat{\gamma} + \sum_\ell \int X_{c,\text{new}}^{(\ell)}(t)\hat{\beta}_\ell(t)\,dt$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or non-finite inputs.
    pub fn predict_linear(
        &self,
        scalar_x: Option<MatRef<'_, f64>>,
        functional_x: &[MatRef<'_, f64>],
    ) -> SoResult<Vec<f64>> {
        if functional_x.len() != self.functional_effects.len() {
            return Err(SoError::DimensionMismatch {
                context: "SofrFit::predict_linear functional predictors".to_owned(),
                expected: self.functional_effects.len(),
                actual: functional_x.len(),
            });
        }
        let n = if let Some(first) = functional_x.first() {
            first.nrows()
        } else {
            return Err(SoError::InvalidInput(
                "SofrFit::predict_linear requires at least one functional predictor".to_owned(),
            ));
        };

        let mut eta = vec![self.intercept; n];
        if !self.scalar_coefs.is_empty() {
            let z = scalar_x.ok_or_else(|| {
                SoError::InvalidInput(
                    "SofrFit::predict_linear: scalar_x is required because model was fit with scalar covariates".to_owned(),
                )
            })?;
            if z.nrows() != n || z.ncols() != self.scalar_coefs.len() {
                return Err(SoError::DimensionMismatch {
                    context: "SofrFit::predict_linear scalar_x".to_owned(),
                    expected: self.scalar_coefs.len(),
                    actual: z.ncols(),
                });
            }
            validate_finite_mat("scalar_x", z)?;
            let z_g = mat_vec_mul(z, &self.scalar_coefs)?;
            for i in 0..n {
                eta[i] += z_g[i];
            }
        }

        for (ell, (&x_f, eff)) in functional_x
            .iter()
            .zip(self.functional_effects.iter())
            .enumerate()
        {
            if x_f.nrows() != n {
                return Err(SoError::DimensionMismatch {
                    context: format!("SofrFit::predict_linear functional_x[{ell}] rows"),
                    expected: n,
                    actual: x_f.nrows(),
                });
            }
            let m = eff.grid.len();
            if x_f.ncols() != m {
                return Err(SoError::DimensionMismatch {
                    context: format!("SofrFit::predict_linear functional_x[{ell}] grid cols"),
                    expected: m,
                    actual: x_f.ncols(),
                });
            }
            validate_finite_mat("functional_x", x_f)?;
            for i in 0..n {
                let mut integral = 0.0_f64;
                for t_idx in 0..m {
                    integral += (x_f[(i, t_idx)] - eff.curve_mean[t_idx])
                        * eff.weights[t_idx]
                        * eff.beta[t_idx];
                }
                eta[i] += integral;
            }
        }
        Ok(eta)
    }

    /// Predict on the response mean scale $\hat{\mu}_{\text{new}} = g^{-1}(\hat{\eta}_{\text{new}})$.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::predict_linear`].
    pub fn predict(
        &self,
        scalar_x: Option<MatRef<'_, f64>>,
        functional_x: &[MatRef<'_, f64>],
    ) -> SoResult<Vec<f64>> {
        let eta = self.predict_linear(scalar_x, functional_x)?;
        Ok(eta.into_iter().map(|e| self.link.inv_link(e)).collect())
    }
}

/// Scalar-on-Function Regression (`SoFR`, matching R `refund::pfr` via Wood 2011 REML).
#[derive(Debug, Clone, Copy)]
pub struct ScalarOnFunctionReg;

impl ScalarOnFunctionReg {
    /// Fit Scalar-on-Function Regression across `GlmFamily::{Gaussian, Binomial, Poisson, Gamma}`
    /// reusing `so_reg::gam::reml` directly for Wood (2011) outer REML/ML/GCV smoothness selection.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, empty functional predictors, invalid response
    /// domain for `config.family`, or solver failure.
    pub fn fit(
        y: &[f64],
        scalar_x: Option<MatRef<'_, f64>>,
        functional_x: &[FunctionalPredictor<'_>],
        config: &SofrConfig,
    ) -> SoResult<SofrFit> {
        let n = y.len();
        if n < 3 {
            return Err(SoError::InsufficientObservations {
                context: "ScalarOnFunctionReg::fit".to_owned(),
                required: 3,
                actual: n,
            });
        }
        validate_finite_slice("y", y)?;
        config.validate()?;
        config.family.validate_response(y)?;
        if functional_x.is_empty() {
            return Err(SoError::InvalidInput(
                "ScalarOnFunctionReg::fit requires at least one functional predictor".to_owned(),
            ));
        }

        let p_scalar = match scalar_x {
            Some(z) => {
                if z.nrows() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "ScalarOnFunctionReg::fit scalar_x rows".to_owned(),
                        expected: n,
                        actual: z.nrows(),
                    });
                }
                validate_finite_mat("scalar_x", z)?;
                z.ncols()
            }
            None => 0,
        };

        let link = config.link.unwrap_or_else(|| config.family.default_link());
        let l_count = functional_x.len();
        let mut basis_mats: Vec<Mat<f64>> = Vec::with_capacity(l_count);
        let mut weights_list: Vec<Vec<f64>> = Vec::with_capacity(l_count);
        let mut means_list: Vec<Vec<f64>> = Vec::with_capacity(l_count);
        let mut j_blocks: Vec<Mat<f64>> = Vec::with_capacity(l_count);
        let mut penalty_blocks: Vec<PenaltyBlock> = Vec::with_capacity(l_count);
        let mut smooth_labels: Vec<String> = Vec::with_capacity(l_count);
        let mut smooth_offsets: Vec<usize> = Vec::with_capacity(l_count);
        let mut smooth_widths: Vec<usize> = Vec::with_capacity(l_count);
        let mut smooth_r_factors: Vec<Mat<f64>> = Vec::with_capacity(l_count);

        let mut col_offset = 1 + p_scalar;
        for (ell, fp) in functional_x.iter().enumerate() {
            if fp.curves.nrows() != n {
                return Err(SoError::DimensionMismatch {
                    context: format!("ScalarOnFunctionReg::fit functional_x[{ell}] rows"),
                    expected: n,
                    actual: fp.curves.nrows(),
                });
            }
            validate_grid("ScalarOnFunctionReg::fit", fp.grid, 2)?;
            let m_ell = fp.grid.len();
            if fp.curves.ncols() != m_ell {
                return Err(SoError::DimensionMismatch {
                    context: format!("ScalarOnFunctionReg::fit functional_x[{ell}] grid cols"),
                    expected: m_ell,
                    actual: fp.curves.ncols(),
                });
            }
            validate_finite_mat("functional_x.curves", fp.curves)?;
            if fp.pen_order == 0 || fp.pen_order >= fp.n_basis {
                return Err(SoError::InvalidInput(format!(
                    "ScalarOnFunctionReg::fit functional_x[{ell}] requires 1 <= pen_order < n_basis"
                )));
            }

            let w_ell = quadrature_weights(fp.grid, QuadratureRule::Trapezoidal)?;
            let x_det = copy_mat_deterministic(fp.curves);
            let mut mean_ell = Vec::with_capacity(m_ell);
            let mut xc_w = Mat::zeros(n, m_ell);
            for j in 0..m_ell {
                let col: Vec<f64> = (0..n).map(|i| x_det[(i, j)]).collect();
                let parts = accurate_mean_and_residuals(&col)?;
                mean_ell.push(parts.mean);
                for (i, &r) in parts.residuals.iter().enumerate() {
                    xc_w[(i, j)] = r * w_ell[j];
                }
            }

            // Unconstrained cubic B-spline basis (NO sum-to-zero projection per #291 §4.3).
            let bs = build_uniform_bspline(fp.grid[0], fp.grid[m_ell - 1], fp.n_basis, fp.degree)?;
            let b_ell = bs.eval(fp.grid)?;
            let k_ell = b_ell.ncols();

            // J^(ell) = X_c^(ell) W_ell B_ell (n x K_ell).
            let j_ell = mat_mul(xc_w.as_ref(), b_ell.as_ref())?;

            // Penalty S_ell = Delta_ord^T Delta_ord scaled by ||J||_inf^2 / ||S||_inf.
            let mut s_ell = diff_penalty(k_ell, fp.pen_order)?;
            let j_inf = mat_inf_norm(j_ell.as_ref());
            let s_inf = mat_inf_norm(s_ell.as_ref());
            if j_inf > 0.0 && s_inf > 0.0 {
                let scale_fac = (j_inf * j_inf) / s_inf;
                for c in 0..k_ell {
                    for r in 0..k_ell {
                        s_ell[(r, c)] *= scale_fac;
                    }
                }
            }

            let jtj = gram_xtx(j_ell.as_ref())?;
            // Guard against functional covariates orthogonal to the penalty nullspace (e.g., all
            // curves integrating identically to 0 => constant shift unidentifiable): anchor only
            // when J^T J + S_ell is numerically singular.
            let mut jtj_plus_s = Mat::from_fn(k_ell, k_ell, |r, c| jtj[(r, c)] + s_ell[(r, c)]);
            symmetrize(&mut jtj_plus_s)?;
            let comb_eigs = SymEigSolver::eigenvalues_only_with_par(jtj_plus_s.as_ref(), Par::Seq)?;
            let ev_max = comb_eigs.last().copied().unwrap_or(0.0);
            let ev_min = comb_eigs.first().copied().unwrap_or(0.0);
            if ev_max > 0.0 && ev_min <= 1e-10 * ev_max {
                let ridge = 1e-8 * ev_max;
                for r in 0..k_ell {
                    s_ell[(r, r)] += ridge;
                }
            }
            let r_s = r_factor_from_gram(jtj.as_ref())?;

            penalty_blocks.push(PenaltyBlock::new(
                col_offset,
                k_ell,
                vec![ell],
                vec![s_ell],
            )?);
            smooth_labels.push(format!("func({ell})"));
            smooth_offsets.push(col_offset);
            smooth_widths.push(k_ell);
            smooth_r_factors.push(r_s);

            col_offset += k_ell;
            basis_mats.push(b_ell);
            weights_list.push(w_ell);
            means_list.push(mean_ell);
            j_blocks.push(j_ell);
        }

        let p_tot = col_offset;
        // Assemble full design X_tilde = [1_n, Z, J^(1), ..., J^(L)].
        let mut design = Mat::zeros(n, p_tot);
        for i in 0..n {
            design[(i, 0)] = 1.0;
        }
        if let Some(z) = scalar_x {
            let z_det = copy_mat_deterministic(z);
            for j in 0..p_scalar {
                for i in 0..n {
                    design[(i, 1 + j)] = z_det[(i, j)];
                }
            }
        }
        for (ell, j_ell) in j_blocks.iter().enumerate() {
            let off = smooth_offsets[ell];
            let w = smooth_widths[ell];
            for c in 0..w {
                for i in 0..n {
                    design[(i, off + c)] = j_ell[(i, c)];
                }
            }
        }

        let (u_plus, m0) = assemble_u_plus(p_tot, &penalty_blocks);
        let w0 = vec![1.0_f64; n];
        let offset = vec![0.0_f64; n];

        let (rho_opt, beta_hat, eta, mu, xtwx, h_inv, converged) =
            if config.family == GlmFamily::Gaussian && link == GlmLink::Identity {
                // Exact Gaussian sufficient stats via triangular QR (matching GamModel).
                let mut aug = Mat::zeros(n, p_tot + 1);
                for j in 0..p_tot {
                    for i in 0..n {
                        aug[(i, j)] = design[(i, j)];
                    }
                }
                for i in 0..n {
                    aug[(i, p_tot)] = y[i];
                }
                let mut r_aug = Mat::zeros(p_tot + 1, p_tot + 1);
                let ws_bytes =
                    triangular_qr_panel_workspace_bytes(n, p_tot + 1).map_err(map_error)?;
                let mut ws = Workspace::with_capacity_bytes(ws_bytes).map_err(map_error)?;
                update_triangular_qr_panel_in_place(r_aug.as_mut(), aug.as_ref(), &mut ws)
                    .map_err(map_error)?;
                let r_mat = r_aug
                    .as_ref()
                    .submatrix(0, 0, p_tot, p_tot)
                    .map_err(map_error)?
                    .to_owned_mat();
                let f_vec: Vec<f64> = (0..p_tot).map(|i| r_aug[(i, p_tot)]).collect();
                let rho_perp = r_aug[(p_tot, p_tot)];
                let mut xtx = mat_mul(r_mat.as_ref().transpose(), r_mat.as_ref())?;
                symmetrize(&mut xtx)?;
                let xty = mat_vec_mul(r_mat.as_ref().transpose(), &f_vec)?;
                let stats = GaussianSufficientStats {
                    n,
                    p: p_tot,
                    xtx: xtx.clone(),
                    xty,
                    f_vec,
                    r_mat,
                    rho_perp_sq: rho_perp * rho_perp,
                    sum_log_w0: 0.0,
                };
                let (rho_best, ev) = optimize_gaussian_smoothing(
                    &stats,
                    &penalty_blocks,
                    u_plus.as_ref(),
                    m0,
                    l_count,
                    config.method,
                    None,
                )?;
                let eta_hat = mat_vec_mul(design.as_ref(), &ev.beta)?;
                let mu_hat = eta_hat.clone();
                (rho_best, ev.beta, eta_hat, mu_hat, xtx, ev.h_inv, true)
            } else {
                let (rho_best, pirls) = match config.method {
                    GamSmoothingMethod::Fixed => {
                        let rho = vec![0.0_f64; l_count];
                        let lams = vec![1.0_f64; l_count];
                        let pr = solve_pirls_general(
                            design.as_ref(),
                            y,
                            &w0,
                            &offset,
                            &penalty_blocks,
                            &lams,
                            config.family,
                            link,
                            None,
                            config.max_iter,
                            1e-10,
                        )?;
                        (rho, pr)
                    }
                    _ => {
                        let is_reml = config.method != GamSmoothingMethod::Ml;
                        let (rho_b, _, pr, _) = optimize_nongauss_reml_ml(
                            design.as_ref(),
                            y,
                            &w0,
                            &offset,
                            &penalty_blocks,
                            u_plus.as_ref(),
                            m0,
                            l_count,
                            config.family,
                            link,
                            is_reml,
                            config.max_iter,
                        )?;
                        let pr_final = if pr.converged {
                            pr
                        } else {
                            let lams: Vec<f64> = rho_b.iter().map(|&r| r.exp()).collect();
                            solve_pirls_general(
                                design.as_ref(),
                                y,
                                &w0,
                                &offset,
                                &penalty_blocks,
                                &lams,
                                config.family,
                                link,
                                None,
                                config.max_iter,
                                1e-8,
                            )?
                        };
                        (rho_b, pr_final)
                    }
                };
                let h_inv_mat = match EquilibratedCholesky::factor_with_policy(
                    pirls.h_mat.as_ref(),
                    CholeskyJitterPolicy::Strict,
                ) {
                    Ok(chol) => chol.inverse()?,
                    Err(_) => {
                        let eig = SymEigSolver::factor_with_par(pirls.h_mat.as_ref(), Par::Seq)?;
                        eig.psd_pinv_with_rank(1e-12)?.0
                    }
                };
                (
                    rho_best,
                    pirls.beta,
                    pirls.eta,
                    pirls.mu,
                    pirls.xtwx,
                    h_inv_mat,
                    pirls.converged,
                )
            };

        let post = compute_post_fit_stats(
            n,
            y,
            &mu,
            &w0,
            &beta_hat,
            xtwx.as_ref(),
            h_inv.as_ref(),
            config.family,
            &smooth_labels,
            &smooth_offsets,
            &smooth_widths,
            &smooth_r_factors,
        )?;

        let intercept = beta_hat[0];
        let scalar_coefs = beta_hat[1..(1 + p_scalar)].to_vec();
        let scalar_std_errors: Vec<f64> = (0..p_scalar)
            .map(|j| post.vcov_beta[(1 + j, 1 + j)].max(0.0).sqrt())
            .collect();

        let mut functional_effects = Vec::with_capacity(l_count);
        for ell in 0..l_count {
            let off = smooth_offsets[ell];
            let w = smooth_widths[ell];
            let b_ell = &beta_hat[off..(off + w)];
            let v_ell = post
                .vcov_beta
                .as_ref()
                .submatrix(off, off, w, w)
                .map_err(map_error)?;
            let (beta_fn, se_fn, pw_lo, pw_hi, sim_lo, sim_hi, sim_crit) =
                compute_functional_bands(
                    basis_mats[ell].as_ref(),
                    b_ell,
                    v_ell,
                    config.alpha,
                    config.n_sim_draws,
                    config.seed.wrapping_add(ell as u64),
                )?;
            functional_effects.push(FunctionalEffectFit {
                grid: functional_x[ell].grid.to_vec(),
                weights: weights_list[ell].clone(),
                curve_mean: means_list[ell].clone(),
                basis_coefs: b_ell.to_vec(),
                beta: beta_fn,
                std_errors: se_fn,
                pointwise_lower: pw_lo,
                pointwise_upper: pw_hi,
                simultaneous_lower: sim_lo,
                simultaneous_upper: sim_hi,
                simultaneous_crit: sim_crit,
                edf: post.edf_per_smooth[ell],
                lambda: rho_opt[ell].exp(),
                test: post.smooth_tests[ell].clone(),
            });
        }

        let residuals: Vec<f64> = y.iter().zip(mu.iter()).map(|(&yi, &mi)| yi - mi).collect();

        Ok(SofrFit {
            intercept,
            scalar_coefs,
            scalar_std_errors,
            functional_effects,
            fitted: mu,
            linear_predictor: eta,
            residuals,
            scale: post.scale,
            edf_total: post.edf_total,
            family: config.family,
            link,
            method: config.method,
            converged,
        })
    }
}

// ============================================================================
// 4.4 FunctionOnScalarReg (`FoSR`, Reiss et al. 2010 Penalized GLS Parity)
// ============================================================================

/// Configuration for [`FunctionOnScalarReg::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FosrConfig {
    /// Number of cubic B-spline basis functions $K$ for $\beta_j(t)$ (default `15`).
    pub n_basis: usize,
    /// B-spline polynomial degree (default `3`).
    pub degree: usize,
    /// Difference penalty order (default `2`).
    pub pen_order: usize,
    /// Cumulative variance threshold for Stage-2 residual FPCA whitening (default `0.99`).
    pub fpca_variance_explained: f64,
    /// Significance level $\alpha \in (0, 1)$ for pointwise & simultaneous bands (default `0.05`).
    pub alpha: f64,
    /// Posterior simulation draws for simultaneous sup-norm bands (default `2_000`).
    pub n_sim_draws: usize,
    /// Deterministic PRNG seed for simultaneous band simulation (default `42`).
    pub seed: u64,
}

impl Default for FosrConfig {
    fn default() -> Self {
        Self {
            n_basis: 15,
            degree: 3,
            pen_order: 2,
            fpca_variance_explained: 0.99,
            alpha: 0.05,
            n_sim_draws: 2_000,
            seed: 42,
        }
    }
}

impl FosrConfig {
    fn validate(&self) -> SoResult<()> {
        if self.degree == 0 || self.n_basis < self.degree + 1 {
            return Err(SoError::InvalidInput(format!(
                "FosrConfig requires degree >= 1 and n_basis >= degree + 1, got degree={}, n_basis={}",
                self.degree, self.n_basis
            )));
        }
        if self.pen_order == 0 || self.pen_order >= self.n_basis {
            return Err(SoError::InvalidInput(format!(
                "FosrConfig requires 1 <= pen_order < n_basis, got pen_order={}, n_basis={}",
                self.pen_order, self.n_basis
            )));
        }
        if !self.fpca_variance_explained.is_finite()
            || self.fpca_variance_explained <= 0.0
            || self.fpca_variance_explained > 1.0
        {
            return Err(SoError::InvalidInput(format!(
                "FosrConfig::fpca_variance_explained must lie in (0, 1], got {}",
                self.fpca_variance_explained
            )));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "FosrConfig::alpha must lie in (0, 1), got {}",
                self.alpha
            )));
        }
        if self.n_sim_draws < 100 {
            return Err(SoError::InvalidInput(format!(
                "FosrConfig::n_sim_draws must be at least 100, got {}",
                self.n_sim_draws
            )));
        }
        Ok(())
    }
}

/// Fitted functional coefficient $\hat{\beta}_j(t)$ for predictor $j$ in [`FosrFit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FosrPredictorFit {
    /// Zero-based scalar predictor column index in `x`.
    pub predictor: usize,
    /// Estimated B-spline basis coefficients $\hat{\theta}_j \in \mathbb{R}^K$.
    pub basis_coefs: Vec<f64>,
    /// Estimated coefficient curve $\hat{\beta}_j(t_m) = (B \hat{\theta}_j)_m$.
    pub beta: Vec<f64>,
    /// Pointwise GLS standard errors $\operatorname{SE}_j(t_m)$.
    pub std_errors: Vec<f64>,
    /// Pointwise $(1 - \alpha)$ lower confidence band.
    pub pointwise_lower: Vec<f64>,
    /// Pointwise $(1 - \alpha)$ upper confidence band.
    pub pointwise_upper: Vec<f64>,
    /// Simultaneous $(1 - \alpha)$ sup-norm lower confidence band.
    pub simultaneous_lower: Vec<f64>,
    /// Simultaneous $(1 - \alpha)$ sup-norm upper confidence band.
    pub simultaneous_upper: Vec<f64>,
    /// Simultaneous sup-norm critical multiplier $q_{j, 1-\alpha}^{\text{sim}}$.
    pub simultaneous_crit: f64,
    /// Selected per-predictor smoothing parameter $\hat{\lambda}_j$.
    pub lambda: f64,
}

/// Fitted Function-on-Scalar Regression model returned by [`FunctionOnScalarReg::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FosrFit {
    /// Evaluation grid $t_0 < \dots < t_{M-1}$.
    pub grid: Vec<f64>,
    /// Per-predictor functional coefficient fits $\hat{\beta}_0(t), \dots, \hat{\beta}_{p-1}(t)$.
    pub predictors: Vec<FosrPredictorFit>,
    /// Spline coefficient matrix $\hat{\Theta} \in \mathbb{R}^{p \times K}$.
    #[serde(with = "serde_mat")]
    pub theta: Mat<f64>,
    /// Functional coefficient matrix $\hat{\mathcal{B}} = \hat{\Theta} B^\top \in \mathbb{R}^{p \times M}$.
    #[serde(with = "serde_mat")]
    pub beta_matrix: Mat<f64>,
    /// Fitted curves $\hat{Y} = X \hat{\Theta} B^\top \in \mathbb{R}^{n \times M}$.
    #[serde(with = "serde_mat")]
    pub fitted: Mat<f64>,
    /// Residual curves $E = Y - \hat{Y} \in \mathbb{R}^{n \times M}$.
    #[serde(with = "serde_mat")]
    pub residuals: Mat<f64>,
    /// Whitened GLS dispersion scale $\hat{\phi}_{\text{GLS}}$.
    pub dispersion: f64,
    /// Stage-2 residual covariance nugget $\hat{\sigma}_\varepsilon^2$.
    pub residual_nugget: f64,
    /// Total effective degrees of freedom $\operatorname{edf}(\hat{\lambda})$.
    pub edf_total: f64,
}

impl FosrFit {
    /// Predict functional responses $\hat{Y}_{\text{new}} = X_{\text{new}} \hat{\mathcal{B}} \in \mathbb{R}^{n_{\text{new}} \times M}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let p = self.beta_matrix.nrows();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "FosrFit::predict x_new columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        mat_mul(x_new, self.beta_matrix.as_ref())
    }
}

/// Exact $O(M K_\varepsilon)$ Woodbury residual precision operator
/// $\hat{\Sigma}_\varepsilon^{-1} = \hat{\sigma}_\varepsilon^{-2} I_M - V_\varepsilon \operatorname{diag}(d_r) V_\varepsilon^\top$.
struct WoodburyPrecision {
    inv_sigma2: f64,
    v_eps: Mat<f64>,
    d_weights: Vec<f64>,
}

impl WoodburyPrecision {
    fn apply_mat(&self, a: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let m = a.nrows();
        let c = a.ncols();
        let k_e = self.d_weights.len();
        if k_e == 0 {
            return Ok(Mat::from_fn(m, c, |i, j| self.inv_sigma2 * a[(i, j)]));
        }
        // V^T A (k_e x c)
        let vta = mat_mul(self.v_eps.as_ref().transpose(), a)?;
        let scaled = Mat::from_fn(k_e, c, |r, j| self.d_weights[r] * vta[(r, j)]);
        let corr = mat_mul(self.v_eps.as_ref(), scaled.as_ref())?;
        Ok(Mat::from_fn(m, c, |i, j| {
            self.inv_sigma2 * a[(i, j)] - corr[(i, j)]
        }))
    }

    /// Compute whitened residual sum of squares $\sum_{i=0}^{n-1} e_i^\top \hat{\Sigma}_\varepsilon^{-1} e_i$
    /// for $E \in \mathbb{R}^{n \times M}$.
    fn wrss(&self, e: MatRef<'_, f64>) -> SoResult<f64> {
        let n = e.nrows();
        let m = e.ncols();
        let k_e = self.d_weights.len();
        let mut frob_sq = NeumaierSum::new();
        for j in 0..m {
            for i in 0..n {
                let v = e[(i, j)];
                frob_sq.add(v * v);
            }
        }
        if k_e == 0 {
            return Ok(self.inv_sigma2 * frob_sq.sum());
        }
        // E * V_eps (n x k_e)
        let ev = mat_mul(e, self.v_eps.as_ref())?;
        let mut corr = NeumaierSum::new();
        for r in 0..k_e {
            let dr = self.d_weights[r];
            for i in 0..n {
                let v = ev[(i, r)];
                corr.add(dr * v * v);
            }
        }
        Ok((self.inv_sigma2 * frob_sq.sum() - corr.sum()).max(0.0))
    }
}

/// Simultaneously diagonalize symmetric positive-definite `g` and PSD penalty `p_pen` so that
/// $T^\top G T = I_K$ and $T^\top P T = \operatorname{diag}(\gamma_0, \dots, \gamma_{K-1})$
/// ($\gamma_a \ge 0$). Decouples $(X^\top X) \otimes G + \operatorname{diag}(\lambda) \otimes P$
/// into $K$ exact independent $p \times p$ systems $X^\top X + \gamma_a \operatorname{diag}(\lambda)$.
fn simultaneous_diag_spd_pen(
    g: MatRef<'_, f64>,
    p_pen: MatRef<'_, f64>,
) -> SoResult<(Mat<f64>, Vec<f64>)> {
    let k = g.nrows();
    let tr_g: f64 = (0..k).map(|i| g[(i, i)]).sum::<f64>().max(1e-30);
    let mut g_reg = g.to_owned_mat();
    let ridge = 1e-12 * tr_g / (k as f64);
    for i in 0..k {
        g_reg[(i, i)] += ridge;
    }
    symmetrize(&mut g_reg)?;

    let l_inv = if let Ok(chol) = CholeskySolver::factor_with_par(g_reg.as_ref(), Par::Seq) {
        let eye = Mat::from_fn(k, k, |i, j| if i == j { 1.0 } else { 0.0 });
        chol.solve_lower_mat(eye.as_ref())?
    } else {
        let eig = SymEigSolver::factor_with_par(g_reg.as_ref(), Par::Seq)?;
        let vals = eig.eigenvalues();
        let vecs = eig.eigenvectors();
        let floor = (1e-12 * vals.last().copied().unwrap_or(1.0).max(1e-30)).max(1e-30);
        Mat::from_fn(k, k, |i, j| vecs[(j, i)] / vals[i].max(floor).sqrt())
    };

    // M_P = L^{-1} P L^{-T} = U_P diag(gamma) U_P^T
    let tmp = mat_mul(l_inv.as_ref(), p_pen)?;
    let mut m_p = mat_mul_t(tmp.as_ref(), l_inv.as_ref())?;
    symmetrize(&mut m_p)?;
    let eig_p = SymEigSolver::factor_with_par(m_p.as_ref(), Par::Seq)?;
    let gamma: Vec<f64> = eig_p.eigenvalues().iter().map(|&v| v.max(0.0)).collect();
    let t_mat = mat_mul(l_inv.as_ref().transpose(), eig_p.eigenvectors())?;
    Ok((t_mat, gamma))
}

/// Function-on-Scalar Regression (`FoSR`, Reiss et al. 2010 / R `refund::fosr` Penalized GLS).
#[derive(Debug, Clone, Copy)]
pub struct FunctionOnScalarReg;

impl FunctionOnScalarReg {
    /// Fit three-stage penalized GLS Function-on-Scalar Regression $Y = X \Theta B^\top + E$.
    ///
    /// Exploits exact Kronecker simultaneous diagonalization ($T^\top G_B T = I_K$,
    /// $T^\top P T = \Gamma$) to decouple every GCV evaluation from $O(p^3 K^3 + n M K_\varepsilon)$
    /// to $O(K p^3)$ with zero dense $(pK) \times (pK)$ Kronecker assembly.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, non-increasing grid, non-finite inputs, or
    /// singular design/penalty factorization.
    pub fn fit(
        y_curves: MatRef<'_, f64>,
        x: MatRef<'_, f64>,
        grid: &[f64],
        config: &FosrConfig,
    ) -> SoResult<FosrFit> {
        let n = y_curves.nrows();
        let m = y_curves.ncols();
        let p = x.ncols();
        if n < 2 || p == 0 {
            return Err(SoError::InsufficientObservations {
                context: "FunctionOnScalarReg::fit".to_owned(),
                required: 2,
                actual: n,
            });
        }
        if x.nrows() != n {
            return Err(SoError::DimensionMismatch {
                context: "FunctionOnScalarReg::fit x rows vs y_curves rows".to_owned(),
                expected: n,
                actual: x.nrows(),
            });
        }
        validate_grid("FunctionOnScalarReg::fit", grid, 2)?;
        if grid.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "FunctionOnScalarReg::fit y_curves cols vs grid".to_owned(),
                expected: grid.len(),
                actual: m,
            });
        }
        validate_finite_mat("y_curves", y_curves)?;
        validate_finite_mat("x", x)?;
        config.validate()?;

        let y_det = copy_mat_deterministic(y_curves);
        let x_det = copy_mat_deterministic(x);

        let bs = build_uniform_bspline(grid[0], grid[m - 1], config.n_basis, config.degree)?;
        let b_mat = bs.eval(grid)?;
        let k = b_mat.ncols();
        let p_pen = diff_penalty(k, config.pen_order)?;

        let mut xtx = gram_xtx(x_det.as_ref())?;
        symmetrize(&mut xtx)?;
        let mut btb = gram_xtx(b_mat.as_ref())?;
        symmetrize(&mut btb)?;

        // Precompute Y^T X (M x p) and ||Y||_F^2 once.
        let ytx = mat_mul(y_det.as_ref().transpose(), x_det.as_ref())?;
        let mut y_frob_sq_sum = NeumaierSum::new();
        for j in 0..m {
            for i in 0..n {
                let v = y_det[(i, j)];
                y_frob_sq_sum.add(v * v);
            }
        }
        let y_frob_sq = y_frob_sq_sum.sum();
        let nm_f = (n * m) as f64;

        // Eigendecompose X^T X = Q_X diag(d_X) Q_X^T once (O(p^3)).
        let eig_x = SymEigSolver::factor_with_par(xtx.as_ref(), Par::Seq)?;
        let d_x: Vec<f64> = eig_x.eigenvalues().iter().map(|&v| v.max(0.0)).collect();
        let q_x = eig_x.eigenvectors();
        let tr_xtx: f64 = (0..p).map(|j| xtx[(j, j)]).sum::<f64>().max(1e-30);
        let tr_p_1d: f64 = (0..k).map(|i| p_pen[(i, i)]).sum::<f64>().max(1e-30);

        // Stage 1: Exact O(p K) spectral GCV for penalized OLS via (Q_X \otimes T_ols).
        let (t_ols, gamma_ols) = simultaneous_diag_spd_pen(btb.as_ref(), p_pen.as_ref())?;
        let rhs_ols_mat = mat_mul(b_mat.as_ref().transpose(), ytx.as_ref())?;
        let t_rhs_ols = mat_mul(t_ols.as_ref().transpose(), rhs_ols_mat.as_ref())?;
        let c_ols = mat_mul(t_rhs_ols.as_ref(), q_x)?; // K x p

        let tr_btb: f64 = (0..k).map(|i| btb[(i, i)]).sum::<f64>().max(1e-30);
        let scale_ols = (tr_xtx * tr_btb) / ((p as f64) * tr_p_1d);
        let dx_jitter = 1e-10 * tr_xtx / (p as f64);

        let mut best_gcv1 = f64::INFINITY;
        let mut best_lam1 = scale_ols;
        for step in 0..21 {
            let log10_f = -6.0 + 12.0 * (step as f64) / 20.0;
            let lam = scale_ols * 10.0_f64.powf(log10_f);
            let mut edf = 0.0_f64;
            let mut rss_reduction = 0.0_f64;
            for j in 0..p {
                let dj = d_x[j];
                let dj_reg = dj + dx_jitter;
                for a in 0..k {
                    let denom_ja = dj_reg + lam * gamma_ols[a];
                    edf += dj / denom_ja;
                    let c_aj = c_ols[(a, j)];
                    let phi = c_aj / denom_ja;
                    rss_reduction += 2.0 * c_aj * phi - dj * phi * phi;
                }
            }
            let rss = (y_frob_sq - rss_reduction).max(0.0);
            let denom = (1.0 - edf / nm_f).max(1e-6);
            let gcv = (rss / nm_f) / (denom * denom);
            if gcv.is_finite() && gcv < best_gcv1 {
                best_gcv1 = gcv;
                best_lam1 = lam;
            }
        }

        // Recover Stage-1 Theta_1 = (T_ols * Phi_1 * Q_X^T)^T in O(p K^2).
        let phi1 = Mat::from_fn(k, p, |a, j| {
            c_ols[(a, j)] / (d_x[j] + dx_jitter + best_lam1 * gamma_ols[a])
        });
        let psi1 = mat_mul_t(phi1.as_ref(), q_x)?; // K x p
        let theta1_t = mat_mul(t_ols.as_ref(), psi1.as_ref())?; // K x p
        let best_theta1 = theta1_t.as_ref().transpose().to_owned_mat(); // p x K

        // Stage 2: FPCA Residual Covariance Whitening (exact Woodbury precision).
        let x_th1 = mat_mul(x_det.as_ref(), best_theta1.as_ref())?;
        let yhat1 = mat_mul_t(x_th1.as_ref(), b_mat.as_ref())?;
        let e1 = Mat::from_fn(n, m, |i, j| y_det[(i, j)] - yhat1[(i, j)]);
        let mut s_eps = gram_xtx(e1.as_ref())?;
        let inv_df = 1.0 / (n.saturating_sub(p).max(1) as f64);
        for j in 0..m {
            for i in 0..m {
                s_eps[(i, j)] *= inv_df;
            }
        }
        symmetrize(&mut s_eps)?;

        let tr_s: f64 = (0..m).map(|i| s_eps[(i, i)]).sum::<f64>().max(0.0);
        let (woodbury, sigma2_eps) = if tr_s <= 1e-18 {
            (
                WoodburyPrecision {
                    inv_sigma2: 1.0,
                    v_eps: Mat::zeros(m, 0),
                    d_weights: Vec::new(),
                },
                1e-12,
            )
        } else {
            let eig = SymEigSolver::factor(s_eps.as_ref())?;
            let vals = eig.eigenvalues();
            let vecs = eig.eigenvectors();
            let mut desc_vals = Vec::with_capacity(m);
            let mut desc_idx = Vec::with_capacity(m);
            for c in 0..m {
                let src = m - 1 - c;
                if vals[src] > 0.0 {
                    desc_vals.push(vals[src]);
                    desc_idx.push(src);
                }
            }
            let pos_sum: f64 = desc_vals.iter().sum::<f64>().max(1e-30);
            let mut k_eps = desc_vals.len().min(m.saturating_sub(1));
            let mut cum = 0.0_f64;
            for (idx, &ev) in desc_vals.iter().enumerate() {
                cum += ev / pos_sum;
                if cum >= config.fpca_variance_explained {
                    k_eps = (idx + 1).min(m.saturating_sub(1));
                    break;
                }
            }
            let top_sum: f64 = desc_vals.iter().take(k_eps).sum();
            let rem = (tr_s - top_sum).max(0.0);
            let sigma2 = (rem / (m.saturating_sub(k_eps).max(1) as f64))
                .max(1e-4 * tr_s / (m as f64))
                .max(1e-12);

            let v_eps = Mat::from_fn(m, k_eps, |i, r| vecs[(i, desc_idx[r])]);
            let d_weights: Vec<f64> = (0..k_eps)
                .map(|r| {
                    let lam_r = (desc_vals[r] - sigma2).max(0.0);
                    lam_r / (sigma2 * (sigma2 + lam_r))
                })
                .collect();
            (
                WoodburyPrecision {
                    inv_sigma2: 1.0 / sigma2,
                    v_eps,
                    d_weights,
                },
                sigma2,
            )
        };

        // Stage 3: Exact O(K p^3) mode-decoupled Penalized GLS via (I_p \otimes T_gls).
        let sig_inv_b = woodbury.apply_mat(b_mat.as_ref())?;
        let mut g_b = mat_mul(b_mat.as_ref().transpose(), sig_inv_b.as_ref())?;
        symmetrize(&mut g_b)?;
        let sig_inv_ytx = woodbury.apply_mat(ytx.as_ref())?;
        let r_by = mat_mul(b_mat.as_ref().transpose(), sig_inv_ytx.as_ref())?; // K x p

        // Precompute WRSS_0 = tr(Y Sigma_eps^{-1} Y^T) ONCE (eliminates all O(n M) inner loops!).
        let wrss_0 = woodbury.wrss(y_det.as_ref())?;

        // Simultaneous diagonalization: T_gls^T G_B T_gls = I_K, T_gls^T P T_gls = diag(gamma_gls).
        let (t_gls, gamma_gls) = simultaneous_diag_spd_pen(g_b.as_ref(), p_pen.as_ref())?;
        let c_mat = mat_mul(t_gls.as_ref().transpose(), r_by.as_ref())?; // K x p
        let c_rows: Vec<Vec<f64>> = (0..k)
            .map(|a| (0..p).map(|j| c_mat[(a, j)]).collect())
            .collect();
        let c_iso = mat_mul(c_mat.as_ref(), q_x)?; // K x p for O(p K) isotropic scan!

        let tr_gb: f64 = (0..k).map(|i| g_b[(i, i)]).sum::<f64>().max(1e-30);
        let scale_gls = (tr_xtx * tr_gb) / ((p as f64) * tr_p_1d);
        let log_scale = scale_gls.ln();

        // Fast O(p K) exact isotropic scan in log-space.
        let mut best_rho = vec![log_scale; p];
        let mut best_gcv = f64::INFINITY;
        for step in 0..17 {
            let rv = log_scale - 10.0 + 20.0 * (step as f64) / 16.0;
            let lam = rv.exp();
            let mut edf = 0.0_f64;
            let mut red = 0.0_f64;
            for j in 0..p {
                let dj = d_x[j];
                let dj_reg = dj + dx_jitter;
                for a in 0..k {
                    let denom_ja = dj_reg + lam * gamma_gls[a];
                    edf += dj / denom_ja;
                    let c_aj = c_iso[(a, j)];
                    let phi = c_aj / denom_ja;
                    red += 2.0 * c_aj * phi - dj * phi * phi;
                }
            }
            let wrss = (wrss_0 - red).max(0.0);
            let denom = (1.0 - edf / nm_f).max(1e-6);
            let gcv = (wrss / nm_f) / (denom * denom);
            if gcv.is_finite() && gcv < best_gcv {
                best_gcv = gcv;
                best_rho.fill(rv);
            }
        }

        // Exact O(K p^3) per-predictor mode-decoupled GCV evaluator:
        // H_a(lambda) = X^T X + dx_jitter I_p + gamma_a diag(lambda) (K independent p x p blocks).
        let xtx_reg = Mat::from_fn(p, p, |i, j| {
            if i == j {
                xtx[(i, j)] + dx_jitter
            } else {
                xtx[(i, j)]
            }
        });
        let eval_gcv_fast = |lambdas: &[f64]| -> SoResult<f64> {
            let mut h_a = xtx_reg.clone();
            let mut edf = 0.0_f64;
            let mut red = 0.0_f64;
            for (&ga, c_row) in gamma_gls.iter().zip(c_rows.iter()) {
                for (j, &lam) in lambdas.iter().enumerate().take(p) {
                    h_a[(j, j)] = xtx_reg[(j, j)] + ga * lam;
                }
                let chol = CholeskySolver::factor_with_par(h_a.as_ref(), Par::Seq)?;
                let psi_a = chol.solve(col_ref_from_slice(c_row))?.into_vec();
                let h_inv = chol.inverse()?;
                for i in 0..p {
                    for j in 0..p {
                        edf += h_inv[(i, j)] * xtx[(j, i)];
                    }
                }
                let mut quad = 0.0_f64;
                for (i, &pi) in psi_a.iter().enumerate() {
                    let mut row_dot = 0.0_f64;
                    for (j, &pj) in psi_a.iter().enumerate() {
                        row_dot += xtx[(i, j)] * pj;
                    }
                    quad += pi * row_dot;
                }
                red += 2.0 * plain_dot(c_row, &psi_a) - quad;
            }
            let wrss = (wrss_0 - red).max(0.0);
            let denom = (1.0 - edf / nm_f).max(1e-6);
            Ok((wrss / nm_f) / (denom * denom))
        };

        // Per-predictor coordinate refinement via 1D Brent minimization (2 sweeps).
        let rho_lo = log_scale - 14.0;
        let rho_hi = log_scale + 16.0;
        for _sweep in 0..2 {
            let mut improved = false;
            for j in 0..p {
                let mut trial = best_rho.clone();
                let res = brent_min(
                    |rj| {
                        trial[j] = rj;
                        let lams: Vec<f64> = trial.iter().map(|&r| r.exp()).collect();
                        match eval_gcv_fast(&lams) {
                            Ok(gcv) if gcv.is_finite() => gcv,
                            _ => f64::INFINITY,
                        }
                    },
                    rho_lo,
                    rho_hi,
                    1e-2,
                    25,
                );
                if let Ok((r_opt, gcv_opt)) = res
                    && gcv_opt < best_gcv
                {
                    best_gcv = gcv_opt;
                    best_rho[j] = r_opt;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }

        // Final exact solve across the K decoupled p x p blocks: extract Psi, edf, WRSS,
        // and diagonal blocks (H_a^{-1})_{jj} for exact per-predictor covariance V_{theta_j}.
        let final_lams: Vec<f64> = best_rho.iter().map(|&r| r.exp()).collect();
        let mut h_a = xtx_reg;
        let mut psi_mat = Mat::zeros(k, p);
        let mut h_inv_diag = Mat::zeros(k, p);
        let mut edf_total = 0.0_f64;
        for a in 0..k {
            let ga = gamma_gls[a];
            for (j, &lam) in final_lams.iter().enumerate().take(p) {
                h_a[(j, j)] = xtx[(j, j)] + dx_jitter + ga * lam;
            }
            let chol = CholeskySolver::factor_with_par(h_a.as_ref(), Par::Seq)?;
            let psi_a = chol.solve(col_ref_from_slice(&c_rows[a]))?.into_vec();
            let h_inv = chol.inverse()?;
            for i in 0..p {
                psi_mat[(a, i)] = psi_a[i];
                h_inv_diag[(a, i)] = h_inv[(i, i)].max(0.0);
                for j in 0..p {
                    edf_total += h_inv[(i, j)] * xtx[(j, i)];
                }
            }
        }

        let theta_t = mat_mul(t_gls.as_ref(), psi_mat.as_ref())?; // K x p
        let theta = theta_t.as_ref().transpose().to_owned_mat(); // p x K
        let beta_matrix = mat_mul_t(theta.as_ref(), b_mat.as_ref())?;
        let fitted = mat_mul(x_det.as_ref(), beta_matrix.as_ref())?;
        let residuals = Mat::from_fn(n, m, |i, j| y_det[(i, j)] - fitted[(i, j)]);
        let wrss = woodbury.wrss(residuals.as_ref())?;
        let dispersion = (wrss / (nm_f - edf_total).max(1.0)).max(1e-30);

        let mut predictors = Vec::with_capacity(p);
        for j in 0..p {
            let th_j: Vec<f64> = (0..k).map(|a| theta[(j, a)]).collect();
            // Exact V_{theta_j} = dispersion * T_gls * diag((H_a^{-1})_{jj}) * T_gls^T.
            let t_scaled = Mat::from_fn(k, k, |r, a| {
                t_gls[(r, a)] * (dispersion * h_inv_diag[(a, j)])
            });
            let mut v_j = mat_mul_t(t_scaled.as_ref(), t_gls.as_ref())?;
            symmetrize(&mut v_j)?;
            let (beta_fn, se_fn, pw_lo, pw_hi, sim_lo, sim_hi, sim_crit) =
                compute_functional_bands(
                    b_mat.as_ref(),
                    &th_j,
                    v_j.as_ref(),
                    config.alpha,
                    config.n_sim_draws,
                    config.seed.wrapping_add(j as u64),
                )?;
            predictors.push(FosrPredictorFit {
                predictor: j,
                basis_coefs: th_j,
                beta: beta_fn,
                std_errors: se_fn,
                pointwise_lower: pw_lo,
                pointwise_upper: pw_hi,
                simultaneous_lower: sim_lo,
                simultaneous_upper: sim_hi,
                simultaneous_crit: sim_crit,
                lambda: final_lams[j],
            });
        }

        Ok(FosrFit {
            grid: grid.to_vec(),
            predictors,
            theta,
            beta_matrix,
            fitted,
            residuals,
            dispersion,
            residual_nugget: sigma2_eps,
            edf_total,
        })
    }
}

// ============================================================================
// 4.5 Exact O(M n log n) Functional Depth & Monotone Curve Registration
// ============================================================================

/// Compute normalized quadrature weights $\tilde{w}_m = w_m / \sum_\ell w_\ell$ (or uniform $1/M$).
fn normalized_depth_weights(m: usize, grid: Option<&[f64]>) -> SoResult<Vec<f64>> {
    match grid {
        Some(g) => {
            if g.len() != m {
                return Err(SoError::DimensionMismatch {
                    context: "functional depth grid length".to_owned(),
                    expected: m,
                    actual: g.len(),
                });
            }
            if m == 1 {
                validate_finite_slice("grid", g)?;
                return Ok(vec![1.0]);
            }
            let w = quadrature_weights(g, QuadratureRule::Trapezoidal)?;
            let total: f64 = w.iter().sum();
            Ok(w.into_iter().map(|wi| wi / total).collect())
        }
        None => Ok(vec![1.0 / (m as f64); m]),
    }
}

/// Exact $O(M n \log n)$ Modified Band Depth (López-Pintado & Romo 2009; Sun–Genton–Nychka 2012
/// tie-exact rank theorem).
///
/// For $n \ge 2$ curves $X \in \mathbb{R}^{n \times M}$, returns $\operatorname{MBD}_n(X_i) \in \[0, 1\]$
/// matching the exact $O(n^2)$ pairwise band definition even in the presence of arbitrary ties.
///
/// # Errors
///
/// Returns [`SoError`] if $n < 2$, $M == 0$, `curves` contains non-finite values, or `grid` is invalid.
pub fn modified_band_depth(curves: MatRef<'_, f64>, grid: Option<&[f64]>) -> SoResult<Vec<f64>> {
    let n = curves.nrows();
    let m = curves.ncols();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "modified_band_depth".to_owned(),
            required: 2,
            actual: n,
        });
    }
    if m == 0 {
        return Err(SoError::InvalidInput(
            "modified_band_depth: curves must have at least 1 grid column".to_owned(),
        ));
    }
    validate_finite_mat("curves", curves)?;
    let weights = normalized_depth_weights(m, grid)?;

    let comb_n2 = 0.5 * (n as f64) * ((n - 1) as f64);
    let mut depths = vec![0.0_f64; n];
    let mut order: Vec<(f64, usize)> = Vec::with_capacity(n);

    for (t_idx, &wt) in weights.iter().enumerate() {
        order.clear();
        for i in 0..n {
            order.push((curves[(i, t_idx)], i));
        }
        order.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut start = 0usize;
        while start < n {
            let val = order[start].0;
            let mut end = start + 1;
            while end < n && order[end].0 == val {
                end += 1;
            }
            let n_less = start as f64;
            let n_greater = (n - end) as f64;
            let c_less = 0.5 * n_less * (n_less - 1.0);
            let c_greater = 0.5 * n_greater * (n_greater - 1.0);
            let contrib = wt * (comb_n2 - c_less - c_greater) / comb_n2;
            for &(_, idx) in &order[start..end] {
                depths[idx] += contrib;
            }
            start = end;
        }
    }

    Ok(depths)
}

/// Fraiman–Muniz (2001) integrated functional depth in $O(M n \log n)$.
///
/// Computes $\operatorname{FMD}_n(X_i) = \sum_{m=0}^{M-1} \tilde{w}_m (1 - |\frac{1}{2} - F_{n,m}(X_{i,m})|)$
/// where $F_{n,m}(x) = \frac{1}{n}|\{r : X_{r,m} \le x\}|$.
///
/// # Errors
///
/// Returns [`SoError`] if $n == 0$, $M == 0$, `curves` contains non-finite values, or `grid` is invalid.
pub fn fraiman_muniz_depth(curves: MatRef<'_, f64>, grid: Option<&[f64]>) -> SoResult<Vec<f64>> {
    let n = curves.nrows();
    let m = curves.ncols();
    if n == 0 || m == 0 {
        return Err(SoError::InvalidInput(format!(
            "fraiman_muniz_depth: curves must be non-empty, got {n}x{m}"
        )));
    }
    validate_finite_mat("curves", curves)?;
    let weights = normalized_depth_weights(m, grid)?;

    let nf = n as f64;
    let mut depths = vec![0.0_f64; n];
    let mut order: Vec<(f64, usize)> = Vec::with_capacity(n);

    for (t_idx, &wt) in weights.iter().enumerate() {
        order.clear();
        for i in 0..n {
            order.push((curves[(i, t_idx)], i));
        }
        order.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut start = 0usize;
        while start < n {
            let val = order[start].0;
            let mut end = start + 1;
            while end < n && order[end].0 == val {
                end += 1;
            }
            let ecdf = (end as f64) / nf;
            let contrib = wt * (1.0 - (0.5 - ecdf).abs());
            for &(_, idx) in &order[start..end] {
                depths[idx] += contrib;
            }
            start = end;
        }
    }

    Ok(depths)
}

/// Output of curve registration ([`register_landmark`] or [`register_srvf`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegistrationResult {
    /// Registered curves $\tilde{X}_i(t_m) = X_i(\gamma_i(t_m)) \in \mathbb{R}^{n \times M}$.
    #[serde(with = "serde_mat")]
    pub registered: Mat<f64>,
    /// Strictly monotone warping functions $\gamma_i(t_m) \in \[a, b\]^{n \times M}$.
    #[serde(with = "serde_mat")]
    pub warps: Mat<f64>,
    /// Common evaluation grid $t_0 < \dots < t_{M-1}$.
    pub grid: Vec<f64>,
    /// Cross-sectional mean of the registered curves.
    pub template: Vec<f64>,
}

/// Landmark curve registration via Fritsch–Carlson (1980) monotone PCHIP cubic Hermite warps.
///
/// Given $n$ curves on `grid` ($\[a, b\]$) and interior landmarks `landmarks` ($n \times Q$,
/// $a < L_{i, 1} < \dots < L_{i, Q} < b$), fits strictly monotone warps $\gamma_i : \[a, b\] \to \[a, b\]$
/// mapping the mean target landmarks $\bar{L}_q = \frac{1}{n}\sum_i L_{i,q}$ to $L_{i, q}$,
/// and resamples $\tilde{X}_i(t_m) = X_i(\gamma_i(t_m))$ via PCHIP interpolation.
///
/// # Errors
///
/// Returns [`SoError`] on invalid dimensions, non-finite inputs, or landmarks outside $(a, b)$
/// or not strictly increasing within a row.
pub fn register_landmark(
    curves: MatRef<'_, f64>,
    grid: &[f64],
    landmarks: MatRef<'_, f64>,
) -> SoResult<RegistrationResult> {
    let n = curves.nrows();
    let m = curves.ncols();
    let q = landmarks.ncols();
    if n == 0 || q == 0 {
        return Err(SoError::InvalidInput(format!(
            "register_landmark: requires n >= 1 and Q >= 1 landmarks, got n={n}, Q={q}"
        )));
    }
    if landmarks.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: "register_landmark landmarks rows".to_owned(),
            expected: n,
            actual: landmarks.nrows(),
        });
    }
    validate_grid("register_landmark", grid, 2)?;
    if grid.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "register_landmark curves cols vs grid".to_owned(),
            expected: grid.len(),
            actual: m,
        });
    }
    validate_finite_mat("curves", curves)?;
    validate_finite_mat("landmarks", landmarks)?;

    let a = grid[0];
    let b = grid[m - 1];
    for i in 0..n {
        let mut prev = a;
        for l in 0..q {
            let val = landmarks[(i, l)];
            if val <= prev || val >= b {
                return Err(SoError::InvalidInput(format!(
                    "register_landmark: landmarks[{i},{l}]={val} must be strictly increasing inside ({a}, {b})"
                )));
            }
            prev = val;
        }
    }

    // Target knots: [a, mean(L_1), ..., mean(L_Q), b].
    let mut target_knots = Vec::with_capacity(q + 2);
    target_knots.push(a);
    for l in 0..q {
        let col: Vec<f64> = (0..n).map(|i| landmarks[(i, l)]).collect();
        target_knots.push(accurate_mean(&col)?);
    }
    target_knots.push(b);

    let mut warps = Mat::zeros(n, m);
    let mut registered = Mat::zeros(n, m);

    for i in 0..n {
        let mut y_knots = Vec::with_capacity(q + 2);
        y_knots.push(a);
        for l in 0..q {
            y_knots.push(landmarks[(i, l)]);
        }
        y_knots.push(b);

        let warp_interp = PchipInterpolant::fit(&target_knots, &y_knots)?;
        let curve_vals: Vec<f64> = (0..m).map(|j| curves[(i, j)]).collect();
        let curve_interp = PchipInterpolant::fit(grid, &curve_vals)?;

        for j in 0..m {
            let w_val = if j == 0 {
                a
            } else if j == m - 1 {
                b
            } else {
                warp_interp.eval(grid[j]).clamp(a, b)
            };
            warps[(i, j)] = w_val;
            registered[(i, j)] = curve_interp.eval(w_val);
        }
    }

    let mut template = Vec::with_capacity(m);
    for j in 0..m {
        let col: Vec<f64> = (0..n).map(|i| registered[(i, j)]).collect();
        template.push(accurate_mean(&col)?);
    }

    Ok(RegistrationResult {
        registered,
        warps,
        grid: grid.to_vec(),
        template,
    })
}

/// Configuration for elastic SRVF curve registration ([`register_srvf`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SrvfConfig {
    /// Warping elasticity penalty $\lambda_{\text{warp}} \ge 0$ on $\int (\sqrt{\gamma'(s)} - 1)^2 ds$
    /// (default `0.0`).
    pub lambda_warp: f64,
    /// Maximum Karcher mean iterations (default `4`).
    pub max_karcher_iter: usize,
    /// Local DP neighborhood radius $K_{\text{nbhd}}$ ($1 \le \Delta, \delta \le K_{\text{nbhd}}, \gcd(\Delta, \delta) = 1$; default `5`).
    pub dp_nbhd: usize,
    /// Karcher mean convergence tolerance (default `1e-4`).
    pub tol: f64,
}

impl Default for SrvfConfig {
    fn default() -> Self {
        Self {
            lambda_warp: 0.0,
            max_karcher_iter: 4,
            dp_nbhd: 5,
            tol: 1e-4,
        }
    }
}

impl SrvfConfig {
    fn validate(&self) -> SoResult<()> {
        validate_non_negative("SrvfConfig::lambda_warp", self.lambda_warp)?;
        if self.max_karcher_iter == 0 {
            return Err(SoError::InvalidInput(
                "SrvfConfig::max_karcher_iter must be at least 1".to_owned(),
            ));
        }
        if self.dp_nbhd == 0 {
            return Err(SoError::InvalidInput(
                "SrvfConfig::dp_nbhd must be at least 1".to_owned(),
            ));
        }
        validate_positive("SrvfConfig::tol", self.tol)?;
        Ok(())
    }
}

#[inline]
const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Compute numeric derivative $f'(s)$ on a strictly increasing grid $s \in \[0, 1\]^M$ via
/// second-order three-point finite differences.
fn numeric_derivative(s: &[f64], f: &[f64]) -> Vec<f64> {
    let m = s.len();
    let mut df = vec![0.0_f64; m];
    if m < 2 {
        return df;
    }
    if m == 2 {
        let slope = (f[1] - f[0]) / (s[1] - s[0]);
        df[0] = slope;
        df[1] = slope;
        return df;
    }
    // Left endpoint: 3-point forward difference
    let h0 = s[1] - s[0];
    let h1 = s[2] - s[1];
    df[0] = -(2.0 * h0 + h1) / (h0 * (h0 + h1)) * f[0] + (h0 + h1) / (h0 * h1) * f[1]
        - h0 / (h1 * (h0 + h1)) * f[2];
    // Interior: 3-point Lagrange derivative
    for i in 1..(m - 1) {
        let hl = s[i] - s[i - 1];
        let hr = s[i + 1] - s[i];
        df[i] = -hr / (hl * (hl + hr)) * f[i - 1]
            + (hr - hl) / (hl * hr) * f[i]
            + hl / (hr * (hl + hr)) * f[i + 1];
    }
    // Right endpoint: 3-point backward difference
    let hm1 = s[m - 1] - s[m - 2];
    let hm2 = s[m - 2] - s[m - 3];
    df[m - 1] = hm1 / (hm2 * (hm1 + hm2)) * f[m - 3] - (hm1 + hm2) / (hm1 * hm2) * f[m - 2]
        + (2.0 * hm1 + hm2) / (hm1 * (hm1 + hm2)) * f[m - 1];
    df
}

/// Square-Root Velocity Function $q(s) = \operatorname{sign}(f'(s)) \sqrt{|f'(s)|}$.
fn compute_srvf(s: &[f64], f: &[f64]) -> Vec<f64> {
    let df = numeric_derivative(s, f);
    df.into_iter()
        .map(|d| {
            if d > 0.0 {
                d.sqrt()
            } else if d < 0.0 {
                -(-d).sqrt()
            } else {
                0.0
            }
        })
        .collect()
}

/// Linear interpolation of a vector `y` defined on sorted grid `s` at point `sq`.
#[inline]
fn linear_interp(s: &[f64], y: &[f64], sq: f64) -> f64 {
    let m = s.len();
    if sq <= s[0] {
        return y[0];
    }
    if sq >= s[m - 1] {
        return y[m - 1];
    }
    let mut lo = 0usize;
    let mut hi = m - 1;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if s[mid] <= sq {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let frac = (sq - s[lo]) / (s[lo + 1] - s[lo]);
    y[lo] + frac * (y[lo + 1] - y[lo])
}

/// Align SRVF `q_i` to template `q_bar` via local-neighborhood dynamic programming
/// ($1 \le \Delta, \delta \le K_{\text{nbhd}}, \gcd(\Delta, \delta) = 1$) returning a strictly
/// monotone warp $\gamma(s_m) \in \[0, 1\]$ with $\gamma(0) = 0, \gamma(1) = 1$.
fn srvf_dp_align(
    s: &[f64],
    q_bar: &[f64],
    q_i: &[f64],
    lambda_warp: f64,
    moves: &[(usize, usize)],
) -> Vec<f64> {
    let m = s.len();
    let mut dp = vec![f64::INFINITY; m * m];
    let mut prev_a = vec![0usize; m * m];
    let mut prev_b = vec![0usize; m * m];
    dp[0] = 0.0;

    for c in 1..m {
        for d in 1..m {
            let mut best_cost = f64::INFINITY;
            let mut best_a = 0usize;
            let mut best_b = 0usize;

            for &(da, db) in moves {
                if c < da || d < db {
                    continue;
                }
                let a = c - da;
                let b = d - db;
                let base = dp[a * m + b];
                if !base.is_finite() {
                    continue;
                }
                let ds_dom = s[c] - s[a];
                let slope = (s[d] - s[b]) / ds_dom;
                let sqrt_slope = slope.sqrt();
                let pen = lambda_warp * (sqrt_slope - 1.0) * (sqrt_slope - 1.0);

                // Trapezoidal integral along linear segment (s[a], s[b]) -> (s[c], s[d]).
                let mut seg_cost = 0.0_f64;
                let mut prev_val = {
                    let diff = q_bar[a] - q_i[b] * sqrt_slope;
                    diff * diff + pen
                };
                for u in (a + 1)..=c {
                    let gam_u = s[b] + slope * (s[u] - s[a]);
                    let q_val = linear_interp(s, q_i, gam_u);
                    let diff = q_bar[u] - q_val * sqrt_slope;
                    let cur_val = diff * diff + pen;
                    seg_cost += 0.5 * (prev_val + cur_val) * (s[u] - s[u - 1]);
                    prev_val = cur_val;
                }

                let tot = base + seg_cost;
                if tot < best_cost {
                    best_cost = tot;
                    best_a = a;
                    best_b = b;
                }
            }

            dp[c * m + d] = best_cost;
            prev_a[c * m + d] = best_a;
            prev_b[c * m + d] = best_b;
        }
    }

    // Backtrack knot path from (m-1, m-1) to (0, 0).
    let mut path_s = Vec::new();
    let mut path_g = Vec::new();
    let mut c = m - 1;
    let mut d = m - 1;
    if !dp[c * m + d].is_finite() {
        return s.to_vec();
    }
    while c > 0 || d > 0 {
        path_s.push(s[c]);
        path_g.push(s[d]);
        let na = prev_a[c * m + d];
        let nb = prev_b[c * m + d];
        if na == c && nb == d {
            break;
        }
        c = na;
        d = nb;
    }
    path_s.push(s[0]);
    path_g.push(s[0]);
    path_s.reverse();
    path_g.reverse();

    // Evaluate piecewise-linear strictly monotone warp at all grid points s_m.
    let mut gamma = Vec::with_capacity(m);
    for (idx, &sm) in s.iter().enumerate() {
        let g = if idx == 0 {
            0.0
        } else if idx == m - 1 {
            1.0
        } else {
            linear_interp(&path_s, &path_g, sm).clamp(0.0, 1.0)
        };
        gamma.push(g);
    }
    gamma
}

/// Elastic Square-Root Velocity Function (SRVF) continuous monotone curve registration
/// (Srivastava, Wu, Kurtek, Klassen & Marron 2011).
///
/// Runs Karcher mean iterations with $O(M^2 K_{\text{nbhd}}^2)$ local-neighborhood dynamic
/// programming alignment, orbit centering $\gamma_i \leftarrow \gamma_i \circ \bar{\gamma}^{-1}$,
/// and Fritsch–Carlson PCHIP curve resampling.
///
/// # Errors
///
/// Returns [`SoError`] on invalid dimensions, grid length `< 3`, non-finite inputs, or invalid config.
pub fn register_srvf(
    curves: MatRef<'_, f64>,
    grid: &[f64],
    config: &SrvfConfig,
) -> SoResult<RegistrationResult> {
    let n = curves.nrows();
    let m = curves.ncols();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "register_srvf".to_owned(),
            required: 2,
            actual: n,
        });
    }
    validate_grid("register_srvf", grid, 3)?;
    if grid.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "register_srvf curves cols vs grid".to_owned(),
            expected: grid.len(),
            actual: m,
        });
    }
    validate_finite_mat("curves", curves)?;
    config.validate()?;

    let a = grid[0];
    let b = grid[m - 1];
    let span = b - a;
    let s: Vec<f64> = grid.iter().map(|&t| (t - a) / span).collect();

    // Precompute coprime DP neighborhood moves (1 <= da, db <= dp_nbhd, gcd(da, db) == 1).
    let mut moves = Vec::new();
    for da in 1..=config.dp_nbhd {
        for db in 1..=config.dp_nbhd {
            if gcd_usize(da, db) == 1 {
                moves.push((da, db));
            }
        }
    }

    // Extract original curves and compute their SRVFs.
    let mut raw_curves: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut q_orig: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        let f_i: Vec<f64> = (0..m).map(|j| curves[(i, j)]).collect();
        q_orig.push(compute_srvf(&s, &f_i));
        raw_curves.push(f_i);
    }

    // Initialize Karcher mean template q_bar as pointwise mean of initial SRVFs.
    let mut q_bar = vec![0.0_f64; m];
    for j in 0..m {
        let col: Vec<f64> = q_orig.iter().map(|q| q[j]).collect();
        q_bar[j] = accurate_mean(&col)?;
    }

    let mut gammas: Vec<Vec<f64>> = (0..n).map(|_| s.clone()).collect();

    for _iter in 0..config.max_karcher_iter {
        // 1. Align every q_i to current q_bar via exact local-neighborhood DP.
        for i in 0..n {
            gammas[i] = srvf_dp_align(&s, &q_bar, &q_orig[i], config.lambda_warp, &moves);
        }

        // 2. Orbit centering: gamma_bar = mean(gamma_i), compose gamma_i <- gamma_i o gamma_bar^{-1}.
        let mut gamma_bar = vec![0.0_f64; m];
        for j in 0..m {
            let col: Vec<f64> = gammas.iter().map(|g| g[j]).collect();
            gamma_bar[j] = accurate_mean(&col)?;
        }
        gamma_bar[0] = 0.0;
        gamma_bar[m - 1] = 1.0;
        // Enforce strict monotonicity of gamma_bar for inversion.
        for j in 1..(m - 1) {
            if gamma_bar[j] <= gamma_bar[j - 1] {
                gamma_bar[j] = (gamma_bar[j - 1] + 1e-12).min(1.0 - 1e-12);
            }
        }
        let gamma_bar_inv: Vec<f64> = s
            .iter()
            .enumerate()
            .map(|(j, &sm)| {
                if j == 0 {
                    0.0
                } else if j == m - 1 {
                    1.0
                } else {
                    linear_interp(&gamma_bar, &s, sm).clamp(0.0, 1.0)
                }
            })
            .collect();

        for g_i in &mut gammas {
            let old = g_i.clone();
            for j in 0..m {
                g_i[j] = if j == 0 {
                    0.0
                } else if j == m - 1 {
                    1.0
                } else {
                    linear_interp(&s, &old, gamma_bar_inv[j]).clamp(0.0, 1.0)
                };
            }
        }

        // 3. Recompute aligned SRVFs (q_i, gamma_i) = q_i(gamma_i(s)) * sqrt(gamma_i'(s)) and update q_bar.
        let mut q_bar_next = vec![0.0_f64; m];
        let mut q_aligned: Vec<Vec<f64>> = Vec::with_capacity(n);
        for i in 0..n {
            let dg = numeric_derivative(&s, &gammas[i]);
            let mut qa = Vec::with_capacity(m);
            for j in 0..m {
                let qv = linear_interp(&s, &q_orig[i], gammas[i][j]);
                qa.push(qv * dg[j].max(0.0).sqrt());
            }
            q_aligned.push(qa);
        }
        for j in 0..m {
            let col: Vec<f64> = q_aligned.iter().map(|q| q[j]).collect();
            q_bar_next[j] = accurate_mean(&col)?;
        }

        let mut diff_sq = 0.0_f64;
        let mut norm_sq = 0.0_f64;
        for j in 0..m {
            let d = q_bar_next[j] - q_bar[j];
            diff_sq += d * d;
            norm_sq += q_bar_next[j] * q_bar_next[j];
        }
        q_bar = q_bar_next;
        if diff_sq.sqrt() <= config.tol * norm_sq.sqrt().max(1.0) {
            break;
        }
    }

    // Resample registered curves via Fritsch–Carlson PCHIP interpolation on original domain [a, b].
    let mut warps = Mat::zeros(n, m);
    let mut registered = Mat::zeros(n, m);
    for i in 0..n {
        let curve_interp = PchipInterpolant::fit(grid, &raw_curves[i])?;
        for j in 0..m {
            let t_warp = if j == 0 {
                a
            } else if j == m - 1 {
                b
            } else {
                (a + span * gammas[i][j]).clamp(a, b)
            };
            warps[(i, j)] = t_warp;
            registered[(i, j)] = curve_interp.eval(t_warp);
        }
    }

    let mut template = Vec::with_capacity(m);
    for j in 0..m {
        let col: Vec<f64> = (0..n).map(|i| registered[(i, j)]).collect();
        template.push(accurate_mean(&col)?);
    }

    Ok(RegistrationResult {
        registered,
        warps,
        grid: grid.to_vec(),
        template,
    })
}
