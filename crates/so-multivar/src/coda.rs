//! Aitchison Compositional Data Analysis (**CoDA**) on the $D$-part simplex $\mathcal{S}^D$.
//!
//! Provides exact R `compositions`-parity log-ratio geometry, multiplicative zero
//! replacement, simplex metrics, and isometric log-ratio (ILR) regression:
//!
//! - [`closure`] and [`replace_zeros_multiplicative`] (Martín-Fernández et al. 2003).
//! - Centered, additive, and isometric log-ratio transforms: [`clr`], [`inv_clr`],
//!   [`alr`], [`inv_alr`], [`ilr`], [`inv_ilr`], and [`ilr_basis_matrix`] supporting
//!   both canonical Helmert contrasts (`compositions::ilrBase`) and validated user
//!   Sequential Binary Partitions ([`IlrBasis::Sbp`]).
//! - Simplex geometry: [`aitchison_distance`], [`aitchison_center`], and
//!   [`variation_matrix`].
//! - Compositional regression: [`compositional_regression`] (simplex response on real
//!   predictors with basis-invariant Aitchison $R_A^2$) and
//!   [`compositional_predictor_regression`] (real response on simplex predictors with
//!   basis-invariant zero-sum CLR coefficients, SEs, $t$-statistics, and $p$-values).

use serde::{Deserialize, Serialize};
use so_core::{
    Predictable, SoError, SoResult, validate_finite_slice, validate_non_empty, validate_positive,
};
use so_dist::{ContinuousDist, FisherF, StudentT};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, col_ref_from_slice, l2_norm, mat_mul, mat_mul_t,
    validate_finite_mat,
};
use so_special::{NeumaierSum, logsumexp};

use crate::utils::{serde_mat, validate_data_mat};

// =============================================================================
// ILR Orthonormal Contrast Basis
// =============================================================================

/// Choice of $(D - 1) \times D$ orthonormal contrast matrix $\Psi$ for [`ilr`] / [`inv_ilr`].
///
/// Every valid basis satisfies $\Psi \Psi^\top = I_{D - 1}$ and $\Psi \mathbf{1}_D = \mathbf{0}$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum IlrBasis {
    /// Canonical Helmert contrast matrix matching R `compositions::ilrBase(D)`:
    /// for $m = 1 \dots D - 1$, entries are $-1/\sqrt{m(m+1)}$ on $1 \dots m$,
    /// $+m/\sqrt{m(m+1)}$ at $m + 1$, and $0$ thereafter.
    #[default]
    Helmert,
    /// User-supplied Sequential Binary Partition (SBP) sign matrix
    /// $S \in \{-1, 0, +1\}^{(D - 1) \times D}$ defining orthonormal balances.
    Sbp(Vec<Vec<i8>>),
}

/// Construct and validate the $(D - 1) \times D$ orthonormal contrast matrix $\Psi$ for `basis`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `d < 2`, if an `Sbp` has wrong dimensions,
/// entries outside `{-1, 0, 1}`, missing `+1`/`-1` groups, or fails orthonormality
/// $\|\Psi \Psi^\top - I_{D - 1}\|_\infty < 10^{-12}$.
pub fn ilr_basis_matrix(d: usize, basis: &IlrBasis) -> SoResult<Mat<f64>> {
    if d < 2 {
        return Err(SoError::InvalidInput(format!(
            "coda: compositional dimension D must be >= 2, got {d}"
        )));
    }
    let km = d - 1;
    match basis {
        IlrBasis::Helmert => {
            let mut psi = Mat::<f64>::zeros(km, d);
            for k in 0..km {
                let m = (k + 1) as f64;
                let denom = (m * (m + 1.0)).sqrt();
                let neg = -1.0 / denom;
                for j in 0..=k {
                    psi[(k, j)] = neg;
                }
                psi[(k, k + 1)] = m / denom;
            }
            Ok(psi)
        }
        IlrBasis::Sbp(sbp) => {
            if sbp.len() != km {
                return Err(SoError::DimensionMismatch {
                    context: "coda SBP row count (expected D - 1)".to_owned(),
                    expected: km,
                    actual: sbp.len(),
                });
            }
            let mut psi = Mat::<f64>::zeros(km, d);
            for (k, row) in sbp.iter().enumerate() {
                if row.len() != d {
                    return Err(SoError::DimensionMismatch {
                        context: format!("coda SBP row {k} length"),
                        expected: d,
                        actual: row.len(),
                    });
                }
                let mut r_cnt = 0usize;
                let mut s_cnt = 0usize;
                for &code in row {
                    match code {
                        1 => r_cnt += 1,
                        -1 => s_cnt += 1,
                        0 => {}
                        other => {
                            return Err(SoError::InvalidInput(format!(
                                "coda SBP entry must be -1, 0, or +1, got {other} at row {k}"
                            )));
                        }
                    }
                }
                if r_cnt == 0 || s_cnt == 0 {
                    return Err(SoError::InvalidInput(format!(
                        "coda SBP row {k} must contain at least one +1 and one -1"
                    )));
                }
                let rf = r_cnt as f64;
                let sf = s_cnt as f64;
                let pos_val = (sf / (rf * (rf + sf))).sqrt();
                let neg_val = -(rf / (sf * (rf + sf))).sqrt();
                for (j, &code) in row.iter().enumerate() {
                    psi[(k, j)] = match code {
                        1 => pos_val,
                        -1 => neg_val,
                        _ => 0.0,
                    };
                }
            }

            // Verify exact orthonormality ||Psi Psi^T - I||_inf < 1e-12.
            let gram = mat_mul_t(psi.as_ref(), psi.as_ref())?;
            let mut max_err = 0.0_f64;
            for i in 0..km {
                for j in 0..km {
                    let target = if i == j { 1.0 } else { 0.0 };
                    max_err = max_err.max((gram[(i, j)] - target).abs());
                }
            }
            if !max_err.is_finite() || max_err >= 1e-12 {
                return Err(SoError::InvalidInput(format!(
                    "coda SBP does not define an orthonormal basis: ||Psi Psi^T - I||_inf = {max_err:.3e}"
                )));
            }
            Ok(psi)
        }
    }
}

// =============================================================================
// Validation & Closure / Zero Replacement
// =============================================================================

fn validate_positive_comp(context: &str, x: MatRef<'_, f64>) -> SoResult<(usize, usize)> {
    validate_data_mat(context, x, 1, 2)?;
    let n = x.nrows();
    let d = x.ncols();
    for i in 0..n {
        for j in 0..d {
            let v = x[(i, j)];
            if v <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{context}: strictly positive composition required, got {v} at ({i}, {j})"
                )));
            }
        }
    }
    Ok((n, d))
}

/// Close each row of a non-negative compositional matrix to constant sum `kappa > 0`:
/// $\mathcal{C}_\kappa(x)_j = \kappa x_j / \sum_{l=1}^D x_l$.
///
/// # Errors
///
/// Returns [`SoError`] if `x` has fewer than 2 columns, non-finite or negative entries,
/// a zero-sum row, or `kappa <= 0`.
pub fn closure(x: MatRef<'_, f64>, kappa: f64) -> SoResult<Mat<f64>> {
    validate_positive("kappa", kappa)?;
    validate_data_mat("coda::closure", x, 1, 2)?;
    let n = x.nrows();
    let d = x.ncols();
    let mut out = Mat::<f64>::zeros(n, d);
    for i in 0..n {
        let mut s = NeumaierSum::new();
        for j in 0..d {
            let v = x[(i, j)];
            if v < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "coda::closure: negative entry {v} at ({i}, {j})"
                )));
            }
            s.add(v);
        }
        let row_sum = s.sum();
        if row_sum <= 0.0 || !row_sum.is_finite() {
            return Err(SoError::InvalidInput(format!(
                "coda::closure: row {i} has non-positive sum {row_sum}"
            )));
        }
        let scale = kappa / row_sum;
        for j in 0..d {
            out[(i, j)] = x[(i, j)] * scale;
        }
    }
    Ok(out)
}

/// Martín-Fernández et al. (2003) multiplicative zero replacement on the $\kappa$-simplex.
///
/// First closes each row of `x` to sum `kappa`. For every row $i$ with zero set
/// $Z_i = \{j : x_{ij} = 0\}$, checks $S_i = \sum_{j \in Z_i} \delta_j < \kappa$ and sets
/// $r_{ij} = \delta_j$ for $j \in Z_i$ and $r_{ij} = (1 - S_i / \kappa) \tilde{x}_{ij}$
/// for $j \notin Z_i$, preserving exact row closure $\sum_j r_{ij} = \kappa$.
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs, non-positive `detection_limits`, or any row
/// where $\sum_{j \in Z_i} \delta_j \ge \kappa$.
pub fn replace_zeros_multiplicative(
    x: MatRef<'_, f64>,
    detection_limits: &[f64],
    kappa: f64,
) -> SoResult<Mat<f64>> {
    validate_positive("kappa", kappa)?;
    validate_data_mat("coda::replace_zeros_multiplicative", x, 1, 2)?;
    let n = x.nrows();
    let d = x.ncols();
    if detection_limits.len() != d {
        return Err(SoError::DimensionMismatch {
            context: "coda::replace_zeros_multiplicative detection_limits".to_owned(),
            expected: d,
            actual: detection_limits.len(),
        });
    }
    validate_finite_slice("detection_limits", detection_limits)?;
    for (j, &dl) in detection_limits.iter().enumerate() {
        if dl <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "coda::replace_zeros_multiplicative: detection_limits[{j}] must be > 0, got {dl}"
            )));
        }
    }

    let mut out = closure(x, kappa)?;
    for i in 0..n {
        let mut s_zero = NeumaierSum::new();
        let mut has_zero = false;
        for (j, &dl) in detection_limits.iter().enumerate() {
            if out[(i, j)] == 0.0 {
                s_zero.add(dl);
                has_zero = true;
            }
        }
        if !has_zero {
            continue;
        }
        let s_val = s_zero.sum();
        if s_val >= kappa {
            return Err(SoError::InvalidInput(format!(
                "coda::replace_zeros_multiplicative: row {i} replacement sum {s_val} >= kappa ({kappa})"
            )));
        }
        let shrink = 1.0 - s_val / kappa;
        for (j, &dl) in detection_limits.iter().enumerate() {
            if out[(i, j)] == 0.0 {
                out[(i, j)] = dl;
            } else {
                out[(i, j)] *= shrink;
            }
        }
    }
    Ok(out)
}

// =============================================================================
// Log-Ratio Transforms: CLR, ALR, ILR
// =============================================================================

/// Centered log-ratio transform $\operatorname{clr}(x)_j = \ln x_j - \frac{1}{D}\sum_l \ln x_l$.
///
/// # Errors
///
/// Returns [`SoError`] if `x` has fewer than 2 columns or any non-positive/non-finite entry.
pub fn clr(x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let (n, d) = validate_positive_comp("coda::clr", x)?;
    let inv_d = 1.0 / (d as f64);
    let mut out = Mat::<f64>::zeros(n, d);
    let mut ln_row = vec![0.0_f64; d];
    for i in 0..n {
        let mut s = NeumaierSum::new();
        for (j, slot) in ln_row.iter_mut().enumerate() {
            let lv = x[(i, j)].ln();
            *slot = lv;
            s.add(lv);
        }
        let mean_ln = s.sum() * inv_d;
        for (j, &lv) in ln_row.iter().enumerate() {
            out[(i, j)] = lv - mean_ln;
        }
    }
    Ok(out)
}

/// Inverse centered log-ratio transform $\operatorname{inv\_clr}(z)_j = \kappa \exp(z_j - \operatorname{logsumexp}(z))$.
///
/// # Errors
///
/// Returns [`SoError`] if `z` has fewer than 2 columns, non-finite entries, or `kappa <= 0`.
pub fn inv_clr(z: MatRef<'_, f64>, kappa: f64) -> SoResult<Mat<f64>> {
    validate_positive("kappa", kappa)?;
    validate_data_mat("coda::inv_clr", z, 1, 2)?;
    let n = z.nrows();
    let d = z.ncols();
    let mut out = Mat::<f64>::zeros(n, d);
    let mut row = vec![0.0_f64; d];
    for i in 0..n {
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = z[(i, j)];
        }
        let lse = logsumexp(&row);
        for (j, &val) in row.iter().enumerate() {
            out[(i, j)] = kappa * (val - lse).exp();
        }
    }
    Ok(out)
}

/// Additive log-ratio transform $\operatorname{alr}(x)_k = \ln x_{j_k} - \ln x_r$.
///
/// Defaults to `ref_idx = D - 1` when `ref_idx` is `None` (matching R `compositions::alr`).
///
/// # Errors
///
/// Returns [`SoError`] if `x` is invalid or `ref_idx >= D`.
pub fn alr(x: MatRef<'_, f64>, ref_idx: Option<usize>) -> SoResult<Mat<f64>> {
    let (n, d) = validate_positive_comp("coda::alr", x)?;
    let r = ref_idx.unwrap_or(d - 1);
    if r >= d {
        return Err(SoError::InvalidInput(format!(
            "coda::alr: ref_idx {r} out of range for D = {d}"
        )));
    }
    let mut out = Mat::<f64>::zeros(n, d - 1);
    for i in 0..n {
        let ln_r = x[(i, r)].ln();
        let mut col = 0usize;
        for j in 0..d {
            if j == r {
                continue;
            }
            out[(i, col)] = x[(i, j)].ln() - ln_r;
            col += 1;
        }
    }
    Ok(out)
}

/// Inverse additive log-ratio transform mapping $\mathbb{R}^{N \times (D - 1)} \to \mathcal{S}^D$.
///
/// Inserts `0.0` at `ref_idx` (default `D - 1`) and applies [`inv_clr`] with closure `kappa`.
///
/// # Errors
///
/// Returns [`SoError`] if `y` is empty or non-finite, `ref_idx > y.ncols()`, or `kappa <= 0`.
pub fn inv_alr(y: MatRef<'_, f64>, ref_idx: Option<usize>, kappa: f64) -> SoResult<Mat<f64>> {
    validate_positive("kappa", kappa)?;
    validate_data_mat("coda::inv_alr", y, 1, 1)?;
    let n = y.nrows();
    let d = y.ncols() + 1;
    let r = ref_idx.unwrap_or(d - 1);
    if r >= d {
        return Err(SoError::InvalidInput(format!(
            "coda::inv_alr: ref_idx {r} out of range for D = {d}"
        )));
    }
    let mut aug = Mat::<f64>::zeros(n, d);
    for i in 0..n {
        let mut col = 0usize;
        for j in 0..d {
            if j == r {
                aug[(i, j)] = 0.0;
            } else {
                aug[(i, j)] = y[(i, col)];
                col += 1;
            }
        }
    }
    inv_clr(aug.as_ref(), kappa)
}

/// Isometric log-ratio transform $\operatorname{ilr}_\Psi(x) = \operatorname{clr}(x)\Psi^\top \in \mathbb{R}^{N \times (D - 1)}$.
///
/// # Errors
///
/// Returns [`SoError`] if `x` or `basis` is invalid.
pub fn ilr(x: MatRef<'_, f64>, basis: &IlrBasis) -> SoResult<Mat<f64>> {
    let (_, d) = validate_positive_comp("coda::ilr", x)?;
    let psi = ilr_basis_matrix(d, basis)?;
    let c = clr(x)?;
    mat_mul_t(c.as_ref(), psi.as_ref())
}

/// Inverse isometric log-ratio transform $\operatorname{inv\_ilr}_\Psi(v) = \operatorname{inv\_clr}(v\Psi)$.
///
/// # Errors
///
/// Returns [`SoError`] if `v`, `basis`, or `kappa` is invalid.
pub fn inv_ilr(v: MatRef<'_, f64>, basis: &IlrBasis, kappa: f64) -> SoResult<Mat<f64>> {
    validate_positive("kappa", kappa)?;
    validate_data_mat("coda::inv_ilr", v, 1, 1)?;
    let d = v.ncols() + 1;
    let psi = ilr_basis_matrix(d, basis)?;
    let z = mat_mul(v, psi.as_ref())?;
    inv_clr(z.as_ref(), kappa)
}

// =============================================================================
// Simplex Geometry: Distance, Center & Variation Matrix
// =============================================================================

/// Exact Aitchison distance $d_A(x, y) = \|\operatorname{clr}(x) - \operatorname{clr}(y)\|_2$.
///
/// # Errors
///
/// Returns [`SoError`] if `x` and `y` differ in length, have length `< 2`, or contain
/// non-positive or non-finite entries.
pub fn aitchison_distance(x: &[f64], y: &[f64]) -> SoResult<f64> {
    if x.len() != y.len() {
        return Err(SoError::DimensionMismatch {
            context: "coda::aitchison_distance".to_owned(),
            expected: x.len(),
            actual: y.len(),
        });
    }
    if x.len() < 2 {
        return Err(SoError::InvalidInput(format!(
            "coda::aitchison_distance: need D >= 2, got {}",
            x.len()
        )));
    }
    validate_finite_slice("x", x)?;
    validate_finite_slice("y", y)?;
    let d = x.len();
    let mut diff = Vec::with_capacity(d);
    let mut s = NeumaierSum::new();
    for j in 0..d {
        if x[j] <= 0.0 || y[j] <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "coda::aitchison_distance: entries must be strictly positive at index {j}"
            )));
        }
        let lr = (x[j] / y[j]).ln();
        diff.push(lr);
        s.add(lr);
    }
    let mean_lr = s.sum() / (d as f64);
    for v in &mut diff {
        *v -= mean_lr;
    }
    Ok(l2_norm(&diff))
}

/// Aitchison geometric center (closed geometric mean) on the $\kappa$-simplex:
/// $\operatorname{cen}(X) = \operatorname{inv\_clr}\bigl(\frac{1}{N}\sum_{i=1}^N \ln x_i\bigr)$.
///
/// # Errors
///
/// Returns [`SoError`] if `x` is invalid or `kappa <= 0`.
pub fn aitchison_center(x: MatRef<'_, f64>, kappa: f64) -> SoResult<Vec<f64>> {
    validate_positive("kappa", kappa)?;
    let (n, d) = validate_positive_comp("coda::aitchison_center", x)?;
    let inv_n = 1.0 / (n as f64);
    let mut mean_ln = vec![0.0_f64; d];
    for (j, slot) in mean_ln.iter_mut().enumerate() {
        let mut s = NeumaierSum::new();
        for i in 0..n {
            s.add(x[(i, j)].ln());
        }
        *slot = s.sum() * inv_n;
    }
    let lse = logsumexp(&mean_ln);
    Ok(mean_ln.iter().map(|&v| kappa * (v - lse).exp()).collect())
}

/// Aitchison variation matrix $T_{jk} = \operatorname{Var}_{\text{ddof}=1}\!\bigl(\ln(x_j / x_k)\bigr)$
/// computed identically from the CLR sample covariance $S^{\text{clr}}$ via
/// $T_{jk} = S^{\text{clr}}_{jj} + S^{\text{clr}}_{kk} - 2 S^{\text{clr}}_{jk}$.
///
/// # Errors
///
/// Returns [`SoError`] if `x` has fewer than 2 rows or 2 columns or non-positive entries.
pub fn variation_matrix(x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let (n, d) = validate_positive_comp("coda::variation_matrix", x)?;
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "coda::variation_matrix".to_owned(),
            required: 2,
            actual: n,
        });
    }
    let c = clr(x)?;
    let inv_n = 1.0 / (n as f64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);

    let mut means = vec![0.0_f64; d];
    for (j, slot) in means.iter_mut().enumerate() {
        let mut s = NeumaierSum::new();
        for i in 0..n {
            s.add(c[(i, j)]);
        }
        *slot = s.sum() * inv_n;
    }

    let mut s_clr = Mat::<f64>::zeros(d, d);
    for j in 0..d {
        for k in j..d {
            let mut acc = NeumaierSum::new();
            for i in 0..n {
                acc.add((c[(i, j)] - means[j]) * (c[(i, k)] - means[k]));
            }
            let cov = acc.sum() * inv_nm1;
            s_clr[(j, k)] = cov;
            s_clr[(k, j)] = cov;
        }
    }

    let mut t_mat = Mat::<f64>::zeros(d, d);
    for j in 0..d {
        for k in (j + 1)..d {
            let v = (s_clr[(j, j)] + s_clr[(k, k)] - 2.0 * s_clr[(j, k)]).max(0.0);
            t_mat[(j, k)] = v;
            t_mat[(k, j)] = v;
        }
    }
    Ok(t_mat)
}

// =============================================================================
// Compositional Regression (Simplex Response & Simplex Predictors)
// =============================================================================

/// Fitted compositional-response regression $Y \in \mathcal{S}^D$ on real covariates
/// $X \in \mathbb{R}^{N \times p}$ via QR OLS in ILR coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompositionalRegressionFit {
    /// Number of observations $N$.
    pub n_obs: usize,
    /// Number of compositional parts $D$.
    pub n_parts: usize,
    /// Number of real covariates $p$ (excluding intercept).
    pub n_predictors: usize,
    /// ILR basis used during estimation.
    pub basis: IlrBasis,
    /// Closure constant $\kappa$ for simplex predictions.
    pub kappa: f64,
    /// Estimated ILR coefficient matrix $\hat{B} \in \mathbb{R}^{(p + 1) \times (D - 1)}$
    /// (row `0` is the intercept).
    #[serde(with = "serde_mat")]
    pub ilr_coef: Mat<f64>,
    /// Basis-invariant CLR coefficient matrix $\hat{B}_{\text{clr}} = \hat{B}\Psi \in \mathbb{R}^{(p + 1) \times D}$.
    #[serde(with = "serde_mat")]
    pub clr_coef: Mat<f64>,
    /// Fitted compositions on the $\kappa$-simplex ($N \times D$).
    #[serde(with = "serde_mat")]
    pub fitted_comp: Mat<f64>,
    /// Residuals in ILR coordinates ($N \times (D - 1)$).
    #[serde(with = "serde_mat")]
    pub residuals_ilr: Mat<f64>,
    /// Basis-invariant Aitchison $R_A^2 = 1 - \|V - \hat{V}\|_F^2 / \|V - \mathbf{1}\bar{v}^\top\|_F^2$.
    pub r_squared_aitchison: f64,
    /// Residual sum of squares $\|V - \hat{V}\|_F^2$ in Aitchison geometry.
    pub sse_aitchison: f64,
    /// Total sum of squares $\|V - \mathbf{1}\bar{v}^\top\|_F^2$ in Aitchison geometry.
    pub sst_aitchison: f64,
}

impl CompositionalRegressionFit {
    /// Predict compositions on the $\kappa$-simplex for new real covariates `x_new` ($N_* \times p$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x_new` has wrong column count or non-finite entries.
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        validate_finite_mat("x_new", x_new)?;
        if x_new.ncols() != self.n_predictors {
            return Err(SoError::DimensionMismatch {
                context: "CompositionalRegressionFit::predict x_new columns".to_owned(),
                expected: self.n_predictors,
                actual: x_new.ncols(),
            });
        }
        let n_new = x_new.nrows();
        if n_new == 0 {
            return Ok(Mat::<f64>::zeros(0, self.n_parts));
        }
        let mut design = Mat::<f64>::zeros(n_new, self.n_predictors + 1);
        for i in 0..n_new {
            design[(i, 0)] = 1.0;
            for j in 0..self.n_predictors {
                design[(i, j + 1)] = x_new[(i, j)];
            }
        }
        let v_hat = mat_mul(design.as_ref(), self.ilr_coef.as_ref())?;
        inv_ilr(v_hat.as_ref(), &self.basis, self.kappa)
    }
}

impl Predictable<MatRef<'_, f64>> for CompositionalRegressionFit {
    type Output = Mat<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        Self::predict(self, *input)
    }
}

/// Fit simplex-response regression $\operatorname{ilr}_\Psi(Y) = \[\mathbf{1}, X\] B + E$
/// via column-equilibrated QR OLS.
///
/// Both `clr_coef`, `fitted_comp`, and `r_squared_aitchison` are strictly invariant to
/// the choice of orthonormal [`IlrBasis`].
///
/// # Errors
///
/// Returns [`SoError`] if dimensions mismatch, `n <= p + 1`, `y_comp` has non-positive
/// entries, `basis` is invalid, or `kappa <= 0`.
pub fn compositional_regression(
    y_comp: MatRef<'_, f64>,
    x: MatRef<'_, f64>,
    basis: &IlrBasis,
    kappa: f64,
) -> SoResult<CompositionalRegressionFit> {
    validate_positive("kappa", kappa)?;
    let (n, d) = validate_positive_comp("coda::compositional_regression y_comp", y_comp)?;
    validate_data_mat("coda::compositional_regression x", x, 1, 1)?;
    if x.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: "coda::compositional_regression x vs y_comp rows".to_owned(),
            expected: n,
            actual: x.nrows(),
        });
    }
    let p = x.ncols();
    if n <= p + 1 {
        return Err(SoError::InsufficientObservations {
            context: "coda::compositional_regression".to_owned(),
            required: p + 2,
            actual: n,
        });
    }

    let psi = ilr_basis_matrix(d, basis)?;
    let v = ilr(y_comp, basis)?;
    let mut design = Mat::<f64>::zeros(n, p + 1);
    for i in 0..n {
        design[(i, 0)] = 1.0;
        for j in 0..p {
            design[(i, j + 1)] = x[(i, j)];
        }
    }

    let qr = ColPivQrSolver::factor_equilibrated(design.as_ref())?;
    let ilr_coef = qr.solve_ls_mat(v.as_ref())?;
    let clr_coef = mat_mul(ilr_coef.as_ref(), psi.as_ref())?;
    let v_hat = mat_mul(design.as_ref(), ilr_coef.as_ref())?;
    let fitted_comp = inv_ilr(v_hat.as_ref(), basis, kappa)?;

    let km = d - 1;
    let mut residuals_ilr = Mat::<f64>::zeros(n, km);
    let mut sse = NeumaierSum::new();
    let mut sst = NeumaierSum::new();
    for k in 0..km {
        let mut s_v = NeumaierSum::new();
        for i in 0..n {
            s_v.add(v[(i, k)]);
        }
        let mean_v = s_v.sum() / (n as f64);
        for i in 0..n {
            let r = v[(i, k)] - v_hat[(i, k)];
            residuals_ilr[(i, k)] = r;
            sse.add(r * r);
            let dv = v[(i, k)] - mean_v;
            sst.add(dv * dv);
        }
    }
    let sse_val = sse.sum().max(0.0);
    let sst_val = sst.sum().max(0.0);
    let r2 = if sst_val > 0.0 {
        (1.0 - sse_val / sst_val).clamp(0.0, 1.0)
    } else if sse_val == 0.0 {
        1.0
    } else {
        0.0
    };

    Ok(CompositionalRegressionFit {
        n_obs: n,
        n_parts: d,
        n_predictors: p,
        basis: basis.clone(),
        kappa,
        ilr_coef,
        clr_coef,
        fitted_comp,
        residuals_ilr,
        r_squared_aitchison: r2,
        sse_aitchison: sse_val,
        sst_aitchison: sst_val,
    })
}

/// Fitted real-response regression $y \in \mathbb{R}^N$ on compositional predictors
/// $X \in \mathcal{S}^D$ via QR OLS on $\[\mathbf{1}, \operatorname{ilr}_\Psi(X)\]$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompositionalPredictorFit {
    /// Number of observations $N$.
    pub n_obs: usize,
    /// Number of compositional parts $D$.
    pub n_parts: usize,
    /// Residual degrees of freedom $N - D$.
    pub df_resid: usize,
    /// ILR basis used during estimation.
    pub basis: IlrBasis,
    /// Estimated intercept $\hat{\alpha}$.
    pub intercept: f64,
    /// Standard error of the intercept.
    pub intercept_se: f64,
    /// Student-$t$ statistic for the intercept.
    pub intercept_t: f64,
    /// Two-sided $p$-value for the intercept.
    pub intercept_p: f64,
    /// Estimated ILR slopes $\hat{\gamma} \in \mathbb{R}^{D - 1}$.
    pub ilr_coef: Vec<f64>,
    /// Basis-invariant zero-sum CLR slopes $\hat{\beta}_{\text{clr}} = \Psi^\top \hat{\gamma} \in \mathbb{R}^D$.
    pub clr_coef: Vec<f64>,
    /// Basis-invariant standard errors of $\hat{\beta}_{\text{clr}}$.
    pub clr_std_errors: Vec<f64>,
    /// Student-$t$ statistics for $\hat{\beta}_{\text{clr}}$.
    pub clr_t_stats: Vec<f64>,
    /// Two-sided $p$-values for $\hat{\beta}_{\text{clr}}$.
    pub clr_p_values: Vec<f64>,
    /// Residual standard error $\hat{\sigma} = \sqrt{\text{SSE} / (N - D)}$.
    pub sigma: f64,
    /// Coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Adjusted $R^2$.
    pub adj_r_squared: f64,
    /// Overall model $F$-statistic ($H_0: \gamma = 0$).
    pub f_stat: f64,
    /// Upper-tail $p$-value of the overall $F$-test.
    pub f_p_value: f64,
    /// Fitted response values $\hat{y}$.
    pub fitted: Vec<f64>,
    /// Residuals $y - \hat{y}$.
    pub residuals: Vec<f64>,
}

impl CompositionalPredictorFit {
    /// Predict real responses for new compositional observations `x_comp_new` ($N_* \times D$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x_comp_new` has wrong column count or non-positive/non-finite entries.
    pub fn predict(&self, x_comp_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let (n_new, d) = validate_positive_comp("CompositionalPredictorFit::predict", x_comp_new)?;
        if d != self.n_parts {
            return Err(SoError::DimensionMismatch {
                context: "CompositionalPredictorFit::predict parts count".to_owned(),
                expected: self.n_parts,
                actual: d,
            });
        }
        let z = ilr(x_comp_new, &self.basis)?;
        let km = d - 1;
        let mut out = Vec::with_capacity(n_new);
        for i in 0..n_new {
            let mut pred = self.intercept;
            for k in 0..km {
                pred += z[(i, k)] * self.ilr_coef[k];
            }
            out.push(pred);
        }
        Ok(out)
    }
}

impl Predictable<MatRef<'_, f64>> for CompositionalPredictorFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        Self::predict(self, *input)
    }
}

/// Fit real-response regression $y = \alpha + \operatorname{ilr}_\Psi(X)\gamma + \varepsilon$
/// and recover the basis-invariant zero-sum CLR slope vector
/// $\hat{\beta}_{\text{clr}} = \Psi^\top \hat{\gamma}$ with exact inference.
///
/// # Errors
///
/// Returns [`SoError`] if dimensions mismatch, `n <= D`, `x_comp` has non-positive entries,
/// `basis` is invalid, or the ILR design matrix is rank-deficient.
pub fn compositional_predictor_regression(
    y: &[f64],
    x_comp: MatRef<'_, f64>,
    basis: &IlrBasis,
) -> SoResult<CompositionalPredictorFit> {
    validate_non_empty("y", y)?;
    validate_finite_slice("y", y)?;
    let (n, d) = validate_positive_comp("coda::compositional_predictor_regression x_comp", x_comp)?;
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "coda::compositional_predictor_regression y vs x_comp rows".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    if n <= d {
        return Err(SoError::InsufficientObservations {
            context: "coda::compositional_predictor_regression".to_owned(),
            required: d + 1,
            actual: n,
        });
    }

    let psi = ilr_basis_matrix(d, basis)?;
    let z = ilr(x_comp, basis)?;
    let km = d - 1;

    let mut design = Mat::<f64>::zeros(n, d);
    for i in 0..n {
        design[(i, 0)] = 1.0;
        for k in 0..km {
            design[(i, k + 1)] = z[(i, k)];
        }
    }

    let qr = ColPivQrSolver::factor_equilibrated(design.as_ref())?;
    if qr.rank() < d {
        return Err(SoError::SingularMatrix(
            "coda::compositional_predictor_regression: ILR design matrix is rank-deficient"
                .to_owned(),
        ));
    }

    let theta = qr.solve_ls(col_ref_from_slice(y))?;
    let intercept = theta[0];
    let ilr_coef: Vec<f64> = (0..km).map(|k| theta[k + 1]).collect();

    let mut fitted = Vec::with_capacity(n);
    let mut residuals = Vec::with_capacity(n);
    let mut sse = NeumaierSum::new();
    let mut s_y = NeumaierSum::new();
    for &yi in y {
        s_y.add(yi);
    }
    let mean_y = s_y.sum() / (n as f64);
    let mut sst = NeumaierSum::new();
    for (i, &yi) in y.iter().enumerate() {
        let mut yhat = intercept;
        for k in 0..km {
            yhat += z[(i, k)] * ilr_coef[k];
        }
        let r = yi - yhat;
        fitted.push(yhat);
        residuals.push(r);
        sse.add(r * r);
        let dy = yi - mean_y;
        sst.add(dy * dy);
    }

    let df_resid = n - d;
    let sse_val = sse.sum().max(0.0);
    let sst_val = sst.sum().max(0.0);
    let sigma2 = sse_val / (df_resid as f64);
    let sigma = sigma2.sqrt();

    let xtx_inv = qr.xtx_pinv()?;
    let t_dist = StudentT::new(df_resid as f64)?;

    let intercept_se = (sigma2 * xtx_inv[(0, 0)].max(0.0)).sqrt();
    let (intercept_t, intercept_p) = two_sided_t_test(intercept, intercept_se, &t_dist);

    // Extract gamma covariance block (km x km) and transform to CLR space: Psi^T Sigma_gamma Psi.
    let mut cov_gamma = Mat::<f64>::zeros(km, km);
    for a in 0..km {
        for b in 0..km {
            cov_gamma[(a, b)] = sigma2 * xtx_inv[(a + 1, b + 1)];
        }
    }
    let tmp = mat_mul(psi.as_ref().transpose(), cov_gamma.as_ref())?;
    let cov_clr = mat_mul(tmp.as_ref(), psi.as_ref())?;

    let mut clr_coef = Vec::with_capacity(d);
    let mut clr_std_errors = Vec::with_capacity(d);
    let mut clr_t_stats = Vec::with_capacity(d);
    let mut clr_p_values = Vec::with_capacity(d);
    for j in 0..d {
        let mut b_j = NeumaierSum::new();
        for (k, &g_k) in ilr_coef.iter().enumerate() {
            b_j.add(psi[(k, j)] * g_k);
        }
        let est = b_j.sum();
        let se = cov_clr[(j, j)].max(0.0).sqrt();
        let (t_stat, p_val) = two_sided_t_test(est, se, &t_dist);
        clr_coef.push(est);
        clr_std_errors.push(se);
        clr_t_stats.push(t_stat);
        clr_p_values.push(p_val);
    }

    let r_squared = if sst_val > 0.0 {
        (1.0 - sse_val / sst_val).clamp(0.0, 1.0)
    } else if sse_val == 0.0 {
        1.0
    } else {
        0.0
    };
    let adj_r_squared = 1.0 - (1.0 - r_squared) * ((n - 1) as f64) / (df_resid as f64);

    let ssr = (sst_val - sse_val).max(0.0);
    let f_stat = if sigma2 > 0.0 {
        (ssr / (km as f64)) / sigma2
    } else if ssr > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let f_p_value = if f_stat.is_infinite() {
        0.0
    } else {
        FisherF::new(km as f64, df_resid as f64)?.sf(f_stat)
    };

    Ok(CompositionalPredictorFit {
        n_obs: n,
        n_parts: d,
        df_resid,
        basis: basis.clone(),
        intercept,
        intercept_se,
        intercept_t,
        intercept_p,
        ilr_coef,
        clr_coef,
        clr_std_errors,
        clr_t_stats,
        clr_p_values,
        sigma,
        r_squared,
        adj_r_squared,
        f_stat,
        f_p_value,
        fitted,
        residuals,
    })
}

#[inline]
fn two_sided_t_test(est: f64, se: f64, t_dist: &StudentT) -> (f64, f64) {
    if se <= 0.0 {
        if est == 0.0 {
            (0.0, 1.0)
        } else {
            (est.signum() * f64::INFINITY, 0.0)
        }
    } else {
        let t = est / se;
        let p = (2.0 * t_dist.sf(t.abs())).clamp(0.0, 1.0);
        (t, p)
    }
}
