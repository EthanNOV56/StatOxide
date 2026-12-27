//! Stateful B-spline ([`BSplineBasis`]) and Natural Cubic Spline ([`NaturalSplineBasis`])
//! regression basis constructors matching R's `splines::bs` and `splines::ns`.
//!
//! Both bases record boundary knots, quantile-placed interior knots, and (for natural splines)
//! the exact QR null-space boundary projection and linear-extrapolation slopes during `fit`,
//! ensuring identically aligned out-of-sample evaluation via `eval`.

use serde::{Deserialize, Serialize};
use so_autodiff::Dual;
use so_core::{SoError, SoResult, validate_finite_slice, validate_non_empty};
use so_linalg::Mat;

/// Compute R Type-7 linear-interpolated quantile on a non-empty ascending slice.
fn quantile_type7(sorted: &[f64], prob: f64) -> f64 {
    let n = sorted.len();
    if n <= 1 {
        return sorted.first().copied().unwrap_or(0.0);
    }
    let h = prob * ((n - 1) as f64);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let frac = h - (lo as f64);
    let diff = sorted[hi] - sorted[lo];
    if diff.is_finite() {
        sorted[lo] + frac * diff
    } else {
        (1.0 - frac) * sorted[lo] + frac * sorted[hi]
    }
}

/// Normalize `x` relative to `[b0, b1]` without overflowing `b1 - b0` or `x - b0` on
/// extreme finite spans (such as `[-1.5e308, 1.5e308]`).
#[inline]
fn normalize_to_unit_coord(x: f64, b0: f64, b1: f64) -> f64 {
    let span = b1 - b0;
    if span == 0.0 {
        0.0
    } else if span.is_finite() {
        let d = x - b0;
        if d.is_finite() {
            d / span
        } else {
            (0.5 * x - 0.5 * b0) / (0.5 * span)
        }
    } else {
        (0.5 * x - 0.5 * b0) / (0.5 * b1 - 0.5 * b0)
    }
}

/// Verify that every evaluated spline basis entry at `row_idx` is finite.
///
/// Checks for `±Inf` across the whole row before `NaN` so extrapolation overflow
/// consistently reports [`SoError::NonFiniteInput`] even if a sibling entry became `Inf * 0 = NaN`.
fn validate_basis_row_finite(context: &str, x: f64, row_idx: usize, row: &[f64]) -> SoResult<()> {
    if row.iter().any(|v| v.is_infinite()) {
        return Err(SoError::NonFiniteInput {
            name: context.to_owned(),
            index: row_idx,
        });
    }
    if row.iter().any(|v| v.is_nan()) {
        return Err(SoError::InvalidInput(format!(
            "{context} produced NaN from finite input {x} at row {row_idx}"
        )));
    }
    Ok(())
}

/// Extract sorted data, validate strict range `[b0, b1]`, and compute `n_interior`
/// interior knots at equally spaced probabilities `1/(r+1), ..., r/(r+1)`.
fn fit_quantile_knots(
    context: &str,
    x: &[f64],
    n_interior: usize,
) -> SoResult<([f64; 2], Vec<f64>)> {
    validate_non_empty(context, x)?;
    validate_finite_slice(context, x)?;

    let mut sorted = x.to_vec();
    sorted.sort_by(f64::total_cmp);

    let b0 = sorted[0];
    let b1 = sorted[sorted.len() - 1];
    if b0 >= b1 {
        return Err(SoError::InvalidInput(format!(
            "{context}: cannot construct spline basis on constant variable (min == max == {b0})"
        )));
    }

    let mut interior = Vec::with_capacity(n_interior);
    for k in 1..=n_interior {
        let prob = (k as f64) / ((n_interior + 1) as f64);
        interior.push(quantile_type7(&sorted, prob));
    }
    Ok(([b0, b1], interior))
}

/// Build a clamped knot vector repeating `b0` and `b1` `degree + 1` times.
fn build_clamped_knots(
    context: &str,
    boundary_knots: [f64; 2],
    interior_knots: &[f64],
    degree: usize,
) -> SoResult<Vec<f64>> {
    let [b0, b1] = boundary_knots;
    if !b0.is_finite() || !b1.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: format!("{context} boundary knots"),
            index: usize::from(b0.is_finite()),
        });
    }
    if b0 >= b1 {
        return Err(SoError::InvalidInput(format!(
            "{context}: boundary knots must satisfy left < right, got [{b0}, {b1}]"
        )));
    }
    for (idx, &k) in interior_knots.iter().enumerate() {
        if !k.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: format!("{context} interior knots"),
                index: idx,
            });
        }
        if !(b0..=b1).contains(&k) {
            return Err(SoError::InvalidInput(format!(
                "{context}: interior knot {k} lies outside boundary knots [{b0}, {b1}]"
            )));
        }
    }

    let mut sorted_interior = interior_knots.to_vec();
    sorted_interior.sort_by(f64::total_cmp);

    let order = degree + 1;
    let mut knots = Vec::with_capacity(sorted_interior.len() + 2 * order);
    for _ in 0..order {
        knots.push(b0);
    }
    knots.extend_from_slice(&sorted_interior);
    for _ in 0..order {
        knots.push(b1);
    }
    Ok(knots)
}

/// Find the active knot span index `i` in `degree..m` for Cox–de Boor evaluation.
///
/// Handles the closed right boundary (`x == b1`) and boundary-piece extrapolation
/// outside `[b0, b1]` without ever returning an out-of-range index.
fn find_knot_span(knots: &[f64], degree: usize, m: usize, x: f64) -> Option<usize> {
    if x < knots[degree] {
        return (degree..m).find(|&i| knots[i] < knots[i + 1]);
    }
    if x >= knots[m] {
        return (degree..m).rev().find(|&i| knots[i] < knots[i + 1]);
    }
    (degree..m).find(|&i| knots[i] <= x && x < knots[i + 1])
}

/// Safe quotient returning `0.0` when the knot-span denominator is zero (Cox–de Boor `0/0 = 0`).
#[inline]
fn safe_div(num: f64, den: f64) -> f64 {
    if den > 0.0 { num / den } else { 0.0 }
}

/// Evaluate all `m` B-spline basis functions of arbitrary `degree >= 1` at `x`.
fn eval_bspline_row(knots: &[f64], degree: usize, m: usize, x: f64) -> Vec<f64> {
    let mut curr = vec![0.0_f64; m + degree];
    if let Some(span) = find_knot_span(knots, degree, m, x) {
        curr[span] = 1.0;
    }

    for p in 1..=degree {
        let next_len = m + degree - p;
        let mut next = vec![0.0_f64; next_len];
        for (i, slot) in next.iter_mut().enumerate() {
            let left = safe_div(x - knots[i], knots[i + p] - knots[i]) * curr[i];
            let right =
                safe_div(knots[i + p + 1] - x, knots[i + p + 1] - knots[i + 1]) * curr[i + 1];
            *slot = left + right;
        }
        curr = next;
    }
    curr
}

/// Evaluate all `m` B-spline basis functions of arbitrary `degree >= 1` together with their
/// exact analytic first derivatives $\frac{d}{dx} B_{i, \text{degree}}(x)$ via the de Boor
/// derivative recurrence.
fn eval_bspline_row_with_deriv(
    knots: &[f64],
    degree: usize,
    m: usize,
    x: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut curr = vec![0.0_f64; m + degree];
    if let Some(span) = find_knot_span(knots, degree, m, x) {
        curr[span] = 1.0;
    }

    for p in 1..degree {
        let next_len = m + degree - p;
        let mut next = vec![0.0_f64; next_len];
        for (i, slot) in next.iter_mut().enumerate() {
            let left = safe_div(x - knots[i], knots[i + p] - knots[i]) * curr[i];
            let right =
                safe_div(knots[i + p + 1] - x, knots[i + p + 1] - knots[i + 1]) * curr[i + 1];
            *slot = left + right;
        }
        curr = next;
    }

    let deg_f = degree as f64;
    let mut vals = vec![0.0_f64; m];
    let mut derivs = vec![0.0_f64; m];
    for i in 0..m {
        let left_den = knots[i + degree] - knots[i];
        let right_den = knots[i + degree + 1] - knots[i + 1];
        vals[i] = safe_div(x - knots[i], left_den) * curr[i]
            + safe_div(knots[i + degree + 1] - x, right_den) * curr[i + 1];
        derivs[i] = safe_div(deg_f, left_den) * curr[i] - safe_div(deg_f, right_den) * curr[i + 1];
    }
    (vals, derivs)
}

/// Compute `du / dx` scaled by `dx` for dimensionless `[0, 1]` spline coordinates without
/// overflowing extreme spans `b1 - b0`.
#[inline]
fn scale_unit_deriv(dx: f64, b0: f64, b1: f64) -> f64 {
    let span = b1 - b0;
    if dx == 0.0 || span == 0.0 {
        0.0
    } else if span.is_finite() {
        dx / span
    } else {
        (0.5 * dx) / (0.5 * b1 - 0.5 * b0)
    }
}

/// Validate that every derivative entry in a spline basis row is finite.
fn validate_basis_deriv_finite(
    context: &str,
    x: f64,
    row_idx: usize,
    derivs: &[f64],
) -> SoResult<()> {
    if derivs.iter().any(|d| !d.is_finite()) {
        return Err(SoError::NumericalInstability(format!(
            "{context} derivative overflowed or became non-finite from input {x} at row {row_idx}"
        )));
    }
    Ok(())
}

/// Evaluate all `m` cubic (`degree = 3`) B-spline basis functions together with their
/// exact analytic 1st and 2nd derivatives at `x` via the de Boor derivative recurrence.
fn eval_cubic_bspline_with_derivs(
    knots: &[f64],
    m: usize,
    x: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let degree = 3usize;
    let mut b0 = vec![0.0_f64; m + degree];
    if let Some(span) = find_knot_span(knots, degree, m, x) {
        b0[span] = 1.0;
    }

    // Degree 1 (len m + 2)
    let mut b1 = vec![0.0_f64; m + 2];
    for (i, slot) in b1.iter_mut().enumerate() {
        *slot = safe_div(x - knots[i], knots[i + 1] - knots[i]) * b0[i]
            + safe_div(knots[i + 2] - x, knots[i + 2] - knots[i + 1]) * b0[i + 1];
    }

    // Degree 2 (len m + 1)
    let mut b2 = vec![0.0_f64; m + 1];
    for (i, slot) in b2.iter_mut().enumerate() {
        *slot = safe_div(x - knots[i], knots[i + 2] - knots[i]) * b1[i]
            + safe_div(knots[i + 3] - x, knots[i + 3] - knots[i + 1]) * b1[i + 1];
    }

    // Degree 3 values (len m)
    let mut b3 = vec![0.0_f64; m];
    for (i, slot) in b3.iter_mut().enumerate() {
        *slot = safe_div(x - knots[i], knots[i + 3] - knots[i]) * b2[i]
            + safe_div(knots[i + 4] - x, knots[i + 4] - knots[i + 1]) * b2[i + 1];
    }

    // 1st derivative of degree 2 (len m + 1)
    let mut d1_2 = vec![0.0_f64; m + 1];
    for (i, slot) in d1_2.iter_mut().enumerate() {
        *slot = safe_div(2.0, knots[i + 2] - knots[i]) * b1[i]
            - safe_div(2.0, knots[i + 3] - knots[i + 1]) * b1[i + 1];
    }

    // 1st derivative of degree 3 (len m)
    let mut d1_3 = vec![0.0_f64; m];
    for (i, slot) in d1_3.iter_mut().enumerate() {
        *slot = safe_div(3.0, knots[i + 3] - knots[i]) * b2[i]
            - safe_div(3.0, knots[i + 4] - knots[i + 1]) * b2[i + 1];
    }

    // 2nd derivative of degree 3 (len m)
    let mut d2_3 = vec![0.0_f64; m];
    for (i, slot) in d2_3.iter_mut().enumerate() {
        *slot = safe_div(3.0, knots[i + 3] - knots[i]) * d1_2[i]
            - safe_div(3.0, knots[i + 4] - knots[i + 1]) * d1_2[i + 1];
    }

    (b3, d1_3, d2_3)
}

/// Compute an orthonormal basis `Q_2` (`m x (m - 2)`, stored row-major) for the right
/// nullspace of the `2 x m` boundary second-derivative constraint matrix `C = [c0; c1]`.
///
/// Uses two Householder reflections on $C^\top \in \mathbb{R}^{m \times 2}$ matching R's
/// `qr.qty(qr(t(const)), ...)[, -(1:2)]` projection.
fn householder_nullspace_2(c0: &[f64], c1: &[f64]) -> SoResult<Vec<f64>> {
    let m = c0.len();
    if m < 3 || c1.len() != m {
        return Err(SoError::InvalidInput(format!(
            "natural cubic spline nullspace requires at least 3 active B-spline columns, got {m}"
        )));
    }

    let constraints = so_linalg::Mat::from_fn(m, 2, |i, j| if j == 0 { c0[i] } else { c1[i] });
    let q2 = so_linalg::ordered_q_columns(constraints.as_ref(), 2..m, Some(1e-14))?;
    let q2 = so_linalg::mat_to_row_major(q2.as_ref());
    Ok(q2)
}

/// Multiply a row vector `row` (length `m`) by a row-major `m x df` matrix `q2`.
fn project_row(row: &[f64], q2_row_major: &[f64], df: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; df];
    for (k, &rk) in row.iter().enumerate() {
        if rk == 0.0 {
            continue;
        }
        let base = k * df;
        for (j, slot) in out.iter_mut().enumerate() {
            *slot += rk * q2_row_major[base + j];
        }
    }
    out
}

/// Stateful B-spline regression basis using Cox–de Boor recursion (matching R `splines::bs`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BSplineBasis {
    degree: usize,
    include_intercept: bool,
    boundary_knots: [f64; 2],
    interior_knots: Vec<f64>,
    knots: Vec<f64>,
    #[serde(default)]
    unit_knots: Vec<f64>,
    n_full_basis: usize,
    df: usize,
}

impl BSplineBasis {
    /// Fit a B-spline basis on training vector `x` with quantile-placed interior knots.
    ///
    /// Matches R `splines::bs(x, df = df, degree = degree, intercept = include_intercept)`:
    /// - Requires `degree >= 1`.
    /// - Requires `df >= degree + 1` when `include_intercept == true`, or `df >= degree`
    ///   when `include_intercept == false`.
    /// - Places `df - degree - usize::from(include_intercept)` interior knots at equally
    ///   spaced empirical quantiles of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or
    /// [`SoError::InvalidInput`] on invalid `x`, `df`, or `degree`.
    pub fn fit(x: &[f64], df: usize, degree: usize, include_intercept: bool) -> SoResult<Self> {
        if degree == 0 {
            return Err(SoError::InvalidInput(
                "B-spline degree must be at least 1".to_owned(),
            ));
        }
        let min_df = degree + usize::from(include_intercept);
        if df < min_df {
            return Err(SoError::InvalidInput(format!(
                "B-spline df must be at least {min_df} for degree={degree}, intercept={include_intercept}; got {df}"
            )));
        }
        let n_interior = df - min_df;
        let (boundary_knots, interior_knots) =
            fit_quantile_knots("BSplineBasis::fit", x, n_interior)?;
        Self::from_knots(boundary_knots, interior_knots, degree, include_intercept)
    }

    /// Construct a B-spline basis directly from explicit boundary and interior knots.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if knots or `degree` are invalid.
    pub fn from_knots(
        boundary_knots: [f64; 2],
        interior_knots: Vec<f64>,
        degree: usize,
        include_intercept: bool,
    ) -> SoResult<Self> {
        if degree == 0 {
            return Err(SoError::InvalidInput(
                "B-spline degree must be at least 1".to_owned(),
            ));
        }
        let knots = build_clamped_knots("BSplineBasis", boundary_knots, &interior_knots, degree)?;
        let [b0, b1] = boundary_knots;
        let unit_interior: Vec<f64> = interior_knots
            .iter()
            .map(|&k| normalize_to_unit_coord(k, b0, b1).clamp(0.0, 1.0))
            .collect();
        let unit_knots = build_clamped_knots("BSplineBasis", [0.0, 1.0], &unit_interior, degree)?;
        let n_full_basis = interior_knots.len() + degree + 1;
        let df = if include_intercept {
            n_full_basis
        } else {
            n_full_basis - 1
        };
        let mut sorted_interior = interior_knots;
        sorted_interior.sort_by(f64::total_cmp);

        Ok(Self {
            degree,
            include_intercept,
            boundary_knots,
            interior_knots: sorted_interior,
            knots,
            unit_knots,
            n_full_basis,
            df,
        })
    }

    /// Output number of basis columns (`df`).
    #[must_use]
    pub fn df(&self) -> usize {
        self.df
    }

    /// Polynomial degree of the B-spline pieces (typically `3` for cubic).
    #[must_use]
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Whether the intercept-spanning first basis column is retained.
    #[must_use]
    pub fn include_intercept(&self) -> bool {
        self.include_intercept
    }

    /// Boundary knots `[left, right]`.
    #[must_use]
    pub fn boundary_knots(&self) -> [f64; 2] {
        self.boundary_knots
    }

    /// Interior knots in non-decreasing order.
    #[must_use]
    pub fn interior_knots(&self) -> &[f64] {
        &self.interior_knots
    }

    /// Full clamped knot vector.
    #[must_use]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// Evaluate the fitted B-spline basis at a single finite scalar `x` on the normalized
    /// dimensionless `[0, 1]` domain so extreme boundary spans never overflow knot differences.
    pub(crate) fn eval_scalar(&self, x: f64) -> Vec<f64> {
        let [b0, b1] = self.boundary_knots;
        let full = if self.unit_knots.is_empty() {
            eval_bspline_row(&self.knots, self.degree, self.n_full_basis, x)
        } else {
            let u_raw = normalize_to_unit_coord(x, b0, b1);
            let u = if x >= b0 && x <= b1 {
                u_raw.clamp(0.0, 1.0)
            } else {
                u_raw
            };
            eval_bspline_row(&self.unit_knots, self.degree, self.n_full_basis, u)
        };
        if self.include_intercept {
            full
        } else {
            full[1..].to_vec()
        }
    }

    /// Evaluate the fitted B-spline basis at a single finite scalar `x`, rejecting non-finite
    /// extrapolated outputs with typed [`SoError`] diagnostics.
    pub(crate) fn eval_scalar_checked(
        &self,
        x: f64,
        context: &str,
        row_idx: usize,
    ) -> SoResult<Vec<f64>> {
        let [b0, b1] = self.boundary_knots;
        if !self.unit_knots.is_empty() && normalize_to_unit_coord(x, b0, b1).is_infinite() {
            return Err(SoError::NonFiniteInput {
                name: context.to_owned(),
                index: row_idx,
            });
        }
        let row = self.eval_scalar(x);
        validate_basis_row_finite(context, x, row_idx, &row)?;
        Ok(row)
    }

    /// Evaluate the fitted B-spline basis and exact first derivative at a single [`Dual`] input,
    /// refusing interior-knot kinks (knot multiplicity `>= degree`, including all interior knots
    /// when `degree == 1`) with [`SoError::InvalidInput`].
    pub(crate) fn eval_dual_scalar_checked(
        &self,
        x: Dual,
        context: &str,
        row_idx: usize,
    ) -> SoResult<Vec<Dual>> {
        let [b0, b1] = self.boundary_knots;
        if x.deriv != 0.0 {
            let mult = self
                .interior_knots
                .iter()
                .filter(|&&k| k == x.val && k > b0 && k < b1)
                .count();
            if mult >= self.degree {
                return Err(SoError::InvalidInput(format!(
                    "{context}: B-spline (degree={}) is non-differentiable at interior knot {} (multiplicity {mult}) at row {row_idx}",
                    self.degree, x.val
                )));
            }
        }

        let (full_val, full_deriv) = if self.unit_knots.is_empty() {
            let (v, d1) =
                eval_bspline_row_with_deriv(&self.knots, self.degree, self.n_full_basis, x.val);
            let d = d1
                .into_iter()
                .map(|di| if x.deriv == 0.0 { 0.0 } else { di * x.deriv })
                .collect::<Vec<_>>();
            (v, d)
        } else {
            let u_raw = normalize_to_unit_coord(x.val, b0, b1);
            if u_raw.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: context.to_owned(),
                    index: row_idx,
                });
            }
            let u = if x.val >= b0 && x.val <= b1 {
                u_raw.clamp(0.0, 1.0)
            } else {
                u_raw
            };
            let du = scale_unit_deriv(x.deriv, b0, b1);
            let (v, d1_u) =
                eval_bspline_row_with_deriv(&self.unit_knots, self.degree, self.n_full_basis, u);
            let d = d1_u
                .into_iter()
                .map(|di| if du == 0.0 { 0.0 } else { di * du })
                .collect::<Vec<_>>();
            (v, d)
        };

        let start_col = usize::from(!self.include_intercept);
        let vals = &full_val[start_col..];
        let derivs = &full_deriv[start_col..];
        validate_basis_row_finite(context, x.val, row_idx, vals)?;
        validate_basis_deriv_finite(context, x.val, row_idx, derivs)?;
        Ok(vals
            .iter()
            .zip(derivs.iter())
            .map(|(&v, &d)| Dual::new(v, d))
            .collect())
    }

    /// Evaluate the fitted B-spline basis on `x_new`, returning a `(x_new.len(), self.df())` matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if any entry of `x_new` is `NaN` or infinite, or if
    /// evaluation overflows to `±Inf`; returns [`SoError::InvalidInput`] if evaluation produces `NaN`.
    pub fn eval(&self, x_new: &[f64]) -> SoResult<Mat<f64>> {
        validate_finite_slice("BSplineBasis::eval", x_new)?;
        let n = x_new.len();
        let mut out = Mat::<f64>::zeros(n, self.df);
        for (i, &xi) in x_new.iter().enumerate() {
            let row = self.eval_scalar_checked(xi, "BSplineBasis::eval", i)?;
            for (j, &val) in row.iter().enumerate() {
                out[(i, j)] = val;
            }
        }
        Ok(out)
    }
}

/// Stateful Natural Cubic Spline basis with exact boundary $f''(b_0) = f''(b_1) = 0$
/// QR null-space projection and linear extrapolation outside boundary knots
/// (matching R `splines::ns`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NaturalSplineBasis {
    include_intercept: bool,
    boundary_knots: [f64; 2],
    interior_knots: Vec<f64>,
    unit_knots: Vec<f64>,
    n_full_basis: usize,
    df: usize,
    q2_row_major: Vec<f64>,
    left_val: Vec<f64>,
    left_deriv_unit: Vec<f64>,
    right_val: Vec<f64>,
    right_deriv_unit: Vec<f64>,
}

impl NaturalSplineBasis {
    /// Fit a natural cubic spline basis on training vector `x` with quantile-placed interior knots.
    ///
    /// Matches R `splines::ns(x, df = df, intercept = include_intercept)`:
    /// - Requires `df >= 2` when `include_intercept == true`, or `df >= 1` when
    ///   `include_intercept == false`.
    /// - Places `df - 1 - usize::from(include_intercept)` interior knots at equally spaced
    ///   empirical quantiles of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`],
    /// [`SoError::InvalidInput`], or [`SoError::SingularMatrix`] on invalid or degenerate inputs.
    pub fn fit(x: &[f64], df: usize, include_intercept: bool) -> SoResult<Self> {
        let min_df = 1 + usize::from(include_intercept);
        if df < min_df {
            return Err(SoError::InvalidInput(format!(
                "natural cubic spline df must be at least {min_df} for intercept={include_intercept}; got {df}"
            )));
        }
        let n_interior = df - min_df;
        let (boundary_knots, interior_knots) =
            fit_quantile_knots("NaturalSplineBasis::fit", x, n_interior)?;
        Self::from_knots(boundary_knots, interior_knots, include_intercept)
    }

    /// Construct a natural cubic spline basis directly from explicit boundary and interior knots.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`]
    /// if the knot configuration is invalid or yields linearly dependent boundary constraints.
    pub fn from_knots(
        boundary_knots: [f64; 2],
        interior_knots: Vec<f64>,
        include_intercept: bool,
    ) -> SoResult<Self> {
        let _knots = build_clamped_knots("NaturalSplineBasis", boundary_knots, &interior_knots, 3)?;
        let n_full_basis = interior_knots.len() + 4;
        let start_col = usize::from(!include_intercept);
        let n_active = n_full_basis - start_col;
        let df = n_active - 2;

        let [b0, b1] = boundary_knots;
        // Normalize knots to dimensionless unit domain [0, 1] without forming `1 / span`,
        // so subnormal spans (down to 5e-324) and extreme spans (up to f64::MAX) never overflow.
        let span = b1 - b0;
        let unit_interior: Vec<f64> = if span.is_finite() {
            interior_knots.iter().map(|&k| (k - b0) / span).collect()
        } else {
            let half_span = 0.5 * b1 - 0.5 * b0;
            interior_knots
                .iter()
                .map(|&k| (0.5 * k - 0.5 * b0) / half_span)
                .collect()
        };
        let unit_knots = build_clamped_knots("NaturalSplineBasis", [0.0, 1.0], &unit_interior, 3)?;
        let (val_l, d1_l_u, d2_l_u) =
            eval_cubic_bspline_with_derivs(&unit_knots, n_full_basis, 0.0);
        let (val_r, d1_r_u, d2_r_u) =
            eval_cubic_bspline_with_derivs(&unit_knots, n_full_basis, 1.0);

        let q2_row_major = householder_nullspace_2(&d2_l_u[start_col..], &d2_r_u[start_col..])?;

        let left_val = project_row(&val_l[start_col..], &q2_row_major, df);
        let left_deriv_unit = project_row(&d1_l_u[start_col..], &q2_row_major, df);
        let right_val = project_row(&val_r[start_col..], &q2_row_major, df);
        let right_deriv_unit = project_row(&d1_r_u[start_col..], &q2_row_major, df);

        let mut sorted_interior = interior_knots;
        sorted_interior.sort_by(f64::total_cmp);

        Ok(Self {
            include_intercept,
            boundary_knots,
            interior_knots: sorted_interior,
            unit_knots,
            n_full_basis,
            df,
            q2_row_major,
            left_val,
            left_deriv_unit,
            right_val,
            right_deriv_unit,
        })
    }

    /// Output number of basis columns (`df`).
    #[must_use]
    pub fn df(&self) -> usize {
        self.df
    }

    /// Whether the constant intercept function is included in the basis span.
    #[must_use]
    pub fn include_intercept(&self) -> bool {
        self.include_intercept
    }

    /// Boundary knots `[left, right]`.
    #[must_use]
    pub fn boundary_knots(&self) -> [f64; 2] {
        self.boundary_knots
    }

    /// Interior knots in non-decreasing order.
    #[must_use]
    pub fn interior_knots(&self) -> &[f64] {
        &self.interior_knots
    }

    /// Evaluate the natural cubic spline basis at a single finite scalar `x`.
    pub(crate) fn eval_scalar(&self, x: f64) -> Vec<f64> {
        let [b0, b1] = self.boundary_knots;
        let span = b1 - b0;
        let ratio = |num_a: f64, num_b: f64| -> f64 {
            if span == 0.0 {
                0.0
            } else if span.is_finite() {
                let d = num_a - num_b;
                if d.is_finite() {
                    d / span
                } else {
                    (0.5 * num_a - 0.5 * num_b) / (0.5 * span)
                }
            } else {
                (0.5 * num_a - 0.5 * num_b) / (0.5 * b1 - 0.5 * b0)
            }
        };
        if x < b0 {
            let u = ratio(x, b0);
            return self
                .left_val
                .iter()
                .zip(self.left_deriv_unit.iter())
                .map(|(&v, &d)| v + d * u)
                .collect();
        }
        if x > b1 {
            let du = ratio(x, b1);
            return self
                .right_val
                .iter()
                .zip(self.right_deriv_unit.iter())
                .map(|(&v, &d)| v + d * du)
                .collect();
        }
        let u = ratio(x, b0).clamp(0.0, 1.0);
        let full = eval_bspline_row(&self.unit_knots, 3, self.n_full_basis, u);
        let start_col = usize::from(!self.include_intercept);
        project_row(&full[start_col..], &self.q2_row_major, self.df)
    }

    /// Evaluate the natural cubic spline basis at a single finite scalar `x`, rejecting
    /// non-finite extrapolated outputs with typed [`SoError`] diagnostics.
    pub(crate) fn eval_scalar_checked(
        &self,
        x: f64,
        context: &str,
        row_idx: usize,
    ) -> SoResult<Vec<f64>> {
        let row = self.eval_scalar(x);
        validate_basis_row_finite(context, x, row_idx, &row)?;
        Ok(row)
    }

    /// Evaluate the natural cubic spline basis and exact first derivative at a single [`Dual`]
    /// input (interior QR-projected cubic spline derivative and exact linear boundary slope
    /// outside `[b0, b1]`).
    pub(crate) fn eval_dual_scalar_checked(
        &self,
        x: Dual,
        context: &str,
        row_idx: usize,
    ) -> SoResult<Vec<Dual>> {
        let [b0, b1] = self.boundary_knots;
        if x.deriv != 0.0 {
            let mult = self
                .interior_knots
                .iter()
                .filter(|&&k| k == x.val && k > b0 && k < b1)
                .count();
            if mult >= 3 {
                return Err(SoError::InvalidInput(format!(
                    "{context}: natural cubic spline is non-differentiable at repeated interior knot {} (multiplicity {mult}) at row {row_idx}",
                    x.val
                )));
            }
        }

        let span = b1 - b0;
        let ratio = |num_a: f64, num_b: f64| -> f64 {
            if span == 0.0 {
                0.0
            } else if span.is_finite() {
                let d = num_a - num_b;
                if d.is_finite() {
                    d / span
                } else {
                    (0.5 * num_a - 0.5 * num_b) / (0.5 * span)
                }
            } else {
                (0.5 * num_a - 0.5 * num_b) / (0.5 * b1 - 0.5 * b0)
            }
        };
        let du = scale_unit_deriv(x.deriv, b0, b1);

        let (vals, derivs) = if x.val < b0 {
            let u = ratio(x.val, b0);
            let vals: Vec<f64> = self
                .left_val
                .iter()
                .zip(self.left_deriv_unit.iter())
                .map(|(&v, &d)| v + d * u)
                .collect();
            let derivs: Vec<f64> = self
                .left_deriv_unit
                .iter()
                .map(|&d| if du == 0.0 { 0.0 } else { d * du })
                .collect();
            (vals, derivs)
        } else if x.val > b1 {
            let u_r = ratio(x.val, b1);
            let vals: Vec<f64> = self
                .right_val
                .iter()
                .zip(self.right_deriv_unit.iter())
                .map(|(&v, &d)| v + d * u_r)
                .collect();
            let derivs: Vec<f64> = self
                .right_deriv_unit
                .iter()
                .map(|&d| if du == 0.0 { 0.0 } else { d * du })
                .collect();
            (vals, derivs)
        } else {
            let u = ratio(x.val, b0).clamp(0.0, 1.0);
            let (full_v, full_d1_u) =
                eval_bspline_row_with_deriv(&self.unit_knots, 3, self.n_full_basis, u);
            let start_col = usize::from(!self.include_intercept);
            let vals = project_row(&full_v[start_col..], &self.q2_row_major, self.df);
            let d1_u = project_row(&full_d1_u[start_col..], &self.q2_row_major, self.df);
            let derivs: Vec<f64> = d1_u
                .into_iter()
                .map(|d| if du == 0.0 { 0.0 } else { d * du })
                .collect();
            (vals, derivs)
        };

        validate_basis_row_finite(context, x.val, row_idx, &vals)?;
        validate_basis_deriv_finite(context, x.val, row_idx, &derivs)?;
        Ok(vals
            .into_iter()
            .zip(derivs)
            .map(|(v, d)| Dual::new(v, d))
            .collect())
    }

    /// Evaluate the fitted natural cubic spline basis on `x_new`, returning a
    /// `(x_new.len(), self.df())` matrix with exact linear extrapolation outside
    /// `boundary_knots()`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if any entry of `x_new` is `NaN` or infinite, or if
    /// evaluation overflows to `±Inf`; returns [`SoError::InvalidInput`] if evaluation produces `NaN`.
    pub fn eval(&self, x_new: &[f64]) -> SoResult<Mat<f64>> {
        validate_finite_slice("NaturalSplineBasis::eval", x_new)?;
        let n = x_new.len();
        let mut out = Mat::<f64>::zeros(n, self.df);
        for (i, &xi) in x_new.iter().enumerate() {
            let row = self.eval_scalar_checked(xi, "NaturalSplineBasis::eval", i)?;
            for (j, &val) in row.iter().enumerate() {
                out[(i, j)] = val;
            }
        }
        Ok(out)
    }

    /// Evaluate the exact analytic second derivatives $N_j''(x)$ of every basis function.
    ///
    /// Identically zero at and outside `boundary_knots()`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if any entry of `x_new` is `NaN` or infinite, or if
    /// scaling by `1 / span^2` overflows to `±Inf`; returns [`SoError::InvalidInput`] if
    /// evaluation produces `NaN`.
    pub fn eval_second_deriv(&self, x_new: &[f64]) -> SoResult<Mat<f64>> {
        validate_finite_slice("NaturalSplineBasis::eval_second_deriv", x_new)?;
        let n = x_new.len();
        let [b0, b1] = self.boundary_knots;
        let span = b1 - b0;
        let start_col = usize::from(!self.include_intercept);
        let mut out = Mat::<f64>::zeros(n, self.df);
        for (i, &xi) in x_new.iter().enumerate() {
            if xi < b0 || xi > b1 {
                continue;
            }
            let u = normalize_to_unit_coord(xi, b0, b1).clamp(0.0, 1.0);
            let (_, _, d2_u) =
                eval_cubic_bspline_with_derivs(&self.unit_knots, self.n_full_basis, u);
            let proj = project_row(&d2_u[start_col..], &self.q2_row_major, self.df);
            for (j, &val) in proj.iter().enumerate() {
                let d2 = if span == 0.0 {
                    0.0
                } else if span.is_finite() {
                    (val / span) / span
                } else {
                    let half_span = 0.5 * b1 - 0.5 * b0;
                    ((0.25 * val) / half_span) / half_span
                };
                if d2.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "NaturalSplineBasis::eval_second_deriv".to_owned(),
                        index: i,
                    });
                }
                if d2.is_nan() {
                    return Err(SoError::InvalidInput(format!(
                        "NaturalSplineBasis::eval_second_deriv produced NaN from finite input {xi} at row {i}"
                    )));
                }
                out[(i, j)] = d2;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bspline_partition_of_unity_and_non_negativity() {
        let x: Vec<f64> = (0..=100).map(|i| (i as f64) / 25.0 - 1.0).collect();

        for degree in [1, 2, 3] {
            let basis = BSplineBasis::fit(&x, degree + 4, degree, true).unwrap();
            assert_eq!(basis.df(), degree + 4);
            let mat = basis.eval(&x).unwrap();
            assert_eq!(mat.shape(), (x.len(), degree + 4));

            for i in 0..x.len() {
                let mut row_sum = 0.0;
                for j in 0..basis.df() {
                    let v = mat[(i, j)];
                    assert!(v >= -1e-15, "negative B-spline entry {v} at ({i}, {j})");
                    row_sum += v;
                }
                assert!(
                    (row_sum - 1.0).abs() < 1e-13,
                    "partition of unity violated at row {i}: sum={row_sum}"
                );
            }
        }

        // Without intercept drops column 0 (which equals 1 at left boundary)
        let no_int = BSplineBasis::fit(&x, 5, 3, false).unwrap();
        assert_eq!(no_int.df(), 5);
        let m = no_int.eval(&[x[0], x[x.len() - 1]]).unwrap();
        for j in 0..5 {
            assert!(m[(0, j)].abs() < 1e-14);
        }
        assert!((m[(1, 4)] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn natural_cubic_spline_boundary_zero_second_deriv_and_linear_extrapolation() {
        let x: Vec<f64> = (0..=80).map(|i| (i as f64) * 0.1).collect(); // [0.0, 8.0]

        for include_intercept in [false, true] {
            let ns = NaturalSplineBasis::fit(&x, 5, include_intercept).unwrap();
            assert_eq!(ns.df(), 5);

            // Analytic second derivatives at boundary knots must be 0
            let d2_bounds = ns.eval_second_deriv(&[0.0, 8.0]).unwrap();
            for j in 0..5 {
                assert!(
                    d2_bounds[(0, j)].abs() < 1e-12,
                    "left boundary d2 != 0 for col {j}: {}",
                    d2_bounds[(0, j)]
                );
                assert!(
                    d2_bounds[(1, j)].abs() < 1e-12,
                    "right boundary d2 != 0 for col {j}: {}",
                    d2_bounds[(1, j)]
                );
            }

            // Finite-difference check of C^1 continuity and linearity outside [0.0, 8.0]
            let h = 1e-5;
            let probe = [
                -3.0,
                -2.0,
                -1.0,
                -h,
                0.0,
                h,
                8.0 - h,
                8.0,
                8.0 + h,
                9.0,
                10.0,
                11.0,
            ];
            let m = ns.eval(&probe).unwrap();
            for j in 0..5 {
                // Exact linearity on the left (-3, -2, -1)
                let slope_l1 = m[(1, j)] - m[(0, j)];
                let slope_l2 = m[(2, j)] - m[(1, j)];
                assert!((slope_l1 - slope_l2).abs() < 1e-12);

                // C^1 slope continuity across x = 0.0
                let left_deriv = (m[(4, j)] - m[(3, j)]) / h;
                let right_deriv = (m[(5, j)] - m[(4, j)]) / h;
                assert!(
                    (left_deriv - right_deriv).abs() < 1e-7,
                    "C^1 break at left boundary col {j}: {left_deriv} vs {right_deriv}"
                );
                assert!((left_deriv - slope_l1).abs() < 1e-10);

                // C^1 slope continuity across x = 8.0
                let left_r = (m[(7, j)] - m[(6, j)]) / h;
                let right_r = (m[(8, j)] - m[(7, j)]) / h;
                assert!(
                    (left_r - right_r).abs() < 1e-7,
                    "C^1 break at right boundary col {j}: {left_r} vs {right_r}"
                );

                // Exact linearity on the right (9, 10, 11)
                let slope_r1 = m[(10, j)] - m[(9, j)];
                let slope_r2 = m[(11, j)] - m[(10, j)];
                assert!((slope_r1 - slope_r2).abs() < 1e-12);
                assert!((right_r - slope_r1).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn natural_spline_df1_no_intercept_is_exact_linear_function() {
        let x: Vec<f64> = (0..=20).map(|i| i as f64).collect();
        let ns = NaturalSplineBasis::fit(&x, 1, false).unwrap();
        assert_eq!(ns.df(), 1);
        let m = ns.eval(&[-5.0, 0.0, 10.0, 20.0, 30.0]).unwrap();
        assert!(m[(1, 0)].abs() < 1e-14);
        let slope = (m[(2, 0)] - m[(1, 0)]) / 10.0;
        assert!(slope.abs() > 1e-6);
        assert!((m[(0, 0)] - (-5.0 * slope)).abs() < 1e-12);
        assert!((m[(3, 0)] - (20.0 * slope)).abs() < 1e-12);
        assert!((m[(4, 0)] - (30.0 * slope)).abs() < 1e-12);
    }

    #[test]
    fn spline_validation_rejects_bad_arguments() {
        assert!(matches!(
            BSplineBasis::fit(&[1.0, 1.0, 1.0], 4, 3, true),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            BSplineBasis::fit(&[0.0, 1.0, 2.0], 2, 3, false),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            NaturalSplineBasis::fit(&[0.0, 1.0, 2.0], 1, true),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            NaturalSplineBasis::fit(&[0.0, f64::NAN, 2.0], 2, false),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
    }

    #[test]
    fn splines_extreme_span_and_extrapolation_overflow_guards() {
        // Extreme finite span [-1.5e308, 1.5e308]: normalized B-spline stays finite and sums to 1.
        let x_ext = [-1.5e308, 0.0, 1e308, 1.5e308];
        let bs = BSplineBasis::fit(&x_ext, 4, 3, true).unwrap();
        let m_bs = bs.eval(&x_ext).unwrap();
        for i in 0..x_ext.len() {
            let mut sum = 0.0;
            for j in 0..4 {
                let v = m_bs[(i, j)];
                assert!(v.is_finite() && v >= -1e-14, "bad bs[{i},{j}]={v}");
                sum += v;
            }
            assert!((sum - 1.0).abs() < 1e-12);
        }

        // Tiny-span natural spline extrapolated to 1e200 overflows -> NonFiniteInput.
        let ns_tiny = NaturalSplineBasis::fit(&[0.0, 1e-200, 2e-200, 3e-200], 3, false).unwrap();
        assert!(matches!(
            ns_tiny.eval(&[1e200]),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));
        assert!(matches!(
            ns_tiny.eval_second_deriv(&[1e-200]),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));

        // Tiny-span B-spline extrapolated to 1e200 overflows -> NonFiniteInput.
        let bs_tiny = BSplineBasis::fit(&[0.0, 1e-200, 2e-200, 3e-200], 4, 3, false).unwrap();
        assert!(matches!(
            bs_tiny.eval(&[1e200]),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));
    }
}
