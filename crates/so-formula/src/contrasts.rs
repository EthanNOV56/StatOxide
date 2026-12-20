//! Categorical contrast coding schemes matching R's `stats::contr.*` conventions.
//!
//! Supports dummy/reference coding ([`ContrastKind::Treatment`]), zero-sum deviation
//! coding ([`ContrastKind::Sum`]), reverse Helmert coding ([`ContrastKind::Helmert`]),
//! and orthonormal discrete polynomial coding ([`ContrastKind::Poly`]), as well as
//! full-rank $K \times K$ indicator matrices used under Wilkinson–Rogers marginality rules.

use std::fmt;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult};
use so_linalg::{Mat, axpy, dot, inf_norm, l2_norm, scal};

/// Categorical contrast coding scheme for a $K$-level factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ContrastKind {
    /// Dummy / reference coding (R `contr.treatment`).
    ///
    /// Level `reference` is coded as all zeros; each of the remaining $K - 1$ levels
    /// receives a unit indicator column.
    Treatment {
        /// Zero-based index of the omitted reference level (default `0`).
        reference: usize,
    },
    /// Zero-sum deviation coding (R `contr.sum`).
    ///
    /// Levels $0, \dots, K - 2$ receive unit indicators and the final level $K - 1$
    /// receives `-1.0` across all $K - 1$ columns so every column sums to zero.
    Sum,
    /// Orthogonal Helmert contrasts (R `contr.helmert`).
    ///
    /// Column $c \in \{0, \dots, K - 2\}$ compares level $c + 1$ (weight $c + 1$)
    /// against the mean of levels $0, \dots, c$ (each with weight `-1.0`).
    Helmert,
    /// Orthonormal discrete polynomial contrasts (R `contr.poly`) over equally spaced
    /// scores $s_r = r - (K - 1) / 2$.
    Poly,
}

impl Default for ContrastKind {
    fn default() -> Self {
        Self::Treatment { reference: 0 }
    }
}

impl fmt::Display for ContrastKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Treatment { reference } => write!(f, "Treatment(ref={reference})"),
            Self::Sum => write!(f, "Sum"),
            Self::Helmert => write!(f, "Helmert"),
            Self::Poly => write!(f, "Poly"),
        }
    }
}

/// Generate a categorical coding matrix of shape `(n_levels, ncols)`.
///
/// - When `full_rank == true`, returns the $K \times K$ identity indicator matrix $I_K$
///   (used for the first categorical factor when no intercept is present or when an
///   interaction lacks a marginal sub-term under Wilkinson–Rogers rules).
/// - When `full_rank == false`, returns the $K \times (K - 1)$ contrast matrix for `kind`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `n_levels == 0`, if `!full_rank && n_levels < 2`,
/// or if `ContrastKind::Treatment { reference }` has `reference >= n_levels`.
pub fn contrast_matrix(kind: ContrastKind, n_levels: usize, full_rank: bool) -> SoResult<Mat<f64>> {
    let (data, ncols) = contrast_table_row_major(kind, n_levels, full_rank)?;
    Ok(Mat::from_fn(n_levels, ncols, |r, c| data[r * ncols + c]))
}

/// Generate column names for a categorical factor encoded with `kind` and `full_rank`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `levels` is empty, if `!full_rank && levels.len() < 2`,
/// or if `Treatment { reference }` is out of bounds for `levels`.
pub fn contrast_column_names(
    var_name: &str,
    levels: &[String],
    kind: ContrastKind,
    full_rank: bool,
) -> SoResult<Vec<String>> {
    let k = levels.len();
    if k == 0 {
        return Err(SoError::InvalidInput(format!(
            "categorical variable `{var_name}` has 0 levels"
        )));
    }
    if full_rank {
        return Ok(levels
            .iter()
            .map(|lv| format!("{var_name}[{lv}]"))
            .collect());
    }
    if k < 2 {
        return Err(SoError::InvalidInput(format!(
            "categorical variable `{var_name}` requires at least 2 levels for reduced contrasts, got {k}"
        )));
    }
    match kind {
        ContrastKind::Treatment { reference } => {
            if reference >= k {
                return Err(SoError::InvalidInput(format!(
                    "treatment contrast reference index {reference} out of bounds for `{var_name}` ({k} levels)"
                )));
            }
            let mut names = Vec::with_capacity(k - 1);
            for (idx, lv) in levels.iter().enumerate() {
                if idx != reference {
                    names.push(format!("{var_name}[T.{lv}]"));
                }
            }
            Ok(names)
        }
        ContrastKind::Sum => Ok(levels[..k - 1]
            .iter()
            .map(|lv| format!("{var_name}[S.{lv}]"))
            .collect()),
        ContrastKind::Helmert => Ok((1..k).map(|idx| format!("{var_name}[H.{idx}]")).collect()),
        ContrastKind::Poly => {
            let mut names = Vec::with_capacity(k - 1);
            for deg in 1..k {
                let tag = match deg {
                    1 => ".L".to_owned(),
                    2 => ".Q".to_owned(),
                    3 => ".C".to_owned(),
                    d => format!("^{d}"),
                };
                names.push(format!("{var_name}[{tag}]"));
            }
            Ok(names)
        }
    }
}

/// Internal row-major `(data, ncols)` generator shared by matrix construction and materialization.
pub(crate) fn contrast_table_row_major(
    kind: ContrastKind,
    n_levels: usize,
    full_rank: bool,
) -> SoResult<(Vec<f64>, usize)> {
    if n_levels == 0 {
        return Err(SoError::InvalidInput(
            "categorical factor must have at least 1 level".to_owned(),
        ));
    }
    if full_rank {
        let mut data = vec![0.0_f64; n_levels * n_levels];
        for i in 0..n_levels {
            data[i * n_levels + i] = 1.0;
        }
        return Ok((data, n_levels));
    }
    if n_levels < 2 {
        return Err(SoError::InvalidInput(format!(
            "reduced contrast coding requires at least 2 levels, got {n_levels}"
        )));
    }
    let ncols = n_levels - 1;
    match kind {
        ContrastKind::Treatment { reference } => {
            if reference >= n_levels {
                return Err(SoError::InvalidInput(format!(
                    "treatment contrast reference index {reference} out of bounds for {n_levels} levels"
                )));
            }
            let mut data = vec![0.0_f64; n_levels * ncols];
            let mut col = 0usize;
            for row in 0..n_levels {
                if row == reference {
                    continue;
                }
                data[row * ncols + col] = 1.0;
                col += 1;
            }
            Ok((data, ncols))
        }
        ContrastKind::Sum => {
            let mut data = vec![0.0_f64; n_levels * ncols];
            for c in 0..ncols {
                data[c * ncols + c] = 1.0;
                data[(n_levels - 1) * ncols + c] = -1.0;
            }
            Ok((data, ncols))
        }
        ContrastKind::Helmert => {
            let mut data = vec![0.0_f64; n_levels * ncols];
            for c in 0..ncols {
                for r in 0..=c {
                    data[r * ncols + c] = -1.0;
                }
                data[(c + 1) * ncols + c] = (c + 1) as f64;
            }
            Ok((data, ncols))
        }
        ContrastKind::Poly => contr_poly_row_major(n_levels),
    }
}

/// Single pass of Modified Gram-Schmidt orthogonalization against `basis`, mapping
/// subnormal exact-replay dot underflow (`< 2^-1075`) on bounded vectors cleanly to `0.0`.
fn mgs_orthogonalize_pass(basis: &[Vec<f64>], v: &mut [f64]) -> SoResult<()> {
    for q in basis {
        let proj = match dot(q, v) {
            Ok(p) => p,
            Err(SoError::NumericalInstability(_))
                if inf_norm(q) <= 1e100 && inf_norm(v) <= 1e100 =>
            {
                0.0
            }
            Err(e) => return Err(e),
        };
        axpy(-proj, q, v)?;
    }
    Ok(())
}

/// Construct orthonormal discrete polynomial contrasts matching R `contr.poly(k)`.
///
/// Uses an Arnoldi-style recurrence (`v_d = s * q_{d-1}`) with twice-applied Modified
/// Gram-Schmidt orthogonalization so high-level factors never suffer Vandermonde overflow
/// or loss of orthogonality.
fn contr_poly_row_major(k: usize) -> SoResult<(Vec<f64>, usize)> {
    let ncols = k - 1;
    let mid = ((k - 1) as f64) * 0.5;
    let scores: Vec<f64> = (0..k).map(|i| (i as f64) - mid).collect();

    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(k);
    let inv_sqrt_k = 1.0 / (k as f64).sqrt();
    basis.push(vec![inv_sqrt_k; k]);

    for deg in 1..k {
        let prev = &basis[deg - 1];
        let mut v: Vec<f64> = prev
            .iter()
            .zip(scores.iter())
            .map(|(&p, &s)| p * s)
            .collect();

        // Two passes of Modified Gram-Schmidt ensure machine-precision orthogonality.
        for _ in 0..2 {
            mgs_orthogonalize_pass(&basis, &mut v)?;
        }

        let norm = l2_norm(&v);
        if !norm.is_finite() || norm <= 1e-14 {
            return Err(SoError::NumericalInstability(format!(
                "orthogonal polynomial contrast degree {deg} became degenerate for {k} levels"
            )));
        }
        scal(1.0 / norm, &mut v);
        // Canonical sign convention matching R `contr.poly`: positive value at the rightmost score.
        if v[k - 1] < 0.0 {
            scal(-1.0, &mut v);
        }
        basis.push(v);
    }

    let mut data = vec![0.0_f64; k * ncols];
    for (c, col_vec) in basis[1..].iter().enumerate() {
        for (r, &val) in col_vec.iter().enumerate() {
            data[r * ncols + c] = val;
        }
    }
    Ok((data, ncols))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn treatment_sum_helmert_match_r_exact() {
        // Treatment(ref=0) for K=4
        let t0 = contrast_matrix(ContrastKind::Treatment { reference: 0 }, 4, false).unwrap();
        assert_eq!(t0.shape(), (4, 3));
        for c in 0..3 {
            assert_eq!(t0[(0, c)], 0.0);
            assert_eq!(t0[(c + 1, c)], 1.0);
        }

        // Treatment(ref=2) for K=4
        let t2 = contrast_matrix(ContrastKind::Treatment { reference: 2 }, 4, false).unwrap();
        assert_eq!(t2[(0, 0)], 1.0);
        assert_eq!(t2[(1, 1)], 1.0);
        assert_eq!(t2[(2, 0)], 0.0);
        assert_eq!(t2[(2, 1)], 0.0);
        assert_eq!(t2[(2, 2)], 0.0);
        assert_eq!(t2[(3, 2)], 1.0);

        // Full-rank K x K identity
        let full = contrast_matrix(ContrastKind::Treatment { reference: 0 }, 3, true).unwrap();
        assert_eq!(full.shape(), (3, 3));
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(full[(i, j)], if i == j { 1.0 } else { 0.0 });
            }
        }

        // Sum coding for K=4
        let s = contrast_matrix(ContrastKind::Sum, 4, false).unwrap();
        assert_eq!(s.shape(), (4, 3));
        for c in 0..3 {
            let col_sum: f64 = (0..4).map(|r| s[(r, c)]).sum();
            assert!(col_sum.abs() < 1e-15);
            assert_eq!(s[(c, c)], 1.0);
            assert_eq!(s[(3, c)], -1.0);
        }

        // Helmert coding for K=4
        let h = contrast_matrix(ContrastKind::Helmert, 4, false).unwrap();
        assert_eq!(h.shape(), (4, 3));
        let expected = [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [0.0, 2.0, -1.0],
            [0.0, 0.0, 3.0],
        ];
        for (r, row) in expected.iter().enumerate() {
            for (c, &val) in row.iter().enumerate() {
                assert_eq!(h[(r, c)], val);
            }
        }
        // Columns are mutually orthogonal and zero-sum
        for c1 in 0..3 {
            let sum: f64 = (0..4).map(|r| h[(r, c1)]).sum();
            assert!(sum.abs() < 1e-15);
            for c2 in (c1 + 1)..3 {
                let dot: f64 = (0..4).map(|r| h[(r, c1)] * h[(r, c2)]).sum();
                assert!(dot.abs() < 1e-15);
            }
        }
    }

    #[test]
    fn poly_contrasts_are_orthonormal_and_match_r_contr_poly() {
        let p4 = contrast_matrix(ContrastKind::Poly, 4, false).unwrap();
        assert_eq!(p4.shape(), (4, 3));

        // Exact R contr.poly(4) values
        let inv_s20 = 1.0 / 20.0_f64.sqrt();
        let expected = [
            [-3.0 * inv_s20, 0.5, -inv_s20],
            [-inv_s20, -0.5, 3.0 * inv_s20],
            [inv_s20, -0.5, -3.0 * inv_s20],
            [3.0 * inv_s20, 0.5, inv_s20],
        ];
        for (r, row) in expected.iter().enumerate() {
            for (c, &val) in row.iter().enumerate() {
                assert!(
                    (p4[(r, c)] - val).abs() < 1e-14,
                    "mismatch at ({r}, {c}): got {}, expected {val}",
                    p4[(r, c)]
                );
            }
        }

        // Check high-K orthonormality (K = 12)
        let p12 = contrast_matrix(ContrastKind::Poly, 12, false).unwrap();
        assert_eq!(p12.shape(), (12, 11));
        for c1 in 0..11 {
            let mean: f64 = (0..12).map(|r| p12[(r, c1)]).sum();
            assert!(mean.abs() < 1e-13, "non-zero sum in col {c1}: {mean}");
            for c2 in 0..11 {
                let dot: f64 = (0..12).map(|r| p12[(r, c1)] * p12[(r, c2)]).sum();
                let target = if c1 == c2 { 1.0 } else { 0.0 };
                assert!(
                    (dot - target).abs() < 1e-13,
                    "gram({c1}, {c2}) = {dot}, expected {target}"
                );
            }
        }
    }

    #[test]
    fn contrast_validation_rejects_invalid_inputs() {
        assert!(matches!(
            contrast_matrix(ContrastKind::Sum, 0, true),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            contrast_matrix(ContrastKind::Sum, 1, false),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            contrast_matrix(ContrastKind::Treatment { reference: 3 }, 3, false),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn mgs_pass_512_subnormal_orthogonal_residual_maps_to_zero() {
        // Phase C #43 Finding #2: len = 512 with q · v = 1e-340 (< 2^-1075) must map to 0.0.
        let mut q = vec![0.0_f64; 512];
        q[0] = 1e-170;
        q[1] = 1.0;
        let mut v = vec![0.0_f64; 512];
        v[0] = 1e-170;
        v[2] = 1.0;
        mgs_orthogonalize_pass(&[q], &mut v).unwrap();
        assert_eq!(v[0], 1e-170);
        assert_eq!(v[1], 0.0);
        assert_eq!(v[2], 1.0);
    }
}
