//! Random-effects Principal Component Analysis (`rePCA`, matching `lme4::rePCA` and
//! `MixedModels.jl`) for boundary-singularity diagnostics on [`crate::mixed::LmmFit`] and
//! [`crate::mixed::GlmmFit`].

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult};
use so_linalg::{MatRef, SvdSolver, validate_finite_mat};

/// Default relative singular-value threshold matching `lme4::isSingular(tol = 1e-4)`.
pub const DEFAULT_REPCA_TOL: f64 = 1e-4;

/// Principal-component spectrum and singularity report of a fitted random-effects covariance factor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RePcaReport {
    /// Descending singular values $\varsigma_1 \ge \dots \ge \varsigma_q \ge 0$ of the
    /// random-effects covariance factor $\Lambda$ (zero-padded to length $q$ for reduced-rank fits).
    pub singular_values: Vec<f64>,
    /// Component standard deviations (identical to `singular_values`, matching `lme4::rePCA`).
    pub sdev: Vec<f64>,
    /// Proportion of random-effect variance explained by each principal component ($\varsigma_j^2 / \sum \varsigma_m^2$).
    pub prop_variance: Vec<f64>,
    /// Cumulative proportion of variance explained (clamped to `[0.0, 1.0]`).
    pub cum_variance: Vec<f64>,
    /// Effective numerical rank counting components exceeding `tol * singular_values[0].max(1.0)`
    /// (`0` if `singular_values[0] <= tol`).
    pub effective_rank: usize,
    /// `true` iff `effective_rank < q` (fitted random-effects covariance lies on the singular boundary).
    pub is_singular: bool,
    /// Tolerance used to determine `effective_rank` and `is_singular`.
    pub tol: f64,
}

/// Compute [`RePcaReport`] from a random-effects covariance factor $\Lambda \in \mathbb{R}^{q \times d}$
/// via thin SVD (`SvdSolver::factor_thin`).
///
/// # Errors
///
/// Returns [`SoError`] if `lambda` is empty, non-finite, `tol` is invalid, or SVD fails.
pub fn compute_re_pca(lambda: MatRef<'_, f64>, tol: f64) -> SoResult<RePcaReport> {
    let q = lambda.nrows();
    let d = lambda.ncols();
    if q == 0 || d == 0 {
        return Err(SoError::InvalidInput(format!(
            "compute_re_pca requires non-empty factor matrix, got {q}x{d}"
        )));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "compute_re_pca tol must be finite and non-negative, got {tol}"
        )));
    }
    validate_finite_mat("lambda", lambda)?;

    let svd = SvdSolver::factor_thin(lambda)?;
    let raw = svd.singular_values();
    let mut singular_values = vec![0.0_f64; q];
    for (dst, &s) in singular_values.iter_mut().zip(raw.iter()) {
        *dst = s.max(0.0);
    }
    let sdev = singular_values.clone();

    let total_var: f64 = singular_values.iter().map(|&s| s * s).sum();
    let mut prop_variance = vec![0.0_f64; q];
    let mut cum_variance = vec![0.0_f64; q];
    let mut running = 0.0_f64;
    for (j, &s) in singular_values.iter().enumerate() {
        let p = if total_var > 0.0 {
            (s * s) / total_var
        } else {
            0.0
        };
        prop_variance[j] = p;
        running = (running + p).min(1.0);
        cum_variance[j] = running;
    }

    let s0 = singular_values[0];
    let effective_rank = if s0 <= tol {
        0
    } else {
        let thresh = tol * s0.max(1.0);
        singular_values.iter().filter(|&&s| s > thresh).count()
    };
    let is_singular = effective_rank < q;

    Ok(RePcaReport {
        singular_values,
        sdev,
        prop_variance,
        cum_variance,
        effective_rank,
        is_singular,
        tol,
    })
}
