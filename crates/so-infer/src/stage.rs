//! Multi-stage first-order upstream response protocol ([`StageIdentity`],
//! [`UpstreamPullback`], and [`GeneratedColumn`]).
//!
//! Keeps `so-infer` completely model-agnostic while allowing independent domain crates
//! (such as `so-reg` and `so-stats`, or external Rust consumers) to exchange generated
//! predictions/columns and propagate row-wise downstream sensitivities back to root-aligned
//! upstream unit contributions without materializing $N \times N$ prediction Jacobians.

use std::fmt;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use so_autodiff::{Dual, HyperDual};
use so_core::{
    ConfigBuilder, SoError, SoResult, VcovKind, WeightKind, validate_finite_slice,
    validate_positive,
};
use so_linalg::{
    EquilibratedCholesky, EquilibratedLu, Mat, MatRef, Par, SvdSolver, SymEigSolver,
    col_ref_from_slice, col_to_vec, compensated_dot, compensated_gemv_into,
    compensated_gemv_t_into, dd_add_with_err, frobenius_norm, inf_norm, l2_norm, mat_max_abs,
    mat_mul, max_asymmetry, neumaier_sum, symmetrize, two_prod, validate_finite_mat,
};
use so_special::NeumaierSum;

use crate::estimate::Estimate;
use crate::infer::{Inference, InferenceRequest};
use crate::joint::EstimateVec;
use crate::post::HypothesisTarget;
use crate::sample::Rows;

/// Opaque shared identity handle for an upstream fitted stage.
///
/// Cloning is $O(1)$ and preserves identity so multiple downstream branches sharing one
/// fitted upstream stage deduplicate their upstream provenance in [`crate::Explanation::leaves`]
/// while still accumulating every numerical contribution path and preserving the strictest
/// CR0 restriction across queried directions.
#[derive(Clone)]
pub struct StageIdentity {
    pub(crate) token: Arc<()>,
}

impl Default for StageIdentity {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for StageIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StageIdentity").finish_non_exhaustive()
    }
}

impl StageIdentity {
    /// Allocate a fresh unique upstream stage identity token.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            token: Arc::new(()),
        }
    }

    /// Return `true` if `self` and `other` identify the exact same fitted upstream stage.
    #[inline]
    #[must_use]
    pub fn same_stage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.token, &other.token)
    }
}

/// Model-agnostic reverse-mode pullback capability for a generated column aligned to [`Rows`].
///
/// Any upstream domain estimator (for example, `so-reg`'s full-rank OLS stage, a future
/// canonical GLM, or a third-party estimator) implements this trait to project row-wise
/// downstream sensitivities $\alpha_i = \partial \hat{q} / \partial p_i$ back into a
/// zero-value root-aligned upstream contribution [`Estimate`] carrying the upstream stage's
/// shared [`StageIdentity`], declared support $F$, and any direction-specific CR0 restriction.
pub trait UpstreamPullback: Send + Sync {
    /// Pull back row-wise prediction sensitivities `adjoint` (in the generated column's exact
    /// local row order) into a zero-value upstream contribution [`Estimate`] on the same root.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `adjoint` has invalid dimensions, non-finite entries, or if
    /// projecting along the induced upstream direction overflows or fails numerically.
    fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate>;
}

/// Validated generated numeric column aligned to [`Rows`] with first-order upstream pullback.
///
/// Cloning is $O(1)$ (`Arc` handles). Keeping the numeric predictions and their upstream
/// pullback bound together prevents downstream estimators from silently dropping upstream
/// parameter uncertainty or misaligning local row order.
#[derive(Clone)]
pub struct GeneratedColumn {
    rows: Rows,
    values: Arc<[f64]>,
    values_lo: Option<Arc<[f64]>>,
    err_bound: f64,
    label: Arc<str>,
    pullback: Arc<dyn UpstreamPullback>,
}

impl fmt::Debug for GeneratedColumn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeneratedColumn")
            .field("label", &self.label())
            .field("len", &self.len())
            .field("n_root", &self.rows.n_root())
            .field("has_values_lo", &self.values_lo.is_some())
            .field("err_bound", &self.err_bound)
            .finish()
    }
}

impl GeneratedColumn {
    /// Construct a validated [`GeneratedColumn`] aligned to `rows`.
    ///
    /// Uses the zero-allocation single-limb fast path (`values_lo = None`, `err_bound = 0.0`).
    /// Producers that compute exact shifted or two-part row predictions should use
    /// [`GeneratedColumn::new_two_part`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `values.len() != rows.len()`, or
    /// [`SoError::NonFiniteInput`] if any entry in `values` is non-finite.
    pub fn new(
        rows: Rows,
        values: Vec<f64>,
        label: impl Into<String>,
        pullback: Arc<dyn UpstreamPullback>,
    ) -> SoResult<Self> {
        let expected = rows.len();
        if values.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "GeneratedColumn::new values".to_owned(),
                expected,
                actual: values.len(),
            });
        }
        validate_finite_slice("GeneratedColumn values", &values)?;
        Ok(Self {
            rows,
            values: Arc::from(values),
            values_lo: None,
            err_bound: 0.0,
            label: Arc::from(label.into()),
            pullback,
        })
    }

    /// Construct a validated [`GeneratedColumn`] carrying optional per-row two-part low limbs
    /// `values_lo` and a non-negative per-row scalar precision bound `err_bound`.
    ///
    /// When `values_lo` is `Some`, each `(values[i], values_lo[i])` pair is normalized via
    /// error-free two-part addition so `values[i]` holds the rounded `f64` prediction and
    /// `values_lo[i]` retains only sub-ULP residual bits; if every normalized low limb is
    /// exact `0.0`, `values_lo` is dropped to `None` with zero retained low-limb storage.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `values` or `values_lo` length differs from
    /// `rows.len()`, [`SoError::NonFiniteInput`] if any value, low limb, or `err_bound` is
    /// non-finite, [`SoError::InvalidInput`] if `err_bound < 0.0`, or
    /// [`SoError::NumericalInstability`] if normalizing any two-part entry overflows.
    pub fn new_two_part(
        rows: Rows,
        mut values: Vec<f64>,
        values_lo: Option<Vec<f64>>,
        err_bound: f64,
        label: impl Into<String>,
        pullback: Arc<dyn UpstreamPullback>,
    ) -> SoResult<Self> {
        let expected = rows.len();
        if values.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "GeneratedColumn::new_two_part values".to_owned(),
                expected,
                actual: values.len(),
            });
        }
        validate_finite_slice("GeneratedColumn values", &values)?;
        if !err_bound.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "GeneratedColumn err_bound".to_owned(),
                index: 0,
            });
        }
        if err_bound < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "GeneratedColumn::new_two_part: err_bound must be non-negative, got {err_bound}"
            )));
        }

        let mut total_err = err_bound;
        let norm_lo = if let Some(mut lo) = values_lo {
            if lo.len() != expected {
                return Err(SoError::DimensionMismatch {
                    context: "GeneratedColumn::new_two_part values_lo".to_owned(),
                    expected,
                    actual: lo.len(),
                });
            }
            validate_finite_slice("GeneratedColumn values_lo", &lo)?;
            let mut any_nonzero = false;
            let mut max_step_err = 0.0_f64;
            for (v_hi, v_lo) in values.iter_mut().zip(lo.iter_mut()) {
                if *v_lo != 0.0 {
                    let ((nhi, nlo), step_err) = dd_add_with_err(*v_hi, *v_lo, 0.0, 0.0)?;
                    *v_hi = nhi;
                    *v_lo = nlo;
                    if nlo != 0.0 {
                        any_nonzero = true;
                    }
                    max_step_err = max_step_err.max(step_err);
                }
            }
            total_err += max_step_err;
            if !total_err.is_finite() {
                return Err(SoError::NumericalInstability(
                    "GeneratedColumn::new_two_part: error bound overflowed".to_owned(),
                ));
            }
            any_nonzero.then(|| Arc::<[f64]>::from(lo))
        } else {
            None
        };

        Ok(Self {
            rows,
            values: Arc::from(values),
            values_lo: norm_lo,
            err_bound: total_err,
            label: Arc::from(label.into()),
            pullback,
        })
    }

    /// Return the row selection and local ordering handle aligned to [`Self::values`].
    #[inline]
    #[must_use]
    pub fn rows(&self) -> &Rows {
        &self.rows
    }

    /// Return the validated finite generated predictions in local `rows` order.
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Return the optional per-row signed low-order prediction limbs aligned to [`Self::values`],
    /// or `None` when every prediction is exact in a single `f64` limb.
    #[inline]
    #[must_use]
    pub fn values_lo(&self) -> Option<&[f64]> {
        self.values_lo.as_deref()
    }

    /// Return the non-negative upper bound on residual per-row scalar prediction error beyond
    /// `(values[i], values_lo[i])`.
    #[inline]
    #[must_use]
    pub fn err_bound(&self) -> f64 {
        self.err_bound
    }

    /// Return the number of generated entries (`== self.rows().len()`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Return `true` if this generated column has zero entries.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Return the descriptive label for this generated column.
    #[inline]
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Pull back row-wise downstream sensitivities `adjoint` ($\alpha_i = \partial \hat{q}/\partial p_i$,
    /// in local [`Self::rows`] order) into a validated zero-value upstream contribution [`Estimate`].
    ///
    /// Post-validates that the returned [`Estimate`] belongs to the exact same root [`crate::Sample`]
    /// and carries an exact zero point estimate so misbehaving upstream implementations cannot
    /// silently inject cross-root data or alter downstream point estimates.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `adjoint.len() != self.len()`,
    /// [`SoError::NonFiniteInput`] if any entry of `adjoint` is non-finite,
    /// [`SoError::InvalidInput`] if the upstream pullback violates root or zero-value invariants,
    /// or propagates errors from [`UpstreamPullback::pullback`].
    pub fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate> {
        let expected = self.values.len();
        if adjoint.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "GeneratedColumn::pullback adjoint".to_owned(),
                expected,
                actual: adjoint.len(),
            });
        }
        validate_finite_slice("GeneratedColumn::pullback adjoint", adjoint)?;

        let upstream = self.pullback.pullback(adjoint)?;
        if !upstream.same_root_rows(&self.rows) {
            return Err(SoError::InvalidInput(
                "GeneratedColumn::pullback: upstream contribution does not belong to the same root Sample"
                    .to_owned(),
            ));
        }
        if !upstream.has_exact_zero_point_value() {
            return Err(SoError::InvalidInput(
                "GeneratedColumn::pullback: upstream pullback must carry an exact zero point value"
                    .to_owned(),
            ));
        }
        Ok(upstream.mark_upstream_pullback())
    }
}

// ============================================================================
// Universal `so-autodiff`-Backed M-/Z-Estimation Stage (`MStage`)
// ============================================================================

/// Configuration for [`MStage`] fitting, bread factorization, and stationarity checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MStageConfig {
    /// Maximum spectral-damped Newton iterations in [`MStage::fit`] (default `100`).
    pub max_iter: usize,
    /// Root-scaled score infinity-norm convergence tolerance $\|g\|_\infty / \sqrt{m} \le \text{grad\_tol}$ (default `1e-10`).
    pub grad_tol: f64,
    /// Relative step infinity-norm convergence tolerance $\|\Delta\theta\|_\infty \le \text{step\_tol}(1 + \|\theta\|_\infty)$ (default `1e-9`).
    pub step_tol: f64,
    /// Stationarity tolerance $\max_j |\sum_i \psi_{ij}| / \sqrt{m} \le \text{stationarity\_tol}$ verified at stage construction (default `1e-6`).
    pub stationarity_tol: f64,
    /// Optional parameter names (length $p$; defaults to `["theta0", "theta1", ...]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param_names: Option<Vec<String>>,
}

impl Default for MStageConfig {
    fn default() -> Self {
        Self {
            max_iter: 100,
            grad_tol: 1e-10,
            step_tol: 1e-9,
            stationarity_tol: 1e-6,
            param_names: None,
        }
    }
}

impl MStageConfig {
    /// Start a fluent [`MStageBuilder`] initialized with defaults.
    #[inline]
    #[must_use]
    pub fn builder() -> MStageBuilder {
        MStageBuilder::default()
    }

    /// Validate all configuration tolerances and iteration limits.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid settings.
    pub fn validate(&self) -> SoResult<()> {
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "MStageConfig::max_iter must be >= 1".to_owned(),
            ));
        }
        validate_positive("MStageConfig::grad_tol", self.grad_tol)?;
        validate_positive("MStageConfig::step_tol", self.step_tol)?;
        validate_positive("MStageConfig::stationarity_tol", self.stationarity_tol)?;
        Ok(())
    }
}

/// Fluent builder for [`MStageConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MStageBuilder {
    config: MStageConfig,
}

impl MStageBuilder {
    /// Set maximum damped Newton iterations.
    #[inline]
    #[must_use]
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.config.max_iter = max_iter;
        self
    }

    /// Set score convergence tolerance.
    #[inline]
    #[must_use]
    pub fn with_grad_tol(mut self, grad_tol: f64) -> Self {
        self.config.grad_tol = grad_tol;
        self
    }

    /// Set step convergence tolerance.
    #[inline]
    #[must_use]
    pub fn with_step_tol(mut self, step_tol: f64) -> Self {
        self.config.step_tol = step_tol;
        self
    }

    /// Set stationarity verification tolerance.
    #[inline]
    #[must_use]
    pub fn with_stationarity_tol(mut self, stationarity_tol: f64) -> Self {
        self.config.stationarity_tol = stationarity_tol;
        self
    }

    /// Set explicit parameter names (length $p$).
    #[inline]
    #[must_use]
    pub fn with_param_names(mut self, param_names: Vec<String>) -> Self {
        self.config.param_names = Some(param_names);
        self
    }
}

impl ConfigBuilder for MStageBuilder {
    type Config = MStageConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

enum MBreadFactor {
    SymmetricSpd(Box<EquilibratedCholesky>),
    GeneralLu(Box<EquilibratedLu>),
}

impl MBreadFactor {
    /// Solve $H^\top v = g$ cleanly for $v \in \mathbb{R}^p$.
    fn solve_transpose(&self, g: &[f64]) -> SoResult<Vec<f64>> {
        let p = g.len();
        let sol = match self {
            Self::SymmetricSpd(chol) => col_to_vec(chol.solve(col_ref_from_slice(g))?.as_ref()),
            Self::GeneralLu(lu) => {
                let rhs = Mat::from_fn(p, 1, |i, _| g[i]);
                let x = lu.solve_mat(rhs.as_ref())?;
                (0..p).map(|i| x[(i, 0)]).collect()
            }
        };
        for (j, &v) in sol.iter().enumerate() {
            if !v.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "MStage bread solve produced non-finite coordinate at index {j}"
                )));
            }
        }
        Ok(sol)
    }

    /// Compute $H^{-1}$ ($p \times p$) for one-time cluster leverage pre-screening.
    fn inverse_h(&self) -> SoResult<Mat<f64>> {
        match self {
            Self::SymmetricSpd(chol) => chol.inverse(),
            Self::GeneralLu(lu) => {
                // `lu` factors H^T, so (H^T)^{-1} transposed is H^{-1}.
                let ht_inv = lu.inverse()?;
                let p = ht_inv.nrows();
                Ok(Mat::from_fn(p, p, |i, j| ht_inv[(j, i)]))
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MLocoOutcome {
    Estimable,
    StructuralDependence(String),
    NumericalUncertainty(String),
}

struct MLocoCandidate {
    /// Left singular vectors $U$ ($p \times p$) of column-equilibrated $H_{-c}^\top$.
    u: Mat<f64>,
    rank_lo: usize,
    rank_hi: usize,
    /// Per-row scaling weights `row_scales` applied when forming equilibrated $H_{-c}^\top$
    /// (here left-side identity; columns of $H_{-c}^\top$ are equilibrated, so range is unchanged).
    is_zero: bool,
}

/// Generalized $O(p^3)$ leave-one-cluster-out (LOCO) Hessian rank guard for `MStage`.
struct MLocoState {
    axis_name: &'static str,
    candidates: Vec<MLocoCandidate>,
    base_uncertainty: Option<String>,
}

impl MLocoState {
    fn build(
        axis_name: &'static str,
        hessian: MatRef<'_, f64>,
        h_inv: MatRef<'_, f64>,
        unit_hessians: &[Mat<f64>],
        root_n_clusters: usize,
        cluster_codes: impl ExactSizeIterator<Item = usize>,
    ) -> SoResult<Option<Self>> {
        let p = hessian.nrows();
        let m = unit_hessians.len();
        let codes: Vec<usize> = cluster_codes.collect();
        if codes.len() != m {
            return Err(SoError::DimensionMismatch {
                context: format!("MStage LOCO {axis_name} cluster codes"),
                expected: m,
                actual: codes.len(),
            });
        }

        let mut active_counts = vec![0usize; root_n_clusters];
        for &c in &codes {
            if let Some(slot) = active_counts.get_mut(c) {
                *slot += 1;
            }
        }
        let n_active = active_counts.iter().filter(|&&cnt| cnt > 0).count();
        if n_active < 2 {
            return Ok(None);
        }

        let mut cluster_h: Vec<Option<Mat<f64>>> = vec![None; root_n_clusters];
        for (i, &c) in codes.iter().enumerate() {
            let mat = cluster_h[c].get_or_insert_with(|| Mat::<f64>::zeros(p, p));
            let hi = &unit_hessians[i];
            for r in 0..p {
                for col in 0..p {
                    mat[(r, col)] += hi[(r, col)];
                }
            }
        }

        // Precompute full-sample column norms of H^T (equivalently row norms of H).
        // Equilibrating H_{-c}^T by full-sample column norms preserves range(H_{-c}^T)
        // without amplifying near-zero collapsed columns into spurious unit directions.
        let mut full_col_norms = vec![0.0_f64; p];
        for (col, slot) in full_col_norms.iter_mut().enumerate() {
            let mut sum_sq = 0.0_f64;
            for r in 0..p {
                let v = hessian[(col, r)];
                sum_sq += v * v;
            }
            let cn = sum_sq.sqrt();
            *slot = if cn.is_finite() && cn > 0.0 { cn } else { 1.0 };
        }

        let mut candidates = Vec::new();
        let mut base_uncertainty: Option<String> = None;
        let base_rel = (p.max(1) as f64) * f64::EPSILON;

        for (c, hc_opt) in cluster_h.iter().enumerate() {
            let Some(hc) = hc_opt else {
                continue;
            };
            let prod = mat_mul(h_inv, hc.as_ref())?;
            let lev_f = frobenius_norm(prod.as_ref())?;
            if !lev_f.is_finite() {
                base_uncertainty.get_or_insert_with(|| {
                    format!("MStage {axis_name} cluster {c} Hessian leverage overflowed")
                });
                continue;
            }
            if lev_f < 0.5 {
                continue;
            }

            // Form H_{-c}^T = (sum_{c' != c} H_{c'})^T directly by summation (avoiding
            // floating-point cancellation from H - H_c) and equilibrate by full-sample norms.
            let mut h_minus_t = Mat::<f64>::zeros(p, p);
            for (other_c, other_opt) in cluster_h.iter().enumerate() {
                if other_c == c {
                    continue;
                }
                let Some(ho) = other_opt else {
                    continue;
                };
                for r in 0..p {
                    for col in 0..p {
                        h_minus_t[(r, col)] += ho[(col, r)];
                    }
                }
            }
            let mut max_entry = 0.0_f64;
            let mut non_finite = false;
            for col in 0..p {
                let cn = full_col_norms[col];
                for r in 0..p {
                    let v = h_minus_t[(r, col)] / cn;
                    if !v.is_finite() {
                        non_finite = true;
                        break;
                    }
                    h_minus_t[(r, col)] = v;
                    let av = v.abs();
                    if av > max_entry {
                        max_entry = av;
                    }
                }
                if non_finite {
                    break;
                }
            }
            if non_finite {
                base_uncertainty.get_or_insert_with(|| {
                    format!("MStage {axis_name} leave-one-cluster-out Hessian non-finite")
                });
                continue;
            }
            if max_entry == 0.0 {
                candidates.push(MLocoCandidate {
                    u: Mat::<f64>::zeros(p, p),
                    rank_lo: 0,
                    rank_hi: 0,
                    is_zero: true,
                });
                continue;
            }

            match SvdSolver::factor_thin_with_par(h_minus_t.as_ref(), Par::Seq) {
                Ok(svd) => {
                    let s = svd.singular_values();
                    let s_max = s.first().copied().unwrap_or(0.0);
                    let s_ref = s_max.max(1.0);
                    let tol_lo = base_rel * s_ref;
                    let tol_hi = (1e3 * base_rel) * s_ref;
                    let rank_lo = if s_max > 0.0 {
                        s.iter().filter(|&&sv| sv > tol_lo).count()
                    } else {
                        0
                    };
                    let rank_hi = if s_max > 0.0 {
                        s.iter().filter(|&&sv| sv > tol_hi).count()
                    } else {
                        0
                    };
                    candidates.push(MLocoCandidate {
                        u: svd.u().to_owned_mat(),
                        rank_lo,
                        rank_hi,
                        is_zero: false,
                    });
                }
                Err(err) => {
                    base_uncertainty.get_or_insert_with(|| {
                        format!("MStage {axis_name} leave-one-cluster-out SVD failed: {err}")
                    });
                }
            }
        }

        if candidates.is_empty() && base_uncertainty.is_none() {
            Ok(None)
        } else {
            Ok(Some(Self {
                axis_name,
                candidates,
                base_uncertainty,
            }))
        }
    }

    fn check_contrast(&self, g: &[f64]) -> MLocoOutcome {
        const DIST_IN_RANGE_MAX: f64 = 1e-10;
        const DIST_OUT_RANGE_MIN: f64 = 1e-6;

        let g_max = inf_norm(g);
        if g_max == 0.0 {
            return MLocoOutcome::Estimable;
        }
        if !g_max.is_finite() {
            return MLocoOutcome::NumericalUncertainty(format!(
                "MStage {} contrast direction magnitude is non-finite during LOCO check",
                self.axis_name
            ));
        }
        let p = g.len();
        let g_scaled: Vec<f64> = g.iter().map(|&v| v / g_max).collect();
        let g_norm = l2_norm(&g_scaled);
        if !g_norm.is_finite() || g_norm <= 0.0 {
            return MLocoOutcome::NumericalUncertainty(format!(
                "MStage {} contrast direction norm could not be normalized during LOCO check",
                self.axis_name
            ));
        }
        let g_unit: Vec<f64> = g_scaled.iter().map(|&v| v / g_norm).collect();

        let mut first_uncertainty = self.base_uncertainty.clone();

        for cand in &self.candidates {
            if cand.is_zero {
                return MLocoOutcome::StructuralDependence(format!(
                    "MStage {} contrast depends on a single cluster (leave-one-cluster-out Hessian vanishes)",
                    self.axis_name
                ));
            }
            let dist_lo = range_orthogonal_distance(&cand.u, cand.rank_lo, &g_unit);
            let dist_hi = range_orthogonal_distance(&cand.u, cand.rank_hi, &g_unit);

            if dist_lo >= DIST_OUT_RANGE_MIN && dist_hi >= DIST_OUT_RANGE_MIN {
                return MLocoOutcome::StructuralDependence(format!(
                    "MStage {} contrast direction is not estimable when one cluster is removed (single-cluster structural dependence)",
                    self.axis_name
                ));
            }
            if dist_lo <= DIST_IN_RANGE_MAX
                && dist_hi <= DIST_IN_RANGE_MAX
                && cand.rank_lo == cand.rank_hi
                && cand.rank_lo == p
            {
                continue;
            }
            if dist_lo <= DIST_IN_RANGE_MAX && dist_hi <= DIST_IN_RANGE_MAX {
                continue;
            }
            first_uncertainty.get_or_insert_with(|| {
                format!(
                    "MStage {} leave-one-cluster-out contrast estimability is numerically ambiguous (orthogonal distances {dist_lo:.3e}, {dist_hi:.3e})",
                    self.axis_name
                )
            });
        }

        if let Some(reason) = first_uncertainty {
            MLocoOutcome::NumericalUncertainty(reason)
        } else {
            MLocoOutcome::Estimable
        }
    }
}

/// Compute $\|(I - U_{:, 0..r} U_{:, 0..r}^\top) g_{\text{unit}}\|_2$ by projecting out the
/// `rank` active left singular vectors $U_{:, 0..r}$ (never reading zero-singular-value columns
/// `r..p` which thin SVD implementations may leave zero-filled).
fn range_orthogonal_distance(u: &Mat<f64>, rank: usize, g_unit: &[f64]) -> f64 {
    let p = u.nrows();
    if rank >= p {
        return 0.0;
    }
    if rank == 0 {
        return l2_norm(g_unit);
    }
    let mut resid = g_unit.to_vec();
    for col in 0..rank {
        let mut dot = 0.0_f64;
        for (i, &ri) in resid.iter().enumerate() {
            dot += u[(i, col)] * ri;
        }
        for (i, ri) in resid.iter_mut().enumerate() {
            *ri -= dot * u[(i, col)];
        }
    }
    l2_norm(&resid)
}

fn attach_m_loco_restrictions(
    mut est: Estimate,
    loco1: Option<&MLocoState>,
    loco2: Option<&MLocoState>,
    g: &[f64],
) -> SoResult<Estimate> {
    if let Some(l1) = loco1 {
        match l1.check_contrast(g) {
            MLocoOutcome::Estimable => {}
            MLocoOutcome::StructuralDependence(reason) => {
                est = est.with_cr0_restriction(reason, 1)?;
            }
            MLocoOutcome::NumericalUncertainty(reason) => {
                est = est.with_cr0_numerical_uncertainty(reason)?;
            }
        }
    }
    if let Some(l2) = loco2 {
        match l2.check_contrast(g) {
            MLocoOutcome::Estimable => {}
            MLocoOutcome::StructuralDependence(reason) => {
                est = est.with_second_cr0_restriction(reason, 1)?;
            }
            MLocoOutcome::NumericalUncertainty(reason) => {
                est = est.with_second_cr0_numerical_uncertainty(reason)?;
            }
        }
    }
    Ok(est)
}

struct MStageInner {
    stage_id: StageIdentity,
    fit_rows: Rows,
    label: String,
    n_params: usize,
    param_names: Vec<String>,
    params: Box<[f64]>,
    scores: Mat<f64>,
    bread: MBreadFactor,
    loco1: Option<MLocoState>,
    loco2: Option<MLocoState>,
    vcov_hc0: OnceLock<SoResult<Mat<f64>>>,
}

impl MStageInner {
    fn contrast_contributions(&self, g: &[f64], caller: &str) -> SoResult<Vec<f64>> {
        let m = self.scores.nrows();
        let v = self.bread.solve_transpose(g)?;
        let mut out = vec![0.0_f64; m];
        compensated_gemv_into(0.0, &mut out, 1.0, self.scores.as_ref(), &v)?;
        for (i, &ci) in out.iter().enumerate() {
            if !ci.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "{caller}: non-finite contribution at local index {i}"
                )));
            }
        }
        Ok(out)
    }

    fn pullback_contrast(&self, g: &[f64]) -> SoResult<Estimate> {
        let signed = self.contrast_contributions(g, "MStage::pullback")?;
        let est =
            Estimate::from_upstream_pullback(&self.fit_rows, &self.stage_id, &signed, &self.label)?;
        attach_m_loco_restrictions(est, self.loco1.as_ref(), self.loco2.as_ref(), g)
    }

    fn contrast_center(&self, c: &[f64], caller: &str) -> SoResult<(f64, f64, f64)> {
        let mut acc_hi = 0.0_f64;
        let mut acc_lo = 0.0_f64;
        let mut val_err = 0.0_f64;
        for (j, (&cj, &tj)) in c.iter().zip(self.params.iter()).enumerate() {
            if cj == 0.0 || tj == 0.0 {
                continue;
            }
            let (p_hi, p_lo) = two_prod(cj, tj);
            if !p_hi.is_finite() || !p_lo.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "{caller}: non-finite contrast product at index {j}"
                )));
            }
            let ((n_hi, n_lo), e_a) = dd_add_with_err(acc_hi, acc_lo, p_hi, p_lo)?;
            acc_hi = n_hi;
            acc_lo = n_lo;
            val_err += e_a;
        }
        if !acc_hi.is_finite() || !acc_lo.is_finite() || !val_err.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "{caller}: non-finite contrast center"
            )));
        }
        Ok((acc_hi, acc_lo, val_err))
    }

    fn estimate_contrast_labeled(
        &self,
        c: &[f64],
        center: (f64, f64, f64),
        est_label: String,
        caller: &str,
    ) -> SoResult<Estimate> {
        let signed = self.contrast_contributions(c, caller)?;
        let est = Estimate::from_stage_contributions_two_part(
            &self.fit_rows,
            &self.stage_id,
            &self.label,
            center.0,
            center.1,
            center.2,
            &signed,
            est_label,
        )?;
        attach_m_loco_restrictions(est, self.loco1.as_ref(), self.loco2.as_ref(), c)
    }

    fn vcov_hc0(&self) -> SoResult<MatRef<'_, f64>> {
        self.vcov_hc0
            .get_or_init(|| {
                let p = self.n_params;
                let mut cols = Vec::with_capacity(p);
                let mut e = vec![0.0_f64; p];
                for j in 0..p {
                    e.fill(0.0);
                    e[j] = 1.0;
                    cols.push(self.contrast_contributions(&e, "MStage::vcov_hc0")?);
                }
                let mut vcov = Mat::<f64>::zeros(p, p);
                for j in 0..p {
                    for k in j..p {
                        let v = compensated_dot(&cols[j], &cols[k])?;
                        vcov[(j, k)] = v;
                        vcov[(k, j)] = v;
                    }
                }
                symmetrize(&mut vcov)?;
                Ok(vcov)
            })
            .as_ref()
            .map(Mat::as_ref)
            .map_err(Clone::clone)
    }
}

struct MPullback {
    stage: Arc<MStageInner>,
    jacobian: Mat<f64>,
}

impl UpstreamPullback for MPullback {
    fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate> {
        let m_eval = self.jacobian.nrows();
        let p = self.jacobian.ncols();
        if adjoint.len() != m_eval {
            return Err(SoError::DimensionMismatch {
                context: "MStage::pullback adjoint".to_owned(),
                expected: m_eval,
                actual: adjoint.len(),
            });
        }
        validate_finite_slice("adjoint", adjoint)?;
        let mut g = vec![0.0_f64; p];
        compensated_gemv_t_into(0.0, &mut g, 1.0, self.jacobian.as_ref(), adjoint)?;
        self.stage.pullback_contrast(&g)
    }
}

/// Generic `so-autodiff`-backed M-/Z-estimation Stage-1 provider supporting arbitrary smooth
/// loss functions (`HyperDual` exact observed Hessian), asymmetric estimating equations (`Dual`
/// score Jacobian), or pre-computed `(scores, hessian)` matrices.
///
/// Cloning is $O(1)$ (`Arc` handle) and preserves [`StageIdentity`] across downstream branches.
#[derive(Clone)]
pub struct MStage {
    inner: Arc<MStageInner>,
}

impl fmt::Debug for MStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MStage")
            .field("label", &self.label())
            .field("n_fit", &self.inner.fit_rows.len())
            .field("n_params", &self.inner.n_params)
            .finish()
    }
}

fn eval_loss_scalar<F>(m: usize, theta: &[f64], loss_fn: &F) -> SoResult<f64>
where
    F: Fn(usize, &[HyperDual]) -> SoResult<HyperDual>,
{
    let hd_theta: Vec<HyperDual> = theta.iter().map(|&v| HyperDual::constant(v)).collect();
    let mut acc = NeumaierSum::new();
    for i in 0..m {
        let y = loss_fn(i, &hd_theta)?;
        if !y.val.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "MStage::fit: non-finite loss value at unit {i}"
            )));
        }
        acc.add(y.val);
    }
    let total = acc.sum();
    if !total.is_finite() {
        return Err(SoError::NumericalInstability(
            "MStage::fit: total loss overflowed to non-finite value".to_owned(),
        ));
    }
    Ok(total)
}

#[allow(
    clippy::type_complexity,
    reason = "internal helper bundling exact loss, gradient, Hessian, optional unit scores, and optional unit Hessians"
)]
fn eval_loss_vgh<F>(
    m: usize,
    theta: &[f64],
    loss_fn: &F,
    collect_scores: bool,
    collect_unit_hessians: bool,
) -> SoResult<(
    f64,
    Vec<f64>,
    Mat<f64>,
    Option<Mat<f64>>,
    Option<Vec<Mat<f64>>>,
)>
where
    F: Fn(usize, &[HyperDual]) -> SoResult<HyperDual>,
{
    let p = theta.len();
    let mut hd_buf: Vec<HyperDual> = theta.iter().map(|&v| HyperDual::constant(v)).collect();
    let mut loss_acc = NeumaierSum::new();
    let mut grad_acc = vec![NeumaierSum::new(); p];
    let mut hess_acc = vec![NeumaierSum::new(); p * p];

    let mut scores_opt = collect_scores.then(|| Mat::<f64>::zeros(m, p));
    let mut unit_h_opt = collect_unit_hessians.then(|| Vec::with_capacity(m));

    for i in 0..m {
        let mut h_i = collect_unit_hessians.then(|| Mat::<f64>::zeros(p, p));
        for a in 0..p {
            hd_buf[a].d1 = 1.0;
            hd_buf[a].d2 = 1.0;
            let y = loss_fn(i, &hd_buf)?;
            hd_buf[a].d1 = 0.0;
            hd_buf[a].d2 = 0.0;
            if !y.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "MStage: non-finite HyperDual evaluation at unit {i}, diagonal ({a}, {a})"
                )));
            }
            if a == 0 {
                loss_acc.add(y.val);
            }
            grad_acc[a].add(y.d1);
            if let Some(ref mut sc) = scores_opt {
                sc[(i, a)] = -y.d1;
            }
            hess_acc[a * p + a].add(y.d12);
            if let Some(ref mut hi) = h_i {
                hi[(a, a)] = y.d12;
            }
            for b in (a + 1)..p {
                hd_buf[a].d1 = 1.0;
                hd_buf[b].d2 = 1.0;
                let y_ab = loss_fn(i, &hd_buf)?;
                hd_buf[a].d1 = 0.0;
                hd_buf[b].d2 = 0.0;
                if !y_ab.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "MStage: non-finite HyperDual evaluation at unit {i}, off-diagonal ({a}, {b})"
                    )));
                }
                hess_acc[a * p + b].add(y_ab.d12);
                hess_acc[b * p + a].add(y_ab.d12);
                if let Some(ref mut hi) = h_i {
                    hi[(a, b)] = y_ab.d12;
                    hi[(b, a)] = y_ab.d12;
                }
            }
        }
        if let (Some(uh_vec), Some(hi)) = (&mut unit_h_opt, h_i) {
            uh_vec.push(hi);
        }
    }

    let loss = loss_acc.sum();
    let grad: Vec<f64> = grad_acc.iter().map(NeumaierSum::sum).collect();
    let mut hess = Mat::<f64>::zeros(p, p);
    for a in 0..p {
        for b in 0..p {
            hess[(a, b)] = hess_acc[a * p + b].sum();
        }
    }
    symmetrize(&mut hess)?;
    if !loss.is_finite() {
        return Err(SoError::NumericalInstability(
            "MStage: total loss overflowed to non-finite value".to_owned(),
        ));
    }
    validate_finite_slice("MStage gradient", &grad)?;
    validate_finite_mat("MStage Hessian", hess.as_ref())?;
    Ok((loss, grad, hess, scores_opt, unit_h_opt))
}

impl MStage {
    /// Fit a smooth M-estimator $\hat{\theta} = \arg\min_\theta \sum_{i \in F} \rho_i(\theta)$
    /// via spectral-damped Newton-Raphson with exact `so-autodiff` [`HyperDual`] observed
    /// Hessians, and retain the validated bread factorization and scores for zero-refit
    /// multi-stage pullbacks and inference.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] / [`SoError::NonFiniteInput`] on invalid config or
    /// initial parameters, [`SoError::InsufficientObservations`] if `rows.len() <= p`,
    /// [`SoError::ConvergenceFailure`] if damped Newton fails to converge within `max_iter`,
    /// [`SoError::SingularMatrix`] if the terminal Hessian is rank-deficient, or
    /// [`SoError::NumericalInstability`] on non-finite evaluations.
    pub fn fit<F>(
        rows: &Rows,
        theta_init: &[f64],
        loss_fn: F,
        config: &MStageConfig,
        label: impl Into<String>,
    ) -> SoResult<Self>
    where
        F: Fn(usize, &[HyperDual]) -> SoResult<HyperDual>,
    {
        config.validate()?;
        let p = theta_init.len();
        if p == 0 {
            return Err(SoError::InvalidInput(
                "MStage::fit requires at least 1 parameter".to_owned(),
            ));
        }
        validate_finite_slice("theta_init", theta_init)?;
        let m = rows.len();
        if m <= p {
            return Err(SoError::InsufficientObservations {
                context: "MStage::fit residual degrees of freedom".to_owned(),
                required: p + 1,
                actual: m,
            });
        }

        let sqrt_m = (m as f64).sqrt();
        let mut theta = theta_init.to_vec();
        let need_unit_h =
            rows.root_n_clusters().is_some() || rows.root_n_second_clusters().is_some();

        type TerminalScoreHess = (Mat<f64>, Mat<f64>, Option<Vec<Mat<f64>>>);

        let mut converged = false;
        let mut final_scores_hess: Option<TerminalScoreHess> = None;

        for iter in 0..config.max_iter {
            let (loss, grad, hess, _, _) = eval_loss_vgh(m, &theta, &loss_fn, false, false)?;
            let grad_inf = inf_norm(&grad) / sqrt_m;
            if grad_inf <= config.grad_tol {
                converged = true;
                break;
            }

            // Spectral-damped Newton direction via eigendecomposition of symmetric H(theta).
            let eig = SymEigSolver::factor_with_par(hess.as_ref(), Par::Seq)?;
            let eigs = eig.eigenvalues();
            let vecs = eig.eigenvectors();
            let lam_max = eigs.last().copied().unwrap_or(1.0).abs().max(1.0);
            let lam_min = eigs.first().copied().unwrap_or(0.0);
            let floor = 1e-8 * lam_max;
            let damp = if lam_min <= floor { floor } else { 0.0 };

            // step = -U * diag(1 / max(lam, damp)) * U^T * grad
            let mut ut_g = vec![0.0_f64; p];
            for col in 0..p {
                let mut acc = 0.0_f64;
                for r in 0..p {
                    acc += vecs[(r, col)] * grad[r];
                }
                ut_g[col] = acc;
            }
            let mut step = vec![0.0_f64; p];
            for col in 0..p {
                let denom = if damp > 0.0 {
                    eigs[col].max(damp)
                } else {
                    eigs[col]
                };
                let coeff = -ut_g[col] / denom;
                for r in 0..p {
                    step[r] += vecs[(r, col)] * coeff;
                }
            }

            // Directional derivative g^T step (must be descent).
            let mut dir_deriv = 0.0_f64;
            for j in 0..p {
                dir_deriv += grad[j] * step[j];
            }
            if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
                // Fallback to negative gradient descent step.
                let g_l2 = l2_norm(&grad);
                if g_l2 <= 0.0 || !g_l2.is_finite() {
                    return Err(SoError::ConvergenceFailure {
                        algorithm: "MStage::fit".to_owned(),
                        iterations: iter + 1,
                        detail: "could not form finite descent direction".to_owned(),
                    });
                }
                for j in 0..p {
                    step[j] = -grad[j] / g_l2;
                }
                dir_deriv = -g_l2;
            }

            // Armijo backtracking line search with 1e-14 * max(1, |L|) ULP slack.
            const ARMIJO_C1: f64 = 1e-4;
            const MAX_HALVINGS: usize = 35;
            let slack = 1e-14 * loss.abs().max(1.0);
            let mut alpha = 1.0_f64;
            let mut cand = vec![0.0_f64; p];
            let mut accepted = false;
            for _ in 0..MAX_HALVINGS {
                for j in 0..p {
                    cand[j] = theta[j] + alpha * step[j];
                }
                if let Ok(cand_loss) = eval_loss_scalar(m, &cand, &loss_fn)
                    && cand_loss <= loss + ARMIJO_C1 * alpha * dir_deriv + slack
                {
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                return Err(SoError::ConvergenceFailure {
                    algorithm: "MStage::fit".to_owned(),
                    iterations: iter + 1,
                    detail: "Armijo backtracking line search failed to find descent step"
                        .to_owned(),
                });
            }

            let step_inf = alpha * inf_norm(&step);
            let theta_inf = inf_norm(&theta);
            theta.copy_from_slice(&cand);

            if step_inf <= config.step_tol * (1.0 + theta_inf) {
                let (_, post_grad, post_hess, sc_opt, uh_opt) =
                    eval_loss_vgh(m, &theta, &loss_fn, true, need_unit_h)?;
                let post_grad_inf = inf_norm(&post_grad) / sqrt_m;
                if post_grad_inf <= config.stationarity_tol {
                    converged = true;
                    if let Some(sc) = sc_opt {
                        final_scores_hess = Some((sc, post_hess, uh_opt));
                    }
                    break;
                }
            }
        }

        if !converged {
            // One last stationarity check in case the final iteration landed at optimum.
            let (_, post_grad, post_hess, sc_opt, uh_opt) =
                eval_loss_vgh(m, &theta, &loss_fn, true, need_unit_h)?;
            let post_grad_inf = inf_norm(&post_grad) / sqrt_m;
            if post_grad_inf <= config.grad_tol {
                if let Some(sc) = sc_opt {
                    final_scores_hess = Some((sc, post_hess, uh_opt));
                }
            } else {
                return Err(SoError::ConvergenceFailure {
                    algorithm: "MStage::fit".to_owned(),
                    iterations: config.max_iter,
                    detail: format!(
                        "scaled gradient norm {post_grad_inf:.3e} exceeded grad_tol {:.3e}",
                        config.grad_tol
                    ),
                });
            }
        }

        let (scores, hess, unit_h_opt) = match final_scores_hess {
            Some(bundle) => bundle,
            None => {
                let (_, _, post_hess, sc_opt, uh_opt) =
                    eval_loss_vgh(m, &theta, &loss_fn, true, need_unit_h)?;
                let sc = sc_opt.ok_or_else(|| {
                    SoError::NumericalInstability(
                        "MStage::fit failed to collect terminal scores".to_owned(),
                    )
                })?;
                (sc, post_hess, uh_opt)
            }
        };

        Self::from_scores_and_hessian(
            rows,
            theta,
            scores.as_ref(),
            hess.as_ref(),
            unit_h_opt.as_deref(),
            config,
            label,
        )
    }

    /// Construct an [`MStage`] directly from a smooth per-unit loss $\rho_i(\theta)$ evaluated
    /// once at an already-converged parameter vector `theta_hat` using `so-autodiff` [`HyperDual`].
    ///
    /// # Errors
    ///
    /// Propagates validation, stationarity, rank, and numerical errors from
    /// [`MStage::from_scores_and_hessian`].
    pub fn from_loss<F>(
        rows: &Rows,
        theta_hat: &[f64],
        loss_fn: F,
        config: &MStageConfig,
        label: impl Into<String>,
    ) -> SoResult<Self>
    where
        F: Fn(usize, &[HyperDual]) -> SoResult<HyperDual>,
    {
        config.validate()?;
        let p = theta_hat.len();
        if p == 0 {
            return Err(SoError::InvalidInput(
                "MStage::from_loss requires at least 1 parameter".to_owned(),
            ));
        }
        validate_finite_slice("theta_hat", theta_hat)?;
        let m = rows.len();
        if m <= p {
            return Err(SoError::InsufficientObservations {
                context: "MStage::from_loss residual degrees of freedom".to_owned(),
                required: p + 1,
                actual: m,
            });
        }

        let need_unit_h =
            rows.root_n_clusters().is_some() || rows.root_n_second_clusters().is_some();
        let (_, _, hess, sc_opt, uh_opt) =
            eval_loss_vgh(m, theta_hat, &loss_fn, true, need_unit_h)?;
        let scores = sc_opt.ok_or_else(|| {
            SoError::NumericalInstability("MStage::from_loss failed to collect scores".to_owned())
        })?;
        Self::from_scores_and_hessian(
            rows,
            theta_hat.to_vec(),
            scores.as_ref(),
            hess.as_ref(),
            uh_opt.as_deref(),
            config,
            label,
        )
    }

    /// Construct an [`MStage`] for an arbitrary (possibly asymmetric) Z-estimator solving
    /// $\sum_{i \in F} \psi_i(\hat{\theta}) = \mathbf{0}$ using $p$ forward [`Dual`] passes to
    /// obtain exact unit scores $\psi_i(\hat{\theta})$ and negative Jacobian
    /// $H = -\sum_{i \in F} \frac{\partial \psi_i(\hat{\theta})}{\partial \theta^\top}$.
    ///
    /// # Errors
    ///
    /// Propagates validation, stationarity, rank, and numerical errors from
    /// [`MStage::from_scores_and_hessian`].
    pub fn from_estimating_equations<F>(
        rows: &Rows,
        theta_hat: &[f64],
        psi_fn: F,
        config: &MStageConfig,
        label: impl Into<String>,
    ) -> SoResult<Self>
    where
        F: Fn(usize, &[Dual], &mut [Dual]) -> SoResult<()>,
    {
        config.validate()?;
        let p = theta_hat.len();
        if p == 0 {
            return Err(SoError::InvalidInput(
                "MStage::from_estimating_equations requires at least 1 parameter".to_owned(),
            ));
        }
        validate_finite_slice("theta_hat", theta_hat)?;
        let m = rows.len();
        if m <= p {
            return Err(SoError::InsufficientObservations {
                context: "MStage::from_estimating_equations residual degrees of freedom".to_owned(),
                required: p + 1,
                actual: m,
            });
        }

        let need_unit_h =
            rows.root_n_clusters().is_some() || rows.root_n_second_clusters().is_some();
        let mut dual_theta: Vec<Dual> = theta_hat.iter().map(|&v| Dual::constant(v)).collect();
        let mut psi_out = vec![Dual::constant(0.0); p];
        let mut scores = Mat::<f64>::zeros(m, p);
        let mut hess_acc = vec![NeumaierSum::new(); p * p];
        let mut unit_h_opt = need_unit_h.then(|| Vec::with_capacity(m));

        for i in 0..m {
            let mut h_i = need_unit_h.then(|| Mat::<f64>::zeros(p, p));
            for col in 0..p {
                dual_theta[col].deriv = 1.0;
                for slot in &mut psi_out {
                    *slot = Dual::constant(0.0);
                }
                psi_fn(i, &dual_theta, &mut psi_out)?;
                dual_theta[col].deriv = 0.0;
                for (row, &val) in psi_out.iter().enumerate() {
                    if !val.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "MStage::from_estimating_equations: non-finite Dual output at unit {i}, entry ({row}, {col})"
                        )));
                    }
                    if col == 0 {
                        scores[(i, row)] = val.val;
                    }
                    let neg_jac = -val.deriv;
                    hess_acc[row * p + col].add(neg_jac);
                    if let Some(ref mut hi) = h_i {
                        hi[(row, col)] = neg_jac;
                    }
                }
            }
            if let (Some(uh_vec), Some(hi)) = (&mut unit_h_opt, h_i) {
                uh_vec.push(hi);
            }
        }

        let mut hess = Mat::<f64>::zeros(p, p);
        for r in 0..p {
            for c in 0..p {
                hess[(r, c)] = hess_acc[r * p + c].sum();
            }
        }
        validate_finite_mat("MStage negative score Jacobian", hess.as_ref())?;

        Self::from_scores_and_hessian(
            rows,
            theta_hat.to_vec(),
            scores.as_ref(),
            hess.as_ref(),
            unit_h_opt.as_deref(),
            config,
            label,
        )
    }

    /// Construct an [`MStage`] directly from converged parameters `params` ($p$), per-unit
    /// scores `scores` ($m \times p$), negative score-Jacobian / Hessian `hessian` ($p \times p$),
    /// and optional per-unit Hessians `unit_hessians` ($m$ matrices of shape $p \times p$ for
    /// leave-one-cluster-out rank protection).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if dimensions are empty, parameter names mismatch, or
    /// score stationarity exceeds `config.stationarity_tol`; [`SoError::DimensionMismatch`] on
    /// shape mismatches; [`SoError::InsufficientObservations`] if `m <= p`;
    /// [`SoError::NonFiniteInput`] on non-finite entries; or [`SoError::SingularMatrix`] if
    /// `hessian` is singular or numerically rank-deficient.
    pub fn from_scores_and_hessian(
        rows: &Rows,
        params: Vec<f64>,
        scores: MatRef<'_, f64>,
        hessian: MatRef<'_, f64>,
        unit_hessians: Option<&[Mat<f64>]>,
        config: &MStageConfig,
        label: impl Into<String>,
    ) -> SoResult<Self> {
        config.validate()?;
        let p = params.len();
        if p == 0 {
            return Err(SoError::InvalidInput(
                "MStage::from_scores_and_hessian requires at least 1 parameter".to_owned(),
            ));
        }
        validate_finite_slice("params", &params)?;
        let m = rows.len();
        if m <= p {
            return Err(SoError::InsufficientObservations {
                context: "MStage::from_scores_and_hessian residual degrees of freedom".to_owned(),
                required: p + 1,
                actual: m,
            });
        }
        if scores.nrows() != m || scores.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "MStage::from_scores_and_hessian scores".to_owned(),
                expected: m * p,
                actual: scores.nrows() * scores.ncols(),
            });
        }
        if hessian.nrows() != p || hessian.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "MStage::from_scores_and_hessian hessian".to_owned(),
                expected: p * p,
                actual: hessian.nrows() * hessian.ncols(),
            });
        }
        validate_finite_mat("scores", scores)?;
        validate_finite_mat("hessian", hessian)?;

        if let Some(uh) = unit_hessians {
            if uh.len() != m {
                return Err(SoError::DimensionMismatch {
                    context: "MStage::from_scores_and_hessian unit_hessians".to_owned(),
                    expected: m,
                    actual: uh.len(),
                });
            }
            for (i, hi) in uh.iter().enumerate() {
                if hi.nrows() != p || hi.ncols() != p {
                    return Err(SoError::DimensionMismatch {
                        context: format!("MStage unit_hessians[{i}]"),
                        expected: p * p,
                        actual: hi.nrows() * hi.ncols(),
                    });
                }
                validate_finite_mat("unit_hessian", hi.as_ref())?;
            }
        }

        let param_names = match &config.param_names {
            Some(names) => {
                if names.len() != p {
                    return Err(SoError::DimensionMismatch {
                        context: "MStageConfig::param_names".to_owned(),
                        expected: p,
                        actual: names.len(),
                    });
                }
                names.clone()
            }
            None => (0..p).map(|j| format!("theta{j}")).collect(),
        };

        // Verify score stationarity: max_j |sum_i psi_{i,j}| / sqrt(m) <= stationarity_tol.
        let sqrt_m = (m as f64).sqrt();
        let mut col_buf = vec![0.0_f64; m];
        let mut max_stat = 0.0_f64;
        for j in 0..p {
            for (i, slot) in col_buf.iter_mut().enumerate() {
                *slot = scores[(i, j)];
            }
            let sum_j = neumaier_sum(&col_buf)?.abs() / sqrt_m;
            if !sum_j.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "MStage score stationarity check overflowed at parameter {j}"
                )));
            }
            if sum_j > max_stat {
                max_stat = sum_j;
            }
        }
        if max_stat > config.stationarity_tol {
            return Err(SoError::InvalidInput(format!(
                "MStage failed score stationarity check: max_j |sum psi_j|/sqrt(m) = {max_stat:.3e} > stationarity_tol {:.3e}",
                config.stationarity_tol
            )));
        }

        // Verify equilibrated thin-SVD condition of H before bread factorization.
        let mut h_eq = Mat::<f64>::zeros(p, p);
        for j in 0..p {
            let mut cn_sq = 0.0_f64;
            for i in 0..p {
                cn_sq += hessian[(i, j)] * hessian[(i, j)];
            }
            let cn = cn_sq.sqrt();
            if !cn.is_finite() || cn == 0.0 {
                return Err(SoError::SingularMatrix(format!(
                    "MStage Hessian column {j} has zero or non-finite norm"
                )));
            }
            for i in 0..p {
                h_eq[(i, j)] = hessian[(i, j)] / cn;
            }
        }
        let svd = SvdSolver::factor_thin_with_par(h_eq.as_ref(), Par::Seq)?;
        let svals = svd.singular_values();
        let s_max = svals.first().copied().unwrap_or(0.0);
        let s_min = svals.last().copied().unwrap_or(0.0);
        if !s_max.is_finite()
            || !s_min.is_finite()
            || s_max <= 0.0
            || s_min <= (p as f64) * 1e-12 * s_max
        {
            return Err(SoError::SingularMatrix(format!(
                "MStage Hessian is singular or rank-deficient (s_min={s_min:.3e}, s_max={s_max:.3e})"
            )));
        }

        // Factor H^T via EquilibratedCholesky when symmetric SPD, else EquilibratedLu(H^T).
        let h_max = mat_max_abs(hessian)?;
        let is_sym = max_asymmetry(hessian)? <= 1e-12 * h_max;
        let bread = if is_sym
            && let Ok(chol) = EquilibratedCholesky::factor_strict(hessian, "MStage Hessian")
        {
            MBreadFactor::SymmetricSpd(Box::new(chol))
        } else {
            let h_t = Mat::from_fn(p, p, |r, c| hessian[(c, r)]);
            let lu = EquilibratedLu::factor(h_t.as_ref()).map_err(|err| match err {
                SoError::SingularMatrix(_) => err,
                other => SoError::SingularMatrix(format!("MStage Hessian LU failed: {other}")),
            })?;
            MBreadFactor::GeneralLu(Box::new(lu))
        };

        let (loco1, loco2) = if let Some(uh) = unit_hessians {
            let has_c1 = rows.root_n_clusters().is_some();
            let has_c2 = rows.root_n_second_clusters().is_some();
            if has_c1 || has_c2 {
                let h_inv = bread.inverse_h()?;
                let l1 = match (rows.root_n_clusters(), rows.cluster_codes()) {
                    (Some(g1), Some(codes1)) => MLocoState::build(
                        "primary-cluster",
                        hessian,
                        h_inv.as_ref(),
                        uh,
                        g1,
                        codes1,
                    )?,
                    _ => None,
                };
                let l2 = match (rows.root_n_second_clusters(), rows.second_cluster_codes()) {
                    (Some(g2), Some(codes2)) => MLocoState::build(
                        "second-cluster",
                        hessian,
                        h_inv.as_ref(),
                        uh,
                        g2,
                        codes2,
                    )?,
                    _ => None,
                };
                (l1, l2)
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        Ok(Self {
            inner: Arc::new(MStageInner {
                stage_id: StageIdentity::new(),
                fit_rows: rows.clone(),
                label: label.into(),
                n_params: p,
                param_names,
                params: params.into_boxed_slice(),
                scores: scores.to_owned_mat(),
                bread,
                loco1,
                loco2,
                vcov_hc0: OnceLock::new(),
            }),
        })
    }

    /// Return the validated fitting row selection $F$ attached to this stage.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> &Rows {
        &self.inner.fit_rows
    }

    /// Return the fitted parameter vector $\hat{\theta} \in \mathbb{R}^p$.
    #[inline]
    #[must_use]
    pub fn params(&self) -> &[f64] {
        &self.inner.params
    }

    /// Alias for [`Self::params`] matching `OlsStage`/`LogitStage`/`GlmStage`.
    #[inline]
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.inner.params
    }

    /// Return parameter names (length $p$).
    #[inline]
    #[must_use]
    pub fn param_names(&self) -> &[String] {
        &self.inner.param_names
    }

    /// Return the number of fitted parameters $p$.
    #[inline]
    #[must_use]
    pub fn n_params(&self) -> usize {
        self.inner.n_params
    }

    /// Return the descriptive label of this stage.
    #[inline]
    #[must_use]
    pub fn label(&self) -> &str {
        &self.inner.label
    }

    /// Return `true` iff `self` and `other` identify the exact same fitted upstream stage.
    #[inline]
    #[must_use]
    pub fn same_stage(&self, other: &Self) -> bool {
        self.inner.stage_id.same_stage(&other.inner.stage_id)
    }

    /// Generate predictions $p_i = h_i(\hat{\theta})$ on `eval_rows` via $p$ forward [`Dual`]
    /// passes over `pred_fn`, returning a [`GeneratedColumn`] bound to this stage's first-order
    /// M-estimation pullback.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `eval_rows` belongs to another root [`crate::Sample`],
    /// or propagates errors from `pred_fn` or non-finite outputs.
    pub fn predict<F>(
        &self,
        eval_rows: &Rows,
        label: Option<&str>,
        pred_fn: F,
    ) -> SoResult<GeneratedColumn>
    where
        F: Fn(usize, &[Dual]) -> SoResult<Dual>,
    {
        if !self.inner.fit_rows.same_root(eval_rows) {
            return Err(SoError::InvalidInput(
                "MStage::predict: eval_rows do not belong to the same root Sample as the fitted stage"
                    .to_owned(),
            ));
        }
        let m_eval = eval_rows.len();
        let p = self.inner.n_params;
        let mut dual_theta: Vec<Dual> = self
            .inner
            .params
            .iter()
            .map(|&v| Dual::constant(v))
            .collect();
        let mut values = vec![0.0_f64; m_eval];
        let mut jacobian = Mat::<f64>::zeros(m_eval, p);

        for col in 0..p {
            dual_theta[col].deriv = 1.0;
            for i in 0..m_eval {
                let y = pred_fn(i, &dual_theta)?;
                if !y.is_finite() {
                    dual_theta[col].deriv = 0.0;
                    return Err(SoError::NumericalInstability(format!(
                        "MStage::predict: non-finite Dual prediction at eval index {i}, param {col}"
                    )));
                }
                if col == 0 {
                    values[i] = y.val;
                }
                jacobian[(i, col)] = y.deriv;
            }
            dual_theta[col].deriv = 0.0;
        }

        self.predict_with_jacobian(eval_rows, values, jacobian.as_ref(), label)
    }

    /// Generate a [`GeneratedColumn`] from pre-computed predictions `values` ($m_E$) and
    /// parameter Jacobian `jacobian` ($m_E \times p$) bound to this stage's M-estimation pullback.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on root mismatch, [`SoError::DimensionMismatch`] on
    /// length/shape mismatches, or [`SoError::NonFiniteInput`] on non-finite values/Jacobian.
    pub fn predict_with_jacobian(
        &self,
        eval_rows: &Rows,
        values: Vec<f64>,
        jacobian: MatRef<'_, f64>,
        label: Option<&str>,
    ) -> SoResult<GeneratedColumn> {
        if !self.inner.fit_rows.same_root(eval_rows) {
            return Err(SoError::InvalidInput(
                "MStage::predict_with_jacobian: eval_rows do not belong to the same root Sample"
                    .to_owned(),
            ));
        }
        let m_eval = eval_rows.len();
        let p = self.inner.n_params;
        if values.len() != m_eval {
            return Err(SoError::DimensionMismatch {
                context: "MStage::predict_with_jacobian values".to_owned(),
                expected: m_eval,
                actual: values.len(),
            });
        }
        if jacobian.nrows() != m_eval || jacobian.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "MStage::predict_with_jacobian jacobian".to_owned(),
                expected: m_eval * p,
                actual: jacobian.nrows() * jacobian.ncols(),
            });
        }
        validate_finite_slice("values", &values)?;
        validate_finite_mat("jacobian", jacobian)?;

        let pullback = Arc::new(MPullback {
            stage: Arc::clone(&self.inner),
            jacobian: jacobian.to_owned_mat(),
        });
        let pred_label = label
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("pred({})", self.inner.label));
        GeneratedColumn::new(eval_rows.clone(), values, pred_label, pullback)
    }

    /// Extract a composable first-order [`Estimate`] for the `index`-th fitted parameter
    /// $\hat{\theta}_j$ with zero refitting.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `index >= self.n_params()`, or propagates
    /// numerical errors.
    pub fn estimate_coef(&self, index: usize) -> SoResult<Estimate> {
        let p = self.inner.n_params;
        if index >= p {
            return Err(SoError::InvalidInput(format!(
                "MStage::estimate_coef: index {index} out of bounds for {p} parameter(s)"
            )));
        }
        let mut c = vec![0.0_f64; p];
        c[index] = 1.0;
        let center = (self.inner.params[index], 0.0, 0.0);
        let est_label = format!("{}[{}]", self.inner.label, self.inner.param_names[index]);
        self.inner
            .estimate_contrast_labeled(&c, center, est_label, "MStage::estimate_coef")
    }

    /// Extract all $p$ fitted parameters as a joint [`EstimateVec`] with parameter names.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::estimate_coef`] or [`EstimateVec::new`].
    pub fn estimate_coefs(&self) -> SoResult<EstimateVec> {
        let p = self.inner.n_params;
        let mut ests = Vec::with_capacity(p);
        for j in 0..p {
            ests.push(self.estimate_coef(j)?);
        }
        EstimateVec::new(ests)?.with_names(self.inner.param_names.clone())
    }

    /// Extract a composable first-order [`Estimate`] for an arbitrary deterministic linear
    /// contrast $c^\top \hat{\theta}$ with exact direction-wise LOCO checking.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `contrast.len() != self.n_params()`,
    /// [`SoError::NonFiniteInput`] if `contrast` is non-finite, or numerical errors.
    pub fn estimate_contrast(&self, contrast: &[f64]) -> SoResult<Estimate> {
        let p = self.inner.n_params;
        if contrast.len() != p {
            return Err(SoError::DimensionMismatch {
                context: "MStage::estimate_contrast".to_owned(),
                expected: p,
                actual: contrast.len(),
            });
        }
        validate_finite_slice("contrast", contrast)?;
        let center = self
            .inner
            .contrast_center(contrast, "MStage::estimate_contrast")?;
        let est_label = format!("contrast({})", self.inner.label);
        self.inner.estimate_contrast_labeled(
            contrast,
            center,
            est_label,
            "MStage::estimate_contrast",
        )
    }

    /// Extract $K$ contrast columns ($p \times K$) as a joint [`EstimateVec`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `contrasts.nrows() != self.n_params()`,
    /// [`SoError::InvalidInput`] if `contrasts.ncols() == 0`, or [`SoError::NonFiniteInput`].
    pub fn estimate_contrasts(&self, contrasts: MatRef<'_, f64>) -> SoResult<EstimateVec> {
        let p = self.inner.n_params;
        let k = contrasts.ncols();
        if contrasts.nrows() != p {
            return Err(SoError::DimensionMismatch {
                context: "MStage::estimate_contrasts rows".to_owned(),
                expected: p,
                actual: contrasts.nrows(),
            });
        }
        if k == 0 {
            return Err(SoError::InvalidInput(
                "MStage::estimate_contrasts requires at least 1 contrast column".to_owned(),
            ));
        }
        validate_finite_mat("contrasts", contrasts)?;
        let mut col_buf = vec![0.0_f64; p];
        let mut ests = Vec::with_capacity(k);
        for c in 0..k {
            for (j, slot) in col_buf.iter_mut().enumerate() {
                *slot = contrasts[(j, c)];
            }
            ests.push(self.estimate_contrast(&col_buf)?);
        }
        EstimateVec::new(ests)
    }

    /// Evaluate pointwise [`Inference`] for all $K$ contrast columns in `contrasts` ($p \times K$).
    ///
    /// # Errors
    ///
    /// Propagates all contrast validation, design, and inference errors.
    pub fn infer_contrasts(
        &self,
        contrasts: MatRef<'_, f64>,
        req: &InferenceRequest,
    ) -> SoResult<Vec<Inference>> {
        let p = self.inner.n_params;
        let k = contrasts.ncols();
        if contrasts.nrows() != p {
            return Err(SoError::DimensionMismatch {
                context: "MStage::infer_contrasts rows".to_owned(),
                expected: p,
                actual: contrasts.nrows(),
            });
        }
        validate_finite_mat("contrasts", contrasts)?;
        if k == 0 {
            let zeros = vec![0.0_f64; p];
            let _ = self.estimate_contrast(&zeros)?.infer(req)?;
            return Ok(Vec::new());
        }
        let mut col_buf = vec![0.0_f64; p];
        let mut out = Vec::with_capacity(k);
        for c in 0..k {
            for (j, slot) in col_buf.iter_mut().enumerate() {
                *slot = contrasts[(j, c)];
            }
            out.push(self.estimate_contrast(&col_buf)?.infer(req)?);
        }
        Ok(out)
    }

    /// Evaluate pointwise [`Inference`] for all $p$ fitted parameters under `req`.
    ///
    /// # Errors
    ///
    /// Propagates all validation, design, and inference errors.
    pub fn infer_coefs(&self, req: &InferenceRequest) -> SoResult<Vec<Inference>> {
        let p = self.inner.n_params;
        let mut out = Vec::with_capacity(p);
        for j in 0..p {
            out.push(self.estimate_coef(j)?.infer(req)?);
        }
        Ok(out)
    }
}

impl HypothesisTarget for MStage {
    fn param_names(&self) -> &[String] {
        &self.inner.param_names
    }

    fn params(&self) -> &[f64] {
        &self.inner.params
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        self.inner.vcov_hc0()
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::HC0
    }

    fn weight_kind(&self) -> WeightKind {
        WeightKind::Uniform
    }

    fn residual_df(&self) -> Option<f64> {
        let df = self
            .inner
            .fit_rows
            .len()
            .saturating_sub(self.inner.n_params) as f64;
        (df > 0.0).then_some(df)
    }

    fn is_full_rank(&self) -> bool {
        true
    }
}

impl MStage {
    /// Shared [`StageIdentity`] token for deduplicating stage provenance in [`crate::EvidenceReport`].
    #[inline]
    #[must_use]
    pub fn stage_identity(&self) -> &StageIdentity {
        &self.inner.stage_id
    }

    /// Training [`Rows`] on the root [`crate::Sample`] used to fit this stage.
    #[inline]
    #[must_use]
    pub fn training_rows(&self) -> &Rows {
        &self.inner.fit_rows
    }

    /// Pull back a parameter gradient $J_\theta \in \mathbb{R}^p$ into a zero-value
    /// root-aligned upstream contribution [`Estimate`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `j_theta.len() != self.coefficients().len()`
    /// or [`SoError::NonFiniteInput`] if any gradient coordinate is non-finite.
    pub fn pullback_param_gradient(&self, j_theta: &[f64]) -> SoResult<Estimate> {
        let p = self.inner.n_params;
        if j_theta.len() != p {
            return Err(SoError::DimensionMismatch {
                context: "MStage::pullback_param_gradient".to_owned(),
                expected: p,
                actual: j_theta.len(),
            });
        }
        validate_finite_slice("j_theta", j_theta)?;
        self.inner.pullback_contrast(j_theta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::{HacSpec, InferenceVcov};
    use crate::sample::Sample;
    use so_core::SoRng;

    /// Smooth Pseudo-Huber loss rho_i(theta) = delta^2 * (sqrt(1 + (r/delta)^2) - 1)
    /// weighted by `w_i`, with linear predictor theta[0] + theta[1] * x_i.
    fn pseudo_huber_loss(
        x: &[f64],
        y: &[f64],
        w: &[f64],
        delta: f64,
        i: usize,
        theta: &[HyperDual],
    ) -> SoResult<HyperDual> {
        let pred = theta[0] + theta[1] * x[i];
        let r = pred - y[i];
        let u = r / delta;
        let one = HyperDual::constant(1.0);
        let term = (one + u.square()).sqrt() - one;
        Ok(term * (w[i] * delta * delta))
    }

    #[test]
    fn mstage_fit_probit_and_pseudo_huber_match_case_weight_fd_across_all_vcovs() {
        let n = 48usize;
        let mut rng = SoRng::seed(404);
        let ids: Vec<i64> = (0..n).map(|i| i as i64).collect();
        let c1: Vec<i64> = (0..n).map(|i| (i % 8) as i64).collect();
        let c2: Vec<i64> = (0..n).map(|i| (i / 8) as i64).collect();
        let ts: Vec<i64> = (0..n).map(|i| i as i64).collect();
        let sample = Sample::new(&ids, Some(&c1))
            .expect("sample")
            .with_second_cluster(&c2)
            .expect("c2")
            .with_time_axis(&ts)
            .expect("ts");
        let rows = sample.rows();

        let x: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| 0.8 + 1.4 * xi + 0.5 * rng.standard_normal())
            .collect();
        let ones = vec![1.0_f64; n];
        let delta = 1.0_f64;

        let cfg = MStageConfig::builder()
            .with_max_iter(100)
            .with_grad_tol(1e-12)
            .with_step_tol(1e-11)
            .with_stationarity_tol(1e-8)
            .with_param_names(vec!["intercept".to_owned(), "slope".to_owned()])
            .build()
            .expect("cfg");

        let stage = MStage::fit(
            &rows,
            &[0.0, 0.0],
            |i, th| pseudo_huber_loss(&x, &y, &ones, delta, i, th),
            &cfg,
            "huber",
        )
        .expect("MStage::fit");

        // Verify from_loss reproduces exact same coefficients and SEs.
        let stage_from_loss = MStage::from_loss(
            &rows,
            stage.params(),
            |i, th| pseudo_huber_loss(&x, &y, &ones, delta, i, th),
            &cfg,
            "huber_from_loss",
        )
        .expect("from_loss");

        // Case-weight finite-difference perturbation oracle for slope (param 1):
        // perturb w_k -> 1 +/- eps and compute d(theta_1)/d(eps_k) = (th1_plus - th1_minus) / (2*eps).
        let eps = 1e-6_f64;
        let mut fd_contribs = Vec::with_capacity(n);
        let mut w_pert = ones.clone();
        for k in 0..n {
            w_pert[k] = 1.0 + eps;
            let s_plus = MStage::fit(
                &rows,
                stage.params(),
                |i, th| pseudo_huber_loss(&x, &y, &w_pert, delta, i, th),
                &cfg,
                "p",
            )
            .expect("s_plus");
            w_pert[k] = 1.0 - eps;
            let s_minus = MStage::fit(
                &rows,
                stage.params(),
                |i, th| pseudo_huber_loss(&x, &y, &w_pert, delta, i, th),
                &cfg,
                "m",
            )
            .expect("s_minus");
            w_pert[k] = 1.0;
            fd_contribs.push((s_plus.params()[1] - s_minus.params()[1]) / (2.0 * eps));
        }

        let est_slope = stage.estimate_coef(1).expect("slope");
        let est_slope_fl = stage_from_loss.estimate_coef(1).expect("slope_fl");
        let est_fd =
            Estimate::from_contributions(&rows, stage.params()[1], &fd_contribs, "fd").expect("fd");

        for vcov in [
            InferenceVcov::Hc0,
            InferenceVcov::Cr0,
            InferenceVcov::TwoWayCluster,
            InferenceVcov::Hac(HacSpec::newey_west(3)),
            InferenceVcov::DriscollKraay(HacSpec::newey_west(3)),
        ] {
            let req = InferenceRequest::new(vcov);
            let se_stage = est_slope.infer(&req).expect("stage").std_error.expect("se");
            let se_fl = est_slope_fl.infer(&req).expect("fl").std_error.expect("se");
            let se_fd = est_fd.infer(&req).expect("fd").std_error.expect("se");
            assert!(
                (se_stage - se_fl).abs() <= 1e-13 * se_stage.max(1.0),
                "from_loss mismatch for {vcov:?}"
            );
            assert!(
                (se_stage - se_fd).abs() <= 1e-9 * se_fd.max(1.0),
                "case-weight FD SE mismatch for {vcov:?}: stage={se_stage:.12e}, fd={se_fd:.12e}"
            );
        }

        // Verify MStage::predict -> GeneratedColumn pullback matches analytical average prediction!
        let pred_col = stage
            .predict(&rows, Some("huber_pred"), |i, th| Ok(th[0] + th[1] * x[i]))
            .expect("predict");
        let adj = vec![1.0 / (n as f64); n];
        let up = pred_col.pullback(&adj).expect("pullback");
        let mean_x = x.iter().sum::<f64>() / (n as f64);
        let direct_contrast = stage.estimate_contrast(&[1.0, mean_x]).expect("contrast");
        let se_up = up
            .infer(&InferenceRequest::new(InferenceVcov::TwoWayCluster))
            .expect("up")
            .std_error
            .expect("se_up");
        let se_dir = direct_contrast
            .infer(&InferenceRequest::new(InferenceVcov::TwoWayCluster))
            .expect("dir")
            .std_error
            .expect("se_dir");
        assert!((se_up - se_dir).abs() <= 1e-12 * se_dir.max(1.0));
    }

    #[test]
    fn mstage_asymmetric_z_estimator_and_axis2_single_cluster_loco_guard() {
        // Asymmetric Z-estimator (instrumental variables moment equations):
        //   psi_i(theta) = [ z0_i * (y_i - theta0 - theta1 * x_i),
        //                    z1_i * (y_i - theta0 - theta1 * x_i) ]
        // Notice H = sum_i [z0_i, z1_i]^T [1, x_i] is ASYMMETRIC!
        let n = 40usize;
        let ids: Vec<i64> = (0..n).map(|i| i as i64).collect();
        // Axis 1 has 10 clusters; axis 2 has 4 clusters, where x_dummy is nonzero ONLY in axis-2 cluster 0!
        let c1: Vec<i64> = (0..n).map(|i| (i % 10) as i64).collect();
        let c2: Vec<i64> = (0..n).map(|i| (i / 10) as i64).collect();
        let sample = Sample::new(&ids, Some(&c1))
            .expect("sample")
            .with_second_cluster(&c2)
            .expect("c2");
        let rows = sample.rows();

        let mut rng = SoRng::seed(99);
        let z0 = vec![1.0_f64; n];
        let z1: Vec<f64> = (0..n).map(|i| if c2[i] == 0 { 1.0 } else { 0.0 }).collect();
        let x: Vec<f64> = (0..n)
            .map(|i| {
                if c2[i] == 0 {
                    1.0 + 0.1 * rng.standard_normal()
                } else {
                    0.0
                }
            })
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| 1.5 + 2.0 * x[i] + 0.2 * rng.standard_normal())
            .collect();

        // Exact closed-form IV solution for [1, z1]^T [1, x]:
        let sum_y: f64 = y.iter().sum();
        let sum_x: f64 = x.iter().sum();
        let sum_z1y: f64 = z1.iter().zip(y.iter()).map(|(&a, &b)| a * b).sum();
        let sum_z1: f64 = z1.iter().sum();
        let sum_z1x: f64 = z1.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
        // Solve [[n, sum_x], [sum_z1, sum_z1x]] [th0, th1]^T = [sum_y, sum_z1y]^T
        let det = (n as f64) * sum_z1x - sum_x * sum_z1;
        let th0 = (sum_z1x * sum_y - sum_x * sum_z1y) / det;
        let th1 = ((n as f64) * sum_z1y - sum_z1 * sum_y) / det;

        let stage = MStage::from_estimating_equations(
            &rows,
            &[th0, th1],
            |i, th, out| {
                let resid = Dual::constant(y[i]) - (th[0] + th[1] * x[i]);
                out[0] = resid * z0[i];
                out[1] = resid * z1[i];
                Ok(())
            },
            &MStageConfig::default(),
            "iv_z_est",
        )
        .expect("asymmetric Z stage");

        let est_th1 = stage.estimate_coef(1).expect("th1");
        // HC0 and one-way CR0 (across 10 axis-1 clusters, all active in c2==0) succeed!
        assert!(
            est_th1
                .infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .is_ok()
        );
        assert!(
            est_th1
                .infer(&InferenceRequest::new(InferenceVcov::Cr0))
                .is_ok()
        );
        // TwoWayCluster fails closed with InsufficientObservations because th1 depends ONLY on axis-2 cluster 0!
        assert!(matches!(
            est_th1.infer(&InferenceRequest::new(InferenceVcov::TwoWayCluster)),
            Err(SoError::InsufficientObservations { .. })
        ));
    }
}
