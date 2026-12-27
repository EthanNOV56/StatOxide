//! Design matrix materialization, orthogonal polynomial bases, and stateful [`FormulaEncoding`]
//! for identically aligned out-of-sample prediction.

use std::collections::{BTreeMap, BTreeSet};

use indexmap::{IndexMap, IndexSet};
use serde::{Deserialize, Serialize};
use so_autodiff::Dual;
use so_core::{
    ColumnView, MissingPolicy, SoError, SoResult, TableView, validate_finite_slice,
    validate_non_empty,
};
use so_linalg::{
    Col, HdfeSlopeSpec, Mat, accurate_mean, accurate_mean_and_residuals, inf_norm, l2_norm,
    scale_by_pow2_exp,
};

use crate::ast::{
    ArithExpr, ArithOp, ContrastRef, ContrastSpec, Factor, Formula, FormulaExpr, IndicatorSpec,
    SunAbSpec, Term, UnaryArithOp,
};
use crate::contrasts::{ContrastKind, contrast_column_names, contrast_table_row_major};
use crate::dual::{DualDesignEval, transform_encoding_dual_wrt};
use crate::parser::expand_formula_expr;
use crate::splines::{BSplineBasis, NaturalSplineBasis};

const fn default_true() -> bool {
    true
}

/// Fitted state for `poly(x, degree, raw=...)` enabling leakage-free out-of-sample evaluation.
///
/// For `raw == false`, stores the three-term Lanczos/Forsythe recurrence parameters
/// `(mean, alpha, norm2)` matching R's `stats::poly` and `predict.poly`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolyState {
    /// Polynomial degree ($\ge 1$).
    pub degree: usize,
    /// If `true`, evaluates raw powers `[x, x^2, ..., x^degree]`.
    pub raw: bool,
    /// Training sample mean subtracted prior to orthogonalization (`0.0` when `raw == true`).
    pub mean: f64,
    /// Three-term recurrence shift coefficients $\alpha_0, \dots, \alpha_{d-1}$.
    pub alpha: Vec<f64>,
    /// Squared $\ell_2$ norms $\|Z_0\|_2^2, \dots, \|Z_d\|_2^2$ on the training sample.
    pub norm2: Vec<f64>,
}

impl PolyState {
    /// Fit a polynomial basis of order `degree` on finite training values `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`] if `x` has fewer
    /// than `degree + 1` distinct values.
    pub fn fit(x: &[f64], degree: usize, raw: bool) -> SoResult<Self> {
        if degree == 0 {
            return Err(SoError::InvalidInput(
                "polynomial degree must be at least 1".to_owned(),
            ));
        }
        validate_non_empty("PolyState::fit", x)?;
        validate_finite_slice("PolyState::fit", x)?;

        if raw {
            return Ok(Self {
                degree,
                raw: true,
                mean: 0.0,
                alpha: Vec::new(),
                norm2: Vec::new(),
            });
        }

        let n = x.len();
        if n <= degree {
            return Err(SoError::InsufficientObservations {
                context: format!("orthogonal poly(..., {degree})"),
                required: degree + 1,
                actual: n,
            });
        }

        let mean = accurate_mean(x)?;
        let xc: Vec<f64> = x.iter().map(|&v| v - mean).collect();

        let mut alpha = Vec::with_capacity(degree);
        let mut norm2 = Vec::with_capacity(degree + 1);
        norm2.push(n as f64);

        let mut z_prev = vec![0.0_f64; n];
        let mut z_curr = vec![1.0_f64; n];

        for k in 0..degree {
            let num: f64 = xc
                .iter()
                .zip(z_curr.iter())
                .map(|(&xi, &zi)| xi * zi * zi)
                .sum();
            let ak = num / norm2[k];
            alpha.push(ak);

            let mut z_next = vec![0.0_f64; n];
            if k == 0 {
                for ((zn, &xi), &zc) in z_next.iter_mut().zip(xc.iter()).zip(z_curr.iter()) {
                    *zn = (xi - ak) * zc;
                }
            } else {
                let ratio = norm2[k] / norm2[k - 1];
                for (((zn, &xi), &zc), &zp) in z_next
                    .iter_mut()
                    .zip(xc.iter())
                    .zip(z_curr.iter())
                    .zip(z_prev.iter())
                {
                    *zn = (xi - ak) * zc - ratio * zp;
                }
            }

            let nrm = l2_norm(&z_next);
            let n2 = nrm * nrm;
            let scale_guard = 1e-24 * norm2[k].max(1.0);
            if !n2.is_finite() || n2 <= scale_guard {
                return Err(SoError::SingularMatrix(format!(
                    "orthogonal poly(..., {degree}) became degenerate at degree {} (need at least {} distinct values)",
                    k + 1,
                    degree + 1
                )));
            }
            norm2.push(n2);
            z_prev = z_curr;
            z_curr = z_next;
        }

        Ok(Self {
            degree,
            raw: false,
            mean,
            alpha,
            norm2,
        })
    }

    /// Evaluate this polynomial basis at a single finite scalar `x`.
    #[must_use]
    pub fn eval_scalar(&self, x: f64) -> Vec<f64> {
        if self.raw {
            return (1..=self.degree).map(|d| x.powi(d as i32)).collect();
        }
        let xc = x - self.mean;
        let mut out = Vec::with_capacity(self.degree);
        let mut z_prev = 0.0_f64;
        let mut z_curr = 1.0_f64;
        for k in 0..self.degree {
            let z_next = if k == 0 {
                (xc - self.alpha[0]) * z_curr
            } else {
                (xc - self.alpha[k]) * z_curr - (self.norm2[k] / self.norm2[k - 1]) * z_prev
            };
            out.push(z_next / self.norm2[k + 1].sqrt());
            z_prev = z_curr;
            z_curr = z_next;
        }
        out
    }

    /// Evaluate this polynomial basis at a single finite scalar `x`, rejecting non-finite
    /// results produced from finite inputs.
    fn eval_scalar_checked(&self, x: f64, context: &str, row_idx: usize) -> SoResult<Vec<f64>> {
        let row = self.eval_scalar(x);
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
        Ok(row)
    }

    /// Evaluate this polynomial basis and its exact first derivative at a single [`Dual`] scalar
    /// (covering both raw powers and the three-term Forsythe/Lanczos orthogonal recurrence).
    pub(crate) fn eval_dual_scalar_checked(
        &self,
        x: Dual,
        context: &str,
        row_idx: usize,
    ) -> SoResult<Vec<Dual>> {
        let row: Vec<Dual> = if self.raw {
            (1..=self.degree).map(|d| x.powi(d as i32)).collect()
        } else {
            let xc = x - Dual::constant(self.mean);
            let mut out = Vec::with_capacity(self.degree);
            let mut z_prev = Dual::constant(0.0);
            let mut z_curr = Dual::constant(1.0);
            for k in 0..self.degree {
                let z_next = if k == 0 {
                    (xc - Dual::constant(self.alpha[0])) * z_curr
                } else {
                    (xc - Dual::constant(self.alpha[k])) * z_curr
                        - z_prev * (self.norm2[k] / self.norm2[k - 1])
                };
                out.push(z_next / self.norm2[k + 1].sqrt());
                z_prev = z_curr;
                z_curr = z_next;
            }
            out
        };

        if row.iter().any(|d| d.val.is_infinite()) {
            return Err(SoError::NonFiniteInput {
                name: context.to_owned(),
                index: row_idx,
            });
        }
        if row.iter().any(|d| d.val.is_nan()) {
            return Err(SoError::InvalidInput(format!(
                "{context} produced NaN from finite input {} at row {row_idx}",
                x.val
            )));
        }
        if row.iter().any(|d| !d.deriv.is_finite()) {
            return Err(SoError::NumericalInstability(format!(
                "{context} derivative overflowed or became non-finite from input {} at row {row_idx}",
                x.val
            )));
        }
        Ok(row)
    }

    /// Evaluate this polynomial basis on `x_new`, returning a `(x_new.len(), self.degree)` matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `x_new` contains non-finite values or polynomial
    /// evaluation overflows to `±Inf`, or [`SoError::InvalidInput`] if evaluation produces `NaN`.
    pub fn eval(&self, x_new: &[f64]) -> SoResult<Mat<f64>> {
        validate_finite_slice("PolyState::eval", x_new)?;
        let mut out = Mat::<f64>::zeros(x_new.len(), self.degree);
        for (i, &xi) in x_new.iter().enumerate() {
            let row = self.eval_scalar_checked(xi, "PolyState::eval", i)?;
            for (j, &val) in row.iter().enumerate() {
                out[(i, j)] = val;
            }
        }
        Ok(out)
    }
}

/// Fitted level dictionary for a categorical variable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CategoricalState {
    /// Ordered category level names locked during training.
    pub levels: Vec<String>,
}

/// Fitted state for `fixest`-style `i(factor_var, [var], [ref=...], [keep=...], [drop=...])`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndicatorState {
    /// Discrete factor variable name (`factor_var`).
    pub factor_var: String,
    /// Optional continuous interacting variable name (`var`).
    pub interact_var: Option<String>,
    /// All known training levels of `factor_var` (omitted `ref`/`drop` levels remain valid
    /// on out-of-sample `transform` and evaluate to `0.0`; genuinely unseen levels error).
    pub known_levels: Vec<String>,
    /// Ordered active levels emitted as indicator columns after applying `keep`/`drop`/`ref`.
    pub active_levels: Vec<String>,
    /// Emitted column names (`factor_var::<lvl>` or `factor_var::<lvl>:var`).
    pub col_names: Vec<String>,
}

/// Fitted stage-1 `(cohort, event_time)` cell dictionary for `sunab(...)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SunAbState {
    /// Original parsed `sunab` specification.
    pub spec: SunAbSpec,
    /// Observed active `(cohort, event_time)` cells materialized as stage-1 indicator columns.
    pub cells: Vec<(i64, i64)>,
    /// Emitted stage-1 column names aligned with `cells`.
    pub col_names: Vec<String>,
    /// Observed never-treated control cohorts locked during training (empty if using `last_treated_control`).
    #[serde(default)]
    pub never_treated_cohorts: Vec<i64>,
    /// Observed treated cohorts locked during training.
    #[serde(default)]
    pub treated_cohorts: Vec<i64>,
    /// Maximum cohort `g_max` used as pre-adoption control when no never-treated units exist
    /// (rows with `period >= g_max` are excluded from the active sample).
    #[serde(default)]
    pub last_treated_control: Option<i64>,
}

/// Single observed stage-1 `(cohort, event_time)` cell materialized by `sunab(...)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SunAbCell {
    /// Treatment adoption cohort `g`.
    pub cohort: i64,
    /// Relative event time `e = period - cohort`.
    pub event_time: i64,
    /// Column index in the materialized main design matrix `X` (`0..ncols`).
    pub design_col_idx: usize,
    /// Stage-1 column name (e.g., `"period::-2:cohort::2"`).
    pub col_name: String,
}

/// One row of the sparse Sun–Abraham (2021) interaction-weighted aggregation map `M_IW`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SunAbTarget {
    /// Aggregated coefficient label (e.g., `"period::-2"` or `"ATT"` when `att == true`).
    pub label: String,
    /// Relative event time `Some(e)` when `att == false`, or `None` for the overall `ATT`.
    pub event_time: Option<i64>,
    /// Non-zero `(design_col_idx, weight)` entries summing to `1.0`.
    pub weights: Vec<(usize, f64)>,
}

/// Structured Sun–Abraham (2021) cohort-share aggregation metadata materialized alongside
/// [`DesignMatrix`] for two-stage interaction-weighted (IW) estimation and clustered VCOV.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SunAbMetadata {
    /// Original parsed `sunab(...)` specification.
    pub spec: SunAbSpec,
    /// Observed cohort values identified as never-treated controls (empty when `last_treated_control` is used).
    pub never_treated_cohorts: Vec<i64>,
    /// Maximum cohort `g_max` used as pre-adoption control when no never-treated units exist
    /// (observations with `period >= g_max` were dropped into `dropped_gmax_rows`).
    pub last_treated_control: Option<i64>,
    /// Original zero-based row indices dropped because `period >= g_max` in a no-never-treated panel.
    pub dropped_gmax_rows: Vec<usize>,
    /// Ordered treated cohort values represented in `cells`.
    pub treated_cohorts: Vec<i64>,
    /// Observed stage-1 `(cohort, event_time)` indicator cells in deterministic `(event_time, cohort)` order.
    pub cells: Vec<SunAbCell>,
    /// Per-retained-row `(cohort, event_time)` pairs (length `kept_rows.len()`), enabling exact
    /// active-weighted `M_IW` recomputation after observation weighting or HDFE singleton peeling.
    pub row_cohort_event: Vec<(i64, i64)>,
    /// Default unweighted (equal-row-weight on `kept_rows`) IW aggregation targets `M_IW`.
    pub targets: Vec<SunAbTarget>,
}

impl SunAbMetadata {
    /// Recompute exact sparse IW cohort-share targets `M_IW` for optional per-retained-row active
    /// weights (e.g. observation weights with `0.0` on HDFE-peeled singleton rows).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `row_weights` length differs from
    /// `self.row_cohort_event.len()`, [`SoError::NonFiniteInput`] if any weight is `NaN`/`±Inf`,
    /// or [`SoError::InvalidInput`] if any weight is negative or zero active targets remain.
    pub fn compute_targets(&self, row_weights: Option<&[f64]>) -> SoResult<Vec<SunAbTarget>> {
        let n = self.row_cohort_event.len();
        if let Some(w) = row_weights {
            if w.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "SunAbMetadata::compute_targets row_weights".to_owned(),
                    expected: n,
                    actual: w.len(),
                });
            }
            for (idx, &wi) in w.iter().enumerate() {
                if !wi.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "sunab_row_weights".to_owned(),
                        index: idx,
                    });
                }
                if wi < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "sunab row weight at index {idx} must be non-negative, got {wi}"
                    )));
                }
            }
        }

        let cell_map: BTreeMap<(i64, i64), usize> = self
            .cells
            .iter()
            .map(|c| ((c.cohort, c.event_time), c.design_col_idx))
            .collect();

        // Rescale active weights by `max_w` so extreme finite weight magnitudes (e.g. 1e305 or
        // 1e-305) never overflow or underflow the cohort-share denominators.
        let max_w = row_weights.map_or(1.0_f64, |ws| ws.iter().copied().fold(0.0_f64, f64::max));
        let inv_scale = if max_w > 0.0 { 1.0 / max_w } else { 1.0 };

        let mut cell_weights: BTreeMap<(i64, i64), f64> = BTreeMap::new();
        for (idx, &(g, e)) in self.row_cohort_event.iter().enumerate() {
            if cell_map.contains_key(&(g, e)) {
                let w = row_weights.map_or(1.0, |ws| ws[idx] * inv_scale);
                if w > 0.0 {
                    *cell_weights.entry((g, e)).or_insert(0.0) += w;
                }
            }
        }

        if self.spec.att {
            let mut entries: Vec<(usize, f64)> = Vec::new();
            let mut denom = 0.0_f64;
            for cell in &self.cells {
                if cell.event_time >= 0
                    && let Some(&w) = cell_weights.get(&(cell.cohort, cell.event_time))
                    && w > 0.0
                {
                    entries.push((cell.design_col_idx, w));
                    denom += w;
                }
            }
            if denom <= 0.0 || !denom.is_finite() {
                return Err(SoError::InvalidInput(
                    "sunab(..., att=true) has zero active post-treatment (e >= 0) weight"
                        .to_owned(),
                ));
            }
            for (_, w) in &mut entries {
                *w /= denom;
            }
            return Ok(vec![SunAbTarget {
                label: "ATT".to_owned(),
                event_time: None,
                weights: entries,
            }]);
        }

        let mut by_event: BTreeMap<i64, Vec<(usize, f64)>> = BTreeMap::new();
        for cell in &self.cells {
            if let Some(&w) = cell_weights.get(&(cell.cohort, cell.event_time))
                && w > 0.0
            {
                by_event
                    .entry(cell.event_time)
                    .or_default()
                    .push((cell.design_col_idx, w));
            }
        }

        let mut targets = Vec::with_capacity(by_event.len());
        for (e, mut entries) in by_event {
            let denom: f64 = entries.iter().map(|(_, w)| *w).sum();
            if denom <= 0.0 || !denom.is_finite() {
                continue;
            }
            for (_, w) in &mut entries {
                *w /= denom;
            }
            targets.push(SunAbTarget {
                label: format!("{}::{e}", self.spec.period_var),
                event_time: Some(e),
                weights: entries,
            });
        }

        if targets.is_empty() {
            return Err(SoError::InvalidInput(
                "sunab(...) produced zero active event-time aggregation targets".to_owned(),
            ));
        }

        Ok(targets)
    }

    /// Build the dense IW linear aggregation map `M_IW` of shape `(n_out_cols, n_design_cols)`
    /// together with its output column names.
    ///
    /// Non-`sunab` control columns are preserved with unit identity rows in their original order,
    /// while stage-1 `(cohort, event_time)` indicator columns are mapped via cohort shares into
    /// event-time (or `ATT`) rows.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::InvalidInput`] if column metadata
    /// or `row_weights` are inconsistent.
    pub fn aggregation_matrix(
        &self,
        n_design_cols: usize,
        design_col_names: &[String],
        row_weights: Option<&[f64]>,
    ) -> SoResult<(Mat<f64>, Vec<String>)> {
        if design_col_names.len() != n_design_cols {
            return Err(SoError::DimensionMismatch {
                context: "SunAbMetadata::aggregation_matrix design_col_names".to_owned(),
                expected: n_design_cols,
                actual: design_col_names.len(),
            });
        }
        let mut cell_cols: BTreeSet<usize> = BTreeSet::new();
        for cell in &self.cells {
            if cell.design_col_idx >= n_design_cols {
                return Err(SoError::InvalidInput(format!(
                    "sunab cell column index {} out of bounds for {n_design_cols} design columns",
                    cell.design_col_idx
                )));
            }
            cell_cols.insert(cell.design_col_idx);
        }
        let first_cell_col = cell_cols.iter().next().copied().unwrap_or(0);
        let targets = self.compute_targets(row_weights)?;

        let n_non_sunab = n_design_cols - cell_cols.len();
        let n_out = n_non_sunab + targets.len();
        let mut mat = Mat::<f64>::zeros(n_out, n_design_cols);
        let mut out_names = Vec::with_capacity(n_out);
        let mut out_row = 0usize;
        let mut inserted_targets = false;

        for (col_idx, col_name) in design_col_names.iter().enumerate() {
            if col_idx == first_cell_col && !inserted_targets {
                for target in &targets {
                    for &(src_col, w) in &target.weights {
                        mat[(out_row, src_col)] = w;
                    }
                    out_names.push(target.label.clone());
                    out_row += 1;
                }
                inserted_targets = true;
            }
            if !cell_cols.contains(&col_idx) {
                mat[(out_row, col_idx)] = 1.0;
                out_names.push(col_name.clone());
                out_row += 1;
            }
        }
        if !inserted_targets {
            for target in &targets {
                for &(src_col, w) in &target.weights {
                    mat[(out_row, src_col)] = w;
                }
                out_names.push(target.label.clone());
                out_row += 1;
            }
        }

        Ok((mat, out_names))
    }
}

/// Fitted stateful transform parameters stored inside [`FormulaEncoding`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FittedTransform {
    /// Fitted sample mean for `center(expr)`.
    Center {
        /// Training sample mean.
        mean: f64,
    },
    /// Fitted sample mean and Bessel-corrected standard deviation for `scale(expr)`.
    Scale {
        /// Training sample mean.
        mean: f64,
        /// Training sample standard deviation.
        std: f64,
    },
    /// Fitted polynomial basis (`poly(expr, degree, raw=...)`).
    Poly(PolyState),
    /// Fitted B-spline basis (`bs(expr, df, degree, intercept)`).
    BSpline(BSplineBasis),
    /// Fitted natural cubic spline basis (`ns(expr, df, intercept)`).
    NaturalSpline(NaturalSplineBasis),
    /// Fitted indicator/interaction level dictionary (`i(factor_var, [var], ...)`).
    Indicator(IndicatorState),
    /// Fitted stage-1 Sun–Abraham `(cohort, event_time)` cell dictionary (`sunab(...)`).
    SunAb(SunAbState),
}

/// Resolved categorical coding parameters for one factor occurrence inside a term.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodedCategorical {
    /// Underlying variable name in the input table.
    pub var: String,
    /// Resolved contrast coding scheme.
    pub contrast: ContrastKind,
    /// `true` for full $K \times K$ indicator coding, `false` for $K \times (K - 1)$ contrasts.
    pub full_rank: bool,
    /// Column names emitted for this categorical factor.
    pub col_names: Vec<String>,
}

/// Resolved factor entry inside an [`EncodedTerm`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncodedFactor {
    /// Original parsed factor.
    pub factor: Factor,
    /// Present when this factor is encoded categorically (either implicit categorical column or `C(...)`).
    pub categorical: Option<EncodedCategorical>,
}

/// Resolved term entry inside an [`EncodedBlock`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncodedTerm {
    /// Resolved factors forming this main effect or interaction.
    pub factors: Vec<EncodedFactor>,
}

/// Fitted encoding plan for one matrix block (`X`, `iv_endog`, `iv_instruments`, or random-effect `Z`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncodedBlock {
    /// Whether this block prepends an `(Intercept)` column of ones.
    pub has_intercept: bool,
    /// Resolved terms in canonical column order.
    pub terms: Vec<EncodedTerm>,
    /// Exact column names produced by this block.
    pub col_names: Vec<String>,
}

/// Fitted encoding plan for a high-dimensional fixed-effect dimension.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodedFixedEffect {
    /// Display name (`fe1`, `fe1:fe2`, `fe1[z]`, or `fe1[[z]]`).
    pub name: String,
    /// Source column names.
    pub vars: Vec<String>,
    /// Contiguous `0..G_k` observed level labels from training.
    pub levels: Vec<String>,
    /// Whether this fixed-effect dimension absorbs a group intercept (`true` for `fe` and
    /// `fe[z]`, `false` for slope-only `fe[[z]]`).
    #[serde(default = "default_true")]
    pub include_intercept: bool,
    /// Continuous varying-slope column names attached to this FE dimension.
    #[serde(default)]
    pub slope_vars: Vec<String>,
}

/// Fitted encoding plan for a mixed-effects random-effect block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncodedRandomEffect {
    /// Grouping factor display name (`group` or `g1:g2`).
    pub group_name: String,
    /// Source grouping column names.
    pub group_vars: Vec<String>,
    /// Contiguous `0..G` observed group labels from training.
    pub group_levels: Vec<String>,
    /// Design-column encoding block for this random-effect term.
    pub block: EncodedBlock,
    /// Whether random effects in this block have correlated covariance (`|` = `true`, `||` = `false`).
    pub correlated: bool,
}

/// Materialized mixed-effects random-effect specification ready for mixed-model solvers.
#[derive(Debug, Clone)]
pub struct RandomEffectSpec {
    /// Grouping factor name (e.g. `"group"` or `"g1:g2"`).
    pub group_name: String,
    /// Contiguous `0..group_levels.len()` group indices aligned with `kept_rows`.
    pub group_codes: Vec<usize>,
    /// Ordered level labels corresponding to `0..group_levels.len()`.
    pub group_levels: Vec<String>,
    /// Random-effect design matrix `Z_block` of shape `(kept_rows.len(), col_names.len())`.
    pub design: Mat<f64>,
    /// Names of the random-effect design columns (e.g. `["(Intercept)", "x"]`).
    pub col_names: Vec<String>,
    /// Whether the random-effects covariance block is correlated (`|` = `true`, `||` split = `false`).
    pub correlated: bool,
}

/// Stateful fitted encoding capturing all training-time formula state so out-of-sample
/// data transforms into an identically aligned [`DesignMatrix`] with zero data leakage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FormulaEncoding {
    /// Original formula source string.
    pub raw: String,
    /// Optional left-hand side response factor.
    pub lhs: Option<Factor>,
    /// Columns substituted for `.` wildcard during training (empty if `.` was not used).
    pub dot_vars: Vec<String>,
    /// Fitted plan for the main fixed-effects design matrix `X`.
    pub main: EncodedBlock,
    /// Fitted plans for absorbed high-dimensional fixed effects.
    pub fe_specs: Vec<EncodedFixedEffect>,
    /// Fitted plan for IV endogenous regressors (if present).
    pub iv_endog: Option<EncodedBlock>,
    /// Fitted plan for IV excluded instruments (if present).
    pub iv_instruments: Option<EncodedBlock>,
    /// Fitted plans for mixed-effects random-effect blocks.
    pub random_effects: Vec<EncodedRandomEffect>,
    /// Offset expressions (summed if multiple `offset(...)` terms appear).
    pub offsets: Vec<ArithExpr>,
    /// Fitted category level dictionaries keyed by source variable name.
    pub categorical_levels: IndexMap<String, CategoricalState>,
    /// Fitted numeric basis/scaling states keyed by factor canonical name.
    pub transforms: IndexMap<String, FittedTransform>,
    /// Missing-value policy recorded at training time.
    pub missing_policy: MissingPolicy,
}

impl FormulaEncoding {
    /// Column names of the main design matrix `X`.
    #[must_use]
    pub fn col_names(&self) -> &[String] {
        &self.main.col_names
    }

    /// Return a predictor-only clone of this encoding suitable for out-of-sample prediction
    /// and post-estimation (`lhs`, `fe_specs`, `iv_instruments`, and `random_effects` are cleared;
    /// `iv_endog` and `offsets` are retained only when requested).
    #[must_use]
    pub fn predictor_only(&self, include_iv_endog: bool, include_offsets: bool) -> Self {
        Self {
            raw: self.raw.clone(),
            lhs: None,
            dot_vars: self.dot_vars.clone(),
            main: self.main.clone(),
            fe_specs: Vec::new(),
            iv_endog: if include_iv_endog {
                self.iv_endog.clone()
            } else {
                None
            },
            iv_instruments: None,
            random_effects: Vec::new(),
            offsets: if include_offsets {
                self.offsets.clone()
            } else {
                Vec::new()
            },
            categorical_levels: self.categorical_levels.clone(),
            transforms: self.transforms.clone(),
            missing_policy: self.missing_policy,
        }
    }

    /// Evaluate the predictor design matrix `X` and its exact partial derivative `∂X / ∂var_name`
    /// (plus `offset` and `∂offset / ∂var_name` when offsets are present) using forward-mode
    /// [`Dual`] arithmetic from `so-autodiff`.
    ///
    /// Strictly predictor-only: `lhs`, `fe_specs`, `iv_instruments`, and `random_effects` never
    /// participate or omit rows. Any `±Inf` in referenced predictor or offset columns fails
    /// unconditionally with [`SoError::NonFiniteInput`], and [`MissingPolicy::Propagate`] is
    /// rejected with [`SoError::InvalidInput`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `missing` is [`MissingPolicy::Propagate`], `var_name`
    /// is categorical/boolean or absent from formula predictors/offsets, or a non-differentiable
    /// kink (`abs(0)`, `sqrt(0)`, `u^p` with `p < 1` at `0`, or B-spline knot multiplicity
    /// `>= degree`) is encountered; returns [`SoError::NonFiniteInput`] on non-finite inputs or
    /// overflows; returns [`SoError::NumericalInstability`] if a derivative overflows.
    pub fn transform_dual_wrt(
        &self,
        table: &TableView<'_>,
        var_name: &str,
        missing: MissingPolicy,
    ) -> SoResult<DualDesignEval> {
        transform_encoding_dual_wrt(self, table, var_name, missing)
    }

    /// Transform a new [`TableView`] using this fitted encoding and its recorded [`MissingPolicy`].
    ///
    /// If the response column(s) (`lhs`) are absent from `table` (typical during out-of-sample
    /// prediction), `DesignMatrix::y` is returned as `None` without error.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if required predictor/offset columns are missing, an unseen
    /// categorical level appears, or missing values violate the policy.
    pub fn transform(&self, table: &TableView<'_>) -> SoResult<DesignMatrix> {
        self.transform_with_policy(table, self.missing_policy)
    }

    /// Transform a new [`TableView`] using this fitted encoding with an explicit [`MissingPolicy`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if required predictor/offset columns are missing, an unseen
    /// categorical level appears, or missing values violate `missing`.
    pub fn transform_with_policy(
        &self,
        table: &TableView<'_>,
        missing: MissingPolicy,
    ) -> SoResult<DesignMatrix> {
        self.transform_with_aux(table, missing, &[], &[])
    }

    /// Transform a new [`TableView`] while atomically validating and listwise-aligning auxiliary
    /// external numeric slices (`aux_numeric`) and auxiliary table columns (`aux_table_cols`).
    ///
    /// Any `±Inf` in formula columns, `aux_numeric`, or `aux_table_cols` unconditionally fails
    /// with [`SoError::NonFiniteInput`] under all [`MissingPolicy`] variants.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if required columns are missing, auxiliary slice lengths mismatch
    /// `table.nrows()`, an unseen categorical level appears, or missing/non-finite values
    /// violate `missing`.
    pub fn transform_with_aux(
        &self,
        table: &TableView<'_>,
        missing: MissingPolicy,
        aux_numeric: &[(&str, &[f64])],
        aux_table_cols: &[&str],
    ) -> SoResult<DesignMatrix> {
        let nrows = table.nrows();
        if nrows == 0 {
            return Err(SoError::InsufficientObservations {
                context: "FormulaEncoding::transform".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        // Determine which optional parts (lhs, fe, iv, re) are present in the new table.
        let has_lhs = self
            .lhs
            .as_ref()
            .is_some_and(|f| factor_columns_present(f, table));
        let has_fe = !self.fe_specs.is_empty()
            && self.fe_specs.iter().all(|fe| {
                fe.vars.iter().all(|v| table.contains_column(v))
                    && fe.slope_vars.iter().all(|s| table.contains_column(s))
            });
        let has_iv_endog = self
            .iv_endog
            .as_ref()
            .is_some_and(|blk| block_columns_present(blk, table));
        let has_iv_instr = self
            .iv_instruments
            .as_ref()
            .is_some_and(|blk| block_columns_present(blk, table));
        let has_re = !self.random_effects.is_empty()
            && self.random_effects.iter().all(|re| {
                re.group_vars.iter().all(|v| table.contains_column(v))
                    && block_columns_present(&re.block, table)
            });

        // Pre-evaluate raw inputs & determine row validity mask.
        let mut valid = vec![true; nrows];
        let mut raw_cache = RawEvalCache::default();

        if has_lhs && let Some(lhs_factor) = &self.lhs {
            let vals = raw_cache.eval_numeric_factor(lhs_factor, table, nrows)?;
            apply_numeric_validity(&lhs_factor.canonical_name(), vals, &mut valid, missing)?;
        }

        validate_encoded_block_inputs(
            &self.main,
            table,
            nrows,
            &mut raw_cache,
            &mut valid,
            missing,
        )?;

        for offset_expr in &self.offsets {
            let vals = eval_arith_expr(offset_expr, table, nrows)?;
            apply_numeric_validity(&offset_expr.canonical_name(), &vals, &mut valid, missing)?;
        }

        let mut fe_raw_slopes: Vec<Vec<Vec<f64>>> = Vec::new();
        if has_fe {
            for fe in &self.fe_specs {
                let labels = eval_group_labels(&fe.vars, table, nrows)?;
                apply_label_validity(&fe.name, &labels, &mut valid, missing)?;
                let mut slope_cols = Vec::with_capacity(fe.slope_vars.len());
                for s_var in &fe.slope_vars {
                    let s_vals = column_to_f64_vec(table, s_var)?;
                    apply_numeric_validity(s_var, &s_vals, &mut valid, missing)?;
                    slope_cols.push(s_vals);
                }
                fe_raw_slopes.push(slope_cols);
            }
        }
        if has_iv_endog && let Some(blk) = &self.iv_endog {
            validate_encoded_block_inputs(blk, table, nrows, &mut raw_cache, &mut valid, missing)?;
        }
        if has_iv_instr && let Some(blk) = &self.iv_instruments {
            validate_encoded_block_inputs(blk, table, nrows, &mut raw_cache, &mut valid, missing)?;
        }
        if has_re {
            for re in &self.random_effects {
                let labels = eval_group_labels(&re.group_vars, table, nrows)?;
                apply_label_validity(&re.group_name, &labels, &mut valid, missing)?;
                validate_encoded_block_inputs(
                    &re.block,
                    table,
                    nrows,
                    &mut raw_cache,
                    &mut valid,
                    missing,
                )?;
            }
        }

        apply_auxiliary_validity(
            table,
            nrows,
            aux_numeric,
            aux_table_cols,
            &mut valid,
            missing,
        )?;

        let mut kept_rows = finalize_kept_rows(&valid, missing, "FormulaEncoding::transform")?;

        // If `main` contains a `sunab(...)` factor whose training sample used last-treated
        // control `g_max`, enforce the identical `period < g_max` active-sample filter before
        // materializing `y`, `x`, `fe_groups`, `fe_slopes`, and `offset`.
        if let Some(sunab_state) = find_block_sunab_state(&self.main, &self.transforms) {
            let periods = raw_cache.get_i64_var(&sunab_state.spec.period_var)?;
            kept_rows = filter_sunab_gmax_rows(
                &kept_rows,
                sunab_state,
                periods,
                "FormulaEncoding::transform",
            )?;
        }

        // Materialize response if available.
        let y = if has_lhs && let Some(lhs_factor) = &self.lhs {
            let col_vec =
                eval_fitted_scalar_factor(lhs_factor, &kept_rows, &raw_cache, &self.transforms)?;
            Some(Col::from_fn(kept_rows.len(), |i| col_vec[i]))
        } else {
            None
        };

        // Materialize main design matrix X.
        let x = eval_encoded_block(
            &self.main,
            &kept_rows,
            &raw_cache,
            &self.categorical_levels,
            &self.transforms,
        )?;

        // Materialize offsets.
        let offset = eval_offsets(&self.offsets, table, nrows, &kept_rows)?;

        // Materialize FE groups and optional varying slopes if present.
        let mut fe_groups = Vec::new();
        let mut fe_slopes = Vec::new();
        if has_fe {
            for (dim, (fe, raw_slope_cols)) in
                self.fe_specs.iter().zip(fe_raw_slopes.iter()).enumerate()
            {
                let labels = eval_group_labels(&fe.vars, table, nrows)?;
                let codes = map_labels_to_fitted_codes(
                    &fe.name,
                    &labels,
                    &kept_rows,
                    &fe.levels,
                    "fixed-effect",
                )?;
                fe_groups.push((fe.name.clone(), codes));
                if !fe.include_intercept || !fe.slope_vars.is_empty() {
                    let kept_slopes: Vec<Vec<f64>> = raw_slope_cols
                        .iter()
                        .map(|col| kept_rows.iter().map(|&r| col[r]).collect())
                        .collect();
                    let slope_refs: Vec<&[f64]> = kept_slopes.iter().map(Vec::as_slice).collect();
                    fe_slopes.push(HdfeSlopeSpec::new(dim, fe.include_intercept, &slope_refs)?);
                }
            }
        }

        // Materialize IV blocks if present.
        let iv_endog = if has_iv_endog && let Some(blk) = &self.iv_endog {
            let mat = eval_encoded_block(
                blk,
                &kept_rows,
                &raw_cache,
                &self.categorical_levels,
                &self.transforms,
            )?;
            Some((mat, blk.col_names.clone()))
        } else {
            None
        };
        let iv_instruments = if has_iv_instr && let Some(blk) = &self.iv_instruments {
            let mat = eval_encoded_block(
                blk,
                &kept_rows,
                &raw_cache,
                &self.categorical_levels,
                &self.transforms,
            )?;
            Some((mat, blk.col_names.clone()))
        } else {
            None
        };

        // Materialize random effects if present.
        let mut random_effects = Vec::new();
        if has_re {
            for re in &self.random_effects {
                let labels = eval_group_labels(&re.group_vars, table, nrows)?;
                let codes = map_labels_to_fitted_codes(
                    &re.group_name,
                    &labels,
                    &kept_rows,
                    &re.group_levels,
                    "random-effect group",
                )?;
                let design = eval_encoded_block(
                    &re.block,
                    &kept_rows,
                    &raw_cache,
                    &self.categorical_levels,
                    &self.transforms,
                )?;
                random_effects.push(RandomEffectSpec {
                    group_name: re.group_name.clone(),
                    group_codes: codes,
                    group_levels: re.group_levels.clone(),
                    design,
                    col_names: re.block.col_names.clone(),
                    correlated: re.correlated,
                });
            }
        }

        Ok(DesignMatrix {
            y,
            x,
            col_names: self.main.col_names.clone(),
            fe_groups,
            fe_slopes,
            sunab: None,
            iv_endog,
            iv_instruments,
            random_effects,
            offset,
            kept_rows,
            encoding: self.clone(),
        })
    }
}

/// Materialized regression/panel/IV/mixed-effects design matrix returned by [`Formula::materialize`]
/// and [`FormulaEncoding::transform`].
#[derive(Debug, Clone)]
pub struct DesignMatrix {
    /// Response vector `y` of length `kept_rows.len()`, or `None` for one-sided / prediction-only tables.
    pub y: Option<Col<f64>>,
    /// Main design matrix `X` of shape `(kept_rows.len(), col_names.len())`.
    pub x: Mat<f64>,
    /// Column names corresponding to columns of `x`.
    pub col_names: Vec<String>,
    /// Absorbed fixed-effects group codes (`(name, codes)` with contiguous `0..G_k` codes ready for `so_linalg::HdfeSpec`).
    pub fe_groups: Vec<(String, Vec<usize>)>,
    /// Materialized continuous varying-slope specifications (`so_linalg::HdfeSlopeSpec`)
    /// aligned with `kept_rows` and `fe_groups` dimensions (`fe[z]`, `fe[[z]]`).
    pub fe_slopes: Vec<HdfeSlopeSpec>,
    /// Structured Sun–Abraham (2021) metadata and `M_IW` cohort-share aggregation map when the
    /// formula contains `sunab(...)`.
    pub sunab: Option<SunAbMetadata>,
    /// Endogenous regressor matrix and column names when an IV block is present.
    pub iv_endog: Option<(Mat<f64>, Vec<String>)>,
    /// Excluded instrument matrix and column names when an IV block is present.
    pub iv_instruments: Option<(Mat<f64>, Vec<String>)>,
    /// Materialized `lme4`-style mixed-effects random-effect specifications.
    pub random_effects: Vec<RandomEffectSpec>,
    /// Optional summed offset vector aligned with `kept_rows`.
    pub offset: Option<Vec<f64>>,
    /// Original zero-based row indices retained from the input [`TableView`].
    pub kept_rows: Vec<usize>,
    /// Fitted stateful encoding for out-of-sample prediction transforms.
    pub encoding: FormulaEncoding,
}

impl DesignMatrix {
    /// Number of retained observations (`x.nrows()`).
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.x.nrows()
    }

    /// Number of columns in the main design matrix (`x.ncols()`).
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.x.ncols()
    }

    /// Return `true` iff `kept_rows` contains an interior omission gap
    /// (`kept_rows[i + 1] - kept_rows[i] > 1`).
    #[must_use]
    pub fn has_interior_omission(&self) -> bool {
        MissingPolicy::has_interior_omission(&self.kept_rows)
    }
}

impl Formula {
    /// Materialize this formula while atomically validating and listwise-aligning auxiliary
    /// external numeric slices (e.g., `weights`, `offset`) and auxiliary table columns (e.g.,
    /// survival `duration`, `event`, `strata`, `cluster`, or `time` columns).
    ///
    /// - Every slice in `aux_numeric` must have length `table.nrows()`.
    /// - Any `±Inf` in formula inputs, `aux_numeric`, or numeric `aux_table_cols` unconditionally
    ///   returns [`SoError::NonFiniteInput`] under all [`MissingPolicy`] variants.
    /// - Under [`MissingPolicy::Omit`], rows with `NaN` or negative categorical codes (`< 0`) in
    ///   either formula terms or auxiliary columns are omitted **before** fitting stateful
    ///   transforms (`center`, `scale`, `poly`, `bs`, `ns`) and contiguous `fe_groups` codes.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if referenced or auxiliary columns are missing, slice lengths mismatch,
    /// `±Inf` or finite-input transform domain errors occur, or all rows are dropped.
    pub fn materialize_with_aux(
        &self,
        table: &TableView<'_>,
        missing: MissingPolicy,
        aux_numeric: &[(&str, &[f64])],
        aux_table_cols: &[&str],
    ) -> SoResult<DesignMatrix> {
        materialize_formula_with_aux(self, table, missing, aux_numeric, aux_table_cols)
    }
}

/// Validate that every `ColumnView::I64` column referenced numerically by `formula`
/// (`lhs` and non-categorical main-part terms, after `.` wildcard expansion) satisfies
/// `|v| <= 2^53` so conversion to `f64` is strictly lossless.
pub(crate) fn validate_formula_lossless_numeric_i64(
    formula: &Formula,
    context: &str,
    table: &TableView<'_>,
) -> SoResult<()> {
    const MAX_EXACT_F64_INT: u64 = 1_u64 << 53;

    let main_terms = if formula.contains_dot() {
        let excluded = collect_dot_excluded_vars(formula);
        let dot_vars: Vec<String> = table
            .column_names()
            .into_iter()
            .filter(|name| !excluded.contains(*name))
            .map(str::to_owned)
            .collect();
        if dot_vars.is_empty() {
            return Err(SoError::FormulaError(
                "`.` wildcard expanded to zero predictor columns".to_owned(),
            ));
        }
        let dot_ast = build_dot_addition_ast(&dot_vars)?;
        let substituted = formula.main_rhs_ast.substitute_dot(&dot_ast);
        let any_fe_intercept = formula.fe_terms.iter().any(|fe| fe.include_intercept);
        let expanded = expand_formula_expr(&substituted, !any_fe_intercept)?;
        expanded.terms
    } else {
        formula.terms.clone()
    };

    let mut numeric_vars: IndexSet<String> = IndexSet::new();
    let collect_numeric_factor = |factor: &Factor, out: &mut IndexSet<String>| match factor {
        Factor::Categorical { .. } | Factor::Dot | Factor::SunAb(_) => {}
        Factor::Indicator(spec) => {
            if let Some(var) = &spec.interact_var {
                out.insert(var.clone());
            }
        }
        other => other.referenced_vars(out),
    };

    if let Some(lhs_factor) = &formula.lhs {
        collect_numeric_factor(lhs_factor, &mut numeric_vars);
    }
    for term in &main_terms {
        for factor in &term.factors {
            collect_numeric_factor(factor, &mut numeric_vars);
        }
    }
    for fe in &formula.fe_terms {
        for slope_var in &fe.slope_vars {
            numeric_vars.insert(slope_var.clone());
        }
    }

    for col_name in &numeric_vars {
        if let Ok(ColumnView::I64(slice)) = table.column(col_name) {
            for (row, &v) in slice.iter().enumerate() {
                if v.unsigned_abs() > MAX_EXACT_F64_INT {
                    return Err(SoError::InvalidInput(format!(
                        "{context}: numeric column `{col_name}` integer value {v} at row {row} exceeds lossless f64 integer range ±2^53"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Top-level materialization entry point invoked by [`Formula::materialize`].
pub(crate) fn materialize_formula(
    formula: &Formula,
    table: &TableView<'_>,
    missing: MissingPolicy,
) -> SoResult<DesignMatrix> {
    materialize_formula_with_aux(formula, table, missing, &[], &[])
}

fn materialize_formula_with_aux(
    formula: &Formula,
    table: &TableView<'_>,
    missing: MissingPolicy,
    aux_numeric: &[(&str, &[f64])],
    aux_table_cols: &[&str],
) -> SoResult<DesignMatrix> {
    let nrows = table.nrows();
    if nrows == 0 {
        return Err(SoError::InsufficientObservations {
            context: "Formula::materialize".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    // 1. Resolve `.` wildcard if present in the main RHS expression.
    let any_fe_intercept = formula.fe_terms.iter().any(|fe| fe.include_intercept);
    let (dot_vars, main_has_intercept, main_terms) = if formula.contains_dot() {
        let mut excluded = collect_dot_excluded_vars(formula);
        for &aux_col in aux_table_cols {
            excluded.insert(aux_col.to_owned());
        }
        let dot_vars: Vec<String> = table
            .column_names()
            .into_iter()
            .filter(|name| !excluded.contains(*name))
            .map(str::to_owned)
            .collect();
        if dot_vars.is_empty() {
            return Err(SoError::FormulaError(
                "`.` wildcard expanded to zero predictor columns".to_owned(),
            ));
        }
        let dot_ast = build_dot_addition_ast(&dot_vars)?;
        let substituted = formula.main_rhs_ast.substitute_dot(&dot_ast);
        let expanded = expand_formula_expr(&substituted, !any_fe_intercept)?;
        let has_int = !any_fe_intercept && expanded.has_intercept;
        (dot_vars, has_int, expanded.terms)
    } else {
        (Vec::new(), formula.has_intercept, formula.terms.clone())
    };

    // 2. Pre-evaluate all referenced numeric/categorical raw columns and compute row validity.
    let mut valid = vec![true; nrows];
    let mut raw_cache = RawEvalCache::default();

    if let Some(lhs_factor) = &formula.lhs {
        let vals = raw_cache.eval_numeric_factor(lhs_factor, table, nrows)?;
        apply_numeric_validity(&lhs_factor.canonical_name(), vals, &mut valid, missing)?;
    }

    validate_terms_inputs(
        &main_terms,
        table,
        nrows,
        &mut raw_cache,
        &mut valid,
        missing,
    )?;

    for offset_expr in &formula.offsets {
        let vals = eval_arith_expr(offset_expr, table, nrows)?;
        apply_numeric_validity(&offset_expr.canonical_name(), &vals, &mut valid, missing)?;
    }

    let mut fe_raw_labels: Vec<RawGroupLabels> = Vec::with_capacity(formula.fe_terms.len());
    let mut fe_raw_slopes: Vec<Vec<Vec<f64>>> = Vec::with_capacity(formula.fe_terms.len());
    for fe in &formula.fe_terms {
        let (labels, declared) = eval_group_labels_with_declared(&fe.vars, table, nrows)?;
        let name = fe.name();
        apply_label_validity(&name, &labels, &mut valid, missing)?;
        fe_raw_labels.push(RawGroupLabels {
            name,
            labels,
            declared,
        });
        let mut slope_cols = Vec::with_capacity(fe.slope_vars.len());
        for s_var in &fe.slope_vars {
            let s_vals = column_to_f64_vec(table, s_var)?;
            apply_numeric_validity(s_var, &s_vals, &mut valid, missing)?;
            slope_cols.push(s_vals);
        }
        fe_raw_slopes.push(slope_cols);
    }

    if let Some(iv) = &formula.iv {
        validate_terms_inputs(&iv.endog, table, nrows, &mut raw_cache, &mut valid, missing)?;
        validate_terms_inputs(
            &iv.instruments,
            table,
            nrows,
            &mut raw_cache,
            &mut valid,
            missing,
        )?;
    }

    let mut re_raw_labels: Vec<RawGroupLabels> = Vec::with_capacity(formula.random_effects.len());
    for re in &formula.random_effects {
        let (labels, declared) = eval_group_labels_with_declared(&re.group_vars, table, nrows)?;
        let name = re.group_name();
        apply_label_validity(&name, &labels, &mut valid, missing)?;
        validate_terms_inputs(&re.terms, table, nrows, &mut raw_cache, &mut valid, missing)?;
        re_raw_labels.push(RawGroupLabels {
            name,
            labels,
            declared,
        });
    }

    apply_auxiliary_validity(
        table,
        nrows,
        aux_numeric,
        aux_table_cols,
        &mut valid,
        missing,
    )?;

    let mut kept_rows = finalize_kept_rows(&valid, missing, "Formula::materialize")?;

    // 2b. If `sunab(...)` appears in `main_terms`, validate never-treated disambiguation and
    //     apply the `t >= g_max` last-treated control drop BEFORE fitting transforms and FEs.
    let sunab_spec_opt: Option<&SunAbSpec> = main_terms.iter().find_map(|term| {
        term.factors.iter().find_map(|f| match f {
            Factor::SunAb(spec) => Some(spec),
            _ => None,
        })
    });
    let mut prepared_sunab: Option<PreparedSunAb> = None;
    if let Some(spec) = sunab_spec_opt {
        let prep = prepare_sunab_sample(spec, &raw_cache, &kept_rows)?;
        kept_rows = prep.kept_rows.clone();
        prepared_sunab = Some(prep);
    }

    // 3. Fit stateful transforms & categorical encodings strictly on retained rows.
    let mut categorical_levels: IndexMap<String, CategoricalState> = IndexMap::new();
    let mut transforms: IndexMap<String, FittedTransform> = IndexMap::new();

    if let Some(lhs_factor) = &formula.lhs {
        fit_factor_transform(lhs_factor, &kept_rows, &raw_cache, &mut transforms)?;
    }

    let mut sunab_metadata: Option<SunAbMetadata> = None;
    let main_block = fit_encoded_block(
        main_has_intercept,
        any_fe_intercept,
        &main_terms,
        table,
        &kept_rows,
        &raw_cache,
        &mut categorical_levels,
        &mut transforms,
        prepared_sunab.as_ref(),
        &mut sunab_metadata,
    )?;

    let mut unused_sunab_meta: Option<SunAbMetadata> = None;
    let (iv_endog_block, iv_instr_block) = if let Some(iv) = &formula.iv {
        let endog_blk = fit_encoded_block(
            false,
            false,
            &iv.endog,
            table,
            &kept_rows,
            &raw_cache,
            &mut categorical_levels,
            &mut transforms,
            None,
            &mut unused_sunab_meta,
        )?;
        let instr_blk = fit_encoded_block(
            false,
            false,
            &iv.instruments,
            table,
            &kept_rows,
            &raw_cache,
            &mut categorical_levels,
            &mut transforms,
            None,
            &mut unused_sunab_meta,
        )?;
        (Some(endog_blk), Some(instr_blk))
    } else {
        (None, None)
    };

    let mut encoded_fe_specs = Vec::with_capacity(formula.fe_terms.len());
    let mut fe_groups = Vec::with_capacity(formula.fe_terms.len());
    let mut fe_slopes = Vec::new();
    for (dim, ((fe, raw), raw_slope_cols)) in formula
        .fe_terms
        .iter()
        .zip(fe_raw_labels.iter())
        .zip(fe_raw_slopes.iter())
        .enumerate()
    {
        let (levels, codes) = fit_contiguous_group_codes(
            &raw.name,
            &raw.labels,
            raw.declared.as_deref(),
            &kept_rows,
        )?;
        encoded_fe_specs.push(EncodedFixedEffect {
            name: raw.name.clone(),
            vars: fe.vars.clone(),
            levels,
            include_intercept: fe.include_intercept,
            slope_vars: fe.slope_vars.clone(),
        });
        fe_groups.push((raw.name.clone(), codes));
        if !fe.include_intercept || !fe.slope_vars.is_empty() {
            let kept_slopes: Vec<Vec<f64>> = raw_slope_cols
                .iter()
                .map(|col| kept_rows.iter().map(|&r| col[r]).collect())
                .collect();
            let slope_refs: Vec<&[f64]> = kept_slopes.iter().map(Vec::as_slice).collect();
            fe_slopes.push(HdfeSlopeSpec::new(dim, fe.include_intercept, &slope_refs)?);
        }
    }

    let mut encoded_re_specs = Vec::with_capacity(formula.random_effects.len());
    let mut random_effects = Vec::with_capacity(formula.random_effects.len());
    for (re, raw) in formula.random_effects.iter().zip(re_raw_labels.iter()) {
        let (group_levels, group_codes) = fit_contiguous_group_codes(
            &raw.name,
            &raw.labels,
            raw.declared.as_deref(),
            &kept_rows,
        )?;
        let re_block = fit_encoded_block(
            re.has_intercept,
            false,
            &re.terms,
            table,
            &kept_rows,
            &raw_cache,
            &mut categorical_levels,
            &mut transforms,
            None,
            &mut unused_sunab_meta,
        )?;
        let design = eval_encoded_block(
            &re_block,
            &kept_rows,
            &raw_cache,
            &categorical_levels,
            &transforms,
        )?;
        random_effects.push(RandomEffectSpec {
            group_name: raw.name.clone(),
            group_codes,
            group_levels: group_levels.clone(),
            design,
            col_names: re_block.col_names.clone(),
            correlated: re.correlated,
        });
        encoded_re_specs.push(EncodedRandomEffect {
            group_name: raw.name.clone(),
            group_vars: re.group_vars.clone(),
            group_levels,
            block: re_block,
            correlated: re.correlated,
        });
    }

    // 4. Materialize response, main X, IV matrices, and offset.
    let y = if let Some(lhs_factor) = &formula.lhs {
        let col_vec = eval_fitted_scalar_factor(lhs_factor, &kept_rows, &raw_cache, &transforms)?;
        Some(Col::from_fn(kept_rows.len(), |i| col_vec[i]))
    } else {
        None
    };

    let x = eval_encoded_block(
        &main_block,
        &kept_rows,
        &raw_cache,
        &categorical_levels,
        &transforms,
    )?;

    let iv_endog = if let Some(blk) = &iv_endog_block {
        let mat = eval_encoded_block(
            blk,
            &kept_rows,
            &raw_cache,
            &categorical_levels,
            &transforms,
        )?;
        Some((mat, blk.col_names.clone()))
    } else {
        None
    };
    let iv_instruments = if let Some(blk) = &iv_instr_block {
        let mat = eval_encoded_block(
            blk,
            &kept_rows,
            &raw_cache,
            &categorical_levels,
            &transforms,
        )?;
        Some((mat, blk.col_names.clone()))
    } else {
        None
    };

    let offset = eval_offsets(&formula.offsets, table, nrows, &kept_rows)?;
    let col_names = main_block.col_names.clone();

    let encoding = FormulaEncoding {
        raw: formula.raw.clone(),
        lhs: formula.lhs.clone(),
        dot_vars,
        main: main_block,
        fe_specs: encoded_fe_specs,
        iv_endog: iv_endog_block,
        iv_instruments: iv_instr_block,
        random_effects: encoded_re_specs,
        offsets: formula.offsets.clone(),
        categorical_levels,
        transforms,
        missing_policy: missing,
    };

    Ok(DesignMatrix {
        y,
        x,
        col_names,
        fe_groups,
        fe_slopes,
        sunab: sunab_metadata,
        iv_endog,
        iv_instruments,
        random_effects,
        offset,
        kept_rows,
        encoding,
    })
}

fn collect_dot_excluded_vars(formula: &Formula) -> IndexSet<String> {
    let mut excluded = IndexSet::new();
    if let Some(lhs) = &formula.lhs {
        lhs.referenced_vars(&mut excluded);
    }
    collect_ast_dot_excluded_vars(&formula.main_rhs_ast, &mut excluded);
    for fe in &formula.fe_terms {
        fe.referenced_vars(&mut excluded);
    }
    if let Some(iv) = &formula.iv {
        for t in &iv.endog {
            t.referenced_vars(&mut excluded);
        }
        for t in &iv.instruments {
            t.referenced_vars(&mut excluded);
        }
    }
    for re in &formula.random_effects {
        for v in &re.group_vars {
            excluded.insert(v.clone());
        }
    }
    for off in &formula.offsets {
        off.referenced_vars(&mut excluded);
    }
    excluded
}

fn collect_ast_dot_excluded_vars(expr: &FormulaExpr, out: &mut IndexSet<String>) {
    match expr {
        FormulaExpr::Atom(Factor::SunAb(spec)) => {
            out.insert(spec.cohort_var.clone());
            out.insert(spec.period_var.clone());
        }
        FormulaExpr::Atom(Factor::Indicator(spec)) => {
            out.insert(spec.factor_var.clone());
        }
        FormulaExpr::Empty
        | FormulaExpr::Intercept(_)
        | FormulaExpr::Atom(_)
        | FormulaExpr::Offset(_) => {}
        FormulaExpr::RandomEffect { lhs, group, .. } => {
            collect_ast_dot_excluded_vars(lhs, out);
            collect_ast_dot_excluded_vars(group, out);
        }
        FormulaExpr::UnaryMinus(e) | FormulaExpr::Power(e, _) => {
            collect_ast_dot_excluded_vars(e, out);
        }
        FormulaExpr::Add(a, b)
        | FormulaExpr::Sub(a, b)
        | FormulaExpr::Cross(a, b)
        | FormulaExpr::Nest(a, b)
        | FormulaExpr::Interact(a, b) => {
            collect_ast_dot_excluded_vars(a, out);
            collect_ast_dot_excluded_vars(b, out);
        }
    }
}

pub(crate) fn find_block_sunab_state<'a>(
    block: &EncodedBlock,
    transforms: &'a IndexMap<String, FittedTransform>,
) -> Option<&'a SunAbState> {
    for term in &block.terms {
        for ef in &term.factors {
            if matches!(ef.factor, Factor::SunAb(_)) {
                let key = ef.factor.canonical_name();
                if let Some(FittedTransform::SunAb(st)) = transforms.get(&key) {
                    return Some(st);
                }
            }
        }
    }
    None
}

pub(crate) fn filter_sunab_gmax_rows(
    kept_rows: &[usize],
    state: &SunAbState,
    periods: &[Option<i64>],
    context: &str,
) -> SoResult<Vec<usize>> {
    let Some(g_max) = state.last_treated_control else {
        return Ok(kept_rows.to_vec());
    };
    let filtered: Vec<usize> = kept_rows
        .iter()
        .copied()
        .filter(|&r| match periods[r] {
            Some(t) => t < g_max,
            None => true,
        })
        .collect();
    if filtered.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: format!("{context} (all rows dropped by sunab period >= g_max ({g_max}))"),
            required: 1,
            actual: 0,
        });
    }
    Ok(filtered)
}

pub(crate) fn validate_sunab_zero_cell(
    state: &SunAbState,
    cohort: i64,
    event_time: i64,
    key: &str,
    src_row: usize,
) -> SoResult<()> {
    let is_control =
        state.never_treated_cohorts.contains(&cohort) || state.last_treated_control == Some(cohort);
    let is_ref_period =
        state.treated_cohorts.contains(&cohort) && state.spec.ref_p.contains(&event_time);
    if is_control || is_ref_period {
        Ok(())
    } else {
        Err(SoError::InvalidInput(format!(
            "unseen sunab (cohort={cohort}, event_time={event_time}) cell at row {src_row} in `{key}` (treated cohorts: {:?}, never-treated cohorts: {:?}, last-treated control: {:?}, ref_p: {:?})",
            state.treated_cohorts,
            state.never_treated_cohorts,
            state.last_treated_control,
            state.spec.ref_p
        )))
    }
}

fn build_dot_addition_ast(dot_vars: &[String]) -> SoResult<FormulaExpr> {
    dot_vars
        .iter()
        .map(|name| FormulaExpr::Atom(Factor::Var(name.clone())))
        .reduce(|acc, next| FormulaExpr::Add(Box::new(acc), Box::new(next)))
        .ok_or_else(|| {
            SoError::FormulaError("`.` wildcard expanded to zero predictor columns".to_owned())
        })
}

pub(crate) type LabelData = (Vec<Option<String>>, Option<Vec<String>>);

struct RawGroupLabels {
    name: String,
    labels: Vec<Option<String>>,
    declared: Option<Vec<String>>,
}

/// Cache of raw pre-transform numeric slices, operand-magnitude reference scales, label vectors,
/// and exact integer vectors (`sunab` cohort/period).
#[derive(Default)]
struct RawEvalCache {
    numeric: IndexMap<String, Vec<f64>>,
    numeric_scales: IndexMap<String, Vec<f64>>,
    labels: IndexMap<String, LabelData>,
    integers: IndexMap<String, Vec<Option<i64>>>,
}

impl RawEvalCache {
    fn eval_numeric_factor(
        &mut self,
        factor: &Factor,
        table: &TableView<'_>,
        nrows: usize,
    ) -> SoResult<&[f64]> {
        let key = raw_numeric_key(factor);
        if !self.numeric.contains_key(&key) {
            let (values, scales) = compute_raw_numeric_factor_with_scale(factor, table, nrows)?;
            self.numeric.insert(key.clone(), values);
            self.numeric_scales.insert(key.clone(), scales);
        }
        self.numeric
            .get(&key)
            .map(Vec::as_slice)
            .ok_or_else(|| SoError::FormulaError(format!("missing cached numeric factor `{key}`")))
    }

    fn eval_numeric_var(&mut self, var: &str, table: &TableView<'_>) -> SoResult<&[f64]> {
        let key = format!("factor:{var}");
        if !self.numeric.contains_key(&key) {
            let values = column_to_f64_vec(table, var)?;
            let scales = values.iter().map(|x| x.abs()).collect();
            self.numeric.insert(key.clone(), values);
            self.numeric_scales.insert(key.clone(), scales);
        }
        self.numeric
            .get(&key)
            .map(Vec::as_slice)
            .ok_or_else(|| SoError::FormulaError(format!("missing cached numeric var `{var}`")))
    }

    fn get_numeric_var(&self, var: &str) -> SoResult<&[f64]> {
        let key = format!("factor:{var}");
        self.numeric
            .get(&key)
            .map(Vec::as_slice)
            .ok_or_else(|| SoError::FormulaError(format!("missing cached numeric var `{var}`")))
    }

    fn eval_i64_var(&mut self, var: &str, table: &TableView<'_>) -> SoResult<&[Option<i64>]> {
        if !self.integers.contains_key(var) {
            let vals = column_to_opt_i64_vec(table, var)?;
            self.integers.insert(var.to_owned(), vals);
        }
        self.integers
            .get(var)
            .map(Vec::as_slice)
            .ok_or_else(|| SoError::FormulaError(format!("missing cached integer var `{var}`")))
    }

    fn get_i64_var(&self, var: &str) -> SoResult<&[Option<i64>]> {
        self.integers
            .get(var)
            .map(Vec::as_slice)
            .ok_or_else(|| SoError::FormulaError(format!("missing cached integer var `{var}`")))
    }

    fn get_numeric_factor(&self, factor: &Factor) -> SoResult<&[f64]> {
        let key = raw_numeric_key(factor);
        self.numeric
            .get(&key)
            .map(Vec::as_slice)
            .ok_or_else(|| SoError::FormulaError(format!("missing cached numeric factor `{key}`")))
    }

    fn get_numeric_scale(&self, factor: &Factor, kept_rows: &[usize]) -> f64 {
        let key = raw_numeric_key(factor);
        self.numeric_scales.get(&key).map_or(0.0, |scales| {
            kept_rows
                .iter()
                .map(|&r| scales[r])
                .filter(|v| v.is_finite())
                .fold(0.0_f64, f64::max)
        })
    }

    fn eval_categorical_var(&mut self, var: &str, table: &TableView<'_>) -> SoResult<&LabelData> {
        if !self.labels.contains_key(var) {
            let res = column_to_labels(table, var)?;
            self.labels.insert(var.to_owned(), res);
        }
        self.labels
            .get(var)
            .ok_or_else(|| SoError::FormulaError(format!("missing cached labels for `{var}`")))
    }

    fn get_categorical_labels(&self, var: &str) -> SoResult<&[Option<String>]> {
        self.labels
            .get(var)
            .map(|(labels, _)| labels.as_slice())
            .ok_or_else(|| SoError::FormulaError(format!("missing cached labels for `{var}`")))
    }
}

fn raw_numeric_key(factor: &Factor) -> String {
    match factor {
        Factor::Center(e)
        | Factor::Scale(e)
        | Factor::Poly { expr: e, .. }
        | Factor::BSpline { expr: e, .. }
        | Factor::NaturalSpline { expr: e, .. } => format!("expr:{}", e.canonical_name()),
        _ => format!("factor:{}", factor.canonical_name()),
    }
}

struct EvalNumeric {
    values: Vec<f64>,
    raw_missing: Vec<bool>,
    scales: Vec<f64>,
}

fn apply_unary_guarded(name: &str, op: UnaryArithOp, input: EvalNumeric) -> SoResult<EvalNumeric> {
    let n = input.values.len();
    let mut out = Vec::with_capacity(n);
    let mut scales = Vec::with_capacity(n);
    for (idx, ((&x, &is_missing), &in_scale)) in input
        .values
        .iter()
        .zip(input.raw_missing.iter())
        .zip(input.scales.iter())
        .enumerate()
    {
        if is_missing {
            out.push(f64::NAN);
            scales.push(f64::NAN);
            continue;
        }
        let val = match op {
            UnaryArithOp::Neg => -x,
            UnaryArithOp::Log => x.ln(),
            UnaryArithOp::Exp => x.exp(),
            UnaryArithOp::Sqrt => x.sqrt(),
            UnaryArithOp::Abs => x.abs(),
        };
        if val.is_infinite() {
            return Err(SoError::NonFiniteInput {
                name: name.to_owned(),
                index: idx,
            });
        }
        if val.is_nan() {
            return Err(SoError::InvalidInput(format!(
                "formula transform `{name}` produced NaN from finite input {x} at row {idx}"
            )));
        }
        let sc = match op {
            UnaryArithOp::Neg | UnaryArithOp::Abs => in_scale,
            UnaryArithOp::Log | UnaryArithOp::Exp | UnaryArithOp::Sqrt => val.abs(),
        };
        out.push(val);
        scales.push(sc);
    }
    Ok(EvalNumeric {
        values: out,
        raw_missing: input.raw_missing,
        scales,
    })
}

fn compute_raw_numeric_factor_with_scale(
    factor: &Factor,
    table: &TableView<'_>,
    nrows: usize,
) -> SoResult<(Vec<f64>, Vec<f64>)> {
    match factor {
        Factor::Var(name) => {
            let v = column_to_f64_vec(table, name)?;
            let s = v.iter().map(|x| x.abs()).collect();
            Ok((v, s))
        }
        Factor::Identity(e)
        | Factor::Center(e)
        | Factor::Scale(e)
        | Factor::Poly { expr: e, .. }
        | Factor::BSpline { expr: e, .. }
        | Factor::NaturalSpline { expr: e, .. } => {
            let ev = eval_arith_expr_guarded(e, table, nrows)?;
            Ok((ev.values, ev.scales))
        }
        Factor::Log(e) => {
            let inner = eval_arith_expr_guarded(e, table, nrows)?;
            let ev = apply_unary_guarded(&factor.canonical_name(), UnaryArithOp::Log, inner)?;
            Ok((ev.values, ev.scales))
        }
        Factor::Exp(e) => {
            let inner = eval_arith_expr_guarded(e, table, nrows)?;
            let ev = apply_unary_guarded(&factor.canonical_name(), UnaryArithOp::Exp, inner)?;
            Ok((ev.values, ev.scales))
        }
        Factor::Sqrt(e) => {
            let inner = eval_arith_expr_guarded(e, table, nrows)?;
            let ev = apply_unary_guarded(&factor.canonical_name(), UnaryArithOp::Sqrt, inner)?;
            Ok((ev.values, ev.scales))
        }
        Factor::Abs(e) => {
            let inner = eval_arith_expr_guarded(e, table, nrows)?;
            let ev = apply_unary_guarded(&factor.canonical_name(), UnaryArithOp::Abs, inner)?;
            Ok((ev.values, ev.scales))
        }
        Factor::Lag { var, k } => {
            let base = column_to_f64_vec(table, var)?;
            let out = eval_lag_vec(&base, *k);
            let s = out.iter().map(|x| x.abs()).collect();
            Ok((out, s))
        }
        Factor::Diff { var, k } => {
            let base = column_to_f64_vec(table, var)?;
            let out = eval_diff_vec(&base, *k, &factor.canonical_name())?;
            let s = base.iter().map(|x| x.abs()).collect();
            Ok((out, s))
        }
        Factor::Dot | Factor::Categorical { .. } | Factor::Indicator(_) | Factor::SunAb(_) => {
            Err(SoError::FormulaError(format!(
                "`{}` cannot be evaluated as a scalar numeric column",
                factor.canonical_name()
            )))
        }
    }
}

/// Extract an exact integer column (`I64` or integer-valued `F64`), rejecting `±Inf`
/// unconditionally and rejecting non-integer finite floats or `Bool`/`Categorical`.
pub(crate) fn column_to_opt_i64_vec(
    table: &TableView<'_>,
    name: &str,
) -> SoResult<Vec<Option<i64>>> {
    const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0; // 2^53

    let col = table.column(name)?;
    match col {
        ColumnView::I64(s) => Ok(s.iter().map(|&v| Some(v)).collect()),
        ColumnView::F64(s) => {
            let mut out = Vec::with_capacity(s.len());
            for (idx, &v) in s.iter().enumerate() {
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: name.to_owned(),
                        index: idx,
                    });
                }
                if v.is_nan() {
                    out.push(None);
                } else {
                    if v.fract() != 0.0 || v.abs() > MAX_EXACT_F64_INT {
                        return Err(SoError::InvalidInput(format!(
                            "integer column `{name}` contains non-integer or out-of-range value {v} at row {idx}"
                        )));
                    }
                    out.push(Some(v as i64));
                }
            }
            Ok(out)
        }
        ColumnView::Bool(_) | ColumnView::Categorical { .. } => {
            Err(SoError::InvalidInput(format!(
                "column `{name}` has dtype `{}` and cannot be used as an integer cohort/period column in `sunab(...)`",
                col.dtype_name()
            )))
        }
    }
}

pub(crate) fn apply_i64_validity(
    name: &str,
    values: &[Option<i64>],
    valid: &mut [bool],
    missing: MissingPolicy,
) -> SoResult<()> {
    for (idx, val) in values.iter().enumerate() {
        if val.is_none() {
            match missing {
                MissingPolicy::Raise => {
                    return Err(SoError::NonFiniteInput {
                        name: name.to_owned(),
                        index: idx,
                    });
                }
                MissingPolicy::Omit => valid[idx] = false,
                MissingPolicy::Propagate => {}
            }
        }
    }
    Ok(())
}

pub(crate) fn column_to_f64_vec(table: &TableView<'_>, name: &str) -> SoResult<Vec<f64>> {
    const MAX_EXACT_F64_INT: u64 = 1_u64 << 53;

    let col = table.column(name)?;
    match col {
        ColumnView::F64(s) => {
            for (idx, &v) in s.iter().enumerate() {
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: name.to_owned(),
                        index: idx,
                    });
                }
            }
            Ok(s.to_vec())
        }
        ColumnView::I64(s) => {
            let mut out = Vec::with_capacity(s.len());
            for (idx, &v) in s.iter().enumerate() {
                if v.unsigned_abs() > MAX_EXACT_F64_INT {
                    return Err(SoError::InvalidInput(format!(
                        "numeric column `{name}` integer value {v} at row {idx} exceeds lossless f64 integer range ±2^53"
                    )));
                }
                out.push(v as f64);
            }
            Ok(out)
        }
        ColumnView::Bool(s) => Ok(s.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect()),
        ColumnView::Categorical { .. } => Err(SoError::InvalidInput(format!(
            "column `{name}` is categorical and cannot be used in a numeric expression"
        ))),
    }
}

pub(crate) fn eval_arith_expr(
    expr: &ArithExpr,
    table: &TableView<'_>,
    nrows: usize,
) -> SoResult<Vec<f64>> {
    Ok(eval_arith_expr_guarded(expr, table, nrows)?.values)
}

fn eval_arith_expr_guarded(
    expr: &ArithExpr,
    table: &TableView<'_>,
    nrows: usize,
) -> SoResult<EvalNumeric> {
    match expr {
        ArithExpr::Var(name) => {
            let values = column_to_f64_vec(table, name)?;
            let raw_missing = values.iter().map(|x| x.is_nan()).collect();
            let scales = values.iter().map(|x| x.abs()).collect();
            Ok(EvalNumeric {
                values,
                raw_missing,
                scales,
            })
        }
        ArithExpr::Literal(val) => {
            if val.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: expr.canonical_name(),
                    index: 0,
                });
            }
            if val.is_nan() {
                return Err(SoError::InvalidInput(format!(
                    "formula literal `{}` is NaN",
                    expr.canonical_name()
                )));
            }
            Ok(EvalNumeric {
                values: vec![*val; nrows],
                raw_missing: vec![false; nrows],
                scales: vec![val.abs(); nrows],
            })
        }
        ArithExpr::Unary { op, expr: inner } => {
            let inner_ev = eval_arith_expr_guarded(inner, table, nrows)?;
            apply_unary_guarded(&expr.canonical_name(), *op, inner_ev)
        }
        ArithExpr::Binary { op, lhs, rhs } => {
            let l = eval_arith_expr_guarded(lhs, table, nrows)?;
            let r = eval_arith_expr_guarded(rhs, table, nrows)?;
            let n = l.values.len();
            let mut out = Vec::with_capacity(n);
            let mut raw_missing = Vec::with_capacity(n);
            let mut scales = Vec::with_capacity(n);
            let canonical = expr.canonical_name();
            for idx in 0..n {
                if l.raw_missing[idx] || r.raw_missing[idx] {
                    out.push(f64::NAN);
                    raw_missing.push(true);
                    scales.push(f64::NAN);
                    continue;
                }
                let a = l.values[idx];
                let b = r.values[idx];
                let sa = l.scales[idx];
                let sb = r.scales[idx];
                let val = match op {
                    ArithOp::Add => a + b,
                    ArithOp::Sub => a - b,
                    ArithOp::Mul => a * b,
                    ArithOp::Div => a / b,
                    ArithOp::Pow => {
                        if b.fract() == 0.0 && b.abs() <= (i32::MAX as f64) {
                            a.powi(b as i32)
                        } else {
                            a.powf(b)
                        }
                    }
                };
                if val.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: canonical,
                        index: idx,
                    });
                }
                if val.is_nan() {
                    return Err(SoError::InvalidInput(format!(
                        "formula expression `{canonical}` produced NaN from finite inputs ({a}, {b}) at row {idx}"
                    )));
                }
                let sc = match op {
                    ArithOp::Add | ArithOp::Sub => sa.max(sb).max(val.abs()),
                    ArithOp::Mul => (sa * sb).max(val.abs()),
                    ArithOp::Div => {
                        if b != 0.0 {
                            (sa / b.abs()).max(val.abs())
                        } else {
                            val.abs()
                        }
                    }
                    ArithOp::Pow => val.abs(),
                };
                out.push(val);
                raw_missing.push(false);
                scales.push(sc);
            }
            Ok(EvalNumeric {
                values: out,
                raw_missing,
                scales,
            })
        }
    }
}

pub(crate) fn eval_lag_vec(values: &[f64], k: usize) -> Vec<f64> {
    let n = values.len();
    let mut out = vec![f64::NAN; n];
    if k < n {
        out[k..n].copy_from_slice(&values[..(n - k)]);
    }
    out
}

pub(crate) fn eval_diff_vec(values: &[f64], k: usize, name: &str) -> SoResult<Vec<f64>> {
    let mut curr = values.to_vec();
    let n = curr.len();
    for _ in 0..k {
        let mut next = vec![f64::NAN; n];
        for (idx, (slot, win)) in next.iter_mut().skip(1).zip(curr.windows(2)).enumerate() {
            let diff = win[1] - win[0];
            if !win[0].is_nan() && !win[1].is_nan() && diff.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: name.to_owned(),
                    index: idx + 1,
                });
            }
            *slot = diff;
        }
        curr = next;
    }
    Ok(curr)
}

/// Convert any column type into optional per-row string labels plus optional declared level order.
pub(crate) fn column_to_labels(table: &TableView<'_>, name: &str) -> SoResult<LabelData> {
    let col = table.column(name)?;
    match col {
        ColumnView::Categorical { codes, levels } => {
            let mut out = Vec::with_capacity(codes.len());
            for (idx, &code) in codes.iter().enumerate() {
                if code < 0 {
                    out.push(None);
                } else {
                    let u = code as usize;
                    if u >= levels.len() {
                        return Err(SoError::InvalidInput(format!(
                            "categorical code {code} in `{name}` at row {idx} out of bounds for {} level(s)",
                            levels.len()
                        )));
                    }
                    out.push(Some(levels[u].clone()));
                }
            }
            Ok((out, Some(levels.to_vec())))
        }
        ColumnView::I64(s) => {
            let mut uniq: BTreeSet<i64> = BTreeSet::new();
            let mut out = Vec::with_capacity(s.len());
            for &v in s {
                uniq.insert(v);
                out.push(Some(v.to_string()));
            }
            let levels: Vec<String> = uniq.into_iter().map(|v| v.to_string()).collect();
            Ok((out, Some(levels)))
        }
        ColumnView::Bool(s) => {
            let mut has_false = false;
            let mut has_true = false;
            let mut out = Vec::with_capacity(s.len());
            for &b in s {
                if b {
                    has_true = true;
                    out.push(Some("true".to_owned()));
                } else {
                    has_false = true;
                    out.push(Some("false".to_owned()));
                }
            }
            let mut levels = Vec::new();
            if has_false {
                levels.push("false".to_owned());
            }
            if has_true {
                levels.push("true".to_owned());
            }
            Ok((out, Some(levels)))
        }
        ColumnView::F64(s) => {
            let mut uniq: Vec<f64> = Vec::new();
            let mut out = Vec::with_capacity(s.len());
            for (idx, &v) in s.iter().enumerate() {
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: name.to_owned(),
                        index: idx,
                    });
                }
                if v.is_nan() {
                    out.push(None);
                } else {
                    let norm = if v == 0.0 { 0.0 } else { v };
                    uniq.push(norm);
                    out.push(Some(norm.to_string()));
                }
            }
            uniq.sort_by(f64::total_cmp);
            uniq.dedup();
            let levels: Vec<String> = uniq.into_iter().map(|v| v.to_string()).collect();
            Ok((out, Some(levels)))
        }
    }
}

fn eval_group_labels(
    vars: &[String],
    table: &TableView<'_>,
    nrows: usize,
) -> SoResult<Vec<Option<String>>> {
    Ok(eval_group_labels_with_declared(vars, table, nrows)?.0)
}

fn eval_group_labels_with_declared(
    vars: &[String],
    table: &TableView<'_>,
    nrows: usize,
) -> SoResult<LabelData> {
    if vars.len() == 1 {
        return column_to_labels(table, &vars[0]);
    }
    let mut parts: Vec<Vec<Option<String>>> = Vec::with_capacity(vars.len());
    for v in vars {
        parts.push(column_to_labels(table, v)?.0);
    }
    let mut combined = Vec::with_capacity(nrows);
    for row in 0..nrows {
        let mut buf = String::new();
        let mut missing_any = false;
        for (idx, col_labels) in parts.iter().enumerate() {
            if let Some(lv) = &col_labels[row] {
                if idx > 0 {
                    buf.push(':');
                }
                buf.push_str(lv);
            } else {
                missing_any = true;
                break;
            }
        }
        if missing_any {
            combined.push(None);
        } else {
            combined.push(Some(buf));
        }
    }
    Ok((combined, None))
}

pub(crate) fn apply_numeric_validity(
    name: &str,
    values: &[f64],
    valid: &mut [bool],
    missing: MissingPolicy,
) -> SoResult<()> {
    for (idx, &v) in values.iter().enumerate() {
        if v.is_infinite() {
            return Err(SoError::NonFiniteInput {
                name: name.to_owned(),
                index: idx,
            });
        }
        if v.is_nan() {
            match missing {
                MissingPolicy::Raise => {
                    return Err(SoError::NonFiniteInput {
                        name: name.to_owned(),
                        index: idx,
                    });
                }
                MissingPolicy::Omit => valid[idx] = false,
                MissingPolicy::Propagate => {}
            }
        }
    }
    Ok(())
}

fn apply_auxiliary_validity(
    table: &TableView<'_>,
    nrows: usize,
    aux_numeric: &[(&str, &[f64])],
    aux_table_cols: &[&str],
    valid: &mut [bool],
    missing: MissingPolicy,
) -> SoResult<()> {
    for &(name, slice) in aux_numeric {
        if slice.len() != nrows {
            return Err(SoError::DimensionMismatch {
                context: format!("auxiliary column `{name}`"),
                expected: nrows,
                actual: slice.len(),
            });
        }
        apply_numeric_validity(name, slice, valid, missing)?;
    }

    for &col_name in aux_table_cols {
        match table.column(col_name)? {
            ColumnView::F64(s) => apply_numeric_validity(col_name, s, valid, missing)?,
            ColumnView::I64(_) | ColumnView::Bool(_) => {}
            ColumnView::Categorical { codes, levels } => {
                for (idx, &code) in codes.iter().enumerate() {
                    if code < 0 {
                        match missing {
                            MissingPolicy::Raise => {
                                return Err(SoError::NonFiniteInput {
                                    name: col_name.to_owned(),
                                    index: idx,
                                });
                            }
                            MissingPolicy::Omit => valid[idx] = false,
                            MissingPolicy::Propagate => {}
                        }
                    } else if (code as usize) >= levels.len() {
                        return Err(SoError::InvalidInput(format!(
                            "categorical code {code} in `{col_name}` at row {idx} out of bounds for {} level(s)",
                            levels.len()
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn apply_label_validity(
    name: &str,
    labels: &[Option<String>],
    valid: &mut [bool],
    missing: MissingPolicy,
) -> SoResult<()> {
    for (idx, lv) in labels.iter().enumerate() {
        if lv.is_none() {
            match missing {
                MissingPolicy::Raise => {
                    return Err(SoError::NonFiniteInput {
                        name: name.to_owned(),
                        index: idx,
                    });
                }
                MissingPolicy::Omit => valid[idx] = false,
                MissingPolicy::Propagate => {}
            }
        }
    }
    Ok(())
}

pub(crate) fn finalize_kept_rows(
    valid: &[bool],
    missing: MissingPolicy,
    context: &str,
) -> SoResult<Vec<usize>> {
    let kept: Vec<usize> = match missing {
        MissingPolicy::Omit => valid
            .iter()
            .enumerate()
            .filter_map(|(idx, &ok)| ok.then_some(idx))
            .collect(),
        MissingPolicy::Raise | MissingPolicy::Propagate => (0..valid.len()).collect(),
    };
    if kept.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: format!("{context} (all rows dropped by MissingPolicy::Omit)"),
            required: 1,
            actual: 0,
        });
    }
    Ok(kept)
}

fn is_factor_categorical(factor: &Factor, table: &TableView<'_>) -> SoResult<bool> {
    match factor {
        Factor::Categorical { .. } => Ok(true),
        Factor::Var(name) => Ok(matches!(
            table.column(name)?,
            ColumnView::Categorical { .. }
        )),
        _ => Ok(false),
    }
}

fn validate_terms_inputs(
    terms: &[Term],
    table: &TableView<'_>,
    nrows: usize,
    raw_cache: &mut RawEvalCache,
    valid: &mut [bool],
    missing: MissingPolicy,
) -> SoResult<()> {
    for term in terms {
        for factor in &term.factors {
            match factor {
                Factor::Indicator(spec) => {
                    let (labels, _) = raw_cache.eval_categorical_var(&spec.factor_var, table)?;
                    apply_label_validity(&spec.factor_var, labels, valid, missing)?;
                    if let Some(var) = &spec.interact_var {
                        let vals = raw_cache.eval_numeric_var(var, table)?;
                        apply_numeric_validity(var, vals, valid, missing)?;
                    }
                }
                Factor::SunAb(spec) => {
                    let cohorts = raw_cache.eval_i64_var(&spec.cohort_var, table)?;
                    apply_i64_validity(&spec.cohort_var, cohorts, valid, missing)?;
                    let periods = raw_cache.eval_i64_var(&spec.period_var, table)?;
                    apply_i64_validity(&spec.period_var, periods, valid, missing)?;
                }
                _ if is_factor_categorical(factor, table)? => {
                    let var = categorical_factor_var(factor)?;
                    let (labels, _) = raw_cache.eval_categorical_var(var, table)?;
                    apply_label_validity(var, labels, valid, missing)?;
                }
                _ => {
                    let vals = raw_cache.eval_numeric_factor(factor, table, nrows)?;
                    apply_numeric_validity(&factor.canonical_name(), vals, valid, missing)?;
                }
            }
        }
    }
    Ok(())
}

fn validate_encoded_block_inputs(
    block: &EncodedBlock,
    table: &TableView<'_>,
    nrows: usize,
    raw_cache: &mut RawEvalCache,
    valid: &mut [bool],
    missing: MissingPolicy,
) -> SoResult<()> {
    for term in &block.terms {
        for ef in &term.factors {
            if let Some(cat) = &ef.categorical {
                let (labels, _) = raw_cache.eval_categorical_var(&cat.var, table)?;
                apply_label_validity(&cat.var, labels, valid, missing)?;
            } else {
                match &ef.factor {
                    Factor::Indicator(spec) => {
                        let (labels, _) =
                            raw_cache.eval_categorical_var(&spec.factor_var, table)?;
                        apply_label_validity(&spec.factor_var, labels, valid, missing)?;
                        if let Some(var) = &spec.interact_var {
                            let vals = raw_cache.eval_numeric_var(var, table)?;
                            apply_numeric_validity(var, vals, valid, missing)?;
                        }
                    }
                    Factor::SunAb(spec) => {
                        let cohorts = raw_cache.eval_i64_var(&spec.cohort_var, table)?;
                        apply_i64_validity(&spec.cohort_var, cohorts, valid, missing)?;
                        let periods = raw_cache.eval_i64_var(&spec.period_var, table)?;
                        apply_i64_validity(&spec.period_var, periods, valid, missing)?;
                    }
                    _ => {
                        let vals = raw_cache.eval_numeric_factor(&ef.factor, table, nrows)?;
                        apply_numeric_validity(&ef.factor.canonical_name(), vals, valid, missing)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn categorical_factor_var(factor: &Factor) -> SoResult<&str> {
    match factor {
        Factor::Var(v) | Factor::Categorical { var: v, .. } => Ok(v.as_str()),
        _ => Err(SoError::FormulaError(format!(
            "`{}` is not a categorical variable",
            factor.canonical_name()
        ))),
    }
}

fn factor_columns_present(factor: &Factor, table: &TableView<'_>) -> bool {
    let mut vars = IndexSet::new();
    factor.referenced_vars(&mut vars);
    vars.iter().all(|v| table.contains_column(v))
}

fn block_columns_present(block: &EncodedBlock, table: &TableView<'_>) -> bool {
    for term in &block.terms {
        for ef in &term.factors {
            if !factor_columns_present(&ef.factor, table) {
                return false;
            }
        }
    }
    true
}

fn welford_mean_std(values: &[f64], operand_scale: f64, context: &str) -> SoResult<(f64, f64)> {
    if values.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 2,
            actual: values.len(),
        });
    }
    let max_abs = inf_norm(values);
    let denom = ((values.len() - 1) as f64).sqrt();
    let (mean, std) = if max_abs > 1e300 {
        let scaled: Vec<f64> = values.iter().map(|&v| scale_by_pow2_exp(v, -512)).collect();
        let parts = accurate_mean_and_residuals(&scaled)?;
        let mean = scale_by_pow2_exp(parts.mean, 512);
        let std = scale_by_pow2_exp(l2_norm(&parts.residuals) / denom, 512);
        (mean, std)
    } else {
        let parts = accurate_mean_and_residuals(values)?;
        let std = l2_norm(&parts.residuals) / denom;
        (parts.mean, std)
    };
    let scale_ref = operand_scale.max(max_abs).max(mean.abs());
    let tol = 64.0 * f64::EPSILON * scale_ref;
    if !std.is_finite() || std <= tol {
        return Err(SoError::InvalidInput(format!(
            "{context}: cannot apply scale() to a constant or numerically constant column (std = {std:.3e}, tol = {tol:.3e})"
        )));
    }
    Ok((mean, std))
}

fn collect_finite_kept(raw: &[f64], kept_rows: &[usize], context: &str) -> SoResult<Vec<f64>> {
    let vals: Vec<f64> = kept_rows
        .iter()
        .map(|&r| raw[r])
        .filter(|v| v.is_finite())
        .collect();
    if vals.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 1,
            actual: 0,
        });
    }
    Ok(vals)
}

fn fit_factor_transform(
    factor: &Factor,
    kept_rows: &[usize],
    raw_cache: &RawEvalCache,
    transforms: &mut IndexMap<String, FittedTransform>,
) -> SoResult<()> {
    let key = factor.canonical_name();
    if transforms.contains_key(&key) {
        return Ok(());
    }
    match factor {
        Factor::Center(_) => {
            let raw = raw_cache.get_numeric_factor(factor)?;
            let vals = collect_finite_kept(raw, kept_rows, &key)?;
            transforms.insert(
                key,
                FittedTransform::Center {
                    mean: accurate_mean(&vals)?,
                },
            );
        }
        Factor::Scale(_) => {
            let raw = raw_cache.get_numeric_factor(factor)?;
            let vals = collect_finite_kept(raw, kept_rows, &key)?;
            let op_scale = raw_cache.get_numeric_scale(factor, kept_rows);
            let (mean, std) = welford_mean_std(&vals, op_scale, &key)?;
            transforms.insert(key, FittedTransform::Scale { mean, std });
        }
        Factor::Poly {
            degree,
            raw: is_raw,
            ..
        } => {
            let raw_vals = raw_cache.get_numeric_factor(factor)?;
            let vals = collect_finite_kept(raw_vals, kept_rows, &key)?;
            let poly = PolyState::fit(&vals, *degree, *is_raw)?;
            transforms.insert(key, FittedTransform::Poly(poly));
        }
        Factor::BSpline {
            df,
            degree,
            include_intercept,
            ..
        } => {
            let raw_vals = raw_cache.get_numeric_factor(factor)?;
            let vals = collect_finite_kept(raw_vals, kept_rows, &key)?;
            let bs = BSplineBasis::fit(&vals, *df, *degree, *include_intercept)?;
            transforms.insert(key, FittedTransform::BSpline(bs));
        }
        Factor::NaturalSpline {
            df,
            include_intercept,
            ..
        } => {
            let raw_vals = raw_cache.get_numeric_factor(factor)?;
            let vals = collect_finite_kept(raw_vals, kept_rows, &key)?;
            let ns = NaturalSplineBasis::fit(&vals, *df, *include_intercept)?;
            transforms.insert(key, FittedTransform::NaturalSpline(ns));
        }
        _ => {}
    }
    Ok(())
}

fn ensure_categorical_state(
    var: &str,
    raw_cache: &RawEvalCache,
    kept_rows: &[usize],
    categorical_levels: &mut IndexMap<String, CategoricalState>,
) -> SoResult<Vec<String>> {
    if let Some(state) = categorical_levels.get(var) {
        return Ok(state.levels.clone());
    }
    let (labels, declared) = raw_cache
        .labels
        .get(var)
        .ok_or_else(|| SoError::FormulaError(format!("missing cached labels for `{var}`")))?;
    let levels = if let Some(decl) = declared {
        decl.clone()
    } else {
        let mut uniq = BTreeSet::new();
        for &r in kept_rows {
            if let Some(lv) = &labels[r] {
                uniq.insert(lv.clone());
            }
        }
        uniq.into_iter().collect()
    };
    if levels.is_empty() {
        return Err(SoError::InvalidInput(format!(
            "categorical column `{var}` has zero valid levels"
        )));
    }
    categorical_levels.insert(
        var.to_owned(),
        CategoricalState {
            levels: levels.clone(),
        },
    );
    Ok(levels)
}

fn resolve_contrast_spec(
    var: &str,
    spec: &ContrastSpec,
    levels: &[String],
) -> SoResult<ContrastKind> {
    match spec {
        ContrastSpec::Treatment {
            reference: ContrastRef::Index(idx),
        } => {
            if *idx >= levels.len() {
                return Err(SoError::InvalidInput(format!(
                    "reference index {idx} out of bounds for categorical `{var}` ({} levels)",
                    levels.len()
                )));
            }
            Ok(ContrastKind::Treatment { reference: *idx })
        }
        ContrastSpec::Treatment {
            reference: ContrastRef::Level(name),
        } => {
            let idx = levels.iter().position(|lv| lv == name).ok_or_else(|| {
                SoError::FormulaError(format!(
                    "reference level `{name}` not found in categorical `{var}` (levels: {levels:?})"
                ))
            })?;
            Ok(ContrastKind::Treatment { reference: idx })
        }
        ContrastSpec::Sum => Ok(ContrastKind::Sum),
        ContrastSpec::Helmert => Ok(ContrastKind::Helmert),
        ContrastSpec::Poly => Ok(ContrastKind::Poly),
    }
}

/// Intermediate validated sample state for `sunab(...)` computed prior to fitting transforms/FEs.
struct PreparedSunAb {
    spec: SunAbSpec,
    kept_rows: Vec<usize>,
    never_treated_cohorts: Vec<i64>,
    last_treated_control: Option<i64>,
    dropped_gmax_rows: Vec<usize>,
    treated_cohorts: Vec<i64>,
    row_cohort_event: Vec<(i64, i64)>,
}

fn prepare_sunab_sample(
    spec: &SunAbSpec,
    raw_cache: &RawEvalCache,
    initial_kept: &[usize],
) -> SoResult<PreparedSunAb> {
    let cohorts = raw_cache.get_i64_var(&spec.cohort_var)?;
    let periods = raw_cache.get_i64_var(&spec.period_var)?;

    let mut obs_cohorts: BTreeSet<i64> = BTreeSet::new();
    let mut t_min = i64::MAX;
    let mut t_max = i64::MIN;

    for &r in initial_kept {
        let g = cohorts[r].ok_or_else(|| {
            SoError::InvalidInput(format!(
                "sunab(...) cohort column `{}` contains missing value at row {r}",
                spec.cohort_var
            ))
        })?;
        let t = periods[r].ok_or_else(|| {
            SoError::InvalidInput(format!(
                "sunab(...) period column `{}` contains missing value at row {r}",
                spec.period_var
            ))
        })?;
        obs_cohorts.insert(g);
        t_min = t_min.min(t);
        t_max = t_max.max(t);
    }

    let ref_c_set: BTreeSet<i64> = spec.ref_c.iter().copied().collect();

    // ADR-007 N7: if `cohort == min(period)` without explicit `ref_c = Some(min(period))`,
    // reject unambiguously to prevent conflating always-treated and never-treated units.
    if obs_cohorts.contains(&t_min) && !ref_c_set.contains(&t_min) {
        return Err(SoError::InvalidInput(format!(
            "sunab({}, {}): observed cohort value {t_min} equals min(period) without explicit `ref_c = {t_min}`; specify `ref_c` explicitly to disambiguate never-treated vs always-treated units",
            spec.cohort_var, spec.period_var
        )));
    }

    let mut never_treated_cohorts = Vec::new();
    let mut candidate_treated = Vec::new();
    for &g in &obs_cohorts {
        if ref_c_set.contains(&g) || g < t_min || g > t_max {
            never_treated_cohorts.push(g);
        } else {
            candidate_treated.push(g);
        }
    }

    let (kept_rows, last_treated_control, dropped_gmax_rows, treated_cohorts) =
        if never_treated_cohorts.is_empty() {
            if candidate_treated.len() < 2 {
                return Err(SoError::InvalidInput(format!(
                    "sunab({}, {}): no never-treated units found and fewer than 2 treated cohorts ({:?})",
                    spec.cohort_var, spec.period_var, candidate_treated
                )));
            }
            let Some(&g_max) = candidate_treated.last() else {
                return Err(SoError::InvalidInput(
                    "sunab(...): no treated cohorts available".to_owned(),
                ));
            };
            let mut next_kept = Vec::with_capacity(initial_kept.len());
            let mut dropped = Vec::new();
            let mut active_treated_set: BTreeSet<i64> = BTreeSet::new();
            for &r in initial_kept {
                let g = cohorts[r].ok_or_else(|| {
                    SoError::InvalidInput(format!("sunab(...) missing cohort at row {r}"))
                })?;
                let t = periods[r].ok_or_else(|| {
                    SoError::InvalidInput(format!("sunab(...) missing period at row {r}"))
                })?;
                if t >= g_max {
                    dropped.push(r);
                } else {
                    next_kept.push(r);
                    if g != g_max && !ref_c_set.contains(&g) {
                        active_treated_set.insert(g);
                    }
                }
            }
            if next_kept.is_empty() {
                return Err(SoError::InsufficientObservations {
                    context: format!(
                        "sunab({}, {}) after dropping period >= g_max ({g_max})",
                        spec.cohort_var, spec.period_var
                    ),
                    required: 1,
                    actual: 0,
                });
            }
            (
                next_kept,
                Some(g_max),
                dropped,
                active_treated_set.into_iter().collect::<Vec<i64>>(),
            )
        } else {
            (initial_kept.to_vec(), None, Vec::new(), candidate_treated)
        };

    if treated_cohorts.is_empty() {
        return Err(SoError::InvalidInput(format!(
            "sunab({}, {}): zero treated cohorts remain after control identification",
            spec.cohort_var, spec.period_var
        )));
    }

    let mut row_cohort_event = Vec::with_capacity(kept_rows.len());
    for &r in &kept_rows {
        let g = cohorts[r].ok_or_else(|| {
            SoError::InvalidInput(format!("sunab(...) missing cohort at row {r}"))
        })?;
        let t = periods[r].ok_or_else(|| {
            SoError::InvalidInput(format!("sunab(...) missing period at row {r}"))
        })?;
        let e = t.checked_sub(g).ok_or_else(|| {
            SoError::InvalidInput(format!(
                "sunab(...): integer overflow computing period ({t}) - cohort ({g}) at row {r}"
            ))
        })?;
        row_cohort_event.push((g, e));
    }

    Ok(PreparedSunAb {
        spec: spec.clone(),
        kept_rows,
        never_treated_cohorts,
        last_treated_control,
        dropped_gmax_rows,
        treated_cohorts,
        row_cohort_event,
    })
}

fn fit_indicator_state(
    spec: &IndicatorSpec,
    kept_rows: &[usize],
    raw_cache: &RawEvalCache,
) -> SoResult<IndicatorState> {
    let (labels, declared) = raw_cache.labels.get(&spec.factor_var).ok_or_else(|| {
        SoError::FormulaError(format!("missing cached labels for `{}`", spec.factor_var))
    })?;

    let mut observed: BTreeSet<&str> = BTreeSet::new();
    for &r in kept_rows {
        if let Some(lv) = labels[r].as_deref() {
            observed.insert(lv);
        }
    }

    let known_levels: Vec<String> = if let Some(decl) = declared {
        let mut out: Vec<String> = decl.clone();
        for &lv in &observed {
            if !out.iter().any(|d| d == lv) {
                out.push(lv.to_owned());
            }
        }
        out
    } else {
        observed.iter().map(|&s| s.to_owned()).collect()
    };

    let ordered_observed: Vec<String> = if let Some(decl) = declared {
        decl.iter()
            .filter(|lv| observed.contains(lv.as_str()))
            .cloned()
            .collect()
    } else {
        observed.into_iter().map(str::to_owned).collect()
    };

    if ordered_observed.is_empty() {
        return Err(SoError::InvalidInput(format!(
            "`i({})` has zero observed non-missing levels",
            spec.factor_var
        )));
    }

    for r in &spec.ref_levels {
        if !known_levels.iter().any(|lv| lv == r) {
            return Err(SoError::InvalidInput(format!(
                "reference level `{r}` not found in `i({})` (known levels: {known_levels:?})",
                spec.factor_var
            )));
        }
    }
    for k in &spec.keep_levels {
        if !known_levels.iter().any(|lv| lv == k) {
            return Err(SoError::InvalidInput(format!(
                "keep level `{k}` not found in `i({})` (known levels: {known_levels:?})",
                spec.factor_var
            )));
        }
    }
    for d in &spec.drop_levels {
        if !known_levels.iter().any(|lv| lv == d) {
            return Err(SoError::InvalidInput(format!(
                "drop level `{d}` not found in `i({})` (known levels: {known_levels:?})",
                spec.factor_var
            )));
        }
    }

    let active_levels: Vec<String> = ordered_observed
        .into_iter()
        .filter(|lv| {
            if !spec.keep_levels.is_empty() && !spec.keep_levels.iter().any(|k| k == lv) {
                return false;
            }
            if spec.drop_levels.iter().any(|d| d == lv) {
                return false;
            }
            if spec.ref_levels.iter().any(|r| r == lv) {
                return false;
            }
            true
        })
        .collect();

    if active_levels.is_empty() {
        return Err(SoError::InvalidInput(format!(
            "`{}` produced zero indicator columns after applying ref/keep/drop filters",
            spec.canonical_name()
        )));
    }

    let col_names: Vec<String> = active_levels
        .iter()
        .map(|lv| match &spec.interact_var {
            Some(var) => format!("{}::{lv}:{var}", spec.factor_var),
            None => format!("{}::{lv}", spec.factor_var),
        })
        .collect();

    Ok(IndicatorState {
        factor_var: spec.factor_var.clone(),
        interact_var: spec.interact_var.clone(),
        known_levels,
        active_levels,
        col_names,
    })
}

fn fit_sunab_state_and_metadata(
    prep: &PreparedSunAb,
    col_start: usize,
) -> SoResult<(SunAbState, SunAbMetadata)> {
    let treated_set: BTreeSet<i64> = prep.treated_cohorts.iter().copied().collect();
    let ref_p_set: BTreeSet<i64> = prep.spec.ref_p.iter().copied().collect();

    // Collect observed active `(event_time, cohort)` pairs so cells are sorted deterministically
    // by ascending `event_time` then ascending `cohort`.
    let mut obs_cells: BTreeSet<(i64, i64)> = BTreeSet::new();
    for &(g, e) in &prep.row_cohort_event {
        if treated_set.contains(&g) && !ref_p_set.contains(&e) {
            obs_cells.insert((e, g));
        }
    }

    if obs_cells.is_empty() {
        return Err(SoError::InvalidInput(format!(
            "`{}` produced zero observed active (cohort, relative-period) cells",
            prep.spec.canonical_name()
        )));
    }

    let mut state_cells = Vec::with_capacity(obs_cells.len());
    let mut col_names = Vec::with_capacity(obs_cells.len());
    let mut meta_cells = Vec::with_capacity(obs_cells.len());

    for (offset, (e, g)) in obs_cells.into_iter().enumerate() {
        let name = format!(
            "{}::{e}:{}::{g}",
            prep.spec.period_var, prep.spec.cohort_var
        );
        state_cells.push((g, e));
        col_names.push(name.clone());
        meta_cells.push(SunAbCell {
            cohort: g,
            event_time: e,
            design_col_idx: col_start + offset,
            col_name: name,
        });
    }

    let state = SunAbState {
        spec: prep.spec.clone(),
        cells: state_cells,
        col_names,
        never_treated_cohorts: prep.never_treated_cohorts.clone(),
        treated_cohorts: prep.treated_cohorts.clone(),
        last_treated_control: prep.last_treated_control,
    };

    let mut meta = SunAbMetadata {
        spec: prep.spec.clone(),
        never_treated_cohorts: prep.never_treated_cohorts.clone(),
        last_treated_control: prep.last_treated_control,
        dropped_gmax_rows: prep.dropped_gmax_rows.clone(),
        treated_cohorts: prep.treated_cohorts.clone(),
        cells: meta_cells,
        row_cohort_event: prep.row_cohort_event.clone(),
        targets: Vec::new(),
    };
    meta.targets = meta.compute_targets(None)?;

    Ok((state, meta))
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal block fitter threads shared caches, intercept-absorption state, and optional sunab metadata"
)]
fn fit_encoded_block(
    has_intercept: bool,
    intercept_absorbed: bool,
    terms: &[Term],
    table: &TableView<'_>,
    kept_rows: &[usize],
    raw_cache: &RawEvalCache,
    categorical_levels: &mut IndexMap<String, CategoricalState>,
    transforms: &mut IndexMap<String, FittedTransform>,
    prepared_sunab: Option<&PreparedSunAb>,
    sunab_meta_out: &mut Option<SunAbMetadata>,
) -> SoResult<EncodedBlock> {
    // Wilkinson–Rogers subset-coverage tracker guaranteeing full-rank categorical coding
    // matching R's `model.matrix` (e.g. `0 + a + b`, `a / b`, `1 + a:x` vs `1 + x + a:x`)
    // and `fixest::feols` (where absorbed fixed effects span the constant intercept).
    let mut covered: BTreeSet<(Vec<String>, BTreeSet<String>)> = BTreeSet::new();
    let mut col_names = Vec::new();
    if has_intercept {
        covered.insert((Vec::new(), BTreeSet::new()));
        col_names.push("(Intercept)".to_owned());
    } else if intercept_absorbed {
        covered.insert((Vec::new(), BTreeSet::new()));
    }

    let mut encoded_terms = Vec::with_capacity(terms.len());

    for term in terms {
        let mut num_key = Vec::new();
        let mut cat_vars = Vec::new();
        let mut is_cat_flags = Vec::with_capacity(term.factors.len());

        for f in &term.factors {
            let is_cat = is_factor_categorical(f, table)?;
            is_cat_flags.push(is_cat);
            if is_cat {
                cat_vars.push(categorical_factor_var(f)?.to_owned());
            } else {
                num_key.push(f.canonical_name());
            }
        }
        num_key.sort();

        // Decide full-rank vs reduced contrast coding for each categorical factor in `term`.
        let mut full_rank_per_cat = Vec::with_capacity(cat_vars.len());
        if cat_vars.is_empty() {
            covered.insert((num_key, BTreeSet::new()));
        } else {
            let cat_set: BTreeSet<String> = cat_vars.iter().cloned().collect();
            let mut expanded_subsets: Vec<BTreeSet<String>> = vec![cat_set];
            for cvar in &cat_vars {
                let all_sub_covered = expanded_subsets.iter().all(|subset| {
                    let mut reduced = subset.clone();
                    reduced.remove(cvar);
                    covered.contains(&(num_key.clone(), reduced))
                });
                if all_sub_covered {
                    full_rank_per_cat.push(false);
                } else {
                    full_rank_per_cat.push(true);
                    let cur_len = expanded_subsets.len();
                    for idx in 0..cur_len {
                        let mut reduced = expanded_subsets[idx].clone();
                        reduced.remove(cvar);
                        expanded_subsets.push(reduced);
                    }
                }
            }
            for subset in expanded_subsets {
                covered.insert((num_key.clone(), subset));
            }
        }

        // Build EncodedFactors and compute term column names via Cartesian interaction product.
        let mut encoded_factors = Vec::with_capacity(term.factors.len());
        let mut factor_name_groups: Vec<Vec<String>> = Vec::with_capacity(term.factors.len());
        let mut cat_cursor = 0usize;

        for (factor, is_cat) in term.factors.iter().zip(is_cat_flags.iter().copied()) {
            if is_cat {
                let var = categorical_factor_var(factor)?.to_owned();
                let levels =
                    ensure_categorical_state(&var, raw_cache, kept_rows, categorical_levels)?;
                let contrast = match factor {
                    Factor::Categorical { contrast, .. } => {
                        resolve_contrast_spec(&var, contrast, &levels)?
                    }
                    _ => ContrastKind::default(),
                };
                let full_rank = full_rank_per_cat[cat_cursor];
                cat_cursor += 1;

                let f_cols = contrast_column_names(&var, &levels, contrast, full_rank)?;
                factor_name_groups.push(f_cols.clone());
                encoded_factors.push(EncodedFactor {
                    factor: factor.clone(),
                    categorical: Some(EncodedCategorical {
                        var,
                        contrast,
                        full_rank,
                        col_names: f_cols,
                    }),
                });
            } else {
                let f_cols = match factor {
                    Factor::Indicator(spec) => {
                        let key = factor.canonical_name();
                        if !transforms.contains_key(&key) {
                            let state = fit_indicator_state(spec, kept_rows, raw_cache)?;
                            transforms.insert(key.clone(), FittedTransform::Indicator(state));
                        }
                        match transforms.get(&key) {
                            Some(FittedTransform::Indicator(st)) => st.col_names.clone(),
                            _ => {
                                return Err(SoError::FormulaError(format!(
                                    "missing fitted indicator state for `{key}`"
                                )));
                            }
                        }
                    }
                    Factor::SunAb(_) => {
                        let key = factor.canonical_name();
                        let prep = prepared_sunab.ok_or_else(|| {
                            SoError::FormulaError(format!(
                                "`{key}` is only supported on the main formula right-hand side"
                            ))
                        })?;
                        let col_start = col_names.len();
                        let (state, meta) = fit_sunab_state_and_metadata(prep, col_start)?;
                        let names = state.col_names.clone();
                        transforms.insert(key, FittedTransform::SunAb(state));
                        *sunab_meta_out = Some(meta);
                        names
                    }
                    _ => {
                        fit_factor_transform(factor, kept_rows, raw_cache, transforms)?;
                        numeric_factor_col_names(factor)
                    }
                };
                factor_name_groups.push(f_cols);
                encoded_factors.push(EncodedFactor {
                    factor: factor.clone(),
                    categorical: None,
                });
            }
        }

        col_names.extend(cartesian_col_names(&factor_name_groups));
        encoded_terms.push(EncodedTerm {
            factors: encoded_factors,
        });
    }

    Ok(EncodedBlock {
        has_intercept,
        terms: encoded_terms,
        col_names,
    })
}

fn numeric_factor_col_names(factor: &Factor) -> Vec<String> {
    let base = factor.canonical_name();
    match factor {
        Factor::Poly { degree, .. } => (1..=*degree).map(|d| format!("{base}[{d}]")).collect(),
        Factor::BSpline { df, .. } | Factor::NaturalSpline { df, .. } => {
            (1..=*df).map(|d| format!("{base}[{d}]")).collect()
        }
        _ => vec![base],
    }
}

fn cartesian_col_names(groups: &[Vec<String>]) -> Vec<String> {
    let mut acc = vec![String::new()];
    for (g_idx, grp) in groups.iter().enumerate() {
        let mut next = Vec::with_capacity(acc.len() * grp.len());
        for prefix in &acc {
            for item in grp {
                if g_idx == 0 {
                    next.push(item.clone());
                } else {
                    next.push(format!("{prefix}:{item}"));
                }
            }
        }
        acc = next;
    }
    acc
}

fn eval_fitted_scalar_factor(
    factor: &Factor,
    kept_rows: &[usize],
    raw_cache: &RawEvalCache,
    transforms: &IndexMap<String, FittedTransform>,
) -> SoResult<Vec<f64>> {
    let raw = raw_cache.get_numeric_factor(factor)?;
    let key = factor.canonical_name();
    match factor {
        Factor::Center(_) => {
            let Some(FittedTransform::Center { mean }) = transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted center state for `{key}`"
                )));
            };
            let mut out = Vec::with_capacity(kept_rows.len());
            for &r in kept_rows {
                let x = raw[r];
                if x.is_nan() {
                    out.push(f64::NAN);
                    continue;
                }
                let val = x - mean;
                if val.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: key,
                        index: r,
                    });
                }
                if val.is_nan() {
                    return Err(SoError::InvalidInput(format!(
                        "formula transform `{key}` produced NaN from finite input {x} at row {r}"
                    )));
                }
                out.push(val);
            }
            Ok(out)
        }
        Factor::Scale(_) => {
            let Some(FittedTransform::Scale { mean, std }) = transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted scale state for `{key}`"
                )));
            };
            let mut out = Vec::with_capacity(kept_rows.len());
            for &r in kept_rows {
                let x = raw[r];
                if x.is_nan() {
                    out.push(f64::NAN);
                    continue;
                }
                let val = if x.abs().max(mean.abs()).max(*std) > 1e300 {
                    (scale_by_pow2_exp(x, -512) - scale_by_pow2_exp(*mean, -512))
                        / scale_by_pow2_exp(*std, -512)
                } else {
                    (x - mean) / std
                };
                if val.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: key,
                        index: r,
                    });
                }
                if val.is_nan() {
                    return Err(SoError::InvalidInput(format!(
                        "formula transform `{key}` produced NaN from finite input {x} at row {r}"
                    )));
                }
                out.push(val);
            }
            Ok(out)
        }
        _ => Ok(kept_rows.iter().map(|&r| raw[r]).collect()),
    }
}

/// Evaluate a single [`EncodedFactor`] into a list of column vectors (each of length `kept_rows.len()`).
fn eval_encoded_factor_cols(
    ef: &EncodedFactor,
    kept_rows: &[usize],
    raw_cache: &RawEvalCache,
    categorical_levels: &IndexMap<String, CategoricalState>,
    transforms: &IndexMap<String, FittedTransform>,
) -> SoResult<Vec<Vec<f64>>> {
    let n_kept = kept_rows.len();
    if let Some(cat) = &ef.categorical {
        let state = categorical_levels.get(&cat.var).ok_or_else(|| {
            SoError::FormulaError(format!(
                "missing fitted levels for categorical `{}`",
                cat.var
            ))
        })?;
        let (table_data, ncols) =
            contrast_table_row_major(cat.contrast, state.levels.len(), cat.full_rank)?;
        let level_index: BTreeMap<&str, usize> = state
            .levels
            .iter()
            .enumerate()
            .map(|(i, lv)| (lv.as_str(), i))
            .collect();
        let labels = raw_cache.get_categorical_labels(&cat.var)?;

        let mut cols = vec![vec![0.0_f64; n_kept]; ncols];
        for (out_row, &src_row) in kept_rows.iter().enumerate() {
            match &labels[src_row] {
                None => {
                    for col in &mut cols {
                        col[out_row] = f64::NAN;
                    }
                }
                Some(lv) => {
                    let &lv_idx = level_index.get(lv.as_str()).ok_or_else(|| {
                        SoError::InvalidInput(format!(
                            "unseen category level `{lv}` in column `{}` (known levels: {:?})",
                            cat.var, state.levels
                        ))
                    })?;
                    let base = lv_idx * ncols;
                    for (c, col) in cols.iter_mut().enumerate() {
                        col[out_row] = table_data[base + c];
                    }
                }
            }
        }
        return Ok(cols);
    }

    let key = ef.factor.canonical_name();
    match &ef.factor {
        Factor::Poly { .. } => {
            let Some(FittedTransform::Poly(poly)) = transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted poly state for `{key}`"
                )));
            };
            let raw = raw_cache.get_numeric_factor(&ef.factor)?;
            let mut cols = vec![vec![0.0_f64; n_kept]; poly.degree];
            for (out_row, &src_row) in kept_rows.iter().enumerate() {
                let x = raw[src_row];
                if x.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: key,
                        index: src_row,
                    });
                }
                if x.is_nan() {
                    for col in &mut cols {
                        col[out_row] = f64::NAN;
                    }
                } else {
                    let row_vals = poly.eval_scalar_checked(x, &key, src_row)?;
                    for (c, &val) in row_vals.iter().enumerate() {
                        cols[c][out_row] = val;
                    }
                }
            }
            Ok(cols)
        }
        Factor::BSpline { .. } => {
            let Some(FittedTransform::BSpline(bs)) = transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted B-spline state for `{key}`"
                )));
            };
            let raw = raw_cache.get_numeric_factor(&ef.factor)?;
            let mut cols = vec![vec![0.0_f64; n_kept]; bs.df()];
            for (out_row, &src_row) in kept_rows.iter().enumerate() {
                let x = raw[src_row];
                if x.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: key,
                        index: src_row,
                    });
                }
                if x.is_nan() {
                    for col in &mut cols {
                        col[out_row] = f64::NAN;
                    }
                } else {
                    let row_vals = bs.eval_scalar_checked(x, &key, src_row)?;
                    for (c, &val) in row_vals.iter().enumerate() {
                        cols[c][out_row] = val;
                    }
                }
            }
            Ok(cols)
        }
        Factor::NaturalSpline { .. } => {
            let Some(FittedTransform::NaturalSpline(ns)) = transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted natural spline state for `{key}`"
                )));
            };
            let raw = raw_cache.get_numeric_factor(&ef.factor)?;
            let mut cols = vec![vec![0.0_f64; n_kept]; ns.df()];
            for (out_row, &src_row) in kept_rows.iter().enumerate() {
                let x = raw[src_row];
                if x.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: key,
                        index: src_row,
                    });
                }
                if x.is_nan() {
                    for col in &mut cols {
                        col[out_row] = f64::NAN;
                    }
                } else {
                    let row_vals = ns.eval_scalar_checked(x, &key, src_row)?;
                    for (c, &val) in row_vals.iter().enumerate() {
                        cols[c][out_row] = val;
                    }
                }
            }
            Ok(cols)
        }
        Factor::Indicator(_) => {
            let Some(FittedTransform::Indicator(state)) = transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted indicator state for `{key}`"
                )));
            };
            let labels = raw_cache.get_categorical_labels(&state.factor_var)?;
            let interact_vals = match &state.interact_var {
                Some(var) => Some(raw_cache.get_numeric_var(var)?),
                None => None,
            };
            let known_set: BTreeSet<&str> = state.known_levels.iter().map(String::as_str).collect();
            let active_idx: BTreeMap<&str, usize> = state
                .active_levels
                .iter()
                .enumerate()
                .map(|(c, lv)| (lv.as_str(), c))
                .collect();

            let mut cols = vec![vec![0.0_f64; n_kept]; state.active_levels.len()];
            for (out_row, &src_row) in kept_rows.iter().enumerate() {
                let x_opt = interact_vals.map(|vs| vs[src_row]);
                if let Some(xv) = x_opt
                    && xv.is_infinite()
                {
                    return Err(SoError::NonFiniteInput {
                        name: key,
                        index: src_row,
                    });
                }
                match &labels[src_row] {
                    None => {
                        for col in &mut cols {
                            col[out_row] = f64::NAN;
                        }
                    }
                    Some(lv) => {
                        if !known_set.contains(lv.as_str()) {
                            return Err(SoError::InvalidInput(format!(
                                "unseen level `{lv}` in indicator column `{}` (known levels: {:?})",
                                state.factor_var, state.known_levels
                            )));
                        }
                        if let Some(xv) = x_opt
                            && xv.is_nan()
                        {
                            for col in &mut cols {
                                col[out_row] = f64::NAN;
                            }
                            continue;
                        }
                        if let Some(&c) = active_idx.get(lv.as_str()) {
                            cols[c][out_row] = x_opt.unwrap_or(1.0);
                        }
                    }
                }
            }
            Ok(cols)
        }
        Factor::SunAb(_) => {
            let Some(FittedTransform::SunAb(state)) = transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted sunab state for `{key}`"
                )));
            };
            let cohorts = raw_cache.get_i64_var(&state.spec.cohort_var)?;
            let periods = raw_cache.get_i64_var(&state.spec.period_var)?;
            let cell_idx: BTreeMap<(i64, i64), usize> = state
                .cells
                .iter()
                .enumerate()
                .map(|(c, &ge)| (ge, c))
                .collect();
            let mut cols = vec![vec![0.0_f64; n_kept]; state.cells.len()];
            for (out_row, &src_row) in kept_rows.iter().enumerate() {
                match (cohorts[src_row], periods[src_row]) {
                    (Some(g), Some(t)) => {
                        let e = t.checked_sub(g).ok_or_else(|| {
                            SoError::InvalidInput(format!(
                                "sunab(...): integer overflow computing period ({t}) - cohort ({g}) at row {src_row}"
                            ))
                        })?;
                        if let Some(&c) = cell_idx.get(&(g, e)) {
                            cols[c][out_row] = 1.0;
                        } else {
                            validate_sunab_zero_cell(state, g, e, &key, src_row)?;
                        }
                    }
                    _ => {
                        for col in &mut cols {
                            col[out_row] = f64::NAN;
                        }
                    }
                }
            }
            Ok(cols)
        }
        _ => {
            let col = eval_fitted_scalar_factor(&ef.factor, kept_rows, raw_cache, transforms)?;
            Ok(vec![col])
        }
    }
}

fn eval_encoded_block(
    block: &EncodedBlock,
    kept_rows: &[usize],
    raw_cache: &RawEvalCache,
    categorical_levels: &IndexMap<String, CategoricalState>,
    transforms: &IndexMap<String, FittedTransform>,
) -> SoResult<Mat<f64>> {
    let n_kept = kept_rows.len();
    let mut columns: Vec<Vec<f64>> = Vec::with_capacity(block.col_names.len());
    if block.has_intercept {
        columns.push(vec![1.0_f64; n_kept]);
    }

    for term in &block.terms {
        let mut term_cols: Vec<Vec<f64>> = vec![vec![1.0_f64; n_kept]];
        let term_name: String = term
            .factors
            .iter()
            .map(|ef| ef.factor.canonical_name())
            .collect::<Vec<_>>()
            .join(":");
        for (f_idx, ef) in term.factors.iter().enumerate() {
            let f_cols =
                eval_encoded_factor_cols(ef, kept_rows, raw_cache, categorical_levels, transforms)?;
            if f_idx == 0 {
                term_cols = f_cols;
            } else {
                let mut next = Vec::with_capacity(term_cols.len() * f_cols.len());
                for left in &term_cols {
                    for right in &f_cols {
                        let mut prod = Vec::with_capacity(n_kept);
                        for (out_row, (&a, &b)) in left.iter().zip(right.iter()).enumerate() {
                            let src_row = kept_rows[out_row];
                            if a.is_infinite() || b.is_infinite() {
                                return Err(SoError::NonFiniteInput {
                                    name: term_name,
                                    index: src_row,
                                });
                            }
                            if a.is_nan() || b.is_nan() {
                                prod.push(f64::NAN);
                                continue;
                            }
                            let p = a * b;
                            if p.is_infinite() {
                                return Err(SoError::NonFiniteInput {
                                    name: term_name,
                                    index: src_row,
                                });
                            }
                            if p.is_nan() {
                                return Err(SoError::InvalidInput(format!(
                                    "interaction `{term_name}` produced NaN from finite factors ({a}, {b}) at row {src_row}"
                                )));
                            }
                            prod.push(p);
                        }
                        next.push(prod);
                    }
                }
                term_cols = next;
            }
        }
        columns.extend(term_cols);
    }

    let ncols = columns.len();
    let mut mat = Mat::<f64>::zeros(n_kept, ncols);
    for (j, col) in columns.iter().enumerate() {
        for (i, &val) in col.iter().enumerate() {
            mat[(i, j)] = val;
        }
    }
    Ok(mat)
}

fn eval_offsets(
    offsets: &[ArithExpr],
    table: &TableView<'_>,
    nrows: usize,
    kept_rows: &[usize],
) -> SoResult<Option<Vec<f64>>> {
    if offsets.is_empty() {
        return Ok(None);
    }
    let mut total = vec![0.0_f64; kept_rows.len()];
    for expr in offsets {
        let vals = eval_arith_expr(expr, table, nrows)?;
        for (out_i, &src_i) in kept_rows.iter().enumerate() {
            total[out_i] += vals[src_i];
            if total[out_i].is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: "offset".to_owned(),
                    index: src_i,
                });
            }
        }
    }
    Ok(Some(total))
}

fn fit_contiguous_group_codes(
    name: &str,
    labels: &[Option<String>],
    declared: Option<&[String]>,
    kept_rows: &[usize],
) -> SoResult<(Vec<String>, Vec<usize>)> {
    let mut observed: BTreeSet<&str> = BTreeSet::new();
    for &r in kept_rows {
        let lv = labels[r]
            .as_deref()
            .ok_or_else(|| SoError::NonFiniteInput {
                name: name.to_owned(),
                index: r,
            })?;
        observed.insert(lv);
    }

    let levels: Vec<String> = if let Some(decl) = declared {
        decl.iter()
            .filter(|lv| observed.contains(lv.as_str()))
            .cloned()
            .collect()
    } else {
        observed.into_iter().map(str::to_owned).collect()
    };

    let code_map: BTreeMap<&str, usize> = levels
        .iter()
        .enumerate()
        .map(|(idx, lv)| (lv.as_str(), idx))
        .collect();
    let mut codes = Vec::with_capacity(kept_rows.len());
    for &r in kept_rows {
        let lv = labels[r]
            .as_deref()
            .ok_or_else(|| SoError::NonFiniteInput {
                name: name.to_owned(),
                index: r,
            })?;
        let &code = code_map.get(lv).ok_or_else(|| {
            SoError::InvalidInput(format!(
                "group label `{lv}` missing from dictionary `{name}`"
            ))
        })?;
        codes.push(code);
    }
    Ok((levels, codes))
}

fn map_labels_to_fitted_codes(
    name: &str,
    labels: &[Option<String>],
    kept_rows: &[usize],
    fitted_levels: &[String],
    kind_label: &str,
) -> SoResult<Vec<usize>> {
    let code_map: BTreeMap<&str, usize> = fitted_levels
        .iter()
        .enumerate()
        .map(|(idx, lv)| (lv.as_str(), idx))
        .collect();
    let mut codes = Vec::with_capacity(kept_rows.len());
    for &r in kept_rows {
        let lv = labels[r]
            .as_deref()
            .ok_or_else(|| SoError::NonFiniteInput {
                name: name.to_owned(),
                index: r,
            })?;
        let &code = code_map.get(lv).ok_or_else(|| {
            SoError::InvalidInput(format!(
                "unseen {kind_label} level `{lv}` in `{name}` (known levels: {fitted_levels:?})"
            ))
        })?;
        codes.push(code);
    }
    Ok(codes)
}

#[cfg(test)]
mod tests {
    use so_core::{OwnedColumn, Table};

    use super::*;

    fn sample_table() -> Table {
        Table::from_columns([
            (
                "y",
                OwnedColumn::F64(vec![1.2, 2.5, 3.1, 4.8, 5.0, 6.4, 7.2, 8.9]),
            ),
            (
                "x1",
                OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            ),
            (
                "x2",
                OwnedColumn::F64(vec![2.0, 1.5, 4.0, 3.5, 6.0, 5.5, 8.0, 7.5]),
            ),
            (
                "region",
                OwnedColumn::from_strings(&[
                    "west", "east", "north", "east", "west", "north", "east", "west",
                ]),
            ),
            (
                "tier",
                OwnedColumn::from_strings(&["b", "a", "a", "b", "a", "b", "a", "b"]),
            ),
            (
                "firm",
                OwnedColumn::I64(vec![10, 10, 20, 20, 30, 30, 10, 20]),
            ),
            (
                "year",
                OwnedColumn::I64(vec![2020, 2021, 2020, 2021, 2020, 2021, 2020, 2021]),
            ),
        ])
        .unwrap()
    }

    #[test]
    fn orthogonal_poly_matches_r_orthonormality_and_stateful_eval() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let poly = PolyState::fit(&x, 3, false).unwrap();
        let mat = poly.eval(&x).unwrap();
        assert_eq!(mat.shape(), (8, 3));

        // Zero mean, unit norm, pairwise orthogonal
        for c1 in 0..3 {
            let mean: f64 = (0..8).map(|r| mat[(r, c1)]).sum();
            assert!(mean.abs() < 1e-14, "col {c1} mean = {mean}");
            for c2 in 0..3 {
                let dot: f64 = (0..8).map(|r| mat[(r, c1)] * mat[(r, c2)]).sum();
                let target = if c1 == c2 { 1.0 } else { 0.0 };
                assert!(
                    (dot - target).abs() < 1e-13,
                    "gram({c1}, {c2}) = {dot}, expected {target}"
                );
            }
        }

        // Exact R poly(1:4, 3) values
        let p4 = PolyState::fit(&[1.0, 2.0, 3.0, 4.0], 3, false).unwrap();
        let m4 = p4.eval(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let inv_s20 = 1.0 / 20.0_f64.sqrt();
        assert!((m4[(0, 0)] - (-3.0 * inv_s20)).abs() < 1e-14);
        assert!((m4[(0, 1)] - 0.5).abs() < 1e-14);
        assert!((m4[(0, 2)] - (-inv_s20)).abs() < 1e-14);
        // Stateful single-point evaluation reproduces training row 1 exactly
        let single = p4.eval(&[2.0]).unwrap();
        for c in 0..3 {
            assert!((single[(0, c)] - m4[(1, c)]).abs() < 1e-15);
        }
    }

    #[test]
    fn wilkinson_no_intercept_categorical_full_rank_rules() {
        let tbl = sample_table();
        let view = tbl.as_view();

        // With intercept: 1 + (3 - 1) + (2 - 1) = 4 cols
        let f_int = Formula::parse("y ~ region + tier").unwrap();
        let dm_int = f_int.materialize(&view, MissingPolicy::Raise).unwrap();
        assert_eq!(
            dm_int.col_names,
            vec![
                "(Intercept)",
                "region[T.north]",
                "region[T.west]",
                "tier[T.b]"
            ]
        );
        assert_eq!(dm_int.ncols(), 4);

        // Without intercept: first factor `region` gets full 3 dummies, `tier` gets reduced 1 dummy -> 4 cols (full rank!)
        let f_noint = Formula::parse("y ~ 0 + region + tier").unwrap();
        let dm_noint = f_noint.materialize(&view, MissingPolicy::Raise).unwrap();
        assert_eq!(
            dm_noint.col_names,
            vec!["region[east]", "region[north]", "region[west]", "tier[T.b]"]
        );
        assert_eq!(dm_noint.ncols(), 4);

        // Nested `region / tier` with intercept: 1 + (3 - 1) + 3*(2 - 1) = 6 cols
        let f_nest = Formula::parse("y ~ region / tier").unwrap();
        let dm_nest = f_nest.materialize(&view, MissingPolicy::Raise).unwrap();
        assert_eq!(dm_nest.ncols(), 6);
    }

    #[test]
    fn dot_expansion_and_subtraction_materialize_correctly() {
        let tbl = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("a", OwnedColumn::F64(vec![1.0, 0.0, 2.0, 3.0])),
            ("b", OwnedColumn::F64(vec![4.0, 5.0, 6.0, 7.0])),
            ("c", OwnedColumn::F64(vec![2.0, 3.0, 1.0, 0.0])),
        ])
        .unwrap();
        let view = tbl.as_view();

        let dm_all = Formula::parse("y ~ .")
            .unwrap()
            .materialize(&view, MissingPolicy::Raise)
            .unwrap();
        assert_eq!(dm_all.col_names, vec!["(Intercept)", "a", "b", "c"]);

        let dm_sub = Formula::parse("y ~ . - b")
            .unwrap()
            .materialize(&view, MissingPolicy::Raise)
            .unwrap();
        assert_eq!(dm_sub.col_names, vec!["(Intercept)", "a", "c"]);
    }

    #[test]
    fn stateful_encoding_transform_matches_training_and_handles_test_subset() {
        let train = sample_table();
        let f = Formula::parse(
            "y ~ center(x1) + scale(x2) + poly(x1, 2) + bs(x1, 4) + ns(x2, 3) + C(region, Sum) + offset(log(x1))",
        )
        .unwrap();
        let train_dm = f
            .materialize(&train.as_view(), MissingPolicy::Raise)
            .unwrap();

        // Transform the first 2 rows as a test table WITHOUT `y` and with only 2 of the 3 `region` levels!
        let test = Table::from_columns([
            ("x1", OwnedColumn::F64(vec![1.0, 2.0])),
            ("x2", OwnedColumn::F64(vec![2.0, 1.5])),
            ("region", OwnedColumn::from_strings(&["west", "east"])),
        ])
        .unwrap();
        let pred_dm = train_dm.encoding.transform(&test.as_view()).unwrap();

        assert!(pred_dm.y.is_none());
        assert_eq!(pred_dm.col_names, train_dm.col_names);
        assert_eq!(pred_dm.nrows(), 2);
        assert_eq!(pred_dm.ncols(), train_dm.ncols());

        for r in 0..2 {
            for c in 0..train_dm.ncols() {
                assert!(
                    (pred_dm.x[(r, c)] - train_dm.x[(r, c)]).abs() < 1e-13,
                    "train/test transform drift at ({r}, {c}) col `{}`: {} vs {}",
                    train_dm.col_names[c],
                    pred_dm.x[(r, c)],
                    train_dm.x[(r, c)]
                );
            }
        }
        assert_eq!(
            pred_dm.offset.as_ref().unwrap()[0],
            train_dm.offset.as_ref().unwrap()[0]
        );
        assert_eq!(
            pred_dm.offset.as_ref().unwrap()[1],
            train_dm.offset.as_ref().unwrap()[1]
        );

        // Unseen category level in test fails loudly
        let bad_test = Table::from_columns([
            ("x1", OwnedColumn::F64(vec![1.0])),
            ("x2", OwnedColumn::F64(vec![2.0])),
            ("region", OwnedColumn::from_strings(&["south"])),
        ])
        .unwrap();
        assert!(matches!(
            train_dm.encoding.transform(&bad_test.as_view()),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn missing_policy_and_lag_diff_row_masking() {
        let tbl = Table::from_columns([
            (
                "y",
                OwnedColumn::F64(vec![10.0, 20.0, f64::NAN, 40.0, 50.0, 60.0]),
            ),
            ("x", OwnedColumn::F64(vec![1.0, 4.0, 9.0, 16.0, 25.0, 36.0])),
        ])
        .unwrap();
        let view = tbl.as_view();

        let f = Formula::parse("y ~ L(x, 1) + D(x, 1)").unwrap();

        // MissingPolicy::Raise fails on row 0 (NaN from L(x, 1)) or row 2 (NaN in y)
        assert!(matches!(
            f.materialize(&view, MissingPolicy::Raise),
            Err(SoError::NonFiniteInput { .. })
        ));

        // MissingPolicy::Omit drops row 0 (leading lag/diff NaN) and row 2 (NaN in y)
        let dm = f.materialize(&view, MissingPolicy::Omit).unwrap();
        assert_eq!(dm.kept_rows, vec![1, 3, 4, 5]);
        assert_eq!(dm.col_names, vec!["(Intercept)", "L(x, 1)", "D(x, 1)"]);
        // Row 1: x[1]=4, L(x,1)=1, D(x,1)=3
        assert_eq!(dm.x[(0, 1)], 1.0);
        assert_eq!(dm.x[(0, 2)], 3.0);
        // Row 3: x[3]=16, L(x,1)=9, D(x,1)=7
        assert_eq!(dm.x[(1, 1)], 9.0);
        assert_eq!(dm.x[(1, 2)], 7.0);
        assert_eq!(dm.y.as_ref().unwrap()[0], 20.0);
        assert_eq!(dm.y.as_ref().unwrap()[1], 40.0);

        // MissingPolicy::Propagate keeps all 6 rows with NaNs preserved
        let dm_prop = f.materialize(&view, MissingPolicy::Propagate).unwrap();
        assert_eq!(dm_prop.kept_rows, vec![0, 1, 2, 3, 4, 5]);
        assert!(dm_prop.x[(0, 1)].is_nan());
        assert!(dm_prop.y.as_ref().unwrap()[2].is_nan());
    }

    #[test]
    fn fe_iv_and_mixed_effects_materialize_contiguous_codes() {
        let tbl = sample_table();
        let view = tbl.as_view();

        let dm_fe_iv = Formula::parse("y ~ x1 | firm + year | (x2 ~ I(x1^2))")
            .unwrap()
            .materialize(&view, MissingPolicy::Raise)
            .unwrap();
        assert_eq!(dm_fe_iv.col_names, vec!["x1"]);
        assert_eq!(dm_fe_iv.fe_groups.len(), 2);
        assert_eq!(dm_fe_iv.fe_groups[0].0, "firm");
        assert_eq!(dm_fe_iv.fe_groups[0].1, vec![0, 0, 1, 1, 2, 2, 0, 1]);
        assert_eq!(dm_fe_iv.fe_groups[1].0, "year");
        assert_eq!(dm_fe_iv.fe_groups[1].1, vec![0, 1, 0, 1, 0, 1, 0, 1]);
        let (endog, endog_names) = dm_fe_iv.iv_endog.as_ref().unwrap();
        assert_eq!(endog_names, &vec!["x2".to_owned()]);
        assert_eq!(endog.shape(), (8, 1));
        let (instr, instr_names) = dm_fe_iv.iv_instruments.as_ref().unwrap();
        assert_eq!(instr_names, &vec!["I(x1^2)".to_owned()]);
        assert_eq!(instr[(2, 0)], 9.0);

        let dm_re = Formula::parse("y ~ x1 + (1 + x1 || firm) + (1 | firm/year)")
            .unwrap()
            .materialize(&view, MissingPolicy::Raise)
            .unwrap();
        // 2 uncorrelated blocks from `(1 + x1 || firm)` + 2 nested blocks from `(1 | firm/year)`
        assert_eq!(dm_re.random_effects.len(), 4);
        assert_eq!(dm_re.random_effects[0].col_names, vec!["(Intercept)"]);
        assert!(!dm_re.random_effects[0].correlated);
        assert_eq!(dm_re.random_effects[1].col_names, vec!["x1"]);
        assert!(!dm_re.random_effects[1].correlated);
        assert_eq!(dm_re.random_effects[2].group_name, "firm");
        assert_eq!(dm_re.random_effects[3].group_name, "firm:year");
        assert_eq!(dm_re.random_effects[3].group_levels.len(), 6);
    }

    #[test]
    fn poly_state_fit_512_subnormal_residual_reports_singular_matrix() {
        // Phase C #43 Finding #2: n = 512 near-constant vector with subnormal squared norm
        // must return SingularMatrix rather than NumericalInstability.
        let mut x = vec![0.0_f64; 512];
        x[511] = 1e-170;
        let res = PolyState::fit(&x, 2, false);
        assert!(
            matches!(res, Err(SoError::SingularMatrix(_))),
            "expected SingularMatrix, got {res:?}"
        );
    }

    #[test]
    fn adr005_infinity_is_never_omitted_and_transform_domain_errors_fail_loudly() {
        // 1. ±Inf in y, X, or F64 FE column MUST return NonFiniteInput under Raise, Omit, AND Propagate.
        for inf_val in [f64::INFINITY, f64::NEG_INFINITY] {
            let tbl_y = Table::from_columns([
                ("y", OwnedColumn::F64(vec![1.0, inf_val, 3.0])),
                ("x", OwnedColumn::F64(vec![1.0, f64::NAN, 3.0])),
            ])
            .unwrap();
            let tbl_x = Table::from_columns([
                ("y", OwnedColumn::F64(vec![1.0, f64::NAN, 3.0])),
                ("x", OwnedColumn::F64(vec![1.0, inf_val, 3.0])),
            ])
            .unwrap();
            let tbl_fe = Table::from_columns([
                ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
                ("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
                ("fe", OwnedColumn::F64(vec![1.0, inf_val, 2.0])),
            ])
            .unwrap();

            let f_xy = Formula::parse("y ~ x").unwrap();
            let f_fe = Formula::parse("y ~ x | fe").unwrap();
            for policy in [
                MissingPolicy::Raise,
                MissingPolicy::Omit,
                MissingPolicy::Propagate,
            ] {
                assert!(matches!(
                    f_xy.materialize(&tbl_y.as_view(), policy),
                    Err(SoError::NonFiniteInput { index: 1, .. })
                ));
                assert!(matches!(
                    f_xy.materialize(&tbl_x.as_view(), policy),
                    Err(SoError::NonFiniteInput { index: 1, .. })
                ));
                assert!(matches!(
                    f_fe.materialize(&tbl_fe.as_view(), policy),
                    Err(SoError::NonFiniteInput { index: 1, .. })
                ));
            }
        }

        // 2. Finite-input transform domain errors MUST fail loudly even under MissingPolicy::Omit / Propagate.
        let neg_tbl = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
            ("x", OwnedColumn::F64(vec![2.0, -2.0, 4.0])),
        ])
        .unwrap();
        let zero_tbl = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
            ("x", OwnedColumn::F64(vec![2.0, 0.0, 4.0])),
        ])
        .unwrap();
        let big_tbl = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
            ("x", OwnedColumn::F64(vec![1.0, 1000.0, 2.0])),
        ])
        .unwrap();

        for policy in [MissingPolicy::Omit, MissingPolicy::Propagate] {
            assert!(matches!(
                Formula::parse("y ~ log(x)")
                    .unwrap()
                    .materialize(&neg_tbl.as_view(), policy),
                Err(SoError::InvalidInput(_))
            ));
            assert!(matches!(
                Formula::parse("y ~ sqrt(x)")
                    .unwrap()
                    .materialize(&neg_tbl.as_view(), policy),
                Err(SoError::InvalidInput(_))
            ));
            assert!(matches!(
                Formula::parse("y ~ log(x)")
                    .unwrap()
                    .materialize(&zero_tbl.as_view(), policy),
                Err(SoError::NonFiniteInput { index: 1, .. })
            ));
            assert!(matches!(
                Formula::parse("y ~ I(1 / x)")
                    .unwrap()
                    .materialize(&zero_tbl.as_view(), policy),
                Err(SoError::NonFiniteInput { index: 1, .. })
            ));
            assert!(matches!(
                Formula::parse("y ~ I(x / x)")
                    .unwrap()
                    .materialize(&zero_tbl.as_view(), policy),
                Err(SoError::InvalidInput(_))
            ));
            assert!(matches!(
                Formula::parse("y ~ exp(x)")
                    .unwrap()
                    .materialize(&big_tbl.as_view(), policy),
                Err(SoError::NonFiniteInput { index: 1, .. })
            ));
        }

        // 3. Genuine NaN in `x` under `y ~ log(x)` with Omit still omits cleanly (not a domain error).
        let nan_log_tbl = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
            ("x", OwnedColumn::F64(vec![1.0, f64::NAN, 4.0])),
        ])
        .unwrap();
        let dm_nan_log = Formula::parse("y ~ log(x)")
            .unwrap()
            .materialize(&nan_log_tbl.as_view(), MissingPolicy::Omit)
            .unwrap();
        assert_eq!(dm_nan_log.kept_rows, vec![0, 2]);
        assert!(dm_nan_log.has_interior_omission());

        // 4. L(x, 1) lag boundary still omits row 0 cleanly under Omit (no interior gap).
        let lag_tbl = Table::from_columns([
            ("y", OwnedColumn::F64(vec![10.0, 20.0, 30.0, 40.0])),
            ("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
        ])
        .unwrap();
        let dm_lag = Formula::parse("y ~ L(x, 1)")
            .unwrap()
            .materialize(&lag_tbl.as_view(), MissingPolicy::Omit)
            .unwrap();
        assert_eq!(dm_lag.kept_rows, vec![1, 2, 3]);
        assert!(!dm_lag.has_interior_omission());
    }

    #[test]
    fn adr005_materialize_with_aux_aligns_transforms_fe_and_catches_aux_inf() {
        let tbl = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0])),
            ("x", OwnedColumn::F64(vec![10.0, 20.0, 30.0, 40.0, 1000.0])),
            ("fe", OwnedColumn::I64(vec![1, 1, 2, 2, 99])),
            ("dur", OwnedColumn::F64(vec![5.0, 6.0, f64::NAN, 8.0, 9.0])),
            ("unused_inf", OwnedColumn::F64(vec![f64::INFINITY; 5])),
        ])
        .unwrap();
        let weights = [1.0, 2.0, 3.0, 4.0, f64::NAN];
        let f = Formula::parse("y ~ center(x) | fe").unwrap();

        // Auxiliary NaN in `dur` (row 2) and `weights` (row 4) are omitted BEFORE fitting `center(x)` and `fe`!
        let dm = f
            .materialize_with_aux(
                &tbl.as_view(),
                MissingPolicy::Omit,
                &[("weights", &weights)],
                &["dur"],
            )
            .unwrap();
        assert_eq!(dm.kept_rows, vec![0, 1, 3]);
        // Mean of x on kept rows [10, 20, 40] = 70/3 (NOT polluted by row 4's 1000.0!).
        let expected_mean = 70.0 / 3.0;
        assert!((dm.x[(0, 0)] - (10.0 - expected_mean)).abs() < 1e-12);
        assert!((dm.x[(2, 0)] - (40.0 - expected_mean)).abs() < 1e-12);
        // FE codes are contiguous [0, 0, 1] (level 99 at dropped row 4 never enters).
        assert_eq!(dm.fe_groups[0].1, vec![0, 0, 1]);

        // ±Inf in auxiliary slice fails immediately even under Omit.
        let bad_w = [1.0, 2.0, f64::INFINITY, 4.0, 5.0];
        assert!(matches!(
            f.materialize_with_aux(
                &tbl.as_view(),
                MissingPolicy::Omit,
                &[("weights", &bad_w)],
                &["dur"]
            ),
            Err(SoError::NonFiniteInput { index: 2, .. })
        ));

        // Out-of-sample transform_with_aux also rejects ±Inf in auxiliary slice.
        assert!(matches!(
            dm.encoding.transform_with_aux(
                &tbl.as_view(),
                MissingPolicy::Omit,
                &[("weights", &bad_w)],
                &[],
            ),
            Err(SoError::NonFiniteInput { index: 2, .. })
        ));
    }

    #[test]
    fn adr005_round2_post_transform_spline_interaction_and_dot_aux_regressions() {
        // 1. scale(x) on extreme finite [-1.5e308, 1.5e308, 1.5e308] equilibrates cleanly to exact z-score.
        let ext_tbl = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
            ("x", OwnedColumn::F64(vec![-1.5e308, 1.5e308, 1.5e308])),
        ])
        .unwrap();
        let dm_scale = Formula::parse("y ~ scale(x)")
            .unwrap()
            .materialize(&ext_tbl.as_view(), MissingPolicy::Raise)
            .unwrap();
        let expected_z0 = -2.0 / 3.0_f64.sqrt();
        let expected_z1 = 1.0 / 3.0_f64.sqrt();
        assert!((dm_scale.x[(0, 1)] - expected_z0).abs() < 1e-13);
        assert!((dm_scale.x[(1, 1)] - expected_z1).abs() < 1e-13);
        assert!((dm_scale.x[(2, 1)] - expected_z1).abs() < 1e-13);

        // Out-of-sample scale(x) overflow on huge x_new -> NonFiniteInput.
        let tiny_tbl = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
            ("x", OwnedColumn::F64(vec![0.0, 1e-200, 2e-200])),
        ])
        .unwrap();
        let enc_scale = Formula::parse("y ~ scale(x)")
            .unwrap()
            .materialize(&tiny_tbl.as_view(), MissingPolicy::Raise)
            .unwrap()
            .encoding;
        let huge_new = Table::from_columns([("x", OwnedColumn::F64(vec![1e200]))]).unwrap();
        assert!(matches!(
            enc_scale.transform_with_policy(&huge_new.as_view(), MissingPolicy::Raise),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));

        // 2. center(x) overflow on [-1.5e308, 1.5e308, 1.5e308] -> NonFiniteInput (both RHS and LHS).
        assert!(matches!(
            Formula::parse("y ~ center(x)")
                .unwrap()
                .materialize(&ext_tbl.as_view(), MissingPolicy::Raise),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));
        assert!(matches!(
            Formula::parse("center(x) ~ y")
                .unwrap()
                .materialize(&ext_tbl.as_view(), MissingPolicy::Omit),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));

        // 3. poly(x, 2, raw=true) overflow, out-of-sample PolyState::eval overflow, and poly:z (+Inf)*0 guard.
        let poly_ovf = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
            ("x", OwnedColumn::F64(vec![1.0, 2.0, 1e160])),
            ("z", OwnedColumn::F64(vec![1.0, 1.0, 0.0])),
        ])
        .unwrap();
        assert!(matches!(
            Formula::parse("y ~ poly(x, 2, raw=true)")
                .unwrap()
                .materialize(&poly_ovf.as_view(), MissingPolicy::Omit),
            Err(SoError::NonFiniteInput { index: 2, .. })
        ));
        assert!(matches!(
            Formula::parse("y ~ poly(x, 2, raw=true):z")
                .unwrap()
                .materialize(&poly_ovf.as_view(), MissingPolicy::Raise),
            Err(SoError::NonFiniteInput { index: 2, .. })
        ));
        let p_orth = PolyState::fit(&[1.0, 2.0, 3.0, 4.0], 2, false).unwrap();
        assert!(matches!(
            p_orth.eval(&[1e160]),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));

        // 4. Interaction x1:x2 overflow -> NonFiniteInput.
        let inter_ovf = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
            ("x1", OwnedColumn::F64(vec![1.0, 1e200, 3.0])),
            ("x2", OwnedColumn::F64(vec![1.0, 1e200, 3.0])),
        ])
        .unwrap();
        assert!(matches!(
            Formula::parse("y ~ x1:x2")
                .unwrap()
                .materialize(&inter_ovf.as_view(), MissingPolicy::Omit),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));

        // 5. bs(x, 4) on extreme finite [-1.5e308, 0, 1e308, 1.5e308] stays finite (no NaN);
        //    out-of-sample ns(x, 3) extrapolation overflow -> NonFiniteInput.
        let bs_ext = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("x", OwnedColumn::F64(vec![-1.5e308, 0.0, 1e308, 1.5e308])),
        ])
        .unwrap();
        let dm_bs = Formula::parse("y ~ bs(x, 4)")
            .unwrap()
            .materialize(&bs_ext.as_view(), MissingPolicy::Raise)
            .unwrap();
        for i in 0..dm_bs.nrows() {
            for j in 0..dm_bs.ncols() {
                assert!(dm_bs.x[(i, j)].is_finite());
            }
        }
        let ns_train = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("x", OwnedColumn::F64(vec![0.0, 1e-200, 2e-200, 3e-200])),
        ])
        .unwrap();
        let enc_ns = Formula::parse("y ~ ns(x, 3)")
            .unwrap()
            .materialize(&ns_train.as_view(), MissingPolicy::Raise)
            .unwrap()
            .encoding;
        assert!(matches!(
            enc_ns.transform_with_policy(&huge_new.as_view(), MissingPolicy::Raise),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));

        // 6. `.` wildcard expansion excludes `aux_table_cols` (zero leakage of survival/cluster cols).
        let surv_tbl = Table::from_columns([
            ("time", OwnedColumn::F64(vec![5.0, 6.0, 7.0, 8.0])),
            ("event", OwnedColumn::F64(vec![1.0, 0.0, 1.0, 1.0])),
            ("x1", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("x2", OwnedColumn::F64(vec![4.0, 3.0, 2.0, 1.0])),
        ])
        .unwrap();
        let dm_surv = Formula::parse("~ .")
            .unwrap()
            .materialize_with_aux(
                &surv_tbl.as_view(),
                MissingPolicy::Omit,
                &[],
                &["time", "event"],
            )
            .unwrap();
        assert_eq!(dm_surv.col_names, vec!["(Intercept)", "x1", "x2"]);

        let clust_tbl = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("x1", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("x2", OwnedColumn::F64(vec![4.0, 3.0, 2.0, 1.0])),
            ("cluster_id", OwnedColumn::I64(vec![10, 10, 20, 20])),
        ])
        .unwrap();
        let dm_clust = Formula::parse("y ~ .")
            .unwrap()
            .materialize_with_aux(
                &clust_tbl.as_view(),
                MissingPolicy::Omit,
                &[],
                &["cluster_id"],
            )
            .unwrap();
        assert_eq!(dm_clust.col_names, vec!["(Intercept)", "x1", "x2"]);
    }
}
