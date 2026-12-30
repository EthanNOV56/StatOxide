//! Lavaan-style Structural Equation Modeling (SEM) backed by the exact Reticular Action
//! Model (RAM) matrix engine $\Sigma(\theta) = F (I - A)^{-1} S (I - A)^{-\top} F^\top$.
//!
//! Features:
//! - [`SemModelSpec::parse`]: lavaan-compatible DSL (`=~` measurement, `~` structural
//!   regression, `~~` covariance/variance, `c*var` fixed parameter modifiers, `#` comments)
//! - Exact analytical matrix-calculus gradients for **ML**, **GLS**, **ULS**, and **DWLS**
//!   optimized via box-constrained `so_optim::minimize_lbfgs_b`
//! - **Expected** and **Observed** Fisher Information standard errors plus **Satorra–Bentler
//!   (1994)** robust scaled $\chi^2$ and sandwich standard errors from raw data
//! - Complete `lavaan`-grade fit indices ($\chi^2$, df, p-value, CFI, TLI, RMSEA with exact
//!   90% noncentral $\chi^2$ CI, SRMR, AIC, BIC), standardized estimates (`std_all`), and
//!   1-df Lagrange-multiplier **Modification Indices** (MI & EPC)

use std::collections::{BTreeSet, HashMap, HashSet};
use std::f64::consts::PI;

use indexmap::{IndexMap, IndexSet};
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_positive};
use so_dist::{ChiSquared, ContinuousDist};
use so_linalg::{
    CholeskySolver, LuSolver, Mat, MatRef, dot, inf_norm, mat_max_abs, mat_mul, mat_mul_t,
    mat_scal_in_place, mat_vec_mul, quad_form, validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, brent_root, minimize_lbfgs_b,
};
use so_special::{nchisq_cdf, norm_sf};
use so_stats::cov_matrix;

use crate::utils::{
    aic_bic, column_means_and_stds, equilibrated_col_rank, exact_pow2_scale, invert_symmetric_spd,
    mat_sub, serde_mat, symmetrize, validate_data_mat, validate_square_symmetric,
};

/// Structural equation operator in lavaan-style model syntax.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemOperator {
    /// Measurement loading (`latent =~ indicator`).
    Measure,
    /// Structural regression (`outcome ~ predictor`).
    Regress,
    /// Variance or covariance (`var1 ~~ var2`).
    Covariance,
}

/// Discrepancy estimator for SEM fitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemEstimator {
    /// Normal-theory Wishart Maximum Likelihood ($F_{\text{ML}}$).
    #[default]
    Ml,
    /// Generalized Least Squares ($F_{\text{GLS}} = \frac{1}{2}\operatorname{tr}((I - S^{-1}\Sigma)^2)$).
    Gls,
    /// Unweighted Least Squares ($F_{\text{ULS}} = \frac{1}{2}\operatorname{tr}((\Sigma - S)^2)$).
    Uls,
    /// Diagonally Weighted Least Squares ($F_{\text{DWLS}}$).
    Dwls,
    /// Weighted Least Squares Mean and Variance adjusted for ordinal indicators
    /// (polychoric/tetrachoric correlations + Asparouhov–Muthén 2010 scaled-shifted $\chi^2$).
    Wlsmv,
}

/// Missing-data handling strategy for [`SemModel::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemMissing {
    /// Complete-case analysis requiring finite inputs (default).
    #[default]
    Listwise,
    /// Full Information Maximum Likelihood over missingness-pattern sufficient statistics.
    Fiml,
}

/// Standard error computation strategy for [`SemModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemSeKind {
    /// Expected normal-theory Fisher Information $(\Delta^\top W \Delta)^{-1} / (N - 1)$.
    #[default]
    Expected,
    /// Observed Hessian Information computed from exact analytical gradients.
    Observed,
    /// Satorra–Bentler (1994) robust sandwich SEs and scaled $\chi^2$ (requires raw data).
    Robust,
}

/// Configuration for SEM estimation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemConfig {
    /// Discrepancy estimator (`Ml`, `Gls`, `Uls`, `Dwls`, `Wlsmv`).
    pub estimator: SemEstimator,
    /// Standard error method (`Expected`, `Observed`, `Robust`).
    pub se_kind: SemSeKind,
    /// Standardize exogenous latent variances to `1.0` instead of fixing the first indicator loading to `1.0`.
    pub std_lv: bool,
    /// Maximum L-BFGS-B iterations (default `1000`).
    pub max_iter: usize,
    /// Gradient convergence tolerance (default `1e-9`).
    pub tol: f64,
    /// Missing-data handling strategy (`Listwise` or `Fiml`; default `Listwise`).
    #[serde(default)]
    pub missing: SemMissing,
}

impl Default for SemConfig {
    fn default() -> Self {
        Self {
            estimator: SemEstimator::Ml,
            se_kind: SemSeKind::Expected,
            std_lv: false,
            max_iter: 1_000,
            tol: 1e-9,
            missing: SemMissing::Listwise,
        }
    }
}

/// A right-hand-side variable term with optional fixed numeric value (`c*var`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemTerm {
    /// Variable name.
    pub var: String,
    /// Fixed parameter value if explicitly specified (e.g., `1*x1` or `0*x2`), else `None` (free).
    pub fixed: Option<f64>,
}

/// A single parsed equation in the SEM DSL.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemFormula {
    /// Left-hand-side variable name.
    pub lhs: String,
    /// Equation operator (`=~`, `~`, or `~~`).
    pub op: SemOperator,
    /// Right-hand-side terms.
    pub rhs: Vec<SemTerm>,
}

/// Parsed lavaan-style Structural Equation Model specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemModelSpec {
    /// Parsed model statements in declaration order.
    pub formulas: Vec<SemFormula>,
    /// Observed manifest variables inferred from the model in deterministic order.
    pub observed_vars: Vec<String>,
    /// Latent factors inferred from the LHS of `=~` statements in deterministic order.
    pub latent_vars: Vec<String>,
}

fn validate_ident(token: &str) -> SoResult<String> {
    let s = token.trim();
    if s.is_empty() {
        return Err(SoError::FormulaError(
            "empty variable identifier in SEM syntax".to_owned(),
        ));
    }
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return Err(SoError::FormulaError(
            "empty variable identifier in SEM syntax".to_owned(),
        ));
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return Err(SoError::FormulaError(format!(
            "invalid SEM variable identifier `{s}` (must start with ASCII letter or `_`)"
        )));
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') {
        return Err(SoError::FormulaError(format!(
            "invalid characters in SEM variable identifier `{s}`"
        )));
    }
    Ok(s.to_owned())
}

fn parse_term(raw: &str) -> SoResult<SemTerm> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(SoError::FormulaError(
            "empty RHS term in SEM syntax".to_owned(),
        ));
    }
    if let Some((left, right)) = s.split_once('*') {
        let val: f64 = left.trim().parse().map_err(|_| {
            SoError::FormulaError(format!(
                "invalid fixed numeric modifier `{}` in SEM term `{s}`",
                left.trim()
            ))
        })?;
        if !val.is_finite() {
            return Err(SoError::FormulaError(format!(
                "non-finite fixed modifier in SEM term `{s}`"
            )));
        }
        let var = validate_ident(right)?;
        Ok(SemTerm {
            var,
            fixed: Some(val),
        })
    } else {
        let var = validate_ident(s)?;
        Ok(SemTerm { var, fixed: None })
    }
}

impl SemModelSpec {
    /// Parse a lavaan-style SEM specification string supporting `=~`, `~`, and `~~`,
    /// newline or `;` statement separators, `#` line comments, and `val*var` fixed values.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::FormulaError`] if syntax is empty, malformed, contains invalid
    /// variable identifiers, or defines zero observed variables.
    pub fn parse(syntax: &str) -> SoResult<Self> {
        let mut formulas = Vec::new();
        let mut latent_set: IndexSet<String> = IndexSet::new();
        let mut all_vars: IndexSet<String> = IndexSet::new();

        for raw_line in syntax.lines() {
            let no_comment = match raw_line.split_once('#') {
                Some((before, _)) => before,
                None => raw_line,
            };
            for stmt in no_comment.split(';') {
                let s = stmt.trim();
                if s.is_empty() {
                    continue;
                }
                let (lhs_raw, op, rhs_raw) = if let Some((l, r)) = s.split_once("=~") {
                    (l, SemOperator::Measure, r)
                } else if let Some((l, r)) = s.split_once("~~") {
                    (l, SemOperator::Covariance, r)
                } else if let Some((l, r)) = s.split_once('~') {
                    (l, SemOperator::Regress, r)
                } else {
                    return Err(SoError::FormulaError(format!(
                        "SEM statement `{s}` missing operator (`=~`, `~`, or `~~`)"
                    )));
                };

                let lhs = validate_ident(lhs_raw)?;
                if op == SemOperator::Measure {
                    latent_set.insert(lhs.clone());
                }
                all_vars.insert(lhs.clone());

                let mut rhs = Vec::new();
                for part in rhs_raw.split('+') {
                    let term = parse_term(part)?;
                    all_vars.insert(term.var.clone());
                    rhs.push(term);
                }
                if rhs.is_empty() {
                    return Err(SoError::FormulaError(format!(
                        "SEM statement `{s}` has empty right-hand side"
                    )));
                }
                formulas.push(SemFormula { lhs, op, rhs });
            }
        }

        if formulas.is_empty() {
            return Err(SoError::FormulaError(
                "SEM model specification contains no equations".to_owned(),
            ));
        }

        let observed_vars: Vec<String> = all_vars
            .iter()
            .filter(|v| !latent_set.contains(*v))
            .cloned()
            .collect();
        let latent_vars: Vec<String> = latent_set.into_iter().collect();

        if observed_vars.is_empty() {
            return Err(SoError::FormulaError(
                "SEM model specification defines zero observed manifest variables".to_owned(),
            ));
        }

        Ok(Self {
            formulas,
            observed_vars,
            latent_vars,
        })
    }
}

/// Estimated (or fixed) SEM parameter row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemParamEstimate {
    /// Left-hand-side variable name.
    pub lhs: String,
    /// Relation operator (`=~`, `~`, or `~~`).
    pub op: SemOperator,
    /// Right-hand-side variable name.
    pub rhs: String,
    /// Whether this parameter was freely estimated (`false` if fixed by identification/syntax).
    pub free: bool,
    /// Index into `free_theta` if free.
    pub param_index: Option<usize>,
    /// Unstandardized parameter estimate.
    pub estimate: f64,
    /// Standard error (`0.0` for fixed parameters).
    pub std_error: f64,
    /// Wald $z$-statistic (`estimate / std_error`, `0.0` for fixed parameters).
    pub z_value: f64,
    /// Two-sided Wald p-value (`1.0` for fixed parameters).
    pub p_value: f64,
    /// Completely standardized estimate (`std.all`).
    pub std_all: f64,
}

/// Modification Index (1-df Lagrange Multiplier test) for a fixed-zero parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModificationIndex {
    /// Left-hand-side variable.
    pub lhs: String,
    /// Relation operator (`=~`, `~`, or `~~`).
    pub op: SemOperator,
    /// Right-hand-side variable.
    pub rhs: String,
    /// Expected drop in $\chi^2$ (1-df score statistic) upon freeing this parameter.
    pub mi: f64,
    /// Expected Parameter Change (EPC) upon freeing this parameter.
    pub epc: f64,
}

/// Complete `lavaan`-grade global fit indices for an estimated SEM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemFitIndices {
    /// Model test statistic $\chi^2 = (N - 1) F(\hat{\theta})$.
    pub chi2: f64,
    /// Model degrees of freedom $\text{df} = \frac{p(p+1)}{2} - t$.
    pub df: usize,
    /// Model $\chi^2$ p-value.
    pub p_value: f64,
    /// Independence (baseline) model $\chi^2_0$.
    pub baseline_chi2: f64,
    /// Independence (baseline) model degrees of freedom $\frac{p(p-1)}{2}$.
    pub baseline_df: usize,
    /// Comparative Fit Index (Bentler 1990).
    pub cfi: f64,
    /// Tucker–Lewis Index / NNFI.
    pub tli: f64,
    /// Root Mean Square Error of Approximation (Steiger & Lind 1980).
    pub rmsea: f64,
    /// Exact 90% RMSEA lower confidence bound via noncentral $\chi^2$ inversion.
    pub rmsea_ci_lower: f64,
    /// Exact 90% RMSEA upper confidence bound via noncentral $\chi^2$ inversion.
    pub rmsea_ci_upper: f64,
    /// Standardized Root Mean Square Residual (Bentler).
    pub srmr: f64,
    /// Gaussian sample log-likelihood evaluated at $\hat{\Sigma}$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Satorra–Bentler (1994) scaling correction factor $c_{\text{SB}}$ (when raw data supplied).
    pub sb_scaling_factor: Option<f64>,
    /// Satorra–Bentler scaled test statistic $T_{\text{SB}} = \chi^2 / c_{\text{SB}}$.
    pub sb_chi2: Option<f64>,
    /// Satorra–Bentler scaled $\chi^2$ p-value.
    pub sb_p_value: Option<f64>,
}

/// Complete fitted Structural Equation Model result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemFit {
    /// Sample size $N$.
    pub n_obs: usize,
    /// Number of observed manifest variables $p$.
    pub n_observed: usize,
    /// Number of latent variables $q$.
    pub n_latent: usize,
    /// Number of freely estimated parameters $t$.
    pub n_free_params: usize,
    /// Estimator used.
    pub estimator: SemEstimator,
    /// Standard error strategy used.
    pub se_kind: SemSeKind,
    /// Observed variables in RAM order `0..p`.
    pub observed_vars: Vec<String>,
    /// Latent variables in RAM order `p..p+q`.
    pub latent_vars: Vec<String>,
    /// All model parameters (both free and fixed) with SEs, Wald tests, and `std_all`.
    pub params: Vec<SemParamEstimate>,
    /// Free parameter vector $\hat{\theta} \in \mathbb{R}^t$.
    pub free_theta: Vec<f64>,
    /// Asymptotic covariance matrix of $\hat{\theta}$ ($t \times t$).
    #[serde(with = "serde_mat")]
    pub param_vcov: Mat<f64>,
    /// Observed sample covariance matrix $S$ ($p \times p$, aligned to `observed_vars`).
    #[serde(with = "serde_mat")]
    pub sample_cov: Mat<f64>,
    /// Model-implied covariance matrix $\hat{\Sigma}(\hat{\theta})$ ($p \times p$).
    #[serde(with = "serde_mat")]
    pub implied_cov: Mat<f64>,
    /// RAM asymmetric directed-path matrix $A(\hat{\theta})$ ($m \times m$).
    #[serde(with = "serde_mat")]
    pub ram_a: Mat<f64>,
    /// RAM symmetric covariance matrix $S(\hat{\theta})$ ($m \times m$).
    #[serde(with = "serde_mat")]
    pub ram_s: Mat<f64>,
    /// Terminal discrepancy value $F(\hat{\theta})$.
    pub discrepancy: f64,
    /// Global goodness-of-fit indices.
    pub fit_indices: SemFitIndices,
    /// Modification indices for omitted fixed-zero parameters sorted descending by `mi`.
    pub modification_indices: Vec<ModificationIndex>,
    /// Whether the optimizer satisfied convergence tolerance.
    pub converged: bool,
    /// Number of L-BFGS-B iterations completed.
    pub iterations: usize,
}

// ============================================================================
// Internal RAM Layout & Exact Matrix-Calculus Discrepancy Engine
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RamMatrixKind {
    A,
    S,
}

#[derive(Debug, Clone)]
pub(crate) struct RamSlot {
    pub(crate) lhs: String,
    pub(crate) op: SemOperator,
    pub(crate) rhs: String,
    pub(crate) kind: RamMatrixKind,
    pub(crate) row: usize,
    pub(crate) col: usize,
    pub(crate) fixed_value: Option<f64>,
    pub(crate) free_idx: Option<usize>,
}

pub(crate) struct RamLayout {
    pub(crate) p: usize,
    pub(crate) q: usize,
    pub(crate) m: usize,
    pub(crate) var_names: Vec<String>,
    pub(crate) slots: Vec<RamSlot>,
    pub(crate) n_free: usize,
    pub(crate) is_variance_param: Vec<bool>,
    pub(crate) latent_anchor: HashMap<usize, usize>,
}

impl RamLayout {
    pub(crate) fn build(spec: &SemModelSpec, config: &SemConfig) -> SoResult<Self> {
        let p = spec.observed_vars.len();
        let q = spec.latent_vars.len();
        let m = p + q;

        let mut var_index: IndexMap<String, usize> = IndexMap::with_capacity(m);
        let mut var_names = Vec::with_capacity(m);
        for v in &spec.observed_vars {
            let idx = var_index.len();
            var_index.insert(v.clone(), idx);
            var_names.push(v.clone());
        }
        for v in &spec.latent_vars {
            let idx = var_index.len();
            var_index.insert(v.clone(), idx);
            var_names.push(v.clone());
        }

        let mut endogenous: HashSet<usize> = HashSet::new();
        let mut indicators: HashSet<usize> = HashSet::new();
        for f in &spec.formulas {
            let lhs_idx = *var_index.get(&f.lhs).ok_or_else(|| {
                SoError::FormulaError(format!("unknown SEM variable `{}`", f.lhs))
            })?;
            match f.op {
                SemOperator::Regress => {
                    endogenous.insert(lhs_idx);
                }
                SemOperator::Measure => {
                    for term in &f.rhs {
                        let rhs_idx = *var_index.get(&term.var).ok_or_else(|| {
                            SoError::FormulaError(format!("unknown SEM variable `{}`", term.var))
                        })?;
                        indicators.insert(rhs_idx);
                    }
                }
                SemOperator::Covariance => {}
            }
        }

        let mut slots: Vec<RamSlot> = Vec::new();
        let mut seen_a: HashSet<(usize, usize)> = HashSet::new();
        let mut seen_s: HashSet<(usize, usize)> = HashSet::new();
        let mut latent_first_indicator: HashSet<usize> = HashSet::new();
        let mut latent_anchor: HashMap<usize, usize> = HashMap::new();
        let mut n_free = 0usize;
        let mut is_variance_param = Vec::new();

        for f in &spec.formulas {
            let lhs_idx = *var_index.get(&f.lhs).ok_or_else(|| {
                SoError::FormulaError(format!("unknown SEM variable `{}`", f.lhs))
            })?;
            for term in &f.rhs {
                let rhs_idx = *var_index.get(&term.var).ok_or_else(|| {
                    SoError::FormulaError(format!("unknown SEM variable `{}`", term.var))
                })?;
                match f.op {
                    SemOperator::Measure => {
                        // Arrow: latent (lhs_idx) -> indicator (rhs_idx) enters A[rhs_idx, lhs_idx]
                        if !seen_a.insert((rhs_idx, lhs_idx)) {
                            continue;
                        }
                        let is_first = latent_first_indicator.insert(lhs_idx);
                        if is_first && rhs_idx < p {
                            latent_anchor.insert(lhs_idx, rhs_idx);
                        }
                        let fixed_value = if term.fixed.is_some() {
                            term.fixed
                        } else if is_first && !config.std_lv {
                            Some(1.0)
                        } else {
                            None
                        };
                        let free_idx = if fixed_value.is_none() {
                            let id = n_free;
                            n_free += 1;
                            is_variance_param.push(false);
                            Some(id)
                        } else {
                            None
                        };
                        slots.push(RamSlot {
                            lhs: f.lhs.clone(),
                            op: SemOperator::Measure,
                            rhs: term.var.clone(),
                            kind: RamMatrixKind::A,
                            row: rhs_idx,
                            col: lhs_idx,
                            fixed_value,
                            free_idx,
                        });
                    }
                    SemOperator::Regress => {
                        // Arrow: predictor (rhs_idx) -> outcome (lhs_idx) enters A[lhs_idx, rhs_idx]
                        if lhs_idx == rhs_idx {
                            return Err(SoError::FormulaError(format!(
                                "self-regression `{}` ~ `{}` is not permitted in SEM",
                                f.lhs, term.var
                            )));
                        }
                        if !seen_a.insert((lhs_idx, rhs_idx)) {
                            continue;
                        }
                        let free_idx = if term.fixed.is_none() {
                            let id = n_free;
                            n_free += 1;
                            is_variance_param.push(false);
                            Some(id)
                        } else {
                            None
                        };
                        slots.push(RamSlot {
                            lhs: f.lhs.clone(),
                            op: SemOperator::Regress,
                            rhs: term.var.clone(),
                            kind: RamMatrixKind::A,
                            row: lhs_idx,
                            col: rhs_idx,
                            fixed_value: term.fixed,
                            free_idx,
                        });
                    }
                    SemOperator::Covariance => {
                        let (r, c) = if lhs_idx >= rhs_idx {
                            (lhs_idx, rhs_idx)
                        } else {
                            (rhs_idx, lhs_idx)
                        };
                        if !seen_s.insert((r, c)) {
                            continue;
                        }
                        let free_idx = if term.fixed.is_none() {
                            let id = n_free;
                            n_free += 1;
                            is_variance_param.push(r == c);
                            Some(id)
                        } else {
                            None
                        };
                        slots.push(RamSlot {
                            lhs: f.lhs.clone(),
                            op: SemOperator::Covariance,
                            rhs: term.var.clone(),
                            kind: RamMatrixKind::S,
                            row: r,
                            col: c,
                            fixed_value: term.fixed,
                            free_idx,
                        });
                    }
                }
            }
        }

        // Auto variances for all observed and latent variables not explicitly declared
        for (idx, name_ref) in var_names.iter().enumerate().take(m) {
            if seen_s.insert((idx, idx)) {
                let is_exog_latent = idx >= p && !endogenous.contains(&idx);
                let fixed_value = if is_exog_latent && config.std_lv {
                    Some(1.0)
                } else {
                    None
                };
                let free_idx = if fixed_value.is_none() {
                    let id = n_free;
                    n_free += 1;
                    is_variance_param.push(true);
                    Some(id)
                } else {
                    None
                };
                let name = name_ref.clone();
                slots.push(RamSlot {
                    lhs: name.clone(),
                    op: SemOperator::Covariance,
                    rhs: name,
                    kind: RamMatrixKind::S,
                    row: idx,
                    col: idx,
                    fixed_value,
                    free_idx,
                });
            }
        }

        // Auto covariances among all exogenous variables (exogenous latents & non-indicator exogenous observed)
        let mut exog_vars: Vec<usize> = Vec::new();
        for idx in 0..m {
            let is_exog = if idx >= p {
                !endogenous.contains(&idx)
            } else {
                !endogenous.contains(&idx) && !indicators.contains(&idx)
            };
            if is_exog {
                exog_vars.push(idx);
            }
        }
        for (a_pos, &idx_a) in exog_vars.iter().enumerate() {
            for &idx_b in &exog_vars[(a_pos + 1)..] {
                let (r, c) = if idx_b > idx_a {
                    (idx_b, idx_a)
                } else {
                    (idx_a, idx_b)
                };
                if seen_s.insert((r, c)) {
                    let id = n_free;
                    n_free += 1;
                    is_variance_param.push(false);
                    slots.push(RamSlot {
                        lhs: var_names[c].clone(),
                        op: SemOperator::Covariance,
                        rhs: var_names[r].clone(),
                        kind: RamMatrixKind::S,
                        row: r,
                        col: c,
                        fixed_value: None,
                        free_idx: Some(id),
                    });
                }
            }
        }

        if n_free == 0 {
            return Err(SoError::InvalidInput(
                "SEM model has zero free parameters".to_owned(),
            ));
        }

        Ok(Self {
            p,
            q,
            m,
            var_names,
            slots,
            n_free,
            is_variance_param,
            latent_anchor,
        })
    }

    pub(crate) fn assemble_a_s(&self, theta: &[f64]) -> (Mat<f64>, Mat<f64>) {
        let mut a = Mat::<f64>::zeros(self.m, self.m);
        let mut s = Mat::<f64>::zeros(self.m, self.m);
        for slot in &self.slots {
            let val = match (slot.free_idx, slot.fixed_value) {
                (Some(idx), _) => theta[idx],
                (None, Some(v)) => v,
                (None, None) => 0.0,
            };
            match slot.kind {
                RamMatrixKind::A => {
                    a[(slot.row, slot.col)] = val;
                }
                RamMatrixKind::S => {
                    s[(slot.row, slot.col)] = val;
                    s[(slot.col, slot.row)] = val;
                }
            }
        }
        (a, s)
    }

    pub(crate) fn initial_theta(&self, sample_cov: MatRef<'_, f64>, std_lv: bool) -> Vec<f64> {
        let mut theta = vec![0.0_f64; self.n_free];
        for slot in &self.slots {
            let Some(idx) = slot.free_idx else {
                continue;
            };
            theta[idx] = match slot.op {
                SemOperator::Measure => {
                    let ind = slot.row;
                    let lat = slot.col;
                    if std_lv {
                        0.7 * sample_cov[(ind, ind)].max(1e-3).sqrt()
                    } else if let Some(&anchor) = self.latent_anchor.get(&lat) {
                        let denom = sample_cov[(anchor, anchor)].max(1e-6);
                        let ratio = sample_cov[(ind, anchor)] / denom;
                        if ratio.is_finite() && ratio.abs() > 0.05 {
                            ratio.clamp(-3.0, 3.0)
                        } else {
                            0.7
                        }
                    } else {
                        0.7
                    }
                }
                SemOperator::Regress => 0.1,
                SemOperator::Covariance => {
                    if slot.row == slot.col {
                        if slot.row < self.p {
                            0.5 * sample_cov[(slot.row, slot.row)].max(1e-3)
                        } else if let Some(&anchor) = self.latent_anchor.get(&slot.row) {
                            0.5 * sample_cov[(anchor, anchor)].max(1e-3)
                        } else {
                            1.0
                        }
                    } else if slot.row < self.p && slot.col < self.p {
                        0.2 * sample_cov[(slot.row, slot.col)]
                    } else {
                        0.0
                    }
                }
            };
        }
        theta
    }
}

pub(crate) struct RamEval {
    pub(crate) b_mat: Mat<f64>,
    pub(crate) c_mat: Mat<f64>,
    pub(crate) sigma: Mat<f64>,
}

pub(crate) fn eval_ram(layout: &RamLayout, theta: &[f64]) -> SoResult<RamEval> {
    let (a, s) = layout.assemble_a_s(theta);
    let m = layout.m;
    let i_minus_a = Mat::from_fn(
        m,
        m,
        |i, j| if i == j { 1.0 - a[(i, j)] } else { -a[(i, j)] },
    );
    let lu = LuSolver::factor(i_minus_a.as_ref())?;
    let b_mat = lu.inverse()?;
    let bs = mat_mul(b_mat.as_ref(), s.as_ref())?;
    let mut c_mat = mat_mul_t(bs.as_ref(), b_mat.as_ref())?;
    symmetrize(&mut c_mat)?;
    let mut sigma = Mat::from_fn(layout.p, layout.p, |i, j| c_mat[(i, j)]);
    symmetrize(&mut sigma)?;
    Ok(RamEval {
        b_mat,
        c_mat,
        sigma,
    })
}

/// Vectorize the lower triangle of a $p \times p$ symmetric matrix ($\operatorname{vech}$).
pub(crate) fn vech(m: MatRef<'_, f64>) -> Vec<f64> {
    let p = m.nrows();
    let mut out = Vec::with_capacity((p * (p + 1)) / 2);
    for j in 0..p {
        for i in j..p {
            out.push(m[(i, j)]);
        }
    }
    out
}

/// Lower-triangle `(row, col)` index pairs in exact `vech` order ($i \ge j$).
pub(crate) fn vech_pairs(p: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::with_capacity((p * (p + 1)) / 2);
    for j in 0..p {
        for i in j..p {
            pairs.push((i, j));
        }
    }
    pairs
}

pub(crate) struct SemObjective<'a> {
    layout: &'a RamLayout,
    sample_cov: MatRef<'a, f64>,
    sample_cov_inv: Option<Mat<f64>>,
    sample_log_det: f64,
    dwls_weights: Option<Vec<f64>>,
    estimator: SemEstimator,
}

impl SemObjective<'_> {
    fn discrepancy_and_gsigma(&self, sigma: MatRef<'_, f64>) -> SoResult<(f64, Mat<f64>)> {
        let p = self.layout.p;
        match self.estimator {
            SemEstimator::Ml => {
                let chol = CholeskySolver::factor(sigma)?;
                let log_det_sig = chol.log_det();
                let sig_inv = chol.inverse()?;
                // tr(S Sigma^{-1})
                let tr_term = so_linalg::frobenius_inner(self.sample_cov, sig_inv.as_ref())?;
                let f = (log_det_sig + tr_term - self.sample_log_det - (p as f64)).max(0.0);
                // G_Sigma = Sigma^{-1} (Sigma - S) Sigma^{-1} = Sigma^{-1} - Sigma^{-1} S Sigma^{-1}
                let diff = mat_sub(sigma, self.sample_cov)?;
                let tmp = mat_mul(sig_inv.as_ref(), diff.as_ref())?;
                let mut g_sig = mat_mul(tmp.as_ref(), sig_inv.as_ref())?;
                symmetrize(&mut g_sig)?;
                Ok((f, g_sig))
            }
            SemEstimator::Gls => {
                let s_inv = self.sample_cov_inv.as_ref().ok_or_else(|| {
                    SoError::SingularMatrix("GLS requires SPD sample covariance matrix".to_owned())
                })?;
                let diff = mat_sub(sigma, self.sample_cov)?;
                let s_inv_diff = mat_mul(s_inv.as_ref(), diff.as_ref())?;
                let f = 0.5
                    * so_linalg::frobenius_inner(
                        s_inv_diff.as_ref(),
                        s_inv_diff.as_ref().transpose(),
                    )?;
                let mut g_sig = mat_mul(s_inv_diff.as_ref(), s_inv.as_ref())?;
                symmetrize(&mut g_sig)?;
                Ok((f.max(0.0), g_sig))
            }
            SemEstimator::Uls => {
                let diff = mat_sub(sigma, self.sample_cov)?;
                let ss = so_linalg::frobenius_inner(diff.as_ref(), diff.as_ref())?;
                Ok((0.5 * ss, diff))
            }
            SemEstimator::Dwls => {
                let w = self
                    .dwls_weights
                    .as_ref()
                    .ok_or_else(|| SoError::InvalidInput("DWLS weights missing".to_owned()))?;
                let mut f = 0.0_f64;
                let mut g_sig = Mat::<f64>::zeros(p, p);
                let mut idx = 0usize;
                for j in 0..p {
                    for i in j..p {
                        let d = sigma[(i, j)] - self.sample_cov[(i, j)];
                        let wi = w[idx];
                        f += wi * d * d;
                        if i == j {
                            g_sig[(i, i)] = 2.0 * wi * d;
                        } else {
                            let g = wi * d;
                            g_sig[(i, j)] = g;
                            g_sig[(j, i)] = g;
                        }
                        idx += 1;
                    }
                }
                Ok((f, g_sig))
            }
            SemEstimator::Wlsmv => Err(SoError::InvalidInput(
                "WLSMV ordinal estimation must be run via SemModel::fit or SemModel::fit_ordinal on raw ordinal data".to_owned(),
            )),
        }
    }

    pub(crate) fn eval_grad_mats(
        &self,
        eval: &RamEval,
        g_sig: MatRef<'_, f64>,
    ) -> SoResult<(Mat<f64>, Mat<f64>)> {
        eval_ram_grad_mats(self.layout.m, self.layout.p, eval, g_sig)
    }
}

/// Compute RAM gradient matrices $(G_A, G_S)$ from symmetric $\partial F / \partial \Sigma$.
pub(crate) fn eval_ram_grad_mats(
    m: usize,
    p: usize,
    eval: &RamEval,
    g_sig: MatRef<'_, f64>,
) -> SoResult<(Mat<f64>, Mat<f64>)> {
    let mut g_c = Mat::<f64>::zeros(m, m);
    for j in 0..p {
        for i in 0..p {
            g_c[(i, j)] = g_sig[(i, j)];
        }
    }
    // G_S = B^T G_C B
    let bt_gc = mat_mul(eval.b_mat.as_ref().transpose(), g_c.as_ref())?;
    let mut g_s = mat_mul(bt_gc.as_ref(), eval.b_mat.as_ref())?;
    symmetrize(&mut g_s)?;
    // G_A = 2 * B^T G_C C
    let bt_gc_c = mat_mul(bt_gc.as_ref(), eval.c_mat.as_ref())?;
    let g_a = Mat::from_fn(m, m, |i, j| 2.0 * bt_gc_c[(i, j)]);
    Ok((g_a, g_s))
}

impl ScalarObjective for SemObjective<'_> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        let eval = eval_ram(self.layout, theta)?;
        let (f, _) = self.discrepancy_and_gsigma(eval.sigma.as_ref())?;
        Ok(f)
    }
}

impl DiffObjective for SemObjective<'_> {
    fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        if grad.len() != self.layout.n_free {
            return Err(SoError::DimensionMismatch {
                context: "SemObjective gradient".to_owned(),
                expected: self.layout.n_free,
                actual: grad.len(),
            });
        }
        let eval = eval_ram(self.layout, theta)?;
        let (f, g_sig) = self.discrepancy_and_gsigma(eval.sigma.as_ref())?;
        let (g_a, g_s) = self.eval_grad_mats(&eval, g_sig.as_ref())?;
        grad.fill(0.0);
        for slot in &self.layout.slots {
            let Some(idx) = slot.free_idx else {
                continue;
            };
            grad[idx] = match slot.kind {
                RamMatrixKind::A => g_a[(slot.row, slot.col)],
                RamMatrixKind::S => {
                    if slot.row == slot.col {
                        g_s[(slot.row, slot.row)]
                    } else {
                        2.0 * g_s[(slot.row, slot.col)]
                    }
                }
            };
        }
        Ok(f)
    }
}

/// Compute exact analytical derivative matrix $\frac{\partial \Sigma}{\partial \eta} \in \mathbb{R}^{p \times p}$
/// for a single RAM entry `(kind, row, col)`.
pub(crate) fn dsigma_entry(
    p: usize,
    b_mat: MatRef<'_, f64>,
    c_mat: MatRef<'_, f64>,
    kind: RamMatrixKind,
    row: usize,
    col: usize,
) -> Mat<f64> {
    match kind {
        RamMatrixKind::A => {
            // dC / dA_{row, col} = b_{:, row} c_{col, :} + (b_{:, row} c_{col, :})^T
            Mat::from_fn(p, p, |i, j| {
                b_mat[(i, row)] * c_mat[(col, j)] + b_mat[(j, row)] * c_mat[(col, i)]
            })
        }
        RamMatrixKind::S => {
            if row == col {
                Mat::from_fn(p, p, |i, j| b_mat[(i, row)] * b_mat[(j, row)])
            } else {
                Mat::from_fn(p, p, |i, j| {
                    b_mat[(i, row)] * b_mat[(j, col)] + b_mat[(i, col)] * b_mat[(j, row)]
                })
            }
        }
    }
}

/// Compute exact analytical Jacobian $\Delta = \frac{\partial \operatorname{vech}(\Sigma)}{\partial \theta} \in \mathbb{R}^{p^* \times t}$.
fn compute_jacobian(layout: &RamLayout, eval: &RamEval) -> Mat<f64> {
    let p = layout.p;
    let p_star = (p * (p + 1)) / 2;
    let mut delta = Mat::<f64>::zeros(p_star, layout.n_free);
    for slot in &layout.slots {
        let Some(k) = slot.free_idx else {
            continue;
        };
        let dm = dsigma_entry(
            p,
            eval.b_mat.as_ref(),
            eval.c_mat.as_ref(),
            slot.kind,
            slot.row,
            slot.col,
        );
        let col_vec = vech(dm.as_ref());
        for (r, &v) in col_vec.iter().enumerate() {
            delta[(r, k)] = v;
        }
    }
    delta
}

/// Normal-theory ML weight matrix $V = \frac{1}{2} D_p^\top (\Sigma^{-1} \otimes \Sigma^{-1}) D_p \in \mathbb{R}^{p^* \times p^*}$.
fn ml_weight_matrix(sig_inv: MatRef<'_, f64>) -> Mat<f64> {
    let p = sig_inv.nrows();
    let pairs = vech_pairs(p);
    let p_star = pairs.len();
    let mut v = Mat::<f64>::zeros(p_star, p_star);
    for (a, &(i, j)) in pairs.iter().enumerate() {
        let w_a = if i == j { 0.5 } else { 1.0 };
        for (b, &(k, l)) in pairs.iter().enumerate().skip(a) {
            let w_b = if k == l { 0.5 } else { 1.0 };
            let exact =
                w_a * w_b * (sig_inv[(i, k)] * sig_inv[(j, l)] + sig_inv[(i, l)] * sig_inv[(j, k)]);
            v[(a, b)] = exact;
            v[(b, a)] = exact;
        }
    }
    v
}

/// Compute empirical fourth-moment asymptotic covariance matrix $\Gamma \in \mathbb{R}^{p^* \times p^*}$
/// of $\sqrt{N}\operatorname{vech}(S)$ from raw aligned data matrix $X \in \mathbb{R}^{N \times p}$.
fn empirical_gamma_matrix(data: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let n = data.nrows();
    let p = data.ncols();
    let pairs = vech_pairs(p);
    let p_star = pairs.len();
    let (means, _) = column_means_and_stds(data, 1);

    let mut z_mat = Mat::<f64>::zeros(n, p_star);
    let mut z_mean = vec![0.0_f64; p_star];
    let nf = n as f64;

    for i in 0..n {
        for (u, &(r, c)) in pairs.iter().enumerate() {
            let prod = (data[(i, r)] - means[r]) * (data[(i, c)] - means[c]);
            z_mat[(i, u)] = prod;
            z_mean[u] += prod / nf;
        }
    }

    let z_centered = Mat::from_fn(n, p_star, |i, u| z_mat[(i, u)] - z_mean[u]);
    let mut gamma = so_linalg::gram_xtx(z_centered.as_ref())?;
    let inv_denom = 1.0 / ((n.saturating_sub(1).max(1)) as f64);
    mat_scal_in_place(inv_denom, gamma.as_mut())?;
    symmetrize(&mut gamma)?;
    Ok(gamma)
}

/// Exact 90% RMSEA confidence interval by inverting `nchisq_cdf(chi2, df, lambda) = q`.
pub(crate) fn rmsea_ci_90(chi2: f64, df: usize, n_obs: usize) -> (f64, f64) {
    if df == 0 || n_obs <= 1 {
        return (0.0, 0.0);
    }
    let df_f = df as f64;
    let denom = df_f * ((n_obs - 1) as f64);

    let invert_ncp = |target_cdf: f64| -> f64 {
        let f0 = nchisq_cdf(chi2, df_f, 0.0);
        if !f0.is_finite() || f0 <= target_cdf {
            return 0.0;
        }
        let mut hi = (chi2 - df_f).max(1.0) + 10.0;
        for _ in 0..60 {
            let fh = nchisq_cdf(chi2, df_f, hi);
            if fh < target_cdf {
                break;
            }
            hi *= 2.0;
        }
        if nchisq_cdf(chi2, df_f, hi) >= target_cdf {
            return hi;
        }
        brent_root(
            |lam| nchisq_cdf(chi2, df_f, lam) - target_cdf,
            0.0,
            hi,
            1e-10,
            200,
        )
        .unwrap_or(0.0)
        .max(0.0)
    };

    let lam_lo = invert_ncp(0.95);
    let lam_hi = invert_ncp(0.05);
    ((lam_lo / denom).sqrt(), (lam_hi / denom).sqrt())
}

/// Compute 1-df Lagrange Multiplier Modification Indices for omitted fixed-zero RAM entries.
#[allow(
    clippy::too_many_arguments,
    reason = "internal SEM score-test helper bundling RAM matrices and variable scales"
)]
fn compute_modification_indices(
    layout: &RamLayout,
    eval: &RamEval,
    g_a: MatRef<'_, f64>,
    g_s: MatRef<'_, f64>,
    v_mat: MatRef<'_, f64>,
    delta: MatRef<'_, f64>,
    var_scales: &[f64],
    n_obs: usize,
) -> SoResult<Vec<ModificationIndex>> {
    let p = layout.p;
    let m = layout.m;

    // Information matrix I_{theta, theta} = Delta^T V Delta
    let v_delta = mat_mul(v_mat, delta)?;
    let info_tt = mat_mul(delta.transpose(), v_delta.as_ref())?;
    let Ok(info_tt_inv) = invert_symmetric_spd(info_tt.as_ref(), "SEM modification indices") else {
        return Ok(Vec::new());
    };

    let mut existing_a: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut existing_s: BTreeSet<(usize, usize)> = BTreeSet::new();
    for slot in &layout.slots {
        match slot.kind {
            RamMatrixKind::A => {
                existing_a.insert((slot.row, slot.col));
            }
            RamMatrixKind::S => {
                existing_s.insert((slot.row, slot.col));
            }
        }
    }

    let mut candidates: Vec<(
        String,
        SemOperator,
        String,
        RamMatrixKind,
        usize,
        usize,
        f64,
    )> = Vec::new();

    // 1. Omitted cross-loadings (latent -> observed)
    for lat in p..m {
        for ind in 0..p {
            if !existing_a.contains(&(ind, lat)) {
                candidates.push((
                    layout.var_names[lat].clone(),
                    SemOperator::Measure,
                    layout.var_names[ind].clone(),
                    RamMatrixKind::A,
                    ind,
                    lat,
                    g_a[(ind, lat)],
                ));
            }
        }
    }

    // 2. Omitted residual covariances between observed variables
    for j in 0..p {
        for i in (j + 1)..p {
            if !existing_s.contains(&(i, j)) {
                candidates.push((
                    layout.var_names[j].clone(),
                    SemOperator::Covariance,
                    layout.var_names[i].clone(),
                    RamMatrixKind::S,
                    i,
                    j,
                    2.0 * g_s[(i, j)],
                ));
            }
        }
    }

    // 3. Omitted structural paths between distinct latents
    for dst in p..m {
        for src in p..m {
            if dst != src && !existing_a.contains(&(dst, src)) {
                candidates.push((
                    layout.var_names[dst].clone(),
                    SemOperator::Regress,
                    layout.var_names[src].clone(),
                    RamMatrixKind::A,
                    dst,
                    src,
                    g_a[(dst, src)],
                ));
            }
        }
    }

    let n_scale = (n_obs.saturating_sub(1).max(1)) as f64;
    let mut out = Vec::new();

    for (lhs, op, rhs, kind, row, col, g_eta) in candidates {
        let dm = dsigma_entry(p, eval.b_mat.as_ref(), eval.c_mat.as_ref(), kind, row, col);
        let d_eta = vech(dm.as_ref());

        // v_d_eta = V * d_eta, i_ee = d_eta^T V d_eta, i_te = Delta^T V d_eta
        let v_d_eta = mat_vec_mul(v_mat, &d_eta)?;
        let i_ee = dot(&d_eta, &v_d_eta)?;
        let i_te = mat_vec_mul(delta.transpose(), &v_d_eta)?;

        // Schur complement i_cond = i_ee - i_te^T I_{tt}^{-1} i_te
        let quad = match quad_form(&i_te, info_tt_inv.as_ref()) {
            Ok(q) => q,
            Err(SoError::NumericalInstability(_))
                if inf_norm(&i_te) <= 1e80 && mat_max_abs(info_tt_inv.as_ref())? <= 1e80 =>
            {
                0.0
            }
            Err(e) => return Err(e),
        };
        let i_cond = i_ee - quad;
        if i_cond > 1e-8 && i_cond.is_finite() {
            let mi = (n_scale * g_eta * g_eta) / (4.0 * i_cond);
            let epc_scale = match kind {
                RamMatrixKind::A => var_scales[row] / var_scales[col],
                RamMatrixKind::S => var_scales[row] * var_scales[col],
            };
            let epc = (-g_eta / (2.0 * i_cond)) * epc_scale;
            if mi.is_finite() && epc.is_finite() {
                out.push(ModificationIndex {
                    lhs,
                    op,
                    rhs,
                    mi: mi.max(0.0),
                    epc,
                });
            }
        }
    }

    out.sort_by(|a, b| b.mi.total_cmp(&a.mi));
    Ok(out)
}

/// Align input column names to `spec.observed_vars`, returning source column indices.
pub(crate) fn align_columns(spec: &SemModelSpec, col_names: &[&str]) -> SoResult<Vec<usize>> {
    let mut name_map: HashMap<&str, usize> = HashMap::with_capacity(col_names.len());
    for (idx, &name) in col_names.iter().enumerate() {
        if name_map.insert(name, idx).is_some() {
            return Err(SoError::InvalidInput(format!(
                "duplicate column name `{name}` supplied to SemModel"
            )));
        }
    }
    let mut order = Vec::with_capacity(spec.observed_vars.len());
    for obs in &spec.observed_vars {
        let Some(&idx) = name_map.get(obs.as_str()) else {
            return Err(SoError::InvalidInput(format!(
                "observed SEM variable `{obs}` not found in supplied column names"
            )));
        };
        order.push(idx);
    }
    Ok(order)
}

/// Structural Equation Modeling entry point supporting raw data (`fit`) and covariance
/// matrices (`fit_cov`).
#[derive(Debug, Clone, Copy)]
pub struct SemModel;

impl SemModel {
    /// Fit a Structural Equation Model directly from an $N \times K$ raw observation matrix `data`.
    ///
    /// Computes the aligned unbiased sample covariance matrix $S$ and empirical fourth-moment
    /// matrix $\Gamma$, enabling exact Satorra–Bentler (1994) scaled $\chi^2$ and robust
    /// sandwich standard errors as well as empirical DWLS weights.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::InvalidInput`], [`SoError::FormulaError`], [`SoError::SingularMatrix`],
    /// or [`SoError::NonFiniteInput`].
    pub fn fit(
        spec: &SemModelSpec,
        data: MatRef<'_, f64>,
        col_names: &[&str],
        config: &SemConfig,
    ) -> SoResult<SemFit> {
        if config.estimator == SemEstimator::Wlsmv {
            return crate::sem_ext::fit_wlsmv(spec, data, col_names, config).map(|w| w.sem_fit);
        }
        if config.missing == SemMissing::Fiml {
            return crate::sem_ext::fit_fiml(spec, data, col_names, config).map(|f| f.sem_fit);
        }
        validate_data_mat("SemModel::fit", data, 3, 1)?;
        if data.ncols() != col_names.len() {
            return Err(SoError::DimensionMismatch {
                context: "SemModel::fit col_names".to_owned(),
                expected: data.ncols(),
                actual: col_names.len(),
            });
        }
        let col_order = align_columns(spec, col_names)?;
        let n = data.nrows();
        let p = col_order.len();
        let aligned_data = Mat::from_fn(n, p, |i, j| data[(i, col_order[j])]);
        let sample_cov = cov_matrix(aligned_data.as_ref(), 1)?;
        Self::fit_internal(
            spec,
            sample_cov.as_ref(),
            n,
            Some(aligned_data.as_ref()),
            config,
        )
    }

    /// Fit an ordinal Structural Equation Model via polychoric/tetrachoric correlations and
    /// `WLSMV` (Delta parameterization + Asparouhov–Muthén 2010 scaled-shifted $\chi^2$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on non-ordinal data, non-identified models, or optimization failure.
    pub fn fit_ordinal(
        spec: &SemModelSpec,
        data: MatRef<'_, f64>,
        col_names: &[&str],
        config: &SemConfig,
    ) -> SoResult<crate::sem_ext::WlsmvSemFit> {
        crate::sem_ext::fit_wlsmv(spec, data, col_names, config)
    }

    /// Fit a Structural Equation Model with missing data (`NaN`) via Full Information Maximum
    /// Likelihood (missingness-pattern RAM engine + SQUAREM saturated $H_1$ baseline).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on all-`NaN` rows, infinite inputs, or non-identified models.
    pub fn fit_fiml(
        spec: &SemModelSpec,
        data: MatRef<'_, f64>,
        col_names: &[&str],
        config: &SemConfig,
    ) -> SoResult<crate::sem_ext::FimlSemFit> {
        crate::sem_ext::fit_fiml(spec, data, col_names, config)
    }

    /// Fit a Structural Equation Model from a precomputed $K \times K$ sample covariance matrix
    /// and sample size `n_obs`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `config.se_kind == SemSeKind::Robust` (which requires
    /// raw observations), or propagates matrix validation / estimation errors.
    pub fn fit_cov(
        spec: &SemModelSpec,
        sample_cov: MatRef<'_, f64>,
        n_obs: usize,
        col_names: &[&str],
        config: &SemConfig,
    ) -> SoResult<SemFit> {
        validate_square_symmetric("SemModel::fit_cov", sample_cov)?;
        if sample_cov.nrows() != col_names.len() {
            return Err(SoError::DimensionMismatch {
                context: "SemModel::fit_cov col_names".to_owned(),
                expected: sample_cov.nrows(),
                actual: col_names.len(),
            });
        }
        if n_obs < 3 {
            return Err(SoError::InsufficientObservations {
                context: "SemModel::fit_cov".to_owned(),
                required: 3,
                actual: n_obs,
            });
        }
        if config.se_kind == SemSeKind::Robust {
            return Err(SoError::InvalidInput(
                "Satorra-Bentler robust SEs require raw observation data via SemModel::fit"
                    .to_owned(),
            ));
        }
        let col_order = align_columns(spec, col_names)?;
        let p = col_order.len();
        let mut aligned_cov = Mat::from_fn(p, p, |i, j| sample_cov[(col_order[i], col_order[j])]);
        symmetrize(&mut aligned_cov)?;
        Self::fit_internal(spec, aligned_cov.as_ref(), n_obs, None, config)
    }

    /// Evaluate the exact SEM discrepancy $F(\theta)$ and analytical gradient $\nabla F(\theta)$
    /// at an arbitrary free parameter vector `theta`.
    ///
    /// # Errors
    ///
    /// Returns validation or singularity errors if `theta` has wrong length or induces a
    /// non-invertible $I - A$ or non-PD $\Sigma(\theta)$ under ML.
    pub fn discrepancy_and_grad(
        spec: &SemModelSpec,
        sample_cov: MatRef<'_, f64>,
        col_names: &[&str],
        config: &SemConfig,
        theta: &[f64],
    ) -> SoResult<(f64, Vec<f64>)> {
        validate_square_symmetric("SemModel::discrepancy_and_grad", sample_cov)?;
        let col_order = align_columns(spec, col_names)?;
        let p = col_order.len();
        let mut aligned_cov = Mat::from_fn(p, p, |i, j| sample_cov[(col_order[i], col_order[j])]);
        symmetrize(&mut aligned_cov)?;
        let layout = RamLayout::build(spec, config)?;
        if theta.len() != layout.n_free {
            return Err(SoError::DimensionMismatch {
                context: "SemModel::discrepancy_and_grad theta".to_owned(),
                expected: layout.n_free,
                actual: theta.len(),
            });
        }
        let obj = build_sem_objective(&layout, aligned_cov.as_ref(), None, config.estimator)?;
        let mut grad = vec![0.0_f64; layout.n_free];
        let val = obj.value_and_grad(theta, &mut grad)?;
        Ok((val, grad))
    }

    fn fit_internal(
        spec: &SemModelSpec,
        sample_cov: MatRef<'_, f64>,
        n_obs: usize,
        raw_data: Option<MatRef<'_, f64>>,
        config: &SemConfig,
    ) -> SoResult<SemFit> {
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SemConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("SemConfig::tol", config.tol)?;
        if let Some(d) = raw_data {
            validate_finite_mat("SemModel raw_data", d)?;
        }

        let layout = RamLayout::build(spec, config)?;
        let p = layout.p;
        let p_star = (p * (p + 1)) / 2;
        if layout.n_free > p_star {
            return Err(SoError::SingularMatrix(format!(
                "SEM model is not identified: {} free parameters exceed {} unique sample moments",
                layout.n_free, p_star
            )));
        }

        // Power-of-two covariance equilibration with 0-ULP mantissa preservation:
        // - Scale-invariant estimators (`Ml`, `Gls`, `Dwls`) use per-indicator scales
        //   `var_scales[i] = 2^{k_i}` so every diagonal entry of `sample_cov_eq` lies in [0.25, 4.0]
        //   even under heterogeneous indicator units (e.g. `[1e8, 1, 1e-4, 1]`).
        // - `Uls` uses a single uniform power-of-two scale `d_obs` (matching un-equilibrated ULS).
        let mut sum_diag = 0.0_f64;
        for i in 0..p {
            let v = sample_cov[(i, i)];
            if !v.is_finite() || v <= 0.0 {
                return Err(SoError::SingularMatrix(
                    "SemModel::fit: sample covariance diagonal must be strictly positive"
                        .to_owned(),
                ));
            }
            sum_diag += v;
        }
        let mean_diag = sum_diag / (p as f64);
        let d_obs = exact_pow2_scale(mean_diag.sqrt());
        let cov_scale = d_obs * d_obs;

        let mut fixed_nonzero_latent_var = vec![false; layout.m];
        for slot in &layout.slots {
            if slot.kind == RamMatrixKind::S
                && slot.row == slot.col
                && slot.row >= p
                && slot.fixed_value.is_some_and(|v| v != 0.0)
            {
                fixed_nonzero_latent_var[slot.row] = true;
            }
        }

        let mut var_scales = vec![1.0_f64; layout.m];
        if config.estimator == SemEstimator::Uls {
            for slot in var_scales.iter_mut().take(p) {
                *slot = d_obs;
            }
            for l in p..layout.m {
                var_scales[l] = if fixed_nonzero_latent_var[l] {
                    1.0
                } else {
                    d_obs
                };
            }
        } else {
            let mut sum_ln = 0.0_f64;
            for (i, slot) in var_scales.iter_mut().enumerate().take(p) {
                let s_i = exact_pow2_scale(sample_cov[(i, i)].sqrt());
                *slot = s_i;
                sum_ln += s_i.ln();
            }
            let geom_d = exact_pow2_scale((sum_ln / (p as f64)).exp());
            for l in p..layout.m {
                var_scales[l] = if fixed_nonzero_latent_var[l] {
                    1.0
                } else if let Some(&obs_idx) = layout.latent_anchor.get(&l) {
                    var_scales[obs_idx]
                } else {
                    geom_d
                };
            }
        }

        let mut layout_eq = RamLayout {
            p: layout.p,
            q: layout.q,
            m: layout.m,
            var_names: layout.var_names.clone(),
            slots: layout.slots.clone(),
            n_free: layout.n_free,
            is_variance_param: layout.is_variance_param.clone(),
            latent_anchor: layout.latent_anchor.clone(),
        };
        let mut free_scales = vec![1.0_f64; layout.n_free];
        for slot in &mut layout_eq.slots {
            let sc = match slot.kind {
                RamMatrixKind::A => var_scales[slot.row] / var_scales[slot.col],
                RamMatrixKind::S => var_scales[slot.row] * var_scales[slot.col],
            };
            if let Some(fv) = slot.fixed_value {
                slot.fixed_value = Some(fv / sc);
            }
            if let Some(idx) = slot.free_idx {
                free_scales[idx] = sc;
            }
        }

        let sample_cov_eq = Mat::from_fn(p, p, |i, j| {
            sample_cov[(i, j)] / (var_scales[i] * var_scales[j])
        });
        let raw_data_eq =
            raw_data.map(|d| Mat::from_fn(d.nrows(), d.ncols(), |r, j| d[(r, j)] / var_scales[j]));
        let gamma_opt = raw_data_eq
            .as_ref()
            .map(|d| empirical_gamma_matrix(d.as_ref()))
            .transpose()?;
        let obj = build_sem_objective(
            &layout_eq,
            sample_cov_eq.as_ref(),
            gamma_opt.as_ref().map(Mat::as_ref),
            config.estimator,
        )?;

        let x0 = layout_eq.initial_theta(sample_cov_eq.as_ref(), config.std_lv);
        let min_var_eq = (0..p)
            .map(|i| sample_cov_eq[(i, i)])
            .fold(f64::INFINITY, f64::min)
            .clamp(1e-12, 1.0);
        let var_lb = (1e-8 * min_var_eq).max(1e-15);
        let bound_pairs: Vec<(Option<f64>, Option<f64>)> = layout_eq
            .is_variance_param
            .iter()
            .map(|&is_var| {
                if is_var {
                    (Some(var_lb), None)
                } else {
                    (None, None)
                }
            })
            .collect();
        let bounds = Bounds::new(bound_pairs)?;
        let lbfgs_cfg = LbfgsConfig {
            optim: OptimConfig {
                max_iter: config.max_iter,
                grad_tol: config.tol,
                f_tol: 1e-14,
                x_tol: 1e-13,
            },
            memory: 15,
            ..LbfgsConfig::default()
        };

        let opt = minimize_lbfgs_b(&obj, &x0, &bounds, &lbfgs_cfg)?;
        if !opt.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "SemModel L-BFGS-B".to_owned(),
                iterations: opt.iterations,
                detail: format!(
                    "failed to converge within {} iterations (grad_norm = {:.3e})",
                    config.max_iter, opt.grad_norm
                ),
            });
        }
        let theta_eq = opt.x;
        let eval_eq = eval_ram(&layout_eq, &theta_eq)?;
        let (ram_a_eq, ram_s_eq) = layout_eq.assemble_a_s(&theta_eq);
        let (discrepancy_eq, g_sig) = obj.discrepancy_and_gsigma(eval_eq.sigma.as_ref())?;
        let (g_a, g_s) = obj.eval_grad_mats(&eval_eq, g_sig.as_ref())?;
        let delta = compute_jacobian(&layout_eq, &eval_eq);

        // Verify exact local identification: Jacobian Delta must have full column rank n_free.
        let delta_rank = equilibrated_col_rank(delta.as_ref())?;
        if delta_rank < layout_eq.n_free {
            return Err(SoError::SingularMatrix(format!(
                "SEM model is not locally identified: Jacobian rank ({delta_rank}) < {} free parameters",
                layout_eq.n_free
            )));
        }

        // Normal-theory weight matrix V (evaluated at Sigma_hat_eq for ML/ULS/DWLS or S_eq for GLS)
        let v_mat = match config.estimator {
            SemEstimator::Gls => {
                let s_inv = obj.sample_cov_inv.as_ref().ok_or_else(|| {
                    SoError::SingularMatrix("GLS inverse covariance missing".to_owned())
                })?;
                ml_weight_matrix(s_inv.as_ref())
            }
            SemEstimator::Ml => {
                let chol_sig = CholeskySolver::factor(eval_eq.sigma.as_ref())?;
                ml_weight_matrix(chol_sig.inverse()?.as_ref())
            }
            SemEstimator::Uls => {
                let pairs = vech_pairs(p);
                let mut m_u = Mat::<f64>::zeros(p_star, p_star);
                for (idx, &(i, j)) in pairs.iter().enumerate() {
                    m_u[(idx, idx)] = if i == j { 0.5 } else { 1.0 };
                }
                m_u
            }
            SemEstimator::Dwls => {
                let w = obj
                    .dwls_weights
                    .as_ref()
                    .ok_or_else(|| SoError::InvalidInput("DWLS weights missing".to_owned()))?;
                let mut m_w = Mat::<f64>::zeros(p_star, p_star);
                for (i, &wi) in w.iter().enumerate() {
                    m_w[(i, i)] = wi;
                }
                m_w
            }
            SemEstimator::Wlsmv => {
                return Err(SoError::InvalidInput(
                    "WLSMV requires raw ordinal data via SemModel::fit or SemModel::fit_ordinal"
                        .to_owned(),
                ));
            }
        };

        let df = p_star - layout_eq.n_free;
        let n_m1 = (n_obs - 1) as f64;
        let discrepancy_for_chi2 = if config.estimator == SemEstimator::Uls {
            (discrepancy_eq * cov_scale) * cov_scale
        } else {
            discrepancy_eq
        };
        let chi2 = (n_m1 * discrepancy_for_chi2).max(0.0);
        let p_value = if df > 0 {
            ChiSquared::new(df as f64)?.sf(chi2)
        } else {
            1.0
        };

        // Expected information: I_exp = (N - 1) * (Delta^T V Delta) (strict SPD check)
        let v_delta = mat_mul(v_mat.as_ref(), delta.as_ref())?;
        let mut bread_info = mat_mul(delta.as_ref().transpose(), v_delta.as_ref())?;
        symmetrize(&mut bread_info)?;
        let bread_inv =
            invert_symmetric_spd(bread_info.as_ref(), "SEM model is not locally identified")?;

        // Satorra-Bentler (1994) robust scaling & sandwich covariance when raw data is provided
        let (sb_scaling_factor, sb_chi2, sb_p_value, sb_vcov_eq) = if let Some(ref gamma) =
            gamma_opt
        {
            // Sandwich Vcov = (1 / (N - 1)) * (Delta^T V Delta)^{-1} (Delta^T V Gamma V Delta) (Delta^T V Delta)^{-1}
            let gamma_v_delta = mat_mul(gamma.as_ref(), v_delta.as_ref())?;
            let meat = mat_mul(v_delta.as_ref().transpose(), gamma_v_delta.as_ref())?;
            let tmp = mat_mul(bread_inv.as_ref(), meat.as_ref())?;
            let mut sand = mat_mul(tmp.as_ref(), bread_inv.as_ref())?;
            for j in 0..layout_eq.n_free {
                for i in 0..layout_eq.n_free {
                    sand[(i, j)] /= n_m1;
                }
            }
            symmetrize(&mut sand)?;

            if df > 0 {
                // U = V - V Delta (Delta^T V Delta)^{-1} Delta^T V
                let vd_binv = mat_mul(v_delta.as_ref(), bread_inv.as_ref())?;
                let proj = mat_mul_t(vd_binv.as_ref(), v_delta.as_ref())?;
                let u_mat = mat_sub(v_mat.as_ref(), proj.as_ref())?;
                // tr(U Gamma)
                let tr_ug = so_linalg::frobenius_inner(u_mat.as_ref(), gamma.as_ref().transpose())?;
                let chi2_eq = (n_m1 * discrepancy_eq).max(0.0);
                let c_sb_eq = (tr_ug / (df as f64)).max(1e-8);
                let t_sb = chi2_eq / c_sb_eq;
                let c_sb = if config.estimator == SemEstimator::Uls {
                    (c_sb_eq * cov_scale) * cov_scale
                } else {
                    c_sb_eq
                };
                let p_sb = ChiSquared::new(df as f64)?.sf(t_sb);
                (Some(c_sb), Some(t_sb), Some(p_sb), Some(sand))
            } else {
                (None, None, None, Some(sand))
            }
        } else {
            (None, None, None, None)
        };

        // Select parameter covariance in equilibrated coordinates according to config.se_kind
        let mut param_vcov_eq = match config.se_kind {
            SemSeKind::Expected => {
                let mut cov = bread_inv.clone();
                for j in 0..layout_eq.n_free {
                    for i in 0..layout_eq.n_free {
                        cov[(i, j)] /= n_m1;
                    }
                }
                symmetrize(&mut cov)?;
                cov
            }
            SemSeKind::Observed => {
                // Central finite difference of exact analytical gradient in O(1) equilibrated space
                let t = layout_eq.n_free;
                let mut hess = Mat::<f64>::zeros(t, t);
                let mut work = theta_eq.clone();
                let mut g_plus = vec![0.0_f64; t];
                let mut g_minus = vec![0.0_f64; t];
                let scale_h = 1e-6_f64;
                for j in 0..t {
                    let h = scale_h * theta_eq[j].abs().max(1.0);
                    work[j] = theta_eq[j] + h;
                    let ok_p = obj.value_and_grad(&work, &mut g_plus).is_ok();
                    work[j] = theta_eq[j] - h;
                    let ok_m = obj.value_and_grad(&work, &mut g_minus).is_ok();
                    work[j] = theta_eq[j];
                    if ok_p && ok_m {
                        for i in 0..t {
                            hess[(i, j)] = (g_plus[i] - g_minus[i]) / (2.0 * h);
                        }
                    } else {
                        return Err(SoError::NumericalInstability(format!(
                            "SemModel::fit: observed Hessian finite difference failed at parameter {j}"
                        )));
                    }
                }
                symmetrize(&mut hess)?;
                // I_obs = (N - 1) / 2 * H_F
                mat_scal_in_place(0.5 * n_m1, hess.as_mut())?;
                symmetrize(&mut hess)?;
                invert_symmetric_spd(
                    hess.as_ref(),
                    "SEM model is not locally identified (observed Hessian)",
                )?
            }
            SemSeKind::Robust => sb_vcov_eq.ok_or_else(|| {
                SoError::InvalidInput(
                    "Satorra-Bentler robust SEs require raw observation data".to_owned(),
                )
            })?,
        };
        if config.estimator == SemEstimator::Uls
            && matches!(config.se_kind, SemSeKind::Expected | SemSeKind::Observed)
        {
            let inv_cov = 1.0 / cov_scale;
            mat_scal_in_place(inv_cov, param_vcov_eq.as_mut())?;
            mat_scal_in_place(inv_cov, param_vcov_eq.as_mut())?;
        }

        // Baseline (independence) model Sigma_0_eq = diag(S_eq)
        let baseline_df = (p * (p - 1)) / 2;
        let sigma_base = Mat::from_fn(
            p,
            p,
            |i, j| if i == j { sample_cov_eq[(i, i)] } else { 0.0 },
        );
        let (f_base_eq, _) = obj.discrepancy_and_gsigma(sigma_base.as_ref())?;
        let f_base = if config.estimator == SemEstimator::Uls {
            (f_base_eq * cov_scale) * cov_scale
        } else {
            f_base_eq
        };
        let baseline_chi2 = (n_m1 * f_base).max(0.0);

        // Global fit indices (CFI, TLI, RMSEA + 90% CI, SRMR, log-lik, AIC, BIC)
        let num_cfi = (chi2 - (df as f64)).max(0.0);
        let den_cfi = (baseline_chi2 - (baseline_df as f64)).max(num_cfi);
        let cfi = if den_cfi > 0.0 {
            (1.0 - num_cfi / den_cfi).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let tli = if df == 0 || baseline_df == 0 {
            1.0
        } else {
            let r0 = baseline_chi2 / (baseline_df as f64);
            let rm = chi2 / (df as f64);
            if (r0 - 1.0).abs() > 1e-12 {
                (r0 - rm) / (r0 - 1.0)
            } else {
                1.0
            }
        };
        let rmsea = if df > 0 {
            (num_cfi / ((df as f64) * n_m1)).sqrt()
        } else {
            0.0
        };
        let (rmsea_ci_lower, rmsea_ci_upper) = rmsea_ci_90(chi2, df, n_obs);

        // SRMR (Bentler) evaluated in O(1) equilibrated units (scale-invariant)
        let obs_sd_eq: Vec<f64> = (0..p)
            .map(|i| sample_cov_eq[(i, i)].max(1e-30).sqrt())
            .collect();
        let mut srmr_ss = 0.0_f64;
        for j in 0..p {
            for i in j..p {
                let e =
                    (sample_cov_eq[(i, j)] - eval_eq.sigma[(i, j)]) / (obs_sd_eq[i] * obs_sd_eq[j]);
                srmr_ss += e * e;
            }
        }
        let srmr = (srmr_ss / (p_star as f64)).sqrt();

        // Gaussian log-likelihood & information criteria (with exact -N * sum_i ln(var_scales[i]) shift)
        let log_likelihood = if let Ok(chol_sig) = CholeskySolver::factor(eval_eq.sigma.as_ref()) {
            let sig_inv = chol_sig.inverse()?;
            let tr_term = so_linalg::frobenius_inner(sample_cov_eq.as_ref(), sig_inv.as_ref())?;
            let nf = n_obs as f64;
            let ll_eq = -0.5
                * nf
                * ((p as f64) * (2.0 * PI).ln() + chol_sig.log_det() + (n_m1 / nf) * tr_term);
            let sum_ln_scales: f64 = (0..p).map(|i| var_scales[i].ln()).sum();
            ll_eq - nf * sum_ln_scales
        } else {
            f64::NAN
        };
        let (aic, bic) = aic_bic(log_likelihood, layout.n_free, n_obs);

        // Unscale theta, parameter covariance, implied covariance, and RAM matrices back to original units
        let theta_hat: Vec<f64> = theta_eq
            .iter()
            .zip(free_scales.iter())
            .map(|(&th, &sc)| th * sc)
            .collect();
        let mut param_vcov = Mat::from_fn(layout.n_free, layout.n_free, |i, j| {
            param_vcov_eq[(i, j)] * free_scales[i] * free_scales[j]
        });
        symmetrize(&mut param_vcov)?;

        let mut implied_cov = Mat::from_fn(p, p, |i, j| {
            eval_eq.sigma[(i, j)] * var_scales[i] * var_scales[j]
        });
        symmetrize(&mut implied_cov)?;
        let ram_a = Mat::from_fn(layout.m, layout.m, |r, c| {
            ram_a_eq[(r, c)] * (var_scales[r] / var_scales[c])
        });
        let mut ram_s = Mat::from_fn(layout.m, layout.m, |r, c| {
            ram_s_eq[(r, c)] * (var_scales[r] * var_scales[c])
        });
        symmetrize(&mut ram_s)?;

        // Build parameter estimate table with scale-invariant standardized std_all
        let model_sd_eq: Vec<f64> = (0..layout.m)
            .map(|i| eval_eq.c_mat[(i, i)].max(1e-30).sqrt())
            .collect();
        let mut params = Vec::with_capacity(layout.slots.len());
        for (slot, slot_eq) in layout.slots.iter().zip(layout_eq.slots.iter()) {
            let (estimate, est_eq, free, std_error, z_value, p_val) = match slot.free_idx {
                Some(idx) => {
                    let est = theta_hat[idx];
                    let est_q = theta_eq[idx];
                    let se_q = param_vcov_eq[(idx, idx)].max(0.0).sqrt();
                    let se = se_q * free_scales[idx];
                    let z = if se_q > 0.0 { est_q / se_q } else { 0.0 };
                    let pv = if se_q > 0.0 {
                        2.0 * norm_sf(z.abs())
                    } else {
                        1.0
                    };
                    (est, est_q, true, se, z, pv)
                }
                None => (
                    slot.fixed_value.unwrap_or(0.0),
                    slot_eq.fixed_value.unwrap_or(0.0),
                    false,
                    0.0,
                    0.0,
                    1.0,
                ),
            };
            let std_all = match slot.kind {
                RamMatrixKind::A => est_eq * model_sd_eq[slot.col] / model_sd_eq[slot.row],
                RamMatrixKind::S => est_eq / (model_sd_eq[slot.row] * model_sd_eq[slot.col]),
            };
            params.push(SemParamEstimate {
                lhs: slot.lhs.clone(),
                op: slot.op,
                rhs: slot.rhs.clone(),
                free,
                param_index: slot.free_idx,
                estimate,
                std_error,
                z_value,
                p_value: p_val,
                std_all,
            });
        }

        // Modification indices (exact 1-df ML score test in equilibrated units, unscaling EPC)
        let modification_indices =
            if let Ok(chol_sig) = CholeskySolver::factor(eval_eq.sigma.as_ref()) {
                let v_ml = ml_weight_matrix(chol_sig.inverse()?.as_ref());
                let (mi_ga, mi_gs) = if config.estimator == SemEstimator::Ml {
                    (g_a, g_s)
                } else {
                    let sig_inv = chol_sig.inverse()?;
                    let diff = mat_sub(eval_eq.sigma.as_ref(), sample_cov_eq.as_ref())?;
                    let tmp = mat_mul(sig_inv.as_ref(), diff.as_ref())?;
                    let mut g_sig_ml = mat_mul(tmp.as_ref(), sig_inv.as_ref())?;
                    symmetrize(&mut g_sig_ml)?;
                    obj.eval_grad_mats(&eval_eq, g_sig_ml.as_ref())?
                };
                compute_modification_indices(
                    &layout_eq,
                    &eval_eq,
                    mi_ga.as_ref(),
                    mi_gs.as_ref(),
                    v_ml.as_ref(),
                    delta.as_ref(),
                    &var_scales,
                    n_obs,
                )?
            } else {
                Vec::new()
            };

        Ok(SemFit {
            n_obs,
            n_observed: p,
            n_latent: layout.q,
            n_free_params: layout.n_free,
            estimator: config.estimator,
            se_kind: config.se_kind,
            observed_vars: spec.observed_vars.clone(),
            latent_vars: spec.latent_vars.clone(),
            params,
            free_theta: theta_hat,
            param_vcov,
            sample_cov: sample_cov.to_owned_mat(),
            implied_cov,
            ram_a,
            ram_s,
            discrepancy: discrepancy_for_chi2,
            fit_indices: SemFitIndices {
                chi2,
                df,
                p_value,
                baseline_chi2,
                baseline_df,
                cfi,
                tli,
                rmsea,
                rmsea_ci_lower,
                rmsea_ci_upper,
                srmr,
                log_likelihood,
                aic,
                bic,
                sb_scaling_factor,
                sb_chi2,
                sb_p_value,
            },
            modification_indices,
            converged: opt.converged,
            iterations: opt.iterations,
        })
    }
}

fn build_sem_objective<'a>(
    layout: &'a RamLayout,
    sample_cov: MatRef<'a, f64>,
    gamma: Option<MatRef<'_, f64>>,
    estimator: SemEstimator,
) -> SoResult<SemObjective<'a>> {
    let p = layout.p;
    let (sample_cov_inv, sample_log_det) = match estimator {
        SemEstimator::Ml | SemEstimator::Gls => {
            let chol = CholeskySolver::factor(sample_cov)?;
            (Some(chol.inverse()?), chol.log_det())
        }
        SemEstimator::Uls | SemEstimator::Dwls | SemEstimator::Wlsmv => (None, 0.0),
    };

    let dwls_weights = if estimator == SemEstimator::Dwls {
        let pairs = vech_pairs(p);
        let mut weights = Vec::with_capacity(pairs.len());
        for (idx, &(i, j)) in pairs.iter().enumerate() {
            let var_ij = if let Some(g) = gamma {
                g[(idx, idx)]
            } else {
                sample_cov[(i, i)] * sample_cov[(j, j)] + sample_cov[(i, j)] * sample_cov[(i, j)]
            };
            weights.push(1.0 / var_ij.max(1e-8));
        }
        Some(weights)
    } else {
        None
    };

    Ok(SemObjective {
        layout,
        sample_cov,
        sample_cov_inv,
        sample_log_det,
        dwls_weights,
        estimator,
    })
}
