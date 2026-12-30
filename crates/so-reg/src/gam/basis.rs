//! Stateful GAM spline bases, roughness penalties, sum-to-zero identifiability
//! constraints, and additive formula sugar (`s`, `ps`, `tp`, `cc`, `te`, `ti`, `ad`).

use std::f64::consts::{LN_2, PI};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_finite_slice};
use so_formula::BSplineBasis;
use so_linalg::{
    CholeskySolver, EquilibratedLu, Mat, MatRef, Par, SvdSolver, SymEigSolver,
    get_global_parallelism, householder_reflector, khatri_rao, kronecker, l2_norm, map_error,
    mat_mul, ordered_q_columns, validate_finite_mat,
};
use so_special::{lgamma_sign, ln_factorial};

use crate::utils::{quantile_type7, serde_mat, symmetrize};

/// Supported smooth basis families for [`crate::gam::GamModel`] and [`crate::gam::BamModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "basis", rename_all = "snake_case")]
pub enum SmoothBasis {
    /// Eilers & Marx (1996) penalized B-spline (`ps`).
    PSpline {
        /// Number of B-spline basis functions (`>= degree + 2`, default `10`).
        n_basis: usize,
        /// Polynomial degree (`>= 1`, default `3` for cubic).
        degree: usize,
        /// Difference penalty order (`>= 1` and `< n_basis`, default `2`).
        pen_order: usize,
    },
    /// Wood (2003) Thin-Plate Regression Spline (`tp`) supporting $d \ge 1$ covariates.
    ThinPlate {
        /// Unconstrained basis dimension $k > M = \binom{m + d - 1}{d}$ (defaults: 10 for $d=1$, 30 for $d=2$).
        k: usize,
        /// Derivative penalty order $m$ (`2m > d`; `None` selects `mgcv` default `(d + 3) / 2`).
        m: Option<usize>,
        /// Maximum unique knot count before deterministic quantile-strided subsampling (default `2000`).
        max_knots: usize,
    },
    /// Wood (2017 §5.3.2) Cyclic Cubic Regression Spline (`cc`) with $C^2$ periodic boundary match.
    CyclicCubic {
        /// Knot count $k \ge 4$ (yields $k - 2$ constrained columns and full-rank SPD penalty).
        k: usize,
    },
    /// Tensor product (`te`, `interaction_only = false`) or ANOVA tensor interaction
    /// (`ti`, `interaction_only = true`) smooth over marginal bases.
    TensorProduct {
        /// Marginal basis specifications (at least 2 marginals).
        marginals: Vec<SmoothBasis>,
        /// When `true` (`ti`), absorb per-marginal sum-to-zero constraints before tensoring
        /// to exclude constants and main effects cleanly; when `false` (`te`), absorb one
        /// global sum-to-zero constraint after tensoring.
        interaction_only: bool,
    },
    /// Spatially adaptive P-spline (`ad`, `mgcv` `bs="ad"`) with locally varying penalty weights.
    Adaptive {
        /// Primary cubic B-spline basis dimension $k \ge 5$.
        k: usize,
        /// Secondary penalty B-spline basis dimension (`2 <= penalty_basis_k <= k - 2`, default `5`).
        penalty_basis_k: usize,
    },
}

impl Default for SmoothBasis {
    fn default() -> Self {
        Self::PSpline {
            n_basis: 10,
            degree: 3,
            pen_order: 2,
        }
    }
}

impl SmoothBasis {
    /// Construct a P-spline basis specification.
    #[must_use]
    pub const fn p_spline(n_basis: usize, degree: usize, pen_order: usize) -> Self {
        Self::PSpline {
            n_basis,
            degree,
            pen_order,
        }
    }

    /// Construct a Thin-Plate Regression Spline (`tp`) with `mgcv` default `m` and `max_knots = 2000`.
    #[must_use]
    pub const fn thin_plate(k: usize) -> Self {
        Self::ThinPlate {
            k,
            m: None,
            max_knots: 2000,
        }
    }

    /// Construct a Cyclic Cubic Regression Spline (`cc`).
    #[must_use]
    pub const fn cyclic_cubic(k: usize) -> Self {
        Self::CyclicCubic { k }
    }

    /// Construct a Tensor Product smooth (`te`).
    #[must_use]
    pub const fn tensor_product(marginals: Vec<Self>) -> Self {
        Self::TensorProduct {
            marginals,
            interaction_only: false,
        }
    }

    /// Construct a Tensor Interaction smooth (`ti`) excluding main effects.
    #[must_use]
    pub const fn tensor_interaction(marginals: Vec<Self>) -> Self {
        Self::TensorProduct {
            marginals,
            interaction_only: true,
        }
    }

    /// Construct an Adaptive smooth (`ad`).
    #[must_use]
    pub const fn adaptive(k: usize, penalty_basis_k: usize) -> Self {
        Self::Adaptive { k, penalty_basis_k }
    }

    /// Validate basis hyperparameters for a given covariate dimensionality `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if hyperparameters violate domain constraints.
    pub fn validate(&self, dim: usize) -> SoResult<()> {
        if dim == 0 {
            return Err(SoError::InvalidInput(
                "SmoothBasis requires at least 1 covariate column".to_owned(),
            ));
        }
        match self {
            Self::PSpline {
                n_basis,
                degree,
                pen_order,
            } => {
                if dim != 1 {
                    return Err(SoError::InvalidInput(format!(
                        "SmoothBasis::PSpline requires 1 covariate column, got {dim}"
                    )));
                }
                if *degree == 0 || *n_basis < *degree + 2 {
                    return Err(SoError::InvalidInput(format!(
                        "SmoothBasis::PSpline requires degree >= 1 and n_basis >= degree + 2, got degree={degree}, n_basis={n_basis}"
                    )));
                }
                if *pen_order == 0 || *pen_order >= *n_basis {
                    return Err(SoError::InvalidInput(format!(
                        "SmoothBasis::PSpline requires 1 <= pen_order < n_basis, got pen_order={pen_order}, n_basis={n_basis}"
                    )));
                }
                Ok(())
            }
            Self::ThinPlate { k, m, max_knots } => {
                let m_ord = m.unwrap_or((dim + 3) / 2);
                if 2 * m_ord <= dim {
                    return Err(SoError::InvalidInput(format!(
                        "SmoothBasis::ThinPlate requires 2*m > d, got m={m_ord}, d={dim}"
                    )));
                }
                let poly_dim = binomial_coeff(m_ord + dim - 1, dim)?;
                if *k <= poly_dim {
                    return Err(SoError::InvalidInput(format!(
                        "SmoothBasis::ThinPlate requires k > M = {poly_dim} (m={m_ord}, d={dim}), got k={k}"
                    )));
                }
                if *max_knots < *k {
                    return Err(SoError::InvalidInput(format!(
                        "SmoothBasis::ThinPlate requires max_knots >= k ({k}), got max_knots={max_knots}"
                    )));
                }
                Ok(())
            }
            Self::CyclicCubic { k } => {
                if dim != 1 {
                    return Err(SoError::InvalidInput(format!(
                        "SmoothBasis::CyclicCubic requires 1 covariate column, got {dim}"
                    )));
                }
                if *k < 4 {
                    return Err(SoError::InvalidInput(format!(
                        "SmoothBasis::CyclicCubic requires k >= 4, got k={k}"
                    )));
                }
                Ok(())
            }
            Self::TensorProduct { marginals, .. } => {
                if marginals.len() < 2 {
                    return Err(SoError::InvalidInput(format!(
                        "SmoothBasis::TensorProduct requires at least 2 marginals, got {}",
                        marginals.len()
                    )));
                }
                if dim < marginals.len() {
                    return Err(SoError::InvalidInput(format!(
                        "SmoothBasis::TensorProduct has {} marginals but only {dim} covariate columns",
                        marginals.len()
                    )));
                }
                for (r, marg) in marginals.iter().enumerate() {
                    if matches!(marg, Self::TensorProduct { .. } | Self::Adaptive { .. }) {
                        return Err(SoError::InvalidInput(format!(
                            "SmoothBasis::TensorProduct marginal[{r}] must be a single-penalty marginal (PSpline, ThinPlate, or CyclicCubic)"
                        )));
                    }
                    let m_dim = if r + 1 == marginals.len() { dim - r } else { 1 };
                    marg.validate(m_dim)?;
                }
                Ok(())
            }
            Self::Adaptive { k, penalty_basis_k } => {
                if dim != 1 {
                    return Err(SoError::InvalidInput(format!(
                        "SmoothBasis::Adaptive requires 1 covariate column, got {dim}"
                    )));
                }
                if *k < 5 {
                    return Err(SoError::InvalidInput(format!(
                        "SmoothBasis::Adaptive requires k >= 5, got k={k}"
                    )));
                }
                if *penalty_basis_k < 2 || *penalty_basis_k > *k - 2 {
                    return Err(SoError::InvalidInput(format!(
                        "SmoothBasis::Adaptive requires 2 <= penalty_basis_k <= k - 2 ({}), got {penalty_basis_k}",
                        *k - 2
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Specification of a single additive smooth term in a GAM or BAM model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmoothTerm {
    /// Human-readable term label (e.g. `"s(x0)"`, `"tp(x0, x1)"`, `"te(x0, x1)"`).
    pub label: String,
    /// Smooth basis and penalty family.
    pub basis: SmoothBasis,
    /// Zero-based column indices into the smooth covariate matrix.
    pub col_indices: Vec<usize>,
    /// Whether to apply `mgcv::smoothCon` matrix infinity-norm penalty scaling (`true` default).
    pub scale_penalty: bool,
}

impl SmoothTerm {
    /// Construct a new smooth term referencing `col_indices` with `scale_penalty = true`.
    #[must_use]
    pub fn new(label: impl Into<String>, basis: SmoothBasis, col_indices: Vec<usize>) -> Self {
        Self {
            label: label.into(),
            basis,
            col_indices,
            scale_penalty: true,
        }
    }

    /// Override `mgcv` infinity-norm penalty scaling.
    #[must_use]
    pub const fn with_scale_penalty(mut self, scale_penalty: bool) -> Self {
        self.scale_penalty = scale_penalty;
        self
    }
}

/// Parsed smooth term from additive GAM formula sugar (`s`/`ps`/`tp`/`cc`/`te`/`ti`/`ad`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GamFormulaSmooth {
    /// Term label as written (e.g. `"tp(x1, x2)"`).
    pub label: String,
    /// Predictor column names referenced by this smooth term.
    pub vars: Vec<String>,
    /// Parsed [`SmoothBasis`].
    pub basis: SmoothBasis,
}

/// Result of parsing an additive GAM formula string such as
/// `"y ~ x1 + tp(x2, k=12) + cc(angle, k=10) + ti(x2, x3, k=6)"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedGamFormula {
    /// Response variable name on the LHS of `~`.
    pub response: String,
    /// Whether an intercept term is included (`true` unless `- 1` or `+ 0` is present).
    pub has_intercept: bool,
    /// Parametric linear predictor column names.
    pub parametric_vars: Vec<String>,
    /// Additive smooth terms (`s`, `ps`, `tp`, `cc`, `te`, `ti`, `ad`).
    pub smooths: Vec<GamFormulaSmooth>,
}

/// Parse an additive GAM formula string supporting `s()`, `ps()`, `tp()`, `cc()`, `te()`, `ti()`,
/// and `ad()` smooth sugar alongside linear parametric predictors.
///
/// # Examples of supported terms
/// - `s(x, k=10)` or `ps(x, k=10, degree=3, m=2)`
/// - `tp(x1, x2, k=25, m=2)`
/// - `cc(hour, k=10)`
/// - `te(x1, x2, k=6)` or `ti(x1, x2, k=5)`
/// - `ad(x, k=20, m=5)`
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] on malformed formula syntax or invalid smooth arguments.
pub fn parse_gam_formula(formula: &str) -> SoResult<ParsedGamFormula> {
    let trimmed = formula.trim();
    let Some((lhs_raw, rhs_raw)) = trimmed.split_once('~') else {
        return Err(SoError::InvalidInput(format!(
            "GAM formula must contain '~', got `{formula}`"
        )));
    };
    let response = lhs_raw.trim().to_owned();
    if response.is_empty() {
        return Err(SoError::InvalidInput(
            "GAM formula response (LHS of '~') must be non-empty".to_owned(),
        ));
    }

    let tokens = split_top_level_terms(rhs_raw)?;
    let mut has_intercept = true;
    let mut parametric_vars = Vec::new();
    let mut smooths = Vec::new();

    for (sign, raw_term) in tokens {
        let term = raw_term.trim();
        if term.is_empty() {
            continue;
        }
        if term == "1" {
            has_intercept = sign > 0;
            continue;
        }
        if term == "0" {
            if sign > 0 {
                has_intercept = false;
            }
            continue;
        }
        if sign < 0 {
            return Err(SoError::InvalidInput(format!(
                "GAM formula sugar only supports '-' for intercept removal ('- 1'), got '- {term}'"
            )));
        }
        if let Some(open_idx) = term.find('(') {
            if !term.ends_with(')') {
                return Err(SoError::InvalidInput(format!(
                    "unclosed parenthesis in GAM formula term `{term}`"
                )));
            }
            let fn_name = term[..open_idx].trim();
            let inner = &term[open_idx + 1..term.len() - 1];
            let smooth = parse_smooth_call(fn_name, inner, term)?;
            smooths.push(smooth);
        } else {
            parametric_vars.push(term.to_owned());
        }
    }

    Ok(ParsedGamFormula {
        response,
        has_intercept,
        parametric_vars,
        smooths,
    })
}

fn split_top_level_terms(rhs: &str) -> SoResult<Vec<(i32, String)>> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut sign = 1_i32;
    let mut cur = String::new();
    for ch in rhs.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                if depth == 0 {
                    return Err(SoError::InvalidInput(format!(
                        "unmatched ')' in GAM formula `{rhs}`"
                    )));
                }
                depth -= 1;
                cur.push(ch);
            }
            '+' if depth == 0 => {
                if !cur.trim().is_empty() {
                    out.push((sign, std::mem::take(&mut cur)));
                }
                sign = 1;
            }
            '-' if depth == 0 => {
                if !cur.trim().is_empty() {
                    out.push((sign, std::mem::take(&mut cur)));
                }
                sign = -1;
            }
            _ => cur.push(ch),
        }
    }
    if depth != 0 {
        return Err(SoError::InvalidInput(format!(
            "unclosed '(' in GAM formula `{rhs}`"
        )));
    }
    if !cur.trim().is_empty() {
        out.push((sign, cur));
    }
    Ok(out)
}

fn split_top_level_csv(inner: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut cur = String::new();
    for ch in inner.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                depth = depth.saturating_sub(1);
                cur.push(ch);
            }
            ',' if depth == 0 => {
                out.push(std::mem::take(&mut cur).trim().to_owned());
            }
            _ => cur.push(ch),
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        out.push(tail.to_owned());
    }
    out
}

fn parse_usize_arg(key: &str, val: &str) -> SoResult<usize> {
    val.trim().parse::<usize>().map_err(|_| {
        SoError::InvalidInput(format!(
            "GAM formula smooth argument `{key}` must be a positive integer, got `{val}`"
        ))
    })
}

fn parse_smooth_call(fn_name: &str, inner: &str, full_label: &str) -> SoResult<GamFormulaSmooth> {
    let args = split_top_level_csv(inner);
    let mut vars = Vec::new();
    let mut k_opt: Option<usize> = None;
    let mut m_opt: Option<usize> = None;
    let mut degree_opt: Option<usize> = None;
    let mut max_knots_opt: Option<usize> = None;
    let mut bs_opt: Option<String> = None;

    for arg in args {
        if let Some((k_raw, v_raw)) = arg.split_once('=') {
            let key = k_raw.trim();
            let val = v_raw.trim().trim_matches('"').trim_matches('\'');
            match key {
                "k" | "n_basis" => k_opt = Some(parse_usize_arg(key, val)?),
                "m" | "pen_order" | "penalty_basis_k" => m_opt = Some(parse_usize_arg(key, val)?),
                "degree" => degree_opt = Some(parse_usize_arg(key, val)?),
                "max_knots" => max_knots_opt = Some(parse_usize_arg(key, val)?),
                "bs" => bs_opt = Some(val.to_ascii_lowercase()),
                other => {
                    return Err(SoError::InvalidInput(format!(
                        "unsupported smooth argument `{other}` in `{full_label}`"
                    )));
                }
            }
        } else if !arg.is_empty() {
            vars.push(arg);
        }
    }
    if vars.is_empty() {
        return Err(SoError::InvalidInput(format!(
            "smooth term `{full_label}` requires at least one variable"
        )));
    }
    let dim = vars.len();
    let kind = match fn_name {
        "s" => bs_opt.as_deref().unwrap_or("tp"),
        other => other,
    };

    let basis = match kind {
        "ps" => SmoothBasis::PSpline {
            n_basis: k_opt.unwrap_or(10),
            degree: degree_opt.unwrap_or(3),
            pen_order: m_opt.unwrap_or(2),
        },
        "tp" => {
            let default_k = match dim {
                1 => 10,
                2 => 30,
                _ => 100,
            };
            SmoothBasis::ThinPlate {
                k: k_opt.unwrap_or(default_k),
                m: m_opt,
                max_knots: max_knots_opt.unwrap_or(2000),
            }
        }
        "cc" => SmoothBasis::CyclicCubic {
            k: k_opt.unwrap_or(10),
        },
        "te" | "ti" => {
            let marg_k = k_opt.unwrap_or(5);
            let marginals: Vec<SmoothBasis> = (0..dim)
                .map(|_| SmoothBasis::PSpline {
                    n_basis: marg_k,
                    degree: degree_opt.unwrap_or(3).min(marg_k.saturating_sub(2).max(1)),
                    pen_order: m_opt.unwrap_or(2),
                })
                .collect();
            SmoothBasis::TensorProduct {
                marginals,
                interaction_only: kind == "ti",
            }
        }
        "ad" => SmoothBasis::Adaptive {
            k: k_opt.unwrap_or(20),
            penalty_basis_k: m_opt.unwrap_or(5),
        },
        other => {
            return Err(SoError::InvalidInput(format!(
                "unknown GAM smooth function `{other}` in `{full_label}` (expected s, ps, tp, cc, te, ti, or ad)"
            )));
        }
    };
    basis.validate(dim)?;
    Ok(GamFormulaSmooth {
        label: full_label.to_owned(),
        vars,
        basis,
    })
}

// ============================================================================
// Core mathematical primitives for basis construction
// ============================================================================

/// Compute $\binom{n}{k}$ safely without overflow.
pub(crate) fn binomial_coeff(n: usize, k: usize) -> SoResult<usize> {
    if k > n {
        return Ok(0);
    }
    let kk = k.min(n - k);
    let mut num: u128 = 1;
    let mut den: u128 = 1;
    for i in 1..=kk {
        num = num
            .checked_mul((n - kk + i) as u128)
            .ok_or_else(|| SoError::NumericalInstability("binomial_coeff overflow".to_owned()))?;
        den = den
            .checked_mul(i as u128)
            .ok_or_else(|| SoError::NumericalInstability("binomial_coeff overflow".to_owned()))?;
    }
    usize::try_from(num / den)
        .map_err(|_| SoError::NumericalInstability("binomial_coeff overflow".to_owned()))
}

/// Matrix infinity norm $\|A\|_\infty = \max_i \sum_j |A_{ij}|$.
#[must_use]
pub(crate) fn mat_inf_norm(a: MatRef<'_, f64>) -> f64 {
    let mut best = 0.0_f64;
    for i in 0..a.nrows() {
        let mut row_sum = 0.0_f64;
        for j in 0..a.ncols() {
            row_sum += a[(i, j)].abs();
        }
        if row_sum > best {
            best = row_sum;
        }
    }
    best
}

/// Construct the exact orthonormal $k \times (k - 1)$ Householder nullspace basis $Z_c$
/// satisfying `col_means^T Z_c = 0` (Wood / `mgcv` sum-to-zero identifiability constraint).
#[must_use]
pub(crate) fn sum_to_zero_nullspace(col_means: &[f64]) -> Mat<f64> {
    let k = col_means.len();
    let km1 = k.saturating_sub(1);
    let norm = l2_norm(col_means);
    if norm <= 1e-15 || km1 == 0 {
        return Mat::from_fn(k, km1, |i, j| if i == j + 1 { 1.0 } else { 0.0 });
    }
    let mut v = col_means.to_vec();
    let (_, beta) = householder_reflector(&mut v);
    Mat::from_fn(k, km1, |i, j| {
        let col = j + 1;
        let delta = if i == col { 1.0 } else { 0.0 };
        delta - beta * v[i] * v[col]
    })
}

/// Build the $(k - \text{order}) \times k$ finite-difference matrix $\Delta_{\text{order}}$.
pub(crate) fn diff_matrix(k: usize, order: usize) -> Mat<f64> {
    if order == 0 || k <= order {
        return Mat::zeros(0, k);
    }
    let mut cur = Mat::from_fn(k, k, |i, j| if i == j { 1.0 } else { 0.0 });
    for _ in 0..order {
        let rows = cur.nrows() - 1;
        let mut next = Mat::zeros(rows, k);
        for j in 0..k {
            for i in 0..rows {
                next[(i, j)] = cur[(i + 1, j)] - cur[(i, j)];
            }
        }
        cur = next;
    }
    cur
}

/// Build the $k \times k$ `order`-th difference roughness penalty $P = \Delta_{\text{order}}^\top \Delta_{\text{order}}$.
pub(crate) fn diff_penalty(k: usize, order: usize) -> SoResult<Mat<f64>> {
    if order == 0 || k <= order {
        return Ok(Mat::zeros(k, k));
    }
    let d = diff_matrix(k, order);
    let mut s = mat_mul(d.as_ref().transpose(), d.as_ref())?;
    symmetrize(&mut s)?;
    Ok(s)
}

/// Compute signed Duchon (1977) / Wood (2003, eq. 3) Green's constant $c_{m, d}$ in log-space.
fn tprs_green_constant(m: usize, d: usize) -> SoResult<f64> {
    if 2 * m <= d {
        return Err(SoError::InvalidInput(format!(
            "TPRS requires 2*m > d, got m={m}, d={d}"
        )));
    }
    let val = if d.is_multiple_of(2) {
        let q = d / 2;
        let sign = if (m + 1 + q).is_multiple_of(2) {
            1.0_f64
        } else {
            -1.0_f64
        };
        let ln_denom = ((2 * m - 1) as f64) * LN_2
            + (q as f64) * PI.ln()
            + ln_factorial((m - 1) as u64)
            + ln_factorial((m - q) as u64);
        sign * (-ln_denom).exp()
    } else {
        let (ln_abs_g, s_g) = lgamma_sign(0.5 * (d as f64) - (m as f64));
        let ln_mag = ln_abs_g
            - ((2 * m) as f64) * LN_2
            - 0.5 * (d as f64) * PI.ln()
            - ln_factorial((m - 1) as u64);
        f64::from(s_g) * ln_mag.exp()
    };
    if !val.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "TPRS Green's constant overflowed for m={m}, d={d}"
        )));
    }
    Ok(val)
}

/// Evaluate the thin-plate radial kernel $\eta_{m, d}(r)$.
#[inline]
fn tprs_eta(r: f64, m: usize, d: usize, c_md: f64) -> f64 {
    if r <= 0.0 {
        return 0.0;
    }
    let p_exp = (2 * m - d) as i32;
    let rp = r.powi(p_exp);
    if d.is_multiple_of(2) {
        c_md * rp * r.ln()
    } else {
        c_md * rp
    }
}

/// Enumerate all $d$-dimensional monomial multi-indices $\alpha$ with $0 \le \sum \alpha_l \le m - 1$
/// in graded lexicographic order ($\alpha = (0, \dots, 0)$ at index 0).
fn enumerate_monomials(d: usize, max_deg: usize) -> Vec<Vec<usize>> {
    fn rec(d: usize, col: usize, rem: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if col + 1 == d {
            cur.push(rem);
            out.push(cur.clone());
            cur.pop();
            return;
        }
        for deg in 0..=rem {
            cur.push(deg);
            rec(d, col + 1, rem - deg, cur, out);
            cur.pop();
        }
    }
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(d);
    for total_deg in 0..=max_deg {
        rec(d, 0, total_deg, &mut cur, &mut out);
    }
    out
}

/// Evaluate the polynomial nullspace matrix $T(\tilde{X}) \in \mathbb{R}^{n \times M}$.
fn eval_poly_matrix(x_shifted: MatRef<'_, f64>, monomials: &[Vec<usize>]) -> Mat<f64> {
    let n = x_shifted.nrows();
    let m_poly = monomials.len();
    let mut t = Mat::zeros(n, m_poly);
    for (col, alpha) in monomials.iter().enumerate() {
        for i in 0..n {
            let mut prod = 1.0_f64;
            for (l, &pow) in alpha.iter().enumerate() {
                if pow > 0 {
                    prod *= x_shifted[(i, l)].powi(pow as i32);
                }
            }
            t[(i, col)] = prod;
        }
    }
    t
}

/// Evaluate the pairwise radial kernel matrix $E(X_a, X_b)$ of shape `(n_a, n_b)`.
fn eval_radial_matrix(
    x_a: MatRef<'_, f64>,
    x_b: MatRef<'_, f64>,
    m: usize,
    d: usize,
    c_md: f64,
) -> Mat<f64> {
    let na = x_a.nrows();
    let nb = x_b.nrows();
    let mut e = Mat::zeros(na, nb);
    if d == 1 {
        let xa: Vec<f64> = (0..na).map(|i| x_a[(i, 0)]).collect();
        let xb: Vec<f64> = (0..nb).map(|j| x_b[(j, 0)]).collect();
        if m == 2 {
            for (j, &xj) in xb.iter().enumerate() {
                for (i, &xi) in xa.iter().enumerate() {
                    let r = (xi - xj).abs();
                    e[(i, j)] = c_md * r * r * r;
                }
            }
        } else {
            for (j, &xj) in xb.iter().enumerate() {
                for (i, &xi) in xa.iter().enumerate() {
                    e[(i, j)] = tprs_eta((xi - xj).abs(), m, 1, c_md);
                }
            }
        }
        return e;
    }
    for j in 0..nb {
        for i in 0..na {
            let mut sq = 0.0_f64;
            for l in 0..d {
                let diff = x_a[(i, l)] - x_b[(j, l)];
                sq += diff * diff;
            }
            e[(i, j)] = tprs_eta(sq.sqrt(), m, d, c_md);
        }
    }
    e
}

/// Exact $O((n_k + n) \cdot \ell)$ matrix-free evaluation of $Y = E(X, K) W$ for sorted 1D knots
/// when $d = 1$ and $m \in \{1, 2\}$ ($\eta_{1,1}(r) = c r$ or $\eta_{2,1}(r) = c r^3$),
/// eliminating both the $O(n \cdot n_k)$ matrix allocation and $O(n \cdot n_k \cdot \ell)$ GEMM.
fn eval_1d_tprs_mat_mul(
    x_shifted: &[f64],
    knots_sorted: &[f64],
    w: MatRef<'_, f64>,
    m: usize,
    c_md: f64,
    x_equals_knots: bool,
) -> Mat<f64> {
    let n = x_shifted.len();
    let n_k = knots_sorted.len();
    let ell = w.ncols();
    if n == 0 || n_k == 0 || ell == 0 {
        return Mat::zeros(n, ell);
    }
    let scale = knots_sorted
        .first()
        .map_or(0.0, |v| v.abs())
        .max(knots_sorted.last().map_or(0.0, |v| v.abs()));
    if scale <= 0.0 || !scale.is_finite() {
        return Mat::zeros(n, ell);
    }
    let inv_s = 1.0 / scale;
    let u_knots: Vec<f64> = knots_sorted.iter().map(|&k| k * inv_s).collect();

    if m == 2 {
        let stride = ell;
        let len = (n_k + 1) * stride;
        let mut pre0 = vec![0.0_f64; len];
        let mut pre1 = vec![0.0_f64; len];
        let mut pre2 = vec![0.0_f64; len];
        let mut pre3 = vec![0.0_f64; len];
        for a in 0..n_k {
            let ua = u_knots[a];
            let ua2 = ua * ua;
            let ua3 = ua2 * ua;
            let prev_off = a * stride;
            let next_off = (a + 1) * stride;
            for j in 0..ell {
                let waj = w[(a, j)];
                pre0[next_off + j] = pre0[prev_off + j] + waj;
                pre1[next_off + j] = pre1[prev_off + j] + ua * waj;
                pre2[next_off + j] = pre2[prev_off + j] + ua2 * waj;
                pre3[next_off + j] = pre3[prev_off + j] + ua3 * waj;
            }
        }
        let tot_off = n_k * stride;
        let c_s3 = c_md * scale * scale * scale;

        let eval_row = |i: usize, row_out: &mut [f64]| {
            let xi = x_shifted[i];
            let z = xi * inv_s;
            if z.abs() > 8.0 {
                row_out.fill(0.0);
                for (a, &ka) in knots_sorted.iter().enumerate() {
                    let r = (xi - ka).abs();
                    let eta = c_md * r * r * r;
                    for (j, slot) in row_out.iter_mut().enumerate() {
                        *slot += eta * w[(a, j)];
                    }
                }
                return;
            }
            let p = if x_equals_knots {
                i
            } else {
                knots_sorted.partition_point(|&ka| ka <= xi)
            };
            let p_off = p * stride;
            for (j, slot) in row_out.iter_mut().enumerate() {
                let d0 = 2.0 * pre0[p_off + j] - pre0[tot_off + j];
                let d1 = 2.0 * pre1[p_off + j] - pre1[tot_off + j];
                let d2 = 2.0 * pre2[p_off + j] - pre2[tot_off + j];
                let d3 = 2.0 * pre3[p_off + j] - pre3[tot_off + j];
                let val = ((d0 * z - 3.0 * d1) * z + 3.0 * d2) * z - d3;
                *slot = c_s3 * val;
            }
        };

        let mut flat = vec![0.0_f64; n * ell];
        let use_par = n >= 4096
            && get_global_parallelism() != Par::Seq
            && rayon::current_thread_index().is_none();
        if use_par {
            flat.par_chunks_mut(ell)
                .enumerate()
                .for_each(|(i, row_out)| eval_row(i, row_out));
        } else {
            for (i, row_out) in flat.chunks_mut(ell).enumerate() {
                eval_row(i, row_out);
            }
        }
        Mat::from_fn(n, ell, |i, j| flat[i * ell + j])
    } else {
        let stride = ell;
        let len = (n_k + 1) * stride;
        let mut pre0 = vec![0.0_f64; len];
        let mut pre1 = vec![0.0_f64; len];
        for a in 0..n_k {
            let ua = u_knots[a];
            let prev_off = a * stride;
            let next_off = (a + 1) * stride;
            for j in 0..ell {
                let waj = w[(a, j)];
                pre0[next_off + j] = pre0[prev_off + j] + waj;
                pre1[next_off + j] = pre1[prev_off + j] + ua * waj;
            }
        }
        let tot_off = n_k * stride;
        let c_s = c_md * scale;
        let mut out = Mat::zeros(n, ell);
        for (i, &xi) in x_shifted.iter().enumerate() {
            let z = xi * inv_s;
            let p = if x_equals_knots {
                i
            } else {
                knots_sorted.partition_point(|&ka| ka <= xi)
            };
            let p_off = p * stride;
            for j in 0..ell {
                let d0 = 2.0 * pre0[p_off + j] - pre0[tot_off + j];
                let d1 = 2.0 * pre1[p_off + j] - pre1[tot_off + j];
                out[(i, j)] = c_s * (d0 * z - d1);
            }
        }
        out
    }
}

/// Cache-tiled BLAS-3 evaluation of $Y = E(X_{\text{shifted}}, K) W$ without materializing an
/// $N \times n_k$ matrix (dispatches to exact $O((N + n_k) \ell)$ prefix sums for 1D $m \in \{1, 2\}$).
fn eval_tprs_radial_mul(
    x_shifted: MatRef<'_, f64>,
    knots: MatRef<'_, f64>,
    w: MatRef<'_, f64>,
    m: usize,
    d: usize,
    c_md: f64,
) -> SoResult<Mat<f64>> {
    let n = x_shifted.nrows();
    let ell = w.ncols();
    if d == 1 && (m == 1 || m == 2) {
        let xs: Vec<f64> = (0..n).map(|i| x_shifted[(i, 0)]).collect();
        let ks: Vec<f64> = (0..knots.nrows()).map(|a| knots[(a, 0)]).collect();
        return Ok(eval_1d_tprs_mat_mul(&xs, &ks, w, m, c_md, false));
    }

    const TILE_ROWS: usize = 256;
    if n <= TILE_ROWS {
        let e_blk = eval_radial_matrix(x_shifted, knots, m, d, c_md);
        return mat_mul(e_blk.as_ref(), w);
    }

    let ranges: Vec<(usize, usize)> = (0..n)
        .step_by(TILE_ROWS)
        .map(|s| (s, (s + TILE_ROWS).min(n)))
        .collect();
    let use_par = ranges.len() >= 4
        && get_global_parallelism() != Par::Seq
        && rayon::current_thread_index().is_none();

    let eval_tile = |(start, end): (usize, usize)| -> SoResult<Mat<f64>> {
        let sub = x_shifted.subrows(start, end - start).map_err(map_error)?;
        let e_tile = eval_radial_matrix(sub, knots, m, d, c_md);
        mat_mul(e_tile.as_ref(), w)
    };

    let tiles: Vec<Mat<f64>> = if use_par {
        ranges
            .par_iter()
            .copied()
            .map(eval_tile)
            .collect::<SoResult<Vec<_>>>()?
    } else {
        ranges
            .iter()
            .copied()
            .map(eval_tile)
            .collect::<SoResult<Vec<_>>>()?
    };

    let mut out = Mat::zeros(n, ell);
    for (&(start, end), tile) in ranges.iter().zip(tiles.iter()) {
        for j in 0..ell {
            for r in 0..(end - start) {
                out[(start + r, j)] = tile[(r, j)];
            }
        }
    }
    Ok(out)
}

/// Canonicalize each eigenvector column sign by its largest-magnitude entry (tie-broken by smallest row).
fn canonicalize_eigenvector_signs(u: &mut Mat<f64>) {
    let n = u.nrows();
    let k = u.ncols();
    for col in 0..k {
        let mut best_row = 0usize;
        let mut best_abs = -1.0_f64;
        for i in 0..n {
            let v_abs = u[(i, col)].abs();
            if v_abs > best_abs {
                best_abs = v_abs;
                best_row = i;
            }
        }
        if u[(best_row, col)] < 0.0 {
            for i in 0..n {
                u[(i, col)] = -u[(i, col)];
            }
        }
    }
}

/// Compute the top-$k$ eigenpairs of $E_K$ by ABSOLUTE eigenvalue magnitude $|d_1| \ge \dots \ge |d_k|$:
/// - Exact dense `SymEigSolver` when $n_k \le 4 k$
/// - Deterministic randomized symmetric subspace iteration (`SoRng::seed(0x5450_5253)`, $q = 3$
///   Rayleigh–Ritz power iterations) when $n_k > 4 k$, using matrix-free $O(n_k \ell)$ prefix sums
///   for 1D $m \in \{1, 2\}$ and BLAS-3 `mat_mul` for $d \ge 2$.
fn truncated_tprs_eig(
    knots: MatRef<'_, f64>,
    k: usize,
    m: usize,
    d: usize,
    c_md: f64,
) -> SoResult<(Mat<f64>, Vec<f64>)> {
    let n_k = knots.nrows();
    if n_k <= 4 * k {
        let mut e_k = eval_radial_matrix(knots, knots, m, d, c_md);
        symmetrize(&mut e_k)?;
        let eig = SymEigSolver::factor(e_k.as_ref())?;
        let evals = eig.eigenvalues();
        let evecs = eig.eigenvectors();

        let mut perm: Vec<usize> = (0..n_k).collect();
        perm.sort_by(|&a, &b| {
            evals[b]
                .abs()
                .total_cmp(&evals[a].abs())
                .then_with(|| a.cmp(&b))
        });
        perm.truncate(k);

        let mut u_k = Mat::zeros(n_k, k);
        let mut d_k = vec![0.0_f64; k];
        for (col_out, &src) in perm.iter().enumerate() {
            d_k[col_out] = evals[src];
            for i in 0..n_k {
                u_k[(i, col_out)] = evecs[(i, src)];
            }
        }
        canonicalize_eigenvector_signs(&mut u_k);
        return Ok((u_k, d_k));
    }

    let ell = n_k.min((k + 24).max(2 * k + 10));
    let mut rng = SoRng::seed(0x5450_5253);
    let omega = Mat::from_fn(n_k, ell, |_, _| rng.standard_normal());

    let use_1d_prefix = d == 1 && (m == 1 || m == 2);
    let knots_1d: Vec<f64> = if use_1d_prefix {
        (0..n_k).map(|a| knots[(a, 0)]).collect()
    } else {
        Vec::new()
    };
    let e_k_dense: Option<Mat<f64>> = if use_1d_prefix {
        None
    } else {
        let mut e = eval_radial_matrix(knots, knots, m, d, c_md);
        symmetrize(&mut e)?;
        Some(e)
    };

    let apply_ek = |x_in: MatRef<'_, f64>| -> SoResult<Mat<f64>> {
        if use_1d_prefix {
            Ok(eval_1d_tprs_mat_mul(
                &knots_1d, &knots_1d, x_in, m, c_md, true,
            ))
        } else if let Some(ref e) = e_k_dense {
            mat_mul(e.as_ref(), x_in)
        } else {
            Err(SoError::InvalidInput("missing E_K matrix".to_owned()))
        }
    };

    let y0 = apply_ek(omega.as_ref())?;
    let mut q_mat = ordered_q_columns(y0.as_ref(), 0..ell, None)?;
    let n_power = if d == 1 { 3 } else { 4 };
    for _ in 0..n_power {
        let z = apply_ek(q_mat.as_ref())?;
        q_mat = ordered_q_columns(z.as_ref(), 0..ell, None)?;
    }

    let z_final = apply_ek(q_mat.as_ref())?;
    let mut b_small = mat_mul(q_mat.as_ref().transpose(), z_final.as_ref())?;
    symmetrize(&mut b_small)?;

    let eig = SymEigSolver::factor_with_par(b_small.as_ref(), Par::Seq)?;
    let evals = eig.eigenvalues();
    let evecs = eig.eigenvectors();
    let mut perm: Vec<usize> = (0..ell).collect();
    perm.sort_by(|&a, &b| {
        evals[b]
            .abs()
            .total_cmp(&evals[a].abs())
            .then_with(|| a.cmp(&b))
    });
    perm.truncate(k);

    let mut v_k = Mat::zeros(ell, k);
    let mut d_k = vec![0.0_f64; k];
    for (col_out, &src) in perm.iter().enumerate() {
        d_k[col_out] = evals[src];
        for i in 0..ell {
            v_k[(i, col_out)] = evecs[(i, src)];
        }
    }
    let mut u_k = mat_mul(q_mat.as_ref(), v_k.as_ref())?;
    canonicalize_eigenvector_signs(&mut u_k);
    Ok((u_k, d_k))
}

/// Row-wise Khatri–Rao box product $A \Box B \in \mathbb{R}^{n \times (m_1 m_2)}$
/// whose column index $c_1 m_2 + c_2$ matches `so_linalg::kronecker` entry-for-entry.
pub(crate) fn row_khatri_rao(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    if a.nrows() != b.nrows() {
        return Err(SoError::DimensionMismatch {
            context: "row_khatri_rao rows".to_owned(),
            expected: a.nrows(),
            actual: b.nrows(),
        });
    }
    let kr_t = khatri_rao(a.transpose(), b.transpose())?;
    Ok(kr_t.as_ref().transpose().to_owned_mat())
}

// ============================================================================
// Stateful Fitted Smooth Basis Representations
// ============================================================================

/// Stateful fitted P-spline basis with sum-to-zero constraint projection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedPSpline {
    /// Underlying B-spline basis.
    pub bspline: BSplineBasis,
    /// Training column means of the raw B-spline basis.
    pub col_means: Vec<f64>,
    /// Optional sum-to-zero Householder projection $Z_c \in \mathbb{R}^{k \times (k-1)}$ (`None` when unconstrained).
    #[serde(with = "crate::utils::serde_opt_mat")]
    pub z_constraint: Option<Mat<f64>>,
    /// Penalty difference order.
    pub pen_order: usize,
}

impl FittedPSpline {
    fn eval_raw(&self, x: &[f64]) -> SoResult<Mat<f64>> {
        self.bspline.eval(x)
    }

    fn eval_constrained(&self, x: &[f64]) -> SoResult<Mat<f64>> {
        let raw = self.eval_raw(x)?;
        match &self.z_constraint {
            Some(zc) => mat_mul(raw.as_ref(), zc.as_ref()),
            None => Ok(raw),
        }
    }
}

/// Stateful fitted Wood (2003) Thin-Plate Regression Spline basis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedThinPlate {
    /// Covariate dimensionality $d$.
    pub d: usize,
    /// Derivative order $m$ ($2m > d$).
    pub m: usize,
    /// Signed Green's constant $c_{m, d}$.
    pub c_md: f64,
    /// Training covariate mean shift $\bar{x} \in \mathbb{R}^d$.
    pub shift: Vec<f64>,
    /// Shifted knot locations $\tilde{X}_K \in \mathbb{R}^{n_k \times d}$.
    #[serde(with = "serde_mat")]
    pub knots: Mat<f64>,
    /// Graded-lexicographic monomial exponents of total degree $< m$.
    pub monomials: Vec<Vec<usize>>,
    /// Combined radial prediction weights $W_K = (U_k Z_k) Z_{c,\text{rad}}$ (or $U_k Z_k$ if unconstrained).
    #[serde(with = "serde_mat")]
    pub w_k: Mat<f64>,
    /// Combined polynomial prediction weights $W_T = Z_{c,\text{poly}}$ (or $I_M$ if unconstrained).
    #[serde(with = "serde_mat")]
    pub w_t: Mat<f64>,
}

impl FittedThinPlate {
    fn eval_mat(&self, x_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x_new.ncols() != self.d {
            return Err(SoError::DimensionMismatch {
                context: "FittedThinPlate::eval_mat covariate dim".to_owned(),
                expected: self.d,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let n = x_new.nrows();
        let x_shifted = Mat::from_fn(n, self.d, |i, l| x_new[(i, l)] - self.shift[l]);
        let rad_part = eval_tprs_radial_mul(
            x_shifted.as_ref(),
            self.knots.as_ref(),
            self.w_k.as_ref(),
            self.m,
            self.d,
            self.c_md,
        )?;
        let t_new = eval_poly_matrix(x_shifted.as_ref(), &self.monomials);
        let poly_part = mat_mul(t_new.as_ref(), self.w_t.as_ref())?;
        let p_out = rad_part.ncols();
        Ok(Mat::from_fn(n, p_out, |i, j| {
            rad_part[(i, j)] + poly_part[(i, j)]
        }))
    }
}

/// Stateful fitted Wood (2017 §5.3.2) Cyclic Cubic Regression Spline basis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedCyclicCubic {
    /// Strictly increasing knot grid $\kappa_0 < \kappa_1 < \dots < \kappa_{p_0}$ ($p_0 = k - 1$).
    pub knots: Vec<f64>,
    /// Periodic second-derivative mapping $F = \tilde{B}^{-1} \tilde{D} \in \mathbb{R}^{p_0 \times p_0}$.
    #[serde(with = "serde_mat")]
    pub f_mat: Mat<f64>,
    /// Optional sum-to-zero Householder projection $Z_c \in \mathbb{R}^{p_0 \times (p_0 - 1)}$.
    #[serde(with = "crate::utils::serde_opt_mat")]
    pub z_constraint: Option<Mat<f64>>,
}

impl FittedCyclicCubic {
    fn eval_raw(&self, x: &[f64]) -> SoResult<Mat<f64>> {
        validate_finite_slice("x", x)?;
        let n = x.len();
        let p0 = self.knots.len() - 1;
        let k0 = self.knots[0];
        let k_end = self.knots[p0];
        let period = k_end - k0;
        let mut out = Mat::zeros(n, p0);

        for (i, &xi) in x.iter().enumerate() {
            let shifted = xi - k0;
            let mut xw = k0 + shifted - period * (shifted / period).floor();
            if xw >= k_end || xw < k0 {
                xw = k0;
            }
            // Binary search for interval kappa[j] <= xw < kappa[j+1].
            let mut lo = 0usize;
            let mut hi = p0;
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if self.knots[mid] <= xw {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let j = lo.min(p0 - 1);
            let j_next = (j + 1) % p0;
            let h_j = self.knots[j + 1] - self.knots[j];
            let u = ((self.knots[j + 1] - xw) / h_j).clamp(0.0, 1.0);
            let v = 1.0 - u;
            let h2_6 = (h_j * h_j) / 6.0;
            let c_j = h2_6 * (u * u * u - u);
            let d_j = h2_6 * (v * v * v - v);

            for m in 0..p0 {
                let mut val = c_j * self.f_mat[(j, m)] + d_j * self.f_mat[(j_next, m)];
                if m == j {
                    val += u;
                }
                if m == j_next {
                    val += v;
                }
                out[(i, m)] = val;
            }
        }
        Ok(out)
    }

    fn eval_constrained(&self, x: &[f64]) -> SoResult<Mat<f64>> {
        let raw = self.eval_raw(x)?;
        match &self.z_constraint {
            Some(zc) => mat_mul(raw.as_ref(), zc.as_ref()),
            None => Ok(raw),
        }
    }
}

/// Fitted marginal entry inside a [`FittedTensorProduct`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedTensorMarginal {
    /// Fitted marginal basis (unconstrained for `te`, individually sum-to-zero constrained for `ti`).
    pub basis: Box<FittedSmoothKind>,
    /// Number of covariate columns consumed by this marginal.
    pub dim: usize,
    /// Reparameterization transform $T_r$ (`G_r^{-1}` for `te`, $\sqrt{n} R_r^{-1}$ for `ti`).
    #[serde(with = "serde_mat")]
    pub reparam: Mat<f64>,
}

/// Stateful fitted Tensor Product (`te`) or Tensor Interaction (`ti`) smooth basis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedTensorProduct {
    /// Fitted reparameterized marginals.
    pub marginals: Vec<FittedTensorMarginal>,
    /// Whether this is an interaction-only (`ti`) smooth.
    pub interaction_only: bool,
    /// Global sum-to-zero projection (`Some` for `te`, `None` for `ti`).
    #[serde(with = "crate::utils::serde_opt_mat")]
    pub z_global: Option<Mat<f64>>,
}

impl FittedTensorProduct {
    fn eval_mat(&self, x_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let total_dim: usize = self.marginals.iter().map(|m| m.dim).sum();
        if x_new.ncols() != total_dim {
            return Err(SoError::DimensionMismatch {
                context: "FittedTensorProduct::eval_mat covariate dim".to_owned(),
                expected: total_dim,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let mut col_off = 0usize;
        let mut acc: Option<Mat<f64>> = None;
        for marg in &self.marginals {
            let sub = x_new.subcols(col_off, marg.dim).map_err(map_error)?;
            col_off += marg.dim;
            let raw_m = marg.basis.eval(sub)?;
            let rep_m = mat_mul(raw_m.as_ref(), marg.reparam.as_ref())?;
            acc = Some(match acc {
                None => rep_m,
                Some(prev) => row_khatri_rao(prev.as_ref(), rep_m.as_ref())?,
            });
        }
        let tensor_raw = acc.ok_or_else(|| {
            SoError::InvalidInput("FittedTensorProduct has zero marginals".to_owned())
        })?;
        match &self.z_global {
            Some(zc) => mat_mul(tensor_raw.as_ref(), zc.as_ref()),
            None => Ok(tensor_raw),
        }
    }
}

/// Stateful fitted smooth basis variant for exact out-of-sample evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FittedSmoothKind {
    /// P-spline basis (also backs `Adaptive` primary basis).
    PSpline(FittedPSpline),
    /// Wood (2003) Thin-Plate Regression Spline basis.
    ThinPlate(FittedThinPlate),
    /// Wood (2017) Cyclic Cubic Regression Spline basis.
    CyclicCubic(FittedCyclicCubic),
    /// Tensor product (`te`) or tensor interaction (`ti`) basis.
    TensorProduct(FittedTensorProduct),
}

impl FittedSmoothKind {
    /// Evaluate the constrained basis matrix on new covariate matrix `x_new` ($n_{\text{new}} \times d_s$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or non-finite inputs.
    pub fn eval(&self, x_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        match self {
            Self::PSpline(ps) => {
                if x_new.ncols() != 1 {
                    return Err(SoError::DimensionMismatch {
                        context: "FittedPSpline::eval covariate dim".to_owned(),
                        expected: 1,
                        actual: x_new.ncols(),
                    });
                }
                let xs: Vec<f64> = (0..x_new.nrows()).map(|i| x_new[(i, 0)]).collect();
                ps.eval_constrained(&xs)
            }
            Self::ThinPlate(tp) => tp.eval_mat(x_new),
            Self::CyclicCubic(cc) => {
                if x_new.ncols() != 1 {
                    return Err(SoError::DimensionMismatch {
                        context: "FittedCyclicCubic::eval covariate dim".to_owned(),
                        expected: 1,
                        actual: x_new.ncols(),
                    });
                }
                let xs: Vec<f64> = (0..x_new.nrows()).map(|i| x_new[(i, 0)]).collect();
                cc.eval_constrained(&xs)
            }
            Self::TensorProduct(tp) => tp.eval_mat(x_new),
        }
    }
}

/// Complete fitted smooth block: stateful evaluator, training design columns, and penalty matrices.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedSmoothBlock {
    /// Human-readable smooth label.
    pub label: String,
    /// Original smooth basis specification.
    pub spec: SmoothBasis,
    /// Column indices into the smooth covariate matrix.
    pub col_indices: Vec<usize>,
    /// Stateful out-of-sample evaluator.
    pub kind: FittedSmoothKind,
    /// Number of basis columns in the model design matrix ($p_s$).
    pub n_cols: usize,
    /// One or more symmetric PSD penalty matrices ($p_s \times p_s$) associated with this smooth.
    pub penalties: Vec<Mat<f64>>,
    /// Theoretical penalty rank $r_s$ of the combined block penalty $\sum_j S_{s,j}$.
    pub penalty_rank: usize,
}

/// Fit a single smooth basis block from covariate matrix `x_cov` ($n \times d_s$), returning
/// `(design_block, fitted_block)`.
///
/// # Errors
///
/// Returns [`SoError`] if hyperparameters are invalid, covariates are non-finite, or the basis
/// cannot be constructed (e.g. fewer than `k` unique knots for TPRS).
pub fn fit_smooth_block(
    label: &str,
    basis: &SmoothBasis,
    col_indices: &[usize],
    x_cov: MatRef<'_, f64>,
    scale_penalty: bool,
) -> SoResult<(Mat<f64>, FittedSmoothBlock)> {
    validate_finite_mat("x_cov", x_cov)?;
    let n = x_cov.nrows();
    let d = x_cov.ncols();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: format!("fit_smooth_block({label})"),
            required: 2,
            actual: n,
        });
    }
    basis.validate(d)?;

    let (x_s, kind, penalties, penalty_rank) =
        build_basis_inner(basis, x_cov, None, true, scale_penalty)?;
    let n_cols = x_s.ncols();
    Ok((
        x_s,
        FittedSmoothBlock {
            label: label.to_owned(),
            spec: basis.clone(),
            col_indices: col_indices.to_vec(),
            kind,
            n_cols,
            penalties,
            penalty_rank,
        },
    ))
}

/// Fit a single smooth basis block on representative bin centers `x_cov` ($B \times d_s$) with
/// exact sample-count weights `row_weights` ($\sum_b w_b = N$) for discretized [`crate::gam::BamModel`].
pub(crate) fn fit_smooth_block_weighted(
    label: &str,
    basis: &SmoothBasis,
    col_indices: &[usize],
    x_cov: MatRef<'_, f64>,
    row_weights: &[f64],
    scale_penalty: bool,
) -> SoResult<(Mat<f64>, FittedSmoothBlock)> {
    validate_finite_mat("x_cov", x_cov)?;
    let n = x_cov.nrows();
    let d = x_cov.ncols();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: format!("fit_smooth_block_weighted({label})"),
            required: 2,
            actual: n,
        });
    }
    if row_weights.len() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("fit_smooth_block_weighted({label}) row_weights"),
            expected: n,
            actual: row_weights.len(),
        });
    }
    basis.validate(d)?;

    let (x_s, kind, penalties, penalty_rank) =
        build_basis_inner(basis, x_cov, Some(row_weights), true, scale_penalty)?;
    let n_cols = x_s.ncols();
    Ok((
        x_s,
        FittedSmoothBlock {
            label: label.to_owned(),
            spec: basis.clone(),
            col_indices: col_indices.to_vec(),
            kind,
            n_cols,
            penalties,
            penalty_rank,
        },
    ))
}

fn scale_penalty_mgcv(x_s: MatRef<'_, f64>, s_mat: &mut Mat<f64>) {
    let x_inf = mat_inf_norm(x_s);
    let s_inf = mat_inf_norm(s_mat.as_ref());
    if x_inf > 0.0 && s_inf > 0.0 && x_inf.is_finite() && s_inf.is_finite() {
        let factor = (x_inf * x_inf) / s_inf;
        for j in 0..s_mat.ncols() {
            for i in 0..s_mat.nrows() {
                s_mat[(i, j)] *= factor;
            }
        }
    }
}

fn column_means_weighted(mat: MatRef<'_, f64>, row_weights: Option<&[f64]>) -> Vec<f64> {
    let n = mat.nrows();
    let k = mat.ncols();
    let mut means = vec![0.0_f64; k];
    if let Some(w) = row_weights {
        let w_tot: f64 = w.iter().sum::<f64>().max(1e-300);
        for (j, slot) in means.iter_mut().enumerate() {
            let mut s = 0.0_f64;
            for (i, &wi) in w.iter().enumerate() {
                s += wi * mat[(i, j)];
            }
            *slot = s / w_tot;
        }
    } else {
        let nf = n as f64;
        for (j, slot) in means.iter_mut().enumerate() {
            let mut s = 0.0_f64;
            for i in 0..n {
                s += mat[(i, j)];
            }
            *slot = s / nf;
        }
    }
    means
}

/// Internal output tuple of basis construction: `(design_block, fitted_kind, penalties, rank)`.
type SmoothBasisBuildResult = (Mat<f64>, FittedSmoothKind, Vec<Mat<f64>>, usize);

/// Core recursive basis builder supporting both constrained (`absorb_sum_to_zero = true`) and
/// unconstrained (`absorb_sum_to_zero = false`, used by `te` marginals) construction.
fn build_basis_inner(
    basis: &SmoothBasis,
    x_cov: MatRef<'_, f64>,
    row_weights: Option<&[f64]>,
    absorb_sum_to_zero: bool,
    scale_penalty: bool,
) -> SoResult<SmoothBasisBuildResult> {
    match basis {
        SmoothBasis::PSpline {
            n_basis,
            degree,
            pen_order,
        } => build_pspline(
            x_cov,
            row_weights,
            *n_basis,
            *degree,
            *pen_order,
            absorb_sum_to_zero,
            scale_penalty,
        ),
        SmoothBasis::ThinPlate { k, m, max_knots } => build_thin_plate(
            x_cov,
            row_weights,
            *k,
            *m,
            *max_knots,
            absorb_sum_to_zero,
            scale_penalty,
        ),
        SmoothBasis::CyclicCubic { k } => {
            build_cyclic_cubic(x_cov, row_weights, *k, absorb_sum_to_zero, scale_penalty)
        }
        SmoothBasis::TensorProduct {
            marginals,
            interaction_only,
        } => build_tensor_product(
            x_cov,
            row_weights,
            marginals,
            *interaction_only,
            scale_penalty,
        ),
        SmoothBasis::Adaptive { k, penalty_basis_k } => {
            build_adaptive(x_cov, row_weights, *k, *penalty_basis_k, scale_penalty)
        }
    }
}

fn build_pspline(
    x_cov: MatRef<'_, f64>,
    row_weights: Option<&[f64]>,
    n_basis: usize,
    degree: usize,
    pen_order: usize,
    absorb_sum_to_zero: bool,
    scale_penalty: bool,
) -> SoResult<SmoothBasisBuildResult> {
    let n = x_cov.nrows();
    let xs: Vec<f64> = (0..n).map(|i| x_cov[(i, 0)]).collect();
    let bspline = BSplineBasis::fit(&xs, n_basis, degree, true)?;
    let raw = bspline.eval(&xs)?;
    let k = bspline.df();
    let col_means = column_means_weighted(raw.as_ref(), row_weights);
    let s_raw = diff_penalty(k, pen_order)?;
    let rank = k.saturating_sub(pen_order);

    if absorb_sum_to_zero {
        let zc = sum_to_zero_nullspace(&col_means);
        let x_s = mat_mul(raw.as_ref(), zc.as_ref())?;
        let sz = mat_mul(s_raw.as_ref(), zc.as_ref())?;
        let mut s_s = mat_mul(zc.as_ref().transpose(), sz.as_ref())?;
        symmetrize(&mut s_s)?;
        if scale_penalty {
            scale_penalty_mgcv(x_s.as_ref(), &mut s_s);
        }
        Ok((
            x_s,
            FittedSmoothKind::PSpline(FittedPSpline {
                bspline,
                col_means,
                z_constraint: Some(zc),
                pen_order,
            }),
            vec![s_s],
            rank,
        ))
    } else {
        let mut s_out = s_raw;
        if scale_penalty {
            scale_penalty_mgcv(raw.as_ref(), &mut s_out);
        }
        Ok((
            raw,
            FittedSmoothKind::PSpline(FittedPSpline {
                bspline,
                col_means,
                z_constraint: None,
                pen_order,
            }),
            vec![s_out],
            rank,
        ))
    }
}

/// Wood (2003) Thin-Plate Regression Spline with column-normalized nullspace QR (`#133 #3`),
/// deterministic randomized subspace truncation for $n_k > 4k$, and exact $O((N+n_k)k)$ prefix-sum
/// evaluation for 1D cubic TPRS.
fn build_thin_plate(
    x_cov: MatRef<'_, f64>,
    row_weights: Option<&[f64]>,
    k: usize,
    m_opt: Option<usize>,
    max_knots: usize,
    absorb_sum_to_zero: bool,
    scale_penalty: bool,
) -> SoResult<SmoothBasisBuildResult> {
    let n = x_cov.nrows();
    let d = x_cov.ncols();
    let m = m_opt.unwrap_or((d + 3) / 2);
    let c_md = tprs_green_constant(m, d)?;
    let monomials = enumerate_monomials(d, m - 1);
    let m_poly = monomials.len();
    if k <= m_poly {
        return Err(SoError::InvalidInput(format!(
            "ThinPlate requires k > M = {m_poly}, got k = {k}"
        )));
    }

    // 1. Mean centering (mgcv object$shift).
    let shift = column_means_weighted(x_cov, row_weights);
    let x_shifted = Mat::from_fn(n, d, |i, l| x_cov[(i, l)] - shift[l]);
    let mut max_abs = 0.0_f64;
    for l in 0..d {
        for i in 0..n {
            max_abs = max_abs.max(x_shifted[(i, l)].abs());
        }
    }
    let dup_tol = 1e-12 * max_abs.max(1.0);

    // 2. Deterministic deduplication & quantile-strided knot subsampling.
    let knots = if d == 1 {
        let mut vals: Vec<f64> = (0..n).map(|i| x_shifted[(i, 0)]).collect();
        vals.sort_by(f64::total_cmp);
        let mut uniq: Vec<f64> = Vec::with_capacity(n.min(max_knots.saturating_mul(2)));
        for v in vals {
            if uniq.last().is_none_or(|&prev| (v - prev).abs() > dup_tol) {
                uniq.push(v);
            }
        }
        let n_u = uniq.len();
        if n_u < k {
            return Err(SoError::InsufficientObservations {
                context: format!("ThinPlate requires at least k={k} unique covariate points"),
                required: k,
                actual: n_u,
            });
        }
        if n_u <= max_knots {
            Mat::from_fn(n_u, 1, |i, _| uniq[i])
        } else {
            let n_k = max_knots;
            Mat::from_fn(n_k, 1, |a, _| {
                let idx = (a * (n_u - 1)) / (n_k - 1);
                uniq[idx]
            })
        }
    } else {
        let mut row_order: Vec<usize> = (0..n).collect();
        row_order.sort_by(|&a, &b| {
            for l in 0..d {
                let ord = x_shifted[(a, l)].total_cmp(&x_shifted[(b, l)]);
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            a.cmp(&b)
        });
        let mut unique_rows: Vec<Vec<f64>> = Vec::with_capacity(n);
        for &idx in &row_order {
            let cur: Vec<f64> = (0..d).map(|l| x_shifted[(idx, l)]).collect();
            let is_dup = unique_rows.last().is_some_and(|prev| {
                prev.iter()
                    .zip(cur.iter())
                    .all(|(&p, &c)| (p - c).abs() <= dup_tol)
            });
            if !is_dup {
                unique_rows.push(cur);
            }
        }
        let n_u = unique_rows.len();
        if n_u < k {
            return Err(SoError::InsufficientObservations {
                context: format!("ThinPlate requires at least k={k} unique covariate points"),
                required: k,
                actual: n_u,
            });
        }
        if n_u <= max_knots {
            Mat::from_fn(n_u, d, |i, l| unique_rows[i][l])
        } else {
            let n_k = max_knots;
            Mat::from_fn(n_k, d, |a, l| {
                let idx = (a * (n_u - 1)) / (n_k - 1);
                unique_rows[idx][l]
            })
        }
    };
    let n_k = knots.nrows();

    // 3. Truncated eigendecomposition of E_K selecting top-k by |lambda|.
    let (u_k, d_k) = truncated_tprs_eig(knots.as_ref(), k, m, d, c_md)?;

    // 4. Column-normalized nullspace QR on A = U_k^T T(X_K) (catch #133 #3).
    let t_k = eval_poly_matrix(knots.as_ref(), &monomials);
    let a_raw = mat_mul(u_k.as_ref().transpose(), t_k.as_ref())?;
    let mut a_norm = Mat::zeros(k, m_poly);
    for col in 0..m_poly {
        let mut sq = 0.0_f64;
        for row in 0..k {
            let v = a_raw[(row, col)];
            sq += v * v;
        }
        let col_norm = sq.sqrt();
        if !col_norm.is_finite() || col_norm <= 1e-15 {
            return Err(SoError::SingularMatrix(format!(
                "ThinPlate polynomial nullspace column {col} has zero projection onto U_k"
            )));
        }
        for row in 0..k {
            a_norm[(row, col)] = a_raw[(row, col)] / col_norm;
        }
    }
    let z_k = ordered_q_columns(a_norm.as_ref(), m_poly..k, Some(1e-12))?;
    let k_rad = k - m_poly;
    let uk_zk = mat_mul(u_k.as_ref(), z_k.as_ref())?;

    // 5. Raw basis X_raw = [E_{train, K} (U_k Z_k), T(X_shifted)] via prefix-sum / tiled BLAS-3.
    let rad_train = eval_tprs_radial_mul(
        x_shifted.as_ref(),
        knots.as_ref(),
        uk_zk.as_ref(),
        m,
        d,
        c_md,
    )?;
    let t_train = eval_poly_matrix(x_shifted.as_ref(), &monomials);
    let mut x_raw = Mat::zeros(n, k);
    for j in 0..k_rad {
        for i in 0..n {
            x_raw[(i, j)] = rad_train[(i, j)];
        }
    }
    for j in 0..m_poly {
        for i in 0..n {
            x_raw[(i, k_rad + j)] = t_train[(i, j)];
        }
    }

    // S_11 = nearest_psd(Z_k^T D_k Z_k, 0.0).
    let dz = Mat::from_fn(k, k_rad, |i, j| d_k[i] * z_k[(i, j)]);
    let mut zdz = mat_mul(z_k.as_ref().transpose(), dz.as_ref())?;
    symmetrize(&mut zdz)?;
    let s_11 = SymEigSolver::factor(zdz.as_ref())?.nearest_psd(0.0)?;
    let mut s_raw = Mat::zeros(k, k);
    for j in 0..k_rad {
        for i in 0..k_rad {
            s_raw[(i, j)] = s_11[(i, j)];
        }
    }
    symmetrize(&mut s_raw)?;

    let rank = k_rad;
    if absorb_sum_to_zero {
        let means = column_means_weighted(x_raw.as_ref(), row_weights);
        let zc = sum_to_zero_nullspace(&means);
        let x_s = mat_mul(x_raw.as_ref(), zc.as_ref())?;
        let sz = mat_mul(s_raw.as_ref(), zc.as_ref())?;
        let mut s_s = mat_mul(zc.as_ref().transpose(), sz.as_ref())?;
        symmetrize(&mut s_s)?;
        if scale_penalty {
            scale_penalty_mgcv(x_s.as_ref(), &mut s_s);
        }
        let zc_rad = zc.as_ref().subrows(0, k_rad).map_err(map_error)?;
        let zc_poly = zc.as_ref().subrows(k_rad, m_poly).map_err(map_error)?;
        let w_k = mat_mul(uk_zk.as_ref(), zc_rad)?;
        let w_t = zc_poly.to_owned_mat();
        Ok((
            x_s,
            FittedSmoothKind::ThinPlate(FittedThinPlate {
                d,
                m,
                c_md,
                shift,
                knots,
                monomials,
                w_k,
                w_t,
            }),
            vec![s_s],
            rank,
        ))
    } else {
        let mut s_out = s_raw;
        if scale_penalty {
            scale_penalty_mgcv(x_raw.as_ref(), &mut s_out);
        }
        let mut w_k = Mat::zeros(n_k, k);
        for j in 0..k_rad {
            for i in 0..n_k {
                w_k[(i, j)] = uk_zk[(i, j)];
            }
        }
        let mut w_t = Mat::zeros(m_poly, k);
        for j in 0..m_poly {
            w_t[(j, k_rad + j)] = 1.0;
        }
        Ok((
            x_raw,
            FittedSmoothKind::ThinPlate(FittedThinPlate {
                d,
                m,
                c_md,
                shift,
                knots,
                monomials,
                w_k,
                w_t,
            }),
            vec![s_out],
            rank,
        ))
    }
}

/// Wood (2017 §5.3.2) Cyclic Cubic Regression Spline (`cc`).
fn build_cyclic_cubic(
    x_cov: MatRef<'_, f64>,
    row_weights: Option<&[f64]>,
    k: usize,
    absorb_sum_to_zero: bool,
    scale_penalty: bool,
) -> SoResult<SmoothBasisBuildResult> {
    let n = x_cov.nrows();
    let xs: Vec<f64> = (0..n).map(|i| x_cov[(i, 0)]).collect();
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    for &v in &xs {
        x_min = x_min.min(v);
        x_max = x_max.max(v);
    }
    let span = x_max - x_min;
    if !span.is_finite() || span <= 0.0 {
        return Err(SoError::InvalidInput(
            "CyclicCubic covariate must have strictly positive range".to_owned(),
        ));
    }
    let p0 = k - 1;
    let mut knots = Vec::with_capacity(k);
    knots.push(x_min);
    for j in 1..p0 {
        knots.push(quantile_type7(&xs, (j as f64) / (p0 as f64))?);
    }
    knots.push(x_max);

    let min_gap = 1e-12 * span;
    let strict_inc = knots.windows(2).all(|w| w[1] - w[0] > min_gap);
    if !strict_inc {
        for (j, slot) in knots.iter_mut().enumerate() {
            *slot = x_min + span * (j as f64) / (p0 as f64);
        }
    }

    let h: Vec<f64> = knots.windows(2).map(|w| w[1] - w[0]).collect();
    let mut b_tilde = Mat::zeros(p0, p0);
    let mut d_tilde = Mat::zeros(p0, p0);
    for j in 0..p0 {
        let j_prev = (j + p0 - 1) % p0;
        let j_next = (j + 1) % p0;
        b_tilde[(j, j)] = (h[j_prev] + h[j]) / 3.0;
        b_tilde[(j, j_prev)] += h[j_prev] / 6.0;
        b_tilde[(j, j_next)] += h[j] / 6.0;

        d_tilde[(j, j)] = -(1.0 / h[j_prev] + 1.0 / h[j]);
        d_tilde[(j, j_prev)] += 1.0 / h[j_prev];
        d_tilde[(j, j_next)] += 1.0 / h[j];
    }
    symmetrize(&mut b_tilde)?;
    let chol_b = CholeskySolver::factor(b_tilde.as_ref())?;
    let f_mat = chol_b.solve_mat(d_tilde.as_ref())?;
    let mut s_raw = mat_mul(d_tilde.as_ref().transpose(), f_mat.as_ref())?;
    symmetrize(&mut s_raw)?;

    let cc_raw = FittedCyclicCubic {
        knots,
        f_mat,
        z_constraint: None,
    };
    let x_raw = cc_raw.eval_raw(&xs)?;
    let rank = p0 - 1;

    if absorb_sum_to_zero {
        let means = column_means_weighted(x_raw.as_ref(), row_weights);
        let zc = sum_to_zero_nullspace(&means);
        let x_s = mat_mul(x_raw.as_ref(), zc.as_ref())?;
        let sz = mat_mul(s_raw.as_ref(), zc.as_ref())?;
        let mut s_s = mat_mul(zc.as_ref().transpose(), sz.as_ref())?;
        symmetrize(&mut s_s)?;
        if scale_penalty {
            scale_penalty_mgcv(x_s.as_ref(), &mut s_s);
        }
        let cc = FittedCyclicCubic {
            knots: cc_raw.knots,
            f_mat: cc_raw.f_mat,
            z_constraint: Some(zc),
        };
        Ok((x_s, FittedSmoothKind::CyclicCubic(cc), vec![s_s], rank))
    } else {
        let mut s_out = s_raw;
        if scale_penalty {
            scale_penalty_mgcv(x_raw.as_ref(), &mut s_out);
        }
        Ok((
            x_raw,
            FittedSmoothKind::CyclicCubic(cc_raw),
            vec![s_out],
            rank,
        ))
    }
}

/// Compute $T_r = \sqrt{n} R_r^{-1}$ such that $\tilde{X} = X T_r$ satisfies
/// $\frac{1}{n} \tilde{X}^\top \tilde{X} = I_m$ (using thin SVD for guaranteed conditioning).
fn orthonormalize_marginal(x_m: MatRef<'_, f64>) -> SoResult<(Mat<f64>, Mat<f64>)> {
    let n = x_m.nrows();
    let m = x_m.ncols();
    let sqrt_n = (n as f64).sqrt();
    let svd = SvdSolver::factor_thin(x_m)?;
    let svals = svd.singular_values();
    let smax = svals.first().copied().unwrap_or(0.0);
    if smax <= 1e-14 {
        return Err(SoError::SingularMatrix(
            "tensor marginal basis has zero rank".to_owned(),
        ));
    }
    let u = svd.u();
    let v = svd.v();
    let mut t_mat = Mat::zeros(m, m);
    for col in 0..m {
        let inv_s = if svals[col] > 1e-12 * smax {
            sqrt_n / svals[col]
        } else {
            return Err(SoError::SingularMatrix(format!(
                "tensor marginal basis is rank-deficient at singular value {col} ({:.3e})",
                svals[col]
            )));
        };
        for row in 0..m {
            t_mat[(row, col)] = v[(row, col)] * inv_s;
        }
    }
    let x_tilde = Mat::from_fn(n, m, |i, j| sqrt_n * u[(i, j)]);
    Ok((x_tilde, t_mat))
}

/// Compute `mgcv` `np = TRUE` marginal reparameterization for `te`.
fn reparam_te_marginal(
    marg_basis: &SmoothBasis,
    fitted_kind: &FittedSmoothKind,
    x_sub: MatRef<'_, f64>,
    x_raw: MatRef<'_, f64>,
) -> SoResult<(Mat<f64>, Mat<f64>)> {
    let d_r = x_sub.ncols();
    let m_r = x_raw.ncols();
    if d_r == 1 {
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        for i in 0..x_sub.nrows() {
            let v = x_sub[(i, 0)];
            x_min = x_min.min(v);
            x_max = x_max.max(v);
        }
        let span = x_max - x_min;
        if span > 0.0 {
            let is_cc = matches!(marg_basis, SmoothBasis::CyclicCubic { .. });
            let grid = Mat::from_fn(m_r, 1, |i, _| {
                if is_cc {
                    x_min + span * (i as f64) / (m_r as f64)
                } else if m_r > 1 {
                    x_min + span * (i as f64) / ((m_r - 1) as f64)
                } else {
                    x_min
                }
            });
            if let Ok(g_mat) = fitted_kind.eval(grid.as_ref())
                && let Ok(lu) = EquilibratedLu::factor(g_mat.as_ref())
                && let Ok(g_inv) = lu.inverse()
                && g_inv
                    .try_as_col_major_slice()
                    .is_none_or(|s| s.iter().all(|v| v.is_finite()))
            {
                let x_tilde = mat_mul(x_raw, g_inv.as_ref())?;
                return Ok((x_tilde, g_inv));
            }
        }
    }
    orthonormalize_marginal(x_raw)
}

/// Tensor product (`te`) and tensor interaction (`ti`) construction (`#131 §1.3`).
fn build_tensor_product(
    x_cov: MatRef<'_, f64>,
    row_weights: Option<&[f64]>,
    marginals: &[SmoothBasis],
    interaction_only: bool,
    scale_penalty: bool,
) -> SoResult<SmoothBasisBuildResult> {
    let total_d = x_cov.ncols();
    let d_count = marginals.len();
    let mut col_off = 0usize;
    let mut x_tildes: Vec<Mat<f64>> = Vec::with_capacity(d_count);
    let mut s_tildes: Vec<Mat<f64>> = Vec::with_capacity(d_count);
    let mut fitted_marginals: Vec<FittedTensorMarginal> = Vec::with_capacity(d_count);
    let mut widths: Vec<usize> = Vec::with_capacity(d_count);

    for (r, marg) in marginals.iter().enumerate() {
        let m_dim = if r + 1 == d_count {
            total_d - col_off
        } else {
            1
        };
        let x_sub = x_cov.subcols(col_off, m_dim).map_err(map_error)?;
        col_off += m_dim;

        // `ti` absorbs sum-to-zero per marginal BEFORE tensoring; `te` keeps marginals unconstrained.
        let (x_m, kind_m, pens_m, _) =
            build_basis_inner(marg, x_sub, row_weights, interaction_only, false)?;
        let s_m = pens_m.into_iter().next().ok_or_else(|| {
            SoError::InvalidInput("tensor marginal produced zero penalty matrices".to_owned())
        })?;

        let (x_tilde, t_r) = if interaction_only {
            orthonormalize_marginal(x_m.as_ref())?
        } else {
            reparam_te_marginal(marg, &kind_m, x_sub, x_m.as_ref())?
        };
        let st = mat_mul(s_m.as_ref(), t_r.as_ref())?;
        let mut s_tilde = mat_mul(t_r.as_ref().transpose(), st.as_ref())?;
        symmetrize(&mut s_tilde)?;
        let s_norm = mat_inf_norm(s_tilde.as_ref());
        if s_norm > 0.0 && s_norm.is_finite() {
            for j in 0..s_tilde.ncols() {
                for i in 0..s_tilde.nrows() {
                    s_tilde[(i, j)] /= s_norm;
                }
            }
        }

        widths.push(x_tilde.ncols());
        x_tildes.push(x_tilde);
        s_tildes.push(s_tilde);
        fitted_marginals.push(FittedTensorMarginal {
            basis: Box::new(kind_m),
            dim: m_dim,
            reparam: t_r,
        });
    }

    // Form row-wise Khatri-Rao box product across all marginals.
    let mut x_tensor = x_tildes[0].clone();
    for x_m in &x_tildes[1..] {
        x_tensor = row_khatri_rao(x_tensor.as_ref(), x_m.as_ref())?;
    }

    // Form Kronecker penalty matrices S_raw,r = I_{m1} (x) ... (x) S_tilde^(r) (x) ... (x) I_{mD}.
    let mut s_raws: Vec<Mat<f64>> = Vec::with_capacity(d_count);
    for (r, s_tilde_r) in s_tildes.iter().enumerate() {
        let mut acc: Option<Mat<f64>> = None;
        for (j, &w_j) in widths.iter().enumerate() {
            let factor = if j == r {
                s_tilde_r.clone()
            } else {
                Mat::from_fn(w_j, w_j, |a, b| if a == b { 1.0 } else { 0.0 })
            };
            acc = Some(match acc {
                None => factor,
                Some(prev) => kronecker(prev.as_ref(), factor.as_ref())?,
            });
        }
        let mut sr = acc.ok_or_else(|| {
            SoError::InvalidInput("empty Kronecker penalty accumulation".to_owned())
        })?;
        symmetrize(&mut sr)?;
        s_raws.push(sr);
    }

    let (x_s, z_global, penalties) = if interaction_only {
        // `ti`: NO post-tensor global sum-to-zero reduction (exact ANOVA orthogonality).
        let mut pens = s_raws;
        if scale_penalty {
            for p_mat in &mut pens {
                scale_penalty_mgcv(x_tensor.as_ref(), p_mat);
            }
        }
        (x_tensor, None, pens)
    } else {
        // `te`: absorb ONE global sum-to-zero constraint.
        let means = column_means_weighted(x_tensor.as_ref(), row_weights);
        let zc = sum_to_zero_nullspace(&means);
        let x_proj = mat_mul(x_tensor.as_ref(), zc.as_ref())?;
        let mut pens = Vec::with_capacity(d_count);
        for s_r in &s_raws {
            let sz = mat_mul(s_r.as_ref(), zc.as_ref())?;
            let mut sp = mat_mul(zc.as_ref().transpose(), sz.as_ref())?;
            symmetrize(&mut sp)?;
            if scale_penalty {
                scale_penalty_mgcv(x_proj.as_ref(), &mut sp);
            }
            pens.push(sp);
        }
        (x_proj, Some(zc), pens)
    };

    let rank = combined_penalty_rank(&penalties)?;
    let kind = FittedSmoothKind::TensorProduct(FittedTensorProduct {
        marginals: fitted_marginals,
        interaction_only,
        z_global,
    });
    Ok((x_s, kind, penalties, rank))
}

/// Spatially adaptive smooth (`ad`, `#131 §1.4`).
fn build_adaptive(
    x_cov: MatRef<'_, f64>,
    row_weights: Option<&[f64]>,
    k: usize,
    penalty_basis_k: usize,
    scale_penalty: bool,
) -> SoResult<SmoothBasisBuildResult> {
    let n = x_cov.nrows();
    let xs: Vec<f64> = (0..n).map(|i| x_cov[(i, 0)]).collect();
    let bspline = BSplineBasis::fit(&xs, k, 3, true)?;
    let raw = bspline.eval(&xs)?;
    let df = bspline.df();
    let col_means = column_means_weighted(raw.as_ref(), row_weights);
    let zc = sum_to_zero_nullspace(&col_means);
    let x_s = mat_mul(raw.as_ref(), zc.as_ref())?;

    let d2 = diff_matrix(df, 2);
    let n_diff = d2.nrows();
    let u_grid: Vec<f64> = (0..n_diff)
        .map(|r| {
            if n_diff > 1 {
                (r as f64) / ((n_diff - 1) as f64)
            } else {
                0.5
            }
        })
        .collect();
    let pen_deg = (penalty_basis_k - 1).min(3);
    let p_basis = BSplineBasis::fit(&u_grid, penalty_basis_k, pen_deg, true)?;
    let p_mat = p_basis.eval(&u_grid)?;
    let m_pen = p_mat.ncols();

    let mut penalties = Vec::with_capacity(m_pen);
    for l in 0..m_pen {
        // S_raw,l = D2^T diag(P[:, l]) D2.
        let wd2 = Mat::from_fn(n_diff, df, |r, c| p_mat[(r, l)].max(0.0) * d2[(r, c)]);
        let mut s_raw = mat_mul(d2.as_ref().transpose(), wd2.as_ref())?;
        symmetrize(&mut s_raw)?;
        let sz = mat_mul(s_raw.as_ref(), zc.as_ref())?;
        let mut s_s = mat_mul(zc.as_ref().transpose(), sz.as_ref())?;
        symmetrize(&mut s_s)?;
        if scale_penalty {
            scale_penalty_mgcv(x_s.as_ref(), &mut s_s);
        }
        penalties.push(s_s);
    }

    let rank = combined_penalty_rank(&penalties)?;
    let kind = FittedSmoothKind::PSpline(FittedPSpline {
        bspline,
        col_means,
        z_constraint: Some(zc),
        pen_order: 2,
    });
    Ok((x_s, kind, penalties, rank))
}

/// Compute numerical rank of the combined block penalty $\bar{S} = \sum_j S_j / \|S_j\|_F$.
pub(crate) fn combined_penalty_rank(penalties: &[Mat<f64>]) -> SoResult<usize> {
    let Some(first) = penalties.first() else {
        return Ok(0);
    };
    let p_s = first.nrows();
    if p_s == 0 {
        return Ok(0);
    }
    let mut s_bar = Mat::zeros(p_s, p_s);
    for s in penalties {
        let f_norm = so_linalg::frobenius_norm(s.as_ref())?;
        if f_norm > 0.0 && f_norm.is_finite() {
            for j in 0..p_s {
                for i in 0..p_s {
                    s_bar[(i, j)] += s[(i, j)] / f_norm;
                }
            }
        }
    }
    symmetrize(&mut s_bar)?;
    let eig = SymEigSolver::factor(s_bar.as_ref())?;
    let vals = eig.eigenvalues();
    let max_ev = vals.last().copied().unwrap_or(0.0);
    if max_ev <= 0.0 {
        return Ok(0);
    }
    let tol = (p_s as f64) * 1e-11 * max_ev;
    Ok(vals.iter().filter(|&&v| v > tol).count())
}
