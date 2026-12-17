//! Non-smooth convex optimization: Coordinate Descent for weighted ElasticNet with
//! Tibshirani sequential strong rules and warm-start regularization paths, plus
//! Beck–Teboulle FISTA with O'Donoghue–Candès adaptive restart and exact Duchi
//! $O(p \log p)$ simplex projection.

use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, validate_finite_slice, validate_non_negative, validate_positive,
    validate_probability,
};
use so_linalg::{Mat, MatRef, Par, SymEigSolver, validate_finite_mat};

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

struct ElasticNetProblem<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    w_tilde: Vec<f64>,
    a_diag: Vec<f64>,
    gamma: Vec<f64>,
    config: &'a CoordinateDescentConfig,
}

struct ElasticNetState {
    intercept: f64,
    coef: Vec<f64>,
    resid: Vec<f64>,
}

fn prepare_elastic_net<'a>(
    x: MatRef<'a, f64>,
    y: &'a [f64],
    weights: Option<&[f64]>,
    config: &'a CoordinateDescentConfig,
) -> SoResult<ElasticNetProblem<'a>> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "ElasticNet: design matrix must be non-empty, got {n}x{p}"
        )));
    }
    validate_finite_mat("x", x)?;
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
        Some(w) => {
            if w.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "ElasticNet weights".to_owned(),
                    expected: n,
                    actual: w.len(),
                });
            }
            validate_finite_slice("weights", w)?;
            let mut total = 0.0_f64;
            for (idx, &wi) in w.iter().enumerate() {
                if wi < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "ElasticNet: weight at index {idx} is negative ({wi})"
                    )));
                }
                total += wi;
            }
            if total <= 0.0 || !total.is_finite() {
                return Err(SoError::InvalidInput(
                    "ElasticNet: sum of weights must be strictly positive".to_owned(),
                ));
            }
            w.iter().map(|&wi| wi / total).collect()
        }
        None => vec![1.0 / (n as f64); n],
    };

    let mut a_diag = vec![0.0_f64; p];
    for (j, slot) in a_diag.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        for (i, &wi) in w_tilde.iter().enumerate() {
            let xij = x[(i, j)];
            sum += wi * xij * xij;
        }
        *slot = sum;
    }

    let gamma = config
        .penalty_factors
        .clone()
        .unwrap_or_else(|| vec![1.0_f64; p]);

    Ok(ElasticNetProblem {
        x,
        y,
        w_tilde,
        a_diag,
        gamma,
        config,
    })
}

fn recompute_residual(prob: &ElasticNetProblem<'_>, state: &mut ElasticNetState) {
    let p = prob.x.ncols();
    for (i, (r, &yi)) in state.resid.iter_mut().zip(prob.y.iter()).enumerate() {
        let mut pred = state.intercept;
        for (j, &bj) in state.coef.iter().enumerate().take(p) {
            if bj != 0.0 {
                pred += prob.x[(i, j)] * bj;
            }
        }
        *r = yi - pred;
    }
}

fn compute_objective(prob: &ElasticNetProblem<'_>, state: &ElasticNetState, lambda: f64) -> f64 {
    let mse: f64 = prob
        .w_tilde
        .iter()
        .zip(state.resid.iter())
        .map(|(&w, &r)| 0.5 * w * r * r)
        .sum();
    let alpha = prob.config.alpha;
    let mut pen = 0.0_f64;
    for (&bj, &gj) in state.coef.iter().zip(prob.gamma.iter()) {
        pen += lambda * gj * (alpha * bj.abs() + 0.5 * (1.0 - alpha) * bj * bj);
    }
    mse + pen
}

fn coordinate_step(
    prob: &ElasticNetProblem<'_>,
    state: &mut ElasticNetState,
    j: usize,
    lambda: f64,
) -> f64 {
    let n = prob.x.nrows();
    let mut corr = 0.0_f64;
    for i in 0..n {
        corr += prob.w_tilde[i] * prob.x[(i, j)] * state.resid[i];
    }
    let old = state.coef[j];
    let z = corr + prob.a_diag[j] * old;

    let l1 = lambda * prob.config.alpha * prob.gamma[j];
    let l2 = lambda * (1.0 - prob.config.alpha) * prob.gamma[j];
    let denom = prob.a_diag[j] + l2;
    let new_val = if denom > 0.0 {
        soft_threshold(z, l1, prob.config.non_negative) / denom
    } else {
        0.0
    };

    let delta = new_val - old;
    if delta != 0.0 {
        state.coef[j] = new_val;
        for i in 0..n {
            state.resid[i] -= delta * prob.x[(i, j)];
        }
    }
    delta
}

fn intercept_step(prob: &ElasticNetProblem<'_>, state: &mut ElasticNetState) -> f64 {
    if !prob.config.fit_intercept {
        return 0.0;
    }
    let delta: f64 = prob
        .w_tilde
        .iter()
        .zip(state.resid.iter())
        .map(|(&w, &r)| w * r)
        .sum();
    if delta != 0.0 {
        state.intercept += delta;
        for r in &mut state.resid {
            *r -= delta;
        }
    }
    delta
}

/// Evaluate exact subgradient KKT violation across all $p$ coordinates (and intercept),
/// collecting any features violating `tol`.
fn check_kkt_all(
    prob: &ElasticNetProblem<'_>,
    state: &ElasticNetState,
    lambda: f64,
    violators: &mut Vec<usize>,
) -> f64 {
    let n = prob.x.nrows();
    let p = prob.x.ncols();
    let alpha = prob.config.alpha;
    let tol = prob.config.tol;

    violators.clear();
    let mut max_viol = 0.0_f64;

    if prob.config.fit_intercept {
        let g0: f64 = prob
            .w_tilde
            .iter()
            .zip(state.resid.iter())
            .map(|(&w, &r)| w * r)
            .sum();
        max_viol = max_viol.max(g0.abs());
    }

    for j in 0..p {
        let mut grad_loss = 0.0_f64;
        for i in 0..n {
            grad_loss -= prob.w_tilde[i] * prob.x[(i, j)] * state.resid[i];
        }
        let bj = state.coef[j];
        let l1 = lambda * alpha * prob.gamma[j];
        let l2 = lambda * (1.0 - alpha) * prob.gamma[j];
        let g_smooth = grad_loss + l2 * bj;

        let viol = if prob.config.non_negative {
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

        if viol > max_viol {
            max_viol = viol;
        }
        if viol > tol {
            violators.push(j);
        }
    }
    max_viol
}

/// Solve ElasticNet at a single `lambda` with Tibshirani sequential strong rules,
/// active-set cycling, and full-coordinate KKT verification.
fn solve_single_lambda(
    prob: &ElasticNetProblem<'_>,
    state: &mut ElasticNetState,
    lambda: f64,
    lambda_prev: Option<f64>,
) -> (f64, usize, bool) {
    let n = prob.x.nrows();
    let p = prob.x.ncols();
    let alpha = prob.config.alpha;
    let tol = prob.config.tol;
    let max_iter = prob.config.max_iter;

    // Initialize Tibshirani (2012) sequential strong set S
    let mut in_strong = vec![false; p];
    let mut in_active = vec![false; p];
    let mut strong_set: Vec<usize> = Vec::with_capacity(p);
    let mut active_set: Vec<usize> = Vec::with_capacity(p);

    if let Some(lam_prev) = lambda_prev
        && alpha > 0.0
        && lam_prev >= lambda
    {
        let thresh_base = alpha * (2.0 * lambda - lam_prev);
        for j in 0..p {
            let active_now = state.coef[j] != 0.0;
            let mut corr = 0.0_f64;
            for i in 0..n {
                corr += prob.w_tilde[i] * prob.x[(i, j)] * state.resid[i];
            }
            let score = if prob.config.non_negative {
                corr
            } else {
                corr.abs()
            };
            if active_now || score >= prob.gamma[j] * thresh_base {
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
            if state.coef[j] != 0.0 {
                in_active[j] = true;
                active_set.push(j);
            }
        }
    }

    let mut iterations = 0usize;
    let mut violators = Vec::new();
    let inner_tol = (tol * 0.1).max(1e-15);

    while iterations < max_iter {
        // 1. Cycle over active set until stabilized
        while iterations < max_iter && !active_set.is_empty() {
            iterations += 1;
            let mut max_change = intercept_step(prob, state).abs();
            for &j in &active_set {
                let d = coordinate_step(prob, state, j, lambda);
                let l2 = lambda * (1.0 - alpha) * prob.gamma[j];
                let scaled = d.abs() * (prob.a_diag[j] + l2).max(1.0);
                if scaled > max_change {
                    max_change = scaled;
                }
            }
            if max_change <= inner_tol {
                break;
            }
        }

        // 2. Sweep remaining features in strong set S
        if iterations < max_iter {
            iterations += 1;
            let mut any_new_active = intercept_step(prob, state).abs() > inner_tol;
            for &j in &strong_set {
                let d = coordinate_step(prob, state, j, lambda);
                if d != 0.0 {
                    if !in_active[j] && state.coef[j] != 0.0 {
                        in_active[j] = true;
                        active_set.push(j);
                    }
                    let l2 = lambda * (1.0 - alpha) * prob.gamma[j];
                    if d.abs() * (prob.a_diag[j] + l2).max(1.0) > inner_tol {
                        any_new_active = true;
                    }
                }
            }
            if any_new_active {
                continue;
            }
        }

        // 3. Recompute exact residual (eliminating rank-1 drift) and verify global KKT
        recompute_residual(prob, state);
        let max_viol = check_kkt_all(prob, state, lambda, &mut violators);
        if max_viol <= tol {
            return (max_viol, iterations, true);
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
        // If intercept alone violated or active_set empty, perform one more pass
        if !added && active_set.is_empty() {
            for (j, slot) in in_active.iter_mut().enumerate().take(p) {
                if !*slot {
                    *slot = true;
                    active_set.push(j);
                }
            }
        }
    }

    recompute_residual(prob, state);
    let max_viol = check_kkt_all(prob, state, lambda, &mut violators);
    (max_viol, iterations, max_viol <= tol)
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
    let prob = prepare_elastic_net(x, y, weights, config)?;
    let y_bar = if config.fit_intercept {
        prob.w_tilde
            .iter()
            .zip(y.iter())
            .map(|(&w, &yi)| w * yi)
            .sum()
    } else {
        0.0
    };
    let n = x.nrows();
    let p = x.ncols();
    let alpha_eff = if config.alpha > 0.0 {
        config.alpha
    } else {
        1e-3
    };

    let mut lam_max = 0.0_f64;
    for j in 0..p {
        let gj = prob.gamma[j];
        if gj <= 0.0 {
            continue;
        }
        let mut corr = 0.0_f64;
        for i in 0..n {
            corr += prob.w_tilde[i] * x[(i, j)] * (y[i] - y_bar);
        }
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
    let prob = prepare_elastic_net(x, y, weights, config)?;

    let intercept0 = if config.fit_intercept {
        prob.w_tilde
            .iter()
            .zip(y.iter())
            .map(|(&w, &yi)| w * yi)
            .sum()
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
        solve_single_lambda(&prob, &mut state, lambda, None);
    let objective = compute_objective(&prob, &state, lambda);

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

    let prob = prepare_elastic_net(x, y, weights, config)?;
    let intercept0 = if config.fit_intercept {
        prob.w_tilde
            .iter()
            .zip(y.iter())
            .map(|(&w, &yi)| w * yi)
            .sum()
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
        let (kkt, iters, conv) = solve_single_lambda(&prob, &mut state, lam, lam_prev);
        let obj = compute_objective(&prob, &state, lam);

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

    let mut g_max = 0.0_f64;
    for i in 0..p {
        for j in 0..p {
            g_max = g_max.max(xtx_uncentered[(i, j)].abs());
        }
    }
    let asym_tol = 1e-8 * g_max;
    let mut g_c = Mat::<f64>::zeros(p, p);
    for i in 0..p {
        g_c[(i, i)] = xtx_uncentered[(i, i)] - sum_x[i] * x_mean[i];
        for j in (i + 1)..p {
            let gij = xtx_uncentered[(i, j)];
            let gji = xtx_uncentered[(j, i)];
            if (gij - gji).abs() > asym_tol {
                return Err(SoError::InvalidInput(format!(
                    "center_gram_sufficient_stats: xtx_uncentered is not symmetric at ({i}, {j}) (diff={:.3e})",
                    (gij - gji).abs()
                )));
            }
            let centered = 0.5 * (gij + gji) - sum_x[i] * x_mean[j];
            g_c[(i, j)] = centered;
            g_c[(j, i)] = centered;
        }
    }
    let c_c: Vec<f64> = xty_uncentered
        .iter()
        .zip(sum_x.iter())
        .map(|(&xy, &sx)| xy - sx * y_mean)
        .collect();

    if !g_c.as_ref().is_all_finite() || c_c.iter().any(|v| !v.is_finite()) {
        return Err(SoError::NumericalInstability(
            "center_gram_sufficient_stats: centered sufficient statistics overflowed".to_owned(),
        ));
    }
    Ok((g_c, c_c, x_mean, y_mean))
}

#[inline]
fn exact_pow2_scale_optim(v: f64) -> f64 {
    debug_assert!(v.is_finite() && v > 0.0);
    if v >= f64::MIN_POSITIVE {
        f64::from_bits(v.to_bits() & 0x7ff0_0000_0000_0000)
    } else {
        let bits = v.to_bits();
        let highest_bit = 63 - bits.leading_zeros();
        f64::from_bits(1_u64 << highest_bit)
    }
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
        let mut g_max = 0.0_f64;
        for i in 0..p {
            for j in 0..p {
                g_max = g_max.max(self.xtx[(i, j)].abs());
            }
        }
        if g_max == 0.0 {
            return Ok(ValidatedGram {
                g_psd: Mat::zeros(p, p),
                eigenvalues: vec![0.0_f64; p],
                eigenvectors: Mat::identity(p, p),
            });
        }

        let asym_tol = 1e-8 * g_max;
        let huge_scale = g_max > 1.0e300;
        let mut g_sym = Mat::<f64>::zeros(p, p);
        let mut d_max = f64::NEG_INFINITY;
        for i in 0..p {
            let gii = self.xtx[(i, i)];
            g_sym[(i, i)] = gii;
            d_max = d_max.max(gii);
            for j in (i + 1)..p {
                let gij = self.xtx[(i, j)];
                let gji = self.xtx[(j, i)];
                let (is_asym, diff_disp, avg) = if huge_scale {
                    let half_diff = (0.5 * gij - 0.5 * gji).abs();
                    let avg = if gij == gji {
                        gij
                    } else {
                        0.5 * gij + 0.5 * gji
                    };
                    (half_diff > 0.5 * asym_tol, 2.0 * half_diff, avg)
                } else {
                    let diff = (gij - gji).abs();
                    let avg = if gij == gji { gij } else { 0.5 * (gij + gji) };
                    (diff > asym_tol, diff, avg)
                };
                if is_asym {
                    return Err(SoError::InvalidInput(format!(
                        "Gram matrix xtx is not symmetric at ({i}, {j}) (diff={diff_disp:.3e} > tol={asym_tol:.3e})"
                    )));
                }
                g_sym[(i, j)] = avg;
                g_sym[(j, i)] = avg;
            }
        }

        let d_ref = if d_max > 0.0 { d_max } else { g_max };
        let s_d = if !(1.0e-150..=1.0e150).contains(&d_ref) {
            exact_pow2_scale_optim(d_ref)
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
            exact_pow2_scale_optim(lam_ref)
        } else {
            1.0
        };
        if (lam_min / s_lam) < -1e-8 * (lam_ref / s_lam) {
            return Err(SoError::NumericalInstability(format!(
                "Gram matrix xtx is indefinite (min_eig={lam_min:.3e}, max_eig={lam_max:.3e})"
            )));
        }

        let eigenvalues: Vec<f64> = evals.iter().map(|&ev| ev.max(0.0)).collect();
        let eigenvectors = eig.eigenvectors().to_owned();
        let g_psd = if lam_min < 0.0 {
            eig.nearest_psd(0.0)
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
    let mut g_max = 0.0_f64;
    for j in 0..p {
        for i in 0..p {
            g_max = g_max.max(validated.g_psd[(i, j)].abs());
        }
    }
    let (a_mat, s_a) = if g_max == 0.0 {
        (Mat::<f64>::zeros(p, p), 1.0)
    } else {
        let a_max_est = g_max / nf;
        if (0.5..=2.0).contains(&a_max_est) {
            (Mat::from_fn(p, p, |i, j| validated.g_psd[(i, j)] / nf), 1.0)
        } else if a_max_est >= f64::MIN_POSITIVE {
            let sa = exact_pow2_scale_optim(a_max_est);
            let mat = Mat::from_fn(p, p, |i, j| (validated.g_psd[(i, j)] / sa) / nf);
            (mat, sa)
        } else {
            // Subnormal-safe scaling: divide by power-of-two g-scale before dividing by n.
            let sg = exact_pow2_scale_optim(g_max);
            let n_p2 = exact_pow2_scale_optim(nf);
            let sa = sg / n_p2;
            let n_ratio = n_p2 / nf;
            let mat = Mat::from_fn(p, p, |i, j| (validated.g_psd[(i, j)] / sg) * n_ratio);
            (mat, if sa > 0.0 { sa } else { 1.0 })
        }
    };
    let a_diag: Vec<f64> = (0..p).map(|j| a_mat[(j, j)].max(0.0)).collect();

    let c_max = gram.xty.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let (b_vec, s_b) = if c_max == 0.0 {
        (vec![0.0_f64; p], 1.0)
    } else {
        let b_max_est = c_max / nf;
        if (0.5..=2.0).contains(&b_max_est) {
            (gram.xty.iter().map(|&v| v / nf).collect(), 1.0)
        } else if b_max_est >= f64::MIN_POSITIVE {
            let sb = exact_pow2_scale_optim(b_max_est);
            (gram.xty.iter().map(|&v| (v / sb) / nf).collect(), sb)
        } else {
            let sc = exact_pow2_scale_optim(c_max);
            let n_p2 = exact_pow2_scale_optim(nf);
            let sb = sc / n_p2;
            let n_ratio = n_p2 / nf;
            (
                gram.xty.iter().map(|&v| (v / sc) * n_ratio).collect(),
                if sb > 0.0 { sb } else { 1.0 },
            )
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

#[inline]
fn recompute_gram_grad(prob: &GramElasticNetProblem<'_>, coef: &[f64], g_loss: &mut [f64]) {
    let p = coef.len();
    for (k, slot) in g_loss.iter_mut().enumerate().take(p) {
        let mut acc = -prob.b_vec[k];
        for (j, &bj) in coef.iter().enumerate().take(p) {
            if bj != 0.0 {
                acc += prob.a_mat[(k, j)] * bj;
            }
        }
        *slot = acc;
    }
}

#[inline]
fn gram_coordinate_step(
    prob: &GramElasticNetProblem<'_>,
    coef: &mut [f64],
    g_loss: &mut [f64],
    j: usize,
    lam1_eff: f64,
    lam2_eff: f64,
) -> f64 {
    let old = coef[j];
    let z = prob.a_diag[j] * old - g_loss[j];
    let l1 = lam1_eff * prob.gamma[j];
    let l2 = lam2_eff * prob.gamma[j];
    let denom = prob.a_diag[j] + l2;
    let new_val = if denom > 0.0 && denom.is_finite() {
        soft_threshold(z, l1, prob.config.non_negative) / denom
    } else {
        0.0
    };
    let delta = new_val - old;
    if delta != 0.0 {
        coef[j] = new_val;
        let p = coef.len();
        for (k, slot) in g_loss.iter_mut().enumerate().take(p) {
            *slot += delta * prob.a_mat[(k, j)];
        }
    }
    delta
}

fn check_gram_kkt_all(
    prob: &GramElasticNetProblem<'_>,
    coef: &[f64],
    g_loss: &[f64],
    lam1_eff: f64,
    lam2_eff: f64,
    violators: &mut Vec<usize>,
) -> f64 {
    let p = coef.len();
    let tol = prob.config.tol;

    violators.clear();
    let mut max_viol = 0.0_f64;
    for j in 0..p {
        let bj = coef[j];
        let l1 = lam1_eff * prob.gamma[j];
        let l2 = lam2_eff * prob.gamma[j];
        let g_smooth = g_loss[j] + l2 * bj;

        let viol = if prob.config.non_negative {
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

        if viol > max_viol {
            max_viol = viol;
        }
        if viol > tol {
            violators.push(j);
        }
    }
    max_viol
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
            pen += gam * (lam1_eff * bj.abs() + 0.5 * lam2_eff * bj * bj);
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
    let p = coef.len();
    let alpha = prob.config.alpha;
    let tol = prob.config.tol;
    let max_iter = prob.config.max_iter;
    let (lam1_eff, lam2_eff) = gram_effective_penalties(prob, lambda);

    // Extreme-penalty exact zero limit when effective scaled penalty overflows f64.
    if !lam1_eff.is_finite() || !lam2_eff.is_finite() {
        for slot in coef.iter_mut() {
            *slot = 0.0;
        }
        recompute_gram_grad(prob, coef, g_loss);
        return (0.0, 0, true);
    }

    let mut in_strong = vec![false; p];
    let mut in_active = vec![false; p];
    let mut strong_set: Vec<usize> = Vec::with_capacity(p);
    let mut active_set: Vec<usize> = Vec::with_capacity(p);

    if let Some(lam_prev) = lambda_prev
        && alpha > 0.0
        && lambda > 0.0
        && lam_prev >= lambda
    {
        let lam1_prev_eff = (lam_prev / prob.s_b) * alpha;
        let thresh_base = (2.0 * lam1_eff - lam1_prev_eff).max(0.0);
        for j in 0..p {
            let gj = prob.gamma[j];
            let keep = if coef[j] != 0.0 || gj == 0.0 {
                true
            } else if prob.config.non_negative {
                -g_loss[j] >= thresh_base * gj
            } else {
                g_loss[j].abs() >= thresh_base * gj
            };
            if keep {
                in_strong[j] = true;
                strong_set.push(j);
            }
            if coef[j] != 0.0 || gj == 0.0 {
                in_active[j] = true;
                active_set.push(j);
            }
        }
    } else {
        for j in 0..p {
            in_strong[j] = true;
            strong_set.push(j);
            if coef[j] != 0.0 || prob.gamma[j] == 0.0 {
                in_active[j] = true;
                active_set.push(j);
            }
        }
    }

    if active_set.is_empty() {
        for &j in &strong_set {
            in_active[j] = true;
            active_set.push(j);
        }
    }

    let mut iterations = 0usize;
    let mut violators = Vec::with_capacity(p);
    let mut fresh_grad = true;

    while iterations < max_iter {
        // Phase 1: Cycle over active set until convergence (pure gradient-unit stopping).
        let mut phase1_any_move = false;
        loop {
            if iterations >= max_iter {
                break;
            }
            let mut max_step = 0.0_f64;
            for &j in &active_set {
                let d = gram_coordinate_step(prob, coef, g_loss, j, lam1_eff, lam2_eff);
                if d != 0.0 {
                    phase1_any_move = true;
                    let l2 = lam2_eff * prob.gamma[j];
                    let g_step = (d * (prob.a_diag[j] + l2)).abs();
                    max_step = max_step.max(g_step);
                }
            }
            iterations += 1;
            if max_step <= tol * 0.1 {
                break;
            }
        }

        // Phase 2: One sweep over strong set.
        let mut added_strong = false;
        if iterations < max_iter {
            for &j in &strong_set {
                if !in_active[j] {
                    let d = gram_coordinate_step(prob, coef, g_loss, j, lam1_eff, lam2_eff);
                    if d != 0.0 {
                        in_active[j] = true;
                        active_set.push(j);
                        added_strong = true;
                    }
                }
            }
            if added_strong {
                iterations += 1;
                fresh_grad = false;
                continue;
            }
        }

        // Phase 3: Exact O(p^2) gradient refresh and full normalized KKT verification.
        recompute_gram_grad(prob, coef, g_loss);
        let max_viol = check_gram_kkt_all(prob, coef, g_loss, lam1_eff, lam2_eff, &mut violators);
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
                // Full active-set pass from exact gradient moved zero coordinates:
                // e.g. degenerate zero diagonal with non-zero xty and lambda == 0.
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

    recompute_gram_grad(prob, coef, g_loss);
    let max_viol = check_gram_kkt_all(prob, coef, g_loss, lam1_eff, lam2_eff, &mut violators);
    (max_viol, iterations, max_viol <= tol)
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
        (true, Some(xm), Some(ym)) => ym - vec_dot(xm, &coef),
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
            (true, Some(xm), Some(ym)) => ym - vec_dot(xm, &coef),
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
            let quad_upper = f_y + vec_dot(&grad_y, &dx) + 0.5 * lip * vec_dot(&dx, &dx);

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
        assert!(v_near_max.g_psd.as_ref().is_all_finite());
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
}
