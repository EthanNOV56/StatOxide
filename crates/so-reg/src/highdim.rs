//! High-dimensional structured & nonconvex penalized regression, Fixed-X and Model-X
//! Knockoffs with exact FDR control, and Lee–Sun–Sun–Taylor exact polyhedral selective
//! inference for the Lasso.
//!
//! # Provided Estimators & Procedures
//!
//! - [`GroupLasso`]: Yuan & Lin (2006) / Yang & Zou (2015) Group Majorization-Minimization
//!   (`GMD`) and Simon & Tibshirani (2012) group-orthonormalized block coordinate descent
//!   with Tibshirani sequential strong rules, exact KKT verification, and Rayon-parallel
//!   $K$-fold cross-validation (`PenalizedLoss::Squared` and `PenalizedLoss::Logistic`).
//! - [`SparseGroupLasso`]: Simon, Friedman, Hastie & Tibshirani (2013) composite
//!   $\ell_1 + \ell_2$ proximal FISTA with O'Donoghue–Candès adaptive restart, exact
//!   piecewise-quadratic $\lambda_{\max}$ (with exact linear-root guard when the quadratic
//!   term vanishes), sequential strong rules, KKT checks, and $K$-fold CV.
//! - [`flsa_1d`] & [`FusedLasso`]: Exact $O(n)$ Condat (2013) taut-string 1D total-variation
//!   / Fused Lasso Signal Approximator, plus 1D-chain consensus ADMM/FISTA and general-graph
//!   ADMM regression Fused Lasso.
//! - [`ScadRegression`] & [`McpRegression`]: Breheny & Huang (2011) exact 1D firm-thresholding
//!   coordinate descent and Zou & Li (2008) Local Linear Approximation (`LLA`) with local
//!   convexity diagnostics (`convex_min_idx`), Wang–Li–Tsai / Fan–Tang HBIC, and $K$-fold CV.
//! - [`FixedXKnockoffs`] & [`ModelXKnockoffs`]: Pure-Rust `Equi`, exact log-det barrier Newton
//!   `Sdp` (with collinearity guard), and block-clustered `Asdp` $s$-vector solvers, Ledoit–Wolf
//!   shrinkage covariance, `LassoCoefDiff` & `LassoSignedMax` antisymmetric statistics, and
//!   Knockoff / Knockoff+ FDR control.
//! - [`selective_inference_lasso`] & [`selective_inference_polyhedral`]: Exact polyhedral
//!   truncation intervals `\[V^-, V^+\]`, tail-stable log-truncated-Normal pivots, two-sided
//!   selective $p$-values, and Brent-inverted selective confidence intervals.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    ConfInt, SoError, SoResult, SoRng, validate_finite_slice, validate_non_negative,
    validate_positive, validate_probability,
};
use so_linalg::{
    CholeskySolver, LowRankWoodbury, Mat, MatRef, Par, SvdSolver, SymEigSolver, accurate_mean,
    accurate_mean_and_residuals, col_ref_from_slice, frobenius_norm, gram_xtx, l2_norm, mat_mul,
    mat_mul_t, mat_vec_mul, two_sum, validate_finite_mat,
};
use so_optim::{
    CoordinateDescentConfig, brent_root, log_lambda_grid, solve_elastic_net_cd,
    solve_elastic_net_path, standardize_columns,
};
use so_special::{
    NeumaierSum, expit, gauss_legendre_nodes_weights, log_ndtr, log_norm_sf, logit, logsubexp,
    softplus,
};

use crate::penalized::ElasticNetModel;
use crate::utils::{HALF_LN_2PI, serde_mat, symmetrize, validate_xy};

// ============================================================================
// Shared Internal Helpers (Zero .mul_add(), Layout-Independent)
// ============================================================================

/// Plain dot product without `.mul_add()` for deterministic C-order vs F-order parity.
#[inline]
fn plain_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Plain Euclidean norm $\|v\|_2$ without `.mul_add()`.
#[inline]
fn plain_l2(v: &[f64]) -> f64 {
    l2_norm(v)
}

/// Elementwise soft-thresholding $\mathcal{S}_{\ell_1}(z, \tau) = \operatorname{sign}(z)(|z| - \tau)_+$.
#[inline]
fn soft_thresh(z: f64, thresh: f64) -> f64 {
    if z > thresh {
        z - thresh
    } else if z < -thresh {
        z + thresh
    } else {
        0.0
    }
}

/// Extract column vectors of a matrix into contiguous `Vec<Vec<f64>>` for deterministic,
/// layout-independent inner loops across row-major and column-major inputs.
fn extract_columns(x: MatRef<'_, f64>) -> Vec<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let mut cols = Vec::with_capacity(p);
    for j in 0..p {
        let mut col = Vec::with_capacity(n);
        for i in 0..n {
            col.push(x[(i, j)]);
        }
        cols.push(col);
    }
    cols
}

/// Compensated dot product via two-sum splitting to recover $\hat{\beta}_0 = \bar{y} - \bar{x}^\top \hat{\beta}$.
fn compensated_intercept(y_mean: f64, x_means: &[f64], coef: &[f64]) -> f64 {
    let mut sum = NeumaierSum::new();
    sum.add(y_mean);
    for (&xm, &b) in x_means.iter().zip(coef.iter()) {
        if b != 0.0 {
            sum.add(-(xm * b));
        }
    }
    let (s, e) = two_sum(sum.sum(), 0.0);
    s + e
}

/// Subset rows of a `MatRef` into an owned column-major `Mat<f64>`.
fn subset_rows_mat(x: MatRef<'_, f64>, rows: &[usize]) -> Mat<f64> {
    let p = x.ncols();
    Mat::from_fn(rows.len(), p, |i, j| x[(rows[i], j)])
}

/// Subset elements of a slice by index.
fn subset_slice(y: &[f64], rows: &[usize]) -> Vec<f64> {
    rows.iter().map(|&i| y[i]).collect()
}

/// Validate a partition of `0..p` into non-empty disjoint groups and resolve per-group weights.
fn validate_groups_and_weights(
    context: &str,
    p: usize,
    groups: &[Vec<usize>],
    weights: Option<&[f64]>,
) -> SoResult<Vec<f64>> {
    if groups.is_empty() {
        return Err(SoError::InvalidInput(format!(
            "{context}: `groups` must be non-empty"
        )));
    }
    let mut seen = vec![false; p];
    let mut total = 0usize;
    for (g_idx, grp) in groups.iter().enumerate() {
        if grp.is_empty() {
            return Err(SoError::InvalidInput(format!(
                "{context}: group {g_idx} must be non-empty"
            )));
        }
        for &j in grp {
            if j >= p {
                return Err(SoError::InvalidInput(format!(
                    "{context}: group {g_idx} contains out-of-range feature index {j} (p={p})"
                )));
            }
            if seen[j] {
                return Err(SoError::InvalidInput(format!(
                    "{context}: feature index {j} appears in multiple groups (groups must partition 0..{p})"
                )));
            }
            seen[j] = true;
            total += 1;
        }
    }
    if total != p {
        return Err(SoError::InvalidInput(format!(
            "{context}: groups cover {total} of {p} features (must partition 0..{p})"
        )));
    }

    match weights {
        Some(w) => {
            if w.len() != groups.len() {
                return Err(SoError::DimensionMismatch {
                    context: format!("{context} group_weights"),
                    expected: groups.len(),
                    actual: w.len(),
                });
            }
            validate_finite_slice("group_weights", w)?;
            for (g_idx, &wg) in w.iter().enumerate() {
                if wg < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "{context}: group_weights[{g_idx}] must be non-negative, got {wg}"
                    )));
                }
            }
            Ok(w.to_vec())
        }
        None => Ok(groups.iter().map(|g| (g.len() as f64).sqrt()).collect()),
    }
}

/// Validate binary response $y_i \in \[0, 1\]$ for logistic loss.
fn validate_logistic_y(context: &str, y: &[f64]) -> SoResult<()> {
    for (i, &yi) in y.iter().enumerate() {
        if !(0.0..=1.0).contains(&yi) {
            return Err(SoError::InvalidInput(format!(
                "{context}: Logistic loss requires y in [0, 1], got y[{i}]={yi}"
            )));
        }
    }
    Ok(())
}

/// Compute largest eigenvalue $\lambda_{\max}(\frac{1}{n} X_g^\top X_g)$ for a column block.
fn group_gram_max_eig(cols: &[Vec<f64>], grp: &[usize], n: usize) -> SoResult<f64> {
    let pg = grp.len();
    let inv_n = 1.0 / (n as f64);
    if pg == 1 {
        let c = &cols[grp[0]];
        return Ok(inv_n * plain_dot(c, c));
    }
    let mut g_mat = Mat::zeros(pg, pg);
    for a in 0..pg {
        let ca = &cols[grp[a]];
        g_mat[(a, a)] = inv_n * plain_dot(ca, ca);
        for b in (a + 1)..pg {
            let v = inv_n * plain_dot(ca, &cols[grp[b]]);
            g_mat[(a, b)] = v;
            g_mat[(b, a)] = v;
        }
    }
    let eig = SymEigSolver::eigenvalues_only_with_par(g_mat.as_ref(), Par::Seq)?;
    Ok(eig.last().copied().unwrap_or(0.0).max(0.0))
}

/// Compute the null logistic intercept $\operatorname{logit}(\operatorname{clamp}(\bar{y}, 10^{-6}, 1 - 10^{-6}))$.
#[inline]
fn null_logistic_intercept(y: &[f64]) -> SoResult<f64> {
    let y_bar = accurate_mean(y)?;
    Ok(logit(y_bar.clamp(1e-6, 1.0 - 1e-6)))
}

/// Evaluate logistic loss $\frac{1}{n}\sum_i (\operatorname{softplus}(\eta_i) - y_i \eta_i)$.
#[inline]
fn logistic_loss_from_eta(y: &[f64], eta: &[f64]) -> f64 {
    let n = y.len() as f64;
    let mut sum = NeumaierSum::new();
    for (&yi, &ei) in y.iter().zip(eta.iter()) {
        sum.add(softplus(ei) - yi * ei);
    }
    sum.sum() / n
}

/// Evaluate squared loss $\frac{1}{2n}\sum_i r_i^2$.
#[inline]
fn squared_loss_from_resid(r: &[f64]) -> f64 {
    let n = r.len() as f64;
    0.5 * plain_dot(r, r) / n
}

/// Perform safeguarded Newton step on logistic intercept $\beta_0$ with step-halving.
fn update_logistic_intercept(y: &[f64], eta: &mut [f64], beta0: &mut f64) {
    let n = y.len();
    let mut grad = 0.0_f64;
    let mut hess = 0.0_f64;
    for (&yi, &ei) in y.iter().zip(eta.iter()) {
        let mu = expit(ei);
        grad += yi - mu;
        hess += mu * (1.0 - mu);
    }
    let step = grad / hess.max((n as f64) * 1e-6);
    if !step.is_finite() || step.abs() <= 1e-15 {
        return;
    }
    let base_loss = logistic_loss_from_eta(y, eta);
    let mut alpha = 1.0_f64;
    for _ in 0..20 {
        let delta = alpha * step;
        let mut trial_sum = NeumaierSum::new();
        for (&yi, &ei) in y.iter().zip(eta.iter()) {
            let e_new = ei + delta;
            trial_sum.add(softplus(e_new) - yi * e_new);
        }
        let trial_loss = trial_sum.sum() / (n as f64);
        if trial_loss <= base_loss + 1e-14 * base_loss.abs().max(1.0) {
            *beta0 += delta;
            for ei in eta.iter_mut() {
                *ei += delta;
            }
            return;
        }
        alpha *= 0.5;
    }
}

/// Compute `lambda_min` and `lambda_1se` indices from mean/SE CV loss vectors (assuming descending
/// or arbitrary `lambdas`; `1se` picks the largest `lambda` within `min_mean + min_se`).
fn select_cv_min_and_1se(lambdas: &[f64], means: &[f64], ses: &[f64]) -> (usize, usize) {
    let mut min_idx = 0usize;
    let mut min_val = f64::INFINITY;
    for (idx, &m) in means.iter().enumerate() {
        if m < min_val {
            min_val = m;
            min_idx = idx;
        }
    }
    let thresh = min_val + ses[min_idx];
    let mut idx_1se = min_idx;
    let mut best_lam = lambdas[min_idx];
    for (idx, (&m, &lam)) in means.iter().zip(lambdas.iter()).enumerate() {
        if m <= thresh && lam >= best_lam {
            best_lam = lam;
            idx_1se = idx;
        }
    }
    (min_idx, idx_1se)
}

/// Validation loss for a fold given linear predictors $\eta$ and true responses $y$.
fn fold_eval_loss(y_val: &[f64], eta: &[f64], loss: PenalizedLoss) -> f64 {
    let n = y_val.len() as f64;
    match loss {
        PenalizedLoss::Squared => {
            let mut ss = NeumaierSum::new();
            for (&yi, &ei) in y_val.iter().zip(eta.iter()) {
                let d = yi - ei;
                ss.add(d * d);
            }
            ss.sum() / n
        }
        PenalizedLoss::Logistic => {
            // Binomial deviance = 2 * mean(softplus(eta) - y * eta)
            2.0 * logistic_loss_from_eta(y_val, eta)
        }
    }
}

/// Loss function family for structured and nonconvex penalized regression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PenalizedLoss {
    /// Gaussian squared-error loss $\frac{1}{2n}\|y - \eta\|_2^2$.
    #[default]
    Squared,
    /// Bernoulli logistic negative log-likelihood $\frac{1}{n}\sum_i (\operatorname{softplus}(\eta_i) - y_i \eta_i)$.
    Logistic,
}

// ============================================================================
// 1.1 GroupLasso (Yang–Zou GMD + Simon–Tibshirani Orthonormalized Mode)
// ============================================================================

/// Configuration for [`GroupLasso`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupLassoConfig {
    /// Loss function (`Squared` or `Logistic`; default `Squared`).
    pub loss: PenalizedLoss,
    /// Optional non-negative per-group weights $w_g \ge 0$ (`None` uses $\sqrt{p_g}$).
    pub group_weights: Option<Vec<f64>>,
    /// Include an unpenalized intercept $\beta_0$ (default `true`).
    pub fit_intercept: bool,
    /// When `false` (default, R `gglasso` parity), solve in original coordinates via Yang–Zou
    /// Group Majorization-Minimization (`GMD`). When `true`, orthonormalize each group block
    /// via thin SVD (Simon & Tibshirani 2012).
    pub orthonormalize: bool,
    /// Maximum outer block-coordinate iterations per $\lambda$ (default `10_000`).
    pub max_iter: usize,
    /// Subgradient KKT optimality tolerance (default `1e-8`).
    pub tol: f64,
}

impl Default for GroupLassoConfig {
    fn default() -> Self {
        Self {
            loss: PenalizedLoss::Squared,
            group_weights: None,
            fit_intercept: true,
            orthonormalize: false,
            max_iter: 10_000,
            tol: 1e-8,
        }
    }
}

impl GroupLassoConfig {
    fn validate(&self) -> SoResult<()> {
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "GroupLassoConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("GroupLassoConfig::tol", self.tol)?;
        Ok(())
    }
}

/// Fitted [`GroupLasso`] solution at a single penalty value $\lambda$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupLassoFit {
    /// Estimated unpenalized intercept $\hat{\beta}_0$.
    pub intercept: f64,
    /// Estimated slope coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Regularization strength $\lambda \ge 0$.
    pub lambda: f64,
    /// Loss function minimized.
    pub loss: PenalizedLoss,
    /// Partition of features into groups.
    pub groups: Vec<Vec<usize>>,
    /// Terminal penalized objective value.
    pub objective: f64,
    /// Maximum KKT subgradient violation across all groups (and intercept).
    pub max_kkt_violation: f64,
    /// Number of block-coordinate sweeps performed.
    pub iterations: usize,
    /// `true` if `max_kkt_violation <= config.tol`.
    pub converged: bool,
}

impl GroupLassoFit {
    /// Predict linear responses $\hat{\eta} = \hat{\beta}_0 + X_{\text{new}}\hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_linear(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_new.ncols() != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "GroupLassoFit::predict_linear columns".to_owned(),
                expected: self.coefficients.len(),
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let mut pred = mat_vec_mul(x_new, &self.coefficients)?;
        for v in &mut pred {
            *v += self.intercept;
        }
        Ok(pred)
    }

    /// Predict on the response scale ($\hat{\eta}$ for `Squared`, $\operatorname{expit}(\hat{\eta})$ for `Logistic`).
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::predict_linear`].
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let mut eta = self.predict_linear(x_new)?;
        if self.loss == PenalizedLoss::Logistic {
            for v in &mut eta {
                *v = expit(*v);
            }
        }
        Ok(eta)
    }

    /// Indices of groups with non-zero coefficient norm $\|\hat{\beta}_g\|_2 > 0$.
    #[must_use]
    pub fn active_groups(&self) -> Vec<usize> {
        self.groups
            .iter()
            .enumerate()
            .filter_map(|(g, idx)| {
                let any_nz = idx.iter().any(|&j| self.coefficients[j] != 0.0);
                any_nz.then_some(g)
            })
            .collect()
    }
}

/// Regularization path returned by [`GroupLasso::fit_path`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupLassoPathFit {
    /// Penalty sequence $\lambda_0, \dots, \lambda_{K-1}$.
    pub lambdas: Vec<f64>,
    /// Fitted models aligned with `lambdas`.
    pub fits: Vec<GroupLassoFit>,
}

/// Cross-validated [`GroupLasso`] selection result returned by [`GroupLasso::fit_cv`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupLassoCvFit {
    /// Candidate penalty sequence.
    pub lambdas: Vec<f64>,
    /// Mean out-of-fold validation loss per $\lambda$ (MSE for `Squared`, binomial deviance for `Logistic`).
    pub mean_cv_loss: Vec<f64>,
    /// Standard error of out-of-fold validation loss per $\lambda$.
    pub se_cv_loss: Vec<f64>,
    /// Penalty achieving minimum mean CV loss.
    pub lambda_min: f64,
    /// Largest penalty within one standard error of `lambda_min`.
    pub lambda_1se: f64,
    /// Refitted model on full data at `lambda_min`.
    pub best_fit: GroupLassoFit,
    /// Refitted model on full data at `lambda_1se`.
    pub fit_1se: GroupLassoFit,
}

/// Internal per-group prepared representation for `GroupLasso` (supports both raw GMD and
/// thin-SVD orthonormalized coordinates).
struct GroupPrepared {
    /// Working columns for this group (either centered raw columns or $\sqrt{n}\tilde{Q}_g$).
    cols: Vec<Vec<f64>>,
    /// Majorization curvature $\gamma_g > 0$ (`0.0` if degenerate zero block).
    gamma: f64,
    /// Group penalty weight $w_g \ge 0$.
    weight: f64,
    /// Original feature indices $\mathcal{G}_g$.
    orig_indices: Vec<usize>,
    /// Back-transform $R_g^+ = V_g \Sigma_g^{-1} \in \mathbb{R}^{p_g \times r_g}$ when orthonormalized.
    r_pinv: Option<Mat<f64>>,
}

struct GroupWorkspace {
    n: usize,
    p: usize,
    y_work: Vec<f64>,
    y_mean: f64,
    x_means: Vec<f64>,
    groups: Vec<GroupPrepared>,
    loss: PenalizedLoss,
    fit_intercept: bool,
}

impl GroupWorkspace {
    fn build(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[Vec<usize>],
        weights: &[f64],
        config: &GroupLassoConfig,
    ) -> SoResult<Self> {
        let n = x.nrows();
        let p = x.ncols();
        let raw_cols = extract_columns(x);

        let center_sq = config.fit_intercept && config.loss == PenalizedLoss::Squared;
        let mut x_means = vec![0.0_f64; p];
        let mut work_cols = Vec::with_capacity(p);
        for j in 0..p {
            if center_sq {
                let parts = accurate_mean_and_residuals(&raw_cols[j])?;
                x_means[j] = parts.mean;
                work_cols.push(parts.residuals);
            } else {
                work_cols.push(raw_cols[j].clone());
            }
        }
        let (y_mean, y_work) = if center_sq {
            let parts = accurate_mean_and_residuals(y)?;
            (parts.mean, parts.residuals)
        } else {
            (0.0, y.to_vec())
        };

        let nf = n as f64;
        let sqrt_n = nf.sqrt();
        let mut etas = Vec::with_capacity(groups.len());
        let mut prepared = Vec::with_capacity(groups.len());

        if !config.orthonormalize {
            for grp in groups {
                etas.push(group_gram_max_eig(&work_cols, grp, n)?);
            }
            let max_eta = etas.iter().copied().fold(0.0_f64, f64::max);
            let degen_tol = 1e-15 * max_eta;
            for (g_idx, grp) in groups.iter().enumerate() {
                let eta_g = etas[g_idx];
                let gamma = if eta_g <= degen_tol {
                    0.0
                } else {
                    match config.loss {
                        PenalizedLoss::Squared => eta_g * (1.0 + 1e-12),
                        PenalizedLoss::Logistic => 0.25 * eta_g * (1.0 + 1e-12),
                    }
                };
                let g_cols: Vec<Vec<f64>> = grp.iter().map(|&j| work_cols[j].clone()).collect();
                prepared.push(GroupPrepared {
                    cols: g_cols,
                    gamma,
                    weight: weights[g_idx],
                    orig_indices: grp.clone(),
                    r_pinv: None,
                });
            }
        } else {
            for (g_idx, grp) in groups.iter().enumerate() {
                let pg = grp.len();
                let inv_sqrt_n = 1.0 / sqrt_n;
                let xg = Mat::from_fn(n, pg, |i, a| work_cols[grp[a]][i] * inv_sqrt_n);
                let svd = SvdSolver::factor_thin(xg.as_ref())?;
                let s = svd.singular_values();
                let s_max = s.first().copied().unwrap_or(0.0);
                let thresh = (n.max(pg) as f64) * f64::EPSILON * s_max;
                let rank = s.iter().filter(|&&sv| s_max > 0.0 && sv > thresh).count();
                if rank == 0 {
                    prepared.push(GroupPrepared {
                        cols: Vec::new(),
                        gamma: 0.0,
                        weight: weights[g_idx],
                        orig_indices: grp.clone(),
                        r_pinv: Some(Mat::zeros(pg, 0)),
                    });
                    continue;
                }
                let u = svd.u();
                let v = svd.v();
                let mut q_cols = Vec::with_capacity(rank);
                for c in 0..rank {
                    let mut col = Vec::with_capacity(n);
                    for i in 0..n {
                        col.push(sqrt_n * u[(i, c)]);
                    }
                    q_cols.push(col);
                }
                // R_g^+ = V_g * Sigma_g^{-1} (pg x rank)
                let r_pinv = Mat::from_fn(pg, rank, |a, c| v[(a, c)] / s[c]);
                let gamma = match config.loss {
                    PenalizedLoss::Squared => 1.0 + 1e-12,
                    PenalizedLoss::Logistic => 0.25 * (1.0 + 1e-12),
                };
                prepared.push(GroupPrepared {
                    cols: q_cols,
                    gamma,
                    weight: weights[g_idx],
                    orig_indices: grp.clone(),
                    r_pinv: Some(r_pinv),
                });
            }
        }

        Ok(Self {
            n,
            p,
            y_work,
            y_mean,
            x_means,
            groups: prepared,
            loss: config.loss,
            fit_intercept: config.fit_intercept,
        })
    }

    /// Compute $-\nabla_{\theta_g}\mathcal{L}$ for group `g` from current `resid_or_eta`.
    fn neg_grad_group(&self, g: usize, resid_or_eta: &[f64], out: &mut [f64]) {
        let inv_n = 1.0 / (self.n as f64);
        let grp = &self.groups[g];
        match self.loss {
            PenalizedLoss::Squared => {
                // resid_or_eta stores r = y - eta; -grad = (1/n) X_g^T r
                for (a, col) in grp.cols.iter().enumerate() {
                    out[a] = inv_n * plain_dot(col, resid_or_eta);
                }
            }
            PenalizedLoss::Logistic => {
                // resid_or_eta stores eta; -grad = (1/n) X_g^T (y - expit(eta))
                for (a, col) in grp.cols.iter().enumerate() {
                    let mut acc = 0.0_f64;
                    for ((&xij, &yi), &ei) in
                        col.iter().zip(self.y_work.iter()).zip(resid_or_eta.iter())
                    {
                        acc += xij * (yi - expit(ei));
                    }
                    out[a] = inv_n * acc;
                }
            }
        }
    }

    /// Compute exact $\lambda_{\max}$ at the null model.
    fn compute_lambda_max(&self) -> SoResult<f64> {
        let null_state = match self.loss {
            PenalizedLoss::Squared => self.y_work.clone(),
            PenalizedLoss::Logistic => {
                let b0 = if self.fit_intercept {
                    null_logistic_intercept(&self.y_work)?
                } else {
                    0.0
                };
                vec![b0; self.n]
            }
        };
        let mut lmax = 0.0_f64;
        for (g, grp) in self.groups.iter().enumerate() {
            if grp.weight <= 0.0 || grp.cols.is_empty() {
                continue;
            }
            let mut u_g = vec![0.0_f64; grp.cols.len()];
            self.neg_grad_group(g, &null_state, &mut u_g);
            let val = plain_l2(&u_g) / grp.weight;
            if val > lmax {
                lmax = val;
            }
        }
        Ok(lmax)
    }

    /// Compute gradient norms $\|d_g\|_2$ for all groups.
    fn all_group_grad_norms(&self, resid_or_eta: &[f64]) -> Vec<f64> {
        let mut norms = Vec::with_capacity(self.groups.len());
        for (g, grp) in self.groups.iter().enumerate() {
            if grp.cols.is_empty() {
                norms.push(0.0);
                continue;
            }
            let mut u_g = vec![0.0_f64; grp.cols.len()];
            self.neg_grad_group(g, resid_or_eta, &mut u_g);
            norms.push(plain_l2(&u_g));
        }
        norms
    }

    /// Exact KKT violation for a single group `g`.
    fn group_kkt_violation(
        &self,
        g: usize,
        theta_g: &[f64],
        resid_or_eta: &[f64],
        lambda: f64,
    ) -> f64 {
        let grp = &self.groups[g];
        if grp.cols.is_empty() || grp.gamma == 0.0 {
            return 0.0;
        }
        let mut u_g = vec![0.0_f64; grp.cols.len()];
        self.neg_grad_group(g, resid_or_eta, &mut u_g);
        // u_g = -d_g => d_g = -u_g
        let norm_t = plain_l2(theta_g);
        let pen = lambda * grp.weight;
        if norm_t > 0.0 {
            let mut viol_sq = 0.0_f64;
            for (&ug_a, &tg_a) in u_g.iter().zip(theta_g.iter()) {
                let v = -ug_a + pen * (tg_a / norm_t);
                viol_sq += v * v;
            }
            viol_sq.sqrt()
        } else {
            (plain_l2(&u_g) - pen).max(0.0)
        }
    }

    /// Exact intercept KKT violation.
    fn intercept_kkt_violation(&self, resid_or_eta: &[f64]) -> f64 {
        if !self.fit_intercept || self.loss == PenalizedLoss::Squared {
            return 0.0;
        }
        let mut acc = 0.0_f64;
        for (&yi, &ei) in self.y_work.iter().zip(resid_or_eta.iter()) {
            acc += expit(ei) - yi;
        }
        acc.abs() / (self.n as f64)
    }

    /// Map working coefficients `thetas` back to original space `(intercept, beta)`.
    fn unmap_coefficients(
        &self,
        beta0_work: f64,
        thetas: &[Vec<f64>],
    ) -> SoResult<(f64, Vec<f64>)> {
        let mut beta = vec![0.0_f64; self.p];
        for (grp, tg) in self.groups.iter().zip(thetas.iter()) {
            if let Some(ref r_pinv) = grp.r_pinv {
                if !tg.is_empty() {
                    let orig_g = mat_vec_mul(r_pinv.as_ref(), tg)?;
                    for (&j, &val) in grp.orig_indices.iter().zip(orig_g.iter()) {
                        beta[j] = val;
                    }
                }
            } else {
                for (&j, &val) in grp.orig_indices.iter().zip(tg.iter()) {
                    beta[j] = val;
                }
            }
        }
        let intercept = match (self.fit_intercept, self.loss) {
            (true, PenalizedLoss::Squared) => {
                compensated_intercept(self.y_mean, &self.x_means, &beta)
            }
            (true, PenalizedLoss::Logistic) => beta0_work,
            (false, _) => 0.0,
        };
        Ok((intercept, beta))
    }

    /// Objective value $J(\beta_0, \theta) = \mathcal{L} + \lambda \sum_g w_g \|\theta_g\|_2$.
    fn objective(&self, resid_or_eta: &[f64], thetas: &[Vec<f64>], lambda: f64) -> f64 {
        let data_loss = match self.loss {
            PenalizedLoss::Squared => squared_loss_from_resid(resid_or_eta),
            PenalizedLoss::Logistic => logistic_loss_from_eta(&self.y_work, resid_or_eta),
        };
        let mut pen = 0.0_f64;
        for (grp, tg) in self.groups.iter().zip(thetas.iter()) {
            if grp.weight > 0.0 {
                pen += grp.weight * plain_l2(tg);
            }
        }
        data_loss + lambda * pen
    }

    /// Solve a single $\lambda$ warm-started from `(beta0_work, thetas, resid_or_eta)` using
    /// three-phase active-set + Tibshirani sequential strong rules + full KKT check.
    #[allow(
        clippy::too_many_arguments,
        reason = "warm-started internal group-lasso path solver state"
    )]
    fn solve_warm(
        &self,
        lambda: f64,
        prev_lambda: Option<f64>,
        prev_grad_norms: Option<&[f64]>,
        beta0_work: &mut f64,
        thetas: &mut [Vec<f64>],
        resid_or_eta: &mut [f64],
        max_iter: usize,
        tol: f64,
    ) -> (usize, f64, bool) {
        let n_groups = self.groups.len();
        let mut in_active = vec![false; n_groups];
        let mut in_strong = vec![false; n_groups];

        for g in 0..n_groups {
            let grp = &self.groups[g];
            if grp.gamma == 0.0 {
                continue;
            }
            let is_nz = thetas[g].iter().any(|&v| v != 0.0);
            if grp.weight == 0.0 || is_nz {
                in_active[g] = true;
                in_strong[g] = true;
            } else if let (Some(plam), Some(pgn)) = (prev_lambda, prev_grad_norms) {
                let thresh = grp.weight * (2.0 * lambda - plam);
                if pgn[g] >= thresh {
                    in_strong[g] = true;
                }
            } else {
                in_strong[g] = true;
            }
        }

        // If active set is empty, seed with strong set.
        if !in_active.iter().any(|&a| a) {
            in_active.copy_from_slice(&in_strong);
        }

        let mut total_iters = 0usize;
        let mut u_buf: Vec<f64> = Vec::new();
        let mut new_buf: Vec<f64> = Vec::new();

        'outer: while total_iters < max_iter {
            // Phase 1: Converge on current active set.
            while total_iters < max_iter {
                total_iters += 1;
                let mut max_diff = 0.0_f64;

                if self.fit_intercept && self.loss == PenalizedLoss::Logistic {
                    let old_b0 = *beta0_work;
                    update_logistic_intercept(&self.y_work, resid_or_eta, beta0_work);
                    max_diff = max_diff.max((*beta0_work - old_b0).abs());
                }

                for g in 0..n_groups {
                    if !in_active[g] {
                        continue;
                    }
                    let grp = &self.groups[g];
                    let dim = grp.cols.len();
                    if dim == 0 || grp.gamma == 0.0 {
                        continue;
                    }
                    u_buf.resize(dim, 0.0);
                    new_buf.resize(dim, 0.0);
                    self.neg_grad_group(g, resid_or_eta, &mut u_buf);

                    let gamma = grp.gamma;
                    let pen = lambda * grp.weight;
                    // v = u_g + gamma * theta_g
                    let mut v_norm_sq = 0.0_f64;
                    for a in 0..dim {
                        let va = u_buf[a] + gamma * thetas[g][a];
                        new_buf[a] = va;
                        v_norm_sq += va * va;
                    }
                    let v_norm = v_norm_sq.sqrt();
                    let factor = if v_norm > pen && v_norm > 0.0 {
                        (1.0 - pen / v_norm) / gamma
                    } else {
                        0.0
                    };

                    for a in 0..dim {
                        let next_val = factor * new_buf[a];
                        let delta = next_val - thetas[g][a];
                        if delta != 0.0 {
                            max_diff = max_diff.max(delta.abs());
                            thetas[g][a] = next_val;
                            let col = &grp.cols[a];
                            match self.loss {
                                PenalizedLoss::Squared => {
                                    for (ri, &xij) in resid_or_eta.iter_mut().zip(col.iter()) {
                                        *ri -= delta * xij;
                                    }
                                }
                                PenalizedLoss::Logistic => {
                                    for (ei, &xij) in resid_or_eta.iter_mut().zip(col.iter()) {
                                        *ei += delta * xij;
                                    }
                                }
                            }
                        }
                    }
                }

                // Check active-set KKT when step size is small.
                if max_diff <= tol * 0.1 {
                    let mut act_viol = self.intercept_kkt_violation(resid_or_eta);
                    for g in 0..n_groups {
                        if in_active[g] {
                            let v = self.group_kkt_violation(g, &thetas[g], resid_or_eta, lambda);
                            if v > act_viol {
                                act_viol = v;
                            }
                        }
                    }
                    if act_viol <= tol {
                        break;
                    }
                }
            }

            // Phase 2: Check KKT on strong set.
            let mut strong_added = false;
            for g in 0..n_groups {
                if in_strong[g] && !in_active[g] {
                    let v = self.group_kkt_violation(g, &thetas[g], resid_or_eta, lambda);
                    if v > tol {
                        in_active[g] = true;
                        strong_added = true;
                    }
                }
            }
            if strong_added {
                continue 'outer;
            }

            // Phase 3: Full KKT check across all groups.
            let mut max_viol = self.intercept_kkt_violation(resid_or_eta);
            let mut full_added = false;
            for g in 0..n_groups {
                let v = self.group_kkt_violation(g, &thetas[g], resid_or_eta, lambda);
                if v > max_viol {
                    max_viol = v;
                }
                if v > tol && !in_active[g] {
                    in_active[g] = true;
                    in_strong[g] = true;
                    full_added = true;
                }
            }
            if !full_added && max_viol <= tol {
                return (total_iters, max_viol, true);
            }
            if !full_added && total_iters >= max_iter {
                break 'outer;
            }
        }

        // Recompute final KKT violation if we exited via max_iter.
        let mut max_viol = self.intercept_kkt_violation(resid_or_eta);
        for (g, theta_g) in thetas.iter().enumerate().take(n_groups) {
            let v = self.group_kkt_violation(g, theta_g, resid_or_eta, lambda);
            if v > max_viol {
                max_viol = v;
            }
        }
        (total_iters, max_viol, max_viol <= tol)
    }

    fn init_state(&self) -> SoResult<(f64, Vec<Vec<f64>>, Vec<f64>)> {
        let thetas: Vec<Vec<f64>> = self
            .groups
            .iter()
            .map(|grp| vec![0.0_f64; grp.cols.len()])
            .collect();
        match self.loss {
            PenalizedLoss::Squared => Ok((0.0, thetas, self.y_work.clone())),
            PenalizedLoss::Logistic => {
                let b0 = if self.fit_intercept {
                    null_logistic_intercept(&self.y_work)?
                } else {
                    0.0
                };
                Ok((b0, thetas, vec![b0; self.n]))
            }
        }
    }
}

/// Group Lasso penalized regression (Yuan & Lin 2006; Yang & Zou 2015; Simon & Tibshirani 2012).
#[derive(Debug, Clone, Copy)]
pub struct GroupLasso;

impl GroupLasso {
    /// Compute the exact smallest penalty $\lambda_{\max}$ at which all penalized groups are zero.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, non-finite inputs, or invalid group partition.
    pub fn lambda_max(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[Vec<usize>],
        config: &GroupLassoConfig,
    ) -> SoResult<f64> {
        let (_, p) = validate_xy("GroupLasso::lambda_max", x, y)?;
        config.validate()?;
        if config.loss == PenalizedLoss::Logistic {
            validate_logistic_y("GroupLasso::lambda_max", y)?;
        }
        let weights = validate_groups_and_weights(
            "GroupLasso::lambda_max",
            p,
            groups,
            config.group_weights.as_deref(),
        )?;
        let ws = GroupWorkspace::build(x, y, groups, &weights, config)?;
        ws.compute_lambda_max()
    }

    /// Fit [`GroupLasso`] at a single regularization strength `lambda >= 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-finite values, or negative `lambda`.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[Vec<usize>],
        lambda: f64,
        config: &GroupLassoConfig,
    ) -> SoResult<GroupLassoFit> {
        let (_, p) = validate_xy("GroupLasso::fit", x, y)?;
        validate_non_negative("lambda", lambda)?;
        config.validate()?;
        if config.loss == PenalizedLoss::Logistic {
            validate_logistic_y("GroupLasso::fit", y)?;
        }
        let weights = validate_groups_and_weights(
            "GroupLasso::fit",
            p,
            groups,
            config.group_weights.as_deref(),
        )?;
        let ws = GroupWorkspace::build(x, y, groups, &weights, config)?;
        let (mut b0, mut thetas, mut state) = ws.init_state()?;
        let (iters, max_viol, converged) = ws.solve_warm(
            lambda,
            None,
            None,
            &mut b0,
            &mut thetas,
            &mut state,
            config.max_iter,
            config.tol,
        );
        let obj = ws.objective(&state, &thetas, lambda);
        let (intercept, coefficients) = ws.unmap_coefficients(b0, &thetas)?;
        Ok(GroupLassoFit {
            intercept,
            coefficients,
            lambda,
            loss: config.loss,
            groups: groups.to_vec(),
            objective: obj,
            max_kkt_violation: max_viol,
            iterations: iters,
            converged,
        })
    }

    /// Fit a warm-started [`GroupLasso`] regularization path with sequential strong rules.
    ///
    /// When `lambdas` is `None`, builds a descending log-spaced grid of `n_lambdas` values
    /// starting at $\lambda_{\max}$ with ratio $10^{-3}$ (or $10^{-2}$ when $n < p$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or empty/negative `lambdas`.
    pub fn fit_path(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[Vec<usize>],
        lambdas: Option<&[f64]>,
        n_lambdas: usize,
        config: &GroupLassoConfig,
    ) -> SoResult<GroupLassoPathFit> {
        let (n, p) = validate_xy("GroupLasso::fit_path", x, y)?;
        config.validate()?;
        if config.loss == PenalizedLoss::Logistic {
            validate_logistic_y("GroupLasso::fit_path", y)?;
        }
        let weights = validate_groups_and_weights(
            "GroupLasso::fit_path",
            p,
            groups,
            config.group_weights.as_deref(),
        )?;
        let ws = GroupWorkspace::build(x, y, groups, &weights, config)?;
        let grid: Vec<f64> = match lambdas {
            Some(lams) => {
                if lams.is_empty() {
                    return Err(SoError::InvalidInput(
                        "GroupLasso::fit_path: `lambdas` must be non-empty".to_owned(),
                    ));
                }
                validate_finite_slice("lambdas", lams)?;
                for (i, &l) in lams.iter().enumerate() {
                    if l < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "GroupLasso::fit_path: lambdas[{i}] must be non-negative, got {l}"
                        )));
                    }
                }
                lams.to_vec()
            }
            None => {
                if n_lambdas == 0 {
                    return Err(SoError::InvalidInput(
                        "GroupLasso::fit_path: `n_lambdas` must be at least 1".to_owned(),
                    ));
                }
                let lmax = ws.compute_lambda_max()?;
                if lmax <= 0.0 {
                    vec![0.0; n_lambdas]
                } else {
                    let ratio = if n < p { 1e-2 } else { 1e-3 };
                    log_lambda_grid(lmax * ratio, lmax, n_lambdas)?
                }
            }
        };

        let (mut b0, mut thetas, mut state) = ws.init_state()?;
        let mut fits = Vec::with_capacity(grid.len());
        let mut prev_lam: Option<f64> = None;
        let mut prev_gn: Option<Vec<f64>> = None;

        for &lam in &grid {
            let use_strong = prev_lam.is_some_and(|pl| lam < pl);
            let (iters, max_viol, converged) = ws.solve_warm(
                lam,
                if use_strong { prev_lam } else { None },
                if use_strong { prev_gn.as_deref() } else { None },
                &mut b0,
                &mut thetas,
                &mut state,
                config.max_iter,
                config.tol,
            );
            let obj = ws.objective(&state, &thetas, lam);
            let (intercept, coefficients) = ws.unmap_coefficients(b0, &thetas)?;
            fits.push(GroupLassoFit {
                intercept,
                coefficients,
                lambda: lam,
                loss: config.loss,
                groups: groups.to_vec(),
                objective: obj,
                max_kkt_violation: max_viol,
                iterations: iters,
                converged,
            });
            prev_lam = Some(lam);
            prev_gn = Some(ws.all_group_grad_norms(&state));
        }

        Ok(GroupLassoPathFit {
            lambdas: grid,
            fits,
        })
    }

    /// Select optimal [`GroupLasso`] regularization strength via Rayon-parallel $K$-fold CV.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, insufficient observations for `n_folds`, or invalid
    /// `lambdas`.
    pub fn fit_cv(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[Vec<usize>],
        lambdas: Option<&[f64]>,
        n_folds: usize,
        seed: u64,
        config: &GroupLassoConfig,
    ) -> SoResult<GroupLassoCvFit> {
        let (n, p) = validate_xy("GroupLasso::fit_cv", x, y)?;
        config.validate()?;
        if config.loss == PenalizedLoss::Logistic {
            validate_logistic_y("GroupLasso::fit_cv", y)?;
        }
        let weights = validate_groups_and_weights(
            "GroupLasso::fit_cv",
            p,
            groups,
            config.group_weights.as_deref(),
        )?;
        let ws_full = GroupWorkspace::build(x, y, groups, &weights, config)?;
        let grid: Vec<f64> = match lambdas {
            Some(lams) => {
                if lams.is_empty() {
                    return Err(SoError::InvalidInput(
                        "GroupLasso::fit_cv: `lambdas` must be non-empty".to_owned(),
                    ));
                }
                validate_finite_slice("lambdas", lams)?;
                for (i, &l) in lams.iter().enumerate() {
                    if l < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "GroupLasso::fit_cv: lambdas[{i}] must be non-negative, got {l}"
                        )));
                    }
                }
                lams.to_vec()
            }
            None => {
                let lmax = ws_full.compute_lambda_max()?;
                if lmax <= 0.0 {
                    vec![0.0]
                } else {
                    let ratio = if n < p { 1e-2 } else { 1e-3 };
                    log_lambda_grid(lmax * ratio, lmax, 40)?
                }
            }
        };

        let mut rng = SoRng::seed(seed);
        let folds = rng.kfold_indices(n, n_folds)?;
        let k_len = grid.len();

        let fold_losses: Vec<Vec<f64>> = (0..n_folds)
            .into_par_iter()
            .map(|f| -> SoResult<Vec<f64>> {
                let val_idx = &folds[f];
                let mut is_val = vec![false; n];
                for &idx in val_idx {
                    is_val[idx] = true;
                }
                let train_idx: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
                let x_tr = subset_rows_mat(x, &train_idx);
                let y_tr = subset_slice(y, &train_idx);
                let x_va = subset_rows_mat(x, val_idx);
                let y_va = subset_slice(y, val_idx);

                let path =
                    Self::fit_path(x_tr.as_ref(), &y_tr, groups, Some(&grid), k_len, config)?;
                let mut losses = Vec::with_capacity(k_len);
                for fit in &path.fits {
                    let eta = fit.predict_linear(x_va.as_ref())?;
                    losses.push(fold_eval_loss(&y_va, &eta, config.loss));
                }
                Ok(losses)
            })
            .collect::<SoResult<Vec<_>>>()?;

        let mut mean_cv_loss = vec![0.0_f64; k_len];
        let mut se_cv_loss = vec![0.0_f64; k_len];
        let nf = n_folds as f64;
        for m in 0..k_len {
            let vals: Vec<f64> = fold_losses.iter().map(|fl| fl[m]).collect();
            let parts = accurate_mean_and_residuals(&vals)?;
            mean_cv_loss[m] = parts.mean;
            let var = plain_dot(&parts.residuals, &parts.residuals) / ((n_folds - 1) as f64);
            se_cv_loss[m] = (var / nf).sqrt();
        }

        let (min_idx, idx_1se) = select_cv_min_and_1se(&grid, &mean_cv_loss, &se_cv_loss);
        let full_path = Self::fit_path(x, y, groups, Some(&grid), k_len, config)?;
        let best_fit = full_path.fits[min_idx].clone();
        let fit_1se = full_path.fits[idx_1se].clone();

        Ok(GroupLassoCvFit {
            lambda_min: grid[min_idx],
            lambda_1se: grid[idx_1se],
            lambdas: grid,
            mean_cv_loss,
            se_cv_loss,
            best_fit,
            fit_1se,
        })
    }
}

// ============================================================================
// 1.2 SparseGroupLasso (Simon–Friedman–Hastie–Tibshirani 2013; R `SGL` Parity)
// ============================================================================

/// Configuration for [`SparseGroupLasso`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseGroupLassoConfig {
    /// Loss function (`Squared` or `Logistic`; default `Squared`).
    pub loss: PenalizedLoss,
    /// Mixing parameter $\alpha \in \[0, 1\]$ balancing $\ell_1$ ($\alpha$) and group $\ell_2$
    /// ($1 - \alpha$) penalties (default `0.5`).
    pub alpha: f64,
    /// Optional non-negative per-group weights $w_g \ge 0$ (`None` uses $\sqrt{p_g}$).
    pub group_weights: Option<Vec<f64>>,
    /// Include an unpenalized intercept $\beta_0$ (default `true`).
    pub fit_intercept: bool,
    /// Maximum outer block-coordinate sweeps per $\lambda$ (default `5_000`).
    pub max_iter: usize,
    /// Subgradient KKT optimality tolerance (default `1e-8`).
    pub tol: f64,
}

impl Default for SparseGroupLassoConfig {
    fn default() -> Self {
        Self {
            loss: PenalizedLoss::Squared,
            alpha: 0.5,
            group_weights: None,
            fit_intercept: true,
            max_iter: 5_000,
            tol: 1e-8,
        }
    }
}

impl SparseGroupLassoConfig {
    fn validate(&self) -> SoResult<()> {
        validate_probability("SparseGroupLassoConfig::alpha", self.alpha)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SparseGroupLassoConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("SparseGroupLassoConfig::tol", self.tol)?;
        Ok(())
    }
}

/// Fitted [`SparseGroupLasso`] solution at a single penalty value $\lambda$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseGroupLassoFit {
    /// Estimated unpenalized intercept $\hat{\beta}_0$.
    pub intercept: f64,
    /// Estimated slope coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Regularization strength $\lambda \ge 0$.
    pub lambda: f64,
    /// Mixing ratio $\alpha \in \[0, 1\]$.
    pub alpha: f64,
    /// Loss function minimized.
    pub loss: PenalizedLoss,
    /// Partition of features into groups.
    pub groups: Vec<Vec<usize>>,
    /// Terminal penalized objective value.
    pub objective: f64,
    /// Maximum SGL KKT subgradient violation across all groups (and intercept).
    pub max_kkt_violation: f64,
    /// Number of outer sweeps performed.
    pub iterations: usize,
    /// `true` if `max_kkt_violation <= config.tol`.
    pub converged: bool,
}

impl SparseGroupLassoFit {
    /// Predict linear responses $\hat{\eta} = \hat{\beta}_0 + X_{\text{new}}\hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_linear(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_new.ncols() != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "SparseGroupLassoFit::predict_linear columns".to_owned(),
                expected: self.coefficients.len(),
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let mut pred = mat_vec_mul(x_new, &self.coefficients)?;
        for v in &mut pred {
            *v += self.intercept;
        }
        Ok(pred)
    }

    /// Predict on the response scale ($\hat{\eta}$ for `Squared`, $\operatorname{expit}(\hat{\eta})$ for `Logistic`).
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::predict_linear`].
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let mut eta = self.predict_linear(x_new)?;
        if self.loss == PenalizedLoss::Logistic {
            for v in &mut eta {
                *v = expit(*v);
            }
        }
        Ok(eta)
    }

    /// Indices of groups with non-zero coefficient norm $\|\hat{\beta}_g\|_2 > 0$.
    #[must_use]
    pub fn active_groups(&self) -> Vec<usize> {
        self.groups
            .iter()
            .enumerate()
            .filter_map(|(g, idx)| {
                let any_nz = idx.iter().any(|&j| self.coefficients[j] != 0.0);
                any_nz.then_some(g)
            })
            .collect()
    }
}

/// Regularization path returned by [`SparseGroupLasso::fit_path`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseGroupLassoPathFit {
    /// Penalty sequence $\lambda_0, \dots, \lambda_{K-1}$.
    pub lambdas: Vec<f64>,
    /// Fitted models aligned with `lambdas`.
    pub fits: Vec<SparseGroupLassoFit>,
}

/// Cross-validated [`SparseGroupLasso`] selection result returned by [`SparseGroupLasso::fit_cv`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseGroupLassoCvFit {
    /// Candidate penalty sequence.
    pub lambdas: Vec<f64>,
    /// Mean out-of-fold validation loss per $\lambda$.
    pub mean_cv_loss: Vec<f64>,
    /// Standard error of out-of-fold validation loss per $\lambda$.
    pub se_cv_loss: Vec<f64>,
    /// Penalty achieving minimum mean CV loss.
    pub lambda_min: f64,
    /// Largest penalty within one standard error of `lambda_min`.
    pub lambda_1se: f64,
    /// Refitted model on full data at `lambda_min`.
    pub best_fit: SparseGroupLassoFit,
    /// Refitted model on full data at `lambda_1se`.
    pub fit_1se: SparseGroupLassoFit,
}

/// Exact composite SGL proximal operator:
/// $u = \mathcal{S}_{\ell_1}(z, t \alpha \lambda)$, then block soft-threshold by $t (1 - \alpha) \lambda w_g$.
fn sgl_prox_into(z: &[f64], t_l1: f64, t_l2: f64, out: &mut [f64]) {
    let mut u_norm_sq = 0.0_f64;
    for (o, &zi) in out.iter_mut().zip(z.iter()) {
        let u = soft_thresh(zi, t_l1);
        *o = u;
        u_norm_sq += u * u;
    }
    let u_norm = u_norm_sq.sqrt();
    if u_norm <= t_l2 || u_norm == 0.0 {
        out.fill(0.0);
    } else if t_l2 > 0.0 {
        let scale = 1.0 - t_l2 / u_norm;
        for o in out.iter_mut() {
            *o *= scale;
        }
    }
}

/// Exact analytical $\lambda_{\max, g}$ for a single group $g$ solving
/// $\|\mathcal{S}_{\ell_1}(g_g, \alpha\lambda)\|_2 = (1 - \alpha)\lambda w_g$.
///
/// Includes the exact linear-root guard (`#295 #1`) when $|A| \le 10^{-14} \max(1, m \alpha^2)$,
/// which triggers at the exact default $\alpha = 0.5, w_g = \sqrt{p_g}, m = p_g$.
fn sgl_group_lambda_max(grad_g: &[f64], alpha: f64, w_g: f64) -> f64 {
    if grad_g.is_empty() {
        return 0.0;
    }
    let max_abs = grad_g.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 {
        return 0.0;
    }
    if alpha <= 0.0 {
        return if w_g > 0.0 {
            plain_l2(grad_g) / w_g
        } else {
            0.0
        };
    }
    if alpha >= 1.0 {
        return max_abs;
    }
    if w_g <= 0.0 {
        return max_abs / alpha;
    }

    let mut abs_sorted: Vec<f64> = grad_g.iter().map(|&v| v.abs()).collect();
    abs_sorted.sort_by(|a, b| b.total_cmp(a));
    abs_sorted.push(0.0);

    let pg = grad_g.len();
    let one_m_a_w_sq = (1.0 - alpha) * (1.0 - alpha) * w_g * w_g;
    let mut sum_abs = 0.0_f64;
    let mut sum_sq = 0.0_f64;

    for m in 1..=pg {
        let gm = abs_sorted[m - 1];
        sum_abs += gm;
        sum_sq += gm * gm;
        let lo = abs_sorted[m] / alpha;
        let hi = gm / alpha;

        // Evaluate phi(lambda) = sum_{j=1}^m (g_(j) - alpha*lam)^2 - (1-alpha)^2 w_g^2 lam^2
        let a_coeff = (m as f64) * alpha * alpha - one_m_a_w_sq;
        let b_coeff = -2.0 * alpha * sum_abs;
        let c_coeff = sum_sq;

        let phi_lo = a_coeff * lo * lo + b_coeff * lo + c_coeff;
        let phi_hi = a_coeff * hi * hi + b_coeff * hi + c_coeff;

        if phi_lo >= -1e-14 * sum_sq && phi_hi <= 1e-14 * sum_sq {
            // Exact linear-root guard (#295 #1) when quadratic coefficient A vanishes
            // (e.g. alpha = 0.5, w_g = sqrt(p_g), m = p_g => A == 0 identically).
            let root = if a_coeff.abs() <= 1e-14 * 1.0_f64.max((m as f64) * alpha * alpha) {
                if b_coeff.abs() > 0.0 {
                    -c_coeff / b_coeff
                } else {
                    lo
                }
            } else {
                let disc = (b_coeff * b_coeff - 4.0 * a_coeff * c_coeff).max(0.0);
                let s = disc.sqrt();
                // Since b_coeff < 0, q = -0.5*(b_coeff - s) > 0 is cancellation-free,
                // and c_coeff / q = 2*c / (-b + sqrt(b^2 - 4ac)) is ALWAYS the exact
                // decreasing crossing root for both A > 0 and A < 0.
                let q = -0.5 * (b_coeff - s);
                if q > 0.0 {
                    c_coeff / q
                } else {
                    (-b_coeff - s) / (2.0 * a_coeff)
                }
            };
            return root.clamp(lo, hi);
        }
    }
    max_abs / alpha
}

struct SglGroupBlock {
    cols: Vec<Vec<f64>>,
    /// Precomputed $\frac{1}{n} X_g^\top X_g$ for fast $O(p_g^2)$ inner FISTA under `Squared` loss.
    gram: Option<Mat<f64>>,
    gamma: f64,
    weight: f64,
    orig_indices: Vec<usize>,
}

struct SglWorkspace {
    n: usize,
    p: usize,
    y_work: Vec<f64>,
    y_mean: f64,
    x_means: Vec<f64>,
    groups: Vec<SglGroupBlock>,
    loss: PenalizedLoss,
    alpha: f64,
    fit_intercept: bool,
}

impl SglWorkspace {
    fn build(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[Vec<usize>],
        weights: &[f64],
        config: &SparseGroupLassoConfig,
    ) -> SoResult<Self> {
        let n = x.nrows();
        let p = x.ncols();
        let raw_cols = extract_columns(x);
        let center_sq = config.fit_intercept && config.loss == PenalizedLoss::Squared;

        let mut x_means = vec![0.0_f64; p];
        let mut work_cols = Vec::with_capacity(p);
        for j in 0..p {
            if center_sq {
                let parts = accurate_mean_and_residuals(&raw_cols[j])?;
                x_means[j] = parts.mean;
                work_cols.push(parts.residuals);
            } else {
                work_cols.push(raw_cols[j].clone());
            }
        }
        let (y_mean, y_work) = if center_sq {
            let parts = accurate_mean_and_residuals(y)?;
            (parts.mean, parts.residuals)
        } else {
            (0.0, y.to_vec())
        };

        let inv_n = 1.0 / (n as f64);
        let mut etas = Vec::with_capacity(groups.len());
        let mut grams: Vec<Option<Mat<f64>>> = Vec::with_capacity(groups.len());
        for grp in groups {
            let pg = grp.len();
            let mut g_mat = Mat::zeros(pg, pg);
            for a in 0..pg {
                let ca = &work_cols[grp[a]];
                g_mat[(a, a)] = inv_n * plain_dot(ca, ca);
                for b in (a + 1)..pg {
                    let v = inv_n * plain_dot(ca, &work_cols[grp[b]]);
                    g_mat[(a, b)] = v;
                    g_mat[(b, a)] = v;
                }
            }
            let eig = SymEigSolver::eigenvalues_only_with_par(g_mat.as_ref(), Par::Seq)?;
            etas.push(eig.last().copied().unwrap_or(0.0).max(0.0));
            if config.loss == PenalizedLoss::Squared {
                grams.push(Some(g_mat));
            } else {
                grams.push(None);
            }
        }

        let max_eta = etas.iter().copied().fold(0.0_f64, f64::max);
        let degen_tol = 1e-15 * max_eta;
        let mut blocks = Vec::with_capacity(groups.len());
        for (g_idx, grp) in groups.iter().enumerate() {
            let eta_g = etas[g_idx];
            let gamma = if eta_g <= degen_tol {
                0.0
            } else {
                match config.loss {
                    PenalizedLoss::Squared => eta_g * (1.0 + 1e-12),
                    PenalizedLoss::Logistic => 0.25 * eta_g * (1.0 + 1e-12),
                }
            };
            let cols: Vec<Vec<f64>> = grp.iter().map(|&j| work_cols[j].clone()).collect();
            blocks.push(SglGroupBlock {
                cols,
                gram: grams[g_idx].take(),
                gamma,
                weight: weights[g_idx],
                orig_indices: grp.clone(),
            });
        }

        Ok(Self {
            n,
            p,
            y_work,
            y_mean,
            x_means,
            groups: blocks,
            loss: config.loss,
            alpha: config.alpha,
            fit_intercept: config.fit_intercept,
        })
    }

    fn grad_group(&self, g: usize, resid_or_eta: &[f64], out: &mut [f64]) {
        let inv_n = 1.0 / (self.n as f64);
        let grp = &self.groups[g];
        match self.loss {
            PenalizedLoss::Squared => {
                for (a, col) in grp.cols.iter().enumerate() {
                    out[a] = -inv_n * plain_dot(col, resid_or_eta);
                }
            }
            PenalizedLoss::Logistic => {
                for (a, col) in grp.cols.iter().enumerate() {
                    let mut acc = 0.0_f64;
                    for ((&xij, &yi), &ei) in
                        col.iter().zip(self.y_work.iter()).zip(resid_or_eta.iter())
                    {
                        acc += xij * (expit(ei) - yi);
                    }
                    out[a] = inv_n * acc;
                }
            }
        }
    }

    fn compute_lambda_max(&self) -> SoResult<f64> {
        let null_state = match self.loss {
            PenalizedLoss::Squared => self.y_work.clone(),
            PenalizedLoss::Logistic => {
                let b0 = if self.fit_intercept {
                    null_logistic_intercept(&self.y_work)?
                } else {
                    0.0
                };
                vec![b0; self.n]
            }
        };
        let mut lmax = 0.0_f64;
        for (g, grp) in self.groups.iter().enumerate() {
            if grp.gamma == 0.0 {
                continue;
            }
            let mut dg = vec![0.0_f64; grp.cols.len()];
            self.grad_group(g, &null_state, &mut dg);
            let lg = sgl_group_lambda_max(&dg, self.alpha, grp.weight);
            if lg > lmax {
                lmax = lg;
            }
        }
        Ok(lmax)
    }

    fn all_group_grads(&self, resid_or_eta: &[f64]) -> Vec<Vec<f64>> {
        let mut out = Vec::with_capacity(self.groups.len());
        for (g, grp) in self.groups.iter().enumerate() {
            let mut dg = vec![0.0_f64; grp.cols.len()];
            if grp.gamma > 0.0 {
                self.grad_group(g, resid_or_eta, &mut dg);
            }
            out.push(dg);
        }
        out
    }

    fn group_kkt_violation(
        &self,
        g: usize,
        beta_g: &[f64],
        resid_or_eta: &[f64],
        lambda: f64,
    ) -> f64 {
        let grp = &self.groups[g];
        if grp.gamma == 0.0 {
            return 0.0;
        }
        let mut dg = vec![0.0_f64; grp.cols.len()];
        self.grad_group(g, resid_or_eta, &mut dg);
        let l1 = self.alpha * lambda;
        let l2 = (1.0 - self.alpha) * lambda * grp.weight;
        let norm_b = plain_l2(beta_g);
        if norm_b == 0.0 {
            let mut s_norm_sq = 0.0_f64;
            for &d in &dg {
                let s = soft_thresh(d, l1);
                s_norm_sq += s * s;
            }
            (s_norm_sq.sqrt() - l2).max(0.0)
        } else {
            let mut max_v = 0.0_f64;
            for (&d, &b) in dg.iter().zip(beta_g.iter()) {
                let q = d + l2 * (b / norm_b);
                let v = if b != 0.0 {
                    (q + l1 * b.signum()).abs()
                } else {
                    (q.abs() - l1).max(0.0)
                };
                if v > max_v {
                    max_v = v;
                }
            }
            max_v
        }
    }

    fn intercept_kkt_violation(&self, resid_or_eta: &[f64]) -> f64 {
        if !self.fit_intercept || self.loss == PenalizedLoss::Squared {
            return 0.0;
        }
        let mut acc = 0.0_f64;
        for (&yi, &ei) in self.y_work.iter().zip(resid_or_eta.iter()) {
            acc += expit(ei) - yi;
        }
        acc.abs() / (self.n as f64)
    }

    fn objective(&self, resid_or_eta: &[f64], betas: &[Vec<f64>], lambda: f64) -> f64 {
        let data_loss = match self.loss {
            PenalizedLoss::Squared => squared_loss_from_resid(resid_or_eta),
            PenalizedLoss::Logistic => logistic_loss_from_eta(&self.y_work, resid_or_eta),
        };
        let mut l1_sum = 0.0_f64;
        let mut l2_sum = 0.0_f64;
        for (grp, bg) in self.groups.iter().zip(betas.iter()) {
            for &b in bg {
                l1_sum += b.abs();
            }
            if grp.weight > 0.0 {
                l2_sum += grp.weight * plain_l2(bg);
            }
        }
        data_loss + self.alpha * lambda * l1_sum + (1.0 - self.alpha) * lambda * l2_sum
    }

    fn init_state(&self) -> SoResult<(f64, Vec<Vec<f64>>, Vec<f64>)> {
        let betas: Vec<Vec<f64>> = self
            .groups
            .iter()
            .map(|grp| vec![0.0_f64; grp.cols.len()])
            .collect();
        match self.loss {
            PenalizedLoss::Squared => Ok((0.0, betas, self.y_work.clone())),
            PenalizedLoss::Logistic => {
                let b0 = if self.fit_intercept {
                    null_logistic_intercept(&self.y_work)?
                } else {
                    0.0
                };
                Ok((b0, betas, vec![b0; self.n]))
            }
        }
    }

    /// Solve one group's composite SGL block subproblem via Nesterov FISTA with
    /// O'Donoghue–Candès adaptive restart, immediately updating shared `resid_or_eta`.
    fn update_group_fista(
        &self,
        g: usize,
        beta_g: &mut [f64],
        resid_or_eta: &mut [f64],
        lambda: f64,
        inner_tol: f64,
    ) -> f64 {
        let grp = &self.groups[g];
        let dim = grp.cols.len();
        if dim == 0 || grp.gamma == 0.0 {
            return 0.0;
        }
        let step = 1.0 / grp.gamma;
        let t_l1 = step * self.alpha * lambda;
        let t_l2 = step * (1.0 - self.alpha) * lambda * grp.weight;
        let old_beta = beta_g.to_vec();

        // Fast zero-check: if group is currently zero and ||S(grad, alpha*lam)||_2 <= (1-alpha)*lam*w_g, stay zero.
        let mut g0 = vec![0.0_f64; dim];
        self.grad_group(g, resid_or_eta, &mut g0);
        if beta_g.iter().all(|&v| v == 0.0) {
            let l1 = self.alpha * lambda;
            let l2 = (1.0 - self.alpha) * lambda * grp.weight;
            let mut s_sq = 0.0_f64;
            for &d in &g0 {
                let s = soft_thresh(d, l1);
                s_sq += s * s;
            }
            if s_sq.sqrt() <= l2 {
                return 0.0;
            }
        }

        match self.loss {
            PenalizedLoss::Squared => {
                // Precomputed Gram: grad(omega) = G_g * omega - c_g, where c_g = G_g * beta_old - grad(beta_old).
                let Some(ref gram) = grp.gram else {
                    return 0.0;
                };
                let mut c_g = vec![0.0_f64; dim];
                for a in 0..dim {
                    let mut gb = 0.0_f64;
                    for b in 0..dim {
                        gb += gram[(a, b)] * old_beta[b];
                    }
                    c_g[a] = gb - g0[a];
                }

                let mut omega = old_beta.clone();
                let mut prev = old_beta.clone();
                let mut next = vec![0.0_f64; dim];
                let mut z_vec = vec![0.0_f64; dim];
                let mut s_mom = 1.0_f64;

                for _ in 0..200 {
                    for a in 0..dim {
                        let mut g_om = -c_g[a];
                        for b in 0..dim {
                            g_om += gram[(a, b)] * omega[b];
                        }
                        z_vec[a] = omega[a] - step * g_om;
                    }
                    sgl_prox_into(&z_vec, t_l1, t_l2, &mut next);

                    // O'Donoghue-Candes adaptive restart: <omega - next, next - prev> > 0
                    let mut restart_dot = 0.0_f64;
                    let mut step_diff = 0.0_f64;
                    for a in 0..dim {
                        let d_np = next[a] - prev[a];
                        restart_dot += (omega[a] - next[a]) * d_np;
                        step_diff = step_diff.max(d_np.abs());
                    }
                    if restart_dot > 0.0 {
                        s_mom = 1.0;
                        omega.copy_from_slice(&next);
                    } else {
                        let s_next = 0.5 * (1.0 + (1.0 + 4.0 * s_mom * s_mom).sqrt());
                        let mom = (s_mom - 1.0) / s_next;
                        for a in 0..dim {
                            omega[a] = next[a] + mom * (next[a] - prev[a]);
                        }
                        s_mom = s_next;
                    }
                    prev.copy_from_slice(&next);
                    if step_diff <= inner_tol {
                        break;
                    }
                }
                beta_g.copy_from_slice(&prev);
                let mut max_delta = 0.0_f64;
                for a in 0..dim {
                    let delta = beta_g[a] - old_beta[a];
                    if delta != 0.0 {
                        max_delta = max_delta.max(delta.abs());
                        let col = &grp.cols[a];
                        for (ri, &xij) in resid_or_eta.iter_mut().zip(col.iter()) {
                            *ri -= delta * xij;
                        }
                    }
                }
                max_delta
            }
            PenalizedLoss::Logistic => {
                // Separate eta_other = eta - X_g beta_old so inner FISTA evaluates eta = eta_other + X_g omega cleanly.
                let mut eta_other = resid_or_eta.to_vec();
                for a in 0..dim {
                    let b_old = old_beta[a];
                    if b_old != 0.0 {
                        let col = &grp.cols[a];
                        for (ei, &xij) in eta_other.iter_mut().zip(col.iter()) {
                            *ei -= b_old * xij;
                        }
                    }
                }
                let mut eta_tmp = vec![0.0_f64; self.n];
                let mut omega = old_beta.clone();
                let mut prev = old_beta.clone();
                let mut next = vec![0.0_f64; dim];
                let mut grad_om = vec![0.0_f64; dim];
                let mut z_vec = vec![0.0_f64; dim];
                let mut s_mom = 1.0_f64;

                for _ in 0..50 {
                    eta_tmp.copy_from_slice(&eta_other);
                    for a in 0..dim {
                        let oa = omega[a];
                        if oa != 0.0 {
                            let col = &grp.cols[a];
                            for (ei, &xij) in eta_tmp.iter_mut().zip(col.iter()) {
                                *ei += oa * xij;
                            }
                        }
                    }
                    self.grad_group(g, &eta_tmp, &mut grad_om);
                    for a in 0..dim {
                        z_vec[a] = omega[a] - step * grad_om[a];
                    }
                    sgl_prox_into(&z_vec, t_l1, t_l2, &mut next);

                    let mut restart_dot = 0.0_f64;
                    let mut step_diff = 0.0_f64;
                    for a in 0..dim {
                        let d_np = next[a] - prev[a];
                        restart_dot += (omega[a] - next[a]) * d_np;
                        step_diff = step_diff.max(d_np.abs());
                    }
                    if restart_dot > 0.0 {
                        s_mom = 1.0;
                        omega.copy_from_slice(&next);
                    } else {
                        let s_next = 0.5 * (1.0 + (1.0 + 4.0 * s_mom * s_mom).sqrt());
                        let mom = (s_mom - 1.0) / s_next;
                        for a in 0..dim {
                            omega[a] = next[a] + mom * (next[a] - prev[a]);
                        }
                        s_mom = s_next;
                    }
                    prev.copy_from_slice(&next);
                    if step_diff <= inner_tol {
                        break;
                    }
                }
                beta_g.copy_from_slice(&prev);
                resid_or_eta.copy_from_slice(&eta_other);
                let mut max_delta = 0.0_f64;
                for a in 0..dim {
                    let b_new = beta_g[a];
                    max_delta = max_delta.max((b_new - old_beta[a]).abs());
                    if b_new != 0.0 {
                        let col = &grp.cols[a];
                        for (ei, &xij) in resid_or_eta.iter_mut().zip(col.iter()) {
                            *ei += b_new * xij;
                        }
                    }
                }
                max_delta
            }
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "warm-started internal SGL path solver state"
    )]
    fn solve_warm(
        &self,
        lambda: f64,
        prev_lambda: Option<f64>,
        prev_grads: Option<&[Vec<f64>]>,
        beta0_work: &mut f64,
        betas: &mut [Vec<f64>],
        resid_or_eta: &mut [f64],
        max_iter: usize,
        tol: f64,
    ) -> (usize, f64, bool) {
        let n_groups = self.groups.len();
        let mut in_active = vec![false; n_groups];
        let mut in_strong = vec![false; n_groups];

        for g in 0..n_groups {
            let grp = &self.groups[g];
            if grp.gamma == 0.0 {
                continue;
            }
            let is_nz = betas[g].iter().any(|&v| v != 0.0);
            if grp.weight == 0.0 || is_nz {
                in_active[g] = true;
                in_strong[g] = true;
            } else if let (Some(plam), Some(pg)) = (prev_lambda, prev_grads) {
                let mut s_sq = 0.0_f64;
                for &d in &pg[g] {
                    let s = soft_thresh(d, self.alpha * lambda);
                    s_sq += s * s;
                }
                let thresh = (1.0 - self.alpha) * grp.weight * (2.0 * lambda - plam);
                if s_sq.sqrt() >= thresh {
                    in_strong[g] = true;
                }
            } else {
                in_strong[g] = true;
            }
        }

        if !in_active.iter().any(|&a| a) {
            in_active.copy_from_slice(&in_strong);
        }

        let mut total_iters = 0usize;
        let inner_tol = (tol * 1e-2).min(1e-11);

        'outer: while total_iters < max_iter {
            while total_iters < max_iter {
                total_iters += 1;
                let mut max_diff = 0.0_f64;

                if self.fit_intercept && self.loss == PenalizedLoss::Logistic {
                    let old_b0 = *beta0_work;
                    update_logistic_intercept(&self.y_work, resid_or_eta, beta0_work);
                    max_diff = max_diff.max((*beta0_work - old_b0).abs());
                }

                for g in 0..n_groups {
                    if !in_active[g] {
                        continue;
                    }
                    let d =
                        self.update_group_fista(g, &mut betas[g], resid_or_eta, lambda, inner_tol);
                    if d > max_diff {
                        max_diff = d;
                    }
                }

                if max_diff <= tol * 0.1 {
                    let mut act_viol = self.intercept_kkt_violation(resid_or_eta);
                    for g in 0..n_groups {
                        if in_active[g] {
                            let v = self.group_kkt_violation(g, &betas[g], resid_or_eta, lambda);
                            if v > act_viol {
                                act_viol = v;
                            }
                        }
                    }
                    if act_viol <= tol {
                        break;
                    }
                }
            }

            let mut strong_added = false;
            for g in 0..n_groups {
                if in_strong[g] && !in_active[g] {
                    let v = self.group_kkt_violation(g, &betas[g], resid_or_eta, lambda);
                    if v > tol {
                        in_active[g] = true;
                        strong_added = true;
                    }
                }
            }
            if strong_added {
                continue 'outer;
            }

            let mut max_viol = self.intercept_kkt_violation(resid_or_eta);
            let mut full_added = false;
            for g in 0..n_groups {
                let v = self.group_kkt_violation(g, &betas[g], resid_or_eta, lambda);
                if v > max_viol {
                    max_viol = v;
                }
                if v > tol && !in_active[g] {
                    in_active[g] = true;
                    in_strong[g] = true;
                    full_added = true;
                }
            }
            if !full_added && max_viol <= tol {
                return (total_iters, max_viol, true);
            }
            if !full_added && total_iters >= max_iter {
                break 'outer;
            }
        }

        let mut max_viol = self.intercept_kkt_violation(resid_or_eta);
        for (g, beta_g) in betas.iter().enumerate().take(n_groups) {
            let v = self.group_kkt_violation(g, beta_g, resid_or_eta, lambda);
            if v > max_viol {
                max_viol = v;
            }
        }
        (total_iters, max_viol, max_viol <= tol)
    }

    fn assemble_coefficients(&self, beta0_work: f64, betas: &[Vec<f64>]) -> (f64, Vec<f64>) {
        let mut coef = vec![0.0_f64; self.p];
        for (grp, bg) in self.groups.iter().zip(betas.iter()) {
            for (&j, &val) in grp.orig_indices.iter().zip(bg.iter()) {
                coef[j] = val;
            }
        }
        let intercept = match (self.fit_intercept, self.loss) {
            (true, PenalizedLoss::Squared) => {
                compensated_intercept(self.y_mean, &self.x_means, &coef)
            }
            (true, PenalizedLoss::Logistic) => beta0_work,
            (false, _) => 0.0,
        };
        (intercept, coef)
    }
}

/// Sparse Group Lasso regression (Simon, Friedman, Hastie & Tibshirani 2013).
#[derive(Debug, Clone, Copy)]
pub struct SparseGroupLasso;

impl SparseGroupLasso {
    /// Compute the exact analytical $\lambda_{\max}$ at which all penalized groups are zero.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or invalid group partition.
    pub fn lambda_max(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[Vec<usize>],
        config: &SparseGroupLassoConfig,
    ) -> SoResult<f64> {
        let (_, p) = validate_xy("SparseGroupLasso::lambda_max", x, y)?;
        config.validate()?;
        if config.loss == PenalizedLoss::Logistic {
            validate_logistic_y("SparseGroupLasso::lambda_max", y)?;
        }
        let weights = validate_groups_and_weights(
            "SparseGroupLasso::lambda_max",
            p,
            groups,
            config.group_weights.as_deref(),
        )?;
        let ws = SglWorkspace::build(x, y, groups, &weights, config)?;
        ws.compute_lambda_max()
    }

    /// Fit [`SparseGroupLasso`] at a single regularization strength `lambda >= 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or negative `lambda`.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[Vec<usize>],
        lambda: f64,
        config: &SparseGroupLassoConfig,
    ) -> SoResult<SparseGroupLassoFit> {
        let (_, p) = validate_xy("SparseGroupLasso::fit", x, y)?;
        validate_non_negative("lambda", lambda)?;
        config.validate()?;
        if config.loss == PenalizedLoss::Logistic {
            validate_logistic_y("SparseGroupLasso::fit", y)?;
        }
        let weights = validate_groups_and_weights(
            "SparseGroupLasso::fit",
            p,
            groups,
            config.group_weights.as_deref(),
        )?;
        let ws = SglWorkspace::build(x, y, groups, &weights, config)?;
        let (mut b0, mut betas, mut state) = ws.init_state()?;
        let (iters, max_viol, converged) = ws.solve_warm(
            lambda,
            None,
            None,
            &mut b0,
            &mut betas,
            &mut state,
            config.max_iter,
            config.tol,
        );
        let obj = ws.objective(&state, &betas, lambda);
        let (intercept, coefficients) = ws.assemble_coefficients(b0, &betas);
        Ok(SparseGroupLassoFit {
            intercept,
            coefficients,
            lambda,
            alpha: config.alpha,
            loss: config.loss,
            groups: groups.to_vec(),
            objective: obj,
            max_kkt_violation: max_viol,
            iterations: iters,
            converged,
        })
    }

    /// Fit a warm-started [`SparseGroupLasso`] regularization path.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or empty/negative `lambdas`.
    pub fn fit_path(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[Vec<usize>],
        lambdas: Option<&[f64]>,
        n_lambdas: usize,
        config: &SparseGroupLassoConfig,
    ) -> SoResult<SparseGroupLassoPathFit> {
        let (n, p) = validate_xy("SparseGroupLasso::fit_path", x, y)?;
        config.validate()?;
        if config.loss == PenalizedLoss::Logistic {
            validate_logistic_y("SparseGroupLasso::fit_path", y)?;
        }
        let weights = validate_groups_and_weights(
            "SparseGroupLasso::fit_path",
            p,
            groups,
            config.group_weights.as_deref(),
        )?;
        let ws = SglWorkspace::build(x, y, groups, &weights, config)?;
        let grid: Vec<f64> = match lambdas {
            Some(lams) => {
                if lams.is_empty() {
                    return Err(SoError::InvalidInput(
                        "SparseGroupLasso::fit_path: `lambdas` must be non-empty".to_owned(),
                    ));
                }
                validate_finite_slice("lambdas", lams)?;
                for (i, &l) in lams.iter().enumerate() {
                    if l < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "SparseGroupLasso::fit_path: lambdas[{i}] must be non-negative, got {l}"
                        )));
                    }
                }
                lams.to_vec()
            }
            None => {
                if n_lambdas == 0 {
                    return Err(SoError::InvalidInput(
                        "SparseGroupLasso::fit_path: `n_lambdas` must be at least 1".to_owned(),
                    ));
                }
                let lmax = ws.compute_lambda_max()?;
                if lmax <= 0.0 {
                    vec![0.0; n_lambdas]
                } else {
                    let ratio = if n < p { 1e-2 } else { 1e-3 };
                    log_lambda_grid(lmax * ratio, lmax, n_lambdas)?
                }
            }
        };

        let (mut b0, mut betas, mut state) = ws.init_state()?;
        let mut fits = Vec::with_capacity(grid.len());
        let mut prev_lam: Option<f64> = None;
        let mut prev_grads: Option<Vec<Vec<f64>>> = None;

        for &lam in &grid {
            let use_strong = prev_lam.is_some_and(|pl| lam < pl);
            let (iters, max_viol, converged) = ws.solve_warm(
                lam,
                if use_strong { prev_lam } else { None },
                if use_strong {
                    prev_grads.as_deref()
                } else {
                    None
                },
                &mut b0,
                &mut betas,
                &mut state,
                config.max_iter,
                config.tol,
            );
            let obj = ws.objective(&state, &betas, lam);
            let (intercept, coefficients) = ws.assemble_coefficients(b0, &betas);
            fits.push(SparseGroupLassoFit {
                intercept,
                coefficients,
                lambda: lam,
                alpha: config.alpha,
                loss: config.loss,
                groups: groups.to_vec(),
                objective: obj,
                max_kkt_violation: max_viol,
                iterations: iters,
                converged,
            });
            prev_lam = Some(lam);
            prev_grads = Some(ws.all_group_grads(&state));
        }

        Ok(SparseGroupLassoPathFit {
            lambdas: grid,
            fits,
        })
    }

    /// Select optimal [`SparseGroupLasso`] penalty via Rayon-parallel $K$-fold CV.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or insufficient observations for `n_folds`.
    pub fn fit_cv(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[Vec<usize>],
        lambdas: Option<&[f64]>,
        n_folds: usize,
        seed: u64,
        config: &SparseGroupLassoConfig,
    ) -> SoResult<SparseGroupLassoCvFit> {
        let (n, p) = validate_xy("SparseGroupLasso::fit_cv", x, y)?;
        config.validate()?;
        if config.loss == PenalizedLoss::Logistic {
            validate_logistic_y("SparseGroupLasso::fit_cv", y)?;
        }
        let weights = validate_groups_and_weights(
            "SparseGroupLasso::fit_cv",
            p,
            groups,
            config.group_weights.as_deref(),
        )?;
        let ws_full = SglWorkspace::build(x, y, groups, &weights, config)?;
        let grid: Vec<f64> = match lambdas {
            Some(lams) => {
                if lams.is_empty() {
                    return Err(SoError::InvalidInput(
                        "SparseGroupLasso::fit_cv: `lambdas` must be non-empty".to_owned(),
                    ));
                }
                validate_finite_slice("lambdas", lams)?;
                for (i, &l) in lams.iter().enumerate() {
                    if l < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "SparseGroupLasso::fit_cv: lambdas[{i}] must be non-negative, got {l}"
                        )));
                    }
                }
                lams.to_vec()
            }
            None => {
                let lmax = ws_full.compute_lambda_max()?;
                if lmax <= 0.0 {
                    vec![0.0]
                } else {
                    let ratio = if n < p { 1e-2 } else { 1e-3 };
                    log_lambda_grid(lmax * ratio, lmax, 30)?
                }
            }
        };

        let mut rng = SoRng::seed(seed);
        let folds = rng.kfold_indices(n, n_folds)?;
        let k_len = grid.len();

        let fold_losses: Vec<Vec<f64>> = (0..n_folds)
            .into_par_iter()
            .map(|f| -> SoResult<Vec<f64>> {
                let val_idx = &folds[f];
                let mut is_val = vec![false; n];
                for &idx in val_idx {
                    is_val[idx] = true;
                }
                let train_idx: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
                let x_tr = subset_rows_mat(x, &train_idx);
                let y_tr = subset_slice(y, &train_idx);
                let x_va = subset_rows_mat(x, val_idx);
                let y_va = subset_slice(y, val_idx);

                let path =
                    Self::fit_path(x_tr.as_ref(), &y_tr, groups, Some(&grid), k_len, config)?;
                let mut losses = Vec::with_capacity(k_len);
                for fit in &path.fits {
                    let eta = fit.predict_linear(x_va.as_ref())?;
                    losses.push(fold_eval_loss(&y_va, &eta, config.loss));
                }
                Ok(losses)
            })
            .collect::<SoResult<Vec<_>>>()?;

        let mut mean_cv_loss = vec![0.0_f64; k_len];
        let mut se_cv_loss = vec![0.0_f64; k_len];
        let nf = n_folds as f64;
        for m in 0..k_len {
            let vals: Vec<f64> = fold_losses.iter().map(|fl| fl[m]).collect();
            let parts = accurate_mean_and_residuals(&vals)?;
            mean_cv_loss[m] = parts.mean;
            let var = plain_dot(&parts.residuals, &parts.residuals) / ((n_folds - 1) as f64);
            se_cv_loss[m] = (var / nf).sqrt();
        }

        let (min_idx, idx_1se) = select_cv_min_and_1se(&grid, &mean_cv_loss, &se_cv_loss);
        let full_path = Self::fit_path(x, y, groups, Some(&grid), k_len, config)?;
        let best_fit = full_path.fits[min_idx].clone();
        let fit_1se = full_path.fits[idx_1se].clone();

        Ok(SparseGroupLassoCvFit {
            lambda_min: grid[min_idx],
            lambda_1se: grid[idx_1se],
            lambdas: grid,
            mean_cv_loss,
            se_cv_loss,
            best_fit,
            fit_1se,
        })
    }
}

// ============================================================================
// 1.3 FusedLasso (Exact O(n) Condat 1D FLSA + 1D/General-Graph Regression)
// ============================================================================

/// Exact $O(n)$ Condat (2013) taut-string dynamic programming solver for 1D total variation:
/// $\arg\min_\beta \frac{1}{2}\|y - \beta\|_2^2 + \lambda \sum_{k=0}^{n-2} |\beta_{k+1} - \beta_k|$.
fn tv1d_condat(y: &[f64], lambda: f64) -> Vec<f64> {
    let n = y.len();
    if n <= 1 || lambda == 0.0 {
        return y.to_vec();
    }
    let mut out = vec![0.0_f64; n];
    let mut k = 0usize;
    let mut k0 = 0usize;
    let mut k_minus = 0usize;
    let mut k_plus = 0usize;
    let mut v_low = y[0] - lambda;
    let mut v_high = y[0] + lambda;
    let mut u_low = lambda;
    let mut u_high = -lambda;

    loop {
        while k < n - 1 {
            if y[k + 1] + u_low < v_low - lambda {
                for slot in &mut out[k0..=k_minus] {
                    *slot = v_low;
                }
                let next_k = k_minus + 1;
                k = next_k;
                k0 = next_k;
                k_minus = next_k;
                k_plus = next_k;
                v_low = y[k];
                v_high = y[k] + 2.0 * lambda;
                u_low = lambda;
                u_high = -lambda;
            } else if y[k + 1] + u_high > v_high + lambda {
                for slot in &mut out[k0..=k_plus] {
                    *slot = v_high;
                }
                let next_k = k_plus + 1;
                k = next_k;
                k0 = next_k;
                k_minus = next_k;
                k_plus = next_k;
                v_high = y[k];
                v_low = y[k] - 2.0 * lambda;
                u_low = lambda;
                u_high = -lambda;
            } else {
                k += 1;
                u_low += y[k] - v_low;
                u_high += y[k] - v_high;
                if u_low >= lambda {
                    v_low += (u_low - lambda) / ((k - k0 + 1) as f64);
                    u_low = lambda;
                    k_minus = k;
                }
                if u_high <= -lambda {
                    v_high += (u_high + lambda) / ((k - k0 + 1) as f64);
                    u_high = -lambda;
                    k_plus = k;
                }
            }
        }

        if u_low < 0.0 && k_minus + 1 < n {
            for slot in &mut out[k0..=k_minus] {
                *slot = v_low;
            }
            let next_k = k_minus + 1;
            k = next_k;
            k0 = next_k;
            k_minus = next_k;
            k_plus = next_k;
            v_low = y[k];
            v_high = y[k] + 2.0 * lambda;
            u_low = lambda;
            u_high = -lambda;
        } else if u_high > 0.0 && k_plus + 1 < n {
            for slot in &mut out[k0..=k_plus] {
                *slot = v_high;
            }
            let next_k = k_plus + 1;
            k = next_k;
            k0 = next_k;
            k_minus = next_k;
            k_plus = next_k;
            v_high = y[k];
            v_low = y[k] - 2.0 * lambda;
            u_low = lambda;
            u_high = -lambda;
        } else {
            let final_val = v_low + u_low / ((n - k0) as f64);
            for slot in &mut out[k0..n] {
                *slot = final_val;
            }
            break;
        }
    }
    out
}

/// Exact $O(n)$ 1D Fused Lasso Signal Approximator (FLSA):
///
/// $$\hat{\beta}(\lambda_1, \lambda_2) = \arg\min_{\beta \in \mathbb{R}^n} \frac{1}{2}\|y - \beta\|_2^2 + \lambda_1 \|\beta\|_1 + \lambda_2 \sum_{k=0}^{n-2} |\beta_{k+1} - \beta_k|.$$
///
/// Uses Condat (2013) exact taut-string DP for the total-variation term followed by
/// Friedman et al. (2007, Theorem 1) exact elementwise soft-thresholding by `lambda_1`.
///
/// # Errors
///
/// Returns [`SoError`] if `y` is non-finite or `lambda_1 < 0` / `lambda_2 < 0`.
pub fn flsa_1d(y: &[f64], lambda_1: f64, lambda_2: f64) -> SoResult<Vec<f64>> {
    validate_finite_slice("y", y)?;
    validate_non_negative("lambda_1", lambda_1)?;
    validate_non_negative("lambda_2", lambda_2)?;
    let mut out = tv1d_condat(y, lambda_2);
    if lambda_1 > 0.0 {
        for v in &mut out {
            *v = soft_thresh(*v, lambda_1);
        }
    }
    Ok(out)
}

/// Optimization backend for 1D-chain [`FusedLasso::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FusedLassoSolver {
    /// Over-relaxed consensus ADMM with exact $O(p)$ `flsa_1d` prox and single Cholesky/Woodbury
    /// factorization (default; immune to ill-conditioned $X$).
    #[default]
    Admm,
    /// Gram-free Nesterov FISTA with O'Donoghue–Candès adaptive restart calling `flsa_1d`
    /// (preferred for very large $p$).
    Fista,
}

/// Configuration for [`FusedLasso`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusedLassoConfig {
    /// Sparsity penalty $\lambda_1 \ge 0$ on $\|\beta\|_1$ (default `0.0`).
    pub lambda_1: f64,
    /// Fusion penalty $\lambda_2 \ge 0$ on $\|D \beta\|_1$ (default `0.1`).
    pub lambda_2: f64,
    /// Include an unpenalized intercept $\beta_0$ (default `true`).
    pub fit_intercept: bool,
    /// Solver for 1D-chain regression (`Admm` or `Fista`; default `Admm`).
    pub solver: FusedLassoSolver,
    /// Optional initial ADMM penalty $\rho > 0$ (`None` chooses $\max(\lambda_1, \lambda_2, 1.0)$).
    pub rho: Option<f64>,
    /// Maximum iterations (default `5_000`).
    pub max_iter: usize,
    /// Primal/dual convergence tolerance (default `1e-8`).
    pub tol: f64,
}

impl Default for FusedLassoConfig {
    fn default() -> Self {
        Self {
            lambda_1: 0.0,
            lambda_2: 0.1,
            fit_intercept: true,
            solver: FusedLassoSolver::Admm,
            rho: None,
            max_iter: 5_000,
            tol: 1e-8,
        }
    }
}

impl FusedLassoConfig {
    fn validate(&self) -> SoResult<()> {
        validate_non_negative("FusedLassoConfig::lambda_1", self.lambda_1)?;
        validate_non_negative("FusedLassoConfig::lambda_2", self.lambda_2)?;
        if let Some(rho) = self.rho {
            validate_positive("FusedLassoConfig::rho", rho)?;
        }
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "FusedLassoConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("FusedLassoConfig::tol", self.tol)?;
        Ok(())
    }
}

/// Fitted [`FusedLasso`] regression result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusedLassoFit {
    /// Estimated unpenalized intercept $\hat{\beta}_0$.
    pub intercept: f64,
    /// Estimated coefficient vector $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Sparsity penalty $\lambda_1$.
    pub lambda_1: f64,
    /// Fusion penalty $\lambda_2$.
    pub lambda_2: f64,
    /// Terminal penalized objective value.
    pub objective: f64,
    /// Terminal primal residual norm (ADMM) or proximal gradient norm (FISTA).
    pub primal_residual: f64,
    /// Terminal dual residual norm (ADMM) or step change (FISTA).
    pub dual_residual: f64,
    /// Number of iterations executed.
    pub iterations: usize,
    /// `true` if convergence criteria were met within `max_iter`.
    pub converged: bool,
}

impl FusedLassoFit {
    /// Predict linear responses $\hat{y} = \hat{\beta}_0 + X_{\text{new}} \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_new.ncols() != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "FusedLassoFit::predict columns".to_owned(),
                expected: self.coefficients.len(),
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let mut pred = mat_vec_mul(x_new, &self.coefficients)?;
        for v in &mut pred {
            *v += self.intercept;
        }
        Ok(pred)
    }
}

enum LinearRidgeFactor {
    Cholesky(CholeskySolver),
    Woodbury(LowRankWoodbury),
}

impl LinearRidgeFactor {
    fn factor(
        x_c: MatRef<'_, f64>,
        xtx_over_n: Option<MatRef<'_, f64>>,
        rho: f64,
    ) -> SoResult<Self> {
        let n = x_c.nrows();
        let p = x_c.ncols();
        if p <= n {
            let mut m = if let Some(g) = xtx_over_n {
                g.to_owned_mat()
            } else {
                let mut g = gram_xtx(x_c)?;
                let inv_n = 1.0 / (n as f64);
                for j in 0..p {
                    for i in 0..p {
                        g[(i, j)] *= inv_n;
                    }
                }
                g
            };
            for j in 0..p {
                m[(j, j)] += rho;
            }
            symmetrize(&mut m)?;
            Ok(Self::Cholesky(CholeskySolver::factor(m.as_ref())?))
        } else {
            // H = rho * I_p + (1/n) * X_c^T X_c
            let diag = vec![rho; p];
            let wb = LowRankWoodbury::factor_low_rank_plus_diag(1.0 / (n as f64), x_c, &diag)?;
            Ok(Self::Woodbury(wb))
        }
    }

    fn solve(&self, rhs: &[f64]) -> SoResult<Vec<f64>> {
        match self {
            Self::Cholesky(ch) => Ok(ch.solve(col_ref_from_slice(rhs))?.into_vec()),
            Self::Woodbury(wb) => Ok(wb.solve(rhs)?.into_vec()),
        }
    }
}

type CenteredLsData = (Mat<f64>, Vec<f64>, Vec<f64>, f64);

/// Center `(x, y)` into an owned column-major matrix when `fit_intercept == true`.
fn prepare_centered_ls(
    x: MatRef<'_, f64>,
    y: &[f64],
    fit_intercept: bool,
) -> SoResult<CenteredLsData> {
    let n = x.nrows();
    let p = x.ncols();
    let cols = extract_columns(x);
    let mut x_means = vec![0.0_f64; p];
    let mut x_c = Mat::zeros(n, p);
    for j in 0..p {
        if fit_intercept {
            let parts = accurate_mean_and_residuals(&cols[j])?;
            x_means[j] = parts.mean;
            for (i, &v) in parts.residuals.iter().enumerate() {
                x_c[(i, j)] = v;
            }
        } else {
            for (i, &v) in cols[j].iter().enumerate() {
                x_c[(i, j)] = v;
            }
        }
    }
    let (y_mean, y_c) = if fit_intercept {
        let parts = accurate_mean_and_residuals(y)?;
        (parts.mean, parts.residuals)
    } else {
        (0.0, y.to_vec())
    };
    Ok((x_c, y_c, x_means, y_mean))
}

/// Compute spectral norm squared $\lambda_{\max}(\frac{1}{n} X^\top X)$ via power iteration
/// (used for Gram-free FISTA step size).
fn power_iter_lipschitz(x: MatRef<'_, f64>) -> SoResult<f64> {
    let n = x.nrows();
    let p = x.ncols();
    let inv_n = 1.0 / (n as f64);
    let mut v = vec![1.0 / (p as f64).sqrt(); p];
    let mut lam = 0.0_f64;
    for _ in 0..60 {
        let xv = mat_vec_mul(x, &v)?;
        let mut xtxv = mat_vec_mul(x.transpose(), &xv)?;
        for s in &mut xtxv {
            *s *= inv_n;
        }
        let nrm = plain_l2(&xtxv);
        if nrm <= 0.0 {
            return Ok(0.0);
        }
        let next_lam = plain_dot(&v, &xtxv);
        for (vi, &wi) in v.iter_mut().zip(xtxv.iter()) {
            *vi = wi / nrm;
        }
        if (next_lam - lam).abs() <= 1e-10 * next_lam.max(1.0) {
            lam = next_lam;
            break;
        }
        lam = next_lam;
    }
    Ok(lam.max(1e-12) * (1.0 + 1e-6))
}

/// Regression Fused Lasso (1D chain & general graph penalty matrix $D$).
#[derive(Debug, Clone, Copy)]
pub struct FusedLasso;

impl FusedLasso {
    /// Fit 1D-chain regression Fused Lasso minimizing
    /// $\frac{1}{2n}\|y - \beta_0 - X\beta\|_2^2 + \lambda_1\|\beta\|_1 + \lambda_2\sum_{j=0}^{p-2}|\beta_{j+1}-\beta_j|$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, non-finite inputs, or solver failure.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &FusedLassoConfig,
    ) -> SoResult<FusedLassoFit> {
        let (n, p) = validate_xy("FusedLasso::fit", x, y)?;
        config.validate()?;
        let (x_c, y_c, x_means, y_mean) = prepare_centered_ls(x, y, config.fit_intercept)?;
        let inv_n = 1.0 / (n as f64);

        let (coef, primal_res, dual_res, iters, converged) = match config.solver {
            FusedLassoSolver::Admm => {
                let mut xty = mat_vec_mul(x_c.as_ref().transpose(), &y_c)?;
                for v in &mut xty {
                    *v *= inv_n;
                }
                let xtx_over_n = if p <= n {
                    let mut g = gram_xtx(x_c.as_ref())?;
                    for j in 0..p {
                        for i in 0..p {
                            g[(i, j)] *= inv_n;
                        }
                    }
                    Some(g)
                } else {
                    None
                };

                let mut rho = config
                    .rho
                    .unwrap_or_else(|| config.lambda_1.max(config.lambda_2).max(1.0));
                let mut factor = LinearRidgeFactor::factor(
                    x_c.as_ref(),
                    xtx_over_n.as_ref().map(Mat::as_ref),
                    rho,
                )?;
                let mut z = vec![0.0_f64; p];
                let mut u = vec![0.0_f64; p];
                let mut rhs = vec![0.0_f64; p];
                let mut rel = vec![0.0_f64; p];
                let omega = 1.6_f64;
                let mut refactors = 0usize;
                let mut p_res = f64::INFINITY;
                let mut d_res = f64::INFINITY;
                let mut conv = false;
                let mut it = 0usize;

                for k in 1..=config.max_iter {
                    it = k;
                    for j in 0..p {
                        rhs[j] = xty[j] + rho * (z[j] - u[j]);
                    }
                    let beta = factor.solve(&rhs)?;
                    for j in 0..p {
                        rel[j] = omega * beta[j] + (1.0 - omega) * z[j];
                    }
                    let prox_in: Vec<f64> =
                        rel.iter().zip(u.iter()).map(|(&a, &b)| a + b).collect();
                    let z_next = flsa_1d(&prox_in, config.lambda_1 / rho, config.lambda_2 / rho)?;

                    let mut r_sq = 0.0_f64;
                    let mut s_sq = 0.0_f64;
                    for j in 0..p {
                        let rj = beta[j] - z_next[j];
                        let sj = z_next[j] - z[j];
                        r_sq += rj * rj;
                        s_sq += sj * sj;
                        u[j] += rel[j] - z_next[j];
                    }
                    p_res = r_sq.sqrt();
                    d_res = rho * s_sq.sqrt();
                    let eps_pri = (p as f64).sqrt() * config.tol
                        + config.tol * plain_l2(&beta).max(plain_l2(&z_next));
                    let eps_dual = (p as f64).sqrt() * config.tol + config.tol * rho * plain_l2(&u);
                    z = z_next;

                    if p_res <= eps_pri && d_res <= eps_dual {
                        conv = true;
                        break;
                    }

                    // Adaptive rho balancing (Boyd et al. 2011), frozen after 6 refactorizations.
                    if refactors < 6 && k % 25 == 0 {
                        if p_res > 10.0 * d_res {
                            rho *= 2.0;
                            for uj in &mut u {
                                *uj *= 0.5;
                            }
                            factor = LinearRidgeFactor::factor(
                                x_c.as_ref(),
                                xtx_over_n.as_ref().map(Mat::as_ref),
                                rho,
                            )?;
                            refactors += 1;
                        } else if d_res > 10.0 * p_res {
                            rho *= 0.5;
                            for uj in &mut u {
                                *uj *= 2.0;
                            }
                            factor = LinearRidgeFactor::factor(
                                x_c.as_ref(),
                                xtx_over_n.as_ref().map(Mat::as_ref),
                                rho,
                            )?;
                            refactors += 1;
                        }
                    }
                }
                (z, p_res, d_res, it, conv)
            }
            FusedLassoSolver::Fista => {
                let lip = power_iter_lipschitz(x_c.as_ref())?;
                let step = 1.0 / lip;
                let mut beta = vec![0.0_f64; p];
                let mut omega = vec![0.0_f64; p];
                let mut s_mom = 1.0_f64;
                let mut last_diff = f64::INFINITY;
                let mut conv = false;
                let mut it = 0usize;

                for k in 1..=config.max_iter {
                    it = k;
                    let xw = mat_vec_mul(x_c.as_ref(), &omega)?;
                    let resid: Vec<f64> = xw.iter().zip(y_c.iter()).map(|(&a, &b)| a - b).collect();
                    let grad = mat_vec_mul(x_c.as_ref().transpose(), &resid)?;
                    let mut z_in = Vec::with_capacity(p);
                    for j in 0..p {
                        z_in.push(omega[j] - step * inv_n * grad[j]);
                    }
                    let beta_next = flsa_1d(&z_in, step * config.lambda_1, step * config.lambda_2)?;

                    let mut restart_dot = 0.0_f64;
                    let mut diff_sq = 0.0_f64;
                    for j in 0..p {
                        let d = beta_next[j] - beta[j];
                        restart_dot += (omega[j] - beta_next[j]) * d;
                        diff_sq += d * d;
                    }
                    last_diff = diff_sq.sqrt();
                    let scale = plain_l2(&beta_next).max(1.0);
                    if last_diff <= config.tol * scale * step.min(1.0) {
                        beta = beta_next;
                        conv = true;
                        break;
                    }

                    if restart_dot > 0.0 {
                        s_mom = 1.0;
                        omega.copy_from_slice(&beta_next);
                    } else {
                        let s_next = 0.5 * (1.0 + (1.0 + 4.0 * s_mom * s_mom).sqrt());
                        let mom = (s_mom - 1.0) / s_next;
                        for j in 0..p {
                            omega[j] = beta_next[j] + mom * (beta_next[j] - beta[j]);
                        }
                        s_mom = s_next;
                    }
                    beta = beta_next;
                }
                (beta, last_diff / step, last_diff, it, conv)
            }
        };

        let xb = mat_vec_mul(x_c.as_ref(), &coef)?;
        let resid: Vec<f64> = y_c.iter().zip(xb.iter()).map(|(&a, &b)| a - b).collect();
        let l1: f64 = coef.iter().map(|&v| v.abs()).sum();
        let tv: f64 = coef.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
        let objective =
            squared_loss_from_resid(&resid) + config.lambda_1 * l1 + config.lambda_2 * tv;
        let intercept = if config.fit_intercept {
            compensated_intercept(y_mean, &x_means, &coef)
        } else {
            0.0
        };

        Ok(FusedLassoFit {
            intercept,
            coefficients: coef,
            lambda_1: config.lambda_1,
            lambda_2: config.lambda_2,
            objective,
            primal_residual: primal_res,
            dual_residual: dual_res,
            iterations: iters,
            converged,
        })
    }

    /// Fit general-graph Fused Lasso with arbitrary penalty matrix $D \in \mathbb{R}^{m \times p}$
    /// minimizing $\frac{1}{2n}\|y - \beta_0 - X\beta\|_2^2 + \lambda_1\|\beta\|_1 + \lambda_2\|D\beta\|_1$
    /// via two-block ADMM.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, non-finite inputs, or singular factorization.
    pub fn fit_graph(
        x: MatRef<'_, f64>,
        y: &[f64],
        penalty_matrix: MatRef<'_, f64>,
        config: &FusedLassoConfig,
    ) -> SoResult<FusedLassoFit> {
        let (n, p) = validate_xy("FusedLasso::fit_graph", x, y)?;
        config.validate()?;
        if penalty_matrix.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "FusedLasso::fit_graph penalty_matrix columns".to_owned(),
                expected: p,
                actual: penalty_matrix.ncols(),
            });
        }
        validate_finite_mat("penalty_matrix", penalty_matrix)?;
        let m = penalty_matrix.nrows();
        let (x_c, y_c, x_means, y_mean) = prepare_centered_ls(x, y, config.fit_intercept)?;
        let inv_n = 1.0 / (n as f64);

        let mut xtx = gram_xtx(x_c.as_ref())?;
        for j in 0..p {
            for i in 0..p {
                xtx[(i, j)] *= inv_n;
            }
        }
        let mut xty = mat_vec_mul(x_c.as_ref().transpose(), &y_c)?;
        for v in &mut xty {
            *v *= inv_n;
        }
        let dtd = if m > 0 {
            gram_xtx(penalty_matrix)?
        } else {
            Mat::zeros(p, p)
        };

        let mut rho = config
            .rho
            .unwrap_or_else(|| config.lambda_1.max(config.lambda_2).max(1.0));
        let factor_m = |r: f64| -> SoResult<CholeskySolver> {
            let mut mat = Mat::from_fn(p, p, |i, j| {
                let id = if i == j { 1.0 } else { 0.0 };
                xtx[(i, j)] + r * (id + dtd[(i, j)])
            });
            symmetrize(&mut mat)?;
            CholeskySolver::factor(mat.as_ref())
        };
        let mut chol = factor_m(rho)?;

        let mut z1 = vec![0.0_f64; p];
        let mut u1 = vec![0.0_f64; p];
        let mut z2 = vec![0.0_f64; m];
        let mut u2 = vec![0.0_f64; m];
        let mut rhs = vec![0.0_f64; p];
        let omega = 1.6_f64;
        let mut refactors = 0usize;
        let mut p_res = f64::INFINITY;
        let mut d_res = f64::INFINITY;
        let mut conv = false;
        let mut it = 0usize;

        for k in 1..=config.max_iter {
            it = k;
            let z2_m_u2: Vec<f64> = z2.iter().zip(u2.iter()).map(|(&a, &b)| a - b).collect();
            let dt_term = if m > 0 {
                mat_vec_mul(penalty_matrix.transpose(), &z2_m_u2)?
            } else {
                vec![0.0_f64; p]
            };
            for j in 0..p {
                rhs[j] = xty[j] + rho * (z1[j] - u1[j] + dt_term[j]);
            }
            let beta = chol.solve(col_ref_from_slice(&rhs))?.into_vec();
            let d_beta = if m > 0 {
                mat_vec_mul(penalty_matrix, &beta)?
            } else {
                Vec::new()
            };

            let mut z1_next = vec![0.0_f64; p];
            let mut z2_next = vec![0.0_f64; m];
            let mut r_sq = 0.0_f64;
            let mut dz1 = vec![0.0_f64; p];
            let mut dz2 = vec![0.0_f64; m];

            for j in 0..p {
                let rel1 = omega * beta[j] + (1.0 - omega) * z1[j];
                z1_next[j] = soft_thresh(rel1 + u1[j], config.lambda_1 / rho);
                u1[j] += rel1 - z1_next[j];
                let rj = beta[j] - z1_next[j];
                r_sq += rj * rj;
                dz1[j] = z1_next[j] - z1[j];
            }
            for i in 0..m {
                let rel2 = omega * d_beta[i] + (1.0 - omega) * z2[i];
                z2_next[i] = soft_thresh(rel2 + u2[i], config.lambda_2 / rho);
                u2[i] += rel2 - z2_next[i];
                let ri = d_beta[i] - z2_next[i];
                r_sq += ri * ri;
                dz2[i] = z2_next[i] - z2[i];
            }

            let dt_dz2 = if m > 0 {
                mat_vec_mul(penalty_matrix.transpose(), &dz2)?
            } else {
                vec![0.0_f64; p]
            };
            let mut s_sq = 0.0_f64;
            for j in 0..p {
                let sj = rho * (dz1[j] + dt_dz2[j]);
                s_sq += sj * sj;
            }
            p_res = r_sq.sqrt();
            d_res = s_sq.sqrt();

            let norm_lhs = (plain_dot(&beta, &beta) + plain_dot(&d_beta, &d_beta)).sqrt();
            let norm_z = (plain_dot(&z1_next, &z1_next) + plain_dot(&z2_next, &z2_next)).sqrt();
            let dt_u2 = if m > 0 {
                mat_vec_mul(penalty_matrix.transpose(), &u2)?
            } else {
                vec![0.0_f64; p]
            };
            let mut dual_scale_sq = 0.0_f64;
            for j in 0..p {
                let v = rho * (u1[j] + dt_u2[j]);
                dual_scale_sq += v * v;
            }

            let eps_pri = ((p + m) as f64).sqrt() * config.tol + config.tol * norm_lhs.max(norm_z);
            let eps_dual = (p as f64).sqrt() * config.tol + config.tol * dual_scale_sq.sqrt();
            z1 = z1_next;
            z2 = z2_next;

            if p_res <= eps_pri && d_res <= eps_dual {
                conv = true;
                break;
            }

            if refactors < 6 && k % 25 == 0 {
                if p_res > 10.0 * d_res {
                    rho *= 2.0;
                    for v in &mut u1 {
                        *v *= 0.5;
                    }
                    for v in &mut u2 {
                        *v *= 0.5;
                    }
                    chol = factor_m(rho)?;
                    refactors += 1;
                } else if d_res > 10.0 * p_res {
                    rho *= 0.5;
                    for v in &mut u1 {
                        *v *= 2.0;
                    }
                    for v in &mut u2 {
                        *v *= 2.0;
                    }
                    chol = factor_m(rho)?;
                    refactors += 1;
                }
            }
        }

        let xb = mat_vec_mul(x_c.as_ref(), &z1)?;
        let resid: Vec<f64> = y_c.iter().zip(xb.iter()).map(|(&a, &b)| a - b).collect();
        let d_z1 = if m > 0 {
            mat_vec_mul(penalty_matrix, &z1)?
        } else {
            Vec::new()
        };
        let l1: f64 = z1.iter().map(|&v| v.abs()).sum();
        let pen_d: f64 = d_z1.iter().map(|&v| v.abs()).sum();
        let objective =
            squared_loss_from_resid(&resid) + config.lambda_1 * l1 + config.lambda_2 * pen_d;
        let intercept = if config.fit_intercept {
            compensated_intercept(y_mean, &x_means, &z1)
        } else {
            0.0
        };

        Ok(FusedLassoFit {
            intercept,
            coefficients: z1,
            lambda_1: config.lambda_1,
            lambda_2: config.lambda_2,
            objective,
            primal_residual: p_res,
            dual_residual: d_res,
            iterations: it,
            converged: conv,
        })
    }
}

// ============================================================================
// 1.4 ScadRegression & McpRegression (Breheny–Huang CD + Zou–Li LLA + HBIC)
// ============================================================================

/// Nonconvex folded-concave penalty family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NonconvexPenalty {
    /// Fan & Li (2001) Smoothly Clipped Absolute Deviation (`SCAD`, default $\gamma = 3.7$).
    Scad,
    /// Zhang (2010) Minimax Concave Penalty (`MCP`, default $\gamma = 3.0$).
    Mcp,
}

/// Optimization algorithm for [`ScadRegression`] and [`McpRegression`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NonconvexMethod {
    /// Breheny & Huang (2011) exact 1D firm-thresholding coordinate descent (default; R `ncvreg` parity).
    #[default]
    CoordinateDescent,
    /// Zou & Li (2008) Local Linear Approximation (`LLA`) majorization-minimization.
    Lla,
}

/// Configuration for [`ScadRegression`] and [`McpRegression`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NonconvexConfig {
    /// Loss function (`Squared` or `Logistic`; default `Squared`).
    pub loss: PenalizedLoss,
    /// Optimization method (`CoordinateDescent` or `Lla`; default `CoordinateDescent`).
    pub method: NonconvexMethod,
    /// Concavity parameter $\gamma$ (`None` defaults to `3.7` for SCAD, `3.0` for MCP).
    pub gamma: Option<f64>,
    /// Elastic-net mixing ratio $\alpha \in (0, 1\]$ ($\lambda_1 = \alpha\lambda$, $\lambda_2 = (1 - \alpha)\lambda$; default `1.0`).
    pub alpha: f64,
    /// Include an unpenalized intercept $\beta_0$ (default `true`).
    pub fit_intercept: bool,
    /// Maximum coordinate-descent passes per $\lambda$ (default `10_000`).
    pub max_iter: usize,
    /// Number of LLA outer iterations when `method == NonconvexMethod::Lla` (default `3`).
    pub lla_steps: usize,
    /// Convergence tolerance (default `1e-8`).
    pub tol: f64,
}

impl Default for NonconvexConfig {
    fn default() -> Self {
        Self {
            loss: PenalizedLoss::Squared,
            method: NonconvexMethod::CoordinateDescent,
            gamma: None,
            alpha: 1.0,
            fit_intercept: true,
            max_iter: 10_000,
            lla_steps: 3,
            tol: 1e-8,
        }
    }
}

impl NonconvexConfig {
    fn resolve_and_validate(&self, penalty: NonconvexPenalty) -> SoResult<f64> {
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha > 1.0 {
            return Err(SoError::InvalidInput(format!(
                "NonconvexConfig::alpha must lie in (0, 1], got {}",
                self.alpha
            )));
        }
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "NonconvexConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        if self.lla_steps == 0 {
            return Err(SoError::InvalidInput(
                "NonconvexConfig::lla_steps must be at least 1".to_owned(),
            ));
        }
        validate_positive("NonconvexConfig::tol", self.tol)?;
        let gamma = match (penalty, self.gamma) {
            (NonconvexPenalty::Mcp, Some(g)) => g,
            (NonconvexPenalty::Mcp, None) => 3.0_f64.max(1.0 / self.alpha + 0.5),
            (NonconvexPenalty::Scad, Some(g)) => g,
            (NonconvexPenalty::Scad, None) => 3.7_f64.max(1.0 + 1.0 / self.alpha + 0.5),
        };
        if !gamma.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "gamma".to_owned(),
                index: 0,
            });
        }
        match penalty {
            NonconvexPenalty::Mcp => {
                if gamma <= 1.0 {
                    return Err(SoError::InvalidInput(format!(
                        "MCP requires gamma > 1.0, got {gamma}"
                    )));
                }
            }
            NonconvexPenalty::Scad => {
                if gamma <= 2.0 {
                    return Err(SoError::InvalidInput(format!(
                        "SCAD requires gamma > 2.0, got {gamma}"
                    )));
                }
            }
        }
        Ok(gamma)
    }
}

/// Fitted [`ScadRegression`] or [`McpRegression`] solution at a single $\lambda$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NonconvexFit {
    /// Penalty family (`Scad` or `Mcp`).
    pub penalty: NonconvexPenalty,
    /// Estimated unpenalized intercept $\hat{\beta}_0$.
    pub intercept: f64,
    /// Estimated slope coefficients on the original feature scale.
    pub coefficients: Vec<f64>,
    /// Regularization parameter $\lambda \ge 0$.
    pub lambda: f64,
    /// Concavity parameter $\gamma$.
    pub gamma: f64,
    /// Mixing parameter $\alpha \in (0, 1\]$.
    pub alpha: f64,
    /// Loss function minimized.
    pub loss: PenalizedLoss,
    /// Terminal penalized objective value (in standardized coordinates).
    pub objective: f64,
    /// `true` if the active sub-Hessian is positive semi-definite (locally convex region).
    pub is_locally_convex: bool,
    /// Minimum eigenvalue of the active sub-Hessian ($\infty$ when active set is empty).
    pub min_active_hessian_eig: f64,
    /// Wang–Li–Tsai / Fan–Tang High-Dimensional BIC (`HBIC`).
    pub hbic: f64,
    /// Number of iterations performed.
    pub iterations: usize,
    /// Convergence flag.
    pub converged: bool,
}

impl NonconvexFit {
    /// Predict linear responses $\hat{\eta} = \hat{\beta}_0 + X_{\text{new}} \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_linear(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_new.ncols() != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "NonconvexFit::predict_linear columns".to_owned(),
                expected: self.coefficients.len(),
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let mut pred = mat_vec_mul(x_new, &self.coefficients)?;
        for v in &mut pred {
            *v += self.intercept;
        }
        Ok(pred)
    }

    /// Predict on the response scale ($\hat{\eta}$ for `Squared`, $\operatorname{expit}(\hat{\eta})$ for `Logistic`).
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::predict_linear`].
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let mut eta = self.predict_linear(x_new)?;
        if self.loss == PenalizedLoss::Logistic {
            for v in &mut eta {
                *v = expit(*v);
            }
        }
        Ok(eta)
    }
}

/// Regularization path returned by [`ScadRegression::fit_path`] or [`McpRegression::fit_path`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NonconvexPathFit {
    /// Penalty sequence $\lambda_0, \dots, \lambda_{K-1}$.
    pub lambdas: Vec<f64>,
    /// Fitted models along the path.
    pub fits: Vec<NonconvexFit>,
    /// Breheny & Huang (2011) `convex.min`: last path index before the active sub-Hessian
    /// first becomes indefinite (`None` if the very first model is nonconvex).
    pub convex_min_idx: Option<usize>,
    /// Index of the path fit minimizing `HBIC`.
    pub hbic_best_idx: usize,
}

/// Cross-validated [`ScadRegression`] / [`McpRegression`] result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NonconvexCvFit {
    /// Candidate penalty sequence.
    pub lambdas: Vec<f64>,
    /// Mean out-of-fold validation loss per $\lambda$.
    pub mean_cv_loss: Vec<f64>,
    /// Standard error of out-of-fold validation loss per $\lambda$.
    pub se_cv_loss: Vec<f64>,
    /// Penalty achieving minimum mean CV loss.
    pub lambda_min: f64,
    /// Largest penalty within one standard error of `lambda_min`.
    pub lambda_1se: f64,
    /// Refitted model on full data at `lambda_min`.
    pub best_fit: NonconvexFit,
    /// Refitted model on full data at `lambda_1se`.
    pub fit_1se: NonconvexFit,
}

#[inline]
fn nonconvex_penalty_val(penalty: NonconvexPenalty, t_abs: f64, lambda_1: f64, gamma: f64) -> f64 {
    match penalty {
        NonconvexPenalty::Mcp => {
            if t_abs <= gamma * lambda_1 {
                lambda_1 * t_abs - 0.5 * t_abs * t_abs / gamma
            } else {
                0.5 * gamma * lambda_1 * lambda_1
            }
        }
        NonconvexPenalty::Scad => {
            if t_abs <= lambda_1 {
                lambda_1 * t_abs
            } else if t_abs <= gamma * lambda_1 {
                (2.0 * gamma * lambda_1 * t_abs - t_abs * t_abs - lambda_1 * lambda_1)
                    / (2.0 * (gamma - 1.0))
            } else {
                0.5 * lambda_1 * lambda_1 * (gamma + 1.0)
            }
        }
    }
}

#[inline]
fn nonconvex_penalty_deriv(
    penalty: NonconvexPenalty,
    t_abs: f64,
    lambda_1: f64,
    gamma: f64,
) -> f64 {
    match penalty {
        NonconvexPenalty::Mcp => (lambda_1 - t_abs / gamma).max(0.0),
        NonconvexPenalty::Scad => {
            if t_abs <= lambda_1 {
                lambda_1
            } else if t_abs <= gamma * lambda_1 {
                (gamma * lambda_1 - t_abs) / (gamma - 1.0)
            } else {
                0.0
            }
        }
    }
}

/// Exact Breheny & Huang (2011) 1D firm-thresholding update (with safe LLA fallback if
/// Logistic IRLS curvature momentarily violates $\gamma c > 1$ or $(\gamma - 1) c > 1$).
#[inline]
fn firm_threshold_1d(
    penalty: NonconvexPenalty,
    z: f64,
    old_beta: f64,
    c: f64,
    lambda_1: f64,
    gamma: f64,
) -> f64 {
    let az = z.abs();
    match penalty {
        NonconvexPenalty::Mcp => {
            let denom = gamma * c - 1.0;
            if denom <= 1e-12 {
                let w = nonconvex_penalty_deriv(penalty, old_beta.abs(), lambda_1, gamma);
                return soft_thresh(z, w) / c.max(1e-12);
            }
            if az <= gamma * lambda_1 * c {
                (gamma * soft_thresh(z, lambda_1)) / denom
            } else {
                z / c
            }
        }
        NonconvexPenalty::Scad => {
            let denom = (gamma - 1.0) * c - 1.0;
            if denom <= 1e-12 {
                let w = nonconvex_penalty_deriv(penalty, old_beta.abs(), lambda_1, gamma);
                return soft_thresh(z, w) / c.max(1e-12);
            }
            if az <= lambda_1 * (1.0 + c) {
                soft_thresh(z, lambda_1) / c
            } else if az <= gamma * lambda_1 * c {
                ((gamma - 1.0) * z - z.signum() * gamma * lambda_1) / denom
            } else {
                z / c
            }
        }
    }
}

/// Local weighted-$\ell_1$ + unweighted-$\ell_2$ coordinate-descent solver (`#295 #2`):
/// minimizes $\mathcal{L}(\tilde{\beta}_0, \tilde{\beta}) + \sum_{j=1}^p w_j |\tilde{\beta}_j| + \frac{1}{2}\lambda_2 \|\tilde{\beta}\|_2^2$.
#[allow(
    clippy::too_many_arguments,
    reason = "internal weighted-L1 + unweighted-L2 LLA inner coordinate descent"
)]
fn solve_weighted_l1_unweighted_l2_cd(
    cols: &[Vec<f64>],
    active_col: &[bool],
    y_work: &[f64],
    loss: PenalizedLoss,
    fit_intercept: bool,
    w_l1: &[f64],
    lambda_2: f64,
    beta0: &mut f64,
    beta: &mut [f64],
    resid_or_eta: &mut [f64],
    max_iter: usize,
    tol: f64,
) -> usize {
    let n = y_work.len();
    let p = cols.len();
    let inv_n = 1.0 / (n as f64);
    let mut iters = 0usize;

    for iter in 1..=max_iter {
        iters = iter;
        let mut max_diff = 0.0_f64;

        if fit_intercept && loss == PenalizedLoss::Logistic {
            let old = *beta0;
            update_logistic_intercept(y_work, resid_or_eta, beta0);
            max_diff = max_diff.max((*beta0 - old).abs());
        }

        match loss {
            PenalizedLoss::Squared => {
                // Standardized columns have (1/n) ||x_j||^2 = 1.0
                let denom = 1.0 + lambda_2;
                for j in 0..p {
                    if !active_col[j] {
                        continue;
                    }
                    let old_bj = beta[j];
                    let zj = inv_n * plain_dot(&cols[j], resid_or_eta) + old_bj;
                    let new_bj = soft_thresh(zj, w_l1[j]) / denom;
                    let delta = new_bj - old_bj;
                    if delta != 0.0 {
                        beta[j] = new_bj;
                        max_diff = max_diff.max(delta.abs());
                        for (ri, &xij) in resid_or_eta.iter_mut().zip(cols[j].iter()) {
                            *ri -= delta * xij;
                        }
                    }
                }
            }
            PenalizedLoss::Logistic => {
                // Uniform 1/4 majorization curvature => v_j = 0.25 on unit-variance columns
                let vj = 0.25_f64;
                let denom = vj + lambda_2;
                for j in 0..p {
                    if !active_col[j] {
                        continue;
                    }
                    let old_bj = beta[j];
                    let mut g_neg = 0.0_f64;
                    for ((&xij, &yi), &ei) in
                        cols[j].iter().zip(y_work.iter()).zip(resid_or_eta.iter())
                    {
                        g_neg += xij * (yi - expit(ei));
                    }
                    let zj = inv_n * g_neg + vj * old_bj;
                    let new_bj = soft_thresh(zj, w_l1[j]) / denom;
                    let delta = new_bj - old_bj;
                    if delta != 0.0 {
                        beta[j] = new_bj;
                        max_diff = max_diff.max(delta.abs());
                        for (ei, &xij) in resid_or_eta.iter_mut().zip(cols[j].iter()) {
                            *ei += delta * xij;
                        }
                    }
                }
            }
        }

        if max_diff <= tol {
            break;
        }
    }
    iters
}

struct NonconvexWorkspace {
    n: usize,
    p: usize,
    x_std: Mat<f64>,
    cols: Vec<Vec<f64>>,
    active_col: Vec<bool>,
    x_means: Vec<f64>,
    x_stds: Vec<f64>,
    y_work: Vec<f64>,
    y_mean: f64,
    penalty: NonconvexPenalty,
    gamma: f64,
    config: NonconvexConfig,
}

impl NonconvexWorkspace {
    fn build(
        x: MatRef<'_, f64>,
        y: &[f64],
        penalty: NonconvexPenalty,
        config: &NonconvexConfig,
    ) -> SoResult<Self> {
        let gamma = config.resolve_and_validate(penalty)?;
        let n = x.nrows();
        let p = x.ncols();
        let std = standardize_columns(x, None, config.fit_intercept)?;
        let cols = extract_columns(std.x.as_ref());
        let active_col: Vec<bool> = std.stds.iter().map(|&s| s > 0.0 && s.is_finite()).collect();
        let (y_mean, y_work) = if config.fit_intercept && config.loss == PenalizedLoss::Squared {
            let parts = accurate_mean_and_residuals(y)?;
            (parts.mean, parts.residuals)
        } else {
            (0.0, y.to_vec())
        };
        Ok(Self {
            n,
            p,
            x_std: std.x,
            cols,
            active_col,
            x_means: std.means,
            x_stds: std.stds,
            y_work,
            y_mean,
            penalty,
            gamma,
            config: config.clone(),
        })
    }

    fn compute_lambda_max(&self) -> SoResult<f64> {
        let inv_n = 1.0 / (self.n as f64);
        let null_resid: Vec<f64> = match self.config.loss {
            PenalizedLoss::Squared => self.y_work.clone(),
            PenalizedLoss::Logistic => {
                let mu0 = if self.config.fit_intercept {
                    accurate_mean(&self.y_work)?.clamp(1e-6, 1.0 - 1e-6)
                } else {
                    0.5
                };
                self.y_work.iter().map(|&yi| yi - mu0).collect()
            }
        };
        let mut max_corr = 0.0_f64;
        for j in 0..self.p {
            if !self.active_col[j] {
                continue;
            }
            let c = (inv_n * plain_dot(&self.cols[j], &null_resid)).abs();
            if c > max_corr {
                max_corr = c;
            }
        }
        Ok(max_corr / self.config.alpha)
    }

    fn init_state(&self) -> SoResult<(f64, Vec<f64>, Vec<f64>)> {
        let beta = vec![0.0_f64; self.p];
        match self.config.loss {
            PenalizedLoss::Squared => Ok((0.0, beta, self.y_work.clone())),
            PenalizedLoss::Logistic => {
                let b0 = if self.config.fit_intercept {
                    null_logistic_intercept(&self.y_work)?
                } else {
                    0.0
                };
                Ok((b0, beta, vec![b0; self.n]))
            }
        }
    }

    fn evaluate_fit(
        &self,
        lambda: f64,
        beta0_std: f64,
        beta_std: &[f64],
        resid_or_eta: &[f64],
        iterations: usize,
        converged: bool,
    ) -> SoResult<NonconvexFit> {
        let lambda_1 = self.config.alpha * lambda;
        let lambda_2 = (1.0 - self.config.alpha) * lambda;
        let inv_n = 1.0 / (self.n as f64);

        let data_loss = match self.config.loss {
            PenalizedLoss::Squared => squared_loss_from_resid(resid_or_eta),
            PenalizedLoss::Logistic => logistic_loss_from_eta(&self.y_work, resid_or_eta),
        };
        let mut pen_sum = 0.0_f64;
        for &b in beta_std {
            pen_sum += nonconvex_penalty_val(self.penalty, b.abs(), lambda_1, self.gamma)
                + 0.5 * lambda_2 * b * b;
        }
        let objective = data_loss + pen_sum;

        // Local convexity diagnostic: minimum eigenvalue of active sub-Hessian
        // H_E = (1/n) X_E^T W X_E + lambda_2 I - diag(c_pen_E).
        let active: Vec<usize> = (0..self.p)
            .filter(|&j| beta_std[j] != 0.0 && self.active_col[j])
            .collect();
        let (is_locally_convex, min_eig) = if active.is_empty() {
            (true, f64::INFINITY)
        } else {
            let k = active.len();
            let weights_w: Vec<f64> = match self.config.loss {
                PenalizedLoss::Squared => vec![1.0; self.n],
                PenalizedLoss::Logistic => resid_or_eta
                    .iter()
                    .map(|&ei| {
                        let mu = expit(ei);
                        (mu * (1.0 - mu)).max(1e-5)
                    })
                    .collect(),
            };
            let mut h_e = Mat::zeros(k, k);
            for a in 0..k {
                let ja = active[a];
                let ca = &self.cols[ja];
                let ba = beta_std[ja].abs();
                let c_pen = match self.penalty {
                    NonconvexPenalty::Mcp => {
                        if ba < self.gamma * lambda_1 {
                            1.0 / self.gamma
                        } else {
                            0.0
                        }
                    }
                    NonconvexPenalty::Scad => {
                        if ba > lambda_1 && ba < self.gamma * lambda_1 {
                            1.0 / (self.gamma - 1.0)
                        } else {
                            0.0
                        }
                    }
                };
                let mut diag_acc = 0.0_f64;
                for i in 0..self.n {
                    diag_acc += weights_w[i] * ca[i] * ca[i];
                }
                h_e[(a, a)] = inv_n * diag_acc + lambda_2 - c_pen;
                for b in (a + 1)..k {
                    let cb = &self.cols[active[b]];
                    let mut acc = 0.0_f64;
                    for i in 0..self.n {
                        acc += weights_w[i] * ca[i] * cb[i];
                    }
                    let v = inv_n * acc;
                    h_e[(a, b)] = v;
                    h_e[(b, a)] = v;
                }
            }
            let eigs = SymEigSolver::eigenvalues_only_with_par(h_e.as_ref(), Par::Seq)?;
            let ev_min = eigs.first().copied().unwrap_or(0.0);
            (ev_min >= -1e-10, ev_min)
        };

        // Unscale to original coordinates.
        let mut coefficients = vec![0.0_f64; self.p];
        for j in 0..self.p {
            if self.active_col[j] {
                coefficients[j] = beta_std[j] / self.x_stds[j];
            }
        }
        let intercept = match (self.config.fit_intercept, self.config.loss) {
            (true, PenalizedLoss::Squared) => {
                compensated_intercept(self.y_mean, &self.x_means, &coefficients)
            }
            (true, PenalizedLoss::Logistic) => {
                compensated_intercept(beta0_std, &self.x_means, &coefficients)
            }
            (false, _) => 0.0,
        };

        // Wang–Li–Tsai / Fan–Tang HBIC.
        let nf = self.n as f64;
        let df = active.len() as f64;
        let c_n = if self.p > self.n {
            (self.p.max(3) as f64).ln().ln().max(1.0)
        } else {
            1.0
        };
        let hbic = match self.config.loss {
            PenalizedLoss::Squared => {
                let mse = (plain_dot(resid_or_eta, resid_or_eta) / nf).max(1e-300);
                nf * mse.ln() + df * nf.ln() * c_n
            }
            PenalizedLoss::Logistic => {
                let dev = 2.0 * nf * data_loss;
                dev + df * nf.ln() * c_n
            }
        };

        Ok(NonconvexFit {
            penalty: self.penalty,
            intercept,
            coefficients,
            lambda,
            gamma: self.gamma,
            alpha: self.config.alpha,
            loss: self.config.loss,
            objective,
            is_locally_convex,
            min_active_hessian_eig: min_eig,
            hbic,
            iterations,
            converged,
        })
    }

    fn solve_warm(
        &self,
        lambda: f64,
        beta0: &mut f64,
        beta: &mut [f64],
        resid_or_eta: &mut [f64],
    ) -> SoResult<(usize, bool)> {
        let lambda_1 = self.config.alpha * lambda;
        let lambda_2 = (1.0 - self.config.alpha) * lambda;
        let inv_n = 1.0 / (self.n as f64);

        match self.config.method {
            NonconvexMethod::CoordinateDescent => {
                let mut total_iters = 0usize;
                let mut converged = false;

                for iter in 1..=self.config.max_iter {
                    total_iters = iter;
                    let mut max_diff = 0.0_f64;

                    if self.config.fit_intercept && self.config.loss == PenalizedLoss::Logistic {
                        let old = *beta0;
                        update_logistic_intercept(&self.y_work, resid_or_eta, beta0);
                        max_diff = max_diff.max((*beta0 - old).abs());
                    }

                    match self.config.loss {
                        PenalizedLoss::Squared => {
                            let c = 1.0 + lambda_2;
                            for j in 0..self.p {
                                if !self.active_col[j] {
                                    continue;
                                }
                                let old_bj = beta[j];
                                let zj = inv_n * plain_dot(&self.cols[j], resid_or_eta) + old_bj;
                                let new_bj = firm_threshold_1d(
                                    self.penalty,
                                    zj,
                                    old_bj,
                                    c,
                                    lambda_1,
                                    self.gamma,
                                );
                                let delta = new_bj - old_bj;
                                if delta != 0.0 {
                                    beta[j] = new_bj;
                                    max_diff = max_diff.max(delta.abs());
                                    for (ri, &xij) in
                                        resid_or_eta.iter_mut().zip(self.cols[j].iter())
                                    {
                                        *ri -= delta * xij;
                                    }
                                }
                            }
                        }
                        PenalizedLoss::Logistic => {
                            // Uniform 1/4 majorizer guarantees strict monotone descent and
                            // stable curvature v_j = 0.25 on unit-variance standardized columns.
                            let vj = 0.25_f64;
                            let c = vj + lambda_2;
                            for j in 0..self.p {
                                if !self.active_col[j] {
                                    continue;
                                }
                                let old_bj = beta[j];
                                let mut g_neg = 0.0_f64;
                                for ((&xij, &yi), &ei) in self.cols[j]
                                    .iter()
                                    .zip(self.y_work.iter())
                                    .zip(resid_or_eta.iter())
                                {
                                    g_neg += xij * (yi - expit(ei));
                                }
                                let zj = inv_n * g_neg + vj * old_bj;
                                let new_bj = firm_threshold_1d(
                                    self.penalty,
                                    zj,
                                    old_bj,
                                    c,
                                    lambda_1,
                                    self.gamma,
                                );
                                let delta = new_bj - old_bj;
                                if delta != 0.0 {
                                    beta[j] = new_bj;
                                    max_diff = max_diff.max(delta.abs());
                                    for (ei, &xij) in
                                        resid_or_eta.iter_mut().zip(self.cols[j].iter())
                                    {
                                        *ei += delta * xij;
                                    }
                                }
                            }
                        }
                    }

                    if max_diff <= self.config.tol {
                        converged = true;
                        break;
                    }
                }
                Ok((total_iters, converged))
            }
            NonconvexMethod::Lla => {
                // Initialize from Lasso if beta is currently all-zero and lambda > 0.
                let mut total_iters = 0usize;
                if beta.iter().all(|&b| b == 0.0) {
                    let w_init = vec![lambda_1; self.p];
                    total_iters += solve_weighted_l1_unweighted_l2_cd(
                        &self.cols,
                        &self.active_col,
                        &self.y_work,
                        self.config.loss,
                        self.config.fit_intercept,
                        &w_init,
                        lambda_2,
                        beta0,
                        beta,
                        resid_or_eta,
                        self.config.max_iter,
                        self.config.tol,
                    );
                }

                let mut converged = false;
                for _ in 0..self.config.lla_steps {
                    let prev = beta.to_vec();
                    let w_l1: Vec<f64> = beta
                        .iter()
                        .map(|&b| {
                            nonconvex_penalty_deriv(self.penalty, b.abs(), lambda_1, self.gamma)
                        })
                        .collect();

                    // Exact dispatch (#295 #2):
                    // - When Squared && alpha == 1.0 && lambda_1 > 0.0, `solve_elastic_net_cd`
                    //   with `penalty_factors = w_l1 / lambda_1` is exact since lambda_2 == 0.
                    // - Whenever alpha < 1.0 (lambda_2 > 0) or Logistic or lambda_1 == 0, run the
                    //   local weighted-L1 + unweighted-L2 CD loop so lambda_2 is NEVER scaled!
                    if self.config.loss == PenalizedLoss::Squared
                        && (self.config.alpha - 1.0).abs() <= 1e-15
                        && lambda_1 > 0.0
                    {
                        let pf: Vec<f64> = w_l1.iter().map(|&w| w / lambda_1).collect();
                        let cd_cfg = CoordinateDescentConfig {
                            alpha: 1.0,
                            fit_intercept: false,
                            non_negative: false,
                            max_iter: self.config.max_iter,
                            tol: self.config.tol,
                            penalty_factors: Some(pf),
                        };
                        let res = solve_elastic_net_cd(
                            self.x_std.as_ref(),
                            &self.y_work,
                            None,
                            lambda_1,
                            &cd_cfg,
                        )?;
                        beta.copy_from_slice(&res.coef);
                        // Recompute residuals cleanly from standardized X.
                        let xb = mat_vec_mul(self.x_std.as_ref(), beta)?;
                        for (ri, (&yi, &xbi)) in resid_or_eta
                            .iter_mut()
                            .zip(self.y_work.iter().zip(xb.iter()))
                        {
                            *ri = yi - xbi;
                        }
                        total_iters += res.iterations;
                    } else {
                        total_iters += solve_weighted_l1_unweighted_l2_cd(
                            &self.cols,
                            &self.active_col,
                            &self.y_work,
                            self.config.loss,
                            self.config.fit_intercept,
                            &w_l1,
                            lambda_2,
                            beta0,
                            beta,
                            resid_or_eta,
                            self.config.max_iter,
                            self.config.tol,
                        );
                    }

                    let diff = beta
                        .iter()
                        .zip(prev.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    if diff <= self.config.tol {
                        converged = true;
                        break;
                    }
                }
                if !converged {
                    // Consider converged if LLA completed all requested steps with finite values.
                    converged = beta.iter().all(|v| v.is_finite());
                }
                Ok((total_iters, converged))
            }
        }
    }
}

fn fit_nonconvex_single(
    penalty: NonconvexPenalty,
    x: MatRef<'_, f64>,
    y: &[f64],
    lambda: f64,
    config: &NonconvexConfig,
) -> SoResult<NonconvexFit> {
    validate_xy("NonconvexRegression::fit", x, y)?;
    validate_non_negative("lambda", lambda)?;
    if config.loss == PenalizedLoss::Logistic {
        validate_logistic_y("NonconvexRegression::fit", y)?;
    }
    let ws = NonconvexWorkspace::build(x, y, penalty, config)?;
    let (mut b0, mut beta, mut state) = ws.init_state()?;
    let (iters, converged) = ws.solve_warm(lambda, &mut b0, &mut beta, &mut state)?;
    ws.evaluate_fit(lambda, b0, &beta, &state, iters, converged)
}

fn fit_nonconvex_path(
    penalty: NonconvexPenalty,
    x: MatRef<'_, f64>,
    y: &[f64],
    lambdas: Option<&[f64]>,
    n_lambdas: usize,
    config: &NonconvexConfig,
) -> SoResult<NonconvexPathFit> {
    let (n, p) = validate_xy("NonconvexRegression::fit_path", x, y)?;
    if config.loss == PenalizedLoss::Logistic {
        validate_logistic_y("NonconvexRegression::fit_path", y)?;
    }
    let ws = NonconvexWorkspace::build(x, y, penalty, config)?;
    let grid: Vec<f64> = match lambdas {
        Some(lams) => {
            if lams.is_empty() {
                return Err(SoError::InvalidInput(
                    "NonconvexRegression::fit_path: `lambdas` must be non-empty".to_owned(),
                ));
            }
            validate_finite_slice("lambdas", lams)?;
            for (i, &l) in lams.iter().enumerate() {
                if l < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "NonconvexRegression::fit_path: lambdas[{i}] must be non-negative, got {l}"
                    )));
                }
            }
            lams.to_vec()
        }
        None => {
            if n_lambdas == 0 {
                return Err(SoError::InvalidInput(
                    "NonconvexRegression::fit_path: `n_lambdas` must be at least 1".to_owned(),
                ));
            }
            let lmax = ws.compute_lambda_max()?;
            if lmax <= 0.0 {
                vec![0.0; n_lambdas]
            } else {
                let ratio = if n < p { 0.05 } else { 1e-3 };
                log_lambda_grid(lmax * ratio, lmax, n_lambdas)?
            }
        }
    };

    let (mut b0, mut beta, mut state) = ws.init_state()?;
    let mut fits = Vec::with_capacity(grid.len());
    for &lam in &grid {
        let (iters, converged) = ws.solve_warm(lam, &mut b0, &mut beta, &mut state)?;
        fits.push(ws.evaluate_fit(lam, b0, &beta, &state, iters, converged)?);
    }

    // Breheny & Huang `convex.min`: last index before first non-convex fit.
    let mut convex_min_idx: Option<usize> = None;
    for (idx, f) in fits.iter().enumerate() {
        if f.is_locally_convex {
            convex_min_idx = Some(idx);
        } else {
            break;
        }
    }

    let mut hbic_best_idx = 0usize;
    let mut hbic_best = f64::INFINITY;
    for (idx, f) in fits.iter().enumerate() {
        if f.hbic < hbic_best {
            hbic_best = f.hbic;
            hbic_best_idx = idx;
        }
    }

    Ok(NonconvexPathFit {
        lambdas: grid,
        fits,
        convex_min_idx,
        hbic_best_idx,
    })
}

fn fit_nonconvex_cv(
    penalty: NonconvexPenalty,
    x: MatRef<'_, f64>,
    y: &[f64],
    lambdas: Option<&[f64]>,
    n_folds: usize,
    seed: u64,
    config: &NonconvexConfig,
) -> SoResult<NonconvexCvFit> {
    let (n, p) = validate_xy("NonconvexRegression::fit_cv", x, y)?;
    if config.loss == PenalizedLoss::Logistic {
        validate_logistic_y("NonconvexRegression::fit_cv", y)?;
    }
    let ws_full = NonconvexWorkspace::build(x, y, penalty, config)?;
    let grid: Vec<f64> = match lambdas {
        Some(lams) => {
            if lams.is_empty() {
                return Err(SoError::InvalidInput(
                    "NonconvexRegression::fit_cv: `lambdas` must be non-empty".to_owned(),
                ));
            }
            validate_finite_slice("lambdas", lams)?;
            for (i, &l) in lams.iter().enumerate() {
                if l < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "NonconvexRegression::fit_cv: lambdas[{i}] must be non-negative, got {l}"
                    )));
                }
            }
            lams.to_vec()
        }
        None => {
            let lmax = ws_full.compute_lambda_max()?;
            if lmax <= 0.0 {
                vec![0.0]
            } else {
                let ratio = if n < p { 0.05 } else { 1e-3 };
                log_lambda_grid(lmax * ratio, lmax, 40)?
            }
        }
    };

    let mut rng = SoRng::seed(seed);
    let folds = rng.kfold_indices(n, n_folds)?;
    let k_len = grid.len();

    let fold_losses: Vec<Vec<f64>> = (0..n_folds)
        .into_par_iter()
        .map(|f| -> SoResult<Vec<f64>> {
            let val_idx = &folds[f];
            let mut is_val = vec![false; n];
            for &idx in val_idx {
                is_val[idx] = true;
            }
            let train_idx: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
            let x_tr = subset_rows_mat(x, &train_idx);
            let y_tr = subset_slice(y, &train_idx);
            let x_va = subset_rows_mat(x, val_idx);
            let y_va = subset_slice(y, val_idx);

            let path =
                fit_nonconvex_path(penalty, x_tr.as_ref(), &y_tr, Some(&grid), k_len, config)?;
            let mut losses = Vec::with_capacity(k_len);
            for fit in &path.fits {
                let eta = fit.predict_linear(x_va.as_ref())?;
                losses.push(fold_eval_loss(&y_va, &eta, config.loss));
            }
            Ok(losses)
        })
        .collect::<SoResult<Vec<_>>>()?;

    let mut mean_cv_loss = vec![0.0_f64; k_len];
    let mut se_cv_loss = vec![0.0_f64; k_len];
    let nf = n_folds as f64;
    for m in 0..k_len {
        let vals: Vec<f64> = fold_losses.iter().map(|fl| fl[m]).collect();
        let parts = accurate_mean_and_residuals(&vals)?;
        mean_cv_loss[m] = parts.mean;
        let var = plain_dot(&parts.residuals, &parts.residuals) / ((n_folds - 1) as f64);
        se_cv_loss[m] = (var / nf).sqrt();
    }

    let (min_idx, idx_1se) = select_cv_min_and_1se(&grid, &mean_cv_loss, &se_cv_loss);
    let full_path = fit_nonconvex_path(penalty, x, y, Some(&grid), k_len, config)?;
    let best_fit = full_path.fits[min_idx].clone();
    let fit_1se = full_path.fits[idx_1se].clone();

    Ok(NonconvexCvFit {
        lambda_min: grid[min_idx],
        lambda_1se: grid[idx_1se],
        lambdas: grid,
        mean_cv_loss,
        se_cv_loss,
        best_fit,
        fit_1se,
    })
}

/// Smoothly Clipped Absolute Deviation (`SCAD`) penalized regression (Fan & Li 2001; Breheny & Huang 2011).
#[derive(Debug, Clone, Copy)]
pub struct ScadRegression;

impl ScadRegression {
    /// Compute $\lambda_{\max}$ at which all slopes are zero.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs.
    pub fn lambda_max(x: MatRef<'_, f64>, y: &[f64], config: &NonconvexConfig) -> SoResult<f64> {
        validate_xy("ScadRegression::lambda_max", x, y)?;
        if config.loss == PenalizedLoss::Logistic {
            validate_logistic_y("ScadRegression::lambda_max", y)?;
        }
        let ws = NonconvexWorkspace::build(x, y, NonconvexPenalty::Scad, config)?;
        ws.compute_lambda_max()
    }

    /// Fit SCAD regression at a single `lambda >= 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or negative `lambda`.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        lambda: f64,
        config: &NonconvexConfig,
    ) -> SoResult<NonconvexFit> {
        fit_nonconvex_single(NonconvexPenalty::Scad, x, y, lambda, config)
    }

    /// Fit a warm-started SCAD regularization path with convexity diagnostics and HBIC.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs.
    pub fn fit_path(
        x: MatRef<'_, f64>,
        y: &[f64],
        lambdas: Option<&[f64]>,
        n_lambdas: usize,
        config: &NonconvexConfig,
    ) -> SoResult<NonconvexPathFit> {
        fit_nonconvex_path(NonconvexPenalty::Scad, x, y, lambdas, n_lambdas, config)
    }

    /// Select optimal SCAD penalty via Rayon-parallel $K$-fold CV.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or insufficient observations.
    pub fn fit_cv(
        x: MatRef<'_, f64>,
        y: &[f64],
        lambdas: Option<&[f64]>,
        n_folds: usize,
        seed: u64,
        config: &NonconvexConfig,
    ) -> SoResult<NonconvexCvFit> {
        fit_nonconvex_cv(NonconvexPenalty::Scad, x, y, lambdas, n_folds, seed, config)
    }
}

/// Minimax Concave Penalty (`MCP`) penalized regression (Zhang 2010; Breheny & Huang 2011).
#[derive(Debug, Clone, Copy)]
pub struct McpRegression;

impl McpRegression {
    /// Compute $\lambda_{\max}$ at which all slopes are zero.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs.
    pub fn lambda_max(x: MatRef<'_, f64>, y: &[f64], config: &NonconvexConfig) -> SoResult<f64> {
        validate_xy("McpRegression::lambda_max", x, y)?;
        if config.loss == PenalizedLoss::Logistic {
            validate_logistic_y("McpRegression::lambda_max", y)?;
        }
        let ws = NonconvexWorkspace::build(x, y, NonconvexPenalty::Mcp, config)?;
        ws.compute_lambda_max()
    }

    /// Fit MCP regression at a single `lambda >= 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or negative `lambda`.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        lambda: f64,
        config: &NonconvexConfig,
    ) -> SoResult<NonconvexFit> {
        fit_nonconvex_single(NonconvexPenalty::Mcp, x, y, lambda, config)
    }

    /// Fit a warm-started MCP regularization path with convexity diagnostics and HBIC.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs.
    pub fn fit_path(
        x: MatRef<'_, f64>,
        y: &[f64],
        lambdas: Option<&[f64]>,
        n_lambdas: usize,
        config: &NonconvexConfig,
    ) -> SoResult<NonconvexPathFit> {
        fit_nonconvex_path(NonconvexPenalty::Mcp, x, y, lambdas, n_lambdas, config)
    }

    /// Select optimal MCP penalty via Rayon-parallel $K$-fold CV.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or insufficient observations.
    pub fn fit_cv(
        x: MatRef<'_, f64>,
        y: &[f64],
        lambdas: Option<&[f64]>,
        n_folds: usize,
        seed: u64,
        config: &NonconvexConfig,
    ) -> SoResult<NonconvexCvFit> {
        fit_nonconvex_cv(NonconvexPenalty::Mcp, x, y, lambdas, n_folds, seed, config)
    }
}

// ============================================================================
// 2. Fixed-X & Model-X Knockoffs (Barber–Candès 2015; Candès et al. 2018)
// ============================================================================

/// Knockoff $s$-vector construction algorithm (`Equi`, `Sdp`, `Asdp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KnockoffMethod {
    /// Equicorrelated knockoffs ($s_{\text{corr}, j} = \min(2\lambda_{\min}(R), 1)(1 - 10^{-5})$).
    Equi,
    /// Semidefinite-programming knockoffs solved via exact log-det barrier damped Newton (default).
    #[default]
    Sdp,
    /// Approximate SDP knockoffs via average-linkage block clustering + exact subblock `Sdp` +
    /// global bisection scaling (for large $p$).
    Asdp,
}

/// Antisymmetric knockoff feature-importance statistic $W_j$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KnockoffStat {
    /// Lasso coefficient difference $W_j = |\hat{\beta}_j(\lambda_{\min})| - |\hat{\beta}_{j+p}(\lambda_{\min})|$
    /// using CV-selected $\lambda_{\min}$ on $\[X, \tilde{X}\]$ (default).
    #[default]
    LassoCoefDiff,
    /// Lasso signed maximum $W_j = \max(Z_j, Z_{j+p}) \operatorname{sign}(Z_j - Z_{j+p})$ where
    /// $Z_k$ is the largest $\lambda$ along a 200-point path at which feature $k$ enters.
    LassoSignedMax,
}

/// Knockoff FDR control mode (`Knockoff` vs `KnockoffPlus`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KnockoffFdrMode {
    /// Standard Knockoff filter (`offset = 0`, controls modified FDR).
    Knockoff,
    /// Knockoff+ filter (`offset = 1`, exact finite-sample FDR control; default).
    #[default]
    KnockoffPlus,
}

/// Configuration for [`FixedXKnockoffs::select`] and [`ModelXKnockoffs::select`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnockoffConfig {
    /// $s$-vector construction method (`Equi`, `Sdp`, or `Asdp`; default `Sdp`).
    pub method: KnockoffMethod,
    /// Feature-importance statistic (`LassoCoefDiff` or `LassoSignedMax`; default `LassoCoefDiff`).
    pub stat: KnockoffStat,
    /// FDR threshold mode (`Knockoff` or `KnockoffPlus`; default `KnockoffPlus`).
    pub fdr_mode: KnockoffFdrMode,
    /// Target false discovery rate $q \in (0, 1)$ (default `0.1`).
    pub fdr: f64,
    /// Center columns / fit intercept in knockoff construction and Lasso statistics (default `true`).
    pub fit_intercept: bool,
    /// Maximum block size for `KnockoffMethod::Asdp` (default `100`).
    pub asdp_max_block: usize,
    /// Number of CV folds for `KnockoffStat::LassoCoefDiff` (default `5`).
    pub n_folds: usize,
    /// Deterministic PRNG seed for knockoff sampling and CV splits (default `42`).
    pub seed: u64,
}

impl Default for KnockoffConfig {
    fn default() -> Self {
        Self {
            method: KnockoffMethod::Sdp,
            stat: KnockoffStat::LassoCoefDiff,
            fdr_mode: KnockoffFdrMode::KnockoffPlus,
            fdr: 0.1,
            fit_intercept: true,
            asdp_max_block: 100,
            n_folds: 5,
            seed: 42,
        }
    }
}

impl KnockoffConfig {
    fn validate(&self) -> SoResult<()> {
        if !self.fdr.is_finite() || self.fdr <= 0.0 || self.fdr >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "KnockoffConfig::fdr must lie in (0, 1), got {}",
                self.fdr
            )));
        }
        if self.asdp_max_block == 0 {
            return Err(SoError::InvalidInput(
                "KnockoffConfig::asdp_max_block must be at least 1".to_owned(),
            ));
        }
        if self.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "KnockoffConfig::n_folds must be at least 2, got {}",
                self.n_folds
            )));
        }
        Ok(())
    }
}

/// Feature selection result returned by [`FixedXKnockoffs::select`] and [`ModelXKnockoffs::select`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnockoffResult {
    /// Selected zero-based feature indices (sorted ascending).
    pub selected: Vec<usize>,
    /// Antisymmetric knockoff importance statistics $W_0, \dots, W_{p-1}$.
    pub w_stats: Vec<f64>,
    /// Data-dependent knockoff threshold $T$ (`f64::INFINITY` if no feature is selected).
    pub threshold: f64,
    /// Knockoff diagonal discrepancy vector $s$ on the original feature scale.
    pub s_vec: Vec<f64>,
    /// Constructed knockoff design matrix $\tilde{X} \in \mathbb{R}^{n \times p}$.
    #[serde(with = "serde_mat")]
    pub x_tilde: Mat<f64>,
    /// Target FDR level $q$.
    pub fdr: f64,
    /// FDR control mode used.
    pub fdr_mode: KnockoffFdrMode,
}

/// Solve exact correlation-scale `Sdp` knockoff $s$-vector on unit-diagonal correlation matrix $R$
/// via diagonally equilibrated log-det barrier damped Newton with cancellation-free `ln_1p`
/// Armijo backtracking (`#291 §2.1`, `#295 #4`).
fn solve_sdp_corr(r_raw: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
    let p = r_raw.nrows();
    if p == 0 {
        return Ok(Vec::new());
    }
    if p == 1 {
        return Ok(vec![1.0 - 1e-7]);
    }

    // Check raw minimum eigenvalue and apply #295 #4 collinearity guard:
    // R_eps = (1 - 1e-6) R + 1e-6 I_p when lambda_min(R) <= 1e-8.
    let eigs_raw = SymEigSolver::eigenvalues_only_with_par(r_raw, Par::Seq)?;
    let min_eig_raw = eigs_raw.first().copied().unwrap_or(0.0);
    let r_work = if min_eig_raw <= 1e-8 {
        let eps = 1e-6_f64;
        Mat::from_fn(p, p, |i, j| {
            if i == j {
                1.0
            } else {
                (1.0 - eps) * r_raw[(i, j)]
            }
        })
    } else {
        r_raw.to_owned_mat()
    };

    let min_eig_work = if min_eig_raw <= 1e-8 {
        ((1.0 - 1e-6) * min_eig_raw + 1e-6).max(1e-7)
    } else {
        min_eig_raw
    };
    let s0 = 0.5 * (2.0 * min_eig_work).min(1.0).clamp(1e-6, 0.999);
    let mut s = vec![s0; p];

    // Precompute 2 * R_work once and reuse dense scratch buffers across all Newton/backtrack steps.
    let two_r = Mat::from_fn(p, p, |i, j| 2.0 * r_work[(i, j)]);
    let mut g_mat = two_r.clone();
    let mut h_mat = Mat::zeros(p, p);
    let mut g_vec = vec![0.0_f64; p];
    let mut d_inv_sqrt = vec![0.0_f64; p];
    let mut neg_g_eq = vec![0.0_f64; p];
    let mut s_trial = vec![0.0_f64; p];
    let factor_par = if p <= 128 { Par::Seq } else { Par::Auto };

    let mut mu = 1.0_f64;
    let pf = p as f64;
    let target_gap = 3e-8_f64;

    // Initial factorization at s0.
    for j in 0..p {
        g_mat[(j, j)] = two_r[(j, j)] - s[j];
    }
    let mut chol_cur = CholeskySolver::factor_with_par(g_mat.as_ref(), factor_par)?;
    let mut log_det_cur = chol_cur.log_det();

    for _outer in 0..24 {
        let is_final = 3.0 * pf * mu <= target_gap;
        let dec_tol = if is_final {
            1e-11
        } else {
            (1e-5 * mu).max(1e-11)
        };

        for _inner in 0..25 {
            let w_inv = chol_cur.inverse()?;

            // Exact analytic gradient and strictly-SPD Schur-Hadamard Hessian.
            for j in 0..p {
                let inv_s = 1.0 / s[j];
                let inv_1ms = 1.0 / (1.0 - s[j]);
                g_vec[j] = -1.0 + mu * (w_inv[(j, j)] - inv_s + inv_1ms);
            }
            for j in 0..p {
                let inv_s = 1.0 / s[j];
                let inv_1ms = 1.0 / (1.0 - s[j]);
                let wjj = w_inv[(j, j)];
                let diag = (mu * (wjj * wjj + inv_s * inv_s + inv_1ms * inv_1ms)).max(1e-30);
                h_mat[(j, j)] = diag;
                d_inv_sqrt[j] = 1.0 / diag.sqrt();
                for i in (j + 1)..p {
                    let wij = w_inv[(i, j)];
                    let val = mu * wij * wij;
                    h_mat[(i, j)] = val;
                    h_mat[(j, i)] = val;
                }
            }

            // Diagonal equilibration D_H H D_H (unit diagonal, O(1) condition number even near box boundary).
            for j in 0..p {
                let dj = d_inv_sqrt[j];
                neg_g_eq[j] = -dj * g_vec[j];
                h_mat[(j, j)] = 1.0;
                for i in (j + 1)..p {
                    let eq = d_inv_sqrt[i] * h_mat[(i, j)] * dj;
                    h_mat[(i, j)] = eq;
                    h_mat[(j, i)] = eq;
                }
            }

            let ds_eq = match CholeskySolver::factor_with_par(h_mat.as_ref(), factor_par) {
                Ok(h_chol) => h_chol.solve(col_ref_from_slice(&neg_g_eq))?.into_vec(),
                Err(_) => {
                    let eig = SymEigSolver::factor_with_par(h_mat.as_ref(), Par::Seq)?;
                    let (h_inv, _) = eig.psd_pinv_with_rank(1e-12)?;
                    mat_vec_mul(h_inv.as_ref(), &neg_g_eq)?
                }
            };
            let mut ds = ds_eq;
            for (d, &scale) in ds.iter_mut().zip(d_inv_sqrt.iter()) {
                *d *= scale;
            }

            let dec_sq = -plain_dot(&ds, &g_vec);
            if !dec_sq.is_finite() || dec_sq <= dec_tol {
                break;
            }

            // Cap step strictly inside box (0, 1)^p.
            let mut alpha = 1.0_f64;
            for (&dsj, &sj) in ds.iter().zip(s.iter()) {
                if dsj < 0.0 {
                    alpha = alpha.min(0.99 * (-sj / dsj));
                } else if dsj > 0.0 {
                    alpha = alpha.min(0.99 * ((1.0 - sj) / dsj));
                }
            }

            let slope = -dec_sq;
            let mut accepted = false;
            for _bt in 0..25 {
                let mut sum_step = 0.0_f64;
                let mut box_delta = 0.0_f64;
                for j in 0..p {
                    let step_j = alpha * ds[j];
                    let sj_new = s[j] + step_j;
                    s_trial[j] = sj_new;
                    g_mat[(j, j)] = two_r[(j, j)] - sj_new;
                    sum_step += step_j;
                    box_delta += (step_j / s[j]).ln_1p() + (-step_j / (1.0 - s[j])).ln_1p();
                }
                if let Ok(ch_t) = CholeskySolver::factor_with_par(g_mat.as_ref(), factor_par) {
                    let ld_t = ch_t.log_det();
                    // Cancellation-free exact Delta Phi = Phi(s + alpha*ds) - Phi(s).
                    let d_phi = -sum_step - mu * (ld_t - log_det_cur) - mu * box_delta;
                    if d_phi.is_finite() && d_phi <= 1e-4 * alpha * slope {
                        s.copy_from_slice(&s_trial);
                        chol_cur = ch_t;
                        log_det_cur = ld_t;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                // Restore g_mat diagonal on rejected step.
                for j in 0..p {
                    g_mat[(j, j)] = two_r[(j, j)] - s[j];
                }
                break;
            }
        }

        if is_final {
            break;
        }
        mu *= 0.15;
    }

    // Strict feasibility projection on raw correlation matrix R.
    let mut g_check = Mat::from_fn(p, p, |i, j| {
        let v = 2.0 * r_raw[(i, j)];
        if i == j { v - s[i] } else { v }
    });
    symmetrize(&mut g_check)?;
    let eigs_chk = SymEigSolver::eigenvalues_only_with_par(g_check.as_ref(), Par::Seq)?;
    let ev_min = eigs_chk.first().copied().unwrap_or(0.0);
    let shift = 2.0 * (-ev_min).max(0.0) + 1e-7;
    for sj in &mut s {
        *sj = (*sj - shift).clamp(0.0, 1.0);
    }
    Ok(s)
}

/// Agglomerative average-linkage block clustering on dissimilarity $d_{jk} = 1 - |R_{jk}|$
/// subject to cluster size $\le m_{\text{block}}$.
fn cluster_correlation_blocks(r: MatRef<'_, f64>, max_block: usize) -> Vec<Vec<usize>> {
    let p = r.nrows();
    let mut clusters: Vec<Vec<usize>> = (0..p).map(|j| vec![j]).collect();
    if max_block <= 1 {
        return clusters;
    }

    // Maintain average dissimilarity between active clusters.
    loop {
        let nc = clusters.len();
        let mut best_pair: Option<(usize, usize)> = None;
        let mut best_dist = f64::INFINITY;

        for a in 0..nc {
            for b in (a + 1)..nc {
                if clusters[a].len() + clusters[b].len() > max_block {
                    continue;
                }
                let mut sum_d = 0.0_f64;
                for &i in &clusters[a] {
                    for &j in &clusters[b] {
                        sum_d += 1.0 - r[(i, j)].abs();
                    }
                }
                let avg_d = sum_d / ((clusters[a].len() * clusters[b].len()) as f64);
                if avg_d < best_dist {
                    best_dist = avg_d;
                    best_pair = Some((a, b));
                }
            }
        }

        match best_pair {
            Some((a, b)) => {
                let mut merged = clusters.remove(b);
                clusters[a].append(&mut merged);
            }
            None => break,
        }
    }
    clusters
}

/// Solve correlation-scale `Asdp` knockoff $s$-vector (`#291 §2.1`).
fn solve_asdp_corr(r_raw: MatRef<'_, f64>, max_block: usize) -> SoResult<Vec<f64>> {
    let p = r_raw.nrows();
    if p <= max_block {
        return solve_sdp_corr(r_raw);
    }
    let blocks = cluster_correlation_blocks(r_raw, max_block);
    let block_solutions: Vec<(Vec<usize>, Vec<f64>)> = blocks
        .into_par_iter()
        .map(|blk| -> SoResult<(Vec<usize>, Vec<f64>)> {
            let m = blk.len();
            let sub_r = Mat::from_fn(m, m, |a, b| r_raw[(blk[a], blk[b])]);
            let s_blk = solve_sdp_corr(sub_r.as_ref())?;
            Ok((blk, s_blk))
        })
        .collect::<SoResult<Vec<_>>>()?;

    let mut s_tilde = vec![0.0_f64; p];
    for (blk, sb) in block_solutions {
        for (&j, &val) in blk.iter().zip(sb.iter()) {
            s_tilde[j] = val;
        }
    }

    // 30-step bisection for largest gamma in [0, 1] such that 2R - gamma * diag(s_tilde) > 0.
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let two_r = Mat::from_fn(p, p, |i, j| 2.0 * r_raw[(i, j)]);
    let mut g_buf = two_r.clone();
    let bis_par = if p <= 128 { Par::Seq } else { Par::Auto };
    let mut is_feasible = |gamma: f64| -> bool {
        for (i, &st) in s_tilde.iter().enumerate() {
            g_buf[(i, i)] = two_r[(i, i)] - gamma * st;
        }
        CholeskySolver::factor_with_par(g_buf.as_ref(), bis_par).is_ok()
    };

    if is_feasible(1.0) {
        lo = 1.0;
    } else {
        for _ in 0..30 {
            let mid = 0.5 * (lo + hi);
            if is_feasible(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }

    let scale = lo * (1.0 - 1e-6);
    Ok(s_tilde
        .into_iter()
        .map(|v| (scale * v).clamp(0.0, 1.0))
        .collect())
}

/// Solve for the knockoff discrepancy vector $s \in \mathbb{R}_{\ge 0}^p$ satisfying
/// $2\Sigma - \operatorname{diag}(s) \succeq 0$.
///
/// # Errors
///
/// Returns [`SoError`] if `sigma` is non-square, non-finite, has non-positive diagonal, or
/// factorization fails.
pub fn solve_knockoff_s(
    sigma: MatRef<'_, f64>,
    method: KnockoffMethod,
    asdp_max_block: usize,
) -> SoResult<Vec<f64>> {
    let p = sigma.nrows();
    if p == 0 || sigma.ncols() != p {
        return Err(SoError::InvalidInput(format!(
            "solve_knockoff_s: sigma must be non-empty square, got {}x{}",
            sigma.nrows(),
            sigma.ncols()
        )));
    }
    validate_finite_mat("sigma", sigma)?;
    if asdp_max_block == 0 {
        return Err(SoError::InvalidInput(
            "solve_knockoff_s: asdp_max_block must be at least 1".to_owned(),
        ));
    }

    let mut diag = Vec::with_capacity(p);
    let mut sd = Vec::with_capacity(p);
    for j in 0..p {
        let d = sigma[(j, j)];
        if d <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "solve_knockoff_s: non-positive diagonal sigma[{j},{j}]={d}"
            )));
        }
        diag.push(d);
        sd.push(d.sqrt());
    }

    let mut r = Mat::from_fn(p, p, |i, j| {
        if i == j {
            1.0
        } else {
            (0.5 * (sigma[(i, j)] + sigma[(j, i)]) / (sd[i] * sd[j])).clamp(-1.0, 1.0)
        }
    });
    symmetrize(&mut r)?;

    let s_corr = match method {
        KnockoffMethod::Equi => {
            let eigs = SymEigSolver::eigenvalues_only_with_par(r.as_ref(), Par::Seq)?;
            let lmin = eigs.first().copied().unwrap_or(0.0);
            let s_val = ((2.0 * lmin).min(1.0) * (1.0 - 1e-5)).max(0.0);
            vec![s_val; p]
        }
        KnockoffMethod::Sdp => solve_sdp_corr(r.as_ref())?,
        KnockoffMethod::Asdp => solve_asdp_corr(r.as_ref(), asdp_max_block)?,
    };

    Ok(diag
        .iter()
        .zip(s_corr.iter())
        .map(|(&dj, &sc)| dj * sc)
        .collect())
}

/// Compute exact Knockoff / Knockoff+ threshold $T$ for target FDR $q \in (0, 1)$.
///
/// Returns `f64::INFINITY` if no candidate threshold satisfies the FDR bound.
///
/// # Errors
///
/// Returns [`SoError`] if `w_stats` contains non-finite values or `fdr` is outside `(0, 1)`.
pub fn knockoff_threshold(w_stats: &[f64], fdr: f64, mode: KnockoffFdrMode) -> SoResult<f64> {
    validate_finite_slice("w_stats", w_stats)?;
    if !fdr.is_finite() || fdr <= 0.0 || fdr >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "knockoff_threshold: fdr must lie in (0, 1), got {fdr}"
        )));
    }
    let offset = match mode {
        KnockoffFdrMode::Knockoff => 0.0_f64,
        KnockoffFdrMode::KnockoffPlus => 1.0_f64,
    };
    let mut cands: Vec<f64> = w_stats
        .iter()
        .map(|&w| w.abs())
        .filter(|&a| a > 0.0)
        .collect();
    cands.sort_by(f64::total_cmp);
    cands.dedup();

    for t in cands {
        let neg = w_stats.iter().filter(|&&w| w <= -t).count() as f64;
        let pos = w_stats.iter().filter(|&&w| w >= t).count().max(1) as f64;
        if (offset + neg) / pos <= fdr {
            return Ok(t);
        }
    }
    Ok(f64::INFINITY)
}

/// Compute knockoff statistics $W \in \mathbb{R}^p$ on swap-symmetric standardized $\[X, \tilde{X}\]$.
fn compute_knockoff_w_stats(
    x: MatRef<'_, f64>,
    x_tilde: MatRef<'_, f64>,
    y: &[f64],
    config: &KnockoffConfig,
) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;

    // Build [X, X_tilde] scaling column j and j+p by the EXACT SAME pooled scale so
    // swap antisymmetry holds without distortion.
    let mut x_aug = Mat::zeros(n, 2 * p);
    let x_cols = extract_columns(x);
    let xt_cols = extract_columns(x_tilde);

    for j in 0..p {
        let (x_c, xt_c) = if config.fit_intercept {
            (
                accurate_mean_and_residuals(&x_cols[j])?.residuals,
                accurate_mean_and_residuals(&xt_cols[j])?.residuals,
            )
        } else {
            (x_cols[j].clone(), xt_cols[j].clone())
        };
        let var_x = plain_dot(&x_c, &x_c) / nf;
        let var_xt = plain_dot(&xt_c, &xt_c) / nf;
        let pooled_sd = (0.5 * (var_x + var_xt)).sqrt();
        let inv_sd = if pooled_sd > 1e-15 {
            1.0 / pooled_sd
        } else {
            1.0
        };
        for i in 0..n {
            x_aug[(i, j)] = x_c[i] * inv_sd;
            x_aug[(i, j + p)] = xt_c[i] * inv_sd;
        }
    }

    match config.stat {
        KnockoffStat::LassoCoefDiff => {
            let cd_cfg = CoordinateDescentConfig {
                alpha: 1.0,
                fit_intercept: config.fit_intercept,
                non_negative: false,
                max_iter: 10_000,
                tol: 1e-8,
                penalty_factors: None,
            };
            let cv = ElasticNetModel::fit_cv(
                x_aug.as_ref(),
                y,
                None,
                config.n_folds,
                config.seed.wrapping_add(1),
                &cd_cfg,
            )?;
            let coef = &cv.fit_min.coef;
            Ok((0..p).map(|j| coef[j].abs() - coef[j + p].abs()).collect())
        }
        KnockoffStat::LassoSignedMax => {
            let cd_cfg = CoordinateDescentConfig {
                alpha: 1.0,
                fit_intercept: config.fit_intercept,
                non_negative: false,
                max_iter: 5_000,
                tol: 1e-8,
                penalty_factors: None,
            };
            let lmax = so_optim::compute_lambda_max(x_aug.as_ref(), y, None, &cd_cfg)?;
            if lmax <= 0.0 {
                return Ok(vec![0.0; p]);
            }
            let grid = log_lambda_grid(lmax * 1e-4, lmax, 200)?;
            let path = solve_elastic_net_path(x_aug.as_ref(), y, None, &grid, &cd_cfg)?;
            let mut z = vec![0.0_f64; 2 * p];
            for (m, coef) in path.coefs.iter().enumerate() {
                let lam = path.lambdas[m];
                for k in 0..(2 * p) {
                    if z[k] == 0.0 && coef[k].abs() > 1e-12 {
                        z[k] = lam;
                    }
                }
            }
            Ok((0..p)
                .map(|j| {
                    let zj = z[j];
                    let zt = z[j + p];
                    if (zj - zt).abs() <= 1e-15 {
                        0.0
                    } else if zj > zt {
                        zj
                    } else {
                        -zt
                    }
                })
                .collect())
        }
    }
}

/// Fixed-X Knockoff construction & FDR-controlled feature selection (Barber & Candès 2015).
#[derive(Debug, Clone, Copy)]
pub struct FixedXKnockoffs;

impl FixedXKnockoffs {
    /// Construct deterministic Fixed-X knockoffs $\tilde{X} \in \mathbb{R}^{n \times p}$ and
    /// discrepancy vector $s \in \mathbb{R}^p$ satisfying exact Gram invariants
    /// $\tilde{X}_c^\top \tilde{X}_c = X_c^\top X_c$ and
    /// $X_c^\top \tilde{X}_c = X_c^\top X_c - \operatorname{diag}(s)$.
    ///
    /// Requires $n \ge 2p + 1$ when `fit_intercept == true`, or $n \ge 2p$ otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if $n < 2p$ (or $n < 2p + 1$ with intercept),
    /// [`SoError::SingularMatrix`] if $X$ is rank-deficient, or validation errors.
    pub fn construct(
        x: MatRef<'_, f64>,
        method: KnockoffMethod,
        fit_intercept: bool,
        asdp_max_block: usize,
        seed: u64,
    ) -> SoResult<(Mat<f64>, Vec<f64>)> {
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 || p == 0 {
            return Err(SoError::InvalidInput(format!(
                "FixedXKnockoffs::construct: design matrix must be non-empty, got {n}x{p}"
            )));
        }
        validate_finite_mat("x", x)?;
        let required = 2 * p + usize::from(fit_intercept);
        if n < required {
            return Err(SoError::InsufficientObservations {
                context: "FixedXKnockoffs::construct".to_owned(),
                required,
                actual: n,
            });
        }

        let raw_cols = extract_columns(x);
        let mut x_means = vec![0.0_f64; p];
        let mut col_norms = vec![0.0_f64; p];
        let mut x_norm = Mat::zeros(n, p);

        for j in 0..p {
            let work = if fit_intercept {
                let parts = accurate_mean_and_residuals(&raw_cols[j])?;
                x_means[j] = parts.mean;
                parts.residuals
            } else {
                raw_cols[j].clone()
            };
            let nrm = plain_l2(&work);
            if nrm <= 1e-14 {
                return Err(SoError::SingularMatrix(format!(
                    "FixedXKnockoffs::construct: column {j} has zero norm after centering"
                )));
            }
            col_norms[j] = nrm;
            for i in 0..n {
                x_norm[(i, j)] = work[i] / nrm;
            }
        }

        // Thin SVD X_norm = U D V^T
        let svd = SvdSolver::factor_thin(x_norm.as_ref())?;
        let d = svd.singular_values();
        let d_max = d.first().copied().unwrap_or(0.0);
        let d_min = d.last().copied().unwrap_or(0.0);
        if d_max <= 0.0 || d_min <= 1e-10 * d_max {
            return Err(SoError::SingularMatrix(format!(
                "FixedXKnockoffs::construct: X is numerically rank-deficient (d_min={d_min:.3e}, d_max={d_max:.3e})"
            )));
        }
        let u = svd.u();
        let v = svd.v();

        // Correlation matrix R = X_norm^T X_norm
        let mut r = gram_xtx(x_norm.as_ref())?;
        for j in 0..p {
            r[(j, j)] = 1.0;
        }
        symmetrize(&mut r)?;

        let s_corr = solve_knockoff_s(r.as_ref(), method, asdp_max_block)?;

        // Build U_tilde (n x p) orthogonal to U (and 1_n if fit_intercept) via twice-reorthogonalized
        // Gaussian matrix + thin SVD.
        let mut rng = SoRng::seed(seed);
        let mut z = Mat::from_fn(n, p, |_, _| rng.standard_normal());
        let inv_sqrt_n = 1.0 / (n as f64).sqrt();
        for _pass in 0..2 {
            // Project out U: Z <- Z - U (U^T Z)
            let utz = mat_mul(u.transpose(), z.as_ref())?;
            let u_utz = mat_mul(u, utz.as_ref())?;
            for j in 0..p {
                for i in 0..n {
                    z[(i, j)] -= u_utz[(i, j)];
                }
            }
            if fit_intercept {
                for j in 0..p {
                    let mut proj = 0.0_f64;
                    for i in 0..n {
                        proj += z[(i, j)] * inv_sqrt_n;
                    }
                    for i in 0..n {
                        z[(i, j)] -= proj * inv_sqrt_n;
                    }
                }
            }
        }
        let z_svd = SvdSolver::factor_thin(z.as_ref())?;
        let u_tilde = z_svd.u();

        // M = 2 diag(s_corr) - diag(s_corr) V D^{-2} V^T diag(s_corr)
        let mut m_mat = Mat::zeros(p, p);
        for i in 0..p {
            for j in i..p {
                let mut quad = 0.0_f64;
                for k in 0..p {
                    quad += (v[(i, k)] * v[(j, k)]) / (d[k] * d[k]);
                }
                let val =
                    (if i == j { 2.0 * s_corr[i] } else { 0.0 }) - s_corr[i] * quad * s_corr[j];
                m_mat[(i, j)] = val;
                m_mat[(j, i)] = val;
            }
        }
        let m_eig = SymEigSolver::factor(m_mat.as_ref())?;
        let m_vals = m_eig.eigenvalues();
        let m_vecs = m_eig.eigenvectors();
        // C = diag(sqrt(max(lam_M, 0))) Q_M^T  (p x p)
        let c_mat = Mat::from_fn(p, p, |i, j| m_vals[i].max(0.0).sqrt() * m_vecs[(j, i)]);

        // X_tilde_norm = X_norm - U D^{-1} V^T diag(s_corr) + U_tilde C
        let d_inv_vt_s = Mat::from_fn(p, p, |k, j| (v[(j, k)] / d[k]) * s_corr[j]);
        let u_part = mat_mul(u, d_inv_vt_s.as_ref())?;
        let utilde_c = mat_mul(u_tilde, c_mat.as_ref())?;

        let x_tilde = Mat::from_fn(n, p, |i, j| {
            let xn_ij = x_norm[(i, j)] - u_part[(i, j)] + utilde_c[(i, j)];
            x_means[j] + xn_ij * col_norms[j]
        });
        let s_orig: Vec<f64> = (0..p)
            .map(|j| col_norms[j] * col_norms[j] * s_corr[j])
            .collect();

        Ok((x_tilde, s_orig))
    }

    /// Run end-to-end Fixed-X Knockoff variable selection at target FDR `config.fdr`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, insufficient observations, or singular $X$.
    pub fn select(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &KnockoffConfig,
    ) -> SoResult<KnockoffResult> {
        validate_xy("FixedXKnockoffs::select", x, y)?;
        config.validate()?;
        let (x_tilde, s_vec) = Self::construct(
            x,
            config.method,
            config.fit_intercept,
            config.asdp_max_block,
            config.seed,
        )?;
        let w_stats = compute_knockoff_w_stats(x, x_tilde.as_ref(), y, config)?;
        let threshold = knockoff_threshold(&w_stats, config.fdr, config.fdr_mode)?;
        let selected: Vec<usize> = w_stats
            .iter()
            .enumerate()
            .filter_map(|(j, &w)| (w >= threshold).then_some(j))
            .collect();
        Ok(KnockoffResult {
            selected,
            w_stats,
            threshold,
            s_vec,
            x_tilde,
            fdr: config.fdr,
            fdr_mode: config.fdr_mode,
        })
    }
}

/// Analytical $O(np + p^2)$ Ledoit–Wolf (2004) shrinkage covariance estimator towards $\bar{\nu} I_p$.
fn ledoit_wolf_covariance(x: MatRef<'_, f64>) -> SoResult<(Vec<f64>, Mat<f64>)> {
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;
    let pf = p as f64;
    let cols = extract_columns(x);
    let mut mu = Vec::with_capacity(p);
    let mut xc = Mat::zeros(n, p);
    for j in 0..p {
        let parts = accurate_mean_and_residuals(&cols[j])?;
        mu.push(parts.mean);
        for (i, &v) in parts.residuals.iter().enumerate() {
            xc[(i, j)] = v;
        }
    }
    let mut s_mat = gram_xtx(xc.as_ref())?;
    for j in 0..p {
        for i in 0..p {
            s_mat[(i, j)] /= nf;
        }
    }
    symmetrize(&mut s_mat)?;

    let mut tr = 0.0_f64;
    for j in 0..p {
        tr += s_mat[(j, j)];
    }
    let nu_bar = tr / pf;

    let s_frob = frobenius_norm(s_mat.as_ref())?;
    let s_frob_sq = s_frob * s_frob;
    let mut d2_sum = 0.0_f64;
    for i in 0..p {
        for j in 0..p {
            let diff = s_mat[(i, j)] - if i == j { nu_bar } else { 0.0 };
            d2_sum += diff * diff;
        }
    }
    let d2 = d2_sum / pf;

    let mut sum_row_norm4 = NeumaierSum::new();
    for i in 0..n {
        let mut r2 = 0.0_f64;
        for j in 0..p {
            let v = xc[(i, j)];
            r2 += v * v;
        }
        sum_row_norm4.add(r2 * r2);
    }
    let b2_raw = (sum_row_norm4.sum() - nf * s_frob_sq).max(0.0) / (nf * nf * pf);
    let delta = if d2 <= 1e-18 {
        1.0
    } else {
        (b2_raw.min(d2) / d2).clamp(0.0, 1.0)
    };

    let mut sigma_hat = Mat::from_fn(p, p, |i, j| {
        let base = (1.0 - delta) * s_mat[(i, j)];
        if i == j { base + delta * nu_bar } else { base }
    });
    // Ensure strict positive-definiteness if nu_bar == 0.
    let floor = (1e-10 * nu_bar.max(1e-12)).max(1e-12);
    for j in 0..p {
        if sigma_hat[(j, j)] < floor {
            sigma_hat[(j, j)] = floor;
        }
    }
    symmetrize(&mut sigma_hat)?;
    Ok((mu, sigma_hat))
}

/// Model-X Gaussian Knockoff construction & FDR-controlled feature selection (Candès et al. 2018).
#[derive(Debug, Clone, Copy)]
pub struct ModelXKnockoffs;

impl ModelXKnockoffs {
    /// Sample Gaussian Model-X knockoffs $\tilde{X} \in \mathbb{R}^{n \times p}$ using known
    /// `mu`/`sigma` or analytical Ledoit–Wolf (2004) shrinkage estimates when `None`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, non-finite inputs, or singular covariance.
    pub fn construct(
        x: MatRef<'_, f64>,
        mu: Option<&[f64]>,
        sigma: Option<MatRef<'_, f64>>,
        method: KnockoffMethod,
        asdp_max_block: usize,
        seed: u64,
    ) -> SoResult<(Mat<f64>, Vec<f64>)> {
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 || p == 0 {
            return Err(SoError::InvalidInput(format!(
                "ModelXKnockoffs::construct: design matrix must be non-empty, got {n}x{p}"
            )));
        }
        validate_finite_mat("x", x)?;

        let (mu_vec, sigma_mat) = match (mu, sigma) {
            (Some(m), Some(s)) => {
                if m.len() != p {
                    return Err(SoError::DimensionMismatch {
                        context: "ModelXKnockoffs::construct mu".to_owned(),
                        expected: p,
                        actual: m.len(),
                    });
                }
                if s.nrows() != p || s.ncols() != p {
                    return Err(SoError::DimensionMismatch {
                        context: "ModelXKnockoffs::construct sigma".to_owned(),
                        expected: p,
                        actual: s.nrows(),
                    });
                }
                validate_finite_slice("mu", m)?;
                validate_finite_mat("sigma", s)?;
                let mut sm = s.to_owned_mat();
                symmetrize(&mut sm)?;
                (m.to_vec(), sm)
            }
            (m_opt, s_opt) => {
                let (lw_mu, lw_sigma) = ledoit_wolf_covariance(x)?;
                let mu_final = match m_opt {
                    Some(m) => {
                        if m.len() != p {
                            return Err(SoError::DimensionMismatch {
                                context: "ModelXKnockoffs::construct mu".to_owned(),
                                expected: p,
                                actual: m.len(),
                            });
                        }
                        validate_finite_slice("mu", m)?;
                        m.to_vec()
                    }
                    None => lw_mu,
                };
                let sigma_final = match s_opt {
                    Some(s) => {
                        if s.nrows() != p || s.ncols() != p {
                            return Err(SoError::DimensionMismatch {
                                context: "ModelXKnockoffs::construct sigma".to_owned(),
                                expected: p,
                                actual: s.nrows(),
                            });
                        }
                        validate_finite_mat("sigma", s)?;
                        let mut sm = s.to_owned_mat();
                        symmetrize(&mut sm)?;
                        sm
                    }
                    None => lw_sigma,
                };
                (mu_final, sigma_final)
            }
        };

        let s_vec = solve_knockoff_s(sigma_mat.as_ref(), method, asdp_max_block)?;

        // Solve Sigma * H = diag(s)
        let chol = CholeskySolver::factor(sigma_mat.as_ref())?;
        let diag_s = Mat::from_fn(p, p, |i, j| if i == j { s_vec[i] } else { 0.0 });
        let h_mat = chol.solve_mat(diag_s.as_ref())?;

        // V = 2 diag(s) - diag(s) H
        let mut v_mat = Mat::from_fn(p, p, |i, j| {
            let base = if i == j { 2.0 * s_vec[i] } else { 0.0 };
            base - s_vec[i] * h_mat[(i, j)]
        });
        symmetrize(&mut v_mat)?;

        let v_eig = SymEigSolver::factor(v_mat.as_ref())?;
        let v_vals = v_eig.eigenvalues();
        let v_vecs = v_eig.eigenvectors();
        let l_v = Mat::from_fn(p, p, |i, j| v_vecs[(i, j)] * v_vals[j].max(0.0).sqrt());

        let xc = Mat::from_fn(n, p, |i, j| x[(i, j)] - mu_vec[j]);
        let xc_h = mat_mul(xc.as_ref(), h_mat.as_ref())?;

        let mut rng = SoRng::seed(seed);
        let z = Mat::from_fn(n, p, |_, _| rng.standard_normal());
        let z_lv_t = mat_mul_t(z.as_ref(), l_v.as_ref())?;

        let x_tilde = Mat::from_fn(n, p, |i, j| x[(i, j)] - xc_h[(i, j)] + z_lv_t[(i, j)]);
        Ok((x_tilde, s_vec))
    }

    /// Run end-to-end Model-X Knockoff variable selection at target FDR `config.fdr`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or singular covariance.
    pub fn select(
        x: MatRef<'_, f64>,
        y: &[f64],
        mu: Option<&[f64]>,
        sigma: Option<MatRef<'_, f64>>,
        config: &KnockoffConfig,
    ) -> SoResult<KnockoffResult> {
        validate_xy("ModelXKnockoffs::select", x, y)?;
        config.validate()?;
        let (x_tilde, s_vec) = Self::construct(
            x,
            mu,
            sigma,
            config.method,
            config.asdp_max_block,
            config.seed,
        )?;
        let w_stats = compute_knockoff_w_stats(x, x_tilde.as_ref(), y, config)?;
        let threshold = knockoff_threshold(&w_stats, config.fdr, config.fdr_mode)?;
        let selected: Vec<usize> = w_stats
            .iter()
            .enumerate()
            .filter_map(|(j, &w)| (w >= threshold).then_some(j))
            .collect();
        Ok(KnockoffResult {
            selected,
            w_stats,
            threshold,
            s_vec,
            x_tilde,
            fdr: config.fdr,
            fdr_mode: config.fdr_mode,
        })
    }
}

// ============================================================================
// 3. Exact Polyhedral Selective Inference (Lee–Sun–Sun–Taylor 2016)
// ============================================================================

/// Penalty scaling convention for [`selective_inference_lasso`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LassoLambdaScale {
    /// StatOxide / `glmnet` convention $\frac{1}{2n}\|y - X\beta\|_2^2 + \lambda\|\beta\|_1$
    /// (converts $\lambda_{\text{raw}} = n \lambda$; default).
    #[default]
    NormalizedOverN,
    /// Lee et al. (2016) / R `selectiveInference::fixedLassoInf` convention
    /// $\frac{1}{2}\|y - X\beta\|_2^2 + \lambda_{\text{raw}}\|\beta\|_1$.
    UnnormalizedSumSq,
}

/// Configuration for [`selective_inference_lasso`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectiveInferenceConfig {
    /// Scaling convention for `lambda` (default `NormalizedOverN`).
    pub lambda_scale: LassoLambdaScale,
    /// Center $X$ and $y$ to project out an unpenalized intercept (default `true`).
    pub fit_intercept: bool,
    /// Significance level $\alpha \in (0, 1)$ for $(1 - \alpha)$ selective confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Active-set threshold $|\hat{\beta}_j| > \tau_{\text{act}}$ (default `1e-8`).
    pub active_tol: f64,
    /// KKT verification tolerance for user-supplied `beta_hat` (default `1e-4`).
    pub kkt_tol: f64,
}

impl Default for SelectiveInferenceConfig {
    fn default() -> Self {
        Self {
            lambda_scale: LassoLambdaScale::NormalizedOverN,
            fit_intercept: true,
            alpha: 0.05,
            active_tol: 1e-8,
            kkt_tol: 1e-4,
        }
    }
}

impl SelectiveInferenceConfig {
    fn validate(&self) -> SoResult<()> {
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "SelectiveInferenceConfig::alpha must lie in (0, 1), got {}",
                self.alpha
            )));
        }
        validate_non_negative("SelectiveInferenceConfig::active_tol", self.active_tol)?;
        validate_positive("SelectiveInferenceConfig::kkt_tol", self.kkt_tol)?;
        Ok(())
    }
}

/// Selective inference output row for one active Lasso feature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectiveInferenceRow {
    /// Zero-based feature index in `x`.
    pub feature: usize,
    /// Unbiased selected-OLS partial regression contrast $T_j = (X_E^+ y)_a$.
    pub estimate: f64,
    /// Lasso coefficient estimate $\hat{\beta}_j$.
    pub lasso_coef: f64,
    /// Unconditional standard error $\tau_j = \sigma \sqrt{(X_E^\top X_E)^{-1}_{aa}}$.
    pub std_error: f64,
    /// Lower polyhedral truncation bound $V_j^-$.
    pub v_minus: f64,
    /// Upper polyhedral truncation bound $V_j^+$.
    pub v_plus: f64,
    /// Exact two-sided truncated-Normal selective $p$-value for $H_0: \beta_{E, j}^* = 0$.
    pub p_value: f64,
    /// Exact inverted $(1 - \alpha)$ selective confidence interval.
    pub conf_int: ConfInt,
}

/// Output of [`selective_inference_lasso`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectiveInferenceResult {
    /// Active feature indices $E$.
    pub active_set: Vec<usize>,
    /// Active coefficient signs $s_E \in \{-1, +1\}^k$.
    pub signs: Vec<i8>,
    /// Unnormalized Lasso penalty $\lambda_{\text{raw}}$ used in the KKT polyhedron.
    pub lambda_raw: f64,
    /// Known noise standard deviation $\sigma > 0$.
    pub sigma: f64,
    /// Per-feature selective inference rows aligned with `active_set`.
    pub rows: Vec<SelectiveInferenceRow>,
}

/// Result of general polyhedral selective inference [`selective_inference_polyhedral`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolyhedralInferenceResult {
    /// Observed linear contrast $T = \eta^\top y$.
    pub estimate: f64,
    /// Contrast standard error $\tau = \sigma \|\eta\|_2$.
    pub std_error: f64,
    /// Lower truncation bound $V^-$.
    pub v_minus: f64,
    /// Upper truncation bound $V^+$.
    pub v_plus: f64,
    /// Exact two-sided truncated-Normal selective $p$-value for $H_0: \eta^\top \mathbb{E}\[y\] = 0$.
    pub p_value: f64,
    /// Exact inverted $(1 - \alpha)$ selective confidence interval.
    pub conf_int: ConfInt,
}

/// Tail-stable $\ln(\Phi(u_2) - \Phi(u_1))$ for $-\infty \le u_1 < u_2 \le +\infty$
/// (`#291 §3.3` + `#295 #3` straddling-0 `p_out < 0.75` `ln_1p` branch).
fn log_gaussian_interval_mass(u1: f64, u2: f64) -> f64 {
    if u2 <= u1 {
        return f64::NEG_INFINITY;
    }
    if u1.is_infinite() && u2.is_infinite() {
        return 0.0;
    }
    // 1. Ultra-narrow finite bracket (even at 50 sigma): 8-point Gauss-Legendre quadrature.
    if u1.is_finite() && u2.is_finite() {
        let width = u2 - u1;
        let max_u = u1.abs().max(u2.abs());
        if width <= 1e-3 / (1.0 + max_u) {
            let m = 0.5 * (u1 + u2);
            let h = 0.5 * width;
            let (gl_x, gl_w) = gauss_legendre_nodes_weights(8);
            let mut sum = 0.0_f64;
            for (&xq, &wq) in gl_x.iter().zip(gl_w.iter()) {
                let arg = -m * h * xq - 0.5 * h * h * xq * xq;
                sum += wq * arg.exp();
            }
            return -HALF_LN_2PI - 0.5 * m * m + h.ln() + sum.ln();
        }
    }
    // 2. Right tail (u1 >= 0)
    if u1 >= 0.0 {
        let a = log_norm_sf(u1);
        let b = if u2.is_infinite() {
            f64::NEG_INFINITY
        } else {
            log_norm_sf(u2)
        };
        return logsubexp(a, b);
    }
    // 3. Left tail (u2 <= 0)
    if u2 <= 0.0 {
        let a = log_ndtr(u2);
        let b = if u1.is_infinite() {
            f64::NEG_INFINITY
        } else {
            log_ndtr(u1)
        };
        return logsubexp(a, b);
    }
    // 4. Straddling 0 (u1 < 0 < u2) — exact #295 #3 guard.
    let p_lo = if u1.is_infinite() {
        0.0
    } else {
        log_ndtr(u1).exp()
    };
    let p_hi = if u2.is_infinite() {
        0.0
    } else {
        log_norm_sf(u2).exp()
    };
    let p_out = p_lo + p_hi;
    if p_out < 0.75 {
        (-p_out).ln_1p()
    } else {
        let l2 = if u2.is_infinite() { 0.0 } else { log_ndtr(u2) };
        let l1 = if u1.is_infinite() {
            f64::NEG_INFINITY
        } else {
            log_ndtr(u1)
        };
        logsubexp(l2, l1)
    }
}

/// Evaluate exact `(log_cdf, log_sf)` of $\mathcal{N}(\mu, \tau^2)$ truncated to $\[a, b\]$ at `t`.
fn truncated_normal_log_cdf_sf(t: f64, mu: f64, tau: f64, a: f64, b: f64) -> (f64, f64) {
    let alpha = if a.is_infinite() {
        f64::NEG_INFINITY
    } else {
        (a - mu) / tau
    };
    let beta = if b.is_infinite() {
        f64::INFINITY
    } else {
        (b - mu) / tau
    };
    let zeta = (t - mu) / tau;
    let denom = log_gaussian_interval_mass(alpha, beta);
    let num_cdf = log_gaussian_interval_mass(alpha, zeta);
    let num_sf = log_gaussian_interval_mass(zeta, beta);
    ((num_cdf - denom).min(0.0), (num_sf - denom).min(0.0))
}

/// Compute exact selective two-sided p-value and Brent-inverted $(1 - \alpha)$ CI given
/// truncation interval $a < t < b$ and unconditional SE $\tau > 0$.
fn truncated_normal_p_and_ci(
    t: f64,
    tau: f64,
    v_minus: f64,
    v_plus: f64,
    alpha: f64,
) -> SoResult<(f64, ConfInt)> {
    // Guard tiny floating-point roundoff if t touches boundary.
    let eps_b = 1e-12 * tau.max(1.0);
    let a = if v_minus.is_finite() && t <= v_minus {
        t - eps_b
    } else {
        v_minus
    };
    let b = if v_plus.is_finite() && t >= v_plus {
        t + eps_b
    } else {
        v_plus
    };

    let (log_f0, log_s0) = truncated_normal_log_cdf_sf(t, 0.0, tau, a, b);
    let p_val = (2.0 * log_f0.min(log_s0).exp()).clamp(0.0, 1.0);

    let target = (0.5 * alpha).ln();
    let root_tol = 1e-12 * tau.max(1.0);

    // Lower CI bound L: ln S_L(t) - ln(alpha/2) = 0.
    // As mu decreases -> -inf, S_mu(t) decreases -> 0 (ln S_mu(t) -> -inf < target).
    // As mu increases -> +inf, S_mu(t) increases -> 1 (ln S_mu(t) -> 0 > target).
    let f_lower = |mu: f64| -> f64 {
        let (_, log_s) = truncated_normal_log_cdf_sf(t, mu, tau, a, b);
        log_s - target
    };
    let mut lo_l = t;
    let mut hi_l = t;
    let f_t_l = f_lower(t);
    if f_t_l > 0.0 {
        for r in 1..=45 {
            let cand = t - 2.0_f64.powi(r) * tau;
            let fv = f_lower(cand);
            if fv.is_finite() && fv <= 0.0 {
                lo_l = cand;
                break;
            }
            hi_l = cand;
        }
    } else {
        for r in 1..=45 {
            let cand = t + 2.0_f64.powi(r) * tau;
            let fv = f_lower(cand);
            if fv.is_finite() && fv >= 0.0 {
                hi_l = cand;
                break;
            }
            lo_l = cand;
        }
    }
    let ci_lower = if lo_l < hi_l {
        brent_root(f_lower, lo_l, hi_l, root_tol, 200)?
    } else {
        lo_l
    };

    // Upper CI bound U: ln F_U(t) - ln(alpha/2) = 0.
    // As mu decreases -> -inf, F_mu(t) increases -> 1 (ln F_mu(t) -> 0 > target).
    // As mu increases -> +inf, F_mu(t) decreases -> 0 (ln F_mu(t) -> -inf < target).
    let f_upper = |mu: f64| -> f64 {
        let (log_f, _) = truncated_normal_log_cdf_sf(t, mu, tau, a, b);
        log_f - target
    };
    let mut lo_u = t;
    let mut hi_u = t;
    let f_t_u = f_upper(t);
    if f_t_u > 0.0 {
        for r in 1..=45 {
            let cand = t + 2.0_f64.powi(r) * tau;
            let fv = f_upper(cand);
            if fv.is_finite() && fv <= 0.0 {
                hi_u = cand;
                break;
            }
            lo_u = cand;
        }
    } else {
        for r in 1..=45 {
            let cand = t - 2.0_f64.powi(r) * tau;
            let fv = f_upper(cand);
            if fv.is_finite() && fv >= 0.0 {
                lo_u = cand;
                break;
            }
            hi_u = cand;
        }
    }
    let ci_upper = if lo_u < hi_u {
        brent_root(f_upper, lo_u, hi_u, root_tol, 200)?
    } else {
        hi_u
    };

    let (l_fin, u_fin) = if ci_lower <= ci_upper {
        (ci_lower, ci_upper)
    } else {
        (ci_upper, ci_lower)
    };
    let conf_int = ConfInt::new(l_fin, u_fin, 1.0 - alpha)?;
    Ok((p_val, conf_int))
}

/// Exact polyhedral selective inference for a general linear contrast $\eta^\top \mathbb{E}\[y\]$
/// conditioned on the polyhedral selection event $\{A y \le b\}$ (`#291 §3.2–3.3`).
///
/// Uses strict directional denominator filtering $\tau_{\text{dir}, i} = 10^{-11}\|A_{i,\cdot}\|_2\|\eta\|_2$
/// so rows orthogonal to $\eta$ never suffer `0/1e-16` roundoff blowup.
///
/// # Errors
///
/// Returns [`SoError`] on invalid dimensions, zero contrast $\eta$, non-positive `sigma`, or
/// violated polyhedral event.
pub fn selective_inference_polyhedral(
    y: &[f64],
    a_mat: MatRef<'_, f64>,
    b_vec: &[f64],
    eta: &[f64],
    sigma: f64,
    alpha: f64,
) -> SoResult<PolyhedralInferenceResult> {
    let n = y.len();
    let m = a_mat.nrows();
    if n == 0 {
        return Err(SoError::InvalidInput(
            "selective_inference_polyhedral: y must be non-empty".to_owned(),
        ));
    }
    if a_mat.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: "selective_inference_polyhedral a_mat columns".to_owned(),
            expected: n,
            actual: a_mat.ncols(),
        });
    }
    if b_vec.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "selective_inference_polyhedral b_vec".to_owned(),
            expected: m,
            actual: b_vec.len(),
        });
    }
    if eta.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "selective_inference_polyhedral eta".to_owned(),
            expected: n,
            actual: eta.len(),
        });
    }
    validate_finite_slice("y", y)?;
    validate_finite_mat("a_mat", a_mat)?;
    validate_finite_slice("b_vec", b_vec)?;
    validate_finite_slice("eta", eta)?;
    validate_positive("sigma", sigma)?;
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "selective_inference_polyhedral: alpha must lie in (0, 1), got {alpha}"
        )));
    }

    let eta_norm = plain_l2(eta);
    if eta_norm <= 0.0 {
        return Err(SoError::InvalidInput(
            "selective_inference_polyhedral: contrast eta must be non-zero".to_owned(),
        ));
    }
    let eta_norm_sq = eta_norm * eta_norm;
    let t_obs = plain_dot(eta, y);
    let tau = sigma * eta_norm;
    let z: Vec<f64> = y
        .iter()
        .zip(eta.iter())
        .map(|(&yi, &ei)| yi - (t_obs / eta_norm_sq) * ei)
        .collect();

    let a_eta = mat_vec_mul(a_mat, eta)?;
    let a_z = mat_vec_mul(a_mat, &z)?;

    let mut v_minus = f64::NEG_INFINITY;
    let mut v_plus = f64::INFINITY;
    for i in 0..m {
        let mut row_norm_sq = 0.0_f64;
        for j in 0..n {
            let v = a_mat[(i, j)];
            row_norm_sq += v * v;
        }
        let tau_dir = 1e-11 * row_norm_sq.sqrt() * eta_norm;
        let a_eta_i = a_eta[i];
        // Since y(t) = z + (t / ||eta||_2^2) * eta, the slope wrt t is c_i = (A eta)_i / ||eta||_2^2.
        if a_eta_i > tau_dir {
            let bound = (b_vec[i] - a_z[i]) * (eta_norm_sq / a_eta_i);
            if bound < v_plus {
                v_plus = bound;
            }
        } else if a_eta_i < -tau_dir {
            let bound = (b_vec[i] - a_z[i]) * (eta_norm_sq / a_eta_i);
            if bound > v_minus {
                v_minus = bound;
            }
        }
    }

    if v_minus >= v_plus {
        return Err(SoError::InvalidInput(format!(
            "selective_inference_polyhedral: empty truncation interval [{v_minus:.3e}, {v_plus:.3e}] (A y <= b violated)"
        )));
    }

    let (p_value, conf_int) = truncated_normal_p_and_ci(t_obs, tau, v_minus, v_plus, alpha)?;
    Ok(PolyhedralInferenceResult {
        estimate: t_obs,
        std_error: tau,
        v_minus,
        v_plus,
        p_value,
        conf_int,
    })
}

/// Exact Lee, Sun, Sun & Taylor (2016) polyhedral selective inference for the Lasso
/// (matching R `selectiveInference::fixedLassoInf`).
///
/// When `beta_hat` is `None`, solves the exact Lasso problem at `lambda` to $10^{-12}$ KKT
/// accuracy internally. When `beta_hat` is `Some`, validates KKT feasibility on the implied
/// active set and sign vector $(E, s_E)$ and uses the exact $O(k)$ polyhedral shortcut for
/// selected-model partial contrasts (`#291 §3.1–3.3`).
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs, non-positive `lambda` or `sigma`, empty active set,
/// rank-deficient $X_E$, or KKT infeasibility.
pub fn selective_inference_lasso(
    x: MatRef<'_, f64>,
    y: &[f64],
    lambda: f64,
    sigma: f64,
    beta_hat: Option<&[f64]>,
    config: &SelectiveInferenceConfig,
) -> SoResult<SelectiveInferenceResult> {
    let (n, p) = validate_xy("selective_inference_lasso", x, y)?;
    validate_positive("lambda", lambda)?;
    validate_positive("sigma", sigma)?;
    config.validate()?;

    let nf = n as f64;
    let (lambda_norm, lambda_raw) = match config.lambda_scale {
        LassoLambdaScale::NormalizedOverN => (lambda, nf * lambda),
        LassoLambdaScale::UnnormalizedSumSq => (lambda / nf, lambda),
    };

    let (x_c, y_c, _, _) = prepare_centered_ls(x, y, config.fit_intercept)?;

    let coef: Vec<f64> = match beta_hat {
        Some(b) => {
            if b.len() != p {
                return Err(SoError::DimensionMismatch {
                    context: "selective_inference_lasso beta_hat".to_owned(),
                    expected: p,
                    actual: b.len(),
                });
            }
            validate_finite_slice("beta_hat", b)?;
            b.to_vec()
        }
        None => {
            let cd_cfg = CoordinateDescentConfig {
                alpha: 1.0,
                fit_intercept: false,
                non_negative: false,
                max_iter: 20_000,
                tol: 1e-12,
                penalty_factors: None,
            };
            let res = solve_elastic_net_cd(x_c.as_ref(), &y_c, None, lambda_norm, &cd_cfg)?;
            res.coef
        }
    };

    let active_set: Vec<usize> = (0..p)
        .filter(|&j| coef[j].abs() > config.active_tol)
        .collect();
    let k = active_set.len();
    if k == 0 {
        return Err(SoError::InvalidInput(
            "selective_inference_lasso: active set is empty (no features selected at this lambda)"
                .to_owned(),
        ));
    }
    if k > n {
        return Err(SoError::SingularMatrix(format!(
            "selective_inference_lasso: active set size {k} exceeds n = {n}"
        )));
    }

    let signs: Vec<i8> = active_set
        .iter()
        .map(|&j| if coef[j] > 0.0 { 1 } else { -1 })
        .collect();
    let s_e: Vec<f64> = signs.iter().map(|&s| f64::from(s)).collect();

    // Form X_E (n x k) and C = (X_E^T X_E)^{-1} via Cholesky.
    let x_e = Mat::from_fn(n, k, |i, a| x_c[(i, active_set[a])]);
    let mut xte_xe = gram_xtx(x_e.as_ref())?;
    symmetrize(&mut xte_xe)?;
    let chol = CholeskySolver::factor(xte_xe.as_ref()).map_err(|_| {
        SoError::SingularMatrix(
            "selective_inference_lasso: active design matrix X_E is rank-deficient".to_owned(),
        )
    })?;
    let c_mat = chol.inverse()?;

    // Selected-OLS contrast vector t_vec = X_E^+ y = C (X_E^T y) and C s_E.
    let xte_y = mat_vec_mul(x_e.as_ref().transpose(), &y_c)?;
    let t_vec = mat_vec_mul(c_mat.as_ref(), &xte_y)?;
    let c_se = mat_vec_mul(c_mat.as_ref(), &s_e)?;

    // Exact active KKT solution: beta_bar_E = X_E^+ y - lambda_raw * C * s_E.
    let mut beta_bar_e = vec![0.0_f64; k];
    for a in 0..k {
        beta_bar_e[a] = t_vec[a] - lambda_raw * c_se[a];
        if s_e[a] * beta_bar_e[a] <= -config.kkt_tol * (1.0 + beta_bar_e[a].abs()) {
            return Err(SoError::InvalidInput(format!(
                "selective_inference_lasso: active sign KKT violated at feature {} (s*beta_bar = {:.3e})",
                active_set[a],
                s_e[a] * beta_bar_e[a]
            )));
        }
    }

    // Verify inactive KKT once: ||X_{-E}^T ((I - P_E) y + lambda_raw (X_E^+)^T s_E)||_inf <= lambda_raw.
    // Note (I - P_E) y + lambda_raw (X_E^+)^T s_E = y - X_E beta_bar_E!
    let xe_beta_bar = mat_vec_mul(x_e.as_ref(), &beta_bar_e)?;
    let dual_resid: Vec<f64> = y_c
        .iter()
        .zip(xe_beta_bar.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();
    let mut is_active = vec![false; p];
    for &j in &active_set {
        is_active[j] = true;
    }
    let dual_limit = lambda_raw * (1.0 + config.kkt_tol);
    for j in 0..p {
        if is_active[j] {
            continue;
        }
        let mut dot_j = 0.0_f64;
        for i in 0..n {
            dot_j += x_c[(i, j)] * dual_resid[i];
        }
        if dot_j.abs() > dual_limit {
            return Err(SoError::InvalidInput(format!(
                "selective_inference_lasso: inactive KKT violated at feature {j} (|x_j^T r|={:.3e} > lambda_raw={lambda_raw:.3e})",
                dot_j.abs()
            )));
        }
    }

    // O(k) exact active-sign polyhedral bounds for each selected-OLS contrast T_a = (X_E^+ y)_a:
    // Because eta_a in col(X_E), A_0 eta_a == 0 identically (zero roundoff division!).
    // For active rows m = 0..k:
    //   (A_1 eta_a)_m = -s_{E,m} C_{ma}
    //   (A_1 z_a)_m   = -s_{E,m} (t_m - (C_{ma} / C_{aa}) * t_a)
    //   b_{1,m}       = -lambda_raw * s_{E,m} * (C s_E)_m
    //   b_{1,m} - (A_1 z_a)_m = s_{E,m} * (t_m - (C_{ma} / C_{aa}) * t_a - lambda_raw * (C s_E)_m)
    //                         = s_{E,m} * (beta_bar_{E,m} - (C_{ma} / C_{aa}) * t_a)
    //   ratio = (b_{1,m} - (A_1 z_a)_m) / (-s_{E,m} C_{ma}) = t_a / C_{aa} - beta_bar_{E,m} / C_{ma}
    //   Wait: check algebra carefully!
    //   Actually for A_1 y <= b_1 with y = z_a + (t / C_{aa}) eta_a:
    //   Wait: let's verify the scaling of z_a!
    //   In #291 §3.2: eta_a = (X_E^+)^T e_a, ||eta_a||_2^2 = C_{aa}, T_a = eta_a^T y = t_a,
    //   y(t) = z_a + (t / C_{aa}) * eta_a, where z_a = y - (t_a / C_{aa}) * eta_a.
    //   Then (A_1 y(t))_m = (A_1 z_a)_m + t * ((A_1 eta_a)_m / C_{aa}) <= b_{1,m}!
    //   Let alpha_m = (A_1 eta_a)_m / C_{aa} = -s_{E,m} * (C_{ma} / C_{aa})!
    //   Check: at t = t_a, (A_1 z_a)_m + t_a * alpha_m = -s_{E,m} t_m = (A_1 y)_m <= b_{1,m}!
    //   So (b_{1,m} - (A_1 z_a)_m) / alpha_m:
    //     numerator = b_{1,m} - (A_1 z_a)_m = -lambda_raw s_{E,m} (C s_E)_m + s_{E,m} t_m - s_{E,m} (C_{ma}/C_{aa}) t_a
    //               = s_{E,m} (beta_bar_{E,m} - (C_{ma}/C_{aa}) t_a)
    //     denom     = alpha_m = -s_{E,m} (C_{ma} / C_{aa})
    //     ratio     = t_a - beta_bar_{E,m} * (C_{aa} / C_{ma})!
    //   Notice for m == a: C_{aa}/C_{aa} = 1, alpha_a = -s_{E,a}, ratio = t_a - beta_bar_{E,a} = lambda_raw * (C s_E)_a!
    //   If s_{E,a} == +1 => alpha_a = -1 < 0 => V^- >= lambda_raw * (C s_E)_a (lower bound on t_a, consistent with beta_bar_a > 0)!
    //   If s_{E,a} == -1 => alpha_a = +1 > 0 => V^+ <= lambda_raw * (C s_E)_a (upper bound on t_a, consistent with beta_bar_a < 0)!
    //   Check for general m != a: (A_1 y(t))_m <= b_{1,m} <=> -s_{E,m}(t_m + (C_{ma}/C_{aa})(t - t_a)) <= -lambda_raw s_{E,m} (C s_E)_m
    //   <=> -s_{E,m} (C_{ma}/C_{aa}) (t - t_a) <= s_{E,m} beta_bar_{E,m}.
    //   Since s_{E,m} beta_bar_{E,m} > 0, dividing by alpha_m = -s_{E,m} (C_{ma}/C_{aa}):
    //   - if alpha_m > 0: t <= t_a + (s_{E,m} beta_bar_{E,m}) / alpha_m = t_a - beta_bar_{E,m} * (C_{aa}/C_{ma})
    //   - if alpha_m < 0: t >= t_a + (s_{E,m} beta_bar_{E,m}) / alpha_m = t_a - beta_bar_{E,m} * (C_{aa}/C_{ma}).
    //   100% EXACT!
    let mut rows = Vec::with_capacity(k);
    for a in 0..k {
        let c_aa = c_mat[(a, a)].max(1e-30);
        let tau_a = sigma * c_aa.sqrt();
        let t_a = t_vec[a];

        let mut v_minus = f64::NEG_INFINITY;
        let mut v_plus = f64::INFINITY;
        for m in 0..k {
            let c_ma = c_mat[(m, a)];
            let alpha_m = -s_e[m] * (c_ma / c_aa);
            let denom_tol = 1e-12 * (c_mat[(m, m)].max(1e-30) / c_aa).sqrt();
            if alpha_m.abs() <= denom_tol {
                continue;
            }
            let bound = t_a + (s_e[m] * beta_bar_e[m]) / alpha_m;
            if alpha_m > 0.0 {
                if bound < v_plus {
                    v_plus = bound;
                }
            } else if bound > v_minus {
                v_minus = bound;
            }
        }

        let (p_value, conf_int) =
            truncated_normal_p_and_ci(t_a, tau_a, v_minus, v_plus, config.alpha)?;
        rows.push(SelectiveInferenceRow {
            feature: active_set[a],
            estimate: t_a,
            lasso_coef: coef[active_set[a]],
            std_error: tau_a,
            v_minus,
            v_plus,
            p_value,
            conf_int,
        });
    }

    Ok(SelectiveInferenceResult {
        active_set,
        signs,
        lambda_raw,
        sigma,
        rows,
    })
}
