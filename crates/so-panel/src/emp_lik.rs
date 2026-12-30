//! Owen (2001) Empirical Likelihood for multivariate means and general estimating equations
//! (R `emplik` parity).
//!
//! Implements:
//! - Exact pseudo-logarithm $\log_*(z)$ globally $C^2$, strictly convex dual minimization
//!   with column-equilibrated QR damped Newton steps (Owen 2001 §3.14; zero $\kappa^2$ squaring).
//! - Fast constructive convex-hull interior certificate ($p_i > 0$, $\sum_i p_i = 1$,
//!   $\sum_i p_i g_i = 0$) with an exact Phase-I LP feasibility verification fallback via
//!   `so_optim::solve_lp` whenever the quadratic branch is active at convergence.
//! - Wilks empirical likelihood ratio statistic $-2\ln R \sim \chi^2_q$ and exact
//!   DiCiccio–Hall–Romano (1991) Bartlett correction with singular-covariance guard.
//! - Exact 1D profile empirical likelihood confidence intervals [`el_mean_ci`] with
//!   52-step IEEE-754 mantissa halving cap and Brent–Dekker root refinement.

use serde::{Deserialize, Serialize};
use so_core::{
    ConfInt, ConfigBuilder, SoError, SoResult, validate_finite_slice, validate_positive,
};
use so_dist::{ChiSquared, ContinuousDist};
use so_linalg::{
    ColPivQrSolver, EquilibratedCholesky, Mat, MatRef, col_ref_from_slice, col_to_vec, dot,
    inf_norm, l2_norm, validate_finite_mat,
};
use so_optim::{IpmConfig, brent_root_try, solve_lp};

use crate::utils::{chi2_sf, exact_pow2_scale, safe_gram_xtx, symmetrize, validate_alpha};

// ============================================================================
// 1. ElConfig, ElConfigBuilder & EmpiricalLikelihoodResult
// ============================================================================

/// Configuration for Owen (2001) Empirical Likelihood solvers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElConfig {
    /// Maximum damped Newton iterations on the convex dual $\Phi(\lambda)$ (default `100`).
    pub max_iter: usize,
    /// Infinity-norm gradient / moment feasibility tolerance (default `1e-11`).
    pub tol: f64,
    /// Apply the DiCiccio–Hall–Romano (1991) Bartlett correction to $-2\ln R$ (default `false`).
    pub bartlett: bool,
}

impl Default for ElConfig {
    fn default() -> Self {
        Self {
            max_iter: 100,
            tol: 1e-11,
            bartlett: false,
        }
    }
}

impl ElConfig {
    /// Create a fluent [`ElConfigBuilder`].
    #[must_use]
    pub fn builder() -> ElConfigBuilder {
        ElConfigBuilder::default()
    }

    /// Validate configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid settings.
    pub fn validate(&self) -> SoResult<()> {
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "ElConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("ElConfig::tol", self.tol)?;
        Ok(())
    }
}

/// Fluent builder for [`ElConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ElConfigBuilder {
    config: ElConfig,
}

impl ElConfigBuilder {
    /// Set maximum damped Newton iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.config.max_iter = max_iter;
        self
    }

    /// Set dual optimality tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.config.tol = tol;
        self
    }

    /// Enable or disable the DiCiccio–Hall–Romano (1991) Bartlett correction.
    #[must_use]
    pub const fn with_bartlett(mut self, bartlett: bool) -> Self {
        self.config.bartlett = bartlett;
        self
    }
}

impl ConfigBuilder for ElConfigBuilder {
    type Config = ElConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Result of Owen (2001) Empirical Likelihood evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmpiricalLikelihoodResult {
    /// Wilks empirical likelihood ratio statistic $-2\ln R(\theta)$ (`f64::INFINITY` if outside convex hull).
    pub neg_two_log_r: f64,
    /// Bartlett-corrected statistic $-2\ln R / \max(1 + a/n, 0.5)$ when `config.bartlett` is `true`
    /// and `in_convex_hull` is `true`.
    pub neg_two_log_r_bartlett: Option<f64>,
    /// DiCiccio–Hall–Romano (1991) Bartlett constant $a$ when `config.bartlett` is `true`
    /// (`Some(0.0)` fallback if sample moment covariance $\hat{V}$ is singular).
    pub bartlett_factor: Option<f64>,
    /// Asymptotic $\chi^2_q$ $p$-value (uses Bartlett-corrected statistic when `config.bartlett`
    /// is enabled; `0.0` outside convex hull).
    pub p_value: f64,
    /// Degrees of freedom $q$ (number of moment conditions).
    pub df: usize,
    /// Dual Lagrange multiplier $\hat{\lambda} \in \mathbb{R}^q$ in original moment units.
    pub lambda: Vec<f64>,
    /// Empirical likelihood probability weights $p_i = \frac{1}{n(1 + \hat{\lambda}^\top g_i)}$
    /// (empty when `in_convex_hull == false`).
    pub weights: Vec<f64>,
    /// `true` iff $0 \in \operatorname{ri}(\operatorname{conv}\{g_1, \dots, g_n\})$.
    pub in_convex_hull: bool,
    /// Achieved moment balance residual $\|\sum_{i=1}^n p_i g_i\|_\infty$.
    pub moment_residual: f64,
    /// Number of damped Newton iterations executed.
    pub iterations: usize,
    /// Whether the dual Newton solver satisfied `config.tol`.
    pub converged: bool,
}

// ============================================================================
// 2. Pseudo-Logarithm, Phase-I LP Feasibility & Bartlett Correction
// ============================================================================

/// Evaluate Owen's $\log_*(z)$, first derivative $\log_*'(z)$, $\gamma = \sqrt{-\log_*''(z)}$,
/// and $r = \log_*'(z) / \gamma$ with threshold $\varepsilon_n = 1/n$.
#[inline]
fn log_star_parts(z: f64, nf: f64, inv_n: f64, ln_inv_n: f64) -> (f64, f64, f64, f64) {
    if z >= inv_n {
        let inv_z = 1.0 / z;
        (z.ln(), inv_z, inv_z, 1.0)
    } else {
        let nz = nf * z;
        let val = ln_inv_n - 1.5 + 2.0 * nz - 0.5 * nz * nz;
        let d1 = nf * (2.0 - nz);
        (val, d1, nf, 2.0 - nz)
    }
}

/// Evaluate dual objective $\Phi(\lambda) = -\sum_{i=1}^n \log_*(1 + \lambda^\top g_i)$.
fn eval_dual_obj(g_eq: MatRef<'_, f64>, lam: &[f64]) -> f64 {
    let n = g_eq.nrows();
    let q = g_eq.ncols();
    let nf = n as f64;
    let inv_n = 1.0 / nf;
    let ln_inv_n = inv_n.ln();
    let mut phi = 0.0_f64;
    for i in 0..n {
        let mut dot_lg = 0.0_f64;
        for j in 0..q {
            dot_lg += lam[j] * g_eq[(i, j)];
        }
        let z = 1.0 + dot_lg;
        let (ls, _, _, _) = log_star_parts(z, nf, inv_n, ln_inv_n);
        phi -= ls;
    }
    phi
}

/// Phase-I LP strict interior convex-hull test via `so_optim::solve_lp`:
/// checks whether $\exists u \ge 0$ with $p_i = \tau_0 + u_i$, $\sum_i p_i = 1$, $\sum_i p_i g_i = 0$.
fn check_strict_interior_lp(g_eq: MatRef<'_, f64>) -> SoResult<bool> {
    let n = g_eq.nrows();
    let q = g_eq.ncols();
    let nf = n as f64;
    let tau0 = 1e-12 / nf;
    let n_vars = n + 2 * q;
    let n_cons = 1 + q;

    let mut c = vec![0.0_f64; n_vars];
    for slot in &mut c[n..] {
        *slot = 1.0;
    }

    let mut a = Mat::<f64>::zeros(n_cons, n_vars);
    let mut b = vec![0.0_f64; n_cons];
    // Row 0: sum_i u_i = 1 - n * tau0
    for i in 0..n {
        a[(0, i)] = 1.0;
    }
    b[0] = 1.0 - nf * tau0;

    // Rows 1..1+q: sum_i g_{ij} u_i + v^+_j - v^-_j = -tau0 * sum_i g_{ij}
    for j in 0..q {
        let mut sum_g = 0.0_f64;
        for i in 0..n {
            let gij = g_eq[(i, j)];
            a[(1 + j, i)] = gij;
            sum_g += gij;
        }
        a[(1 + j, n + j)] = 1.0;
        a[(1 + j, n + q + j)] = -1.0;
        b[1 + j] = -tau0 * sum_g;
    }

    let ipm_cfg = IpmConfig {
        max_iter: 150,
        tol: 1e-10,
        ..IpmConfig::default()
    };
    let res = solve_lp(&c, a.as_ref(), &b, &ipm_cfg)?;
    Ok(res.objective <= 1e-9 && res.primal_residual <= 1e-7)
}

/// Exact DiCiccio–Hall–Romano (1991, Theorem 1; Owen 2001 Eq. 3.19) Bartlett factor $a$.
///
/// Per `#295 #3`, falls back cleanly to `0.0` if sample moment covariance $\hat{V}$ is singular.
fn compute_bartlett_factor(g_eq: MatRef<'_, f64>) -> SoResult<f64> {
    let n = g_eq.nrows();
    let q = g_eq.ncols();
    let nf = n as f64;
    let inv_n = 1.0 / nf;

    let mut means = vec![0.0_f64; q];
    for (j, mslot) in means.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for i in 0..n {
            s += g_eq[(i, j)];
        }
        *mslot = s * inv_n;
    }

    // Fast exact 1D path
    if q == 1 {
        let mu = means[0];
        let mut m2 = 0.0_f64;
        let mut m3 = 0.0_f64;
        let mut m4 = 0.0_f64;
        for i in 0..n {
            let d = g_eq[(i, 0)] - mu;
            let d2 = d * d;
            m2 += d2;
            m3 += d2 * d;
            m4 += d2 * d2;
        }
        m2 *= inv_n;
        m3 *= inv_n;
        m4 *= inv_n;
        if !m2.is_finite() || m2 <= 1e-30 {
            return Ok(0.0);
        }
        let a = 0.5 * (m4 / (m2 * m2)) - (1.0 / 3.0) * (m3 * m3) / (m2 * m2 * m2);
        return Ok(if a.is_finite() { a } else { 0.0 });
    }

    let g_c = Mat::from_fn(n, q, |i, j| g_eq[(i, j)] - means[j]);
    let mut v_hat = safe_gram_xtx(g_c.as_ref())?;
    for c in 0..q {
        for r in 0..q {
            v_hat[(r, c)] *= inv_n;
        }
    }
    symmetrize(&mut v_hat)?;

    // Singular-covariance guard (#295 #3): fall back to a = 0.0
    let Ok(chol) = EquilibratedCholesky::factor_strict(v_hat.as_ref(), "EL Bartlett covariance")
    else {
        return Ok(0.0);
    };

    // Whiten y_i = L_V^{-1} (g_i - g_bar)
    let mut y = Mat::<f64>::zeros(n, q);
    let mut row = vec![0.0_f64; q];
    let mut sum_norm4 = 0.0_f64;
    for i in 0..n {
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = g_c[(i, j)];
        }
        if chol.solve_lower_in_place(&mut row).is_err() {
            return Ok(0.0);
        }
        let nrm = l2_norm(&row);
        let n2 = nrm * nrm;
        sum_norm4 += n2 * n2;
        for (j, &v) in row.iter().enumerate() {
            y[(i, j)] = v;
        }
    }
    let alpha_22 = sum_norm4 * inv_n;

    // sum_{r,s,t=0..q-1} ( (1/n) sum_i y_{ir} y_{is} y_{it} )^2 exploiting 6-fold permutation symmetry
    let mut sum_m3_sq = 0.0_f64;
    for r in 0..q {
        for s in r..q {
            for t in s..q {
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += y[(i, r)] * y[(i, s)] * y[(i, t)];
                }
                let mean_rst = acc * inv_n;
                let mult = if r == s && s == t {
                    1.0
                } else if r == s || s == t {
                    3.0
                } else {
                    6.0
                };
                sum_m3_sq += mult * mean_rst * mean_rst;
            }
        }
    }

    let a = (0.5 * alpha_22 - (1.0 / 3.0) * sum_m3_sq) / (q as f64);
    Ok(if a.is_finite() { a } else { 0.0 })
}

// ============================================================================
// 3. Public Empirical Likelihood Entry Points
// ============================================================================

/// Evaluate Owen (2001) Empirical Likelihood for general estimating equations
/// $E\[g(Z; \theta)\] = 0$ given an $n \times q$ matrix `g` whose rows are $g_i(\theta)^\top$.
///
/// # Errors
///
/// Returns [`SoError`] if `g` is empty, $n \le q$, inputs are non-finite, or `config` is invalid.
pub fn empirical_likelihood_estimating_eq(
    g: MatRef<'_, f64>,
    config: &ElConfig,
) -> SoResult<EmpiricalLikelihoodResult> {
    config.validate()?;
    let n = g.nrows();
    let q = g.ncols();
    if n == 0 || q == 0 {
        return Err(SoError::InvalidInput(format!(
            "empirical_likelihood_estimating_eq requires non-empty matrix, got {n}x{q}"
        )));
    }
    if n <= q {
        return Err(SoError::InsufficientObservations {
            context: "empirical_likelihood_estimating_eq".to_owned(),
            required: q + 1,
            actual: n,
        });
    }
    validate_finite_mat("g", g)?;

    let nf = n as f64;
    let inv_n = 1.0 / nf;
    let ln_inv_n = inv_n.ln();

    // 1D exact convex-hull fast path
    if q == 1 {
        let mut g_min = f64::INFINITY;
        let mut g_max = f64::NEG_INFINITY;
        for i in 0..n {
            let v = g[(i, 0)];
            if v < g_min {
                g_min = v;
            }
            if v > g_max {
                g_max = v;
            }
        }
        if g_min == 0.0 && g_max == 0.0 {
            return Ok(EmpiricalLikelihoodResult {
                neg_two_log_r: 0.0,
                neg_two_log_r_bartlett: config.bartlett.then_some(0.0),
                bartlett_factor: config.bartlett.then_some(0.0),
                p_value: 1.0,
                df: 1,
                lambda: vec![0.0],
                weights: vec![inv_n; n],
                in_convex_hull: true,
                moment_residual: 0.0,
                iterations: 0,
                converged: true,
            });
        }
        if !(g_min < 0.0 && g_max > 0.0) {
            return Ok(EmpiricalLikelihoodResult {
                neg_two_log_r: f64::INFINITY,
                neg_two_log_r_bartlett: None,
                bartlett_factor: None,
                p_value: 0.0,
                df: 1,
                lambda: vec![0.0],
                weights: Vec::new(),
                in_convex_hull: false,
                moment_residual: f64::INFINITY,
                iterations: 0,
                converged: true,
            });
        }
    }

    // Power-of-two column RMS equilibration
    let mut col_scales = Vec::with_capacity(q);
    for j in 0..q {
        let mut sum_sq = 0.0_f64;
        for i in 0..n {
            let v = g[(i, j)];
            sum_sq += v * v;
        }
        let rms = (sum_sq * inv_n).sqrt();
        if rms > 0.0 && rms.is_finite() {
            col_scales.push(exact_pow2_scale(rms));
        } else {
            col_scales.push(1.0);
        }
    }
    let g_eq = Mat::from_fn(n, q, |i, j| g[(i, j)] / col_scales[j]);

    // Fast scalar Newton path for q == 1 (zero QR / matrix allocation overhead),
    // and column-equilibrated QR damped Newton for q >= 2.
    let mut lam = vec![0.0_f64; q];
    let mut iterations = 0usize;
    let mut converged = false;

    if q == 1 {
        let mut l_val = 0.0_f64;
        for iter in 0..config.max_iter {
            let mut phi = 0.0_f64;
            let mut grad1 = 0.0_f64;
            let mut hess1 = 0.0_f64;
            for i in 0..n {
                let gi = g_eq[(i, 0)];
                let z = 1.0 + l_val * gi;
                let (ls, d1, gamma_i, _) = log_star_parts(z, nf, inv_n, ln_inv_n);
                phi -= ls;
                grad1 -= d1 * gi;
                let gg = gamma_i * gi;
                hess1 += gg * gg;
            }
            if grad1.abs() <= config.tol {
                converged = true;
                break;
            }
            iterations = iter + 1;
            let delta = if hess1 > 1e-30 && hess1.is_finite() {
                -grad1 / hess1
            } else {
                -grad1
            };
            let dir_deriv = grad1 * delta;
            if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
                break;
            }
            let mut step = 1.0_f64;
            let mut accepted = false;
            for _ in 0..45 {
                let l_try = l_val + step * delta;
                let mut phi_try = 0.0_f64;
                for i in 0..n {
                    let z = 1.0 + l_try * g_eq[(i, 0)];
                    let (ls, _, _, _) = log_star_parts(z, nf, inv_n, ln_inv_n);
                    phi_try -= ls;
                }
                if phi_try.is_finite() && phi_try <= phi + 1e-4 * step * dir_deriv {
                    l_val = l_try;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                break;
            }
        }
        lam[0] = l_val;
    } else {
        let mut grad = vec![0.0_f64; q];
        let mut a_mat = Mat::<f64>::zeros(n, q);
        let mut r_vec = vec![0.0_f64; n];
        let mut lam_trial = vec![0.0_f64; q];

        for iter in 0..config.max_iter {
            let mut phi = 0.0_f64;
            grad.fill(0.0);
            for i in 0..n {
                let mut dot_lg = 0.0_f64;
                for j in 0..q {
                    dot_lg += lam[j] * g_eq[(i, j)];
                }
                let z = 1.0 + dot_lg;
                let (ls, d1, gamma_i, r_i) = log_star_parts(z, nf, inv_n, ln_inv_n);
                phi -= ls;
                r_vec[i] = r_i;
                for j in 0..q {
                    let gij = g_eq[(i, j)];
                    grad[j] -= d1 * gij;
                    a_mat[(i, j)] = gamma_i * gij;
                }
            }

            let g_inf = inf_norm(&grad);
            if g_inf <= config.tol {
                converged = true;
                break;
            }
            iterations = iter + 1;

            let mut delta = match ColPivQrSolver::factor_equilibrated(a_mat.as_ref()) {
                Ok(qr) => col_to_vec(qr.solve_ls(col_ref_from_slice(&r_vec))?.as_ref()),
                Err(_) => grad.iter().map(|&v| -v).collect(),
            };

            let mut dir_deriv = dot(&grad, &delta)?;
            if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
                for (slot, &gi) in delta.iter_mut().zip(grad.iter()) {
                    *slot = -gi;
                }
                dir_deriv = dot(&grad, &delta)?;
            }
            if dir_deriv >= 0.0 {
                break;
            }

            // Early Farkas separating-hyperplane check: if lam^T g_i > 0 for all i,
            // then 0 is strictly outside conv{g_1, ..., g_n}.
            if iter > 0 {
                let mut min_dot = f64::INFINITY;
                for i in 0..n {
                    let mut dot_lg = 0.0_f64;
                    for j in 0..q {
                        dot_lg += lam[j] * g_eq[(i, j)];
                    }
                    if dot_lg < min_dot {
                        min_dot = dot_lg;
                    }
                }
                if min_dot > 0.0 {
                    return Ok(EmpiricalLikelihoodResult {
                        neg_two_log_r: f64::INFINITY,
                        neg_two_log_r_bartlett: None,
                        bartlett_factor: None,
                        p_value: 0.0,
                        df: q,
                        lambda: vec![0.0; q],
                        weights: Vec::new(),
                        in_convex_hull: false,
                        moment_residual: f64::INFINITY,
                        iterations,
                        converged: true,
                    });
                }
            }

            // Armijo backtracking line search
            let mut step = 1.0_f64;
            let mut accepted = false;
            for _ in 0..45 {
                for j in 0..q {
                    lam_trial[j] = lam[j] + step * delta[j];
                }
                let phi_trial = eval_dual_obj(g_eq.as_ref(), &lam_trial);
                if phi_trial.is_finite() && phi_trial <= phi + 1e-4 * step * dir_deriv {
                    lam.copy_from_slice(&lam_trial);
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                break;
            }
        }
    }

    // Evaluate primal weights and constructive convex-hull certificate
    let mut z_min = f64::INFINITY;
    let mut min_dot_lg = f64::INFINITY;
    let mut sum_p = 0.0_f64;
    let mut weights = Vec::with_capacity(n);
    let mut neg_two_log_r = 0.0_f64;
    for i in 0..n {
        let mut dot_lg = 0.0_f64;
        for j in 0..q {
            dot_lg += lam[j] * g_eq[(i, j)];
        }
        if dot_lg < min_dot_lg {
            min_dot_lg = dot_lg;
        }
        let z = 1.0 + dot_lg;
        if z < z_min {
            z_min = z;
        }
        if z > 0.0 {
            let pi = inv_n / z;
            sum_p += pi;
            weights.push(pi);
            neg_two_log_r += 2.0 * dot_lg.ln_1p();
        } else {
            weights.push(0.0);
        }
    }

    let mut moment_bal_eq = vec![0.0_f64; q];
    let mut moment_bal_orig = vec![0.0_f64; q];
    for (i, &pi) in weights.iter().enumerate() {
        for j in 0..q {
            moment_bal_eq[j] += pi * g_eq[(i, j)];
            moment_bal_orig[j] += pi * g[(i, j)];
        }
    }
    let res_eq = inf_norm(&moment_bal_eq);
    let res_orig = inf_norm(&moment_bal_orig);
    let cert_tol = (config.tol * 1e3).max(1e-7);

    // Constructive certificate requires ALL THREE:
    // (1) z_min > 1/n (strictly positive weights on true log branch),
    // (2) |sum_i p_i - 1| <= cert_tol (rules out separating-ray divergence where p_i -> 0),
    // (3) ||sum_i p_i g_tilde_i||_inf <= cert_tol.
    let in_convex_hull = if min_dot_lg > 0.0 {
        false
    } else if z_min > inv_n && (sum_p - 1.0).abs() <= cert_tol && res_eq <= cert_tol {
        true
    } else if q == 1 {
        // Already checked g_min < 0 < g_max above; z_min could be very close to 1/n near boundary
        z_min > 0.0 && (sum_p - 1.0).abs() <= 1e-4 && res_eq <= 1e-4
    } else {
        check_strict_interior_lp(g_eq.as_ref())?
    };

    if !in_convex_hull || z_min <= 0.0 || (sum_p - 1.0).abs() > 1e-4 || !neg_two_log_r.is_finite() {
        return Ok(EmpiricalLikelihoodResult {
            neg_two_log_r: f64::INFINITY,
            neg_two_log_r_bartlett: None,
            bartlett_factor: None,
            p_value: 0.0,
            df: q,
            lambda: vec![0.0; q],
            weights: Vec::new(),
            in_convex_hull: false,
            moment_residual: f64::INFINITY,
            iterations,
            converged,
        });
    }

    neg_two_log_r = neg_two_log_r.max(0.0);
    let lambda_orig: Vec<f64> = lam
        .iter()
        .zip(col_scales.iter())
        .map(|(&l, &s)| l / s)
        .collect();

    let (bartlett_factor, neg_two_log_r_bartlett, stat_for_p) = if config.bartlett {
        let a = compute_bartlett_factor(g_eq.as_ref())?;
        let denom = (1.0 + a / nf).max(0.5);
        let adj = (neg_two_log_r / denom).max(0.0);
        (Some(a), Some(adj), adj)
    } else {
        (None, None, neg_two_log_r)
    };
    let p_value = chi2_sf(stat_for_p, q as f64)?;

    Ok(EmpiricalLikelihoodResult {
        neg_two_log_r,
        neg_two_log_r_bartlett,
        bartlett_factor,
        p_value,
        df: q,
        lambda: lambda_orig,
        weights,
        in_convex_hull: true,
        moment_residual: res_orig,
        iterations,
        converged,
    })
}

/// Evaluate Owen (2001) Empirical Likelihood for the multivariate mean hypothesis
/// $H_0: E\[X\] = \mu_0$ given an $n \times q$ data matrix `x`.
///
/// # Errors
///
/// Returns [`SoError`] on dimension mismatch, non-finite inputs, or invalid `config`.
pub fn empirical_likelihood_mean(
    x: MatRef<'_, f64>,
    mu0: &[f64],
    config: &ElConfig,
) -> SoResult<EmpiricalLikelihoodResult> {
    let n = x.nrows();
    let q = x.ncols();
    if mu0.len() != q {
        return Err(SoError::DimensionMismatch {
            context: "empirical_likelihood_mean mu0".to_owned(),
            expected: q,
            actual: mu0.len(),
        });
    }
    validate_finite_mat("x", x)?;
    validate_finite_slice("mu0", mu0)?;
    let g = Mat::from_fn(n, q, |i, j| x[(i, j)] - mu0[j]);
    empirical_likelihood_estimating_eq(g.as_ref(), config)
}

/// Convenience wrapper evaluating Owen (2001) Empirical Likelihood for a univariate sample mean
/// $H_0: E\[X\] = \mu_0$.
///
/// # Errors
///
/// Returns [`SoError`] on non-finite inputs, insufficient observations, or invalid `config`.
pub fn empirical_likelihood_mean_1d(
    x: &[f64],
    mu0: f64,
    config: &ElConfig,
) -> SoResult<EmpiricalLikelihoodResult> {
    validate_finite_slice("x", x)?;
    if !mu0.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "mu0".to_owned(),
            index: 0,
        });
    }
    let g = Mat::from_fn(x.len(), 1, |i, _| x[i] - mu0);
    empirical_likelihood_estimating_eq(g.as_ref(), config)
}

/// Zero-allocation warm-started 1D Owen pseudo-log dual Newton evaluator for `el_mean_ci`.
///
/// Solves $\min_\lambda -\sum_{i=1}^n \log_*(1 + \lambda (x_i - \mu) / s)$ in-place over `x`
/// without any heap allocations and returns $-2 \ln R(\mu)$ (or `f64::INFINITY` if outside hull).
fn eval_el_1d_dual_stat(
    x: &[f64],
    x_min: f64,
    x_max: f64,
    mu: f64,
    inv_scale: f64,
    lam_hint: &mut f64,
) -> f64 {
    if mu <= x_min || mu >= x_max {
        return f64::INFINITY;
    }
    let n = x.len();
    let nf = n as f64;
    let inv_n = 1.0 / nf;
    let ln_inv_n = inv_n.ln();

    // Clamp warm-start lambda strictly inside the valid domain 1 + lam * g_i > 1/n
    let g_lo = (x_min - mu) * inv_scale;
    let g_hi = (x_max - mu) * inv_scale;
    let lam_min_safe = (inv_n - 1.0) / g_hi; // negative lower bound since g_hi > 0
    let lam_max_safe = (inv_n - 1.0) / g_lo; // positive upper bound since g_lo < 0
    let mut lam = if lam_hint.is_finite() {
        lam_hint.clamp(0.95 * lam_min_safe, 0.95 * lam_max_safe)
    } else {
        0.0
    };

    for _ in 0..80 {
        let mut phi = 0.0_f64;
        let mut grad = 0.0_f64;
        let mut hess = 0.0_f64;
        for &xi in x {
            let gi = (xi - mu) * inv_scale;
            let z = 1.0 + lam * gi;
            let (ls, d1, gamma_i, _) = log_star_parts(z, nf, inv_n, ln_inv_n);
            phi -= ls;
            grad -= d1 * gi;
            let gg = gamma_i * gi;
            hess += gg * gg;
        }
        if grad.abs() <= 1e-12 {
            break;
        }
        let delta = if hess > 1e-30 && hess.is_finite() {
            -grad / hess
        } else {
            -grad
        };
        let dir_deriv = grad * delta;
        if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
            break;
        }
        let mut step = 1.0_f64;
        let mut accepted = false;
        for _ in 0..45 {
            let l_try = lam + step * delta;
            let mut phi_try = 0.0_f64;
            for &xi in x {
                let z = 1.0 + l_try * ((xi - mu) * inv_scale);
                let (ls, _, _, _) = log_star_parts(z, nf, inv_n, ln_inv_n);
                phi_try -= ls;
            }
            if phi_try.is_finite() && phi_try <= phi + 1e-4 * step * dir_deriv {
                lam = l_try;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let mut z_min = f64::INFINITY;
    let mut sum_p = 0.0_f64;
    let mut moment_bal = 0.0_f64;
    let mut neg_two_log_r = 0.0_f64;
    for &xi in x {
        let gi = (xi - mu) * inv_scale;
        let dot_lg = lam * gi;
        let z = 1.0 + dot_lg;
        if z < z_min {
            z_min = z;
        }
        if z <= 0.0 {
            return f64::INFINITY;
        }
        let pi = inv_n / z;
        sum_p += pi;
        moment_bal += pi * gi;
        neg_two_log_r += 2.0 * dot_lg.ln_1p();
    }
    if z_min <= 0.0
        || (sum_p - 1.0).abs() > 1e-4
        || moment_bal.abs() > 1e-4
        || !neg_two_log_r.is_finite()
    {
        return f64::INFINITY;
    }
    *lam_hint = lam;
    neg_two_log_r.max(0.0)
}

/// Exact 1D profile Empirical Likelihood $(1 - \alpha)$ confidence interval for the population
/// mean $E\[X\]$ (with optional DiCiccio–Hall–Romano Bartlett correction).
///
/// Caps boundary halving at 52 steps (IEEE-754 binary64 mantissa limit, per `#295 #3`) so
/// bracketing toward $x_{\min}$ or $x_{\max}$ can never stall even on tight or skewed samples.
///
/// # Errors
///
/// Returns [`SoError`] if `x` has fewer than 2 observations, is non-finite, has zero variance
/// ($x_{\min} == x_{\max}$), or `alpha` is outside `(0, 1)`.
pub fn el_mean_ci(x: &[f64], alpha: f64, bartlett: bool) -> SoResult<ConfInt> {
    validate_alpha(alpha)?;
    if x.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "el_mean_ci".to_owned(),
            required: 2,
            actual: x.len(),
        });
    }
    validate_finite_slice("x", x)?;

    let n = x.len();
    let nf = n as f64;
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut sum = 0.0_f64;
    for &xi in x {
        if xi < x_min {
            x_min = xi;
        }
        if xi > x_max {
            x_max = xi;
        }
        sum += xi;
    }
    if x_min >= x_max {
        return Err(SoError::InvalidInput(
            "el_mean_ci requires non-constant sample (x_min < x_max)".to_owned(),
        ));
    }
    let x_bar = sum / nf;
    let chi2_dist = ChiSquared::new(1.0)?;
    let c_alpha = chi2_dist.ppf(1.0 - alpha);

    // Precompute centered moments once (scale equilibration + optional Bartlett correction + initial bracket width)
    let mut m2 = 0.0_f64;
    let mut m3 = 0.0_f64;
    let mut m4 = 0.0_f64;
    for &xi in x {
        let d = xi - x_bar;
        let d2 = d * d;
        m2 += d2;
        if bartlett {
            m3 += d2 * d;
            m4 += d2 * d2;
        }
    }
    m2 /= nf;
    let sd = m2.max(1e-30).sqrt();
    let inv_scale = 1.0 / exact_pow2_scale(sd);
    let bartlett_denom = if bartlett {
        m3 /= nf;
        m4 /= nf;
        let a = if m2 > 1e-30 && m2.is_finite() {
            let val = 0.5 * (m4 / (m2 * m2)) - (1.0 / 3.0) * (m3 * m3) / (m2 * m2 * m2);
            if val.is_finite() { val } else { 0.0 }
        } else {
            0.0
        };
        (1.0 + a / nf).max(0.5)
    } else {
        1.0
    };

    let span = (x_max - x_min).max(1.0);
    let root_tol = 1e-11 * span;
    let half_est = ((c_alpha * bartlett_denom * m2) / nf)
        .sqrt()
        .max(1e-12 * span);

    // Bracket lower endpoint in (x_min, x_bar): try tight asymptotic probe first,
    // then halve toward x_min with 52-step mantissa halving cap (#295 #3).
    let mut lam_lo_hint = 0.0_f64;
    let mut eval_w_lo = |mu: f64| -> f64 {
        let stat = eval_el_1d_dual_stat(x, x_min, x_max, mu, inv_scale, &mut lam_lo_hint);
        if stat.is_finite() {
            stat / bartlett_denom
        } else {
            f64::INFINITY
        }
    };

    let mut mu_lo = x_bar;
    let mut mu_in = x_bar;
    let mut found_lo = false;
    let probe_lo = x_bar - 1.5 * half_est;
    if probe_lo > x_min && probe_lo < x_bar {
        let wp = eval_w_lo(probe_lo);
        if wp >= c_alpha {
            mu_lo = probe_lo;
            found_lo = true;
        } else {
            mu_in = probe_lo;
            mu_lo = probe_lo;
        }
    }
    if !found_lo {
        for _ in 0..52 {
            let next = x_min + 0.5 * (mu_lo - x_min);
            if next <= x_min || next >= mu_lo {
                break;
            }
            let w = eval_w_lo(next);
            if w >= c_alpha {
                mu_lo = next;
                found_lo = true;
                break;
            }
            mu_in = next;
            mu_lo = next;
        }
    }
    let lower = if found_lo {
        let w_lo = eval_w_lo(mu_lo);
        if !w_lo.is_finite() {
            let mut a = mu_lo;
            let mut b = mu_in;
            for _ in 0..52 {
                let mid = a + 0.5 * (b - a);
                if mid <= a || mid >= b {
                    break;
                }
                let wm = eval_w_lo(mid);
                if wm.is_finite() && wm >= c_alpha {
                    a = mid;
                    break;
                } else if wm.is_finite() {
                    b = mid;
                } else {
                    a = mid;
                }
            }
            let wa = eval_w_lo(a);
            if wa.is_finite() && wa >= c_alpha {
                brent_root_try(|m| Ok(eval_w_lo(m) - c_alpha), a, b, root_tol, 100)?
            } else {
                a
            }
        } else {
            brent_root_try(|m| Ok(eval_w_lo(m) - c_alpha), mu_lo, mu_in, root_tol, 100)?
        }
    } else {
        x_min
    };

    // Bracket upper endpoint in (x_bar, x_max): tight asymptotic probe first,
    // then 52-step mantissa halving cap (#295 #3).
    let mut lam_hi_hint = 0.0_f64;
    let mut eval_w_hi = |mu: f64| -> f64 {
        let stat = eval_el_1d_dual_stat(x, x_min, x_max, mu, inv_scale, &mut lam_hi_hint);
        if stat.is_finite() {
            stat / bartlett_denom
        } else {
            f64::INFINITY
        }
    };

    let mut mu_hi = x_bar;
    let mut mu_in_hi = x_bar;
    let mut found_hi = false;
    let probe_hi = x_bar + 1.5 * half_est;
    if probe_hi > x_bar && probe_hi < x_max {
        let wp = eval_w_hi(probe_hi);
        if wp >= c_alpha {
            mu_hi = probe_hi;
            found_hi = true;
        } else {
            mu_in_hi = probe_hi;
            mu_hi = probe_hi;
        }
    }
    if !found_hi {
        for _ in 0..52 {
            let next = mu_hi + 0.5 * (x_max - mu_hi);
            if next >= x_max || next <= mu_hi {
                break;
            }
            let w = eval_w_hi(next);
            if w >= c_alpha {
                mu_hi = next;
                found_hi = true;
                break;
            }
            mu_in_hi = next;
            mu_hi = next;
        }
    }
    let upper = if found_hi {
        let w_hi = eval_w_hi(mu_hi);
        if !w_hi.is_finite() {
            let mut a = mu_in_hi;
            let mut b = mu_hi;
            for _ in 0..52 {
                let mid = a + 0.5 * (b - a);
                if mid <= a || mid >= b {
                    break;
                }
                let wm = eval_w_hi(mid);
                if wm.is_finite() && wm >= c_alpha {
                    b = mid;
                    break;
                } else if wm.is_finite() {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            let wb = eval_w_hi(b);
            if wb.is_finite() && wb >= c_alpha {
                brent_root_try(|m| Ok(eval_w_hi(m) - c_alpha), a, b, root_tol, 100)?
            } else {
                b
            }
        } else {
            brent_root_try(
                |m| Ok(eval_w_hi(m) - c_alpha),
                mu_in_hi,
                mu_hi,
                root_tol,
                100,
            )?
        }
    } else {
        x_max
    };

    ConfInt::new(lower, upper, 1.0 - alpha)
}
