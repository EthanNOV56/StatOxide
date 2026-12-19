//! System of linear equations and empirical asset-pricing estimators (`linearmodels.system` parity):
//! Seemingly Unrelated Regressions (`SurModel` — Zellner FGLS & Iterated SUR),
//! Three-Stage Least Squares (`ThreeSlsModel`), and Two-Pass Fama–MacBeth Asset Pricing
//! (`FamaMacBeth`) with Newey–West HAC SEs, Shanken (1992) errors-in-variables correction,
//! and the exact Gibbons–Ross–Shanken (1989) $F$-test for zero pricing errors.

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfInt, HacKernel, HypothesisTest, SoError, SoResult, SummaryTable, VcovKind,
    validate_positive,
};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, gram_xtx, mat_mul, mat_mul_t, mat_vec_mul, validate_finite_mat,
};
use so_reg::{VcovRequest, compute_sandwich_vcov};

use crate::utils::{
    CoefTableInput, build_summary_table, chi2_sf, cholesky_inverse_lower_strict,
    equilibrated_ls_mat, equilibrated_ls_vec, equilibrated_projected_qr_full_rank,
    equilibrated_qr_full_rank, equilibrated_xtx_inv, exact_pow2_scale, f_sf, invert_symmetric,
    quad_form, resolve_col_names, serde_mat, std_errors_from_vcov, symmetrize, t_inference,
    validate_alpha, validate_xy,
};

// ============================================================================
// 1. Shared System Equation Types
// ============================================================================

/// Single equation specification inside a multi-equation system ([`SurModel`] or [`ThreeSlsModel`]).
#[derive(Debug, Clone)]
pub struct SystemEquation<'a> {
    /// Human-readable equation label (e.g. `"eq1"`, `"consumption"`).
    pub name: String,
    /// Equation response vector $y_m$ of length `n`.
    pub y: &'a [f64],
    /// Equation design matrix $X_m$ of shape `(n, k_m)`.
    pub x: MatRef<'a, f64>,
    /// Optional predictor column names for this equation.
    pub col_names: Option<Vec<String>>,
}

impl<'a> SystemEquation<'a> {
    /// Construct a new [`SystemEquation`].
    #[must_use]
    pub fn new(name: impl Into<String>, y: &'a [f64], x: MatRef<'a, f64>) -> Self {
        Self {
            name: name.into(),
            y,
            x,
            col_names: None,
        }
    }

    /// Attach explicit predictor column names to this equation.
    #[must_use]
    pub fn with_col_names(mut self, col_names: Vec<String>) -> Self {
        self.col_names = Some(col_names);
        self
    }
}

/// Configuration for [`SurModel`] and [`ThreeSlsModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurConfig {
    /// Iterate $\hat{\Sigma}$ and $\hat{\beta}$ until convergence (Iterated SUR / 3SLS; default `false`).
    pub iterated: bool,
    /// Apply small-sample denominator $\sqrt{(n - k_a)(n - k_b)}$ when estimating $\hat{\Sigma}$ (default `false`, matching `linearmodels`).
    pub debiased_sigma: bool,
    /// Maximum FGLS / 3SLS iterations when `iterated == true` (default `100`).
    pub max_iter: usize,
    /// Infinity-norm parameter convergence tolerance for iterated estimation (default `1e-10`).
    pub tol: f64,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for SurConfig {
    fn default() -> Self {
        Self {
            iterated: false,
            debiased_sigma: false,
            max_iter: 100,
            tol: 1e-10,
            alpha: 0.05,
        }
    }
}

impl SurConfig {
    fn validate(&self) -> SoResult<()> {
        validate_alpha(self.alpha)?;
        validate_positive("SurConfig::tol", self.tol)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SurConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Per-equation results unpacked from a fitted multi-equation system.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EquationFit {
    /// Equation label.
    pub name: String,
    /// Estimated coefficients $\hat{\beta}_m$.
    pub coefficients: Vec<f64>,
    /// Parameter standard errors.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics.
    pub t_values: Vec<f64>,
    /// Two-sided p-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Equation residuals $e_m = y_m - X_m \hat{\beta}_m$.
    pub residuals: Vec<f64>,
    /// Equation centered $R^2$.
    pub r_squared: f64,
    /// Predictor column names.
    pub col_names: Vec<String>,
}

// ============================================================================
// 2. Seemingly Unrelated Regressions (`SurModel`)
// ============================================================================

/// Fitted Seemingly Unrelated Regressions system returned by [`SurModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurFit {
    /// Per-equation unpacked estimates and inference.
    pub equations: Vec<EquationFit>,
    /// Stacked system parameter vector $\hat{\beta} \in \mathbb{R}^K$.
    pub coefficients: Vec<f64>,
    /// Full stacked system covariance matrix $\widehat{\operatorname{Cov}}(\hat{\beta}) \in \mathbb{R}^{K \times K}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Estimated cross-equation residual covariance matrix $\hat{\Sigma} \in \mathbb{R}^{M \times M}$.
    #[serde(with = "serde_mat")]
    pub sigma: Mat<f64>,
    /// System McElroy (1977) $R^2$.
    pub system_r2: f64,
    /// Breusch–Pagan LM test of cross-equation error independence ($H_0: \Sigma$ diagonal).
    pub breusch_pagan_lm: HypothesisTest,
    /// Number of FGLS iterations performed (`1` for two-step Zellner SUR).
    pub iterations: usize,
    /// `true` if iterated SUR converged (always `true` for non-iterated SUR).
    pub converged: bool,
    /// Common observation count $n$ per equation.
    pub n_obs: usize,
}

impl SurFit {
    /// Format stacked system estimation results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut names = Vec::new();
        let mut ests = Vec::new();
        let mut ses = Vec::new();
        let mut ts = Vec::new();
        let mut ps = Vec::new();
        let mut cis = Vec::new();
        for eq in &self.equations {
            for j in 0..eq.coefficients.len() {
                names.push(format!("{}:{}", eq.name, eq.col_names[j]));
                ests.push(eq.coefficients[j]);
                ses.push(eq.std_errors[j]);
                ts.push(eq.t_values[j]);
                ps.push(eq.p_values[j]);
                cis.push(eq.conf_int[j]);
            }
        }
        let metadata = vec![
            ("Equations".to_owned(), format!("{}", self.equations.len())),
            ("Observations / eq".to_owned(), format!("{}", self.n_obs)),
            (
                "System R2 (McElroy)".to_owned(),
                format!("{:.4}", self.system_r2),
            ),
            (
                "Breusch-Pagan LM".to_owned(),
                format!(
                    "{:.4} (p={:.4e})",
                    self.breusch_pagan_lm.statistic, self.breusch_pagan_lm.p_value
                ),
            ),
            ("Iterations".to_owned(), format!("{}", self.iterations)),
        ];
        let coefs = CoefTableInput {
            names: &names,
            estimates: &ests,
            std_errors: &ses,
            statistics: &ts,
            p_values: &ps,
            conf_int: &cis,
        };
        build_summary_table(
            "Seemingly Unrelated Regressions (SUR)",
            metadata,
            &coefs,
            Vec::new(),
        )
    }
}

/// Zellner (1962) Seemingly Unrelated Regressions (FGLS and Iterated SUR) estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct SurModel;

impl SurModel {
    /// Fit a Seemingly Unrelated Regressions system via exact Cholesky-whitened stacked QR.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if fewer than 1 equation is provided, observation counts mismatch
    /// across equations, inputs are non-finite, or the residual covariance is singular.
    pub fn fit(equations: &[SystemEquation<'_>], config: &SurConfig) -> SoResult<SurFit> {
        config.validate()?;
        let (n, m, col_offsets, k_total, eq_names) =
            validate_system_equations("SurModel", equations)?;

        // Initial equation-by-equation OLS residuals (strict full-rank per equation).
        let mut residuals = Mat::<f64>::zeros(n, m);
        let mut beta = vec![0.0_f64; k_total];
        for (eq_idx, eq) in equations.iter().enumerate() {
            let (qr, eq_scales) =
                equilibrated_qr_full_rank(eq.x, &format!("SurModel equation `{}`", eq.name))?;
            let b_m = equilibrated_ls_vec(&qr, &eq_scales, eq.y)?;
            let fit_m = mat_vec_mul(eq.x, &b_m)?;
            let offset = col_offsets[eq_idx];
            for (j, &bj) in b_m.iter().enumerate() {
                beta[offset + j] = bj;
            }
            for i in 0..n {
                residuals[(i, eq_idx)] = eq.y[i] - fit_m[i];
            }
        }

        let max_iters = if config.iterated { config.max_iter } else { 1 };
        let mut sigma = compute_sigma_matrix(residuals.as_ref(), equations, config.debiased_sigma)?;
        let mut vcov = Mat::<f64>::zeros(k_total, k_total);
        let mut iterations = 0usize;
        let mut converged = !config.iterated;

        for iter in 1..=max_iters {
            iterations = iter;
            let p_whiten = cholesky_inverse_lower_strict(sigma.as_ref(), "SurModel::fit")?;
            let (x_w, y_w) =
                whiten_system_qr(equations, None, p_whiten.as_ref(), &col_offsets, k_total);
            let (qr_sys, sys_scales) =
                equilibrated_qr_full_rank(x_w.as_ref(), "SurModel::fit system")?;
            let beta_new = equilibrated_ls_vec(&qr_sys, &sys_scales, &y_w)?;
            vcov = equilibrated_xtx_inv(&qr_sys, &sys_scales)?;

            let max_diff = beta
                .iter()
                .zip(beta_new.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            beta = beta_new;

            // Update structural residuals and sigma.
            for (eq_idx, eq) in equations.iter().enumerate() {
                let offset = col_offsets[eq_idx];
                let k_m = eq.x.ncols();
                let b_m = &beta[offset..(offset + k_m)];
                let fit_m = mat_vec_mul(eq.x, b_m)?;
                for i in 0..n {
                    residuals[(i, eq_idx)] = eq.y[i] - fit_m[i];
                }
            }
            sigma = compute_sigma_matrix(residuals.as_ref(), equations, config.debiased_sigma)?;

            if config.iterated && max_diff <= config.tol {
                converged = true;
                break;
            }
        }

        let system_r2 = compute_mcelroy_r2(equations, residuals.as_ref(), sigma.as_ref())?;
        let breusch_pagan_lm = compute_bp_independence_lm(sigma.as_ref(), n)?;
        let eq_fits = unpack_equation_fits(
            equations,
            &eq_names,
            &col_offsets,
            &beta,
            vcov.as_ref(),
            residuals.as_ref(),
            config.alpha,
        )?;

        Ok(SurFit {
            equations: eq_fits,
            coefficients: beta,
            vcov,
            sigma,
            system_r2,
            breusch_pagan_lm,
            iterations,
            converged,
            n_obs: n,
        })
    }
}

// ============================================================================
// 3. Three-Stage Least Squares (`ThreeSlsModel`)
// ============================================================================

/// Fitted Three-Stage Least Squares system returned by [`ThreeSlsModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreeSlsFit {
    /// Per-equation unpacked estimates and inference.
    pub equations: Vec<EquationFit>,
    /// Stacked system parameter vector $\hat{\beta}_{\text{3SLS}} \in \mathbb{R}^K$.
    pub coefficients: Vec<f64>,
    /// Full stacked 3SLS covariance matrix.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Cross-equation structural residual covariance matrix $\hat{\Sigma} \in \mathbb{R}^{M \times M}$.
    #[serde(with = "serde_mat")]
    pub sigma: Mat<f64>,
    /// System McElroy $R^2$.
    pub system_r2: f64,
    /// Number of system-GLS iterations executed.
    pub iterations: usize,
    /// Whether iterated 3SLS converged.
    pub converged: bool,
    /// Common observation count $n$ per equation.
    pub n_obs: usize,
    /// Number of system instruments $L$.
    pub n_instruments: usize,
}

impl ThreeSlsFit {
    /// Format stacked 3SLS estimation results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut names = Vec::new();
        let mut ests = Vec::new();
        let mut ses = Vec::new();
        let mut ts = Vec::new();
        let mut ps = Vec::new();
        let mut cis = Vec::new();
        for eq in &self.equations {
            for j in 0..eq.coefficients.len() {
                names.push(format!("{}:{}", eq.name, eq.col_names[j]));
                ests.push(eq.coefficients[j]);
                ses.push(eq.std_errors[j]);
                ts.push(eq.t_values[j]);
                ps.push(eq.p_values[j]);
                cis.push(eq.conf_int[j]);
            }
        }
        let metadata = vec![
            ("Equations".to_owned(), format!("{}", self.equations.len())),
            ("Observations / eq".to_owned(), format!("{}", self.n_obs)),
            (
                "System instruments".to_owned(),
                format!("{}", self.n_instruments),
            ),
            (
                "System R2 (McElroy)".to_owned(),
                format!("{:.4}", self.system_r2),
            ),
            ("Iterations".to_owned(), format!("{}", self.iterations)),
        ];
        let coefs = CoefTableInput {
            names: &names,
            estimates: &ests,
            std_errors: &ses,
            statistics: &ts,
            p_values: &ps,
            conf_int: &cis,
        };
        build_summary_table(
            "Three-Stage Least Squares (3SLS)",
            metadata,
            &coefs,
            Vec::new(),
        )
    }
}

/// Zellner–Theil (1962) Three-Stage Least Squares (3SLS) system IV estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct ThreeSlsModel;

impl ThreeSlsModel {
    /// Fit a 3SLS system across `equations` using system-wide exogenous `instruments` ($n \times L$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, rank-deficient instruments, underidentified
    /// equations, or non-finite data.
    pub fn fit(
        equations: &[SystemEquation<'_>],
        instruments: MatRef<'_, f64>,
        config: &SurConfig,
    ) -> SoResult<ThreeSlsFit> {
        config.validate()?;
        let (n, m, col_offsets, k_total, eq_names) =
            validate_system_equations("ThreeSlsModel", equations)?;

        if instruments.nrows() != n || instruments.ncols() == 0 {
            return Err(SoError::DimensionMismatch {
                context: "ThreeSlsModel instruments".to_owned(),
                expected: n,
                actual: instruments.nrows(),
            });
        }
        validate_finite_mat("instruments", instruments)?;

        // Stage 1: Column-equilibrated projection of every equation's design matrix onto col(Z).
        let l_inst = instruments.ncols();
        let mut z_scales = Vec::with_capacity(l_inst);
        for j in 0..l_inst {
            let mut ss = 0.0_f64;
            for i in 0..n {
                let v = instruments[(i, j)];
                ss += v * v;
            }
            z_scales.push(exact_pow2_scale(ss.sqrt()));
        }
        let z_eq = Mat::from_fn(n, l_inst, |i, j| instruments[(i, j)] / z_scales[j]);
        let qr_z = ColPivQrSolver::factor(z_eq.as_ref(), None)?;
        let z_rank = qr_z.rank();
        let mut x_hats: Vec<Mat<f64>> = Vec::with_capacity(m);
        let mut residuals = Mat::<f64>::zeros(n, m);
        let mut beta = vec![0.0_f64; k_total];

        // Stage 2: Equation-by-equation 2SLS for consistent initial structural residuals.
        for (eq_idx, eq) in equations.iter().enumerate() {
            if z_rank < eq.x.ncols() {
                return Err(SoError::InvalidInput(format!(
                    "ThreeSlsModel equation `{}` is underidentified: instrument rank {} < {} regressors",
                    eq.name,
                    z_rank,
                    eq.x.ncols()
                )));
            }
            let pi_eq = qr_z.solve_ls_mat(eq.x)?;
            let x_hat_m = mat_mul(z_eq.as_ref(), pi_eq.as_ref())?;
            let (qr_xh, xh_scales) = equilibrated_projected_qr_full_rank(
                eq.x,
                x_hat_m.as_ref(),
                &format!("ThreeSlsModel equation `{}` projected design", eq.name),
            )?;
            let b_m = equilibrated_ls_vec(&qr_xh, &xh_scales, eq.y)?;
            // Structural residuals use original X_m!
            let fit_m = mat_vec_mul(eq.x, &b_m)?;
            let offset = col_offsets[eq_idx];
            for (j, &bj) in b_m.iter().enumerate() {
                beta[offset + j] = bj;
            }
            for i in 0..n {
                residuals[(i, eq_idx)] = eq.y[i] - fit_m[i];
            }
            x_hats.push(x_hat_m);
        }

        // Stage 3: Cholesky-whitened stacked QR over projected designs X_hat_m.
        let max_iters = if config.iterated { config.max_iter } else { 1 };
        let mut sigma = compute_sigma_matrix(residuals.as_ref(), equations, config.debiased_sigma)?;
        let mut vcov = Mat::<f64>::zeros(k_total, k_total);
        let mut iterations = 0usize;
        let mut converged = !config.iterated;

        for iter in 1..=max_iters {
            iterations = iter;
            let p_whiten = cholesky_inverse_lower_strict(sigma.as_ref(), "ThreeSlsModel::fit")?;
            let (xh_w, y_w) = whiten_system_qr(
                equations,
                Some(&x_hats),
                p_whiten.as_ref(),
                &col_offsets,
                k_total,
            );
            let (qr_sys, sys_scales) =
                equilibrated_qr_full_rank(xh_w.as_ref(), "ThreeSlsModel::fit system")?;
            let beta_new = equilibrated_ls_vec(&qr_sys, &sys_scales, &y_w)?;
            vcov = equilibrated_xtx_inv(&qr_sys, &sys_scales)?;

            let max_diff = beta
                .iter()
                .zip(beta_new.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            beta = beta_new;

            for (eq_idx, eq) in equations.iter().enumerate() {
                let offset = col_offsets[eq_idx];
                let k_m = eq.x.ncols();
                let b_m = &beta[offset..(offset + k_m)];
                let fit_m = mat_vec_mul(eq.x, b_m)?;
                for i in 0..n {
                    residuals[(i, eq_idx)] = eq.y[i] - fit_m[i];
                }
            }
            sigma = compute_sigma_matrix(residuals.as_ref(), equations, config.debiased_sigma)?;

            if config.iterated && max_diff <= config.tol {
                converged = true;
                break;
            }
        }

        let system_r2 = compute_mcelroy_r2(equations, residuals.as_ref(), sigma.as_ref())?;
        let eq_fits = unpack_equation_fits(
            equations,
            &eq_names,
            &col_offsets,
            &beta,
            vcov.as_ref(),
            residuals.as_ref(),
            config.alpha,
        )?;

        Ok(ThreeSlsFit {
            equations: eq_fits,
            coefficients: beta,
            vcov,
            sigma,
            system_r2,
            iterations,
            converged,
            n_obs: n,
            n_instruments: instruments.ncols(),
        })
    }
}

type ValidatedSystemMeta = (usize, usize, Vec<usize>, usize, Vec<Vec<String>>);

fn validate_system_equations(
    context: &str,
    equations: &[SystemEquation<'_>],
) -> SoResult<ValidatedSystemMeta> {
    let m = equations.len();
    if m == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: requires at least one equation"
        )));
    }
    let (n, _) = validate_xy(context, equations[0].x, equations[0].y)?;
    let mut offsets = Vec::with_capacity(m);
    let mut names = Vec::with_capacity(m);
    let mut k_total = 0usize;

    for (idx, eq) in equations.iter().enumerate() {
        let (ni, ki) = validate_xy(&format!("{context} equation[{idx}]"), eq.x, eq.y)?;
        if ni != n {
            return Err(SoError::DimensionMismatch {
                context: format!("{context} equation `{}` rows", eq.name),
                expected: n,
                actual: ni,
            });
        }
        if n <= ki {
            return Err(SoError::InsufficientObservations {
                context: format!("{context} equation `{}`", eq.name),
                required: ki + 1,
                actual: n,
            });
        }
        let col_n = resolve_col_names(ki, eq.col_names.as_deref())?;
        offsets.push(k_total);
        k_total += ki;
        names.push(col_n);
    }

    Ok((n, m, offsets, k_total, names))
}

fn compute_sigma_matrix(
    residuals: MatRef<'_, f64>,
    equations: &[SystemEquation<'_>],
    debiased: bool,
) -> SoResult<Mat<f64>> {
    let n = residuals.nrows();
    let m = residuals.ncols();
    let ete = gram_xtx(residuals)?;
    let mut sigma = Mat::<f64>::zeros(m, m);
    for b in 0..m {
        for a in b..m {
            let denom = if debiased {
                let da = (n - equations[a].x.ncols()) as f64;
                let db = (n - equations[b].x.ncols()) as f64;
                (da * db).sqrt().max(1.0)
            } else {
                n as f64
            };
            let val = ete[(a, b)] / denom;
            sigma[(a, b)] = val;
            sigma[(b, a)] = val;
        }
    }
    Ok(sigma)
}

fn whiten_system_qr(
    equations: &[SystemEquation<'_>],
    projected_x: Option<&[Mat<f64>]>,
    p_whiten: MatRef<'_, f64>,
    col_offsets: &[usize],
    k_total: usize,
) -> (Mat<f64>, Vec<f64>) {
    let m = equations.len();
    let n = equations[0].y.len();
    let mut x_w = Mat::<f64>::zeros(m * n, k_total);
    let mut y_w = vec![0.0_f64; m * n];

    for a in 0..m {
        let row_base = a * n;
        for b in 0..m {
            let pab = p_whiten[(a, b)];
            if pab == 0.0 {
                continue;
            }
            let yb = equations[b].y;
            for i in 0..n {
                y_w[row_base + i] += pab * yb[i];
            }
            let col_base = col_offsets[b];
            let xb = match projected_x {
                Some(xhs) => xhs[b].as_ref(),
                None => equations[b].x,
            };
            let kb = xb.ncols();
            for j in 0..kb {
                for i in 0..n {
                    x_w[(row_base + i, col_base + j)] += pab * xb[(i, j)];
                }
            }
        }
    }

    (x_w, y_w)
}

fn compute_mcelroy_r2(
    equations: &[SystemEquation<'_>],
    residuals: MatRef<'_, f64>,
    sigma: MatRef<'_, f64>,
) -> SoResult<f64> {
    let n = residuals.nrows();
    let m = residuals.ncols();
    let sigma_inv = invert_symmetric(sigma)?;

    let mut y_centered = Mat::<f64>::zeros(n, m);
    for (eq_idx, eq) in equations.iter().enumerate() {
        let mean_y = eq.y.iter().sum::<f64>() / (n as f64);
        for (i, &yi) in eq.y.iter().enumerate() {
            y_centered[(i, eq_idx)] = yi - mean_y;
        }
    }

    let ete = gram_xtx(residuals)?;
    let yty = gram_xtx(y_centered.as_ref())?;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for a in 0..m {
        for b in 0..m {
            num += sigma_inv[(a, b)] * ete[(a, b)];
            den += sigma_inv[(a, b)] * yty[(a, b)];
        }
    }
    if den > 1e-24 {
        Ok(1.0 - num / den)
    } else {
        Ok(0.0)
    }
}

fn compute_bp_independence_lm(sigma: MatRef<'_, f64>, n: usize) -> SoResult<HypothesisTest> {
    let m = sigma.nrows();
    if m < 2 {
        return Ok(HypothesisTest {
            test_name: "Breusch-Pagan LM test of cross-equation independence".to_owned(),
            statistic: 0.0,
            p_value: 1.0,
            df: Some(0.0),
            alternative: Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        });
    }
    let mut sum_r2 = 0.0_f64;
    for b in 0..m {
        for a in (b + 1)..m {
            let denom = sigma[(a, a)] * sigma[(b, b)];
            if denom > 1e-24 {
                let r2 = (sigma[(a, b)] * sigma[(a, b)]) / denom;
                sum_r2 += r2;
            }
        }
    }
    let stat = ((n as f64) * sum_r2).max(0.0);
    let df = (m * (m - 1) / 2) as f64;
    let p_value = chi2_sf(stat, df)?;
    Ok(HypothesisTest {
        test_name: "Breusch-Pagan LM test of cross-equation independence".to_owned(),
        statistic: stat,
        p_value,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    })
}

fn unpack_equation_fits(
    equations: &[SystemEquation<'_>],
    eq_names: &[Vec<String>],
    col_offsets: &[usize],
    beta: &[f64],
    vcov: MatRef<'_, f64>,
    residuals: MatRef<'_, f64>,
    alpha: f64,
) -> SoResult<Vec<EquationFit>> {
    let n = residuals.nrows();
    let mut out = Vec::with_capacity(equations.len());
    for (eq_idx, eq) in equations.iter().enumerate() {
        let offset = col_offsets[eq_idx];
        let k_m = eq.x.ncols();
        let coef = beta[offset..(offset + k_m)].to_vec();
        let ses: Vec<f64> = (0..k_m)
            .map(|j| vcov[(offset + j, offset + j)].max(0.0).sqrt())
            .collect();
        let df_m = (n.saturating_sub(k_m)).max(1) as f64;
        let (t_values, p_values, conf_int) = t_inference(&coef, &ses, df_m, alpha)?;
        let res_m: Vec<f64> = (0..n).map(|i| residuals[(i, eq_idx)]).collect();
        let rss: f64 = res_m.iter().map(|&e| e * e).sum();
        let y_mean = eq.y.iter().sum::<f64>() / (n as f64);
        let tss: f64 = eq.y.iter().map(|&yi| (yi - y_mean).powi(2)).sum();
        let r_squared = if tss > 0.0 { 1.0 - rss / tss } else { 0.0 };

        out.push(EquationFit {
            name: eq.name.clone(),
            coefficients: coef,
            std_errors: ses,
            t_values,
            p_values,
            conf_int,
            residuals: res_m,
            r_squared,
            col_names: eq_names[eq_idx].clone(),
        });
    }
    Ok(out)
}

// ============================================================================
// 4. Fama–MacBeth Two-Pass Asset Pricing + Shanken (1992) + GRS (1989)
// ============================================================================

/// Active standard-error method reported in [`FamaMacBethFit`] inference tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FamaMacBethSeMethod {
    /// Classical Fama–MacBeth (1973) time-series standard errors of $\hat{\lambda}_t$.
    #[default]
    FamaMacBeth,
    /// Newey–West (1987) HAC standard errors accounting for serial correlation in $\hat{\lambda}_t$.
    NeweyWest,
    /// Shanken (1992) errors-in-variables (EIV) corrected standard errors for generated $\hat{\beta}_i$.
    Shanken,
}

/// Configuration for [`FamaMacBeth`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FamaMacBethConfig {
    /// Active standard-error estimator used for `vcov`, `std_errors`, `t_values`, and `conf_int`.
    pub se_method: FamaMacBethSeMethod,
    /// Optional lag truncation for Newey–West HAC SEs (`None` selects Andrews AR(1) automatic bandwidth).
    pub hac_lags: Option<usize>,
    /// Include a zero-beta cross-sectional intercept $\lambda_0$ in Pass 2 (default `true`).
    pub include_intercept: bool,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Optional risk factor names of length $K$.
    pub factor_names: Option<Vec<String>>,
}

impl Default for FamaMacBethConfig {
    fn default() -> Self {
        Self {
            se_method: FamaMacBethSeMethod::FamaMacBeth,
            hac_lags: None,
            include_intercept: true,
            alpha: 0.05,
            factor_names: None,
        }
    }
}

/// Fitted two-pass Fama–MacBeth asset pricing model returned by [`FamaMacBeth::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FamaMacBethFit {
    /// Estimated cross-sectional risk premia $\hat{\lambda}$ (`[(Intercept), f_1, ..., f_K]` if intercept included).
    pub risk_premia: Vec<f64>,
    /// Active covariance matrix selected by `config.se_method`.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Classical Fama–MacBeth time-series covariance matrix $\widehat{V}_{\text{FM}}$.
    #[serde(with = "serde_mat")]
    pub vcov_fm: Mat<f64>,
    /// Newey–West HAC covariance matrix $\widehat{V}_{\text{HAC}}$.
    #[serde(with = "serde_mat")]
    pub vcov_hac: Mat<f64>,
    /// Shanken (1992) EIV-corrected covariance matrix $\widehat{V}_{\text{Shanken}}$.
    #[serde(with = "serde_mat")]
    pub vcov_shanken: Mat<f64>,
    /// Shanken (1992) errors-in-variables inflation factor $c = \hat{\lambda}_f^\top \hat{\Sigma}_f^{-1} \hat{\lambda}_f$.
    pub shanken_factor: f64,
    /// Active standard errors $\sqrt{\operatorname{diag}(\text{vcov})}$.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics ($T - 1$ degrees of freedom).
    pub t_values: Vec<f64>,
    /// Two-sided p-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals at coverage `1 - alpha`.
    pub conf_int: Vec<ConfInt>,
    /// Pass-1 time-series pricing errors (alphas) $\hat{\alpha} \in \mathbb{R}^N$ per test asset.
    pub alphas: Vec<f64>,
    /// Pass-1 estimated factor loadings $\hat{B} \in \mathbb{R}^{N \times K}$.
    #[serde(with = "serde_mat")]
    pub betas: Mat<f64>,
    /// Period-by-period cross-sectional risk premia $\hat{\lambda}_t$ ($T \times p_{\text{cs}}$).
    #[serde(with = "serde_mat")]
    pub lambda_series: Mat<f64>,
    /// Mean cross-sectional $R^2$ across the $T$ Pass-2 regressions.
    pub mean_cross_sectional_r2: f64,
    /// Exact Gibbons–Ross–Shanken (1989) $F$-test of $H_0: \alpha_1 = \dots = \alpha_N = 0$
    /// (`None` if $T \le N + K$).
    pub grs_test: Option<HypothesisTest>,
    /// Number of time periods $T$.
    pub n_periods: usize,
    /// Number of test assets $N$.
    pub n_assets: usize,
    /// Number of risk factors $K$.
    pub n_factors: usize,
    /// Active SE method used.
    pub se_method: FamaMacBethSeMethod,
    /// Parameter names corresponding to `risk_premia`.
    pub param_names: Vec<String>,
}

impl FamaMacBethFit {
    /// Format Fama–MacBeth risk-premia estimates, Shanken factor, and GRS test as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut metadata = vec![
            ("Time periods (T)".to_owned(), format!("{}", self.n_periods)),
            ("Test assets (N)".to_owned(), format!("{}", self.n_assets)),
            ("Risk factors (K)".to_owned(), format!("{}", self.n_factors)),
            ("SE method".to_owned(), format!("{:?}", self.se_method)),
            (
                "Shanken factor c".to_owned(),
                format!("{:.4}", self.shanken_factor),
            ),
            (
                "Mean CS R-squared".to_owned(),
                format!("{:.4}", self.mean_cross_sectional_r2),
            ),
        ];
        if let Some(ref grs) = self.grs_test {
            metadata.push((
                "GRS F-test".to_owned(),
                format!("{:.4} (p={:.4e})", grs.statistic, grs.p_value),
            ));
        }
        let coefs = CoefTableInput {
            names: &self.param_names,
            estimates: &self.risk_premia,
            std_errors: &self.std_errors,
            statistics: &self.t_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            "Fama-MacBeth Two-Pass Asset Pricing Results",
            metadata,
            &coefs,
            Vec::new(),
        )
    }
}

/// Two-pass Fama–MacBeth (1973) cross-sectional asset pricing estimator with Newey–West HAC,
/// Shanken (1992) EIV correction, and exact Gibbons–Ross–Shanken (1989) $F$-test.
#[derive(Debug, Clone, Copy, Default)]
pub struct FamaMacBeth;

impl FamaMacBeth {
    /// Fit two-pass Fama–MacBeth regressions on excess `returns` ($T \times N$),
    /// risk `factors` ($T \times K$), and period identifiers `time_ids` (length $T$).
    ///
    /// Rows are ordered chronologically by `time_ids` before computing Newey–West HAC covariances.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, duplicate time IDs, non-finite inputs,
    /// insufficient time periods ($T \le K + 2$), or insufficient test assets ($N \le p_{\text{cs}}$).
    pub fn fit(
        returns: MatRef<'_, f64>,
        factors: MatRef<'_, f64>,
        time_ids: &[usize],
        config: &FamaMacBethConfig,
    ) -> SoResult<FamaMacBethFit> {
        validate_alpha(config.alpha)?;
        let t_len = returns.nrows();
        let n_assets = returns.ncols();
        let k_factors = factors.ncols();

        if t_len == 0 || n_assets == 0 || k_factors == 0 {
            return Err(SoError::InvalidInput(format!(
                "FamaMacBeth requires non-empty returns ({t_len}x{n_assets}) and factors ({}x{k_factors})",
                factors.nrows()
            )));
        }
        if factors.nrows() != t_len {
            return Err(SoError::DimensionMismatch {
                context: "FamaMacBeth factors rows".to_owned(),
                expected: t_len,
                actual: factors.nrows(),
            });
        }
        if time_ids.len() != t_len {
            return Err(SoError::DimensionMismatch {
                context: "FamaMacBeth time_ids".to_owned(),
                expected: t_len,
                actual: time_ids.len(),
            });
        }
        validate_finite_mat("returns", returns)?;
        validate_finite_mat("factors", factors)?;

        let p_cs = k_factors + usize::from(config.include_intercept);
        if t_len <= k_factors + 2 {
            return Err(SoError::InsufficientObservations {
                context: "FamaMacBeth time periods".to_owned(),
                required: k_factors + 3,
                actual: t_len,
            });
        }
        if n_assets <= p_cs {
            return Err(SoError::InsufficientObservations {
                context: "FamaMacBeth test assets".to_owned(),
                required: p_cs + 1,
                actual: n_assets,
            });
        }

        // Sort rows strictly chronologically by time_ids.
        let mut order: Vec<(usize, usize)> = time_ids
            .iter()
            .copied()
            .enumerate()
            .map(|(idx, tid)| (tid, idx))
            .collect();
        order.sort_by_key(|&(tid, _)| tid);
        for w in order.windows(2) {
            if w[0].0 == w[1].0 {
                return Err(SoError::InvalidInput(format!(
                    "FamaMacBeth: duplicate time_id {}",
                    w[0].0
                )));
            }
        }
        let r_sorted = Mat::from_fn(t_len, n_assets, |r, c| returns[(order[r].1, c)]);
        let f_sorted = Mat::from_fn(t_len, k_factors, |r, c| factors[(order[r].1, c)]);

        let factor_names = resolve_col_names(k_factors, config.factor_names.as_deref())?;
        let mut param_names = Vec::with_capacity(p_cs);
        if config.include_intercept {
            param_names.push("(Intercept)".to_owned());
        }
        param_names.extend(factor_names);

        // Pass 1: Time-series regressions R_{t,i} = alpha_i + beta_i' f_t + e_{t,i}.
        let f_design = Mat::from_fn(t_len, k_factors + 1, |t, j| {
            if j == 0 { 1.0 } else { f_sorted[(t, j - 1)] }
        });
        let (qr_ts, ts_scales) =
            equilibrated_qr_full_rank(f_design.as_ref(), "FamaMacBeth Pass-1 factors")?;
        let ts_coef = equilibrated_ls_mat(&qr_ts, &ts_scales, r_sorted.as_ref())?; // (K + 1) x N
        let alphas: Vec<f64> = (0..n_assets).map(|i| ts_coef[(0, i)]).collect();
        let betas = Mat::from_fn(n_assets, k_factors, |i, k| ts_coef[(k + 1, i)]);
        let ts_fitted = mat_mul(f_design.as_ref(), ts_coef.as_ref())?;
        let ts_resid = Mat::from_fn(t_len, n_assets, |t, i| r_sorted[(t, i)] - ts_fitted[(t, i)]);

        // Factor means & covariances (MLE 1/T for GRS; unbiased 1/(T-1) for Shanken).
        let tf = t_len as f64;
        let mut f_mean = vec![0.0_f64; k_factors];
        for (k, slot) in f_mean.iter_mut().enumerate() {
            let mut s = 0.0_f64;
            for t in 0..t_len {
                s += f_sorted[(t, k)];
            }
            *slot = s / tf;
        }
        let f_centered = Mat::from_fn(t_len, k_factors, |t, k| f_sorted[(t, k)] - f_mean[k]);
        let ftf = gram_xtx(f_centered.as_ref())?;
        let sigma_f_mle = Mat::from_fn(k_factors, k_factors, |i, j| ftf[(i, j)] / tf);
        let sigma_f_unbiased = Mat::from_fn(k_factors, k_factors, |i, j| ftf[(i, j)] / (tf - 1.0));

        // Residual covariances (MLE 1/T for GRS; unbiased 1/(T-K-1) for Shanken).
        let ete = gram_xtx(ts_resid.as_ref())?;
        let sigma_e_mle = Mat::from_fn(n_assets, n_assets, |i, j| ete[(i, j)] / tf);
        let df_ts = (t_len - k_factors - 1) as f64;
        let sigma_e_unbiased = Mat::from_fn(n_assets, n_assets, |i, j| ete[(i, j)] / df_ts);

        // Exact Gibbons-Ross-Shanken (1989) F-test for H0: alpha_1 = ... = alpha_N = 0.
        let grs_test = if t_len > n_assets + k_factors {
            let se_inv = invert_symmetric(sigma_e_mle.as_ref())?;
            let sf_inv = invert_symmetric(sigma_f_mle.as_ref())?;
            let alpha_quad = quad_form(&alphas, se_inv.as_ref()).max(0.0);
            let sharpe_sq = quad_form(&f_mean, sf_inv.as_ref()).max(0.0);
            let df1 = n_assets as f64;
            let df2 = (t_len - n_assets - k_factors) as f64;
            let grs_f = (df2 / df1) * alpha_quad / (1.0 + sharpe_sq);
            let p_val = f_sf(grs_f, df1, df2)?;
            Some(HypothesisTest {
                test_name: "Gibbons-Ross-Shanken (GRS) F-test".to_owned(),
                statistic: grs_f,
                p_value: p_val,
                df: Some(df1),
                alternative: Alternative::Greater,
                estimate: None,
                null_value: Some(0.0),
                conf_int: None,
            })
        } else {
            None
        };

        // Pass 2: Cross-sectional regressions R_{t, .} = X_cs * lambda_t + u_t for every period t.
        let x_cs = Mat::from_fn(n_assets, p_cs, |i, j| {
            if config.include_intercept {
                if j == 0 { 1.0 } else { betas[(i, j - 1)] }
            } else {
                betas[(i, j)]
            }
        });
        let (qr_cs, cs_scales) = equilibrated_qr_full_rank(
            x_cs.as_ref(),
            "FamaMacBeth Pass-2 cross-sectional beta matrix",
        )?;
        let r_trans = Mat::from_fn(n_assets, t_len, |i, t| r_sorted[(t, i)]);
        let lambda_cols = equilibrated_ls_mat(&qr_cs, &cs_scales, r_trans.as_ref())?; // p_cs x T
        let lambda_series = Mat::from_fn(t_len, p_cs, |t, j| lambda_cols[(j, t)]);

        // Mean cross-sectional R^2.
        let mut r2_sum = 0.0_f64;
        for t in 0..t_len {
            let mut r_mean = 0.0_f64;
            for i in 0..n_assets {
                r_mean += r_sorted[(t, i)];
            }
            r_mean /= n_assets as f64;
            let mut rss_t = 0.0_f64;
            let mut tss_t = 0.0_f64;
            for i in 0..n_assets {
                let mut pred = 0.0_f64;
                for j in 0..p_cs {
                    pred += x_cs[(i, j)] * lambda_series[(t, j)];
                }
                let e = r_sorted[(t, i)] - pred;
                rss_t += e * e;
                let d = r_sorted[(t, i)] - r_mean;
                tss_t += d * d;
            }
            if tss_t > 0.0 {
                r2_sum += 1.0 - rss_t / tss_t;
            }
        }
        let mean_cross_sectional_r2 = r2_sum / tf;

        // Time-series mean risk premia.
        let mut risk_premia = vec![0.0_f64; p_cs];
        for (j, slot) in risk_premia.iter_mut().enumerate() {
            let mut s = 0.0_f64;
            for t in 0..t_len {
                s += lambda_series[(t, j)];
            }
            *slot = s / tf;
        }

        // Classical Fama-MacBeth covariance: (1 / (T * (T - 1))) * sum (lambda_t - bar_lambda)(...)'.
        let lambda_centered =
            Mat::from_fn(t_len, p_cs, |t, j| lambda_series[(t, j)] - risk_premia[j]);
        let ltl = gram_xtx(lambda_centered.as_ref())?;
        let mut vcov_fm = Mat::from_fn(p_cs, p_cs, |i, j| ltl[(i, j)] / (tf * (tf - 1.0)));
        symmetrize(&mut vcov_fm);

        // Newey-West HAC covariance on centered lambda_t sequence.
        let bread_inv_t = Mat::from_fn(p_cs, p_cs, |i, j| if i == j { 1.0 / tf } else { 0.0 });
        let hac_req = VcovRequest::new(
            VcovKind::HAC {
                kernel: HacKernel::Bartlett,
                lags: config.hac_lags,
            },
            tf - 1.0,
        );
        let mut vcov_hac =
            compute_sandwich_vcov(bread_inv_t.as_ref(), lambda_centered.as_ref(), &hac_req)?;
        let ssc_t = tf / (tf - 1.0);
        for j in 0..p_cs {
            for i in 0..p_cs {
                vcov_hac[(i, j)] *= ssc_t;
            }
        }
        symmetrize(&mut vcov_hac);

        // Shanken (1992) errors-in-variables correction:
        // c = lambda_f' Sigma_f^{-1} lambda_f,
        // V_Shanken = (1 / T) * ((1 + c) * A Sigma_e A' + Sigma_f_padded).
        let f_offset = usize::from(config.include_intercept);
        let lambda_f = &risk_premia[f_offset..];
        let sigma_f_inv = invert_symmetric(sigma_f_unbiased.as_ref())?;
        let shanken_factor = quad_form(lambda_f, sigma_f_inv.as_ref()).max(0.0);

        let xtx_inv = equilibrated_xtx_inv(&qr_cs, &cs_scales)?;
        let a_mat = mat_mul_t(xtx_inv.as_ref(), x_cs.as_ref())?; // p_cs x N
        let a_se = mat_mul(a_mat.as_ref(), sigma_e_unbiased.as_ref())?;
        let a_se_at = mat_mul_t(a_se.as_ref(), a_mat.as_ref())?;

        let mut vcov_shanken = Mat::<f64>::zeros(p_cs, p_cs);
        for i in 0..p_cs {
            for j in 0..p_cs {
                let mut val = (1.0 + shanken_factor) * a_se_at[(i, j)];
                if i >= f_offset && j >= f_offset {
                    val += sigma_f_unbiased[(i - f_offset, j - f_offset)];
                }
                vcov_shanken[(i, j)] = val / tf;
            }
        }
        symmetrize(&mut vcov_shanken);

        let vcov = match config.se_method {
            FamaMacBethSeMethod::FamaMacBeth => vcov_fm.clone(),
            FamaMacBethSeMethod::NeweyWest => vcov_hac.clone(),
            FamaMacBethSeMethod::Shanken => vcov_shanken.clone(),
        };
        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (t_values, p_values, conf_int) =
            t_inference(&risk_premia, &std_errors, tf - 1.0, config.alpha)?;

        Ok(FamaMacBethFit {
            risk_premia,
            vcov,
            vcov_fm,
            vcov_hac,
            vcov_shanken,
            shanken_factor,
            std_errors,
            t_values,
            p_values,
            conf_int,
            alphas,
            betas,
            lambda_series,
            mean_cross_sectional_r2,
            grs_test,
            n_periods: t_len,
            n_assets,
            n_factors: k_factors,
            se_method: config.se_method,
            param_names,
        })
    }
}
