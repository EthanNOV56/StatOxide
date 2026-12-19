//! Multivariate time-series econometrics: Vector Autoregression (VAR), lag-order
//! selection (AIC/BIC/HQIC/FPE), companion stability & eigenvalues, Granger causality,
//! Impulse Response Functions (IRF/OIRF with Rayon deterministic residual-bootstrap CIs),
//! Forecast Error Variance Decomposition (FEVD), Structural VAR (Cholesky, $A$/$B$
//! constraints, and Blanchard–Quah long-run identification), Johansen reduced-rank
//! cointegration tests & VECM estimation, and Jordà (2005) Local Projections with
//! automatic Newey–West HAC standard errors.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{HacKernel, SoError, SoResult, SoRng, VcovKind, validate_finite_slice};
use so_dist::{ChiSquared, ContinuousDist, FisherF};
use so_linalg::{Mat, MatRef, SymEigSolver, mat_mul, mat_mul_t, mat_vec_mul, validate_finite_mat};
use so_optim::{FiniteDiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_lbfgs};
use so_reg::{OlsModel, VcovRequest};
use so_special::{Complex64, norm_ppf};

use crate::utils::{
    EquilibratedCholesky, EquilibratedLu, HALF_LN_2PI, equilibrated_ls_full_rank,
    invert_symmetric_safe, mat_add, mat_sub, quad_aba_t, real_matrix_eigenvalues, serde_mat,
    serde_vec_complex, serde_vec_mat, symmetrize,
};

/// Deterministic trend terms in a VAR($p$) model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VarTrend {
    /// No deterministic terms.
    None,
    /// Intercept vector $c \in \mathbb{R}^K$ (default).
    #[default]
    Const,
    /// Intercept vector plus linear time trend $c + d \cdot t$.
    ConstTrend,
}

impl VarTrend {
    #[must_use]
    const fn n_cols(self) -> usize {
        match self {
            Self::None => 0,
            Self::Const => 1,
            Self::ConstTrend => 2,
        }
    }
}

/// Information criteria evaluated at a single candidate VAR lag order $p$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VarLagScore {
    /// Candidate lag order $p$.
    pub lag: usize,
    /// Lütkepohl Akaike Information Criterion.
    pub aic: f64,
    /// Lütkepohl Bayesian / Schwarz Information Criterion.
    pub bic: f64,
    /// Hannan–Quinn Information Criterion.
    pub hqic: f64,
    /// Final Prediction Error.
    pub fpe: f64,
}

/// Result of [`select_var_order`] over lags $0, \dots, p_{\max}$ on a common effective sample.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VarOrderSelection {
    /// Per-lag information criteria table.
    pub scores: Vec<VarLagScore>,
    /// Lag minimizing AIC.
    pub best_aic: usize,
    /// Lag minimizing BIC.
    pub best_bic: usize,
    /// Lag minimizing HQIC.
    pub best_hqic: usize,
    /// Lag minimizing FPE.
    pub best_fpe: usize,
    /// Common effective sample size $T - p_{\max}$ used across all candidate lags.
    pub n_obs: usize,
}

/// Bootstrap confidence interval configuration for VAR impulse response functions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IrfBootstrapConfig {
    /// Number of deterministic residual-bootstrap replications (e.g., `500`).
    pub n_boot: usize,
    /// Significance level `alpha` in `(0, 1)` (e.g., `0.05` for 95% bands).
    pub alpha: f64,
    /// Deterministic 64-bit RNG seed.
    pub seed: u64,
}

/// Impulse Response Function (IRF / OIRF) output with optional bootstrap confidence bands.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IrfResult {
    /// Response matrices $\Theta_0, \dots, \Theta_H \in \mathbb{R}^{K \times K}$
    /// where entry `(i, j)` is the response of variable `i` to a shock in variable `j`.
    #[serde(with = "serde_vec_mat")]
    pub responses: Vec<Mat<f64>>,
    /// Lower pointwise bootstrap quantile matrices (if bootstrapped).
    pub lower: Option<Vec<Vec<f64>>>,
    /// Upper pointwise bootstrap quantile matrices (if bootstrapped).
    pub upper: Option<Vec<Vec<f64>>>,
    /// Whether shocks are Cholesky-orthogonalized (`true` for OIRF, `false` for reduced-form MA($\infty$)).
    pub orthogonalized: bool,
    /// System dimension $K$.
    pub n_vars: usize,
}

/// Granger causality Wald & $F$-test result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrangerResult {
    /// Asymptotic Wald $\chi^2_q$ statistic.
    pub wald_statistic: f64,
    /// Upper-tail $\chi^2_q$ p-value.
    pub wald_p_value: f64,
    /// Finite-sample $F(q, K \cdot \text{df\_resid})$ statistic.
    pub f_statistic: f64,
    /// Upper-tail $F$ p-value.
    pub f_p_value: f64,
    /// Number of linear restrictions $q$.
    pub df_num: usize,
    /// Denominator residual degrees of freedom $K \cdot \text{df\_resid}$.
    pub df_denom: usize,
}

/// Multi-step VAR forecast output with exact forecast error covariances.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VarForecast {
    /// Point forecasts $\hat{Y}_{T+1|T}, \dots, \hat{Y}_{T+h|T}$ (`steps x K`).
    #[serde(with = "serde_mat")]
    pub mean: Mat<f64>,
    /// Exact forecast error covariance matrices $\operatorname{MSE}(h) \in \mathbb{R}^{K \times K}$.
    #[serde(with = "serde_vec_mat")]
    pub covs: Vec<Mat<f64>>,
}

/// Fitted Vector Autoregression `VAR(p)` returned by [`VarModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VarFit {
    /// System dimension $K$.
    pub n_vars: usize,
    /// Autoregressive lag order $p$.
    pub lags: usize,
    /// Deterministic trend specification.
    pub trend: VarTrend,
    /// Effective sample size $T_{\text{eff}} = T - p$.
    pub n_obs: usize,
    /// Residual degrees of freedom per equation $T_{\text{eff}} - (d + K p)$.
    pub df_resid: usize,
    /// Intercept vector $c \in \mathbb{R}^K$ (if `Const` or `ConstTrend`).
    pub intercept: Option<Vec<f64>>,
    /// Linear time-trend slope vector $d \in \mathbb{R}^K$ (if `ConstTrend`).
    pub trend_coefs: Option<Vec<f64>>,
    /// Lag coefficient matrices $A_1, \dots, A_p \in \mathbb{R}^{K \times K}$.
    #[serde(with = "serde_vec_mat")]
    pub coefs_ar: Vec<Mat<f64>>,
    /// Full stacked OLS coefficient matrix $B \in \mathbb{R}^{(d + K p) \times K}$.
    #[serde(with = "serde_mat")]
    pub coef_matrix: Mat<f64>,
    /// Inverse Gram matrix $(Z^\top Z)^+$ retained for exact Granger Wald tests.
    #[serde(with = "serde_mat")]
    pub ztz_inv: Mat<f64>,
    /// Degrees-of-freedom adjusted residual covariance $\hat{\Sigma}_{\text{df}} = \frac{1}{\text{df\_resid}} E^\top E$.
    #[serde(with = "serde_mat")]
    pub sigma: Mat<f64>,
    /// Maximum-likelihood residual covariance $\hat{\Sigma}_{\text{mle}} = \frac{1}{T_{\text{eff}}} E^\top E$.
    #[serde(with = "serde_mat")]
    pub sigma_mle: Mat<f64>,
    /// In-sample residual matrix $E \in \mathbb{R}^{T_{\text{eff}} \times K}$.
    #[serde(with = "serde_mat")]
    pub residuals: Mat<f64>,
    /// Companion matrix eigenvalues $\lambda_1, \dots, \lambda_{K p} \in \mathbb{C}$.
    #[serde(with = "serde_vec_complex")]
    pub companion_eigenvalues: Vec<Complex64>,
    /// Spectral radius $\max_i |\lambda_i|$ of the companion matrix.
    pub max_modulus: f64,
    /// `true` if the VAR($p$) system is strictly covariance-stationary (`max_modulus < 1.0`).
    pub is_stable: bool,
    /// Multivariate Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Lütkepohl AIC.
    pub aic: f64,
    /// Lütkepohl BIC.
    pub bic: f64,
    /// Lütkepohl HQIC.
    pub hqic: f64,
    /// Final Prediction Error.
    pub fpe: f64,
    /// Initial `p` rows of training data retained for deterministic residual bootstrap.
    #[serde(with = "serde_mat")]
    y_init: Mat<f64>,
    /// Final `p` rows of training data retained for multi-step forecasting.
    #[serde(with = "serde_mat")]
    y_tail: Mat<f64>,
    /// Total original sample length $T$.
    n_total: usize,
}

/// Vector Autoregression (`VAR(p)`) estimator solved via rank-revealing QR least squares.
#[derive(Debug, Clone, Copy, Default)]
pub struct VarModel;

impl VarModel {
    /// Fit a `VAR(lags)` model on multivariate series `y_mat` (`T x K`) with trend `trend`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `lags == 0`, `y_mat` has non-finite values, or
    /// $T - p \le d + K p$.
    pub fn fit(y_mat: MatRef<'_, f64>, lags: usize, trend: VarTrend) -> SoResult<VarFit> {
        if lags == 0 {
            return Err(SoError::InvalidInput(
                "VarModel::fit requires lags >= 1".to_owned(),
            ));
        }
        Self::fit_with_start(y_mat, lags, trend, lags)
    }

    fn fit_with_start(
        y_mat: MatRef<'_, f64>,
        lags: usize,
        trend: VarTrend,
        start_row: usize,
    ) -> SoResult<VarFit> {
        validate_finite_mat("VarModel::fit y_mat", y_mat)?;
        let t_total = y_mat.nrows();
        let k = y_mat.ncols();
        if k == 0 {
            return Err(SoError::InvalidInput(
                "VarModel::fit requires at least 1 variable column".to_owned(),
            ));
        }
        let n_det = trend.n_cols();
        let m_z = n_det + k * lags;
        if t_total <= start_row + m_z {
            return Err(SoError::InsufficientObservations {
                context: "VarModel::fit".to_owned(),
                required: start_row + m_z + 1,
                actual: t_total,
            });
        }
        let n_obs = t_total - start_row;
        let df_resid = n_obs - m_z;

        let y_eff = Mat::from_fn(n_obs, k, |r, c| y_mat[(start_row + r, c)]);
        let z = Mat::from_fn(n_obs, m_z, |r, col| {
            let t_idx = start_row + r;
            if col < n_det {
                if col == 0 { 1.0 } else { (t_idx + 1) as f64 }
            } else {
                let rem = col - n_det;
                let lag = rem / k + 1;
                let var_j = rem % k;
                y_mat[(t_idx - lag, var_j)]
            }
        });

        let (coef_matrix, ztz_inv) = if m_z > 0 {
            equilibrated_ls_full_rank(z.as_ref(), y_eff.as_ref(), "VarModel::fit")?
        } else {
            (Mat::<f64>::zeros(0, k), Mat::<f64>::zeros(0, 0))
        };

        let fitted = if m_z > 0 {
            mat_mul(z.as_ref(), coef_matrix.as_ref())?
        } else {
            Mat::<f64>::zeros(n_obs, k)
        };
        let residuals = mat_sub(y_eff.as_ref(), fitted.as_ref());

        let ete = mat_mul(residuals.as_ref().transpose(), residuals.as_ref())?;
        let nf = n_obs as f64;
        let df_f = df_resid as f64;
        let mut sigma_mle = Mat::from_fn(k, k, |i, j| ete[(i, j)] / nf);
        let mut sigma = Mat::from_fn(k, k, |i, j| ete[(i, j)] / df_f);
        symmetrize(&mut sigma_mle);
        symmetrize(&mut sigma);

        let intercept = if n_det >= 1 {
            Some((0..k).map(|i| coef_matrix[(0, i)]).collect())
        } else {
            None
        };
        let trend_coefs = if n_det >= 2 {
            Some((0..k).map(|i| coef_matrix[(1, i)]).collect())
        } else {
            None
        };

        let mut coefs_ar = Vec::with_capacity(lags);
        for lag in 0..lags {
            let a_l = Mat::from_fn(k, k, |i, j| coef_matrix[(n_det + lag * k + j, i)]);
            coefs_ar.push(a_l);
        }

        // Companion matrix eigenvalues & stability check.
        let (companion_eigenvalues, max_modulus, is_stable) = if lags > 0 {
            let kp = k * lags;
            let mut comp = Mat::<f64>::zeros(kp, kp);
            for (lag, a_l) in coefs_ar.iter().enumerate() {
                for i in 0..k {
                    for j in 0..k {
                        comp[(i, lag * k + j)] = a_l[(i, j)];
                    }
                }
            }
            for row in k..kp {
                comp[(row, row - k)] = 1.0;
            }
            let eigs = real_matrix_eigenvalues(comp.as_ref())?;
            let max_mod = eigs.iter().fold(0.0_f64, |acc, z| acc.max(z.norm()));
            (eigs, max_mod, max_mod < 1.0)
        } else {
            (Vec::new(), 0.0, true)
        };

        let chol_mle = EquilibratedCholesky::factor_strict(sigma_mle.as_ref(), "VarModel::fit")?;
        let log_det_mle = chol_mle.log_det();
        let kf = k as f64;
        let log_likelihood = -nf * kf * HALF_LN_2PI - 0.5 * nf * log_det_mle - 0.5 * nf * kf;

        let p_k2 = (lags * k * k) as f64;
        let aic = log_det_mle + 2.0 * p_k2 / nf;
        let bic = log_det_mle + nf.ln() * p_k2 / nf;
        let hqic = log_det_mle + 2.0 * nf.ln().max(1.0001).ln() * p_k2 / nf;
        let fpe_ratio = (nf + (m_z as f64)) / (nf - (m_z as f64));
        let fpe = fpe_ratio.powi(k as i32) * log_det_mle.exp();

        let y_init = Mat::from_fn(lags, k, |r, c| y_mat[(r, c)]);
        let y_tail = Mat::from_fn(lags, k, |r, c| y_mat[(t_total - lags + r, c)]);

        Ok(VarFit {
            n_vars: k,
            lags,
            trend,
            n_obs,
            df_resid,
            intercept,
            trend_coefs,
            coefs_ar,
            coef_matrix,
            ztz_inv,
            sigma,
            sigma_mle,
            residuals,
            companion_eigenvalues,
            max_modulus,
            is_stable,
            log_likelihood,
            aic,
            bic,
            hqic,
            fpe,
            y_init,
            y_tail,
            n_total: t_total,
        })
    }
}

/// Select optimal VAR lag order across `0..=max_lags` on a common effective sample $T - p_{\max}$
/// using AIC, BIC, HQIC, and FPE (Lütkepohl 2005 §4.3).
///
/// # Errors
///
/// Returns [`SoError`] if `y_mat` is invalid or too short for `max_lags`.
pub fn select_var_order(
    y_mat: MatRef<'_, f64>,
    max_lags: usize,
    trend: VarTrend,
) -> SoResult<VarOrderSelection> {
    validate_finite_mat("select_var_order y_mat", y_mat)?;
    let t_total = y_mat.nrows();
    let k = y_mat.ncols();
    if k == 0 {
        return Err(SoError::InvalidInput(
            "select_var_order requires at least 1 variable column".to_owned(),
        ));
    }
    let m_max = trend.n_cols() + k * max_lags;
    if t_total <= max_lags + m_max {
        return Err(SoError::InsufficientObservations {
            context: "select_var_order".to_owned(),
            required: max_lags + m_max + 1,
            actual: t_total,
        });
    }

    let mut scores = Vec::with_capacity(max_lags + 1);
    let mut best_aic = (0usize, f64::INFINITY);
    let mut best_bic = (0usize, f64::INFINITY);
    let mut best_hqic = (0usize, f64::INFINITY);
    let mut best_fpe = (0usize, f64::INFINITY);

    for p in 0..=max_lags {
        let fit = VarModel::fit_with_start(y_mat, p, trend, max_lags)?;
        if fit.aic < best_aic.1 {
            best_aic = (p, fit.aic);
        }
        if fit.bic < best_bic.1 {
            best_bic = (p, fit.bic);
        }
        if fit.hqic < best_hqic.1 {
            best_hqic = (p, fit.hqic);
        }
        if fit.fpe < best_fpe.1 {
            best_fpe = (p, fit.fpe);
        }
        scores.push(VarLagScore {
            lag: p,
            aic: fit.aic,
            bic: fit.bic,
            hqic: fit.hqic,
            fpe: fit.fpe,
        });
    }

    Ok(VarOrderSelection {
        scores,
        best_aic: best_aic.0,
        best_bic: best_bic.0,
        best_hqic: best_hqic.0,
        best_fpe: best_fpe.0,
        n_obs: t_total - max_lags,
    })
}

impl VarFit {
    /// Compute the MA($\infty$) coefficient sequence $\Phi_0 = I_K, \Phi_1, \dots, \Phi_{\text{steps}}$.
    fn ma_coefs(&self, steps: usize) -> SoResult<Vec<Mat<f64>>> {
        let k = self.n_vars;
        // GEMM checks the inner dimension. The recurrence also requires a
        // square output for addition, even for deserialized fits.
        let required = steps.min(self.lags);
        if self.coefs_ar.len() < required {
            return Err(SoError::DimensionMismatch {
                context: "VAR impulse response lag matrices".to_owned(),
                expected: required,
                actual: self.coefs_ar.len(),
            });
        }
        for coef in &self.coefs_ar[..required] {
            if coef.ncols() != k {
                return Err(SoError::DimensionMismatch {
                    context: "VAR lag coefficient columns".to_owned(),
                    expected: k,
                    actual: coef.ncols(),
                });
            }
        }
        let mut phi = Vec::with_capacity(steps + 1);
        phi.push(Mat::<f64>::identity(k, k));
        for h in 1..=steps {
            let mut acc = Mat::<f64>::zeros(k, k);
            let lim = h.min(self.lags);
            for j in 1..=lim {
                let prod = mat_mul(phi[h - j].as_ref(), self.coefs_ar[j - 1].as_ref())?;
                acc = mat_add(acc.as_ref(), prod.as_ref());
            }
            phi.push(acc);
        }
        Ok(phi)
    }

    /// Test Granger non-causality ($H_0$: lags of `causing` variables have zero joint effect
    /// in the `caused` equations) via exact Kronecker Wald $\chi^2$ and finite-sample $F$-tests.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `caused` or `causing` is empty, out of bounds, or has zero lags.
    pub fn granger_causality_test(
        &self,
        caused: &[usize],
        causing: &[usize],
    ) -> SoResult<GrangerResult> {
        if caused.is_empty() || causing.is_empty() {
            return Err(SoError::InvalidInput(
                "granger_causality_test requires non-empty `caused` and `causing` slices"
                    .to_owned(),
            ));
        }
        if self.lags == 0 {
            return Err(SoError::InvalidInput(
                "granger_causality_test requires lags >= 1".to_owned(),
            ));
        }
        for &idx in caused.iter().chain(causing.iter()) {
            if idx >= self.n_vars {
                return Err(SoError::InvalidInput(format!(
                    "variable index {idx} out of bounds for K={}",
                    self.n_vars
                )));
            }
        }

        let n_det = self.trend.n_cols();
        let mut entries: Vec<(usize, usize)> = Vec::new();
        for &eq_i in caused {
            for lag in 0..self.lags {
                for &var_j in causing {
                    let row_z = n_det + lag * self.n_vars + var_j;
                    entries.push((eq_i, row_z));
                }
            }
        }

        let q = entries.len();
        let theta: Vec<f64> = entries
            .iter()
            .map(|&(eq_i, row_z)| self.coef_matrix[(row_z, eq_i)])
            .collect();
        let v_restr = Mat::from_fn(q, q, |a, b| {
            let (i1, c1) = entries[a];
            let (i2, c2) = entries[b];
            self.sigma[(i1, i2)] * self.ztz_inv[(c1, c2)]
        });

        let v_inv = invert_symmetric_safe(v_restr.as_ref())?;
        let v_inv_theta = mat_vec_mul(v_inv.as_ref(), &theta)?;
        let wald: f64 = theta
            .iter()
            .zip(v_inv_theta.iter())
            .map(|(&a, &b)| a * b)
            .sum::<f64>()
            .max(0.0);

        let chi2 = ChiSquared::new(q as f64)?;
        let wald_p = chi2.sf(wald);
        let f_stat = wald / (q as f64);
        let df_denom = self.n_vars * self.df_resid;
        let f_dist = FisherF::new(q as f64, df_denom as f64)?;
        let f_p = f_dist.sf(f_stat);

        Ok(GrangerResult {
            wald_statistic: wald,
            wald_p_value: wald_p,
            f_statistic: f_stat,
            f_p_value: f_p,
            df_num: q,
            df_denom,
        })
    }

    /// Compute reduced-form (non-orthogonalized) impulse responses $\Phi_0, \dots, \Phi_{\text{steps}}$
    /// with optional Rayon-parallel deterministic residual-bootstrap confidence intervals.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if bootstrap configuration is invalid.
    pub fn irf(&self, steps: usize, bootstrap: Option<IrfBootstrapConfig>) -> SoResult<IrfResult> {
        self.compute_irf_inner(steps, false, bootstrap)
    }

    /// Compute Cholesky-orthogonalized impulse responses $\Theta_h = \Phi_h P$ ($P P^\top = \hat{\Sigma}$)
    /// with optional Rayon-parallel deterministic residual-bootstrap confidence intervals.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if $\hat{\Sigma}$ is not positive definite or bootstrap config is invalid.
    pub fn oirf(&self, steps: usize, bootstrap: Option<IrfBootstrapConfig>) -> SoResult<IrfResult> {
        self.compute_irf_inner(steps, true, bootstrap)
    }

    fn compute_irf_inner(
        &self,
        steps: usize,
        orthogonalized: bool,
        bootstrap: Option<IrfBootstrapConfig>,
    ) -> SoResult<IrfResult> {
        let k = self.n_vars;
        let phi = self.ma_coefs(steps)?;
        let responses = if orthogonalized {
            let chol = EquilibratedCholesky::factor_strict(self.sigma.as_ref(), "VarFit::oirf")?;
            let p_mat = chol.lower_factor();
            phi.iter()
                .map(|ph| mat_mul(ph.as_ref(), p_mat.as_ref()))
                .collect::<SoResult<_>>()?
        } else {
            phi
        };

        let Some(cfg) = bootstrap else {
            return Ok(IrfResult {
                responses,
                lower: None,
                upper: None,
                orthogonalized,
                n_vars: k,
            });
        };

        if cfg.n_boot < 2 {
            return Err(SoError::InvalidInput(
                "IrfBootstrapConfig::n_boot must be >= 2".to_owned(),
            ));
        }
        if !cfg.alpha.is_finite() || cfg.alpha <= 0.0 || cfg.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "IrfBootstrapConfig::alpha must lie in (0, 1), got {}",
                cfg.alpha
            )));
        }

        // Center residuals once for deterministic wild/residual resampling.
        let n_eff = self.residuals.nrows();
        let mut e_mean = vec![0.0_f64; k];
        for (j, slot) in e_mean.iter_mut().enumerate() {
            let mut s = 0.0;
            for t in 0..n_eff {
                s += self.residuals[(t, j)];
            }
            *slot = s / (n_eff as f64);
        }
        let e_centered = Mat::from_fn(n_eff, k, |t, j| self.residuals[(t, j)] - e_mean[j]);

        let streams = SoRng::seed(cfg.seed).split_streams(cfg.n_boot);
        let k2 = k * k;
        let p = self.lags;

        let draws: Vec<Vec<Vec<f64>>> = streams
            .into_par_iter()
            .filter_map(|mut rng| {
                let idxs = rng.sample_indices_with_replacement(n_eff, n_eff).ok()?;
                let mut y_sim = Mat::<f64>::zeros(self.n_total, k);
                for r in 0..p {
                    for j in 0..k {
                        y_sim[(r, j)] = self.y_init[(r, j)];
                    }
                }
                for (step_i, &draw_t) in idxs.iter().enumerate() {
                    let t_idx = p + step_i;
                    for i in 0..k {
                        let mut val = e_centered[(draw_t, i)];
                        if let Some(ref c) = self.intercept {
                            val += c[i];
                        }
                        if let Some(ref tr) = self.trend_coefs {
                            val += tr[i] * ((t_idx + 1) as f64);
                        }
                        for (lag, a_l) in self.coefs_ar.iter().enumerate() {
                            for j in 0..k {
                                val += a_l[(i, j)] * y_sim[(t_idx - lag - 1, j)];
                            }
                        }
                        y_sim[(t_idx, i)] = val;
                    }
                }
                let refit = VarModel::fit(y_sim.as_ref(), p, self.trend).ok()?;
                let boot_irf = refit.compute_irf_inner(steps, orthogonalized, None).ok()?;
                let flat: Vec<Vec<f64>> = boot_irf
                    .responses
                    .iter()
                    .map(|m| {
                        let mut v = Vec::with_capacity(k2);
                        for i in 0..k {
                            for j in 0..k {
                                v.push(m[(i, j)]);
                            }
                        }
                        v
                    })
                    .collect();
                Some(flat)
            })
            .collect();

        if draws.is_empty() {
            return Err(SoError::NumericalInstability(
                "all VAR bootstrap replications failed to refit".to_owned(),
            ));
        }

        let lo_q = 0.5 * cfg.alpha;
        let hi_q = 1.0 - lo_q;
        let mut lower = Vec::with_capacity(steps + 1);
        let mut upper = Vec::with_capacity(steps + 1);
        for h in 0..=steps {
            let mut lo_h = Vec::with_capacity(k2);
            let mut hi_h = Vec::with_capacity(k2);
            for cell in 0..k2 {
                let mut vals: Vec<f64> = draws.iter().map(|d| d[h][cell]).collect();
                vals.sort_by(f64::total_cmp);
                lo_h.push(empirical_quantile_sorted(&vals, lo_q));
                hi_h.push(empirical_quantile_sorted(&vals, hi_q));
            }
            lower.push(lo_h);
            upper.push(hi_h);
        }

        Ok(IrfResult {
            responses,
            lower: Some(lower),
            upper: Some(upper),
            orthogonalized,
            n_vars: k,
        })
    }

    /// Compute the Cholesky Forecast Error Variance Decomposition (FEVD) for horizons `1..=steps`.
    ///
    /// Element `(i, j)` of matrix `fevd[h - 1]` is the fraction of variable `i`'s $h$-step
    /// forecast error variance explained by orthogonalized shock `j` (rows sum to `1.0`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `steps == 0` or $\hat{\Sigma}$ is not positive definite.
    pub fn fevd(&self, steps: usize) -> SoResult<Vec<Mat<f64>>> {
        if steps == 0 {
            return Err(SoError::InvalidInput(
                "VarFit::fevd requires steps >= 1".to_owned(),
            ));
        }
        let oirf = self.oirf(steps - 1, None)?;
        fevd_from_structural_irfs(&oirf.responses, self.n_vars)
    }

    /// Generate exact multi-step point forecasts and forecast error covariances $\operatorname{MSE}(h)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `steps == 0`.
    pub fn forecast(&self, steps: usize) -> SoResult<VarForecast> {
        if steps == 0 {
            return Err(SoError::InvalidInput(
                "VarFit::forecast requires steps >= 1".to_owned(),
            ));
        }
        let k = self.n_vars;
        let p = self.lags;
        let mut hist = Vec::with_capacity(p + steps);
        for r in 0..p {
            hist.push((0..k).map(|j| self.y_tail[(r, j)]).collect::<Vec<f64>>());
        }

        let mut mean = Mat::<f64>::zeros(steps, k);
        for h in 0..steps {
            let t_idx = self.n_total + h;
            let mut next_y = vec![0.0_f64; k];
            for (i, slot) in next_y.iter_mut().enumerate() {
                let mut val = 0.0;
                if let Some(ref c) = self.intercept {
                    val += c[i];
                }
                if let Some(ref tr) = self.trend_coefs {
                    val += tr[i] * ((t_idx + 1) as f64);
                }
                for (lag, a_l) in self.coefs_ar.iter().enumerate() {
                    let prev = &hist[hist.len() - 1 - lag];
                    for (j, &pj) in prev.iter().enumerate() {
                        val += a_l[(i, j)] * pj;
                    }
                }
                *slot = val;
                mean[(h, i)] = val;
            }
            hist.push(next_y);
        }

        let phi = self.ma_coefs(steps - 1)?;
        let mut covs = Vec::with_capacity(steps);
        let mut cum = Mat::<f64>::zeros(k, k);
        for ph in &phi {
            let term = quad_aba_t(ph.as_ref(), self.sigma.as_ref())?;
            cum = mat_add(cum.as_ref(), term.as_ref());
            symmetrize(&mut cum);
            covs.push(cum.clone());
        }

        Ok(VarForecast { mean, covs })
    }
}

fn empirical_quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn fevd_from_structural_irfs(theta: &[Mat<f64>], k: usize) -> SoResult<Vec<Mat<f64>>> {
    let steps = theta.len();
    let mut cum_sq = Mat::<f64>::zeros(k, k);
    // Each response has its own running scale across shocks and horizons.
    // When it increases, carry the earlier contributions into the new units.
    let mut scales = vec![0.0_f64; k];
    let mut out = Vec::with_capacity(steps);
    for th in theta {
        let mut share = Mat::<f64>::zeros(k, k);
        for i in 0..k {
            let old = scales[i];
            let scale = (0..k).fold(old, |s, j| s.max(th[(i, j)].abs()));
            if scale == 0.0 {
                continue;
            }
            let ratio = old / scale;
            scales[i] = scale;
            let mut row_sum = 0.0_f64;
            for j in 0..k {
                let v = th[(i, j)] / scale;
                let total = (cum_sq[(i, j)] * ratio) * ratio + v * v;
                cum_sq[(i, j)] = total;
                row_sum += total;
            }
            let inv = 1.0 / row_sum;
            for j in 0..k {
                share[(i, j)] = cum_sq[(i, j)] * inv;
            }
        }
        out.push(share);
    }
    Ok(out)
}

// ============================================================================
// Structural VAR (Cholesky Short-Run, A/B Constraints & Blanchard–Quah Long-Run)
// ============================================================================

/// Structural identification scheme for [`SvarModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SvarIdent {
    /// Recursive short-run Cholesky identification ($A = I_K, B = \operatorname{chol}(\hat{\Sigma})$).
    Cholesky,
    /// General $A u_t = B \varepsilon_t$ identification where `Some(val)` fixes entry `(i, j)`
    /// and `None` denotes a free parameter estimated by concentrated Gaussian MLE.
    ABModel {
        /// $K \times K$ constraint mask for $A$.
        a_mask: Vec<Vec<Option<f64>>>,
        /// $K \times K$ constraint mask for $B$.
        b_mask: Vec<Vec<Option<f64>>>,
    },
    /// Blanchard–Quah (1989) long-run identification imposing lower-triangular cumulative
    /// long-run impact matrix $\Psi(1) B_0 = C$ ($C C^\top = \Psi(1) \hat{\Sigma} \Psi(1)^\top$).
    BlanchardQuah,
}

/// Fitted Structural VAR returned by [`SvarModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SvarFit {
    /// Underlying reduced-form VAR($p$) fit.
    pub var_fit: VarFit,
    /// Structural matrix $A \in \mathbb{R}^{K \times K}$ in $A u_t = B \varepsilon_t$.
    #[serde(with = "serde_mat")]
    pub a_mat: Mat<f64>,
    /// Structural matrix $B \in \mathbb{R}^{K \times K}$ in $A u_t = B \varepsilon_t$.
    #[serde(with = "serde_mat")]
    pub b_mat: Mat<f64>,
    /// Contemporaneous structural impact matrix $B_0 = A^{-1} B$.
    #[serde(with = "serde_mat")]
    pub impact_mat: Mat<f64>,
    /// Cumulative long-run structural impact matrix $\Psi(1) A^{-1} B$ (when $I - \sum A_j$ is invertible).
    pub long_run_mat: Option<Vec<Vec<f64>>>,
    /// Concentrated structural Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Identification scheme used.
    pub ident: SvarIdent,
}

/// Structural VAR estimator supporting Cholesky, general $A$/$B$ constraints, and
/// Blanchard–Quah (1989) long-run identification.
#[derive(Debug, Clone, Copy, Default)]
pub struct SvarModel;

impl SvarModel {
    /// Fit a Structural VAR($p$) model on `y_mat` (`T x K`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid mask dimensions, non-invertible $I - \sum A_j$
    /// in Blanchard–Quah, or failed structural MLE.
    pub fn fit(
        y_mat: MatRef<'_, f64>,
        lags: usize,
        trend: VarTrend,
        ident: SvarIdent,
    ) -> SoResult<SvarFit> {
        let var_fit = VarModel::fit(y_mat, lags, trend)?;
        let k = var_fit.n_vars;

        // Compute long-run multiplier Psi(1) = (I - sum A_j)^{-1} if invertible.
        let mut i_minus_sum = Mat::<f64>::identity(k, k);
        for a_l in &var_fit.coefs_ar {
            i_minus_sum = mat_sub(i_minus_sum.as_ref(), a_l.as_ref());
        }
        let psi1_opt = EquilibratedLu::factor(i_minus_sum.as_ref())
            .ok()
            .map(|lu| lu.inverse())
            .transpose()?;

        let (a_mat, b_mat, impact_mat) = match &ident {
            SvarIdent::Cholesky => {
                let chol =
                    EquilibratedCholesky::factor_strict(var_fit.sigma.as_ref(), "SvarModel::fit")?;
                let b = chol.lower_factor();
                let a = Mat::<f64>::identity(k, k);
                (a, b.clone(), b)
            }
            SvarIdent::BlanchardQuah => {
                let psi1 = psi1_opt.as_ref().ok_or_else(|| {
                    SoError::SingularMatrix(
                        "Blanchard-Quah requires invertible (I - sum A_j)".to_owned(),
                    )
                })?;
                let omega_lr = quad_aba_t(psi1.as_ref(), var_fit.sigma.as_ref())?;
                let chol_lr = EquilibratedCholesky::factor_strict(
                    omega_lr.as_ref(),
                    "SvarModel::BlanchardQuah",
                )?;
                let c_lr = chol_lr.lower_factor();
                // B_0 = (I - sum A_j) C so Psi(1) B_0 = C (lower triangular!)
                let b0 = mat_mul(i_minus_sum.as_ref(), c_lr.as_ref())?;
                (Mat::<f64>::identity(k, k), b0.clone(), b0)
            }
            SvarIdent::ABModel { a_mask, b_mask } => {
                if a_mask.len() != k
                    || b_mask.len() != k
                    || a_mask.iter().any(|r| r.len() != k)
                    || b_mask.iter().any(|r| r.len() != k)
                {
                    return Err(SoError::DimensionMismatch {
                        context: "SvarIdent::ABModel mask shape".to_owned(),
                        expected: k * k,
                        actual: a_mask.len() * b_mask.len(),
                    });
                }
                let mut free_a = Vec::new();
                let mut free_b = Vec::new();
                for (i, row) in a_mask.iter().enumerate() {
                    for (j, cell) in row.iter().enumerate() {
                        if cell.is_none() {
                            free_a.push((i, j));
                        }
                    }
                }
                for (i, row) in b_mask.iter().enumerate() {
                    for (j, cell) in row.iter().enumerate() {
                        if cell.is_none() {
                            free_b.push((i, j));
                        }
                    }
                }

                let build_ab = |theta: &[f64]| -> (Mat<f64>, Mat<f64>) {
                    let mut a = Mat::<f64>::zeros(k, k);
                    let mut b = Mat::<f64>::zeros(k, k);
                    for i in 0..k {
                        for j in 0..k {
                            if let Some(v) = a_mask[i][j] {
                                a[(i, j)] = v;
                            }
                            if let Some(v) = b_mask[i][j] {
                                b[(i, j)] = v;
                            }
                        }
                    }
                    for (idx, &(i, j)) in free_a.iter().enumerate() {
                        a[(i, j)] = theta[idx];
                    }
                    let offset = free_a.len();
                    for (idx, &(i, j)) in free_b.iter().enumerate() {
                        b[(i, j)] = theta[offset + idx];
                    }
                    (a, b)
                };

                let n_free = free_a.len() + free_b.len();
                let (a, b) = if n_free == 0 {
                    build_ab(&[])
                } else {
                    let chol = EquilibratedCholesky::factor_strict(
                        var_fit.sigma_mle.as_ref(),
                        "SvarModel::ABModel",
                    )?;
                    let low = chol.lower_factor();
                    let mut x0 = Vec::with_capacity(n_free);
                    for &(i, j) in &free_a {
                        x0.push(if i == j { 1.0 } else { 0.0 });
                    }
                    for &(i, j) in &free_b {
                        x0.push(if i == j { low[(i, i)] } else { 0.0 });
                    }

                    struct SvarObj<'a> {
                        k: usize,
                        n_obs: f64,
                        sigma: MatRef<'a, f64>,
                        a_mask: &'a [Vec<Option<f64>>],
                        b_mask: &'a [Vec<Option<f64>>],
                        free_a: &'a [(usize, usize)],
                        free_b: &'a [(usize, usize)],
                    }
                    impl ScalarObjective for SvarObj<'_> {
                        fn value(&self, x: &[f64]) -> SoResult<f64> {
                            let mut a = Mat::<f64>::zeros(self.k, self.k);
                            let mut b = Mat::<f64>::zeros(self.k, self.k);
                            for i in 0..self.k {
                                for j in 0..self.k {
                                    if let Some(v) = self.a_mask[i][j] {
                                        a[(i, j)] = v;
                                    }
                                    if let Some(v) = self.b_mask[i][j] {
                                        b[(i, j)] = v;
                                    }
                                }
                            }
                            for (idx, &(i, j)) in self.free_a.iter().enumerate() {
                                a[(i, j)] = x[idx];
                            }
                            let off = self.free_a.len();
                            for (idx, &(i, j)) in self.free_b.iter().enumerate() {
                                b[(i, j)] = x[off + idx];
                            }
                            let Ok(lu_a) = EquilibratedLu::factor(a.as_ref()) else {
                                return Ok(1e30);
                            };
                            let Ok(lu_b) = EquilibratedLu::factor(b.as_ref()) else {
                                return Ok(1e30);
                            };
                            let log_abs_a = lu_a.log_abs_det();
                            let log_abs_b = lu_b.log_abs_det();
                            let b_inv_a = match lu_b.solve_mat(a.as_ref()) {
                                Ok(m) => m,
                                Err(_) => return Ok(1e30),
                            };
                            let prec = mat_mul(b_inv_a.as_ref().transpose(), b_inv_a.as_ref())?;
                            let prod = mat_mul(prec.as_ref(), self.sigma)?;
                            let mut tr = 0.0_f64;
                            for i in 0..self.k {
                                tr += prod[(i, i)];
                            }
                            // Negative concentrated log-likelihood (up to constant).
                            let nll = self.n_obs * (log_abs_b - log_abs_a + 0.5 * tr);
                            if nll.is_finite() { Ok(nll) } else { Ok(1e30) }
                        }
                    }

                    let obj = SvarObj {
                        k,
                        n_obs: var_fit.n_obs as f64,
                        sigma: var_fit.sigma_mle.as_ref(),
                        a_mask,
                        b_mask,
                        free_a: &free_a,
                        free_b: &free_b,
                    };
                    let fd = FiniteDiffObjective::new(&obj);
                    let cfg = LbfgsConfig {
                        optim: OptimConfig {
                            max_iter: 300,
                            grad_tol: 1e-7,
                            f_tol: 1e-12,
                            x_tol: 1e-12,
                        },
                        ..LbfgsConfig::default()
                    };
                    let opt = minimize_lbfgs(&fd, &x0, &cfg)?;
                    build_ab(&opt.x)
                };

                let lu_a = EquilibratedLu::factor(a.as_ref())?;
                let b0 = lu_a.solve_mat(b.as_ref())?;
                (a, b, b0)
            }
        };

        let lu_a = EquilibratedLu::factor(a_mat.as_ref())?;
        let lu_b = EquilibratedLu::factor(b_mat.as_ref())?;
        let log_a = lu_a.log_abs_det();
        let log_b = lu_b.log_abs_det();
        let b_inv_a = lu_b.solve_mat(a_mat.as_ref())?;
        let prec = mat_mul(b_inv_a.as_ref().transpose(), b_inv_a.as_ref())?;
        let prod = mat_mul(prec.as_ref(), var_fit.sigma_mle.as_ref())?;
        let mut tr = 0.0_f64;
        for i in 0..k {
            tr += prod[(i, i)];
        }
        let nf = var_fit.n_obs as f64;
        let log_likelihood = -nf * (k as f64) * HALF_LN_2PI + nf * (log_a - log_b - 0.5 * tr);

        let long_run_mat = psi1_opt
            .map(|psi1| -> SoResult<_> {
                let lr = mat_mul(psi1.as_ref(), impact_mat.as_ref())?;
                Ok((0..k)
                    .map(|i| (0..k).map(|j| lr[(i, j)]).collect())
                    .collect())
            })
            .transpose()?;

        Ok(SvarFit {
            var_fit,
            a_mat,
            b_mat,
            impact_mat,
            long_run_mat,
            log_likelihood,
            ident,
        })
    }
}

impl SvarFit {
    /// Compute structural impulse responses $\Theta_h^{\text{SVAR}} = \Phi_h A^{-1} B$ for $h = 0, \dots, \text{steps}$.
    ///
    /// # Errors
    /// Returns an error for incompatible or non-finite response products.
    pub fn irf(&self, steps: usize) -> SoResult<Vec<Mat<f64>>> {
        if self.impact_mat.ncols() != self.var_fit.n_vars {
            return Err(SoError::DimensionMismatch {
                context: "SVAR structural impact columns".to_owned(),
                expected: self.var_fit.n_vars,
                actual: self.impact_mat.ncols(),
            });
        }
        self.var_fit
            .ma_coefs(steps)?
            .into_iter()
            .map(|ph| mat_mul(ph.as_ref(), self.impact_mat.as_ref()))
            .collect()
    }

    /// Compute structural Forecast Error Variance Decomposition for horizons `1..=steps`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `steps == 0`.
    pub fn fevd(&self, steps: usize) -> SoResult<Vec<Mat<f64>>> {
        if steps == 0 {
            return Err(SoError::InvalidInput(
                "SvarFit::fevd requires steps >= 1".to_owned(),
            ));
        }
        let theta = self.irf(steps - 1)?;
        fevd_from_structural_irfs(&theta, self.var_fit.n_vars)
    }
}

// ============================================================================
// Johansen Reduced-Rank Cointegration Test & VECM
// ============================================================================

/// Deterministic term order for [`johansen_test`] and [`VecmModel::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JohansenDetOrder {
    /// No deterministic terms (`det_order = -1`, Case 1).
    NoDet,
    /// Restricted constant inside the cointegrating relation (Case 2).
    RestrictedConst,
    /// Unrestricted constant (`det_order = 0`, Case 3 — standard default).
    #[default]
    Const,
    /// Restricted linear trend inside the cointegrating relation, unrestricted constant (Case 4).
    RestrictedTrend,
    /// Unrestricted constant and linear trend (`det_order = 1`, Case 5).
    Trend,
}

/// Johansen (1991, 1995) Trace & Max-Eigenvalue cointegration test result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JohansenResult {
    /// Canonical correlation squared eigenvalues $\hat{\lambda}_1 \ge \dots \ge \hat{\lambda}_K$.
    pub eigenvalues: Vec<f64>,
    /// Eigenvectors (columns of `eigenvectors`, shape $K^* \times K$, normalized so $V^\top S_{11} V = I_K$).
    #[serde(with = "serde_mat")]
    pub eigenvectors: Mat<f64>,
    /// Trace statistics $\text{LR}_{\text{trace}}(r)$ for $r = 0, \dots, K - 1$.
    pub trace_stats: Vec<f64>,
    /// Trace critical values `[90%, 95%, 99%]` per rank $r = 0, \dots, K - 1$.
    pub trace_crit: Vec<[f64; 3]>,
    /// Maximum-eigenvalue statistics $\text{LR}_{\max}(r)$ for $r = 0, \dots, K - 1$.
    pub max_eig_stats: Vec<f64>,
    /// Max-eigenvalue critical values `[90%, 95%, 99%]` per rank $r = 0, \dots, K - 1$.
    pub max_eig_crit: Vec<[f64; 3]>,
    /// Number of variables $K$.
    pub n_vars: usize,
    /// Effective VECM sample size $T - p$.
    pub n_obs: usize,
    /// VAR lag order $p$ (so VECM has $p - 1$ lagged differences).
    pub lags: usize,
    /// Deterministic term specification.
    pub det_order: JohansenDetOrder,
}

/// Osterwald-Lenum (1992) asymptotic critical values `[90%, 95%, 99%]` for `m = K - r` in `1..=12`.
fn johansen_crit_row(m: usize, det_order: JohansenDetOrder, is_trace: bool) -> [f64; 3] {
    let idx = m.clamp(1, 12) - 1;
    // Standard Osterwald-Lenum (1992) tables matching `statsmodels.tsa.vector_ar.vecm.coint_johansen`.
    const TRACE_NODET: [[f64; 3]; 12] = [
        [2.7055, 3.8415, 6.6349],
        [10.4741, 12.3212, 16.3640],
        [21.7781, 24.2761, 29.5147],
        [37.0339, 40.1749, 46.5716],
        [56.2839, 60.0627, 67.6367],
        [79.5329, 83.9383, 92.7136],
        [106.7351, 111.7797, 121.7375],
        [137.9954, 143.6691, 154.7977],
        [173.2292, 179.5199, 191.8122],
        [212.4721, 219.4051, 232.8291],
        [255.6732, 263.2603, 277.9962],
        [302.9054, 311.1288, 326.9716],
    ];
    const TRACE_CONST: [[f64; 3]; 12] = [
        [2.7055, 3.8415, 6.6349],
        [13.4294, 15.4943, 19.9349],
        [27.0669, 29.7961, 35.4628],
        [44.4929, 47.8545, 54.6815],
        [65.8202, 69.8189, 77.8202],
        [91.1090, 95.7542, 104.9637],
        [120.3673, 125.6185, 135.9825],
        [153.6341, 159.5290, 171.0905],
        [190.8714, 197.3772, 210.0366],
        [232.1030, 239.2468, 253.2526],
        [277.3740, 285.1402, 300.2821],
        [326.5354, 334.9795, 351.2150],
    ];
    const TRACE_TREND: [[f64; 3]; 12] = [
        [2.7055, 3.8415, 6.6349],
        [16.1619, 18.3985, 23.1485],
        [32.0645, 35.0116, 41.0815],
        [51.6492, 55.2459, 62.5202],
        [75.1027, 79.3422, 87.7748],
        [102.4674, 107.3429, 116.9829],
        [133.7852, 139.2780, 150.0778],
        [169.0618, 175.1584, 187.1891],
        [208.3582, 215.1268, 228.2226],
        [251.6293, 259.0267, 273.3838],
        [298.8836, 306.8988, 322.4264],
        [350.1125, 358.7190, 375.3203],
    ];
    const MAX_NODET: [[f64; 3]; 12] = [
        [2.7055, 3.8415, 6.6349],
        [9.4748, 11.2246, 15.0923],
        [15.7175, 17.7961, 22.2519],
        [21.8370, 24.1592, 29.0609],
        [27.9160, 30.4428, 35.7359],
        [33.9271, 36.6301, 42.2333],
        [39.9085, 42.7679, 48.6606],
        [45.8930, 48.8795, 55.0335],
        [51.8528, 54.9629, 61.3449],
        [57.7954, 61.0404, 67.6415],
        [63.7248, 67.0756, 73.8856],
        [69.6513, 73.0946, 80.0937],
    ];
    const MAX_CONST: [[f64; 3]; 12] = [
        [2.7055, 3.8415, 6.6349],
        [12.2971, 14.2639, 18.5200],
        [18.8928, 21.1314, 25.8650],
        [25.1236, 27.5858, 32.7172],
        [31.2379, 33.8777, 39.3693],
        [37.2786, 40.0763, 45.8662],
        [43.2947, 46.2299, 52.3069],
        [49.2855, 52.3622, 58.6634],
        [55.2412, 58.4332, 64.9960],
        [61.2041, 64.5040, 71.2525],
        [67.1307, 70.5392, 77.4877],
        [73.0563, 76.5734, 83.7105],
    ];
    const MAX_TREND: [[f64; 3]; 12] = [
        [2.7055, 3.8415, 6.6349],
        [15.0006, 17.1481, 21.7465],
        [21.8731, 24.2522, 29.2631],
        [28.2398, 30.8151, 36.1930],
        [34.4202, 37.1646, 42.8612],
        [40.5244, 43.4183, 49.4095],
        [46.5583, 49.5875, 55.8171],
        [52.5858, 55.7302, 62.1741],
        [58.5316, 61.8051, 68.5030],
        [64.5292, 67.9040, 74.7434],
        [70.4630, 73.9355, 81.0678],
        [76.4081, 79.9878, 87.2395],
    ];

    let table = match (is_trace, det_order) {
        (true, JohansenDetOrder::NoDet) => &TRACE_NODET,
        (true, JohansenDetOrder::RestrictedConst | JohansenDetOrder::Const) => &TRACE_CONST,
        (true, JohansenDetOrder::RestrictedTrend | JohansenDetOrder::Trend) => &TRACE_TREND,
        (false, JohansenDetOrder::NoDet) => &MAX_NODET,
        (false, JohansenDetOrder::RestrictedConst | JohansenDetOrder::Const) => &MAX_CONST,
        (false, JohansenDetOrder::RestrictedTrend | JohansenDetOrder::Trend) => &MAX_TREND,
    };
    table[idx]
}

struct JohansenCore {
    eigenvalues: Vec<f64>,
    eigenvectors: Mat<f64>,
    s00: Mat<f64>,
    s01: Mat<f64>,
    dy_eff: Mat<f64>,
    y_lag1_aug: Mat<f64>,
    z_unrest: Mat<f64>,
    n_obs: usize,
}

fn johansen_core(
    y_mat: MatRef<'_, f64>,
    lags: usize,
    det_order: JohansenDetOrder,
) -> SoResult<JohansenCore> {
    validate_finite_mat("johansen_test y_mat", y_mat)?;
    if lags == 0 {
        return Err(SoError::InvalidInput(
            "Johansen / VECM requires VAR lag order lags >= 1".to_owned(),
        ));
    }
    let t_total = y_mat.nrows();
    let k = y_mat.ncols();
    if k < 2 {
        return Err(SoError::InvalidInput(format!(
            "Johansen cointegration test requires at least 2 variables, got {k}"
        )));
    }
    let k_ar_diff = lags - 1;
    let n_rest = match det_order {
        JohansenDetOrder::RestrictedConst | JohansenDetOrder::RestrictedTrend => 1,
        _ => 0,
    };
    let n_unrest = match det_order {
        JohansenDetOrder::NoDet | JohansenDetOrder::RestrictedConst => 0,
        JohansenDetOrder::Const | JohansenDetOrder::RestrictedTrend => 1,
        JohansenDetOrder::Trend => 2,
    };
    let k_star = k + n_rest;
    let m_z = k * k_ar_diff + n_unrest;

    if t_total <= lags + m_z + k_star + 2 {
        return Err(SoError::InsufficientObservations {
            context: "johansen_test".to_owned(),
            required: lags + m_z + k_star + 3,
            actual: t_total,
        });
    }

    let n_obs = t_total - lags;
    // First differences dY[t] = Y[t+1] - Y[t] for t = 0..t_total-2.
    let dy_all = Mat::from_fn(t_total - 1, k, |t, j| y_mat[(t + 1, j)] - y_mat[(t, j)]);

    // Dependent Delta Y_t for t_orig = lags..t_total-1 (row r = t_orig - lags -> dy_all row lags - 1 + r).
    let dy_eff = Mat::from_fn(n_obs, k, |r, j| dy_all[(k_ar_diff + r, j)]);
    // Lagged level Y_{t-1} (+ optional restricted deterministic term).
    let y_lag1_aug = Mat::from_fn(n_obs, k_star, |r, col| {
        let t_orig = lags + r;
        if col < k {
            y_mat[(t_orig - 1, col)]
        } else if det_order == JohansenDetOrder::RestrictedConst {
            1.0
        } else {
            t_orig as f64
        }
    });

    // Short-run lagged differences Delta Y_{t-1..t-k_ar_diff} + unrestricted deterministic terms.
    let z_unrest = Mat::from_fn(n_obs, m_z, |r, col| {
        let t_orig = lags + r;
        if col < k * k_ar_diff {
            let lag = col / k + 1;
            let var_j = col % k;
            dy_all[(k_ar_diff + r - lag, var_j)]
        } else {
            let d_col = col - k * k_ar_diff;
            if d_col == 0 { 1.0 } else { t_orig as f64 }
        }
    });

    // Residualize dy_eff and y_lag1_aug against z_unrest via equilibrated full-rank QR.
    let (r0, r1) = if m_z > 0 {
        let (b0, _) =
            equilibrated_ls_full_rank(z_unrest.as_ref(), dy_eff.as_ref(), "johansen_core")?;
        let (b1, _) =
            equilibrated_ls_full_rank(z_unrest.as_ref(), y_lag1_aug.as_ref(), "johansen_core")?;
        let fit0 = mat_mul(z_unrest.as_ref(), b0.as_ref())?;
        let fit1 = mat_mul(z_unrest.as_ref(), b1.as_ref())?;
        (
            mat_sub(dy_eff.as_ref(), fit0.as_ref()),
            mat_sub(y_lag1_aug.as_ref(), fit1.as_ref()),
        )
    } else {
        (dy_eff.clone(), y_lag1_aug.clone())
    };

    let inv_n = 1.0 / (n_obs as f64);
    let mut s00 = mat_mul(r0.as_ref().transpose(), r0.as_ref())?;
    let s01_raw = mat_mul(r0.as_ref().transpose(), r1.as_ref())?;
    let mut s11 = mat_mul(r1.as_ref().transpose(), r1.as_ref())?;
    for i in 0..k {
        for j in 0..k {
            s00[(i, j)] *= inv_n;
        }
    }
    let s01 = Mat::from_fn(k, k_star, |i, j| s01_raw[(i, j)] * inv_n);
    for i in 0..k_star {
        for j in 0..k_star {
            s11[(i, j)] *= inv_n;
        }
    }
    symmetrize(&mut s00);
    symmetrize(&mut s11);

    // Solve generalized symmetric eigenproblem |lambda S11 - S10 S00^{-1} S01| = 0.
    let chol0 = EquilibratedCholesky::factor_strict(s00.as_ref(), "johansen_core S00")?;
    let chol1 = EquilibratedCholesky::factor_strict(s11.as_ref(), "johansen_core S11")?;
    let s00_inv_s01 = chol0.solve_mat(s01.as_ref())?;
    let mut c_mat = mat_mul(s01.as_ref().transpose(), s00_inv_s01.as_ref())?;
    symmetrize(&mut c_mat);

    // Transform to standard symmetric eigenproblem: M = L1^{-1} C L1^{-T}.
    let l1_inv_c = chol1.solve_lower_mat(c_mat.as_ref())?;
    let l1_inv_c_t = l1_inv_c.as_ref().transpose().to_owned_mat();
    let mut m_sym = chol1.solve_lower_mat(l1_inv_c_t.as_ref())?;
    symmetrize(&mut m_sym);

    let eig = SymEigSolver::factor(m_sym.as_ref())?;
    let raw_vals = eig.eigenvalues(); // ascending
    let raw_vecs = eig.eigenvectors();

    // Sort descending and recover V = L1^{-T} U (first K columns correspond to K non-zero roots).
    let u_desc = Mat::from_fn(k_star, k, |r, c| raw_vecs[(r, k_star - 1 - c)]);
    let eigenvalues: Vec<f64> = (0..k)
        .map(|c| raw_vals[k_star - 1 - c].clamp(0.0, 1.0 - 1e-15))
        .collect();

    // Solve L1^T V = U_desc via equilibrated backward substitution.
    let eigenvectors = chol1.solve_upper_t_mat(u_desc.as_ref());

    Ok(JohansenCore {
        eigenvalues,
        eigenvectors,
        s00,
        s01,
        dy_eff,
        y_lag1_aug,
        z_unrest,
        n_obs,
    })
}

/// Run Johansen's (1991, 1995) reduced-rank canonical correlation cointegration test
/// returning Trace and Maximum-Eigenvalue statistics with Osterwald-Lenum (1992) critical values.
///
/// `lags` is the underlying VAR level order $p \ge 1$ (so VECM contains $p - 1$ lagged differences).
///
/// # Errors
///
/// Returns [`SoError`] if `y_mat` has fewer than 2 columns, `lags == 0`, or insufficient observations.
pub fn johansen_test(
    y_mat: MatRef<'_, f64>,
    lags: usize,
    det_order: JohansenDetOrder,
) -> SoResult<JohansenResult> {
    let core = johansen_core(y_mat, lags, det_order)?;
    let k = y_mat.ncols();
    let nf = core.n_obs as f64;

    let mut trace_stats = Vec::with_capacity(k);
    let mut trace_crit = Vec::with_capacity(k);
    let mut max_eig_stats = Vec::with_capacity(k);
    let mut max_eig_crit = Vec::with_capacity(k);

    for r in 0..k {
        let m = k - r;
        let trace_val: f64 = core.eigenvalues[r..]
            .iter()
            .map(|&lam| -nf * (-lam).ln_1p())
            .sum();
        let max_val = -nf * (-core.eigenvalues[r]).ln_1p();
        trace_stats.push(trace_val);
        trace_crit.push(johansen_crit_row(m, det_order, true));
        max_eig_stats.push(max_val);
        max_eig_crit.push(johansen_crit_row(m, det_order, false));
    }

    Ok(JohansenResult {
        eigenvalues: core.eigenvalues,
        eigenvectors: core.eigenvectors,
        trace_stats,
        trace_crit,
        max_eig_stats,
        max_eig_crit,
        n_vars: k,
        n_obs: core.n_obs,
        lags,
        det_order,
    })
}

/// Fitted Vector Error Correction Model (`VECM`) returned by [`VecmModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VecmFit {
    /// Adjustment (loading) matrix $\hat{\alpha} \in \mathbb{R}^{K \times r}$.
    #[serde(with = "serde_mat")]
    pub alpha: Mat<f64>,
    /// Cointegrating vectors $\hat{\beta} \in \mathbb{R}^{K^* \times r}$ (Phillips-normalized so top $r \times r = I_r$ when invertible).
    #[serde(with = "serde_mat")]
    pub beta: Mat<f64>,
    /// Long-run impact matrix $\hat{\Pi} = \hat{\alpha} \hat{\beta}_{0..K}^\top \in \mathbb{R}^{K \times K}$.
    #[serde(with = "serde_mat")]
    pub pi_mat: Mat<f64>,
    /// Short-run lagged-difference coefficient matrices $\hat{\Gamma}_1, \dots, \hat{\Gamma}_{p-1} \in \mathbb{R}^{K \times K}$.
    #[serde(with = "serde_vec_mat")]
    pub gamma: Vec<Mat<f64>>,
    /// Unrestricted deterministic coefficients ($n_{\text{unrest}} \times K$).
    #[serde(with = "serde_mat")]
    pub det_coefs: Mat<f64>,
    /// Residual covariance matrix $\hat{\Sigma}_{\text{mle}} \in \mathbb{R}^{K \times K}$.
    #[serde(with = "serde_mat")]
    pub sigma: Mat<f64>,
    /// In-sample VECM residuals ($T_{\text{eff}} \times K$).
    #[serde(with = "serde_mat")]
    pub residuals: Mat<f64>,
    /// Johansen canonical eigenvalues.
    pub eigenvalues: Vec<f64>,
    /// Cointegration rank $r \in \{1, \dots, K - 1\}$.
    pub coint_rank: usize,
    /// Underlying VAR lag order $p \ge 1$.
    pub lags: usize,
    /// Deterministic term specification.
    pub det_order: JohansenDetOrder,
    /// Exact reduced-rank Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Effective sample size $T - p$.
    pub n_obs: usize,
    /// Terminal $p$ rows of original levels for multi-step forecasting.
    #[serde(with = "serde_mat")]
    y_tail: Mat<f64>,
    /// Total original sample size $T$.
    n_total: usize,
}

/// Vector Error Correction Model (`VECM`) estimator via Johansen's exact reduced-rank MLE.
#[derive(Debug, Clone, Copy, Default)]
pub struct VecmModel;

impl VecmModel {
    /// Fit a VECM with VAR order `lags` ($p \ge 1$), cointegration rank `coint_rank`
    /// ($1 \le r < K$), and deterministic specification `det_order`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `coint_rank == 0`, `coint_rank >= K`, or Johansen estimation fails.
    pub fn fit(
        y_mat: MatRef<'_, f64>,
        lags: usize,
        coint_rank: usize,
        det_order: JohansenDetOrder,
    ) -> SoResult<VecmFit> {
        let k = y_mat.ncols();
        if coint_rank == 0 || coint_rank >= k {
            return Err(SoError::InvalidInput(format!(
                "VecmModel::fit requires coint_rank in 1..{k}, got {coint_rank}"
            )));
        }
        let core = johansen_core(y_mat, lags, det_order)?;
        let k_star = core.eigenvectors.nrows();
        let r = coint_rank;

        // Raw S11-orthonormal beta_raw (k_star x r) and alpha_raw = S01 * beta_raw (k x r).
        let beta_raw = Mat::from_fn(k_star, r, |i, j| core.eigenvectors[(i, j)]);
        let alpha_raw = mat_mul(core.s01.as_ref(), beta_raw.as_ref())?;

        // Phillips triangular normalization: beta = beta_raw * (beta_raw[0..r, 0..r])^{-1},
        // alpha = alpha_raw * (beta_raw[0..r, 0..r])^T so alpha * beta^T is strictly invariant!
        let top_r = Mat::from_fn(r, r, |i, j| beta_raw[(i, j)]);
        let (alpha, beta) = if let Ok(lu_top) = EquilibratedLu::factor(top_r.as_ref()) {
            let top_inv = lu_top.inverse()?;
            let beta_norm = mat_mul(beta_raw.as_ref(), top_inv.as_ref())?;
            let alpha_norm = mat_mul_t(alpha_raw.as_ref(), top_r.as_ref())?;
            (alpha_norm, beta_norm)
        } else {
            (alpha_raw, beta_raw)
        };

        // Long-run matrix Pi = alpha * beta[0..k, :]^T
        let beta_y = Mat::from_fn(k, r, |i, j| beta[(i, j)]);
        let pi_mat = mat_mul_t(alpha.as_ref(), beta_y.as_ref())?;

        // Estimate short-run Gamma_i and unrestricted deterministics by regressing
        // (Delta Y_t - Y_{t-1}^* beta alpha^T) on z_unrest.
        let ec_term = mat_mul_t(
            mat_mul(core.y_lag1_aug.as_ref(), beta.as_ref())?.as_ref(),
            alpha.as_ref(),
        )?;
        let lhs = mat_sub(core.dy_eff.as_ref(), ec_term.as_ref());
        let m_z = core.z_unrest.ncols();
        let k_ar_diff = lags - 1;
        let n_unrest = m_z - k * k_ar_diff;

        let (gamma, det_coefs, residuals) = if m_z > 0 {
            let (psi, _) =
                equilibrated_ls_full_rank(core.z_unrest.as_ref(), lhs.as_ref(), "VecmModel::fit")?;
            let fit_sr = mat_mul(core.z_unrest.as_ref(), psi.as_ref())?;
            let res = mat_sub(lhs.as_ref(), fit_sr.as_ref());

            let mut gammas = Vec::with_capacity(k_ar_diff);
            for lag in 0..k_ar_diff {
                let g_l = Mat::from_fn(k, k, |i, j| psi[(lag * k + j, i)]);
                gammas.push(g_l);
            }
            let det_c = Mat::from_fn(n_unrest, k, |i, j| psi[(k * k_ar_diff + i, j)]);
            (gammas, det_c, res)
        } else {
            (Vec::new(), Mat::<f64>::zeros(0, k), lhs)
        };

        let nf = core.n_obs as f64;
        let ete = mat_mul(residuals.as_ref().transpose(), residuals.as_ref())?;
        let mut sigma = Mat::from_fn(k, k, |i, j| ete[(i, j)] / nf);
        symmetrize(&mut sigma);

        // Exact reduced-rank Gaussian log-likelihood using S00 and top r eigenvalues.
        let chol0 = EquilibratedCholesky::factor_strict(core.s00.as_ref(), "VecmModel::fit S00")?;
        let sum_log_1ml: f64 = core.eigenvalues[..r].iter().map(|&l| (-l).ln_1p()).sum();
        let log_likelihood = -nf * (k as f64) * HALF_LN_2PI
            - 0.5 * nf * (chol0.log_det() + sum_log_1ml)
            - 0.5 * nf * (k as f64);

        let t_total = y_mat.nrows();
        let y_tail = Mat::from_fn(lags, k, |row, j| y_mat[(t_total - lags + row, j)]);

        Ok(VecmFit {
            alpha,
            beta,
            pi_mat,
            gamma,
            det_coefs,
            sigma,
            residuals,
            eigenvalues: core.eigenvalues,
            coint_rank: r,
            lags,
            det_order,
            log_likelihood,
            n_obs: core.n_obs,
            y_tail,
            n_total: t_total,
        })
    }
}

impl VecmFit {
    /// Generate multi-step level forecasts $\hat{Y}_{T+1|T}, \dots, \hat{Y}_{T+\text{steps}|T}$ (`steps x K`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `steps == 0`.
    pub fn forecast(&self, steps: usize) -> SoResult<Mat<f64>> {
        if steps == 0 {
            return Err(SoError::InvalidInput(
                "VecmFit::forecast requires steps >= 1".to_owned(),
            ));
        }
        let k = self.alpha.nrows();
        let r = self.coint_rank;
        let mut hist: Vec<Vec<f64>> = (0..self.lags)
            .map(|row| (0..k).map(|j| self.y_tail[(row, j)]).collect())
            .collect();

        let mut out = Mat::<f64>::zeros(steps, k);
        for h in 0..steps {
            let t_orig = self.n_total + h;
            let last = &hist[hist.len() - 1];

            // Build augmented Y_{t-1}^* vector matching beta rows.
            let mut y_aug = last.clone();
            match self.det_order {
                JohansenDetOrder::RestrictedConst => y_aug.push(1.0),
                JohansenDetOrder::RestrictedTrend => y_aug.push(t_orig as f64),
                _ => {}
            }

            // Error correction: alpha * (beta^T y_aug)
            let mut ec = vec![0.0_f64; r];
            for (c, slot) in ec.iter_mut().enumerate() {
                let mut acc = 0.0;
                for (row, &val) in y_aug.iter().enumerate() {
                    acc += self.beta[(row, c)] * val;
                }
                *slot = acc;
            }
            let mut dy = mat_vec_mul(self.alpha.as_ref(), &ec)?;

            // Short-run lagged differences Gamma_l * (Y_{t-l} - Y_{t-l-1})
            for (lag, g_l) in self.gamma.iter().enumerate() {
                let cur_idx = hist.len() - 1 - lag;
                let prev_idx = cur_idx - 1;
                let diff_l: Vec<f64> = hist[cur_idx]
                    .iter()
                    .zip(hist[prev_idx].iter())
                    .map(|(&a, &b)| a - b)
                    .collect();
                let contrib = mat_vec_mul(g_l.as_ref(), &diff_l)?;
                for (slot, &v) in dy.iter_mut().zip(contrib.iter()) {
                    *slot += v;
                }
            }

            // Unrestricted deterministic terms.
            let n_unrest = self.det_coefs.nrows();
            if n_unrest >= 1 {
                for (i, slot) in dy.iter_mut().enumerate() {
                    *slot += self.det_coefs[(0, i)];
                }
            }
            if n_unrest >= 2 {
                let tf = t_orig as f64;
                for (i, slot) in dy.iter_mut().enumerate() {
                    *slot += self.det_coefs[(1, i)] * tf;
                }
            }

            let next_y: Vec<f64> = last.iter().zip(dy.iter()).map(|(&y, &d)| y + d).collect();
            for (j, &v) in next_y.iter().enumerate() {
                out[(h, j)] = v;
            }
            hist.push(next_y);
        }

        Ok(out)
    }
}

// ============================================================================
// Jordà (2005) Local Projections with Automatic Newey–West HAC SEs
// ============================================================================

/// Result of [`LocalProjections::fit`] (Jordà 2005 horizon-by-horizon impulse responses).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalProjectionsResult {
    /// Horizons `0, 1, ..., max_horizon`.
    pub horizons: Vec<usize>,
    /// Estimated dynamic impulse response $\hat{\beta}_h$ at each horizon $h$.
    pub irf: Vec<f64>,
    /// Newey–West (Bartlett) HAC standard errors computed at lag bandwidth $h$.
    pub std_errors: Vec<f64>,
    /// Horizon-wise $t$-statistics.
    pub t_values: Vec<f64>,
    /// Two-sided p-values.
    pub p_values: Vec<f64>,
    /// Lower confidence band bounds.
    pub lower: Vec<f64>,
    /// Upper confidence band bounds.
    pub upper: Vec<f64>,
    /// Effective sample size at each horizon $h$.
    pub n_obs: Vec<usize>,
    /// Significance level `alpha` for confidence intervals.
    pub alpha: f64,
}

/// Jordà (2005) Local Projections estimator with automatic Newey–West HAC standard errors.
#[derive(Debug, Clone, Copy, Default)]
pub struct LocalProjections;

impl LocalProjections {
    /// Estimate dynamic impulse responses of `y` to `shock` for horizons `0..=max_horizon`,
    /// controlling for `lags` lags of `y` and `shock` plus optional contemporaneous `controls`
    /// (`T x k`), with Newey–West HAC standard errors at bandwidth $h$ at each horizon $h$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on mismatched lengths, non-finite inputs, invalid `alpha`,
    /// or insufficient observations at `max_horizon`.
    pub fn fit(
        y: &[f64],
        shock: &[f64],
        controls: Option<MatRef<'_, f64>>,
        max_horizon: usize,
        lags: usize,
        alpha: f64,
    ) -> SoResult<LocalProjectionsResult> {
        validate_finite_slice("LocalProjections::fit y", y)?;
        validate_finite_slice("LocalProjections::fit shock", shock)?;
        let n = y.len();
        if shock.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "LocalProjections::fit shock length".to_owned(),
                expected: n,
                actual: shock.len(),
            });
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "LocalProjections::fit requires alpha in (0, 1), got {alpha}"
            )));
        }
        let k_ctrl = if let Some(c) = controls {
            validate_finite_mat("LocalProjections::fit controls", c)?;
            if c.nrows() != n {
                return Err(SoError::DimensionMismatch {
                    context: "LocalProjections::fit controls rows".to_owned(),
                    expected: n,
                    actual: c.nrows(),
                });
            }
            c.ncols()
        } else {
            0
        };

        let p_cols = 2 + 2 * lags + k_ctrl;
        if n <= lags + max_horizon + p_cols + 1 {
            return Err(SoError::InsufficientObservations {
                context: "LocalProjections::fit".to_owned(),
                required: lags + max_horizon + p_cols + 2,
                actual: n,
            });
        }

        let z_crit = norm_ppf(1.0 - 0.5 * alpha);
        let mut horizons = Vec::with_capacity(max_horizon + 1);
        let mut irf = Vec::with_capacity(max_horizon + 1);
        let mut std_errors = Vec::with_capacity(max_horizon + 1);
        let mut t_values = Vec::with_capacity(max_horizon + 1);
        let mut p_values = Vec::with_capacity(max_horizon + 1);
        let mut lower = Vec::with_capacity(max_horizon + 1);
        let mut upper = Vec::with_capacity(max_horizon + 1);
        let mut n_obs = Vec::with_capacity(max_horizon + 1);

        for h in 0..=max_horizon {
            let n_h = n - lags - h;
            let y_h: Vec<f64> = (0..n_h).map(|r| y[lags + r + h]).collect();
            let x_h = Mat::from_fn(n_h, p_cols, |r, col| {
                let t = lags + r;
                if col == 0 {
                    1.0
                } else if col == 1 {
                    shock[t]
                } else if col < 2 + lags {
                    y[t - (col - 1)]
                } else if col < 2 + 2 * lags {
                    shock[t - (col - 1 - lags)]
                } else {
                    let c_idx = col - 2 - 2 * lags;
                    controls.map_or(0.0, |c| c[(t, c_idx)])
                }
            });

            let ols = OlsModel::fit(x_h.as_ref(), &y_h, None)?;
            let req = VcovRequest::new(
                VcovKind::HAC {
                    kernel: HacKernel::Bartlett,
                    lags: Some(h),
                },
                ols.df_resid,
            );
            let hac = ols.with_vcov(x_h.as_ref(), &req)?;

            let beta_h = hac.coefficients[1];
            let se_h = hac.std_errors[1];
            horizons.push(h);
            irf.push(beta_h);
            std_errors.push(se_h);
            t_values.push(hac.t_values[1]);
            p_values.push(hac.p_values[1]);
            lower.push(beta_h - z_crit * se_h);
            upper.push(beta_h + z_crit * se_h);
            n_obs.push(n_h);
        }

        Ok(LocalProjectionsResult {
            horizons,
            irf,
            std_errors,
            t_values,
            p_values,
            lower,
            upper,
            n_obs,
            alpha,
        })
    }
}
