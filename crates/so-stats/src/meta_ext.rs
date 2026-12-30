//! Extended meta-analysis and network meta-analysis:
//! Hartung–Knapp–Sidik–Jonkman (HKSJ) small-sample adjustment, mixed-effects
//! [`MetaRegression`] (`Fixed`, `DerSimonianLaird`, `PauleMandel`, `Ml`, `Reml`,
//! with optional Knapp–Hartung adjustment), publication bias diagnostics
//! (`egger_test`, `begg_mazumdar_test`, Duval–Tweedie `trim_and_fill`), and
//! Rücker (2012) / Rücker–Schwarzer (2014, 2015) graph-theoretical Network
//! Meta-Analysis ([`NmaModel`]) with multi-arm Laplacian resistance reduction,
//! P-scores, $Q_{\mathrm{within}}/Q_{\mathrm{between}}$ heterogeneity decomposition,
//! and SIDE node-splitting.
//!
//! Builds directly on [`crate::meta::meta_analysis`], [`crate::correlation::ols_1d`],
//! and [`crate::correlation::kendall_tau`] with exact R `metafor` and `netmeta` parity.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};
use so_core::{Alternative, ConfInt, HypothesisTest, SoError, SoResult, validate_positive};
use so_dist::{ChiSquared, ContinuousDist, FisherF, StudentT};
use so_linalg::{
    ColPivQrSolver, EquilibratedCholesky, Mat, MatRef, col_ref_from_slice, col_to_vec, mat_mul,
    mat_vec_mul, symmetrize, validate_finite_mat,
};
use so_optim::{brent_min_try, brent_root_try};
use so_special::{NeumaierSum, norm_cdf, norm_ppf, norm_sf};

use crate::correlation::{KendallVariant, kendall_tau, ols_1d};
use crate::descriptive::{TieMethod, mean, rank_data, validate_alpha, validate_same_len_finite};
use crate::meta::{MetaAnalysisResult, MetaMethod, meta_analysis};

// ============================================================================
// 1. Hartung-Knapp-Sidik-Jonkman (HKSJ) Adjustment
// ============================================================================

/// HKSJ-adjusted random-effects meta-analysis result returned by [`meta_analysis_hksj`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HksjResult {
    /// Underlying inverse-variance pooled meta-analysis summary.
    pub base: MetaAnalysisResult,
    /// Unadjusted Knapp–Hartung scaling factor $q = \frac{1}{k - 1}\sum w_i^*(y_i - \hat{\mu})^2$.
    pub q_scale: f64,
    /// Effective scaling factor used (`max(1.0, q_scale)` if truncated, else `q_scale`).
    pub q_eff: f64,
    /// HKSJ-adjusted standard error $\sqrt{q_{\mathrm{eff}} / \sum w_i^*}$.
    pub std_error: f64,
    /// Student-$t$ test statistic $\hat{\mu} / \mathrm{SE}_{\mathrm{HKSJ}}$.
    pub t_stat: f64,
    /// Degrees of freedom $k - 1$.
    pub df: f64,
    /// Two-sided Student-$t_{k-1}$ $p$-value testing $H_0: \mu = 0$.
    pub p_value: f64,
    /// Two-sided $(1 - \alpha)$ Student-$t_{k-1}$ confidence interval.
    pub conf_int: ConfInt,
    /// Whether `q_scale` was truncated below at `1.0`.
    pub truncated_at_1: bool,
}

/// Hartung–Knapp–Sidik–Jonkman (HKSJ / Knapp–Hartung) small-sample random-effects
/// meta-analysis adjustment (`metafor::rma(..., test = "knha")`).
///
/// Delegates $\hat{\tau}^2$ and $\hat{\mu}$ estimation to [`meta_analysis`].
///
/// # Errors
///
/// Returns the validation errors of [`meta_analysis`].
pub fn meta_analysis_hksj(
    effects: &[f64],
    variances: &[f64],
    method: MetaMethod,
    alpha: f64,
    truncate_q_at_1: bool,
) -> SoResult<HksjResult> {
    let base = meta_analysis(effects, variances, method, alpha)?;
    let k = effects.len();
    let df = (k - 1) as f64;
    let tau2 = base.tau2;
    let mu = base.effect;

    let mut w_sum = NeumaierSum::new();
    let mut rss = NeumaierSum::new();
    for (&y, &v) in effects.iter().zip(variances.iter()) {
        let w = 1.0 / (v + tau2);
        let d = y - mu;
        w_sum.add(w);
        rss.add(w * d * d);
    }
    let wt = w_sum.sum();
    let q_scale = rss.sum() / df;
    let q_eff = if truncate_q_at_1 {
        q_scale.max(1.0)
    } else {
        q_scale
    };
    let std_error = (q_eff / wt).max(0.0).sqrt();

    let (t_stat, p_value, conf_int) = if std_error == 0.0 {
        let t = if mu == 0.0 {
            0.0
        } else {
            f64::INFINITY.copysign(mu)
        };
        let p = if mu == 0.0 { 1.0 } else { 0.0 };
        (t, p, ConfInt::new(mu, mu, 1.0 - alpha)?)
    } else {
        let t = mu / std_error;
        let dist = StudentT::new(df)?;
        let p = (2.0 * dist.sf(t.abs())).clamp(0.0, 1.0);
        let t_crit = dist.ppf(1.0 - 0.5 * alpha);
        let ci = ConfInt::new(
            mu - t_crit * std_error,
            mu + t_crit * std_error,
            1.0 - alpha,
        )?;
        (t, p, ci)
    };

    Ok(HksjResult {
        base,
        q_scale,
        q_eff,
        std_error,
        t_stat,
        df,
        p_value,
        conf_int,
        truncated_at_1: truncate_q_at_1,
    })
}

// ============================================================================
// 2. Mixed-Effects Meta-Regression
// ============================================================================

/// Residual between-study heterogeneity ($\tau^2$) estimator for [`MetaRegression`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetaRegMethod {
    /// Fixed-effect meta-regression ($\tau^2 = 0$).
    Fixed,
    /// Generalized DerSimonian–Laird / Raudenbush method-of-moments estimator.
    DerSimonianLaird,
    /// Paule–Mandel exact iterative generalized $Q_E(\tau^2) = k - p$ estimator.
    PauleMandel,
    /// Maximum Likelihood (ML) estimator.
    Ml,
    /// Restricted Maximum Likelihood (REML) estimator (`metafor::rma` default).
    #[default]
    Reml,
}

impl From<MetaMethod> for MetaRegMethod {
    fn from(m: MetaMethod) -> Self {
        match m {
            MetaMethod::Fixed => Self::Fixed,
            MetaMethod::DerSimonianLaird => Self::DerSimonianLaird,
            MetaMethod::PauleMandel => Self::PauleMandel,
            MetaMethod::Reml => Self::Reml,
        }
    }
}

/// Configuration for [`MetaRegression::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MetaRegressionConfig {
    /// Residual heterogeneity ($\tau^2$) estimator.
    pub method: MetaRegMethod,
    /// Whether to prepend an intercept column of ones to the moderator matrix.
    pub fit_intercept: bool,
    /// Whether to apply Knapp–Hartung (`knha`) small-sample $t$/$F$ inference.
    pub knha: bool,
    /// Whether to truncate the Knapp–Hartung scaling factor below at `1.0`.
    pub truncate_knha_at_1: bool,
    /// Significance level $\alpha \in (0, 1)$ for confidence intervals.
    pub alpha: f64,
}

impl Default for MetaRegressionConfig {
    fn default() -> Self {
        Self {
            method: MetaRegMethod::Reml,
            fit_intercept: true,
            knha: false,
            truncate_knha_at_1: false,
            alpha: 0.05,
        }
    }
}

impl MetaRegressionConfig {
    /// Create a default configuration (`Reml`, `fit_intercept = true`, `knha = false`, `alpha = 0.05`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the $\tau^2$ estimator.
    #[must_use]
    pub const fn with_method(mut self, method: MetaRegMethod) -> Self {
        self.method = method;
        self
    }

    /// Set whether to prepend an intercept column.
    #[must_use]
    pub const fn with_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    /// Enable or disable Knapp–Hartung adjustment.
    #[must_use]
    pub const fn with_knha(mut self, knha: bool) -> Self {
        self.knha = knha;
        self
    }

    /// Enable or disable lower truncation of the Knapp–Hartung scale factor at `1.0`.
    #[must_use]
    pub const fn with_truncate_knha_at_1(mut self, truncate: bool) -> Self {
        self.truncate_knha_at_1 = truncate;
        self
    }

    /// Set confidence interval significance level `alpha`.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }
}

/// Fitted mixed-effects meta-regression model returned by [`MetaRegression::fit`].
#[derive(Debug, Clone, PartialEq)]
pub struct MetaRegressionResult {
    /// Estimated regression coefficients $\hat{\beta}$ (intercept first if `fit_intercept`).
    pub coefficients: Vec<f64>,
    /// Coefficient standard errors.
    pub std_errors: Vec<f64>,
    /// Coefficient test statistics ($z$ if `!knha`, $t_{k-p}$ if `knha`).
    pub statistics: Vec<f64>,
    /// Two-sided coefficient $p$-values.
    pub p_values: Vec<f64>,
    /// Two-sided $(1 - \alpha)$ coefficient confidence intervals.
    pub conf_ints: Vec<ConfInt>,
    /// Covariance matrix $V_\beta$ of $\hat{\beta}$ ($p \times p$).
    pub vcov: Mat<f64>,
    /// Estimated residual between-study variance $\hat{\tau}^2 \ge 0$.
    pub tau2: f64,
    /// Asymptotic standard error of $\hat{\tau}^2$ (computed for REML via $O(k p^2 + p^3)$ trace formula).
    pub se_tau2: Option<f64>,
    /// Residual heterogeneity statistic $Q_E = Q_E(0)$.
    pub q_e: f64,
    /// Residual degrees of freedom $k - p$.
    pub q_e_df: f64,
    /// Upper-tail $\chi^2_{k-p}$ $p$-value for $Q_E$.
    pub q_e_p_value: f64,
    /// Omnibus test of moderators ($Q_M \sim \chi^2_m$ if `!knha`, $F_M \sim F_{m, k-p}$ if `knha`).
    pub q_m: f64,
    /// Numerator degrees of freedom $m$ of the omnibus moderator test.
    pub q_m_df1: f64,
    /// Denominator degrees of freedom $k - p$ when `knha == true`, else `None`.
    pub q_m_df2: Option<f64>,
    /// Upper-tail $p$-value for the omnibus moderator test.
    pub q_m_p_value: f64,
    /// Residual heterogeneity share $I^2 \in \[0, 1\]$.
    pub i2: f64,
    /// Residual heterogeneity ratio $H^2 \ge 1$.
    pub h2: f64,
    /// Raudenbush pseudo-$R^2$ (proportion of heterogeneity explained relative to intercept-only model).
    pub r2: Option<f64>,
    /// Knapp–Hartung scale factor $s_{\mathrm{KH}}^2$ when `knha == true`.
    pub knha_scale: Option<f64>,
    /// Fitted study predictions $X\hat{\beta}$.
    pub fitted_values: Vec<f64>,
    /// Study residuals $y - X\hat{\beta}$.
    pub residuals: Vec<f64>,
    /// Inverse-variance study weights $w_i = (v_i + \hat{\tau}^2)^{-1}$.
    pub weights: Vec<f64>,
    /// Number of studies $k$.
    pub n_studies: usize,
    /// Number of parameters $p$ (including intercept if fitted).
    pub n_params: usize,
    /// Estimator used for $\tau^2$.
    pub method: MetaRegMethod,
    /// Whether an intercept was included.
    pub fit_intercept: bool,
    /// Whether Knapp–Hartung adjustment was applied.
    pub knha: bool,
}

impl MetaRegressionResult {
    /// Predict linear effects for a new moderator matrix (matching the column count of the
    /// training moderators passed to [`MetaRegression::fit`]).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] on wrong column count or [`SoError::NonFiniteInput`]
    /// on non-finite entries.
    pub fn predict(&self, moderators: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let expected_mods = if self.fit_intercept {
            self.n_params - 1
        } else {
            self.n_params
        };
        if moderators.ncols() != expected_mods {
            return Err(SoError::DimensionMismatch {
                context: "MetaRegressionResult::predict moderators".to_owned(),
                expected: expected_mods,
                actual: moderators.ncols(),
            });
        }
        if moderators.nrows() == 0 {
            return Ok(Vec::new());
        }
        validate_finite_mat("moderators", moderators)?;
        let n = moderators.nrows();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut acc = NeumaierSum::new();
            let offset = if self.fit_intercept {
                acc.add(self.coefficients[0]);
                1usize
            } else {
                0usize
            };
            for j in 0..expected_mods {
                acc.add(self.coefficients[offset + j] * moderators[(i, j)]);
            }
            out.push(acc.sum());
        }
        Ok(out)
    }
}

/// Evaluate weighted least squares at given $\tau^2 \ge 0$ via column-equilibrated QR.
struct WlsEval {
    beta: Vec<f64>,
    xtx_inv: Mat<f64>,
    fitted: Vec<f64>,
    residuals: Vec<f64>,
    q_e: f64,
    weights: Vec<f64>,
    log_det_xtwx: f64,
}

fn eval_meta_reg_wls(
    x: MatRef<'_, f64>,
    y: &[f64],
    variances: &[f64],
    tau2: f64,
    need_log_det: bool,
) -> SoResult<WlsEval> {
    let k = x.nrows();
    let p = x.ncols();
    let mut weights = Vec::with_capacity(k);
    let mut sqrt_w = Vec::with_capacity(k);
    let mut y_tilde = Vec::with_capacity(k);
    for i in 0..k {
        let w = 1.0 / (variances[i] + tau2);
        let sw = w.sqrt();
        weights.push(w);
        sqrt_w.push(sw);
        y_tilde.push(sw * y[i]);
    }
    let x_tilde = Mat::from_fn(k, p, |i, j| sqrt_w[i] * x[(i, j)]);
    let qr = ColPivQrSolver::factor_equilibrated(x_tilde.as_ref())?;
    if qr.rank() < p {
        return Err(SoError::SingularMatrix(
            "MetaRegression: design matrix is rank-deficient".to_owned(),
        ));
    }
    let beta_col = qr.solve_ls(col_ref_from_slice(&y_tilde))?;
    let beta = col_to_vec(beta_col.as_ref());
    let xtx_inv = qr.xtx_pinv()?;
    let fitted = mat_vec_mul(x, &beta)?;
    let mut residuals = Vec::with_capacity(k);
    let mut qe_acc = NeumaierSum::new();
    for i in 0..k {
        let r = y[i] - fitted[i];
        residuals.push(r);
        qe_acc.add(weights[i] * r * r);
    }

    let log_det_xtwx = if need_log_det {
        let g1 = weighted_gram_power(x, &weights, 1);
        let chol = EquilibratedCholesky::factor_strict(g1.as_ref(), "MetaRegression X'WX")?;
        chol.log_det()
    } else {
        0.0
    };

    Ok(WlsEval {
        beta,
        xtx_inv,
        fitted,
        residuals,
        q_e: qe_acc.sum(),
        weights,
        log_det_xtwx,
    })
}

/// Compute $G_m = X^\top W^m X \in \mathbb{R}^{p \times p}$ in $O(k p^2)$ without $k \times k$ storage.
fn weighted_gram_power(x: MatRef<'_, f64>, weights: &[f64], power: u32) -> Mat<f64> {
    let k = x.nrows();
    let p = x.ncols();
    let mut g = Mat::<f64>::zeros(p, p);
    for r in 0..p {
        for c in r..p {
            let mut acc = NeumaierSum::new();
            for (i, &w) in weights.iter().enumerate().take(k) {
                let wp = match power {
                    1 => w,
                    2 => w * w,
                    3 => w * w * w,
                    _ => w.powi(power as i32),
                };
                acc.add(wp * x[(i, r)] * x[(i, c)]);
            }
            let val = acc.sum();
            g[(r, c)] = val;
            g[(c, r)] = val;
        }
    }
    g
}

/// Compute $\operatorname{tr}(A B)$ for square $p \times p$ matrices in $O(p^2)$.
fn trace_product(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> f64 {
    let p = a.nrows();
    let mut acc = NeumaierSum::new();
    for i in 0..p {
        for j in 0..p {
            acc.add(a[(i, j)] * b[(j, i)]);
        }
    }
    acc.sum()
}

/// Minimize a 1D smooth objective `obj(tau2)` on $\tau^2 \ge 0$ using a 48-point multi-scale
/// log-grid plus Brent minimization (checking boundary $\tau^2 = 0$).
fn minimize_tau2_nonneg<F>(
    effects: &[f64],
    variances: &[f64],
    tau2_dl: f64,
    mut obj: F,
) -> SoResult<f64>
where
    F: FnMut(f64) -> SoResult<f64>,
{
    let f0 = obj(0.0)?;
    let v_max = variances.iter().copied().fold(0.0_f64, f64::max);
    let y_min = effects.iter().copied().fold(f64::INFINITY, f64::min);
    let y_max = effects.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let y_span2 = (y_max - y_min).powi(2);
    let scale = tau2_dl.max(v_max).max(y_span2).max(1.0);

    let mut grid = Vec::with_capacity(48);
    grid.push(0.0_f64);
    let min_pos = (scale * 1e-8).max(1e-12);
    let max_pos = scale * 100.0;
    let steps = 45usize;
    let ratio = (max_pos / min_pos).powf(1.0 / (steps as f64));
    let mut cur = min_pos;
    for _ in 0..=steps {
        grid.push(cur);
        cur *= ratio;
    }

    let mut best_idx = 0usize;
    let mut best_val = f0;
    for (idx, &t2) in grid.iter().enumerate().skip(1) {
        let val = obj(t2)?;
        if val < best_val {
            best_val = val;
            best_idx = idx;
        }
    }

    let (lo, hi) = if best_idx == 0 {
        (0.0, grid[1])
    } else if best_idx + 1 == grid.len() {
        (grid[best_idx - 1], grid[best_idx] * 10.0)
    } else {
        (grid[best_idx - 1], grid[best_idx + 1])
    };

    let (opt_t2, opt_val) = brent_min_try(&mut obj, lo, hi, 1e-12, 200)?;

    if f0 <= opt_val {
        Ok(0.0)
    } else {
        Ok(opt_t2.max(0.0))
    }
}

/// Intercept-only $\hat{\tau}_0^2$ helper for Raudenbush pseudo-$R^2$.
fn intercept_only_tau2(
    effects: &[f64],
    variances: &[f64],
    method: MetaRegMethod,
    alpha: f64,
) -> SoResult<f64> {
    match method {
        MetaRegMethod::Fixed => Ok(0.0),
        MetaRegMethod::DerSimonianLaird => {
            Ok(meta_analysis(effects, variances, MetaMethod::DerSimonianLaird, alpha)?.tau2)
        }
        MetaRegMethod::PauleMandel => {
            Ok(meta_analysis(effects, variances, MetaMethod::PauleMandel, alpha)?.tau2)
        }
        MetaRegMethod::Reml => Ok(meta_analysis(effects, variances, MetaMethod::Reml, alpha)?.tau2),
        MetaRegMethod::Ml => {
            let dl = meta_analysis(effects, variances, MetaMethod::DerSimonianLaird, alpha)?.tau2;
            minimize_tau2_nonneg(effects, variances, dl, |t2| {
                let mut w_sum = NeumaierSum::new();
                let mut wy_sum = NeumaierSum::new();
                let mut log_v = NeumaierSum::new();
                for (&y, &v) in effects.iter().zip(variances.iter()) {
                    let vt = v + t2;
                    let w = 1.0 / vt;
                    w_sum.add(w);
                    wy_sum.add(w * y);
                    log_v.add(vt.ln());
                }
                let mu = wy_sum.sum() / w_sum.sum();
                let mut q = NeumaierSum::new();
                for (&y, &v) in effects.iter().zip(variances.iter()) {
                    let d = y - mu;
                    q.add(d * d / (v + t2));
                }
                Ok(log_v.sum() + q.sum())
            })
        }
    }
}

/// Mixed-effects meta-regression estimator matching R `metafor::rma(yi, vi, mods = ...)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetaRegression;

impl MetaRegression {
    /// Fit a mixed-effects meta-regression model $y = X\beta + u + \varepsilon$,
    /// $u \sim \mathcal{N}(0, \tau^2 I_k)$, $\varepsilon \sim \mathcal{N}(0, \operatorname{diag}(v))$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if study counts differ,
    /// [`SoError::InsufficientObservations`] if $k \le p$, [`SoError::InvalidInput`] if
    /// variances are non-positive, `alpha` is outside `(0, 1)`, or no columns remain,
    /// [`SoError::NonFiniteInput`] on non-finite inputs, or [`SoError::SingularMatrix`] if the
    /// design matrix is rank-deficient.
    pub fn fit(
        effects: &[f64],
        variances: &[f64],
        moderators: MatRef<'_, f64>,
        config: &MetaRegressionConfig,
    ) -> SoResult<MetaRegressionResult> {
        validate_same_len_finite(
            "MetaRegression::fit",
            "effects",
            effects,
            "variances",
            variances,
            2,
        )?;
        validate_alpha("alpha", config.alpha)?;
        for (idx, &v) in variances.iter().enumerate() {
            if v <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "MetaRegression::fit: variances[{idx}] must be > 0, got {v}"
                )));
            }
        }
        let k = effects.len();
        if moderators.nrows() != k {
            return Err(SoError::DimensionMismatch {
                context: "MetaRegression::fit moderators rows".to_owned(),
                expected: k,
                actual: moderators.nrows(),
            });
        }
        let n_mods = moderators.ncols();
        if n_mods > 0 {
            validate_finite_mat("moderators", moderators)?;
        }
        let p = n_mods + usize::from(config.fit_intercept);
        if p == 0 {
            return Err(SoError::InvalidInput(
                "MetaRegression::fit: model must include an intercept or at least one moderator"
                    .to_owned(),
            ));
        }
        if k <= p {
            return Err(SoError::InsufficientObservations {
                context: format!("MetaRegression::fit (requires k > p = {p})"),
                required: p + 1,
                actual: k,
            });
        }

        let x_design = Mat::from_fn(k, p, |i, j| {
            if config.fit_intercept {
                if j == 0 { 1.0 } else { moderators[(i, j - 1)] }
            } else {
                moderators[(i, j)]
            }
        });
        let x = x_design.as_ref();
        let df_e = (k - p) as f64;

        // Baseline fixed-effect WLS at tau^2 = 0.
        let fe = eval_meta_reg_wls(x, effects, variances, 0.0, false)?;
        let q_e_0 = fe.q_e;
        let g2_0 = weighted_gram_power(x, &fe.weights, 2);
        let mut sum_w0 = NeumaierSum::new();
        for &w in &fe.weights {
            sum_w0.add(w);
        }
        let tr_p0 = (sum_w0.sum() - trace_product(fe.xtx_inv.as_ref(), g2_0.as_ref())).max(0.0);
        let tau2_dl = if tr_p0 > 0.0 {
            ((q_e_0 - df_e) / tr_p0).max(0.0)
        } else {
            0.0
        };

        let tau2 = match config.method {
            MetaRegMethod::Fixed => 0.0,
            MetaRegMethod::DerSimonianLaird => tau2_dl,
            MetaRegMethod::PauleMandel => {
                if q_e_0 <= df_e {
                    0.0
                } else {
                    let mut hi = variances.iter().copied().fold(0.0_f64, f64::max).max(1.0);
                    for _ in 0..60 {
                        let ev = eval_meta_reg_wls(x, effects, variances, hi, false)?;
                        if ev.q_e <= df_e {
                            break;
                        }
                        hi *= 4.0;
                    }
                    let root = brent_root_try(
                        |t2| {
                            let ev = eval_meta_reg_wls(x, effects, variances, t2, false)?;
                            Ok(ev.q_e - df_e)
                        },
                        0.0,
                        hi,
                        1e-12,
                        150,
                    )?;
                    root.max(0.0)
                }
            }
            MetaRegMethod::Ml => {
                let raw = minimize_tau2_nonneg(effects, variances, tau2_dl, |t2| {
                    let ev = eval_meta_reg_wls(x, effects, variances, t2, false)?;
                    let mut log_v = NeumaierSum::new();
                    for &v in variances {
                        log_v.add((v + t2).ln());
                    }
                    Ok(log_v.sum() + ev.q_e)
                })?;
                if raw > 0.0 {
                    let score_ml = |t2: f64| -> SoResult<f64> {
                        let ev = eval_meta_reg_wls(x, effects, variances, t2, false)?;
                        let mut sw = NeumaierSum::new();
                        let mut sw2r2 = NeumaierSum::new();
                        for i in 0..k {
                            let w = ev.weights[i];
                            let r = ev.residuals[i];
                            sw.add(w);
                            sw2r2.add(w * w * r * r);
                        }
                        Ok(sw.sum() - sw2r2.sum())
                    };
                    let delta = (1e-4 * raw).max(1e-7);
                    let lo = (raw - delta).max(0.0);
                    let hi = raw + delta;
                    if let (Ok(slo), Ok(shi)) = (score_ml(lo), score_ml(hi))
                        && slo * shi <= 0.0
                    {
                        brent_root_try(score_ml, lo, hi, 1e-14, 100)?.max(0.0)
                    } else {
                        raw
                    }
                } else {
                    0.0
                }
            }
            MetaRegMethod::Reml => {
                let raw = minimize_tau2_nonneg(effects, variances, tau2_dl, |t2| {
                    let ev = eval_meta_reg_wls(x, effects, variances, t2, true)?;
                    let mut log_v = NeumaierSum::new();
                    for &v in variances {
                        log_v.add((v + t2).ln());
                    }
                    Ok(log_v.sum() + ev.log_det_xtwx + ev.q_e)
                })?;
                if raw > 0.0 {
                    let score_reml = |t2: f64| -> SoResult<f64> {
                        let ev = eval_meta_reg_wls(x, effects, variances, t2, false)?;
                        let g2 = weighted_gram_power(x, &ev.weights, 2);
                        let mut sw = NeumaierSum::new();
                        let mut sw2r2 = NeumaierSum::new();
                        for i in 0..k {
                            let w = ev.weights[i];
                            let r = ev.residuals[i];
                            sw.add(w);
                            sw2r2.add(w * w * r * r);
                        }
                        let tr_p = sw.sum() - trace_product(ev.xtx_inv.as_ref(), g2.as_ref());
                        Ok(tr_p - sw2r2.sum())
                    };
                    let delta = (1e-4 * raw).max(1e-7);
                    let lo = (raw - delta).max(0.0);
                    let hi = raw + delta;
                    if let (Ok(slo), Ok(shi)) = (score_reml(lo), score_reml(hi))
                        && slo * shi <= 0.0
                    {
                        brent_root_try(score_reml, lo, hi, 1e-14, 100)?.max(0.0)
                    } else {
                        raw
                    }
                } else {
                    0.0
                }
            }
        };

        let fit = eval_meta_reg_wls(x, effects, variances, tau2, false)?;

        // Asymptotic REML SE(tau^2) in O(k p^2 + p^3), zero k x k allocation.
        let se_tau2 = if config.method == MetaRegMethod::Reml {
            let g2 = weighted_gram_power(x, &fit.weights, 2);
            let g3 = weighted_gram_power(x, &fit.weights, 3);
            let mut sum_w2 = NeumaierSum::new();
            for &w in &fit.weights {
                sum_w2.add(w * w);
            }
            let mg2 = mat_mul(fit.xtx_inv.as_ref(), g2.as_ref())?;
            let tr_p2 = sum_w2.sum() - 2.0 * trace_product(fit.xtx_inv.as_ref(), g3.as_ref())
                + trace_product(mg2.as_ref(), mg2.as_ref());
            if tr_p2 > 0.0 && tr_p2.is_finite() {
                Some((2.0 / tr_p2).sqrt())
            } else {
                None
            }
        } else {
            None
        };

        let (knha_scale, vcov) = if config.knha {
            let raw_s2 = fit.q_e / df_e;
            let s2 = if config.truncate_knha_at_1 {
                raw_s2.max(1.0)
            } else {
                raw_s2
            };
            let v = Mat::from_fn(p, p, |r, c| s2 * fit.xtx_inv[(r, c)]);
            (Some(s2), v)
        } else {
            (None, fit.xtx_inv.clone())
        };

        let mut std_errors = Vec::with_capacity(p);
        let mut statistics = Vec::with_capacity(p);
        let mut p_values = Vec::with_capacity(p);
        let mut conf_ints = Vec::with_capacity(p);

        let crit = if config.knha {
            StudentT::new(df_e)?.ppf(1.0 - 0.5 * config.alpha)
        } else {
            norm_ppf(1.0 - 0.5 * config.alpha)
        };
        let t_dist = if config.knha {
            Some(StudentT::new(df_e)?)
        } else {
            None
        };

        for j in 0..p {
            let b = fit.beta[j];
            let se = vcov[(j, j)].max(0.0).sqrt();
            std_errors.push(se);
            if se == 0.0 {
                let st = if b == 0.0 {
                    0.0
                } else {
                    f64::INFINITY.copysign(b)
                };
                let pv = if b == 0.0 { 1.0 } else { 0.0 };
                statistics.push(st);
                p_values.push(pv);
                conf_ints.push(ConfInt::new(b, b, 1.0 - config.alpha)?);
            } else {
                let st = b / se;
                let pv = match &t_dist {
                    Some(dist) => (2.0 * dist.sf(st.abs())).clamp(0.0, 1.0),
                    None => (2.0 * norm_sf(st.abs())).clamp(0.0, 1.0),
                };
                statistics.push(st);
                p_values.push(pv);
                conf_ints.push(ConfInt::new(
                    b - crit * se,
                    b + crit * se,
                    1.0 - config.alpha,
                )?);
            }
        }

        // Omnibus moderator test (indices 1..p if fit_intercept, else 0..p).
        let mod_start = usize::from(config.fit_intercept);
        let m_mods = p - mod_start;
        let (q_m, q_m_df1, q_m_df2, q_m_p_value) = if m_mods == 0 {
            (0.0, 0.0, if config.knha { Some(df_e) } else { None }, 1.0)
        } else {
            let b_m: Vec<f64> = fit.beta[mod_start..p].to_vec();
            let v_mm = Mat::from_fn(m_mods, m_mods, |r, c| {
                fit.xtx_inv[(mod_start + r, mod_start + c)]
            });
            let chol = EquilibratedCholesky::factor_strict(v_mm.as_ref(), "MetaRegression Q_M")?;
            let sol = chol.solve(col_ref_from_slice(&b_m))?;
            let mut qm_raw = NeumaierSum::new();
            for j in 0..m_mods {
                qm_raw.add(b_m[j] * sol[j]);
            }
            let qm_val = qm_raw.sum().max(0.0);
            let m_f = m_mods as f64;
            if let Some(s2) = knha_scale {
                let f_val = if s2 > 0.0 {
                    qm_val / (m_f * s2)
                } else if qm_val == 0.0 {
                    0.0
                } else {
                    f64::INFINITY
                };
                let pv = if f_val.is_finite() {
                    FisherF::new(m_f, df_e)?.sf(f_val).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (f_val, m_f, Some(df_e), pv)
            } else {
                let pv = ChiSquared::new(m_f)?.sf(qm_val).clamp(0.0, 1.0);
                (qm_val, m_f, None, pv)
            }
        };

        let q_e_p_value = ChiSquared::new(df_e)?.sf(q_e_0).clamp(0.0, 1.0);
        let v_tilde = if tr_p0 > 0.0 { df_e / tr_p0 } else { 0.0 };
        let (i2, h2) = if tau2 > 0.0 && v_tilde > 0.0 {
            let i2_v = (tau2 / (tau2 + v_tilde)).clamp(0.0, 1.0);
            let h2_v = ((tau2 + v_tilde) / v_tilde).max(1.0);
            (i2_v, h2_v)
        } else {
            (0.0, 1.0)
        };

        let r2 = if config.fit_intercept && m_mods > 0 && config.method != MetaRegMethod::Fixed {
            let tau2_0 = intercept_only_tau2(effects, variances, config.method, config.alpha)?;
            if tau2_0 > 0.0 {
                Some(((tau2_0 - tau2) / tau2_0).clamp(0.0, 1.0))
            } else {
                None
            }
        } else {
            None
        };

        Ok(MetaRegressionResult {
            coefficients: fit.beta,
            std_errors,
            statistics,
            p_values,
            conf_ints,
            vcov,
            tau2,
            se_tau2,
            q_e: q_e_0,
            q_e_df: df_e,
            q_e_p_value,
            q_m,
            q_m_df1,
            q_m_df2,
            q_m_p_value,
            i2,
            h2,
            r2,
            knha_scale,
            fitted_values: fit.fitted,
            residuals: fit.residuals,
            weights: fit.weights,
            n_studies: k,
            n_params: p,
            method: config.method,
            fit_intercept: config.fit_intercept,
            knha: config.knha,
        })
    }
}

// ============================================================================
// 3. Publication Bias: Egger, Begg-Mazumdar, Duval-Tweedie Trim-and-Fill
// ============================================================================

/// Regression model variant for Egger's funnel-plot asymmetry test ([`egger_test`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EggerModel {
    /// Classical Egger (1997) unweighted OLS of $y_i / s_i$ on $1 / s_i$
    /// (`metafor::regtest(..., model = "lm")`).
    ClassicalLm,
    /// Mixed-effects meta-regression of $y_i$ on `\[1, s_i\]`
    /// (`metafor::regtest(..., model = "rma")`).
    MixedRma(MetaRegMethod),
}

impl Default for EggerModel {
    fn default() -> Self {
        Self::MixedRma(MetaRegMethod::Reml)
    }
}

/// Result of Egger's regression test for funnel-plot asymmetry ([`egger_test`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EggerTestResult {
    /// Asymmetry parameter (intercept in `ClassicalLm`, slope on $s_i$ in `MixedRma`).
    pub asymmetry: f64,
    /// Standard error of `asymmetry`.
    pub std_error: f64,
    /// Test statistic ($t_{k-2}$ for `ClassicalLm`, $z$ for `MixedRma`).
    pub statistic: f64,
    /// Degrees of freedom (`Some(k - 2)` for `ClassicalLm`, `None` for `MixedRma`).
    pub df: Option<f64>,
    /// Two-sided $p$-value testing funnel symmetry.
    pub p_value: f64,
    /// Limit effect estimate as $s_i \to 0$.
    pub limit_estimate: f64,
    /// Two-sided $(1 - \alpha)$ confidence interval for `asymmetry`.
    pub conf_int: ConfInt,
    /// Model variant used.
    pub model: EggerModel,
}

/// Egger's regression test for funnel-plot asymmetry (`metafor::regtest`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $k < 3$, [`SoError::InvalidInput`] on
/// non-positive variances or invalid `alpha`, [`SoError::DimensionMismatch`] on mismatched
/// lengths, or [`SoError::SingularMatrix`] if all study variances are identical.
pub fn egger_test(
    effects: &[f64],
    variances: &[f64],
    model: EggerModel,
    alpha: f64,
) -> SoResult<EggerTestResult> {
    validate_same_len_finite("egger_test", "effects", effects, "variances", variances, 3)?;
    validate_alpha("alpha", alpha)?;
    for (idx, &v) in variances.iter().enumerate() {
        if v <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "egger_test: variances[{idx}] must be > 0, got {v}"
            )));
        }
    }

    let k = effects.len();
    match model {
        EggerModel::ClassicalLm => {
            let mut inv_se = Vec::with_capacity(k);
            let mut z = Vec::with_capacity(k);
            for (&y, &v) in effects.iter().zip(variances.iter()) {
                let s = v.sqrt();
                inv_se.push(1.0 / s);
                z.push(y / s);
            }
            let ols = ols_1d(&inv_se, &z)?;
            let x_bar = mean(&inv_se)?;
            let mut sxx = NeumaierSum::new();
            for &x in &inv_se {
                let d = x - x_bar;
                sxx.add(d * d);
            }
            let se_b0 = ols.residual_se * (1.0 / (k as f64) + (x_bar * x_bar) / sxx.sum()).sqrt();
            let df = (k - 2) as f64;
            let dist = StudentT::new(df)?;
            let (stat, p_value, ci) = if se_b0 == 0.0 {
                let st = if ols.intercept == 0.0 {
                    0.0
                } else {
                    f64::INFINITY.copysign(ols.intercept)
                };
                let pv = if ols.intercept == 0.0 { 1.0 } else { 0.0 };
                (
                    st,
                    pv,
                    ConfInt::new(ols.intercept, ols.intercept, 1.0 - alpha)?,
                )
            } else {
                let st = ols.intercept / se_b0;
                let pv = (2.0 * dist.sf(st.abs())).clamp(0.0, 1.0);
                let t_crit = dist.ppf(1.0 - 0.5 * alpha);
                let ci = ConfInt::new(
                    ols.intercept - t_crit * se_b0,
                    ols.intercept + t_crit * se_b0,
                    1.0 - alpha,
                )?;
                (st, pv, ci)
            };
            Ok(EggerTestResult {
                asymmetry: ols.intercept,
                std_error: se_b0,
                statistic: stat,
                df: Some(df),
                p_value,
                limit_estimate: ols.slope,
                conf_int: ci,
                model,
            })
        }
        EggerModel::MixedRma(reg_method) => {
            let se_col = Mat::from_fn(k, 1, |i, _| variances[i].sqrt());
            let cfg = MetaRegressionConfig::new()
                .with_method(reg_method)
                .with_intercept(true)
                .with_knha(false)
                .with_alpha(alpha);
            let fit = MetaRegression::fit(effects, variances, se_col.as_ref(), &cfg)?;
            Ok(EggerTestResult {
                asymmetry: fit.coefficients[1],
                std_error: fit.std_errors[1],
                statistic: fit.statistics[1],
                df: None,
                p_value: fit.p_values[1],
                limit_estimate: fit.coefficients[0],
                conf_int: fit.conf_ints[1],
                model,
            })
        }
    }
}

/// Begg & Mazumdar (1994) rank-correlation test for funnel-plot asymmetry (`metafor::ranktest`).
///
/// Standardizes study effects against the fixed-effect pooled mean using adjusted variances
/// $v_i^* = v_i - (\sum v_j^{-1})^{-1}$ and delegates to [`crate::correlation::kendall_tau`].
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $k < 3$, [`SoError::InvalidInput`] on
/// non-positive or constant variances, or [`SoError::DimensionMismatch`] / [`SoError::NonFiniteInput`].
pub fn begg_mazumdar_test(effects: &[f64], variances: &[f64]) -> SoResult<HypothesisTest> {
    validate_same_len_finite(
        "begg_mazumdar_test",
        "effects",
        effects,
        "variances",
        variances,
        3,
    )?;
    let mut w_sum = NeumaierSum::new();
    let mut wy_sum = NeumaierSum::new();
    for (idx, (&y, &v)) in effects.iter().zip(variances.iter()).enumerate() {
        if v <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "begg_mazumdar_test: variances[{idx}] must be > 0, got {v}"
            )));
        }
        let w = 1.0 / v;
        w_sum.add(w);
        wy_sum.add(w * y);
    }
    let w_tot = w_sum.sum();
    let inv_w_tot = 1.0 / w_tot;
    let mu_fe = wy_sum.sum() * inv_w_tot;
    let mut y_star = Vec::with_capacity(effects.len());
    for (&y, &v) in effects.iter().zip(variances.iter()) {
        let v_star = (v - inv_w_tot).max(1e-30 * v);
        y_star.push((y - mu_fe) / v_star.sqrt());
    }
    let mut res = kendall_tau(
        &y_star,
        variances,
        KendallVariant::TauB,
        Alternative::TwoSided,
    )?;
    res.test_name = "Begg-Mazumdar rank correlation test".to_owned();
    Ok(res)
}

/// Missing-study count estimator for Duval & Tweedie's [`trim_and_fill`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrimFillEstimator {
    /// Linear rank-sum estimator $L_0$ (default in `metafor::trimfill`).
    #[default]
    L0,
    /// Rightmost-run estimator $R_0$ with exact null $p$-value.
    R0,
}

/// Side of the funnel plot where missing studies are imputed in [`trim_and_fill`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrimFillSide {
    /// Automatically choose side from meta-regression slope on $\sqrt{v_i}$ (`metafor` rule).
    #[default]
    Auto,
    /// Impute missing studies on the left (smaller effects).
    Left,
    /// Impute missing studies on the right (larger effects).
    Right,
}

/// Result of Duval & Tweedie (2000) trim-and-fill analysis returned by [`trim_and_fill`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrimFillResult {
    /// Resolved side of the funnel plot (`Left` or `Right`).
    pub side: TrimFillSide,
    /// Estimator used (`L0` or `R0`).
    pub estimator: TrimFillEstimator,
    /// Estimated number of missing studies $k_0$.
    pub k0: usize,
    /// Standard error of $\hat{k}_0$.
    pub k0_se: f64,
    /// Exact null $p$-value for $H_0: k_0 = 0$ (`Some(...)` for `R0`, `None` for `L0`).
    pub p_k0: Option<f64>,
    /// Whether the discrete trimming fixed-point iteration converged within 100 steps.
    pub converged: bool,
    /// Number of trimming iterations executed.
    pub iterations: usize,
    /// Original (unadjusted) meta-analysis result.
    pub original: MetaAnalysisResult,
    /// Trim-and-fill augmented meta-analysis result.
    pub filled: MetaAnalysisResult,
    /// Imputed mirror study effects (length `k0`).
    pub filled_effects: Vec<f64>,
    /// Imputed mirror study variances (length `k0`).
    pub filled_variances: Vec<f64>,
}

/// Duval & Tweedie (2000a, 2000b) iterative trim-and-fill publication-bias adjustment
/// matching R `metafor::trimfill.rma.uni`.
///
/// Records `converged: bool` if discrete 2-cycle oscillation reaches `max_iter = 100`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $k < 3$, or the validation errors of
/// [`meta_analysis`].
pub fn trim_and_fill(
    effects: &[f64],
    variances: &[f64],
    method: MetaMethod,
    estimator: TrimFillEstimator,
    side: TrimFillSide,
    alpha: f64,
) -> SoResult<TrimFillResult> {
    validate_same_len_finite(
        "trim_and_fill",
        "effects",
        effects,
        "variances",
        variances,
        3,
    )?;
    validate_alpha("alpha", alpha)?;

    let original = meta_analysis(effects, variances, method, alpha)?;
    let k = effects.len();

    let resolved_side = match side {
        TrimFillSide::Left | TrimFillSide::Right => side,
        TrimFillSide::Auto => {
            // Match metafor::trimfill: meta-regression of y on sqrt(v); positive slope => Left.
            let se_col = Mat::from_fn(k, 1, |i, _| variances[i].sqrt());
            let cfg = MetaRegressionConfig::new()
                .with_method(MetaRegMethod::from(method))
                .with_intercept(true)
                .with_knha(false)
                .with_alpha(alpha);
            match MetaRegression::fit(effects, variances, se_col.as_ref(), &cfg) {
                Ok(fit) => {
                    if fit.coefficients[1] > 0.0 {
                        TrimFillSide::Left
                    } else {
                        TrimFillSide::Right
                    }
                }
                Err(_) => {
                    // Fallback when all variances are identical: compare skewness sign.
                    let mu0 = original.effect;
                    let mut sum3 = NeumaierSum::new();
                    for &y in effects {
                        sum3.add((y - mu0).powi(3));
                    }
                    if sum3.sum() >= 0.0 {
                        TrimFillSide::Left
                    } else {
                        TrimFillSide::Right
                    }
                }
            }
        }
    };

    let sign = match resolved_side {
        TrimFillSide::Left => 1.0,
        TrimFillSide::Right | TrimFillSide::Auto => -1.0,
    };

    let max_iter = 100usize;
    let mut mu_cur = original.effect;
    let mut k0_prev: Option<usize> = None;
    let mut k0 = 0usize;
    let mut gamma_star_last = 0.0_f64;
    let mut converged = false;
    let mut iterations = 0usize;
    let mut centered = vec![0.0_f64; k];
    let mut abs_c = vec![0.0_f64; k];

    for iter in 1..=max_iter {
        iterations = iter;
        for i in 0..k {
            let c = sign * (effects[i] - mu_cur);
            centered[i] = c;
            abs_c[i] = c.abs();
        }
        let ranks = rank_data(&abs_c, TieMethod::Average)?;
        let mut t_plus = NeumaierSum::new();
        let mut r_max_neg = 0.0_f64;
        for i in 0..k {
            if centered[i] > 0.0 {
                t_plus.add(ranks[i]);
            } else if centered[i] < 0.0 && ranks[i] > r_max_neg {
                r_max_neg = ranks[i];
            }
        }
        let kf = k as f64;
        let gamma_star = kf - r_max_neg;
        gamma_star_last = gamma_star;

        let raw_k0 = match estimator {
            TrimFillEstimator::L0 => (4.0 * t_plus.sum() - kf * (kf + 1.0)) / (2.0 * kf - 1.0),
            TrimFillEstimator::R0 => gamma_star - 1.0,
        };
        k0 = (raw_k0.round() as isize).clamp(0, (k - 2) as isize) as usize;

        if k0_prev == Some(k0) {
            converged = true;
            break;
        }
        k0_prev = Some(k0);

        if k0 == 0 {
            mu_cur = original.effect;
        } else {
            let mut order: Vec<usize> = (0..k).collect();
            order.sort_by(|&a, &b| centered[a].total_cmp(&centered[b]));
            let keep_len = k - k0;
            let mut y_keep = Vec::with_capacity(keep_len);
            let mut v_keep = Vec::with_capacity(keep_len);
            for &idx in &order[..keep_len] {
                y_keep.push(effects[idx]);
                v_keep.push(variances[idx]);
            }
            mu_cur = meta_analysis(&y_keep, &v_keep, method, alpha)?.effect;
        }
    }

    let (k0_se, p_k0) = match estimator {
        TrimFillEstimator::L0 => {
            let kf = k as f64;
            let ns = (k - k0) as f64;
            let term =
                ns * (ns + 1.0) * (2.0 * ns + 1.0) + 3.0 * (k0 as f64) * (2.0 * ns + 1.0).powi(2);
            let se = (4.0 / (2.0 * kf - 1.0)) * (term / 24.0).max(0.0).sqrt();
            (se, None)
        }
        TrimFillEstimator::R0 => {
            let se = (2.0 * (k0 as f64) + 2.0).sqrt();
            let p = 0.5_f64.powf(gamma_star_last.max(0.0)).clamp(0.0, 1.0);
            (se, Some(p))
        }
    };

    let mut filled_effects = Vec::with_capacity(k0);
    let mut filled_variances = Vec::with_capacity(k0);
    let filled = if k0 == 0 {
        original.clone()
    } else {
        for i in 0..k {
            centered[i] = sign * (effects[i] - mu_cur);
        }
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| centered[b].total_cmp(&centered[a]));
        let mut y_aug = Vec::with_capacity(k + k0);
        let mut v_aug = Vec::with_capacity(k + k0);
        y_aug.extend_from_slice(effects);
        v_aug.extend_from_slice(variances);
        for &idx in &order[..k0] {
            let y_fill = 2.0 * mu_cur - effects[idx];
            let v_fill = variances[idx];
            filled_effects.push(y_fill);
            filled_variances.push(v_fill);
            y_aug.push(y_fill);
            v_aug.push(v_fill);
        }
        meta_analysis(&y_aug, &v_aug, method, alpha)?
    };

    Ok(TrimFillResult {
        side: resolved_side,
        estimator,
        k0,
        k0_se,
        p_k0,
        converged,
        iterations,
        original,
        filled,
        filled_effects,
        filled_variances,
    })
}

// ============================================================================
// 4. Rücker (2012) & Rücker-Schwarzer (2014/2015) Graph-Theoretical NMA
// ============================================================================

/// Pairwise contrast entry within a study for [`NmaModel`].
///
/// Represents the estimated effect `effect = theta_{treat_1} - theta_{treat_2}` with
/// sampling standard error `std_error > 0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NmaContrast {
    /// First treatment identifier.
    pub treat_1: usize,
    /// Second treatment identifier (`treat_2 != treat_1`).
    pub treat_2: usize,
    /// Estimated contrast $\hat{y}_{12} = \hat{\mu}_{t_1} - \hat{\mu}_{t_2}$.
    pub effect: f64,
    /// Sampling standard error $\mathrm{SE}(\hat{y}_{12}) > 0$.
    pub std_error: f64,
}

/// Study input for [`NmaModel::fit`] supporting both two-arm and multi-arm studies ($p_s \ge 2$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmaStudy {
    /// Human-readable study identifier.
    pub study_id: String,
    /// All $\binom{p_s}{2}$ pairwise contrasts among the $p_s$ treatments in this study.
    pub contrasts: Vec<NmaContrast>,
}

impl NmaStudy {
    /// Construct a two-arm study comparing `treat_1` vs `treat_2`.
    #[must_use]
    pub fn two_arm(
        study_id: impl Into<String>,
        treat_1: usize,
        treat_2: usize,
        effect: f64,
        std_error: f64,
    ) -> Self {
        Self {
            study_id: study_id.into(),
            contrasts: vec![NmaContrast {
                treat_1,
                treat_2,
                effect,
                std_error,
            }],
        }
    }

    /// Construct a two-arm or multi-arm study from arm-level `(treatment_id, mean, variance)`
    /// summaries, generating all $\binom{p_s}{2}$ pairwise contrasts with
    /// $\mathrm{SE}_{ab} = \sqrt{v_a + v_b}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if fewer than 2 arms are provided,
    /// [`SoError::NonFiniteInput`] on non-finite arm statistics, or [`SoError::InvalidInput`]
    /// on duplicate treatment IDs or non-positive arm variances.
    pub fn from_arms(study_id: impl Into<String>, arms: &[(usize, f64, f64)]) -> SoResult<Self> {
        if arms.len() < 2 {
            return Err(SoError::InsufficientObservations {
                context: "NmaStudy::from_arms".to_owned(),
                required: 2,
                actual: arms.len(),
            });
        }
        let mut seen = BTreeSet::new();
        for &(tid, mean_val, var_val) in arms {
            if !seen.insert(tid) {
                return Err(SoError::InvalidInput(format!(
                    "NmaStudy::from_arms: duplicate treatment id {tid}"
                )));
            }
            if !mean_val.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "arm_mean".to_owned(),
                    index: tid,
                });
            }
            validate_positive("arm_variance", var_val)?;
        }
        let mut contrasts = Vec::with_capacity(arms.len() * (arms.len() - 1) / 2);
        for i in 0..arms.len() {
            for j in (i + 1)..arms.len() {
                let (t1, m1, v1) = arms[i];
                let (t2, m2, v2) = arms[j];
                contrasts.push(NmaContrast {
                    treat_1: t1,
                    treat_2: t2,
                    effect: m1 - m2,
                    std_error: (v1 + v2).sqrt(),
                });
            }
        }
        Ok(Self {
            study_id: study_id.into(),
            contrasts,
        })
    }
}

/// Ranking orientation for Rücker–Schwarzer P-scores (`netrank`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NmaSmallValues {
    /// Smaller (more negative) effects are clinically desirable (e.g. log odds ratio of death).
    Desirable,
    /// Larger (more positive) effects are clinically desirable (e.g. improvement score).
    #[default]
    Undesirable,
}

/// Configuration for [`NmaModel::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NmaConfig {
    /// Whether to fit a random-effects NMA (`true`, generalized DL $\hat{\tau}^2$) or common-effect (`false`).
    pub random_effects: bool,
    /// P-score orientation (`Desirable` or `Undesirable`).
    pub small_values: NmaSmallValues,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Maximum tolerated within-study multi-arm cycle inconsistency $\|y^{(s)} - y_{\mathrm{cons}}^{(s)}\|_\infty$.
    pub tol_multiarm: f64,
}

impl Default for NmaConfig {
    fn default() -> Self {
        Self {
            random_effects: true,
            small_values: NmaSmallValues::Undesirable,
            alpha: 0.05,
            tol_multiarm: 1e-4,
        }
    }
}

impl NmaConfig {
    /// Create a default NMA configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Toggle random-effects vs common-effect NMA.
    #[must_use]
    pub const fn with_random_effects(mut self, random_effects: bool) -> Self {
        self.random_effects = random_effects;
        self
    }

    /// Set P-score desirability direction.
    #[must_use]
    pub const fn with_small_values(mut self, small_values: NmaSmallValues) -> Self {
        self.small_values = small_values;
        self
    }

    /// Set significance level `alpha`.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set multi-arm consistency tolerance.
    #[must_use]
    pub const fn with_tol_multiarm(mut self, tol: f64) -> Self {
        self.tol_multiarm = tol;
        self
    }
}

/// Local inconsistency node-splitting row (`netmeta::netsplit` SIDE back-calculation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NetSplitRow {
    /// First treatment ID.
    pub treat_1: usize,
    /// Second treatment ID.
    pub treat_2: usize,
    /// Number of studies directly comparing `treat_1` and `treat_2`.
    pub k_direct: usize,
    /// Direct evidence proportion $p_{ab} = \operatorname{clamp}(v_{\mathrm{NMA}, ab} / v_{\mathrm{dir}, ab}, 0, 1)$.
    pub direct_proportion: f64,
    /// Full-network NMA estimate $\hat{\theta}_{\mathrm{NMA}, ab}$.
    pub nma_effect: f64,
    /// Full-network NMA standard error.
    pub nma_se: f64,
    /// Direct pooled estimate $\hat{\theta}_{\mathrm{dir}, ab}$.
    pub direct_effect: f64,
    /// Direct pooled standard error.
    pub direct_se: f64,
    /// Back-calculated indirect estimate (`None` if no independent indirect evidence exists).
    pub indirect_effect: Option<f64>,
    /// Back-calculated indirect standard error.
    pub indirect_se: Option<f64>,
    /// Direct minus indirect discrepancy $\Delta_{ab}$.
    pub diff: Option<f64>,
    /// Standard error of $\Delta_{ab}$.
    pub diff_se: Option<f64>,
    /// Two-sided Wald $z$-statistic for local inconsistency.
    pub z_stat: Option<f64>,
    /// Two-sided normal $p$-value for local inconsistency.
    pub p_value: Option<f64>,
}

/// Complete fitted graph-theoretical Network Meta-Analysis result returned by [`NmaModel::fit`].
#[derive(Debug, Clone, PartialEq)]
pub struct NmaResult {
    /// Number of unique treatments $n$.
    pub n_treatments: usize,
    /// Number of studies $S$.
    pub n_studies: usize,
    /// Sorted unique treatment IDs corresponding to matrix rows/columns `0..n`.
    pub treatment_ids: Vec<usize>,
    /// Mean-centered nodal treatment potentials $\hat{\mu} \in \mathbb{R}^n$.
    pub potentials: Vec<f64>,
    /// Full $n \times n$ league table of pairwise estimates $\hat{\theta}_{ij} = \hat{\mu}_i - \hat{\mu}_j$.
    pub league_effects: Mat<f64>,
    /// Full $n \times n$ league table of pairwise standard errors $\mathrm{SE}_{ij}$.
    pub league_se: Mat<f64>,
    /// Rücker–Schwarzer P-scores $P_i \in \[0, 1\]$ aligned with `treatment_ids`.
    pub p_scores: Vec<f64>,
    /// Generalized DerSimonian–Laird heterogeneity variance $\hat{\tau}^2 \ge 0$ (`0.0` if fixed-effect).
    pub tau2: f64,
    /// Total network heterogeneity $Q_{\mathrm{total}}$.
    pub q_total: f64,
    /// Total heterogeneity degrees of freedom.
    pub df_total: usize,
    /// Upper-tail $\chi^2$ $p$-value for $Q_{\mathrm{total}}$ (`1.0` when `df_total == 0`).
    pub q_total_p_value: f64,
    /// Within-design heterogeneity $Q_{\mathrm{within}}$.
    pub q_within: f64,
    /// Within-design degrees of freedom.
    pub df_within: usize,
    /// Upper-tail $\chi^2$ $p$-value for $Q_{\mathrm{within}}$ (`1.0` when `df_within == 0`).
    pub q_within_p_value: f64,
    /// Between-design inconsistency $Q_{\mathrm{between}}$.
    pub q_between: f64,
    /// Between-design degrees of freedom.
    pub df_between: usize,
    /// Upper-tail $\chi^2$ $p$-value for $Q_{\mathrm{between}}$ (`1.0` when `df_between == 0`).
    pub q_between_p_value: f64,
    /// Network $I^2 = \max(0, (Q_{\mathrm{total}} - \mathrm{df}_{\mathrm{total}}) / Q_{\mathrm{total}})$ (`0.0` when `df_total == 0`).
    pub i2: f64,
    /// SIDE node-splitting table over all directly compared treatment pairs.
    pub net_split: Vec<NetSplitRow>,
    /// Whether random-effects (`true`) or common-effect (`false`) was fitted.
    pub random_effects: bool,
}

/// Internal canonical representation of one NMA study on local indices `0..p_s`.
struct ParsedNmaStudy {
    /// Sorted global node indices `0..n` participating in this study (length `p_s >= 2`).
    nodes: Vec<usize>,
    /// Ordered upper-triangular local pairs `(a, b)` with `0 <= a < b < p_s`.
    pairs: Vec<(usize, usize)>,
    /// Raw contrast vector $y^{(s)}$ aligned with `pairs` (where `y = mu_{nodes[a]} - mu_{nodes[b]}`).
    y_raw: Vec<f64>,
    /// Cycle-consistent projected contrasts $y_{\mathrm{cons}}^{(s)}$.
    y_cons: Vec<f64>,
    /// Pairwise variances (effective resistances) $R_{ab}^{(s)}(0) = \mathrm{SE}_{ab}^2$.
    r0: Vec<f64>,
}

/// Compute Moore–Penrose pseudoinverse $L^+$ of a connected $d \times d$ graph Laplacian $L$
/// via condition-optimal shifted SPD Cholesky ($L + \frac{\bar{d}}{d} J$).
fn laplacian_pinv(lap: MatRef<'_, f64>, context: &str) -> SoResult<Mat<f64>> {
    let d = lap.nrows();
    let mut tr = NeumaierSum::new();
    for i in 0..d {
        tr.add(lap[(i, i)]);
    }
    let d_bar = tr.sum() / (d as f64);
    if !d_bar.is_finite() || d_bar <= 0.0 {
        return Err(SoError::SingularMatrix(format!(
            "{context}: Laplacian has non-positive trace"
        )));
    }
    let shift = d_bar / (d as f64);
    let shifted = Mat::from_fn(d, d, |i, j| lap[(i, j)] + shift);
    let chol = EquilibratedCholesky::factor_strict(shifted.as_ref(), context)?;
    let inv = chol.inverse()?;
    let offset = 1.0 / (d_bar * (d as f64));
    let mut raw = Mat::from_fn(d, d, |i, j| inv[(i, j)] - offset);
    // Re-center symmetrically by Q_d = I - (1/d) J_d for machine-precision nullspace orthogonality.
    let inv_d = 1.0 / (d as f64);
    let mut row_means = vec![0.0_f64; d];
    let mut grand = NeumaierSum::new();
    for (i, rm) in row_means.iter_mut().enumerate() {
        let mut s = NeumaierSum::new();
        for j in 0..d {
            s.add(raw[(i, j)]);
        }
        *rm = s.sum() * inv_d;
        grand.add(*rm);
    }
    let g_mean = grand.sum() * inv_d;
    for i in 0..d {
        for j in 0..d {
            raw[(i, j)] = raw[(i, j)] - row_means[i] - row_means[j] + g_mean;
        }
    }
    symmetrize(&mut raw)?;
    Ok(raw)
}

/// Compute Rücker–Schwarzer study edge weights $w^{(s)}(\tau^2)$ and local Laplacian
/// $L_s(\tau^2) \in \mathbb{R}^{p_s \times p_s}$ plus $L_s^+(\tau^2)$.
fn study_laplacian_and_weights(
    study: &ParsedNmaStudy,
    tau2: f64,
) -> SoResult<(Vec<f64>, Mat<f64>, Mat<f64>)> {
    let ps = study.nodes.len();
    if ps == 2 {
        let r = study.r0[0] + tau2;
        let w = 1.0 / r;
        let mut lap = Mat::<f64>::zeros(2, 2);
        lap[(0, 0)] = w;
        lap[(1, 1)] = w;
        lap[(0, 1)] = -w;
        lap[(1, 0)] = -w;
        let mut pinv = Mat::<f64>::zeros(2, 2);
        let q = 0.25 * r;
        pinv[(0, 0)] = q;
        pinv[(1, 1)] = q;
        pinv[(0, 1)] = -q;
        pinv[(1, 0)] = -q;
        return Ok((vec![w], lap, pinv));
    }

    // Build resistance matrix R(tau2) with R_{ab} = r0_{ab} + tau2 for a != b, 0 on diagonal.
    let mut r_mat = Mat::<f64>::zeros(ps, ps);
    for (idx, &(a, b)) in study.pairs.iter().enumerate() {
        let val = study.r0[idx] + tau2;
        r_mat[(a, b)] = val;
        r_mat[(b, a)] = val;
    }

    // L_s^+ = -0.5 * Q_s * R * Q_s.
    let inv_p = 1.0 / (ps as f64);
    let mut row_means = vec![0.0_f64; ps];
    let mut grand = NeumaierSum::new();
    for (i, rm) in row_means.iter_mut().enumerate() {
        let mut s = NeumaierSum::new();
        for j in 0..ps {
            s.add(r_mat[(i, j)]);
        }
        *rm = s.sum() * inv_p;
        grand.add(*rm);
    }
    let g_mean = grand.sum() * inv_p;
    let mut l_pinv = Mat::from_fn(ps, ps, |i, j| {
        -0.5 * (r_mat[(i, j)] - row_means[i] - row_means[j] + g_mean)
    });
    symmetrize(&mut l_pinv)?;

    // Recover L_s = (L_s^+ + (c_bar / p_s) J)^{-1} - (1 / (c_bar * p_s)) J.
    let lap = laplacian_pinv(l_pinv.as_ref(), "NmaModel multi-arm study Laplacian")?;
    let mut weights = Vec::with_capacity(study.pairs.len());
    for &(a, b) in &study.pairs {
        weights.push(-lap[(a, b)]);
    }
    Ok((weights, lap, l_pinv))
}

/// Evaluate quadratic form $(y - B\mu)^\top W (y - B\mu)$ for one study given global potentials `mu`.
fn study_quadratic_form(study: &ParsedNmaStudy, weights: &[f64], mu_global: &[f64]) -> f64 {
    let mut acc = NeumaierSum::new();
    for (idx, &(a, b)) in study.pairs.iter().enumerate() {
        let pred = mu_global[study.nodes[a]] - mu_global[study.nodes[b]];
        let d = study.y_cons[idx] - pred;
        acc.add(weights[idx] * d * d);
    }
    acc.sum()
}

/// Network Laplacian, its Moore–Penrose pseudoinverse, nodal potentials, and per-study weights.
type NetworkTau2Solution = (Mat<f64>, Mat<f64>, Vec<f64>, Vec<Vec<f64>>);

/// Assemble full network Laplacian, solve potentials $\hat{\mu}(\tau^2)$, and return `(L, L^+, mu, per_study_weights)`.
fn solve_network_at_tau2(
    n: usize,
    studies: &[ParsedNmaStudy],
    tau2: f64,
) -> SoResult<NetworkTau2Solution> {
    let mut lap = Mat::<f64>::zeros(n, n);
    let mut rhs = vec![0.0_f64; n];
    let mut all_weights = Vec::with_capacity(studies.len());

    for study in studies {
        let (w_s, l_s, _) = study_laplacian_and_weights(study, tau2)?;
        let ps = study.nodes.len();
        for a in 0..ps {
            let ga = study.nodes[a];
            for b in 0..ps {
                let gb = study.nodes[b];
                lap[(ga, gb)] += l_s[(a, b)];
            }
        }
        for (idx, &(a, b)) in study.pairs.iter().enumerate() {
            let ga = study.nodes[a];
            let gb = study.nodes[b];
            let wy = w_s[idx] * study.y_cons[idx];
            rhs[ga] += wy;
            rhs[gb] -= wy;
        }
        all_weights.push(w_s);
    }
    symmetrize(&mut lap)?;
    let l_pinv = laplacian_pinv(lap.as_ref(), "NmaModel network Laplacian")?;
    let mu = mat_vec_mul(l_pinv.as_ref(), &rhs)?;
    Ok((lap, l_pinv, mu, all_weights))
}

/// Rücker (2012) & Rücker–Schwarzer (2014, 2015) graph-theoretical Network Meta-Analysis
/// (`netmeta` parity).
#[derive(Debug, Clone, Copy, Default)]
pub struct NmaModel;

impl NmaModel {
    /// Fit a common-effect or random-effects graph-theoretical network meta-analysis.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `studies` is empty,
    /// [`SoError::InvalidInput`] if any study has invalid contrasts, missing multi-arm pairs,
    /// cycle inconsistency exceeding `config.tol_multiarm`, non-positive standard errors,
    /// invalid `alpha`, or a disconnected treatment network, or [`SoError::NonFiniteInput`]
    /// on non-finite values.
    pub fn fit(studies: &[NmaStudy], config: &NmaConfig) -> SoResult<NmaResult> {
        if studies.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: "NmaModel::fit".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        validate_alpha("alpha", config.alpha)?;
        validate_positive("tol_multiarm", config.tol_multiarm)?;

        // Collect all unique treatment IDs and map to 0..n.
        let mut treat_set = BTreeSet::new();
        for (s_idx, study) in studies.iter().enumerate() {
            if study.contrasts.is_empty() {
                return Err(SoError::InvalidInput(format!(
                    "NmaModel::fit: study[{s_idx}] has no contrasts"
                )));
            }
            for c in &study.contrasts {
                if c.treat_1 == c.treat_2 {
                    return Err(SoError::InvalidInput(format!(
                        "NmaModel::fit: study[{s_idx}] contains self-comparison for treatment {}",
                        c.treat_1
                    )));
                }
                if !c.effect.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "effect".to_owned(),
                        index: s_idx,
                    });
                }
                validate_positive("std_error", c.std_error)?;
                treat_set.insert(c.treat_1);
                treat_set.insert(c.treat_2);
            }
        }
        let treatment_ids: Vec<usize> = treat_set.into_iter().collect();
        let n = treatment_ids.len();
        if n < 2 {
            return Err(SoError::InsufficientObservations {
                context: "NmaModel::fit (treatments)".to_owned(),
                required: 2,
                actual: n,
            });
        }
        let id_to_idx: BTreeMap<usize, usize> = treatment_ids
            .iter()
            .enumerate()
            .map(|(idx, &tid)| (tid, idx))
            .collect();

        // Parse and validate each study, verify completeness of multi-arm pairs and consistency.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut parsed = Vec::with_capacity(studies.len());

        for (s_idx, study) in studies.iter().enumerate() {
            let mut local_nodes_set = BTreeSet::new();
            for c in &study.contrasts {
                let Some(&i1) = id_to_idx.get(&c.treat_1) else {
                    return Err(SoError::InvalidInput("unknown treatment id".to_owned()));
                };
                let Some(&i2) = id_to_idx.get(&c.treat_2) else {
                    return Err(SoError::InvalidInput("unknown treatment id".to_owned()));
                };
                local_nodes_set.insert(i1);
                local_nodes_set.insert(i2);
            }
            let nodes: Vec<usize> = local_nodes_set.into_iter().collect();
            let ps = nodes.len();
            let expected_edges = ps * (ps - 1) / 2;
            if study.contrasts.len() != expected_edges {
                return Err(SoError::InvalidInput(format!(
                    "NmaModel::fit: study[{s_idx}] with {ps} arms must provide all {expected_edges} pairwise contrasts, got {}",
                    study.contrasts.len()
                )));
            }
            let local_map: BTreeMap<usize, usize> =
                nodes.iter().enumerate().map(|(li, &gn)| (gn, li)).collect();

            let mut pair_map: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();
            for c in &study.contrasts {
                let Some(&g1) = id_to_idx.get(&c.treat_1) else {
                    return Err(SoError::InvalidInput("unknown treatment id".to_owned()));
                };
                let Some(&g2) = id_to_idx.get(&c.treat_2) else {
                    return Err(SoError::InvalidInput("unknown treatment id".to_owned()));
                };
                let Some(&l1) = local_map.get(&g1) else {
                    return Err(SoError::InvalidInput("unknown local node".to_owned()));
                };
                let Some(&l2) = local_map.get(&g2) else {
                    return Err(SoError::InvalidInput("unknown local node".to_owned()));
                };
                let (a, b, eff) = if l1 < l2 {
                    (l1, l2, c.effect)
                } else {
                    (l2, l1, -c.effect)
                };
                if pair_map
                    .insert((a, b), (eff, c.std_error * c.std_error))
                    .is_some()
                {
                    return Err(SoError::InvalidInput(format!(
                        "NmaModel::fit: study[{s_idx}] contains duplicate pair ({}, {})",
                        c.treat_1, c.treat_2
                    )));
                }
                adj[g1].push(g2);
                adj[g2].push(g1);
            }
            if pair_map.len() != expected_edges {
                return Err(SoError::InvalidInput(format!(
                    "NmaModel::fit: study[{s_idx}] missing pairwise contrasts for {ps}-arm study"
                )));
            }

            let mut pairs = Vec::with_capacity(expected_edges);
            let mut y_raw = Vec::with_capacity(expected_edges);
            let mut r0 = Vec::with_capacity(expected_edges);
            for ((a, b), (eff, var)) in pair_map {
                pairs.push((a, b));
                y_raw.push(eff);
                r0.push(var);
            }

            let mut ps_study = ParsedNmaStudy {
                nodes,
                pairs,
                y_raw: y_raw.clone(),
                y_cons: y_raw,
                r0,
            };

            // For multi-arm studies (p_s >= 3), project onto cycle-consistent cut space and check tol.
            if ps >= 3 {
                let (w0, _, l_pinv_s) = study_laplacian_and_weights(&ps_study, 0.0)?;
                let mut b_tw_y = vec![0.0_f64; ps];
                for (idx, &(a, b)) in ps_study.pairs.iter().enumerate() {
                    let wy = w0[idx] * ps_study.y_raw[idx];
                    b_tw_y[a] += wy;
                    b_tw_y[b] -= wy;
                }
                let pot_s = mat_vec_mul(l_pinv_s.as_ref(), &b_tw_y)?;
                let mut max_incons = 0.0_f64;
                for (idx, &(a, b)) in ps_study.pairs.iter().enumerate() {
                    let cons = pot_s[a] - pot_s[b];
                    max_incons = max_incons.max((ps_study.y_raw[idx] - cons).abs());
                    ps_study.y_cons[idx] = cons;
                }
                if max_incons > config.tol_multiarm {
                    return Err(SoError::InvalidInput(format!(
                        "NmaModel::fit: study[{s_idx}] multi-arm contrasts violate cycle consistency (max diff = {max_incons:.3e} > tol = {:.3e})",
                        config.tol_multiarm
                    )));
                }
            }
            parsed.push(ps_study);
        }

        // O(n + M) BFS connectivity verification.
        let mut visited = vec![false; n];
        let mut queue = VecDeque::new();
        visited[0] = true;
        queue.push_back(0usize);
        let mut seen_count = 1usize;
        while let Some(u) = queue.pop_front() {
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    seen_count += 1;
                    queue.push_back(v);
                }
            }
        }
        if seen_count != n {
            return Err(SoError::InvalidInput(format!(
                "NmaModel::fit: treatment network is disconnected ({seen_count} of {n} treatments reachable)"
            )));
        }

        // Step 1-2 at tau^2 = 0 (common-effect solution and heterogeneity decomposition).
        let (lap_0, l_pinv_0, mu_0, w_0_all) = solve_network_at_tau2(n, &parsed, 0.0)?;

        let mut q_total_acc = NeumaierSum::new();
        let mut sum_df_s = 0usize;
        for (study, w_s) in parsed.iter().zip(w_0_all.iter()) {
            q_total_acc.add(study_quadratic_form(study, w_s, &mu_0));
            sum_df_s += study.nodes.len() - 1;
        }
        let q_total = q_total_acc.sum().max(0.0);
        let df_total = sum_df_s.saturating_sub(n - 1);

        // Design-level Q_within and Q_between decomposition.
        let mut designs: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
        for (s_idx, study) in parsed.iter().enumerate() {
            designs.entry(study.nodes.clone()).or_default().push(s_idx);
        }
        let mut q_within_acc = NeumaierSum::new();
        let mut q_between_acc = NeumaierSum::new();
        let mut df_within = 0usize;

        for (d_nodes, s_indices) in &designs {
            let pd = d_nodes.len();
            let mut l_d = Mat::<f64>::zeros(pd, pd);
            let mut rhs_d = vec![0.0_f64; pd];
            for &s_idx in s_indices {
                let study = &parsed[s_idx];
                let w_s = &w_0_all[s_idx];
                for (e_idx, &(a, b)) in study.pairs.iter().enumerate() {
                    let w = w_s[e_idx];
                    l_d[(a, a)] += w;
                    l_d[(b, b)] += w;
                    l_d[(a, b)] -= w;
                    l_d[(b, a)] -= w;
                    let wy = w * study.y_cons[e_idx];
                    rhs_d[a] += wy;
                    rhs_d[b] -= wy;
                }
            }
            symmetrize(&mut l_d)?;
            let l_d_pinv = laplacian_pinv(l_d.as_ref(), "NmaModel design Laplacian")?;
            let mu_d = mat_vec_mul(l_d_pinv.as_ref(), &rhs_d)?;

            // Q_within across studies sharing design d.
            if s_indices.len() > 1 {
                df_within += (s_indices.len() - 1) * (pd - 1);
                for &s_idx in s_indices {
                    let study = &parsed[s_idx];
                    let w_s = &w_0_all[s_idx];
                    for (e_idx, &(a, b)) in study.pairs.iter().enumerate() {
                        let pred_d = mu_d[a] - mu_d[b];
                        let diff = study.y_cons[e_idx] - pred_d;
                        q_within_acc.add(w_s[e_idx] * diff * diff);
                    }
                }
            }

            // Q_between: (mu_d - mu_0[T_d])^T L_d (mu_d - mu_0[T_d]).
            let mut delta = Vec::with_capacity(pd);
            for (local_i, &gn) in d_nodes.iter().enumerate() {
                delta.push(mu_d[local_i] - mu_0[gn]);
            }
            let l_delta = mat_vec_mul(l_d.as_ref(), &delta)?;
            for i in 0..pd {
                q_between_acc.add(delta[i] * l_delta[i]);
            }
        }

        let q_within = q_within_acc.sum().max(0.0);
        let q_between = q_between_acc.sum().max(0.0);
        let df_between = df_total.saturating_sub(df_within);

        // Generalized DerSimonian-Laird scaling constant c_NMA (with spanning-tree guard!).
        let mut tr_l0 = NeumaierSum::new();
        for i in 0..n {
            tr_l0.add(lap_0[(i, i)]);
        }
        let mut sum_ls_sq = Mat::<f64>::zeros(n, n);
        for (study, w_s) in parsed.iter().zip(w_0_all.iter()) {
            let ps = study.nodes.len();
            let mut l_s = Mat::<f64>::zeros(ps, ps);
            for (e_idx, &(a, b)) in study.pairs.iter().enumerate() {
                let w = w_s[e_idx];
                l_s[(a, a)] += w;
                l_s[(b, b)] += w;
                l_s[(a, b)] -= w;
                l_s[(b, a)] -= w;
            }
            let l_s_sq = mat_mul(l_s.as_ref(), l_s.as_ref())?;
            for a in 0..ps {
                let ga = study.nodes[a];
                for b in 0..ps {
                    let gb = study.nodes[b];
                    sum_ls_sq[(ga, gb)] += l_s_sq[(a, b)];
                }
            }
        }
        let c_nma = 0.5 * tr_l0.sum() - 0.5 * trace_product(l_pinv_0.as_ref(), sum_ls_sq.as_ref());
        let tau2_dl = if df_total == 0 || c_nma <= 1e-12 {
            0.0
        } else {
            ((q_total - (df_total as f64)) / c_nma).max(0.0)
        };

        let tau2 = if config.random_effects { tau2_dl } else { 0.0 };

        // Final potentials and covariance at chosen tau2.
        let (_, l_pinv, potentials, _) = if tau2 == 0.0 {
            (lap_0, l_pinv_0, mu_0, w_0_all)
        } else {
            solve_network_at_tau2(n, &parsed, tau2)?
        };

        let mut league_effects = Mat::<f64>::zeros(n, n);
        let mut league_se = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    league_effects[(i, j)] = 0.0;
                    league_se[(i, j)] = 0.0;
                } else {
                    league_effects[(i, j)] = potentials[i] - potentials[j];
                    let v_ij = (l_pinv[(i, i)] + l_pinv[(j, j)] - 2.0 * l_pinv[(i, j)]).max(0.0);
                    league_se[(i, j)] = v_ij.sqrt();
                }
            }
        }

        // Rücker-Schwarzer P-scores.
        let sgn = match config.small_values {
            NmaSmallValues::Desirable => -1.0,
            NmaSmallValues::Undesirable => 1.0,
        };
        let mut p_scores = Vec::with_capacity(n);
        let denom_p = (n - 1) as f64;
        for i in 0..n {
            let mut acc = NeumaierSum::new();
            for j in 0..n {
                if i == j {
                    continue;
                }
                let se_ij = league_se[(i, j)];
                let prob = if se_ij > 0.0 {
                    norm_cdf((sgn * league_effects[(i, j)]) / se_ij)
                } else if sgn * league_effects[(i, j)] > 0.0 {
                    1.0
                } else if sgn * league_effects[(i, j)] < 0.0 {
                    0.0
                } else {
                    0.5
                };
                acc.add(prob);
            }
            p_scores.push((acc.sum() / denom_p).clamp(0.0, 1.0));
        }

        // SIDE Node-Splitting over all directly compared pairs (a < b).
        let mut direct_accum: BTreeMap<(usize, usize), (usize, NeumaierSum, NeumaierSum)> =
            BTreeMap::new();
        for study in &parsed {
            for (e_idx, &(la, lb)) in study.pairs.iter().enumerate() {
                let ga = study.nodes[la];
                let gb = study.nodes[lb];
                let r_ab = study.r0[e_idx] + tau2;
                let w_ab = 1.0 / r_ab;
                let entry = direct_accum
                    .entry((ga, gb))
                    .or_insert_with(|| (0, NeumaierSum::new(), NeumaierSum::new()));
                entry.0 += 1;
                entry.1.add(w_ab);
                entry.2.add(w_ab * study.y_cons[e_idx]);
            }
        }

        let mut net_split = Vec::with_capacity(direct_accum.len());
        for ((ga, gb), (k_dir, w_dir_sum, wy_dir_sum)) in direct_accum {
            let w_dir = w_dir_sum.sum();
            let v_dir = 1.0 / w_dir;
            let direct_effect = v_dir * wy_dir_sum.sum();
            let direct_se = v_dir.sqrt();
            let nma_effect = league_effects[(ga, gb)];
            let nma_se = league_se[(ga, gb)];
            let v_nma = nma_se * nma_se;
            let p_ab = (v_nma / v_dir).clamp(0.0, 1.0);

            let (indirect_effect, indirect_se, diff, diff_se, z_stat, p_value) =
                if 1.0 - p_ab <= 1e-10 {
                    (None, None, None, None, None, None)
                } else {
                    let ind_eff = (nma_effect - p_ab * direct_effect) / (1.0 - p_ab);
                    let v_ind = v_nma / (1.0 - p_ab);
                    let ind_se = v_ind.max(0.0).sqrt();
                    let d = direct_effect - ind_eff;
                    let d_se = (v_dir + v_ind).max(0.0).sqrt();
                    let z = if d_se > 0.0 {
                        d / d_se
                    } else if d == 0.0 {
                        0.0
                    } else {
                        f64::INFINITY.copysign(d)
                    };
                    let pv = if z.is_finite() {
                        (2.0 * norm_sf(z.abs())).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    (
                        Some(ind_eff),
                        Some(ind_se),
                        Some(d),
                        Some(d_se),
                        Some(z),
                        Some(pv),
                    )
                };

            net_split.push(NetSplitRow {
                treat_1: treatment_ids[ga],
                treat_2: treatment_ids[gb],
                k_direct: k_dir,
                direct_proportion: p_ab,
                nma_effect,
                nma_se,
                direct_effect,
                direct_se,
                indirect_effect,
                indirect_se,
                diff,
                diff_se,
                z_stat,
                p_value,
            });
        }

        let q_total_p_value = if df_total > 0 {
            ChiSquared::new(df_total as f64)?
                .sf(q_total)
                .clamp(0.0, 1.0)
        } else {
            1.0
        };
        let q_within_p_value = if df_within > 0 {
            ChiSquared::new(df_within as f64)?
                .sf(q_within)
                .clamp(0.0, 1.0)
        } else {
            1.0
        };
        let q_between_p_value = if df_between > 0 {
            ChiSquared::new(df_between as f64)?
                .sf(q_between)
                .clamp(0.0, 1.0)
        } else {
            1.0
        };
        let i2 = if df_total > 0 && q_total > (df_total as f64) {
            ((q_total - (df_total as f64)) / q_total).clamp(0.0, 1.0)
        } else {
            0.0
        };

        Ok(NmaResult {
            n_treatments: n,
            n_studies: studies.len(),
            treatment_ids,
            potentials,
            league_effects,
            league_se,
            p_scores,
            tau2,
            q_total,
            df_total,
            q_total_p_value,
            q_within,
            df_within,
            q_within_p_value,
            q_between,
            df_between,
            q_between_p_value,
            i2,
            net_split,
            random_effects: config.random_effects,
        })
    }
}
