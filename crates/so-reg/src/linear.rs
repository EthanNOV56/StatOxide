//! Rank-revealing linear regression models: OLS, WLS, GLS, GLSAR (Prais–Winsten /
//! Cochrane–Orcutt), Restricted Least Squares, Rolling OLS, and Recursive Least Squares
//! (Brown–Durbin–Evans CUSUM).
//!
//! All estimators preserve full rank-revealing accuracy via [`so_linalg::ColPivQrSolver`] on
//! ill-conditioned or rank-deficient designs (achieving 10–12 digit parity on NIST StRD Longley,
//! Wampler, and Filip), while accelerating well-conditioned tall-skinny problems ($n \ge 4 p$)
//! through a strictly condition-guarded, diagonally equilibrated Cholesky fast path with
//! iterative refinement.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    ColumnView, ConfInt, HypothesisTest, MissingPolicy, SoError, SoResult, SummaryTable, TableView,
    VcovKind, validate_finite_slice, validate_positive,
};
use so_dist::{ContinuousDist, FisherF, StudentT};
use so_formula::{Factor, Formula, FormulaEncoding};
use so_infer::{
    BootstrapEstimate, BootstrapJointEstimate, Estimate, ResamplingPlan, ResamplingScheme, Rows,
    collect_bootstrap_outcomes,
};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, SvdSolver, accurate_mean_and_residuals,
    col_ref_from_slice, col_to_vec, dd_add_with_err, gram_xtx, l2_norm, mat_mul, mat_mul_t,
    mat_vec_mul, mean_estimate_parts, two_sum, validate_finite_mat,
};
use so_special::{NeumaierSum, norm_isf};

use crate::utils::{
    CoefTableInput, HALF_LN_2PI, build_summary_table, factor_equilibrated_qr_mat,
    has_constant_column, quad_form, resolve_col_names, serde_mat, serde_opt_mat,
    std_errors_from_vcov, symmetrize, t_inference, validate_xy, wald_linear_test,
};
use crate::vcov::{ClusterSpec, VcovRequest, compute_sandwich_vcov, leverage_adjusted_scores};

/// Point predictions paired with $(1 - \alpha)$ mean confidence intervals and
/// new-observation prediction intervals, returned by [`LinearFit::predict_with_intervals`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearPrediction {
    /// Point predictions $\hat{y}_{\text{new}} = X_{\text{new}} \hat{\beta}$.
    pub mean: Vec<f64>,
    /// Standard errors of the conditional mean $\sqrt{x_i^\top \hat{V} x_i}$.
    pub se_mean: Vec<f64>,
    /// Lower $(1 - \alpha)$ confidence bounds for the conditional mean.
    pub ci_lower: Vec<f64>,
    /// Upper $(1 - \alpha)$ confidence bounds for the conditional mean.
    pub ci_upper: Vec<f64>,
    /// Standard errors for a new observation $\sqrt{\hat{\sigma}^2 + x_i^\top \hat{V} x_i}$.
    pub se_obs: Vec<f64>,
    /// Lower $(1 - \alpha)$ prediction bounds for a new observation.
    pub pi_lower: Vec<f64>,
    /// Upper $(1 - \alpha)$ prediction bounds for a new observation.
    pub pi_upper: Vec<f64>,
}

/// Fitted linear regression result returned by [`OlsModel`], [`WlsModel`], and [`GlsModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearFit {
    /// Estimated regression coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Parameter covariance matrix $\widehat{\operatorname{Cov}}(\hat{\beta}) \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Active covariance estimator specification.
    pub vcov_kind: VcovKind,
    /// Parameter standard errors $\sqrt{\operatorname{diag}(\text{vcov})}$.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics $\hat{\beta}_j / \widehat{\operatorname{SE}}_j$.
    pub t_values: Vec<f64>,
    /// Two-sided $t$-test p-values with `df_resid` degrees of freedom.
    pub p_values: Vec<f64>,
    /// Confidence intervals at the configured significance level (default 95%).
    pub conf_int: Vec<ConfInt>,
    /// In-sample fitted values $\hat{y} = X \hat{\beta}$.
    pub fitted: Vec<f64>,
    /// In-sample residuals $e = y - \hat{y}$.
    pub residuals: Vec<f64>,
    /// Leverage diagonal $h_{ii}$ of the (weighted/whitened) projection hat matrix.
    pub hat_diag: Vec<f64>,
    /// Cook's distance influence measure $D_i$ for each observation.
    pub cooks_distance: Vec<f64>,
    /// Belsley–Kuh–Welsch DFFITS influence statistic for each observation.
    pub dffits: Vec<f64>,
    /// Externally studentized (deleted) residuals $t_i^*$.
    pub studentized_residuals: Vec<f64>,
    /// Variance Inflation Factors (VIF) per predictor (`1.0` for constant intercept column).
    pub vif: Vec<f64>,
    /// Residual sum of squares (weighted for WLS, whitened for GLS).
    pub rss: f64,
    /// Total sum of squares (centered if intercept present, uncentered otherwise).
    pub tss: f64,
    /// Explained sum of squares $\text{TSS} - \text{RSS}$.
    pub ess: f64,
    /// Coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Adjusted $R^2$.
    pub adj_r_squared: f64,
    /// Overall model $F$-statistic.
    pub f_statistic: f64,
    /// Overall model $F$-test p-value.
    pub f_p_value: f64,
    /// Profile Gaussian log-likelihood (matching `statsmodels` convention).
    pub log_likelihood: f64,
    /// Akaike Information Criterion $\text{AIC} = -2 \ell + 2 r$.
    pub aic: f64,
    /// Bayesian Information Criterion $\text{BIC} = -2 \ell + r \ln n$.
    pub bic: f64,
    /// Residual standard error $\hat{\sigma} = \sqrt{\text{RSS} / \text{df\_resid}}$.
    pub sigma: f64,
    /// Model degrees of freedom (`rank - 1` with intercept, `rank` without intercept).
    pub df_model: f64,
    /// Residual degrees of freedom `n_obs - rank`.
    pub df_resid: f64,
    /// Numerical rank of the design matrix detected by column-pivoted QR.
    pub rank: usize,
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Predictor column names.
    pub col_names: Vec<String>,
    /// Fitted formula encoding when constructed via `fit_formula`.
    pub encoding: Option<FormulaEncoding>,
    /// Bread matrix $(X^\top X)^+$ or $(X^\top W X)^+$ retained for instant `with_vcov`.
    #[serde(with = "serde_mat")]
    xtx_pinv: Mat<f64>,
    /// Optional WLS observation weights retained for `with_vcov`.
    weights: Option<Vec<f64>>,
    /// Precomputed whitened score matrix $X_w \odot e_w$ retained for GLS / GLSAR so
    /// `with_vcov` evaluates exact whitened sandwich covariances matching `statsmodels.GLS`.
    #[serde(default, with = "serde_opt_mat")]
    whitened_scores: Option<Mat<f64>>,
    /// Significance level for confidence intervals (default `0.05`).
    alpha: f64,
}

impl LinearFit {
    /// Recompute covariance matrix, standard errors, $t$-values, $p$-values, and confidence
    /// intervals using an alternative robust/HAC/cluster covariance request without refitting.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x` dimensions mismatch or covariance computation fails.
    pub fn with_vcov(&self, x: MatRef<'_, f64>, req: &VcovRequest<'_>) -> SoResult<Self> {
        let n = x.nrows();
        let p = x.ncols();
        if n != self.n_obs || p != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "LinearFit::with_vcov design matrix".to_owned(),
                expected: self.n_obs,
                actual: n,
            });
        }
        validate_finite_mat("x", x)?;

        let mut req_eff = req.clone();
        if req_eff.hat_diag.is_none() {
            req_eff.hat_diag = Some(&self.hat_diag);
        }
        if req_eff.sigma2.is_none() {
            req_eff.sigma2 = Some(self.sigma * self.sigma);
        }
        if req_eff.df_resid <= 0.0 {
            req_eff.df_resid = self.df_resid;
        }
        let scores_storage;
        let scores_ref = if let Some(ws) = &self.whitened_scores {
            ws.as_ref()
        } else if self.weights.is_none()
            && matches!(req.kind, VcovKind::HC2 | VcovKind::HC3 | VcovKind::HC4)
        {
            if self.residuals.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "LinearFit::with_vcov residuals".to_owned(),
                    expected: n,
                    actual: self.residuals.len(),
                });
            }
            scores_storage =
                leverage_adjusted_scores(n, p, &req_eff, |i, j| x[(i, j)] * self.residuals[i])?;
            // Already adjusted for leverage. HC0 contracts these scores as supplied.
            req_eff.kind = VcovKind::HC0;
            scores_storage.as_ref()
        } else {
            scores_storage = Mat::from_fn(n, p, |i, j| {
                let wi = self.weights.as_ref().map_or(1.0, |w| w[i]);
                wi * x[(i, j)] * self.residuals[i]
            });
            scores_storage.as_ref()
        };

        let has_zero_weight = self.weights.as_ref().is_some_and(|w| w.contains(&0.0));
        let slice_active = has_zero_weight && !matches!(req.kind, VcovKind::HAC { .. });

        let vcov = if slice_active {
            let weights = self.weights.as_deref().unwrap_or(&[]);
            let active: Vec<usize> = weights
                .iter()
                .enumerate()
                .filter_map(|(i, &wi)| (wi > 0.0).then_some(i))
                .collect();
            let n_act = active.len();
            let active_scores = Mat::from_fn(n_act, p, |r, j| scores_ref[(active[r], j)]);
            let hat_src = req.hat_diag.unwrap_or(&self.hat_diag);
            let active_hat: Vec<f64> = active.iter().map(|&i| hat_src[i]).collect();
            let active_weights: Option<Vec<f64>> = req
                .weights
                .map(|rw| active.iter().map(|&i| rw[i]).collect());
            let mut active_c1: Vec<usize> = Vec::new();
            let mut active_cm: Vec<Vec<usize>> = Vec::new();
            let mut active_tids: Vec<usize> = Vec::new();
            let mut active_dk_lags: Option<usize> = None;
            let cluster_tag = match &req.cluster {
                Some(ClusterSpec::OneWay(c)) => {
                    active_c1 = active.iter().map(|&i| c[i]).collect();
                    1u8
                }
                Some(ClusterSpec::MultiWay(ways)) => {
                    active_cm = ways
                        .iter()
                        .map(|w| active.iter().map(|&i| w[i]).collect())
                        .collect();
                    2u8
                }
                Some(ClusterSpec::DriscollKraay { time_ids, lags }) => {
                    active_tids = active.iter().map(|&i| time_ids[i]).collect();
                    active_dk_lags = *lags;
                    3u8
                }
                None => 0u8,
            };
            let active_cm_refs: Vec<&[usize]> = active_cm.iter().map(Vec::as_slice).collect();
            let mut req_act = VcovRequest {
                kind: req.kind,
                cluster: match cluster_tag {
                    1 => Some(ClusterSpec::OneWay(&active_c1)),
                    2 => Some(ClusterSpec::MultiWay(active_cm_refs)),
                    3 => Some(ClusterSpec::DriscollKraay {
                        time_ids: &active_tids,
                        lags: active_dk_lags,
                    }),
                    _ => None,
                },
                hat_diag: Some(&active_hat),
                weights: active_weights.as_deref(),
                df_resid: if req.df_resid <= 0.0 {
                    self.df_resid
                } else {
                    req.df_resid
                },
                sigma2: req.sigma2.or(Some(self.sigma * self.sigma)),
                clip_psd: req.clip_psd,
            };
            if req_act.df_resid <= 0.0 {
                req_act.df_resid = self.df_resid;
            }
            compute_sandwich_vcov(self.xtx_pinv.as_ref(), active_scores.as_ref(), &req_act)?
        } else {
            compute_sandwich_vcov(self.xtx_pinv.as_ref(), scores_ref, &req_eff)?
        };
        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (t_values, p_values, conf_int) =
            t_inference(&self.coefficients, &std_errors, self.df_resid, self.alpha)?;

        let mut updated = self.clone();
        updated.vcov = vcov;
        updated.vcov_kind = req.kind;
        updated.std_errors = std_errors;
        updated.t_values = t_values;
        updated.p_values = p_values;
        updated.conf_int = conf_int;
        Ok(updated)
    }

    /// Predict responses $\hat{y}_{\text{new}} = X_{\text{new}} \hat{\beta}$ on a new design matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] if `x_new` is invalid.
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let p = self.coefficients.len();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "LinearFit::predict columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        mat_vec_mul(x_new, &self.coefficients)
    }

    /// Predict responses along with $(1 - \alpha)$ mean confidence intervals and new-observation
    /// prediction intervals (matching `statsmodels` `get_prediction().summary_frame(alpha)` and
    /// R `predict.lm(..., interval = "confidence" | "prediction")`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x_new.ncols() != p`,
    /// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`] if
    /// `alpha` is outside `(0, 1)`.
    pub fn predict_with_intervals(
        &self,
        x_new: MatRef<'_, f64>,
        alpha: f64,
    ) -> SoResult<LinearPrediction> {
        let p = self.coefficients.len();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "LinearFit::predict_with_intervals columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "LinearFit::predict_with_intervals requires alpha in (0, 1), got {alpha}"
            )));
        }

        let m = x_new.nrows();
        let mean = mat_vec_mul(x_new, &self.coefficients)?;
        let crit = if self.df_resid.is_finite() && self.df_resid > 0.0 {
            StudentT::new(self.df_resid)?.isf(0.5 * alpha)
        } else {
            norm_isf(0.5 * alpha)
        };
        let sigma2 = self.sigma * self.sigma;

        let mut se_mean = Vec::with_capacity(m);
        let mut ci_lower = Vec::with_capacity(m);
        let mut ci_upper = Vec::with_capacity(m);
        let mut se_obs = Vec::with_capacity(m);
        let mut pi_lower = Vec::with_capacity(m);
        let mut pi_upper = Vec::with_capacity(m);
        let mut row = vec![0.0_f64; p];

        for (i, &mu_i) in mean.iter().enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = x_new[(i, j)];
            }
            let var_m = quad_form(&row, self.vcov.as_ref()).max(0.0);
            let sm = var_m.sqrt();
            let so = (sigma2 + var_m).max(0.0).sqrt();
            se_mean.push(sm);
            ci_lower.push(mu_i - crit * sm);
            ci_upper.push(mu_i + crit * sm);
            se_obs.push(so);
            pi_lower.push(mu_i - crit * so);
            pi_upper.push(mu_i + crit * so);
        }

        Ok(LinearPrediction {
            mean,
            se_mean,
            ci_lower,
            ci_upper,
            se_obs,
            pi_lower,
            pi_upper,
        })
    }

    /// Borrow the stored bread matrix $(X^\top X)^+$ (or $(X^\top W X)^+$) for internal diagnostics.
    pub(crate) fn xtx_pinv(&self) -> MatRef<'_, f64> {
        self.xtx_pinv.as_ref()
    }

    /// Borrow optional WLS weights for internal influence diagnostics.
    pub(crate) fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    /// Predict responses on a new [`TableView`] using the stored [`FormulaEncoding`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] if this model was not fit via a formula, or
    /// propagates encoding/prediction errors.
    pub fn predict_table(&self, table: &TableView<'_>) -> SoResult<Vec<f64>> {
        let enc = self.encoding.as_ref().ok_or_else(|| {
            SoError::UnsupportedOperation(
                "LinearFit::predict_table requires a model fit via `fit_formula`".to_owned(),
            )
        })?;
        let dm = enc.transform(table)?;
        self.predict(dm.x.as_ref())
    }

    /// Perform a linear Wald $F$-test for $H_0: R \beta = q$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if dimensions mismatch or $R V R^\top$ is singular.
    pub fn wald_test(&self, r: MatRef<'_, f64>, q: &[f64]) -> SoResult<HypothesisTest> {
        wald_linear_test(
            &self.coefficients,
            self.vcov.as_ref(),
            r,
            q,
            Some(self.df_resid),
        )
    }

    /// Construct a formatted, serializable [`SummaryTable`] of estimation results.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Rank".to_owned(), format!("{}", self.rank)),
            ("Df Residuals".to_owned(), format!("{:.0}", self.df_resid)),
            ("R-squared".to_owned(), format!("{:.4}", self.r_squared)),
            (
                "Adj. R-squared".to_owned(),
                format!("{:.4}", self.adj_r_squared),
            ),
            ("F-statistic".to_owned(), format!("{:.4}", self.f_statistic)),
            (
                "Prob (F-stat)".to_owned(),
                format!("{:.4e}", self.f_p_value),
            ),
            (
                "Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
            (
                "Residual Std. Err.".to_owned(),
                format!("{:.4}", self.sigma),
            ),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.t_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        let mut notes = vec![format!("Covariance estimator: {}", self.vcov_kind)];
        if self.rank < self.coefficients.len() {
            notes.push(format!(
                "Design matrix is rank-deficient (rank {} < {} columns); aliased coefficients set to 0.",
                self.rank,
                self.coefficients.len()
            ));
        }
        build_summary_table("Linear Regression Results", metadata, &coefs, notes)
    }
}

/// Exact per-column QR fallback for rank-deficient / collinear design matrices so that
/// every column participating in a linear dependence receives `f64::INFINITY` while
/// orthogonal independent columns retain exact finite VIFs.
fn compute_vif_collinear_qr(x: MatRef<'_, f64>, tss: &[f64]) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let mut vifs = Vec::with_capacity(p);
    for (target, &tss_t) in tss.iter().enumerate() {
        if tss_t <= 1e-24 {
            vifs.push(1.0);
            continue;
        }
        let x_other = Mat::from_fn(n, p - 1, |i, j| {
            let src = if j < target { j } else { j + 1 };
            x[(i, src)]
        });
        let y_t: Vec<f64> = (0..n).map(|i| x[(i, target)]).collect();
        let r2 = match ColPivQrSolver::factor(x_other.as_ref(), None)
            .and_then(|qr| qr.solve_ls(col_ref_from_slice(&y_t)))
        {
            Ok(beta_t) => {
                let b_vec = col_to_vec(beta_t.as_ref());
                let fit_t = mat_vec_mul(x_other.as_ref(), &b_vec)?;
                let rss_t: f64 = y_t
                    .iter()
                    .zip(fit_t.iter())
                    .map(|(&yi, &fi)| {
                        let d = yi - fi;
                        d * d
                    })
                    .sum();
                (1.0 - rss_t / tss_t).clamp(0.0, 1.0)
            }
            Err(_) => 1.0,
        };
        let om_r2 = 1.0 - r2;
        if om_r2 <= 1e-15 {
            vifs.push(f64::INFINITY);
        } else {
            vifs.push(1.0 / om_r2);
        }
    }
    Ok(vifs)
}

/// Convert a raw `TSS_j / RSS_j` ratio into a sanitized VIF value matching `1 / (1 - R_j^2)`.
#[inline]
fn finalize_vif_ratio(ratio: f64) -> f64 {
    if !ratio.is_finite() || ratio >= 1e15 {
        f64::INFINITY
    } else {
        ratio.max(1.0)
    }
}

/// Compute Variance Inflation Factors (VIF) for every column of `x`.
///
/// - **Fast $O(n p)$ path (full-rank OLS):** When `xtx_inv_full_rank` is supplied
///   ($(X^\top X)^{-1}$ already obtained from $R^{-1} R^{-\top}$), the exact
///   Schur-complement identity gives $\operatorname{RSS}(x_j \sim X_{-j}) = 1 / (X^\top X)^{-1}_{jj}$,
///   so $\operatorname{VIF}_j = S_{jj} \cdot (X^\top X)^{-1}_{jj}$ for every non-constant column
///   with zero extra matrix factorizations.
/// - **Fast $O(n p^2 + p^3)$ Gram/Correlation path (WLS/GLS/GLSAR):** Computes a single
///   scale-invariant Gram matrix (`gram_xtx`) plus one $p \times p$ Cholesky inverse.
/// - **Collinear fallback:** Falls back to exact per-column `ColPivQrSolver` when the
///   predictor matrix is rank-deficient.
fn compute_vif(
    x: MatRef<'_, f64>,
    xtx_inv_full_rank: Option<MatRef<'_, f64>>,
    has_intercept: bool,
) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    if p <= 1 {
        return Ok(vec![1.0; p]);
    }

    // Single cache-friendly column-major pass for column means and centered sum-of-squares S_jj.
    let nf = n as f64;
    let mut means = vec![0.0_f64; p];
    let mut tss = vec![0.0_f64; p];
    for (j, (mean_slot, tss_slot)) in means.iter_mut().zip(tss.iter_mut()).enumerate() {
        let mut s = 0.0_f64;
        for i in 0..n {
            s += x[(i, j)];
        }
        let m = s / nf;
        *mean_slot = m;
        let mut ss = 0.0_f64;
        for i in 0..n {
            let d = x[(i, j)] - m;
            ss += d * d;
        }
        *tss_slot = ss;
    }

    // Path 1: O(n p) exact Schur-complement reuse of QR-derived (X^T X)^{-1}.
    if let Some(xtx_inv) = xtx_inv_full_rank {
        let mut vifs = Vec::with_capacity(p);
        for (j, &tss_j) in tss.iter().enumerate() {
            if tss_j <= 1e-24 {
                vifs.push(1.0);
            } else {
                vifs.push(finalize_vif_ratio(tss_j * xtx_inv[(j, j)]));
            }
        }
        return Ok(vifs);
    }

    // Path 2: O(n p^2 + p^3) single scale-invariant Gram matrix + Cholesky inverse.
    if has_intercept {
        let nonconst: Vec<usize> = (0..p).filter(|&j| tss[j] > 1e-24).collect();
        let q = nonconst.len();
        if q <= 1 {
            return Ok(vec![1.0; p]);
        }
        let inv_sds: Vec<f64> = nonconst.iter().map(|&j| 1.0 / tss[j].sqrt()).collect();
        let z_std = Mat::from_fn(n, q, |i, c| {
            let j = nonconst[c];
            (x[(i, j)] - means[j]) * inv_sds[c]
        });
        let r_xx = gram_xtx(z_std.as_ref())?;
        if let Ok(chol) = CholeskySolver::factor(r_xx.as_ref()) {
            let r_inv = chol.inverse()?;
            let mut vifs = vec![1.0; p];
            for (c, &j) in nonconst.iter().enumerate() {
                vifs[j] = finalize_vif_ratio(r_inv[(c, c)]);
            }
            return Ok(vifs);
        }
    } else {
        let mut col_norms = vec![0.0_f64; p];
        let mut all_nonzero = true;
        for (j, slot) in col_norms.iter_mut().enumerate() {
            let mut s2 = 0.0_f64;
            for i in 0..n {
                let v = x[(i, j)];
                s2 += v * v;
            }
            let norm = s2.sqrt();
            if norm <= 1e-24 {
                all_nonzero = false;
                break;
            }
            *slot = norm;
        }
        if all_nonzero {
            let x_norm = Mat::from_fn(n, p, |i, j| x[(i, j)] / col_norms[j]);
            let g_norm = gram_xtx(x_norm.as_ref())?;
            if let Ok(chol) = CholeskySolver::factor(g_norm.as_ref()) {
                let g_inv = chol.inverse()?;
                let mut vifs = Vec::with_capacity(p);
                for (j, (&tss_j, &norm_j)) in tss.iter().zip(col_norms.iter()).enumerate() {
                    if tss_j <= 1e-24 {
                        vifs.push(1.0);
                    } else {
                        let ratio = tss_j * g_inv[(j, j)] / (norm_j * norm_j);
                        vifs.push(finalize_vif_ratio(ratio));
                    }
                }
                return Ok(vifs);
            }
        }
    }

    // Path 3: Rank-deficient / collinear fallback.
    compute_vif_collinear_qr(x, &tss)
}

/// Condition-guarded, diagonally equilibrated Cholesky factor of a symmetric positive
/// definite Gram matrix $G = S^{-1} \tilde{L} \tilde{L}^\top S^{-1}$ where
/// $S = \operatorname{diag}(G_{jj}^{-1/2})$.
///
/// Guarantees $\kappa_2(\tilde{A}) < 10^3$ whenever constructed, preventing normal-equation
/// precision loss on ill-conditioned or rank-deficient designs (falling back to
/// [`ColPivQrSolver`] whenever any guard triggers).
pub(crate) struct EquilibratedChol {
    chol: CholeskySolver,
    inv_scale: Vec<f64>,
    g_eq_inv: Mat<f64>,
}

impl EquilibratedChol {
    /// Attempt equilibrated Cholesky factorization of symmetric Gram matrix `gram` ($p \times p$).
    ///
    /// Returns `None` if `gram` is not strictly SPD, has extreme/non-positive diagonal entries,
    /// fails the equilibrated Cholesky diagonal-ratio guard ($\min_j \tilde{L}_{jj} / \max_j \tilde{L}_{jj} \le 10^{-3}$),
    /// or fails the operator-norm condition bound $\|\tilde{G}\|_\infty \|\tilde{G}^{-1}\|_\infty \ge 10^6$.
    pub(crate) fn try_factor(gram: MatRef<'_, f64>) -> Option<Self> {
        let p = gram.nrows();
        if p < 2 || gram.ncols() != p {
            return None;
        }

        let mut inv_scale = Vec::with_capacity(p);
        for j in 0..p {
            let diag = gram[(j, j)];
            if !diag.is_finite() || diag <= 1e-280 || diag >= 1e280 {
                return None;
            }
            let inv_s = 1.0 / diag.sqrt();
            if !inv_s.is_finite() {
                return None;
            }
            inv_scale.push(inv_s);
        }

        let mut g_eq = Mat::<f64>::zeros(p, p);
        for i in 0..p {
            g_eq[(i, i)] = 1.0;
            let si = inv_scale[i];
            for j in (i + 1)..p {
                let val = 0.5 * (gram[(i, j)] + gram[(j, i)]) * si * inv_scale[j];
                if !val.is_finite() {
                    return None;
                }
                g_eq[(i, j)] = val;
                g_eq[(j, i)] = val;
            }
        }

        let mut g_eq_inf_norm = 0.0_f64;
        for i in 0..p {
            let mut row_sum = 0.0_f64;
            for j in 0..p {
                row_sum += g_eq[(i, j)].abs();
            }
            g_eq_inf_norm = g_eq_inf_norm.max(row_sum);
        }

        let chol = CholeskySolver::factor(g_eq.as_ref()).ok()?;
        let l_eq = chol.lower_factor();
        let mut min_diag = f64::INFINITY;
        let mut max_diag = 0.0_f64;
        for j in 0..p {
            let d = l_eq[(j, j)];
            if !d.is_finite() || d <= 0.0 {
                return None;
            }
            min_diag = min_diag.min(d);
            max_diag = max_diag.max(d);
        }
        if max_diag <= 0.0 || min_diag / max_diag <= 1e-3 {
            return None;
        }

        let g_eq_inv = chol.inverse().ok()?;
        let mut g_eq_inv_inf_norm = 0.0_f64;
        for i in 0..p {
            let mut row_sum = 0.0_f64;
            for j in 0..p {
                let v = g_eq_inv[(i, j)];
                if !v.is_finite() {
                    return None;
                }
                row_sum += v.abs();
            }
            g_eq_inv_inf_norm = g_eq_inv_inf_norm.max(row_sum);
        }

        // Exact spectral bound: kappa_2(A_eq)^2 = kappa_2(G_eq) <= ||G_eq||_inf * ||G_eq^{-1}||_inf.
        // Requiring < 1e6 guarantees kappa_2(A_eq) < 1e3 (>= 12-13 digits precision before refinement).
        let cond_sq_bound = g_eq_inf_norm * g_eq_inv_inf_norm;
        if !cond_sq_bound.is_finite() || cond_sq_bound >= 1e6 {
            return None;
        }

        Some(Self {
            chol,
            inv_scale,
            g_eq_inv,
        })
    }

    /// Solve $G x = b$ via the equilibrated Cholesky factor.
    pub(crate) fn solve(&self, rhs: &[f64]) -> Option<Vec<f64>> {
        let p = self.inv_scale.len();
        if rhs.len() != p {
            return None;
        }
        let mut rhs_eq = Vec::with_capacity(p);
        for (&r_j, &s_j) in rhs.iter().zip(self.inv_scale.iter()) {
            let v = r_j * s_j;
            if !v.is_finite() {
                return None;
            }
            rhs_eq.push(v);
        }
        let sol_eq = self.chol.solve(col_ref_from_slice(&rhs_eq)).ok()?;
        let mut sol = Vec::with_capacity(p);
        for (j, &s_j) in self.inv_scale.iter().enumerate() {
            let v = sol_eq[j] * s_j;
            if !v.is_finite() {
                return None;
            }
            sol.push(v);
        }
        Some(sol)
    }

    /// Reconstruct the symmetric inverse $G^{-1} = S \tilde{G}^{-1} S$.
    pub(crate) fn inverse(&self) -> Option<Mat<f64>> {
        let p = self.inv_scale.len();
        let mut inv = Mat::<f64>::zeros(p, p);
        for i in 0..p {
            let si = self.inv_scale[i];
            let diag = self.g_eq_inv[(i, i)] * si * si;
            if !diag.is_finite() {
                return None;
            }
            inv[(i, i)] = diag;
            for j in (i + 1)..p {
                let val =
                    0.5 * (self.g_eq_inv[(i, j)] + self.g_eq_inv[(j, i)]) * si * self.inv_scale[j];
                if !val.is_finite() {
                    return None;
                }
                inv[(i, j)] = val;
                inv[(j, i)] = val;
            }
        }
        Some(inv)
    }

    /// Compute lower-triangular inverse Cholesky factor $L^{-1} = \tilde{L}^{-1} S$
    /// satisfying $(L^{-1})^\top L^{-1} = G^{-1}$.
    pub(crate) fn lower_inverse(&self) -> Option<Mat<f64>> {
        let p = self.inv_scale.len();
        let eye = Mat::<f64>::identity(p, p);
        let mut l_inv = self.chol.solve_lower_mat(eye.as_ref()).ok()?;
        for (j, &sj) in self.inv_scale.iter().enumerate() {
            for i in j..p {
                let v = l_inv[(i, j)] * sj;
                if !v.is_finite() {
                    return None;
                }
                l_inv[(i, j)] = v;
            }
        }
        Some(l_inv)
    }
}

/// Compute the leverage diagonal $h_i = \|L^{-1} a_i\|_2^2$ directly from lower-triangular
/// $L^{-1}$ in cache-blocked $\frac{1}{2} n p^2$ flops with zero $n \times p$ temporary allocation.
pub(crate) fn compute_hat_diag_from_lower_inv(
    a: MatRef<'_, f64>,
    l_inv: MatRef<'_, f64>,
) -> Vec<f64> {
    const BLOCK: usize = 256;
    let n = a.nrows();
    let p = a.ncols();
    let mut hat_diag = vec![0.0_f64; n];
    if n == 0 || p == 0 {
        return hat_diag;
    }

    let mut z_block = [0.0_f64; BLOCK];
    let mut row0 = 0usize;
    while row0 < n {
        let len = (n - row0).min(BLOCK);
        let z_slice = &mut z_block[..len];
        let h_slice = &mut hat_diag[row0..(row0 + len)];
        for k in 0..p {
            let m_k0 = l_inv[(k, 0)];
            for (bi, z_slot) in z_slice.iter_mut().enumerate() {
                *z_slot = m_k0 * a[(row0 + bi, 0)];
            }
            for j in 1..=k {
                let m_kj = l_inv[(k, j)];
                if m_kj != 0.0 {
                    for (bi, z_slot) in z_slice.iter_mut().enumerate() {
                        *z_slot += m_kj * a[(row0 + bi, j)];
                    }
                }
            }
            for (h_slot, &zv) in h_slice.iter_mut().zip(z_slice.iter()) {
                *h_slot += zv * zv;
            }
        }
        row0 += len;
    }
    hat_diag
}

type CholLsSolution = (Vec<f64>, Mat<f64>, Option<Vec<f64>>);

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct OlsSolverCounts {
    pub(crate) scalar_solves: usize,
    pub(crate) stage_fits: usize,
    pub(crate) full_fits: usize,
    pub(crate) cholesky_attempts: usize,
    pub(crate) qr_fallbacks: usize,
}

#[cfg(test)]
std::thread_local! {
    static OLS_SOLVER_COUNTS: std::cell::Cell<OlsSolverCounts> =
        const { std::cell::Cell::new(OlsSolverCounts {
            scalar_solves: 0,
            stage_fits: 0,
            full_fits: 0,
            cholesky_attempts: 0,
            qr_fallbacks: 0,
        }) };
}

#[cfg(test)]
pub(crate) fn reset_ols_solver_counts() {
    OLS_SOLVER_COUNTS.with(|c| c.set(OlsSolverCounts::default()));
}

#[cfg(test)]
pub(crate) fn ols_solver_counts() -> OlsSolverCounts {
    OLS_SOLVER_COUNTS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn bump_solver_count(f: impl FnOnce(&mut OlsSolverCounts)) {
    OLS_SOLVER_COUNTS.with(|cell| {
        let mut counts = cell.get();
        f(&mut counts);
        cell.set(counts);
    });
}

// Overflow in the normal equations does not imply that the equilibrated QR
// solution is unrepresentable. Invalid inputs and shape errors still propagate.
fn cholesky_candidate<T>(step: SoResult<T>) -> SoResult<Option<T>> {
    match step {
        Ok(value) => Ok(Some(value)),
        Err(SoError::NumericalInstability(_)) => Ok(None),
        Err(err) => Err(err),
    }
}

/// Attempt tall-skinny well-conditioned least-squares solve via equilibrated Cholesky
/// with one step of normal-equation iterative refinement.
///
/// Only activates when $p \ge 2$ and $n \ge 4 p$; returns `None` on any condition or
/// numerical guard failure so callers seamlessly fall back to [`ColPivQrSolver`].
pub(crate) fn try_equilibrated_cholesky_ls(
    a: MatRef<'_, f64>,
    b: &[f64],
    compute_hat: bool,
) -> SoResult<Option<CholLsSolution>> {
    #[cfg(test)]
    bump_solver_count(|c| c.cholesky_attempts += 1);
    let n = a.nrows();
    let p = a.ncols();
    if p < 2 || n < 4 * p {
        return Ok(None);
    }

    let Some(gram) = cholesky_candidate(gram_xtx(a))? else {
        return Ok(None);
    };
    let Some(eq_chol) = EquilibratedChol::try_factor(gram.as_ref()) else {
        return Ok(None);
    };
    let Some(mut projected) = cholesky_candidate(mat_vec_mul(a.transpose(), b))? else {
        return Ok(None);
    };
    let Some(mut coefficients) = eq_chol.solve(&projected) else {
        return Ok(None);
    };

    // One step of fixed-precision iterative refinement removes residual-amplified
    // normal-equation rounding error even in low-R^2 regimes.
    let Some(mut residual) = cholesky_candidate(mat_vec_mul(a, &coefficients))? else {
        return Ok(None);
    };
    for (r, &bi) in residual.iter_mut().zip(b) {
        *r = bi - *r;
    }
    let Some(()) = cholesky_candidate(so_linalg::mat_vec_mul_into(
        a.transpose(),
        &residual,
        &mut projected,
    ))?
    else {
        return Ok(None);
    };
    if let Some(delta) = eq_chol.solve(&projected) {
        let mut refined = Vec::with_capacity(p);
        let mut all_finite = true;
        for (&c, &d) in coefficients.iter().zip(delta.iter()) {
            let v = c + d;
            if !v.is_finite() {
                all_finite = false;
                break;
            }
            refined.push(v);
        }
        if all_finite {
            coefficients = refined;
        }
    }

    let Some(xtx_pinv) = eq_chol.inverse() else {
        return Ok(None);
    };
    let hat_diag = if compute_hat {
        let Some(l_inv) = eq_chol.lower_inverse() else {
            return Ok(None);
        };
        Some(compute_hat_diag_from_lower_inv(a, l_inv.as_ref()))
    } else {
        None
    };

    Ok(Some((coefficients, xtx_pinv, hat_diag)))
}

/// Core diagnostic assembly for OLS / WLS / GLS after solving the whitened linear system.
struct LinearFitComponents<'a> {
    x_orig: MatRef<'a, f64>,
    y_orig: &'a [f64],
    x_eff: MatRef<'a, f64>,
    y_eff: &'a [f64],
    is_unweighted: bool,
    col_names: Vec<String>,
    weights: Option<Vec<f64>>,
    log_lik_adjust: f64,
    encoding: Option<FormulaEncoding>,
}

/// Return the index of the first exact all-ones column (`x[(i, j)] == 1.0` for all rows),
/// or `None` when no exact unit intercept column exists.
pub(crate) fn exact_unit_intercept_column(x: MatRef<'_, f64>) -> Option<usize> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 {
        return None;
    }
    (0..p).find(|&j| (0..n).all(|i| x[(i, j)] == 1.0))
}

/// Select an error-free common response shift `a = y[0]` when subtracting `a` loses zero
/// low-order bits on every observation (`two_sum(y_i, -a).1 == 0.0`) and strictly reduces
/// the maximum response magnitude.
///
/// Mixed-sign or widely separated inputs where subtracting `y[0]` would round away low bits
/// return `None` so no information is discarded.
pub(crate) fn select_exact_response_shift(y: &[f64]) -> Option<(f64, Vec<f64>)> {
    let &shift = y.first()?;
    if !shift.is_finite() || shift == 0.0 {
        return None;
    }
    let mut max_orig = 0.0_f64;
    let mut max_shifted = 0.0_f64;
    let mut shifted = Vec::with_capacity(y.len());
    for &yi in y {
        max_orig = max_orig.max(yi.abs());
        let (hi, lo) = two_sum(yi, -shift);
        if !hi.is_finite() || lo != 0.0 {
            return None;
        }
        max_shifted = max_shifted.max(hi.abs());
        shifted.push(hi);
    }
    if max_shifted < max_orig {
        Some((shift, shifted))
    } else {
        None
    }
}

/// Extract the exact power-of-two floor $2^{\lfloor \log_2 v \rfloor}$ for normal positive `f64`
/// (returning `v` unchanged for subnormal positives). Dividing by a power of two shifts only the
/// IEEE-754 exponent with zero mantissa rounding error.
#[inline]
fn pow2_floor(v: f64) -> f64 {
    if v >= f64::MIN_POSITIVE {
        f64::from_bits(v.to_bits() & 0x7ff0_0000_0000_0000)
    } else {
        v
    }
}

/// Compute overflow/underflow-safe exact power-of-two column equilibration scales `d_j`
/// and zero-column flags for `a` so every nonzero column of `a * diag(1 / d)` has 2-norm
/// in `[1.0, 4.0)` with 0-ULP mantissa shift.
fn compute_pow2_col_scales_into(a: MatRef<'_, f64>, scales: &mut [f64], is_zero: &mut [bool]) {
    let m = a.nrows();
    let p = a.ncols();
    for j in 0..p {
        let mut max_abs = 0.0_f64;
        for i in 0..m {
            max_abs = max_abs.max(a[(i, j)].abs());
        }
        if max_abs == 0.0 || !max_abs.is_finite() {
            scales[j] = 1.0;
            is_zero[j] = true;
            continue;
        }
        let mut sum_sq_rel = 0.0_f64;
        for i in 0..m {
            let r = a[(i, j)] / max_abs;
            sum_sq_rel += r * r;
        }
        let norm_rel = sum_sq_rel.sqrt();
        let s_max = pow2_floor(max_abs);
        let s_rel = pow2_floor(norm_rel.max(1.0));
        let prod = s_max * s_rel;
        scales[j] = if prod.is_finite() && prod > 0.0 {
            prod
        } else {
            s_max
        };
        is_zero[j] = false;
    }
}

/// Safely unscale an equilibrated regression coefficient `beta_eq * y_scale / col_scale`
/// without spurious intermediate overflow or underflow.
#[inline]
fn unscale_coef(beta_eq: f64, col_scale: f64, y_scale: f64) -> SoResult<f64> {
    if beta_eq == 0.0 {
        return Ok(0.0);
    }
    let val = if y_scale == 1.0 {
        beta_eq / col_scale
    } else {
        let ratio = y_scale / col_scale;
        if ratio.is_finite() && ratio != 0.0 {
            beta_eq * ratio
        } else {
            (beta_eq / col_scale) * y_scale
        }
    };
    if !val.is_finite() {
        return Err(SoError::NumericalInstability(
            "equilibrated QR coefficient unscaling overflowed finite precision".to_owned(),
        ));
    }
    Ok(val)
}

/// Factor a column-equilibrated matrix via `ColPivQrSolver`, returning `(qr, scales, is_zero)`.
fn factor_equilibrated_qr(
    a: MatRef<'_, f64>,
    rel_tol_rows: usize,
) -> SoResult<(ColPivQrSolver, Vec<f64>, Vec<bool>)> {
    let m = a.nrows();
    let p = a.ncols();
    let mut scales = vec![1.0_f64; p];
    let mut is_zero = vec![false; p];
    compute_pow2_col_scales_into(a, &mut scales, &mut is_zero);

    let a_eq = Mat::from_fn(m, p, |i, j| {
        if is_zero[j] {
            0.0
        } else {
            a[(i, j)] / scales[j]
        }
    });
    let rel_tol = (rel_tol_rows.max(p) as f64) * f64::EPSILON;
    let qr = ColPivQrSolver::factor(a_eq.as_ref(), Some(rel_tol))?;
    Ok((qr, scales, is_zero))
}

/// Exact 0-ULP decomposition of finite nonzero `v` into `(mantissa, exp)` with
/// `|mantissa| in [1.0, 2.0)` and `v == mantissa * 2^exp` (handles subnormals cleanly).
#[inline]
fn split_pow2(v: f64) -> (f64, i32) {
    debug_assert!(v.is_finite() && v != 0.0);
    if v.abs() >= f64::MIN_POSITIVE {
        let bits = v.to_bits();
        let exp = (((bits >> 52) & 0x7ff) as i32) - 1023;
        let mant_bits = (bits & 0x800f_ffff_ffff_ffff) | (1023_u64 << 52);
        (f64::from_bits(mant_bits), exp)
    } else {
        let v_norm = v * ((1_u64 << 54) as f64);
        let bits = v_norm.to_bits();
        let exp = (((bits >> 52) & 0x7ff) as i32) - 1023 - 54;
        let mant_bits = (bits & 0x800f_ffff_ffff_ffff) | (1023_u64 << 52);
        (f64::from_bits(mant_bits), exp)
    }
}

/// Exact power of two `2^exp` (saturating to `0.0` below `2^-1074` and `+Inf` above `2^1023`).
#[inline]
fn ldexp_one(exp: i32) -> f64 {
    if exp > 1023 {
        f64::INFINITY
    } else if exp >= -1022 {
        f64::from_bits(((exp + 1023) as u64) << 52)
    } else if exp >= -1074 {
        let shift = (exp + 1074) as u32;
        f64::from_bits(1_u64 << shift)
    } else {
        0.0
    }
}

/// Multiply finite `x` by `2^exp` using exact IEEE-754 exponent arithmetic (0 ULP in normal range).
#[inline]
fn scale_pow2(x: f64, exp: i32) -> f64 {
    if x == 0.0 || exp == 0 {
        return x;
    }
    let (m, e) = split_pow2(x);
    let total = e + exp;
    if total > 1023 {
        f64::INFINITY.copysign(m)
    } else if total >= -1022 {
        let bits = (m.to_bits() & 0x800f_ffff_ffff_ffff) | (((total + 1023) as u64) << 52);
        f64::from_bits(bits)
    } else if total >= -1074 {
        m * ldexp_one(total)
    } else {
        0.0_f64.copysign(m)
    }
}

/// Solve an already-factored column-equilibrated QR system against `rhs`, returning
/// `(beta_unscaled, beta_eq, y_scale)` where `beta_eq` solves `A_eq beta_eq ~= rhs / y_scale`.
fn solve_equilibrated_qr_rhs_parts(
    qr: &ColPivQrSolver,
    scales: &[f64],
    is_zero: &[bool],
    rhs: &[f64],
) -> SoResult<(Vec<f64>, Vec<f64>, f64)> {
    let p = scales.len();
    let y_max = rhs.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if y_max == 0.0 {
        return Ok((vec![0.0_f64; p], vec![0.0_f64; p], 1.0));
    }
    let (y_scale, beta_eq) = if !(1e-100..=1e100).contains(&y_max) {
        let s_y = pow2_floor(y_max);
        let rhs_scaled: Vec<f64> = rhs.iter().map(|&v| v / s_y).collect();
        let sol = col_to_vec(qr.solve_ls(col_ref_from_slice(&rhs_scaled))?.as_ref());
        (s_y, sol)
    } else {
        let sol = col_to_vec(qr.solve_ls(col_ref_from_slice(rhs))?.as_ref());
        (1.0, sol)
    };

    let mut beta = vec![0.0_f64; p];
    for j in 0..p {
        if !is_zero[j] {
            beta[j] = unscale_coef(beta_eq[j], scales[j], y_scale)?;
        }
    }
    Ok((beta, beta_eq, y_scale))
}

/// Solve an already-factored column-equilibrated QR system against `rhs`, rescaling extreme
/// response magnitudes (`max_abs` outside `[1e-100, 1e100]`) by an exact power of two.
fn solve_equilibrated_qr_rhs(
    qr: &ColPivQrSolver,
    scales: &[f64],
    is_zero: &[bool],
    rhs: &[f64],
) -> SoResult<Vec<f64>> {
    solve_equilibrated_qr_rhs_parts(qr, scales, is_zero, rhs).map(|(beta, _, _)| beta)
}

fn assemble_linear_fit(comp: LinearFitComponents<'_>) -> SoResult<LinearFit> {
    #[cfg(test)]
    bump_solver_count(|c| c.full_fits += 1);
    let n = comp.x_orig.nrows();
    let p = comp.x_orig.ncols();
    let intercept_col = comp
        .is_unweighted
        .then(|| exact_unit_intercept_column(comp.x_orig))
        .flatten();

    // Unweighted intercept-only OLS (`X = [1, ..., 1]^T`): reuse exact TwoSum mean & residuals
    // so constant vectors (e.g. `[1, 1, 1]`) never emit spurious ~1e-16 QR residuals.
    let (rank, coefficients, xtx_pinv, hat_diag, fitted, residuals, shift_y_for_tss) =
        if comp.is_unweighted && p == 1 && intercept_col == Some(0) {
            if n <= 1 {
                return Err(SoError::InsufficientObservations {
                    context: "linear regression residual degrees of freedom".to_owned(),
                    required: 2,
                    actual: n,
                });
            }
            let parts = accurate_mean_and_residuals(comp.y_orig)?;
            let mu = parts.mean;
            let residuals = parts.residuals;
            let inv_n = 1.0 / (n as f64);
            let xtx_pinv = Mat::from_fn(1, 1, |_, _| inv_n);
            let hat_diag = vec![inv_n; n];
            let fitted = vec![mu; n];
            (
                1usize,
                vec![mu],
                xtx_pinv,
                hat_diag,
                fitted,
                residuals,
                None,
            )
        } else {
            let exact_shift = intercept_col
                .and_then(|j0| select_exact_response_shift(comp.y_orig).map(|(s, ys)| (j0, s, ys)));
            let y_solve_candidate = exact_shift
                .as_ref()
                .map_or(comp.y_eff, |(_, _, ys)| ys.as_slice());

            let (rank, mut coefficients, xtx_pinv, hat_diag, shift_applied) =
                if let Some((coeffs, xtx_inv, Some(hat))) =
                    try_equilibrated_cholesky_ls(comp.x_eff, y_solve_candidate, true)?
                {
                    (p, coeffs, xtx_inv, hat, exact_shift.is_some())
                } else {
                    let (qr, scales, is_zero) = factor_equilibrated_qr(comp.x_eff, n)?;
                    let rank = qr.rank();
                    if rank == 0 {
                        return Err(SoError::SingularMatrix(
                            "design matrix has numerical rank 0".to_owned(),
                        ));
                    }
                    if n <= rank {
                        return Err(SoError::InsufficientObservations {
                            context: "linear regression residual degrees of freedom".to_owned(),
                            required: rank + 1,
                            actual: n,
                        });
                    }

                    // Only apply the exact response shift to full-column-rank OLS designs.
                    let use_shift = exact_shift.is_some() && rank == p;
                    let rhs = if use_shift {
                        y_solve_candidate
                    } else {
                        comp.y_eff
                    };
                    let coefficients = solve_equilibrated_qr_rhs(&qr, &scales, &is_zero, rhs)?;
                    let xtx_pinv_eq = qr.xtx_pinv()?;
                    let mut xtx_pinv = Mat::<f64>::zeros(p, p);
                    for j in 0..p {
                        if is_zero[j] {
                            continue;
                        }
                        let dj = scales[j];
                        for i in 0..p {
                            if is_zero[i] {
                                continue;
                            }
                            let val = (xtx_pinv_eq[(i, j)] / scales[i]) / dj;
                            if !val.is_finite() {
                                return Err(SoError::NumericalInstability(
                                    "equilibrated QR (X'X)^+ unscaling overflowed finite precision"
                                        .to_owned(),
                                ));
                            }
                            xtx_pinv[(i, j)] = val;
                        }
                    }
                    symmetrize(&mut xtx_pinv);
                    let hat_diag = qr.hat_diag()?;
                    (rank, coefficients, xtx_pinv, hat_diag, use_shift)
                };

            let (fitted, residuals, shift_y_for_tss) =
                if shift_applied && let Some((j0, shift, y_shifted)) = exact_shift {
                    let fitted_shifted = mat_vec_mul(comp.x_orig, &coefficients)?;
                    let residuals: Vec<f64> = y_shifted
                        .iter()
                        .zip(fitted_shifted.iter())
                        .map(|(&yi, &fi)| yi - fi)
                        .collect();
                    coefficients[j0] += shift;
                    let fitted: Vec<f64> = fitted_shifted.iter().map(|&fi| fi + shift).collect();
                    (fitted, residuals, Some(y_shifted))
                } else {
                    let fitted = mat_vec_mul(comp.x_orig, &coefficients)?;
                    let residuals: Vec<f64> = comp
                        .y_orig
                        .iter()
                        .zip(fitted.iter())
                        .map(|(&yi, &fi)| yi - fi)
                        .collect();
                    (fitted, residuals, None)
                };

            (
                rank,
                coefficients,
                xtx_pinv,
                hat_diag,
                fitted,
                residuals,
                shift_y_for_tss,
            )
        };

    let n_eff = comp
        .weights
        .as_ref()
        .map_or(n, |w| w.iter().filter(|&&wi| wi > 0.0).count());
    if n_eff <= rank {
        return Err(SoError::InsufficientObservations {
            context: "linear regression residual degrees of freedom".to_owned(),
            required: rank + 1,
            actual: n_eff,
        });
    }

    let resid_eff_storage = if comp.is_unweighted {
        None
    } else {
        let fitted_eff = mat_vec_mul(comp.x_eff, &coefficients)?;
        Some(
            comp.y_eff
                .iter()
                .zip(fitted_eff.iter())
                .map(|(&yi, &fi)| yi - fi)
                .collect::<Vec<f64>>(),
        )
    };
    let resid_eff: &[f64] = resid_eff_storage.as_deref().unwrap_or(&residuals);
    let rss: f64 = resid_eff.iter().map(|&r| r * r).sum();
    if !rss.is_finite() {
        return Err(SoError::NumericalInstability(
            "linear regression residual sum of squares overflowed finite precision".to_owned(),
        ));
    }

    let has_intercept = if let Some(w) = &comp.weights {
        crate::utils::has_constant_column_active(comp.x_orig, w)
    } else {
        has_constant_column(comp.x_orig)
    };
    let nf = n_eff as f64;
    let rf = rank as f64;
    let df_resid = nf - rf;
    let df_model = if has_intercept {
        (rf - 1.0).max(0.0)
    } else {
        rf
    };

    let tss: f64 = if has_intercept {
        if let Some(w) = &comp.weights {
            let w_sum: f64 = w.iter().sum();
            let y_bar: f64 = w
                .iter()
                .zip(comp.y_orig.iter())
                .map(|(&wi, &yi)| wi * yi)
                .sum::<f64>()
                / w_sum;
            w.iter()
                .zip(comp.y_orig.iter())
                .map(|(&wi, &yi)| wi * (yi - y_bar).powi(2))
                .sum()
        } else if comp.is_unweighted && p == 1 && intercept_col == Some(0) {
            rss
        } else {
            let y_tss = shift_y_for_tss.as_deref().unwrap_or(comp.y_eff);
            let y_bar = y_tss.iter().sum::<f64>() / nf;
            y_tss.iter().map(|&yi| (yi - y_bar).powi(2)).sum()
        }
    } else {
        comp.y_eff.iter().map(|&yi| yi * yi).sum()
    };

    if !tss.is_finite() {
        return Err(SoError::NumericalInstability(
            "linear regression total sum of squares overflowed finite precision".to_owned(),
        ));
    }

    let ess = (tss - rss).max(0.0_f64);
    let r_squared = if tss > 0.0 {
        (1.0 - rss / tss).clamp(0.0, 1.0)
    } else if rss == 0.0 {
        1.0
    } else {
        0.0
    };
    let adj_r_squared = if has_intercept {
        if df_resid > 0.0 && n_eff > 1 {
            1.0 - (1.0 - r_squared) * ((nf - 1.0) / df_resid)
        } else {
            r_squared
        }
    } else if df_resid > 0.0 {
        1.0 - (1.0 - r_squared) * (nf / df_resid)
    } else {
        r_squared
    };

    let sigma2 = rss / df_resid;
    let sigma = sigma2.sqrt();

    let (f_statistic, f_p_value) = if df_model > 0.0 && sigma2 > 0.0 {
        let f_stat = (ess / df_model) / sigma2;
        let p_val = FisherF::new(df_model, df_resid)?.sf(f_stat).clamp(0.0, 1.0);
        (f_stat, p_val)
    } else if df_model > 0.0 && ess > 0.0 {
        (f64::INFINITY, 0.0)
    } else {
        (0.0, 1.0)
    };

    let mut vcov = Mat::from_fn(p, p, |i, j| sigma2 * xtx_pinv[(i, j)]);
    symmetrize(&mut vcov);
    let std_errors = std_errors_from_vcov(vcov.as_ref());
    let alpha = 0.05;
    let (t_values, p_values, conf_int) = t_inference(&coefficients, &std_errors, df_resid, alpha)?;

    // Influence diagnostics: Cook's distance, externally studentized residuals, DFFITS.
    let mut hat_diag = hat_diag;
    let mut cooks_distance = Vec::with_capacity(n);
    let mut studentized_residuals = Vec::with_capacity(n);
    let mut dffits = Vec::with_capacity(n);

    for i in 0..n {
        if comp.weights.as_ref().is_some_and(|w| w[i] == 0.0) {
            hat_diag[i] = 0.0;
            cooks_distance.push(0.0);
            studentized_residuals.push(0.0);
            dffits.push(0.0);
            continue;
        }
        let ei = resid_eff[i];
        let hi = hat_diag[i];
        let om_h = 1.0 - hi;
        if om_h <= 1e-12 || sigma2 <= 0.0 {
            cooks_distance.push(0.0);
            studentized_residuals.push(0.0);
            dffits.push(0.0);
            continue;
        }
        let cook = (ei * ei / (rf * sigma2)) * (hi / (om_h * om_h));
        cooks_distance.push(cook);

        let stud = if df_resid > 1.0 {
            let rss_del = (rss - ei * ei / om_h).max(0.0);
            let s_del = (rss_del / (df_resid - 1.0)).sqrt();
            if s_del > 0.0 {
                ei / (s_del * om_h.sqrt())
            } else {
                0.0
            }
        } else {
            ei / (sigma * om_h.sqrt())
        };
        studentized_residuals.push(stud);
        dffits.push(stud * (hi / om_h).sqrt());
    }

    let xtx_inv_opt = (comp.is_unweighted && rank == p).then_some(xtx_pinv.as_ref());
    let vif = compute_vif(comp.x_orig, xtx_inv_opt, has_intercept)?;

    let rss_per_n = (rss / nf).max(1e-300);
    let log_likelihood =
        -nf * HALF_LN_2PI - 0.5 * nf * (1.0 + rss_per_n.ln()) + comp.log_lik_adjust;
    let aic = -2.0 * log_likelihood + 2.0 * rf;
    let bic = -2.0 * log_likelihood + nf.ln() * rf;

    let whitened_scores = if !comp.is_unweighted && comp.weights.is_none() {
        Some(Mat::from_fn(n, p, |i, j| comp.x_eff[(i, j)] * resid_eff[i]))
    } else {
        None
    };

    Ok(LinearFit {
        coefficients,
        vcov,
        vcov_kind: VcovKind::Homoskedastic,
        std_errors,
        t_values,
        p_values,
        conf_int,
        fitted,
        residuals,
        hat_diag,
        cooks_distance,
        dffits,
        studentized_residuals,
        vif,
        rss,
        tss,
        ess,
        r_squared,
        adj_r_squared,
        f_statistic,
        f_p_value,
        log_likelihood,
        aic,
        bic,
        sigma,
        df_model,
        df_resid,
        rank,
        n_obs: n,
        col_names: comp.col_names,
        encoding: comp.encoding,
        xtx_pinv,
        weights: comp.weights,
        whitened_scores,
        alpha,
    })
}

/// Ordinary Least Squares (OLS) estimator backed by column-pivoted QR (`ColPivQrSolver`).
#[derive(Debug, Clone, Copy, Default)]
pub struct OlsModel;

impl OlsModel {
    /// Fit OLS on design matrix `x` ($n \times p$) and response vector `y` (length $n$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, non-finite inputs, zero-rank design, or
    /// insufficient observations ($n \le \operatorname{rank}(X)$).
    pub fn fit(x: MatRef<'_, f64>, y: &[f64], col_names: Option<&[String]>) -> SoResult<LinearFit> {
        let (_, p) = validate_xy("OlsModel::fit", x, y)?;
        let names = resolve_col_names(p, col_names)?;
        assemble_linear_fit(LinearFitComponents {
            x_orig: x,
            y_orig: y,
            x_eff: x,
            y_eff: y,
            is_unweighted: true,
            col_names: names,
            weights: None,
            log_lik_adjust: 0.0,
            encoding: None,
        })
    }

    /// Parse a Wilkinson–Rogers `formula`, materialize it against `table`, and fit OLS.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on formula syntax/materialization errors, missing LHS response, or
    /// regression estimation errors.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        missing: MissingPolicy,
    ) -> SoResult<LinearFit> {
        let parsed = Formula::parse(formula)?;
        let dm = parsed.materialize(table, missing)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError(
                "OlsModel::fit_formula requires a two-sided formula with a response variable"
                    .to_owned(),
            )
        })?;
        let y = col_to_vec(y_col.as_ref());
        assemble_linear_fit(LinearFitComponents {
            x_orig: dm.x.as_ref(),
            y_orig: &y,
            x_eff: dm.x.as_ref(),
            y_eff: &y,
            is_unweighted: true,
            col_names: dm.col_names,
            weights: None,
            log_lik_adjust: 0.0,
            encoding: Some(dm.encoding),
        })
    }

    /// Estimate a single full-column-rank OLS coefficient and its root-aligned signed
    /// unit contributions $c_i = e_j^\top (X^\top X)^{-1} x_i e_i$ as an [`Estimate`].
    ///
    /// Uses a single factorization (condition-guarded equilibrated Cholesky with automatic
    /// [`ColPivQrSolver`] fallback), requires full column rank ($r = p$) and $m > p$,
    /// and checks target-specific leave-one-cluster-out estimability when `rows` carries
    /// cluster labels (deferring any CR0 restriction until CR0 inference is requested so
    /// point estimates and HC0 remain valid).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.nrows() != rows.len()` or
    /// `y.len() != x.nrows()`, [`SoError::InvalidInput`] if `column_index >= x.ncols()`,
    /// [`SoError::InsufficientObservations`] if `x.nrows() <= x.ncols()`,
    /// [`SoError::SingularMatrix`] if `x` is rank-deficient, [`SoError::NonFiniteInput`]
    /// on non-finite entries, or [`SoError::NumericalInstability`] on overflow, nonzero
    /// contribution underflow, or unrepresentable intercept point precision.
    ///
    /// Leave-one-cluster-out CR0 estimability failures (whether structural single-cluster
    /// dependence or numerical rank ambiguity) are deferred onto leaf provenance and reported
    /// only when CR0 inference or explanation is requested, keeping point values and HC0 intact.
    pub fn estimate(
        rows: &Rows,
        x: MatRef<'_, f64>,
        y: &[f64],
        column_index: usize,
    ) -> SoResult<Estimate> {
        let label = format!("ols[{column_index}]");
        solve_ols_estimate(rows, x, y, column_index, &label)
    }

    /// Materialize a raw-numeric Wilkinson–Rogers `formula` once against `table` under
    /// [`MissingPolicy::Raise`], compose `kept_rows` onto `rows`, and return the selected
    /// `term` coefficient as an [`Estimate`].
    ///
    /// The first slice supports only two-sided raw numeric predictor formulas with optional
    /// intercept (no absorbed fixed effects, IV blocks, random effects, offsets, `.` wildcards,
    /// interactions, categorical predictors, or formula transforms). Callers carrying an
    /// explicit unit-ID column should validate row alignment with [`Rows::verify_table_ids`]
    /// before invoking this method.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `table.nrows() != rows.len()`,
    /// [`SoError::FormulaError`] on syntax errors or missing LHS response,
    /// [`SoError::UnsupportedOperation`] on formula features outside the first raw-numeric
    /// slice, [`SoError::InvalidInput`] if `term` does not uniquely match a design column,
    /// or propagates estimation errors from [`OlsModel::estimate`].
    pub fn estimate_formula(
        rows: &Rows,
        table: &TableView<'_>,
        formula: &str,
        term: &str,
    ) -> SoResult<Estimate> {
        if table.nrows() != rows.len() {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::estimate_formula table rows".to_owned(),
                expected: rows.len(),
                actual: table.nrows(),
            });
        }

        let parsed = Formula::parse(formula)?;
        validate_raw_numeric_ols_formula("OlsModel::estimate_formula", &parsed, table)?;

        let dm = parsed.materialize(table, MissingPolicy::Raise)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError(
                "OlsModel::estimate_formula requires a two-sided formula with a response variable"
                    .to_owned(),
            )
        })?;
        let kept_rows = rows.select_local_indices(&dm.kept_rows)?;

        let mut matched_idx = None;
        for (idx, col_name) in dm.col_names.iter().enumerate() {
            if col_name == term {
                if matched_idx.is_some() {
                    return Err(SoError::InvalidInput(format!(
                        "OlsModel::estimate_formula: term `{term}` matched multiple design columns"
                    )));
                }
                matched_idx = Some(idx);
            }
        }
        let Some(column_index) = matched_idx else {
            return Err(SoError::InvalidInput(format!(
                "OlsModel::estimate_formula: term `{term}` not found in design columns {:?}",
                dm.col_names
            )));
        };

        let y = col_to_vec(y_col.as_ref());
        let label = format!("ols[{term}]");
        solve_ols_estimate(&kept_rows, dm.x.as_ref(), &y, column_index, &label)
    }

    /// Fit a Rayon-parallel paired pairs/cluster-pairs/block bootstrap over all $p$ OLS
    /// coefficients bound to `plan`, returning a [`BootstrapJointEstimate`].
    ///
    /// - Across all four [`ResamplingScheme`] variants (`IidUnits`, `OneWayCluster`, `TimeBlock`,
    ///   and `PanelTimeBlock`), each replicate uses normalized frequency-multiplicity WLS
    ///   ($\widetilde{X}_{k,j} = \sqrt{m_{i_k} / M^{*(b)}} X_{i_k,j}$,
    ///   $\widetilde{y}_k = \sqrt{m_{i_k} / M^{*(b)}} y_{i_k}$) solved via exact power-of-two
    ///   column-equilibrated [`ColPivQrSolver`] with extreme-response rescaling and exact
    ///   response shifting when an all-ones intercept column is present, guaranteeing algebraic
    ///   equivalence to expanded-row OLS, panel row-permutation invariance, overflow immunity
    ///   near `f64::MAX`, and exact location-shift equivariance under unbalanced clusters/panels
    ///   while keeping per-replicate cost bounded by $O(n_{\text{active}} p^2) \le O(m p^2)$.
    /// - Computes exact $O(m p^2)$ centered Sherman–Morrison LOO jackknife deltas (with direct
    ///   high-leverage fallback) for `IidUnits` and parallel centered LOCO jackknife deltas for
    ///   `OneWayCluster` ($G \ge 3$), preventing large-offset absorption and enabling paired
    ///   BCa composition via `.component(j)` and `.contrast(&c)`.
    /// - Never silently drops singular or rank-deficient replicates: fails deterministically
    ///   with total failed count and smallest failing replicate index $b_{\min}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.nrows() != plan.n_units()` or
    /// `y.len() != x.nrows()`, [`SoError::InsufficientObservations`] if `x.nrows() <= x.ncols()`,
    /// [`SoError::NonFiniteInput`] on non-finite inputs, [`SoError::SingularMatrix`] if the
    /// full-sample design or any bootstrap replicate is rank-deficient, or
    /// [`SoError::NumericalInstability`] on non-finite coefficients.
    pub fn bootstrap_with_plan(
        x: MatRef<'_, f64>,
        y: &[f64],
        plan: &ResamplingPlan,
    ) -> SoResult<BootstrapJointEstimate> {
        let (m, p) = validate_xy("OlsModel::bootstrap_with_plan", x, y)?;
        if m != plan.n_units() {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::bootstrap_with_plan rows".to_owned(),
                expected: plan.n_units(),
                actual: m,
            });
        }
        if m <= p {
            return Err(SoError::InsufficientObservations {
                context: "OlsModel::bootstrap_with_plan residual degrees of freedom".to_owned(),
                required: p + 1,
                actual: m,
            });
        }

        // Exact 0-ULP response shift when an exact all-ones intercept column is present:
        // solves full sample, replicates, and LOO/LOCO deltas in shifted O(1) response space
        // so large location offsets (e.g. 1e13 + noise) never degrade conditioning or absorb deltas.
        let shift_info = exact_unit_intercept_column(x).and_then(|j0| {
            select_exact_response_shift(y).map(|(shift, y_shifted)| (j0, shift, y_shifted))
        });
        let (y_work, shift_restore): (&[f64], Option<(usize, f64)>) = match &shift_info {
            Some((j0, shift, y_shifted)) => (y_shifted.as_slice(), Some((*j0, *shift))),
            None => (y, None),
        };

        // Factor full-sample design once via exact power-of-two equilibrated ColPivQrSolver.
        let full_factor = solve_ols_full_rank_equilibrated_parts(
            x,
            y_work,
            m,
            "OlsModel::bootstrap_with_plan full sample",
        )?;
        let mut estimates = full_factor.beta.clone();
        if let Some((j0, shift)) = shift_restore {
            let restored = estimates[j0] + shift;
            if !restored.is_finite() {
                return Err(SoError::NumericalInstability(
                    "OlsModel::bootstrap_with_plan: restored shifted intercept overflowed"
                        .to_owned(),
                ));
            }
            estimates[j0] = restored;
        }

        let n_boot = plan.n_replicates();
        let scheme = plan.scheme();
        let outcomes: Vec<SoResult<Vec<f64>>> = (0..n_boot)
            .into_par_iter()
            .map_init(
                || vec![0_u32; m],
                |counts, b| {
                    let total_obs = plan.draw_replicate_multiplicities(b, counts)?;
                    let n_active = counts.iter().filter(|&&c| c > 0).count();
                    if total_obs < p || n_active < p {
                        return Err(SoError::SingularMatrix(format!(
                            "OlsModel::bootstrap_with_plan: resampled design has {n_active} active row(s) < {p} predictor(s)"
                        )));
                    }
                    let total_obs_f = total_obs as f64;
                    let mut x_w = Mat::<f64>::zeros(n_active, p);
                    let mut y_w = Vec::with_capacity(n_active);
                    let mut row_out = 0usize;
                    for (row_i, &c) in counts.iter().enumerate() {
                        if c == 0 {
                            continue;
                        }
                        // Normalized multiplicity root in (0, 1] is algebraically invariant
                        // for WLS and bounds |sw * x| <= |x|, |sw * y| <= |y|.
                        let sw = (f64::from(c) / total_obs_f).sqrt();
                        y_w.push(sw * y_work[row_i]);
                        for j in 0..p {
                            x_w[(row_out, j)] = sw * x[(row_i, j)];
                        }
                        row_out += 1;
                    }
                    let mut beta = solve_ols_full_rank_equilibrated(
                        x_w.as_ref(),
                        &y_w,
                        total_obs,
                        "OlsModel::bootstrap_with_plan replicate",
                    )?;
                    if let Some((j0, shift)) = shift_restore {
                        let restored = beta[j0] + shift;
                        if !restored.is_finite() {
                            return Err(SoError::NumericalInstability(
                                "OlsModel::bootstrap_with_plan: restored replicate intercept overflowed"
                                    .to_owned(),
                            ));
                        }
                        beta[j0] = restored;
                    }
                    Ok(beta)
                },
            )
            .collect();

        let beta_reps = collect_bootstrap_outcomes("OlsModel::bootstrap_with_plan", outcomes)?;
        let mut reps_flat = Vec::with_capacity(n_boot * p);
        for beta_b in beta_reps {
            reps_flat.extend_from_slice(&beta_b);
        }

        // Exact centered LOO (IidUnits) or LOCO (OneWayCluster, G >= 3) jackknife deltas
        // computed in working (shifted) space so constant shifts cancel identically.
        let jackknife_deltas = match scheme {
            ResamplingScheme::IidUnits => compute_ols_loo_jackknife_deltas(x, y_work, &full_factor),
            ResamplingScheme::OneWayCluster => {
                if let Some(g) = plan.jackknife_units() {
                    compute_ols_loco_jackknife_deltas(x, y_work, plan, g, &full_factor.beta)
                } else {
                    None
                }
            }
            ResamplingScheme::TimeBlock(_) | ResamplingScheme::PanelTimeBlock(_) => None,
        };

        BootstrapJointEstimate::from_replicates_with_deltas(
            plan.clone(),
            estimates,
            reps_flat,
            jackknife_deltas,
            None,
        )
    }

    /// Fit a paired pairs/cluster-pairs/block bootstrap for a single raw-numeric OLS formula
    /// coefficient `term` bound to `plan`, returning a [`BootstrapEstimate`].
    ///
    /// Enforces the exact same raw-numeric OLS formula contract as
    /// [`OlsModel::estimate_formula`] (explicitly rejecting `offset(...)`, absorbed fixed
    /// effects, IV, random effects, interactions, categorical predictors, `.` wildcards, and
    /// formula transforms such as `scale`, `center`, `poly`, `bs`, `ns` whose sample-dependent
    /// preprocessing would otherwise freeze full-sample statistics across bootstrap worlds).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `table.nrows() != plan.n_units()` or
    /// materialized rows do not match `plan.n_units()`, [`SoError::FormulaError`] on syntax
    /// errors or missing LHS response, [`SoError::UnsupportedOperation`] on formula features
    /// outside the raw-numeric OLS subset, [`SoError::InvalidInput`] if `term` does not
    /// uniquely match a design column, or propagates estimation errors from
    /// [`OlsModel::bootstrap_with_plan`].
    pub fn bootstrap_formula_with_plan(
        table: &TableView<'_>,
        formula: &str,
        term: &str,
        plan: &ResamplingPlan,
    ) -> SoResult<BootstrapEstimate> {
        if table.nrows() != plan.n_units() {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::bootstrap_formula_with_plan table rows".to_owned(),
                expected: plan.n_units(),
                actual: table.nrows(),
            });
        }

        let parsed = Formula::parse(formula)?;
        validate_raw_numeric_ols_formula("OlsModel::bootstrap_formula_with_plan", &parsed, table)?;

        let dm = parsed.materialize(table, MissingPolicy::Raise)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError(
                "OlsModel::bootstrap_formula_with_plan requires a two-sided formula with a response variable"
                    .to_owned(),
            )
        })?;
        if dm.kept_rows.len() != plan.n_units() {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::bootstrap_formula_with_plan materialized rows".to_owned(),
                expected: plan.n_units(),
                actual: dm.kept_rows.len(),
            });
        }

        let mut matched_idx = None;
        for (idx, col_name) in dm.col_names.iter().enumerate() {
            if col_name == term {
                if matched_idx.is_some() {
                    return Err(SoError::InvalidInput(format!(
                        "OlsModel::bootstrap_formula_with_plan: term `{term}` matched multiple design columns"
                    )));
                }
                matched_idx = Some(idx);
            }
        }
        let Some(column_index) = matched_idx else {
            return Err(SoError::InvalidInput(format!(
                "OlsModel::bootstrap_formula_with_plan: term `{term}` not found in design columns {:?}",
                dm.col_names
            )));
        };

        let y = col_to_vec(y_col.as_ref());
        let joint = Self::bootstrap_with_plan(dm.x.as_ref(), &y, plan)?;
        joint.component(column_index)
    }
}

struct EquilibratedOlsFactor {
    qr: ColPivQrSolver,
    scales: Vec<f64>,
    beta: Vec<f64>,
    beta_eq: Vec<f64>,
    y_scale: f64,
}

/// Full-rank column-equilibrated QR OLS solve built directly on `factor_equilibrated_qr`
/// and `solve_equilibrated_qr_rhs_parts` (0-ULP power-of-two column equilibration +
/// extreme-response rescaling).
fn solve_ols_full_rank_equilibrated_parts(
    x: MatRef<'_, f64>,
    y: &[f64],
    rel_tol_rows: usize,
    context: &str,
) -> SoResult<EquilibratedOlsFactor> {
    let n = x.nrows();
    let p = x.ncols();
    if n < p {
        return Err(SoError::SingularMatrix(format!(
            "{context}: need at least {p} active row(s), got {n}"
        )));
    }
    let (qr, scales, is_zero) = factor_equilibrated_qr(x, rel_tol_rows)?;
    if let Some(j) = is_zero.iter().position(|&z| z) {
        return Err(SoError::SingularMatrix(format!(
            "{context}: predictor column {j} has zero or non-finite norm"
        )));
    }
    if qr.rank() < p {
        return Err(SoError::SingularMatrix(format!(
            "{context}: design matrix is rank-deficient (rank {} < {p})",
            qr.rank()
        )));
    }
    let (beta, beta_eq, y_scale) = solve_equilibrated_qr_rhs_parts(&qr, &scales, &is_zero, y)?;
    Ok(EquilibratedOlsFactor {
        qr,
        scales,
        beta,
        beta_eq,
        y_scale,
    })
}

fn solve_ols_full_rank_equilibrated(
    x: MatRef<'_, f64>,
    y: &[f64],
    rel_tol_rows: usize,
    context: &str,
) -> SoResult<Vec<f64>> {
    solve_ols_full_rank_equilibrated_parts(x, y, rel_tol_rows, context).map(|f| f.beta)
}

/// Exact $O(m p^2)$ centered leave-one-out OLS jackknife deltas via Sherman–Morrison
/// over equilibrated/rescaled QR, falling back to direct refit on any high-leverage
/// ($h_{ii} > 0.99$) or non-finite row.
fn compute_ols_loo_jackknife_deltas(
    x: MatRef<'_, f64>,
    y_work: &[f64],
    factor: &EquilibratedOlsFactor,
) -> Option<Vec<f64>> {
    let m = x.nrows();
    let p = x.ncols();
    if m <= p {
        return None;
    }
    let hat = factor.qr.hat_diag().ok()?;
    let eye = Mat::from_fn(p, p, |r, c| if r == c { 1.0 } else { 0.0 });
    let mut proj = Mat::<f64>::zeros(m, p);
    factor
        .qr
        .solve_x_xtx_inv_contrasts(eye.as_ref(), proj.as_mut())
        .ok()?;

    let mut deltas = Vec::with_capacity(m * p);
    let mut row_deltas = Vec::with_capacity(p);
    for i in 0..m {
        let y_scaled_i = y_work[i] / factor.y_scale;
        let mut yhat_scaled = NeumaierSum::new();
        for j in 0..p {
            yhat_scaled.add((x[(i, j)] / factor.scales[j]) * factor.beta_eq[j]);
        }
        let ei_scaled = y_scaled_i - yhat_scaled.sum();
        let hii = hat[i];
        let one_minus_h = 1.0 - hii;

        let mut need_direct =
            !ei_scaled.is_finite() || !hii.is_finite() || hii > 0.99 || one_minus_h <= 0.0;
        row_deltas.clear();
        if !need_direct {
            let factor_scaled = ei_scaled / one_minus_h;
            if !factor_scaled.is_finite() {
                need_direct = true;
            } else {
                for j in 0..p {
                    let delta_eq = -(factor_scaled * proj[(i, j)]);
                    if !delta_eq.is_finite() {
                        need_direct = true;
                        break;
                    }
                    match unscale_coef(delta_eq, factor.scales[j], factor.y_scale) {
                        Ok(d) => row_deltas.push(d),
                        Err(_) => {
                            need_direct = true;
                            break;
                        }
                    }
                }
            }
        }

        if need_direct {
            let mut x_sub = Mat::<f64>::zeros(m - 1, p);
            let mut y_sub = Vec::with_capacity(m - 1);
            let mut dst = 0usize;
            for src in 0..m {
                if src == i {
                    continue;
                }
                y_sub.push(y_work[src]);
                for j in 0..p {
                    x_sub[(dst, j)] = x[(src, j)];
                }
                dst += 1;
            }
            let Ok(direct_beta) = solve_ols_full_rank_equilibrated(
                x_sub.as_ref(),
                &y_sub,
                m - 1,
                "OlsModel LOO jackknife",
            ) else {
                return None;
            };
            for j in 0..p {
                let d = direct_beta[j] - factor.beta[j];
                if !d.is_finite() {
                    return None;
                }
                deltas.push(d);
            }
        } else {
            deltas.extend_from_slice(&row_deltas);
        }
    }
    Some(deltas)
}

/// Parallel centered leave-one-cluster-out (LOCO) OLS jackknife deltas for
/// `OneWayCluster` ($G \ge 3$).
fn compute_ols_loco_jackknife_deltas(
    x: MatRef<'_, f64>,
    y_work: &[f64],
    plan: &ResamplingPlan,
    g: usize,
    beta_work: &[f64],
) -> Option<Vec<f64>> {
    let m = x.nrows();
    let p = x.ncols();
    let per_cluster: Vec<Option<Vec<f64>>> = (0..g)
        .into_par_iter()
        .map(|drop_g| {
            let members = plan.cluster_members(drop_g)?;
            let n_kept = m.checked_sub(members.len())?;
            if n_kept < p {
                return None;
            }
            let mut dropped = vec![false; m];
            for &idx in members {
                dropped[idx] = true;
            }
            let mut x_sub = Mat::<f64>::zeros(n_kept, p);
            let mut y_sub = Vec::with_capacity(n_kept);
            let mut dst = 0usize;
            for src in 0..m {
                if dropped[src] {
                    continue;
                }
                y_sub.push(y_work[src]);
                for j in 0..p {
                    x_sub[(dst, j)] = x[(src, j)];
                }
                dst += 1;
            }
            let beta = solve_ols_full_rank_equilibrated(
                x_sub.as_ref(),
                &y_sub,
                n_kept,
                "OlsModel LOCO jackknife",
            )
            .ok()?;
            let mut delta = Vec::with_capacity(p);
            for j in 0..p {
                let d = beta[j] - beta_work[j];
                if !d.is_finite() {
                    return None;
                }
                delta.push(d);
            }
            Some(delta)
        })
        .collect();

    let mut flat = Vec::with_capacity(g * p);
    for maybe_delta in per_cluster {
        let delta = maybe_delta?;
        flat.extend_from_slice(&delta);
    }
    Some(flat)
}

/// Validate that `parsed` stays strictly within the first-slice raw-numeric OLS subset
/// (two-sided variable LHS, optional intercept, and single raw numeric column RHS terms).
pub(crate) fn validate_raw_numeric_ols_formula(
    caller: &str,
    parsed: &Formula,
    table: &TableView<'_>,
) -> SoResult<()> {
    match &parsed.lhs {
        None => {
            return Err(SoError::FormulaError(format!(
                "{caller} requires a two-sided formula with a response variable"
            )));
        }
        Some(Factor::Var(lhs_name)) => {
            if matches!(table.column(lhs_name), Ok(ColumnView::Categorical { .. })) {
                return Err(SoError::UnsupportedOperation(format!(
                    "{caller} does not support categorical response `{lhs_name}`"
                )));
            }
        }
        Some(other) => {
            return Err(SoError::UnsupportedOperation(format!(
                "{caller} does not yet support transformed response `{}`",
                other.canonical_name()
            )));
        }
    }

    if !parsed.fe_terms.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support absorbed fixed effects"
        )));
    }
    if parsed.iv.is_some() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support instrumental variables"
        )));
    }
    if !parsed.random_effects.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support random effects"
        )));
    }
    if !parsed.offsets.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support offset terms"
        )));
    }
    if parsed.contains_dot() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support `.` wildcard expansion"
        )));
    }

    for term in &parsed.terms {
        if term.factors.len() != 1 {
            return Err(SoError::UnsupportedOperation(format!(
                "{caller} does not yet support interaction term `{}`",
                term.name()
            )));
        }
        match &term.factors[0] {
            Factor::Var(col_name) => {
                if matches!(table.column(col_name), Ok(ColumnView::Categorical { .. })) {
                    return Err(SoError::UnsupportedOperation(format!(
                        "{caller} does not yet support categorical predictor `{col_name}`"
                    )));
                }
            }
            other => {
                return Err(SoError::UnsupportedOperation(format!(
                    "{caller} does not yet support formula transform `{}`",
                    other.canonical_name()
                )));
            }
        }
    }

    Ok(())
}

/// Outcome of target-specific leave-one-cluster-out estimability analysis for CR0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cr0Estimability {
    /// Target contrast remained unambiguously estimable across every candidate cluster drop.
    Estimable,
    /// Target contrast is structurally unidentifiable without at least one cluster.
    StructuralDependence(String),
    /// At least one candidate cluster drop was numerically ambiguous or had conflicting
    /// scale/rank evidence, with no definite structural dependence found on any cluster.
    NumericalUncertainty(String),
}

impl Cr0Estimability {
    /// Merge two leave-one-cluster-out outcomes under the strict priority lattice:
    /// `StructuralDependence > NumericalUncertainty > Estimable`.
    #[must_use]
    pub fn merge(self, other: Self) -> Self {
        match (self, other) {
            (dep @ Self::StructuralDependence(_), _) | (_, dep @ Self::StructuralDependence(_)) => {
                dep
            }
            (unc @ Self::NumericalUncertainty(_), _) | (_, unc @ Self::NumericalUncertainty(_)) => {
                unc
            }
            (Self::Estimable, Self::Estimable) => Self::Estimable,
        }
    }
}

/// Stage-2 OLS quantities retained solely when computing generated-column row adjoints
/// $\alpha_i = h_k e_i - \hat{\gamma}_k z_{W,i}$ without refitting or extra factorization.
pub(crate) struct Stage2AdjointContext {
    pub(crate) coefficients: Vec<f64>,
    pub(crate) residuals: Vec<f64>,
    pub(crate) proj_target: Vec<f64>,
    pub(crate) h_entries: Vec<(usize, f64)>,
    pub(crate) h_diag_entries: Vec<(usize, f64)>,
}

/// Raw single-fit OLS outputs returned prior to [`Estimate`] assembly so Stage-2 generated-column
/// callers can fold predictor quantization error bounds into `value_err_bound`.
pub(crate) struct OlsLocalParts {
    pub(crate) beta_hi: f64,
    pub(crate) beta_lo: f64,
    pub(crate) beta_err: f64,
    pub(crate) signed: Vec<f64>,
    pub(crate) cr0: Cr0Estimability,
    pub(crate) ctx: Option<Stage2AdjointContext>,
}

/// Pre-screened candidate-cluster state shared by single-stage OLS and multi-stage CR0 checks.
pub(crate) struct Cr0PreScreen {
    pub(crate) cluster_counts: Vec<usize>,
    pub(crate) candidates: Vec<usize>,
    pub(crate) col_max_abs: Vec<f64>,
    pub(crate) col_rms_scale: Vec<f64>,
    pub(crate) base_uncertainty: Option<String>,
}

/// Detect unweighted binary-treatment OLS (`p == 2`, one exact all-ones column and the
/// other column `j1` strictly in `{0.0, 1.0}`), returning `Some(j1)`.
pub(crate) fn detect_binary_treatment_design(
    x: MatRef<'_, f64>,
    intercept_col: Option<usize>,
) -> Option<usize> {
    if x.ncols() != 2 {
        return None;
    }
    let j0 = intercept_col?;
    let j1 = 1 - j0;
    let m = x.nrows();
    for i in 0..m {
        let v = x[(i, j1)];
        if v != 0.0 && v != 1.0 {
            return None;
        }
    }
    Some(j1)
}

/// Analytical two-arm OLS producer for exact `[1, t]` / `[t, 1]` binary-treatment designs.
///
/// Computes arm means and centered residuals in exact-shifted coordinates via the shared
/// TwoSum mean kernel so swapping control/treated row order within paired clusters preserves
/// bit-exact slope contributions `-(y_i - ybar_0) / n_0` (control) and `(y_i - ybar_1) / n_1`
/// (treated), avoiding spurious QR/Cholesky rounding noise on degenerate CR0 designs.
fn solve_binary_treatment_ols_estimate(
    rows: &Rows,
    x: MatRef<'_, f64>,
    y: &[f64],
    j1: usize,
    column_index: usize,
    gen_col_indices: &[usize],
    need_h_diag: bool,
) -> SoResult<OlsLocalParts> {
    let m = y.len();
    let j0 = 1 - j1;
    let exact_shift = select_exact_response_shift(y);
    let y_work = exact_shift.as_ref().map_or(y, |(_, ys)| ys.as_slice());

    let mut y0 = Vec::new();
    let mut y1 = Vec::new();
    for (i, &yi) in y_work.iter().enumerate() {
        if x[(i, j1)] == 0.0 {
            y0.push(yi);
        } else {
            y1.push(yi);
        }
    }
    if y0.is_empty() || y1.is_empty() {
        return Err(SoError::SingularMatrix(
            "OlsModel::estimate requires a full-column-rank design matrix (rank 1 < 2 columns)"
                .to_owned(),
        ));
    }

    let m0 = accurate_mean_and_residuals(&y0)?;
    let m1 = accurate_mean_and_residuals(&y1)?;
    let n0_f = y0.len() as f64;
    let n1_f = y1.len() as f64;
    let need_ctx = !gen_col_indices.is_empty();
    let mut residuals_all = if need_ctx {
        Vec::with_capacity(m)
    } else {
        Vec::new()
    };
    let mut proj_target = if need_ctx {
        Vec::with_capacity(m)
    } else {
        Vec::new()
    };

    let (beta_hi, beta_lo, beta_err, signed) = if column_index == j1 {
        let ((b_hi, b_lo), step_err) = dd_add_with_err(m1.mean, m1.mean_lo, -m0.mean, -m0.mean_lo)?;
        let err = m0.err_bound + m1.err_bound + step_err;
        if !err.is_finite() {
            return Err(SoError::NumericalInstability(
                "OlsModel::estimate: binary-treatment slope error bound overflowed".to_owned(),
            ));
        }
        let mut signed = Vec::with_capacity(m);
        let mut k0 = 0usize;
        let mut k1 = 0usize;
        for i in 0..m {
            let (r, z, c) = if x[(i, j1)] == 0.0 {
                let r0 = m0.residuals[k0];
                k0 += 1;
                let c0 = if r0 == 0.0 { 0.0 } else { -r0 / n0_f };
                (r0, -1.0 / n0_f, c0)
            } else {
                let r1 = m1.residuals[k1];
                k1 += 1;
                let c1 = if r1 == 0.0 { 0.0 } else { r1 / n1_f };
                (r1, 1.0 / n1_f, c1)
            };
            if !c.is_finite() || (r != 0.0 && c == 0.0) {
                return Err(SoError::NumericalInstability(format!(
                    "OlsModel::estimate: nonzero contribution not representable at local index {i}"
                )));
            }
            signed.push(c);
            if need_ctx {
                residuals_all.push(r);
                proj_target.push(z);
            }
        }
        (b_hi, b_lo, err, signed)
    } else {
        let (b_hi, b_lo, err) = if let Some((shift, _)) = exact_shift {
            let ((hi, lo), step_err) = dd_add_with_err(shift, 0.0, m0.mean, m0.mean_lo)?;
            let total_err = m0.err_bound + step_err;
            if !total_err.is_finite() {
                return Err(SoError::NumericalInstability(
                    "OlsModel::estimate: binary-treatment intercept error bound overflowed"
                        .to_owned(),
                ));
            }
            (hi, lo, total_err)
        } else {
            (m0.mean, m0.mean_lo, m0.err_bound)
        };
        let mut signed = Vec::with_capacity(m);
        let mut k0 = 0usize;
        let mut k1 = 0usize;
        for i in 0..m {
            if x[(i, j1)] == 0.0 {
                let r0 = m0.residuals[k0];
                k0 += 1;
                let c0 = if r0 == 0.0 { 0.0 } else { r0 / n0_f };
                if !c0.is_finite() || (r0 != 0.0 && c0 == 0.0) {
                    return Err(SoError::NumericalInstability(format!(
                        "OlsModel::estimate: nonzero contribution not representable at local index {i}"
                    )));
                }
                signed.push(c0);
                if need_ctx {
                    residuals_all.push(r0);
                    proj_target.push(1.0 / n0_f);
                }
            } else {
                signed.push(0.0);
                if need_ctx {
                    let r1 = m1.residuals[k1];
                    k1 += 1;
                    residuals_all.push(r1);
                    proj_target.push(0.0);
                }
            }
        }
        (b_hi, b_lo, err, signed)
    };

    let ctx = if need_ctx {
        let intercept_val = if let Some((shift, _)) = exact_shift {
            shift + m0.mean
        } else {
            m0.mean
        };
        let slope_val = m1.mean - m0.mean;
        let mut coeffs = vec![0.0_f64; 2];
        coeffs[j0] = intercept_val;
        coeffs[j1] = slope_val;
        let h_entries = gen_col_indices
            .iter()
            .map(|&k| {
                let h = if k == j0 && column_index == j0 {
                    1.0 / n0_f
                } else if k == j1 && column_index == j1 {
                    1.0 / n0_f + 1.0 / n1_f
                } else {
                    -1.0 / n0_f
                };
                (k, h)
            })
            .collect();
        let h_diag_entries = if need_h_diag {
            gen_col_indices
                .iter()
                .map(|&k| {
                    let h_kk = if k == j0 {
                        1.0 / n0_f
                    } else {
                        1.0 / n0_f + 1.0 / n1_f
                    };
                    (k, h_kk)
                })
                .collect()
        } else {
            Vec::new()
        };
        Some(Stage2AdjointContext {
            coefficients: coeffs,
            residuals: residuals_all,
            proj_target,
            h_entries,
            h_diag_entries,
        })
    } else {
        None
    };

    let cr0 = if let (Some(root_n_clusters), Some(cluster_codes)) =
        (rows.root_n_clusters(), rows.cluster_codes())
    {
        let inv_n0 = 1.0 / n0_f;
        let inv_n1 = 1.0 / n1_f;
        let hat_diag: Vec<f64> = (0..m)
            .map(|i| if x[(i, j1)] == 0.0 { inv_n0 } else { inv_n1 })
            .collect();
        check_ols_cr0_estimability(
            x,
            &hat_diag,
            root_n_clusters,
            cluster_codes,
            column_index,
            false,
        )?
    } else {
        Cr0Estimability::Estimable
    };

    Ok(OlsLocalParts {
        beta_hi,
        beta_lo,
        beta_err,
        signed,
        cr0,
        ctx,
    })
}

/// Residuals in the exact-shifted coordinates used by the OLS solve.
/// Near collinearity can leave only a few bits after cancellation in Xβ.
/// On QR fallback, round y − Xβ once, so power-of-two rescaling cannot
/// change the accumulation path or discard small coefficients.
pub(crate) fn ols_work_residuals(
    x: MatRef<'_, f64>,
    y: &[f64],
    beta: &[f64],
    used_qr_fallback: bool,
    caller: &str,
) -> SoResult<Vec<f64>> {
    if used_qr_fallback {
        return y
            .iter()
            .enumerate()
            .map(|(i, &yi)| {
                let terms = beta.iter().enumerate().map(|(j, &b)| [-x[(i, j)], b, 1.0]);
                so_linalg::sum_triple_products(std::iter::once([yi, 1.0, 1.0]).chain(terms))
                    .map_err(|err| match err {
                        SoError::NumericalInstability(detail) => SoError::NumericalInstability(
                            format!("{caller}: residual at local index {i}: {detail}"),
                        ),
                        other => other,
                    })
            })
            .collect();
    }

    let mut residuals = mat_vec_mul(x, beta)?;
    for (i, (r, &yi)) in residuals.iter_mut().zip(y).enumerate() {
        *r = yi - *r;
        if !r.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "{caller}: non-finite residual at local index {i}"
            )));
        }
    }
    Ok(residuals)
}

/// Core single-fit OLS producer shared by [`OlsModel::estimate`] and [`OlsModel::estimate_formula`].
fn solve_ols_estimate(
    rows: &Rows,
    x: MatRef<'_, f64>,
    y: &[f64],
    column_index: usize,
    label: &str,
) -> SoResult<Estimate> {
    let parts = solve_ols_local_parts(rows, x, y, column_index, &[], false)?;
    let mut est = Estimate::from_contributions_two_part(
        rows,
        parts.beta_hi,
        parts.beta_lo,
        parts.beta_err,
        &parts.signed,
        label,
    )?;
    match parts.cr0 {
        Cr0Estimability::Estimable => {}
        Cr0Estimability::StructuralDependence(reason) => {
            est = est.with_cr0_restriction(reason, 1)?;
        }
        Cr0Estimability::NumericalUncertainty(reason) => {
            est = est.with_cr0_numerical_uncertainty(reason)?;
        }
    }
    Ok(est)
}

/// Core single-fit OLS producer returning raw local estimate parts plus optional
/// [`Stage2AdjointContext`] for generated regressor column indices `gen_col_indices`
/// without refitting or duplicating the factorization.
pub(crate) fn solve_ols_local_parts(
    rows: &Rows,
    x: MatRef<'_, f64>,
    y: &[f64],
    column_index: usize,
    gen_col_indices: &[usize],
    need_h_diag: bool,
) -> SoResult<OlsLocalParts> {
    #[cfg(test)]
    bump_solver_count(|c| c.scalar_solves += 1);
    let (m, p) = validate_xy("OlsModel::estimate", x, y)?;
    if m != rows.len() {
        return Err(SoError::DimensionMismatch {
            context: "OlsModel::estimate rows".to_owned(),
            expected: rows.len(),
            actual: m,
        });
    }
    if column_index >= p {
        return Err(SoError::InvalidInput(format!(
            "OlsModel::estimate: column_index {column_index} out of bounds for {p} column(s)"
        )));
    }
    if m <= p {
        return Err(SoError::InsufficientObservations {
            context: "OlsModel::estimate residual degrees of freedom".to_owned(),
            required: p + 1,
            actual: m,
        });
    }

    let need_ctx = !gen_col_indices.is_empty();
    let intercept_col = exact_unit_intercept_column(x);

    // Single exact unit-intercept column (`X = [1, ..., 1]^T`): reuse the shared accurate
    // TwoSum mean & contribution path directly so constant/paired designs retain exact zeros
    // and two-part scalar precision.
    if p == 1 && intercept_col == Some(0) {
        let parts = mean_estimate_parts(y)?;
        let ctx = if need_ctx {
            let residuals: Vec<f64> = parts
                .contributions
                .iter()
                .map(|&c| c * (m as f64))
                .collect();
            let inv_m = 1.0 / (m as f64);
            let h_diag_entries = if need_h_diag {
                gen_col_indices.iter().map(|&k| (k, inv_m)).collect()
            } else {
                Vec::new()
            };
            Some(Stage2AdjointContext {
                coefficients: vec![parts.mean],
                residuals,
                proj_target: vec![inv_m; m],
                h_entries: gen_col_indices.iter().map(|&k| (k, inv_m)).collect(),
                h_diag_entries,
            })
        } else {
            None
        };
        return Ok(OlsLocalParts {
            beta_hi: parts.mean,
            beta_lo: parts.mean_lo,
            beta_err: parts.err_bound,
            signed: parts.contributions,
            cr0: Cr0Estimability::Estimable,
            ctx,
        });
    }

    // Exact binary-treatment design (`[1, t]` or `[t, 1]` with `t in {0, 1}`): use analytical
    // two-arm means and residuals in exact-shifted coordinates so within-cluster row swaps
    // preserve exact CR0 cancellation without QR/Cholesky residual drift.
    if let Some(j1) = detect_binary_treatment_design(x, intercept_col) {
        return solve_binary_treatment_ols_estimate(
            rows,
            x,
            y,
            j1,
            column_index,
            gen_col_indices,
            need_h_diag,
        );
    }

    let has_clusters = rows.root_n_clusters().is_some();
    let exact_shift =
        intercept_col.and_then(|j0| select_exact_response_shift(y).map(|(s, ys)| (j0, s, ys)));
    let y_work = exact_shift.as_ref().map_or(y, |(_, _, ys)| ys.as_slice());

    let mut chol_result = None;
    if let Some((coeffs, xtx_inv, hat_opt)) = try_equilibrated_cholesky_ls(x, y_work, has_clusters)?
    {
        let dir: Vec<f64> = (0..p).map(|k| xtx_inv[(k, column_index)]).collect();
        let proj = cholesky_candidate(mat_vec_mul(x, &dir))?;
        let h_entries: Vec<(usize, f64)> = gen_col_indices
            .iter()
            .map(|&k| (k, xtx_inv[(k, column_index)]))
            .collect();
        let h_diag_entries: Vec<(usize, f64)> = if need_h_diag {
            gen_col_indices
                .iter()
                .map(|&k| (k, xtx_inv[(k, k)]))
                .collect()
        } else {
            Vec::new()
        };
        if let Some(proj) = proj
            && coeffs.iter().all(|v| v.is_finite())
            && h_entries.iter().all(|(_, h)| h.is_finite())
            && h_diag_entries.iter().all(|(_, h)| h.is_finite())
            && hat_opt
                .as_ref()
                .is_none_or(|hat| hat.iter().all(|v| v.is_finite()))
        {
            chol_result = Some((coeffs, proj, hat_opt, h_entries, h_diag_entries));
        }
    }

    let (coefficients, proj, hat_diag, h_entries, h_diag_entries, used_qr_fallback) = if let Some(
        (coeffs, proj, hat_opt, h_entries, h_diag_entries),
    ) =
        chol_result
    {
        (coeffs, proj, hat_opt, h_entries, h_diag_entries, false)
    } else {
        #[cfg(test)]
        bump_solver_count(|c| c.qr_fallbacks += 1);
        let (qr, scales, is_zero, _x_eq) = factor_equilibrated_qr_mat(x, m)?;
        if qr.rank() < p || is_zero.iter().any(|&z| z) {
            return Err(SoError::SingularMatrix(format!(
                "OlsModel::estimate requires a full-column-rank design matrix (rank {} < {p} columns)",
                qr.rank()
            )));
        }
        let coeffs_eq = col_to_vec(qr.solve_ls(col_ref_from_slice(y_work))?.as_ref());
        let mut coefficients = Vec::with_capacity(p);
        for (&b, &s) in coeffs_eq.iter().zip(scales.iter()) {
            let unscaled = b / s;
            if !unscaled.is_finite() || (b != 0.0 && unscaled == 0.0) {
                return Err(SoError::NumericalInstability(
                    "OlsModel::estimate: unscaled coefficient overflowed or underflowed binary64"
                        .to_owned(),
                ));
            }
            coefficients.push(unscaled);
        }
        let mut e_j = vec![0.0_f64; p];
        e_j[column_index] = 1.0;
        let s_col = scales[column_index];
        let mut proj = qr.solve_x_xtx_inv_contrast(&e_j)?;
        for slot in &mut proj {
            let orig = *slot;
            *slot = orig / s_col;
            if !slot.is_finite() || (orig != 0.0 && *slot == 0.0) {
                return Err(SoError::NumericalInstability(
                    "OlsModel::estimate: projection vector overflowed or underflowed binary64"
                        .to_owned(),
                ));
            }
        }
        let mut h_entries = Vec::with_capacity(gen_col_indices.len());
        let mut h_diag_entries = if need_h_diag {
            Vec::with_capacity(gen_col_indices.len())
        } else {
            Vec::new()
        };
        for &k in gen_col_indices {
            let mut e_k = vec![0.0_f64; p];
            e_k[k] = 1.0;
            let h_k_eq = qr.solve_xtx_inv_bilinear(&e_k, &e_j)?;
            let h_k = (h_k_eq / scales[k]) / s_col;
            if !h_k.is_finite() || (h_k_eq != 0.0 && h_k == 0.0) {
                return Err(SoError::NumericalInstability(format!(
                    "OlsModel::estimate: inverse Gram entry ({k}, {column_index}) overflowed or underflowed binary64"
                )));
            }
            h_entries.push((k, h_k));
            if need_h_diag {
                let h_kk = if k == column_index {
                    h_k
                } else {
                    let h_kk_eq = qr.solve_xtx_inv_bilinear(&e_k, &e_k)?;
                    let val = (h_kk_eq / scales[k]) / scales[k];
                    if !val.is_finite() || (h_kk_eq != 0.0 && val == 0.0) {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsModel::estimate: inverse Gram diagonal ({k}, {k}) overflowed or underflowed binary64"
                        )));
                    }
                    val
                };
                h_diag_entries.push((k, h_kk));
            }
        }
        let hat_diag = has_clusters.then(|| qr.hat_diag()).transpose()?;
        (
            coefficients,
            proj,
            hat_diag,
            h_entries,
            h_diag_entries,
            true,
        )
    };

    let residuals = ols_work_residuals(
        x,
        y_work,
        &coefficients,
        used_qr_fallback,
        "OlsModel::estimate",
    )?;
    let mut signed = Vec::with_capacity(m);
    for (i, (&ei, &zi)) in residuals.iter().zip(proj.iter()).enumerate() {
        let ci = zi * ei;
        if !ci.is_finite() || (zi != 0.0 && ei != 0.0 && ci == 0.0) {
            return Err(SoError::NumericalInstability(format!(
                "OlsModel::estimate: nonzero contribution not representable at local index {i}"
            )));
        }
        signed.push(ci);
    }

    let (beta_hi, beta_lo) = match &exact_shift {
        Some((j0, shift, _)) if *j0 == column_index => two_sum(*shift, coefficients[column_index]),
        _ => (coefficients[column_index], 0.0),
    };
    if !beta_hi.is_finite() || !beta_lo.is_finite() {
        return Err(SoError::NumericalInstability(
            "OlsModel::estimate: target coefficient is non-finite".to_owned(),
        ));
    }

    let ctx = if need_ctx {
        let mut unshifted = coefficients;
        if let Some((j0, shift, _)) = &exact_shift {
            unshifted[*j0] += *shift;
        }
        Some(Stage2AdjointContext {
            coefficients: unshifted,
            residuals,
            proj_target: proj,
            h_entries,
            h_diag_entries,
        })
    } else {
        None
    };

    let cr0 = if let (Some(hat), Some(root_n_clusters), Some(cluster_codes)) = (
        hat_diag.as_deref(),
        rows.root_n_clusters(),
        rows.cluster_codes(),
    ) {
        check_ols_cr0_estimability(
            x,
            hat,
            root_n_clusters,
            cluster_codes,
            column_index,
            used_qr_fallback,
        )?
    } else {
        Cr0Estimability::Estimable
    };

    Ok(OlsLocalParts {
        beta_hi,
        beta_lo,
        beta_err: 0.0,
        signed,
        cr0,
        ctx,
    })
}

/// Compute $\|P_{\operatorname{null}} u\|_2$ from thin SVD right singular vectors $V$
/// at numerical rank `rank` for any unit direction vector `dir_unit` without catastrophic
/// cancellation near $1$.
pub(crate) fn target_null_distance_dir(v: MatRef<'_, f64>, rank: usize, dir_unit: &[f64]) -> f64 {
    let p = v.nrows();
    let k = v.ncols();
    if rank == 0 {
        return 1.0;
    }
    if k == p {
        if rank >= p {
            return 0.0;
        }
        let mut tail = Vec::with_capacity(p - rank);
        for q in rank..p {
            let mut dot = 0.0_f64;
            for (i, &di) in dir_unit.iter().enumerate() {
                dot += v[(i, q)] * di;
            }
            tail.push(dot);
        }
        return l2_norm(&tail);
    }
    let mut residual = dir_unit.to_vec();
    for q in 0..rank {
        let mut coeff = 0.0_f64;
        for (i, &di) in dir_unit.iter().enumerate() {
            coeff += v[(i, q)] * di;
        }
        for (i, slot) in residual.iter_mut().enumerate() {
            *slot -= v[(i, q)] * coeff;
        }
    }
    l2_norm(&residual)
}

/// Compute $\|P_{\operatorname{null}} e_j\|_2$ from thin SVD right singular vectors $V$
/// at numerical rank `rank` without catastrophic cancellation near $1$.
fn target_null_distance(v: MatRef<'_, f64>, rank: usize, column_index: usize) -> f64 {
    let mut e_j = vec![0.0_f64; v.nrows()];
    e_j[column_index] = 1.0;
    target_null_distance_dir(v, rank, &e_j)
}

/// Complementary unit-column-norm rank-drop check on the exact nonzero columns of $X_{-g}$.
///
/// When $X_{-g}$ drops rank under full-sample scaling yet $\|P_{\operatorname{null}} e_j\|_2$
/// looks small (e.g., because another column is tiny nonzero $2^{-36}$ rather than exact zero),
/// unit-normalizing each exact nonzero column tests the equivalent condition
/// $\operatorname{rank}(A) - \operatorname{rank}(A_{\setminus j}) = 1$ (target column outside
/// the span of the remaining nonzero columns). Returns `Ok(true)` only when both rank-drop
/// and unit-scaled null distance unambiguously confirm estimability; otherwise returns
/// `Ok(false)` (evidence conflict → deferred CR0 numerical uncertainty).
fn confirm_estimable_unit_scaled_complement(
    x: MatRef<'_, f64>,
    codes: &[usize],
    dropped_cluster: usize,
    remaining: usize,
    column_index: usize,
    dist_in_row_max: f64,
) -> Result<bool, String> {
    let m = x.nrows();
    let p = x.ncols();

    let mut nonzero_cols = Vec::with_capacity(p);
    let mut nz_max_abs = Vec::with_capacity(p);
    let mut nz_scaled_norm = Vec::with_capacity(p);
    let mut col_buf = vec![0.0_f64; remaining];

    for j in 0..p {
        let mut max_abs = 0.0_f64;
        for (i, &code) in codes.iter().enumerate() {
            if code != dropped_cluster {
                max_abs = max_abs.max(x[(i, j)].abs());
            }
        }
        if max_abs == 0.0 {
            continue;
        }
        if !max_abs.is_finite() {
            return Err("non-finite entry in leave-one-cluster-out submatrix".to_owned());
        }
        let mut dst = 0usize;
        for (i, &code) in codes.iter().enumerate() {
            if code != dropped_cluster {
                col_buf[dst] = x[(i, j)] / max_abs;
                dst += 1;
            }
        }
        let snorm = l2_norm(&col_buf);
        if !snorm.is_finite() || snorm == 0.0 {
            return Err("degenerate nonzero column norm in leave-one-cluster-out check".to_owned());
        }
        nonzero_cols.push(j);
        nz_max_abs.push(max_abs);
        nz_scaled_norm.push(snorm);
    }

    let Some(target_pos) = nonzero_cols.iter().position(|&c| c == column_index) else {
        return Ok(false);
    };
    let k_nz = nonzero_cols.len();
    if k_nz == 1 {
        // Every other column vanished identically to exact zero on X_{-g}.
        return Ok(true);
    }

    let mut a_unit = Mat::<f64>::zeros(remaining, k_nz);
    let mut a_drop = Mat::<f64>::zeros(remaining, k_nz - 1);
    let mut dst = 0usize;
    for (i, &code) in codes.iter().enumerate() {
        if code == dropped_cluster {
            continue;
        }
        let mut dcol = 0usize;
        for (pos, &orig_j) in nonzero_cols.iter().enumerate() {
            let val = (x[(i, orig_j)] / nz_max_abs[pos]) / nz_scaled_norm[pos];
            a_unit[(dst, pos)] = val;
            if pos != target_pos {
                a_drop[(dst, dcol)] = val;
                dcol += 1;
            }
        }
        dst += 1;
    }

    let svd_u = SvdSolver::factor_thin(a_unit.as_ref())
        .map_err(|err| format!("unit-scaled leave-one-cluster-out SVD failed: {err}"))?;
    let svd_d = SvdSolver::factor_thin(a_drop.as_ref())
        .map_err(|err| format!("unit-scaled complement SVD failed: {err}"))?;

    let s_u = svd_u.singular_values();
    let s_d = svd_d.singular_values();
    let s_max_u = s_u.first().copied().unwrap_or(0.0);
    if s_max_u <= 0.0 || !s_max_u.is_finite() {
        return Ok(false);
    }

    let base_rel = (m.max(k_nz) as f64) * f64::EPSILON;
    let s_ref = s_max_u.max(1.0);
    let tol_lo = base_rel * s_ref;
    let tol_hi = (1e3 * base_rel) * s_ref;

    let r_u_lo = s_u.iter().filter(|&&sv| sv > tol_lo).count();
    let r_u_hi = s_u.iter().filter(|&&sv| sv > tol_hi).count();
    let r_d_lo = s_d.iter().filter(|&&sv| sv > tol_lo).count();
    let r_d_hi = s_d.iter().filter(|&&sv| sv > tol_hi).count();

    let dr_lo = r_u_lo.saturating_sub(r_d_lo);
    let dr_hi = r_u_hi.saturating_sub(r_d_hi);
    if dr_lo != 1 || dr_hi != 1 {
        return Ok(false);
    }

    let u_dist_lo = target_null_distance(svd_u.v(), r_u_lo, target_pos);
    let u_dist_hi = target_null_distance(svd_u.v(), r_u_hi, target_pos);
    Ok(u_dist_lo <= dist_in_row_max && u_dist_hi <= dist_in_row_max)
}

/// Pre-screen candidate clusters for leave-one-cluster-out CR0 estimability.
///
/// On well-conditioned branches (`InterceptOnly`, `BinaryTreatment`, `EquilibratedChol`,
/// where $\kappa_2(\tilde{X}) < 10^3$), uses the certified fixed threshold
/// $\ell_g \ge 1 - 10^{-6}$ with zero column-scaling or SVD overhead when no high-leverage
/// cluster exists. On the `ColPivQrSolver` fallback branch, computes $\sigma_{\min}(\tilde{X})$
/// of the column-RMS-equilibrated full design and tightens the threshold dynamically to
/// $\tau(\tilde{X}) = \max(0,\, 1 - \max(10^{-6},\, 4 m p (\text{tol\_hi}/\sigma_{\min}(\tilde{X}))^2))$,
/// guaranteeing both $|\hat{\ell}_g - \ell_g| \ll 1 - \tau$ and $\sigma_{\min}(\tilde{X}_{-g}) > \text{tol\_hi}$
/// for every skipped cluster (or recording a fallback `base_uncertainty` when $\tilde{X}$ lies
/// inside the rank-ambiguity band).
pub(crate) fn prescreen_cr0_clusters(
    context: &str,
    x: MatRef<'_, f64>,
    hat_diag: &[f64],
    root_n_clusters: usize,
    codes: &[usize],
    used_qr_fallback: bool,
) -> SoResult<Option<Cr0PreScreen>> {
    const LEVERAGE_MARGIN: f64 = 1.0 - 1e-6;
    const DYNAMIC_FLOOR: f64 = 0.1;

    let m = x.nrows();
    let p = x.ncols();
    if codes.len() != m || hat_diag.len() != m {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} cluster leverage alignment"),
            expected: m,
            actual: codes.len().min(hat_diag.len()),
        });
    }

    let mut cluster_counts = vec![0usize; root_n_clusters];
    let mut cluster_leverage = vec![0.0_f64; root_n_clusters];
    for (&g, &h_i) in codes.iter().zip(hat_diag.iter()) {
        if !h_i.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "{context}: non-finite leverage diagonal"
            )));
        }
        let Some(count_slot) = cluster_counts.get_mut(g) else {
            return Err(SoError::InvalidInput(format!(
                "{context}: cluster code {g} out of bounds for {root_n_clusters} root cluster(s)"
            )));
        };
        *count_slot += 1;
        cluster_leverage[g] += h_i;
    }

    let active_clusters = cluster_counts.iter().filter(|&&c| c > 0).count();
    if active_clusters < 2 {
        // Fewer than 2 active clusters is already rejected by `so-infer` on CR0 requests.
        return Ok(None);
    }

    let compute_col_scales = || -> SoResult<(Vec<f64>, Vec<f64>)> {
        let sqrt_m = (m as f64).sqrt();
        let mut col_max_abs = vec![0.0_f64; p];
        let mut col_rms_scale = vec![0.0_f64; p];
        let mut col_buf = vec![0.0_f64; m];
        for j in 0..p {
            let mut max_abs = 0.0_f64;
            for i in 0..m {
                max_abs = max_abs.max(x[(i, j)].abs());
            }
            if !max_abs.is_finite() || max_abs == 0.0 {
                return Err(SoError::SingularMatrix(format!(
                    "{context}: design column {j} is identically zero"
                )));
            }
            for (i, slot) in col_buf.iter_mut().enumerate() {
                *slot = x[(i, j)] / max_abs;
            }
            let scaled_norm = l2_norm(&col_buf);
            if !scaled_norm.is_finite() || scaled_norm == 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "{context}: non-finite column norm at column {j}"
                )));
            }
            col_max_abs[j] = max_abs;
            col_rms_scale[j] = sqrt_m / scaled_norm;
        }
        Ok((col_max_abs, col_rms_scale))
    };

    if !used_qr_fallback {
        let candidates: Vec<usize> = (0..root_n_clusters)
            .filter(|&g| cluster_counts[g] > 0 && cluster_leverage[g] >= LEVERAGE_MARGIN)
            .collect();
        if candidates.is_empty() {
            return Ok(None);
        }
        let (col_max_abs, col_rms_scale) = compute_col_scales()?;
        return Ok(Some(Cr0PreScreen {
            cluster_counts,
            candidates,
            col_max_abs,
            col_rms_scale,
            base_uncertainty: None,
        }));
    }

    // ColPivQrSolver fallback branch: guard against Householder QR subspace rotation and
    // condition-number amplification depressing `hat_diag` below `1 - 1e-6`.
    let (col_max_abs, col_rms_scale) = compute_col_scales()?;
    let inv_sqrt_m = 1.0 / (m as f64).sqrt();
    let mut x_tilde = Mat::<f64>::zeros(m, p);
    for j in 0..p {
        let inv_norm = col_rms_scale[j] * inv_sqrt_m;
        for i in 0..m {
            x_tilde[(i, j)] = (x[(i, j)] / col_max_abs[j]) * inv_norm;
        }
    }

    let select_all_or_top = |counts: &[usize], lev: &[f64]| -> Vec<usize> {
        if active_clusters <= 10 * p {
            (0..root_n_clusters).filter(|&g| counts[g] > 0).collect()
        } else {
            (0..root_n_clusters)
                .filter(|&g| counts[g] > 0 && lev[g] >= DYNAMIC_FLOOR)
                .collect()
        }
    };

    let (candidates, base_uncertainty) = match SvdSolver::factor_thin(x_tilde.as_ref()) {
        Err(err) => (
            select_all_or_top(&cluster_counts, &cluster_leverage),
            Some(format!(
                "{context}: full-sample equilibrated SVD failed during CR0 pre-screen: {err}"
            )),
        ),
        Ok(svd) => {
            let s = svd.singular_values();
            let s_max = s.first().copied().unwrap_or(0.0);
            let s_min = if s.len() == p { s[p - 1] } else { 0.0 };
            let base_rel = (m.max(p) as f64) * f64::EPSILON;
            let s_ref = s_max.max(1.0);
            let tol_hi = (1e3 * base_rel) * s_ref;

            if !s_min.is_finite() || !s_max.is_finite() || s_min <= tol_hi {
                (
                    select_all_or_top(&cluster_counts, &cluster_leverage),
                    Some(format!(
                        "{context}: ill-conditioned design sits inside the CR0 rank-ambiguity band (sigma_min={s_min:.3e} <= tol_hi={tol_hi:.3e})"
                    )),
                )
            } else {
                let ratio = tol_hi / s_min;
                let slack = (1e-6_f64).max(4.0 * (m as f64) * (p as f64) * ratio * ratio);
                let tau = (1.0 - slack).max(0.0);
                if tau >= DYNAMIC_FLOOR {
                    let cands: Vec<usize> = (0..root_n_clusters)
                        .filter(|&g| cluster_counts[g] > 0 && cluster_leverage[g] >= tau)
                        .collect();
                    if cands.is_empty() {
                        return Ok(None);
                    }
                    (cands, None)
                } else if active_clusters <= 10 * p {
                    let cands: Vec<usize> = (0..root_n_clusters)
                        .filter(|&g| cluster_counts[g] > 0)
                        .collect();
                    (cands, None)
                } else {
                    let cands: Vec<usize> = (0..root_n_clusters)
                        .filter(|&g| cluster_counts[g] > 0 && cluster_leverage[g] >= DYNAMIC_FLOOR)
                        .collect();
                    (
                        cands,
                        Some(format!(
                            "{context}: ill-conditioned design (sigma_min={s_min:.3e}, dynamic CR0 margin {tau:.3e}) cannot certify all {active_clusters} clusters"
                        )),
                    )
                }
            }
        }
    };

    if candidates.is_empty() && base_uncertainty.is_none() {
        return Ok(None);
    }

    Ok(Some(Cr0PreScreen {
        cluster_counts,
        candidates,
        col_max_abs,
        col_rms_scale,
        base_uncertainty,
    }))
}

/// Target-specific leave-one-cluster-out CR0 estimability check across one or more target
/// columns of a full-rank whitened design matrix `x` ($m \times p$) with leverage diagonal
/// `hat_diag` and dense root cluster codes `cluster_codes` (`< root_n_clusters`).
///
/// Shares candidate-cluster leverage pre-screening and per-cluster thin SVDs across all
/// `target_cols`, merging evidence across candidate clusters under the order-independent
/// priority lattice `StructuralDependence > NumericalUncertainty > Estimable`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if any target index is `>= x.ncols()` or any cluster code
/// exceeds `root_n_clusters`, [`SoError::DimensionMismatch`] on shape mismatch, or
/// [`SoError::SingularMatrix`] / [`SoError::NumericalInstability`] if `x` or `hat_diag` is
/// degenerate or non-finite.
pub fn check_design_cr0_estimability(
    context: &str,
    x: MatRef<'_, f64>,
    hat_diag: &[f64],
    root_n_clusters: usize,
    cluster_codes: &[usize],
    target_cols: &[usize],
    used_qr_fallback: bool,
) -> SoResult<Vec<Cr0Estimability>> {
    const DIST_IN_ROW_MAX: f64 = 1e-10;
    const DIST_OUT_ROW_MIN: f64 = 1e-6;

    let m = x.nrows();
    let p = x.ncols();
    for &col in target_cols {
        if col >= p {
            return Err(SoError::InvalidInput(format!(
                "{context}: target column {col} out of bounds for design with {p} column(s)"
            )));
        }
    }
    if target_cols.is_empty() {
        return Ok(Vec::new());
    }

    let Some(prescreen) = prescreen_cr0_clusters(
        context,
        x,
        hat_diag,
        root_n_clusters,
        cluster_codes,
        used_qr_fallback,
    )?
    else {
        return Ok(vec![Cr0Estimability::Estimable; target_cols.len()]);
    };

    let base_rel = (m.max(p) as f64) * f64::EPSILON;
    let n_targets = target_cols.len();
    let mut structural: Vec<Option<String>> = vec![None; n_targets];
    let mut first_uncertainty: Vec<Option<String>> = vec![prescreen.base_uncertainty; n_targets];

    for g in prescreen.candidates {
        if structural.iter().all(Option::is_some) {
            break;
        }
        let remaining = m.saturating_sub(prescreen.cluster_counts[g]);
        if remaining == 0 {
            for slot in &mut structural {
                slot.get_or_insert_with(|| {
                    format!(
                        "{context}: target coefficient depends on a single cluster (no observations remain without that cluster)"
                    )
                });
            }
            break;
        }

        // Exact-zero target column on X_{-g} is immediate structural dependence.
        let mut need_svd = false;
        for (t_idx, &column_index) in target_cols.iter().enumerate() {
            if structural[t_idx].is_some() {
                continue;
            }
            let target_nonzero = cluster_codes
                .iter()
                .enumerate()
                .any(|(i, &code)| code != g && x[(i, column_index)] != 0.0);
            if !target_nonzero {
                structural[t_idx] = Some(format!(
                    "{context}: target coefficient (column {column_index}) is not estimable when one cluster is removed (target column vanishes outside that cluster)"
                ));
            } else {
                need_svd = true;
            }
        }
        if !need_svd {
            continue;
        }

        let inv_sqrt_rem = 1.0 / (remaining as f64).sqrt();
        let mut x_minus_g = Mat::<f64>::zeros(remaining, p);
        let mut dst = 0usize;
        for (i, &code) in cluster_codes.iter().enumerate() {
            if code == g {
                continue;
            }
            for j in 0..p {
                x_minus_g[(dst, j)] = (x[(i, j)] / prescreen.col_max_abs[j])
                    * prescreen.col_rms_scale[j]
                    * inv_sqrt_rem;
            }
            dst += 1;
        }

        let svd = match SvdSolver::factor_thin(x_minus_g.as_ref()) {
            Ok(s) => s,
            Err(err) => {
                for (t_idx, &column_index) in target_cols.iter().enumerate() {
                    if structural[t_idx].is_none() {
                        first_uncertainty[t_idx].get_or_insert_with(|| {
                            format!(
                                "leave-one-cluster-out SVD failed for column {column_index}: {err}"
                            )
                        });
                    }
                }
                continue;
            }
        };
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

        for (t_idx, &column_index) in target_cols.iter().enumerate() {
            if structural[t_idx].is_some() {
                continue;
            }
            let dist_lo = target_null_distance(svd.v(), rank_lo, column_index);
            let dist_hi = target_null_distance(svd.v(), rank_hi, column_index);

            if dist_lo >= DIST_OUT_ROW_MIN && dist_hi >= DIST_OUT_ROW_MIN {
                structural[t_idx] = Some(format!(
                    "{context}: target coefficient (column {column_index}) is not estimable when one cluster is removed (single-cluster structural dependence)"
                ));
                continue;
            }

            if dist_lo <= DIST_IN_ROW_MAX && dist_hi <= DIST_IN_ROW_MAX {
                if rank_lo == p && rank_hi == p {
                    continue;
                }
                // Deleted design dropped rank (or sits near full-rank cutoff): cross-check
                // unit-norm-balanced nonzero columns via rank(A) - rank(A_{\j}) == 1 so a tiny
                // nonzero link (e.g. 2^-36) cannot mask single-cluster dependence.
                match confirm_estimable_unit_scaled_complement(
                    x,
                    cluster_codes,
                    g,
                    remaining,
                    column_index,
                    DIST_IN_ROW_MAX,
                ) {
                    Ok(true) => continue,
                    Ok(false) => {
                        first_uncertainty[t_idx].get_or_insert_with(|| {
                            format!(
                                "leave-one-cluster-out estimability for column {column_index} has conflicting full-sample vs unit-column rank-drop evidence (null distances {dist_lo:.3e}, {dist_hi:.3e})"
                            )
                        });
                    }
                    Err(msg) => {
                        first_uncertainty[t_idx].get_or_insert(msg);
                    }
                }
                continue;
            }

            first_uncertainty[t_idx].get_or_insert_with(|| {
                format!(
                    "leave-one-cluster-out estimability for column {column_index} is numerically ambiguous near the rank tolerance (null distances {dist_lo:.3e}, {dist_hi:.3e})"
                )
            });
        }
    }

    Ok(structural
        .into_iter()
        .zip(first_uncertainty)
        .map(|(dep, unc)| {
            if let Some(reason) = dep {
                Cr0Estimability::StructuralDependence(reason)
            } else if let Some(reason) = unc {
                Cr0Estimability::NumericalUncertainty(reason)
            } else {
                Cr0Estimability::Estimable
            }
        })
        .collect())
}

/// Target-specific leave-one-cluster-out estimability check for CR0 inference.
pub(crate) fn check_ols_cr0_estimability(
    x: MatRef<'_, f64>,
    hat_diag: &[f64],
    root_n_clusters: usize,
    cluster_codes: impl ExactSizeIterator<Item = usize>,
    column_index: usize,
    used_qr_fallback: bool,
) -> SoResult<Cr0Estimability> {
    let codes: Vec<usize> = cluster_codes.collect();
    let mut outcomes = check_design_cr0_estimability(
        "OlsModel::estimate",
        x,
        hat_diag,
        root_n_clusters,
        &codes,
        &[column_index],
        used_qr_fallback,
    )?;
    Ok(outcomes.pop().unwrap_or(Cr0Estimability::Estimable))
}

/// Weighted Least Squares (WLS) estimator solving $\min_\beta \sum_i w_i (y_i - x_i^\top \beta)^2$
/// via column-pivoted QR on $(\sqrt{W} X, \sqrt{W} y)$.
#[derive(Debug, Clone, Copy, Default)]
pub struct WlsModel;

impl WlsModel {
    /// Fit WLS with non-negative precision weights `weights` (length $n$, positive sum).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are invalid, any weight is negative, or weights sum to zero.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: &[f64],
        col_names: Option<&[String]>,
    ) -> SoResult<LinearFit> {
        let (n, p) = validate_xy("WlsModel::fit", x, y)?;
        if weights.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "WlsModel::fit weights".to_owned(),
                expected: n,
                actual: weights.len(),
            });
        }
        validate_finite_slice("weights", weights)?;

        let mut sqrt_w = Vec::with_capacity(n);
        let mut w_sum = 0.0_f64;
        let mut log_w_sum = 0.0_f64;
        for (i, &wi) in weights.iter().enumerate() {
            if wi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "WlsModel::fit: weight at index {i} is negative ({wi})"
                )));
            }
            w_sum += wi;
            if wi > 0.0 {
                log_w_sum += wi.ln();
            }
            sqrt_w.push(wi.sqrt());
        }
        if w_sum <= 0.0 || !w_sum.is_finite() {
            return Err(SoError::InvalidInput(
                "WlsModel::fit: weights must have a strictly positive finite sum".to_owned(),
            ));
        }

        let x_w = Mat::from_fn(n, p, |i, j| sqrt_w[i] * x[(i, j)]);
        let y_w: Vec<f64> = y
            .iter()
            .zip(sqrt_w.iter())
            .map(|(&yi, &sw)| sw * yi)
            .collect();
        let names = resolve_col_names(p, col_names)?;

        assemble_linear_fit(LinearFitComponents {
            x_orig: x,
            y_orig: y,
            x_eff: x_w.as_ref(),
            y_eff: &y_w,
            is_unweighted: false,
            col_names: names,
            weights: Some(weights.to_vec()),
            log_lik_adjust: 0.5 * log_w_sum,
            encoding: None,
        })
    }
}

/// Generalized Least Squares (GLS) estimator with known SPD error covariance $\Sigma = L L^\top$
/// via exact Cholesky whitening $(L^{-1} X, L^{-1} y)$ followed by column-pivoted QR.
#[derive(Debug, Clone, Copy, Default)]
pub struct GlsModel;

impl GlsModel {
    /// Fit GLS given SPD error covariance matrix `sigma_cov` ($n \times n$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `sigma_cov` is not $n \times n$ SPD or inputs are invalid.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        sigma_cov: MatRef<'_, f64>,
        col_names: Option<&[String]>,
    ) -> SoResult<LinearFit> {
        let (n, p) = validate_xy("GlsModel::fit", x, y)?;
        if sigma_cov.nrows() != n || sigma_cov.ncols() != n {
            return Err(SoError::DimensionMismatch {
                context: "GlsModel::fit sigma_cov".to_owned(),
                expected: n,
                actual: if sigma_cov.nrows() != n {
                    sigma_cov.nrows()
                } else {
                    sigma_cov.ncols()
                },
            });
        }
        let chol = CholeskySolver::factor(sigma_cov)?;
        let x_white = chol.solve_lower_mat(x)?;
        let y_white = col_to_vec(chol.solve_lower(col_ref_from_slice(y))?.as_ref());
        let names = resolve_col_names(p, col_names)?;

        assemble_linear_fit(LinearFitComponents {
            x_orig: x,
            y_orig: y,
            x_eff: x_white.as_ref(),
            y_eff: &y_white,
            is_unweighted: false,
            col_names: names,
            weights: None,
            log_lik_adjust: -0.5 * chol.log_det(),
            encoding: None,
        })
    }
}

/// Fitted GLSAR (iterated Prais–Winsten / Cochrane–Orcutt AR($p$) GLS) result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlsarFit {
    /// Underlying GLS linear regression fit evaluated at the terminal $\hat{\rho}$.
    pub fit: LinearFit,
    /// Estimated autoregressive error coefficients $\hat{\rho} = (\hat{\rho}_1, \dots, \hat{\rho}_p)$.
    pub rho: Vec<f64>,
    /// Number of feasible-GLS iterations completed.
    pub iterations: usize,
    /// Whether $\|\hat{\rho}^{(t)} - \hat{\rho}^{(t-1)}\|_\infty \le \text{tol}$ was achieved.
    pub converged: bool,
}

/// Exact Schur–Cohn / reverse Levinson–Durbin causal stationarity check for AR($p$)
/// polynomial $1 - \sum_{k=1}^p \rho_k z^k$, requiring all reflection coefficients $|\kappa_m| < 0.999$.
fn is_stationary_ar(rho: &[f64]) -> bool {
    let p = rho.len();
    if p == 0 || !rho.iter().all(|v| v.is_finite()) {
        return false;
    }
    let mut a = rho.to_vec();
    for m in (1..=p).rev() {
        let kappa = a[m - 1];
        if !kappa.is_finite() || kappa.abs() >= 0.999 {
            return false;
        }
        if m > 1 {
            let denom = 1.0 - kappa * kappa;
            let mut prev = vec![0.0_f64; m - 1];
            for k in 0..(m - 1) {
                prev[k] = (a[k] + kappa * a[m - 2 - k]) / denom;
            }
            a = prev;
        }
    }
    true
}

/// Burg's maximum-entropy AR($p$) estimator guaranteed to produce causally stationary
/// reflection coefficients $|\kappa_m| \le 0.999 < 1$ for every order $p \ge 1$.
fn burg_stationary_ar(resid: &[f64], order: usize) -> Vec<f64> {
    let n = resid.len();
    let mut ef = resid.to_vec();
    let mut eb = resid.to_vec();
    let mut a = Vec::with_capacity(order);

    for m in 1..=order {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for t in m..n {
            num += ef[t] * eb[t - 1];
            den += ef[t] * ef[t] + eb[t - 1] * eb[t - 1];
        }
        let kappa = if den > 0.0 && den.is_finite() {
            (2.0 * num / den).clamp(-0.999, 0.999)
        } else {
            0.0
        };
        let mut a_new = vec![0.0_f64; m];
        for k in 0..(m - 1) {
            a_new[k] = a[k] - kappa * a[m - 2 - k];
        }
        a_new[m - 1] = kappa;
        a = a_new;

        for t in (m..n).rev() {
            let ef_prev = ef[t];
            let eb_prev = eb[t - 1];
            ef[t] = ef_prev - kappa * eb_prev;
            eb[t] = eb_prev - kappa * ef_prev;
        }
    }
    a
}

/// Generalized Least Squares with AR($p$) errors via iterated Prais–Winsten ($p = 1$) or
/// Cochrane–Orcutt ($p \ge 2$).
#[derive(Debug, Clone, Copy, Default)]
pub struct GlsarModel;

impl GlsarModel {
    /// Fit GLS with AR(`rho_order`) disturbances iteratively.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `rho_order == 0`, `max_iter == 0`, `tol <= 0`, or sample size is
    /// insufficient.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        rho_order: usize,
        max_iter: usize,
        tol: f64,
    ) -> SoResult<GlsarFit> {
        let (n, p) = validate_xy("GlsarModel::fit", x, y)?;
        if rho_order == 0 {
            return Err(SoError::InvalidInput(
                "GlsarModel::fit requires rho_order >= 1".to_owned(),
            ));
        }
        if max_iter == 0 {
            return Err(SoError::InvalidInput(
                "GlsarModel::fit requires max_iter >= 1".to_owned(),
            ));
        }
        validate_positive("tol", tol)?;
        let min_obs = p + rho_order + 2;
        if n < min_obs {
            return Err(SoError::InsufficientObservations {
                context: "GlsarModel::fit".to_owned(),
                required: min_obs,
                actual: n,
            });
        }

        let initial = OlsModel::fit(x, y, None)?;
        let mut resid = initial.residuals;
        let mut rho = vec![0.0_f64; rho_order];
        let mut converged = false;
        let mut iterations = 0usize;
        let names = resolve_col_names(p, None)?;

        let mut last_fit = None;
        for iter in 0..max_iter {
            iterations = iter + 1;

            // Estimate AR(rho_order) on current residuals via equilibrated QR, falling back to
            // Burg's strictly stationary AR(p) estimator whenever raw lag OLS leaves the causal
            // stationary region (|kappa_m| >= 0.999).
            let m = n - rho_order;
            let lag_x = Mat::from_fn(m, rho_order, |t, k| resid[t + rho_order - 1 - k]);
            let lag_y = &resid[rho_order..];
            let (ar_qr, ar_scales, ar_zero, _) = factor_equilibrated_qr_mat(lag_x.as_ref(), m)?;
            let mut rho_new = if ar_qr.rank() == rho_order && !ar_zero.iter().any(|&z| z) {
                let raw_eq = col_to_vec(ar_qr.solve_ls(col_ref_from_slice(lag_y))?.as_ref());
                raw_eq
                    .into_iter()
                    .zip(ar_scales.iter())
                    .map(|(v, &s)| v / s)
                    .collect::<Vec<f64>>()
            } else {
                burg_stationary_ar(&resid, rho_order)
            };
            if rho_order == 1 {
                rho_new[0] = rho_new[0].clamp(-0.999, 0.999);
            } else if !is_stationary_ar(&rho_new) {
                rho_new = burg_stationary_ar(&resid, rho_order);
            }

            let diff = rho_new
                .iter()
                .zip(rho.iter())
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
            rho = rho_new;

            // Apply Prais-Winsten (order 1, exact full sample) or Cochrane-Orcutt (order >= 2).
            let (fit_now, new_resid) = if rho_order == 1 {
                let r1 = rho[0];
                let scale0 = (1.0 - r1 * r1).sqrt();
                let x_star = Mat::from_fn(n, p, |t, j| {
                    if t == 0 {
                        scale0 * x[(0, j)]
                    } else {
                        x[(t, j)] - r1 * x[(t - 1, j)]
                    }
                });
                let mut y_star = Vec::with_capacity(n);
                y_star.push(scale0 * y[0]);
                for t in 1..n {
                    y_star.push(y[t] - r1 * y[t - 1]);
                }
                let fit = assemble_linear_fit(LinearFitComponents {
                    x_orig: x,
                    y_orig: y,
                    x_eff: x_star.as_ref(),
                    y_eff: &y_star,
                    is_unweighted: false,
                    col_names: names.clone(),
                    weights: None,
                    log_lik_adjust: 0.5 * (1.0 - r1 * r1).ln(),
                    encoding: None,
                })?;
                let res = fit.residuals.clone();
                (fit, res)
            } else {
                let x_sub = Mat::from_fn(m, p, |t, j| x[(t + rho_order, j)]);
                let y_sub = &y[rho_order..];
                let x_star = Mat::from_fn(m, p, |t, j| {
                    let idx = t + rho_order;
                    let mut val = x[(idx, j)];
                    for (k, &rk) in rho.iter().enumerate() {
                        val -= rk * x[(idx - 1 - k, j)];
                    }
                    val
                });
                let mut y_star = Vec::with_capacity(m);
                for t in 0..m {
                    let idx = t + rho_order;
                    let mut val = y[idx];
                    for (k, &rk) in rho.iter().enumerate() {
                        val -= rk * y[idx - 1 - k];
                    }
                    y_star.push(val);
                }
                let fit = assemble_linear_fit(LinearFitComponents {
                    x_orig: x_sub.as_ref(),
                    y_orig: y_sub,
                    x_eff: x_star.as_ref(),
                    y_eff: &y_star,
                    is_unweighted: false,
                    col_names: names.clone(),
                    weights: None,
                    log_lik_adjust: 0.0,
                    encoding: None,
                })?;
                let full_fitted = mat_vec_mul(x, &fit.coefficients)?;
                let res: Vec<f64> = y
                    .iter()
                    .zip(full_fitted.iter())
                    .map(|(&yi, &fi)| yi - fi)
                    .collect();
                (fit, res)
            };

            resid = new_resid;
            last_fit = Some(fit_now);
            if diff <= tol {
                converged = true;
                break;
            }
        }

        let fit = last_fit.ok_or_else(|| {
            SoError::NumericalInstability("GlsarModel failed to produce a fit".to_owned())
        })?;
        Ok(GlsarFit {
            fit,
            rho,
            iterations,
            converged,
        })
    }
}

/// Fitted equality-constrained Restricted Least Squares ($\min \|y - X \beta\|_2^2$ s.t. $R \beta = q$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestrictedLsFit {
    /// Constrained parameter estimates $\hat{\beta}_R$.
    pub coefficients: Vec<f64>,
    /// Lagrange multipliers $\hat{\lambda}$ for the $m$ linear constraints.
    pub lagrange_multipliers: Vec<f64>,
    /// Asymptotic covariance matrix $\hat{\sigma}_R^2 (B - B R^\top (R B R^\top)^{-1} R B)$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Standard errors of $\hat{\beta}_R$.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics.
    pub t_values: Vec<f64>,
    /// Two-sided p-values.
    pub p_values: Vec<f64>,
    /// 95% confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Restricted fitted values $X \hat{\beta}_R$.
    pub fitted: Vec<f64>,
    /// Restricted residuals $y - X \hat{\beta}_R$.
    pub residuals: Vec<f64>,
    /// Restricted residual sum of squares.
    pub rss: f64,
    /// Restricted residual standard error $\hat{\sigma}_R$.
    pub sigma: f64,
    /// Restricted residual degrees of freedom `n - rank + n_restrictions`.
    pub df_resid: f64,
    /// Exact $F$-test comparing the restricted fit against unrestricted OLS.
    pub restriction_test: HypothesisTest,
}

/// Equality-constrained Restricted Least Squares solver ($R \beta = q$).
#[derive(Debug, Clone, Copy, Default)]
pub struct RestrictedLsModel;

impl RestrictedLsModel {
    /// Fit OLS subject to exact linear equality constraints $R \beta = q$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are invalid, $R$ has incompatible dimensions, or
    /// $R (X^\top X)^+ R^\top$ is singular.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        r_mat: MatRef<'_, f64>,
        q_vec: &[f64],
    ) -> SoResult<RestrictedLsFit> {
        let (n, p) = validate_xy("RestrictedLsModel::fit", x, y)?;
        let m = r_mat.nrows();
        if m == 0 {
            return Err(SoError::InvalidInput(
                "RestrictedLsModel::fit requires at least one constraint row".to_owned(),
            ));
        }
        if r_mat.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "RestrictedLsModel::fit R columns".to_owned(),
                expected: p,
                actual: r_mat.ncols(),
            });
        }
        if q_vec.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "RestrictedLsModel::fit q length".to_owned(),
                expected: m,
                actual: q_vec.len(),
            });
        }
        validate_finite_mat("r_mat", r_mat)?;
        validate_finite_slice("q_vec", q_vec)?;

        // Column-equilibrate X by exact powers of two and transform constraints R_tilde = R D_X^{-1},
        // then row-equilibrate R_tilde so X_eq, R_eq, and M_eq = R_eq B_eq R_eq^T stay O(1).
        let (qr_x, x_scales, x_zero, x_eq) = factor_equilibrated_qr_mat(x, n)?;
        let rank = qr_x.rank();
        if rank < p || x_zero.iter().any(|&z| z) {
            return Err(SoError::SingularMatrix(format!(
                "RestrictedLsModel::fit requires full-column-rank X (rank {rank} < {p})"
            )));
        }
        let df_unres = (n as f64) - (rank as f64);
        if df_unres <= 0.0 {
            return Err(SoError::InsufficientObservations {
                context: "RestrictedLsModel::fit unrestricted baseline".to_owned(),
                required: rank + 1,
                actual: n,
            });
        }

        let mut r_row_scales = Vec::with_capacity(m);
        let mut r_eq = Mat::<f64>::zeros(m, p);
        let mut q_eq = Vec::with_capacity(m);
        for k in 0..m {
            let mut row_max = 0.0_f64;
            for j in 0..p {
                let v = (r_mat[(k, j)] / x_scales[j]).abs();
                row_max = row_max.max(v);
            }
            if row_max == 0.0 || !row_max.is_finite() {
                return Err(SoError::SingularMatrix(format!(
                    "RestrictedLsModel::fit: constraint row {k} is identically zero"
                )));
            }
            let rs = so_linalg::exact_pow2_scale(row_max);
            r_row_scales.push(rs);
            for j in 0..p {
                r_eq[(k, j)] = (r_mat[(k, j)] / x_scales[j]) / rs;
            }
            q_eq.push(q_vec[k] / rs);
        }
        let r_eq_t = Mat::from_fn(p, m, |j, k| r_eq[(k, j)]);
        let qr_r = ColPivQrSolver::factor(r_eq_t.as_ref(), Some((p.max(m) as f64) * f64::EPSILON))?;
        if qr_r.rank() < m {
            return Err(SoError::SingularMatrix(format!(
                "RestrictedLsModel::fit: constraint matrix R is rank-deficient (rank {} < {m})",
                qr_r.rank()
            )));
        }

        let beta_ols_eq = col_to_vec(qr_x.solve_ls(col_ref_from_slice(y))?.as_ref());
        let bread_eq = qr_x.xtx_pinv()?;

        // M_eq = R_eq B_eq R_eq^T (m x m SPD).
        let rb_eq = mat_mul(r_eq.as_ref(), bread_eq.as_ref())?;
        let mut m_eq = mat_mul_t(rb_eq.as_ref(), r_eq.as_ref())?;
        symmetrize(&mut m_eq);
        let chol_m = CholeskySolver::factor(m_eq.as_ref())?;

        let r_beta_eq = mat_vec_mul(r_eq.as_ref(), &beta_ols_eq)?;
        let gap_eq: Vec<f64> = r_beta_eq
            .iter()
            .zip(q_eq.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let lambda_eq = col_to_vec(chol_m.solve(col_ref_from_slice(&gap_eq))?.as_ref());

        // beta_R_eq = beta_OLS_eq - (R_eq B_eq)^T lambda_eq.
        let mut beta_r_eq = beta_ols_eq.clone();
        for (j, coef) in beta_r_eq.iter_mut().enumerate() {
            let mut adj = 0.0_f64;
            for (k, &lk) in lambda_eq.iter().enumerate() {
                adj += rb_eq[(k, j)] * lk;
            }
            *coef -= adj;
        }
        let coefficients: Vec<f64> = beta_r_eq
            .iter()
            .zip(x_scales.iter())
            .map(|(&b, &s)| b / s)
            .collect();
        let lagrange_multipliers: Vec<f64> = lambda_eq
            .iter()
            .zip(r_row_scales.iter())
            .map(|(&l, &rs)| l / rs)
            .collect();

        let fitted_u = mat_vec_mul(x_eq.as_ref(), &beta_ols_eq)?;
        let rss_u: f64 = y
            .iter()
            .zip(fitted_u.iter())
            .map(|(&yi, &fi)| (yi - fi).powi(2))
            .sum();

        let fitted = mat_vec_mul(x_eq.as_ref(), &beta_r_eq)?;
        let residuals: Vec<f64> = y
            .iter()
            .zip(fitted.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();
        let rss: f64 = residuals.iter().map(|&r| r * r).sum();

        let df_resid = df_unres + (m as f64);
        let sigma2 = rss / df_resid;
        let sigma = sigma2.sqrt();

        // Exact restricted covariance in equilibrated coordinates, then unscaled via D_X^{-1} V_eq D_X^{-1}.
        let m_inv_rb = chol_m.solve_mat(rb_eq.as_ref())?;
        let mut vcov = Mat::<f64>::zeros(p, p);
        for i in 0..p {
            for j in i..p {
                let mut proj = 0.0_f64;
                for k in 0..m {
                    proj += rb_eq[(k, i)] * m_inv_rb[(k, j)];
                }
                let val = (sigma2 * (bread_eq[(i, j)] - proj)) / (x_scales[i] * x_scales[j]);
                vcov[(i, j)] = val;
                vcov[(j, i)] = val;
            }
        }
        symmetrize(&mut vcov);

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (t_values, p_values, conf_int) =
            t_inference(&coefficients, &std_errors, df_resid, 0.05)?;

        let mf = m as f64;
        let f_stat = if rss_u > 0.0 {
            ((rss - rss_u).max(0.0) / mf) / (rss_u / df_unres)
        } else if rss > 1e-24 {
            f64::INFINITY
        } else {
            0.0
        };
        let f_p = FisherF::new(mf, df_unres)?.sf(f_stat).clamp(0.0, 1.0);
        let restriction_test = HypothesisTest {
            test_name: "Linear restriction F-test".to_owned(),
            statistic: f_stat,
            p_value: f_p,
            df: Some(mf),
            alternative: so_core::Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        };

        Ok(RestrictedLsFit {
            coefficients,
            lagrange_multipliers,
            vcov,
            std_errors,
            t_values,
            p_values,
            conf_int,
            fitted,
            residuals,
            rss,
            sigma,
            df_resid,
            restriction_test,
        })
    }
}

/// Configuration for [`RollingOls::fit_with_config`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RollingOlsConfig {
    /// Missing-value policy (`MissingPolicy::Raise` default).
    ///
    /// Under `MissingPolicy::Omit`, any row with a `NaN` in `x` or `y` is omitted from
    /// windows containing it while `±Inf` still raises [`SoError::NonFiniteInput`].
    /// `MissingPolicy::Propagate` is rejected with [`SoError::InvalidInput`].
    pub missing_policy: MissingPolicy,
    /// Optional non-negative observation weights of length `n` (`w_t == 0.0` omits row `t`).
    pub weights: Option<Vec<f64>>,
    /// Minimum active observations required per window to emit finite estimates
    /// (defaults to `None`, meaning `p + 1`). Windows with fewer active rows or with
    /// `n_eff <= rank` or `rank == 0` emit `NaN` rows with exact `n_obs` and `rank`.
    pub min_n_obs: Option<usize>,
}

impl Default for RollingOlsConfig {
    fn default() -> Self {
        Self {
            missing_policy: MissingPolicy::Raise,
            weights: None,
            min_n_obs: None,
        }
    }
}

/// Rolling-window OLS / WLS estimation results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollingOlsResult {
    /// Rolling coefficient estimates of shape `(n - window + 1, p)`.
    #[serde(with = "serde_mat")]
    pub params: Mat<f64>,
    /// Rolling homoskedastic standard errors of shape `(n - window + 1, p)`.
    #[serde(with = "serde_mat")]
    pub std_errors: Mat<f64>,
    /// Rolling $R^2$ per window.
    pub r_squared: Vec<f64>,
    /// Rolling residual standard error $\hat{\sigma}$ per window.
    pub sigma: Vec<f64>,
    /// Per-window numerical rank $r_w \in \{0, \dots, p\}$ of the active design matrix.
    pub rank: Vec<usize>,
    /// Per-window active observation count $n_{\text{eff}, w} \in \{0, \dots, W\}$.
    pub n_obs: Vec<usize>,
    /// Rolling window length.
    pub window: usize,
}

/// Hybrid dispatch crossover $W^*(p) = \max(20, 2 p)$ (empirically calibrated in `--release`
/// across $p \in \{2, 3, 8, 16\}$): windows $W \le W^*(p)$ use zero-copy lean column-equilibrated
/// QR (`DirectLeanQr`), while $W > W^*(p)$ use subtraction-free Anchored Two-Stack Augmented
/// Orthogonal QR (`TwoStackQr`) in $O(T p^3)$ amortized time independent of $W$.
#[inline]
const fn rolling_twostack_threshold(p: usize) -> usize {
    let thresh = 2 * p;
    if thresh > 20 { thresh } else { 20 }
}

/// Overflow-safe planar Givens rotation `[c, s; -s, c] [a; b] = [r; 0]`.
#[inline]
fn givens_cs(a: f64, b: f64) -> (f64, f64, f64) {
    if b == 0.0 {
        return (1.0, 0.0, a);
    }
    if a == 0.0 {
        return (0.0, 1.0_f64.copysign(b), b.abs());
    }
    let r = a.hypot(b);
    (a / r, b / r, r)
}

/// Rotate a single augmented row `v` (length `d`) into an upper-triangular `d x d`
/// row-major factor `r_aug` in place ($2 d^2$ flops, zero allocation).
fn qr_push_row_in_place(r_aug: &mut [f64], d: usize, v: &mut [f64]) {
    for k in 0..d {
        let vk = v[k];
        if vk == 0.0 {
            continue;
        }
        let row_k = k * d;
        let (c, s, r_kk) = givens_cs(r_aug[row_k + k], vk);
        r_aug[row_k + k] = r_kk;
        for j in (k + 1)..d {
            let r_kj = r_aug[row_k + j];
            let vj = v[j];
            r_aug[row_k + j] = c * r_kj + s * vj;
            v[j] = -s * r_kj + c * vj;
        }
    }
}

/// Merge upper-triangular `r_right` (with optional on-the-fly rank-1 response re-anchoring
/// along `right_anchor_col` by `right_diff`) into upper-triangular `out` via band-aware
/// Givens rotations ($\approx \frac{2}{3} d^3$ flops, zero heap allocation).
fn merge_upper_triangular_in_place(
    out: &mut [f64],
    r_right: &[f64],
    d: usize,
    right_anchor_col: Option<usize>,
    right_diff: f64,
    v_scratch: &mut [f64],
) {
    let p = d - 1;
    for r in 0..d {
        let row_r = r * d;
        let mut any_nz = false;
        for j in r..d {
            let mut val = r_right[row_r + j];
            if j == p
                && right_diff != 0.0
                && let Some(ac) = right_anchor_col
                && r <= ac
            {
                val += right_diff * r_right[row_r + ac];
            }
            v_scratch[j] = val;
            if val != 0.0 {
                any_nz = true;
            }
        }
        if !any_nz {
            continue;
        }
        for k in r..d {
            let vk = v_scratch[k];
            if vk == 0.0 {
                continue;
            }
            let row_k = k * d;
            let (c, s, r_kk) = givens_cs(out[row_k + k], vk);
            out[row_k + k] = r_kk;
            for j in (k + 1)..d {
                let r_kj = out[row_k + j];
                let vj = v_scratch[j];
                out[row_k + j] = c * r_kj + s * vj;
                v_scratch[j] = -s * r_kj + c * vj;
            }
        }
    }
}

/// Associative, subtraction-free block summary node for Anchored `TwoStackQr`.
#[derive(Clone)]
struct WindowQrNode {
    /// Row-major `(p + 1) x (p + 1)` upper-triangular QR factor of
    /// `[W^{1/2} X, W^{1/2} (y - y_anchor * x_{anchor_col})]`.
    r_aug: Vec<f64>,
    n_eff: usize,
    w_sum: f64,
    /// Active exact constant anchor `(column_index, constant_column_value)`.
    anchor: Option<(usize, f64)>,
    y_anchor: f64,
    y_mean_rel: f64,
    /// Overflow/underflow-safe $\sqrt{M_{2, y}} = \sqrt{\sum w_i (y_i - \bar y_w)^2}$.
    y_m2_sqrt: f64,
    /// Overflow/underflow-safe $\sqrt{\sum w_i y_i^2}$ for uncentered $R^2$.
    y_ss_sqrt: f64,
    col_min: Vec<f64>,
    col_max: Vec<f64>,
    col_first: Vec<f64>,
}

impl WindowQrNode {
    fn new_identity(p: usize) -> Self {
        let d = p + 1;
        Self {
            r_aug: vec![0.0_f64; d * d],
            n_eff: 0,
            w_sum: 0.0,
            anchor: None,
            y_anchor: 0.0,
            y_mean_rel: 0.0,
            y_m2_sqrt: 0.0,
            y_ss_sqrt: 0.0,
            col_min: vec![f64::INFINITY; p],
            col_max: vec![f64::NEG_INFINITY; p],
            col_first: vec![0.0_f64; p],
        }
    }

    fn reset_identity(&mut self) {
        self.r_aug.fill(0.0);
        self.n_eff = 0;
        self.w_sum = 0.0;
        self.anchor = None;
        self.y_anchor = 0.0;
        self.y_mean_rel = 0.0;
        self.y_m2_sqrt = 0.0;
        self.y_ss_sqrt = 0.0;
        self.col_min.fill(f64::INFINITY);
        self.col_max.fill(f64::NEG_INFINITY);
        self.col_first.fill(0.0);
    }

    fn copy_from(&mut self, other: &Self) {
        self.r_aug.copy_from_slice(&other.r_aug);
        self.n_eff = other.n_eff;
        self.w_sum = other.w_sum;
        self.anchor = other.anchor;
        self.y_anchor = other.y_anchor;
        self.y_mean_rel = other.y_mean_rel;
        self.y_m2_sqrt = other.y_m2_sqrt;
        self.y_ss_sqrt = other.y_ss_sqrt;
        self.col_min.copy_from_slice(&other.col_min);
        self.col_max.copy_from_slice(&other.col_max);
        self.col_first.copy_from_slice(&other.col_first);
    }

    fn init_from_row(
        &mut self,
        x_row: &[f64],
        y_val: f64,
        weight: f64,
        valid: bool,
        global_anchor: Option<(usize, f64)>,
        v_scratch: &mut [f64],
    ) {
        let p = x_row.len();
        let d = p + 1;
        if !valid {
            self.reset_identity();
            return;
        }
        let sw = weight.sqrt();
        let anchor = global_anchor.or_else(|| (0..p).find(|&j| x_row[j] == 1.0).map(|j| (j, 1.0)));
        let (y_anchor, y_rel) = match anchor {
            Some((_, 1.0)) => (y_val, 0.0),
            Some((_, cx)) => {
                let a = y_val / cx;
                (a, (-a).mul_add(cx, y_val))
            }
            None => (0.0, y_val),
        };

        self.r_aug.fill(0.0);
        for j in 0..p {
            v_scratch[j] = sw * x_row[j];
        }
        v_scratch[p] = sw * y_rel;
        qr_push_row_in_place(&mut self.r_aug, d, v_scratch);

        self.n_eff = 1;
        self.w_sum = weight;
        self.anchor = anchor;
        self.y_anchor = y_anchor;
        self.y_mean_rel = y_rel;
        self.y_m2_sqrt = 0.0;
        self.y_ss_sqrt = sw * y_val.abs();
        self.col_min.copy_from_slice(x_row);
        self.col_max.copy_from_slice(x_row);
        self.col_first.copy_from_slice(x_row);
    }

    fn has_constant_column(&self) -> bool {
        if self.n_eff == 0 {
            return false;
        }
        for j in 0..self.col_first.len() {
            let first = self.col_first[j];
            if first.abs() <= 1e-12 {
                continue;
            }
            let tol = 1e-12 * first.abs().max(1.0);
            let max_dev = (self.col_max[j] - first)
                .abs()
                .max((self.col_min[j] - first).abs());
            if max_dev <= tol {
                return true;
            }
        }
        false
    }
}

/// Exact subtraction-free associative merge `out = left (+) right` with outlier-shielded
/// intercept re-anchoring and overflow/underflow-safe weighted Chan–Golub–LeVeque moments.
fn merge_nodes_into(
    left: &WindowQrNode,
    right: &WindowQrNode,
    out: &mut WindowQrNode,
    v_scratch: &mut [f64],
) {
    if left.n_eff == 0 {
        out.copy_from(right);
        return;
    }
    if right.n_eff == 0 {
        out.copy_from(left);
        return;
    }

    let p = left.col_first.len();
    let d = p + 1;

    for j in 0..p {
        out.col_min[j] = left.col_min[j].min(right.col_min[j]);
        out.col_max[j] = left.col_max[j].max(right.col_max[j]);
        out.col_first[j] = left.col_first[j];
    }

    let common_anchor = match (left.anchor, right.anchor) {
        (Some((al, cl)), Some((ar, cr)))
            if al == ar && cl == cr && out.col_min[al] == cl && out.col_max[al] == cl =>
        {
            Some((al, cl))
        }
        _ => None,
    };

    let (
        c_new,
        left_anchor_shift_col,
        left_diff,
        right_anchor_shift_col,
        right_diff,
        mean_l,
        mean_r,
    ) = if let Some((ac, cx)) = common_anchor {
        // Outlier-shielded anchor selection: pick the smaller-magnitude anchor so a
        // transient 1e8 response spike never inflates O(1) blocks.
        let c_new = if left.y_anchor.abs() <= right.y_anchor.abs() {
            left.y_anchor
        } else {
            right.y_anchor
        };
        let ld = left.y_anchor - c_new;
        let rd = right.y_anchor - c_new;
        (
            c_new,
            Some(ac),
            ld,
            Some(ac),
            rd,
            left.y_mean_rel + ld * cx,
            right.y_mean_rel + rd * cx,
        )
    } else {
        let ml = left.y_mean_rel + left.anchor.map_or(0.0, |(_, cx)| left.y_anchor * cx);
        let mr = right.y_mean_rel + right.anchor.map_or(0.0, |(_, cx)| right.y_anchor * cx);
        (
            0.0,
            left.anchor.map(|(ac, _)| ac),
            left.y_anchor,
            right.anchor.map(|(ac, _)| ac),
            right.y_anchor,
            ml,
            mr,
        )
    };

    // Copy left R_aug into `out` and apply p-flop rank-1 re-anchoring in place.
    out.r_aug.copy_from_slice(&left.r_aug);
    if left_diff != 0.0
        && let Some(ac) = left_anchor_shift_col
    {
        for k in 0..=ac {
            let row_k = k * d;
            out.r_aug[row_k + p] += left_diff * out.r_aug[row_k + ac];
        }
    }

    merge_upper_triangular_in_place(
        &mut out.r_aug,
        &right.r_aug,
        d,
        right_anchor_shift_col,
        right_diff,
        v_scratch,
    );

    let w_tot = left.w_sum + right.w_sum;
    let delta = mean_r - mean_l;
    out.n_eff = left.n_eff + right.n_eff;
    out.w_sum = w_tot;
    out.anchor = common_anchor;
    out.y_anchor = c_new;
    out.y_mean_rel = mean_l + delta * (right.w_sum / w_tot);
    let base_m2 = left.y_m2_sqrt.hypot(right.y_m2_sqrt);
    out.y_m2_sqrt = if delta == 0.0 {
        base_m2
    } else {
        let cross = delta.abs() * (left.w_sum / w_tot).sqrt() * right.w_sum.sqrt();
        base_m2.hypot(cross)
    };
    out.y_ss_sqrt = left.y_ss_sqrt.hypot(right.y_ss_sqrt);
}

/// Reusable scratch buffers for lean column-equilibrated QR window solves.
struct RollingWindowScratch {
    scales: Vec<f64>,
    is_zero: Vec<bool>,
    x_eq: Mat<f64>,
    x_raw: Mat<f64>,
    x_eff: Mat<f64>,
    y_raw: Vec<f64>,
    y_eff: Vec<f64>,
    w_act: Vec<f64>,
    resid_buf: Vec<f64>,
}

impl RollingWindowScratch {
    fn new(max_rows: usize, p: usize) -> Self {
        Self {
            scales: vec![1.0_f64; p],
            is_zero: vec![false; p],
            x_eq: Mat::<f64>::zeros(max_rows, p),
            x_raw: Mat::<f64>::zeros(max_rows, p),
            x_eff: Mat::<f64>::zeros(max_rows, p),
            y_raw: Vec::with_capacity(max_rows),
            y_eff: Vec::with_capacity(max_rows),
            w_act: Vec::with_capacity(max_rows),
            resid_buf: Vec::with_capacity(max_rows),
        }
    }
}

struct WindowSolveOutput {
    beta: Vec<f64>,
    beta_eq: Vec<f64>,
    y_scale_win: f64,
    se_factor: Vec<f64>,
    res_norm: f64,
    rank: usize,
    indep_cols: Vec<usize>,
}

/// Solve a compressed (`p x p` in `TwoStackQr`) or full (`m_eff x p` in `DirectLeanQr`)
/// window least-squares problem via column-equilibrated pivoted QR without materializing
/// unscaled `(X'X)^+` or squaring residuals (preventing overflow/underflow on extreme scales).
#[allow(
    clippy::too_many_arguments,
    reason = "zero-allocation scratch-reusing rolling QR kernel shared by DirectLeanQr and TwoStackQr"
)]
fn solve_rolling_qr_block(
    a: MatRef<'_, f64>,
    b: &[f64],
    n_obs_window: usize,
    extra_rho: f64,
    scales: &mut [f64],
    is_zero: &mut [bool],
    a_eq_buf: &mut Mat<f64>,
    resid_buf: &mut Vec<f64>,
) -> SoResult<Option<WindowSolveOutput>> {
    let m_rows = a.nrows();
    let p = a.ncols();
    compute_pow2_col_scales_into(a, scales, is_zero);
    if is_zero.iter().all(|&z| z) {
        return Ok(None);
    }

    for j in 0..p {
        if is_zero[j] {
            for i in 0..m_rows {
                a_eq_buf[(i, j)] = 0.0;
            }
        } else {
            let inv = scales[j];
            for i in 0..m_rows {
                a_eq_buf[(i, j)] = a[(i, j)] / inv;
            }
        }
    }

    let rel_tol = (n_obs_window.max(p) as f64) * f64::EPSILON;
    let qr = ColPivQrSolver::factor(
        a_eq_buf
            .as_ref()
            .subrows(0, m_rows)
            .map_err(so_linalg::map_error)?,
        Some(rel_tol),
    )?;
    let rank = qr.rank();
    if rank == 0 {
        return Ok(None);
    }
    if n_obs_window <= rank {
        return Ok(Some(WindowSolveOutput {
            beta: Vec::new(),
            beta_eq: Vec::new(),
            y_scale_win: 1.0,
            se_factor: Vec::new(),
            res_norm: f64::NAN,
            rank,
            indep_cols: Vec::new(),
        }));
    }

    let (beta, beta_eq, y_scale_win) = solve_equilibrated_qr_rhs_parts(&qr, scales, is_zero, b)?;
    let xtx_pinv_eq = qr.xtx_pinv()?;
    let mut se_factor = vec![0.0_f64; p];
    for j in 0..p {
        if !is_zero[j] {
            let f = xtx_pinv_eq[(j, j)].max(0.0).sqrt() / scales[j];
            if !f.is_finite() {
                return Err(SoError::NumericalInstability(
                    "RollingOls SE unscaling overflowed finite precision".to_owned(),
                ));
            }
            se_factor[j] = f;
        }
    }

    // Evaluate residuals in equilibrated O(1) coordinates so opposite-scale columns/responses
    // (e.g. a ~ 1e200, b ~ 1e-115 => subnormal beta ~ 1e-315) retain full 53-bit precision.
    resid_buf.clear();
    for (i, &bi) in b.iter().enumerate() {
        let bi_scaled = if y_scale_win == 1.0 {
            bi
        } else {
            bi / y_scale_win
        };
        let mut pred_eq = 0.0_f64;
        for j in 0..p {
            if !is_zero[j] {
                pred_eq += a_eq_buf[(i, j)] * beta_eq[j];
            }
        }
        resid_buf.push(bi_scaled - pred_eq);
    }
    let res_norm = (l2_norm(resid_buf) * y_scale_win).hypot(extra_rho);

    Ok(Some(WindowSolveOutput {
        beta,
        beta_eq,
        y_scale_win,
        se_factor,
        res_norm,
        rank,
        indep_cols: qr.independent_columns(),
    }))
}

/// Safely scale residual standard error `sig_work * y_scale * w_scale_sqrt` without spurious
/// intermediate overflow or underflow.
#[inline]
fn scale_sigma(sig_work: f64, y_scale: f64, w_scale_sqrt: f64) -> SoResult<f64> {
    if sig_work == 0.0 {
        return Ok(0.0);
    }
    let combined = y_scale * w_scale_sqrt;
    let sig_out = if combined.is_finite() && combined != 0.0 {
        sig_work * combined
    } else {
        (sig_work * y_scale) * w_scale_sqrt
    };
    if !sig_out.is_finite() {
        return Err(SoError::NumericalInstability(
            "RollingOls residual standard error overflowed finite precision".to_owned(),
        ));
    }
    Ok(sig_out)
}

/// Pre-allocated output buffers for `RollingOls` engines.
struct RollingOutputBuffers {
    params: Mat<f64>,
    std_errors: Mat<f64>,
    r_squared: Vec<f64>,
    sigma: Vec<f64>,
    ranks: Vec<usize>,
    n_obs: Vec<usize>,
}

impl RollingOutputBuffers {
    fn new(n_win: usize, p: usize) -> Self {
        Self {
            params: Mat::<f64>::zeros(n_win, p),
            std_errors: Mat::<f64>::zeros(n_win, p),
            r_squared: vec![f64::NAN; n_win],
            sigma: vec![f64::NAN; n_win],
            ranks: vec![0usize; n_win],
            n_obs: vec![0usize; n_win],
        }
    }

    fn write_nan(&mut self, start: usize, n_eff: usize, rank: usize) {
        let p = self.params.ncols();
        for j in 0..p {
            self.params[(start, j)] = f64::NAN;
            self.std_errors[(start, j)] = f64::NAN;
        }
        self.r_squared[start] = f64::NAN;
        self.sigma[start] = f64::NAN;
        self.ranks[start] = rank;
        self.n_obs[start] = n_eff;
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "direct unscaled write into RollingOutputBuffers without temporary allocations"
    )]
    fn write_valid(
        &mut self,
        start: usize,
        n_eff: usize,
        rank: usize,
        beta: &[f64],
        se_factor: &[f64],
        res_norm: f64,
        tss_norm: f64,
        x_scales: &[f64],
        y_scale: f64,
        w_scale_sqrt: f64,
    ) -> SoResult<()> {
        let p = beta.len();
        let df_resid = (n_eff - rank) as f64;
        let sig_work = res_norm / df_resid.sqrt();
        let r2 = if tss_norm > 0.0 {
            let ratio = res_norm / tss_norm;
            if ratio >= 1.0 {
                0.0
            } else {
                (1.0 - ratio * ratio).clamp(0.0, 1.0)
            }
        } else if res_norm == 0.0 {
            1.0
        } else {
            0.0
        };

        for j in 0..p {
            self.params[(start, j)] = unscale_coef(beta[j], x_scales[j], y_scale)?;
            let se_work = sig_work * se_factor[j];
            self.std_errors[(start, j)] = unscale_coef(se_work, x_scales[j], y_scale)?;
        }
        self.r_squared[start] = r2;
        self.sigma[start] = scale_sigma(sig_work, y_scale, w_scale_sqrt)?;
        self.ranks[start] = rank;
        self.n_obs[start] = n_eff;
        Ok(())
    }

    fn into_result(self, window: usize) -> RollingOlsResult {
        RollingOlsResult {
            params: self.params,
            std_errors: self.std_errors,
            r_squared: self.r_squared,
            sigma: self.sigma,
            rank: self.ranks,
            n_obs: self.n_obs,
            window,
        }
    }
}

struct PreparedRollingInputs {
    x_scaled: Option<Mat<f64>>,
    y_scaled: Option<Vec<f64>>,
    w_norm: Option<Vec<f64>>,
    valid_row: Vec<bool>,
    x_scales: Vec<f64>,
    y_scale: f64,
    w_scale_sqrt: f64,
    min_n_obs: usize,
    global_anchor: Option<(usize, f64)>,
}

/// Validate inputs & configuration for `RollingOls`, normalize extreme column/response/weight
/// scales by exact powers of two (0-ULP mantissa shift, zero allocation on ordinary inputs),
/// and precompute per-row validity masks.
fn prepare_rolling_inputs(
    x: MatRef<'_, f64>,
    y: &[f64],
    window: usize,
    config: &RollingOlsConfig,
) -> SoResult<PreparedRollingInputs> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "RollingOls::fit: design matrix must be non-empty, got {n}x{p}"
        )));
    }
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "RollingOls::fit response y".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    if window <= p {
        return Err(SoError::InvalidInput(format!(
            "RollingOls::fit requires window > n_features ({p}), got {window}"
        )));
    }
    if window > n {
        return Err(SoError::InsufficientObservations {
            context: "RollingOls::fit".to_owned(),
            required: window,
            actual: n,
        });
    }
    let min_n_obs = config.min_n_obs.unwrap_or(p + 1);
    if min_n_obs < 2 || min_n_obs > window {
        return Err(SoError::InvalidInput(format!(
            "RollingOlsConfig::min_n_obs must lie in [2, {window}], got {min_n_obs}"
        )));
    }

    if let Some(ref w) = config.weights {
        if w.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "RollingOls weights".to_owned(),
                expected: n,
                actual: w.len(),
            });
        }
        validate_finite_slice("weights", w)?;
        for (i, &wi) in w.iter().enumerate() {
            if wi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "RollingOls weight at index {i} must be non-negative, got {wi}"
                )));
            }
        }
    }

    let mut valid_row = vec![true; n];
    match config.missing_policy {
        MissingPolicy::Propagate => {
            return Err(SoError::InvalidInput(
                "RollingOls does not support MissingPolicy::Propagate; use MissingPolicy::Raise or MissingPolicy::Omit"
                    .to_owned(),
            ));
        }
        MissingPolicy::Raise => {
            validate_finite_mat("x", x)?;
            validate_finite_slice("y", y)?;
            if let Some(ref w) = config.weights {
                for (i, &wi) in w.iter().enumerate() {
                    if wi == 0.0 {
                        valid_row[i] = false;
                    }
                }
            }
        }
        MissingPolicy::Omit => {
            for (i, slot) in valid_row.iter_mut().enumerate() {
                let yi = y[i];
                if yi.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "y".to_owned(),
                        index: i,
                    });
                }
                let mut ok = !yi.is_nan();
                for j in 0..p {
                    let xij = x[(i, j)];
                    if xij.is_infinite() {
                        return Err(SoError::NonFiniteInput {
                            name: format!("x[:, {j}]"),
                            index: i,
                        });
                    }
                    if xij.is_nan() {
                        ok = false;
                    }
                }
                if let Some(ref w) = config.weights
                    && w[i] == 0.0
                {
                    ok = false;
                }
                *slot = ok;
            }
        }
    }

    // Power-of-two weight normalization when w_max lies outside [2^-20, 2^20] AND every
    // positive valid weight remains strictly normal after scaling (zero denormalization).
    let (w_norm, w_scale_sqrt) = if let Some(ref w) = config.weights {
        let mut w_max = 0.0_f64;
        let mut w_min_nz = f64::INFINITY;
        for (i, &wi) in w.iter().enumerate() {
            if valid_row[i] {
                w_max = w_max.max(wi);
                if wi > 0.0 {
                    w_min_nz = w_min_nz.min(wi);
                }
            }
        }
        let lo = 2.0_f64.powi(-20);
        let hi = 2.0_f64.powi(20);
        if w_max > 0.0 && !(lo..=hi).contains(&w_max) {
            let s_w = pow2_floor(w_max);
            let safe = s_w.is_finite()
                && s_w > 0.0
                && (w_max / s_w).is_finite()
                && (w_min_nz / s_w) >= f64::MIN_POSITIVE;
            if safe {
                let norm: Vec<f64> = w
                    .iter()
                    .enumerate()
                    .map(|(i, &wi)| if valid_row[i] { wi / s_w } else { 0.0 })
                    .collect();
                (Some(norm), s_w.sqrt())
            } else {
                (Some(w.clone()), 1.0)
            }
        } else {
            (Some(w.clone()), 1.0)
        }
    } else {
        (None, 1.0)
    };

    // Power-of-two global rescaling ONLY for uniformly extreme series outside [1e-100, 1e100]
    // where EVERY nonzero valid entry remains strictly normal (`>= f64::MIN_POSITIVE`) after
    // scaling. Extreme isolated spikes (e.g. `1e300` alongside `1e-25` rows) keep global scale
    // `1.0` so post-exit windows lose zero mantissa bits while window-local equilibration and
    // `hypot` handle both in-spike and post-exit windows cleanly.
    let mut x_scales = vec![1.0_f64; p];
    let mut need_x_scale = false;
    for (j, scale_slot) in x_scales.iter_mut().enumerate() {
        let mut cmax = 0.0_f64;
        let mut cmin_nz = f64::INFINITY;
        for (i, &ok) in valid_row.iter().enumerate() {
            if ok {
                let a = x[(i, j)].abs();
                cmax = cmax.max(a);
                if a > 0.0 {
                    cmin_nz = cmin_nz.min(a);
                }
            }
        }
        if cmax > 0.0 && !(1e-100..=1e100).contains(&cmax) {
            let sx = pow2_floor(cmax);
            if sx.is_finite()
                && sx > 0.0
                && (cmax / sx).is_finite()
                && (cmin_nz / sx) >= f64::MIN_POSITIVE
            {
                *scale_slot = sx;
                need_x_scale = true;
            }
        }
    }
    let x_scaled = need_x_scale.then(|| {
        Mat::from_fn(n, p, |i, j| {
            if valid_row[i] {
                x[(i, j)] / x_scales[j]
            } else {
                0.0
            }
        })
    });

    let mut y_max = 0.0_f64;
    let mut y_min_nz = f64::INFINITY;
    for (i, &ok) in valid_row.iter().enumerate() {
        if ok {
            let a = y[i].abs();
            y_max = y_max.max(a);
            if a > 0.0 {
                y_min_nz = y_min_nz.min(a);
            }
        }
    }
    let (y_scale, y_scaled) = if y_max > 0.0 && !(1e-100..=1e100).contains(&y_max) {
        let sy = pow2_floor(y_max);
        if sy.is_finite()
            && sy > 0.0
            && (y_max / sy).is_finite()
            && (y_min_nz / sy) >= f64::MIN_POSITIVE
        {
            let ys: Vec<f64> = (0..n)
                .map(|i| if valid_row[i] { y[i] / sy } else { 0.0 })
                .collect();
            (sy, Some(ys))
        } else {
            (1.0, None)
        }
    } else {
        (1.0, None)
    };

    let x_work = x_scaled.as_ref().map_or(x, Mat::as_ref);
    let first_valid = valid_row.iter().position(|&v| v);
    let global_anchor = first_valid.and_then(|i0| {
        // Prefer an exact unit intercept column (`1.0`), else fall back to any exact nonzero
        // constant column across all valid rows.
        let unit = (0..p).find(|&j| {
            valid_row
                .iter()
                .enumerate()
                .all(|(i, &ok)| !ok || x_work[(i, j)] == 1.0)
        });
        if let Some(j0) = unit {
            return Some((j0, 1.0));
        }
        (0..p).find_map(|j| {
            let cx = x_work[(i0, j)];
            if cx == 0.0 || !cx.is_finite() {
                return None;
            }
            valid_row
                .iter()
                .enumerate()
                .all(|(i, &ok)| !ok || x_work[(i, j)] == cx)
                .then_some((j, cx))
        })
    });

    Ok(PreparedRollingInputs {
        x_scaled,
        y_scaled,
        w_norm,
        valid_row,
        x_scales,
        y_scale,
        w_scale_sqrt,
        min_n_obs,
        global_anchor,
    })
}

/// Solve a single contiguous window `[start, start + window)` directly via lean
/// column-equilibrated pivoted QR (`DirectLeanQr`), writing into pre-allocated outputs.
#[allow(
    clippy::too_many_arguments,
    reason = "zero-allocation per-window direct QR solver shared by DirectLeanQr and TwoStackQr fallback"
)]
fn solve_direct_single_window(
    x_work: MatRef<'_, f64>,
    y_work: &[f64],
    w_work: Option<&[f64]>,
    valid_row: &[bool],
    start: usize,
    window: usize,
    min_n_obs: usize,
    x_scales: &[f64],
    y_scale: f64,
    w_scale_sqrt: f64,
    scratch: &mut RollingWindowScratch,
    out: &mut RollingOutputBuffers,
) -> SoResult<()> {
    let p = x_work.ncols();
    let all_valid = valid_row[start..(start + window)].iter().all(|&v| v);
    let (m_eff, x_act, y_raw_slice, w_act_slice): (usize, MatRef<'_, f64>, &[f64], Option<&[f64]>) =
        if all_valid {
            (
                window,
                x_work
                    .subrows(start, window)
                    .map_err(so_linalg::map_error)?,
                &y_work[start..(start + window)],
                w_work.map(|w| &w[start..(start + window)]),
            )
        } else {
            scratch.y_raw.clear();
            scratch.w_act.clear();
            let mut m = 0usize;
            for offset in 0..window {
                let t = start + offset;
                if !valid_row[t] {
                    continue;
                }
                for j in 0..p {
                    scratch.x_raw[(m, j)] = x_work[(t, j)];
                }
                scratch.y_raw.push(y_work[t]);
                if let Some(w) = w_work {
                    scratch.w_act.push(w[t]);
                }
                m += 1;
            }
            (
                m,
                scratch
                    .x_raw
                    .as_ref()
                    .subrows(0, m)
                    .map_err(so_linalg::map_error)?,
                &scratch.y_raw,
                w_work.is_some().then_some(scratch.w_act.as_slice()),
            )
        };

    if m_eff < min_n_obs {
        out.write_nan(start, m_eff, 0);
        return Ok(());
    }

    let const_anchor = (0..p)
        .find(|&j| (0..m_eff).all(|i| x_act[(i, j)] == 1.0))
        .map(|j| (j, 1.0))
        .or_else(|| {
            (0..p).find_map(|j| {
                let cx = x_act[(0, j)];
                if cx == 0.0 || !cx.is_finite() {
                    return None;
                }
                (1..m_eff).all(|i| x_act[(i, j)] == cx).then_some((j, cx))
            })
        });

    // Outlier-shielded anchor shift along an exact constant nonzero column: eliminates
    // 2^52-style response offset cancellation for both unweighted and WLS windows.
    let anchor = const_anchor.map(|(j0, cx)| {
        let mut y_min = y_raw_slice[0];
        for &yi in &y_raw_slice[1..] {
            if yi.abs() < y_min.abs() {
                y_min = yi;
            }
        }
        let a_coef = if cx == 1.0 { y_min } else { y_min / cx };
        (j0, cx, a_coef)
    });

    let shift_y = |yi: f64| match anchor {
        Some((_, 1.0, a)) => yi - a,
        Some((_, cx, a)) => (-a).mul_add(cx, yi),
        None => yi,
    };

    scratch.y_eff.clear();
    let x_solve = if let Some(wa) = w_act_slice {
        for i in 0..m_eff {
            let sw = wa[i].sqrt();
            for j in 0..p {
                scratch.x_eff[(i, j)] = sw * x_act[(i, j)];
            }
            scratch.y_eff.push(sw * shift_y(y_raw_slice[i]));
        }
        scratch
            .x_eff
            .as_ref()
            .subrows(0, m_eff)
            .map_err(so_linalg::map_error)?
    } else {
        for &yi in y_raw_slice {
            scratch.y_eff.push(shift_y(yi));
        }
        x_act
    };

    let Some(mut solved) = solve_rolling_qr_block(
        x_solve,
        &scratch.y_eff,
        m_eff,
        0.0,
        &mut scratch.scales,
        &mut scratch.is_zero,
        &mut scratch.x_eq,
        &mut scratch.resid_buf,
    )?
    else {
        out.write_nan(start, m_eff, 0);
        return Ok(());
    };

    if m_eff <= solved.rank {
        out.write_nan(start, m_eff, solved.rank);
        return Ok(());
    }

    if let Some((j0, cx, a_coef)) = anchor
        && a_coef != 0.0
    {
        let target_basic_const = if solved.indep_cols.contains(&j0) {
            Some((j0, cx))
        } else {
            solved.indep_cols.iter().copied().find_map(|j_alt| {
                let c_alt = x_act[(0, j_alt)];
                if c_alt != 0.0
                    && c_alt.is_finite()
                    && (1..m_eff).all(|i| x_act[(i, j_alt)] == c_alt)
                {
                    Some((j_alt, c_alt))
                } else {
                    None
                }
            })
        };
        if let Some((j_t, c_t)) = target_basic_const {
            let add_coef = if c_t == cx {
                a_coef
            } else {
                (a_coef * cx) / c_t
            };
            solved.beta[j_t] += add_coef;
        } else {
            // No constant column was selected as basic; re-solve unshifted
            // to match the basic pivoted rank-deficient convention strictly.
            scratch.y_eff.clear();
            if let Some(wa) = w_act_slice {
                for i in 0..m_eff {
                    scratch.y_eff.push(wa[i].sqrt() * y_raw_slice[i]);
                }
            } else {
                scratch.y_eff.extend_from_slice(y_raw_slice);
            }
            let Some(unshifted) = solve_rolling_qr_block(
                x_solve,
                &scratch.y_eff,
                m_eff,
                0.0,
                &mut scratch.scales,
                &mut scratch.is_zero,
                &mut scratch.x_eq,
                &mut scratch.resid_buf,
            )?
            else {
                out.write_nan(start, m_eff, 0);
                return Ok(());
            };
            solved = unshifted;
        }
    }

    let has_int = has_constant_column(x_act);
    scratch.resid_buf.clear();
    if has_int {
        if let Some(wa) = w_act_slice {
            let w_max_win = wa.iter().fold(0.0_f64, |acc, &wi| acc.max(wi));
            let mut w_sum_rel = 0.0_f64;
            for &wi in wa {
                w_sum_rel += wi / w_max_win;
            }
            let mut mean_rel = 0.0_f64;
            for i in 0..m_eff {
                let wt_frac = (wa[i] / w_max_win) / w_sum_rel;
                mean_rel += wt_frac * shift_y(y_raw_slice[i]);
            }
            for i in 0..m_eff {
                let d = shift_y(y_raw_slice[i]) - mean_rel;
                scratch.resid_buf.push(wa[i].sqrt() * d);
            }
        } else {
            let inv_m = 1.0 / (m_eff as f64);
            let mut mean_rel = 0.0_f64;
            for &yi in y_raw_slice {
                mean_rel += shift_y(yi) * inv_m;
            }
            for &yi in y_raw_slice {
                scratch.resid_buf.push(shift_y(yi) - mean_rel);
            }
        }
    } else if let Some(wa) = w_act_slice {
        for i in 0..m_eff {
            scratch.resid_buf.push(wa[i].sqrt() * y_raw_slice[i]);
        }
    } else {
        scratch.resid_buf.extend_from_slice(y_raw_slice);
    }
    let tss_norm = l2_norm(&scratch.resid_buf);

    out.write_valid(
        start,
        m_eff,
        solved.rank,
        &solved.beta,
        &solved.se_factor,
        solved.res_norm,
        tss_norm,
        x_scales,
        y_scale,
        w_scale_sqrt,
    )
}

/// Candidate A: Zero-copy lean per-window column-equilibrated QR (`O(T W p^2)`).
pub(crate) fn direct_lean_rolling_ols(
    x: MatRef<'_, f64>,
    y: &[f64],
    window: usize,
    config: &RollingOlsConfig,
) -> SoResult<RollingOlsResult> {
    let prep = prepare_rolling_inputs(x, y, window, config)?;
    let n = x.nrows();
    let p = x.ncols();
    let n_win = n - window + 1;
    let x_work = prep.x_scaled.as_ref().map_or(x, Mat::as_ref);
    let y_work = prep.y_scaled.as_deref().unwrap_or(y);
    let w_work = prep.w_norm.as_deref();

    let mut out = RollingOutputBuffers::new(n_win, p);
    let mut scratch = RollingWindowScratch::new(window, p);

    for start in 0..n_win {
        solve_direct_single_window(
            x_work,
            y_work,
            w_work,
            &prep.valid_row,
            start,
            window,
            prep.min_n_obs,
            &prep.x_scales,
            prep.y_scale,
            prep.w_scale_sqrt,
            &mut scratch,
            &mut out,
        )?;
    }

    Ok(out.into_result(window))
}

/// Candidate B: Anchored Two-Stack (Okasaki / SWAG) Augmented Orthogonal QR (`O(T p^3)`,
/// zero downdating, zero subtraction, zero per-step heap allocations).
pub(crate) fn two_stack_rolling_ols(
    x: MatRef<'_, f64>,
    y: &[f64],
    window: usize,
    config: &RollingOlsConfig,
) -> SoResult<RollingOlsResult> {
    let prep = prepare_rolling_inputs(x, y, window, config)?;
    let n = x.nrows();
    let p = x.ncols();
    let d = p + 1;
    let n_win = n - window + 1;
    let x_work = prep.x_scaled.as_ref().map_or(x, Mat::as_ref);
    let y_work = prep.y_scaled.as_deref().unwrap_or(y);
    let w_work = prep.w_norm.as_deref();

    let mut out = RollingOutputBuffers::new(n_win, p);

    // Pre-allocated zero-churn Two-Stack pools (fixed capacity `window`).
    let mut front_agg: Vec<WindowQrNode> =
        (0..window).map(|_| WindowQrNode::new_identity(p)).collect();
    let mut back_items: Vec<WindowQrNode> =
        (0..window).map(|_| WindowQrNode::new_identity(p)).collect();
    let mut front_len = 0usize;
    let mut back_len = 0usize;
    let mut back_agg = WindowQrNode::new_identity(p);
    let mut tmp_agg = WindowQrNode::new_identity(p);
    let mut win_node = WindowQrNode::new_identity(p);

    let mut v_scratch = vec![0.0_f64; d];
    let mut x_row_buf = vec![0.0_f64; p];
    let mut rx_mat = Mat::<f64>::zeros(p, p);
    let mut rx_eq = Mat::<f64>::zeros(p, p);
    let mut z_vec = vec![0.0_f64; p];
    let mut scales = vec![1.0_f64; p];
    let mut is_zero = vec![false; p];
    let mut resid_buf = Vec::with_capacity(window.max(p));
    let mut direct_fallback_scratch: Option<RollingWindowScratch> = None;

    let push_idx = |t: usize,
                    back_items: &mut [WindowQrNode],
                    back_len: &mut usize,
                    back_agg: &mut WindowQrNode,
                    tmp_agg: &mut WindowQrNode,
                    v_scratch: &mut [f64],
                    x_row_buf: &mut [f64]| {
        let ok = prep.valid_row[t];
        if ok {
            for (j, slot) in x_row_buf.iter_mut().enumerate() {
                *slot = x_work[(t, j)];
            }
        }
        let wt = w_work.map_or(1.0, |w| w[t]);
        back_items[*back_len].init_from_row(
            x_row_buf,
            y_work[t],
            wt,
            ok,
            prep.global_anchor,
            v_scratch,
        );
        merge_nodes_into(back_agg, &back_items[*back_len], tmp_agg, v_scratch);
        std::mem::swap(back_agg, tmp_agg);
        *back_len += 1;
    };

    for t in 0..(window - 1) {
        push_idx(
            t,
            &mut back_items,
            &mut back_len,
            &mut back_agg,
            &mut tmp_agg,
            &mut v_scratch,
            &mut x_row_buf,
        );
    }

    for start in 0..n_win {
        push_idx(
            start + window - 1,
            &mut back_items,
            &mut back_len,
            &mut back_agg,
            &mut tmp_agg,
            &mut v_scratch,
            &mut x_row_buf,
        );

        if front_len > 0 {
            merge_nodes_into(
                &front_agg[front_len - 1],
                &back_agg,
                &mut win_node,
                &mut v_scratch,
            );
        } else {
            win_node.copy_from(&back_agg);
        }

        let m_eff = win_node.n_eff;
        if m_eff < prep.min_n_obs {
            out.write_nan(start, m_eff, 0);
        } else {
            if !win_node.r_aug.iter().all(|v| v.is_finite())
                || !win_node.y_m2_sqrt.is_finite()
                || !win_node.y_ss_sqrt.is_finite()
            {
                return Err(SoError::NumericalInstability(
                    "RollingOls triangular QR accumulation overflowed finite precision".to_owned(),
                ));
            }
            // Extract upper-triangular R_X (p x p), z_rel (p), and orthogonal residual rho_w.
            for r in 0..p {
                let row_r = r * d;
                for c in 0..p {
                    rx_mat[(r, c)] = if c >= r {
                        win_node.r_aug[row_r + c]
                    } else {
                        0.0
                    };
                }
                z_vec[r] = win_node.r_aug[row_r + p];
            }
            let rho_w = win_node.r_aug[p * d + p];
            let mut y_rel_norm = l2_norm(&z_vec).hypot(rho_w);

            let solved_opt = solve_rolling_qr_block(
                rx_mat.as_ref(),
                &z_vec,
                m_eff,
                rho_w,
                &mut scales,
                &mut is_zero,
                &mut rx_eq,
                &mut resid_buf,
            )?;

            match solved_opt {
                None => {
                    out.write_nan(start, m_eff, 0);
                }
                Some(solved) if m_eff <= solved.rank => {
                    out.write_nan(start, m_eff, solved.rank);
                }
                Some(mut solved) => {
                    let mut anchor_applied = false;
                    let mut anchor_used: Option<(usize, f64, f64)> = None;

                    if let Some((ac, cx)) = win_node.anchor
                        && win_node.y_anchor != 0.0
                    {
                        let target_basic_const = if solved.indep_cols.contains(&ac) {
                            Some((ac, cx))
                        } else {
                            solved.indep_cols.iter().copied().find_map(|j_alt| {
                                let c_alt = win_node.col_first[j_alt];
                                if c_alt != 0.0
                                    && c_alt.is_finite()
                                    && win_node.col_min[j_alt] == c_alt
                                    && win_node.col_max[j_alt] == c_alt
                                {
                                    Some((j_alt, c_alt))
                                } else {
                                    None
                                }
                            })
                        };
                        if let Some((j_t, c_t)) = target_basic_const {
                            // `solved.beta_eq` stays strictly in anchor-relative equilibrated
                            // coordinates while `solved.beta[j_t]` adds the anchor offset.
                            let add_coef = if c_t == cx {
                                win_node.y_anchor
                            } else {
                                (win_node.y_anchor * cx) / c_t
                            };
                            solved.beta[j_t] += add_coef;
                            anchor_applied = true;
                            anchor_used = Some((j_t, c_t, add_coef));
                        } else {
                            // No constant column is basic: unshift `z_vec` in <= p flops and re-solve.
                            for k in 0..=ac {
                                z_vec[k] += win_node.y_anchor * rx_mat[(k, ac)];
                            }
                            y_rel_norm = l2_norm(&z_vec).hypot(rho_w);
                            if let Some(unshifted) = solve_rolling_qr_block(
                                rx_mat.as_ref(),
                                &z_vec,
                                m_eff,
                                rho_w,
                                &mut scales,
                                &mut is_zero,
                                &mut rx_eq,
                                &mut resid_buf,
                            )? {
                                solved = unshifted;
                            }
                        }
                    }

                    let rho_hat = solved.res_norm;
                    let near_zero_floor = 64.0 * (m_eff as f64).sqrt() * f64::EPSILON * y_rel_norm;

                    if y_rel_norm > 0.0 && rho_hat <= near_zero_floor {
                        if anchor_applied && let Some((_, cx, a_coef)) = anchor_used {
                            // Beta is already anchor-accurate; certify exact residual norm in
                            // equilibrated O(1) coordinates so opposite-scale columns/responses
                            // never suffer subnormal precision loss.
                            let y_sw = solved.y_scale_win;
                            resid_buf.clear();
                            for offset in 0..window {
                                let t = start + offset;
                                if !prep.valid_row[t] {
                                    continue;
                                }
                                let sw = w_work.map_or(1.0, |w| w[t].sqrt());
                                let mut pred_eq = 0.0_f64;
                                for j in 0..p {
                                    if !is_zero[j] {
                                        let x_eq = (x_work[(t, j)] / scales[j]) * sw;
                                        pred_eq += x_eq * solved.beta_eq[j];
                                    }
                                }
                                let y_rel_t = if cx == 1.0 {
                                    y_work[t] - a_coef
                                } else {
                                    (-a_coef).mul_add(cx, y_work[t])
                                };
                                let y_rel_eq = if y_sw == 1.0 {
                                    sw * y_rel_t
                                } else {
                                    (y_rel_t / y_sw) * sw
                                };
                                resid_buf.push(y_rel_eq - pred_eq);
                            }
                            let res_norm_exact = l2_norm(&resid_buf) * y_sw;
                            let has_int = win_node.has_constant_column();
                            let tss_norm = if has_int {
                                win_node.y_m2_sqrt
                            } else {
                                win_node.y_ss_sqrt
                            };
                            out.write_valid(
                                start,
                                m_eff,
                                solved.rank,
                                &solved.beta,
                                &solved.se_factor,
                                res_norm_exact,
                                tss_norm,
                                &prep.x_scales,
                                prep.y_scale,
                                prep.w_scale_sqrt,
                            )?;
                        } else {
                            // Unanchored near-zero residual or huge unanchored offset: certify via direct QR.
                            let fb = direct_fallback_scratch
                                .get_or_insert_with(|| RollingWindowScratch::new(window, p));
                            solve_direct_single_window(
                                x_work,
                                y_work,
                                w_work,
                                &prep.valid_row,
                                start,
                                window,
                                prep.min_n_obs,
                                &prep.x_scales,
                                prep.y_scale,
                                prep.w_scale_sqrt,
                                fb,
                                &mut out,
                            )?;
                        }
                    } else {
                        let has_int = win_node.has_constant_column();
                        let tss_norm = if has_int {
                            win_node.y_m2_sqrt
                        } else {
                            win_node.y_ss_sqrt
                        };
                        out.write_valid(
                            start,
                            m_eff,
                            solved.rank,
                            &solved.beta,
                            &solved.se_factor,
                            solved.res_norm,
                            tss_norm,
                            &prep.x_scales,
                            prep.y_scale,
                            prep.w_scale_sqrt,
                        )?;
                    }
                }
            }
        }

        // Pop oldest observation from the Two-Stack queue.
        if front_len == 0 {
            front_agg[0].copy_from(&back_items[back_len - 1]);
            front_len = 1;
            for k in (0..(back_len - 1)).rev() {
                let (lo, hi) = front_agg.split_at_mut(front_len);
                merge_nodes_into(
                    &back_items[k],
                    &lo[front_len - 1],
                    &mut hi[0],
                    &mut v_scratch,
                );
                front_len += 1;
            }
            back_len = 0;
            back_agg.reset_identity();
        }
        front_len -= 1;
    }

    Ok(out.into_result(window))
}

/// Sliding-window Ordinary / Weighted Least Squares estimator backed by a hybrid
/// column-equilibrated `DirectLeanQr` ($W \le W^*(p)$) + subtraction-free Anchored
/// `TwoStackQr` ($W > W^*(p)$) engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct RollingOls;

impl RollingOls {
    /// Fit OLS across every contiguous window of length `window` under default strict
    /// (`MissingPolicy::Raise`, unweighted) settings.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x` or `y` is empty/mismatched/non-finite, `window <= p`,
    /// or `window > n`. Rank-deficient or all-zero windows emit `NaN` rows with exact
    /// `rank` and `n_obs` metadata rather than aborting the series.
    pub fn fit(x: MatRef<'_, f64>, y: &[f64], window: usize) -> SoResult<RollingOlsResult> {
        Self::fit_with_config(x, y, window, &RollingOlsConfig::default())
    }

    /// Fit rolling OLS / WLS across every contiguous window of length `window` with explicit
    /// missingness policy, optional observation weights, and minimum active window size.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, `window <= p`, `window > n`, unsupported
    /// [`MissingPolicy::Propagate`], non-finite weights or `±Inf` values, negative weights,
    /// or `NaN` values under [`MissingPolicy::Raise`].
    pub fn fit_with_config(
        x: MatRef<'_, f64>,
        y: &[f64],
        window: usize,
        config: &RollingOlsConfig,
    ) -> SoResult<RollingOlsResult> {
        let p = x.ncols();
        if window <= rolling_twostack_threshold(p) {
            direct_lean_rolling_ols(x, y, window, config)
        } else {
            two_stack_rolling_ols(x, y, window, config)
        }
    }
}

/// Exact Recursive Least Squares (RLS) and Brown–Durbin–Evans (1975) CUSUM diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecursiveLsResult {
    /// Index $t_0 \ge p$ of the first recursive prediction step.
    pub start_index: usize,
    /// Recursive parameter estimates of shape `(n - start_index + 1, p)` (row 0 = initial fit).
    #[serde(with = "serde_mat")]
    pub params: Mat<f64>,
    /// Standardized recursive residuals $w_t = (y_t - x_t^\top \hat{\beta}_{t-1}) / \sqrt{1 + \|R_{t-1}^{-\top} x_t\|_2^2}$
    /// for $t = t_0, \dots, n - 1$.
    pub recursive_residuals: Vec<f64>,
    /// Brown–Durbin–Evans cumulative sum statistic $W_t = \hat{\sigma}_w^{-1} \sum_{j=t_0}^t w_j$.
    pub cusum: Vec<f64>,
    /// Upper 5% Brown–Durbin–Evans significance boundary $+0.948 \sqrt{T}(1 + 2 (t - t_0)/T)$.
    pub cusum_upper_5pct: Vec<f64>,
    /// Lower 5% Brown–Durbin–Evans significance boundary $-0.948 \sqrt{T}(1 + 2 (t - t_0)/T)$.
    pub cusum_lower_5pct: Vec<f64>,
    /// Cumulative sum of squares $S_t = \frac{\sum_{j=t_0}^t w_j^2}{\sum_{j=t_0}^{n-1} w_j^2}$.
    pub cusum_squares: Vec<f64>,
    /// Whether `cusum` ever breaches the 5% stability band.
    pub cusum_rejects_5pct: bool,
}

/// Solve lower-triangular forward system $R^\top u = x$ where $R$ is stored in the top-left
/// `p x p` block of row-major `(p + 1) x (p + 1)` `r_aug` ($\frac{1}{2} p^2$ flops).
fn solve_upper_tri_transpose(
    r_aug: &[f64],
    d: usize,
    p: usize,
    x: &[f64],
    u: &mut [f64],
) -> SoResult<()> {
    for j in 0..p {
        let mut acc = x[j];
        for i in 0..j {
            acc -= r_aug[i * d + j] * u[i];
        }
        let diag = r_aug[j * d + j];
        if diag == 0.0 || !diag.is_finite() {
            return Err(SoError::NumericalInstability(
                "RecursiveLs::fit encountered singular triangular factor during forecast solve"
                    .to_owned(),
            ));
        }
        let val = acc / diag;
        if !val.is_finite() {
            return Err(SoError::NumericalInstability(
                "RecursiveLs::fit forecast leverage solve overflowed finite precision".to_owned(),
            ));
        }
        u[j] = val;
    }
    Ok(())
}

/// Solve upper-triangular backward system $R \beta = z$ where `[R, z]` sits in the top `p` rows
/// of row-major `(p + 1) x (p + 1)` `r_aug` ($\frac{1}{2} p^2$ flops).
fn solve_upper_tri(r_aug: &[f64], d: usize, p: usize, beta: &mut [f64]) -> SoResult<()> {
    for i in (0..p).rev() {
        let row_i = i * d;
        let mut acc = r_aug[row_i + p];
        for j in (i + 1)..p {
            acc -= r_aug[row_i + j] * beta[j];
        }
        let diag = r_aug[row_i + i];
        if diag == 0.0 || !diag.is_finite() {
            return Err(SoError::NumericalInstability(
                "RecursiveLs::fit encountered singular triangular factor during parameter solve"
                    .to_owned(),
            ));
        }
        let val = acc / diag;
        if !val.is_finite() {
            return Err(SoError::NumericalInstability(
                "RecursiveLs::fit parameter back-substitution overflowed finite precision"
                    .to_owned(),
            ));
        }
        beta[i] = val;
    }
    Ok(())
}

/// Causally update column `j`'s power-of-two exponent `col_exp[j]` when absorbing a new
/// observation `val`, preserving upper-triangularity and orthogonal `Q` via $j + 1$ exact
/// exponent scalings (`Q^T (A Lambda) = R Lambda`).
fn rls_ensure_col_scale(
    j: usize,
    val: f64,
    r_aug: &mut [f64],
    d: usize,
    col_exp: &mut [i32],
    col_seen: &mut [bool],
) {
    if val == 0.0 {
        return;
    }
    let (_, ev) = split_pow2(val);
    if !col_seen[j] {
        col_seen[j] = true;
        col_exp[j] = ev;
    } else if ev - col_exp[j] > 30 {
        let diff = col_exp[j] - ev;
        for r in 0..=j {
            r_aug[r * d + j] = scale_pow2(r_aug[r * d + j], diff);
        }
        col_exp[j] = ev;
    }
}

/// Causally update the response power-of-two exponent `y_exp` when absorbing response `val`,
/// preserving upper-triangularity via `p + 1` exact exponent scalings on column `p`.
fn rls_ensure_y_scale(val: f64, r_aug: &mut [f64], d: usize, y_exp: &mut i32, y_seen: &mut bool) {
    if val == 0.0 {
        return;
    }
    let p = d - 1;
    let (_, ev) = split_pow2(val);
    if !*y_seen {
        *y_seen = true;
        *y_exp = ev;
    } else if ev - *y_exp > 30 {
        let diff = *y_exp - ev;
        for r in 0..=p {
            r_aug[r * d + p] = scale_pow2(r_aug[r * d + p], diff);
        }
        *y_exp = ev;
    }
}

/// Strictly causal state for $O(p^2)$-per-step Givens-QR Recursive Least Squares.
struct CausalRlsState {
    p: usize,
    d: usize,
    r_aug: Vec<f64>,
    aug_row: Vec<f64>,
    col_exp: Vec<i32>,
    col_seen: Vec<bool>,
    y_exp: i32,
    y_seen: bool,
    active_shift: Option<(usize, f64)>,
}

impl CausalRlsState {
    fn new(p: usize) -> Self {
        let d = p + 1;
        Self {
            p,
            d,
            r_aug: vec![0.0_f64; d * d],
            aug_row: vec![0.0_f64; d],
            col_exp: vec![0_i32; p],
            col_seen: vec![false; p],
            y_exp: 0,
            y_seen: false,
            active_shift: None,
        }
    }

    fn absorb_row(&mut self, x: MatRef<'_, f64>, y: &[f64], t: usize) -> SoResult<()> {
        if t == 0 && y[0] != 0.0 {
            self.active_shift = (0..self.p).find(|&j| x[(0, j)] == 1.0).map(|j0| (j0, y[0]));
        }

        if let Some((j0, shift)) = self.active_shift
            && (x[(t, j0)] != 1.0 || two_sum(y[t], -shift).1 != 0.0)
        {
            rls_ensure_y_scale(
                shift,
                &mut self.r_aug,
                self.d,
                &mut self.y_exp,
                &mut self.y_seen,
            );
            let coeff = scale_pow2(shift, self.col_exp[j0] - self.y_exp);
            for r in 0..=j0 {
                self.r_aug[r * self.d + self.p] += coeff * self.r_aug[r * self.d + j0];
            }
            self.active_shift = None;
        }

        let y_t_val = match self.active_shift {
            Some((_, shift)) => y[t] - shift,
            None => y[t],
        };

        for j in 0..self.p {
            rls_ensure_col_scale(
                j,
                x[(t, j)],
                &mut self.r_aug,
                self.d,
                &mut self.col_exp,
                &mut self.col_seen,
            );
        }
        rls_ensure_y_scale(
            y_t_val,
            &mut self.r_aug,
            self.d,
            &mut self.y_exp,
            &mut self.y_seen,
        );

        for j in 0..self.p {
            self.aug_row[j] = scale_pow2(x[(t, j)], -self.col_exp[j]);
        }
        self.aug_row[self.p] = scale_pow2(y_t_val, -self.y_exp);
        qr_push_row_in_place(&mut self.r_aug, self.d, &mut self.aug_row);

        if !self.r_aug.iter().all(|v| v.is_finite()) {
            return Err(SoError::NumericalInstability(format!(
                "RecursiveLs::fit triangular QR factor overflowed finite precision at step {t}"
            )));
        }
        Ok(())
    }

    fn write_params_row(
        &self,
        row_idx: usize,
        beta_eq: &[f64],
        params: &mut Mat<f64>,
    ) -> SoResult<()> {
        for j in 0..self.p {
            let mut val = scale_pow2(beta_eq[j], self.y_exp - self.col_exp[j]);
            if let Some((j0, shift)) = self.active_shift
                && j == j0
            {
                val += shift;
            }
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(
                    "RecursiveLs::fit parameter overflowed finite precision".to_owned(),
                ));
            }
            params[(row_idx, j)] = val;
        }
        Ok(())
    }
}

/// Exact Brown–Durbin–Evans (1975) Recursive Least Squares estimator via strictly causal
/// $O(p^2)$-per-step orthogonal Givens-QR updates (zero inverse-Gram subtraction; forecast
/// variance factor $f_t = 1 + \|R_{t-1}^{-\top} x_t\|_2^2 \ge 1$ identically).
#[derive(Debug, Clone, Copy, Default)]
pub struct RecursiveLs;

impl RecursiveLs {
    /// Run exact expanding-window Recursive Least Squares and CUSUM / CUSUM-SQ tests.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if $n \le p + 1$, inputs are non-finite/mismatched, or no prefix
    /// reaches full column rank $p$.
    pub fn fit(x: MatRef<'_, f64>, y: &[f64]) -> SoResult<RecursiveLsResult> {
        let (n, p) = validate_xy("RecursiveLs::fit", x, y)?;
        if n <= p + 1 {
            return Err(SoError::InsufficientObservations {
                context: "RecursiveLs::fit".to_owned(),
                required: p + 2,
                actual: n,
            });
        }

        let d = p + 1;
        let mut state = CausalRlsState::new(p);

        // Strictly causal accumulation of rows 0..p-1.
        for t in 0..(p - 1) {
            state.absorb_row(x, y, t)?;
        }

        // Advance t0 = p..n causally until prefix R_{0..t0} achieves full column rank p under
        // prefix-local column-equilibrated pivoted QR (`O(p^3)` per candidate step).
        let mut start_index_opt = None;
        let mut rx_check = Mat::<f64>::zeros(p, p);
        for t0 in p..n {
            state.absorb_row(x, y, t0 - 1)?;

            let all_diag_nz = (0..p).all(|j| state.r_aug[j * d + j] != 0.0);
            if !all_diag_nz {
                continue;
            }
            for r in 0..p {
                let row_r = r * d;
                for c in 0..p {
                    rx_check[(r, c)] = if c >= r { state.r_aug[row_r + c] } else { 0.0 };
                }
            }
            let (qr0, _, _) = factor_equilibrated_qr(rx_check.as_ref(), t0)?;
            if qr0.rank() == p {
                start_index_opt = Some(t0);
                break;
            }
        }

        let start_index = start_index_opt.ok_or_else(|| {
            SoError::SingularMatrix(
                "RecursiveLs::fit: no prefix of design matrix achieved full column rank".to_owned(),
            )
        })?;

        let n_steps = n - start_index;
        let mut params = Mat::<f64>::zeros(n_steps + 1, p);
        let mut beta_eq = vec![0.0_f64; p];
        solve_upper_tri(&state.r_aug, d, p, &mut beta_eq)?;
        state.write_params_row(0, &beta_eq, &mut params)?;

        let mut recursive_residuals = Vec::with_capacity(n_steps);
        let mut xt_eq = vec![0.0_f64; p];
        let mut u_t = vec![0.0_f64; p];

        for step in 0..n_steps {
            let t = start_index + step;

            // Step A (Strictly F_{t-1}-measurable 1-step-ahead forecast):
            // Choose non-negative power-of-two row scale `row_e >= 0` when `x_t / 2^{col_exp}`
            // would exceed 2^332 so `x_t` shocks (e.g. `1e300` after `1e-25` history) never
            // overflow numerator or leverage denominator while preserving exact ratio `w_t`.
            let mut e_x_max: Option<i32> = None;
            for j in 0..p {
                let xtj = x[(t, j)];
                if xtj != 0.0 {
                    let (_, ex) = split_pow2(xtj);
                    let rel_e = ex - state.col_exp[j];
                    e_x_max = Some(e_x_max.map_or(rel_e, |cur| cur.max(rel_e)));
                }
            }
            let row_e = e_x_max.map_or(0, |e| if e > 332 { e } else { 0 });
            for j in 0..p {
                xt_eq[j] = scale_pow2(x[(t, j)], -(state.col_exp[j] + row_e));
            }

            // Solve R_{t-1}^T u_t = x_{scaled, t} => sqrt(f_t) = 2^{row_e} * hypot(2^{-row_e}, ||u_t||_2).
            solve_upper_tri_transpose(&state.r_aug, d, p, &xt_eq, &mut u_t)?;
            let denom_scaled = ldexp_one(-row_e).hypot(l2_norm(&u_t));
            if !denom_scaled.is_finite() || denom_scaled <= 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "RecursiveLs::fit encountered invalid forecast scale {denom_scaled} at step {t}"
                )));
            }

            let pred_eq: f64 = xt_eq.iter().zip(beta_eq.iter()).map(|(&a, &b)| a * b).sum();
            let y_adj_scaled = if let Some((j0, shift)) = state.active_shift {
                let xj0 = x[(t, j0)];
                if xj0 == 1.0 && two_sum(y[t], -shift).1 == 0.0 {
                    scale_pow2(y[t] - shift, -row_e)
                } else {
                    let y_adj = (-shift).mul_add(xj0, y[t]);
                    if y_adj.is_finite() {
                        scale_pow2(y_adj, -row_e)
                    } else {
                        scale_pow2(y[t], -row_e) - scale_pow2(xj0, -row_e) * shift
                    }
                }
            } else {
                scale_pow2(y[t], -row_e)
            };
            let pred_scaled = scale_pow2(pred_eq, state.y_exp);
            let wt = (y_adj_scaled - pred_scaled) / denom_scaled;
            if !wt.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "RecursiveLs::fit recursive residual overflowed at step {t}"
                )));
            }
            recursive_residuals.push(wt);

            // Step B (Absorb row t causally via O(p^2) planar Givens rotations & back-substitute).
            state.absorb_row(x, y, t)?;
            solve_upper_tri(&state.r_aug, d, p, &mut beta_eq)?;
            state.write_params_row(step + 1, &beta_eq, &mut params)?;
        }

        // Compute scale-invariant CUSUM and CUSUM-SQ directly from `recursive_residuals` using
        // overflow/underflow-safe `l2_norm` normalization prior to accumulation.
        let w_norm = l2_norm(&recursive_residuals);
        let sqrt_t = (n_steps as f64).sqrt();

        let mut cusum = Vec::with_capacity(n_steps);
        let mut cusum_upper_5pct = Vec::with_capacity(n_steps);
        let mut cusum_lower_5pct = Vec::with_capacity(n_steps);
        let mut cusum_squares = Vec::with_capacity(n_steps);
        let mut acc_w_unit = 0.0_f64;
        let mut acc_w2_unit = 0.0_f64;
        let mut cusum_rejects_5pct = false;

        for (idx, &wt) in recursive_residuals.iter().enumerate() {
            let bound = 0.948 * sqrt_t * (1.0 + 2.0 * ((idx + 1) as f64) / (n_steps as f64));
            if w_norm > 0.0 {
                let ratio = wt / w_norm;
                acc_w_unit += ratio;
                acc_w2_unit += ratio * ratio;
                let c = acc_w_unit * sqrt_t;
                if c.abs() > bound {
                    cusum_rejects_5pct = true;
                }
                cusum.push(c);
                cusum_squares.push(acc_w2_unit.min(1.0));
            } else {
                cusum.push(0.0);
                cusum_squares.push(0.0);
            }
            cusum_upper_5pct.push(bound);
            cusum_lower_5pct.push(-bound);
        }

        Ok(RecursiveLsResult {
            start_index,
            params,
            recursive_residuals,
            cusum,
            cusum_upper_5pct,
            cusum_lower_5pct,
            cusum_squares,
            cusum_rejects_5pct,
        })
    }
}

#[cfg(test)]
mod residual_tests {
    use super::*;

    #[test]
    fn fused_ols_hc_scores_match_materialized_scores_and_errors() -> SoResult<()> {
        let x = Mat::from_fn(
            8,
            2,
            |i, j| if j == 0 { 1.0 } else { (i as f64 - 3.0) / 7.0 },
        );
        let fit = OlsModel::fit(x.as_ref(), &[0.5, 2., -1., 4., 0., 3., 3.5, -2.], None)?;
        // Hold the fit fixed while exercising both materialized-score branches.
        let mut weighted = fit.clone();
        weighted.weights = Some(vec![1.0; 8]);
        let mut whitened = fit.clone();
        whitened.whitened_scores = Some(Mat::from_fn(8, 2, |i, j| x[(i, j)] * fit.residuals[i]));
        let custom = [0.01, 0.25, 0.75, 0.4, 0.15, 0.1, 0.5, 0.3];
        for kind in [VcovKind::HC2, VcovKind::HC3, VcovKind::HC4] {
            let req = VcovRequest::new(kind, fit.df_resid);
            for request in [&req, &req.clone().with_hat_diag(&custom)] {
                let fused = fit.with_vcov(x.as_ref(), request)?;
                assert_eq!(fused.vcov_kind, kind);
                for reference in [&weighted, &whitened] {
                    let slow = reference.with_vcov(x.as_ref(), request)?;
                    assert_eq!(fused.std_errors, slow.std_errors);
                    assert_eq!(fused.t_values, slow.t_values);
                    assert_eq!(fused.p_values, slow.p_values);
                    for j in 0..2 {
                        for i in 0..2 {
                            assert_eq!(fused.vcov[(i, j)].to_bits(), slow.vcov[(i, j)].to_bits());
                        }
                    }
                }
            }
            for invalid in [
                req.clone().with_hat_diag(&custom[..7]),
                req.clone().with_hat_diag(&[1.0; 8]),
                req.clone().with_hat_diag(&[f64::NAN; 8]),
                req.clone().with_weights(&[1.0; 7]),
            ] {
                let err = fit.with_vcov(x.as_ref(), &invalid).err();
                assert!(err.is_some());
                assert_eq!(err, weighted.with_vcov(x.as_ref(), &invalid).err());
            }
        }
        Ok(())
    }

    #[test]
    fn qr_residual_preserves_subnormal_after_cancellation() -> SoResult<()> {
        let tiny = f64::from_bits(1);
        let x = Mat::from_fn(1, 3, |_, _| 1.0);
        let beta = [f64::MAX, tiny, -f64::MAX];
        let r = ols_work_residuals(x.as_ref(), &[0.0], &beta, true, "test")?;
        assert_eq!(r, [-tiny]);
        let x = Mat::from_fn(1, 3, |_, j| if j == 1 { 0.5 } else { 1.0 });
        let err = ols_work_residuals(x.as_ref(), &[0.0], &beta, true, "test");
        assert!(matches!(err, Err(SoError::NumericalInstability(detail))
            if detail.contains("test: residual at local index 0")));
        Ok(())
    }
}
