//! Penalized linear, logistic, and spline-GAM nuisance learners wrapping `so-reg`,
//! `so-optim`, and `so-formula` under the unified [`RegressorFactory`] / [`ClassifierFactory`]
//! contracts.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, SoRng, validate_non_negative, validate_positive, validate_probability,
};
use so_formula::{BSplineBasis, NaturalSplineBasis};
use so_linalg::{Mat, MatRef};
use so_optim::{
    CoordinateDescentConfig, ElasticNetResult, compute_lambda_max, solve_elastic_net_cd,
    solve_elastic_net_path,
};
use so_reg::{
    ElasticNetModel, GamConfig, GamFit, GamModel, GlmFamily, PenalizedLogitConfig,
    PenalizedLogitFit, PenalizedLogitModel, RidgeCvCriterion, RidgeFit, RidgeModel,
};
use so_special::{expit, softplus};

use crate::traits::{ClassifierFactory, Predictor, ProbPredictor, RegressorFactory};
use crate::utils::{
    clip_prob, linear_predict, subset_mat, subset_slice, validate_binary_targets,
    validate_predict_x, validate_xyw,
};

// ============================================================================
// 1. RidgeLearner (SVD Closed-Form Ridge with GCV/LOOCV and Exact Weighting)
// ============================================================================

/// SVD closed-form Ridge regression learner with analytic GCV/LOOCV or fixed $\lambda$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RidgeLearner {
    /// Optional fixed regularization strength $\lambda \ge 0$ (`None` selects via CV).
    pub lambda: Option<f64>,
    /// Optional explicit $\lambda$ candidate grid for CV (`None` uses automatic log-spaced grid).
    pub lambdas: Option<Vec<f64>>,
    /// Analytic CV selection criterion (`Gcv` or `Loocv`).
    pub criterion: RidgeCvCriterion,
    /// Fit an unpenalized intercept (default `true`).
    pub fit_intercept: bool,
}

impl Default for RidgeLearner {
    fn default() -> Self {
        Self {
            lambda: None,
            lambdas: None,
            criterion: RidgeCvCriterion::Gcv,
            fit_intercept: true,
        }
    }
}

/// Fitted Ridge predictor returned by [`RidgeLearner::fit_model`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedRidge {
    /// Underlying `so-reg` Ridge fit.
    pub fit: RidgeFit,
}

impl FittedRidge {
    /// Predict continuous outcomes $\hat{\beta}_0 + X \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        self.fit.predict(x)
    }
}

impl Predictor for FittedRidge {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        self.fit.predict(x)
    }
}

impl RidgeLearner {
    /// Fit a Ridge regression model with optional observation `weights`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, dimensions, weights, or negative $\lambda$.
    pub fn fit_model(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
    ) -> SoResult<FittedRidge> {
        let (n, p) = validate_xyw("RidgeLearner", x, y, weights)?;
        if let Some(lam) = self.lambda {
            validate_non_negative("RidgeLearner::lambda", lam)?;
        }

        let fit = match weights {
            None => match self.lambda {
                Some(lam) => RidgeModel::fit(x, y, lam, self.fit_intercept)?,
                None => {
                    RidgeModel::fit_cv(
                        x,
                        y,
                        self.lambdas.as_deref(),
                        self.criterion,
                        self.fit_intercept,
                    )?
                    .best_fit
                }
            },
            Some(w) => {
                // Exact weighted Ridge via weighted centering + normalized sqrt(w_i) scaling.
                let w_sum: f64 = w.iter().sum();
                let scale = (n as f64) / w_sum;
                let (x_mean, y_mean) = if self.fit_intercept {
                    let mut xm = vec![0.0_f64; p];
                    for (j, slot) in xm.iter_mut().enumerate() {
                        let mut acc = 0.0_f64;
                        for (i, &wi) in w.iter().enumerate() {
                            acc += wi * x[(i, j)];
                        }
                        *slot = acc / w_sum;
                    }
                    let ym = w
                        .iter()
                        .zip(y.iter())
                        .map(|(&wi, &yi)| wi * yi)
                        .sum::<f64>()
                        / w_sum;
                    (xm, ym)
                } else {
                    (vec![0.0_f64; p], 0.0)
                };

                let sqrt_w: Vec<f64> = w.iter().map(|&wi| (wi * scale).sqrt()).collect();
                let x_w = Mat::from_fn(n, p, |i, j| sqrt_w[i] * (x[(i, j)] - x_mean[j]));
                let y_w: Vec<f64> = y
                    .iter()
                    .zip(sqrt_w.iter())
                    .map(|(&yi, &sw)| sw * (yi - y_mean))
                    .collect();

                let mut base = match self.lambda {
                    Some(lam) => RidgeModel::fit(x_w.as_ref(), &y_w, lam, false)?,
                    None => {
                        RidgeModel::fit_cv(
                            x_w.as_ref(),
                            &y_w,
                            self.lambdas.as_deref(),
                            self.criterion,
                            false,
                        )?
                        .best_fit
                    }
                };
                if self.fit_intercept {
                    let shift: f64 = x_mean
                        .iter()
                        .zip(base.coefficients.iter())
                        .map(|(&xm, &b)| xm * b)
                        .sum();
                    base.intercept = y_mean - shift;
                }
                let fitted = linear_predict(x, &base.coefficients, base.intercept);
                let residuals: Vec<f64> = y
                    .iter()
                    .zip(fitted.iter())
                    .map(|(&yi, &fi)| yi - fi)
                    .collect();
                base.fitted = fitted;
                base.residuals = residuals;
                base
            }
        };
        Ok(FittedRidge { fit })
    }
}

impl RegressorFactory for RidgeLearner {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        _seed: u64,
    ) -> SoResult<Box<dyn Predictor>> {
        Ok(Box::new(self.fit_model(x, y, weights)?))
    }
}

// ============================================================================
// 2. ElasticNetLearner (Warm-Started CD + Deterministic K-Fold CV)
// ============================================================================

/// Penalized ElasticNet / Lasso learner supporting fixed $\lambda$ or deterministic K-fold CV.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElasticNetLearner {
    /// L1/L2 mixing ratio $\alpha \in [0, 1]$ (`1.0` = Lasso, `0.0` = Ridge; default `0.5`).
    pub alpha: f64,
    /// Optional fixed regularization strength $\lambda \ge 0$ (`None` runs K-fold CV).
    pub lambda: Option<f64>,
    /// Optional candidate $\lambda$ grid for CV.
    pub lambdas: Option<Vec<f64>>,
    /// Number of CV folds when `lambda` is `None` (default `5`).
    pub n_folds: usize,
    /// Select the sparser `lambda_1se` rule instead of `lambda_min` (default `false`).
    pub use_1se: bool,
    /// Fit an unpenalized intercept (default `true`).
    pub fit_intercept: bool,
    /// Maximum coordinate-descent iterations per $\lambda$ (default `10_000`).
    pub max_iter: usize,
    /// KKT convergence tolerance (default `1e-8`).
    pub tol: f64,
}

impl Default for ElasticNetLearner {
    fn default() -> Self {
        Self {
            alpha: 0.5,
            lambda: None,
            lambdas: None,
            n_folds: 5,
            use_1se: false,
            fit_intercept: true,
            max_iter: 10_000,
            tol: 1e-8,
        }
    }
}

/// Fitted ElasticNet predictor returned by [`ElasticNetLearner::fit_model`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedElasticNet {
    /// Underlying `so-optim` ElasticNet solution.
    pub result: ElasticNetResult,
}

impl FittedElasticNet {
    /// Predict continuous outcomes $\hat{\beta}_0 + X \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("FittedElasticNet::predict", x, self.result.coef.len())?;
        Ok(linear_predict(x, &self.result.coef, self.result.intercept))
    }
}

impl Predictor for FittedElasticNet {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict(self, x)
    }
}

impl ElasticNetLearner {
    fn cd_config(&self) -> CoordinateDescentConfig {
        CoordinateDescentConfig {
            alpha: self.alpha,
            fit_intercept: self.fit_intercept,
            non_negative: false,
            max_iter: self.max_iter,
            tol: self.tol,
            penalty_factors: None,
        }
    }

    /// Fit an ElasticNet / Lasso model with optional weights and deterministic CV `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, weights, or hyperparameters.
    pub fn fit_model(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<FittedElasticNet> {
        let (n, _p) = validate_xyw("ElasticNetLearner", x, y, weights)?;
        validate_probability("ElasticNetLearner::alpha", self.alpha)?;
        let cd_cfg = self.cd_config();

        // Exact power-of-two y-equilibration so coordinate descent KKT stopping tolerances
        // remain scale-safe on tiny/huge targets (e.g. |y| ~ 1e-9 or 1e9).
        let y_mean = if self.fit_intercept {
            y.iter().sum::<f64>() / (n as f64)
        } else {
            0.0
        };
        let y_rms = (y.iter().map(|&v| (v - y_mean).powi(2)).sum::<f64>() / (n as f64)).sqrt();
        let y_max_abs = y.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let y_ref = if y_rms.is_finite() && y_rms > 0.0 {
            y_rms
        } else {
            y_max_abs
        };
        let s_y = if y_ref.is_finite() && y_ref > 0.0 {
            let exp = y_ref.log2().round() as i32;
            2.0_f64.powi(exp.clamp(-1000, 1000))
        } else {
            1.0
        };
        let inv_sy = 1.0 / s_y;
        let y_scaled: Vec<f64> = y.iter().map(|&v| v * inv_sy).collect();

        // In auto-CV mode (neither `lambda` nor `lambdas` supplied), run ElasticNet with
        // unchanged `self.alpha` on equilibrated `y_scaled` so L1/L2 mixing remains scale-free
        // across [1e-20, 1e+20] instead of collapsing into extreme L2 shrinkage at large |y|.
        // For caller-supplied raw-unit `lambda`/`lambdas`, apply the exact algebraic re-weighting
        //   lam_tilde * alpha_tilde = lam * alpha / s_y,
        //   lam_tilde * (1 - alpha_tilde) = lam * (1 - alpha).
        let is_auto_cv = self.lambda.is_none() && self.lambdas.is_none();
        let (factor, lam_unscale, cd_cfg_scaled) = if is_auto_cv {
            (1.0_f64, s_y, cd_cfg.clone())
        } else {
            let f = self.alpha * inv_sy + (1.0 - self.alpha);
            let alpha_eff = ((self.alpha * inv_sy) / f).clamp(0.0, 1.0);
            (
                f,
                1.0 / f,
                CoordinateDescentConfig {
                    alpha: alpha_eff,
                    ..cd_cfg.clone()
                },
            )
        };
        let unscale_result = |mut res: ElasticNetResult| -> ElasticNetResult {
            res.intercept *= s_y;
            for bj in &mut res.coef {
                *bj *= s_y;
            }
            res.lambda *= lam_unscale;
            res.objective *= s_y * s_y;
            res.max_kkt_violation *= s_y;
            res
        };

        if let Some(lam) = self.lambda {
            validate_non_negative("ElasticNetLearner::lambda", lam)?;
            let lam_eff = lam * factor;
            let res = match weights {
                None => ElasticNetModel::fit(x, &y_scaled, lam_eff, &cd_cfg_scaled)?,
                Some(w) => solve_elastic_net_cd(x, &y_scaled, Some(w), lam_eff, &cd_cfg_scaled)?,
            };
            return Ok(FittedElasticNet {
                result: unscale_result(res),
            });
        }

        let mut grid_eff: Vec<f64> = match &self.lambdas {
            Some(lams) => {
                if lams.is_empty() {
                    return Err(SoError::InvalidInput(
                        "ElasticNetLearner::lambdas must be non-empty".to_owned(),
                    ));
                }
                lams.iter().map(|&l| l * factor).collect()
            }
            None => {
                let lam_max_scaled = compute_lambda_max(x, &y_scaled, weights, &cd_cfg_scaled)?;
                if !lam_max_scaled.is_finite() || lam_max_scaled <= 0.0 {
                    vec![0.0]
                } else {
                    let min_ratio = if x.nrows() < x.ncols() { 1e-2 } else { 1e-4 };
                    let hi = lam_max_scaled.ln();
                    let lo = (lam_max_scaled * min_ratio).ln();
                    let m = if weights.is_none() { 50usize } else { 40usize };
                    (0..m)
                        .map(|k| (hi + (lo - hi) * (k as f64) / ((m - 1) as f64)).exp())
                        .collect()
                }
            }
        };

        if weights.is_none() {
            let folds = self.n_folds.min(n).max(2);
            let cv = ElasticNetModel::fit_cv(
                x,
                &y_scaled,
                Some(&grid_eff),
                folds,
                seed,
                &cd_cfg_scaled,
            )?;
            let chosen = if self.use_1se { cv.fit_1se } else { cv.fit_min };
            return Ok(FittedElasticNet {
                result: unscale_result(chosen),
            });
        }

        // Weighted K-fold CV along warm-started ElasticNet path.
        let Some(w) = weights else {
            return Err(SoError::InvalidInput(
                "ElasticNetLearner internal weight state mismatch".to_owned(),
            ));
        };
        grid_eff.sort_by(|a, b| b.total_cmp(a));
        let k_lam = grid_eff.len();
        let n_folds = self.n_folds.min(n).max(2);
        let mut rng = SoRng::seed(seed);
        let folds = rng.kfold_indices(n, n_folds)?;

        let fold_res: Vec<SoResult<Vec<f64>>> = (0..n_folds)
            .into_par_iter()
            .map(|f_idx| {
                let val_rows = &folds[f_idx];
                let mut is_val = vec![false; n];
                for &idx in val_rows {
                    is_val[idx] = true;
                }
                let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
                let x_tr = subset_mat(x, &train_rows);
                let y_tr = subset_slice(&y_scaled, &train_rows);
                let w_tr = subset_slice(w, &train_rows);
                let path = solve_elastic_net_path(
                    x_tr.as_ref(),
                    &y_tr,
                    Some(&w_tr),
                    &grid_eff,
                    &cd_cfg_scaled,
                )?;
                let mut mse = Vec::with_capacity(k_lam);
                for lam_idx in 0..k_lam {
                    let b0 = path.intercepts[lam_idx];
                    let coef = &path.coefs[lam_idx];
                    let mut w_sse = 0.0_f64;
                    let mut w_tot = 0.0_f64;
                    for &row in val_rows {
                        let mut pred = b0;
                        for (j, &bj) in coef.iter().enumerate() {
                            if bj != 0.0 {
                                pred += x[(row, j)] * bj;
                            }
                        }
                        let diff = y_scaled[row] - pred;
                        w_sse += w[row] * diff * diff;
                        w_tot += w[row];
                    }
                    mse.push(if w_tot > 0.0 { w_sse / w_tot } else { 0.0 });
                }
                Ok(mse)
            })
            .collect();

        let mut per_fold = Vec::with_capacity(n_folds);
        for res in fold_res {
            per_fold.push(res?);
        }
        let kf = n_folds as f64;
        let mut mean_mse = vec![0.0_f64; k_lam];
        let mut se_mse = vec![0.0_f64; k_lam];
        for (l_idx, (m_slot, s_slot)) in mean_mse.iter_mut().zip(se_mse.iter_mut()).enumerate() {
            let m: f64 = per_fold.iter().map(|fm| fm[l_idx]).sum::<f64>() / kf;
            let var: f64 = per_fold
                .iter()
                .map(|fm| (fm[l_idx] - m).powi(2))
                .sum::<f64>()
                / (kf - 1.0).max(1.0);
            *m_slot = m;
            *s_slot = (var / kf).sqrt();
        }
        let mut min_idx = 0usize;
        let mut best_val = f64::INFINITY;
        for (idx, &m) in mean_mse.iter().enumerate() {
            if m < best_val {
                best_val = m;
                min_idx = idx;
            }
        }
        let chosen_idx = if self.use_1se {
            let thresh = best_val + se_mse[min_idx];
            (0..=min_idx)
                .find(|&idx| mean_mse[idx] <= thresh)
                .unwrap_or(min_idx)
        } else {
            min_idx
        };

        let result =
            solve_elastic_net_cd(x, &y_scaled, Some(w), grid_eff[chosen_idx], &cd_cfg_scaled)?;
        Ok(FittedElasticNet {
            result: unscale_result(result),
        })
    }
}

impl RegressorFactory for ElasticNetLearner {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn Predictor>> {
        Ok(Box::new(self.fit_model(x, y, weights, seed)?))
    }
}

// ============================================================================
// 3. PenalizedLogitLearner (L1/L2 Penalized Logistic Classifier via `so-reg`)
// ============================================================================

/// L1/L2 penalized logistic classifier supporting fixed $\lambda$ or deterministic K-fold CV.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PenalizedLogitLearner {
    /// Optional fixed regularization strength $\lambda \ge 0$ (`None` selects via K-fold log-loss CV).
    pub lambda: Option<f64>,
    /// Optional candidate $\lambda$ grid for CV.
    pub lambdas: Option<Vec<f64>>,
    /// ElasticNet L1/L2 mixing ratio $\alpha \in [0, 1]$ (`0.0` = L2 Ridge, `1.0` = L1 Lasso; default `0.0`).
    pub alpha: f64,
    /// Number of CV folds when `lambda` is `None` (default `5`).
    pub n_folds: usize,
    /// Fit an unpenalized intercept (default `true`).
    pub fit_intercept: bool,
    /// Maximum outer proximal-Newton IRLS iterations (default `100`).
    pub max_iter: usize,
    /// Outer convergence tolerance (default `1e-7`).
    pub tol: f64,
}

impl Default for PenalizedLogitLearner {
    fn default() -> Self {
        Self {
            lambda: None,
            lambdas: None,
            alpha: 0.0,
            n_folds: 5,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-7,
        }
    }
}

/// Fitted penalized logistic classifier returned by [`PenalizedLogitLearner::fit_model`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedPenalizedLogit {
    /// Underlying `so-reg` penalized logistic fit.
    pub fit: PenalizedLogitFit,
}

impl FittedPenalizedLogit {
    /// Predict positive-class probabilities clipped safely to `[1e-12, 1 - 1e-12]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let raw = self.fit.predict_proba(x)?;
        Ok(raw.into_iter().map(clip_prob).collect())
    }
}

impl ProbPredictor for FittedPenalizedLogit {
    fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict_proba(self, x)
    }
}

/// Fit weighted L1/L2 penalized logistic regression using proximal Newton IRLS + weighted CD.
fn fit_weighted_penalized_logit(
    x: MatRef<'_, f64>,
    y: &[f64],
    obs_w: &[f64],
    cfg: &PenalizedLogitConfig,
) -> SoResult<PenalizedLogitFit> {
    let n = x.nrows();
    let p = x.ncols();
    let w_obs_sum: f64 = obs_w.iter().sum();

    let eval_obj = |b0: f64, beta: &[f64]| -> (f64, f64) {
        let eta_vec = linear_predict(x, beta, b0);
        let mut w_ll = 0.0_f64;
        for ((&yi, &ei), &owi) in y.iter().zip(eta_vec.iter()).zip(obs_w.iter()) {
            let e = ei.clamp(-35.0, 35.0);
            w_ll += owi * (yi * e - softplus(e));
        }
        let pen: f64 = beta
            .iter()
            .map(|&bj| cfg.lambda * (cfg.alpha * bj.abs() + 0.5 * (1.0 - cfg.alpha) * bj * bj))
            .sum();
        (-w_ll / w_obs_sum + pen, w_ll)
    };

    let y_bar = (y
        .iter()
        .zip(obs_w.iter())
        .map(|(&yi, &wi)| wi * yi)
        .sum::<f64>()
        / w_obs_sum)
        .clamp(1e-4, 1.0 - 1e-4);
    let mut intercept = if cfg.fit_intercept {
        (y_bar / (1.0 - y_bar)).ln()
    } else {
        0.0
    };
    let mut beta = vec![0.0_f64; p];
    let (mut cur_obj, mut cur_ll) = eval_obj(intercept, &beta);

    let cd_cfg = CoordinateDescentConfig {
        alpha: cfg.alpha,
        fit_intercept: cfg.fit_intercept,
        non_negative: false,
        max_iter: 5000,
        tol: (cfg.tol * 0.1).min(1e-10),
        penalty_factors: None,
    };

    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..cfg.max_iter {
        iterations = iter + 1;
        let eta_vec = linear_predict(x, &beta, intercept);
        let mut irls_w = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);
        let mut w_sum = 0.0_f64;
        for ((&yi, &ei), &owi) in y.iter().zip(eta_vec.iter()).zip(obs_w.iter()) {
            let eta = ei.clamp(-30.0, 30.0);
            let prob = expit(eta);
            let var_p = (prob * (1.0 - prob)).max(1e-6);
            let wi = owi * var_p;
            w_sum += wi;
            irls_w.push(wi);
            z.push(eta + (yi - prob) / var_p);
        }
        if w_sum <= 0.0 {
            break;
        }
        let eff_lambda = cfg.lambda * (w_obs_sum / w_sum);
        let cd_res = solve_elastic_net_cd(x, &z, Some(&irls_w), eff_lambda, &cd_cfg)?;

        let d0 = cd_res.intercept - intercept;
        let d_beta: Vec<f64> = cd_res
            .coef
            .iter()
            .zip(beta.iter())
            .map(|(&cn, &co)| cn - co)
            .collect();

        let mut step = 1.0_f64;
        let mut accepted = None;
        let mut cand_beta = vec![0.0_f64; p];
        for _ in 0..25 {
            let cand_b0 = intercept + step * d0;
            for ((cb, &bo), &db) in cand_beta.iter_mut().zip(beta.iter()).zip(d_beta.iter()) {
                *cb = bo + step * db;
            }
            let (cand_obj, cand_ll) = eval_obj(cand_b0, &cand_beta);
            if cand_obj <= cur_obj + 1e-12 * cur_obj.abs().max(1.0) {
                accepted = Some((cand_b0, cand_beta.clone(), cand_obj, cand_ll));
                break;
            }
            step *= 0.5;
        }
        let Some((next_b0, next_beta, next_obj, next_ll)) = accepted else {
            break;
        };
        let max_delta = (next_b0 - intercept).abs().max(
            next_beta
                .iter()
                .zip(beta.iter())
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs())),
        );
        let scale = next_b0
            .abs()
            .max(next_beta.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs())));
        intercept = next_b0;
        beta = next_beta;
        cur_obj = next_obj;
        cur_ll = next_ll;
        if max_delta <= cfg.tol * scale {
            converged = true;
            break;
        }
    }

    Ok(PenalizedLogitFit {
        intercept,
        coefficients: beta,
        lambda: cfg.lambda,
        alpha: cfg.alpha,
        objective: cur_obj,
        log_likelihood: cur_ll,
        iterations,
        converged,
    })
}

impl PenalizedLogitLearner {
    fn fit_single(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        lambda: f64,
    ) -> SoResult<PenalizedLogitFit> {
        let cfg = PenalizedLogitConfig {
            lambda,
            alpha: self.alpha,
            fit_intercept: self.fit_intercept,
            max_iter: self.max_iter,
            tol: self.tol,
        };
        match weights {
            None => PenalizedLogitModel::fit(x, y, &cfg),
            Some(w) => fit_weighted_penalized_logit(x, y, w, &cfg),
        }
    }

    /// Fit a penalized logistic classifier with optional observation `weights` and CV `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary targets, or invalid hyperparameters.
    pub fn fit_model(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<FittedPenalizedLogit> {
        let (n, _p) = validate_xyw("PenalizedLogitLearner", x, y, weights)?;
        validate_binary_targets("PenalizedLogitLearner", y)?;
        validate_probability("PenalizedLogitLearner::alpha", self.alpha)?;
        validate_positive("PenalizedLogitLearner::tol", self.tol)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "PenalizedLogitLearner::max_iter must be at least 1".to_owned(),
            ));
        }

        if let Some(lam) = self.lambda {
            validate_non_negative("PenalizedLogitLearner::lambda", lam)?;
            let fit = self.fit_single(x, y, weights, lam)?;
            return Ok(FittedPenalizedLogit { fit });
        }

        let grid: Vec<f64> = match &self.lambdas {
            Some(lams) => {
                if lams.is_empty() {
                    return Err(SoError::InvalidInput(
                        "PenalizedLogitLearner::lambdas must be non-empty".to_owned(),
                    ));
                }
                for &lam in lams {
                    validate_non_negative("PenalizedLogitLearner::lambda", lam)?;
                }
                lams.clone()
            }
            None => vec![1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0],
        };

        let n_folds = self.n_folds.min(n).max(2);
        let mut rng = SoRng::seed(seed);
        let strata: Vec<i32> = y.iter().map(|&yi| i32::from(yi >= 0.5)).collect();
        let folds = rng
            .stratified_kfold_indices(&strata, n_folds)
            .or_else(|_| rng.kfold_indices(n, n_folds))?;

        let losses: Vec<SoResult<f64>> = grid
            .par_iter()
            .map(|&lam| {
                let mut total_loss = 0.0_f64;
                let mut total_w = 0.0_f64;
                for val_rows in &folds {
                    let mut is_val = vec![false; n];
                    for &idx in val_rows {
                        is_val[idx] = true;
                    }
                    let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
                    let x_tr = subset_mat(x, &train_rows);
                    let y_tr = subset_slice(y, &train_rows);
                    let w_tr = weights.map(|w| subset_slice(w, &train_rows));
                    let fit_f = self.fit_single(x_tr.as_ref(), &y_tr, w_tr.as_deref(), lam)?;
                    let x_val = subset_mat(x, val_rows);
                    let probs = fit_f.predict_proba(x_val.as_ref())?;
                    for (local_i, &row) in val_rows.iter().enumerate() {
                        let p_hat = clip_prob(probs[local_i]);
                        let wi = weights.map_or(1.0, |w| w[row]);
                        let yi = y[row];
                        total_loss -= wi * (yi * p_hat.ln() + (1.0 - yi) * (1.0 - p_hat).ln());
                        total_w += wi;
                    }
                }
                Ok(if total_w > 0.0 {
                    total_loss / total_w
                } else {
                    f64::INFINITY
                })
            })
            .collect();

        let mut best_lam = grid[0];
        let mut best_loss = f64::INFINITY;
        for (&lam, res) in grid.iter().zip(losses) {
            let loss = res?;
            if loss < best_loss {
                best_loss = loss;
                best_lam = lam;
            }
        }
        let fit = self.fit_single(x, y, weights, best_lam)?;
        Ok(FittedPenalizedLogit { fit })
    }
}

impl ClassifierFactory for PenalizedLogitLearner {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn ProbPredictor>> {
        Ok(Box::new(self.fit_model(x, y, weights, seed)?))
    }
}

// ============================================================================
// 4. SplineGamLearner (B-Spline `so-reg::GamModel` & Natural Cubic Spline GAM)
// ============================================================================

/// Spline basis family used by [`SplineGamLearner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplineBasisKind {
    /// Eilers–Marx P-spline GAM powered directly by `so_reg::GamModel` (with automatic
    /// fallback for constant/binary columns or weighted fits).
    #[default]
    BSpline,
    /// Additive natural cubic spline basis via `so_formula::NaturalSplineBasis` + CV Ridge/Logit.
    NaturalSpline,
}

/// Additive spline Generalized Additive Model learner supporting both continuous regression
/// (`RegressorFactory`) and binary probability classification (`ClassifierFactory`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplineGamLearner {
    /// Spline basis kind (`BSpline` or `NaturalSpline`).
    pub basis_kind: SplineBasisKind,
    /// Number of basis functions / degrees of freedom per continuous feature (default `6`).
    pub n_basis: usize,
    /// B-spline polynomial degree when `basis_kind == BSpline` (default `3`).
    pub degree: usize,
    /// Optional explicit per-feature roughness penalties for `GamModel`.
    pub lambdas: Option<Vec<f64>>,
    /// Maximum PIRLS / IRLS iterations (default `100`).
    pub max_iter: usize,
    /// Convergence tolerance (default `1e-7`).
    pub tol: f64,
}

impl Default for SplineGamLearner {
    fn default() -> Self {
        Self {
            basis_kind: SplineBasisKind::BSpline,
            n_basis: 6,
            degree: 3,
            lambdas: None,
            max_iter: 100,
            tol: 1e-7,
        }
    }
}

/// Per-feature additive basis transformer used when fitting natural splines, weighted GAMs,
/// or matrices containing binary/constant columns.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum ColumnExpansion {
    /// Constant column in training data (contributes zero columns).
    Constant,
    /// Low-cardinality / binary column passed linearly (centered).
    Linear { mean: f64 },
    /// Natural cubic spline basis (`so_formula::NaturalSplineBasis`).
    Natural(NaturalSplineBasis),
    /// B-spline basis (`so_formula::BSplineBasis`).
    BSpline(BSplineBasis),
}

impl ColumnExpansion {
    fn ncols(&self) -> usize {
        match self {
            Self::Constant => 0,
            Self::Linear { .. } => 1,
            Self::Natural(b) => b.df(),
            Self::BSpline(b) => b.df(),
        }
    }

    fn eval_into(&self, col: &[f64], dest: &mut Mat<f64>, col_offset: usize) -> SoResult<()> {
        match self {
            Self::Constant => Ok(()),
            Self::Linear { mean } => {
                for (i, &v) in col.iter().enumerate() {
                    dest[(i, col_offset)] = v - mean;
                }
                Ok(())
            }
            Self::Natural(basis) => {
                let mat = basis.eval(col)?;
                for j in 0..mat.ncols() {
                    for i in 0..mat.nrows() {
                        dest[(i, col_offset + j)] = mat[(i, j)];
                    }
                }
                Ok(())
            }
            Self::BSpline(basis) => {
                let mat = basis.eval(col)?;
                for j in 0..mat.ncols() {
                    for i in 0..mat.nrows() {
                        dest[(i, col_offset + j)] = mat[(i, j)];
                    }
                }
                Ok(())
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum SplineRegBackend {
    DirectGam(Box<GamFit>),
    ExpandedRidge {
        expansions: Vec<ColumnExpansion>,
        fit: FittedRidge,
    },
    Constant {
        mean: f64,
    },
}

/// Fitted spline GAM regressor returned by [`SplineGamLearner::fit_regressor`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedSplineGamRegressor {
    n_features: usize,
    backend: SplineRegBackend,
}

impl FittedSplineGamRegressor {
    /// Predict continuous responses for `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("FittedSplineGamRegressor::predict", x, self.n_features)?;
        match &self.backend {
            SplineRegBackend::DirectGam(gam) => {
                let cols = extract_columns(x);
                let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
                gam.predict(&slices)
            }
            SplineRegBackend::ExpandedRidge { expansions, fit } => {
                let design = eval_expansions(x, expansions)?;
                fit.predict(design.as_ref())
            }
            SplineRegBackend::Constant { mean } => Ok(vec![*mean; x.nrows()]),
        }
    }
}

impl Predictor for FittedSplineGamRegressor {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict(self, x)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum SplineClsBackend {
    DirectGam(Box<GamFit>),
    ExpandedLogit {
        expansions: Vec<ColumnExpansion>,
        fit: FittedPenalizedLogit,
    },
    Constant {
        prob: f64,
    },
}

/// Fitted spline GAM binary classifier returned by [`SplineGamLearner::fit_classifier`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedSplineGamClassifier {
    n_features: usize,
    backend: SplineClsBackend,
}

impl FittedSplineGamClassifier {
    /// Predict positive-class probabilities clipped safely to `[1e-12, 1 - 1e-12]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x(
            "FittedSplineGamClassifier::predict_proba",
            x,
            self.n_features,
        )?;
        match &self.backend {
            SplineClsBackend::DirectGam(gam) => {
                let cols = extract_columns(x);
                let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
                let raw = gam.predict(&slices)?;
                Ok(raw.into_iter().map(clip_prob).collect())
            }
            SplineClsBackend::ExpandedLogit { expansions, fit } => {
                let design = eval_expansions(x, expansions)?;
                fit.predict_proba(design.as_ref())
            }
            SplineClsBackend::Constant { prob } => Ok(vec![clip_prob(*prob); x.nrows()]),
        }
    }
}

impl ProbPredictor for FittedSplineGamClassifier {
    fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict_proba(self, x)
    }
}

fn extract_columns(x: MatRef<'_, f64>) -> Vec<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    (0..p)
        .map(|j| (0..n).map(|i| x[(i, j)]).collect())
        .collect()
}

fn count_distinct(col: &[f64]) -> usize {
    let mut sorted = col.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.dedup();
    sorted.len()
}

fn build_expansions(
    cols: &[Vec<f64>],
    kind: SplineBasisKind,
    n_basis: usize,
    degree: usize,
) -> SoResult<(Vec<ColumnExpansion>, Mat<f64>)> {
    let n = cols.first().map_or(0, Vec::len);
    let mut expansions = Vec::with_capacity(cols.len());
    let mut total_cols = 0usize;

    for col in cols {
        let n_uniq = count_distinct(col);
        let exp = if n_uniq <= 1 {
            ColumnExpansion::Constant
        } else if n_uniq <= 3 {
            let mean = col.iter().sum::<f64>() / (n as f64);
            ColumnExpansion::Linear { mean }
        } else {
            match kind {
                SplineBasisKind::NaturalSpline => {
                    let df = n_basis.min(n_uniq.saturating_sub(1)).max(2);
                    match NaturalSplineBasis::fit(col, df, false) {
                        Ok(basis) => ColumnExpansion::Natural(basis),
                        Err(_) => {
                            let mean = col.iter().sum::<f64>() / (n as f64);
                            ColumnExpansion::Linear { mean }
                        }
                    }
                }
                SplineBasisKind::BSpline => {
                    let deg = degree.min(n_uniq.saturating_sub(2)).max(1);
                    let df = n_basis.max(deg + 1).min(n_uniq + deg - 1);
                    match BSplineBasis::fit(col, df, deg, false) {
                        Ok(basis) => ColumnExpansion::BSpline(basis),
                        Err(_) => {
                            let mean = col.iter().sum::<f64>() / (n as f64);
                            ColumnExpansion::Linear { mean }
                        }
                    }
                }
            }
        };
        total_cols += exp.ncols();
        expansions.push(exp);
    }

    let mut design = Mat::<f64>::zeros(n, total_cols);
    let mut offset = 0usize;
    for (col, exp) in cols.iter().zip(expansions.iter()) {
        exp.eval_into(col, &mut design, offset)?;
        offset += exp.ncols();
    }
    Ok((expansions, design))
}

fn eval_expansions(x: MatRef<'_, f64>, expansions: &[ColumnExpansion]) -> SoResult<Mat<f64>> {
    let cols = extract_columns(x);
    let total_cols: usize = expansions.iter().map(ColumnExpansion::ncols).sum();
    let mut design = Mat::<f64>::zeros(x.nrows(), total_cols);
    let mut offset = 0usize;
    for (col, exp) in cols.iter().zip(expansions.iter()) {
        exp.eval_into(col, &mut design, offset)?;
        offset += exp.ncols();
    }
    Ok(design)
}

impl SplineGamLearner {
    fn validate_config(&self) -> SoResult<()> {
        if self.degree == 0 {
            return Err(SoError::InvalidInput(
                "SplineGamLearner::degree must be at least 1".to_owned(),
            ));
        }
        if self.n_basis < 2 {
            return Err(SoError::InvalidInput(
                "SplineGamLearner::n_basis must be at least 2".to_owned(),
            ));
        }
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SplineGamLearner::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("SplineGamLearner::tol", self.tol)
    }

    /// Fit an additive spline GAM regressor.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, dimensions, weights, or hyperparameters.
    pub fn fit_regressor(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
    ) -> SoResult<FittedSplineGamRegressor> {
        let (_n, p) = validate_xyw("SplineGamLearner::fit_regressor", x, y, weights)?;
        self.validate_config()?;
        let cols = extract_columns(x);

        let all_continuous = cols.iter().all(|c| count_distinct(c) > 3);
        let min_gam_basis = self.degree + 2;
        if self.basis_kind == SplineBasisKind::BSpline
            && weights.is_none()
            && all_continuous
            && self.n_basis >= min_gam_basis
            && (self.lambdas.is_some() || p <= 3)
        {
            let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
            let gam_cfg = GamConfig {
                n_basis: self.n_basis,
                degree: self.degree,
                link: None,
                lambdas: self.lambdas.clone(),
                max_iter: self.max_iter,
                tol: self.tol,
            };
            if let Ok(gam) = GamModel::fit(&slices, y, GlmFamily::Gaussian, &gam_cfg) {
                return Ok(FittedSplineGamRegressor {
                    n_features: p,
                    backend: SplineRegBackend::DirectGam(Box::new(gam)),
                });
            }
        }

        let (expansions, design) =
            build_expansions(&cols, self.basis_kind, self.n_basis, self.degree)?;
        if design.ncols() == 0 {
            let mean = crate::utils::weighted_mean(y, weights);
            return Ok(FittedSplineGamRegressor {
                n_features: p,
                backend: SplineRegBackend::Constant { mean },
            });
        }
        let fit = RidgeLearner::default().fit_model(design.as_ref(), y, weights)?;
        Ok(FittedSplineGamRegressor {
            n_features: p,
            backend: SplineRegBackend::ExpandedRidge { expansions, fit },
        })
    }

    /// Fit an additive spline GAM binary classifier.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, non-binary targets, weights, or hyperparameters.
    pub fn fit_classifier(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<FittedSplineGamClassifier> {
        let (_n, p) = validate_xyw("SplineGamLearner::fit_classifier", x, y, weights)?;
        validate_binary_targets("SplineGamLearner::fit_classifier", y)?;
        self.validate_config()?;
        let cols = extract_columns(x);

        let all_continuous = cols.iter().all(|c| count_distinct(c) > 3);
        let min_gam_basis = self.degree + 2;
        if self.basis_kind == SplineBasisKind::BSpline
            && weights.is_none()
            && all_continuous
            && self.n_basis >= min_gam_basis
            && (self.lambdas.is_some() || p <= 3)
        {
            let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
            let gam_cfg = GamConfig {
                n_basis: self.n_basis,
                degree: self.degree,
                link: None,
                lambdas: self.lambdas.clone(),
                max_iter: self.max_iter,
                tol: self.tol,
            };
            if let Ok(gam) = GamModel::fit(&slices, y, GlmFamily::Binomial, &gam_cfg) {
                return Ok(FittedSplineGamClassifier {
                    n_features: p,
                    backend: SplineClsBackend::DirectGam(Box::new(gam)),
                });
            }
        }

        let (expansions, design) =
            build_expansions(&cols, self.basis_kind, self.n_basis, self.degree)?;
        if design.ncols() == 0 {
            let prob = crate::utils::weighted_mean(y, weights);
            return Ok(FittedSplineGamClassifier {
                n_features: p,
                backend: SplineClsBackend::Constant { prob },
            });
        }
        let fit = PenalizedLogitLearner {
            alpha: 0.0,
            max_iter: self.max_iter,
            tol: self.tol,
            ..PenalizedLogitLearner::default()
        }
        .fit_model(design.as_ref(), y, weights, seed)?;
        Ok(FittedSplineGamClassifier {
            n_features: p,
            backend: SplineClsBackend::ExpandedLogit { expansions, fit },
        })
    }
}

impl RegressorFactory for SplineGamLearner {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        _seed: u64,
    ) -> SoResult<Box<dyn Predictor>> {
        Ok(Box::new(self.fit_regressor(x, y, weights)?))
    }
}

impl ClassifierFactory for SplineGamLearner {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn ProbPredictor>> {
        Ok(Box::new(self.fit_classifier(x, y, weights, seed)?))
    }
}
